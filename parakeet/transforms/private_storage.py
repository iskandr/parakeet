"""Lower nonescaping per-lane arrays to slices of bounded, typed scratch buffers."""

from ..ndtypes import BufType
from ..syntax import ir, ops
from ..syntax.clone import Cloner, defined

_UNIFORM_SAFE_OPS = frozenset(
  {
    "add",
    "sub",
    "mul",
    "min",
    "max",
    "select",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "and",
    "or",
    "not",
    "neg",
    "abs",
    "bitand",
    "bitor",
    "bitxor",
    "invert",
    "lshift",
    "rshift",
  }
)


class _CannotLift(Exception):
  pass


def _uniform_expr(expr, uniform, locals_):
  """Exact lane-independent expression (no loads, calls, or trapping ops), or None."""
  if isinstance(expr, ir.Const):
    return expr
  if isinstance(expr, ir.Var):
    if expr.uid in uniform:
      return uniform[expr.uid]
    if expr.uid in locals_:
      return None
    return expr
  if isinstance(expr, ir.Cast):
    arg = _uniform_expr(expr.arg, uniform, locals_)
    return None if arg is None else ops.cast(arg, expr.type)
  if isinstance(expr, ir.Prim):
    if expr.op in _UNIFORM_SAFE_OPS:
      args = tuple(_uniform_expr(a, uniform, locals_) for a in expr.args)
      if any(a is None for a in args):
        return None
      return ops.prim(expr.op, args, expr.type)
    if expr.op in ("floordiv", "mod") and len(expr.args) == 2:
      a, b = expr.args
      if isinstance(b, ir.Const) and b.value > 0:
        ua = _uniform_expr(a, uniform, locals_)
        if ua is not None:
          return ops.prim(expr.op, (ua, b), expr.type)
  return None


def _is_total_prepass_expr(expr, locals_, pure_vars):
  """True iff ``expr`` uses only outer/pure vars and total, trap-free scalar ops."""
  for x in ir.walk_expr(expr):
    if isinstance(x, ir.Var):
      if isinstance(x.type, BufType):
        return False
      if x.uid in locals_ and x.uid not in pure_vars:
        return False
    elif isinstance(x, ir.Prim):
      if x.op in _UNIFORM_SAFE_OPS:
        continue
      if x.op in ("floordiv", "mod") and len(x.args) == 2 and isinstance(x.args[1], ir.Const) and x.args[1].value > 0:
        continue
      return False
    elif isinstance(x, (ir.Const, ir.Cast)):
      continue
    else:
      return False
  return True


def _expr_is_prepass_pure(expr, locals_, pure_vars, is_load_safe):
  """True iff ``expr`` can be evaluated without side effects in a pre-pass."""
  for x in ir.walk_expr(expr):
    if isinstance(x, ir.Var):
      if x.uid in locals_ and x.uid not in pure_vars:
        return False
    elif isinstance(x, ir.Load):
      if not is_load_safe(x.buf):
        return False
    elif isinstance(x, ir.RtCall):
      if not x.pure:
        return False
    elif isinstance(x, ir.Null):
      return False
  return True


def _expr_vars(expr):
  return {x.uid for x in ir.walk_expr(expr) if isinstance(x, ir.Var) and not isinstance(x.type, BufType)}


_STRIDED_BUF_RTCALLS: dict[str, tuple[int, ...]] = {
  "svd_tall_f32": (0, 3, 6, 9, 12),
  "svd_tall_f64": (0, 3, 6, 9, 12),
  "eigh_jacobi_f32": (0, 3, 6),
  "eigh_jacobi_f64": (0, 3, 6),
}


def _outer_written_buffers(m, private_uids):
  written = set()
  has_unknown_write = False
  for s in ir.walk_stmts(m.body):
    if isinstance(s, ir.Store):
      if s.buf.uid not in private_uids:
        written.add(s.buf.uid)
    elif isinstance(s, ir.IndexScatter):
      for u in s.updates:
        if u.buf.uid not in private_uids:
          written.add(u.buf.uid)
    elif isinstance(s, ir.CallSub):
      has_unknown_write = True
    for e in ir.stmt_exprs(s):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.RtCall) and not x.pure:
          for a in x.args:
            if isinstance(a, ir.Var) and isinstance(a.type, BufType) and a.uid not in private_uids:
              written.add(a.uid)
  return written, has_unknown_write


def _expr_key(expr, scalar_defs, var_version, depth=6):
  """Version-aware structural key for deduplicating identical lane-varying counts."""
  if isinstance(expr, ir.Const):
    return ("c", expr.type.name, expr.value)
  if isinstance(expr, ir.Var):
    if depth > 0 and expr.uid in scalar_defs:
      val, snap = scalar_defs[expr.uid]
      if all(var_version.get(uid, 0) == ver for uid, ver in snap.items()):
        return _expr_key(val, scalar_defs, var_version, depth - 1)
    return ("v", expr.uid, var_version.get(expr.uid, 0))
  if isinstance(expr, ir.Cast):
    return ("cast", expr.type.name, _expr_key(expr.arg, scalar_defs, var_version, depth - 1))
  if isinstance(expr, ir.Load):
    return ("load", expr.buf.uid, _expr_key(expr.index, scalar_defs, var_version, depth - 1))
  if isinstance(expr, ir.Prim):
    return ("p", expr.op, expr.type.name, tuple(_expr_key(a, scalar_defs, var_version, depth - 1) for a in expr.args))
  if isinstance(expr, ir.RtCall):
    return (
      "rt",
      expr.name,
      expr.type.name,
      tuple(_expr_key(a, scalar_defs, var_version, depth - 1) for a in expr.args),
    )
  return ("other", id(expr))


def _prune_shadow(block, live_out, has_live_after):
  """Backward dead-code pruning for the pre-pass shadow block.

  Keeps all statements contributing to ``live_out`` as well as any ``ir.Check``
  preceding kept work along the same control path.
  """
  live = set(live_out)
  kept = []
  active = has_live_after
  for s in reversed(block):
    if isinstance(s, ir.Assign):
      if s.var.uid in live:
        kept.append(s)
        live.discard(s.var.uid)
        live.update(_expr_vars(s.value))
        active = True
    elif isinstance(s, ir.Check):
      if active:
        kept.append(s)
        live.update(_expr_vars(s.cond))
        for a in s.args:
          live.update(_expr_vars(a))
    elif isinstance(s, ir.If):
      p_then, l_then, a_then = _prune_shadow(s.then, live, active)
      p_else, l_else, a_else = _prune_shadow(s.orelse, live, active)
      if p_then or p_else:
        kept.append(ir.If(s.cond, p_then, p_else))
        live = l_then | l_else | _expr_vars(s.cond)
        active = True
      else:
        active = active or a_then or a_else
  kept.reverse()
  return kept, live, active


def _build_prepass(m, owner, allocs, static_sizes, uniform_sizes, private, info):
  """Build a single ``IndexReduce(max)`` pre-pass for lane-varying allocations.

  Returns ``(pre_reduce_or_None, runtime_sizes_dict)``. Allocations whose count
  cannot be safely computed in a pure pre-pass fall back to ``static_sizes``
  (raising ``_CannotLift`` if no static bound exists either).
  """
  varying_uids = [uid for uid in allocs if uid not in uniform_sizes]
  if not varying_uids:
    return None, {}

  local = defined(m.body) | {v.uid: v for v in m.index}
  outer_written, has_unknown_write = _outer_written_buffers(m, private)

  def is_load_safe(buf):
    if buf.uid in local or buf.uid in outer_written or has_unknown_write:
      return False
    if info is not None:
      return not info.may_alias({buf.uid}, outer_written)
    return not outer_written

  slots = []
  slot_by_key = {}
  alloc_slot = {}
  branch_counter = [0]

  def record_alloc(uid, count, path_id, scalar_defs, var_version, out_block):
    key = (path_id, _expr_key(count, scalar_defs, var_version))
    if key in slot_by_key:
      slot_idx = slot_by_key[key]
    else:
      slot_idx = len(slots)
      slot_var = ir.Var("workspace_lane_size", ops.I)
      slots.append(slot_var)
      slot_by_key[key] = slot_idx
      val = count if count.type is ops.I else ops.cast(count, ops.I)
      out_block.append(ir.Assign(slot_var, ops.imax(slot_var, val)))
    alloc_slot[uid] = slot_idx

  def walk_shadow(block, pure_vars, scalar_defs, var_version, path_id, had_dropped_check):
    out = []

    def can_eval(expr):
      if had_dropped_check:
        return _is_total_prepass_expr(expr, local, pure_vars)
      return _expr_is_prepass_pure(expr, local, pure_vars, is_load_safe)

    for s in block:
      if isinstance(s, ir.Assign):
        if isinstance(s.var.type, BufType):
          continue
        ok = can_eval(s.value)
        snap = {uid: var_version.get(uid, 0) for uid in _expr_vars(s.value)} if ok else None
        var_version[s.var.uid] = var_version.get(s.var.uid, 0) + 1
        if ok:
          out.append(s)
          pure_vars.add(s.var.uid)
          scalar_defs[s.var.uid] = (s.value, snap)
        else:
          pure_vars.discard(s.var.uid)
          scalar_defs.pop(s.var.uid, None)
      elif isinstance(s, ir.Check):
        if all(can_eval(e) for e in (s.cond, *s.args)):
          out.append(s)
        else:
          had_dropped_check = True
      elif isinstance(s, ir.Alloc):
        if s.var.uid in varying_uids and can_eval(s.count):
          record_alloc(s.var.uid, s.count, path_id, scalar_defs, var_version, out)
      elif isinstance(s, ir.If):
        if can_eval(s.cond):
          bid = branch_counter[0]
          branch_counter[0] += 1
          then_pure, else_pure = set(pure_vars), set(pure_vars)
          then_defs, else_defs = dict(scalar_defs), dict(scalar_defs)
          then_ver, else_ver = dict(var_version), dict(var_version)
          then_out, then_drop = walk_shadow(
            s.then, then_pure, then_defs, then_ver, (*path_id, (bid, 0)), had_dropped_check
          )
          else_out, else_drop = walk_shadow(
            s.orelse, else_pure, else_defs, else_ver, (*path_id, (bid, 1)), had_dropped_check
          )
          out.append(ir.If(s.cond, then_out, else_out))
          assigned = set(defined(s.then)) | set(defined(s.orelse))
          pure_vars.clear()
          pure_vars.update(then_pure & else_pure)
          for uid in assigned:
            var_version[uid] = max(then_ver.get(uid, 0), else_ver.get(uid, 0)) + 1
            scalar_defs.pop(uid, None)
          if then_drop or else_drop:
            had_dropped_check = True
        else:
          for uid in defined([s]):
            pure_vars.discard(uid)
            scalar_defs.pop(uid, None)
            var_version[uid] = var_version.get(uid, 0) + 1
          if any(isinstance(t, ir.Check) for t in ir.walk_stmts([s])):
            had_dropped_check = True
      else:
        # Loop or nested operator: invalidate loop-modified vars FIRST so any
        # loop-carried variable is rejected; a varying Alloc inside whose count
        # is a total pure expression of strictly loop-invariant pre-loop vars
        # can still be recorded safely before the loop.
        loop_defs = set(defined([s]))
        for uid in loop_defs:
          pure_vars.discard(uid)
          scalar_defs.pop(uid, None)
          var_version[uid] = var_version.get(uid, 0) + 1
        for inner in ir.walk_stmts([s]):
          if isinstance(inner, ir.Alloc) and inner.var.uid in varying_uids:
            if _is_total_prepass_expr(inner.count, local, pure_vars):
              record_alloc(inner.var.uid, inner.count, path_id, scalar_defs, var_version, out)
        if any(isinstance(t, ir.Check) for t in ir.walk_stmts([s])):
          had_dropped_check = True
    return out, had_dropped_check

  shadow, _ = walk_shadow(m.body, {m.index[0].uid}, {}, {}, (), False)

  # Ensure every varying alloc either has a pre-pass slot or a valid static bound.
  for uid in varying_uids:
    if uid not in alloc_slot and static_sizes[uid] is None:
      raise _CannotLift

  if not alloc_slot:
    return None, {}

  pruned, _, _ = _prune_shadow(shadow, {s.uid for s in slots}, False)
  pre_stmts = [*(ir.Assign(slot, ops.ZERO) for slot in slots), *pruned]
  pre_idx = ir.Var("workspace_lane", ops.I)
  pre_scope = ir.Scope("loop", owner)
  pre_cl = Cloner({m.index[0].uid: pre_idx}, home=pre_scope)
  pre_body = pre_cl.block(pre_stmts)

  folds = []
  max_vars = []
  for slot in slots:
    res = ir.Var("workspace_max", ops.I)
    a, b = ir.Var("a", ops.I), ir.Var("b", ops.I)
    folds.append(ir.Fold(res, pre_cl.expr(slot), a, b, [], ops.imax(a, b), init=ops.ZERO, op="max"))
    max_vars.append(res)

  pre_reduce = ir.IndexReduce((m.shape[0],), (pre_idx,), pre_body, folds, pre_scope, owner, parallel=True, loc=m.loc)
  runtime_sizes = {uid: max_vars[slot_idx] for uid, slot_idx in alloc_slot.items()}
  return pre_reduce, runtime_sizes


def _bound(expr, ranges, locals_, shape_vars, upper):
  """A lane-independent size bound, or None. Clamp and affine slice lengths compose."""
  if isinstance(expr, ir.Const):
    return expr
  if isinstance(expr, ir.Var):
    if expr.uid in ranges:
      return ranges[expr.uid][upper]
    if expr.uid in locals_:
      return None
    return ops.ZERO if not upper and expr.uid in shape_vars else expr
  if isinstance(expr, ir.Prim) and expr.op == "select":
    a, b = (_bound(x, ranges, locals_, shape_vars, upper) for x in expr.args[1:])
    if a is None or b is None:
      return None
    return (ops.imax if upper else ops.imin)(a, b)
  if not isinstance(expr, ir.Prim) or len(expr.args) != 2:
    return None
  op = expr.op
  a, b = expr.args
  lo = _bound(a, ranges, locals_, shape_vars, upper)
  hi = _bound(b, ranges, locals_, shape_vars, not upper if op == "sub" else upper)
  if op in ("min", "max"):
    if lo is None or hi is None:
      if (op == "min") == upper:
        return lo if hi is None else hi
      return None
    return (ops.imin if op == "min" else ops.imax)(lo, hi)
  if lo is None or hi is None:
    return None
  if op == "add":
    return ops.iadd(lo, hi)
  if op == "sub":
    return ops.isub(lo, hi)
  if op == "floordiv" and isinstance(b, ir.Const) and b.value > 0:
    return ops.idiv(lo, b)
  if op == "mul":
    if any(isinstance(v, ir.Const) and v.value >= 0 for v in expr.args):
      return ops.imul(lo, hi)
    other = [_bound(x, ranges, locals_, shape_vars, not upper) for x in expr.args]
    lows, highs = (other, (lo, hi)) if upper else ((lo, hi), other)
    # Exact lane-independent factors give the actual extent for either sign.
    # A product of one-sided bounds still needs a sign proof.
    if all(l is not None and h is not None and ir.same(l, h) for l, h in zip(lows, highs, strict=True)):
      return ops.imul(lo, hi)
    if all(isinstance(v, ir.Const) and v.value >= 0 for v in lows):
      return ops.imul(lo, hi)
  return None


def _layout(m, shape_vars):
  local = defined(m.body) | {v.uid: v for v in m.index}
  static_sizes, uniform_sizes, allocations, aliases = {}, {}, {}, {}
  repeated = set()

  def walk(block, ranges, uniform, in_loop=False):
    for s in block:
      if isinstance(s, ir.Assign):
        if isinstance(s.var.type, BufType):
          if not isinstance(s.value, (ir.Var, ir.Null)):
            raise _CannotLift
          aliases.setdefault(s.var.uid, []).append(s.value)
        else:
          if s.var.type.is_int:
            ranges[s.var.uid] = tuple(_bound(s.value, ranges, local, shape_vars, up) for up in (False, True))
          u = _uniform_expr(s.value, uniform, local)
          if u is not None:
            uniform[s.var.uid] = u
          else:
            uniform.pop(s.var.uid, None)
      elif isinstance(s, ir.Alloc):
        if s.var.uid in allocations:
          raise _CannotLift
        allocations[s.var.uid] = s.var
        u = _uniform_expr(s.count, uniform, local)
        if u is not None:
          u_i = u if u.type is ops.I else ops.cast(u, ops.I)
          uniform_sizes[s.var.uid] = ops.imax(ops.ZERO, u_i)
        size = _bound(s.count, ranges, local, shape_vars, True)
        if size is None:
          static_sizes[s.var.uid] = None
        else:
          size_i = size if size.type is ops.I else ops.cast(size, ops.I)
          static_sizes[s.var.uid] = ops.imax(ops.ZERO, size_i)
        if in_loop:
          repeated.add(s.var.uid)
      branches = ir.sub_blocks(s)
      if isinstance(s, ir.If):
        paths = [walk(child, ranges.copy(), uniform.copy(), in_loop) for child in branches]
        for uid in set().union(*(defined(child) for child in branches)):
          bounds = []
          for side, merge in ((0, ops.imin), (1, ops.imax)):
            a, b = (r.get(uid, (None, None))[side] for r, _ in paths)
            bounds.append(None if a is None or b is None else a if ir.same(a, b) else merge(a, b))
          ranges[uid] = tuple(bounds)
          u_then, u_else = (u_map.get(uid) for _, u_map in paths)
          if u_then is not None and u_else is not None and ir.same(u_then, u_else):
            uniform[uid] = u_then
          else:
            uniform.pop(uid, None)
      else:
        for child in branches:
          for uid in defined(child):
            ranges.pop(uid, None)
            uniform.pop(uid, None)
          walk(child, ranges.copy(), uniform.copy(), True)
    return ranges, uniform

  walk(m.body, {}, {})
  private = allocations.keys() | aliases.keys()
  if not allocations or allocations.keys() & aliases.keys():
    raise _CannotLift
  # An alias of a previous loop iteration could keep the old allocation live.
  for sources in aliases.values():
    if any(isinstance(v, ir.Var) and (v.uid not in private or v.uid in repeated) for v in sources):
      raise _CannotLift
  return allocations, static_sizes, uniform_sizes, aliases


class _ScratchCloner(Cloner):
  def __init__(self, subst, home, buffers, bases, extent, lane):
    super().__init__(subst, home=home)
    self.buffers, self.bases, self.extent, self.lane = buffers, bases, extent, lane

  def scope(self, old):
    if id(old) not in self.scopes:
      self.scopes[id(old)] = ir.Scope(old.kind, self.scopes.get(id(old.parent), self.home))
    return self.scopes[id(old)]

  def address(self, buf, index):
    return ops.iadd(ops.imul(ops.iadd(self.bases[buf.uid], self.expr(index)), self.extent), self.lane)

  def expr(self, e):
    if isinstance(e, ir.Load):
      if e.buf.uid in self.bases:
        return ir.Load(self.buffers[e.buf.type.elt], self.address(e.buf, e.index))
      return ir.Load(e.buf, self.expr(e.index))
    if isinstance(e, ir.Var) and e.uid in self.bases:
      raise _CannotLift
    if isinstance(e, ir.Prim):
      return ops.prim(e.op, tuple(self.expr(a) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ops.cast(self.expr(e.arg), e.type)
    if isinstance(e, ir.RtCall):
      buf_slots = _STRIDED_BUF_RTCALLS.get(e.name)
      if buf_slots is not None:
        new_args = list(e.args)
        handled: set[int] = set()
        for bi in buf_slots:
          b, off, st = e.args[bi], e.args[bi + 1], e.args[bi + 2]
          if isinstance(b, ir.Var) and b.uid in self.bases:
            new_args[bi] = self.buffers[b.type.elt]
            new_args[bi + 1] = self.address(b, off)
            new_args[bi + 2] = ops.imul(self.expr(st), self.extent)
            handled.update((bi, bi + 1, bi + 2))
        for i, a in enumerate(e.args):
          if i not in handled:
            new_args[i] = self.expr(a)
        return ir.RtCall(e.name, tuple(new_args), e.type, e.pure)
      return ir.RtCall(e.name, tuple(self.expr(a) for a in e.args), e.type, e.pure)
    return super().expr(e)

  def _lower_private_scatter(self, s):
    if (
      not s.shape
      or len(s.shape) != len(s.index)
      or not s.updates
      or any(u.buf.uid not in self.bases for u in s.updates)
    ):
      raise _CannotLift
    dims = [self.expr(d) for d in s.shape]
    parent_sc = self.scopes.get(id(s.scope.parent), self.home)
    loop_scopes = []
    for _ in dims:
      sc = ir.Scope("loop", parent_sc if not loop_scopes else loop_scopes[-1])
      loop_scopes.append(sc)
    inner_scope = loop_scopes[-1]
    self.scopes[id(s.scope)] = inner_scope
    ivs = [self.var(iv) for iv in s.index]

    body = self.block(s.body)
    trailing_release = None
    if body and isinstance(body[-1], ir.ReleaseScope) and body[-1].scope is inner_scope:
      trailing_release = body.pop()

    stores = []
    shared_pos_v: ir.Var | None = None
    if any(u.target is None for u in s.updates):
      shared_pos_v = ir.Var("sc_idx", ops.I)
      stores.append(ir.Assign(shared_pos_v, self.expr(s.target)))

    def _u_pos(upd: ir.ScatterUpdate) -> ir.Var:
      if upd.target is None:
        assert shared_pos_v is not None
        return shared_pos_v
      pv = ir.Var("sc_idx", ops.I)
      stores.append(ir.Assign(pv, self.expr(upd.target)))
      return pv

    idx = 0
    while idx < len(s.updates):
      u = s.updates[idx]
      pos_u = _u_pos(u)
      if u.op == "fold":
        if u.fold is None:
          raise _CannotLift
        f = self.fold(u.fold)
        n_carries = len(f.carries)
        if n_carries == 0:
          elt = u.buf.type.elt
          dst = self.buffers[elt]
          addr_v = ir.Var("sc_addr", ops.I)
          rhs_v = ir.Var("sc_rhs", elt)
          stores.append(ir.Assign(addr_v, self.address(u.buf, pos_u)))
          fold_used = {
            x.uid
            for ex in (f.combined, *(e for st_f in ir.walk_stmts(f.combine) for e in ir.stmt_exprs(st_f)))
            for x in ir.walk_expr(ex)
            if isinstance(x, ir.Var)
          }
          ccl_map: dict[int, ir.Expr] = {f.b.uid: rhs_v}
          if f.a.uid in fold_used:
            cur_v = ir.Var("sc_cur", elt)
            stores.append(ir.Assign(cur_v, ir.Load(dst, addr_v)))
            ccl_map[f.a.uid] = cur_v
          stores.append(ir.Assign(rhs_v, ops.cast(self.expr(u.value), elt)))
          ccl = Cloner(ccl_map, home=inner_scope)
          stores.extend(ccl.block(f.combine))
          stores.append(ir.Store(dst, addr_v, ops.cast(ccl.expr(f.combined), elt)))
        else:
          grp_u = s.updates[idx : idx + 1 + n_carries]
          if len(grp_u) != 1 + n_carries:
            raise _CannotLift
          addr_vars = []
          cur_vars = []
          rhs_vars = []
          for k, uk in enumerate(grp_u):
            kelt = uk.buf.type.elt
            kdst = self.buffers[kelt]
            av = ir.Var(f"sc_addr_{k}", ops.I)
            cv = ir.Var(f"sc_cur_{k}", kelt)
            rv = ir.Var(f"sc_rhs_{k}", kelt)
            stores.append(ir.Assign(av, self.address(uk.buf, pos_u)))
            stores.append(ir.Assign(cv, ir.Load(kdst, av)))
            stores.append(ir.Assign(rv, ops.cast(self.expr(uk.value), kelt)))
            addr_vars.append(av)
            cur_vars.append(cv)
            rhs_vars.append(rv)
          ccl_map = {f.a.uid: cur_vars[0], f.b.uid: rhs_vars[0]}
          for k, ck in enumerate(f.carries):
            ccl_map[ck.a.uid] = cur_vars[k + 1]
            ccl_map[ck.b.uid] = rhs_vars[k + 1]
          ccl = Cloner(ccl_map, home=inner_scope)
          stores.extend(ccl.block(f.combine))
          comb_exprs = [f.combined, *(ck.combined for ck in f.carries)]
          nxt_vars = []
          for k, (ce, uk) in enumerate(zip(comb_exprs, grp_u, strict=True)):
            nv = ir.Var(f"sc_nxt_{k}", uk.buf.type.elt)
            stores.append(ir.Assign(nv, ops.cast(ccl.expr(ce), uk.buf.type.elt)))
            nxt_vars.append(nv)
          for uk, av, nv in zip(grp_u, addr_vars, nxt_vars, strict=True):
            stores.append(ir.Store(self.buffers[uk.buf.type.elt], av, nv))
        idx += 1 + n_carries
        continue
      if u.op == "fold_carry":
        raise _CannotLift
      elt = u.buf.type.elt
      dst = self.buffers[elt]
      addr_v = ir.Var("sc_addr", ops.I)
      val = ops.cast(self.expr(u.value), elt)
      stores.append(ir.Assign(addr_v, self.address(u.buf, pos_u)))
      if u.op == "assign":
        stores.append(ir.Store(dst, addr_v, val))
      elif u.op in ops.ALL_OPS:
        stores.append(ir.Store(dst, addr_v, ops.prim(u.op, (ir.Load(dst, addr_v), val), elt)))
      else:
        raise _CannotLift
      idx += 1

    if s.where is not None:
      body.append(ir.If(self.expr(s.where), stores, []))
    else:
      body.extend(stores)
    if trailing_release is not None or inner_scope.owned:
      body.append(trailing_release or ir.ReleaseScope(inner_scope))

    cur_body = body
    node = None
    for iv, dim, sc in reversed(list(zip(ivs, dims, loop_scopes, strict=True))):
      node = ir.ForRange(iv, ops.ZERO, dim, ops.ONE, cur_body, sc)
      cur_body = [node]
    return node

  def stmt(self, s):
    if isinstance(s, ir.Alloc):
      if not s.zero:
        return ir.Comment("lane-private workspace")
      i = ir.Var("clear", ops.I)
      fill = ir.Store(self.buffers[s.var.type.elt], self.address(s.var, i), ir.Const(0, s.var.type.elt))
      return ir.ForRange(i, ops.ZERO, self.expr(s.count), ops.ONE, [fill], ir.Scope("loop", self.home))
    if isinstance(s, ir.Assign) and isinstance(s.var.type, BufType):
      value = ops.ZERO if isinstance(s.value, ir.Null) else self.bases[s.value.uid]
      return ir.Assign(self.bases[s.var.uid], value)
    if isinstance(s, (ir.Incref, ir.Release)):
      v = s.buf if isinstance(s, ir.Incref) else s.var
      if v.uid not in self.bases:
        raise _CannotLift
      return ir.Comment("workspace lifetime belongs to the outer tile")
    if isinstance(s, ir.Store) and s.buf.uid in self.bases:
      return ir.Store(self.buffers[s.buf.type.elt], self.address(s.buf, s.index), self.expr(s.value), s.atomic)
    if isinstance(s, ir.IndexScatter):
      return self._lower_private_scatter(s)
    if isinstance(s, (ir.IndexScan, ir.IndexTile, ir.IndexExpand, ir.IndexFilter, ir.IndexWavefront, ir.ParLoop)):
      raise _CannotLift
    return super().stmt(s)


def lift_private_storage(m, owner, budget, outside, shape_vars, info=None):
  """Preserve run-time array swaps as scalar offset assignments within each lane."""
  if len(m.index) != 1:
    return None
  try:
    allocs, static_sizes, uniform_sizes, aliases = _layout(m, shape_vars)
    private = allocs.keys() | aliases.keys()
    if defined(m.body).keys() & outside:
      return None
    # Retain caller-owned references whenever their lifetime is observable.
    if any(
      v.uid not in private for s in ir.walk_stmts(m.body) if isinstance(s, ir.ReleaseScope) for v in s.scope.owned
    ):
      return None
    pre_reduce, runtime_sizes = _build_prepass(m, owner, allocs, static_sizes, uniform_sizes, private, info)
    sizes = {}
    for uid in allocs:
      if uid in uniform_sizes:
        sizes[uid] = uniform_sizes[uid]
      elif uid in runtime_sizes:
        sizes[uid] = runtime_sizes[uid]
      elif static_sizes[uid] is not None:
        sizes[uid] = static_sizes[uid]
      else:
        raise _CannotLift
    preamble = []
    if pre_reduce is not None:
      preamble.append(pre_reduce)
    tile, start, extent, lane = (ir.Var(n, ops.I) for n in ("workspace_tile", "origin", "extent", "lane"))
    scope = ir.Scope("loop", owner)
    map_scope = ir.Scope("map", scope)
    totals, buffers, bases = {}, {}, {}
    for uid, var in allocs.items():
      elt = var.type.elt
      base = totals.get(elt, ops.ZERO)
      if not ir.is_trivial(base):
        base_var = ir.Var("workspace_base", ops.I)
        preamble.append(ir.Assign(base_var, base))
        base = base_var
      bases[uid] = base
      totals[elt] = ops.iadd(base, sizes[uid])
      if elt not in buffers:
        buffers[elt] = ir.Var("scratch", BufType(elt))
    for elt, total in list(totals.items()):
      if not ir.is_trivial(total):
        total_var = ir.Var("workspace_stride", ops.I)
        preamble.append(ir.Assign(total_var, total))
        totals[elt] = total_var
    for uid in aliases:
      bases[uid] = ir.Var("scratch_offset", ops.I)
    cl = _ScratchCloner({m.index[0].uid: ops.iadd(start, lane)}, map_scope, buffers, bases, extent, lane)
    cl.scopes[id(m.scope)] = map_scope
    body = cl.block(m.body)
    footprint = ops.ZERO
    tile_body = [ir.Assign(extent, ops.imin(tile, ops.isub(m.shape[0], start)))]
    for elt, total in totals.items():
      footprint = ops.iadd(footprint, ops.imul(total, ir.Const(max(1, elt.bits // 8), ops.I)))
      tile_body.append(ir.Alloc(buffers[elt], ops.imul(total, extent)))
      scope.owned.append(buffers[elt])
    tile_body.extend(
      (ir.IndexMap((extent,), (lane,), body, map_scope, parallel=True, loc=m.loc), ir.ReleaseScope(scope))
    )
    step = ops.imax(ops.ONE, ops.idiv(ir.Const(budget, ops.I), ops.imax(ops.ONE, footprint)))
    return [*preamble, ir.Assign(tile, step), ir.ForRange(start, ops.ZERO, m.shape[0], tile, tile_body, scope)]
  except _CannotLift:
    return None
