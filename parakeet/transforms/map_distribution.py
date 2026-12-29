"""Distribute independent rectangular maps across their inner array operations.

A lane-private buffer of length K acquires a leading map dimension. Lane i's
element j is then element i*K+j of the virtual batched buffer. A reduction
result crossing a phase boundary is the scalar (K=1) case of the same rule.
The resulting ordinary maps can be flattened, fused and tiled by existing passes.
"""

from __future__ import annotations

from copy import deepcopy

from ..ndtypes import BufType
from ..syntax import ir, ops
from ..syntax.clone import Cloner, defined, subst_expr
from .analysis import BufferInfo, IndexFacts
from .fusion import combine_nested_map
from .lowering import row_major_index


class _Lane(Cloner):
  def __init__(self, subst, views, lane, scope):
    super().__init__(subst, home=scope)
    self.views = views
    self.lane = lane

  def scope(self, old):
    scope = self.scopes.get(id(old))
    if scope is None:
      parent = self.scopes.get(id(old.parent), self.home)
      scope = self.scopes[id(old)] = ir.Scope(old.kind, parent)
      scope.owned = [self.var(v) for v in old.owned]
    return scope

  def offset(self, buf, index):
    if buf.uid in self.views:
      return ops.iadd(ops.imul(self.lane, self.views[buf.uid]), index)
    return index

  def expr(self, e):
    if isinstance(e, ir.Load):
      return ir.Load(e.buf, self.offset(e.buf, self.expr(e.index)))
    if isinstance(e, ir.Prim):
      return ops.prim(e.op, tuple(self.expr(a) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ops.cast(self.expr(e.arg), e.type)
    return super().expr(e)

  def stmt(self, s):
    if isinstance(s, ir.Store):
      return ir.Store(s.buf, self.offset(s.buf, self.expr(s.index)), self.expr(s.value), s.atomic)
    return super().stmt(s)


def _uniform(e, local):
  return not any(
    isinstance(x, (ir.Load, ir.RtCall)) or isinstance(x, ir.Var) and x.uid in local for x in ir.walk_expr(e)
  )


def _distribute(m, owner, info, promoted, *, tile=None):
  if m.ordered or m.warp_reduce or not m.scope.owned:
    return None
  owned = {v.uid for v in m.scope.owned}
  allocs = {s.var.uid for s in m.body if isinstance(s, ir.Alloc)}
  if owned != allocs or owned & info.escapes:
    return None
  # Only distribute rectangular, single-assignment array code. An unordered
  # IndexMap already guarantees disjoint writes between outer lanes.
  assigned = set()
  for s in ir.walk_stmts(m.body):
    if isinstance(s, ir.Alloc) and s.var.uid not in owned:
      return None
    if isinstance(s, ir.Assign):
      if s.var.uid in assigned:
        return None
      assigned.add(s.var.uid)
    if not isinstance(
      s, (ir.IndexMap, ir.IndexReduce, ir.Assign, ir.Alloc, ir.Store, ir.Check, ir.If, ir.ReleaseScope, ir.Comment)
    ):
      return None
    if isinstance(s, ir.Store) and (
      s.atomic or s.buf.uid not in info.local_allocs or info.store_counts.get(s.buf.uid) != 1
    ):
      return None
    if isinstance(s, ir.Assign) and isinstance(s.var.type, BufType):
      return None
    if isinstance(s, ir.IndexMap) and (s.ordered or s.warp_reduce):
      return None
    if any(isinstance(x, ir.RtCall) for e in ir.stmt_exprs(s) for x in ir.walk_expr(e)):
      return None

  out, allocated = [], []
  local = set(defined(m.body)) | {v.uid for v in m.index}
  shape = m.shape if tile is None else (tile[1],)
  size = ops.iprod(shape)
  lane = row_major_index(m.index, m.shape) if tile is None else ir.Var("workspace_lane", ops.I)
  if tile is not None:
    local.add(lane.uid)
  empty = ops.cmp("eq", size, ops.ZERO)
  values, views = {}, {}
  hidden = set()
  for s in m.body:
    # Keep nested loop definitions local. Named phase outputs cross the
    # boundary through one value per lane.
    if hidden and any(
      isinstance(v, ir.Var) and v.uid in hidden
      for t in ir.walk_stmts([s])
      for e in ir.stmt_exprs(t)
      for v in ir.walk_expr(e)
    ):
      return None
    scope = ir.Scope("map", owner)
    c = _Lane(values, views, lane, scope)
    if isinstance(s, ir.Assign):
      e = c.expr(s.value)
      # Hoist only total shape/address arithmetic, including on empty domains.
      total_integer = s.var.type.is_int and not any(
        isinstance(x, (ir.Load, ir.RtCall))
        or isinstance(x, ir.Prim)
        and x.op not in {"mul", "add", "sub", "select", "min", "max", "eq", "lt", "le", "gt", "ge"}
        for x in ir.walk_expr(e)
      )
      if total_integer:
        if _uniform(e, local):
          out.append(ir.Assign(s.var, e))
          local.discard(s.var.uid)
        else:
          values[s.var.uid] = e
        continue
    elif isinstance(s, ir.Alloc):
      count = c.expr(s.count)
      if not _uniform(count, local) or s.stack:
        return None
      views[s.var.uid] = count
      allocated.append(s.var)
      out.append(ir.Alloc(s.var, ops.imul(size, count), s.zero))
      continue
    elif isinstance(s, (ir.Check, ir.If)):
      # A shape check inside a zero-trip domain must stay dormant.
      def checks(stmt, guard):
        if isinstance(stmt, ir.If) and not stmt.orelse:
          cond = c.expr(stmt.cond)
          return _uniform(cond, local) and all(checks(t, ops.lor(guard, ops.lnot(cond))) for t in stmt.then)
        if not isinstance(stmt, ir.Check):
          return False
        cond = c.expr(stmt.cond)
        args = tuple(c.expr(a) for a in stmt.args)
        if not all(_uniform(e, local) for e in (cond, *args)):
          return False
        out.append(ir.Check(ops.lor(guard, cond), stmt.err, args))
        return True

      checkpoint = len(out)
      if checks(s, empty):
        if isinstance(s, ir.Check):
          cond = c.expr(s.cond)
          if isinstance(cond, ir.Prim) and cond.op == "eq":
            left, right = cond.args
            if isinstance(left, ir.Var) and isinstance(right, ir.Var) and left.type is right.type and left.type.is_int:
              values[right.uid] = left
        continue
      # Checks depending on lane data stay inside the distributed phase.
      del out[checkpoint:]
      if not all(isinstance(t, (ir.If, ir.Check, ir.Comment)) for t in ir.walk_stmts([s])):
        return None
    if isinstance(s, (ir.Assign, ir.Check, ir.If, ir.IndexReduce, ir.IndexMap, ir.Store)):
      index = tuple(ir.Var("lane", v.type) for v in m.index)
      indices = {old.uid: new for old, new in zip(m.index, index)}
      if tile is not None:
        indices = {m.index[0].uid: ops.iadd(tile[0], index[0]), lane.uid: index[0]}
      c.m.update(indices)
      c.lane = c.expr(lane)
      c.m.update((uid, subst_expr(value, indices)) for uid, value in values.items())
      body = [c.stmt(s)]
      hidden.update(defined([s]))
      outputs = [s.var] if isinstance(s, ir.Assign) else []
      if isinstance(s, ir.IndexReduce):
        for fold in s.folds:
          if fold.empty is not None:
            extent = c.expr(ops.iprod(s.shape))
            if not _uniform(extent, local):
              return None
            out.append(ir.Check(ops.lor(empty, ops.cmp("gt", extent, ops.ZERO)), fold.empty))
          outputs.extend((fold.result, *(cy.result for cy in fold.carries)))
      for v in outputs:
        buf = ir.Var("batch", BufType(v.type.strong))
        out.append(ir.Alloc(buf, size))
        allocated.append(buf)
        body.append(ir.Store(buf, c.lane, c.expr(v)))
        values[v.uid] = ir.Load(buf, lane)
        hidden.discard(v.uid)
      lifted = ir.IndexMap(shape, index, body, scope, parallel=m.parallel, loc=m.loc)
      out.append(combine_nested_map(lifted, IndexFacts()) or lifted)
    elif not (isinstance(s, ir.Comment) or isinstance(s, ir.ReleaseScope) and s.scope is m.scope):
      return None
  promoted.update(allocs)
  owner.owned.extend(allocated)
  return out


def _workspace_layout(m):
  """External expressions for private lengths and an upper bound on bytes per lane."""
  if len(m.shape) != 1 or not m.scope.owned:
    return None
  local = set(defined(m.body)) | {v.uid for v in m.index}
  defs = {}
  sizes = {}
  bytes_per_lane = ops.ZERO
  for s in m.body:
    if isinstance(s, ir.Assign) and not isinstance(s.var.type, BufType) and s.var.type.is_int:
      expr = subst_expr(s.value, defs)
      if _uniform(expr, local) and all(
        not isinstance(v, ir.Prim)
        or v.op in {"mul", "add", "sub", "select", "min", "max", "eq", "lt", "le", "gt", "ge"}
        for v in ir.walk_expr(expr)
      ):
        defs[s.var.uid] = expr
      else:
        defs.pop(s.var.uid, None)
    else:
      for inner in ir.sub_blocks(s):
        for uid in defined(inner):
          defs.pop(uid, None)
    # Budget all possible phase-boundary scalars. Some integer addresses
    # will fold away, so this is a conservative upper bound.
    if isinstance(s, ir.Assign) and not isinstance(s.var.type, BufType):
      bytes_per_lane = ops.iadd(bytes_per_lane, ir.Const(max(1, s.var.type.bits // 8), ops.I))
    if isinstance(s, ir.IndexReduce):
      for f in s.folds:
        for result in (f.result, *(c.result for c in f.carries)):
          bytes_per_lane = ops.iadd(bytes_per_lane, ir.Const(max(1, result.type.bits // 8), ops.I))
    if isinstance(s, ir.Alloc):
      count = subst_expr(s.count, defs)
      if not _uniform(count, local):
        return None
      sizes[s.var.uid] = count
      itemsize = max(1, s.var.type.elt.bits // 8)
      bytes_per_lane = ops.iadd(bytes_per_lane, ops.imul(count, ir.Const(itemsize, ops.I)))
  return sizes, bytes_per_lane


class _Interleaved(_Lane):
  def __init__(self, index, origin, lane, extent, sizes, scope):
    super().__init__({index.uid: ops.iadd(origin, lane)}, sizes, lane, scope)
    self.extent = extent

  def offset(self, buf, index):
    if buf.uid in self.views:
      return ops.iadd(ops.imul(index, self.extent), self.lane)
    return index


def _private_lane_body(m, scope, origin, extent, sizes, info):
  """Retain the original lane program while giving each lane disjoint storage."""
  owned = {v.uid for v in m.scope.owned}
  if owned != sizes.keys() or owned & info.escapes:
    return None
  if len(sizes) != sum(isinstance(s, ir.Alloc) for s in m.body):
    return None
  allowed = (
    ir.Assign,
    ir.Alloc,
    ir.Store,
    ir.Check,
    ir.Comment,
    ir.If,
    ir.ForRange,
    ir.While,
    ir.IndexMap,
    ir.IndexReduce,
    ir.ReleaseScope,
  )
  for s in ir.walk_stmts(m.body):
    if not isinstance(s, allowed) or isinstance(s, ir.Alloc) and s.var.uid not in sizes:
      return None
    if isinstance(s, ir.Assign) and isinstance(s.var.type, BufType):
      return None
    exprs = (s.index, s.value) if isinstance(s, ir.Store) else ir.stmt_exprs(s)
    pending = list(exprs)
    while pending:
      expr = pending.pop()
      if isinstance(expr, ir.RtCall) or isinstance(expr, ir.Var) and expr.uid in owned:
        return None
      pending.extend((expr.index,) if isinstance(expr, ir.Load) else ir.children(expr))
  lane = ir.Var("workspace_lane", ops.I)
  lane_scope = ir.Scope("map", scope)
  cloner = _Interleaved(m.index[0], origin, lane, extent, sizes, lane_scope)
  cloner.scopes[id(m.scope)] = lane_scope
  # A lane-private Alloc is evaluated at most once per lane. Moving it before
  # the map also preserves initialization because every lane has its own slice.
  allocs = [s for s in m.body if isinstance(s, ir.Alloc)]
  body = [ir.Alloc(s.var, ops.imul(extent, sizes[s.var.uid]), s.zero) for s in allocs]
  scope.owned.extend(s.var for s in allocs)
  serial = [cloner.stmt(s) for s in m.body if not isinstance(s, ir.Alloc)]
  body.append(ir.IndexMap((extent,), (lane,), serial, lane_scope, parallel=m.parallel, loc=m.loc))
  return body


def _bounded_distribution(m, owner, info, promoted, budget, *, private=False):
  layout = _workspace_layout(m)
  if layout is None:
    return None
  sizes, bytes_per_lane = layout
  tilesize = ir.Var("workspace_tile", ops.I)
  origin = ir.Var("workspace_origin", ops.I)
  extent = ir.Var("workspace_extent", ops.I)
  scope = ir.Scope("loop", owner)
  if private:
    body = _private_lane_body(m, scope, origin, extent, sizes, info)
  else:
    body = _distribute(m, scope, info, promoted, tile=(origin, extent))
  if body is None:
    return None
  step = ops.imax(ops.ONE, ops.idiv(ir.Const(budget, ops.I), ops.imax(bytes_per_lane, ops.ONE)))
  body.insert(0, ir.Assign(extent, ops.imin(tilesize, ops.isub(m.shape[0], origin))))
  body.append(ir.ReleaseScope(scope))
  return [ir.Assign(tilesize, step), ir.ForRange(origin, ops.ZERO, m.shape[0], tilesize, body, scope)]


def _try_block_resident(m: ir.IndexMap, owner: ir.Scope, info: BufferInfo) -> tuple[ir.Expr, ir.IndexMap] | None:
  """Attempt to build a 1-CTA-per-lane SMEM-resident cooperative ``IndexMap`` for ``m``.

  Returns ``(smem_bytes_expr, coop_map)`` when ``m`` is a 1-D parallel map whose
  lane-private ``Alloc``s are uniform and safe to promote into CTA ``__shared__``
  memory, else ``None``.
  """
  from ..backends.kernel_lower_coop import find_wavefront_extra_bufs

  layout = _workspace_layout(m)
  if layout is None:
    return None
  sizes, _ = layout
  owned = {v.uid for v in m.scope.owned}
  if owned != sizes.keys() or owned & info.escapes:
    return None
  allocs = [s for s in m.body if isinstance(s, ir.Alloc)]
  if len(sizes) != len(allocs) or not allocs:
    return None
  allowed = (
    ir.Assign,
    ir.Alloc,
    ir.Store,
    ir.Check,
    ir.Comment,
    ir.If,
    ir.ForRange,
    ir.While,
    ir.IndexMap,
    ir.ReleaseScope,
  )
  has_inner_loop = False
  has_inner_map = False
  for s in ir.walk_stmts(m.body):
    if not isinstance(s, allowed) or (isinstance(s, ir.Alloc) and s.var.uid not in sizes):
      return None
    if isinstance(s, ir.Assign) and isinstance(s.var.type, BufType):
      return None
    if isinstance(s, (ir.ForRange, ir.While)):
      has_inner_loop = True
    elif isinstance(s, ir.IndexMap):
      has_inner_map = True
      if s.ordered or s.scope.owned:
        return None
    exprs = (s.index, s.value) if isinstance(s, ir.Store) else ir.stmt_exprs(s)
    pending = list(exprs)
    while pending:
      expr = pending.pop()
      if isinstance(expr, ir.RtCall) or (isinstance(expr, ir.Var) and expr.uid in owned):
        return None
      pending.extend((expr.index,) if isinstance(expr, ir.Load) else ir.children(expr))
  if not (has_inner_loop or has_inner_map):
    return None

  # Clone a fresh copy for the BlockResidentPlan body (separate var UIDs from host fallback)
  cl_br = Cloner(home=owner)
  br_lane = cl_br.var(m.index[0])
  br_allocs: list[tuple[ir.Var, ir.Expr, bool]] = []
  smem_uids: set[int] = set()
  alloc_counts: dict[int, ir.Expr] = {}
  for a in allocs:
    bv = cl_br.var(a.var)
    cnt = sizes[a.var.uid]
    br_allocs.append((bv, cnt, a.zero))
    smem_uids.add(bv.uid)
    alloc_counts[bv.uid] = cnt
  br_body = [
    cl_br.stmt(s)
    for s in m.body
    if not isinstance(s, (ir.Alloc, ir.ReleaseScope)) and not (isinstance(s, ir.Release) and s.var.uid in owned)
  ]
  wf_extra = find_wavefront_extra_bufs(br_body, smem_uids, alloc_counts)

  def _aligned8(cnt: ir.Expr, itemsize: int) -> ir.Expr:
    raw = ops.imul(ops.imax(cnt, ops.ZERO), ir.Const(itemsize, ops.I))
    return ops.imul(ops.idiv(ops.iadd(raw, ir.Const(7, ops.I)), ir.Const(8, ops.I)), ir.Const(8, ops.I))

  smem_bytes: ir.Expr = ops.ZERO
  for bv, cnt, _z in br_allocs:
    smem_bytes = ops.iadd(smem_bytes, _aligned8(cnt, max(1, bv.type.elt.bits // 8)))
  for elt, cnt in wf_extra:
    smem_bytes = ops.iadd(smem_bytes, _aligned8(cnt, max(1, elt.bits // 8)))

  threads = 128 if wf_extra else 32
  br_plan = ir.BlockResidentPlan(
    n_lanes=m.shape[0],
    lane_var=br_lane,
    allocs=tuple(br_allocs),
    body=br_body,
    threads=threads,
    smem_budget=32768,
    wavefront_extra_bufs=tuple(wf_extra),
  )

  # Clone m for the host-fallback body of the block-resident IndexMap
  cl_fb = Cloner(home=owner)
  fb_idx = tuple(cl_fb.var(v) for v in m.index)
  fb_scope = cl_fb.scope(m.scope)
  fb_body = cl_fb.block(m.body)
  br_map = ir.IndexMap(
    m.shape,
    fb_idx,
    fb_body,
    fb_scope,
    ordered=False,
    parallel=True,
    loc=m.loc,
    block_resident=br_plan,
  )
  return smem_bytes, br_map


def private_workspace(fn, options, ctx=None):
  if not options.tiling or not getattr(options.target, "is_gpu", False):
    return
  info = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
  budget = max(options.target.tile_bytes, options.target.l2_bytes)
  is_cuda = getattr(options.target, "kind", None) == "cuda"
  changed = False

  def visit(block, owner):
    nonlocal changed
    result = []
    for s in block:
      if isinstance(s, ir.IndexMap) and not s.ordered and s.parallel and s.scope.owned:
        br_res = _try_block_resident(s, owner, info) if is_cuda else None
        tiled = _bounded_distribution(s, owner, info, set(), budget, private=True)
        if tiled is None:
          from .private_storage import lift_private_storage

          inside = {id(node) for node in ir.walk_stmts([s])}
          outside = set()
          for st in ir.walk_stmts(fn.body):
            if id(st) not in inside:
              outside.update(v.uid for v in ir.stmt_defs(st))
              outside.update(v.uid for e in ir.stmt_exprs(st) for v in ir.walk_expr(e) if isinstance(v, ir.Var))
          for param in fn.params:
            bindings = (
              (param.buf, param.offset, *param.shape, *(param.strides or ()))
              if isinstance(param, ir.ArrayParam)
              else (param,)
            )
            outside.update(v.uid for v in bindings if isinstance(v, ir.Var))
          for res in fn.results:
            fields = (res.buf, res.offset, *res.shape, *res.strides) if isinstance(res, ir.ArrayResult) else (res,)
            outside.update(v.uid for e in fields for v in ir.walk_expr(e) if isinstance(v, ir.Var))
          shape_vars = {d.uid for p in fn.params if isinstance(p, ir.ArrayParam) for d in p.shape}
          tiled = lift_private_storage(s, owner, budget, outside, shape_vars, info=info)
        if tiled is not None:
          if br_res is not None:
            smem_bytes, br_map = br_res
            result.append(ir.If(ops.cmp("le", smem_bytes, ir.Const(32768, ops.I)), [br_map], tiled))
          else:
            result.extend(tiled)
          changed = True
          continue
      # An enclosing map already binds GPU lanes; inner host launches would
      # violate the device hull. Only hoist at a host-controlled boundary.
      if not isinstance(s, (ir.IndexMap, ir.IndexReduce)):
        for sub in ir.sub_blocks(s):
          visit(sub, getattr(s, "scope", owner))
      result.append(s)
    block[:] = result

  visit(fn.body, fn.scope)
  if changed and ctx is not None:
    ctx.notify_block_changed()


def _expand(fn, bounded=frozenset(), budget=0, binfo=None):
  info = BufferInfo.analyze(fn) if binfo is None else binfo
  promoted = set()

  def run(block, owner):
    result = []
    for s in block:
      for sub in ir.sub_blocks(s):
        run(sub, getattr(s, "scope", owner))
      expanded = None
      if isinstance(s, ir.IndexMap):
        if any(v.uid in bounded for v in s.scope.owned):
          expanded = _bounded_distribution(s, owner, info, promoted, budget)
        else:
          expanded = _distribute(s, owner, info, promoted)
      result.extend(expanded if expanded is not None else [s])
    block[:] = result

  run(fn.body, fn.scope)
  return promoted


_DISTRIBUTABLE_STMTS = (
  ir.IndexMap,
  ir.IndexReduce,
  ir.Assign,
  ir.Alloc,
  ir.Store,
  ir.Check,
  ir.If,
  ir.ReleaseScope,
  ir.Comment,
)


def _may_distribute(m: ir.IndexMap) -> bool:
  return bool(m.scope.owned) and not m.ordered and all(isinstance(t, _DISTRIBUTABLE_STMTS) for t in m.body)


def distribute_maps(fn, options, fusion_passes, ctx=None):
  if not options.fusion:
    return
  is_gpu = bool(getattr(options.target, "is_gpu", False))
  if not any(isinstance(s, ir.IndexMap) and _may_distribute(s) for s in ir.walk_stmts(fn.body)):
    return

  # Trial fusion identifies private arrays that would grow with the full
  # outer domain. On GPU, strip-mine surviving owners so only a bounded tile is
  # live. On CPU, commit distribution only when fusion eliminates every promoted
  # temporary (e.g. par.map(row_loss, h, targets) -> fused Cut Cross-Entropy),
  # guaranteeing zero extra heap memory while unlocking monoidal/tiled kernels.
  trial = deepcopy(fn)
  promoted = _expand(trial)
  if not promoted:
    return
  for name, transform in fusion_passes:
    if name not in options.skip:
      transform(trial, options)
  facts = IndexFacts.from_function(trial)
  outputs = [ops.iprod(r.shape) for r in trial.results if isinstance(r, ir.ArrayResult)]
  surviving = {
    stmt.var.uid
    for stmt in ir.walk_stmts(trial.body)
    if isinstance(stmt, ir.Alloc)
    and stmt.var.uid in promoted
    and not any(facts.same_expr(stmt.count, size) for size in outputs)
  }
  binfo = ctx.buffer_info if ctx is not None else None
  if not is_gpu:
    if surviving:
      return
    if _expand(fn, binfo=binfo) and ctx is not None:
      ctx.notify_block_changed()
    return
  if _expand(fn, surviving, max(options.target.tile_bytes, options.target.l2_bytes), binfo=binfo) and ctx is not None:
    ctx.notify_block_changed()
