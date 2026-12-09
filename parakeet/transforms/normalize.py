"""Pre-fusion operator normalization passes.

Runs right after dead-code elimination so every downstream pass (fusion,
reduction interchange, tiling, and GPU shared-memory extraction) sees clean,
canonical operator statements:

* :func:`hoist_invariant_checks`: lifts loop-invariant ``Check`` statements
  out of ``IndexMap`` / ``IndexReduce`` / ``IndexFilter`` bodies, guarded by
  ``if prod(shape) > 0`` to preserve exact empty-array exception semantics.
* :func:`squeeze_unit_map`: drops ``Const(1)`` axes from ``IndexMap`` (turning
  ``keepdims=True`` ``(M, 1)`` maps into ``(M,)`` so they fuse cleanly).
* :func:`split_invariant_map`: hoists inner ``IndexReduce``s out of any
  ``IndexMap`` axes they do not depend on (leading, middle, or trailing),
  eliminating ``O(M * N^2)`` / ``O(M^2 * N)`` redundant recomputation in
  ``softmax``, ``layer_norm``, and column variance.
"""

from __future__ import annotations

from ..syntax import ir, ops
from ..syntax.clone import Cloner, defined, subst_expr
from ..syntax.ir import (
  Assign,
  Check,
  Const,
  Expr,
  If,
  IndexFilter,
  IndexMap,
  IndexReduce,
  IndexScatter,
  Load,
  Scope,
  Var,
)
from ..syntax.ops import ONE, ZERO, cast, cmp, iadd, imax, imul, iprod
from .analysis import BufferInfo, IndexFacts, buffer_accesses, is_pure_expr
from .simplify import drop_buffers


def _ekey(e: Expr):
  if isinstance(e, Var):
    return ("v", e.uid)
  if isinstance(e, Const):
    return ("c", e.type, type(e.value), e.value)
  if isinstance(e, ir.Prim):
    return ("p", e.op, e.type, tuple(_ekey(a) for a in e.args))
  if isinstance(e, ir.Cast):
    return ("t", e.type, _ekey(e.arg))
  if isinstance(e, Load):
    return ("l", e.buf.uid, _ekey(e.index))
  if isinstance(e, ir.RtCall):
    return ("r", e.name, e.pure, e.type, tuple(_ekey(a) for a in e.args))
  return ("o", id(e))


def _resolve_loop_idx(e: Expr, local_defs: dict[int, Expr], bound_dims: dict[int, Expr]) -> tuple[Var, Expr] | None:
  """Follow straight-line pure assignments and lossless integer casts to a loop index var."""
  seen: set[int] = set()
  cur = e
  while True:
    if isinstance(cur, ir.Cast):
      if cur.type.kind in ("i", "u") and cur.arg.type.kind in ("i", "u") and cur.type.bits >= cur.arg.type.bits:
        cur = cur.arg
        continue
      return None
    if isinstance(cur, Var):
      if cur.uid in bound_dims:
        return cur, bound_dims[cur.uid]
      if cur.uid in local_defs and cur.uid not in seen:
        seen.add(cur.uid)
        cur = local_defs[cur.uid]
        continue
    return None


def _try_lift_check(
  chk: Check,
  local_defs: dict[int, Expr],
  bound_dims: dict[int, Expr],
  inner_defs: set[int],
  facts: IndexFacts,
) -> tuple[bool, Check | None]:
  """Try to eliminate or hoist ``chk`` out of an operator loop.

  Returns ``(ok, hoisted_or_None)`` where ``(True, None)`` means ``chk`` is
  provably implied by the loop bounds and can be dropped, ``(True, new_chk)``
  means ``new_chk`` is an equivalent loop-invariant check (valid when
  ``prod(shape) > 0``), and ``(False, None)`` means ``chk`` cannot be lifted.
  """
  if not (is_pure_expr(chk.cond) and all(is_pure_expr(a) for a in chk.args)):
    return False, None

  # 1. Directly loop-invariant check
  cond = facts.lift_outside(chk.cond, inner_defs)
  args = [facts.lift_outside(a, inner_defs) for a in chk.args]
  if cond is not None and all(a is not None for a in args):
    return True, Check(cond, chk.err, tuple(args))  # type: ignore[arg-type]

  # 2. Loop-index bounds check: (v >= 0), (v < bound), or (v >= 0 and v < bound)
  c = _inline_pure_expr(chk.cond, local_defs)

  def _lift_atom(atom: Expr) -> tuple[bool, Expr | None, dict[int, Expr]]:
    if isinstance(atom, ir.Prim) and atom.op == "ge" and len(atom.args) == 2:
      idx_info = _resolve_loop_idx(atom.args[0], local_defs, bound_dims)
      if idx_info is not None and isinstance(atom.args[1], Const) and atom.args[1].value == 0:
        return True, None, {}
    if isinstance(atom, ir.Prim) and atom.op == "lt" and len(atom.args) == 2:
      idx_info = _resolve_loop_idx(atom.args[0], local_defs, bound_dims)
      if idx_info is not None:
        idx_var, dim = idx_info
        bound_ext = facts.lift_outside(atom.args[1], inner_defs)
        if bound_ext is not None:
          if facts.same_expr(dim, bound_ext):
            return True, None, {}
          # forall v in [0, dim): v < bound  <=>  dim <= bound (when dim > 0)
          # First failing index is max(0, bound)
          return True, cmp("le", dim, bound_ext), {idx_var.uid: imax(ZERO, bound_ext)}
    return False, None, {}

  conjuncts = list(c.args) if (isinstance(c, ir.Prim) and c.op == "and" and len(c.args) == 2) else [c]
  lifted_conds: list[Expr] = []
  arg_repl: dict[int, Expr] = {}
  for conj in conjuncts:
    ok, lc, repl = _lift_atom(conj)
    if not ok:
      return False, None
    if lc is not None:
      lifted_conds.append(lc)
    arg_repl.update(repl)

  if not lifted_conds:
    return True, None  # Provably always satisfied inside the loop!

  new_cond = lifted_conds[0]
  for extra in lifted_conds[1:]:
    new_cond = ir.Prim("and", (new_cond, extra), new_cond.type)

  new_args: list[Expr] = []
  for a in chk.args:
    lifted_a = facts.lift_outside(a, inner_defs)
    if lifted_a is not None:
      new_args.append(lifted_a)
      continue
    idx_info = _resolve_loop_idx(a, local_defs, bound_dims)
    if idx_info is not None and idx_info[0].uid in arg_repl:
      new_args.append(arg_repl[idx_info[0].uid])
      continue
    return False, None
  return True, Check(new_cond, chk.err, tuple(new_args))


def _try_lift_check_stmt(
  st: ir.Stmt,
  local_defs: dict[int, Expr],
  bound_dims: dict[int, Expr],
  inner_defs: set[int],
  facts: IndexFacts,
) -> tuple[bool, ir.Stmt | None]:
  """Recursively lift a ``Check`` or pure check-only ``If`` statement out of an operator loop."""
  if isinstance(st, Check):
    return _try_lift_check(st, local_defs, bound_dims, inner_defs, facts)
  if isinstance(st, If) and not st.orelse and st.then and is_pure_expr(st.cond):
    inv_cond = facts.lift_outside(st.cond, inner_defs)
    if inv_cond is None:
      return False, None
    lifted_inner: list[ir.Stmt] = []
    for sub in st.then:
      ok, new_sub = _try_lift_check_stmt(sub, local_defs, bound_dims, inner_defs, facts)
      if not ok:
        return False, None
      if new_sub is not None:
        lifted_inner.append(new_sub)
    if not lifted_inner:
      return True, None
    return True, If(inv_cond, lifted_inner, [])
  return False, None


def hoist_checks_from_op(
  s: IndexMap | IndexReduce | IndexFilter | IndexScatter, facts: IndexFacts
) -> tuple[list[ir.Stmt], bool]:
  """Lift loop-invariant and loop-bound-implied :class:`Check` statements from the leading
  straight-line prefix of ``s`` before ``s``, guarded by ``if prod(shape) > 0``."""
  if isinstance(s, IndexMap):
    if s.ordered:
      return [s], False
    shape = s.shape
    index = s.index
    body = s.body
  elif isinstance(s, IndexReduce):
    if s.where is not None:
      return [s], False
    shape = s.shape
    index = s.index
    body = s.body
  elif isinstance(s, IndexFilter):
    shape = (s.n,)
    index = (s.index,)
    body = s.body
  elif isinstance(s, IndexScatter):
    shape = s.shape
    index = s.index
    body = s.body
  else:
    return [s], False

  bound_dims = {v.uid: d for v, d in zip(index, shape, strict=True)}
  bound = set(bound_dims)
  inner_defs = set(defined(body)) | bound
  local_defs: dict[int, Expr] = {}
  hoisted: list[ir.Stmt] = []
  kept: list[ir.Stmt] = []
  can_hoist = True
  modified = False
  for t in body:
    if can_hoist and isinstance(t, (Check, If)):
      ok, new_st = _try_lift_check_stmt(t, local_defs, bound_dims, inner_defs, facts)
      if ok:
        if new_st is not None:
          hoisted.append(new_st)
        modified = True
        continue
      # A non-hoistable Check or general If may raise/branch earlier: do not hoist later checks past it
      can_hoist = False
    elif isinstance(t, (ir.Store, ir.ForRange, ir.While, ir.ParLoop, *ir.OPERATORS)):
      can_hoist = False
    elif isinstance(t, Assign):
      if not is_pure_expr(t.value):
        can_hoist = False
      else:
        local_defs[t.var.uid] = t.value
    kept.append(t)

  if not modified:
    return [s], False

  body[:] = kept
  if not hoisted:
    return [s], True
  # Only run hoisted checks when the operator actually has >= 1 iteration
  if all(isinstance(d, Const) and d.value > 0 for d in shape):
    return [*hoisted, s], True
  total = iprod(shape)
  return [If(cmp("gt", total, ZERO), list(hoisted), []), s], True


def squeeze_unit_reduce(s: IndexReduce) -> IndexReduce | None:
  """Drop ``Const(1)`` axes from a multi-axis ``IndexReduce`` by substituting ``0``."""
  if s.where is not None or len(s.shape) < 2 or not any(isinstance(d, Const) and d.value == 1 for d in s.shape):
    return None
  kept_shape: list[Expr] = []
  kept_index: list[Var] = []
  subst: dict[int, Expr] = {}
  for d, v in zip(s.shape, s.index):
    if isinstance(d, Const) and d.value == 1:
      subst[v.uid] = Const(0, v.type)
    else:
      kept_shape.append(d)
      kept_index.append(v)
  if not kept_shape:
    return None
  cl = Cloner(subst)
  for v in defined(s.body).values():
    cl.var(v)
  new_body = [cl.stmt(t) for t in s.body]
  new_folds = [
    ir.Fold(
      f.result,
      cl.expr(f.value),
      f.a,
      f.b,
      f.combine,
      f.combined,
      f.init,
      f.op,
      f.empty,
      carries=[ir.Carry(c.result, cl.expr(c.value), c.a, c.b, c.combined) for c in f.carries],
    )
    for f in s.folds
  ]
  return IndexReduce(
    tuple(kept_shape),
    tuple(kept_index),
    new_body,
    new_folds,
    cl.scope(s.scope),
    s.home,
    s.parallel,
    s.loc,
    s.pre,
    s.where,
    s.schedule,
  )


def squeeze_unit_map(s: IndexMap) -> IndexMap | None:
  """Drop ``Const(1)`` axes from an ``IndexMap`` by substituting ``0``.

  Turns ``keepdims=True`` maps like ``map i, j over (M, 1)`` into ``map i over (M,)``,
  enabling vertical and sibling fusion with ``(M,)`` consumers (e.g. ``layer_norm``)."""
  if len(s.shape) < 2 or not any(isinstance(d, Const) and d.value == 1 for d in s.shape):
    return None
  kept_shape: list[Expr] = []
  kept_index: list[Var] = []
  subst: dict[int, Expr] = {}
  for d, v in zip(s.shape, s.index):
    if isinstance(d, Const) and d.value == 1:
      subst[v.uid] = Const(0, v.type)
    else:
      kept_shape.append(d)
      kept_index.append(v)
  if not kept_shape:
    return None
  cl = Cloner(subst)
  for v in defined(s.body).values():
    cl.var(v)
  new_body = [cl.stmt(t) for t in s.body]
  return IndexMap(tuple(kept_shape), tuple(kept_index), new_body, cl.scope(s.scope), s.ordered, s.parallel, s.loc)


def split_invariant_map(s: IndexMap) -> list[ir.Stmt] | None:
  """Hoist an ``IndexReduce`` (and its setup) out of any ``IndexMap`` axes
  that it does not depend on (leading, middle, or trailing).

  Fixes ``O(M * N^2)`` / ``O(M^2 * N)`` redundant recomputation in expressions
  like ``x - np.max(x, axis=1, keepdims=True)`` (``softmax``, ``layer_norm``)
  and ``x - np.mean(x, axis=0, keepdims=True)`` (column variance / batch norm)."""
  if s.ordered or s.scope.owned or not s.shape:
    return None
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  red_positions = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  if not red_positions:
    return None
  last_red = red_positions[-1]
  prefix = body[: last_red + 1]
  tail = body[last_red + 1 :]
  if not tail or any(isinstance(t, ir.Store) for t in prefix):
    return None
  used_uids = {
    x.uid for st in ir.walk_stmts(prefix) for e in ir.stmt_exprs(st) for x in ir.walk_expr(e) if isinstance(x, Var)
  }
  used_axes = [k for k, idx_var in enumerate(s.index) if idx_var.uid in used_uids]
  inv_axes = [k for k, idx_var in enumerate(s.index) if idx_var.uid not in used_uids]
  if not inv_axes:
    return None  # prefix depends on all axes (e.g. matmul)

  prefix_can_raise = any(
    isinstance(x, Check) or (isinstance(x, IndexReduce) and any(f.empty is not None for f in x.folds))
    for x in ir.walk_stmts(prefix)
  )
  inv_shape = tuple(s.shape[k] for k in inv_axes)
  inv_index = tuple(s.index[k] for k in inv_axes)
  tail_scope = Scope("loop", s.scope.parent if not used_axes else s.scope)
  inner_map = IndexMap(
    inv_shape,
    inv_index,
    tail + [ir.ReleaseScope(tail_scope)],
    tail_scope,
    False,
    s.parallel if not used_axes else False,
    s.loc,
  )
  if not used_axes:
    for st_p in prefix:
      if isinstance(st_p, IndexReduce):
        st_p.home = s.scope.parent
        st_p.scope.parent = s.scope.parent
    if prefix_can_raise:
      return [If(cmp("gt", iprod(s.shape), ZERO), prefix + [inner_map], [])]
    return prefix + [inner_map]

  inner_block: list[ir.Stmt] = prefix + [inner_map]
  if prefix_can_raise:
    inner_block = [If(cmp("gt", iprod(inv_shape), ZERO), inner_block, [])]
  outer_map = IndexMap(
    tuple(s.shape[k] for k in used_axes),
    tuple(s.index[k] for k in used_axes),
    inner_block + [ir.ReleaseScope(s.scope)],
    s.scope,
    False,
    s.parallel,
    s.loc,
  )
  return [outer_map]


def _inline_pure_expr(e: Expr, defs: dict[int, Expr], depth: int = 16) -> Expr:
  """Substitute straight-line pure local definitions into ``e``."""
  if depth <= 0:
    return e
  if isinstance(e, Var):
    d = defs.get(e.uid)
    return _inline_pure_expr(d, defs, depth - 1) if d is not None else e
  if isinstance(e, ir.Prim):
    return ir.Prim(e.op, tuple(_inline_pure_expr(a, defs, depth - 1) for a in e.args), e.type)
  if isinstance(e, ir.Cast):
    return ir.Cast(_inline_pure_expr(e.arg, defs, depth - 1), e.type)
  if isinstance(e, Load):
    return Load(e.buf, _inline_pure_expr(e.index, defs, depth - 1))
  if isinstance(e, ir.RtCall):
    return ir.RtCall(e.name, tuple(_inline_pure_expr(a, defs, depth - 1) for a in e.args), e.type, e.pure)
  return e


def _expr_matches_indexed(e: Expr, template: Expr, idx_uid: int, arg_aliases: set[int]) -> bool:
  """True if ``e`` is identical to ``template`` with ``idx_uid`` replaced by a var in ``arg_aliases``."""
  if isinstance(template, Var) and template.uid == idx_uid:
    return isinstance(e, Var) and e.uid in arg_aliases
  if type(e) is not type(template):
    return False
  if isinstance(e, Var):
    return e.uid == template.uid  # type: ignore[union-attr]
  if isinstance(e, Const):
    return e.type == template.type and e.value == template.value and type(e.value) is type(template.value)  # type: ignore[union-attr]
  if isinstance(e, Load):
    return e.buf.uid == template.buf.uid and _expr_matches_indexed(e.index, template.index, idx_uid, arg_aliases)  # type: ignore[union-attr]
  if isinstance(e, ir.Cast):
    return e.type == template.type and _expr_matches_indexed(e.arg, template.arg, idx_uid, arg_aliases)  # type: ignore[union-attr]
  if isinstance(e, ir.Prim):
    return (
      e.op == template.op  # type: ignore[union-attr]
      and e.type == template.type
      and len(e.args) == len(template.args)  # type: ignore[union-attr]
      and all(_expr_matches_indexed(a, b, idx_uid, arg_aliases) for a, b in zip(e.args, template.args))  # type: ignore[union-attr]
    )
  if isinstance(e, ir.RtCall):
    return (
      e.name == template.name  # type: ignore[union-attr]
      and e.pure
      and template.pure  # type: ignore[union-attr]
      and e.type == template.type
      and len(e.args) == len(template.args)  # type: ignore[union-attr]
      and all(_expr_matches_indexed(a, b, idx_uid, arg_aliases) for a, b in zip(e.args, template.args))  # type: ignore[union-attr]
    )
  return False


def _is_inbounds_check_for(cond: Expr, aliases: set[int], shape_k) -> bool:
  """True for ``(a >= 0) and (a < shape)`` where ``a`` is in ``aliases``."""
  if not (isinstance(cond, ir.Prim) and cond.op == "and" and len(cond.args) == 2):
    return False
  lo, hi = cond.args
  if not (isinstance(lo, ir.Prim) and lo.op == "ge" and isinstance(lo.args[0], Var) and lo.args[0].uid in aliases):
    return False
  if not (isinstance(lo.args[1], Const) and lo.args[1].value == 0):
    return False
  if not (isinstance(hi, ir.Prim) and hi.op == "lt" and isinstance(hi.args[0], Var) and hi.args[0].uid in aliases):
    return False
  return _ekey(hi.args[1]) == shape_k


def reuse_extrema_values(block: list[ir.Stmt], binfo: BufferInfo | None = None) -> tuple[list[ir.Stmt], bool]:
  """Replace ``f(arg)`` after a pure 1-D ``argmin``/``argmax`` reduction ``(best, arg)``
  with ``best`` and drop the redundant bounds check on ``arg``.

  Eliminates redundant recomputation of patterns like ``i = np.argmax(gain); return i, gain[i]``
  and avoids host-side array downloads when ``gain`` lives on a GPU."""
  # Active records: list of dicts with keys idx_uid, shape_k, val_expr, best_var, read_bufs, read_vars, aliases
  active: list[dict] = []
  out: list[ir.Stmt] = []
  changed = False

  def invalidate_for_stmt(st: ir.Stmt) -> None:
    if not active:
      return
    if isinstance(st, (If, ir.ForRange, ir.While, ir.ParLoop, ir.IndexTile)):
      active.clear()
      return
    written_bufs: set[int] = set()
    written_vars: set[int] = set()
    impure = False
    for sub in ir.walk_stmts([st]):
      if isinstance(sub, ir.Store):
        written_bufs.add(sub.buf.uid)
      elif isinstance(sub, IndexScatter):
        written_bufs.update(u.buf.uid for u in sub.updates)
      elif isinstance(sub, Assign):
        written_vars.add(sub.var.uid)
        if any(isinstance(x, ir.RtCall) and not x.pure for x in ir.walk_expr(sub.value)):
          impure = True
      elif isinstance(sub, ir.Release):
        written_bufs.add(sub.var.uid)
    if impure:
      active.clear()
      return
    kept = []
    for rec in active:
      buf_conflict = (
        binfo.may_alias(rec["read_bufs"], written_bufs) if binfo is not None else bool(rec["read_bufs"] & written_bufs)
      )
      if not buf_conflict and not (rec["read_vars"] & written_vars):
        kept.append(rec)
    active[:] = kept

  for s in block:
    if isinstance(s, IndexReduce):
      invalidate_for_stmt(s)
      out.append(s)
      if len(s.shape) == 1 and s.where is None and not s.scope.owned:
        local_defs: dict[int, Expr] = {}
        pure_body = True
        for t in s.body:
          if isinstance(t, (ir.Comment, ir.ReleaseScope)):
            continue
          if isinstance(t, Assign) and is_pure_expr(t.value):
            local_defs[t.var.uid] = t.value
          else:
            pure_body = False
            break
        if pure_body:
          idx_v = s.index[0]
          shape_k = _ekey(s.shape[0])
          shape_vars = {x.uid for x in ir.walk_expr(s.shape[0]) if isinstance(x, Var)}
          for f in s.folds:
            if f.op in ("argmin", "argmax") and f.init is None and f.empty is not None and len(f.carries) == 1:
              cy = f.carries[0]
              cy_val = _inline_pure_expr(cy.value, local_defs)
              while isinstance(cy_val, ir.Cast):
                cy_val = cy_val.arg
              if isinstance(cy_val, Var) and cy_val.uid == idx_v.uid:
                val_expr = _inline_pure_expr(f.value, local_defs)
                if is_pure_expr(val_expr):
                  rbufs = {x.buf.uid for x in ir.walk_expr(val_expr) if isinstance(x, Load)}
                  rvars = {x.uid for x in ir.walk_expr(val_expr) if isinstance(x, Var) and x.uid != idx_v.uid}
                  rvars |= shape_vars
                  active.append(
                    {
                      "idx_uid": idx_v.uid,
                      "shape_k": shape_k,
                      "val_expr": val_expr,
                      "best_var": f.result,
                      "read_bufs": rbufs,
                      "read_vars": rvars,
                      "aliases": {cy.result.uid},
                    }
                  )
      continue

    if active and isinstance(s, Check):
      if any(_is_inbounds_check_for(s.cond, rec["aliases"], rec["shape_k"]) for rec in active):
        changed = True
        continue

    if active and isinstance(s, Assign):
      val = s.value
      # Track pure copies / non-narrowing integer casts / negative-index wraps of arg
      for rec in active:
        aliases = rec["aliases"]
        if isinstance(val, Var) and val.uid in aliases:
          aliases.add(s.var.uid)
        elif (
          isinstance(val, ir.Cast)
          and isinstance(val.arg, Var)
          and val.arg.uid in aliases
          and val.type.kind in "iu"
          and val.arg.type.kind in "iu"
          and val.type.bits >= val.arg.type.bits
        ):
          aliases.add(s.var.uid)
        elif (
          isinstance(val, ir.Prim)
          and val.op == "select"
          and len(val.args) == 3
          and isinstance(val.args[0], ir.Prim)
          and val.args[0].op == "lt"
          and isinstance(val.args[0].args[0], Var)
          and val.args[0].args[0].uid in aliases
          and isinstance(val.args[0].args[1], Const)
          and val.args[0].args[1].value == 0
          and isinstance(val.args[1], ir.Prim)
          and val.args[1].op == "add"
          and isinstance(val.args[1].args[0], Var)
          and val.args[1].args[0].uid in aliases
          and _ekey(val.args[1].args[1]) == rec["shape_k"]
          and isinstance(val.args[2], Var)
          and val.args[2].uid in aliases
        ):
          aliases.add(s.var.uid)
        else:
          aliases.discard(s.var.uid)
      # Replace re-evaluation of the reduced expression at arg with best_var
      replaced = False
      for rec in active:
        if _expr_matches_indexed(val, rec["val_expr"], rec["idx_uid"], rec["aliases"]):
          best = rec["best_var"]
          if s.var.type == best.type or (s.var.type.kind == best.type.kind and s.var.type.bits == best.type.bits):
            out.append(Assign(s.var, cast(best, s.var.type)))
            changed = True
            replaced = True
            break
      invalidate_for_stmt(s)
      if not replaced:
        out.append(s)
      continue

    invalidate_for_stmt(s)
    out.append(s)
  return out, changed


def unswitch_invariant_if_map(s: IndexMap, owner: ir.Scope | None = None) -> list[ir.Stmt] | None:
  """Unswitch a top-level loop-invariant ``If`` containing an ``IndexReduce`` out of ``IndexMap``.

  For example, ``loop_lift`` wraps unseeded/carried reductions (like online LSE or argmin)
  in ``If(n > 0, then=[IndexReduce(n, ...)], orelse=[])``.  When ``n > 0`` does not depend
  on the enclosing ``IndexMap`` indices or locals, hoisting the ``If`` outside the ``IndexMap``
  exposes the ``IndexReduce`` directly to ``pairwise_fold`` (CPU) and ``WarpRowReducePlan`` (GPU)."""
  if s.ordered or s.scope.owned:
    return None
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  # Find the first top-level If that contains an IndexReduce and whose cond is loop-invariant
  local_defs = {v.uid for v in s.index}
  for t in ir.walk_stmts(body):
    for v in ir.stmt_defs(t):
      local_defs.add(v.uid)
  _, writes = buffer_accesses(body)
  target_pos = None
  for idx, t in enumerate(body):
    if not isinstance(t, ir.If):
      continue
    # Only unswitch carried/structured reductions (e.g. loop_lift's `If(stop > 0, [IndexReduce(online_lse)])`);
    # simple primitive reductions (max/sum) must stay flat siblings for monoidal_tile fusion.
    if not any(
      isinstance(sub, IndexReduce) and any(f.carries or f.combine for f in sub.folds)
      for sub in ir.walk_stmts(t.then + t.orelse)
    ):
      continue
    if not is_pure_expr(t.cond):
      continue
    cond_vars = {x.uid for x in ir.walk_expr(t.cond) if isinstance(x, Var)}
    cond_loads = {x.buf.uid for x in ir.walk_expr(t.cond) if isinstance(x, ir.Load)}
    if (cond_vars & local_defs) or (cond_loads & writes):
      continue
    target_pos = idx
    break
  if target_pos is None:
    return None

  if_stmt = body[target_pos]
  assert isinstance(if_stmt, ir.If)
  prefix = body[:target_pos]
  suffix = body[target_pos + 1 :]
  parent_scope = s.scope.parent if owner is None else owner

  def _make_branch_map(branch_stmts: list[ir.Stmt]) -> IndexMap:
    new_scope = ir.Scope(s.scope.kind, parent_scope)
    cl = Cloner({}, home=new_scope)
    new_index = tuple(cl.var(v) for v in s.index)
    # Register all defined vars in prefix + branch_stmts + suffix
    raw_stmts = [*prefix, *branch_stmts, *suffix]
    for st in ir.walk_stmts(raw_stmts):
      for v in ir.stmt_defs(st):
        if v.uid not in cl.m:
          cl.var(v)
    new_body = [cl.stmt(st) for st in raw_stmts]
    new_body.append(ir.ReleaseScope(new_scope))
    return IndexMap(
      shape=s.shape,
      index=new_index,
      body=new_body,
      scope=new_scope,
      ordered=s.ordered,
      parallel=s.parallel,
      loc=s.loc,
    )

  then_map = _make_branch_map(if_stmt.then)
  else_map = _make_branch_map(if_stmt.orelse)
  return [ir.If(if_stmt.cond, [then_map], [else_map])]


def unroll_small_nested_reduce(r: IndexReduce, facts: IndexFacts, *, allow_carried: bool = False) -> bool:
  """Unroll a small static-constant 1-D inner ``IndexReduce`` (``1 <= K <= 8``) inside ``r.body``.

  Turns inner tiny feature dot-products / squared distances (e.g. 3-D Sinkhorn / N-body) into
  straight-line scalar assignments, enabling GPU ``WarpRowReducePlan`` and SIMD vectorization.

  By default, skips outer carried reductions so ``pairwise_fold`` can match and register-tile
  pairwise score reductions (e.g. ``pairwise_knn`` with ``D <= 8``) first; ``pairwise_fold``
  invokes this with ``allow_carried=True`` on any surviving untiled carried reductions."""
  if not allow_carried and any(f.carries for f in r.folds):
    return False
  changed = False
  new_body: list[ir.Stmt] = []
  for st in r.body:
    if (
      isinstance(st, IndexReduce)
      and len(st.shape) == 1
      and st.where is None
      and not st.pre
      and not st.scope.owned
      and len(st.folds) == 1
    ):
      f = st.folds[0]
      k_info, k_deps = facts.dim_info(st.shape[0])
      pure_combine = all(
        isinstance(b, (ir.Comment, ir.ReleaseScope))
        or (isinstance(b, Assign) and not isinstance(b.var.type, ir.BufType) and is_pure_expr(b.value))
        for b in f.combine
      )
      if (
        k_info.exact is not None
        and 1 <= k_info.exact <= 8
        and not f.carries
        and f.init is not None
        and is_pure_expr(f.init)
        and is_pure_expr(f.value)
        and (
          (f.op in ops.ALL_OPS and not f.combine)
          or (f.combined is not None and is_pure_expr(f.combined) and pure_combine)
        )
        and all(
          isinstance(b, (ir.Comment, ir.ReleaseScope))
          or (isinstance(b, Assign) and not isinstance(b.var.type, ir.BufType) and is_pure_expr(b.value))
          for b in st.body
        )
      ):
        facts.commit_dim_guards(k_deps)
        acc: Expr = f.init
        init_resolved = facts.defs.get(f.init.uid, f.init) if isinstance(f.init, ir.Var) else f.init
        k_var = st.index[0]
        for k_i in range(k_info.exact):
          k_cl = Cloner({k_var.uid: Const(k_i, ops.I)}, home=r.scope)
          for b in st.body:
            if isinstance(b, Assign):
              k_cl.var(b.var)
              new_body.append(k_cl.stmt(b))
          term = k_cl.expr(f.value)
          if k_i == 0 and f.op == "add" and isinstance(init_resolved, Const) and float(init_resolved.value) == 0.0:
            acc = term
          elif not f.combine and f.op in ops.ALL_OPS:
            acc = ops.prim(f.op, (acc, term), f.a.type)
          else:
            c_cl = Cloner({f.a.uid: acc, f.b.uid: term}, home=r.scope)
            for cb in f.combine:
              if isinstance(cb, Assign):
                c_cl.var(cb.var)
                new_body.append(c_cl.stmt(cb))
            assert f.combined is not None
            acc = c_cl.expr(f.combined)
        new_body.append(Assign(f.result, acc))
        changed = True
        continue
    new_body.append(st)
  if changed:
    r.body[:] = new_body
  return changed


def _row_major_index(indices: tuple[Var, ...], shape: tuple[Expr, ...]) -> Expr:
  if not indices:
    return ZERO
  acc: Expr = indices[0]
  for idx, dim in zip(indices[1:], shape[1:]):
    acc = iadd(imul(acc, dim), idx)
  return acc


def _mul_factors(e: Expr) -> list[Expr]:
  out: list[Expr] = []
  stack: list[Expr] = [e]
  while stack:
    cur = stack.pop()
    if isinstance(cur, ir.Prim) and cur.op == "mul" and len(cur.args) == 2:
      stack.append(cur.args[1])
      stack.append(cur.args[0])
    else:
      out.append(cur)
  return out


def _rewrite_flat_loads(e: Expr, flat_root: Expr, src_flat: Expr, loop_uids: set[int], loc: IndexFacts) -> Expr | None:
  """Rewrite pure value expression ``e`` so loop-dependent ``Load`` indices matching ``flat_root``
  use ``src_flat``; return ``None`` if any other loop-dependent variable remains."""
  if isinstance(e, (Const, ir.Null)):
    return e
  if isinstance(e, Var):
    return None if e.uid in loop_uids else e
  if isinstance(e, Load):
    if loc.same_expr(e.index, flat_root):
      return Load(e.buf, src_flat)
    sub_idx = _rewrite_flat_loads(e.index, flat_root, src_flat, loop_uids, loc)
    return None if sub_idx is None else Load(e.buf, sub_idx)
  if isinstance(e, ir.Cast):
    arg = _rewrite_flat_loads(e.arg, flat_root, src_flat, loop_uids, loc)
    return None if arg is None else ir.Cast(arg, e.type)
  if isinstance(e, ir.Prim):
    args = tuple(_rewrite_flat_loads(a, flat_root, src_flat, loop_uids, loc) for a in e.args)
    if any(a is None for a in args):
      return None
    return ir.Prim(e.op, args, e.type)  # type: ignore[arg-type]
  if isinstance(e, ir.RtCall) and e.pure:
    args = tuple(_rewrite_flat_loads(a, flat_root, src_flat, loop_uids, loc) for a in e.args)
    if any(a is None for a in args):
      return None
    return ir.RtCall(e.name, args, e.type, e.pure)  # type: ignore[arg-type]
  return None


def promote_bijective_scatter(
  s: IndexScatter,
  facts: IndexFacts,
  binfo: BufferInfo | None,
  zero_alloc_uids: set[int],
) -> IndexMap | None:
  """Promote a strictly injective mixed-radix ``divmod`` ``IndexScatter(..., op="add")``
  to a lock-free ``IndexMap`` (and to a coalesced N-D ``IndexMap`` with zero ``floordiv``s
  when ``prod(shape) == dest_size``).

  Eliminates atomic scatter-add overhead for reshape/transpose adjoints (e.g. ``dO``
  ``(B*T, C) -> (B, H, T, D)``) and exposes the resulting pure ``IndexMap`` to downstream
  vertical fusion and monoidal backward staging."""
  if s.where is not None or s.scope.owned or len(s.updates) != 1 or not s.shape:
    return None
  u = s.updates[0]
  if u.op != "add" or u.fold is not None or not is_pure_expr(u.value):
    return None
  dst = u.buf
  if any(isinstance(x, Load) and x.buf.uid == dst.uid for x in ir.walk_expr(u.value)):
    return None
  if any(isinstance(x, Load) and x.buf.uid == dst.uid for x in ir.walk_expr(s.target)):
    return None

  loc = facts.fork()
  loop_uids: set[int] = {v.uid for v in s.index}
  body_assigns: list[Assign] = []
  div_info: dict[int, tuple[Expr, Expr]] = {}
  rem_info: dict[int, tuple[Expr, Expr, Var]] = {}
  for st in s.body:
    if isinstance(st, (ir.Comment, ir.ReleaseScope)):
      continue
    if not isinstance(st, Assign) or isinstance(st.var.type, ir.BufType) or st.var.uid in loop_uids:
      return None
    if not is_pure_expr(st.value) or any(isinstance(x, Load) and x.buf.uid == dst.uid for x in ir.walk_expr(st.value)):
      return None
    body_assigns.append(st)
    loop_uids.add(st.var.uid)
    val = st.value
    if isinstance(val, ir.Prim) and val.op == "floordiv" and len(val.args) == 2:
      div_info[st.var.uid] = (val.args[0], val.args[1])
    elif isinstance(val, ir.Prim) and val.op == "sub" and len(val.args) == 2:
      x_e, sub_r = val.args
      if isinstance(sub_r, ir.Prim) and sub_r.op == "mul" and len(sub_r.args) == 2:
        a0, a1 = sub_r.args
        for q_cand, d_cand in ((a0, a1), (a1, a0)):
          if isinstance(q_cand, Var) and q_cand.uid in div_info:
            dx, dd = div_info[q_cand.uid]
            if loc.same_expr(x_e, dx) and loc.same_expr(d_cand, dd):
              rem_info[st.var.uid] = (dx, dd, q_cand)
              break
    elif isinstance(val, ir.Prim) and val.op == "mod" and len(val.args) == 2:
      x_e, d_e = val.args
      for q_uid, (dx, dd) in div_info.items():
        if loc.same_expr(x_e, dx) and loc.same_expr(d_e, dd):
          q_var = next((a.var for a in body_assigns if a.var.uid == q_uid), None)
          if q_var is not None:
            rem_info[st.var.uid] = (dx, dd, q_var)
            break
    loc.record_stmt(st)

  if not div_info or not rem_info:
    return None

  # Parse s.target into additive linear terms over loop-defined divmod vars
  add_terms: list[Expr] = []
  tstack: list[Expr] = [s.target]
  while tstack:
    cur = tstack.pop()
    if isinstance(cur, ir.Prim) and cur.op == "add" and len(cur.args) == 2:
      tstack.append(cur.args[1])
      tstack.append(cur.args[0])
    elif not (isinstance(cur, Const) and cur.value == 0):
      add_terms.append(cur)

  tvars: dict[int, tuple[Var, Expr]] = {}
  offset_terms: list[Expr] = []
  for term in add_terms:
    if not any(isinstance(x, Var) and x.uid in loop_uids for x in ir.walk_expr(term)):
      offset_terms.append(term)
      continue
    if isinstance(term, Var) and term.uid in loop_uids:
      v_m, st_m = term, ONE
    else:
      mfs = _mul_factors(term)
      v_m = None
      others: list[Expr] = []
      for mf in mfs:
        if isinstance(mf, Var) and mf.uid in loop_uids and v_m is None:
          v_m = mf
        elif any(isinstance(x, Var) and x.uid in loop_uids for x in ir.walk_expr(mf)):
          return None
        else:
          others.append(mf)
      if v_m is None:
        return None
      st_m = ONE
      for om in others:
        st_m = om if st_m is ONE else imul(st_m, om)
    if v_m.uid in tvars:
      return None
    tvars[v_m.uid] = (v_m, st_m)

  if len(tvars) < 2:
    return None

  # Identify the unique top quotient var and verify tvars is a complete Euclidean divmod chain from flat_root
  top_cands = [u_id for u_id in tvars if u_id in div_info and u_id not in rem_info]
  if len(top_cands) != 1:
    return None
  q_top_uid = top_cands[0]
  if any(u_id != q_top_uid and u_id not in rem_info for u_id in tvars):
    return None

  flat_root = _row_major_index(s.index, s.shape)
  chain: list[tuple[int, Expr]] = []  # outermost -> innermost: (rem_uid, divisor)
  seen_q: set[int] = set()
  cur_q = q_top_uid
  reached_root = False
  while cur_q not in seen_q:
    seen_q.add(cur_q)
    parent_x, d_k = div_info[cur_q]
    rem_match = [u_id for u_id in tvars if u_id in rem_info and rem_info[u_id][2].uid == cur_q]
    if len(rem_match) != 1:
      return None
    chain.append((rem_match[0], d_k))
    if loc.same_expr(parent_x, flat_root):
      reached_root = True
      break
    if isinstance(parent_x, Var) and parent_x.uid in div_info:
      cur_q = parent_x.uid
    else:
      return None
  if not reached_root or len(chain) + 1 != len(tvars):
    return None

  # Verify target strides form a strictly injective mixed-radix permutation of (q_top, rem_1, ..., rem_m)
  rem_pool: list[tuple[int, Expr, Expr]] = [(r_uid, d_k, tvars[r_uid][1]) for r_uid, d_k in chain]
  peeled: list[tuple[int, Expr]] = []  # innermost -> outermost
  exp_s: Expr = ONE
  while rem_pool:
    pick = next((ri for ri, (_, _, st_e) in enumerate(rem_pool) if loc.same_expr(st_e, exp_s)), -1)
    if pick < 0:
      return None
    r_uid, d_k, _ = rem_pool.pop(pick)
    peeled.append((r_uid, d_k))
    exp_s = d_k if exp_s is ONE else imul(exp_s, d_k)
  if not loc.same_expr(tvars[q_top_uid][1], exp_s):
    return None

  fresh_zero = (
    binfo is not None
    and dst.uid in binfo.local_allocs
    and dst.uid in zero_alloc_uids
    and binfo.store_counts.get(dst.uid, 0) == 1
  )
  elt = dst.type.elt

  # Level 2: When prod(shape) == dest_size and offset == 0, invert to a coalesced N-D IndexMap (zero floordivs!)
  if not offset_terms and loc.same_expr(iprod(s.shape), s.dest_size):
    dest_factors = _mul_factors(s.dest_size)
    rem_factors = list(dest_factors)
    factor_ok = True
    for _, d_k in peeled:
      for sub_d in _mul_factors(d_k):
        hit = next((fi for fi, f_e in enumerate(rem_factors) if loc.same_expr(f_e, sub_d)), -1)
        if hit < 0:
          factor_ok = False
          break
        rem_factors.pop(hit)
      if not factor_ok:
        break
    if factor_ok and rem_factors:
      d_top: Expr = rem_factors[0]
      for rf in rem_factors[1:]:
        d_top = imul(d_top, rf)
      if loc.same_expr(imul(d_top, exp_s), s.dest_size):
        new_shape = (d_top, *(d_k for _, d_k in reversed(peeled)))
        new_idx = tuple(Var(f"bsm_{ci}", ops.I) for ci in range(len(new_shape)))
        uid_to_new: dict[int, Var] = {q_top_uid: new_idx[0]}
        for pos_i, (r_uid, _) in enumerate(reversed(peeled), start=1):
          uid_to_new[r_uid] = new_idx[pos_i]
        src_coords = (new_idx[0], *(uid_to_new[r_uid] for r_uid, _ in chain))
        src_dims = (d_top, *(d_k for _, d_k in chain))
        src_flat = _row_major_index(src_coords, src_dims)
        new_val = _rewrite_flat_loads(u.value, flat_root, src_flat, loop_uids, loc)
        if new_val is not None:
          dst_pos = _row_major_index(new_idx, new_shape)
          store_val: Expr = new_val if fresh_zero else ir.Prim("add", (Load(dst, dst_pos), new_val), elt)
          sc = Scope("map", s.scope.parent)
          return IndexMap(
            new_shape,
            new_idx,
            [ir.Store(dst, dst_pos, store_val), ir.ReleaseScope(sc)],
            sc,
            ordered=False,
            parallel=s.parallel,
            loc=s.loc,
          )

  # Level 1 fallback: lock-free IndexMap over original s.shape (zero atomics!)
  sc = Scope("map", s.scope.parent)
  cl = Cloner({}, home=sc)
  new_idx1 = tuple(cl.var(v) for v in s.index)
  for a in body_assigns:
    cl.var(a.var)
  new_body: list[ir.Stmt] = [cl.stmt(a) for a in body_assigns]
  tgt_c = cl.expr(s.target)
  val_c = cl.expr(u.value)
  store_val1: Expr = val_c if fresh_zero else ir.Prim("add", (Load(dst, tgt_c), val_c), elt)
  new_body.append(ir.Store(dst, tgt_c, store_val1))
  new_body.append(ir.ReleaseScope(sc))
  return IndexMap(s.shape, new_idx1, new_body, sc, ordered=False, parallel=s.parallel, loc=s.loc)


def normalize_block(
  block: list[ir.Stmt], facts: IndexFacts, binfo: BufferInfo | None = None
) -> tuple[list[ir.Stmt], bool]:
  """Recursively normalize every operator in ``block``."""
  changed = False
  block, reused = reuse_extrema_values(block, binfo)
  changed |= reused
  zero_alloc_uids = {s.var.uid for s in block if isinstance(s, ir.Alloc) and s.zero}
  local = facts.fork()
  out: list[ir.Stmt] = []
  for s in block:
    local.record_stmt(s)
    for b in ir.sub_blocks(s):
      b[:], inner = normalize_block(b, local, binfo)
      changed |= inner
    if isinstance(s, IndexScatter):
      promoted = promote_bijective_scatter(s, local, binfo, zero_alloc_uids)
      if promoted is not None:
        s = promoted
        changed = True
    if isinstance(s, IndexMap):
      squeezed = squeeze_unit_map(s)
      if squeezed is not None:
        s = squeezed
        changed = True
      unswitched = unswitch_invariant_if_map(s)
      if unswitched is not None:
        out.extend(unswitched)
        changed = True
        continue
      split_out = split_invariant_map(s)
      if split_out is not None:
        for t in split_out:
          if isinstance(t, (IndexMap, IndexReduce, IndexFilter)):
            hoisted, h = hoist_checks_from_op(t, local)
            out.extend(hoisted)
            changed |= h
          else:
            out.append(t)
        changed = True
        continue
    if isinstance(s, IndexReduce):
      squeezed_r = squeeze_unit_reduce(s)
      if squeezed_r is not None:
        s = squeezed_r
        changed = True
      if unroll_small_nested_reduce(s, local):
        changed = True
    if isinstance(s, (IndexMap, IndexReduce, IndexFilter, IndexScatter)):
      hoisted, h = hoist_checks_from_op(s, local)
      out.extend(hoisted)
      changed |= h
      continue
    out.append(s)
  return out, changed


def hoist_invariant_checks(fn: ir.Function) -> None:
  """Lift loop-invariant ``Check`` statements out of operator bodies across ``fn``."""
  facts = IndexFacts.from_function(fn)

  def walk(block: list[ir.Stmt], f: IndexFacts) -> list[ir.Stmt]:
    loc = f.fork()
    res: list[ir.Stmt] = []
    for s in block:
      loc.record_stmt(s)
      for b in ir.sub_blocks(s):
        b[:] = walk(b, loc)
      if isinstance(s, (IndexMap, IndexReduce, IndexFilter)):
        hoisted, _ = hoist_checks_from_op(s, loc)
        res.extend(hoisted)
      else:
        res.append(s)
    return res

  fn.body[:] = walk(fn.body, facts)


def _subst_fold_in_place(f: ir.Fold, repl: dict[int, Expr]) -> None:
  f.value = subst_expr(f.value, repl)
  if f.init is not None:
    f.init = subst_expr(f.init, repl)
  if f.combined is not None:
    f.combined = subst_expr(f.combined, repl)
  _subst_buf_vars_in_stmts(f.combine, repl)
  for c in f.carries:
    c.value = subst_expr(c.value, repl)
    if c.init is not None:
      c.init = subst_expr(c.init, repl)
    if c.combined is not None:
      c.combined = subst_expr(c.combined, repl)


def _subst_buf_vars_in_stmts(stmts: list[ir.Stmt], repl: dict[int, Expr]) -> None:
  """Rewrite read-only references to eliminated buffer ``Var``s in ``stmts`` in place."""
  sx = subst_expr
  for s in stmts:
    if isinstance(s, Assign):
      s.value = sx(s.value, repl)
    elif isinstance(s, ir.Store):
      s.buf = sx(s.buf, repl)  # type: ignore[assignment]
      s.index = sx(s.index, repl)
      s.value = sx(s.value, repl)
      if s.atomic_fold is not None:
        _subst_fold_in_place(s.atomic_fold, repl)
    elif isinstance(s, If):
      s.cond = sx(s.cond, repl)
      _subst_buf_vars_in_stmts(s.then, repl)
      _subst_buf_vars_in_stmts(s.orelse, repl)
    elif isinstance(s, ir.ForRange):
      s.start = sx(s.start, repl)
      s.stop = sx(s.stop, repl)
      s.step = sx(s.step, repl)
      if s.reduction is not None:
        op, accs = s.reduction
        if isinstance(accs, (list, tuple)):
          s.reduction = (op, [sx(a, repl) for a in accs])
        else:
          s.reduction = (op, sx(accs, repl))
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, ir.While):
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, ir.Alloc):
      s.count = sx(s.count, repl)
    elif isinstance(s, ir.Incref):
      s.buf = sx(s.buf, repl)
    elif isinstance(s, ir.Release):
      s.var = sx(s.var, repl)  # type: ignore[assignment]
    elif isinstance(s, Check):
      s.cond = sx(s.cond, repl)
      s.args = tuple(sx(a, repl) for a in s.args)
    elif isinstance(s, ir.CallSub):
      s.args = tuple(sx(a, repl) for a in s.args)
    elif isinstance(s, ir.ParLoop):
      s.total = sx(s.total, repl)
      s.nchunks = sx(s.nchunks, repl)
      if s.work is not None:
        s.work = sx(s.work, repl)
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, IndexMap):
      s.shape = tuple(sx(d, repl) for d in s.shape)
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, ir.IndexTile):
      s.shape = tuple(sx(d, repl) for d in s.shape)
      s.tile_shape = tuple(None if d is None else sx(d, repl) for d in s.tile_shape)
      for st in s.stages:
        st.shape = tuple(sx(d, repl) for d in st.shape)
        st.value = sx(st.value, repl)
        _subst_buf_vars_in_stmts(st.body, repl)
      if s.monoidal_tile is not None:
        mp = s.monoidal_tile
        mp.batch_shape = tuple(sx(d, repl) for d in mp.batch_shape)
        mp.m_dim = sx(mp.m_dim, repl)
        mp.n_dim = sx(mp.n_dim, repl)
        mp.k_dim = sx(mp.k_dim, repl)
        if mp.d_dim is not None:
          mp.d_dim = sx(mp.d_dim, repl)
        for st in mp.stages.values():
          st.shape = tuple(sx(d, repl) for d in st.shape)
          st.value = sx(st.value, repl)
          _subst_buf_vars_in_stmts(st.body, repl)
        if mp.score_scale is not None:
          mp.score_scale = sx(mp.score_scale, repl)
        if mp.mask_cond is not None:
          mp.mask_cond = sx(mp.mask_cond, repl)
        if mp.mask_buf is not None:
          mp.mask_buf = sx(mp.mask_buf, repl)  # type: ignore[assignment]
        if mp.mask_index is not None:
          mp.mask_index = sx(mp.mask_index, repl)
        if mp.mask_fill is not None:
          mp.mask_fill = sx(mp.mask_fill, repl)
        if mp.tile_false_guard is not None:
          mp.tile_false_guard = sx(mp.tile_false_guard, repl)
        if mp.tile_true_guard is not None:
          mp.tile_true_guard = sx(mp.tile_true_guard, repl)
        mp.out_bufs = {k: sx(v, repl) for k, v in mp.out_bufs.items()}  # type: ignore[misc]
        mp.aux_exprs = {k: sx(v, repl) for k, v in mp.aux_exprs.items()}
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, IndexReduce):
      s.shape = tuple(sx(d, repl) for d in s.shape)
      if s.where is not None:
        s.where = sx(s.where, repl)
      _subst_buf_vars_in_stmts(s.pre, repl)
      _subst_buf_vars_in_stmts(s.body, repl)
      for f in s.folds:
        _subst_fold_in_place(f, repl)
    elif isinstance(s, ir.IndexScan):
      s.n = sx(s.n, repl)
      _subst_buf_vars_in_stmts(s.body, repl)
      _subst_fold_in_place(s.fold, repl)
      _subst_buf_vars_in_stmts(s.emit, repl)
    elif isinstance(s, ir.IndexWavefront):
      s.shape = tuple(sx(d, repl) for d in s.shape)
      s.boundaries = tuple(tuple(sx(e, repl) for e in fields) for fields in s.boundaries)
      s.initial = tuple(sx(e, repl) for e in s.initial)
      s.next_vals = tuple(sx(e, repl) for e in s.next_vals)
      if s.band is not None:
        s.band = sx(s.band, repl)
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, IndexFilter):
      s.n = sx(s.n, repl)
      s.keep = sx(s.keep, repl)
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, ir.IndexExpand):
      s.n = sx(s.n, repl)
      s.count = sx(s.count, repl)
      s.values = [(buf, sx(val, repl)) for buf, val in s.values]
      _subst_buf_vars_in_stmts(s.count_body, repl)
      _subst_buf_vars_in_stmts(s.emit_body, repl)
    elif isinstance(s, IndexScatter):
      s.shape = tuple(sx(d, repl) for d in s.shape)
      s.dest_size = sx(s.dest_size, repl)
      s.target = sx(s.target, repl)
      if s.where is not None:
        s.where = sx(s.where, repl)
      for u in s.updates:
        u.buf = sx(u.buf, repl)  # type: ignore[assignment]
        u.value = sx(u.value, repl)
        if u.fold is not None:
          _subst_fold_in_place(u.fold, repl)
      _subst_buf_vars_in_stmts(s.body, repl)


def _match_identity_copy_map(s: IndexMap, facts: IndexFacts) -> tuple[Var, Var, Expr] | None:
  """If ``s`` is a pure flat 1:1 copy ``dst[idx] = src[idx]``, return ``(dst, src, dst_idx)``."""
  if s.scope.owned:
    return None
  local_defs: dict[int, Expr] = {}
  store_op: ir.Store | None = None
  for b in s.body:
    if isinstance(b, (ir.Comment, ir.ReleaseScope)):
      continue
    if isinstance(b, Assign):
      if isinstance(b.var.type, ir.BufType) or b.var.uid in local_defs or not is_pure_expr(b.value):
        return None
      local_defs[b.var.uid] = b.value
    elif isinstance(b, ir.Store):
      if store_op is not None or b.atomic is not None or b.atomic_fold is not None:
        return None
      store_op = b
    else:
      return None
  if store_op is None:
    return None
  dst = store_op.buf
  val: Expr = store_op.value
  seen: set[int] = set()
  while isinstance(val, Var) and val.uid in local_defs and val.uid not in seen:
    seen.add(val.uid)
    val = local_defs[val.uid]
  if not isinstance(val, Load) or not isinstance(val.buf, Var):
    return None
  src = val.buf
  if src.uid == dst.uid or src.type != dst.type:
    return None
  dst_idx = _inline_pure_expr(store_op.index, local_defs)
  src_idx = _inline_pure_expr(val.index, local_defs)
  if not facts.same_expr(dst_idx, src_idx):
    return None
  return dst, src, dst_idx


def _stmt_buf_summary(s: ir.Stmt, subfns: tuple[ir.Function, ...]) -> tuple[set[int], set[int], set[int]]:
  """Return ``(refs, writes, impure_bufs)`` for a single top-level statement."""
  reads, writes = buffer_accesses([s])
  if isinstance(s, ir.CallSub):
    summary = getattr(subfns[s.sub_idx], "_outline_summary", None) if 0 <= s.sub_idx < len(subfns) else None
    if summary is not None:
      writes = {v.uid for v in s.outs if isinstance(v.type, ir.BufType)}
      for arg_i, a in enumerate(s.args):
        if arg_i in summary.written_param_indices and isinstance(a, Var) and isinstance(a.type, ir.BufType):
          writes.add(a.uid)
  refs = reads | writes
  impure_bufs: set[int] = set()
  for sub in ir.walk_stmts([s]):
    if isinstance(sub, ir.Alloc):
      refs.add(sub.var.uid)
    elif isinstance(sub, ir.Release):
      refs.add(sub.var.uid)
    elif isinstance(sub, ir.Incref) and isinstance(sub.buf, Var):
      refs.add(sub.buf.uid)
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, Var) and isinstance(x.type, ir.BufType):
          refs.add(x.uid)
        elif isinstance(x, ir.RtCall) and not x.pure:
          for a in x.args:
            for y in ir.walk_expr(a):
              if isinstance(y, Var) and isinstance(y.type, ir.BufType):
                impure_bufs.add(y.uid)
                writes.add(y.uid)
                refs.add(y.uid)
  return refs, writes, impure_bufs


def elide_identity_copies(fn: ir.Function, facts: IndexFacts, binfo: BufferInfo) -> bool:
  """Eliminate read-only flat 1:1 identity-copy ``IndexMap``s (``dst[idx] = src[idx]``).

  When ``dst`` is a non-escaping, single-write local ``Alloc`` that is never mutated
  after the copy, and neither ``src`` nor any buffer that may alias ``src`` is written
  between the copy and ``dst``'s last use, all reads of ``dst`` are redirected to ``src``
  and the copy plus ``Alloc(dst)`` are removed.  Escaping copies (e.g. returned
  ``.copy()`` arrays) are strictly preserved because they appear in ``binfo.escapes``.
  """
  body = fn.body
  if not body:
    return False
  subfns = tuple(getattr(fn, "subfunctions", ()) or ())
  top_allocs: dict[int, tuple[int, ir.Alloc]] = {}
  alias_assigned: set[int] = set()
  buf_defs: dict[int, list[int]] = {}
  rel_pos: dict[int, list[int]] = {}
  stmt_refs: list[set[int]] = []
  stmt_writes: list[set[int]] = []
  impure_all: set[int] = set()

  def _note_nested(sub: ir.Stmt, pos: int) -> None:
    if isinstance(sub, ir.Alloc):
      buf_defs.setdefault(sub.var.uid, []).append(-1)
    elif isinstance(sub, Assign) and isinstance(sub.var.type, ir.BufType):
      alias_assigned.add(sub.var.uid)
      buf_defs.setdefault(sub.var.uid, []).append(-1)
      if isinstance(sub.value, Var):
        alias_assigned.add(sub.value.uid)
    elif isinstance(sub, ir.Release):
      rel_pos.setdefault(sub.var.uid, []).append(-1)
    elif isinstance(sub, ir.CallSub):
      for v in sub.outs:
        if isinstance(v.type, ir.BufType):
          buf_defs.setdefault(v.uid, []).append(-1)
    elif isinstance(sub, ir.IndexExpand):
      buf_defs.setdefault(sub.offsets.uid, []).append(-1)
      for buf, _ in sub.values:
        buf_defs.setdefault(buf.uid, []).append(-1)
    elif isinstance(sub, IndexFilter):
      buf_defs.setdefault(sub.out.uid, []).append(-1)

  for idx, st in enumerate(body):
    if isinstance(st, ir.Alloc):
      if st.var.uid in top_allocs:
        top_allocs.pop(st.var.uid, None)
        buf_defs.setdefault(st.var.uid, []).append(-1)
      else:
        top_allocs[st.var.uid] = (idx, st)
        buf_defs.setdefault(st.var.uid, []).append(idx)
    elif isinstance(st, Assign) and isinstance(st.var.type, ir.BufType):
      alias_assigned.add(st.var.uid)
      buf_defs.setdefault(st.var.uid, []).append(idx)
      if isinstance(st.value, Var):
        alias_assigned.add(st.value.uid)
    elif isinstance(st, ir.Release):
      rel_pos.setdefault(st.var.uid, []).append(idx)
    elif isinstance(st, ir.CallSub):
      for v in st.outs:
        if isinstance(v.type, ir.BufType):
          buf_defs.setdefault(v.uid, []).append(idx)
    elif isinstance(st, ir.IndexExpand):
      buf_defs.setdefault(st.offsets.uid, []).append(idx)
      for buf, _ in st.values:
        buf_defs.setdefault(buf.uid, []).append(idx)
    elif isinstance(st, IndexFilter):
      buf_defs.setdefault(st.out.uid, []).append(idx)
    for b in ir.sub_blocks(st):
      for sub in ir.walk_stmts(b):
        _note_nested(sub, idx)
    refs, writes, imp = _stmt_buf_summary(st, subfns)
    stmt_refs.append(refs)
    stmt_writes.append(writes)
    impure_all.update(imp)

  res_bufs: set[int] = set()
  for r in fn.results:
    if isinstance(r, Expr):
      for x in ir.walk_expr(r):
        if isinstance(x, Var) and isinstance(x.type, ir.BufType):
          res_bufs.add(x.uid)
    else:
      for name in getattr(type(r), "__dataclass_fields__", ()):
        val = getattr(r, name)
        if isinstance(val, Expr):
          for x in ir.walk_expr(val):
            if isinstance(x, Var) and isinstance(x.type, ir.BufType):
              res_bufs.add(x.uid)

  repl: dict[int, Var] = {}
  drop_copy_indices: set[int] = set()
  used_srcs: set[int] = set()
  relocate_releases: dict[int, int] = {}  # release stmt idx -> insert_after stmt idx

  for i, st in enumerate(body):
    if not isinstance(st, IndexMap):
      continue
    matched = _match_identity_copy_map(st, facts)
    if matched is None:
      continue
    dst, src, dst_idx = matched
    if (
      dst.uid in repl
      or dst.uid in used_srcs
      or src.uid in repl
      or dst.uid not in top_allocs
      or dst.uid not in binfo.local_allocs
      or dst.uid in binfo.escapes
      or dst.uid in res_bufs
      or dst.uid in alias_assigned
      or dst.uid in impure_all
      or binfo.store_counts.get(dst.uid, 0) != 1
      or binfo.may_alias({dst.uid}, {src.uid})
    ):
      continue
    alloc_idx, alloc_stmt = top_allocs[dst.uid]
    if alloc_idx >= i:
      continue
    if alloc_stmt.zero:
      if not (
        facts.same_expr(dst_idx, _row_major_index(st.index, st.shape))
        and facts.same_expr(iprod(st.shape), alloc_stmt.count)
      ):
        continue
    # dst must not be referenced before the copy (except its Alloc) and must not be written elsewhere
    if any(dst.uid in stmt_refs[j] for j in range(i) if j != alloc_idx):
      continue
    if any(dst.uid in stmt_writes[j] for j in range(len(body)) if j != i):
      continue
    # Find last non-Release use of dst after the copy
    last_use_idx: int | None = None
    for j in range(i + 1, len(body)):
      if isinstance(body[j], ir.Release) and body[j].var.uid == dst.uid:  # type: ignore[union-attr]
        continue
      if dst.uid in stmt_refs[j]:
        last_use_idx = j
    if last_use_idx is None:
      continue
    # src must not be redefined or mutated (directly or via alias) in (i, last_use_idx]
    src_defs = buf_defs.get(src.uid, ())
    if -1 in src_defs or any(i < d <= last_use_idx for d in src_defs):
      continue
    if any(binfo.may_alias(stmt_writes[j], {src.uid}) for j in range(i + 1, last_use_idx + 1)):
      continue
    # Check Release lifetime of src (and its root allocation, if any)
    src_root = binfo.root_alloc.get(src.uid, src.uid)
    src_rels = list(rel_pos.get(src.uid, ()))
    if src_root != src.uid:
      src_rels.extend(rel_pos.get(src_root, ()))
    if any(r < 0 or r <= i for r in src_rels):
      continue
    for r in src_rels:
      if r <= last_use_idx:
        prev_target = relocate_releases.get(r, -1)
        if last_use_idx > prev_target:
          relocate_releases[r] = last_use_idx

    repl[dst.uid] = src
    drop_copy_indices.add(i)
    used_srcs.add(src.uid)

  if not repl:
    return False

  # Rebuild fn.body: drop copy maps, relocate early top-level Release(src) after last_use_idx
  inserts_after: dict[int, list[ir.Stmt]] = {}
  for r_idx, after_idx in relocate_releases.items():
    inserts_after.setdefault(after_idx, []).append(body[r_idx])
  new_body: list[ir.Stmt] = []
  for idx, st in enumerate(body):
    if idx in drop_copy_indices or idx in relocate_releases:
      continue
    new_body.append(st)
    if idx in inserts_after:
      new_body.extend(inserts_after[idx])
  fn.body[:] = new_body
  drop_buffers(fn, set(repl), drop_allocs=True)
  _subst_buf_vars_in_stmts(fn.body, repl)  # type: ignore[arg-type]
  return True


def normalize(fn: ir.Function, options, ctx=None) -> None:
  """Pre-fusion canonicalization: hoist invariant checks, squeeze unit map axes,
  elide read-only identity copies, and split reductions out of invariant map axes."""
  if not options.fusion:
    return
  for _ in range(3):
    facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    elided = elide_identity_copies(fn, facts, binfo)
    if elided:
      if ctx is not None:
        ctx.notify_block_changed()
      facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
      binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    fn.body[:], changed = normalize_block(fn.body, facts, binfo)
    if changed and ctx is not None:
      ctx.notify_block_changed()
    if not (elided or changed):
      break


__all__ = [
  "elide_identity_copies",
  "hoist_checks_from_op",
  "hoist_invariant_checks",
  "normalize",
  "normalize_block",
  "promote_bijective_scatter",
  "split_invariant_map",
  "squeeze_unit_map",
]
