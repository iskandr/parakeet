"""Unified loop-dependence classification and lifting pass (``ForRange`` -> structured operators).

Replaces ad-hoc sequential loop special cases with one fast, bottom-up, linear-time
(``O(|body|)`` per loop) IR pass running before fusion, monoidal tiling, and pairwise
fold tiling:

1. **Indexed associative updates (``SCATTER`` -> :class:`IndexScatter`):**
   Lifts ``for i in range(0, n): [if cond:] h[idx] op= val`` (including multi-target
   sibling histograms) into :class:`IndexScatter` for ``op in {"add", "mul", "min", "max"}``.
2. **Associative scalar / tuple reductions (``REDUCE`` -> :class:`IndexReduce`):**
   Lifts ``for j in range(start, stop): acc = op(acc, rhs)``, multi-accumulator sums,
   and ``argmin`` / ``argmax`` winner-tuple updates (including seeded ``range(1, m)``
   loops like ``nearest_loop``) into :class:`IndexReduce`.
3. **Independent iteration spaces (``DOALL`` -> :class:`IndexMap(parallel=True)`):**
   Lifts ``for i in range(start, stop): ...`` with zero live loop-carried scalar state
   and provably disjoint per-iteration stores (``base + i * stride + inner_off`` with
   ``0 <= inner_off < stride``) into parallel :class:`IndexMap`.

Running bottom-up (inner loops first, then outer loops) automatically unlocks
multi-core CPU parallelism, GPU execution, cache/SMEM tiling, and pairwise fold
rewrites for plain Python ``for`` loops without special cases.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ndtypes import Bool, BufType, Int64, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import Cloner
from ..syntax.ir import (
  Alloc,
  Assign,
  Break,
  Carry,
  Check,
  Comment,
  Const,
  ErrorInfo,
  Expr,
  Fold,
  ForRange,
  If,
  Incref,
  IndexExpand,
  IndexFilter,
  IndexMap,
  IndexReduce,
  IndexScan,
  IndexScatter,
  IndexWavefront,
  Load,
  Prim,
  ReleaseScope,
  RtCall,
  ScatterUpdate,
  Scope,
  Stmt,
  Store,
  Var,
  While,
)
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, imax, imul, isub
from .analysis import AffineExpr, BufferInfo, IndexFacts, buffer_accesses, is_pure_expr

_SCATTER_OPS = frozenset({"add", "mul", "min", "max"})
_REDUCE_BINOPS = frozenset({"add", "mul", "min", "max"})


# ---------------------------------------------------------------------------
# Small AST / IR walk helpers
# ---------------------------------------------------------------------------


def _used_var_uids_expr(expr: Expr) -> set[int]:
  return {e.uid for e in ir.walk_expr(expr) if isinstance(e, Var)}


def _used_var_uids_stmts(stmts: list[Stmt]) -> set[int]:
  out: set[int] = set()
  for s in ir.walk_stmts(stmts):
    for e in ir.stmt_exprs(s):
      for sub in ir.walk_expr(e):
        if isinstance(sub, Var):
          out.add(sub.uid)
  return out


def _assigned_vars(stmts: list[Stmt]) -> dict[int, Var]:
  out: dict[int, Var] = {}
  for s in ir.walk_stmts(stmts):
    for v in ir.stmt_defs(s):
      out[v.uid] = v
  return out


def _has_forbidden_control(stmts: list[Stmt]) -> bool:
  for s in ir.walk_stmts(stmts):
    if isinstance(s, (Break, While, Incref)):
      return True
    for e in ir.stmt_exprs(s):
      for sub in ir.walk_expr(e):
        if isinstance(sub, RtCall):
          return True
  return False


def _is_const_int(expr: Expr, val: int) -> bool:
  return isinstance(expr, Const) and not isinstance(expr.value, bool) and int(expr.value) == val


def _allocated_buf_uids(stmts: list[Stmt]) -> set[int]:
  """Return UIDs of all buffers allocated inside ``stmts`` (Alloc, IndexFilter, IndexExpand)."""
  uids: set[int] = set()
  for s in ir.walk_stmts(stmts):
    if isinstance(s, Alloc):
      uids.add(s.var.uid)
    elif isinstance(s, IndexFilter):
      uids.add(s.out.uid)
    elif isinstance(s, IndexExpand):
      uids.add(s.offsets.uid)
      for buf, _ in s.values:
        uids.add(buf.uid)
  return uids


def _clone_loop_body(
  body: list[Stmt], old_scope: Scope, new_scope: Scope, cl: Cloner, *, always_release: bool = False
) -> list[Stmt]:
  """Clone ``body`` from ``old_scope`` into ``new_scope``, remapping owned buffers and parent scopes."""
  cl.scopes[id(old_scope)] = new_scope
  new_body = cl.block(body)
  alloc_uids = _allocated_buf_uids(new_body)
  for v in old_scope.owned:
    mapped = cl.m.get(v.uid)
    if isinstance(mapped, Var) and mapped.uid in alloc_uids and mapped not in new_scope.owned:
      new_scope.owned.append(mapped)
  for s in ir.walk_stmts(new_body):
    sc = getattr(s, "scope", None)
    if sc is not None and sc.parent is not None:
      sc.parent = cl.scopes.get(id(sc.parent), sc.parent)
    if isinstance(s, IndexReduce) and s.home is not None:
      s.home = cl.scopes.get(id(s.home), s.home)
  if not new_scope.owned and not always_release:
    new_body = [s for s in new_body if not (isinstance(s, ReleaseScope) and s.scope is new_scope)]
  elif not any(isinstance(s, ReleaseScope) and s.scope is new_scope for s in new_body):
    new_body.append(ReleaseScope(new_scope))
  return new_body


def _strip_dead_outer_assigns(stmts: list[Stmt], dead_uids: set[int]) -> list[Stmt]:
  if not dead_uids:
    return stmts
  out: list[Stmt] = []
  for s in stmts:
    if isinstance(s, Assign) and s.var.uid in dead_uids:
      continue
    if isinstance(s, If):
      s.then = _strip_dead_outer_assigns(s.then, dead_uids)
      s.orelse = _strip_dead_outer_assigns(s.orelse, dead_uids)
    out.append(s)
  return out


def _identity_for_op(op: str, elt: ScalarType) -> Const | None:
  if op == "add":
    return Const(0.0 if elt.kind == "f" else 0, elt)
  if op == "mul":
    return Const(1.0 if elt.kind == "f" else 1, elt)
  if op == "max" and elt.kind == "f":
    return Const(float("-inf"), elt)
  if op == "min" and elt.kind == "f":
    return Const(float("inf"), elt)
  return None


def _is_identity_const(expr: Expr, op: str, elt: ScalarType) -> bool:
  ident = _identity_for_op(op, elt)
  if ident is None or not isinstance(expr, Const):
    return False
  return expr.value == ident.value


def _combine_expr(op: str, a: Var, b: Var, elt: ScalarType) -> Expr:
  if op in ("add", "mul"):
    return ops.prim(op, (a, b), elt)
  if op == "max":
    return ops.select(cmp("gt", b, a), b, a)
  if op == "min":
    return ops.select(cmp("lt", b, a), b, a)
  raise ValueError(f"unsupported reduce op: {op}")


# ---------------------------------------------------------------------------
# Affine slice-disjointness proof for DOALL lifting
# ---------------------------------------------------------------------------


def _inner_var_bounds(stmts: list[Stmt]) -> dict[int, Expr]:
  """Collect upper bounds ``0 <= v < hi`` for loop/operator index vars defined inside ``stmts``."""
  bounds: dict[int, Expr] = {}
  for s in ir.walk_stmts(stmts):
    if isinstance(s, ForRange) and _is_const_int(s.start, 0) and _is_const_int(s.step, 1):
      bounds[s.var.uid] = s.stop
    elif isinstance(s, (IndexMap, IndexReduce, IndexScatter)):
      for iv, dim in zip(s.index, s.shape):
        bounds[iv.uid] = dim
  return bounds


def _local_def_map(stmts: list[Stmt]) -> dict[int, Expr]:
  """Single-assignment scalar definitions within ``stmts`` for index resolution."""
  counts: dict[int, int] = {}
  vals: dict[int, Expr] = {}
  for s in ir.walk_stmts(stmts):
    if isinstance(s, Assign) and not isinstance(s.var.type, BufType):
      counts[s.var.uid] = counts.get(s.var.uid, 0) + 1
      vals[s.var.uid] = s.value
  return {uid: v for uid, v in vals.items() if counts[uid] == 1}


def _resolve_expr(expr: Expr, defs: dict[int, Expr], stop_uids: set[int], depth: int = 12) -> Expr:
  if depth <= 0:
    return expr
  if isinstance(expr, Var):
    if expr.uid in stop_uids:
      return expr
    rhs = defs.get(expr.uid)
    if rhs is not None:
      return _resolve_expr(rhs, defs, stop_uids, depth - 1)
    return expr
  if isinstance(expr, Prim):
    new_args = tuple(_resolve_expr(a, defs, stop_uids, depth - 1) for a in expr.args)
    if any(na is not a for na, a in zip(new_args, expr.args)):
      return Prim(expr.op, new_args, expr.type)
  if isinstance(expr, ir.Cast):
    new_arg = _resolve_expr(expr.arg, defs, stop_uids, depth - 1)
    if new_arg is not expr.arg:
      return ir.Cast(new_arg, expr.type)
  return expr


def _var_factor(uid: int, facts: IndexFacts) -> tuple[str, int]:
  v = facts.vars_by_uid.get(uid)
  if v is not None:
    aff = facts.affine(v)
    if len(aff.terms) == 1 and aff.terms[0][1] == 1 and len(aff.terms[0][0]) == 1 and aff.terms[0][0][0][0] == "v":
      return aff.terms[0][0][0]
  return ("v", uid)


def _split_affine_in_var(
  expr: Expr,
  loop_var: Var,
  facts: IndexFacts,
  inner_bounds: dict[int, Expr],
) -> tuple[AffineExpr, tuple] | None:
  """Decompose ``expr`` as ``base + loop_var * stride + inner_off`` where:

  * ``stride`` is a positive loop-invariant expression (``1`` or an upper bound ``D``),
  * ``0 <= inner_off < stride``, and
  * ``base`` is loop-invariant (contains neither ``loop_var`` nor any inner index var).

  Returns ``(base_poly, stride_key)`` when proven disjoint across iterations of ``loop_var``,
  or ``None`` otherwise.
  """
  if any(isinstance(sub, (Load, RtCall)) for sub in ir.walk_expr(expr)):
    return None
  poly = facts.affine(expr)
  iv_factor = _var_factor(loop_var.uid, facts)

  stride_terms: dict[tuple, int] = {}
  rest_terms: dict[tuple, int] = {}
  for mon, coeff in poly.terms:
    cnt = mon.count(iv_factor)
    if cnt > 1:
      return None  # nonlinear in loop_var
    if cnt == 1:
      rem = tuple(f for f in mon if f != iv_factor)
      stride_terms[rem] = stride_terms.get(rem, 0) + coeff
    else:
      rest_terms[mon] = rest_terms.get(mon, 0) + coeff

  if not stride_terms:
    return None  # does not depend on loop_var
  stride_poly = AffineExpr.from_dict(stride_terms)

  # Separate `rest_terms` into loop-invariant base vs terms referencing inner index vars
  inner_canon = {_var_factor(uid, facts)[1]: (uid, hi) for uid, hi in inner_bounds.items()}
  base_terms: dict[tuple, int] = {}
  inner_terms: dict[tuple, int] = {}
  for mon, coeff in rest_terms.items():
    if any(f[0] == "v" and f[1] in inner_canon for f in mon):
      inner_terms[mon] = inner_terms.get(mon, 0) + coeff
    else:
      base_terms[mon] = base_terms.get(mon, 0) + coeff

  base_poly = AffineExpr.from_dict(base_terms)

  # Case 1: zero inner offset (e.g. `out[base + i * stride]` with positive constant or dim stride)
  if not inner_terms:
    c_stride = stride_poly.is_const()
    if c_stride is not None:
      if c_stride == 0:
        return None
      return base_poly, ("const", c_stride)
    # Single positive dimension variable stride (e.g. `i * D` with D > 0)
    if len(stride_poly.terms) == 1 and stride_poly.terms[0][1] > 0:
      return base_poly, ("poly", stride_poly)
    return None

  # Case 2: 1D inner slice `base + i * D + k` where `0 <= k < D` and `stride == D`
  if len(inner_terms) == 1:
    (in_mon, in_coeff) = next(iter(inner_terms.items()))
    if in_coeff == 1 and len(in_mon) == 1 and in_mon[0][0] == "v" and in_mon[0][1] in inner_canon:
      _, hi_expr = inner_canon[in_mon[0][1]]
      hi_poly = facts.affine(hi_expr)
      if stride_poly == hi_poly:
        return base_poly, ("poly", stride_poly)

  # Case 3: 2D inner slice `base + i * (D1 * D2) + k1 * D2 + k2` where `0 <= k1 < D1`, `0 <= k2 < D2`
  if len(inner_terms) == 2:
    # Check if inner_terms is `k1 * D2 + k2` with `stride == D1 * D2`
    unit_k = None
    scaled_k = None
    for mon, coeff in inner_terms.items():
      if coeff != 1:
        return None
      in_fs = [f for f in mon if f[0] == "v" and f[1] in inner_canon]
      if len(in_fs) != 1:
        return None
      if len(mon) == 1:
        unit_k = in_fs[0][1]
      else:
        scaled_k = (in_fs[0][1], tuple(f for f in mon if f != in_fs[0]))
    if unit_k is not None and scaled_k is not None:
      k1_uid, scale_mon = scaled_k
      _, d2_expr = inner_canon[unit_k]
      _, d1_expr = inner_canon[k1_uid]
      if AffineExpr(((scale_mon, 1),)) == facts.affine(d2_expr):
        if stride_poly == facts.affine(d1_expr).mul(facts.affine(d2_expr)):
          return base_poly, ("poly", stride_poly)

  return None


# ---------------------------------------------------------------------------
# Case 1: Indexed Associative Scatter (ForRange -> IndexScatter)
# ---------------------------------------------------------------------------


def _dest_size_for_buf(buf: Var, fn: ir.Function, alloc_map: dict[int, Alloc]) -> Expr | None:
  alloc = alloc_map.get(buf.uid)
  if alloc is not None:
    return alloc.count
  for p in fn.params:
    if not isinstance(p, Var) and p.buf.uid == buf.uid and len(p.shape) == 1 and p.strides is None:
      return p.shape[0]
  return None


def _match_rmw_expr(
  val: Expr, buf: Var, idx: Expr, defs: dict[int, Expr], facts: IndexFacts
) -> tuple[str, Expr, set[int]] | None:
  """Match ``op(Load(buf, idx), rhs)`` or ``op(rhs, Load(buf, idx))`` for associative scatter ops.

  Returns ``(op, rhs, rmw_var_uids)`` where ``rmw_var_uids`` are local temp Vars holding the
  matched ``Load(buf, idx)`` that should be removed from the scatter body.
  """
  resolved = _resolve_expr(val, defs, set(), depth=4)
  idx_res = _resolve_expr(idx, defs, set(), depth=8)

  def _match_same_load(e: Expr) -> set[int] | None:
    used_rmw: set[int] = set()
    cur = e
    for _ in range(4):
      if isinstance(cur, Var) and cur.uid in defs:
        used_rmw.add(cur.uid)
        cur = defs[cur.uid]
      else:
        break
    if isinstance(cur, Load) and cur.buf.uid == buf.uid:
      load_idx_res = _resolve_expr(cur.index, defs, set(), depth=8)
      if facts.same_expr(load_idx_res, idx_res):
        return used_rmw
    return None

  if isinstance(resolved, Prim) and resolved.op in _SCATTER_OPS and len(resolved.args) == 2:
    # Check both resolved args AND original args (to capture exact local temp var uids)
    orig_args = val.args if isinstance(val, Prim) and val.op == resolved.op and len(val.args) == 2 else resolved.args
    x, y = orig_args
    rmw_x = _match_same_load(x)
    if rmw_x is not None and not any(
      isinstance(sub, Load) and sub.buf.uid == buf.uid for sub in ir.walk_expr(_resolve_expr(y, defs, set(), 4))
    ):
      return resolved.op, y, rmw_x
    rmw_y = _match_same_load(y)
    if rmw_y is not None and not any(
      isinstance(sub, Load) and sub.buf.uid == buf.uid for sub in ir.walk_expr(_resolve_expr(x, defs, set(), 4))
    ):
      return resolved.op, x, rmw_y
  # Also handle select(rhs > Load(buf, idx), rhs, Load(buf, idx)) -> max (and < -> min)
  if isinstance(resolved, Prim) and resolved.op == "select" and len(resolved.args) == 3:
    orig_args = val.args if isinstance(val, Prim) and val.op == "select" and len(val.args) == 3 else resolved.args
    cond, t_v, f_v = orig_args
    cond_r = _resolve_expr(cond, defs, set(), depth=4)
    if isinstance(cond_r, Prim) and cond_r.op in ("gt", "lt") and len(cond_r.args) == 2:
      ca, cb = cond_r.args
      rmw_f = _match_same_load(f_v)
      rmw_cb = _match_same_load(cb)
      if rmw_f is not None and rmw_cb is not None and facts.same_expr(ca, _resolve_expr(t_v, defs, set(), 4)):
        op = "max" if cond_r.op == "gt" else "min"
        if not any(
          isinstance(sub, Load) and sub.buf.uid == buf.uid for sub in ir.walk_expr(_resolve_expr(t_v, defs, set(), 4))
        ):
          return op, t_v, (rmw_f | rmw_cb)
  return None


def _try_lift_scatter(
  loop: ForRange,
  fn: ir.Function,
  owner: Scope,
  outer_vars: dict[int, Var],
  live_after: set[int],
  buffers: BufferInfo,
  alloc_map: dict[int, Alloc],
  facts: IndexFacts,
) -> list[Stmt] | None:
  """Lift ``for i in range(0, n): [if cond:] h[idx] op= val`` into :class:`IndexScatter`."""
  if not (_is_const_int(loop.start, 0) and _is_const_int(loop.step, 1)):
    return None
  raw_body = [s for s in loop.body if not isinstance(s, (Comment, ReleaseScope))]
  if not raw_body or _has_forbidden_control(raw_body):
    return None
  if loop.scope.owned:
    return None  # keep GPU-safe: no dynamic allocs inside scatter body

  # Allow straight-line Assign/Check/Store (including interleaved multi-histogram updates),
  # plus optionally one trailing If(cond, body_without_else, [])
  body_reads_all = _used_var_uids_stmts(raw_body)
  outer_pre: list[Stmt] = []
  inner_pre: list[Stmt] = []
  store_stmts: list[Store] = []
  where_expr: Expr | None = None

  for idx_s, s in enumerate(raw_body):
    if isinstance(s, (Assign, Check)):
      if where_expr is not None:
        return None
      # Reject live outer scalar mutation
      if isinstance(s, Assign) and s.var.uid in outer_vars:
        if s.var.uid in live_after or s.var.uid in body_reads_all:
          return None
        continue
      outer_pre.append(s)
    elif isinstance(s, Store):
      if where_expr is not None or s.atomic is not None:
        return None
      store_stmts.append(s)
    elif isinstance(s, If) and not s.orelse and idx_s == len(raw_body) - 1 and not store_stmts:
      inner_clean = [t for t in s.then if not isinstance(t, (Comment, ReleaseScope))]
      if not inner_clean:
        return None
      for t in inner_clean:
        if isinstance(t, (Assign, Check)):
          if isinstance(t, Assign) and (t.var.uid in outer_vars or isinstance(t.var.type, BufType)):
            return None
          inner_pre.append(t)
        elif isinstance(t, Store) and t.atomic is None:
          store_stmts.append(t)
        else:
          return None
      where_expr = s.cond
    else:
      return None

  if not store_stmts:
    return None

  pre_stmts = [*outer_pre, *inner_pre]
  defs = _local_def_map(pre_stmts)
  target_bufs: set[int] = set()
  rmw_var_uids: set[int] = set()
  updates: list[ScatterUpdate] = []
  common_idx: Expr | None = None
  common_dest_size: Expr | None = None

  for st in store_stmts:
    if st.buf.uid in target_bufs:
      return None  # multiple stores to the same target buffer in one iteration
    dsize = _dest_size_for_buf(st.buf, fn, alloc_map)
    if dsize is None:
      return None
    matched = _match_rmw_expr(st.value, st.buf, st.index, defs, facts)
    if matched is None:
      return None
    op, rhs, st_rmw_uids = matched
    if not is_pure_expr(rhs):
      return None
    if common_idx is None:
      common_idx = st.index
      common_dest_size = dsize
    else:
      if not facts.same_expr(_resolve_expr(common_idx, defs, set(), 8), _resolve_expr(st.index, defs, set(), 8)):
        return None
      if not facts.same_expr(common_dest_size, dsize):
        return None
    target_bufs.add(st.buf.uid)
    rmw_var_uids.update(st_rmw_uids)
    updates.append(ScatterUpdate(buf=st.buf, value=rhs, op=op))

  assert common_idx is not None and common_dest_size is not None

  # Drop the matched RMW Load assignments from pre_stmts and verify no remaining stmt or expr
  # references those removed RMW vars or loads any target buffer!
  outer_kept = [s for s in outer_pre if not (isinstance(s, Assign) and s.var.uid in rmw_var_uids)]
  inner_kept = [s for s in inner_pre if not (isinstance(s, Assign) and s.var.uid in rmw_var_uids)]
  kept_pre = [*outer_kept, *inner_kept]
  if _used_var_uids_stmts(kept_pre) & rmw_var_uids:
    return None
  if where_expr is not None and (_used_var_uids_expr(where_expr) & rmw_var_uids):
    return None
  if any(_used_var_uids_expr(u.value) & rmw_var_uids for u in updates):
    return None

  other_reads: set[int] = set()
  for s in kept_pre:
    for e in ir.stmt_exprs(s):
      for sub in ir.walk_expr(e):
        if isinstance(sub, Load):
          if sub.buf.uid in target_bufs:
            return None
          other_reads.add(sub.buf.uid)
  if where_expr is not None:
    for sub in ir.walk_expr(where_expr):
      if isinstance(sub, Load):
        if sub.buf.uid in target_bufs:
          return None
        other_reads.add(sub.buf.uid)
  for u in updates:
    for sub in ir.walk_expr(u.value):
      if isinstance(sub, Load):
        if sub.buf.uid in target_bufs:
          return None
        other_reads.add(sub.buf.uid)
  if buffers.may_alias(other_reads, target_bufs):
    return None

  # If common_idx IS injective in loop.var (e.g. out[i] += v[i]), let DOALL IndexMap handle it
  # (zero privatization/atomics!).
  if _split_affine_in_var(_resolve_expr(common_idx, defs, {loop.var.uid}, 6), loop.var, facts, {}) is not None:
    return None

  def _dedup_checks(stmts_in: list[Stmt]) -> list[Stmt]:
    seen_chks: set[object] = set()
    res: list[Stmt] = []
    for st_i in stmts_in:
      if isinstance(st_i, Check):
        ck = (st_i.err.exc, facts.expr_key(_resolve_expr(st_i.cond, defs, set(), 8)))
        if ck in seen_chks:
          continue
        seen_chks.add(ck)
      res.append(st_i)
    return res

  n = Var("n_scat", I)
  iv = Var(loop.var.name, I)
  sc = Scope("scatter", parent=owner)
  cl = Cloner({loop.var.uid: iv})
  new_body = cl.block(_dedup_checks(outer_kept))
  if where_expr is not None:
    new_where: Expr | None = cl.expr(where_expr)
    inner_dedup = _dedup_checks(inner_kept)
    if inner_dedup:
      then_blk = cl.block(inner_dedup)
      else_blk: list[Stmt] = []
      seen_else: set[int] = set()
      for st_i in inner_dedup:
        if isinstance(st_i, Assign) and st_i.var.uid not in seen_else:
          seen_else.add(st_i.var.uid)
          vt = st_i.var.type
          assert isinstance(vt, ScalarType)
          zval: object = False if vt.kind == "b" else (0.0 if vt.kind == "f" else 0)
          else_blk.append(Assign(cl.var(st_i.var), Const(zval, vt)))
      new_body.append(If(new_where, then_blk, else_blk))
    new_target = ops.select(new_where, cl.expr(common_idx), ZERO)
  else:
    new_where = None
    new_target = cl.expr(common_idx)
  new_updates = [ScatterUpdate(buf=u.buf, value=cl.expr(u.value), op=u.op) for u in updates]
  if new_body and not any(isinstance(s, ReleaseScope) and s.scope is sc for s in new_body):
    new_body.append(ReleaseScope(sc))
  return [
    Assign(n, imax(loop.stop, ZERO)),
    IndexScatter(
      shape=(n,),
      index=(iv,),
      body=new_body,
      dest_size=common_dest_size,
      target=new_target,
      updates=new_updates,
      scope=sc,
      parallel=True,
      loc=None,
      where=new_where,
    ),
  ]


# ---------------------------------------------------------------------------
# Case 2: Associative Scalar / Multi / Argmin-Argmax Reduction (ForRange -> IndexReduce)
# ---------------------------------------------------------------------------


@dataclass
class _ScalarReduceSpec:
  acc_var: Var
  op: str
  rhs: Expr


@dataclass
class _ArgReduceSpec:
  val_var: Var
  idx_var: Var
  op: str  # "argmin" | "argmax"
  cand_val: Expr
  cand_idx: Expr
  nan_prop: bool


def _match_if_minmax(if_stmt: If, acc_var: Var, defs: dict[int, Expr]) -> tuple[str, Expr] | None:
  """Match ``if cand > acc: t = cand else: t = acc`` (and ``<``) returning ``(op, cand)``."""
  if len(if_stmt.then) != 1 or len(if_stmt.orelse) != 1:
    return None
  t_s, e_s = if_stmt.then[0], if_stmt.orelse[0]
  if not (isinstance(t_s, Assign) and isinstance(e_s, Assign) and t_s.var.uid == e_s.var.uid):
    return None
  if not (isinstance(e_s.value, Var) and e_s.value.uid == acc_var.uid):
    return None
  cand = t_s.value
  stop = {acc_var.uid}
  if isinstance(cand, Var):
    stop.add(cand.uid)
  cond = _resolve_expr(if_stmt.cond, defs, stop, 4)
  cand_r = _resolve_expr(cand, defs, stop, 4)
  if isinstance(cond, Prim) and cond.op in ("gt", "lt") and len(cond.args) == 2:
    ca, cb = cond.args
    if isinstance(cb, Var) and cb.uid == acc_var.uid and _expr_equiv_simple(ca, cand_r):
      return ("max" if cond.op == "gt" else "min"), cand
    if isinstance(ca, Var) and ca.uid == acc_var.uid and _expr_equiv_simple(cb, cand_r):
      return ("min" if cond.op == "gt" else "max"), cand
  return None


def _expr_equiv_simple(a: Expr, b: Expr) -> bool:
  if isinstance(a, Var) and isinstance(b, Var):
    return a.uid == b.uid
  if isinstance(a, Const) and isinstance(b, Const):
    return a.value == b.value and a.type == b.type
  if isinstance(a, Prim) and isinstance(b, Prim) and a.op == b.op and len(a.args) == len(b.args):
    return all(_expr_equiv_simple(x, y) for x, y in zip(a.args, b.args))
  return False


def _match_if_argminmax(
  if_stmt: If,
  val_var: Var,
  idx_var: Var,
  defs: dict[int, Expr],
) -> tuple[str, Expr, Expr, bool] | None:
  """Match argmin/argmax winner-tuple update inside ``If``:

  ``if cond(cand_val, val_var): idx_n = cand_idx; val_n = cand_val else: idx_n = idx_var; val_n = val_var``
  """
  if len(if_stmt.then) != 2 or len(if_stmt.orelse) != 2:
    return None
  then_map = {s.var.uid: s.value for s in if_stmt.then if isinstance(s, Assign)}
  else_map = {s.var.uid: s.value for s in if_stmt.orelse if isinstance(s, Assign)}
  if len(then_map) != 2 or set(then_map) != set(else_map):
    return None

  cand_val: Expr | None = None
  cand_idx: Expr | None = None
  for uid, ev in else_map.items():
    if isinstance(ev, Var) and ev.uid == val_var.uid:
      cand_val = then_map[uid]
    elif isinstance(ev, Var) and ev.uid == idx_var.uid:
      cand_idx = then_map[uid]
  if cand_val is None or cand_idx is None:
    return None

  stop = {val_var.uid, idx_var.uid}
  if isinstance(cand_val, Var):
    stop.add(cand_val.uid)
  cond = _resolve_expr(if_stmt.cond, defs, stop, 6)
  cand_val_r = _resolve_expr(cand_val, defs, stop, 6)
  nan_prop = False
  cmp_expr = cond
  # Unwrap NaN-preserving pattern: ((isnan(cand) or (cand < best)) and not(isnan(best)))
  if isinstance(cond, Prim) and cond.op == "and" and len(cond.args) == 2:
    lhs, rhs = cond.args
    if (
      isinstance(rhs, Prim)
      and rhs.op == "not"
      and len(rhs.args) == 1
      and isinstance(rhs.args[0], Prim)
      and rhs.args[0].op == "isnan"
      and isinstance(rhs.args[0].args[0], Var)
      and rhs.args[0].args[0].uid == val_var.uid
      and isinstance(lhs, Prim)
      and lhs.op == "or"
      and len(lhs.args) == 2
    ):
      o0, o1 = lhs.args
      if isinstance(o0, Prim) and o0.op == "isnan" and _expr_equiv_simple(o0.args[0], cand_val_r):
        nan_prop = True
        cmp_expr = o1
      elif isinstance(o1, Prim) and o1.op == "isnan" and _expr_equiv_simple(o1.args[0], cand_val_r):
        nan_prop = True
        cmp_expr = o0

  if isinstance(cmp_expr, Prim) and cmp_expr.op in ("lt", "gt") and len(cmp_expr.args) == 2:
    ca, cb = cmp_expr.args
    if isinstance(cb, Var) and cb.uid == val_var.uid and _expr_equiv_simple(ca, cand_val_r):
      return ("argmin" if cmp_expr.op == "lt" else "argmax"), cand_val, cand_idx, nan_prop
    if isinstance(ca, Var) and ca.uid == val_var.uid and _expr_equiv_simple(cb, cand_val_r):
      return ("argmax" if cmp_expr.op == "lt" else "argmin"), cand_val, cand_idx, nan_prop
  return None


def _expr_equiv_at_zero(
  a: Expr,
  b: Expr,
  defs_a: dict[int, Expr],
  defs_b: dict[int, Expr],
  var_map: dict[int, int],
  zero_uid: int,
  facts: IndexFacts,
  depth: int = 16,
) -> bool:
  """Check whether ``a`` (from seed) equals ``b`` with ``zero_uid`` substituted by ``0``."""
  if depth <= 0:
    return False
  # Unwrap single-assignment local defs in a and b
  while isinstance(a, Var) and a.uid in defs_a and a.uid not in var_map:
    a = defs_a[a.uid]
  while isinstance(b, Var) and b.uid in defs_b and b.uid != zero_uid and b.uid not in var_map.values():
    b = defs_b[b.uid]
  # For integer index expressions, check via affine polynomial after substituting zero_uid -> 0 and var_map
  if (
    not isinstance(a.type, BufType)
    and not isinstance(b.type, BufType)
    and a.type.kind in "iu"
    and b.type.kind in "iu"
    and not any(isinstance(sub, (Load, RtCall)) for sub in ir.walk_expr(a))
    and not any(isinstance(sub, (Load, RtCall)) for sub in ir.walk_expr(b))
  ):
    a_res = _resolve_expr(a, defs_a, set(var_map), 8)
    b_res = _resolve_expr(b, defs_b, {zero_uid, *var_map.values()}, 8)
    # Map paired loop index vars to identical temporary Vars
    pair_vars = {av: Var(f"_iv{idx}", I) for idx, av in enumerate(var_map)}
    ca = Cloner(pair_vars).expr(a_res)
    cb = Cloner({zero_uid: ZERO, **{bv: pair_vars[av] for av, bv in var_map.items()}}).expr(b_res)
    return facts.same_expr(ca, cb)
  if isinstance(a, Const) and isinstance(b, Const):
    return a.value == b.value and a.type == b.type
  if isinstance(a, Var) and isinstance(b, Var):
    if a.uid in var_map:
      return var_map[a.uid] == b.uid
    return a.uid == b.uid
  if isinstance(a, Load) and isinstance(b, Load):
    return a.buf.uid == b.buf.uid and _expr_equiv_at_zero(
      a.index, b.index, defs_a, defs_b, var_map, zero_uid, facts, depth - 1
    )
  if isinstance(a, ir.Cast) and isinstance(b, ir.Cast):
    return a.type == b.type and _expr_equiv_at_zero(a.arg, b.arg, defs_a, defs_b, var_map, zero_uid, facts, depth - 1)
  if isinstance(a, Prim) and isinstance(b, Prim) and a.op == b.op and len(a.args) == len(b.args):
    return all(
      _expr_equiv_at_zero(x, y, defs_a, defs_b, var_map, zero_uid, facts, depth - 1) for x, y in zip(a.args, b.args)
    )
  return False


def _try_collapse_seeded_argreduce(
  prev_stmts: list[Stmt],
  loop: ForRange,
  spec: _ArgReduceSpec,
  core_body: list[Stmt],
  body_defs: dict[int, Expr],
  owner: Scope,
  facts: IndexFacts,
) -> tuple[int, list[Stmt]] | None:
  """Collapse ``[seed at j=0, for j in range(1, M): argmin/argmax]`` into one ``0..M`` ``IndexReduce``.

  Matches the exact pattern of ``nearest_loop`` so downstream ``pairwise_fold`` tiles it on CPU & GPU!
  """
  if not _is_const_int(loop.start, 1):
    return None
  # Check that the last two statements of prev_stmts assign spec.val_var and spec.idx_var (with idx_var = 0)
  if len(prev_stmts) < 3:
    return None
  tail_assigns: dict[int, Assign] = {}
  k = len(prev_stmts) - 1
  while k >= 0 and isinstance(prev_stmts[k], Assign) and prev_stmts[k].var.uid in (spec.val_var.uid, spec.idx_var.uid):
    tail_assigns[prev_stmts[k].var.uid] = prev_stmts[k]
    k -= 1
  if set(tail_assigns) != {spec.val_var.uid, spec.idx_var.uid}:
    return None
  idx_init = tail_assigns[spec.idx_var.uid].value
  if not _is_const_int(idx_init, 0):
    return None
  if not (isinstance(spec.cand_idx, Var) and spec.cand_idx.uid == loop.var.uid):
    return None
  val_init = tail_assigns[spec.val_var.uid].value
  # Verify val_init comes from an inner IndexReduce right before the seed assigns (exact match for j=0)
  if k < 0 or not isinstance(prev_stmts[k], IndexReduce):
    return None
  seed_red = prev_stmts[k]
  if len(seed_red.folds) != 1:
    return None
  if not (isinstance(val_init, Var) and seed_red.folds[0].result.uid == val_init.uid):
    return None
  # Find the matching IndexReduce inside core_body that computes spec.cand_val
  body_reds = [s for s in core_body if isinstance(s, IndexReduce)]
  if len(body_reds) != 1:
    return None
  body_red = body_reds[0]
  if len(body_red.folds) != 1:
    return None
  cand_resolved = _resolve_expr(spec.cand_val, body_defs, {body_red.folds[0].result.uid}, 4)
  if not (isinstance(cand_resolved, Var) and body_red.folds[0].result.uid == cand_resolved.uid):
    return None
  if len(seed_red.shape) != len(body_red.shape) or not all(
    facts.same_expr(a, b) for a, b in zip(seed_red.shape, body_red.shape)
  ):
    return None
  if seed_red.folds[0].op != body_red.folds[0].op:
    return None
  # Walk back past any dead-for-later Assigns and Checks feeding seed_red (keep Checks!)
  cut = k
  kept_checks: list[Stmt] = []
  seed_used = _used_var_uids_stmts([seed_red])
  seed_prefix_assigns: list[Stmt] = []
  while cut > 0:
    st = prev_stmts[cut - 1]
    if isinstance(st, Check):
      kept_checks.append(st)
      cut -= 1
    elif isinstance(st, Assign) and (st.var.uid in seed_used or st.var.uid == spec.val_var.uid):
      seed_prefix_assigns.append(st)
      seed_used |= _used_var_uids_expr(st.value)
      cut -= 1
    else:
      break
  kept_checks.reverse()

  # Prove seed_red's fold value equals body_red's fold value when loop.var == 0!
  defs_a = _local_def_map([*seed_prefix_assigns, *seed_red.body])
  defs_b = _local_def_map(core_body)
  var_map = {ia.uid: ib.uid for ia, ib in zip(seed_red.index, body_red.index)}
  if not _expr_equiv_at_zero(
    seed_red.folds[0].value, body_red.folds[0].value, defs_a, defs_b, var_map, loop.var.uid, facts
  ):
    return None

  # Emit a single 0..M canonical argmin/argmax IndexReduce!
  iv = Var(loop.var.name, I)
  sc = Scope("reduce", parent=owner)
  cl = Cloner({loop.var.uid: iv})
  new_body = _clone_loop_body(core_body, loop.scope, sc, cl)
  new_cand_val = cl.expr(spec.cand_val)

  elt = spec.val_var.type
  best_a, cand_b = Var("best", elt), Var("x", elt)
  where_a, idx_b = Var("where", Int64), Var("idx", Int64)
  cmp_op = "lt" if spec.op == "argmin" else "gt"
  better = ops.prim(cmp_op, (cand_b, best_a), Bool)
  if elt.kind == "f" and spec.nan_prop:
    better = ops.land(ops.lor(better, ops.prim("isnan", (cand_b,), Bool)), ops.lnot(ops.prim("isnan", (best_a,), Bool)))
  take = Var("take", Bool)
  best_res = Var("best", elt)
  arg_res = Var("arg", Int64)
  empty = ErrorInfo("ValueError", f"attempt to get {spec.op} of an empty sequence", None)
  fold = Fold(
    best_res,
    new_cand_val,
    best_a,
    cand_b,
    [Assign(take, better)],
    ops.select(take, cand_b, best_a),
    init=None,
    op=spec.op,
    empty=empty,
    carries=[Carry(arg_res, cast(iv, Int64), where_a, idx_b, ops.select(take, idx_b, where_a))],
  )
  red = IndexReduce((loop.stop,), (iv,), new_body, [fold], sc, owner, False, None)
  repl = [
    *kept_checks,
    red,
    Assign(spec.val_var, best_res),
    Assign(spec.idx_var, cast(arg_res, spec.idx_var.type)),
  ]
  return cut, repl


def _guarded_fold_ops(body, carried):
  """Identify one copy of each incoming accumulator on every branch.

  A pair records the accumulator and the associative operator applied so far.
  An independent value carries no such pair. An incompatible dependency may
  not feed a predicate or any live accumulator.
  """
  invalid = object()

  def dependency(expr, state):
    if isinstance(expr, Var):
      return state.get(expr.uid)
    if isinstance(expr, Prim) and len(expr.args) == 2 and expr.op in _REDUCE_BINOPS:
      deps = [d for arg in expr.args if (d := dependency(arg, state)) is not None]
      if not deps:
        return None
      if len(deps) == 1 and deps[0] is not invalid:
        uid, op = deps[0]
        if op is None or op == expr.op:
          return uid, expr.op
      return invalid
    return invalid if any(state.get(uid) is not None for uid in _used_var_uids_expr(expr)) else None

  def join(a, b):
    if a == b:
      return a
    if a is None or b is None or a is invalid or b is invalid or a[0] != b[0]:
      return invalid
    if a[1] is None:
      return b
    return a if b[1] is None else invalid

  def walk(block, state):
    for node in block:
      if isinstance(node, Assign) and not isinstance(node.var.type, BufType) and is_pure_expr(node.value):
        state[node.var.uid] = dependency(node.value, state)
      elif isinstance(node, If) and dependency(node.cond, state) is None and is_pure_expr(node.cond):
        left, right = walk(node.then, state.copy()), walk(node.orelse, state.copy())
        if left is None or right is None:
          return None
        state = {uid: join(left.get(uid), right.get(uid)) for uid in left.keys() | right.keys()}
      elif isinstance(node, ir.Check) and all(dependency(e, state) is None for e in ir.stmt_exprs(node)):
        continue
      elif not isinstance(node, (Comment, ReleaseScope)):
        return None
    return state

  state = walk(body, {v.uid: (v.uid, None) for v in carried})
  if state is None:
    return None
  operators = []
  for v in carried:
    d = state.get(v.uid)
    if d is None or d is invalid or d[0] != v.uid or d[1] is None or _identity_for_op(d[1], v.type) is None:
      return None
    operators.append(d[1])
  return operators


def _lift_guarded_folds(loop, owner, body, carried):
  if not _is_const_int(loop.start, 0) or not any(isinstance(s, If) for s in body):
    return None
  operators = _guarded_fold_ops(body, carried)
  if operators is None:
    return None
  index, n = Var("i", I), Var("n_red", I)
  scope = Scope("reduce", parent=owner)
  lanes = [Var("contribution", v.type) for v in carried]
  cl = Cloner({loop.var.uid: index, **{v.uid: lane for v, lane in zip(carried, lanes, strict=True)}})
  local = [Assign(lane, _identity_for_op(op, lane.type)) for lane, op in zip(lanes, operators, strict=True)]
  local.extend(_clone_loop_body(body, loop.scope, scope, cl))
  folds, after = [], []
  for v, lane, op in zip(carried, lanes, operators, strict=True):
    a, b, result = (Var(name, v.type) for name in ("left", "right", "reduced"))
    folds.append(Fold(result, lane, a, b, [], _combine_expr(op, a, b, v.type), v, op))
    after.append(Assign(v, result))
  return [
    Assign(n, imax(ZERO, loop.stop)),
    IndexReduce((n,), (index,), local, folds, scope, owner, parallel=True),
    *after,
  ]


def _try_lift_reduce(
  prev_stmts: list[Stmt],
  loop: ForRange,
  owner: Scope,
  outer_vars: dict[int, Var],
  live_after: set[int],
  facts: IndexFacts,
) -> tuple[int, list[Stmt]] | None:
  """Lift an associative scalar / multi-accumulator / argmin-argmax ``ForRange`` to :class:`IndexReduce`.

  Returns ``(keep_prev_count, replacement_stmts)`` where ``prev_stmts[:keep_prev_count]`` is kept
  and ``prev_stmts[keep_prev_count:] + [loop]`` is replaced by ``replacement_stmts``.
  """
  if not _is_const_int(loop.step, 1):
    return None
  raw_body = [s for s in loop.body if not isinstance(s, (Comment, ReleaseScope))]
  if not raw_body or _has_forbidden_control(raw_body):
    return None

  # No stores to outer buffers (or any nested scatters/maps writing outer buffers)
  local_allocs = {v.uid for v in loop.scope.owned}
  _, writes = buffer_accesses(raw_body)
  if writes - local_allocs:
    return None

  # Identify all outer scalar vars assigned inside loop
  assigned_outer: list[Var] = []
  seen_uid: set[int] = set()
  for s in ir.walk_stmts(raw_body):
    if isinstance(s, Assign) and s.var.uid in outer_vars and s.var.uid not in seen_uid:
      if isinstance(s.var.type, BufType):
        return None
      assigned_outer.append(s.var)
      seen_uid.add(s.var.uid)

  if not assigned_outer:
    return None

  # Separate dead outer assigns (e.g. Python loop-var copy `j_37 = i_22` never read)
  body_reads = _used_var_uids_stmts(raw_body)
  live_carried = [v for v in assigned_outer if v.uid in live_after or v.uid in body_reads]
  dead_outer_uids = {v.uid for v in assigned_outer} - {v.uid for v in live_carried}
  if not live_carried:
    return None
  carried_uids = {v.uid for v in live_carried}

  # Strip dead outer assigns from top-level raw_body
  clean_body = _strip_dead_outer_assigns(raw_body, dead_outer_uids)
  guarded = _lift_guarded_folds(loop, owner, clean_body, live_carried)
  if guarded is not None:
    return len(prev_stmts), guarded

  # All updates to live_carried must appear at the end of clean_body as top-level Assign(acc, expr)
  # (each live_carried assigned exactly once in clean_body).
  top_updates: dict[int, tuple[int, Assign]] = {}
  for idx_s, s in enumerate(clean_body):
    if isinstance(s, Assign) and s.var.uid in carried_uids:
      if s.var.uid in top_updates:
        return None
      top_updates[s.var.uid] = (idx_s, s)
  if set(top_updates) != carried_uids:
    return None
  # Ensure no nested assignment to carried_uids inside If/sub-blocks
  for s in clean_body:
    if isinstance(s, Assign) and s.var.uid in carried_uids:
      continue
    if any(isinstance(sub, Assign) and sub.var.uid in carried_uids for sub in ir.walk_stmts([s])):
      return None

  # Build local definition map and transitive carried-state dependence closure so coupled
  # recurrences (like Lorenz RK4 `x2 = x + 0.5*dt*k1; x += ...`) are never mis-lifted!
  non_upd = [s for idx_s, s in enumerate(clean_body) if idx_s not in {p for p, _ in top_updates.values()}]
  defs = _local_def_map(non_upd)
  carried_dep: set[int] = set(carried_uids)
  changed = True
  while changed:
    changed = False
    for s in non_upd:
      if _used_var_uids_stmts([s]) & carried_dep:
        for v in ir.stmt_defs(s):
          if v.uid not in carried_dep:
            carried_dep.add(v.uid)
            changed = True

  # Pattern 1: Argmin / Argmax winner tuple (2 live carried scalars updated by one If)
  if len(live_carried) == 2:
    if_stmts = [(idx_s, s) for idx_s, s in enumerate(clean_body) if isinstance(s, If)]
    if len(if_stmts) == 1:
      if_idx, if_stmt = if_stmts[0]
      if_targets = {s.var.uid for s in if_stmt.then if isinstance(s, Assign)}
      v0, v1 = live_carried[0], live_carried[1]
      # Verify both carried assigns pull directly from the two If targets
      u0 = _resolve_expr(top_updates[v0.uid][1].value, defs, if_targets, 4)
      u1 = _resolve_expr(top_updates[v1.uid][1].value, defs, if_targets, 4)
      if isinstance(u0, Var) and isinstance(u1, Var) and {u0.uid, u1.uid} == if_targets:
        # Try both (val, idx) orientations
        arg_match: _ArgReduceSpec | None = None
        for vv, iv_cand in ((v0, v1), (v1, v0)):
          if iv_cand.type.kind not in "iu":
            continue
          m = _match_if_argminmax(if_stmt, vv, iv_cand, defs)
          if m is not None:
            op, cand_val, cand_idx, nan_prop = m
            # Core body = everything before the If and without carried-dependent statements
            core = [
              s
              for idx_s, s in enumerate(clean_body)
              if idx_s != if_idx
              and idx_s not in {p for p, _ in top_updates.values()}
              and not (isinstance(s, Assign) and (_used_var_uids_expr(s.value) & (carried_dep | if_targets)))
            ]
            if _used_var_uids_stmts(core) & (carried_dep | if_targets):
              continue
            if _used_var_uids_expr(cand_val) & (carried_dep | if_targets) or _used_var_uids_expr(cand_idx) & (
              carried_dep | if_targets
            ):
              continue
            arg_match = _ArgReduceSpec(vv, iv_cand, op, cand_val, cand_idx, nan_prop)
            break
        if arg_match is not None:
          # Try collapsing seeded `range(1, M)` with j=0 seed immediately before loop!
          collapsed = _try_collapse_seeded_argreduce(prev_stmts, loop, arg_match, core, defs, owner, facts)
          if collapsed is not None:
            return collapsed
          # Otherwise lift `for j in range(start, stop)` directly if start == 0
          if _is_const_int(loop.start, 0):
            iv = Var(loop.var.name, I)
            sc = Scope("reduce", parent=owner)
            cl = Cloner({loop.var.uid: iv})
            new_body = _clone_loop_body(core, loop.scope, sc, cl)
            elt = arg_match.val_var.type
            best_a, cand_b = Var("best", elt), Var("x", elt)
            where_a, idx_b = Var("where", Int64), Var("idx", Int64)
            cmp_op = "lt" if arg_match.op == "argmin" else "gt"
            better = ops.prim(cmp_op, (cand_b, best_a), Bool)
            if elt.kind == "f" and arg_match.nan_prop:
              better = ops.land(
                ops.lor(better, ops.prim("isnan", (cand_b,), Bool)), ops.lnot(ops.prim("isnan", (best_a,), Bool))
              )
            take = Var("take", Bool)
            best_res = Var("best", elt)
            arg_res = Var("arg", Int64)
            empty = ErrorInfo("ValueError", f"attempt to get {arg_match.op} of an empty sequence", None)
            fold = Fold(
              best_res,
              cl.expr(arg_match.cand_val),
              best_a,
              cand_b,
              [Assign(take, better)],
              ops.select(take, cand_b, best_a),
              init=None,
              op=arg_match.op,
              empty=empty,
              carries=[
                Carry(
                  arg_res,
                  cast(cl.expr(arg_match.cand_idx), Int64),
                  where_a,
                  idx_b,
                  ops.select(take, idx_b, where_a),
                )
              ],
            )
            # Merge with pre-loop initial seed inside `if stop > 0:` so stop == 0 keeps initial values
            m_better = ops.prim(cmp_op, (best_res, arg_match.val_var), Bool)
            if elt.kind == "f" and arg_match.nan_prop:
              m_better = ops.land(
                ops.lor(m_better, ops.prim("isnan", (best_res,), Bool)),
                ops.lnot(ops.prim("isnan", (arg_match.val_var,), Bool)),
              )
            m_take = Var("take_m", Bool)
            guard_body = [
              IndexReduce((loop.stop,), (iv,), new_body, [fold], sc, owner, False, None),
              Assign(m_take, m_better),
              Assign(arg_match.val_var, ops.select(m_take, best_res, arg_match.val_var)),
              Assign(arg_match.idx_var, ops.select(m_take, cast(arg_res, arg_match.idx_var.type), arg_match.idx_var)),
            ]
            return len(prev_stmts), [If(cmp("gt", loop.stop, ZERO), guard_body, [])]

  # Pattern 2: Standard scalar / multi-accumulator monoids (`add`, `mul`, `min`, `max`)
  if not _is_const_int(loop.start, 0):
    return None
  specs: list[_ScalarReduceSpec] = []
  consumed_ifs: set[int] = set()
  consumed_if_vars: set[int] = set()

  for acc in live_carried:
    _, upd = top_updates[acc.uid]
    # Check binary op: acc = op(acc, rhs) or op(rhs, acc)
    r_val = _resolve_expr(upd.value, defs, carried_uids, 4)
    if isinstance(r_val, Prim) and r_val.op in _REDUCE_BINOPS and len(r_val.args) == 2:
      x, y = r_val.args
      if isinstance(x, Var) and x.uid == acc.uid and not (_used_var_uids_expr(y) & carried_dep):
        specs.append(_ScalarReduceSpec(acc, r_val.op, y))
        continue
      if isinstance(y, Var) and y.uid == acc.uid and not (_used_var_uids_expr(x) & carried_dep):
        specs.append(_ScalarReduceSpec(acc, r_val.op, x))
        continue
    # Check `if cand > acc: m_n = cand else: m_n = acc; acc = m_n`
    matched_if = False
    for idx_s, s in enumerate(clean_body):
      if isinstance(s, If) and len(s.then) == 1 and isinstance(s.then[0], Assign):
        t_uid = s.then[0].var.uid
        u_r = _resolve_expr(upd.value, defs, {t_uid}, 4)
        if isinstance(u_r, Var) and u_r.uid == t_uid:
          mm = _match_if_minmax(s, acc, defs)
          if mm is not None:
            op, cand = mm
            if not (_used_var_uids_expr(cand) & carried_dep):
              specs.append(_ScalarReduceSpec(acc, op, cand))
              consumed_ifs.add(idx_s)
              consumed_if_vars.add(t_uid)
              matched_if = True
              break
    if not matched_if:
      return None

  # Core body = statements not computing or depending on carried state
  upd_indices = {p for p, _ in top_updates.values()} | consumed_ifs
  drop_uids = carried_dep | consumed_if_vars
  core_body: list[Stmt] = []
  for idx_s, s in enumerate(clean_body):
    if idx_s in upd_indices:
      continue
    if isinstance(s, Assign) and (_used_var_uids_expr(s.value) & drop_uids):
      continue
    core_body.append(s)

  if _used_var_uids_stmts(core_body) & drop_uids:
    return None
  if any(_used_var_uids_expr(sp.rhs) & drop_uids for sp in specs):
    return None

  # Build IndexReduce with one Fold per accumulator
  n = Var("n_red", I)
  iv = Var(loop.var.name, I)
  sc = Scope("reduce", parent=owner)
  cl = Cloner({loop.var.uid: iv})
  new_body = _clone_loop_body(core_body, loop.scope, sc, cl)

  # Check if preceding statements initialize acc to the monoid identity so we avoid a redundant post-combine
  prev_init: dict[int, Expr] = {}
  for s in reversed(prev_stmts):
    if isinstance(s, Assign) and s.var.uid in carried_uids and s.var.uid not in prev_init:
      prev_init[s.var.uid] = s.value
    elif isinstance(s, Assign) and s.var.uid not in carried_uids:
      continue
    else:
      break

  folds: list[Fold] = []
  post_assigns: list[Stmt] = []
  for sp in specs:
    elt = sp.acc_var.type
    ident = _identity_for_op(sp.op, elt)
    if ident is None:
      return None
    a_v = Var(f"{sp.acc_var.name}_a", elt)
    b_v = Var(f"{sp.acc_var.name}_b", elt)
    res_v = Var(f"{sp.acc_var.name}_red", elt)
    comb = _combine_expr(sp.op, a_v, b_v, elt)
    folds.append(Fold(res_v, cl.expr(sp.rhs), a_v, b_v, [], comb, init=ident, op=sp.op))
    if sp.acc_var.uid in prev_init and _is_identity_const(prev_init[sp.acc_var.uid], sp.op, elt):
      post_assigns.append(Assign(sp.acc_var, res_v))
    else:
      post_assigns.append(Assign(sp.acc_var, _combine_expr(sp.op, sp.acc_var, res_v, elt)))

  red = IndexReduce((n,), (iv,), new_body, folds, sc, owner, False, None)
  return len(prev_stmts), [Assign(n, imax(loop.stop, ZERO)), red, *post_assigns]


# ---------------------------------------------------------------------------
# Case 3: DOALL Independent Loop (ForRange -> IndexMap(parallel=True))
# ---------------------------------------------------------------------------


def _try_lift_doall(
  loop: ForRange,
  owner: Scope,
  outer_vars: dict[int, Var],
  live_after: set[int],
  buffers: BufferInfo,
  facts: IndexFacts,
  in_parallel: bool,
) -> list[Stmt] | None:
  """Lift a loop-independent ``ForRange`` into ``IndexMap(parallel=True)``."""
  if not _is_const_int(loop.step, 1):
    return None
  raw_body = [s for s in loop.body if not isinstance(s, (Comment, ReleaseScope))]
  if not raw_body or _has_forbidden_control(raw_body):
    return None

  # No live outer scalar variable may be assigned inside the loop
  body_reads = _used_var_uids_stmts(raw_body)
  dead_outer_uids: set[int] = set()
  for s in ir.walk_stmts(raw_body):
    if isinstance(s, Assign) and s.var.uid in outer_vars:
      if isinstance(s.var.type, BufType):
        return None
      if s.var.uid in live_after or s.var.uid in body_reads:
        return None
      dead_outer_uids.add(s.var.uid)

  clean_body = _strip_dead_outer_assigns(raw_body, dead_outer_uids)
  if not clean_body:
    return None

  # Collect buffers allocated strictly inside this loop (private to each iteration)
  private_bufs: set[int] = {v.uid for v in loop.scope.owned} | _allocated_buf_uids(clean_body)

  reads, writes = buffer_accesses(clean_body)
  outer_writes = writes - private_bufs
  if not outer_writes:
    return None  # pure dead loop or no outer effect

  # Reject any nested IndexScatter writing an outer buffer (would race across outer threads)
  for s in ir.walk_stmts(clean_body):
    if isinstance(s, IndexScatter):
      if any(u.buf.uid in outer_writes for u in s.updates):
        return None

  # Other read buffers must not alias any written outer buffer
  other_reads = (reads - private_bufs) - outer_writes
  if buffers.may_alias(other_reads, outer_writes):
    return None

  # Every Store and Load touching an outer written buffer must access a provably disjoint
  # per-iteration slice `base + loop.var * stride + inner_off` with identical (base, stride) per buffer!
  defs = _local_def_map(clean_body)
  inner_bounds = _inner_var_bounds(clean_body)
  stop_uids = {loop.var.uid, *inner_bounds}
  buf_slices: dict[int, tuple[AffineExpr, object]] = {}

  for s in ir.walk_stmts(clean_body):
    if isinstance(s, Store) and s.buf.uid in outer_writes:
      if s.atomic is not None:
        return None
      idx_res = _resolve_expr(s.index, defs, stop_uids, 12)
      sl = _split_affine_in_var(idx_res, loop.var, facts, inner_bounds)
      if sl is None:
        return None
      prev_sl = buf_slices.get(s.buf.uid)
      if prev_sl is not None and prev_sl != sl:
        return None
      buf_slices[s.buf.uid] = sl
    for e in ir.stmt_exprs(s):
      for sub in ir.walk_expr(e):
        if isinstance(sub, Load) and sub.buf.uid in outer_writes:
          idx_res = _resolve_expr(sub.index, defs, stop_uids, 12)
          sl = _split_affine_in_var(idx_res, loop.var, facts, inner_bounds)
          if sl is None:
            return None
          prev_sl = buf_slices.get(sub.buf.uid)
          if prev_sl is not None and prev_sl != sl:
            return None
          buf_slices[sub.buf.uid] = sl

  # Emit IndexMap(parallel=not in_parallel)!
  sc = Scope("map", parent=owner)
  is_zero_start = _is_const_int(loop.start, 0)
  if is_zero_start:
    trip = loop.stop
    iv = Var(loop.var.name, I)
    cl = Cloner({loop.var.uid: iv})
    new_body = _clone_loop_body(clean_body, loop.scope, sc, cl, always_release=True)
    prefix: list[Stmt] = []
  else:
    n = Var("n_doall", I)
    trip = n
    iv = Var(f"{loop.var.name}_iv", I)
    cl = Cloner({loop.var.uid: iadd(loop.start, iv)})
    new_body = _clone_loop_body(clean_body, loop.scope, sc, cl, always_release=True)
    prefix = [Assign(n, imax(isub(loop.stop, loop.start), ZERO))]

  # If this outer loop is lifted to parallel=True, demote directly nested inner ops to sequential
  # (Parakeet's outermost-parallel model avoids nested thread-pool oversubscription).
  if not in_parallel:
    for sub in ir.walk_stmts(new_body):
      if isinstance(sub, (IndexMap, IndexReduce, IndexScatter, IndexFilter, IndexScan)):
        sub.parallel = False

  imap = IndexMap(
    shape=(trip,),
    index=(iv,),
    body=new_body,
    scope=sc,
    ordered=False,
    parallel=not in_parallel,
    loc=None,
  )
  return [*prefix, imap]


_NON_TRAPPING_HOIST_OPS = frozenset(
  {
    "add",
    "sub",
    "mul",
    "neg",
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
    "band",
    "bor",
    "bxor",
    "bnot",
    "shl",
    "shr",
  }
)


def _is_pure_scalar_expr(e: Expr, *, allow_trapping: bool) -> bool:
  for sub in ir.walk_expr(e):
    if isinstance(sub, (Const, Var, ir.Cast)):
      continue
    if isinstance(sub, Prim):
      if allow_trapping or sub.op in _NON_TRAPPING_HOIST_OPS:
        continue
    return False
  return True


def _try_collapse_nested_map(outer: IndexMap, owner: Scope) -> list[Stmt] | None:
  """Collapse rectangular ``IndexMap(outer) -> IndexMap(inner)`` into one multi-D ``IndexMap``.

  When a row-parallel ``par.parfor`` (or lifted DOALL loop) wraps an independent inner loop
  whose trip count does not depend on the outer index (e.g., ``jacobi_par``), collapsing the
  nest exposes the full 2D/ND iteration space to GPU coalesced thread grids and CPU SIMD.
  """
  if outer.ordered or outer.scope.owned:
    return None
  raw = [t for t in outer.body if not (isinstance(t, ReleaseScope) and t.scope is outer.scope)]
  if not raw or not isinstance(raw[-1], IndexMap):
    return None
  inner = raw[-1]
  if inner.ordered or inner.scope.parent is not outer.scope:
    return None
  prefix = raw[:-1]

  dep_uids: set[int] = {v.uid for v in outer.index}
  hoisted: list[Stmt] = []
  pushed: list[Stmt] = []
  for t in prefix:
    if isinstance(t, Comment):
      hoisted.append(t)
      continue
    if not isinstance(t, Assign) or isinstance(t.var.type, BufType):
      return None
    uses = {sub.uid for sub in ir.walk_expr(t.value) if isinstance(sub, Var)}
    if uses & dep_uids:
      if not _is_pure_scalar_expr(t.value, allow_trapping=True):
        return None
      dep_uids.add(t.var.uid)
      pushed.append(t)
    else:
      if not _is_pure_scalar_expr(t.value, allow_trapping=False):
        return None
      hoisted.append(t)

  # Inner shape must be invariant in outer.index (rectangular iteration space)
  for d in inner.shape:
    if any(isinstance(sub, Var) and sub.uid in dep_uids for sub in ir.walk_expr(d)):
      return None

  inner.scope.parent = owner
  collapsed = IndexMap(
    shape=(*outer.shape, *inner.shape),
    index=(*outer.index, *inner.index),
    body=[*pushed, *inner.body],
    scope=inner.scope,
    ordered=False,
    parallel=outer.parallel,
    loc=outer.loc,
  )
  return [*hoisted, collapsed]


# ---------------------------------------------------------------------------
# Case 4: Canonical 2D Causal DP Loop (nested ForRange -> IndexWavefront)
# ---------------------------------------------------------------------------


def _const_pos_int(expr: Expr) -> int | None:
  if isinstance(expr, Const) and not isinstance(expr.value, bool) and int(expr.value) >= 1:
    return int(expr.value)
  return None


def _unwrap_neg_guard(
  expr: Expr,
  defs: dict[int, Expr],
  stop_uids: set[int],
  lower_bounds: dict[int, int],
  facts: IndexFacts,
  *,
  allow_dim_minus_one: tuple[Expr, ...] = (),
  depth: int = 12,
) -> Expr:
  """Resolve ``expr`` through ``defs``, stripping Python negative-index ``select(x < 0, x + D, x)``
  guards whenever ``x >= 0`` is guaranteed by loop lower bounds or a guarded ``D - 1`` check."""
  if depth <= 0:
    return expr
  if isinstance(expr, Var):
    if expr.uid in stop_uids:
      return expr
    rhs = defs.get(expr.uid)
    if rhs is not None:
      return _unwrap_neg_guard(
        rhs, defs, stop_uids, lower_bounds, facts, allow_dim_minus_one=allow_dim_minus_one, depth=depth - 1
      )
    return expr
  if isinstance(expr, Prim) and expr.op == "select" and len(expr.args) == 3:
    cond, t_br, f_br = expr.args
    cond_r = _unwrap_neg_guard(
      cond, defs, stop_uids, lower_bounds, facts, allow_dim_minus_one=allow_dim_minus_one, depth=depth - 1
    )
    f_r = _unwrap_neg_guard(
      f_br, defs, stop_uids, lower_bounds, facts, allow_dim_minus_one=allow_dim_minus_one, depth=depth - 1
    )
    t_r = _unwrap_neg_guard(
      t_br, defs, stop_uids, lower_bounds, facts, allow_dim_minus_one=allow_dim_minus_one, depth=depth - 1
    )
    if (
      isinstance(cond_r, Prim)
      and cond_r.op == "lt"
      and len(cond_r.args) == 2
      and _is_const_int(cond_r.args[1], 0)
      and facts.same_expr(cond_r.args[0], f_r)
      and isinstance(t_r, Prim)
      and t_r.op == "add"
      and len(t_r.args) == 2
      and (facts.same_expr(t_r.args[0], f_r) or facts.same_expr(t_r.args[1], f_r))
    ):
      # Check if f_r is `v - d` with `0 <= d <= lower_bounds[v]`
      f_poly = facts.affine(f_r)
      for uid, lb in lower_bounds.items():
        v = facts.vars_by_uid.get(uid)
        if v is None:
          continue
        diff = facts.affine(v).add(f_poly, -1).is_const()
        if diff is not None and 0 <= diff <= lb:
          return f_r
      # Or `dim - 1` when guarded by a preceding bounds check `0 <= wrapped < dim`
      for dim in allow_dim_minus_one:
        if facts.same_expr(f_r, isub(dim, ONE)):
          return f_r
  if isinstance(expr, Prim):
    new_args = tuple(
      _unwrap_neg_guard(
        a, defs, stop_uids, lower_bounds, facts, allow_dim_minus_one=allow_dim_minus_one, depth=depth - 1
      )
      for a in expr.args
    )
    if any(na is not a for na, a in zip(new_args, expr.args)):
      return Prim(expr.op, new_args, expr.type)
  if isinstance(expr, ir.Cast):
    new_arg = _unwrap_neg_guard(
      expr.arg, defs, stop_uids, lower_bounds, facts, allow_dim_minus_one=allow_dim_minus_one, depth=depth - 1
    )
    if new_arg is not expr.arg:
      return ir.Cast(new_arg, expr.type)
  return expr


def _replace_buf_loads_expr(expr: Expr, buf_uid: int, repl: Expr) -> Expr:
  if isinstance(expr, Load) and expr.buf.uid == buf_uid:
    return repl
  if isinstance(expr, Prim):
    args = tuple(_replace_buf_loads_expr(a, buf_uid, repl) for a in expr.args)
    return expr if all(x is y for x, y in zip(args, expr.args)) else Prim(expr.op, args, expr.type)
  if isinstance(expr, ir.Cast):
    arg = _replace_buf_loads_expr(expr.arg, buf_uid, repl)
    return expr if arg is expr.arg else ir.Cast(arg, expr.type)
  return expr


class _WavefrontBodyCloner(Cloner):
  """Clone a 2D DP inner loop body while replacing causal ``Load(dp_buf, ...)`` with predecessor vars."""

  def __init__(self, subst: dict[int, Expr], dp_uid: int, load_map: dict[int, Var]):
    super().__init__(subst)
    self._dp_uid = dp_uid
    self._load_map = load_map

  def expr(self, e: Expr) -> Expr:
    if isinstance(e, Load) and e.buf.uid == self._dp_uid:
      return self._load_map[id(e)]
    return super().expr(e)


def _try_lift_wavefront(
  outer: ForRange,
  prev_out: list[Stmt],
  post_stmts: list[Stmt],
  fn: ir.Function,
  owner: Scope,
  outer_vars: dict[int, Var],
  live_after: set[int],
  buffers: BufferInfo,
  alloc_map: dict[int, Alloc],
  facts: IndexFacts,
  in_parallel: bool,
) -> tuple[int, list[Stmt]] | None:
  """Lift a canonical 2D causal DP loop into ``IndexWavefront`` with O(min(M, N)) memory.

  Matches::

    dp = np.zeros((M, N), dtype=...)
    for i in range(k_i, M):
      for j in range(k_j, N):
        dp[i, j] = f(dp[i - di, j - dj], ...)   # 0 <= di <= k_i, 0 <= dj <= k_j, (di, dj) != (0, 0)
    ... dp[M - 1, N - 1] ...                    # sole non-escaping read of dp
  """
  if in_parallel or outer.scope.owned:
    return None
  k_i = _const_pos_int(outer.start)
  if k_i is None or k_i > 4 or not _is_const_int(outer.step, 1):
    return None
  outer_clean = [s for s in outer.body if not isinstance(s, (Comment, ReleaseScope))]
  if not outer_clean or not isinstance(outer_clean[-1], ForRange):
    return None
  hoisted_pre: list[Stmt] = []
  for pre in outer_clean[:-1]:
    if not isinstance(pre, Assign) or isinstance(pre.var.type, BufType):
      return None
    if pre.var.uid in outer_vars or outer.var.uid in _used_var_uids_expr(pre.value):
      return None
    if not _is_pure_scalar_expr(pre.value, allow_trapping=False):
      return None
    hoisted_pre.append(pre)
  inner = outer_clean[-1]
  k_j = _const_pos_int(inner.start)
  if k_j is None or k_j > 4 or not _is_const_int(inner.step, 1) or inner.scope.owned:
    return None
  if outer.var.uid in _used_var_uids_expr(inner.stop):
    return None

  inner_clean = [s for s in inner.body if not isinstance(s, (Comment, ReleaseScope))]
  if not inner_clean or _has_forbidden_control(inner_clean):
    return None

  # Inner body must be pure scalar (Assign, If, Check) plus exactly one top-level Store
  stores: list[tuple[int, Store]] = []
  for idx_s, s in enumerate(inner_clean):
    if isinstance(s, Store):
      if s.atomic is not None:
        return None
      stores.append((idx_s, s))
    elif isinstance(s, (Assign, Check)):
      continue
    elif isinstance(s, If):
      for sub in ir.walk_stmts([s]):
        if not isinstance(sub, (Assign, If, Check, Comment, ReleaseScope)):
          return None
    else:
      return None
  if len(stores) != 1:
    return None
  store_pos, dp_store = stores[0]
  dp_buf = dp_store.buf
  if not isinstance(dp_buf.type, BufType):
    return None

  # Reject any outer variable mutation inside inner body
  for s in ir.walk_stmts(inner_clean):
    if isinstance(s, Assign) and s.var.uid in outer_vars:
      return None
  # No reads of dp_buf after the single store within the same iteration
  if any(
    isinstance(sub, Load) and sub.buf.uid == dp_buf.uid
    for s in inner_clean[store_pos + 1 :]
    for e in ir.stmt_exprs(s)
    for sub in ir.walk_expr(e)
  ):
    return None

  # Target buffer must be a zero-initialized local Alloc owned by `owner` and located in `prev_out`
  dp_alloc = alloc_map.get(dp_buf.uid)
  if dp_alloc is None or not dp_alloc.zero or dp_buf not in owner.owned:
    return None
  alloc_idx = next((idx for idx, s in enumerate(prev_out) if s is dp_alloc), None)
  if alloc_idx is None:
    return None

  # dp_buf must not escape in fn.results or alias any other buffer read in the loop
  for r in fn.results:
    if isinstance(r, Expr) and dp_buf.uid in _used_var_uids_expr(r):
      return None
    if isinstance(r, ir.ArrayResult) and r.buf.uid == dp_buf.uid:
      return None
  inner_reads, _ = buffer_accesses(inner_clean)
  other_reads = inner_reads - {dp_buf.uid}
  if buffers.may_alias(other_reads, {dp_buf.uid}):
    return None

  # Verify dp_alloc has count == M * N and dp_store writes to i * N + j
  m_dim, n_dim = outer.stop, inner.stop
  facts_local = facts.fork()
  for pre in hoisted_pre:
    facts_local.record_stmt(pre)
  facts_local.vars_by_uid[outer.var.uid] = outer.var
  facts_local.vars_by_uid[inner.var.uid] = inner.var
  if not facts_local.same_expr(dp_alloc.count, imul(m_dim, n_dim)):
    return None
  defs = _local_def_map(inner_clean)
  stop_uids = {outer.var.uid, inner.var.uid}
  lower_bounds = {outer.var.uid: k_i, inner.var.uid: k_j}

  store_idx_u = _unwrap_neg_guard(dp_store.index, defs, stop_uids, lower_bounds, facts_local)
  expected_store = iadd(imul(outer.var, n_dim), inner.var)
  if not facts_local.same_expr(store_idx_u, expected_store):
    return None
  store_poly = facts_local.affine(store_idx_u)

  # Match every Load(dp_buf, ...) inside inner_clean to a causal offset (di, dj)
  cand_polys = {
    (di, dj): facts_local.affine(iadd(imul(Const(di, I), n_dim), Const(dj, I)))
    for di in range(k_i + 1)
    for dj in range(k_j + 1)
    if (di, dj) != (0, 0)
  }
  load_offsets: dict[int, tuple[int, int]] = {}
  for s in ir.walk_stmts(inner_clean):
    for e in ir.stmt_exprs(s):
      for sub in ir.walk_expr(e):
        if isinstance(sub, Load) and sub.buf.uid == dp_buf.uid:
          idx_u = _unwrap_neg_guard(sub.index, defs, stop_uids, lower_bounds, facts_local)
          diff = store_poly.add(facts_local.affine(idx_u), -1)
          hit = next((off for off, poly in cand_polys.items() if diff == poly), None)
          if hit is None:
            return None
          load_offsets[id(sub)] = hit
  if not load_offsets:
    return None

  # Ensure dp_buf is NEVER referenced anywhere in fn.body outside dp_alloc, outer, and
  # top-level post_stmts Assigns reading exclusively dp[M - 1, N - 1]
  outer_ids = {id(s) for s in ir.walk_stmts([outer])}
  post_ids = {id(s) for s in post_stmts}
  for s in ir.walk_stmts(fn.body):
    if s is dp_alloc or id(s) in outer_ids or id(s) in post_ids:
      continue
    if any(v.uid == dp_buf.uid for v in ir.stmt_defs(s)):
      return None
    if isinstance(s, (Store, Incref, ir.Release)) and getattr(s, "buf", getattr(s, "var", None)) is dp_buf:
      return None
    for e in ir.stmt_exprs(s):
      if any(
        isinstance(sub, (Var, Load)) and (sub.uid if isinstance(sub, Var) else sub.buf.uid) == dp_buf.uid
        for sub in ir.walk_expr(e)
      ):
        return None

  # Validate post_stmts: every reference to dp_buf must be a Load at (M - 1) * N + (N - 1)
  post_defs = _local_def_map(post_stmts)
  corner_expr = iadd(imul(isub(m_dim, ONE), n_dim), isub(n_dim, ONE))
  post_load_stmts: list[int] = []
  for p_idx, s in enumerate(post_stmts):
    mentions_dp = any(
      (isinstance(sub, Var) and sub.uid == dp_buf.uid) or (isinstance(sub, Load) and sub.buf.uid == dp_buf.uid)
      for st in ir.walk_stmts([s])
      for e in ir.stmt_exprs(st)
      for sub in ir.walk_expr(e)
    )
    if not mentions_dp:
      continue
    if not isinstance(s, Assign) or isinstance(s.var.type, BufType):
      return None
    if isinstance(s.value, Var) and s.value.uid == dp_buf.uid:
      return None
    for sub in ir.walk_expr(s.value):
      if isinstance(sub, Load) and sub.buf.uid == dp_buf.uid:
        idx_u = _unwrap_neg_guard(sub.index, post_defs, set(), {}, facts_local, allow_dim_minus_one=(m_dim, n_dim))
        if not facts_local.same_expr(idx_u, corner_expr):
          return None
    post_load_stmts.append(p_idx)
  if not post_load_stmts:
    return None

  # Build IndexWavefront over shifted domain (max(M - k_i, 0), max(N - k_j, 0))
  elt = dp_buf.type.elt
  offsets = tuple(sorted(set(load_offsets.values())))
  offset_to_k = {off: k for k, off in enumerate(offsets)}
  wi = Var("wf_i", I)
  wj = Var("wf_j", I)
  wf_m = Var("wf_m", I)
  wf_n = Var("wf_n", I)
  wf_res = Var("wf_res", elt)
  pred_vars = tuple((Var(f"wf_p{k}", elt),) for k in range(len(offsets)))
  load_map = {lid: pred_vars[offset_to_k[off]][0] for lid, off in load_offsets.items()}

  wf_scope = Scope("wavefront", parent=owner)
  cl = _WavefrontBodyCloner(
    {outer.var.uid: iadd(wi, outer.start), inner.var.uid: iadd(wj, inner.start)},
    dp_buf.uid,
    load_map,
  )
  body_without_store = [s for idx_s, s in enumerate(inner_clean) if idx_s != store_pos]
  wf_body = _clone_loop_body(body_without_store, inner.scope, wf_scope, cl)
  next_val = cast(cl.expr(dp_store.value), elt)

  zero_val: object = False if elt.kind == "b" else (0.0 if elt.kind == "f" else 0)
  zero_c = Const(zero_val, elt)
  wf = IndexWavefront(
    shape=(wf_m, wf_n),
    coords=(wi, wj),
    offsets=offsets,
    predecessors=pred_vars,
    boundaries=((zero_c,),) * len(offsets),
    initial=(zero_c,),
    body=wf_body,
    next_vals=(next_val,),
    results=(wf_res,),
    scope=wf_scope,
    normal=(1, 1),
    loc=None,
  )

  # Replace matched post-loop Loads with wf_res and eliminate the dead O(M * N) dp_buf allocation
  for p_idx in post_load_stmts:
    orig = post_stmts[p_idx]
    assert isinstance(orig, Assign)
    post_stmts[p_idx] = Assign(orig.var, _replace_buf_loads_expr(orig.value, dp_buf.uid, wf_res))
  owner.owned.remove(dp_buf)

  return alloc_idx, [
    *hoisted_pre,
    Assign(wf_m, imax(isub(m_dim, outer.start), ZERO)),
    Assign(wf_n, imax(isub(n_dim, inner.start), ZERO)),
    wf,
  ]


# ---------------------------------------------------------------------------
# Bottom-up block driver
# ---------------------------------------------------------------------------


def _lift_block(
  stmts: list[Stmt],
  fn: ir.Function,
  owner: Scope,
  outer_vars: dict[int, Var],
  live_out: set[int],
  buffers: BufferInfo,
  alloc_map: dict[int, Alloc],
  facts: IndexFacts,
  in_parallel: bool,
) -> list[Stmt]:
  """Walk ``stmts`` bottom-up, lifting eligible ``ForRange`` loops into structured operators."""
  # Precompute suffix live-variable sets in O(n) backward pass
  n = len(stmts)
  suffix_live: list[set[int]] = [set() for _ in range(n + 1)]
  suffix_live[n] = set(live_out)
  for k in range(n - 1, -1, -1):
    suffix_live[k] = suffix_live[k + 1] | _used_var_uids_stmts([stmts[k]])

  out: list[Stmt] = []
  cur_vars = dict(outer_vars)

  for k, s in enumerate(stmts):
    live_after = suffix_live[k + 1]

    # First recurse bottom-up into nested blocks
    if isinstance(s, If):
      s.then = _lift_block(s.then, fn, owner, cur_vars, live_after, buffers, alloc_map, facts.fork(), in_parallel)
      s.orelse = _lift_block(s.orelse, fn, owner, cur_vars, live_after, buffers, alloc_map, facts.fork(), in_parallel)
      out.append(s)
      cur_vars.update(_assigned_vars([s]))
      continue

    if isinstance(s, IndexMap):
      sub_vars = dict(cur_vars)
      for iv in s.index:
        sub_vars[iv.uid] = iv
      s.body = _lift_block(
        s.body, fn, s.scope, sub_vars, set(), buffers, alloc_map, facts.fork(), in_parallel or s.parallel
      )
      collapsed = _try_collapse_nested_map(s, owner)
      if collapsed is not None:
        out.extend(collapsed)
        cur_vars.update(_assigned_vars(collapsed))
      else:
        out.append(s)
      continue

    if isinstance(s, ForRange):
      # Recurse into loop body first (bottom-up!)
      sub_vars = dict(cur_vars)
      sub_vars[s.var.uid] = s.var
      # Inside the loop, variables read by subsequent iterations are live at the end of body
      loop_live = live_after | _used_var_uids_stmts(s.body)
      s.body = _lift_block(s.body, fn, s.scope, sub_vars, loop_live, buffers, alloc_map, facts.fork(), in_parallel)

      # Now try lifting this ForRange:
      # 1. Indexed associative scatter (h[idx[i]] += val[i])
      lifted = _try_lift_scatter(s, fn, owner, cur_vars, live_after, buffers, alloc_map, facts)
      if lifted is not None:
        out.extend(lifted)
        cur_vars.update(_assigned_vars(lifted))
        continue

      # 2. Associative scalar / multi / argmin-argmax reduction
      red_res = _try_lift_reduce(out, s, owner, cur_vars, live_after, facts)
      if red_res is not None:
        keep_n, repl = red_res
        out = out[:keep_n]
        out.extend(repl)
        cur_vars.update(_assigned_vars(repl))
        continue

      # 3. DOALL independent parallel loop
      doall = _try_lift_doall(s, owner, cur_vars, live_after, buffers, facts, in_parallel)
      if doall is not None:
        if isinstance(doall[-1], IndexMap):
          collapsed = _try_collapse_nested_map(doall[-1], owner)
          if collapsed is not None:
            doall = [*doall[:-1], *collapsed]
        out.extend(doall)
        cur_vars.update(_assigned_vars(doall))
        continue

      # 4. Canonical 2D causal DP nest -> IndexWavefront
      post_slice = stmts[k + 1 :]
      wf_res = _try_lift_wavefront(
        s, out, post_slice, fn, owner, cur_vars, live_after, buffers, alloc_map, facts, in_parallel
      )
      if wf_res is not None:
        alloc_idx, repl = wf_res
        del out[alloc_idx]
        stmts[k + 1 :] = post_slice
        out.extend(repl)
        cur_vars.update(_assigned_vars(repl))
        continue

      out.append(s)
      cur_vars.update(_assigned_vars([s]))
      continue

    out.append(s)
    cur_vars.update(_assigned_vars([s]))

  return out


def lift_loops(fn: ir.Function, options=None) -> None:
  """Lift eligible sequential ``ForRange`` loops in ``fn`` into ``IndexScatter``, ``IndexReduce``, and ``IndexMap``."""
  buffers = BufferInfo.analyze(fn)
  alloc_map = {s.var.uid: s for s in ir.walk_stmts(fn.body) if isinstance(s, Alloc)}
  facts = IndexFacts.from_function(fn)
  param_vars: dict[int, Var] = {}
  for p in fn.params:
    if isinstance(p, Var):
      param_vars[p.uid] = p
    else:
      param_vars[p.buf.uid] = p.buf
      param_vars[p.offset.uid] = p.offset
      for d in p.shape:
        param_vars[d.uid] = d
      if p.strides is not None:
        for st in p.strides:
          param_vars[st.uid] = st

  result_uids: set[int] = set()
  for r in fn.results:
    if isinstance(r, Expr):
      result_uids.update(_used_var_uids_expr(r))
    elif isinstance(r, ir.ArrayResult):
      result_uids.add(r.buf.uid)
      result_uids.update(_used_var_uids_expr(r.offset))
      for d in r.shape:
        result_uids.update(_used_var_uids_expr(d))
      for st in r.strides:
        result_uids.update(_used_var_uids_expr(st))
    else:
      for name in getattr(type(r), "__dataclass_fields__", ()):
        val = getattr(r, name)
        if isinstance(val, Expr):
          result_uids.update(_used_var_uids_expr(val))
        elif isinstance(val, (tuple, list)):
          for item in val:
            if isinstance(item, Expr):
              result_uids.update(_used_var_uids_expr(item))

  fn.body = _lift_block(fn.body, fn, fn.scope, param_vars, result_uids, buffers, alloc_map, facts, in_parallel=False)


__all__ = ["lift_loops"]
