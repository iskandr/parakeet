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

import itertools
import math
from dataclasses import dataclass

import numpy as np

from ..ndtypes import Bool, BufType, Int64, ScalarType
from ..ssa.ir import VALID_SCATTER_OPS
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
  Release,
  ReleaseScope,
  RtCall,
  ScatterUpdate,
  Scope,
  Stmt,
  Store,
  Var,
  While,
)
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, imax, imul, iprod, isub
from .algebraic_properties import (
  CoupledGroupLaw,
  _equal_under_ties,
  _eval_ir_block_sym,
  _prim_identity,
  _simplify_in_world,
  _sym_const_for_type,
  _sym_equal,
  _sym_equiv_all_worlds,
  _sym_var_for_type,
  _SymOverflow,
  _weak_orderings,
  analyze_combiner_ir,
  is_associative_primitive,
  lookup_primitive_axiom,
)
from .analysis import AffineExpr, BufferInfo, IndexFacts, buffer_accesses, is_pure_expr

_PRIMITIVE_SCATTER_OPS = VALID_SCATTER_OPS - frozenset({"fold", "fold_carry", "assign"})
_COMBINER_LAW_CACHE: dict[object, tuple[CoupledGroupLaw, ...]] = {}
_COMBINER_CACHE_LIMIT = 2048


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


def _const_for_identity(val: object, elt: ScalarType) -> Const | None:
  """Convert a scalar algebraic identity value into a typed ``ir.Const``."""
  if val is None:
    return None
  st = elt.strong
  if st.kind == "b":
    return Const(bool(val), elt)
  if st.kind == "f":
    return Const(float(val), elt)
  if st.kind in "iu":
    try:
      iv = int(val)
    except (TypeError, ValueError, OverflowError):
      return None
    if st.kind == "u" and iv < 0:
      iv = int(np.array(iv).astype(st.name))
    return Const(iv, elt)
  return None


def _identity_for_op(op: str, elt: ScalarType) -> Const | None:
  val = _prim_identity(op, elt)
  if val is not None:
    return _const_for_identity(val, elt)
  st = elt.strong
  if op in ("min", "max") and st.kind in "iu":
    info = np.iinfo(st.name)
    return Const(int(info.max if op == "min" else info.min), elt)
  return None


def _is_identity_const(expr: Expr, ident_val: object, elt: ScalarType) -> bool:
  if ident_val is None or not isinstance(expr, Const):
    return False
  ident = _const_for_identity(ident_val, elt)
  if ident is None:
    return False
  ev, iv = expr.value, ident.value
  if isinstance(ev, float) and isinstance(iv, float):
    if math.isnan(ev) or math.isnan(iv):
      return False
    return ev == iv
  return ev == iv


def _combine_expr(op: str, a: Var, b: Var, elt: ScalarType) -> Expr:
  if op in ("add", "mul", "and", "or", "bitand", "bitor", "bitxor"):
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
) -> tuple[str, Expr, set[int], Fold | None, bool, bool] | None:
  """Match associative read-modify-write updates on ``Load(buf, idx)``.

  Queries :func:`lookup_primitive_axiom` for binary primitive RMW updates and falls back to
  general :func:`analyze_combiner_ir` verification for arbitrary pure custom scalar RMW
  expressions (returning ``op="fold"`` with the proven :class:`Fold` combiner).

  Returns ``(op, rhs, rmw_var_uids, fold, associative, commutative)`` where ``rmw_var_uids``
  are local temp Vars holding the matched ``Load(buf, idx)`` that should be removed from the
  scatter body.
  """
  resolved = _resolve_expr(val, defs, set(), depth=4)
  idx_res = _resolve_expr(idx, defs, set(), depth=8)
  buf_elt = buf.type.elt if isinstance(buf.type, BufType) else buf.type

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

  def _make_prim_result(op: str, rhs_expr: Expr, rmw_uids: set[int], assoc: bool, comm: bool):
    if op in _PRIMITIVE_SCATTER_OPS:
      return op, rhs_expr, rmw_uids, None, assoc, comm
    a_v = Var("sc_a", buf_elt)
    b_v = Var("sc_b", buf_elt)
    r_v = Var("sc_r", buf_elt)
    fld = Fold(r_v, rhs_expr, a_v, b_v, [], ops.prim(op, (a_v, b_v), buf_elt), init=None, op="structured")
    return "fold", rhs_expr, rmw_uids, fld, assoc, comm

  if isinstance(resolved, Prim) and len(resolved.args) == 2:
    ax = lookup_primitive_axiom(resolved.op, buf_elt)
    if ax is not None and ax.associative.holds:
      # Check both resolved args AND original args (to capture exact local temp var uids)
      orig_args = val.args if isinstance(val, Prim) and val.op == resolved.op and len(val.args) == 2 else resolved.args
      x, y = orig_args
      rmw_x = _match_same_load(x)
      if rmw_x is not None and not any(
        isinstance(sub, Load) and sub.buf.uid == buf.uid for sub in ir.walk_expr(_resolve_expr(y, defs, set(), 4))
      ):
        return _make_prim_result(resolved.op, y, rmw_x, ax.associative.holds, ax.commutative.holds)
      rmw_y = _match_same_load(y)
      if (
        rmw_y is not None
        and ax.commutative.holds
        and not any(
          isinstance(sub, Load) and sub.buf.uid == buf.uid for sub in ir.walk_expr(_resolve_expr(x, defs, set(), 4))
        )
      ):
        return _make_prim_result(resolved.op, x, rmw_y, ax.associative.holds, ax.commutative.holds)

  # Also handle select(rhs > Load(buf, idx), rhs, Load(buf, idx)) -> max (and < -> min)
  # Only for non-float buffers: on floats, select(rhs > old, rhs, old) ignores rhs=NaN,
  # whereas ScatterUpdate(op="max"/"min") uses NaN-propagating Prim("max"/"min").
  if (
    buf_elt.kind != "f"
    and isinstance(resolved, Prim)
    and resolved.op == "select"
    and resolved.type.kind != "f"
    and len(resolved.args) == 3
  ):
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
          return op, t_v, (rmw_f | rmw_cb), None, True, True

  # General custom pure scalar RMW combiner (e.g. out[k] = out[k] + v + out[k] * v):
  # replace every matched Load(buf, idx) with `a_v` and the unique external operand with `b_v`,
  # then certify associativity + commutativity via analyze_combiner_ir.
  if isinstance(buf_elt, ScalarType):
    rmw_uids_custom: set[int] = set()
    ext_vars: list[Var] = []
    ext_uids: set[int] = set()
    a_v = Var("sc_a", buf_elt)
    valid_custom = True

    def _subst_old(e: Expr, depth: int = 0) -> Expr:
      nonlocal valid_custom
      if not valid_custom or depth > 12:
        valid_custom = False
        return e
      matched_u = _match_same_load(e)
      if matched_u is not None:
        rmw_uids_custom.update(matched_u)
        return a_v
      if isinstance(e, Load):
        if e.buf.uid == buf.uid:
          valid_custom = False
          return e
        valid_custom = False
        return e
      if isinstance(e, Var):
        if e.uid in defs:
          sub_def = defs[e.uid]
          if any(
            isinstance(n, Load) and n.buf.uid == buf.uid for n in ir.walk_expr(_resolve_expr(sub_def, defs, set(), 6))
          ):
            rmw_uids_custom.add(e.uid)
            return _subst_old(sub_def, depth + 1)
        if e.uid not in ext_uids:
          ext_uids.add(e.uid)
          ext_vars.append(e)
        return e
      if isinstance(e, Const):
        return e
      if isinstance(e, ir.Cast):
        return ir.Cast(_subst_old(e.arg, depth + 1), e.type)
      if isinstance(e, Prim):
        return Prim(e.op, tuple(_subst_old(a, depth + 1) for a in e.args), e.type)
      valid_custom = False
      return e

    cand_expr = _subst_old(val)
    # Floating-point select(cond, x, y) (e.g. select(v > old, v, old)) has
    # asymmetric IEEE-754 NaN tie-breaking and is neither associative nor
    # commutative when NaN is present; keep it sequential rather than lifting
    # to unordered IndexScatter.
    has_float_select = buf_elt.kind == "f" and any(
      isinstance(n, Prim) and n.op == "select" for n in ir.walk_expr(cand_expr)
    )
    if (
      valid_custom
      and not has_float_select
      and rmw_uids_custom
      and len(ext_vars) == 1
      and ext_vars[0].type.strong is buf_elt.strong
      and cand_expr.type.strong is buf_elt.strong
    ):
      rhs_var = ext_vars[0]
      b_v = Var("sc_b", buf_elt)
      comb_expr = Cloner({rhs_var.uid: b_v}).expr(cand_expr)
      laws = _analyze_combiner_cached([], [a_v], [b_v], [comb_expr])
      if len(laws) == 1 and laws[0].associative and laws[0].commutative:
        r_v = Var("sc_r", buf_elt)
        tmp_c = Var("sc_c", buf_elt)
        fld = Fold(
          result=r_v,
          value=rhs_var,
          a=a_v,
          b=b_v,
          combine=[Assign(tmp_c, comb_expr)],
          combined=tmp_c,
          init=None,
          op=laws[0].canonical_op or "structured",
        )
        return "fold", rhs_var, rmw_uids_custom, fld, True, True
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
  in_parallel: bool = False,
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
    op, rhs, st_rmw_uids, u_fold, u_assoc, u_comm = matched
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
    updates.append(ScatterUpdate(buf=st.buf, value=rhs, op=op, fold=u_fold, associative=u_assoc, commutative=u_comm))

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
  new_updates = [
    ScatterUpdate(
      buf=u.buf,
      value=cl.expr(u.value),
      op=u.op,
      fold=u.fold,
      associative=u.associative,
      commutative=u.commutative,
    )
    for u in updates
  ]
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
      parallel=(not in_parallel) and all(u.associative and u.commutative for u in new_updates),
      loc=None,
      where=new_where,
    ),
  ]


# ---------------------------------------------------------------------------
# Case 2: General Associative Scalar & Coupled Reduction (ForRange -> IndexReduce)
# ---------------------------------------------------------------------------


@dataclass
class _ArgReduceSpec:
  val_var: Var
  idx_var: Var
  op: str  # "argmin" | "argmax"
  cand_val: Expr
  cand_idx: Expr
  nan_prop: bool


@dataclass
class _GeneralReduceSpec:
  """Certified associative monoid (scalar or coupled) for one coupled group of carried vars."""

  acc_vars: list[Var]  # [primary, *carries]
  elem_exprs: list[Expr]  # per-iteration lifted element values (in loop body vars)
  a_vars: list[Var]
  b_vars: list[Var]
  combine_stmts: list[Stmt]
  combined_exprs: list[Expr]
  op_name: str
  identity: tuple[object, ...] | None
  is_primitive: bool


def _combiner_cache_key(
  block: list[Stmt],
  left_vars: list[Var],
  right_vars: list[Var],
  out_exprs: list[Expr],
) -> object:
  """Alpha-canonical structural key for memoizing ``analyze_combiner_ir`` calls."""
  vmap: dict[int, object] = {}
  for i, v in enumerate(left_vars):
    vmap[v.uid] = ("L", i, v.type.strong.name)
  for i, v in enumerate(right_vars):
    vmap[v.uid] = ("R", i, v.type.strong.name)
  nxt_local = [0]

  def _ek(e: Expr) -> object:
    if isinstance(e, Var):
      return vmap.get(e.uid, ("F", e.uid, e.type.strong.name))
    if isinstance(e, Const):
      v = e.value
      if isinstance(v, float) and math.isnan(v):
        return ("C", "nan", e.type.strong.name)
      return ("C", v, e.type.strong.name)
    if isinstance(e, ir.Cast):
      return ("Cast", e.type.strong.name, _ek(e.arg))
    if isinstance(e, Prim):
      return ("P", e.op, e.type.strong.name, tuple(_ek(a) for a in e.args))
    return ("O", type(e).__name__, id(e))

  def _bk(stmts: list[Stmt]) -> tuple:
    res: list[object] = []
    for s in stmts:
      if isinstance(s, Assign):
        rhs = _ek(s.value)
        slot = vmap.get(s.var.uid)
        if slot is None:
          slot = ("T", nxt_local[0], s.var.type.strong.name)
          nxt_local[0] += 1
          vmap[s.var.uid] = slot
        res.append(("A", slot, rhs))
      elif isinstance(s, If):
        res.append(("I", _ek(s.cond), _bk(s.then), _bk(s.orelse)))
      elif isinstance(s, (Comment, ReleaseScope)):
        continue
      else:
        res.append(("X", type(s).__name__))
    return tuple(res)

  return (
    tuple(v.type.strong.name for v in left_vars),
    _bk(block),
    tuple(_ek(e) for e in out_exprs),
  )


def _analyze_combiner_cached(
  block: list[Stmt],
  left_vars: list[Var],
  right_vars: list[Var],
  out_exprs: list[Expr],
) -> tuple[CoupledGroupLaw, ...]:
  return analyze_combiner_ir(block, left_vars, right_vars, out_exprs)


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
  """Match argmin/argmax winner-tuple update inside ``If`` (used for seeded ``range(1, M)`` collapse)."""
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
    op=spec.op if (elt.kind != "f" or spec.nan_prop) else "structured",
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
    if isinstance(expr, Prim) and len(expr.args) == 2 and is_associative_primitive(expr.op, expr.type):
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


def _update_stmts_are_pure_scalar(stmts: list[Stmt]) -> bool:
  for s in ir.walk_stmts(stmts):
    if not isinstance(s, (Assign, If, Comment, ReleaseScope)):
      return False
    if isinstance(s, Assign) and isinstance(s.var.type, BufType):
      return False
    for e in ir.stmt_exprs(s):
      for sub in ir.walk_expr(e):
        if isinstance(sub, RtCall):
          return False
  return True


def _partition_carried_components(
  update_stmts: list[Stmt],
  live_carried: list[Var],
) -> list[list[int]]:
  """Partition ``live_carried`` indices into coupled connected components."""
  k = len(live_carried)
  init_env: dict[int, set[int]] = {v.uid: {i} for i, v in enumerate(live_carried)}

  def _expr_deps(e: Expr, env: dict[int, set[int]]) -> set[int]:
    out: set[int] = set()
    for sub in ir.walk_expr(e):
      if isinstance(sub, Var) and sub.uid in env:
        out.update(env[sub.uid])
    return out

  def _walk(stmts: list[Stmt], env: dict[int, set[int]], cdeps: set[int]) -> dict[int, set[int]]:
    cur = dict(env)
    for s in stmts:
      if isinstance(s, Assign):
        cur[s.var.uid] = _expr_deps(s.value, cur) | cdeps
      elif isinstance(s, If):
        ic = cdeps | _expr_deps(s.cond, cur)
        e_t = _walk(s.then, cur, ic)
        e_f = _walk(s.orelse, cur, ic)
        merged: dict[int, set[int]] = {}
        for uid in e_t.keys() | e_f.keys():
          merged[uid] = set(e_t.get(uid, ())) | set(e_f.get(uid, ()))
        cur = merged
    return cur

  final_env = _walk(update_stmts, init_env, set())
  parent = list(range(k))

  def find(x: int) -> int:
    while parent[x] != x:
      parent[x] = parent[parent[x]]
      x = parent[x]
    return x

  def union(a: int, b: int) -> None:
    ra, rb = find(a), find(b)
    if ra != rb:
      if ra < rb:
        parent[rb] = ra
      else:
        parent[ra] = rb

  for i, v in enumerate(live_carried):
    for j in final_env.get(v.uid, ()):
      union(i, j)

  buckets: dict[int, list[int]] = {}
  for i in range(k):
    buckets.setdefault(find(i), []).append(i)
  return list(buckets.values())


def _slice_component_updates(update_stmts: list[Stmt], comp_uids: set[int]) -> list[Stmt]:
  """Backward live-slice ``update_stmts`` to statements contributing to ``comp_uids``."""
  live: set[int] = set(comp_uids)
  kept: list[Stmt] = []
  for s in reversed(update_stmts):
    defs_in_s = {v.uid for sub in ir.walk_stmts([s]) for v in ir.stmt_defs(sub)}
    if defs_in_s & live:
      kept.append(s)
      live |= _used_var_uids_stmts([s])
  kept.reverse()
  return kept


def _expr_struct_sig(e: Expr) -> object:
  if isinstance(e, Const):
    v = e.value
    if isinstance(v, float) and math.isnan(v):
      return ("c", "nan", e.type.strong.name)
    return ("c", v, e.type.strong.name)
  if isinstance(e, Var):
    return ("v", e.uid)
  if isinstance(e, Load):
    return ("ld", e.buf.uid, _expr_struct_sig(e.index))
  if isinstance(e, ir.Cast):
    return ("cast", e.type.strong.name, _expr_struct_sig(e.arg))
  if isinstance(e, Prim):
    return ("p", e.op, e.type.strong.name, tuple(_expr_struct_sig(a) for a in e.args))
  return ("o", id(e))


def _extract_component_combiner_ir(
  comp_stmts: list[Stmt],
  comp_vars: list[Var],
  core_hoisted: list[Stmt],
) -> tuple[list[Var], list[Expr], list[Var], list[Stmt], list[Expr]] | None:
  """Separate ``comp_stmts`` into pure scalar combiner IR and external per-iteration inputs.

  Returns ``(a_vars, ext_exprs, ext_vars, step_stmts, step_outs)`` where ``step_stmts``
  references only ``a_vars`` (previous carried state), ``ext_vars`` (per-iteration inputs),
  and local temporaries, and produces ``step_outs`` matching ``comp_vars``.
  """
  comp_uids = {v.uid for v in comp_vars}
  # Track which variables defined inside comp_stmts depend on comp_uids
  dep_uids: set[int] = set(comp_uids)
  local_defs: set[int] = set()

  def _uses_dep(e: Expr) -> bool:
    return any(isinstance(sub, Var) and sub.uid in dep_uids for sub in ir.walk_expr(e))

  def _track_deps(stmts: list[Stmt], cdep: bool) -> None:
    for s in stmts:
      if isinstance(s, Assign):
        local_defs.add(s.var.uid)
        if cdep or _uses_dep(s.value):
          dep_uids.add(s.var.uid)
      elif isinstance(s, If):
        ic = cdep or _uses_dep(s.cond)
        _track_deps(s.then, ic)
        _track_deps(s.orelse, ic)

  _track_deps(comp_stmts, False)

  def _run(
    maximal: bool,
  ) -> tuple[list[Var], list[Expr], list[Var], list[Stmt], list[Expr], list[Stmt]] | None:
    ext_by_sig: dict[object, Var] = {}
    ext_vars: list[Var] = []
    ext_exprs: list[Expr] = []
    hoisted: list[Stmt] = []
    a_vars = [Var(f"{v.name}_a", v.type.strong) for v in comp_vars]
    cur_state: dict[int, Var] = {v.uid: av for v, av in zip(comp_vars, a_vars, strict=True)}
    local_map: dict[int, Var] = {}

    def _get_ext(e: Expr) -> Var:
      sig = _expr_struct_sig(e)
      ev = ext_by_sig.get(sig)
      if ev is None:
        ev = Var(f"ext_{len(ext_vars)}", e.type.strong)
        ext_by_sig[sig] = ev
        ext_vars.append(ev)
        if isinstance(e, Var):
          ext_exprs.append(e)
        else:
          hoist_v = Var(f"lift_ext_{len(ext_vars)}", e.type.strong)
          hoisted.append(Assign(hoist_v, cast(e, hoist_v.type)))
          ext_exprs.append(hoist_v)
      return ev

    def _rw_expr(e: Expr, st_map: dict[int, Var]) -> Expr | None:
      if isinstance(e, Const):
        return e
      if maximal and not _uses_dep(e):
        if isinstance(e.type, BufType):
          return None
        ev = _get_ext(e)
        return cast(ev, e.type) if e.type.strong is not ev.type.strong else ev
      if isinstance(e, Var):
        if e.uid in st_map:
          sv = st_map[e.uid]
          return cast(sv, e.type) if e.type.strong is not sv.type.strong else sv
        if e.uid in local_map:
          return local_map[e.uid]
        if not _uses_dep(e):
          if isinstance(e.type, BufType):
            return None
          ev = _get_ext(e)
          return cast(ev, e.type) if e.type.strong is not ev.type.strong else ev
        return None
      if isinstance(e, Load):
        if _uses_dep(e):
          return None  # data-dependent Load cannot live in a pure scalar combiner
        ev = _get_ext(e)
        return cast(ev, e.type) if e.type.strong is not ev.type.strong else ev
      if isinstance(e, ir.Cast):
        arg = _rw_expr(e.arg, st_map)
        return ir.Cast(arg, e.type) if arg is not None else None
      if isinstance(e, Prim):
        args = []
        for a in e.args:
          ra = _rw_expr(a, st_map)
          if ra is None:
            return None
          args.append(ra)
        return Prim(e.op, tuple(args), e.type)
      return None

    def _rw_block(stmts: list[Stmt], st_map: dict[int, Var]) -> tuple[list[Stmt], dict[int, Var]] | None:
      out_b: list[Stmt] = []
      cur = dict(st_map)
      for s in stmts:
        if isinstance(s, (Comment, ReleaseScope)):
          continue
        if isinstance(s, Assign):
          rhs = _rw_expr(s.value, cur)
          if rhs is None:
            return None
          if s.var.uid in comp_uids:
            # Avoid mutating a_vars in place: rebind cur state to a fresh SSA var
            if isinstance(rhs, Var) and rhs.type.strong is s.var.type.strong:
              cur[s.var.uid] = rhs
            else:
              nv = Var(f"{s.var.name}_n", s.var.type.strong)
              out_b.append(Assign(nv, cast(rhs, nv.type)))
              cur[s.var.uid] = nv
          else:
            lv = local_map.get(s.var.uid)
            if lv is None:
              lv = Var(f"{s.var.name}_c", s.var.type)
              local_map[s.var.uid] = lv
            out_b.append(Assign(lv, rhs))
        elif isinstance(s, If):
          cond = _rw_expr(s.cond, cur)
          if cond is None:
            return None
          t_res = _rw_block(s.then, cur)
          e_res = _rw_block(s.orelse, cur)
          if t_res is None or e_res is None:
            return None
          t_blk, t_cur = t_res
          e_blk, e_cur = e_res
          # Merge any comp_uid updated differently across branches via phi vars
          changed_cuids = [uid for uid in comp_uids if t_cur[uid].uid != e_cur[uid].uid]
          for uid in changed_cuids:
            phi = Var("phi_c", t_cur[uid].type.strong)
            t_blk.append(Assign(phi, cast(t_cur[uid], phi.type)))
            e_blk.append(Assign(phi, cast(e_cur[uid], phi.type)))
            cur[uid] = phi
          out_b.append(If(cond, t_blk, e_blk))
        else:
          return None
      return out_b, cur

    res = _rw_block(comp_stmts, cur_state)
    if res is None:
      return None
    step_stmts, final_state = res
    step_outs: list[Expr] = [final_state[v.uid] for v in comp_vars]
    return a_vars, ext_exprs, ext_vars, step_stmts, step_outs, hoisted

  best = _run(maximal=True)
  if best is None:
    return None
  if len(best[2]) > len(comp_vars):
    alt = _run(maximal=False)
    if alt is not None and len(alt[2]) < len(best[2]):
      best = alt
  a_vars, ext_exprs, ext_vars, step_stmts, step_outs, hoisted = best
  core_hoisted.extend(hoisted)
  return a_vars, ext_exprs, ext_vars, step_stmts, step_outs


def _infer_witness_op_name(comb_stmts: list[Stmt], a_vars: list[Var], b_vars: list[Var]) -> str:
  """Recognize canonical leftmost-wins ``argmin`` / ``argmax`` op names for 2-var witnessed monoids.

  Non-strict ``le``/``ge`` (rightmost-wins) and NaN-ignoring float comparators remain
  ``"structured"`` so backends never substitute hardcoded leftmost-wins or first-NaN-wins rules.
  """
  if len(a_vars) != 2 or a_vars[1].type.kind not in "iu":
    return "structured"
  has_isnan = False
  strict_kind: str | None = None
  for s in ir.walk_stmts(comb_stmts):
    for e in ir.stmt_exprs(s):
      for sub in ir.walk_expr(e):
        if isinstance(sub, Prim) and sub.op == "isnan":
          has_isnan = True
        elif isinstance(sub, Prim) and sub.op in ("lt", "le", "gt", "ge") and len(sub.args) == 2:
          x, y = sub.args
          if isinstance(x, Var) and isinstance(y, Var):
            if sub.op in ("le", "ge"):
              return "structured"
            if x.uid == b_vars[0].uid and y.uid == a_vars[0].uid:
              strict_kind = "argmin" if sub.op == "lt" else "argmax"
            elif x.uid == a_vars[0].uid and y.uid == b_vars[0].uid:
              strict_kind = "argmax" if sub.op == "lt" else "argmin"
  if strict_kind is None:
    return "structured"
  if a_vars[0].type.kind == "f" and not has_isnan:
    return "structured"
  return strict_kind


def _try_lift_incremental_monoid(
  comp_vars: list[Var],
  a_vars: list[Var],
  x_var: Var,
  x_expr: Expr,
  step_stmts: list[Stmt],
  step_outs: list[Expr],
  prev_init: dict[int, Expr],
) -> _GeneralReduceSpec | None:
  """Lift a 2- or 3-var incremental single-element update loop into its proven associative
  binary monoid (online LSE, softmin LSE, Chan's parallel Welford, or top-2 / bottom-2)
  by verifying symbolic equivalence against the loop body via ``algebraic_properties``."""
  k = len(comp_vars)
  if k not in (2, 3):
    return None
  try:
    sym_a = [_sym_var_for_type(f"a_{i}", v.type.strong) for i, v in enumerate(a_vars)]
    sym_x = _sym_var_for_type("x_in", x_var.type.strong)
    env_act = {v.uid: sv for v, sv in zip(a_vars, sym_a, strict=True)}
    env_act[x_var.uid] = sym_x
    actual_out = _eval_ir_block_sym(step_stmts, env_act, step_outs)
  except _SymOverflow:
    return None

  # 1. Online LSE / Softmin (k == 2, all float, x float)
  if k == 2 and x_var.type.kind == "f" and all(v.type.kind == "f" for v in comp_vars):
    for m_i, l_i in ((0, 1), (1, 0)):
      mt = comp_vars[m_i].type.strong
      lt = comp_vars[l_i].type.strong
      if mt is not lt or mt is not x_var.type.strong:
        continue
      for is_max in (True, False):
        am, al = Var("ma", mt), Var("la", lt)
        bm, bl = Var("mb", mt), Var("lb", lt)
        mnew = Var("mnew", mt)
        op_mm = "max" if is_max else "min"
        if is_max:
          da = ops.prim("sub", (am, mnew), mt)
          db = ops.prim("sub", (bm, mnew), mt)
        else:
          da = ops.prim("sub", (mnew, am), mt)
          db = ops.prim("sub", (mnew, bm), mt)
        lnew = ops.prim(
          "add",
          (
            ops.prim("mul", (al, ops.prim("exp", (da,), mt)), lt),
            ops.prim("mul", (bl, ops.prim("exp", (db,), mt)), lt),
          ),
          lt,
        )
        c_stmts: list[Stmt] = [Assign(mnew, ops.prim(op_mm, (am, bm), mt))]
        c_outs: list[Expr] = [mnew, lnew]
        try:
          cand_out_ml = _eval_ir_block_sym(
            c_stmts,
            {am.uid: sym_a[m_i], al.uid: sym_a[l_i], bm.uid: sym_x, bl.uid: _sym_const_for_type(1.0, lt)},
            c_outs,
          )
          cand_ordered = [None, None]
          cand_ordered[m_i] = cand_out_ml[0]
          cand_ordered[l_i] = cand_out_ml[1]
          ok, _ = _sym_equiv_all_worlds(cand_ordered, actual_out)
        except _SymOverflow:
          ok = False
        if ok:
          laws = _analyze_combiner_cached(c_stmts, [am, al], [bm, bl], c_outs)
          if len(laws) == 1 and laws[0].associative:
            return _GeneralReduceSpec(
              acc_vars=[comp_vars[m_i], comp_vars[l_i]],
              elem_exprs=[cast(x_expr, mt), Const(1.0, lt)],
              a_vars=[am, al],
              b_vars=[bm, bl],
              combine_stmts=c_stmts,
              combined_exprs=c_outs,
              op_name="online_lse" if is_max else "structured",
              identity=(float("-inf") if is_max else float("inf"), 0.0),
              is_primitive=False,
            )

  # 2. Chan's Parallel Welford (k == 3: count, mean, m2)
  if k == 3 and x_var.type.kind == "f":
    for n_i, m_i, m2_i in itertools.permutations((0, 1, 2)):
      nt = comp_vars[n_i].type.strong
      mt = comp_vars[m_i].type.strong
      m2t = comp_vars[m2_i].type.strong
      if mt.kind != "f" or m2t is not mt or mt is not x_var.type.strong or nt.kind not in ("f", "i", "u"):
        continue
      an, am, am2 = Var("na", nt), Var("ma", mt), Var("m2a", m2t)
      bn, bm, bm2 = Var("nb", nt), Var("mb", mt), Var("m2b", m2t)
      nnew = Var("nnew", nt)
      delta = Var("wdelta", mt)
      an_f = cast(an, mt) if nt is not mt else an
      bn_f = cast(bn, mt) if nt is not mt else bn
      nnew_f = cast(nnew, mt) if nt is not mt else nnew
      mnew = ops.prim("add", (am, ops.prim("div", (ops.prim("mul", (delta, bn_f), mt), nnew_f), mt)), mt)
      m2_term = ops.prim(
        "div",
        (ops.prim("mul", (ops.prim("mul", (delta, delta), mt), ops.prim("mul", (an_f, bn_f), mt)), mt), nnew_f),
        mt,
      )
      m2new = ops.prim("add", (ops.prim("add", (am2, bm2), m2t), m2_term), m2t)
      c_stmts = [
        Assign(nnew, ops.prim("add", (an, bn), nt)),
        Assign(delta, ops.prim("sub", (bm, am), mt)),
      ]
      c_outs = [nnew, mnew, m2new]
      one_n = Const(1.0 if nt.kind == "f" else 1, nt)
      try:
        cand_w = _eval_ir_block_sym(
          c_stmts,
          {
            an.uid: sym_a[n_i],
            am.uid: sym_a[m_i],
            am2.uid: sym_a[m2_i],
            bn.uid: _sym_const_for_type(1.0 if nt.kind == "f" else 1, nt),
            bm.uid: sym_x,
            bm2.uid: _sym_const_for_type(0.0, m2t),
          },
          c_outs,
        )
        cand_ordered = [None, None, None]
        cand_ordered[n_i] = cand_w[0]
        cand_ordered[m_i] = cand_w[1]
        cand_ordered[m2_i] = cand_w[2]
        ok, _ = _sym_equiv_all_worlds(cand_ordered, actual_out)
      except _SymOverflow:
        ok = False
      if ok:
        laws = _analyze_combiner_cached(c_stmts, [an, am, am2], [bn, bm, bm2], c_outs)
        if len(laws) == 1 and laws[0].associative:
          zero_n = 0.0 if nt.kind == "f" else 0
          x_c = cast(x_expr, mt)
          # Use (x - x) as leaf m2 so finite x yields exact 0.0 while NaN / +/-inf yields NaN
          # even on singleton inputs or when inf appears at any position.
          m2_leaf = ops.prim("sub", (x_c, x_c), m2t)
          return _GeneralReduceSpec(
            acc_vars=[comp_vars[n_i], comp_vars[m_i], comp_vars[m2_i]],
            elem_exprs=[one_n, x_c, m2_leaf],
            a_vars=[an, am, am2],
            b_vars=[bn, bm, bm2],
            combine_stmts=c_stmts,
            combined_exprs=c_outs,
            op_name="structured",
            identity=(zero_n, 0.0, 0.0),
            is_primitive=False,
          )

  # 3. Top-2 / Bottom-2 (k == 2, matching scalar type, ordered invariant a_top1 >= a_top2)
  if k == 2 and comp_vars[0].type.strong is comp_vars[1].type.strong and comp_vars[0].type.strong is x_var.type.strong:
    elt = comp_vars[0].type.strong
    if elt.kind in ("f", "i", "u"):
      for t1_i, t2_i in ((0, 1), (1, 0)):
        init1 = prev_init.get(comp_vars[t1_i].uid)
        init2 = prev_init.get(comp_vars[t2_i].uid)
        for is_max in (True, False):
          # Soundness: incremental top-2/bottom-2 matches the associative monoid iff initial top1 >= top2 (or <=)
          if isinstance(init1, Const) and isinstance(init2, Const):
            if is_max and float(init1.value) < float(init2.value):
              continue
            if not is_max and float(init1.value) > float(init2.value):
              continue
          elif not (isinstance(init1, Var) and isinstance(init2, Var) and init1.uid == init2.uid):
            continue
          ident_c = _identity_for_op("max" if is_max else "min", elt)
          if ident_c is None:
            continue
          a1, a2 = Var("t1_a", elt), Var("t2_a", elt)
          b1, b2 = Var("t1_b", elt), Var("t2_b", elt)
          op_hi = "max" if is_max else "min"
          op_lo = "min" if is_max else "max"
          step_t1 = ops.prim(op_hi, (a1, b1), elt)
          step_t2 = ops.prim(op_hi, (ops.prim(op_lo, (a1, b1), elt), a2), elt)
          try:
            cand_pair = _eval_ir_block_sym(
              [], {a1.uid: sym_a[t1_i], a2.uid: sym_a[t2_i], b1.uid: sym_x}, [step_t1, step_t2]
            )
          except _SymOverflow:
            continue
          # Verify equivalence across all weak orderings of (a_0, a_1, x_in) satisfying a_{t1} >= a_{t2} (or <=)
          n1, n2 = f"a_{t1_i}", f"a_{t2_i}"
          worlds = _weak_orderings([n1, n2, "x_in"])
          matched = True
          for w in worlds:
            if is_max and w[n1] < w[n2]:
              continue
            if not is_max and w[n1] > w[n2]:
              continue
            s_act1 = _simplify_in_world(actual_out[t1_i], {}, w, False)
            s_act2 = _simplify_in_world(actual_out[t2_i], {}, w, False)
            s_cnd1 = _simplify_in_world(cand_pair[0], {}, w, False)
            s_cnd2 = _simplify_in_world(cand_pair[1], {}, w, False)
            ok1 = _sym_equal(s_act1, s_cnd1) or _equal_under_ties(s_act1, s_cnd1, w)
            ok2 = _sym_equal(s_act2, s_cnd2) or _equal_under_ties(s_act2, s_cnd2, w)
            if not (ok1 and ok2):
              matched = False
              break
          if matched:
            m1_v = Var("t1_m", elt)
            lo_v = Var("t_lo", elt)
            m2_e = ops.prim(op_hi, (lo_v, ops.prim(op_hi, (a2, b2), elt)), elt)
            c_stmts = [
              Assign(m1_v, ops.prim(op_hi, (a1, b1), elt)),
              Assign(lo_v, ops.prim(op_lo, (a1, b1), elt)),
            ]
            return _GeneralReduceSpec(
              acc_vars=[comp_vars[t1_i], comp_vars[t2_i]],
              elem_exprs=[cast(x_expr, elt), ident_c],
              a_vars=[a1, a2],
              b_vars=[b1, b2],
              combine_stmts=c_stmts,
              combined_exprs=[m1_v, m2_e],
              op_name="structured",
              identity=(ident_c.value, ident_c.value),
              is_primitive=False,
            )
  return None


def _analyze_component_reduce(
  comp_vars: list[Var],
  comp_stmts: list[Stmt],
  core_hoisted: list[Stmt],
  prev_init: dict[int, Expr],
) -> _GeneralReduceSpec | None:
  """Prove associativity of one coupled component via ``analyze_combiner_ir`` (or incremental lift)."""
  extracted = _extract_component_combiner_ir(comp_stmts, comp_vars, core_hoisted)
  if extracted is None:
    return None
  a_vars, ext_exprs, ext_vars, step_stmts, step_outs = extracted
  k = len(comp_vars)

  # Path A: Direct binary combiner F(a_0..a_{k-1}, b_0..b_{k-1}) -> out_0..out_{k-1}
  if len(ext_vars) == k and k <= 4:
    for perm in itertools.permutations(range(k)):
      if not all(ext_vars[perm[i]].type.strong is a_vars[i].type.strong for i in range(k)):
        continue
      b_vars = [ext_vars[perm[i]] for i in range(k)]
      elem_ordered = [ext_exprs[perm[i]] for i in range(k)]
      laws = _analyze_combiner_cached(step_stmts, a_vars, b_vars, step_outs)
      if len(laws) == 1 and laws[0].associative:
        law = laws[0]
        # Canonicalize single primitive ops proven associative by PRIMITIVE_AXIOMS
        if k == 1 and law.proof_method == "primitive" and is_associative_primitive(law.canonical_op, a_vars[0].type):
          op_c = law.canonical_op
          assert op_c is not None
          elt = a_vars[0].type.strong
          na, nb = Var(f"{comp_vars[0].name}_a", elt), Var(f"{comp_vars[0].name}_b", elt)
          return _GeneralReduceSpec(
            acc_vars=list(comp_vars),
            elem_exprs=[cast(elem_ordered[0], elt)],
            a_vars=[na],
            b_vars=[nb],
            combine_stmts=[],
            combined_exprs=[_combine_expr(op_c, na, nb, elt)],
            op_name=op_c,
            identity=law.identity,
            is_primitive=True,
          )
        # Reorder witnessed_monoid (argmin/argmax) so value is primary Fold and index is Carry
        order = list(range(k))
        if k == 2 and law.kind == "witnessed_monoid" and a_vars[0].type.kind in "iu" and a_vars[1].type.kind == "f":
          order = [1, 0]
        o_acc = [comp_vars[i] for i in order]
        o_elem = [elem_ordered[i] for i in order]
        o_a = [a_vars[i] for i in order]
        o_b = [b_vars[i] for i in order]
        o_out = [step_outs[i] for i in order]
        o_id = tuple(law.identity[i] for i in order) if law.identity is not None else None

        op_name = "structured"
        if k == 1 and law.canonical_op and law.canonical_op != "structured":
          op_name = law.canonical_op
        elif law.kind == "witnessed_monoid":
          op_name = _infer_witness_op_name(step_stmts, o_a, o_b)
        elif law.kind == "rescaled_monoid" and k == 2:
          from ..ssa.autodiff import _is_online_lse_fold

          probe_fold = Fold(
            result=o_acc[0],
            value=o_elem[0],
            a=o_a[0],
            b=o_b[0],
            combine=list(step_stmts),
            combined=o_out[0],
            init=None,
            op=None,
            carries=[Carry(o_acc[1], o_elem[1], o_a[1], o_b[1], o_out[1])],
          )
          op_name = "online_lse" if _is_online_lse_fold(probe_fold) else "structured"

        # Ensure non-primitive single-var folds have non-empty combine so lowering uses step()
        comb_blk = list(step_stmts)
        comb_outs = list(o_out)
        if k == 1 and not comb_blk and not is_associative_primitive(op_name, o_a[0].type):
          tmp_r = Var(f"{o_acc[0].name}_c", o_a[0].type)
          comb_blk = [Assign(tmp_r, cast(comb_outs[0], tmp_r.type))]
          comb_outs = [tmp_r]
        return _GeneralReduceSpec(
          acc_vars=o_acc,
          elem_exprs=[cast(e, v.type.strong) for e, v in zip(o_elem, o_a, strict=True)],
          a_vars=o_a,
          b_vars=o_b,
          combine_stmts=comb_blk,
          combined_exprs=comb_outs,
          op_name=op_name,
          identity=o_id,
          is_primitive=False,
        )

  # Path B: Incremental single-element monoid lifting (Welford, online LSE, top-2 / bottom-2)
  if len(ext_vars) == 1 and k in (2, 3):
    return _try_lift_incremental_monoid(comp_vars, a_vars, ext_vars[0], ext_exprs[0], step_stmts, step_outs, prev_init)
  return None


def _emit_post_merge(spec: _GeneralReduceSpec, res_vars: list[Var], prev_init: dict[int, Expr]) -> list[Stmt]:
  """Merge pre-loop carried state ``spec.acc_vars`` with ``res_vars`` using ``spec``'s combiner."""
  # Skip combine when every pre-loop seed matches the proven algebraic identity!
  if spec.identity is not None and len(spec.identity) == len(spec.acc_vars):
    if all(
      v.uid in prev_init and _is_identity_const(prev_init[v.uid], id_v, v.type.strong)
      for v, id_v in zip(spec.acc_vars, spec.identity, strict=True)
    ):
      return [Assign(v, cast(rv, v.type)) for v, rv in zip(spec.acc_vars, res_vars, strict=True)]

  subst: dict[int, Expr] = {}
  for av, acc_v in zip(spec.a_vars, spec.acc_vars, strict=True):
    subst[av.uid] = cast(acc_v, av.type)
  for bv, rv in zip(spec.b_vars, res_vars, strict=True):
    subst[bv.uid] = cast(rv, bv.type)
  cl = Cloner(subst)
  stmts: list[Stmt] = cl.block(spec.combine_stmts)
  next_vals = [cl.expr(e) for e in spec.combined_exprs]
  if len(spec.acc_vars) > 1:
    saved = [Var(f"{v.name}_m", v.type) for v in spec.acc_vars]
    for sv, nv in zip(saved, next_vals, strict=True):
      stmts.append(Assign(sv, cast(nv, sv.type)))
    for v, sv in zip(spec.acc_vars, saved, strict=True):
      stmts.append(Assign(v, sv))
  else:
    stmts.append(Assign(spec.acc_vars[0], cast(next_vals[0], spec.acc_vars[0].type)))
  return stmts


def _try_lift_reduce(
  prev_stmts: list[Stmt],
  loop: ForRange,
  owner: Scope,
  outer_vars: dict[int, Var],
  live_after: set[int],
  facts: IndexFacts,
) -> tuple[int, list[Stmt]] | None:
  """Lift any associative scalar or coupled ``ForRange`` reduction to :class:`IndexReduce`.

  Uses ``analyze_combiner_ir`` from :mod:`parakeet.transforms.algebraic_properties` to
  certify arbitrary associative scalar and coupled combiners (including bitwise ops,
  ``logaddexp``, argmin/argmax, online LSE, Welford, top-2, and custom associative monoids).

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

  # Special case: seeded `range(1, M)` argmin/argmax collapse (e.g. `nearest_loop`)
  if _is_const_int(loop.start, 1) and len(live_carried) == 2:
    top_updates: dict[int, tuple[int, Assign]] = {}
    ok_top = True
    for idx_s, s in enumerate(clean_body):
      if isinstance(s, Assign) and s.var.uid in carried_uids:
        if s.var.uid in top_updates:
          ok_top = False
          break
        top_updates[s.var.uid] = (idx_s, s)
    if ok_top and set(top_updates) == carried_uids:
      non_upd = [s for idx_s, s in enumerate(clean_body) if idx_s not in {p for p, _ in top_updates.values()}]
      defs = _local_def_map(non_upd)
      if_stmts = [(idx_s, s) for idx_s, s in enumerate(clean_body) if isinstance(s, If)]
      if len(if_stmts) == 1:
        if_idx, if_stmt = if_stmts[0]
        if_targets = {s.var.uid for s in if_stmt.then if isinstance(s, Assign)}
        v0, v1 = live_carried[0], live_carried[1]
        u0 = _resolve_expr(top_updates[v0.uid][1].value, defs, if_targets, 4)
        u1 = _resolve_expr(top_updates[v1.uid][1].value, defs, if_targets, 4)
        if isinstance(u0, Var) and isinstance(u1, Var) and {u0.uid, u1.uid} == if_targets:
          carried_dep_1: set[int] = set(carried_uids)
          ch = True
          while ch:
            ch = False
            for s in non_upd:
              if _used_var_uids_stmts([s]) & carried_dep_1:
                for v in ir.stmt_defs(s):
                  if v.uid not in carried_dep_1:
                    carried_dep_1.add(v.uid)
                    ch = True
          for vv, iv_cand in ((v0, v1), (v1, v0)):
            if iv_cand.type.kind not in "iu":
              continue
            m = _match_if_argminmax(if_stmt, vv, iv_cand, defs)
            if m is not None:
              op_arg, cand_val, cand_idx, nan_prop = m
              core_arg = [
                s
                for idx_s, s in enumerate(clean_body)
                if idx_s != if_idx
                and idx_s not in {p for p, _ in top_updates.values()}
                and not (isinstance(s, Assign) and (_used_var_uids_expr(s.value) & (carried_dep_1 | if_targets)))
              ]
              if not (_used_var_uids_stmts(core_arg) & (carried_dep_1 | if_targets)) and not (
                (_used_var_uids_expr(cand_val) | _used_var_uids_expr(cand_idx)) & (carried_dep_1 | if_targets)
              ):
                spec_arg = _ArgReduceSpec(vv, iv_cand, op_arg, cand_val, cand_idx, nan_prop)
                collapsed = _try_collapse_seeded_argreduce(prev_stmts, loop, spec_arg, core_arg, defs, owner, facts)
                if collapsed is not None:
                  return collapsed
    return None

  if not _is_const_int(loop.start, 0):
    return None

  # Partition clean_body into carried-independent core_body and carried-dependent update_stmts
  carried_dep: set[int] = set(carried_uids)
  core_body: list[Stmt] = []
  update_stmts: list[Stmt] = []
  for s in clean_body:
    s_defs = {v.uid for sub in ir.walk_stmts([s]) for v in ir.stmt_defs(sub)}
    s_uses = _used_var_uids_stmts([s])
    if (s_defs & carried_uids) or (s_uses & carried_dep):
      update_stmts.append(s)
      carried_dep.update(s_defs)
    else:
      core_body.append(s)

  if not update_stmts or not _update_stmts_are_pure_scalar(update_stmts):
    return None
  if _used_var_uids_stmts(core_body) & carried_dep:
    return None

  # Collect pre-loop initial scalar definitions for identity detection and top-2 ordering guard
  prev_init: dict[int, Expr] = {}
  prev_defs: dict[int, Expr] = {}
  for s in reversed(prev_stmts):
    if isinstance(s, Assign):
      if s.var.uid not in prev_defs:
        prev_defs[s.var.uid] = s.value
      if s.var.uid in carried_uids and s.var.uid not in prev_init:
        prev_init[s.var.uid] = s.value
    else:
      break
  for uid_p, val_p in list(prev_init.items()):
    prev_init[uid_p] = _resolve_expr(val_p, prev_defs, set(), 8)

  # Partition live_carried into coupled connected components and certify each via analyze_combiner_ir
  comps = _partition_carried_components(update_stmts, live_carried)
  core_hoisted: list[Stmt] = []
  specs: list[_GeneralReduceSpec] = []
  for comp in comps:
    comp_vars = [live_carried[i] for i in comp]
    comp_stmts = _slice_component_updates(update_stmts, {v.uid for v in comp_vars})
    spec = _analyze_component_reduce(comp_vars, comp_stmts, core_hoisted, prev_init)
    if spec is None:
      return None
    specs.append(spec)

  full_core = [*core_body, *core_hoisted]
  iv = Var(loop.var.name, I)
  sc = Scope("reduce", parent=owner)
  cl = Cloner({loop.var.uid: iv})
  new_body = _clone_loop_body(full_core, loop.scope, sc, cl)

  # Lowering requires all folds in one IndexReduce to agree on seeded vs unseeded,
  # and folds with carries must be unseeded (init=None) guarded by `stop > 0`.
  all_seeded = all(
    len(sp.acc_vars) == 1
    and sp.identity is not None
    and _const_for_identity(sp.identity[0], sp.a_vars[0].type) is not None
    for sp in specs
  )

  folds: list[Fold] = []
  post_stmts: list[Stmt] = []
  for sp in specs:
    res_vars = [Var(f"{v.name}_red", av.type) for v, av in zip(sp.acc_vars, sp.a_vars, strict=True)]
    elem_cloned = [cl.expr(e) for e in sp.elem_exprs]
    carries = [
      Carry(res_vars[j], elem_cloned[j], sp.a_vars[j], sp.b_vars[j], sp.combined_exprs[j])
      for j in range(1, len(sp.acc_vars))
    ]
    init_c = _const_for_identity(sp.identity[0], sp.a_vars[0].type) if all_seeded and sp.identity is not None else None
    empty_err = None
    if not all_seeded and sp.op_name in ("argmin", "argmax"):
      empty_err = ErrorInfo("ValueError", f"attempt to get {sp.op_name} of an empty sequence", None)
    folds.append(
      Fold(
        result=res_vars[0],
        value=elem_cloned[0],
        a=sp.a_vars[0],
        b=sp.b_vars[0],
        combine=sp.combine_stmts,
        combined=sp.combined_exprs[0],
        init=init_c,
        op=sp.op_name,
        empty=empty_err,
        carries=carries,
      )
    )
    post_stmts.extend(_emit_post_merge(sp, res_vars, prev_init))

  if all_seeded:
    n = Var("n_red", I)
    red = IndexReduce((n,), (iv,), new_body, folds, sc, owner, False, None)
    return len(prev_stmts), [Assign(n, imax(loop.stop, ZERO)), red, *post_stmts]

  red = IndexReduce((loop.stop,), (iv,), new_body, folds, sc, owner, False, None)
  return len(prev_stmts), [If(cmp("gt", loop.stop, ZERO), [red, *post_stmts], [])]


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


def _replace_buf_loads_map_expr(expr: Expr, repl_by_buf: dict[int, Expr]) -> Expr:
  if isinstance(expr, Load) and expr.buf.uid in repl_by_buf:
    return repl_by_buf[expr.buf.uid]
  if isinstance(expr, Prim):
    args = tuple(_replace_buf_loads_map_expr(a, repl_by_buf) for a in expr.args)
    return expr if all(x is y for x, y in zip(args, expr.args)) else Prim(expr.op, args, expr.type)
  if isinstance(expr, ir.Cast):
    arg = _replace_buf_loads_map_expr(expr.arg, repl_by_buf)
    return expr if arg is expr.arg else ir.Cast(arg, expr.type)
  return expr


class _WavefrontBodyCloner(Cloner):
  """Clone an N-D multi-buffer DP body replacing DP ``Load``s with predecessor / intra-cell vars."""

  def __init__(self, subst: dict[int, Expr], dp_uids: set[int], load_map: dict[int, Var]):
    super().__init__(subst)
    self._dp_uids = dp_uids
    self._load_map = load_map

  def expr(self, e: Expr) -> Expr:
    if isinstance(e, Load) and e.buf.uid in self._dp_uids:
      return self._load_map[id(e)]
    return super().expr(e)


def _nd_row_major(coords: tuple[Expr, ...], dims: tuple[Expr, ...]) -> Expr:
  acc: Expr = coords[0]
  for c, d in zip(coords[1:], dims[1:], strict=True):
    acc = iadd(imul(acc, d), c)
  return acc


def _match_const_fill_map(
  prev_out: list[Stmt],
  alloc_idx: int,
  dp_buf: Var,
  total_count: Expr,
  facts: IndexFacts,
  allowed_buf_uids: set[int] | None = None,
) -> tuple[int, Expr] | None:
  """Match a single pure constant-fill ``IndexMap`` initializing ``dp_buf`` (e.g. ``np.full``)."""
  found: tuple[int, Expr] | None = None
  for idx in range(alloc_idx + 1, len(prev_out)):
    s = prev_out[idx]
    _, w = buffer_accesses([s])
    if dp_buf.uid not in w:
      continue
    if found is not None or not isinstance(s, IndexMap) or s.ordered or s.scope.owned:
      return None
    clean = [t for t in s.body if not isinstance(t, (Comment, ReleaseScope))]
    if any(not isinstance(t, (Assign, Store)) for t in clean):
      return None
    stores = [t for t in clean if isinstance(t, Store)]
    buf_stores = [t for t in stores if t.buf.uid == dp_buf.uid]
    if len(buf_stores) != 1 or buf_stores[0].atomic is not None:
      return None
    if len(stores) > 1 and (allowed_buf_uids is None or any(t.buf.uid not in allowed_buf_uids for t in stores)):
      return None
    if not facts.same_expr(iprod(s.shape), total_count):
      return None
    lfacts = facts.fork()
    for t in clean:
      lfacts.record_stmt(t)
    if not lfacts.same_expr(buf_stores[0].index, _nd_row_major(s.index, s.shape)):
      return None
    defs = _local_def_map(clean)
    val = _resolve_expr(buf_stores[0].value, defs, set(), 8)
    idx_uids = {v.uid for v in s.index}
    if any(isinstance(sub, (Load, RtCall)) for sub in ir.walk_expr(val)):
      return None
    if _used_var_uids_expr(val) & (idx_uids | set(defs)):
      return None
    found = (idx, cast(val, dp_buf.type.elt))
  return found


def _decompose_nd_offset(
  diff: AffineExpr,
  stride_polys: list[AffineExpr],
  k_bounds: list[int],
  cand_cache: dict[AffineExpr, tuple[int, ...]] | None,
) -> tuple[int, ...] | None:
  """Recover causal offset ``(d_0, ..., d_{rank-1})`` with ``0 <= d_r <= k_bounds[r]`` from ``diff``."""
  if diff.is_const() == 0:
    return (0,) * len(k_bounds)
  if cand_cache is not None:
    return cand_cache.get(diff)
  # Symbolic monomial peeling for high-rank / large-radius stencils
  rem = diff
  rank = len(k_bounds)
  out = [0] * rank
  for r in range(rank):
    sp = stride_polys[r]
    sp_c = sp.is_const()
    if sp_c is not None and sp_c > 0:
      rem_c = rem.is_const()
      if rem_c is None:
        return None
      q = rem_c // sp_c
      if q < 0 or q > k_bounds[r]:
        return None
      out[r] = q
      rem = rem.add(sp, -q)
    else:
      # Pick a monomial in sp that does not appear in any later stride_poly
      later_mons = {m for sp2 in stride_polys[r + 1 :] for m, _ in sp2.terms}
      pivot = next(((m, c) for m, c in sp.terms if m not in later_mons and c > 0), None)
      if pivot is None:
        return None
      pm, pc = pivot
      rem_dict = dict(rem.terms)
      rc = rem_dict.get(pm, 0)
      if rc < 0 or rc % pc != 0:
        return None
      q = rc // pc
      if q < 0 or q > k_bounds[r]:
        return None
      out[r] = q
      rem = rem.add(sp, -q)
  if rem.is_const() != 0:
    return None
  return tuple(out)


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
) -> tuple[list[int], list[Stmt]] | None:
  """Lift a canonical N-D (rank ``d >= 2``), single- or multi-buffer causal DP loop
  (e.g. 2D/3D DP or affine-gap Gotoh ``(H, E, F)``) into :class:`IndexWavefront`.

  Matches::

    dp_0 = np.zeros(dims)  # or np.full(dims, c_0)
    ...
    for i_0 in range(k_0, D_0):
      ...
      for i_{d-1} in range(k_{d-1}, D_{d-1}):
        dp_f[i_0, ..., i_{d-1}] = step(dp_g[i_0 - d_0, ..., i_{d-1} - d_{d-1}], ...)
    ... dp_f[D_0 - 1, ..., D_{d-1} - 1] ...
  """
  if in_parallel or outer.scope.owned:
    return None

  # Collect maximal nested ForRange chain [loop_0, ..., loop_{d-1}] (d >= 2)
  loops: list[ForRange] = []
  k_bounds: list[int] = []
  hoisted_pre: list[Stmt] = []
  loop_var_uids: set[int] = set()
  cur_loop: ForRange = outer
  while True:
    kr = _const_pos_int(cur_loop.start)
    if kr is None or not _is_const_int(cur_loop.step, 1) or cur_loop.scope.owned:
      return None
    if loop_var_uids & _used_var_uids_expr(cur_loop.stop):
      return None
    loops.append(cur_loop)
    k_bounds.append(kr)
    loop_var_uids.add(cur_loop.var.uid)
    clean_cur = [s for s in cur_loop.body if not isinstance(s, (Comment, ReleaseScope))]
    if not clean_cur:
      return None
    if isinstance(clean_cur[-1], ForRange):
      # Intermediate nesting level: allow only pure loop-invariant scalar prelude
      for pre in clean_cur[:-1]:
        if not isinstance(pre, Assign) or isinstance(pre.var.type, BufType):
          return None
        if pre.var.uid in outer_vars or (loop_var_uids & _used_var_uids_expr(pre.value)):
          return None
        if not _is_pure_scalar_expr(pre.value, allow_trapping=False):
          return None
        hoisted_pre.append(pre)
      cur_loop = clean_cur[-1]
      continue
    inner_clean = clean_cur
    break

  rank = len(loops)
  if rank < 2 or _has_forbidden_control(inner_clean):
    return None

  # Inner body must be pure scalar (Assign, If, Check) plus 1+ top-level Stores to distinct DP buffers
  stores: list[tuple[int, Store]] = []
  seen_store_bufs: set[int] = set()
  for idx_s, s in enumerate(inner_clean):
    if isinstance(s, Store):
      if s.atomic is not None or not isinstance(s.buf.type, BufType) or s.buf.uid in seen_store_bufs:
        return None
      seen_store_bufs.add(s.buf.uid)
      stores.append((idx_s, s))
    elif isinstance(s, (Assign, Check)):
      continue
    elif isinstance(s, If):
      for sub in ir.walk_stmts([s]):
        if not isinstance(sub, (Assign, If, Check, Comment, ReleaseScope)):
          return None
    else:
      return None
  if not stores:
    return None

  dp_bufs = [st.buf for _, st in stores]
  dp_uids = {b.uid for b in dp_bufs}
  buf_to_field = {b.uid: f for f, b in enumerate(dp_bufs)}
  store_pos_by_uid = {st.buf.uid: pos for pos, st in stores}

  # Reject any outer variable mutation inside inner body
  for s in ir.walk_stmts(inner_clean):
    if isinstance(s, Assign) and s.var.uid in outer_vars:
      return None

  # Validate every DP buffer: local Alloc in prev_out (zeroed or constant-filled), non-escaping, non-aliasing
  dims = tuple(lp.stop for lp in loops)
  total_count = iprod(dims)
  facts_local = facts.fork()
  for pre in hoisted_pre:
    facts_local.record_stmt(pre)
  for lp in loops:
    facts_local.vars_by_uid[lp.var.uid] = lp.var

  dp_allocs: list[Alloc] = []
  drop_prev_indices: list[int] = []
  allowed_init_ids: set[int] = set()
  init_exprs: list[Expr] = []

  for dp_buf in dp_bufs:
    dp_alloc = alloc_map.get(dp_buf.uid)
    if dp_alloc is None or dp_buf not in owner.owned:
      return None
    alloc_idx = next((idx for idx, s in enumerate(prev_out) if s is dp_alloc), None)
    if alloc_idx is None:
      return None
    if not facts_local.same_expr(dp_alloc.count, total_count):
      return None
    for r in fn.results:
      if isinstance(r, Expr) and dp_buf.uid in _used_var_uids_expr(r):
        return None
      if isinstance(r, ir.ArrayResult) and r.buf.uid == dp_buf.uid:
        return None
    elt = dp_buf.type.elt
    if dp_alloc.zero:
      zval: object = False if elt.kind == "b" else (0.0 if elt.kind == "f" else 0)
      init_exprs.append(Const(zval, elt))
      drop_prev_indices.append(alloc_idx)
      allowed_init_ids.add(id(dp_alloc))
    else:
      fill_hit = _match_const_fill_map(prev_out, alloc_idx, dp_buf, total_count, facts_local, allowed_buf_uids=dp_uids)
      if fill_hit is None:
        return None
      fill_idx, fill_val = fill_hit
      init_exprs.append(fill_val)
      drop_prev_indices.append(alloc_idx)
      if fill_idx not in drop_prev_indices:
        drop_prev_indices.append(fill_idx)
      allowed_init_ids.add(id(dp_alloc))
      allowed_init_ids.update(id(sub) for sub in ir.walk_stmts([prev_out[fill_idx]]))
    dp_allocs.append(dp_alloc)

  inner_reads, _ = buffer_accesses(inner_clean)
  other_reads = inner_reads - dp_uids
  if buffers.may_alias(other_reads, dp_uids):
    return None

  # Verify every Store writes to exact row-major cell (i_0, ..., i_{d-1})
  defs = _local_def_map(inner_clean)
  stop_uids = set(loop_var_uids)
  lower_bounds = {lp.var.uid: kr for lp, kr in zip(loops, k_bounds, strict=True)}
  expected_store = _nd_row_major(tuple(lp.var for lp in loops), dims)
  store_poly = facts_local.affine(expected_store)

  for _, dp_store in stores:
    store_idx_u = _unwrap_neg_guard(dp_store.index, defs, stop_uids, lower_bounds, facts_local)
    if not facts_local.same_expr(store_idx_u, expected_store):
      return None

  # Build per-axis stride polynomials and optional fast lookup table for offset decomposition
  strides: list[Expr] = [ONE] * rank
  for r in range(rank - 2, -1, -1):
    strides[r] = imul(dims[r + 1], strides[r + 1])
  stride_polys = [facts_local.affine(st_e) for st_e in strides]
  total_offs = 1
  for kr in k_bounds:
    total_offs *= kr + 1
  cand_cache: dict[AffineExpr, tuple[int, ...]] | None = None
  if total_offs <= 512:
    cand_cache = {}
    for off in itertools.product(*(range(kr + 1) for kr in k_bounds)):
      if not any(off):
        continue
      poly = AffineExpr(())
      for d_r, sp in zip(off, stride_polys, strict=True):
        if d_r:
          poly = poly.add(sp, d_r)
      cand_cache[poly] = off

  # Match every Load(dp_buf, ...) in inner_clean to either:
  # - a strictly causal offset (d_0, ..., d_{d-1}) != (0, ..., 0), OR
  # - an intra-cell (0, ..., 0) read of a DP buffer already stored strictly earlier in inner_clean!
  causal_load_offsets: dict[int, tuple[tuple[int, ...], int]] = {}
  same_cell_loads: dict[int, int] = {}  # id(load) -> field_idx
  for idx_s, s in enumerate(inner_clean):
    for sub_s in ir.walk_stmts([s]):
      for e in ir.stmt_exprs(sub_s):
        for sub in ir.walk_expr(e):
          if isinstance(sub, Load) and sub.buf.uid in dp_uids:
            f_idx = buf_to_field[sub.buf.uid]
            idx_u = _unwrap_neg_guard(sub.index, defs, stop_uids, lower_bounds, facts_local)
            diff = store_poly.add(facts_local.affine(idx_u), -1)
            off = _decompose_nd_offset(diff, stride_polys, k_bounds, cand_cache)
            if off is None:
              return None
            if not any(off):
              # Same-cell read is legal iff sub.buf was stored strictly before statement idx_s
              if store_pos_by_uid[sub.buf.uid] >= idx_s:
                return None
              same_cell_loads[id(sub)] = f_idx
            else:
              # Causal load after storing the same buffer in this iteration is still legal only if strictly causal,
              # because in a wavefront it reads the previous cell, NOT the newly stored current cell.
              causal_load_offsets[id(sub)] = (off, f_idx)

  if not causal_load_offsets:
    return None

  # Ensure no dp_buf is referenced anywhere in fn.body outside its alloc/init, outer, and post_stmts
  outer_ids = {id(s) for s in ir.walk_stmts([outer])}
  post_ids = {id(s) for s in post_stmts}
  for s in ir.walk_stmts(fn.body):
    if id(s) in allowed_init_ids or id(s) in outer_ids or id(s) in post_ids:
      continue
    if any(v.uid in dp_uids for v in ir.stmt_defs(s)):
      return None
    if isinstance(s, (Store, Incref, ir.Release)):
      tgt = getattr(s, "buf", getattr(s, "var", None))
      if isinstance(tgt, Var) and tgt.uid in dp_uids:
        return None
    for e in ir.stmt_exprs(s):
      if any(
        (isinstance(sub, Var) and sub.uid in dp_uids) or (isinstance(sub, Load) and sub.buf.uid in dp_uids)
        for sub in ir.walk_expr(e)
      ):
        return None

  # Validate post_stmts: every reference to any dp_buf must be a Load at corner (D_0 - 1, ..., D_{d-1} - 1)
  post_defs = _local_def_map(post_stmts)
  corner_expr = _nd_row_major(tuple(isub(d, ONE) for d in dims), dims)
  post_load_stmts: list[int] = []
  for p_idx, s in enumerate(post_stmts):
    mentions_dp = any(
      (isinstance(sub, Var) and sub.uid in dp_uids) or (isinstance(sub, Load) and sub.buf.uid in dp_uids)
      for st in ir.walk_stmts([s])
      for e in ir.stmt_exprs(st)
      for sub in ir.walk_expr(e)
    )
    if not mentions_dp:
      continue
    if not isinstance(s, Assign) or isinstance(s.var.type, BufType):
      return None
    if isinstance(s.value, Var) and s.value.uid in dp_uids:
      return None
    for sub in ir.walk_expr(s.value):
      if isinstance(sub, Load) and sub.buf.uid in dp_uids:
        idx_u = _unwrap_neg_guard(sub.index, post_defs, set(), {}, facts_local, allow_dim_minus_one=dims)
        if not facts_local.same_expr(idx_u, corner_expr):
          return None
    post_load_stmts.append(p_idx)
  if not post_load_stmts:
    return None

  # Build IndexWavefront over shifted domain (max(D_0 - k_0, 0), ..., max(D_{d-1} - k_{d-1}, 0))
  n_fields = len(dp_bufs)
  elts = tuple(b.type.elt for b in dp_bufs)
  offsets = tuple(sorted({off for off, _ in causal_load_offsets.values()}))
  offset_to_k = {off: k for k, off in enumerate(offsets)}
  w_coords = tuple(Var(f"wf_c{r}", I) for r in range(rank))
  wf_dims = tuple(Var(f"wf_d{r}", I) for r in range(rank))
  wf_results = tuple(Var(f"wf_res{f}", elts[f]) for f in range(n_fields))
  pred_vars = tuple(tuple(Var(f"wf_p{k}_f{f}", elts[f]) for f in range(n_fields)) for k in range(len(offsets)))
  cur_field_vars = tuple(Var(f"wf_cur{f}", elts[f]) for f in range(n_fields))

  load_map: dict[int, Var] = {}
  for lid, (off, f_idx) in causal_load_offsets.items():
    load_map[lid] = pred_vars[offset_to_k[off]][f_idx]
  for lid, f_idx in same_cell_loads.items():
    load_map[lid] = cur_field_vars[f_idx]

  wf_scope = Scope("wavefront", parent=owner)
  coord_subst = {lp.var.uid: iadd(wc, lp.start) for lp, wc in zip(loops, w_coords, strict=True)}
  cl = _WavefrontBodyCloner(coord_subst, dp_uids, load_map)
  cl.scopes[id(loops[-1].scope)] = wf_scope

  store_pos_set = {pos: f for f, (pos, _) in enumerate(stores)}
  wf_body: list[Stmt] = []
  next_vals_list: list[Expr | None] = [None] * n_fields
  for idx_s, s in enumerate(inner_clean):
    if idx_s in store_pos_set:
      f_idx = store_pos_set[idx_s]
      assert isinstance(s, Store)
      val_c = cast(cl.expr(s.value), elts[f_idx])
      wf_body.append(Assign(cur_field_vars[f_idx], val_c))
      next_vals_list[f_idx] = cur_field_vars[f_idx]
    else:
      wf_body.append(cl.stmt(s))

  next_vals = tuple(nv for nv in next_vals_list if nv is not None)
  assert len(next_vals) == n_fields
  init_tuple = tuple(init_exprs)

  wf = IndexWavefront(
    shape=wf_dims,
    coords=w_coords,
    offsets=offsets,
    predecessors=pred_vars,
    boundaries=(init_tuple,) * len(offsets),
    initial=init_tuple,
    body=wf_body,
    next_vals=next_vals,
    results=wf_results,
    scope=wf_scope,
    normal=(1,) * rank,
    loc=None,
  )

  # Replace matched post-loop Loads with wf_results and eliminate dead DP buffer allocations
  repl_by_buf: dict[int, Expr] = {b.uid: wf_results[f] for f, b in enumerate(dp_bufs)}
  for p_idx in post_load_stmts:
    orig = post_stmts[p_idx]
    assert isinstance(orig, Assign)
    post_stmts[p_idx] = Assign(orig.var, _replace_buf_loads_map_expr(orig.value, repl_by_buf))
  for dp_buf in dp_bufs:
    owner.owned.remove(dp_buf)

  dim_assigns = [Assign(wd, imax(isub(d, lp.start), ZERO)) for wd, d, lp in zip(wf_dims, dims, loops, strict=True)]
  return sorted(set(drop_prev_indices), reverse=True), [
    *hoisted_pre,
    *dim_assigns,
    wf,
  ]


# ---------------------------------------------------------------------------
# Pre-sizing & lifting unconditional counted ``Vec.append`` loops
# ---------------------------------------------------------------------------


def _match_vec_append_triple(
  s0: Stmt,
  s1: Stmt,
  s2: Stmt,
) -> tuple[Var, Var, Var, Var, Expr] | None:
  """Match the exact 3-statement ``vec_append`` sequence emitted by ``elab.vec_append``:

      if vec_len >= vec_cap:
          ncap = vec_cap * 2
          nbuf = alloc(T, ncap)
          for vi in range(0, vec_len, 1):
              nbuf[vi] = vec_buf[vi]
          release(vec_keep)
          vec_keep = nbuf
          vec_buf = nbuf
          vec_cap = ncap
      vec_buf[vec_len] = val
      vec_len = vec_len + 1

  Returns ``(vec_buf, vec_keep, vec_len, vec_cap, val)`` or ``None``.
  """
  if not (isinstance(s0, If) and not s0.orelse and isinstance(s1, Store) and isinstance(s2, Assign)):
    return None
  if s1.atomic is not None or s1.atomic_fold is not None:
    return None
  if not (isinstance(s0.cond, Prim) and s0.cond.op == "ge" and len(s0.cond.args) == 2):
    return None
  vec_len, vec_cap = s0.cond.args
  if not (isinstance(vec_len, Var) and isinstance(vec_cap, Var)):
    return None
  if not (isinstance(s1.index, Var) and s1.index.uid == vec_len.uid):
    return None
  vec_buf = s1.buf
  if not (
    s2.var.uid == vec_len.uid
    and isinstance(s2.value, Prim)
    and s2.value.op == "add"
    and len(s2.value.args) == 2
    and isinstance(s2.value.args[0], Var)
    and s2.value.args[0].uid == vec_len.uid
    and _is_const_int(s2.value.args[1], 1)
  ):
    return None
  tb = [t for t in s0.then if not isinstance(t, (Comment, ReleaseScope))]
  if len(tb) != 7:
    return None
  t_ncap, t_alloc, t_copy, t_rel, t_keep, t_buf, t_cap = tb
  if not (
    isinstance(t_ncap, Assign)
    and isinstance(t_ncap.value, Prim)
    and t_ncap.value.op == "mul"
    and len(t_ncap.value.args) == 2
    and isinstance(t_ncap.value.args[0], Var)
    and t_ncap.value.args[0].uid == vec_cap.uid
    and _is_const_int(t_ncap.value.args[1], 2)
  ):
    return None
  ncap = t_ncap.var
  if not (isinstance(t_alloc, Alloc) and isinstance(t_alloc.count, Var) and t_alloc.count.uid == ncap.uid):
    return None
  nbuf = t_alloc.var
  if nbuf.type != vec_buf.type:
    return None
  if not (
    isinstance(t_copy, ForRange)
    and _is_const_int(t_copy.start, 0)
    and isinstance(t_copy.stop, Var)
    and t_copy.stop.uid == vec_len.uid
    and _is_const_int(t_copy.step, 1)
  ):
    return None
  cbody = [t for t in t_copy.body if not isinstance(t, (Comment, ReleaseScope))]
  if not (
    len(cbody) == 1
    and isinstance(cbody[0], Store)
    and cbody[0].buf.uid == nbuf.uid
    and isinstance(cbody[0].index, Var)
    and cbody[0].index.uid == t_copy.var.uid
    and isinstance(cbody[0].value, Load)
    and cbody[0].value.buf.uid == vec_buf.uid
    and isinstance(cbody[0].value.index, Var)
    and cbody[0].value.index.uid == t_copy.var.uid
  ):
    return None
  if not isinstance(t_rel, Release):
    return None
  vec_keep = t_rel.var
  if not (
    isinstance(t_keep, Assign)
    and t_keep.var.uid == vec_keep.uid
    and isinstance(t_keep.value, Var)
    and t_keep.value.uid == nbuf.uid
    and isinstance(t_buf, Assign)
    and t_buf.var.uid == vec_buf.uid
    and isinstance(t_buf.value, Var)
    and t_buf.value.uid == nbuf.uid
    and isinstance(t_cap, Assign)
    and t_cap.var.uid == vec_cap.uid
    and isinstance(t_cap.value, Var)
    and t_cap.value.uid == ncap.uid
  ):
    return None
  return vec_buf, vec_keep, vec_len, vec_cap, s1.value


def _find_fresh_vec_init(
  out: list[Stmt],
  vec_buf: Var,
  vec_keep: Var,
  vec_len: Var,
  vec_cap: Var,
) -> tuple[int, int, int, int] | None:
  """If ``(vec_buf, vec_keep, vec_len, vec_cap)`` were freshly allocated in ``out``
  with ``len == 0`` and never referenced since, return their statement indices in ``out``."""
  # Track single-def constant aliases (e.g. SSA bufferization's ``vec_cap_13_387 = 8; vec_cap_13 = vec_cap_13_387``).
  const_defs: dict[int, int | None] = {}
  for st in out:
    if isinstance(st, Assign) and not isinstance(st.var.type, BufType):
      uid = st.var.uid
      if uid in const_defs:
        const_defs[uid] = None
      elif isinstance(st.value, Const) and not isinstance(st.value.value, bool):
        try:
          const_defs[uid] = int(st.value.value)
        except (TypeError, ValueError):
          const_defs[uid] = None
      else:
        const_defs[uid] = None

  def _resolves_const(expr: Expr, val: int) -> bool:
    if _is_const_int(expr, val):
      return True
    return isinstance(expr, Var) and const_defs.get(expr.uid) == val

  v_uids = {vec_buf.uid, vec_keep.uid, vec_len.uid, vec_cap.uid}
  idx_alloc = idx_keep = idx_cap = idx_len = -1
  for i in range(len(out) - 1, -1, -1):
    st = out[i]
    if isinstance(st, Alloc) and st.var.uid == vec_buf.uid and _resolves_const(st.count, 8):
      idx_alloc = i
      break
    if (
      isinstance(st, Assign)
      and st.var.uid == vec_keep.uid
      and isinstance(st.value, Var)
      and st.value.uid == vec_buf.uid
      and idx_keep < 0
    ):
      idx_keep = i
      continue
    if isinstance(st, Assign) and st.var.uid == vec_cap.uid and _resolves_const(st.value, 8) and idx_cap < 0:
      idx_cap = i
      continue
    if isinstance(st, Assign) and st.var.uid == vec_len.uid and _resolves_const(st.value, 0) and idx_len < 0:
      idx_len = i
      continue
    # Any other reference to the vector's state disqualifies fresh-init hoisting.
    if _used_var_uids_stmts([st]) & v_uids:
      return None
    for sub in ir.walk_stmts([st]):
      if isinstance(sub, Assign) and sub.var.uid in v_uids:
        return None
      if isinstance(sub, Store) and sub.buf.uid in v_uids:
        return None
      if isinstance(sub, (Alloc, Release)) and sub.var.uid in v_uids:
        return None
  if idx_alloc < 0 or idx_keep < 0 or idx_cap < 0 or idx_len < 0:
    return None
  if not (idx_alloc < idx_keep and idx_alloc < idx_cap and idx_alloc < idx_len):
    return None
  return idx_alloc, idx_keep, idx_cap, idx_len


def _try_presize_vec_appends(
  out: list[Stmt],
  loop: ForRange,
  cur_vars: dict[int, Var],
  alloc_map: dict[int, Alloc],
) -> tuple[list[Stmt], list[Stmt]] | None:
  """Hoist capacity reservation out of a counted ``ForRange`` whose body performs
  unconditional ``vec_append``s, eliminating per-iteration doubling reallocations
  and turning the loop into a pure DOALL ``IndexMap`` candidate.

  Mutates ``out`` (only when removing fresh 8-element inits that are moved to
  ``pre_stmts``) and ``loop.body`` in place; returns ``(pre_stmts, post_stmts)``
  or ``None`` if no eligible ``vec_append`` triples were found.
  """
  if not _is_const_int(loop.step, 1):
    return None
  raw_body = [s for s in loop.body if not isinstance(s, (Comment, ReleaseScope))]
  if len(raw_body) < 3 or _has_forbidden_control(raw_body):
    return None
  # Scan top-level body for vec_append triples.
  matches: list[tuple[int, Var, Var, Var, Var, Expr]] = []
  seen_bufs: set[int] = set()
  i = 0
  while i + 2 < len(raw_body):
    m = _match_vec_append_triple(raw_body[i], raw_body[i + 1], raw_body[i + 2])
    if m is not None:
      vb, vk, vl, vc, val = m
      if vb.uid in seen_bufs:
        return None  # multiple appends to same vec in one iteration
      seen_bufs.add(vb.uid)
      matches.append((i, vb, vk, vl, vc, val))
      i += 3
      continue
    i += 1
  if not matches:
    return None

  matched_pos = {p for pos, *_ in matches for p in (pos, pos + 1, pos + 2)}
  all_vec_uids = {u for _, vb, vk, vl, vc, _ in matches for u in (vb.uid, vk.uid, vl.uid, vc.uid)}
  # Ensure none of the matched vector variables are referenced anywhere outside their triple.
  for idx, st in enumerate(raw_body):
    if idx in matched_pos:
      continue
    if _used_var_uids_stmts([st]) & all_vec_uids:
      return None
    for sub in ir.walk_stmts([st]):
      if isinstance(sub, Assign) and sub.var.uid in all_vec_uids:
        return None
      if isinstance(sub, Store) and sub.buf.uid in all_vec_uids:
        return None
      if isinstance(sub, (Alloc, Release)) and sub.var.uid in all_vec_uids:
        return None
  for _, _, _, _, _, val in matches:
    if _used_var_uids_expr(val) & all_vec_uids:
      return None

  is_zero_start = _is_const_int(loop.start, 0)
  n_iter = Var("vec_n", I)
  n_expr = imax(loop.stop, ZERO) if is_zero_start else imax(isub(loop.stop, loop.start), ZERO)
  pre_stmts: list[Stmt] = [Assign(n_iter, n_expr)]
  post_stmts: list[Stmt] = []
  drop_out_indices: set[int] = set()
  store_by_pos: dict[int, Store] = {}
  iv_off: Expr = loop.var if is_zero_start else isub(loop.var, loop.start)

  for pos, vb, vk, vl, vc, val in matches:
    fresh = _find_fresh_vec_init(out, vb, vk, vl, vc)
    if fresh is not None:
      drop_out_indices.update(fresh)
      cap_v = Var("vec_icap", I)
      new_alloc = Alloc(vb, cap_v, zero=False)
      alloc_map[vb.uid] = new_alloc
      pre_stmts.extend(
        [
          Assign(cap_v, imax(n_iter, Const(8, I))),
          new_alloc,
          Assign(vk, vb),
          Assign(vc, cap_v),
        ]
      )
      store_by_pos[pos] = Store(vb, iv_off, val)
      post_stmts.append(Assign(vl, n_iter))
    else:
      base_v = Var("vec_base", I)
      need_v = Var("vec_need", I)
      ncap_v = Var("vec_ncap", I)
      nbuf_v = Var("vec_nbuf", vb.type)
      vi = Var("vi", I)
      cp_sc = Scope("loop")
      grow_blk: list[Stmt] = [
        Assign(ncap_v, imax(need_v, imul(vc, Const(2, I)))),
        Alloc(nbuf_v, ncap_v, zero=False),
        ForRange(vi, ZERO, base_v, ONE, [Store(nbuf_v, vi, Load(vb, vi)), ReleaseScope(cp_sc)], cp_sc, simd=True),
        Release(vk),
        Assign(vk, nbuf_v),
        Assign(vb, nbuf_v),
        Assign(vc, ncap_v),
      ]
      pre_stmts.extend(
        [
          Assign(base_v, vl),
          Assign(need_v, iadd(base_v, n_iter)),
          If(cmp("gt", need_v, vc), grow_blk, []),
        ]
      )
      store_by_pos[pos] = Store(vb, iadd(base_v, iv_off), val)
      post_stmts.append(Assign(vl, need_v))

  if drop_out_indices:
    out[:] = [st for idx, st in enumerate(out) if idx not in drop_out_indices]

  new_body: list[Stmt] = []
  idx = 0
  while idx < len(raw_body):
    if idx in store_by_pos:
      new_body.append(store_by_pos[idx])
      idx += 3
    else:
      new_body.append(raw_body[idx])
      idx += 1
  if loop.scope.owned:
    new_body.append(ReleaseScope(loop.scope))
  else:
    new_body.append(ReleaseScope(loop.scope))
  loop.body = new_body
  cur_vars.update(_assigned_vars(pre_stmts))
  return pre_stmts, post_stmts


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
  changed_flag: list[bool] | None = None,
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
      s.then = _lift_block(
        s.then, fn, owner, cur_vars, live_after, buffers, alloc_map, facts.fork(), in_parallel, changed_flag
      )
      s.orelse = _lift_block(
        s.orelse, fn, owner, cur_vars, live_after, buffers, alloc_map, facts.fork(), in_parallel, changed_flag
      )
      out.append(s)
      cur_vars.update(_assigned_vars([s]))
      continue

    if isinstance(s, IndexMap):
      sub_vars = dict(cur_vars)
      for iv in s.index:
        sub_vars[iv.uid] = iv
      s.body = _lift_block(
        s.body, fn, s.scope, sub_vars, set(), buffers, alloc_map, facts.fork(), in_parallel or s.parallel, changed_flag
      )
      collapsed = _try_collapse_nested_map(s, owner)
      if collapsed is not None:
        if changed_flag is not None:
          changed_flag[0] = True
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
      s.body = _lift_block(
        s.body, fn, s.scope, sub_vars, loop_live, buffers, alloc_map, facts.fork(), in_parallel, changed_flag
      )

      # 0. Pre-size unconditional counted Vec.append loops so DOALL can lift them to IndexMap
      vec_pre_post = _try_presize_vec_appends(out, s, cur_vars, alloc_map)
      vec_post: list[Stmt] = []
      if vec_pre_post is not None:
        if changed_flag is not None:
          changed_flag[0] = True
        v_pre, vec_post = vec_pre_post
        out.extend(v_pre)
        cur_vars.update(_assigned_vars(v_pre))

      # Now try lifting this ForRange:
      # 1. Indexed associative scatter (h[idx[i]] += val[i])
      lifted = _try_lift_scatter(s, fn, owner, cur_vars, live_after, buffers, alloc_map, facts, in_parallel)
      if lifted is not None:
        if changed_flag is not None:
          changed_flag[0] = True
        out.extend(lifted)
        out.extend(vec_post)
        cur_vars.update(_assigned_vars(lifted))
        cur_vars.update(_assigned_vars(vec_post))
        continue

      # 2. Associative scalar / multi / argmin-argmax reduction
      red_res = _try_lift_reduce(out, s, owner, cur_vars, live_after, facts)
      if red_res is not None:
        if changed_flag is not None:
          changed_flag[0] = True
        keep_n, repl = red_res
        out = out[:keep_n]
        out.extend(repl)
        out.extend(vec_post)
        cur_vars.update(_assigned_vars(repl))
        cur_vars.update(_assigned_vars(vec_post))
        continue

      # 3. DOALL independent parallel loop
      doall = _try_lift_doall(s, owner, cur_vars, live_after, buffers, facts, in_parallel)
      if doall is not None:
        if changed_flag is not None:
          changed_flag[0] = True
        if isinstance(doall[-1], IndexMap):
          collapsed = _try_collapse_nested_map(doall[-1], owner)
          if collapsed is not None:
            doall = [*doall[:-1], *collapsed]
        out.extend(doall)
        out.extend(vec_post)
        cur_vars.update(_assigned_vars(doall))
        cur_vars.update(_assigned_vars(vec_post))
        continue

      # 4. Canonical N-D single- or multi-buffer causal DP nest -> IndexWavefront
      post_slice = stmts[k + 1 :]
      wf_res = _try_lift_wavefront(
        s, out, post_slice, fn, owner, cur_vars, live_after, buffers, alloc_map, facts, in_parallel
      )
      if wf_res is not None:
        if changed_flag is not None:
          changed_flag[0] = True
        drop_indices, repl = wf_res
        for d_idx in drop_indices:
          del out[d_idx]
        stmts[k + 1 :] = post_slice
        out.extend(repl)
        out.extend(vec_post)
        cur_vars.update(_assigned_vars(repl))
        cur_vars.update(_assigned_vars(vec_post))
        continue

      out.append(s)
      out.extend(vec_post)
      cur_vars.update(_assigned_vars([s, *vec_post]))
      continue

    out.append(s)
    cur_vars.update(_assigned_vars([s]))

  return out


def _prune_dead_scalar_assigns(fn: ir.Function) -> bool:
  """Drop pure scalar assignments unreachable from observable roots before lifting loops.

  Eliminates dead Python loop-variable phi cycles (e.g. reused ``for c`` / ``for j``
  loop variables threaded through an enclosing loop) that would otherwise look live
  and block DOALL ``IndexMap`` / ``IndexReduce`` lifting."""
  from .simplify import live_vars

  live = live_vars(fn, keep_folds=True)
  removed = [False]

  def _sweep_scalars(block: list[Stmt]) -> None:
    out: list[Stmt] = []
    for s in block:
      for sub in ir.sub_blocks(s):
        _sweep_scalars(sub)
      if (
        isinstance(s, Assign)
        and not isinstance(s.var.type, BufType)
        and s.var.uid not in live
        and not any(isinstance(x, ir.RtCall) and not x.pure for x in ir.walk_expr(s.value))
      ):
        removed[0] = True
        continue
      out.append(s)
    block[:] = out

  _sweep_scalars(fn.body)
  return removed[0]


def lift_loops(fn: ir.Function, options=None, ctx=None) -> None:
  """Lift eligible sequential ``ForRange`` loops in ``fn`` into ``IndexScatter``, ``IndexReduce``, and ``IndexMap``."""
  if _prune_dead_scalar_assigns(fn) and ctx is not None:
    ctx.notify_block_changed()
  buffers = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
  alloc_map = {s.var.uid: s for s in ir.walk_stmts(fn.body) if isinstance(s, Alloc)}
  facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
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

  changed_flag = [False]
  fn.body = _lift_block(
    fn.body,
    fn,
    fn.scope,
    param_vars,
    result_uids,
    buffers,
    alloc_map,
    facts,
    in_parallel=False,
    changed_flag=changed_flag,
  )
  if changed_flag[0] and ctx is not None:
    ctx.notify_block_changed()


__all__ = ["lift_loops"]
