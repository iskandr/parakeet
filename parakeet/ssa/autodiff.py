"""SSA IR-Level Automatic Differentiation (JVP, VJP, HVP) on Parakeet's 5-Op Value-Level SSA IR.

Wave 6 Phase 6C (`#133` + `#253`):
Differentiates directly on the 5-op value-level SSA IR **before** unified
``IndexTile`` scheduling and late bufferization, emitting standard 5-op SSA
nodes that pass :func:`~parakeet.ssa.verify.verify_ssa` and lower cleanly via
:func:`~parakeet.ssa.bufferize.bufferize_ssa_to_ir` -> ``verify_ir`` -> unified
``IndexTile`` / ``monoid_tile`` / target codegen.

Highlights:
* **Scalar / Expr chain rule**: Reuses :data:`~parakeet.transforms.derivatives.PARTIALS`
  with exact zero-NaN guards on singular subderivatives (``div``, ``pow``, ``sqrt``,
  ``log``, etc.) and branch-safe ``select`` / ``max`` / ``min`` handling.
* **Structural AD for all 5 core SSA ops + views/mutations**:
  1. ``ssa.Map`` (including nested ``ssa.Reduce``): JVP emits a coupled primal+tangent
     ``ssa.Map``; VJP emits clean ``ssa.Map`` / ``ssa.Map+ssa.Reduce`` for coordinate-aligned
     projections/contractions and ``ssa.Scatter(add)`` for repeated gathers, partial
     injective slices, and general indirect/affine indexing.
  2. ``ssa.Reduce``: parallel ``add``, tie-splitting ``max``/``min`` (matching
     Parakeet's convention), zero-safe ``mul``, exact ``online_lse``, and general
     ``Fold``+``Carry`` combiners.
  3. ``ssa.Recur``: coupled primal+tangent ``ssa.Recur`` for JVP; reversed offset
     cone (``-delta`` with ``-normal``) ``ssa.Recur`` for VJP across 1D scans,
     multi-state coupled recurrences, and N-D banded wavefront DPs, recording
     ``O(sqrt(span))`` hyperplane checkpointing schedules.
  4. ``ssa.Expand``: 0/1 boolean filter and 1-to-K ragged expansion (pulling
     cotangents back through ``emit_body`` via parent/local index mapping +
     ``ssa.Scatter(add)`` / ``ssa.Reduce(add)``).
  5. ``ssa.Scatter``: additive ``add`` scatter (VJP gathers ``dOut`` at ``dests``
     and passes ``dOut`` to ``init_tensor``) and ``ordered=True`` ``assign``
     scatter (exact last-write-wins adjoint via winner index tracking).
  6. ``SliceView``, ``SetItem``, ``SetSlice``, ``ssa.LiteralTensor``, ``ssa.If``.
* **General Rematerialization Policy** (:func:`select_rematerializable_maps`):
  Purely structural size/axis-dominance rule — zero domain-specific matchers.
  Any pure ``ssa.Map`` whose element count / axis multiset dominates its
  producers is rematerialized in the backward pass rather than saved as a primal
  residual, eliminating ``O(M*N)`` residual storage uniformly across softmax
  attention, softcap attention, ALiBi attention, RBF kernels, and Pairwise LSE.
* **Higher-Order HVP** (:func:`ssa_hvp`): True forward-over-reverse composition
  ``ssa_jvp(ssa_vjp(fn, return_primals=False))``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from ..errors import UnsupportedError
from ..ndtypes import Bool, Float64, Int64, ScalarType
from ..syntax import ir, ops
from ..transforms.derivatives import _USES_RESULT, PARTIALS, is_float
from . import ir as ssa
from .ir import (
  RecurInitRegion,
  SetItem,
  SetSlice,
  SliceView,
  TensorGet,
  TensorType,
  ssa_stmt_defs,
  ssa_stmt_reads,
  subst_ssa_expr,
  walk_ssa_expr,
  walk_ssa_stmts,
)

# Ops whose partial derivative can evaluate to +-inf / NaN at boundary points.
# Guarding `factor * p` with `select(factor == 0.0, 0.0, factor * p)` prevents
# 0 * inf = NaN on inactive branches, masked entries, and singular points.
_SINGULAR_PARTIAL_OPS = frozenset(
  {
    "div",
    "pow",
    "sqrt",
    "cbrt",
    "log",
    "log2",
    "log10",
    "log1p",
    "arcsin",
    "arccos",
    "arccosh",
    "arctanh",
    "hypot",
    "arctan2",
  }
)

_FLAT_OPS = frozenset({"floor", "ceil", "trunc", "rint", "floordiv"})


# ---------------------------------------------------------------------------
# Basic expression & type helpers
# ---------------------------------------------------------------------------


def _is_float_ty(ty: object) -> bool:
  if isinstance(ty, TensorType):
    return ty.dtype.kind == "f"
  return isinstance(ty, ScalarType) and ty.kind == "f"


def _is_float_val(v: ssa.Val) -> bool:
  return _is_float_ty(v.ty)


def _zero_const(t: ScalarType) -> ir.Const:
  return ir.Const(0.0 if t.kind == "f" else 0, t.strong)


def _one_const(t: ScalarType) -> ir.Const:
  return ir.Const(1.0 if t.kind == "f" else 1, t.strong)


def _cast_scalar(e: ir.Expr, t: ScalarType) -> ir.Expr:
  if isinstance(e.type, ScalarType) and e.type.strong is t.strong:
    return e
  return ir.Cast(e, t.strong)


def _fop(op: str, t: ScalarType, *args: ir.Expr) -> ir.Expr:
  return ops.prim(op, tuple(_cast_scalar(a, t) for a in args), t.strong)


def _is_const_val(e: ir.Expr, val: float | int) -> bool:
  return isinstance(e, ir.Const) and not isinstance(e.value, bool) and e.value == val


def _const_int(e: ir.Expr) -> int | None:
  if isinstance(e, ir.Const) and isinstance(e.value, int) and not isinstance(e.value, bool):
    return int(e.value)
  return None


_DAG_TRAPPING_INT_OPS = frozenset({"div", "floordiv", "mod", "lshift", "rshift"})


def _dag_node_is_speculative_safe(e: ir.Expr, memo: dict[int, tuple[ir.Expr, bool]], safe_tgets: set[int]) -> bool:
  eid = id(e)
  hit = memo.get(eid)
  if hit is not None and hit[0] is e:
    return hit[1]
  if isinstance(e, (ir.Const, ir.Var, ir.Null, ssa.Val)):
    ok = True
  elif isinstance(e, TensorGet):
    ok = eid in safe_tgets
  elif isinstance(e, (ir.Load, ir.RtCall)):
    ok = False
  elif isinstance(e, ir.Cast):
    ok = not (e.type.kind in "iu" and e.arg.type.kind == "f") and _dag_node_is_speculative_safe(e.arg, memo, safe_tgets)
  elif isinstance(e, ir.Prim):
    if e.op in _DAG_TRAPPING_INT_OPS and not e.type.is_float:
      ok = False
    else:
      ok = all(_dag_node_is_speculative_safe(a, memo, safe_tgets) for a in e.args)
  else:
    ok = False
  memo[eid] = (e, ok)
  return ok


def _unshare_expr_dag(block: list[ssa.Stmt], expr: ir.Expr, *, safe_tgets: set[int] | None = None) -> ir.Expr:
  """Materialize shared ``ir.Prim`` sub-expressions (referenced >= 2 times by identity)
  as ``ssa.Const`` bindings in ``block`` so DAG rules like ``_digamma_expr`` stay O(|V|)
  instead of expanding exponentially into multi-kilobyte expression trees."""
  if not isinstance(expr, (ir.Prim, ir.Cast)):
    return expr
  counts: dict[int, int] = {}
  uncond: set[int] = set()
  has_shared = False

  def _count(n: ir.Expr, is_cond: bool) -> None:
    nonlocal has_shared
    if not isinstance(n, (ir.Prim, ir.Cast)):
      return
    nid = id(n)
    if not is_cond:
      uncond.add(nid)
    c = counts.get(nid, 0) + 1
    counts[nid] = c
    if c == 2:
      if isinstance(n, ir.Prim):
        has_shared = True
      return  # already traversed children on first visit
    if isinstance(n, ir.Cast):
      _count(n.arg, is_cond)
    elif n.op in ("select", "and", "or"):
      for idx_a, a in enumerate(n.args):
        _count(a, is_cond or idx_a > 0)
    else:
      for a in n.args:
        _count(a, is_cond)

  _count(expr, False)
  if not has_shared:
    return expr

  stgets = safe_tgets if safe_tgets is not None else set()
  safe_memo: dict[int, tuple[ir.Expr, bool]] = {}
  bound_vals: dict[int, ssa.Val] = {}
  rebuilt_memo: dict[int, ir.Expr] = {}

  def _rebuild(n: ir.Expr) -> ir.Expr:
    nid = id(n)
    bv = bound_vals.get(nid)
    if bv is not None:
      return bv
    rm = rebuilt_memo.get(nid)
    if rm is not None:
      return rm
    if isinstance(n, ir.Cast):
      na = _rebuild(n.arg)
      res: ir.Expr = n if na is n.arg else ir.Cast(na, n.type)
    elif isinstance(n, ir.Prim):
      new_args = tuple(_rebuild(a) for a in n.args)
      res = n if all(x is y for x, y in zip(new_args, n.args)) else ir.Prim(n.op, new_args, n.type)
      if (
        n is not expr
        and counts.get(nid, 0) >= 2
        and isinstance(res.type, ScalarType)
        and (nid in uncond or _dag_node_is_speculative_safe(res, safe_memo, stgets))
      ):
        v = ssa.Val("dag", res.type.strong)
        block.append(ssa.Const(v, res))
        bound_vals[nid] = v
        return v
    else:
      res = n
    rebuilt_memo[nid] = res
    return res

  return _rebuild(expr)


def _emit_const(block: list[ssa.Stmt], expr: ir.Expr, name: str = "t") -> ssa.Val:
  if isinstance(expr, ssa.Val) and expr.is_scalar:
    return expr
  expr = _unshare_expr_dag(block, expr)
  ty = expr.type
  assert isinstance(ty, ScalarType), f"expected ScalarType, got {ty}"
  v = ssa.Val(name, ty.strong)
  block.append(ssa.Const(v, expr))
  return v


def _emit_zero_tensor(block: list[ssa.Stmt], ty: TensorType, name: str = "z") -> ssa.Val:
  v = ssa.Val(name, ty)
  block.append(ssa.LiteralTensor(v, zero=True))
  return v


def _make_simple_fold(
  op: str, val: ir.Expr, dtype: ScalarType, init: ir.Expr | None = None, name: str = "red"
) -> ir.Fold:
  t = dtype.strong
  a = ir.Var(f"{name}_a", t)
  b = ir.Var(f"{name}_b", t)
  r = ir.Var(f"{name}_r", t)
  if init is None:
    if op == "add":
      init = ir.Const(0.0 if t.kind == "f" else 0, t)
    elif op == "mul":
      init = ir.Const(1.0 if t.kind == "f" else 1, t)
    elif op == "max":
      init = ir.Const(float("-inf"), t)
    elif op == "min":
      init = ir.Const(float("inf"), t)
  return ir.Fold(
    result=r,
    value=_cast_scalar(val, t),
    a=a,
    b=b,
    combine=[],
    combined=ops.prim(op, (a, b), t),
    init=None if init is None else _cast_scalar(init, t),
    op=op,
  )


def make_online_lse_fold(
  val_expr: ir.Expr,
  dtype: ScalarType = Float64,
  weight_expr: ir.Expr | None = None,
  name: str = "lse",
) -> ir.Fold:
  """Build a NaN-safe associative ``online_lse`` ``ir.Fold`` computing ``(m, l)`` where
  ``m = max_j x_j`` and ``l = sum_j w_j * exp(x_j - m)``."""
  t = dtype.strong
  ma = ir.Var(f"{name}_ma", t)
  mb = ir.Var(f"{name}_mb", t)
  mr = ir.Var(f"{name}_m", t)
  la = ir.Var(f"{name}_la", t)
  lb = ir.Var(f"{name}_lb", t)
  lr = ir.Var(f"{name}_l", t)
  m_new = ir.Var(f"{name}_mn", t)
  z = ir.Const(0.0, t)
  ea = ops.select(
    ops.cmp("eq", la, z),
    z,
    _fop("mul", t, la, _fop("exp", t, _fop("sub", t, ma, m_new))),
  )
  eb = ops.select(
    ops.cmp("eq", lb, z),
    z,
    _fop("mul", t, lb, _fop("exp", t, _fop("sub", t, mb, m_new))),
  )
  carry = ir.Carry(
    result=lr,
    value=_cast_scalar(weight_expr, t) if weight_expr is not None else ir.Const(1.0, t),
    a=la,
    b=lb,
    combined=_fop("add", t, ea, eb),
    init=z,
  )
  return ir.Fold(
    result=mr,
    value=_cast_scalar(val_expr, t),
    a=ma,
    b=mb,
    combine=[ir.Assign(m_new, _fop("max", t, ma, mb))],
    combined=m_new,
    init=ir.Const(float("-inf"), t),
    op=None,
    carries=[carry],
  )


def _is_neginf_const(e: ir.Expr) -> bool:
  return isinstance(e, ir.Const) and isinstance(e.value, float) and math.isinf(e.value) and e.value < 0


def _is_finite_const(e: ir.Expr) -> bool:
  if not isinstance(e, ir.Const):
    return False
  if isinstance(e.value, bool):
    return False
  if isinstance(e.value, int):
    return True
  return isinstance(e.value, float) and math.isfinite(e.value)


def _fold_mentions_inf(fold: ir.Fold, carry: ir.Carry) -> bool:
  exprs = [e for st in ir.walk_stmts(fold.combine) for e in ir.stmt_exprs(st)] + [fold.combined, carry.combined]
  for ex in exprs:
    for node in ir.walk_expr(ex):
      if isinstance(node, ir.Const) and isinstance(node.value, float) and math.isinf(node.value):
        return True
      if isinstance(node, ir.Prim) and node.op in ("isinf", "isfinite"):
        return True
  return False


def _specialize_lse_world(
  stmts: list[ir.Stmt],
  out_p: ir.Expr,
  out_c: ir.Expr,
  ma_var: ir.Var,
  mb_var: ir.Var,
  la_var: ir.Var,
  lb_var: ir.Var,
  *,
  ma_neginf: bool,
  mb_neginf: bool,
) -> tuple[list[ir.Stmt], ir.Expr, ir.Expr]:
  """Specialize an LSE combiner IR for a fixed finiteness world of ``(ma, mb)``.

  Never drops or fabricates branches: evaluates ``-inf`` comparisons, ``max``, ``sub``,
  ``add``, ``exp``, ``select``, and ``ir.If`` using exact IEEE-754 ``-inf`` rules so any
  live user sentinel branch (e.g. ``np.where(a[0] == -np.inf, 2.0 * b[1], v)``) is
  preserved verbatim in the ``ma == -inf`` world and rejected if it deviates from LSE!
  """
  t = ma_var.type.strong
  val_map: dict[int, ir.Expr] = {}
  neginf_uids: set[int] = set()
  finite_uids: set[int] = {la_var.uid, lb_var.uid}
  if ma_neginf:
    neginf_uids.add(ma_var.uid)
    val_map[ma_var.uid] = ir.Const(float("-inf"), t)
  else:
    finite_uids.add(ma_var.uid)
  if mb_neginf:
    neginf_uids.add(mb_var.uid)
    val_map[mb_var.uid] = ir.Const(float("-inf"), t)
  else:
    finite_uids.add(mb_var.uid)

  def _is_ni(e: ir.Expr, ni: set[int]) -> bool:
    return _is_neginf_const(e) or (isinstance(e, ir.Var) and e.uid in ni)

  def _is_fin(e: ir.Expr, fin: set[int]) -> bool:
    if _is_finite_const(e):
      return True
    if isinstance(e, ir.Var):
      return e.uid in fin
    if isinstance(e, ir.Cast):
      return _is_fin(e.arg, fin)
    if isinstance(e, ir.Prim):
      if e.op in ("max", "min", "add", "sub", "mul", "neg", "pos", "abs", "exp", "exp2"):
        return all(_is_fin(a, fin) for a in e.args)
      if e.op == "select" and len(e.args) == 3:
        return _is_fin(e.args[1], fin) and _is_fin(e.args[2], fin)
    return False

  def _spec_expr(e: ir.Expr, vm: dict[int, ir.Expr], ni: set[int], fin: set[int]) -> ir.Expr:
    if isinstance(e, ir.Var):
      return vm.get(e.uid, e)
    if isinstance(e, ir.Const):
      return e
    if isinstance(e, ir.Cast):
      a = _spec_expr(e.arg, vm, ni, fin)
      if _is_neginf_const(a) and e.type.kind == "f":
        return ir.Const(float("-inf"), e.type)
      return ir.Cast(a, e.type)
    if isinstance(e, ir.Prim):
      op = e.op
      if op == "select" and len(e.args) == 3:
        sc = _spec_expr(e.args[0], vm, ni, fin)
        if isinstance(sc, ir.Const) and sc.value is True:
          return _spec_expr(e.args[1], vm, ni, fin)
        if isinstance(sc, ir.Const) and sc.value is False:
          return _spec_expr(e.args[2], vm, ni, fin)
        return ir.Prim(
          "select",
          (sc, _spec_expr(e.args[1], vm, ni, fin), _spec_expr(e.args[2], vm, ni, fin)),
          e.type,
        )
      if op == "and" and len(e.args) == 2:
        sa = _spec_expr(e.args[0], vm, ni, fin)
        if isinstance(sa, ir.Const) and sa.value is False:
          return ir.Const(False, Bool)
        sb = _spec_expr(e.args[1], vm, ni, fin)
        if isinstance(sb, ir.Const) and sb.value is False:
          return ir.Const(False, Bool)
        if isinstance(sa, ir.Const) and sa.value is True:
          return sb
        if isinstance(sb, ir.Const) and sb.value is True:
          return sa
        return ir.Prim("and", (sa, sb), e.type)
      if op == "or" and len(e.args) == 2:
        sa = _spec_expr(e.args[0], vm, ni, fin)
        if isinstance(sa, ir.Const) and sa.value is True:
          return ir.Const(True, Bool)
        sb = _spec_expr(e.args[1], vm, ni, fin)
        if isinstance(sb, ir.Const) and sb.value is True:
          return ir.Const(True, Bool)
        if isinstance(sa, ir.Const) and sa.value is False:
          return sb
        if isinstance(sb, ir.Const) and sb.value is False:
          return sa
        return ir.Prim("or", (sa, sb), e.type)
      if op == "not" and len(e.args) == 1:
        sa = _spec_expr(e.args[0], vm, ni, fin)
        if isinstance(sa, ir.Const) and isinstance(sa.value, bool):
          return ir.Const(not sa.value, Bool)
        return ir.Prim("not", (sa,), e.type)

      sargs = tuple(_spec_expr(a, vm, ni, fin) for a in e.args)
      if op == "isinf" and len(sargs) == 1:
        if _is_ni(sargs[0], ni):
          return ir.Const(True, Bool)
        if _is_fin(sargs[0], fin):
          return ir.Const(False, Bool)
      elif op == "isfinite" and len(sargs) == 1:
        if _is_ni(sargs[0], ni):
          return ir.Const(False, Bool)
        if _is_fin(sargs[0], fin):
          return ir.Const(True, Bool)
      elif op == "isnan" and len(sargs) == 1:
        if _is_ni(sargs[0], ni) or _is_fin(sargs[0], fin):
          return ir.Const(False, Bool)
      elif op in ("eq", "ne", "lt", "le", "gt", "ge") and len(sargs) == 2:
        x, y = sargs
        x_ni, y_ni = _is_ni(x, ni), _is_ni(y, ni)
        x_fin, y_fin = _is_fin(x, fin), _is_fin(y, fin)
        if x_ni and y_ni:
          return ir.Const(op in ("eq", "le", "ge"), Bool)
        if x_ni and y_fin:
          return ir.Const(op in ("ne", "lt", "le"), Bool)
        if x_fin and y_ni:
          return ir.Const(op in ("ne", "gt", "ge"), Bool)
      elif op == "max" and len(sargs) == 2:
        x, y = sargs
        if _is_ni(x, ni):
          return y
        if _is_ni(y, ni):
          return x
      elif op == "min" and len(sargs) == 2:
        x, y = sargs
        if _is_ni(x, ni):
          return x
        if _is_ni(y, ni):
          return y
      elif op == "sub" and len(sargs) == 2:
        x, y = sargs
        if _is_ni(x, ni) and _is_fin(y, fin):
          return ir.Const(float("-inf"), e.type)
      elif op == "add" and len(sargs) == 2:
        x, y = sargs
        if (_is_ni(x, ni) and (_is_fin(y, fin) or _is_ni(y, ni))) or (_is_fin(x, fin) and _is_ni(y, ni)):
          return ir.Const(float("-inf"), e.type)
      elif op in ("exp", "exp2") and len(sargs) == 1:
        if _is_ni(sargs[0], ni):
          return ir.Const(0.0, e.type)
      return ir.Prim(op, sargs, e.type)
    return e

  def _spec_block(blk: list[ir.Stmt], vm: dict[int, ir.Expr], ni: set[int], fin: set[int]) -> list[ir.Stmt]:
    out: list[ir.Stmt] = []
    for st in blk:
      if isinstance(st, ir.Assign):
        v = _spec_expr(st.value, vm, ni, fin)
        if _is_ni(v, ni):
          ni.add(st.var.uid)
          fin.discard(st.var.uid)
          vm[st.var.uid] = ir.Const(float("-inf"), st.var.type.strong)
        elif isinstance(v, ir.Const):
          vm[st.var.uid] = v
          ni.discard(st.var.uid)
          if _is_finite_const(v):
            fin.add(st.var.uid)
          else:
            fin.discard(st.var.uid)
        else:
          vm.pop(st.var.uid, None)
          ni.discard(st.var.uid)
          if _is_fin(v, fin):
            fin.add(st.var.uid)
          else:
            fin.discard(st.var.uid)
          out.append(ir.Assign(st.var, v))
      elif isinstance(st, ir.If):
        sc = _spec_expr(st.cond, vm, ni, fin)
        if isinstance(sc, ir.Const) and sc.value is True:
          out.extend(_spec_block(st.then, vm, ni, fin))
        elif isinstance(sc, ir.Const) and sc.value is False:
          out.extend(_spec_block(st.orelse, vm, ni, fin))
        else:
          t_vm, t_ni, t_fin = dict(vm), set(ni), set(fin)
          e_vm, e_ni, e_fin = dict(vm), set(ni), set(fin)
          tb = _spec_block(st.then, t_vm, t_ni, t_fin)
          eb = _spec_block(st.orelse, e_vm, e_ni, e_fin)
          for sub in ir.walk_stmts([*st.then, *st.orelse]):
            for d in ir.stmt_defs(sub):
              vm.pop(d.uid, None)
              ni.discard(d.uid)
              if d.uid in t_fin and d.uid in e_fin:
                fin.add(d.uid)
              else:
                fin.discard(d.uid)
          out.append(ir.If(sc, tb, eb))
      else:
        out.append(st)
    return out

  out_blk = _spec_block(stmts, val_map, neginf_uids, finite_uids)
  return (
    out_blk,
    _spec_expr(out_p, val_map, neginf_uids, finite_uids),
    _spec_expr(out_c, val_map, neginf_uids, finite_uids),
  )


def _is_online_lse_fold(fold: ir.Fold) -> bool:
  """Prove symbolically that ``fold`` is the exact unit-temperature ``online_lse`` monoid:
  ``(max(a0, b0), a1 * exp(a0 - max(a0, b0)) + b1 * exp(b0 - max(a0, b0)))``
  with unseeded or exact identity ``(-inf, 0.0)`` initialization, including all ``-inf``
  sentinel boundary worlds so live user sentinel branches are never dropped.
  """
  if len(fold.carries) != 1:
    return False
  c = fold.carries[0]
  t = fold.a.type.strong
  ct = c.a.type.strong
  if t.kind != "f" or ct.kind != "f":
    return False
  # Specialized online_lse AD and monoid tiling assume unseeded or exact (-inf, 0.0) identity.
  if fold.init is not None:
    if not (
      isinstance(fold.init, ir.Const)
      and isinstance(fold.init.value, (int, float))
      and math.isinf(float(fold.init.value))
      and float(fold.init.value) < 0
    ):
      return False
  if c.init is not None:
    if not (isinstance(c.init, ir.Const) and isinstance(c.init.value, (int, float)) and float(c.init.value) == 0.0):
      return False

  from ..transforms.algebraic_properties import (
    _eval_ir_block_sym,
    _sym_equiv_all_worlds,
    _sym_var_for_type,
    _SymOverflow,
  )

  try:
    a0, a1 = _sym_var_for_type("lse_a0", t), _sym_var_for_type("lse_a1", ct)
    b0, b1 = _sym_var_for_type("lse_b0", t), _sym_var_for_type("lse_b1", ct)
    z_sym = _eval_ir_block_sym([], {}, [ir.Const(0.0, ct)])[0]
    ra0, rb0 = ir.Var("lse_ra0", t), ir.Var("lse_rb0", t)
    ra1, rb1 = ir.Var("lse_ra1", ct), ir.Var("lse_rb1", ct)
    rmn = ir.Var("lse_rmn", t)
    ref_comb: list[ir.Stmt] = [ir.Assign(rmn, _fop("max", t, ra0, rb0))]
    ref_l = _fop(
      "add",
      ct,
      _fop("mul", ct, ra1, _cast_scalar(_fop("exp", t, _fop("sub", t, ra0, rmn)), ct)),
      _fop("mul", ct, rb1, _cast_scalar(_fop("exp", t, _fop("sub", t, rb0, rmn)), ct)),
    )

    # World 1: both ma and mb finite -> exact standard online_lse formula
    w1_comb, w1_p, w1_c = _specialize_lse_world(
      fold.combine, fold.combined, c.combined, fold.a, fold.b, c.a, c.b, ma_neginf=False, mb_neginf=False
    )
    out = _eval_ir_block_sym(w1_comb, {fold.a.uid: a0, fold.b.uid: b0, c.a.uid: a1, c.b.uid: b1}, [w1_p, w1_c])
    ref_out = _eval_ir_block_sym(ref_comb, {ra0.uid: a0, rb0.uid: b0, ra1.uid: a1, rb1.uid: b1}, [rmn, ref_l])
    eq, used_nz = _sym_equiv_all_worlds(out, ref_out, positive_vars=frozenset({"lse_a1", "lse_b1"}))
    if not eq:
      return False
    # If equivalence relied on nonzero guards (e.g. `select(la == 0.0, 0.0, la * exp(...))`),
    # also prove exact symbolic equivalence on every boundary case (0, b1), (a1, 0), and (0, 0).
    if used_nz:
      for la_v, lb_v, pv in (
        (z_sym, b1, frozenset({"lse_b1"})),
        (a1, z_sym, frozenset({"lse_a1"})),
        (z_sym, z_sym, frozenset()),
      ):
        out_z = _eval_ir_block_sym(
          w1_comb, {fold.a.uid: a0, fold.b.uid: b0, c.a.uid: la_v, c.b.uid: lb_v}, [w1_p, w1_c]
        )
        ref_z = _eval_ir_block_sym(ref_comb, {ra0.uid: a0, rb0.uid: b0, ra1.uid: la_v, rb1.uid: lb_v}, [rmn, ref_l])
        eq_z, _ = _sym_equiv_all_worlds(out_z, ref_z, positive_vars=pv)
        if not eq_z:
          return False

    # World 2: ma == -inf, mb finite -> MUST equal (mb, lb) for all (la, mb, lb)
    w2_comb, w2_p, w2_c = _specialize_lse_world(
      fold.combine, fold.combined, c.combined, fold.a, fold.b, c.a, c.b, ma_neginf=True, mb_neginf=False
    )
    out_w2 = _eval_ir_block_sym(w2_comb, {fold.b.uid: b0, c.a.uid: a1, c.b.uid: b1}, [w2_p, w2_c])
    eq_w2, nz_w2 = _sym_equiv_all_worlds(out_w2, [b0, b1])
    if not eq_w2:
      return False
    if nz_w2:
      for la_v, lb_v in ((z_sym, b1), (a1, z_sym), (z_sym, z_sym)):
        out_w2z = _eval_ir_block_sym(w2_comb, {fold.b.uid: b0, c.a.uid: la_v, c.b.uid: lb_v}, [w2_p, w2_c])
        if not _sym_equiv_all_worlds(out_w2z, [b0, lb_v])[0]:
          return False

    # World 3: ma finite, mb == -inf -> MUST equal (ma, la) for all (ma, la, lb)
    w3_comb, w3_p, w3_c = _specialize_lse_world(
      fold.combine, fold.combined, c.combined, fold.a, fold.b, c.a, c.b, ma_neginf=False, mb_neginf=True
    )
    out_w3 = _eval_ir_block_sym(w3_comb, {fold.a.uid: a0, c.a.uid: a1, c.b.uid: b1}, [w3_p, w3_c])
    eq_w3, nz_w3 = _sym_equiv_all_worlds(out_w3, [a0, a1])
    if not eq_w3:
      return False
    if nz_w3:
      for la_v, lb_v in ((z_sym, b1), (a1, z_sym), (z_sym, z_sym)):
        out_w3z = _eval_ir_block_sym(w3_comb, {fold.a.uid: a0, c.a.uid: la_v, c.b.uid: lb_v}, [w3_p, w3_c])
        if not _sym_equiv_all_worlds(out_w3z, [a0, la_v])[0]:
          return False

    # World 4: when the combiner explicitly branches on -inf / isinf, also verify both == -inf -> (-inf, 0.0)
    if _fold_mentions_inf(fold, c):
      w4_comb, w4_p, w4_c = _specialize_lse_world(
        fold.combine, fold.combined, c.combined, fold.a, fold.b, c.a, c.b, ma_neginf=True, mb_neginf=True
      )
      if not _is_neginf_const(w4_p):
        return False
      out_w4 = _eval_ir_block_sym(w4_comb, {c.a.uid: a1, c.b.uid: b1}, [w4_c])
      eq_w4, nz_w4 = _sym_equiv_all_worlds(out_w4, [z_sym])
      if not eq_w4:
        return False
      if nz_w4:
        for la_v, lb_v in ((z_sym, b1), (a1, z_sym), (z_sym, z_sym)):
          out_w4z = _eval_ir_block_sym(w4_comb, {c.a.uid: la_v, c.b.uid: lb_v}, [w4_c])
          if not _sym_equiv_all_worlds(out_w4z, [z_sym])[0]:
            return False

    return True
  except _SymOverflow:
    return False


def _slice_len(start: ir.Expr, stop: ir.Expr, step: ir.Expr) -> ir.Expr:
  diff = ops.isub(stop, start)
  if _is_const_val(step, 1):
    return ops.imax(ops.ZERO, diff)
  return ops.imax(ops.ZERO, ops.idiv(ops.iadd(diff, ops.isub(step, ops.ONE)), step))


def _flat_index_expr(coords: tuple[ir.Expr, ...], shape: tuple[ir.Expr, ...]) -> ir.Expr:
  if not coords:
    return ops.ZERO
  acc: ir.Expr = coords[0]
  for c, d in zip(coords[1:], shape[1:]):
    acc = ops.iadd(ops.imul(acc, d), c)
  return acc


def _flat_total_expr(shape: tuple[ir.Expr, ...]) -> ir.Expr:
  if not shape:
    return ops.ONE
  acc: ir.Expr = shape[0]
  for d in shape[1:]:
    acc = ops.imul(acc, d)
  return acc


def _unravel_flat_index(
  flat_t: ir.Expr, shape: tuple[ir.Expr, ...], block: list[ssa.Stmt], prefix: str = "unr"
) -> tuple[ir.Expr, ...]:
  if len(shape) == 0:
    return ()
  if len(shape) == 1:
    return (flat_t,)
  coords: list[ir.Expr] = [ops.ZERO] * len(shape)
  rem: ir.Expr = flat_t
  for k in range(len(shape) - 1, 0, -1):
    dk = shape[k]
    ck = _emit_const(block, ops.imod(rem, dk), f"{prefix}_c{k}")
    coords[k] = ck
    rem = _emit_const(block, ops.idiv(rem, dk), f"{prefix}_r{k}")
  coords[0] = rem
  return tuple(coords)


def _group_scatter_updates(
  s: ssa.Scatter,
) -> list[tuple[str, list[tuple[int, ssa.Val, ssa.ScatterUpdate, ssa.Val]]]]:
  """Group ``ssa.Scatter`` channels into primitive scalar updates and coupled ``fold`` groups."""
  groups: list[tuple[str, list[tuple[int, ssa.Val, ssa.ScatterUpdate, ssa.Val]]]] = []
  inits = s.init_tensors
  results = s.result_tensors
  idx = 0
  while idx < len(s.updates):
    u = s.updates[idx]
    if u.op == "fold" and u.fold is not None:
      n_carries = len(u.fold.carries)
      if u.fold.op in ("add", "assign", "min", "max", "mul") and not u.fold.combine and n_carries == 0:
        groups.append((u.fold.op, [(idx, inits[idx], u, results[idx])]))
        idx += 1
      else:
        grp = [(k, inits[k], s.updates[k], results[k]) for k in range(idx, idx + 1 + n_carries)]
        groups.append(("fold", grp))
        idx += 1 + n_carries
    else:
      groups.append((u.op, [(idx, inits[idx], u, results[idx])]))
      idx += 1
  return groups


def _lower_combine_to_ssa(
  combine: list[ir.Stmt],
  vm: dict[int, ir.Expr],
  sm: dict[int, ir.Expr],
  out: list[ssa.Stmt],
  var_meta: dict[int, ir.Var] | None = None,
) -> None:
  """Lower a pure scalar ``ir.Fold.combine`` block (``Assign`` / ``If``) to pure SSA statements."""
  if var_meta is None:
    var_meta = {}
  for st in combine:
    if isinstance(st, ir.Comment):
      continue
    if isinstance(st, ir.Check):
      out.append(ssa.Check(subst_ssa_expr(st.cond, vm, sm), st.err, tuple(subst_ssa_expr(a, vm, sm) for a in st.args)))
      continue
    if isinstance(st, ir.Assign):
      var_meta[st.var.uid] = st.var
      rhs = subst_ssa_expr(st.value, vm, sm)
      ty = st.var.type.strong
      nv = ssa.Val(st.var.name, ty)
      out.append(ssa.Const(nv, _cast_scalar(rhs, ty)))
      vm[st.var.uid] = nv
    elif isinstance(st, ir.If):
      cond = subst_ssa_expr(st.cond, vm, sm)
      t_vm, t_sm = dict(vm), dict(sm)
      e_vm, e_sm = dict(vm), dict(sm)
      t_out: list[ssa.Stmt] = []
      e_out: list[ssa.Stmt] = []
      _lower_combine_to_ssa(st.then, t_vm, t_sm, t_out, var_meta)
      _lower_combine_to_ssa(st.orelse, e_vm, e_sm, e_out, var_meta)
      changed_uids: list[int] = []
      seen_u: set[int] = set()
      for uid in (*t_vm.keys(), *e_vm.keys()):
        if uid in seen_u:
          continue
        seen_u.add(uid)
        if uid in t_vm and uid in e_vm and (t_vm[uid] is not vm.get(uid) or e_vm[uid] is not vm.get(uid)):
          changed_uids.append(uid)
      phis: list[ssa.Phi] = []
      for uid in changed_uids:
        meta_v = var_meta.get(uid)
        tv = t_vm[uid]
        ev = e_vm[uid]
        ty = meta_v.type.strong if meta_v is not None else tv.type.strong
        name = meta_v.name if meta_v is not None else "cmb_phi"
        pv = ssa.Val(name, ty)
        phis.append(ssa.Phi(pv, _cast_scalar(tv, ty), _cast_scalar(ev, ty)))
        vm[uid] = pv
      out.append(ssa.If(cond, t_out, e_out, tuple(phis)))
    else:
      raise UnsupportedError(f"unsupported statement in scatter Fold combiner AD: {type(st).__name__}")


def _same_dim(a: ir.Expr, b: ir.Expr) -> bool:
  if a is b:
    return True
  if isinstance(a, ssa.Val) and isinstance(b, ssa.Val):
    return a.uid == b.uid
  if isinstance(a, ir.Var) and isinstance(b, ir.Var):
    return a.uid == b.uid
  return ir.same(a, b)


# ---------------------------------------------------------------------------
# Strict SSA Cloning (fresh ssa.Val + ir.Var renaming)
# ---------------------------------------------------------------------------


def _clone_legacy_stmt(
  s: ir.Stmt, vm: dict[int, ir.Expr], sm: dict[int, ir.Expr], *, shared: set[int] | None = None
) -> ir.Stmt:
  if isinstance(s, ir.Assign):
    rhs = subst_ssa_expr(s.value, vm, sm)
    if shared is not None and s.var.uid in shared and isinstance(vm.get(s.var.uid), ir.Var):
      nv = vm[s.var.uid]
      assert isinstance(nv, ir.Var)
    else:
      nv = ir.Var(s.var.name, s.var.type)
      vm[s.var.uid] = nv
    return ir.Assign(nv, rhs)
  if isinstance(s, ir.If):
    cond = subst_ssa_expr(s.cond, vm, sm)
    branch_written: dict[int, ir.Var] = {}
    for sub in ir.walk_stmts([*s.then, *s.orelse]):
      if isinstance(sub, ir.Assign) and sub.var.uid not in branch_written:
        branch_written[sub.var.uid] = sub.var
    sub_shared = set(shared) if shared is not None else set()
    for uid, v in branch_written.items():
      if uid not in vm or not isinstance(vm[uid], ir.Var):
        vm[uid] = ir.Var(v.name, v.type)
      sub_shared.add(uid)
    t_vm, e_vm = dict(vm), dict(vm)
    tb = [_clone_legacy_stmt(st, t_vm, sm, shared=sub_shared) for st in s.then]
    eb = [_clone_legacy_stmt(st, e_vm, sm, shared=sub_shared) for st in s.orelse]
    return ir.If(cond, tb, eb)
  if isinstance(s, ir.Check):
    return ir.Check(subst_ssa_expr(s.cond, vm, sm), s.err, tuple(subst_ssa_expr(a, vm, sm) for a in s.args))
  return s


def _clone_fold(f: ir.Fold, vm: dict[int, ir.Expr], sm: dict[int, ir.Expr]) -> ir.Fold:
  na = ir.Var(f.a.name, f.a.type)
  nb = ir.Var(f.b.name, f.b.type)
  nr = ir.Var(f.result.name, f.result.type)
  cvm = dict(vm)
  cvm[f.a.uid] = na
  cvm[f.b.uid] = nb
  new_carries: list[ir.Carry] = []
  carry_meta: list[tuple[ir.Carry, ir.Var, ir.Var, ir.Var]] = []
  for c in f.carries:
    ca = ir.Var(c.a.name, c.a.type)
    cb = ir.Var(c.b.name, c.b.type)
    cr = ir.Var(c.result.name, c.result.type)
    cvm[c.a.uid] = ca
    cvm[c.b.uid] = cb
    carry_meta.append((c, ca, cb, cr))
  new_combine = [_clone_legacy_stmt(st, cvm, sm) for st in f.combine]
  new_combined = subst_ssa_expr(f.combined, cvm, sm)
  for c, ca, cb, cr in carry_meta:
    new_carries.append(
      ir.Carry(
        result=cr,
        value=subst_ssa_expr(c.value, vm, sm),
        a=ca,
        b=cb,
        combined=subst_ssa_expr(c.combined, cvm, sm),
        init=None if c.init is None else subst_ssa_expr(c.init, vm, sm),
      )
    )
  return ir.Fold(
    result=nr,
    value=subst_ssa_expr(f.value, vm, sm),
    a=na,
    b=nb,
    combine=new_combine,
    combined=new_combined,
    init=None if f.init is None else subst_ssa_expr(f.init, vm, sm),
    op=f.op,
    empty=f.empty,
    carries=new_carries,
  )


def _clone_ssa_ty(ty, vm: dict[int, ir.Expr], sm: dict[int, ir.Expr]):
  if isinstance(ty, TensorType):
    return TensorType(ty.dtype, tuple(subst_ssa_expr(d, vm, sm) for d in ty.shape))
  return ty


def _clone_ssa_stmt(
  s: ssa.Stmt,
  vm: dict[int, ir.Expr],
  sm: dict[int, ir.Expr],
  suffix: str = "",
) -> ssa.Stmt:
  """Clone ``s`` with fresh ``ssa.Val`` definitions and fresh bound ``ir.Var``s, updating ``sm``."""

  def _fresh_val(v: ssa.Val) -> ssa.Val:
    nv = ssa.Val(f"{v.name}{suffix}", _clone_ssa_ty(v.ty, vm, sm))
    sm[v.uid] = nv
    return nv

  if isinstance(s, ssa.Const):
    val = subst_ssa_expr(s.value, vm, sm)
    new_ir_var = None
    if s.ir_var is not None:
      new_ir_var = ir.Var(f"{s.ir_var.name}{suffix}", s.ir_var.type)
      vm[s.ir_var.uid] = new_ir_var
    return ssa.Const(_fresh_val(s.result), val, ir_var=new_ir_var)

  if isinstance(s, ssa.LiteralTensor):
    fv = None if s.fill_value is None else subst_ssa_expr(s.fill_value, vm, sm)
    return ssa.LiteralTensor(_fresh_val(s.result), fill_value=fv, zero=s.zero, stack=s.stack, backing_buf=s.backing_buf)

  if isinstance(s, ssa.Check):
    return ssa.Check(
      subst_ssa_expr(s.cond, vm, sm),
      s.err,
      tuple(subst_ssa_expr(a, vm, sm) for a in s.args),
    )

  if isinstance(s, SliceView):
    base = subst_ssa_expr(s.base, vm, sm)
    assert isinstance(base, ssa.Val)
    vof = subst_ssa_expr(s.view_of, vm, sm) if s.view_of is not None else base
    assert isinstance(vof, ssa.Val)
    return SliceView(
      _fresh_val(s.result),
      base,
      tuple(subst_ssa_expr(e, vm, sm) for e in s.starts),
      tuple(subst_ssa_expr(e, vm, sm) for e in s.stops),
      tuple(subst_ssa_expr(e, vm, sm) for e in s.steps),
      view_of=vof,
    )

  if isinstance(s, SetItem):
    base = subst_ssa_expr(s.base, vm, sm)
    assert isinstance(base, ssa.Val)
    return SetItem(
      _fresh_val(s.result),
      base,
      tuple(subst_ssa_expr(c, vm, sm) for c in s.coords),
      subst_ssa_expr(s.value, vm, sm),
    )

  if isinstance(s, SetSlice):
    base = subst_ssa_expr(s.base, vm, sm)
    assert isinstance(base, ssa.Val)
    return SetSlice(
      _fresh_val(s.result),
      base,
      tuple(subst_ssa_expr(e, vm, sm) for e in s.starts),
      tuple(subst_ssa_expr(e, vm, sm) for e in s.stops),
      tuple(subst_ssa_expr(e, vm, sm) for e in s.steps),
      subst_ssa_expr(s.value, vm, sm),
    )

  if isinstance(s, ssa.Map):
    shape = tuple(subst_ssa_expr(d, vm, sm) for d in s.shape)
    bvm = dict(vm)
    bsm = dict(sm)
    new_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    for old_v, new_v in zip(s.indices, new_idx):
      bvm[old_v.uid] = new_v
    body = [_clone_ssa_stmt(st, bvm, bsm, suffix=suffix) for st in s.body]
    yields = tuple(subst_ssa_expr(y, bvm, bsm) for y in s.yields)
    results = tuple(_fresh_val(r) for r in s.results)
    return ssa.Map(
      shape=shape,
      indices=new_idx,
      body=body,
      results=results,
      yields=yields,
      ordered=s.ordered,
      parallel=s.parallel,
      schedule_hint=s.schedule_hint,
      loc=s.loc,
    )

  if isinstance(s, ssa.Reduce):
    shape = tuple(subst_ssa_expr(d, vm, sm) for d in s.shape)
    bvm = dict(vm)
    bsm = dict(sm)
    new_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    for old_v, new_v in zip(s.indices, new_idx):
      bvm[old_v.uid] = new_v
    pre = [_clone_ssa_stmt(st, bvm, bsm, suffix=suffix) for st in s.pre]
    where = None if s.where is None else subst_ssa_expr(s.where, bvm, bsm)
    body = [_clone_ssa_stmt(st, bvm, bsm, suffix=suffix) for st in s.body]
    folds = tuple(_clone_fold(f, bvm, bsm) for f in s.folds)
    results = tuple(_fresh_val(r) for r in s.results)
    return ssa.Reduce(
      shape=shape,
      indices=new_idx,
      folds=folds,
      body=body,
      results=results,
      where=where,
      pre=pre,
      parallel=s.parallel,
      schedule_hint=s.schedule_hint,
      loc=s.loc,
    )

  if isinstance(s, ssa.Recur):
    shape = tuple(subst_ssa_expr(d, vm, sm) for d in s.shape)
    band = None if s.band is None else subst_ssa_expr(s.band, vm, sm)
    init_regs: list[RecurInitRegion] = []
    for reg in s.init_regions:
      rvm, rsm = dict(vm), dict(sm)
      rbody = [_clone_ssa_stmt(st, rvm, rsm, suffix=suffix) for st in reg.body]
      rvals = tuple(subst_ssa_expr(e, rvm, rsm) for e in reg.values)
      init_regs.append(RecurInitRegion(rvals, rbody))
    initial = tuple(subst_ssa_expr(e, vm, sm) for e in s.initial)
    bvm = dict(vm)
    bsm = dict(sm)
    new_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    for old_v, new_v in zip(s.indices, new_idx):
      bvm[old_v.uid] = new_v
    new_preds: list[tuple[ir.Var, ...]] = []
    for pg in s.predecessors:
      npg = tuple(ir.Var(v.name, v.type) for v in pg)
      for ov, nv in zip(pg, npg):
        bvm[ov.uid] = nv
      new_preds.append(npg)
    step_body = [_clone_ssa_stmt(st, bvm, bsm, suffix=suffix) for st in s.step_body]
    next_vals = tuple(subst_ssa_expr(e, bvm, bsm) for e in s.next_vals)
    scan_fold = None if s.scan_fold is None else _clone_fold(s.scan_fold, bvm, bsm)
    scan_emit = [_clone_ssa_stmt(st, bvm, bsm, suffix=suffix) for st in s.scan_emit]
    results = tuple(_fresh_val(r) for r in s.results)
    max_res = None if s.max_results is None else tuple(_fresh_val(mr) for mr in s.max_results)
    return ssa.Recur(
      shape=shape,
      indices=new_idx,
      offsets=s.offsets,
      fields=s.fields,
      init_regions=tuple(init_regs),
      step_body=step_body,
      results=results,
      band=band,
      predecessors=tuple(new_preds),
      next_vals=next_vals,
      initial=initial,
      normal=s.normal,
      scan_fold=scan_fold,
      scan_emit=scan_emit,
      legacy_edges=s.legacy_edges,
      track_max=s.track_max,
      max_results=max_res,  # type: ignore[arg-type]
      parallel=s.parallel,
      schedule_hint=s.schedule_hint,
      loc=s.loc,
    )

  if isinstance(s, ssa.Expand):
    shape = tuple(subst_ssa_expr(d, vm, sm) for d in s.shape)
    cvm, csm = dict(vm), dict(sm)
    new_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    for ov, nv in zip(s.indices, new_idx):
      cvm[ov.uid] = nv
    c_body = [_clone_ssa_stmt(st, cvm, csm, suffix=suffix) for st in s.count_body]
    count_expr = None if s.count_expr is None else subst_ssa_expr(s.count_expr, cvm, csm)
    keep_expr = None if s.keep_expr is None else subst_ssa_expr(s.keep_expr, cvm, csm)
    evm, esm = dict(vm), dict(sm)
    for ov, nv in zip(s.indices, new_idx):
      evm[ov.uid] = nv
    new_emit_idx = None if s.emit_index is None else ir.Var(s.emit_index.name, s.emit_index.type)
    if s.emit_index is not None and new_emit_idx is not None:
      evm[s.emit_index.uid] = new_emit_idx
    e_body = [_clone_ssa_stmt(st, evm, esm, suffix=suffix) for st in s.emit_body]
    emit_exprs = tuple(subst_ssa_expr(e, evm, esm) for e in s.emit_exprs)
    new_total = _fresh_val(s.total_result)
    new_off = None if s.offsets_result is None else _fresh_val(s.offsets_result)
    new_flats = tuple(_fresh_val(fr) for fr in s.flat_results)
    flat_res: ssa.Val | tuple[ssa.Val, ...] = new_flats[0] if isinstance(s.flat_result, ssa.Val) else new_flats
    return ssa.Expand(
      shape=shape,
      indices=new_idx,
      count_body=c_body,
      emit_body=e_body,
      flat_result=flat_res,
      offsets_result=new_off,
      total_result=new_total,
      count_expr=count_expr,
      emit_index=new_emit_idx,
      emit_exprs=emit_exprs,
      is_filter=s.is_filter,
      keep_expr=keep_expr,
      parallel=s.parallel,
      schedule_hint=s.schedule_hint,
      loc=s.loc,
    )

  if isinstance(s, ssa.Scatter):
    shape = tuple(subst_ssa_expr(d, vm, sm) for d in s.shape)
    bvm, bsm = dict(vm), dict(sm)
    new_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    for ov, nv in zip(s.indices, new_idx):
      bvm[ov.uid] = nv
    body = [_clone_ssa_stmt(st, bvm, bsm, suffix=suffix) for st in s.body]
    dests = tuple(subst_ssa_expr(d, bvm, bsm) for d in s.dests)
    where = None if s.where is None else subst_ssa_expr(s.where, bvm, bsm)
    dest_size = None if s.dest_size is None else subst_ssa_expr(s.dest_size, vm, sm)
    new_inits = tuple(subst_ssa_expr(it, vm, sm) for it in s.init_tensors)
    assert all(isinstance(it, ssa.Val) for it in new_inits)
    new_updates = tuple(
      ssa.ScatterUpdate(
        subst_ssa_expr(u.value, bvm, bsm),
        u.op,
        None if u.fold is None else _clone_fold(u.fold, bvm, bsm),
        u.associative,
        u.commutative,
      )
      for u in s.updates
    )
    new_results = tuple(_fresh_val(rt) for rt in s.result_tensors)
    init_arg: ssa.Val | tuple[ssa.Val, ...] = new_inits[0] if isinstance(s.init_tensor, ssa.Val) else new_inits  # type: ignore[assignment]
    res_arg: ssa.Val | tuple[ssa.Val, ...] = new_results[0] if isinstance(s.result, ssa.Val) else new_results
    return ssa.Scatter(
      shape=shape,
      indices=new_idx,
      updates=new_updates,
      dests=dests,
      init_tensor=init_arg,
      result=res_arg,
      where=where,
      ordered=s.ordered,
      body=body,
      dest_size=dest_size,
      parallel=s.parallel,
      injective=s.injective,
      schedule_hint=s.schedule_hint,
      loc=s.loc,
    )

  if isinstance(s, ssa.If):
    cond = subst_ssa_expr(s.cond, vm, sm)
    tvm, tsm = dict(vm), dict(sm)
    evm, esm = dict(vm), dict(sm)
    then_b = [_clone_ssa_stmt(st, tvm, tsm, suffix=suffix) for st in s.then]
    else_b = [_clone_ssa_stmt(st, evm, esm, suffix=suffix) for st in s.orelse]
    phis = tuple(
      ssa.Phi(
        _fresh_val(p.result),
        subst_ssa_expr(p.then_val, tvm, tsm),
        subst_ssa_expr(p.else_val, evm, esm),
      )
      for p in s.phis
    )
    return ssa.If(cond, then_b, else_b, phis)

  if isinstance(s, ssa.StopGrad):
    val = subst_ssa_expr(s.value, vm, sm)
    return ssa.StopGrad(_fresh_val(s.result), val)

  if isinstance(s, ssa.Checkpoint):
    bvm, bsm = dict(vm), dict(sm)
    body = [_clone_ssa_stmt(st, bvm, bsm, suffix=suffix) for st in s.body]
    yields = tuple(subst_ssa_expr(y, bvm, bsm) for y in s.yields)
    results = tuple(_fresh_val(r) for r in s.results)
    return ssa.Checkpoint(body=body, results=results, yields=yields)

  if isinstance(s, ssa.CustomAD):
    inps = tuple(subst_ssa_expr(a, vm, sm) for a in s.inputs)
    bvm, bsm = dict(vm), dict(sm)
    pbody = [_clone_ssa_stmt(st, bvm, bsm, suffix=suffix) for st in s.primal_body]
    pyields = tuple(subst_ssa_expr(y, bvm, bsm) for y in s.primal_yields)
    ryields = tuple(subst_ssa_expr(y, bvm, bsm) for y in s.residual_yields)
    # Clone scalar residuals first so tensor outputs/residuals whose shapes reference exported dim residuals
    # receive the cloned ssa.Val dims!
    resids_list: list[ssa.Val | None] = [None] * len(s.residuals)
    for k, r in enumerate(s.residuals):
      if r.is_scalar:
        resids_list[k] = _fresh_val(r)
    outs = tuple(_fresh_val(o) for o in s.outputs)
    for k, r in enumerate(s.residuals):
      if resids_list[k] is None:
        resids_list[k] = _fresh_val(r)
    resids = tuple(resids_list)  # type: ignore[arg-type]
    return ssa.CustomAD(
      name=s.name,
      inputs=inps,
      outputs=outs,
      primal_body=pbody,
      primal_yields=pyields,
      residuals=resids,
      residual_yields=ryields,
      vjp_rule=s.vjp_rule,
      jvp_rule=s.jvp_rule,
    )

  if isinstance(s, ssa.ForRange):
    start = subst_ssa_expr(s.start, vm, sm)
    stop = subst_ssa_expr(s.stop, vm, sm)
    step = subst_ssa_expr(s.step, vm, sm)
    nv = ir.Var(s.var.name, s.var.type)
    bvm, bsm = dict(vm), dict(sm)
    bvm[s.var.uid] = nv
    carry_inits: list[ir.Expr] = []
    carry_iters: list[ssa.Val] = []
    for c in s.carries:
      carry_inits.append(subst_ssa_expr(c.init, vm, sm))
      ni = ssa.Val(f"{c.iter_arg.name}{suffix}", _clone_ssa_ty(c.iter_arg.ty, vm, sm))
      bsm[c.iter_arg.uid] = ni
      carry_iters.append(ni)
    body = [_clone_ssa_stmt(st, bvm, bsm, suffix=suffix) for st in s.body]
    new_carries: list[ssa.LoopCarry] = []
    for c, ci, it in zip(s.carries, carry_inits, carry_iters):
      nx = subst_ssa_expr(c.next_val, bvm, bsm)
      nr = _fresh_val(c.result)
      new_carries.append(ssa.LoopCarry(ci, it, nx, nr))
    return ssa.ForRange(nv, start, stop, step, body, s.simd, s.reduction, None, tuple(new_carries))

  if isinstance(s, ssa.While):
    bvm, bsm = dict(vm), dict(sm)
    carry_inits_w: list[ir.Expr] = []
    carry_iters_w: list[ssa.Val] = []
    for c in s.carries:
      carry_inits_w.append(subst_ssa_expr(c.init, vm, sm))
      ni = ssa.Val(f"{c.iter_arg.name}{suffix}", _clone_ssa_ty(c.iter_arg.ty, vm, sm))
      bsm[c.iter_arg.uid] = ni
      carry_iters_w.append(ni)
    cbody = [_clone_ssa_stmt(st, bvm, bsm, suffix=suffix) for st in s.cond_body]
    cond = None if s.cond is None else subst_ssa_expr(s.cond, bvm, bsm)
    body = [_clone_ssa_stmt(st, bvm, bsm, suffix=suffix) for st in s.body]
    new_carries_w: list[ssa.LoopCarry] = []
    for c, ci, it in zip(s.carries, carry_inits_w, carry_iters_w):
      nx = subst_ssa_expr(c.next_val, bvm, bsm)
      nr = _fresh_val(c.result)
      new_carries_w.append(ssa.LoopCarry(ci, it, nx, nr))
    return ssa.While(body, None, cond, cbody, tuple(new_carries_w))

  if isinstance(s, ssa.BridgeFromBuf):
    buf_e = subst_ssa_expr(s.buf, vm, sm)
    assert isinstance(buf_e, ir.Var)
    off_e = subst_ssa_expr(s.offset, vm, sm)
    str_es = None if s.strides is None else tuple(subst_ssa_expr(se, vm, sm) for se in s.strides)
    nr = _fresh_val(s.result)
    return ssa.BridgeFromBuf(nr, buf_e, offset=off_e, strides=str_es, writable=s.writable)

  if isinstance(s, ssa.BridgeToBuf):
    t_e = subst_ssa_expr(s.tensor, vm, sm)
    assert isinstance(t_e, ssa.Val)
    buf_e = subst_ssa_expr(s.buf, vm, sm)
    if not isinstance(buf_e, ir.Var):
      buf_e = s.buf
    off_e = None if s.offset is None else subst_ssa_expr(s.offset, vm, sm)
    str_es = None if s.strides is None else tuple(subst_ssa_expr(se, vm, sm) for se in s.strides)
    return ssa.BridgeToBuf(t_e, buf_e, offset=off_e, strides=str_es, define_buf=s.define_buf)

  if isinstance(s, ssa.CallSub):
    new_args = tuple(subst_ssa_expr(a, vm, sm) for a in s.args)
    new_outs_list: list[ssa.Val | None] = [None] * len(s.outs)
    for k, o in enumerate(s.outs):
      if o.is_scalar:
        new_outs_list[k] = _fresh_val(o)
    for k, o in enumerate(s.outs):
      if new_outs_list[k] is None:
        new_outs_list[k] = _fresh_val(o)
    return ssa.CallSub(sub_idx=s.sub_idx, args=new_args, outs=tuple(new_outs_list), slot_base=s.slot_base, ir_outs=())  # type: ignore[arg-type]

  if isinstance(s, ssa.LegacyStmt):
    return ssa.LegacyStmt(_subst_legacy_ir_stmt(s.stmt, vm, sm))

  raise UnsupportedError(f"SSA autodiff does not support cloning {type(s).__name__}")


def _subst_legacy_ir_stmt(s: ir.Stmt, vm: dict[int, ir.Expr], sm: dict[int, ir.Expr]) -> ir.Stmt:
  """Substitute outer ``vm``/``sm`` into an opaque ``ssa.LegacyStmt`` (inside ``CustomAD.primal_body``)."""

  def se(e: ir.Expr) -> ir.Expr:
    return subst_ssa_expr(e, vm, sm)

  if isinstance(s, ir.Assign):
    return ir.Assign(s.var, se(s.value))
  if isinstance(s, ir.Alloc):
    return ir.Alloc(s.var, se(s.count), s.zero, s.stack)
  if isinstance(s, ir.Store):
    buf_e = se(s.buf)
    return ir.Store(buf_e if isinstance(buf_e, ir.Var) else s.buf, se(s.index), se(s.value), s.atomic)
  if isinstance(s, ir.Check):
    return ir.Check(se(s.cond), s.err, tuple(se(a) for a in s.args))
  if isinstance(s, ir.If):
    return ir.If(
      se(s.cond),
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.then],
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.orelse],
    )
  if isinstance(s, ir.ForRange):
    return ir.ForRange(
      s.var,
      se(s.start),
      se(s.stop),
      se(s.step),
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.body],
      s.scope,
      s.simd,
      s.reduction,
    )
  if isinstance(s, ir.While):
    return ir.While([_subst_legacy_ir_stmt(st, vm, sm) for st in s.body], s.scope)
  if isinstance(s, ir.IndexMap):
    return ir.IndexMap(
      tuple(se(d) for d in s.shape),
      s.index,
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.body],
      s.scope,
      s.ordered,
      s.parallel,
      s.loc,
      s.warp_reduce,
      s.schedule,
      s.column_reduce,
    )
  if isinstance(s, ir.IndexReduce):
    return ir.IndexReduce(
      tuple(se(d) for d in s.shape),
      s.index,
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.body],
      [
        ir.Fold(
          f.result,
          se(f.value),
          f.a,
          f.b,
          [_subst_legacy_ir_stmt(cs, vm, sm) for cs in f.combine],
          se(f.combined),
          None if f.init is None else se(f.init),
          f.op,
          f.empty,
          [
            ir.Carry(
              c.result,
              se(c.value),
              c.a,
              c.b,
              se(c.combined),
              None if c.init is None else se(c.init),
            )
            for c in f.carries
          ],
        )
        for f in s.folds
      ],
      s.scope,
      s.home,
      s.parallel,
      s.loc,
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.pre],
      None if s.where is None else se(s.where),
      s.schedule,
    )
  if isinstance(s, ir.IndexScan):
    f = s.fold
    nf = ir.Fold(
      f.result,
      se(f.value),
      f.a,
      f.b,
      [_subst_legacy_ir_stmt(cs, vm, sm) for cs in f.combine],
      se(f.combined),
      None if f.init is None else se(f.init),
      f.op,
      f.empty,
      [
        ir.Carry(c.result, se(c.value), c.a, c.b, se(c.combined), None if c.init is None else se(c.init))
        for c in f.carries
      ],
    )
    return ir.IndexScan(
      se(s.n),
      s.index,
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.body],
      nf,
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.emit],
      s.scope,
      s.parallel,
      s.loc,
    )
  if isinstance(s, ir.IndexTile):

    def _subst_stage(st: ir.TileStage) -> ir.TileStage:
      return ir.TileStage(
        st.buf,
        tuple(se(d) for d in st.shape),
        st.index,
        [_subst_legacy_ir_stmt(sub, vm, sm) for sub in st.body],
        se(st.value),
        st.scope,
      )

    new_stages = [_subst_stage(st) for st in s.stages]
    mt = s.monoidal_tile
    if mt is not None:
      mt = ir.MonoidalTilePlan(
        kind=mt.kind,
        elt=mt.elt,
        batch_shape=tuple(se(d) for d in mt.batch_shape),
        batch_index=mt.batch_index,
        m_dim=se(mt.m_dim),
        n_dim=se(mt.n_dim),
        k_dim=se(mt.k_dim),
        d_dim=None if mt.d_dim is None else se(mt.d_dim),
        stages={k: _subst_stage(st) for k, st in mt.stages.items()},
        score_op=mt.score_op,
        score_scale=None if mt.score_scale is None else se(mt.score_scale),
        mask_cond=None if mt.mask_cond is None else se(mt.mask_cond),
        mask_index_vars=mt.mask_index_vars,
        mask_buf=mt.mask_buf if mt.mask_buf is None or not isinstance(se(mt.mask_buf), ir.Var) else se(mt.mask_buf),  # type: ignore[arg-type]
        mask_index=None if mt.mask_index is None else se(mt.mask_index),
        mask_fill=None if mt.mask_fill is None else se(mt.mask_fill),
        tile_false_guard=None if mt.tile_false_guard is None else se(mt.tile_false_guard),
        tile_true_guard=None if mt.tile_true_guard is None else se(mt.tile_true_guard),
        tile_origin_vars=mt.tile_origin_vars,
        out_bufs={k: (se(v) if isinstance(se(v), ir.Var) else v) for k, v in mt.out_bufs.items()},  # type: ignore[misc]
        aux_exprs={k: se(v) for k, v in mt.aux_exprs.items()},
        split_k=mt.split_k,
      )
    return ir.IndexTile(
      tuple(se(d) for d in s.shape),
      tuple(se(d) for d in s.tile_shape),
      s.origin,
      s.extent,
      new_stages,
      [_subst_legacy_ir_stmt(sub, vm, sm) for sub in s.body],
      s.scope,
      s.level,
      s.parallel,
      s.loc,
      s.shared_tile,
      mt,
      s.schedule,
    )
  if isinstance(s, ir.IndexScatter):
    new_ups = []
    for u in s.updates:
      ub = se(u.buf)
      new_ups.append(
        ir.ScatterUpdate(
          ub if isinstance(ub, ir.Var) else u.buf,
          se(u.value),
          u.op,
          None if u.fold is None else _clone_fold(u.fold, vm, sm),
          u.associative,
          u.commutative,
        )
      )
    return ir.IndexScatter(
      tuple(se(d) for d in s.shape),
      s.index,
      [_subst_legacy_ir_stmt(sub, vm, sm) for sub in s.body],
      se(s.target),
      se(s.dest_size),
      new_ups,
      s.scope,
      None if s.where is None else se(s.where),
      s.parallel,
      s.loc,
      s.schedule,
    )
  if isinstance(s, ir.IndexFilter):
    return ir.IndexFilter(
      se(s.n),
      s.index,
      [_subst_legacy_ir_stmt(sub, vm, sm) for sub in s.body],
      se(s.keep),
      s.out,
      s.count,
      s.scope,
      s.parallel,
      s.loc,
    )
  if isinstance(s, ir.IndexExpand):
    return ir.IndexExpand(
      se(s.n),
      s.index,
      [_subst_legacy_ir_stmt(sub, vm, sm) for sub in s.count_body],
      se(s.count),
      s.emit_index,
      [_subst_legacy_ir_stmt(sub, vm, sm) for sub in s.emit_body],
      [(b, se(v)) for b, v in s.values],
      s.offsets,
      s.total,
      s.count_scope,
      s.emit_scope,
      s.parallel,
      s.loc,
    )
  return s


def _clone_ssa_block(
  block: list[ssa.Stmt],
  vm: dict[int, ir.Expr],
  sm: dict[int, ir.Expr],
  suffix: str = "",
) -> list[ssa.Stmt]:
  return [_clone_ssa_stmt(st, vm, sm, suffix=suffix) for st in block]


# ---------------------------------------------------------------------------
# Normalize bridged ssa.Function (from DirectSSAEmitter) into pure value-level SSA
# ---------------------------------------------------------------------------


def _normalize_ssa_for_ad(fn: ssa.Function) -> ssa.Function:
  """Convert a bridged ``ssa.Function`` (from ``DirectSSAEmitter``) into a pure
  value-level ``ssa.Function`` with ``ssa.Val`` tensor/scalar params and results.

  If ``fn`` is already pure value-level SSA, returns ``fn`` unchanged.
  """
  if not fn.ir_params and not any(isinstance(s, (ssa.BridgeFromBuf, ssa.BridgeToBuf)) for s in fn.body):
    return fn

  buf_to_ssa: dict[int, ssa.Val] = {}
  body: list[ssa.Stmt] = []
  for s in fn.body:
    if isinstance(s, ssa.BridgeFromBuf):
      buf_to_ssa[s.buf.uid] = s.result
    elif isinstance(s, ssa.BridgeToBuf):
      buf_to_ssa[s.buf.uid] = s.tensor
    else:
      body.append(s)

  new_params: list[ssa.Val | ir.Var | ir.ArrayParam] = []
  var_to_ssa: dict[int, ir.Expr] = {}
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      tv = buf_to_ssa.get(p.buf.uid) or fn.param_tensors.get(p.buf.uid)
      if tv is None:
        tv = ssa.Val(p.buf.name, TensorType(p.buf.type.elt, p.shape))
      new_params.append(tv)
    elif isinstance(p, ir.Var):
      if isinstance(p.type, ScalarType) and p.type.kind == "f":
        sv = ssa.Val(p.name, p.type.strong)
        var_to_ssa[p.uid] = sv
        new_params.append(sv)
      else:
        new_params.append(p)
    else:
      new_params.append(p)

  ssa_sm: dict[int, ir.Expr] = {}
  if var_to_ssa:
    body = _clone_ssa_block(body, var_to_ssa, ssa_sm)

  new_results: list[ssa.Val | ir.Expr | ir.ArrayResult] = []
  for r in fn.results:
    if isinstance(r, ir.ArrayResult):
      if isinstance(r.buf, ssa.Val):
        new_results.append(ssa_sm.get(r.buf.uid, r.buf))
      elif isinstance(r.buf, ir.Var) and r.buf.uid in buf_to_ssa:
        bval = buf_to_ssa[r.buf.uid]
        new_results.append(ssa_sm.get(bval.uid, bval))
      else:
        raise UnsupportedError(f"cannot normalize ArrayResult {r!r} for SSA autodiff")
    elif isinstance(r, ir.Expr):
      new_results.append(subst_ssa_expr(r, var_to_ssa, ssa_sm))
    else:
      new_results.append(r)

  new_layouts: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...]]] = {}
  for uid, (off_e, str_es) in fn.param_layouts.items():
    mapped = ssa_sm.get(uid)
    out_uid = mapped.uid if isinstance(mapped, ssa.Val) else uid
    new_layouts[out_uid] = (
      subst_ssa_expr(off_e, var_to_ssa, ssa_sm),
      tuple(subst_ssa_expr(se, var_to_ssa, ssa_sm) for se in str_es),
    )

  return ssa.Function(
    name=fn.name,
    params=new_params,
    body=body,
    results=new_results,
    loc=fn.loc,
    dim_facts=dict(fn.dim_facts),
    dim_samples=dict(fn.dim_samples),
    order_guards=list(fn.order_guards),
    dim_guards=set(fn.dim_guards),
    subfunctions=list(fn.subfunctions),
    param_layouts=new_layouts,
  )


def _inline_local_consts_to_expr(stmts: list[ssa.Stmt], expr: ir.Expr) -> ir.Expr | None:
  """Fold a short pure ``ssa.Const`` chain into a single expression if each def is used <= 2 times."""
  if not stmts:
    return expr
  if not all(isinstance(st, ssa.Const) for st in stmts) or len(stmts) > 6:
    return None
  # Count uses of each local ssa.Val to avoid exponential blowup
  uses: dict[int, int] = {}
  for st in stmts:
    assert isinstance(st, ssa.Const)
    for n in walk_ssa_expr(st.value):
      if isinstance(n, ssa.Val):
        uses[n.uid] = uses.get(n.uid, 0) + 1
  for n in walk_ssa_expr(expr):
    if isinstance(n, ssa.Val):
      uses[n.uid] = uses.get(n.uid, 0) + 1
  sm: dict[int, ir.Expr] = {}
  for st in stmts:
    assert isinstance(st, ssa.Const)
    if uses.get(st.result.uid, 0) > 2:
      return None
    sm[st.result.uid] = subst_ssa_expr(st.value, {}, sm)
  return subst_ssa_expr(expr, {}, sm)


def _subst_tensor_get_in_expr(e: ir.Expr, target_uid: int, indices: tuple[ir.Var, ...], yield_expr: ir.Expr) -> ir.Expr:
  if isinstance(e, TensorGet):
    new_coords = tuple(_subst_tensor_get_in_expr(c, target_uid, indices, yield_expr) for c in e.coords)
    if e.tensor.uid == target_uid and len(new_coords) == len(indices):
      vm = {iv.uid: c for iv, c in zip(indices, new_coords)}
      return subst_ssa_expr(yield_expr, vm, {})
    return TensorGet(e.tensor, new_coords)
  if isinstance(e, ir.Prim):
    return ir.Prim(e.op, tuple(_subst_tensor_get_in_expr(a, target_uid, indices, yield_expr) for a in e.args), e.type)
  if isinstance(e, ir.Cast):
    return ir.Cast(_subst_tensor_get_in_expr(e.arg, target_uid, indices, yield_expr), e.type)
  if isinstance(e, ir.RtCall):
    return ir.RtCall(
      e.name, tuple(_subst_tensor_get_in_expr(a, target_uid, indices, yield_expr) for a in e.args), e.type, e.pure
    )
  return e


def _subst_tensor_get_in_stmt(
  st: ssa.Stmt, target_uid: int, indices: tuple[ir.Var, ...], yield_expr: ir.Expr
) -> ssa.Stmt:
  def se(e: ir.Expr) -> ir.Expr:
    return _subst_tensor_get_in_expr(e, target_uid, indices, yield_expr)

  if isinstance(st, ssa.Const):
    return ssa.Const(st.result, se(st.value), ir_var=st.ir_var)
  if isinstance(st, ssa.Check):
    return ssa.Check(se(st.cond), st.err, tuple(se(a) for a in st.args))
  if isinstance(st, ssa.Map):
    return ssa.Map(
      shape=st.shape,
      indices=st.indices,
      body=[_subst_tensor_get_in_stmt(b, target_uid, indices, yield_expr) for b in st.body],
      results=st.results,
      yields=tuple(se(y) for y in st.yields),
      ordered=st.ordered,
      parallel=st.parallel,
      loc=st.loc,
    )
  if isinstance(st, ssa.Reduce):
    new_folds = tuple(
      ir.Fold(
        result=f.result,
        value=se(f.value),
        a=f.a,
        b=f.b,
        combine=f.combine,
        combined=f.combined,
        init=None if f.init is None else se(f.init),
        op=f.op,
        empty=f.empty,
        carries=[
          ir.Carry(
            result=c.result,
            value=se(c.value),
            a=c.a,
            b=c.b,
            combined=c.combined,
            init=None if c.init is None else se(c.init),
          )
          for c in f.carries
        ],
      )
      for f in st.folds
    )
    return ssa.Reduce(
      shape=st.shape,
      indices=st.indices,
      folds=new_folds,
      body=[_subst_tensor_get_in_stmt(b, target_uid, indices, yield_expr) for b in st.body],
      results=st.results,
      where=None if st.where is None else se(st.where),
      pre=[_subst_tensor_get_in_stmt(b, target_uid, indices, yield_expr) for b in st.pre],
      parallel=st.parallel,
      loc=st.loc,
    )
  return st


def _only_read_via_tensor_get_in_map_reduce(
  stmts: list[ssa.Stmt], target_uid: int, max_iter_rank: int | None = None
) -> bool:
  """Return True if every read of ``target_uid`` in ``stmts`` is a ``TensorGet`` inside top-level ``Map``/``Reduce``
  whose iteration rank does not exceed ``max_iter_rank`` (prevents re-evaluating ``exp``/``div`` inside a
  higher-rank contraction like ``P @ V``!)."""
  for st in stmts:
    reads_target = any(
      isinstance(n, ssa.Val) and n.uid == target_uid
      for sub in walk_ssa_stmts([st])
      for e in ssa_stmt_reads(sub)
      for n in walk_ssa_expr(e)
    )
    if not reads_target:
      continue
    if not isinstance(st, (ssa.Map, ssa.Reduce)):
      return False
    if max_iter_rank is not None:
      # Collect local ssa.Const dependency closure inside st so we know which enclosing
      # iteration variables each TensorGet(target_uid, coords) actually depends on.
      local_idx_deps: dict[int, set[int]] = {}
      for sub_c in walk_ssa_stmts([st]):
        if isinstance(sub_c, ssa.Const):
          deps_c: set[int] = set()
          for n in walk_ssa_expr(sub_c.value):
            if isinstance(n, ir.Var):
              deps_c.add(n.uid)
            elif isinstance(n, ssa.Val) and n.uid in local_idx_deps:
              deps_c.update(local_idx_deps[n.uid])
          local_idx_deps[sub_c.result.uid] = deps_c

      def _expr_dep_vars(expr: ir.Expr) -> set[int]:
        out_v: set[int] = set()
        for n in walk_ssa_expr(expr):
          if isinstance(n, ir.Var):
            out_v.add(n.uid)
          elif isinstance(n, ssa.Val) and n.uid in local_idx_deps:
            out_v.update(local_idx_deps[n.uid])
        return out_v

      def _all_tgets_cover_indices(stmts_in: list[ssa.Stmt], req_uids: set[int]) -> bool:
        if not req_uids:
          return True
        for sub_t in stmts_in:
          if isinstance(sub_t, ssa.Reduce):
            red_req = req_uids | {iv.uid for iv, dm in zip(sub_t.indices, sub_t.shape) if _const_int(dm) != 1}
            for e in ssa_stmt_reads(sub_t):
              for n in walk_ssa_expr(e):
                if isinstance(n, TensorGet) and n.tensor.uid == target_uid:
                  used_v: set[int] = set()
                  for c in n.coords:
                    used_v.update(_expr_dep_vars(c))
                  if not req_uids.issubset(used_v):
                    return False
                  if not red_req.issubset(used_v):
                    return False
            if not _all_tgets_cover_indices(sub_t.body, red_req):
              return False
            if not _all_tgets_cover_indices(sub_t.pre, red_req):
              return False
            continue
          for e in ssa_stmt_reads(sub_t):
            for n in walk_ssa_expr(e):
              if isinstance(n, TensorGet) and n.tensor.uid == target_uid:
                used_v = set()
                for c in n.coords:
                  used_v.update(_expr_dep_vars(c))
                if not req_uids.issubset(used_v):
                  return False
        return True

      if isinstance(st, ssa.Map):
        map_req = {iv.uid for iv, dm in zip(st.indices, st.shape) if _const_int(dm) != 1}
        # Check if read occurs inside a nested ssa.Reduce (adds reduce rank!)
        for b in st.body:
          if isinstance(b, ssa.Reduce):
            if any(
              isinstance(n, ssa.Val) and n.uid == target_uid
              for sub_r in walk_ssa_stmts([b])
              for e in ssa_stmt_reads(sub_r)
              for n in walk_ssa_expr(e)
            ):
              if len(st.shape) + len(b.shape) > max_iter_rank:
                return False
        if len(st.shape) > max_iter_rank:
          return False
        if not _all_tgets_cover_indices(st.body, map_req):
          return False
        for y in st.yields:
          for n in walk_ssa_expr(y):
            if isinstance(n, TensorGet) and n.tensor.uid == target_uid:
              used_v: set[int] = set()
              for c in n.coords:
                used_v.update(_expr_dep_vars(c))
              if not map_req.issubset(used_v):
                return False
      elif isinstance(st, ssa.Reduce):
        if len(st.shape) > max_iter_rank:
          return False
        red_req = {iv.uid for iv, dm in zip(st.indices, st.shape) if _const_int(dm) != 1}
        if not _all_tgets_cover_indices([st], red_req):
          return False
    for sub in walk_ssa_stmts([st]):
      if not isinstance(sub, (ssa.Map, ssa.Reduce, ssa.Const, ssa.Check)):
        return False

      # Verify every occurrence of target_uid is strictly as TensorGet.tensor (never bare)
      def _check_e(e: ir.Expr) -> bool:
        if isinstance(e, ssa.Val):
          return e.uid != target_uid
        if isinstance(e, TensorGet):
          return all(_check_e(c) for c in e.coords)
        if isinstance(e, ir.Prim):
          return all(_check_e(a) for a in e.args)
        if isinstance(e, ir.Cast):
          return _check_e(e.arg)
        if isinstance(e, ir.RtCall):
          return all(_check_e(a) for a in e.args)
        return True

      for e in ssa_stmt_reads(sub):
        if not _check_e(e):
          return False
  return True


def _extract_single_reduce_map_expr(
  st: ssa.Stmt, expected_op: str
) -> tuple[ssa.Map, ssa.Reduce, ir.Fold, ir.Expr] | None:
  """Match ``Map(outer_shape, idx, [Reduce(red_shape, ridx, [Fold(op=expected_op)], ...)], (res,), (r_val,))``."""
  if not isinstance(st, ssa.Map) or len(st.results) != 1 or len(st.yields) != 1:
    return None
  if len(st.body) != 1 or not isinstance(st.body[0], ssa.Reduce):
    return None
  red = st.body[0]
  if len(red.folds) != 1 or len(red.results) != 1 or red.pre:
    return None
  f = red.folds[0]
  if f.op != expected_op or f.carries or f.combine:
    return None
  if not (isinstance(st.yields[0], ssa.Val) and st.yields[0].uid == red.results[0].uid):
    return None
  val_e = _inline_local_consts_to_expr(red.body, f.value)
  if val_e is None:
    return None
  return st, red, f, val_e


def _pre_simplify_ssa_block(body: list[ssa.Stmt], result_uids: set[int]) -> list[ssa.Stmt]:
  """Run general pre-AD SSA simplifications (Passes 0-3) recursively on a statement block."""
  rec_body: list[ssa.Stmt] = []
  for st in body:
    if isinstance(st, ssa.If):
      t_res = {p.then_val.uid for p in st.phis if isinstance(p.then_val, ssa.Val)}
      e_res = {p.else_val.uid for p in st.phis if isinstance(p.else_val, ssa.Val)}
      rec_body.append(
        ssa.If(
          st.cond,
          _pre_simplify_ssa_block(list(st.then), t_res),
          _pre_simplify_ssa_block(list(st.orelse), e_res),
          st.phis,
        )
      )
    else:
      rec_body.append(st)
  body = rec_body

  # Pass 1: Hoist loop-invariant nested ssa.Reduce out of ssa.Map
  new_body: list[ssa.Stmt] = []
  # Pass 0: Unnest / hoist inner ssa.Map statements out of outer ssa.Map bodies!
  # (Stage 2a lifts inner Alloc+IndexMap inside Map into nested ssa.Map; hoisting flattens them
  # into top-level ssa.Maps so both VJP and JVP differentiate them natively with 0 fallbacks.)
  unnest_changed = True
  while unnest_changed:
    unnest_changed = False
    next_body: list[ssa.Stmt] = []
    for st in body:
      if not isinstance(st, ssa.Map) or not any(isinstance(b, ssa.Map) for b in st.body):
        next_body.append(st)
        continue
      idx_pos = {iv.uid: k for k, iv in enumerate(st.indices)}
      const_defs: dict[int, ssa.Const] = {b.result.uid: b for b in st.body if isinstance(b, ssa.Const)}
      hoisted_maps: list[ssa.Stmt] = []
      rem_stmts: list[ssa.Stmt] = []
      # Map hoisted inner tensor uid -> (new_tensor_val, prefix_outer_indices)
      hoisted_tget_map: dict[int, tuple[ssa.Val, tuple[ir.Var, ...]]] = {}

      def _rewrite_tget_expr(e: ir.Expr) -> ir.Expr:
        if isinstance(e, TensorGet):
          nc = tuple(_rewrite_tget_expr(c) for c in e.coords)
          if e.tensor.uid in hoisted_tget_map:
            new_t, pref_idx = hoisted_tget_map[e.tensor.uid]
            return TensorGet(new_t, (*pref_idx, *nc))
          return e if all(a is b for a, b in zip(nc, e.coords)) else TensorGet(e.tensor, nc)
        if isinstance(e, ir.Prim):
          na = tuple(_rewrite_tget_expr(a) for a in e.args)
          return e if all(a is b for a, b in zip(na, e.args)) else ir.Prim(e.op, na, e.type)
        if isinstance(e, ir.Cast):
          na = _rewrite_tget_expr(e.arg)
          return e if na is e.arg else ir.Cast(na, e.type)
        if isinstance(e, ir.RtCall):
          na = tuple(_rewrite_tget_expr(a) for a in e.args)
          return e if all(a is b for a, b in zip(na, e.args)) else ir.RtCall(e.name, na, e.type, e.pure)
        return e

      def _rewrite_tget_stmt(stmt: ssa.Stmt) -> ssa.Stmt:
        if isinstance(stmt, ssa.Const):
          return ssa.Const(stmt.result, _rewrite_tget_expr(stmt.value), ir_var=stmt.ir_var)
        if isinstance(stmt, ssa.Check):
          return ssa.Check(_rewrite_tget_expr(stmt.cond), stmt.err, tuple(_rewrite_tget_expr(a) for a in stmt.args))
        if isinstance(stmt, ssa.Map):
          return ssa.Map(
            tuple(_rewrite_tget_expr(d) for d in stmt.shape),
            stmt.indices,
            [_rewrite_tget_stmt(x) for x in stmt.body],
            stmt.results,
            tuple(_rewrite_tget_expr(y) for y in stmt.yields),
            ordered=stmt.ordered,
            parallel=stmt.parallel,
            schedule_hint=stmt.schedule_hint,
            loc=stmt.loc,
          )
        if isinstance(stmt, ssa.Reduce):
          nfolds = tuple(
            ir.Fold(
              result=f.result,
              value=_rewrite_tget_expr(f.value),
              a=f.a,
              b=f.b,
              combine=f.combine,
              combined=f.combined,
              init=None if f.init is None else _rewrite_tget_expr(f.init),
              op=f.op,
              empty=f.empty,
              carries=[
                ir.Carry(
                  result=c.result,
                  value=_rewrite_tget_expr(c.value),
                  a=c.a,
                  b=c.b,
                  combined=c.combined,
                  init=None if c.init is None else _rewrite_tget_expr(c.init),
                )
                for c in f.carries
              ],
            )
            for f in stmt.folds
          )
          return ssa.Reduce(
            tuple(_rewrite_tget_expr(d) for d in stmt.shape),
            stmt.indices,
            nfolds,
            [_rewrite_tget_stmt(x) for x in stmt.body],
            stmt.results,
            where=None if stmt.where is None else _rewrite_tget_expr(stmt.where),
            pre=[_rewrite_tget_stmt(x) for x in stmt.pre],
            parallel=stmt.parallel,
            schedule_hint=stmt.schedule_hint,
            loc=stmt.loc,
          )
        if isinstance(stmt, ssa.If):
          return ssa.If(
            _rewrite_tget_expr(stmt.cond),
            [_rewrite_tget_stmt(x) for x in stmt.then],
            [_rewrite_tget_stmt(x) for x in stmt.orelse],
            tuple(ssa.Phi(p.result, _rewrite_tget_expr(p.then_val), _rewrite_tget_expr(p.else_val)) for p in stmt.phis),
          )
        return stmt

      hoisted_this = False
      for b_idx, b in enumerate(st.body):
        b_rw = _rewrite_tget_stmt(b) if hoisted_tget_map else b
        if not isinstance(b_rw, ssa.Map):
          rem_stmts.append(b_rw)
          continue
        # Check b_rw.shape does not depend on st.indices or local defs
        local_nonconst_uids = {
          d.uid for prev in rem_stmts if not isinstance(prev, ssa.Const) for d in ssa_stmt_defs(prev)
        }
        shape_ok = True
        for d in b_rw.shape:
          for n in walk_ssa_expr(d):
            if (isinstance(n, ir.Var) and n.uid in idx_pos) or (
              isinstance(n, ssa.Val) and (n.uid in const_defs or n.uid in local_nonconst_uids)
            ):
              shape_ok = False
        if not shape_ok:
          rem_stmts.append(b_rw)
          continue
        # Ensure all results of b_rw are only accessed via TensorGet in subsequent stmts/yields
        res_uids_b = {r.uid for r in b_rw.results}
        only_tget = True
        for later_st in st.body[b_idx + 1 :]:
          for sub in walk_ssa_stmts([later_st]):
            for e in ssa_stmt_reads(sub):
              if isinstance(e, ssa.Val) and e.uid in res_uids_b:
                only_tget = False
              else:
                # Walk checking bare occurrences outside TensorGet.tensor
                stack_e = [e]
                while stack_e:
                  cur_e = stack_e.pop()
                  if isinstance(cur_e, ssa.Val) and cur_e.uid in res_uids_b:
                    only_tget = False
                    break
                  if isinstance(cur_e, TensorGet):
                    stack_e.extend(cur_e.coords)
                  else:
                    stack_e.extend(ssa.ssa_expr_children(cur_e))
        for y in st.yields:
          if isinstance(y, ssa.Val) and y.uid in res_uids_b:
            only_tget = False
        if not only_tget:
          rem_stmts.append(b_rw)
          continue

        dep_consts_m: list[ssa.Const] = []
        seen_dm: set[int] = set()
        used_axes_m: set[int] = set()
        can_h_m = True

        def _scan_m(e: ir.Expr) -> None:
          nonlocal can_h_m
          for n in walk_ssa_expr(e):
            if isinstance(n, ir.Var) and n.uid in idx_pos:
              used_axes_m.add(idx_pos[n.uid])
            elif isinstance(n, ssa.Val) and n.uid in const_defs and n.uid not in seen_dm:
              seen_dm.add(n.uid)
              c_st = const_defs[n.uid]
              _scan_m(c_st.value)
              dep_consts_m.append(c_st)
            elif isinstance(n, ssa.Val) and n.uid in local_nonconst_uids:
              can_h_m = False

        for sub in walk_ssa_stmts([b_rw]):
          for e in ssa_stmt_reads(sub):
            _scan_m(e)
        if not can_h_m:
          rem_stmts.append(b_rw)
          continue

        kept_axes_m = sorted(used_axes_m)
        kept_shape_m = tuple(st.shape[ax] for ax in kept_axes_m)
        kept_orig_idx_m = tuple(st.indices[ax] for ax in kept_axes_m)
        kept_new_idx_m = tuple(ir.Var(f"hm_{st.indices[ax].name}", st.indices[ax].type) for ax in kept_axes_m)
        in_new_idx_m = tuple(ir.Var(f"hm_{iv.name}", iv.type) for iv in b_rw.indices)
        hm_vm: dict[int, ir.Expr] = {
          **{ov.uid: nv for ov, nv in zip(kept_orig_idx_m, kept_new_idx_m)},
          **{ov.uid: nv for ov, nv in zip(b_rw.indices, in_new_idx_m)},
        }
        hm_sm: dict[int, ir.Expr] = {}
        hm_body: list[ssa.Stmt] = [_clone_ssa_stmt(dc, hm_vm, hm_sm, suffix="_hm") for dc in dep_consts_m]
        for ib in b_rw.body:
          hm_body.append(_clone_ssa_stmt(ib, hm_vm, hm_sm, suffix="_hm"))
        hm_yields = tuple(subst_ssa_expr(y, hm_vm, hm_sm) for y in b_rw.yields)
        full_shape_m = (*kept_shape_m, *b_rw.shape)
        full_idx_m = (*kept_new_idx_m, *in_new_idx_m)
        hm_results: list[ssa.Val] = []
        for orig_r in b_rw.results:
          nt = ssa.Val(f"un_{orig_r.name}", TensorType(orig_r.dtype, full_shape_m))
          hm_results.append(nt)
          hoisted_tget_map[orig_r.uid] = (nt, kept_orig_idx_m)
        hoisted_maps.append(
          ssa.Map(
            full_shape_m,
            full_idx_m,
            hm_body,
            tuple(hm_results),
            hm_yields,
            ordered=b_rw.ordered,
            parallel=b_rw.parallel,
            loc=b_rw.loc,
          )
        )
        hoisted_this = True
        unnest_changed = True

      if hoisted_this:
        next_body.extend(hoisted_maps)
        new_yields_m = tuple(_rewrite_tget_expr(y) for y in st.yields)
        next_body.append(
          ssa.Map(
            st.shape,
            st.indices,
            rem_stmts,
            st.results,
            new_yields_m,
            ordered=st.ordered,
            parallel=st.parallel,
            schedule_hint=st.schedule_hint,
            loc=st.loc,
          )
        )
      else:
        next_body.append(st)
    body = next_body

  # Pass 1: Hoist loop-invariant nested ssa.Reduce out of rank >= 2 ssa.Map
  new_body: list[ssa.Stmt] = []
  for st in body:
    if not isinstance(st, ssa.Map) or len(st.shape) < 2 or not any(isinstance(b, ssa.Reduce) for b in st.body):
      new_body.append(st)
      continue
    idx_pos = {iv.uid: k for k, iv in enumerate(st.indices)}
    const_defs: dict[int, ssa.Const] = {b.result.uid: b for b in st.body if isinstance(b, ssa.Const)}
    hoisted_before: list[ssa.Stmt] = []
    remaining_body: list[ssa.Stmt] = []
    repl_sm: dict[int, ir.Expr] = {}
    hoisted_any = False
    for b in st.body:
      if not isinstance(b, ssa.Reduce):
        remaining_body.append(b)
        continue
      # Collect all local deps and map index vars read by b
      dep_consts: list[ssa.Const] = []
      seen_dep: set[int] = set()
      used_map_axes: set[int] = set()
      can_hoist = True

      def _scan_expr(e: ir.Expr) -> None:
        nonlocal can_hoist
        for n in walk_ssa_expr(e):
          if isinstance(n, ir.Var) and n.uid in idx_pos:
            used_map_axes.add(idx_pos[n.uid])
          elif isinstance(n, ssa.Val) and n.uid in const_defs and n.uid not in seen_dep:
            seen_dep.add(n.uid)
            c_st = const_defs[n.uid]
            _scan_expr(c_st.value)
            dep_consts.append(c_st)
          elif isinstance(n, ssa.Val) and any(
            n.uid == d.uid for prev in remaining_body if not isinstance(prev, ssa.Const) for d in ssa_stmt_defs(prev)
          ):
            can_hoist = False

      for sub in walk_ssa_stmts([b]):
        for e in ssa_stmt_reads(sub):
          _scan_expr(e)
      if not can_hoist or not (0 < len(used_map_axes) < len(st.shape)):
        remaining_body.append(b)
        continue
      kept_axes = sorted(used_map_axes)
      kept_shape = tuple(st.shape[ax] for ax in kept_axes)
      kept_orig_idx = tuple(st.indices[ax] for ax in kept_axes)
      kept_new_idx = tuple(ir.Var(f"h_{st.indices[ax].name}", st.indices[ax].type) for ax in kept_axes)
      h_vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(kept_orig_idx, kept_new_idx)}
      h_sm: dict[int, ir.Expr] = dict(repl_sm)
      h_body: list[ssa.Stmt] = []
      for dc in dep_consts:
        h_body.append(_clone_ssa_stmt(dc, h_vm, h_sm, suffix="_h"))
      h_red = _clone_ssa_stmt(b, h_vm, h_sm, suffix="_h")
      assert isinstance(h_red, ssa.Reduce)
      h_body.append(h_red)
      h_res_tensors: list[ssa.Val] = []
      for orig_r, _new_r in zip(b.results, h_red.results):
        ht = ssa.Val(f"hoist_{orig_r.name}", TensorType(orig_r.dtype, kept_shape))
        h_res_tensors.append(ht)
        repl_sm[orig_r.uid] = TensorGet(ht, kept_orig_idx)
      hoisted_before.append(ssa.Map(kept_shape, kept_new_idx, h_body, tuple(h_res_tensors), h_red.results))
      hoisted_any = True

    if hoisted_any:
      new_body.extend(hoisted_before)
      # Drop dead local consts whose only consumer was the hoisted reduce
      rem_sm = dict(repl_sm)
      rem_final = [_clone_ssa_stmt(b, {}, rem_sm) for b in remaining_body]
      new_yields = tuple(subst_ssa_expr(y, {}, rem_sm) for y in st.yields)
      # Prune dead ssa.Const statements inside rem_final
      live_inner: set[int] = set()
      for y in new_yields:
        for n in walk_ssa_expr(y):
          if isinstance(n, ssa.Val):
            live_inner.add(n.uid)
      pruned_rem: list[ssa.Stmt] = []
      for b in reversed(rem_final):
        if isinstance(b, ssa.Const) and b.result.uid not in live_inner:
          continue
        pruned_rem.append(b)
        for sub in walk_ssa_stmts([b]):
          for e in ssa_stmt_reads(sub):
            for n in walk_ssa_expr(e):
              if isinstance(n, ssa.Val):
                live_inner.add(n.uid)
      pruned_rem.reverse()
      new_body.append(
        ssa.Map(
          st.shape,
          st.indices,
          pruned_rem,
          st.results,
          new_yields,
          ordered=st.ordered,
          parallel=st.parallel,
          schedule_hint=st.schedule_hint,
          loc=st.loc,
        )
      )
    else:
      new_body.append(st)
  body = new_body

  # Pass 1b: Hoist any nested ssa.Reduce out of a top-level ssa.Reduce into an upstream ssa.Map!
  # (Handles e.g. `for v in x.ravel(): s += np.sum(w * v)` lifted by loop_lift into Reduce-in-Reduce!)
  hoisted_red_body: list[ssa.Stmt] = []
  for st in body:
    if not isinstance(st, ssa.Reduce) or not any(isinstance(b, ssa.Reduce) for b in st.body):
      hoisted_red_body.append(st)
      continue
    const_defs_r: dict[int, ssa.Const] = {b.result.uid: b for b in st.body if isinstance(b, ssa.Const)}
    pre_hoist: list[ssa.Stmt] = []
    rem_body: list[ssa.Stmt] = []
    repl_sm_r: dict[int, ir.Expr] = {}
    did_hoist = False
    for b in st.body:
      if not isinstance(b, ssa.Reduce):
        rem_body.append(b)
        continue
      dep_consts_r: list[ssa.Const] = []
      seen_dr: set[int] = set()
      can_h = True

      def _scan_r(e: ir.Expr) -> None:
        nonlocal can_h
        for n in walk_ssa_expr(e):
          if isinstance(n, ssa.Val) and n.uid in const_defs_r and n.uid not in seen_dr:
            seen_dr.add(n.uid)
            c_st = const_defs_r[n.uid]
            _scan_r(c_st.value)
            dep_consts_r.append(c_st)
          elif isinstance(n, ssa.Val) and any(
            n.uid == d.uid for prev in rem_body if not isinstance(prev, ssa.Const) for d in ssa_stmt_defs(prev)
          ):
            can_h = False

      for sub in walk_ssa_stmts([b]):
        for e in ssa_stmt_reads(sub):
          _scan_r(e)
      if not can_h:
        rem_body.append(b)
        continue
      m_idx = tuple(ir.Var(f"hr_{iv.name}", iv.type) for iv in st.indices)
      h_vm_r: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(st.indices, m_idx)}
      h_sm_r: dict[int, ir.Expr] = dict(repl_sm_r)
      h_body_r: list[ssa.Stmt] = [_clone_ssa_stmt(dc, h_vm_r, h_sm_r, suffix="_hr") for dc in dep_consts_r]
      h_red_r = _clone_ssa_stmt(b, h_vm_r, h_sm_r, suffix="_hr")
      assert isinstance(h_red_r, ssa.Reduce)
      h_body_r.append(h_red_r)
      h_res_ts: list[ssa.Val] = []
      for orig_r, _new_r in zip(b.results, h_red_r.results):
        ht = ssa.Val(f"hred_{orig_r.name}", TensorType(orig_r.dtype, st.shape))
        h_res_ts.append(ht)
        repl_sm_r[orig_r.uid] = TensorGet(ht, st.indices)
      pre_hoist.append(ssa.Map(st.shape, m_idx, h_body_r, tuple(h_res_ts), h_red_r.results))
      did_hoist = True

    if did_hoist:
      hoisted_red_body.extend(pre_hoist)
      rem_sm_r = dict(repl_sm_r)
      rem_final_r = [_clone_ssa_stmt(b, {}, rem_sm_r) for b in rem_body]
      new_folds_r = tuple(
        ir.Fold(
          result=f.result,
          value=subst_ssa_expr(f.value, {}, rem_sm_r),
          a=f.a,
          b=f.b,
          combine=f.combine,
          combined=f.combined,
          init=None if f.init is None else subst_ssa_expr(f.init, {}, rem_sm_r),
          op=f.op,
          empty=f.empty,
          carries=[
            ir.Carry(
              result=c.result,
              value=subst_ssa_expr(c.value, {}, rem_sm_r),
              a=c.a,
              b=c.b,
              combined=c.combined,
              init=None if c.init is None else subst_ssa_expr(c.init, {}, rem_sm_r),
            )
            for c in f.carries
          ],
        )
        for f in st.folds
      )
      live_r: set[int] = set()
      for nf in new_folds_r:
        for n in walk_ssa_expr(nf.value):
          if isinstance(n, ssa.Val):
            live_r.add(n.uid)
        for c in nf.carries:
          for n in walk_ssa_expr(c.value):
            if isinstance(n, ssa.Val):
              live_r.add(n.uid)
      pruned_r: list[ssa.Stmt] = []
      for b in reversed(rem_final_r):
        if isinstance(b, ssa.Const) and b.result.uid not in live_r:
          continue
        pruned_r.append(b)
        for sub in walk_ssa_stmts([b]):
          for e in ssa_stmt_reads(sub):
            for n in walk_ssa_expr(e):
              if isinstance(n, ssa.Val):
                live_r.add(n.uid)
      pruned_r.reverse()
      hoisted_red_body.append(
        ssa.Reduce(
          st.shape,
          st.indices,
          new_folds_r,
          pruned_r,
          st.results,
          where=st.where,
          pre=st.pre,
          parallel=st.parallel,
          schedule_hint=st.schedule_hint,
          loc=st.loc,
        )
      )
    else:
      hoisted_red_body.append(st)
  body = hoisted_red_body

  # Pass 2: Inline cheap pure elementwise rank >= 2 ssa.Map intermediates into downstream Map/Reduce ops
  def _stmt_val_read_uids(st_in: ssa.Stmt) -> set[int]:
    uids: set[int] = set()
    for sub in walk_ssa_stmts([st_in]):
      for e in ssa_stmt_reads(sub):
        for n in walk_ssa_expr(e):
          if isinstance(n, ssa.Val):
            uids.add(n.uid)
    return uids

  body_slots: list[ssa.Stmt | None] = list(body)
  slot_reads: list[set[int]] = [_stmt_val_read_uids(s_i) for s_i in body]
  uid_consumers: dict[int, set[int]] = {}
  for i_slot, r_uids in enumerate(slot_reads):
    for u in r_uids:
      uid_consumers.setdefault(u, set()).add(i_slot)

  n_slots = len(body_slots)
  last_live_idx = n_slots - 1
  changed = True
  while changed:
    changed = False
    while last_live_idx >= 0 and body_slots[last_live_idx] is None:
      last_live_idx -= 1
    for idx_s in range(last_live_idx):
      st = body_slots[idx_s]
      if st is None or not isinstance(st, ssa.Map) or len(st.results) != 1 or len(st.shape) < 2:
        continue
      tv = st.results[0]
      if tv.uid in result_uids or not tv.is_tensor:
        continue
      y_expr = _inline_local_consts_to_expr(st.body, st.yields[0])
      if y_expr is None:
        continue
      # Require y_expr to be small (<= 32 AST nodes, accommodating 4D coords + broadcast clamps)
      if sum(1 for _ in walk_ssa_expr(y_expr)) > 32:
        continue
      # Never inline indirect gathers (`TensorGet` inside coords, e.g. `wte[tokens]`) or
      # reshape/unflatten views (`floordiv`/`mod` inside `TensorGet.coords`): inlining them
      # into downstream ops/matmuls turns bijective Rule 1 pullbacks into Rule 2 Scatters and
      # prevents BLAS GEMM recognition on `dX = dY @ W^T`.
      if any(
        isinstance(n, TensorGet)
        and any(
          isinstance(cn, TensorGet) or (isinstance(cn, ir.Prim) and cn.op in ("floordiv", "mod"))
          for c in n.coords
          for cn in walk_ssa_expr(c)
        )
        for n in walk_ssa_expr(y_expr)
      ):
        continue
      cons_indices = [j for j in sorted(uid_consumers.get(tv.uid, ())) if j > idx_s and body_slots[j] is not None]
      cons_stmts = [body_slots[j] for j in cons_indices]  # type: ignore[misc]
      # Pure zero-cost views/transposes (single TensorGet) can always inline; arithmetic/transcendental
      # maps must not inline into higher-rank contractions (e.g. exp inside P @ V's D-loop),
      # and multi-use arithmetic maps (e.g. residual adds `x = x + mlp + b`) must not be duplicated
      # across multiple consumers unless feeding a max/min/exp reduction (enabling Pass 3 online_lse).
      is_pure_view = isinstance(y_expr, TensorGet)
      if is_pure_view:
        # Never inline a non-identity view/transpose (e.g. `(B, T, H, D) <- ctx[b, h, t, d]`)
        # into a consumer that reshapes `tv` via `floordiv`/`mod` (e.g. `.contiguous().reshape(B, T, C) @ W`):
        # doing so destroys contiguity, prevents BLAS GEMM lowering in forward/backward, and forces
        # Rule 2 AD to emit an unparallelizable 3D `floordiv` `IndexScatter` for the contraction gradient.
        is_identity_copy = (
          len(y_expr.coords) == len(st.indices)
          and all(isinstance(c, ir.Var) and c.uid == iv.uid for c, iv in zip(y_expr.coords, st.indices))
          and isinstance(y_expr.tensor.ty, TensorType)
          and len(y_expr.tensor.ty.shape) == len(st.shape)
          and all(_same_dim(a, b) for a, b in zip(y_expr.tensor.ty.shape, st.shape))
        )
        if not is_identity_copy and any(
          isinstance(n, TensorGet)
          and n.tensor.uid == tv.uid
          and any(isinstance(cn, ir.Prim) and cn.op in ("floordiv", "mod") for c in n.coords for cn in walk_ssa_expr(c))
          for c_st in cons_stmts
          for sub in walk_ssa_stmts([c_st])
          for e in ssa_stmt_reads(sub)
          for n in walk_ssa_expr(e)
        ):
          continue
      max_r = None if is_pure_view else len(st.shape)
      if cons_stmts and not _only_read_via_tensor_get_in_map_reduce(cons_stmts, tv.uid, max_iter_rank=max_r):
        continue
      if not is_pure_view and len(cons_stmts) >= 2:
        y_has_exp = any(isinstance(n, ir.Prim) and n.op == "exp" for n in walk_ssa_expr(y_expr))
        feeds_lse_red = any(
          isinstance(sub, ssa.Reduce)
          and (
            any(f.op in ("max", "min", "online_lse") for f in sub.folds)
            or (y_has_exp and any(f.op == "add" for f in sub.folds))
            or any(isinstance(n, ir.Prim) and n.op == "exp" for e in ssa_stmt_reads(sub) for n in walk_ssa_expr(e))
          )
          for c_st in cons_stmts
          for sub in walk_ssa_stmts([c_st])
        )
        if not feeds_lse_red:
          continue
      for j in cons_indices:
        old_reads = slot_reads[j]
        new_st = _subst_tensor_get_in_stmt(body_slots[j], tv.uid, st.indices, y_expr)  # type: ignore[arg-type]
        body_slots[j] = new_st
        new_reads = _stmt_val_read_uids(new_st)
        for u in old_reads - new_reads:
          uid_consumers[u].discard(j)
        for u in new_reads - old_reads:
          uid_consumers.setdefault(u, set()).add(j)
        slot_reads[j] = new_reads
      for u in slot_reads[idx_s]:
        uid_consumers[u].discard(idx_s)
      slot_reads[idx_s] = set()
      body_slots[idx_s] = None
      changed = True
  body = [s_i for s_i in body_slots if s_i is not None]

  # Pass 3: Fuse 2-pass `max` + `sum(exp(x - m))` over identical domains into 1-pass `online_lse`
  fused_body: list[ssa.Stmt] = []
  skip_indices: set[int] = set()
  for i_s, st in enumerate(body):
    if i_s in skip_indices:
      continue
    m_info = _extract_single_reduce_map_expr(st, "max")
    if m_info is None:
      fused_body.append(st)
      continue
    m_map, m_red, m_fold, x1 = m_info
    if m_fold.init is not None:
      fused_body.append(st)
      continue
    m_val = m_map.results[0]
    if not m_val.is_tensor:
      fused_body.append(st)
      continue
    # Search forward for matching l_map = sum(exp(x2 - m[idx]))
    matched_j = -1
    l_map_found: ssa.Map | None = None
    intervening_defs: set[int] = set()
    for j_s in range(i_s + 1, len(body)):
      if j_s in skip_indices:
        continue
      l_info = _extract_single_reduce_map_expr(body[j_s], "add")
      if l_info is not None:
        l_map, l_red, l_fold, e2 = l_info
        if (
          len(l_map.shape) == len(m_map.shape)
          and all(_same_dim(a, b) for a, b in zip(l_map.shape, m_map.shape))
          and len(l_red.shape) == len(m_red.shape)
          and all(_same_dim(a, b) for a, b in zip(l_red.shape, m_red.shape))
          and (l_fold.init is None or (isinstance(l_fold.init, ir.Const) and float(l_fold.init.value) == 0.0))
          and isinstance(e2, ir.Prim)
          and e2.op == "exp"
          and len(e2.args) == 1
          and isinstance(e2.args[0], ir.Prim)
          and e2.args[0].op == "sub"
          and len(e2.args[0].args) == 2
        ):
          x2_cand, m_ref = e2.args[0].args

          def _norm_unit_axes(e: ir.Expr) -> ir.Expr:
            if isinstance(e, TensorGet) and isinstance(e.tensor.ty, TensorType):
              nc = tuple(
                ir.Const(0, Int64) if (isinstance(dm, ir.Const) and int(dm.value) == 1) else _norm_unit_axes(c)
                for c, dm in zip(e.coords, e.tensor.ty.shape)
              )
              return TensorGet(e.tensor, nc)
            if isinstance(e, ir.Prim):
              return ir.Prim(e.op, tuple(_norm_unit_axes(a) for a in e.args), e.type)
            if isinstance(e, ir.Cast):
              return ir.Cast(_norm_unit_axes(e.arg), e.type)
            return e

          def _coord_matches_axis(c: ir.Expr, iv: ir.Var, dim: ir.Expr) -> bool:
            if isinstance(c, ir.Var) and c.uid == iv.uid:
              return True
            if isinstance(dim, ir.Const) and int(dim.value) == 1:
              # Only index 0 is valid on an axis of extent 1
              return not any(isinstance(n, TensorGet) for n in walk_ssa_expr(c))
            return False

          if (
            isinstance(m_ref, TensorGet)
            and m_ref.tensor.uid == m_val.uid
            and len(m_ref.coords) == len(l_map.indices)
            and all(_coord_matches_axis(c, iv, dm) for c, iv, dm in zip(m_ref.coords, l_map.indices, l_map.shape))
          ):
            # Rename l_map/l_red index vars to m_map/m_red index vars and check structural equality!
            ren_vm: dict[int, ir.Expr] = {
              lv.uid: mv for lv, mv in zip((*l_map.indices, *l_red.indices), (*m_map.indices, *m_red.indices))
            }
            x2_ren = subst_ssa_expr(x2_cand, ren_vm, {})
            w2_ren = None if l_red.where is None else subst_ssa_expr(l_red.where, ren_vm, {})
            same_where = (m_red.where is None and w2_ren is None) or (
              m_red.where is not None and w2_ren is not None and _dim_key(m_red.where) == _dim_key(w2_ren)
            )
            reads_l = {
              n.uid
              for sub in walk_ssa_stmts([l_map])
              for e in ssa_stmt_reads(sub)
              for n in walk_ssa_expr(e)
              if isinstance(n, ssa.Val)
            }
            if (
              same_where
              and _dim_key(_norm_unit_axes(x1)) == _dim_key(_norm_unit_axes(x2_ren))
              and not (reads_l & intervening_defs)
            ):
              matched_j = j_s
              l_map_found = l_map
              break
      for sub in walk_ssa_stmts([body[j_s]]):
        for dv in ssa_stmt_defs(sub):
          intervening_defs.add(dv.uid)

    if matched_j >= 0 and l_map_found is not None:
      l_val = l_map_found.results[0]
      dtype = m_val.dtype
      lse_fold = make_online_lse_fold(x1, dtype, name="lse")
      ms = ssa.Val(f"{m_val.name}_s", dtype)
      ls = ssa.Val(f"{l_val.name}_s", dtype)
      lse_red = ssa.Reduce(
        m_red.shape,
        m_red.indices,
        (lse_fold,),
        [],
        (ms, ls),
        where=m_red.where,
        pre=[],
        parallel=m_red.parallel,
        loc=m_red.loc,
      )
      fused_body.append(
        ssa.Map(
          m_map.shape,
          m_map.indices,
          [lse_red],
          (m_val, l_val),
          (ms, ls),
          ordered=False,
          parallel=m_map.parallel,
          loc=m_map.loc,
        )
      )
      skip_indices.add(matched_j)
    else:
      fused_body.append(st)

  return fused_body


def pre_ad_simplify_ssa(fn: ssa.Function) -> ssa.Function:
  """Pure general SSA pre-AD simplification (zero domain-specific matchers):

  1. Hoist loop-invariant nested ``ssa.Reduce`` out of higher-rank ``ssa.Map``
     (eliminates redundant ``O(T^3)`` reductions inside broadcast maps like ``scores - max(scores)``).
  2. Inline cheap pure elementwise rank >= 2 ``ssa.Map`` intermediates into
     downstream ``ssa.Map`` / ``ssa.Reduce`` consumers.
  3. Fuse 2-pass ``max`` + ``sum(exp(x - m))`` reductions over identical domains
     into 1-pass associative ``online_lse`` (enabling zero-``O(T^2)`` saved residuals in ``ssa_vjp``).
  """
  fn = _normalize_ssa_for_ad(fn)
  simplified_subs = [pre_ad_simplify_ssa(sub) if isinstance(sub, ssa.Function) else sub for sub in fn.subfunctions]
  result_uids = {r.uid for r in fn.results if isinstance(r, ssa.Val)}
  fused_body = _pre_simplify_ssa_block(list(fn.body), result_uids)
  return ssa.Function(
    name=fn.name,
    params=fn.params,
    body=fused_body,
    results=fn.results,
    loc=fn.loc,
    dim_facts=dict(fn.dim_facts),
    dim_samples=dict(fn.dim_samples),
    order_guards=list(fn.order_guards),
    dim_guards=set(fn.dim_guards),
    subfunctions=simplified_subs,
    param_layouts=dict(fn.param_layouts),
  )


def _resolve_wrt(fn: ssa.Function, wrt: Sequence[int | ssa.Val] | None) -> list[int]:
  """Resolve ``wrt`` into a deduplicated list of parameter indices into ``fn.params``."""
  if wrt is None:
    return [i for i, p in enumerate(fn.params) if isinstance(p, ssa.Val) and _is_float_val(p)]
  out: list[int] = []
  seen: set[int] = set()
  for item in wrt:
    if isinstance(item, int):
      idx = item if item >= 0 else len(fn.params) + item
      if not (0 <= idx < len(fn.params)):
        raise IndexError(f"wrt parameter index {item} out of range for {len(fn.params)} params")
    elif isinstance(item, ssa.Val):
      idx = -1
      for k, p in enumerate(fn.params):
        if isinstance(p, ssa.Val) and p.uid == item.uid:
          idx = k
          break
      if idx < 0:
        raise ValueError(f"wrt ssa.Val {item!r} is not a parameter of {fn.name}")
    else:
      raise TypeError(f"wrt entries must be int or ssa.Val, got {type(item).__name__}")
    if idx not in seen:
      seen.add(idx)
      out.append(idx)
  return out


# ---------------------------------------------------------------------------
# Scalar Chain Rule on SSA Expressions (with Zero-NaN Singular Guards)
# ---------------------------------------------------------------------------


def _ssa_partials(e: ir.Prim, r: ir.Expr) -> tuple[ir.Expr | None, ...]:
  """Compute partial derivatives for ``ir.Prim`` ``e`` reusing ``derivatives.PARTIALS``."""
  t = e.type
  assert isinstance(t, ScalarType)
  if e.op == "pow":
    a, b = e.args
    if isinstance(b, ir.Const):
      if b.value == 0:
        return (None, None)
      if b.value == 1:
        return (ir.Const(1.0, t), None)
      if b.value == 2:
        return (_fop("mul", t, ir.Const(2.0, t), a), None)
  rule = PARTIALS.get(e.op)
  if rule is None:
    raise UnsupportedError(f"SSA autodiff does not implement derivative of primitive {e.op!r}")
  return rule(e.args, r, t)


def _guarded_mul(factor: ir.Expr, partial: ir.Expr, t: ScalarType, singular: bool) -> ir.Expr:
  f_c = _cast_scalar(factor, t)
  p_c = _cast_scalar(partial, t)
  if isinstance(p_c, ir.Const) and p_c.value == 1.0:
    return f_c
  if isinstance(p_c, ir.Const) and p_c.value == -1.0:
    return _fop("neg", t, f_c)
  prod = _fop("mul", t, f_c, p_c)
  if singular:
    return ops.select(ops.cmp("eq", f_c, ir.Const(0.0, t)), ir.Const(0.0, t), prod)
  return prod


def pushforward_ssa(
  root: ir.Expr,
  block: list[ssa.Stmt],
  tangent_ssa: Callable[[ssa.Val], ir.Expr | None],
  tangent_var: Callable[[ir.Var], ir.Expr | None],
  tangent_get: Callable[[TensorGet], ir.Expr | None],
  bound: ir.Expr | None = None,
) -> ir.Expr | None:
  """Forward-mode scalar pushforward of SSA expression ``root``.

  Returns ``None`` when ``root`` has a structurally zero tangent.
  """
  memo: dict[int, ir.Expr | None] = {}
  val_memo: dict[int, ir.Expr] = {}
  if bound is not None:
    val_memo[id(root)] = bound

  def eval_once(e: ir.Expr) -> ir.Expr:
    hit = val_memo.get(id(e))
    if hit is not None:
      return hit
    if isinstance(e, ir.Prim):
      args = tuple(eval_once(a) if isinstance(a, ir.Prim) and a.op in _USES_RESULT else a for a in e.args)
      rebuilt = e if all(x is y for x, y in zip(args, e.args)) else ir.Prim(e.op, args, e.type)
      v = _emit_const(block, rebuilt, "pr")
      val_memo[id(e)] = v
      return v
    return e

  def rec(e: ir.Expr) -> ir.Expr | None:
    if isinstance(e, (ir.Const, ir.Null)) or not is_float(e):
      return None
    key = id(e)
    if key in memo:
      return memo[key]
    res: ir.Expr | None = None
    if isinstance(e, ssa.Val):
      res = tangent_ssa(e)
    elif isinstance(e, TensorGet):
      res = tangent_get(e)
    elif isinstance(e, ir.Var):
      res = tangent_var(e)
    elif isinstance(e, ir.Cast):
      if is_float(e.arg):
        da = rec(e.arg)
        if da is not None:
          res = _cast_scalar(da, e.type)
    elif isinstance(e, ir.Prim):
      t = e.type
      assert isinstance(t, ScalarType)
      if e.op in _FLAT_OPS:
        res = None
      elif e.op == "select":
        c, a, b = e.args
        da = rec(a) if is_float(a) else None
        db = rec(b) if is_float(b) else None
        if da is not None or db is not None:
          z = ir.Const(0.0, t)
          res = ops.select(
            c, _cast_scalar(da, t) if da is not None else z, _cast_scalar(db, t) if db is not None else z
          )
      elif e.op in ("min", "max"):
        a, b = e.args
        da = rec(a) if is_float(a) else None
        db = rec(b) if is_float(b) else None
        if da is not None or db is not None:
          first = ops.cmp("le" if e.op == "min" else "ge", a, b)
          z = ir.Const(0.0, t)
          res = ops.select(
            first,
            _cast_scalar(da, t) if da is not None else z,
            _cast_scalar(db, t) if db is not None else z,
          )
      else:
        tangs = [rec(a) if is_float(a) else None for a in e.args]
        if any(dt is not None for dt in tangs):
          r = eval_once(e) if e.op in _USES_RESULT else e
          parts = _ssa_partials(e, r)
          singular = e.op in _SINGULAR_PARTIAL_OPS
          terms: list[ir.Expr] = []
          for p, dt in zip(parts, tangs):
            if p is None or dt is None:
              continue
            p = _unshare_expr_dag(block, p)
            terms.append(_guarded_mul(dt, p, t, singular))
          if terms:
            acc = terms[0]
            for tm in terms[1:]:
              acc = _fop("add", t, acc, tm)
            res = _emit_const(block, acc, "dt") if len(terms) > 1 else acc
    memo[key] = res
    return res

  return rec(root)


def backprop_ssa(
  root: ir.Expr,
  seed: ir.Expr,
  block: list[ssa.Stmt],
  on_ssa: Callable[[ssa.Val, ir.Expr], None],
  on_var: Callable[[ir.Var, ir.Expr], None],
  on_get: Callable[[TensorGet, ir.Expr], None],
  bound: ir.Expr | None = None,
) -> None:
  """Reverse-mode scalar backpropagation of SSA expression DAG ``root`` from ``seed``."""
  if isinstance(root, (ir.Const, ir.Null)) or not is_float(root):
    return
  # Fast path for direct leaf roots (common case: ssa.Val / TensorGet / ir.Var)
  if isinstance(root, ssa.Val):
    on_ssa(root, _cast_scalar(seed, root.dtype))
    return
  if isinstance(root, TensorGet):
    on_get(root, _cast_scalar(seed, root.tensor.dtype))
    return
  if isinstance(root, ir.Var):
    on_var(root, _cast_scalar(seed, root.type))
    return

  # 1. Topological post-order walk over the float Prim/Cast expression DAG so
  #    shared sub-expressions are differentiated once (O(|V| + |E|)) rather than
  #    re-traversed exponentially.
  postorder: list[ir.Expr] = []
  visited: set[int] = set()
  in_cond: set[int] = set()

  def _dfs(n: ir.Expr, cond: bool) -> None:
    nid = id(n)
    if cond:
      in_cond.add(nid)
    if nid in visited:
      return
    visited.add(nid)
    if isinstance(n, ir.Cast):
      if is_float(n.arg):
        _dfs(n.arg, cond)
      postorder.append(n)
    elif isinstance(n, ir.Prim):
      if n.op not in _FLAT_OPS:
        if n.op == "select":
          if is_float(n.args[1]):
            _dfs(n.args[1], True)
          if is_float(n.args[2]):
            _dfs(n.args[2], True)
        else:
          for a in n.args:
            if is_float(a):
              _dfs(a, cond)
      postorder.append(n)
    elif isinstance(n, (ssa.Val, TensorGet, ir.Var)):
      postorder.append(n)

  _dfs(root, False)

  val_memo: dict[int, ir.Expr] = {}
  if bound is not None:
    val_memo[id(root)] = bound

  def eval_once(e: ir.Expr) -> ir.Expr:
    hit = val_memo.get(id(e))
    if hit is not None:
      return hit
    if isinstance(e, ir.Prim):
      args = tuple(eval_once(a) if isinstance(a, ir.Prim) and a.op in _USES_RESULT else a for a in e.args)
      rebuilt = e if all(x is y for x, y in zip(args, e.args)) else ir.Prim(e.op, args, e.type)
      v = _emit_const(block, rebuilt, "br")
      val_memo[id(e)] = v
      return v
    return e

  # 2. Reverse-topological adjoint sweep with let-binding on merges & multi-arg nodes
  #    so expression trees never grow beyond constant depth.
  node_adj: dict[int, ir.Expr] = {id(root): seed}

  def _accum(target: ir.Expr, contrib: ir.Expr) -> None:
    if isinstance(target, (ir.Const, ir.Null)) or not is_float(target):
      return
    tid = id(target)
    t = (
      target.dtype
      if isinstance(target, ssa.Val)
      else (target.tensor.dtype if isinstance(target, TensorGet) else target.type)
    )
    assert isinstance(t, ScalarType)
    c = _cast_scalar(contrib, t)
    prev = node_adj.get(tid)
    if prev is None:
      if isinstance(target, ir.Prim) and isinstance(c, ir.Prim):
        node_adj[tid] = _emit_const(block, c, "adj")
      else:
        node_adj[tid] = c
    else:
      node_adj[tid] = _emit_const(block, _fop("add", t, prev, c), "adj")

  for e in reversed(postorder):
    adj = node_adj.get(id(e))
    if adj is None:
      continue
    if isinstance(e, ssa.Val):
      on_ssa(e, _cast_scalar(adj, e.dtype))
    elif isinstance(e, TensorGet):
      on_get(e, _cast_scalar(adj, e.tensor.dtype))
    elif isinstance(e, ir.Var):
      on_var(e, _cast_scalar(adj, e.type))
    elif isinstance(e, ir.Cast):
      if is_float(e.arg):
        _accum(e.arg, _cast_scalar(adj, e.arg.type))
    elif isinstance(e, ir.Prim):
      t = e.type
      assert isinstance(t, ScalarType)
      if e.op in _FLAT_OPS:
        continue
      if e.op == "select":
        c, a, b = e.args
        z = ir.Const(0.0, t)
        adj_v = _emit_const(block, _cast_scalar(adj, t), "adj")
        _accum(a, ops.select(c, adj_v, z))
        _accum(b, ops.select(c, z, adj_v))
        continue
      if e.op in ("min", "max"):
        a, b = e.args
        first = ops.cmp("le" if e.op == "min" else "ge", a, b)
        z = ir.Const(0.0, t)
        adj_v = _emit_const(block, _cast_scalar(adj, t), "adj")
        _accum(a, ops.select(first, adj_v, z))
        _accum(b, ops.select(first, z, adj_v))
        continue
      r = eval_once(e) if e.op in _USES_RESULT else e
      p_args = tuple(
        eval_once(a) if (isinstance(a, ir.Prim) and a.op in _USES_RESULT and id(a) not in in_cond) else a
        for a in e.args
      )
      e_for_partials = e if all(x is y for x, y in zip(p_args, e.args)) else ir.Prim(e.op, p_args, e.type)
      parts = _ssa_partials(e_for_partials, r)
      singular = e.op in _SINGULAR_PARTIAL_OPS
      safe_tgets = {id(a) for a in e.args if isinstance(a, TensorGet)} if id(e) not in in_cond else set()
      if sum(1 for p in parts if p is not None) > 1:
        adj = _emit_const(block, _cast_scalar(adj, t), "adj")
      for arg, p in zip(e.args, parts):
        if p is None or not is_float(arg) or isinstance(arg, ir.Const):
          continue
        p = _unshare_expr_dag(block, p, safe_tgets=safe_tgets)
        contrib = _guarded_mul(adj, p, t, singular)
        _accum(arg, _cast_scalar(contrib, arg.type))


# ---------------------------------------------------------------------------
# General Structural Rematerialization Policy (Zero Domain-Specific Matchers)
# ---------------------------------------------------------------------------


def _dim_key(d: ir.Expr) -> tuple:
  """Canonical structural key for a dimension expression (for axis multiset comparison)."""
  if isinstance(d, ir.Const):
    return ("const", int(d.value))
  if isinstance(d, ir.Var):
    return ("var", d.uid)
  if isinstance(d, ssa.Val):
    return ("ssa", d.uid)
  if isinstance(d, ir.Prim):
    return ("prim", d.op, tuple(_dim_key(a) for a in d.args))
  return ("other", repr(d))


def _is_pure_map_for_remat(s: ssa.Map) -> bool:
  """Return True if ``s`` is a pure ``ssa.Map`` eligible for rematerialization."""
  for sub in walk_ssa_stmts(s.body):
    if not isinstance(sub, (ssa.Const, ssa.Reduce, ssa.Map, ssa.If, ssa.Check)):
      return False
  return True


def _collect_external_tensor_reads(s: ssa.Stmt) -> list[ssa.Val]:
  """Collect distinct external tensor ``ssa.Val``s read by ``TensorGet`` inside ``s``."""
  internal_defs = {v.uid for sub in walk_ssa_stmts([s]) for v in ssa_stmt_defs(sub)}
  seen: set[int] = set()
  out: list[ssa.Val] = []
  for sub in walk_ssa_stmts([s]):
    for e in ssa_stmt_reads(sub):
      for node in walk_ssa_expr(e):
        if isinstance(node, TensorGet):
          tv = node.tensor
          if tv.uid not in internal_defs and tv.uid not in seen:
            seen.add(tv.uid)
            out.append(tv)
  return out


def _shape_numel_const(shape: tuple[ir.Expr, ...]) -> int | None:
  prod = 1
  for d in shape:
    c = _const_int(d)
    if c is None:
      return None
    prod *= c
  return prod


def _axis_multiset(shape: tuple[ir.Expr, ...]) -> Counter[tuple]:
  """Multiset of non-unit dimension keys of ``shape``."""
  c: Counter[tuple] = Counter()
  for d in shape:
    ci = _const_int(d)
    if ci == 1:
      continue
    c[_dim_key(d)] += 1
  return c


def _multiset_covers(big: Counter[tuple], small: Counter[tuple]) -> bool:
  """Return True iff every key in ``small`` appears at least as many times in ``big``."""
  return all(big.get(k, 0) >= cnt for k, cnt in small.items())


def select_rematerializable_maps(
  ssa_fn: ssa.Function,
  wrt: Sequence[int | ssa.Val] | None = None,
) -> set[int]:
  """Select pure ``ssa.Map`` output tensors that should be rematerialized in VJP
  rather than saved as primal residuals.

  **Purely structural size/axis-dominance rule (zero domain-specific matchers):**
  For each top-level pure ``ssa.Map`` producing a non-output tensor ``T`` from
  effective residual producer tensors ``P`` (transitively resolving through
  already-rematerializable ``ssa.Map`` producers):

  1. If all dimensions of ``T`` and every ``p in P`` are constant integers:
     mark ``T`` rematerializable iff ``numel(T) > sum(numel(p) for p in P)``.
  2. If any dimension is symbolic:
     mark ``T`` rematerializable iff ``T`` is a strict outer-product / pairwise
     expansion over its producers — i.e., ``P`` is empty (pure coordinate tensor),
     OR ``rank(T) >= 2`` and no single producer ``p in P`` covers ``T``'s axis
     multiset (e.g., ``S: (M, N)`` from ``Q: (M, D), K: (N, D)`` or ``S: (N, N)``
     from ``Q: (N, D), K: (N, D)`` or ``B: (M, N)`` from ``a: (M,), b: (N,)``).

  Compact summaries (like ``m: (M,), l: (M,)`` whose axis multiset ``{M: 1}`` is
  covered by ``Q: (M, D)``) and same-shape/output tensors (like ``O: (M, D)``)
  are NEVER marked rematerializable and are saved as compact residuals.
  """
  fn = _normalize_ssa_for_ad(ssa_fn)
  _ = _resolve_wrt(fn, wrt)  # validate wrt

  # Function outputs are returned to the caller anyway; never mark them rematerializable
  result_uids: set[int] = set()
  for r in fn.results:
    if isinstance(r, ssa.Val):
      result_uids.add(r.uid)

  # Canonicalize symbolic dimensions using proven top-level ssa.Check(eq(a, b)) equalities
  # and top-level ssa.Const scalar definitions (e.g. reshape dim_206 = B * T).
  dim_parent: dict[tuple, tuple] = {}
  const_defs_r: dict[int, ir.Expr] = {}
  for s in fn.body:
    if isinstance(s, ssa.Const):
      const_defs_r[s.result.uid] = s.value
      if s.ir_var is not None:
        const_defs_r[s.ir_var.uid] = s.value

  def _dfind(k: tuple) -> tuple:
    while dim_parent.get(k, k) != k:
      dim_parent[k] = dim_parent.get(dim_parent[k], dim_parent[k])
      k = dim_parent[k]
    return k

  def _expand_dim_factors(d: ir.Expr, depth: int = 0) -> list[ir.Expr]:
    if depth > 8:
      return [d]
    if isinstance(d, (ssa.Val, ir.Var)) and d.uid in const_defs_r:
      return _expand_dim_factors(const_defs_r[d.uid], depth + 1)
    if isinstance(d, ir.Prim) and d.op == "mul" and len(d.args) == 2:
      return _expand_dim_factors(d.args[0], depth + 1) + _expand_dim_factors(d.args[1], depth + 1)
    return [d]

  for s in fn.body:
    if isinstance(s, ssa.Check) and isinstance(s.cond, ir.Prim) and s.cond.op == "eq" and len(s.cond.args) == 2:
      ka, kb = _dfind(_dim_key(s.cond.args[0])), _dfind(_dim_key(s.cond.args[1]))
      if ka != kb:
        dim_parent[kb] = ka

  def _canon_axis_multiset(shape: tuple[ir.Expr, ...]) -> Counter[tuple]:
    c: Counter[tuple] = Counter()
    for d in shape:
      for fac in _expand_dim_factors(d):
        if _const_int(fac) == 1:
          continue
        c[_dfind(_dim_key(fac))] += 1
    return c

  # Build map of direct consumers for each top-level tensor value so we can avoid
  # rematerializing 2D hidden activations (e.g. Q/K/V projections or MLP fc1 -> gelu -> fc2)
  # that feed another contraction without any standalone reduction (softmax/LSE/CCE).
  direct_consumers: dict[int, list[ssa.Stmt]] = {}
  map_by_res: dict[int, ssa.Map] = {}
  for s in fn.body:
    if isinstance(s, ssa.Map):
      for r in s.results:
        map_by_res[r.uid] = s
    for r_t in _collect_external_tensor_reads(s):
      direct_consumers.setdefault(r_t.uid, []).append(s)

  def _eval_sample_dim(d: ir.Expr, depth: int = 0) -> int | None:
    if depth > 8:
      return None
    ci = _const_int(d)
    if ci is not None:
      return ci
    if isinstance(d, (ssa.Val, ir.Var)):
      if d.uid in fn.dim_samples:
        return int(fn.dim_samples[d.uid])
      if d.uid in const_defs_r:
        return _eval_sample_dim(const_defs_r[d.uid], depth + 1)
      # Check union-find equivalents
      root = _dfind(_dim_key(d))
      for k_uid, sv in fn.dim_samples.items():
        if _dfind(("v", k_uid)) == root:
          return int(sv)
      return None
    if isinstance(d, ir.Prim) and len(d.args) == 2:
      la = _eval_sample_dim(d.args[0], depth + 1)
      rb = _eval_sample_dim(d.args[1], depth + 1)
      if la is None or rb is None:
        return None
      if d.op == "mul":
        return la * rb
      if d.op == "add":
        return la + rb
      if d.op == "sub":
        return la - rb
      if d.op == "floordiv" and rb != 0:
        return la // rb
      if d.op == "max":
        return max(la, rb)
      if d.op == "min":
        return min(la, rb)
    return None

  def _sample_numel(shape: tuple[ir.Expr, ...]) -> int | None:
    acc = 1
    for d in shape:
      v = _eval_sample_dim(d)
      if v is None or v < 0:
        return None
      acc *= v
    return acc

  def _feeds_contraction_without_row_reduction(res_uid: int) -> bool:
    """Return True if ``res_uid`` (following pure elementwise Map chains) feeds another
    contraction (``Map`` with inner ``Reduce`` over a matrix operand) and does NOT feed
    any standalone non-matmul row reduction (such as softmax max/sum or CCE LSE)."""
    seen: set[int] = set()
    queue = [res_uid]
    saw_contraction = False
    while queue:
      cur = queue.pop()
      if cur in seen:
        continue
      seen.add(cur)
      for cons in direct_consumers.get(cur, ()):
        if isinstance(cons, ssa.Reduce):
          return False
        if isinstance(cons, ssa.Map):
          has_inner_red = any(isinstance(sub, ssa.Reduce) for sub in cons.body)
          if has_inner_red:
            # Distinguish a standalone row reduction (reads only 1 tensor or 1 tensor + bias
            # without contracting against another matrix) from a downstream matmul/attention
            # contraction (reads a 2nd multi-dim tensor along the reduction axis).
            c_reads = _collect_external_tensor_reads(cons)
            other_nd = [p for p in c_reads if p.uid != cur and isinstance(p.ty, TensorType) and len(p.ty.shape) >= 2]
            if other_nd:
              saw_contraction = True
            else:
              return False
          else:
            for cr in cons.results:
              queue.append(cr.uid)
    return saw_contraction

  def _feeds_lse_or_exp_reduction(res_uid: int) -> bool:
    """Return True if ``res_uid`` (through pure elementwise maps) feeds a ``max`` / ``online_lse``
    or ``exp`` reduction (e.g. softmax / CCE / pairwise LSE), which benefits from rematerialization
    even on tiny unit-test shapes like 3x4."""
    seen: set[int] = set()
    queue = [res_uid]
    while queue:
      cur = queue.pop()
      if cur in seen:
        continue
      seen.add(cur)
      for cons in direct_consumers.get(cur, ()):
        if isinstance(cons, ssa.Reduce):
          if any(f.op in ("max", "min", "online_lse") for f in cons.folds):
            return True
          if any(isinstance(n, ir.Prim) and n.op == "exp" for e in ssa_stmt_reads(cons) for n in walk_ssa_expr(e)):
            return True
        elif isinstance(cons, ssa.Map):
          reds = [sub for sub in cons.body if isinstance(sub, ssa.Reduce)]
          if reds:
            for rsub in reds:
              if any(f.op in ("max", "min", "online_lse") for f in rsub.folds):
                return True
              if any(isinstance(n, ir.Prim) and n.op == "exp" for e in ssa_stmt_reads(rsub) for n in walk_ssa_expr(e)):
                return True
          else:
            for cr in cons.results:
              queue.append(cr.uid)
    return False

  # Map ssa.Val.uid -> defining top-level ssa.Map (if pure)
  remat_uids: set[int] = set()
  effective_producers: dict[int, list[ssa.Val]] = {}

  def _has_indirect_gather(map_stmt: ssa.Map) -> bool:
    local_tget_vals: set[int] = set()
    for sub in walk_ssa_stmts([map_stmt]):
      if isinstance(sub, ssa.Const):
        if any(
          isinstance(n, TensorGet) or (isinstance(n, ssa.Val) and n.uid in local_tget_vals)
          for n in walk_ssa_expr(sub.value)
        ):
          local_tget_vals.add(sub.result.uid)
    for sub in walk_ssa_stmts([map_stmt]):
      for e in ssa_stmt_reads(sub):
        for n in walk_ssa_expr(e):
          if isinstance(n, TensorGet):
            for c in n.coords:
              if any(
                isinstance(cn, TensorGet) or (isinstance(cn, ssa.Val) and cn.uid in local_tget_vals)
                for cn in walk_ssa_expr(c)
              ):
                return True
    return False

  for s in fn.body:
    if not isinstance(s, ssa.Map) or not _is_pure_map_for_remat(s):
      continue
    if _has_indirect_gather(s):
      # Embedding / fancy gather produces a source activation tensor (e.g. wte[tok]: (B, T, C)),
      # NOT a pairwise outer-product expansion; never rematerialize or transitively resolve past it!
      continue
    direct_prods = _collect_external_tensor_reads(s)
    if any(isinstance(sub, ssa.Reduce) for sub in s.body) and any(p.uid in remat_uids for p in direct_prods):
      # Contraction output over an already-rematerialized ephemeral tensor (e.g. O = P @ V):
      # save compact O instead of recomputing P and P @ V again in backward!
      continue
    # Resolve through any already-rematerializable producers so chained (M, N)
    # maps (e.g. S_raw -> S_cap -> P) compare against their compact base inputs!
    eff_map: dict[int, ssa.Val] = {}
    for p in direct_prods:
      if p.uid in remat_uids and p.uid in effective_producers:
        for bp in effective_producers[p.uid]:
          eff_map[bp.uid] = bp
      else:
        eff_map[p.uid] = p
    eff_prods = list(eff_map.values())

    for res in s.results:
      if not res.is_tensor or res.uid in result_uids:
        continue
      assert isinstance(res.ty, TensorType)
      t_shape = res.ty.shape
      if len(t_shape) == 0:
        continue

      # Criterion 1: Exact concrete element counts when all shapes are constant ints
      t_numel = _shape_numel_const(t_shape)
      prod_numels = [_shape_numel_const(p.ty.shape) for p in eff_prods if isinstance(p.ty, TensorType)]
      if t_numel is not None and all(n is not None for n in prod_numels):
        prod_total = sum(n for n in prod_numels if n is not None)
        if t_numel > prod_total:
          remat_uids.add(res.uid)
          effective_producers[res.uid] = eff_prods
        continue

      # Criterion 2: Symbolic outer-product / axis-multiset expansion
      if not eff_prods:
        # Pure coordinate-generated tensor (e.g. ALiBi / causal bias matrix)
        remat_uids.add(res.uid)
        effective_producers[res.uid] = []
        continue

      # A pure 1-to-1 unary reshape/transpose/elementwise map over a single non-remat
      # producer (single TensorGet, no inner Reduce) is never a quadratic expansion.
      if (
        len(direct_prods) == 1
        and direct_prods[0].uid not in remat_uids
        and not any(isinstance(sub, ssa.Reduce) for sub in s.body)
      ):
        tget_cnt = sum(
          1
          for sub in walk_ssa_stmts([s])
          for e in ssa_stmt_reads(sub)
          for n in walk_ssa_expr(e)
          if isinstance(n, TensorGet)
        )
        if tget_cnt <= 1:
          continue

      # Never rematerialize a tensor whose sample size does not strictly exceed its producers
      # (e.g. same-size linear projections Q/K/V = X @ W_q, mlp_fc2 = gelu @ W2, or reshapes),
      # unless it feeds an exp/max/online_lse row reduction (softmax / CCE / pairwise LSE).
      t_snum = _sample_numel(t_shape)
      prod_snum_total: int | None = None
      if t_snum is not None:
        p_snums = [_sample_numel(p.ty.shape) for p in eff_prods if isinstance(p.ty, TensorType)]
        if p_snums and all(n is not None for n in p_snums):
          prod_snum_total = sum(n for n in p_snums if n is not None)
          if t_snum <= prod_snum_total and not _feeds_lse_or_exp_reduction(res.uid):
            continue

      # Never rematerialize a moderate 2D contraction (e.g. MLP hidden layer fc1 = X @ W1, <= 4x inputs)
      # whose downstream chain feeds another contraction (fc2 = gelu(fc1) @ W2) with no standalone row
      # reduction: saving fc1 preserves BLAS/cuBLAS/WMMA GEMMs and avoids O(C) redundant recomputation,
      # while genuinely quadratic pairwise matrices (e.g. 16384x16384 RBF = 256x inputs) still remat!
      if (
        len(t_shape) == 2
        and any(isinstance(sub, ssa.Reduce) for sub in s.body)
        and not any(
          isinstance(n, ir.Prim) and n.op in ("exp", "log", "sqrt", "pow", "tanh", "sin", "cos")
          for sub in walk_ssa_stmts([s])
          for e in ssa_stmt_reads(sub)
          for n in walk_ssa_expr(e)
        )
        and (t_snum is None or prod_snum_total is None or t_snum <= 8 * prod_snum_total)
        and _feeds_contraction_without_row_reduction(res.uid)
      ):
        continue

      t_axes = _canon_axis_multiset(t_shape)
      if sum(t_axes.values()) < 2:
        # 1D compact summary tensor (e.g. m: (M,), l: (M,)) -> save as residual!
        continue
      covered_by_single_producer = any(
        isinstance(p.ty, TensorType) and _multiset_covers(_canon_axis_multiset(p.ty.shape), t_axes) for p in eff_prods
      )
      if not covered_by_single_producer:
        remat_uids.add(res.uid)
        effective_producers[res.uid] = eff_prods

  return remat_uids


# ---------------------------------------------------------------------------
# Forward-Mode AD: ssa_jvp
# ---------------------------------------------------------------------------


class _JVPBuilder:
  """Structural forward-mode AD transformer over 5-op SSA IR."""

  def __init__(self, fn: ssa.Function, wrt_indices: list[int], name: str) -> None:
    self.fn = fn
    self.wrt_indices = wrt_indices
    self.name = name
    # Primal ssa.Val.uid -> tangent ssa.Val (tensor or scalar)
    self.tang_ssa: dict[int, ssa.Val] = {}
    # Primal ir.Var.uid -> tangent ir.Expr (for recur predecessors / fold vars)
    self.tang_var: dict[int, ir.Expr] = {}
    self.params: list[ssa.Val | ir.Var | ir.ArrayParam] = []
    self.tangent_params: list[ssa.Val] = []
    self.out_subfunctions: list[ir.Function | ssa.Function] = []
    self._jvp_sub_cache: dict[tuple[int, tuple[int, ...]], int] = {}
    self._inert_sub_cache: dict[int, int] = {}

  def _lookup_ssa(self, v: ssa.Val) -> ir.Expr | None:
    return self.tang_ssa.get(v.uid)

  def _lookup_var(self, v: ir.Var) -> ir.Expr | None:
    return self.tang_var.get(v.uid)

  def _lookup_get(self, g: TensorGet) -> ir.Expr | None:
    dt = self.tang_ssa.get(g.tensor.uid)
    if dt is None:
      return None
    return TensorGet(dt, g.coords)

  def _push_expr(self, e: ir.Expr, blk: list[ssa.Stmt], bound: ir.Expr | None = None) -> ir.Expr | None:
    return pushforward_ssa(e, blk, self._lookup_ssa, self._lookup_var, self._lookup_get, bound=bound)

  def _jvp_block(self, stmts: list[ssa.Stmt], out: list[ssa.Stmt]) -> None:
    for s in stmts:
      self._jvp_stmt(s, out)

  def _jvp_stmt(self, s: ssa.Stmt, out: list[ssa.Stmt]) -> None:
    if isinstance(s, ssa.Const):
      out.append(s)
      if _is_float_val(s.result):
        dt = self._push_expr(s.value, out, bound=s.result)
        if dt is not None:
          dv = ssa.Val(f"d_{s.result.name}", s.result.dtype)
          out.append(ssa.Const(dv, _cast_scalar(dt, s.result.dtype)))
          self.tang_ssa[s.result.uid] = dv
      return

    if isinstance(s, ssa.LiteralTensor):
      out.append(s)
      if _is_float_val(s.result) and s.fill_value is not None:
        dt = self._push_expr(s.fill_value, out)
        if dt is not None:
          assert isinstance(s.result.ty, TensorType)
          dv = ssa.Val(f"d_{s.result.name}", s.result.ty)
          out.append(ssa.LiteralTensor(dv, fill_value=_cast_scalar(dt, s.result.dtype)))
          self.tang_ssa[s.result.uid] = dv
      return

    if isinstance(s, ssa.Check):
      out.append(s)
      return

    if isinstance(s, SliceView):
      out.append(s)
      db = self.tang_ssa.get(s.base.uid)
      if db is not None:
        assert isinstance(s.result.ty, TensorType)
        dr = ssa.Val(f"d_{s.result.name}", s.result.ty)
        out.append(SliceView(dr, db, s.starts, s.stops, s.steps, view_of=db))
        self.tang_ssa[s.result.uid] = dr
      return

    if isinstance(s, SetItem):
      out.append(s)
      db = self.tang_ssa.get(s.base.uid)
      dv = self._push_expr(s.value, out) if _is_float_val(s.result) else None
      if db is not None or dv is not None:
        assert isinstance(s.result.ty, TensorType)
        if db is None:
          assert isinstance(s.base.ty, TensorType)
          db = _emit_zero_tensor(out, s.base.ty, f"dz_{s.base.name}")
        d_val_e = _cast_scalar(dv, s.result.dtype) if dv is not None else _zero_const(s.result.dtype)
        dr = ssa.Val(f"d_{s.result.name}", s.result.ty)
        out.append(SetItem(dr, db, s.coords, d_val_e))
        self.tang_ssa[s.result.uid] = dr
      return

    if isinstance(s, SetSlice):
      out.append(s)
      db = self.tang_ssa.get(s.base.uid)
      if isinstance(s.value, ssa.Val) and s.value.is_tensor:
        dv_val: ssa.Val | ir.Expr | None = self.tang_ssa.get(s.value.uid)
      else:
        dv_val = self._push_expr(s.value, out) if _is_float_val(s.result) else None
      if db is not None or dv_val is not None:
        assert isinstance(s.result.ty, TensorType)
        if db is None:
          assert isinstance(s.base.ty, TensorType)
          db = _emit_zero_tensor(out, s.base.ty, f"dz_{s.base.name}")
        if dv_val is None:
          dv_val = _zero_const(s.result.dtype)
        dr = ssa.Val(f"d_{s.result.name}", s.result.ty)
        out.append(SetSlice(dr, db, s.starts, s.stops, s.steps, dv_val))
        self.tang_ssa[s.result.uid] = dr
      return

    if isinstance(s, ssa.Map):
      self._jvp_map(s, out)
      return

    if isinstance(s, ssa.Reduce):
      self._jvp_reduce(s, out)
      return

    if isinstance(s, ssa.Recur):
      self._jvp_recur(s, out)
      return

    if isinstance(s, ssa.Expand):
      self._jvp_expand(s, out)
      return

    if isinstance(s, ssa.Scatter):
      self._jvp_scatter(s, out)
      return

    if isinstance(s, ssa.If):
      self._jvp_if(s, out)
      return

    if isinstance(s, ssa.StopGrad):
      out.append(s)
      return

    if isinstance(s, ssa.Checkpoint):
      saved_ssa = dict(self.tang_ssa)
      jbody: list[ssa.Stmt] = []
      self._jvp_block(s.body, jbody)
      new_res: list[ssa.Val] = list(s.results)
      new_y: list[ssa.Val | ir.Expr] = list(s.yields)
      added: list[tuple[ssa.Val, ssa.Val]] = []
      for r, y in zip(s.results, s.yields):
        if not _is_float_val(r):
          continue
        if r.is_tensor:
          assert isinstance(y, ssa.Val)
          dt = self.tang_ssa.get(y.uid)
          if dt is not None:
            dr = ssa.Val(f"d_{r.name}", r.ty)
            new_res.append(dr)
            new_y.append(dt)
            added.append((r, dr))
        else:
          dt_e = self._push_expr(y, jbody)
          if dt_e is not None:
            dr = ssa.Val(f"d_{r.name}", r.ty)
            new_res.append(dr)
            new_y.append(_cast_scalar(dt_e, r.dtype))
            added.append((r, dr))
      self.tang_ssa = saved_ssa
      for r, dr in added:
        self.tang_ssa[r.uid] = dr
      out.append(ssa.Checkpoint(jbody, tuple(new_res), tuple(new_y)))
      return

    if isinstance(s, ssa.CustomAD):
      self._jvp_custom_ad(s, out)
      return

    if isinstance(s, ssa.CallSub):
      self._jvp_callsub(s, out)
      return

    if isinstance(s, ssa.ForRange):
      self._jvp_for_range(s, out)
      return

    if isinstance(s, ssa.While):
      self._jvp_while(s, out)
      return

    raise UnsupportedError(f"ssa_jvp does not support {type(s).__name__}")

  def _append_sub_with_nested(self, sub: ssa.Function) -> int:
    """Append ``sub`` (and any nested modular subfunctions it calls) into ``self.out_subfunctions``."""
    if not sub.subfunctions:
      idx = len(self.out_subfunctions)
      self.out_subfunctions.append(sub)
      return idx
    nested_map: dict[int, int] = {}
    for ni, nsub in enumerate(sub.subfunctions):
      if isinstance(nsub, ssa.Function):
        nested_map[ni] = self._append_sub_with_nested(nsub)
      else:
        nested_map[ni] = len(self.out_subfunctions)
        self.out_subfunctions.append(nsub)
    for st in walk_ssa_stmts(sub.body):
      if isinstance(st, ssa.CallSub):
        st.sub_idx = nested_map[st.sub_idx]
    sub.subfunctions = []
    idx = len(self.out_subfunctions)
    self.out_subfunctions.append(sub)
    return idx

  def _jvp_callsub(self, s: ssa.CallSub, out: list[ssa.Stmt]) -> None:
    """Differentiate a modular ``ssa.CallSub`` ONCE per ``(sub_idx, active_wrt_mask)``."""
    if not (0 <= s.sub_idx < len(self.fn.subfunctions)):
      raise UnsupportedError(f"ssa_jvp: invalid CallSub index {s.sub_idx}")
    sub_fn = self.fn.subfunctions[s.sub_idx]
    if not isinstance(sub_fn, ssa.Function):
      raise UnsupportedError("ssa_jvp does not support non-SSA CallSub")

    tang_args: list[ssa.Val | None] = []
    wrt_sub: list[int] = []
    for pi, (p, a) in enumerate(zip(sub_fn.params, s.args)):
      if not (isinstance(p, ssa.Val) and _is_float_val(p)):
        tang_args.append(None)
        continue
      if isinstance(a, ssa.Val) and a.is_tensor:
        dt = self.tang_ssa.get(a.uid)
        if dt is not None:
          tang_args.append(dt)
          wrt_sub.append(pi)
        else:
          tang_args.append(None)
      else:
        dt_e = self._push_expr(a, out)
        if dt_e is not None:
          if isinstance(dt_e, ssa.Val):
            dt_v = dt_e
          else:
            dt_v = ssa.Val(f"dt_{p.name}", p.dtype)
            out.append(ssa.Const(dt_v, _cast_scalar(dt_e, p.dtype)))
          tang_args.append(dt_v)
          wrt_sub.append(pi)
        else:
          tang_args.append(None)

    wrt_key = tuple(wrt_sub)
    if not wrt_key:
      # No active tangent inputs: keep primal CallSub targeting a cloned/registered copy of sub_fn.
      if s.sub_idx not in self._inert_sub_cache:
        self._inert_sub_cache[s.sub_idx] = self._append_sub_with_nested(sub_fn)
      out.append(ssa.CallSub(self._inert_sub_cache[s.sub_idx], s.args, s.outs, s.slot_base))
      return

    cache_key = (s.sub_idx, wrt_key)
    jvp_sub_idx = self._jvp_sub_cache.get(cache_key)
    if jvp_sub_idx is None:
      sub_jvp = ssa_jvp(sub_fn, wrt=wrt_key, name=f"{sub_fn.name}_jvp")
      # Ensure every result of sub_jvp is a ssa.Val
      fixed_results: list[ssa.Val] = []
      for rk, r in enumerate(sub_jvp.results):
        if isinstance(r, ssa.Val):
          fixed_results.append(r)
        elif isinstance(r, ir.Expr):
          rv = ssa.Val(f"jr{rk}", r.type.strong)
          sub_jvp.body.append(ssa.Const(rv, r))
          fixed_results.append(rv)
        else:
          raise UnsupportedError(f"ssa_jvp CallSub result type {type(r).__name__}")
      sub_jvp.results = fixed_results  # type: ignore[assignment]
      jvp_sub_idx = self._append_sub_with_nested(sub_jvp)
      self._jvp_sub_cache[cache_key] = jvp_sub_idx

    jvp_call_args = (*s.args, *(tang_args[i] for i in wrt_key))
    out_tang_vals: list[ssa.Val] = []
    for o in s.outs:
      dt_o = ssa.Val(f"d_{o.name}", o.ty)
      out_tang_vals.append(dt_o)
      if _is_float_val(o):
        self.tang_ssa[o.uid] = dt_o
    out.append(ssa.CallSub(jvp_sub_idx, jvp_call_args, (*s.outs, *out_tang_vals), s.slot_base))  # type: ignore[arg-type]

  def _jvp_custom_ad(self, s: ssa.CustomAD, out: list[ssa.Stmt]) -> None:
    if not any(_is_float_val(o) for o in (*s.outputs, *s.residuals)):
      out.append(s)
      return
    if s.jvp_rule is not None and not any(_is_float_val(r) for r in s.residuals):
      has_active = False
      for inp in s.inputs:
        if isinstance(inp, ssa.Val) and inp.is_tensor:
          if inp.uid in self.tang_ssa:
            has_active = True
            break
        elif isinstance(inp, ir.Expr) and is_float(inp):
          if self._push_expr(inp, []) is not None:
            has_active = True
            break
      if has_active:
        s.jvp_rule(self, s, out)
        return
    # No custom JVP rule (or residual tangents needed for higher-order AD): differentiate primal_body normally
    saved_ssa = dict(self.tang_ssa)
    jbody: list[ssa.Stmt] = []
    self._jvp_block(s.primal_body, jbody)
    new_outs: list[ssa.Val] = list(s.outputs)
    new_yields: list[ssa.Val | ir.Expr] = list(s.primal_yields)
    added: list[tuple[ssa.Val, ssa.Val]] = []
    for o, y in (*zip(s.outputs, s.primal_yields), *zip(s.residuals, s.residual_yields)):
      if not _is_float_val(o):
        continue
      if o.is_tensor:
        assert isinstance(y, ssa.Val)
        dt = self.tang_ssa.get(y.uid)
        if dt is not None:
          do = ssa.Val(f"d_{o.name}", o.ty)
          new_outs.append(do)
          new_yields.append(dt)
          added.append((o, do))
      else:
        dt_e = self._push_expr(y, jbody)
        if dt_e is not None:
          do = ssa.Val(f"d_{o.name}", o.ty)
          new_outs.append(do)
          new_yields.append(_cast_scalar(dt_e, o.dtype))
          added.append((o, do))
    self.tang_ssa = saved_ssa
    for o, do in added:
      self.tang_ssa[o.uid] = do
    out.append(
      ssa.Checkpoint(
        body=jbody,
        results=(*new_outs, *s.residuals),
        yields=(*new_yields, *s.residual_yields),
      )
    )

  def _jvp_loop_carries(
    self,
    carries: tuple[ssa.LoopCarry, ...],
    body: list[ssa.Stmt],
    out: list[ssa.Stmt],
    *,
    is_while: bool = False,
  ) -> tuple[list[ssa.LoopCarry], list[ssa.Stmt], list[tuple[ssa.Val, ssa.Val]]]:
    """Differentiate a loop body and build coupled ``(primal_carries + tangent_carries)``."""
    saved_ssa = dict(self.tang_ssa)
    # Every float carry gets a companion tangent carry (initialized to tangent of init or zero)
    float_carries = [c for c in carries if _is_float_val(c.iter_arg)]
    if not float_carries:
      jbody: list[ssa.Stmt] = []
      self._jvp_block(body, jbody)
      self.tang_ssa = saved_ssa
      return list(carries), jbody, []

    tang_inits: list[ssa.Val | ir.Expr] = []
    tang_iters: list[ssa.Val] = []
    tang_results: list[ssa.Val] = []
    for c in float_carries:
      if c.iter_arg.is_tensor:
        assert isinstance(c.iter_arg.ty, TensorType) and isinstance(c.init, ssa.Val)
        ti = saved_ssa.get(c.init.uid)
        if ti is None:
          ti = _emit_zero_tensor(out, c.iter_arg.ty, f"dz_{c.iter_arg.name}")
      else:
        ti_e = self._push_expr(c.init, out)
        ti = _cast_scalar(ti_e, c.iter_arg.dtype) if ti_e is not None else _zero_const(c.iter_arg.dtype)
      d_iter = ssa.Val(f"d_{c.iter_arg.name}", c.iter_arg.ty)
      d_res = ssa.Val(f"d_{c.result.name}", c.result.ty)
      tang_inits.append(ti)
      tang_iters.append(d_iter)
      tang_results.append(d_res)
      self.tang_ssa[c.iter_arg.uid] = d_iter

    jbody = []
    self._jvp_block(body, jbody)
    new_carries: list[ssa.LoopCarry] = list(carries)
    added: list[tuple[ssa.Val, ssa.Val]] = []
    for c, ti, d_iter, d_res in zip(float_carries, tang_inits, tang_iters, tang_results):
      if c.iter_arg.is_tensor:
        assert isinstance(c.next_val, ssa.Val) and isinstance(c.iter_arg.ty, TensorType)
        d_next: ssa.Val | ir.Expr | None = self.tang_ssa.get(c.next_val.uid)
        if d_next is None:
          d_next = _emit_zero_tensor(jbody, c.iter_arg.ty, f"dz_{c.result.name}")
      else:
        dn_e = self._push_expr(c.next_val, jbody)
        d_next = _cast_scalar(dn_e, c.iter_arg.dtype) if dn_e is not None else _zero_const(c.iter_arg.dtype)
      new_carries.append(ssa.LoopCarry(ti, d_iter, d_next, d_res))
      added.append((c.result, d_res))

    self.tang_ssa = saved_ssa
    return new_carries, jbody, added

  def _jvp_for_range(self, s: ssa.ForRange, out: list[ssa.Stmt]) -> None:
    new_carries, jbody, added = self._jvp_loop_carries(s.carries, s.body, out)
    for r, dr in added:
      self.tang_ssa[r.uid] = dr
    out.append(ssa.ForRange(s.var, s.start, s.stop, s.step, jbody, s.simd, s.reduction, None, tuple(new_carries)))

  def _jvp_while(self, s: ssa.While, out: list[ssa.Stmt]) -> None:
    new_carries, jbody, added = self._jvp_loop_carries(s.carries, s.body, out, is_while=True)
    for r, dr in added:
      self.tang_ssa[r.uid] = dr
    out.append(ssa.While(jbody, None, s.cond, list(s.cond_body), tuple(new_carries)))

  def _jvp_if(self, s: ssa.If, out: list[ssa.Stmt]) -> None:
    saved_ssa = dict(self.tang_ssa)
    then_out: list[ssa.Stmt] = []
    self._jvp_block(s.then, then_out)
    then_tang = dict(self.tang_ssa)

    self.tang_ssa = dict(saved_ssa)
    else_out: list[ssa.Stmt] = []
    self._jvp_block(s.orelse, else_out)
    else_tang = dict(self.tang_ssa)

    self.tang_ssa = dict(saved_ssa)
    new_phis: list[ssa.Phi] = list(s.phis)
    for p in s.phis:
      if not _is_float_val(p.result):
        continue
      if p.result.is_tensor:
        assert isinstance(p.result.ty, TensorType)
        assert isinstance(p.then_val, ssa.Val) and isinstance(p.else_val, ssa.Val)
        dt_then_t = then_tang.get(p.then_val.uid)
        dt_else_t = else_tang.get(p.else_val.uid)
        if dt_then_t is not None or dt_else_t is not None:
          assert isinstance(p.then_val.ty, TensorType) and isinstance(p.else_val.ty, TensorType)
          if dt_then_t is None:
            dt_then_t = _emit_zero_tensor(then_out, p.then_val.ty, f"dz_{p.result.name}")
          if dt_else_t is None:
            dt_else_t = _emit_zero_tensor(else_out, p.else_val.ty, f"dz_{p.result.name}")
          dr = ssa.Val(f"d_{p.result.name}", p.result.ty)
          new_phis.append(ssa.Phi(dr, dt_then_t, dt_else_t))
          saved_ssa[p.result.uid] = dr
      else:
        self.tang_ssa = then_tang
        dt_then = self._push_expr(p.then_val, then_out)
        self.tang_ssa = else_tang
        dt_else = self._push_expr(p.else_val, else_out)
        if dt_then is not None or dt_else is not None:
          t = p.result.dtype
          z = _zero_const(t)
          dr = ssa.Val(f"d_{p.result.name}", p.result.ty)
          new_phis.append(
            ssa.Phi(
              dr,
              _cast_scalar(dt_then, t) if dt_then is not None else z,
              _cast_scalar(dt_else, t) if dt_else is not None else z,
            )
          )
          saved_ssa[p.result.uid] = dr
    self.tang_ssa = saved_ssa
    out.append(ssa.If(s.cond, then_out, else_out, tuple(new_phis)))

  def _jvp_map(self, s: ssa.Map, out: list[ssa.Stmt]) -> None:
    saved_ssa = dict(self.tang_ssa)
    new_body: list[ssa.Stmt] = []
    self._jvp_block(s.body, new_body)

    new_results: list[ssa.Val] = list(s.results)
    new_yields: list[ir.Expr] = list(s.yields)
    added_tangs: list[tuple[ssa.Val, ssa.Val]] = []

    for r, y in zip(s.results, s.yields):
      if not _is_float_val(r):
        continue
      dy = self._push_expr(y, new_body)
      if dy is not None:
        assert isinstance(r.ty, TensorType)
        dr = ssa.Val(f"d_{r.name}", r.ty)
        new_results.append(dr)
        new_yields.append(_cast_scalar(dy, r.dtype))
        added_tangs.append((r, dr))

    self.tang_ssa = saved_ssa
    for r, dr in added_tangs:
      self.tang_ssa[r.uid] = dr

    out.append(
      ssa.Map(
        shape=s.shape,
        indices=s.indices,
        body=new_body,
        results=tuple(new_results),
        yields=tuple(new_yields),
        ordered=s.ordered,
        parallel=s.parallel,
        schedule_hint=s.schedule_hint,
        loc=s.loc,
      )
    )

  def _jvp_reduce(self, s: ssa.Reduce, out: list[ssa.Stmt]) -> None:
    # Emit primal ssa.Reduce first so primal outputs (e.g. max/min/online_lse/mul) are visible
    out.append(s)

    # Map each fold to its primal result ssa.Val(s)
    res_pos = 0
    for f in s.folds:
      p_res = s.results[res_pos]
      res_pos += 1
      c_res = s.results[res_pos : res_pos + len(f.carries)]
      res_pos += len(f.carries)

      if not _is_float_val(p_res) and not any(_is_float_val(cr) for cr in c_res):
        continue

      if f.op == "add" and not f.carries and not f.combine:
        self._jvp_reduce_add(s, f, p_res, out)
      elif f.op in ("max", "min") and not f.carries and not f.combine:
        self._jvp_reduce_minmax(s, f, p_res, out)
      elif f.op == "mul" and not f.carries and not f.combine:
        self._jvp_reduce_mul(s, f, p_res, out)
      elif _is_online_lse_fold(f):
        self._jvp_reduce_online_lse(s, f, p_res, c_res[0], out)
      else:
        self._jvp_reduce_general(s, f, p_res, c_res, out)

  def _jvp_reduce_add(self, s: ssa.Reduce, f: ir.Fold, p_res: ssa.Val, out: list[ssa.Stmt]) -> None:
    t = p_res.dtype
    saved = dict(self.tang_ssa)
    idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, idx)}
    sm: dict[int, ir.Expr] = {}
    cloned_pre = _clone_ssa_block(s.pre, vm, sm, suffix="_j")
    jpre: list[ssa.Stmt] = []
    self._jvp_block(cloned_pre, jpre)
    where = None if s.where is None else subst_ssa_expr(s.where, vm, sm)
    cloned_body = _clone_ssa_block(s.body, vm, sm, suffix="_j")
    jbody: list[ssa.Stmt] = []
    self._jvp_block(cloned_body, jbody)
    val_c = subst_ssa_expr(f.value, vm, sm)
    dval = self._push_expr(val_c, jbody)
    self.tang_ssa = saved
    dinit = self._push_expr(f.init, out) if f.init is not None else None
    if dval is None and dinit is None:
      return
    d_fold = _make_simple_fold(
      "add",
      dval if dval is not None else _zero_const(t),
      t,
      init=dinit if dinit is not None else _zero_const(t),
      name="dadd",
    )
    dr = ssa.Val(f"d_{p_res.name}", t)
    out.append(ssa.Reduce(s.shape, idx, (d_fold,), jbody, (dr,), where=where, pre=jpre, parallel=s.parallel, loc=s.loc))
    self.tang_ssa[p_res.uid] = dr

  def _jvp_reduce_minmax(self, s: ssa.Reduce, f: ir.Fold, p_res: ssa.Val, out: list[ssa.Stmt]) -> None:
    t = p_res.dtype
    saved = dict(self.tang_ssa)
    idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, idx)}
    sm: dict[int, ir.Expr] = {}
    cloned_pre = _clone_ssa_block(s.pre, vm, sm, suffix="_j")
    jpre: list[ssa.Stmt] = []
    self._jvp_block(cloned_pre, jpre)
    where = None if s.where is None else subst_ssa_expr(s.where, vm, sm)
    cloned_body = _clone_ssa_block(s.body, vm, sm, suffix="_j")
    jbody: list[ssa.Stmt] = []
    self._jvp_block(cloned_body, jbody)
    val_c = subst_ssa_expr(f.value, vm, sm)
    dval = self._push_expr(val_c, jbody)
    self.tang_ssa = saved
    dinit = self._push_expr(f.init, out) if f.init is not None else None
    if dval is None and dinit is None:
      return

    hit = ops.cmp("eq", _cast_scalar(val_c, t), p_res)
    hit_f = ops.select(hit, _one_const(t), _zero_const(t))
    dhit = ops.select(hit, _cast_scalar(dval, t) if dval is not None else _zero_const(t), _zero_const(t))
    f_cnt = _make_simple_fold("add", hit_f, t, _zero_const(t), "ties")
    f_sum = _make_simple_fold("add", dhit, t, _zero_const(t), "dmm")
    r_cnt = ssa.Val(f"ties_{p_res.name}", t)
    r_sum = ssa.Val(f"dsum_{p_res.name}", t)
    out.append(
      ssa.Reduce(
        s.shape, idx, (f_cnt, f_sum), jbody, (r_cnt, r_sum), where=where, pre=jpre, parallel=s.parallel, loc=s.loc
      )
    )
    tot_cnt: ir.Expr = r_cnt
    tot_sum: ir.Expr = r_sum
    if f.init is not None:
      init_hit = ops.cmp("eq", _cast_scalar(f.init, t), p_res)
      tot_cnt = _fop("add", t, tot_cnt, ops.select(init_hit, _one_const(t), _zero_const(t)))
      if dinit is not None:
        tot_sum = _fop("add", t, tot_sum, ops.select(init_hit, _cast_scalar(dinit, t), _zero_const(t)))
    safe_cnt = _fop("max", t, tot_cnt, _one_const(t))
    dr = ssa.Val(f"d_{p_res.name}", t)
    out.append(ssa.Const(dr, _fop("div", t, tot_sum, safe_cnt)))
    self.tang_ssa[p_res.uid] = dr

  def _jvp_reduce_mul(self, s: ssa.Reduce, f: ir.Fold, p_res: ssa.Val, out: list[ssa.Stmt]) -> None:
    """Zero-safe JVP for product reduction (exact for 0, 1, or >=2 zeros)."""
    t = p_res.dtype
    z = _zero_const(t)
    one = _one_const(t)

    # Pass 1: count zeros and compute product of non-zero elements
    idx1 = tuple(ir.Var(v.name, v.type) for v in s.indices)
    vm1: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, idx1)}
    sm1: dict[int, ir.Expr] = {}
    pre1 = _clone_ssa_block(s.pre, vm1, sm1, suffix="_m1")
    where1 = None if s.where is None else subst_ssa_expr(s.where, vm1, sm1)
    body1 = _clone_ssa_block(s.body, vm1, sm1, suffix="_m1")
    v1 = _cast_scalar(subst_ssa_expr(f.value, vm1, sm1), t)
    v1_ssa = _emit_const(body1, v1, "mv")
    is_z1 = ops.cmp("eq", v1_ssa, z)
    safe_v1 = ops.select(is_z1, one, v1_ssa)
    init_e = _cast_scalar(f.init, t) if f.init is not None else one
    init_is_z = ops.cmp("eq", init_e, z)
    safe_init = ops.select(init_is_z, one, init_e)
    f_nz = _make_simple_fold("add", ops.select(is_z1, one, z), t, ops.select(init_is_z, one, z), "nz")
    f_np = _make_simple_fold("mul", safe_v1, t, safe_init, "np")
    r_nz = ssa.Val(f"nzeros_{p_res.name}", t)
    r_np = ssa.Val(f"nzprod_{p_res.name}", t)
    out.append(
      ssa.Reduce(
        s.shape, idx1, (f_nz, f_np), body1, (r_nz, r_np), where=where1, pre=pre1, parallel=s.parallel, loc=s.loc
      )
    )

    # Pass 2: sum dx_i * prod_other(i)
    saved = dict(self.tang_ssa)
    idx2 = tuple(ir.Var(v.name, v.type) for v in s.indices)
    vm2: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, idx2)}
    sm2: dict[int, ir.Expr] = {}
    cloned_pre2 = _clone_ssa_block(s.pre, vm2, sm2, suffix="_m2")
    jpre2: list[ssa.Stmt] = []
    self._jvp_block(cloned_pre2, jpre2)
    where2 = None if s.where is None else subst_ssa_expr(s.where, vm2, sm2)
    cloned_body2 = _clone_ssa_block(s.body, vm2, sm2, suffix="_m2")
    jbody2: list[ssa.Stmt] = []
    self._jvp_block(cloned_body2, jbody2)
    v2 = _cast_scalar(subst_ssa_expr(f.value, vm2, sm2), t)
    dval = self._push_expr(v2, jbody2)
    self.tang_ssa = saved
    dinit = self._push_expr(f.init, out) if f.init is not None else None
    if dval is None and dinit is None:
      return

    v2_ssa = _emit_const(jbody2, v2, "mv2")
    is_z2 = ops.cmp("eq", v2_ssa, z)
    safe_v2 = ops.select(is_z2, one, v2_ssa)
    at_zero = ops.select(ops.cmp("eq", r_nz, one), r_np, z)
    at_nz = ops.select(ops.cmp("eq", r_nz, z), _fop("div", t, r_np, safe_v2), z)
    prod_other = ops.select(is_z2, at_zero, at_nz)
    term = _fop("mul", t, _cast_scalar(dval, t), prod_other) if dval is not None else z
    init_term = z
    if dinit is not None:
      at_z_i = ops.select(ops.cmp("eq", r_nz, one), r_np, z)
      at_nz_i = ops.select(ops.cmp("eq", r_nz, z), _fop("div", t, r_np, safe_init), z)
      init_term = _fop("mul", t, _cast_scalar(dinit, t), ops.select(init_is_z, at_z_i, at_nz_i))
    f_d = _make_simple_fold("add", term, t, init_term, "dmul")
    dr = ssa.Val(f"d_{p_res.name}", t)
    out.append(
      ssa.Reduce(s.shape, idx2, (f_d,), jbody2, (dr,), where=where2, pre=jpre2, parallel=s.parallel, loc=s.loc)
    )
    self.tang_ssa[p_res.uid] = dr

  def _jvp_reduce_online_lse(
    self,
    s: ssa.Reduce,
    f: ir.Fold,
    m_res: ssa.Val,
    l_res: ssa.Val,
    out: list[ssa.Stmt],
  ) -> None:
    """Exact JVP of ``online_lse`` ``(m, l)`` matching its tie-splitting VJP."""
    t = m_res.dtype
    z = _zero_const(t)
    one = _one_const(t)
    carry = f.carries[0]

    saved = dict(self.tang_ssa)
    idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, idx)}
    sm: dict[int, ir.Expr] = {}
    cloned_pre = _clone_ssa_block(s.pre, vm, sm, suffix="_jlse")
    jpre: list[ssa.Stmt] = []
    self._jvp_block(cloned_pre, jpre)
    where = None if s.where is None else subst_ssa_expr(s.where, vm, sm)
    cloned_body = _clone_ssa_block(s.body, vm, sm, suffix="_jlse")
    jbody: list[ssa.Stmt] = []
    self._jvp_block(cloned_body, jbody)
    x_c = _cast_scalar(subst_ssa_expr(f.value, vm, sm), t)
    w_c = _cast_scalar(subst_ssa_expr(carry.value, vm, sm), t)
    dx = self._push_expr(x_c, jbody)
    dw = self._push_expr(w_c, jbody)
    self.tang_ssa = saved
    if dx is None and dw is None:
      return

    x_ssa = _emit_const(jbody, x_c, "lx")
    hit = ops.cmp("eq", x_ssa, m_res)
    hit_f = ops.select(hit, one, z)
    dx_c = _cast_scalar(dx, t) if dx is not None else z
    dw_c = _cast_scalar(dw, t) if dw is not None else z
    dhit = ops.select(hit, dx_c, z)
    ex = _emit_const(jbody, _fop("exp", t, _fop("sub", t, x_ssa, m_res)), "lexp")
    # dl = sum(exp(x - m) * (dw + w * dx)) - l * dm
    dl_term = _fop("mul", t, ex, _fop("add", t, dw_c, _fop("mul", t, w_c, dx_c)))
    f_cnt = _make_simple_fold("add", hit_f, t, z, "lties")
    f_dm = _make_simple_fold("add", dhit, t, z, "ldm")
    f_dl = _make_simple_fold("add", dl_term, t, z, "ldl")
    r_cnt = ssa.Val(f"lties_{m_res.name}", t)
    r_dm_sum = ssa.Val(f"ldmsum_{m_res.name}", t)
    r_dl_part = ssa.Val(f"ldlpart_{l_res.name}", t)
    out.append(
      ssa.Reduce(
        s.shape,
        idx,
        (f_cnt, f_dm, f_dl),
        jbody,
        (r_cnt, r_dm_sum, r_dl_part),
        where=where,
        pre=jpre,
        parallel=s.parallel,
        loc=s.loc,
      )
    )
    dm_val = ssa.Val(f"d_{m_res.name}", t)
    dl_val = ssa.Val(f"d_{l_res.name}", t)
    out.append(ssa.Const(dm_val, _fop("div", t, r_dm_sum, _fop("max", t, r_cnt, one))))
    out.append(ssa.Const(dl_val, _fop("sub", t, r_dl_part, _fop("mul", t, l_res, dm_val))))
    self.tang_ssa[m_res.uid] = dm_val
    self.tang_ssa[l_res.uid] = dl_val

  def _jvp_reduce_general(
    self,
    s: ssa.Reduce,
    f: ir.Fold,
    p_res: ssa.Val,
    c_res: tuple[ssa.Val, ...],
    out: list[ssa.Stmt],
  ) -> None:
    """General coupled-carry JVP for any custom ``ir.Fold`` + ``Carry`` combiner."""
    saved_ssa = dict(self.tang_ssa)
    saved_var = dict(self.tang_var)
    idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, idx)}
    sm: dict[int, ir.Expr] = {}
    cloned_pre = _clone_ssa_block(s.pre, vm, sm, suffix="_jg")
    pre: list[ssa.Stmt] = []
    self._jvp_block(cloned_pre, pre)
    where = None if s.where is None else subst_ssa_expr(s.where, vm, sm)
    cloned_body = _clone_ssa_block(s.body, vm, sm, suffix="_jg")
    jbody: list[ssa.Stmt] = []
    self._jvp_block(cloned_body, jbody)

    f_clone = _clone_fold(f, vm, sm)
    all_fields: list[tuple[ssa.Val, ir.Var, ir.Var, ir.Expr, ir.Expr, ir.Expr | None]] = [
      (p_res, f_clone.a, f_clone.b, f_clone.value, f_clone.combined, f_clone.init)
    ]
    for cr, c in zip(c_res, f_clone.carries):
      all_fields.append((cr, c.a, c.b, c.value, c.combined, c.init))

    float_fields = [k for k, (rv, *_) in enumerate(all_fields) if _is_float_val(rv)]
    if not float_fields:
      self.tang_ssa = saved_ssa
      self.tang_var = saved_var
      return

    # Build tangent carries for every float field
    comb_stmts: list[ir.Stmt] = []
    d_a_vars: dict[int, ir.Var] = {}
    d_b_vars: dict[int, ir.Var] = {}
    for k in float_fields:
      rv, a_v, b_v, _, _, _ = all_fields[k]
      da = ir.Var(f"d_{a_v.name}", rv.dtype)
      db = ir.Var(f"d_{b_v.name}", rv.dtype)
      d_a_vars[k] = da
      d_b_vars[k] = db
      self.tang_var[a_v.uid] = da
      self.tang_var[b_v.uid] = db

    ssa_to_var: dict[int, ir.Expr] = {}

    def _push_ir_expr(expr: ir.Expr, dst_blk: list[ir.Stmt]) -> ir.Expr | None:
      tmp_blk: list[ssa.Stmt] = []
      res = self._push_expr(expr, tmp_blk)
      for st in tmp_blk:
        assert isinstance(st, ssa.Const)
        nv = ir.Var(st.result.name, st.result.dtype)
        rhs = subst_ssa_expr(st.value, ssa_map=ssa_to_var)
        dst_blk.append(ir.Assign(nv, rhs))
        ssa_to_var[st.result.uid] = nv
      if res is not None:
        res = subst_ssa_expr(res, ssa_map=ssa_to_var)
      return res

    def _collect_float_assigned_vars(stmts: list[ir.Stmt]) -> list[ir.Var]:
      seen_u: set[int] = set()
      found: list[ir.Var] = []
      for st in ir.walk_stmts(stmts):
        if isinstance(st, ir.Assign) and is_float(st.var) and st.var.uid not in seen_u:
          seen_u.add(st.var.uid)
          found.append(st.var)
      return found

    def _jvp_combine_block(
      stmts: list[ir.Stmt], dst_blk: list[ir.Stmt], shared_dvars: dict[int, ir.Var] | None = None
    ) -> None:
      for st in stmts:
        if isinstance(st, ir.Assign):
          dst_blk.append(st)
          if is_float(st.var):
            dt = _push_ir_expr(st.value, dst_blk)
            if shared_dvars is not None and st.var.uid in shared_dvars:
              dv = shared_dvars[st.var.uid]
              dst_blk.append(
                ir.Assign(dv, _cast_scalar(dt, st.var.type) if dt is not None else _zero_const(st.var.type))
              )
              self.tang_var[st.var.uid] = dv
            elif dt is not None:
              dv = ir.Var(f"d_{st.var.name}", st.var.type)
              dst_blk.append(ir.Assign(dv, _cast_scalar(dt, st.var.type)))
              self.tang_var[st.var.uid] = dv
        elif isinstance(st, ir.If):
          before_tang = dict(self.tang_var)
          branch_vars = _collect_float_assigned_vars([*st.then, *st.orelse])
          branch_dvs: dict[int, ir.Var] = {}
          for bv in branch_vars:
            if shared_dvars is not None and bv.uid in shared_dvars:
              dv = shared_dvars[bv.uid]
            else:
              dv = ir.Var(f"d_{bv.name}", bv.type)
              prev = before_tang.get(bv.uid)
              dst_blk.append(ir.Assign(dv, _cast_scalar(prev, bv.type) if prev is not None else _zero_const(bv.type)))
            branch_dvs[bv.uid] = dv
          merged_shared = dict(shared_dvars) if shared_dvars is not None else {}
          merged_shared.update(branch_dvs)
          t_blk: list[ir.Stmt] = []
          self.tang_var = dict(before_tang)
          _jvp_combine_block(st.then, t_blk, merged_shared)
          e_blk: list[ir.Stmt] = []
          self.tang_var = dict(before_tang)
          _jvp_combine_block(st.orelse, e_blk, merged_shared)
          dst_blk.append(ir.If(st.cond, t_blk, e_blk))
          self.tang_var = dict(before_tang)
          self.tang_var.update(branch_dvs)
        else:
          dst_blk.append(st)

    _jvp_combine_block(f_clone.combine, comb_stmts)

    extra_carries: list[ir.Carry] = []
    extra_results: list[ssa.Val] = []
    for k in float_fields:
      rv, _, _, val_e, comb_e, init_e = all_fields[k]
      t = rv.dtype
      dval = self._push_expr(val_e, jbody)
      dcomb = _push_ir_expr(comb_e, comb_stmts)
      dinit = self._push_expr(init_e, out) if init_e is not None else None
      dr_var = ir.Var(f"d_{rv.name}_r", t)
      extra_carries.append(
        ir.Carry(
          result=dr_var,
          value=_cast_scalar(dval, t) if dval is not None else _zero_const(t),
          a=d_a_vars[k],
          b=d_b_vars[k],
          combined=_cast_scalar(dcomb, t) if dcomb is not None else _zero_const(t),
          init=_cast_scalar(dinit, t) if dinit is not None else (_zero_const(t) if init_e is not None else None),
        )
      )
      extra_results.append(ssa.Val(f"d_{rv.name}", t))

    self.tang_ssa = saved_ssa
    self.tang_var = saved_var

    coupled_fold = ir.Fold(
      result=f_clone.result,
      value=f_clone.value,
      a=f_clone.a,
      b=f_clone.b,
      combine=comb_stmts,
      combined=f_clone.combined,
      init=f_clone.init,
      op=None,
      empty=f_clone.empty,
      carries=[*f_clone.carries, *extra_carries],
    )
    primal_clones = [ssa.Val(f"{rv.name}_jp", rv.ty) for rv, *_ in all_fields]
    out.append(
      ssa.Reduce(
        s.shape,
        idx,
        (coupled_fold,),
        jbody,
        (*primal_clones, *extra_results),
        where=where,
        pre=pre,
        parallel=s.parallel,
        loc=s.loc,
      )
    )
    for k, dr in zip(float_fields, extra_results):
      self.tang_ssa[all_fields[k][0].uid] = dr

  def _jvp_recur(self, s: ssa.Recur, out: list[ssa.Stmt]) -> None:
    """Coupled primal + tangent ``ssa.Recur`` with identical causal offsets and normal."""
    # If represented via scan_fold (1D lifted scan), normalize into predecessors + next_vals first
    if s.scan_fold is not None:
      s = _normalize_scan_recur(s)

    float_fields = [k for k, ft in enumerate(s.fields) if ft.kind == "f"]
    if not float_fields:
      out.append(s)
      return

    saved_ssa = dict(self.tang_ssa)
    saved_var = dict(self.tang_var)

    # Extend predecessors with tangent predecessor vars
    new_preds: list[tuple[ir.Var, ...]] = []
    for pg in s.predecessors:
      d_pg: list[ir.Var] = []
      for k in float_fields:
        pv = pg[k]
        dpv = ir.Var(f"d_{pv.name}", pv.type)
        self.tang_var[pv.uid] = dpv
        d_pg.append(dpv)
      new_preds.append((*pg, *d_pg))

    # Extend init_regions
    new_inits: list[RecurInitRegion] = []
    for reg in s.init_regions:
      reg_body: list[ssa.Stmt] = []
      reg_saved_ssa = dict(self.tang_ssa)
      self._jvp_block(reg.body, reg_body)
      d_vals: list[ir.Expr] = []
      for k in float_fields:
        dv = self._push_expr(reg.values[k], reg_body)
        d_vals.append(_cast_scalar(dv, s.fields[k]) if dv is not None else _zero_const(s.fields[k]))
      self.tang_ssa = reg_saved_ssa
      new_inits.append(RecurInitRegion((*reg.values, *d_vals), reg_body))

    # Extend initial
    new_initial: tuple[ir.Expr, ...] = ()
    if s.initial:
      d_init: list[ir.Expr] = []
      for k in float_fields:
        di = self._push_expr(s.initial[k], out)
        d_init.append(_cast_scalar(di, s.fields[k]) if di is not None else _zero_const(s.fields[k]))
      new_initial = (*s.initial, *d_init)

    # Differentiate step_body and next_vals
    step_out: list[ssa.Stmt] = []
    self._jvp_block(s.step_body, step_out)
    d_next: list[ir.Expr] = []
    for k in float_fields:
      dn = self._push_expr(s.next_vals[k], step_out)
      d_next.append(_cast_scalar(dn, s.fields[k]) if dn is not None else _zero_const(s.fields[k]))

    new_fields = (*s.fields, *(s.fields[k] for k in float_fields))
    d_results = tuple(ssa.Val(f"d_{s.results[k].name}", s.results[k].ty) for k in float_fields)
    new_results = (*s.results, *d_results)

    self.tang_ssa = saved_ssa
    self.tang_var = saved_var
    for k, dr in zip(float_fields, d_results):
      self.tang_ssa[s.results[k].uid] = dr

    out.append(
      ssa.Recur(
        shape=s.shape,
        indices=s.indices,
        offsets=s.offsets,
        fields=new_fields,
        init_regions=tuple(new_inits),
        step_body=step_out,
        results=new_results,
        band=s.band,
        predecessors=tuple(new_preds),
        next_vals=(*s.next_vals, *d_next),
        initial=new_initial,
        normal=s.normal,
        legacy_edges=s.legacy_edges,
        parallel=s.parallel,
        schedule_hint=s.schedule_hint,
        loc=s.loc,
      )
    )

  def _jvp_expand(self, s: ssa.Expand, out: list[ssa.Stmt]) -> None:
    if s.is_filter:
      # 0/1 filter produces integer indices + total count (zero float tangent)
      out.append(s)
      return

    saved_ssa = dict(self.tang_ssa)
    new_emit_body: list[ssa.Stmt] = []
    self._jvp_block(s.emit_body, new_emit_body)

    new_flats: list[ssa.Val] = list(s.flat_results)
    new_emit_exprs: list[ir.Expr] = list(s.emit_exprs)
    added: list[tuple[ssa.Val, ssa.Val]] = []
    for fr, ee in zip(s.flat_results, s.emit_exprs):
      if not _is_float_val(fr):
        continue
      de = self._push_expr(ee, new_emit_body)
      if de is not None:
        assert isinstance(fr.ty, TensorType)
        dfr = ssa.Val(f"d_{fr.name}", fr.ty)
        new_flats.append(dfr)
        new_emit_exprs.append(_cast_scalar(de, fr.dtype))
        added.append((fr, dfr))

    self.tang_ssa = saved_ssa
    for fr, dfr in added:
      self.tang_ssa[fr.uid] = dfr

    flat_arg: ssa.Val | tuple[ssa.Val, ...] = new_flats[0] if len(new_flats) == 1 else tuple(new_flats)
    out.append(
      ssa.Expand(
        shape=s.shape,
        indices=s.indices,
        count_body=s.count_body,
        emit_body=new_emit_body,
        flat_result=flat_arg,
        offsets_result=s.offsets_result,
        total_result=s.total_result,
        count_expr=s.count_expr,
        emit_index=s.emit_index,
        emit_exprs=tuple(new_emit_exprs),
        is_filter=False,
        parallel=s.parallel,
        schedule_hint=s.schedule_hint,
        loc=s.loc,
      )
    )

  def _jvp_scatter(self, s: ssa.Scatter, out: list[ssa.Stmt]) -> None:
    out.append(s)
    saved_ssa = dict(self.tang_ssa)
    idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, idx)}
    sm: dict[int, ir.Expr] = {}
    cloned_body = _clone_ssa_block(s.body, vm, sm, suffix="_js")
    jbody: list[ssa.Stmt] = []
    self._jvp_block(cloned_body, jbody)
    dests_c = tuple(subst_ssa_expr(d, vm, sm) for d in s.dests)
    where_c = None if s.where is None else subst_ssa_expr(s.where, vm, sm)

    d_inits: list[ssa.Val] = []
    d_updates: list[ssa.ScatterUpdate] = []
    d_results: list[ssa.Val] = []
    res_pairs: list[tuple[ssa.Val, ssa.Val]] = []

    for op_name, grp in _group_scatter_updates(s):
      if op_name == "fold":
        self._jvp_scatter_fold_group(s, grp, saved_ssa, out)
        continue
      _, init_t, u, res_t = grp[0]
      if not _is_float_val(res_t):
        continue
      if op_name not in ("add", "assign", "min", "max", "mul"):
        raise UnsupportedError(f"ssa_jvp does not support ssa.Scatter op {op_name!r}")
      d_init = saved_ssa.get(init_t.uid)
      u_val_c = subst_ssa_expr(u.value, vm, sm)
      d_val = self._push_expr(u_val_c, jbody)
      if d_init is None and d_val is None:
        continue
      assert isinstance(init_t.ty, TensorType) and isinstance(res_t.ty, TensorType)
      t = res_t.dtype
      if op_name in ("add", "assign"):
        if d_init is None:
          d_init = _emit_zero_tensor(out, init_t.ty, f"dz_{init_t.name}")
        d_val_e = _cast_scalar(d_val, t) if d_val is not None else _zero_const(t)
        d_res = ssa.Val(f"d_{res_t.name}", res_t.ty)
        d_inits.append(d_init)
        d_updates.append(ssa.ScatterUpdate(d_val_e, op_name))
        d_results.append(d_res)
        res_pairs.append((res_t, d_res))
      elif op_name in ("min", "max"):
        # Count ties matching primal res_t[dests] (and init_t == res_t), average winning tangents
        in_b_e: ir.Expr = ir.Const(True, Bool)
        for dc, dim_e in zip(dests_c, res_t.ty.shape):
          in_b_e = ops.land(in_b_e, ops.land(ops.cmp("ge", dc, ops.ZERO), ops.cmp("lt", dc, dim_e)))
        if where_c is not None:
          in_b_e = ops.land(in_b_e, where_c)
        safe_dc = tuple(ops.select(in_b_e, dc, ops.ZERO) for dc in dests_c)
        # Initial count and tangent sum from init_t where init_t == res_t
        ci = tuple(ir.Var(f"smm_i{k}", Int64) for k in range(res_t.ty.ndim))
        eq_init = ops.cmp("eq", TensorGet(init_t, ci), TensorGet(res_t, ci))
        cnt0 = ssa.Val(f"cnt0_{res_t.name}", res_t.ty)
        tsum0 = ssa.Val(f"tsum0_{res_t.name}", res_t.ty)
        d_init_e = TensorGet(d_init, ci) if d_init is not None else _zero_const(t)
        out.append(
          ssa.Map(
            res_t.ty.shape,
            ci,
            [],
            (cnt0, tsum0),
            (
              ops.select(eq_init, _one_const(t), _zero_const(t)),
              ops.select(eq_init, d_init_e, _zero_const(t)),
            ),
          )
        )
        # Scatter-add winning update counts & tangents
        j_sub_body = list(jbody)
        eq_u = ops.land(in_b_e, ops.cmp("eq", _cast_scalar(u_val_c, t), TensorGet(res_t, safe_dc)))
        d_val_e = _cast_scalar(d_val, t) if d_val is not None else _zero_const(t)
        cnt1 = ssa.Val(f"cnt1_{res_t.name}", res_t.ty)
        tsum1 = ssa.Val(f"tsum1_{res_t.name}", res_t.ty)
        out.append(
          ssa.Scatter(
            shape=s.shape,
            indices=idx,
            updates=(ssa.ScatterUpdate(_one_const(t), "add"), ssa.ScatterUpdate(d_val_e, "add")),
            dests=safe_dc,
            init_tensor=(cnt0, tsum0),
            result=(cnt1, tsum1),
            where=eq_u,
            ordered=False,
            body=j_sub_body,
            dest_size=s.dest_size,
            parallel=True,
          )
        )
        di = tuple(ir.Var(f"smm_d{k}", Int64) for k in range(res_t.ty.ndim))
        c_v = TensorGet(cnt1, di)
        d_res = ssa.Val(f"d_{res_t.name}", res_t.ty)
        out.append(
          ssa.Map(
            res_t.ty.shape,
            di,
            [],
            (d_res,),
            (
              ops.select(ops.cmp("gt", c_v, _zero_const(t)), _fop("div", t, TensorGet(tsum1, di), c_v), _zero_const(t)),
            ),
          )
        )
        saved_ssa[res_t.uid] = d_res
      else:
        # op_name == "mul": zero-safe exact JVP of prod_d = init_d * prod_{i in S_d} val_i.
        # Tracks z_cnt (count of zero factors), nz_prod (product of non-zero factors),
        # logd (sum of d_x/x over non-zero factors), and ztang (sum of d_x over zero factors):
        #   z_cnt == 0 -> res * logd
        #   z_cnt == 1 -> nz_prod * ztang
        #   z_cnt >= 2 -> 0
        in_b_e = ir.Const(True, Bool)
        for dc, dim_e in zip(dests_c, res_t.ty.shape):
          in_b_e = ops.land(in_b_e, ops.land(ops.cmp("ge", dc, ops.ZERO), ops.cmp("lt", dc, dim_e)))
        if where_c is not None:
          in_b_e = ops.land(in_b_e, where_c)
        safe_dc = tuple(ops.select(in_b_e, dc, ops.ZERO) for dc in dests_c)
        ci = tuple(ir.Var(f"smul_i{k}", Int64) for k in range(res_t.ty.ndim))
        init_e = TensorGet(init_t, ci)
        d_init_e = TensorGet(d_init, ci) if d_init is not None else _zero_const(t)
        init_is_z = ops.cmp("eq", init_e, _zero_const(t))
        safe_init = ops.select(init_is_z, _one_const(t), init_e)
        z_ty = TensorType(Int64, res_t.ty.shape)
        z0 = ssa.Val(f"smulz0_{res_t.name}", z_ty)
        nz0 = ssa.Val(f"smulnz0_{res_t.name}", res_t.ty)
        logd0 = ssa.Val(f"logd0_{res_t.name}", res_t.ty)
        ztang0 = ssa.Val(f"ztang0_{res_t.name}", res_t.ty)
        out.append(
          ssa.Map(
            res_t.ty.shape,
            ci,
            [],
            (z0, nz0, logd0, ztang0),
            (
              ops.select(init_is_z, ops.ONE, ops.ZERO),
              safe_init,
              ops.select(init_is_z, _zero_const(t), _fop("div", t, d_init_e, safe_init)),
              ops.select(init_is_z, d_init_e, _zero_const(t)),
            ),
          )
        )
        u_c_cast = _cast_scalar(u_val_c, t)
        d_val_e = _cast_scalar(d_val, t) if d_val is not None else _zero_const(t)
        u_is_z = ops.cmp("eq", u_c_cast, _zero_const(t))
        safe_u = ops.select(u_is_z, _one_const(t), u_c_cast)
        z_inc = ops.select(u_is_z, ops.ONE, ops.ZERO)
        ratio = ops.select(u_is_z, _zero_const(t), _fop("div", t, d_val_e, safe_u))
        ztang_inc = ops.select(u_is_z, d_val_e, _zero_const(t))
        z1 = ssa.Val(f"smulz1_{res_t.name}", z_ty)
        nz1 = ssa.Val(f"smulnz1_{res_t.name}", res_t.ty)
        logd1 = ssa.Val(f"logd1_{res_t.name}", res_t.ty)
        ztang1 = ssa.Val(f"ztang1_{res_t.name}", res_t.ty)
        out.append(
          ssa.Scatter(
            shape=s.shape,
            indices=idx,
            updates=(
              ssa.ScatterUpdate(z_inc, "add"),
              ssa.ScatterUpdate(safe_u, "mul"),
              ssa.ScatterUpdate(ratio, "add"),
              ssa.ScatterUpdate(ztang_inc, "add"),
            ),
            dests=safe_dc,
            init_tensor=(z0, nz0, logd0, ztang0),
            result=(z1, nz1, logd1, ztang1),
            where=in_b_e,
            ordered=False,
            body=list(jbody),
            dest_size=s.dest_size,
            parallel=True,
          )
        )
        di = tuple(ir.Var(f"smul_d{k}", Int64) for k in range(res_t.ty.ndim))
        zc_d = TensorGet(z1, di)
        d_res = ssa.Val(f"d_{res_t.name}", res_t.ty)
        d_expr = ops.select(
          ops.cmp("eq", zc_d, ops.ZERO),
          _fop("mul", t, TensorGet(res_t, di), TensorGet(logd1, di)),
          ops.select(
            ops.cmp("eq", zc_d, ops.ONE),
            _fop("mul", t, TensorGet(nz1, di), TensorGet(ztang1, di)),
            _zero_const(t),
          ),
        )
        out.append(ssa.Map(res_t.ty.shape, di, [], (d_res,), (d_expr,)))
        saved_ssa[res_t.uid] = d_res

    self.tang_ssa = saved_ssa
    if not d_updates:
      return

    for r, dr in res_pairs:
      self.tang_ssa[r.uid] = dr
    init_arg: ssa.Val | tuple[ssa.Val, ...] = d_inits[0] if len(d_inits) == 1 else tuple(d_inits)
    res_arg: ssa.Val | tuple[ssa.Val, ...] = d_results[0] if len(d_results) == 1 else tuple(d_results)
    out.append(
      ssa.Scatter(
        shape=s.shape,
        indices=idx,
        updates=tuple(d_updates),
        dests=dests_c,
        init_tensor=init_arg,
        result=res_arg,
        where=where_c,
        ordered=s.ordered or any(u.op == "assign" for u in d_updates),
        body=jbody,
        dest_size=s.dest_size,
        parallel=s.parallel and not s.ordered,
        schedule_hint=s.schedule_hint,
        loc=s.loc,
      )
    )

  def _jvp_scatter_fold_group(
    self,
    s: ssa.Scatter,
    grp: list[tuple[int, ssa.Val, ssa.ScatterUpdate, ssa.Val]],
    saved_ssa: dict[int, ssa.Val],
    out: list[ssa.Stmt],
  ) -> None:
    """Exact O(N) forward-mode JVP for arbitrary scalar or coupled multi-field ``Fold`` scatters."""
    u0 = grp[0][2]
    assert u0.fold is not None
    fold = u0.fold
    float_pos = [k for k, (_, _, _, rt) in enumerate(grp) if _is_float_val(rt)]
    if not float_pos:
      return

    # Quick tangent activity check (init tangents, body/value tangents, or outer closure tangents in combine)
    fold_exprs: list[ir.Expr] = [fold.combined, *(c.combined for c in fold.carries)]
    for sub in ir.walk_stmts(fold.combine):
      fold_exprs.extend(ir.stmt_exprs(sub))
    has_outer_tang = any(isinstance(n, ssa.Val) and n.uid in saved_ssa for ex in fold_exprs for n in walk_ssa_expr(ex))
    has_init_tang = any(grp[k][1].uid in saved_ssa for k in float_pos)
    has_val_tang = False
    if not has_init_tang and not has_outer_tang:
      # Check if any u_k.value or s.body touches an active tangent in saved_ssa
      probe_exprs: list[ir.Expr] = [*(u.value for _, _, u, _ in grp)]
      for sub in walk_ssa_stmts(s.body):
        probe_exprs.extend(ssa_stmt_reads(sub))
      has_val_tang = any(isinstance(n, ssa.Val) and n.uid in saved_ssa for ex in probe_exprs for n in walk_ssa_expr(ex))
    if not (has_init_tang or has_val_tang or has_outer_tang):
      return

    res0_ty = grp[0][3].ty
    assert isinstance(res0_ty, TensorType)
    total = _emit_const(out, _flat_total_expr(s.shape), "jscf_tot")
    dest_total = _emit_const(out, _flat_total_expr(res0_ty.shape), "jscf_dtot")
    loop_stop = _emit_const(out, ops.select(ops.cmp("gt", dest_total, ops.ZERO), total, ops.ZERO), "jscf_stop")

    # Prepare initial bin state tensors (primal for all fields, tangent for float fields)
    p_iter_args: list[ssa.Val] = []
    p_results: list[ssa.Val] = []
    d_inits_map: dict[int, ssa.Val] = {}
    d_iter_args: dict[int, ssa.Val] = {}
    d_results: dict[int, ssa.Val] = {}
    for k, (_, init_t, _, res_t) in enumerate(grp):
      assert isinstance(init_t.ty, TensorType) and isinstance(res_t.ty, TensorType)
      p_iter_args.append(ssa.Val(f"jscf_p{k}_cur", res_t.ty))
      p_results.append(ssa.Val(f"jscf_p{k}_fin", res_t.ty))
      if k in float_pos:
        di = saved_ssa.get(init_t.uid)
        if di is None:
          di = _emit_zero_tensor(out, init_t.ty, f"dz_{init_t.name}")
        d_inits_map[k] = di
        d_iter_args[k] = ssa.Val(f"jscf_d{k}_cur", res_t.ty)
        d_results[k] = ssa.Val(f"d_{res_t.name}", res_t.ty)

    t_var = ir.Var("jscf_t", Int64)
    loop_body: list[ssa.Stmt] = []
    src_coords = _unravel_flat_index(t_var, s.shape, loop_body, "jscf")
    bvm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, src_coords)}
    bsm: dict[int, ir.Expr] = {}

    outer_tang_snapshot = dict(self.tang_ssa)
    self.tang_ssa = dict(saved_ssa)
    cloned_body = _clone_ssa_block(s.body, bvm, bsm, suffix="_jsf")
    self._jvp_block(cloned_body, loop_body)

    dests_c = tuple(subst_ssa_expr(d, bvm, bsm) for d in s.dests)
    where_c = None if s.where is None else subst_ssa_expr(s.where, bvm, bsm)
    in_b: ir.Expr = ir.Const(True, Bool)
    for dc, dim_e in zip(dests_c, res0_ty.shape):
      in_b = ops.land(in_b, ops.land(ops.cmp("ge", dc, ops.ZERO), ops.cmp("lt", dc, dim_e)))
    eff_where = in_b if where_c is None else ops.land(where_c, in_b)
    eff_where_v = _emit_const(loop_body, eff_where, "jscf_ew")
    safe_dests = tuple(ops.select(eff_where_v, dc, ops.ZERO) for dc in dests_c)

    cur_a_vals: list[ssa.Val] = []
    cur_b_vals: list[ssa.Val] = []
    cur_da_vals: dict[int, ssa.Val] = {}
    cur_db_vals: dict[int, ssa.Val] = {}
    for k, (_, _, uk, res_t) in enumerate(grp):
      tk = res_t.dtype
      ca = _emit_const(loop_body, TensorGet(p_iter_args[k], safe_dests), f"jscf_a{k}")
      uv_raw = subst_ssa_expr(uk.value, bvm, bsm)
      cb = _emit_const(loop_body, _cast_scalar(uv_raw, tk), f"jscf_b{k}")
      cur_a_vals.append(ca)
      cur_b_vals.append(cb)
      if k in float_pos:
        cda = _emit_const(loop_body, TensorGet(d_iter_args[k], safe_dests), f"jscf_da{k}")
        du_raw = self._push_expr(uv_raw, loop_body)
        cdb = _emit_const(loop_body, _cast_scalar(du_raw, tk) if du_raw is not None else _zero_const(tk), f"jscf_db{k}")
        cur_da_vals[k] = cda
        cur_db_vals[k] = cdb

    # Lower combiner to SSA inside eff_where guard and differentiate via _jvp_block
    fold_a_vars = [fold.a, *(c.a for c in fold.carries)]
    fold_b_vars = [fold.b, *(c.b for c in fold.carries)]
    fold_comb_exprs = [fold.combined, *(c.combined for c in fold.carries)]

    cvm: dict[int, ir.Expr] = dict(bvm)
    for av, bv, ca, cb in zip(fold_a_vars, fold_b_vars, cur_a_vals, cur_b_vals):
      cvm[av.uid] = ca
      cvm[bv.uid] = cb
    comb_ssa_primal: list[ssa.Stmt] = []
    _lower_combine_to_ssa(fold.combine, cvm, bsm, comb_ssa_primal)
    then_a_vals: list[ssa.Val] = []
    for k, (ce, (_, _, _, res_t)) in enumerate(zip(fold_comb_exprs, grp)):
      tv = ssa.Val(f"jscf_ta{k}", res_t.dtype)
      comb_ssa_primal.append(ssa.Const(tv, _cast_scalar(subst_ssa_expr(ce, cvm, bsm), res_t.dtype)))
      then_a_vals.append(tv)

    # Bind tangents for cur_a_k and cur_b_k, then JVP comb_ssa_primal
    for k in float_pos:
      self.tang_ssa[cur_a_vals[k].uid] = cur_da_vals[k]
      self.tang_ssa[cur_b_vals[k].uid] = cur_db_vals[k]
    then_blk: list[ssa.Stmt] = []
    self._jvp_block(comb_ssa_primal, then_blk)

    phis: list[ssa.Phi] = []
    next_a_vals: list[ssa.Val] = []
    next_da_vals: dict[int, ssa.Val] = {}
    for k, (_, _, _, res_t) in enumerate(grp):
      na = ssa.Val(f"jscf_na{k}", res_t.dtype)
      phis.append(ssa.Phi(na, then_a_vals[k], cur_a_vals[k]))
      next_a_vals.append(na)
      if k in float_pos:
        dt_val = self.tang_ssa.get(then_a_vals[k].uid)
        nda = ssa.Val(f"jscf_nda{k}", res_t.dtype)
        phis.append(
          ssa.Phi(
            nda,
            _cast_scalar(dt_val, res_t.dtype) if dt_val is not None else _zero_const(res_t.dtype),
            cur_da_vals[k],
          )
        )
        next_da_vals[k] = nda

    loop_body.append(ssa.If(eff_where_v, then_blk, [], tuple(phis)))
    self.tang_ssa = outer_tang_snapshot

    # Top-level unconditional SetItems so bufferize mutates loop carries 100% in-place (O(1) per step)
    carries: list[ssa.LoopCarry] = []
    for k, (_, init_t, _, res_t) in enumerate(grp):
      p_nxt = ssa.Val(f"jscf_p{k}_nxt", res_t.ty)
      loop_body.append(ssa.SetItem(p_nxt, p_iter_args[k], safe_dests, next_a_vals[k]))
      carries.append(ssa.LoopCarry(init_t, p_iter_args[k], p_nxt, p_results[k]))
      if k in float_pos:
        d_nxt = ssa.Val(f"jscf_d{k}_nxt", res_t.ty)
        loop_body.append(ssa.SetItem(d_nxt, d_iter_args[k], safe_dests, next_da_vals[k]))
        carries.append(ssa.LoopCarry(d_inits_map[k], d_iter_args[k], d_nxt, d_results[k]))

    out.append(ssa.ForRange(t_var, ops.ZERO, loop_stop, ops.ONE, loop_body, carries=tuple(carries)))
    for k in float_pos:
      saved_ssa[grp[k][3].uid] = d_results[k]

  def build(self) -> ssa.Function:
    # Clone the primal function body so original ssa.Function is never mutated
    vm: dict[int, ir.Expr] = {}
    sm: dict[int, ir.Expr] = {}
    # Two-pass param clone: clone ir.Var and scalar ssa.Val shape/scalar params FIRST so
    # tensor ssa.Val TensorTypes declared before their shape params receive the cloned dims!
    for p in self.fn.params:
      if isinstance(p, ir.Var):
        vm[p.uid] = ir.Var(p.name, p.type)
      elif isinstance(p, ssa.Val) and p.is_scalar:
        sm[p.uid] = ssa.Val(p.name, p.ty)
    primal_params: list[ssa.Val | ir.Var | ir.ArrayParam] = []
    for p in self.fn.params:
      if isinstance(p, ir.Var):
        primal_params.append(vm[p.uid])  # type: ignore[arg-type]
      elif isinstance(p, ssa.Val):
        if p.is_scalar:
          primal_params.append(sm[p.uid])  # type: ignore[arg-type]
        else:
          nv_ssa = ssa.Val(p.name, _clone_ssa_ty(p.ty, vm, sm))
          sm[p.uid] = nv_ssa
          primal_params.append(nv_ssa)
      else:
        primal_params.append(p)

    # Create tangent params for wrt entries
    for idx in self.wrt_indices:
      p = primal_params[idx]
      assert isinstance(p, ssa.Val)
      tp = ssa.Val(f"t_{p.name}", p.ty)
      self.tangent_params.append(tp)
      self.tang_ssa[p.uid] = tp

    cloned_body = _clone_ssa_block(self.fn.body, vm, sm)
    cloned_results = [subst_ssa_expr(r, vm, sm) if isinstance(r, ir.Expr) else r for r in self.fn.results]

    out_body: list[ssa.Stmt] = []
    self._jvp_block(cloned_body, out_body)

    out_tangents: list[ir.Expr] = []
    for r in cloned_results:
      if isinstance(r, ssa.Val) and r.is_tensor:
        dt = self.tang_ssa.get(r.uid)
        if dt is None:
          assert isinstance(r.ty, TensorType)
          dt = _emit_zero_tensor(out_body, r.ty, f"dz_{r.name}")
        out_tangents.append(dt)
      elif isinstance(r, ir.Expr):
        dt_e = self._push_expr(r, out_body)
        if dt_e is None:
          ty = r.type
          assert isinstance(ty, ScalarType)
          dt_e = _zero_const(ty)
        out_tangents.append(dt_e)
      else:
        raise UnsupportedError(f"unsupported result type in ssa_jvp: {type(r).__name__}")

    jvp_layouts: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...]]] = {}
    for orig_uid, (off_e, str_es) in self.fn.param_layouts.items():
      mapped = sm.get(orig_uid)
      if isinstance(mapped, ssa.Val):
        jvp_layouts[mapped.uid] = (
          subst_ssa_expr(off_e, vm, sm),
          tuple(subst_ssa_expr(se, vm, sm) for se in str_es),
        )

    jvp_fn = ssa.Function(
      name=self.name,
      params=[*primal_params, *self.tangent_params],
      body=out_body,
      results=[*cloned_results, *out_tangents],
      loc=self.fn.loc,
      dim_facts=dict(self.fn.dim_facts),
      dim_samples=dict(self.fn.dim_samples),
      order_guards=list(self.fn.order_guards),
      dim_guards=set(self.fn.dim_guards),
      subfunctions=list(self.out_subfunctions) if self.out_subfunctions else list(self.fn.subfunctions),
      param_layouts=jvp_layouts,
    )
    jvp_fn._ssa_ad_meta = {
      "mode": "jvp",
      "wrt_indices": list(self.wrt_indices),
      "n_primals": len(cloned_results),
    }
    return jvp_fn


def _lower_combine_ir_to_ssa(
  stmts: list[ir.Stmt],
  cvm: dict[int, ir.Expr],
  sm: dict[int, ir.Expr],
  out_blk: list[ssa.Stmt],
) -> None:
  """Lower pure scalar ``ir.Fold.combine`` statements (``Assign`` and ``If``) to SSA ``Const`` / ``If``+``Phi``."""
  for st in stmts:
    if isinstance(st, ir.Comment):
      continue
    if isinstance(st, ir.Assign):
      nv = ssa.Val(st.var.name, st.var.type.strong)
      out_blk.append(ssa.Const(nv, subst_ssa_expr(st.value, cvm, sm)))
      cvm[st.var.uid] = nv
    elif isinstance(st, ir.If):
      cond = subst_ssa_expr(st.cond, cvm, sm)
      t_cvm = dict(cvm)
      e_cvm = dict(cvm)
      t_blk: list[ssa.Stmt] = []
      e_blk: list[ssa.Stmt] = []
      _lower_combine_ir_to_ssa(st.then, t_cvm, sm, t_blk)
      _lower_combine_ir_to_ssa(st.orelse, e_cvm, sm, e_blk)
      written: list[ir.Var] = []
      seen_u: set[int] = set()
      for sub in ir.walk_stmts([*st.then, *st.orelse]):
        if isinstance(sub, ir.Assign) and sub.var.uid not in seen_u:
          seen_u.add(sub.var.uid)
          written.append(sub.var)
      phis: list[ssa.Phi] = []
      for wv in written:
        ft = wv.type.strong
        t_val = t_cvm.get(wv.uid, _zero_const(ft))
        e_val = e_cvm.get(wv.uid, _zero_const(ft))
        t_s = t_val if isinstance(t_val, ssa.Val) else _emit_const(t_blk, _cast_scalar(t_val, ft), f"{wv.name}_t")
        e_s = e_val if isinstance(e_val, ssa.Val) else _emit_const(e_blk, _cast_scalar(e_val, ft), f"{wv.name}_e")
        phi_v = ssa.Val(wv.name, ft)
        phis.append(ssa.Phi(phi_v, t_s, e_s))
        cvm[wv.uid] = phi_v
      out_blk.append(ssa.If(cond, t_blk, e_blk, tuple(phis)))
    else:
      raise UnsupportedError(f"unsupported statement in fold.combine: {type(st).__name__}")


def _normalize_scan_recur(s: ssa.Recur) -> ssa.Recur:
  """Normalize a 1-D or N-D axis-aligned ``ssa.Recur`` with ``scan_fold`` into explicit ``predecessors`` + ``next_vals``."""
  assert s.scan_fold is not None
  f = s.scan_fold
  fields: list[ScalarType] = [f.a.type.strong, *(c.a.type.strong for c in f.carries)]
  preds: list[ir.Var] = [f.a, *(c.a for c in f.carries)]
  init_vals: list[ir.Expr] = [
    f.init if f.init is not None else _zero_const(f.a.type.strong),
    *(c.init if c.init is not None else _zero_const(c.a.type.strong) for c in f.carries),
  ]
  # Substitute f.b -> f.value and c.b -> c.value inside f.combine and f.combined
  bvm: dict[int, ir.Expr] = {f.b.uid: f.value}
  for c in f.carries:
    bvm[c.b.uid] = c.value
  step_body: list[ssa.Stmt] = list(s.step_body)
  _lower_combine_ir_to_ssa(f.combine, bvm, {}, step_body)
  comb_main = subst_ssa_expr(f.combined, bvm)
  comb_carries = [subst_ssa_expr(c.combined, bvm) for c in f.carries]
  scan_ax = next((d for d, o in enumerate(s.offsets[0]) if o != 0), 0) if s.offsets else 0
  is_first = ops.cmp("eq", s.indices[scan_ax], ops.ZERO)
  if f.init is None:
    comb_main = ops.select(is_first, _cast_scalar(f.value, f.a.type.strong), _cast_scalar(comb_main, f.a.type.strong))
  final_carries: list[ir.Expr] = []
  for c, cc in zip(f.carries, comb_carries):
    if c.init is None:
      cc = ops.select(is_first, _cast_scalar(c.value, c.a.type.strong), _cast_scalar(cc, c.a.type.strong))
    final_carries.append(cc)
  next_vals = (comb_main, *final_carries)
  return ssa.Recur(
    shape=s.shape,
    indices=s.indices,
    offsets=s.offsets,
    fields=tuple(fields),
    init_regions=(RecurInitRegion(tuple(init_vals)),),
    step_body=step_body,
    results=s.results,
    band=s.band,
    predecessors=(tuple(preds),),
    next_vals=next_vals,
    initial=tuple(init_vals),
    normal=s.normal,
    parallel=s.parallel,
    schedule_hint=s.schedule_hint,
    loc=s.loc,
  )


def ssa_jvp(
  ssa_fn: ssa.Function,
  wrt: Sequence[int | ssa.Val] | None = None,
  *,
  name: str | None = None,
) -> ssa.Function:
  """Structural forward-mode AD (JVP) directly on a 5-op :class:`~parakeet.ssa.ir.Function`.

  Parameters
  ----------
  ssa_fn:
    Input 5-op SSA function (direct or emitted via :class:`~parakeet.frontend.ssa_emit.DirectSSAEmitter`).
  wrt:
    Parameter indices or ``ssa.Val`` parameters to differentiate with respect to.
    Defaults to all float-typed ``ssa.Val`` parameters.
  name:
    Optional name for the returned JVP ``ssa.Function``.

  Returns
  -------
  ssa.Function
    Function with parameters ``[*primal_params, *tangent_params]`` returning
    ``[*primal_results, *tangent_results]``.
  """
  fn = _normalize_ssa_for_ad(ssa_fn)
  wrt_indices = _resolve_wrt(fn, wrt)
  return _JVPBuilder(fn, wrt_indices, name or f"{fn.name}_jvp").build()


# ---------------------------------------------------------------------------
# Reverse-Mode AD: ssa_vjp (with General Rematerialization Policy)
# ---------------------------------------------------------------------------


@dataclass
class _RecurCheckpointInfo:
  """O(sqrt(span)) hyperplane checkpointing schedule metadata for ``ssa.Recur``."""

  rank: int
  offsets: tuple[tuple[int, ...], ...]
  reversed_offsets: tuple[tuple[int, ...], ...]
  normal: tuple[int, ...]
  reversed_normal: tuple[int, ...]
  max_lag: int
  policy: str = "sqrt_hyperplane"
  stride_hint: int | None = None


@dataclass
class _DomainPullback:
  """Collected cotangent contributions from differentiating a body over ``(shape, indices)``."""

  # TensorRead contributions: list of (target_tensor, coords, d_val_expr)
  tensor_contribs: list[tuple[ssa.Val, tuple[ir.Expr, ...], ir.Expr]] = field(default_factory=list)
  # Scalar contributions: dict of scalar_uid -> (scalar_val, list[d_val_expr])
  scalar_contribs: dict[int, tuple[ssa.Val, list[ir.Expr]]] = field(default_factory=dict)
  # Var contributions (for recur predecessors): dict of var_uid -> (ir.Var, list[d_val_expr])
  var_contribs: dict[int, tuple[ir.Var, list[ir.Expr]]] = field(default_factory=dict)


class _VJPBuilder:
  """Structural reverse-mode AD transformer directly on 5-op SSA IR."""

  def __init__(
    self,
    fn: ssa.Function,
    wrt_indices: list[int],
    *,
    rematerialize: bool,
    remat_uids: set[int] | None,
    return_primals: bool,
    name: str,
    unit_cotangent: bool = False,
  ) -> None:
    self.fn = fn
    self.wrt_indices = wrt_indices
    self.rematerialize = rematerialize
    self.explicit_remat_uids = remat_uids
    self.return_primals = return_primals
    self.name = name
    self.unit_cotangent = unit_cotangent
    self.unit_cot_uids: set[int] = set()

    # Populated during build()
    self.fwd_body: list[ssa.Stmt] = []
    self.bwd_body: list[ssa.Stmt] = []
    self.remat_set: set[int] = set()
    # Forward ssa.Val.uid -> defining ssa.Map stmt (in cloned forward graph)
    self.map_defs: dict[int, ssa.Map] = {}
    # Cached rematerialized backward ssa.Val for forward remat uids (and reverse map for cotangent routing!)
    self.remat_cache: dict[int, ssa.Val] = {}
    self.remat_to_orig: dict[int, ssa.Val] = {}
    # Forward ssa.Val.uid -> current accumulated cotangent (ssa.Val tensor or scalar expr)
    self.adj: dict[int, ir.Expr] = {}
    # Forward/cloned ssa.Val.uid -> ssa.Val metadata (for reconstructing types/names in _vjp_if merges)
    self.val_by_uid: dict[int, ssa.Val] = {}
    # Checkpointing metadata per ssa.Recur result uid
    self.recur_checkpoints: dict[int, _RecurCheckpointInfo] = {}
    # For scalar-returning ssa.Recur: map forward recur stmt id -> materialized tensor grid results
    self.recur_grids: dict[int, tuple[ssa.Val, ...]] = {}
    # Primal parameters NOT in wrt_indices (skip dead/captured-buffer adjoint accumulation!)
    self.non_wrt_param_uids: set[int] = set()
    # Dimension equality union-find from top-level ssa.Check(eq(a, b)) (enables Rule 1 Map+Reduce over Scatter!)
    self._dim_parent: dict[tuple, tuple] = {}
    self._dim_const_defs: dict[int, ir.Expr] = {}
    # Shift-invariant Softmax / Attention & LSE / CCE algebraic VJP plans (100% pure 5-op SSA)
    self._softmax_p_plans: dict[int, tuple] = {}
    self._cce_out_plans: dict[int, tuple] = {}
    self._attn_o_stmt_uids: dict[int, int] = {}
    self._attn_saved_gO: dict[int, ir.Expr | None] = {}
    self._skip_vjp_stmt_ids: set[int] = set()
    # Modular CallSub AD state: differentiates each unique (sub_idx, wrt_sub_indices) ONCE!
    self.out_subfunctions: list[ir.Function | ssa.Function] = []
    self._vjp_sub_cache: dict[tuple[int, tuple[int, ...]], tuple] = {}
    self._inert_sub_cache: dict[int, int] = {}
    self._callsub_loc: dict[int, tuple[list[ssa.Stmt], int]] = {}
    self._callsub_rewritten_ids: set[int] = set()
    self._active_uids: set[int] = set()

  def _dim_find(self, k: tuple) -> tuple:
    while self._dim_parent.get(k, k) != k:
      self._dim_parent[k] = self._dim_parent.get(self._dim_parent[k], self._dim_parent[k])
      k = self._dim_parent[k]
    return k

  def _dim_union(self, a: ir.Expr, b: ir.Expr) -> None:
    ka, kb = self._dim_find(_dim_key(a)), self._dim_find(_dim_key(b))
    if ka != kb:
      self._dim_parent[kb] = ka
    ea, eb = self._dim_find(self._dim_expr_key(a)), self._dim_find(self._dim_expr_key(b))
    if ea != eb:
      self._dim_parent[eb] = ea

  def _dim_canon_expr(self, a: ir.Expr, depth: int = 0) -> ir.Expr:
    if depth > 8:
      return a
    if isinstance(a, (ssa.Val, ir.Var)) and a.uid in self._dim_const_defs:
      return self._dim_canon_expr(self._dim_const_defs[a.uid], depth + 1)
    return a

  def _dim_expr_key(self, a: ir.Expr) -> tuple:
    ca = self._dim_canon_expr(a)
    if isinstance(ca, ir.Prim) and ca.op == "mul" and len(ca.args) == 2:
      # Normalize commutative/associative dim products (e.g. reshape dim_742 = B * T vs dim_778 = B * T)
      def _facs(e: ir.Expr, d: int = 0) -> list[tuple]:
        ce = self._dim_canon_expr(e, d)
        if d < 8 and isinstance(ce, ir.Prim) and ce.op == "mul" and len(ce.args) == 2:
          return _facs(ce.args[0], d + 1) + _facs(ce.args[1], d + 1)
        return [self._dim_find(_dim_key(ce))]

      fs = sorted(_facs(ca))
      return ("mul_bag", tuple(fs))
    return self._dim_find(_dim_key(ca))

  def _dims_equal(self, a: ir.Expr, b: ir.Expr) -> bool:
    if _same_dim(a, b):
      return True
    if self._dim_find(_dim_key(a)) == self._dim_find(_dim_key(b)):
      return True
    return self._dim_find(self._dim_expr_key(a)) == self._dim_find(self._dim_expr_key(b))

  # ---- Rematerialization resolution ---------------------------------------

  def _resolve_primal_val(self, v: ssa.Val) -> ssa.Val:
    """Return ``v`` directly if saved as a residual, or rematerialize its producer
    ``ssa.Map`` inside ``self.bwd_body`` if ``v.uid in self.remat_set``."""
    if v.uid not in self.remat_set:
      return v
    if v.uid in self.remat_cache:
      return self.remat_cache[v.uid]
    src_map = self.map_defs.get(v.uid)
    if src_map is None:
      return v
    # Recursively rematerialize any rematerializable inputs of src_map first!
    remat_sm: dict[int, ir.Expr] = {}
    for ext in _collect_external_tensor_reads(src_map):
      if ext.uid in self.remat_set:
        remat_sm[ext.uid] = self._resolve_primal_val(ext)
    cloned = _clone_ssa_stmt(src_map, {}, remat_sm, suffix="_remat")
    assert isinstance(cloned, ssa.Map)
    self.bwd_body.append(cloned)
    for orig_r, remat_r in zip(src_map.results, cloned.results):
      self.remat_cache[orig_r.uid] = remat_r
      self.remat_to_orig[remat_r.uid] = orig_r
    return self.remat_cache[v.uid]

  def _resolve_expr_remat(self, e: ir.Expr) -> ir.Expr:
    """Replace any reads of rematerializable forward tensors in ``e`` with their
    rematerialized backward copies."""
    if not self.remat_set:
      return e
    remat_map: dict[int, ir.Expr] = {}
    for node in walk_ssa_expr(e):
      if isinstance(node, ssa.Val) and node.uid in self.remat_set:
        remat_map[node.uid] = self._resolve_primal_val(node)
    if not remat_map:
      return e
    return subst_ssa_expr(e, ssa_map=remat_map)

  def _resolve_stmt_remat(self, s: ssa.Stmt) -> dict[int, ir.Expr]:
    """Return an ``ssa_map`` remapping all rematerializable forward tensors read by ``s``."""
    if not self.remat_set:
      return {}
    remat_map: dict[int, ir.Expr] = {}
    for ext in _collect_external_tensor_reads(s):
      if ext.uid in self.remat_set:
        remat_map[ext.uid] = self._resolve_primal_val(ext)
    return remat_map

  # ---- Cotangent accumulation ---------------------------------------------

  def _add_scalar_adj(self, target: ssa.Val, contrib: ir.Expr) -> None:
    target = self.remat_to_orig.get(target.uid, target)
    if target.uid in self.non_wrt_param_uids or not _is_float_val(target):
      return
    self.val_by_uid.setdefault(target.uid, target)
    t = target.dtype
    c = _cast_scalar(contrib, t)
    prev = self.adj.get(target.uid)
    if prev is None:
      self.adj[target.uid] = _emit_const(self.bwd_body, c, f"g_{target.name}")
    else:
      self.adj[target.uid] = _emit_const(self.bwd_body, _fop("add", t, prev, c), f"g_{target.name}")

  def _add_tensor_adj(self, target: ssa.Val, contrib: ssa.Val) -> None:
    target = self.remat_to_orig.get(target.uid, target)
    if target.uid in self.non_wrt_param_uids or not _is_float_val(target):
      return
    self.val_by_uid.setdefault(target.uid, target)
    assert isinstance(target.ty, TensorType)
    prev = self.adj.get(target.uid)
    if prev is None:
      self.adj[target.uid] = contrib
      return
    assert isinstance(prev, ssa.Val) and prev.is_tensor
    idx = tuple(ir.Var(f"ai{k}", Int64) for k in range(target.ty.ndim))
    t = target.dtype
    out_v = ssa.Val(f"g_{target.name}", target.ty)
    self.bwd_body.append(
      ssa.Map(
        shape=target.ty.shape,
        indices=idx,
        body=[],
        results=(out_v,),
        yields=(_fop("add", t, TensorGet(prev, idx), TensorGet(contrib, idx)),),
      )
    )
    self.adj[target.uid] = out_v

  def _ensure_tensor_adj(self, target: ssa.Val) -> ssa.Val:
    target = self.remat_to_orig.get(target.uid, target)
    self.val_by_uid.setdefault(target.uid, target)
    cur = self.adj.get(target.uid)
    if isinstance(cur, ssa.Val) and cur.is_tensor:
      return cur
    assert isinstance(target.ty, TensorType)
    z = _emit_zero_tensor(self.bwd_body, target.ty, f"g0_{target.name}")
    self.adj[target.uid] = z
    return z

  # ---- Unified Domain Pullback Emitter (Rule 1 + Rule 2) ------------------

  @staticmethod
  def _prune_local_stmts(stmts: list[ssa.Stmt], roots: Sequence[ir.Expr | None]) -> list[ssa.Stmt]:
    """Drop dead pure scalar ``ssa.Const`` / ``ir.Assign`` statements from a pullback body."""
    if not stmts:
      return stmts
    live_ssa: set[int] = set()
    live_var: set[int] = set()

    def _mark_expr(e: ir.Expr | None) -> None:
      if e is None:
        return
      for n in walk_ssa_expr(e):
        if isinstance(n, ssa.Val):
          live_ssa.add(n.uid)
        elif isinstance(n, ir.Var):
          live_var.add(n.uid)

    for r in roots:
      _mark_expr(r)

    kept_rev: list[ssa.Stmt] = []
    for st in reversed(stmts):
      if isinstance(st, ssa.Const):
        if st.result.uid not in live_ssa and not any(isinstance(n, ir.RtCall) for n in walk_ssa_expr(st.value)):
          continue
        _mark_expr(st.value)
        kept_rev.append(st)
      elif isinstance(st, ir.Assign):
        if st.var.uid not in live_var and not any(isinstance(n, ir.RtCall) for n in walk_ssa_expr(st.value)):
          continue
        _mark_expr(st.value)
        kept_rev.append(st)
      elif isinstance(st, ssa.Stmt):
        for sub in walk_ssa_stmts([st]):
          for e in ssa_stmt_reads(sub):
            _mark_expr(e)
        kept_rev.append(st)
      else:
        for sub in ir.walk_stmts([st]):
          for e in ir.stmt_exprs(sub):
            _mark_expr(e)
        kept_rev.append(st)
    kept_rev.reverse()
    return kept_rev

  def _emit_domain_pullback(
    self,
    domain_shape: tuple[ir.Expr, ...],
    domain_indices: tuple[ir.Var, ...],
    local_stmts: list[ssa.Stmt],
    pb: _DomainPullback,
    where: ir.Expr | None = None,
    pre_stmts: list[ssa.Stmt] | None = None,
  ) -> None:
    """Emit standard 5-op SSA backward ops for all tensor & scalar contributions
    collected over ``(domain_shape, domain_indices)``.

    * **Rule 1 (Pure coordinate projection / permutation)**:
      When ``TensorGet(X, coords)`` uses distinct loop vars from ``domain_indices``
      whose extents match ``X.shape``, emits:
        - ``ssa.Map(X.shape, ...)`` when no axes are reduced (elementwise / transpose),
        - ``ssa.Map(X.shape, ..., ssa.Reduce(free_shape, add, ...))`` when axes are
          reduced (broadcasts, matmul, attention contractions ``dQ, dK, dV, dP, D``!).
    * **Rule 2 (General / repeated / indirect / sliced / affine coords)**:
      Emits ``ssa.Scatter(domain_shape, Fold(add), coords, dVal, init=dX)`` —
      handling repeated gathers, partial injective slices, diagonals, and
      arbitrary indirect indexing with exact duplicate accumulation!
    """
    idx_pos = {v.uid: k for k, v in enumerate(domain_indices)}

    # Build a lightweight div-mod coordinate simplifier over ``local_stmts`` so that
    # reshape round-trips like ``flat = i * W + j; q = flat // W; r = flat - q * W``
    # resolve ``q -> i`` and ``r -> j`` and match Rule 1 (pure Map / Reduce) instead
    # of falling through to atomic Rule 2 Scatter.
    local_defs: dict[int, ir.Expr] = {}
    for st in local_stmts:
      if isinstance(st, ssa.Const):
        local_defs[st.result.uid] = st.value
      elif isinstance(st, ir.Assign):
        local_defs[st.var.uid] = st.value

    def _strip_i64(e: ir.Expr) -> ir.Expr:
      while (
        isinstance(e, ir.Cast)
        and e.type.kind == "i"
        and e.type.bits == 64
        and e.arg.type.kind == "i"
        and e.arg.type.bits == 64
      ):
        e = e.arg
      return e

    def _resolve_coord(e: ir.Expr, depth: int = 8) -> ir.Expr:
      if depth <= 0:
        return e
      cur = _strip_i64(e)
      if isinstance(cur, ir.Var) and cur.uid in idx_pos:
        return cur
      if isinstance(cur, (ir.Var, ssa.Val)) and cur.uid in local_defs:
        rhs = _strip_i64(local_defs[cur.uid])
        if isinstance(rhs, ir.Var) and rhs.uid in idx_pos:
          return rhs
        # q = floordiv(a * W + b, W) -> a when b is domain var with extent W
        if isinstance(rhs, ir.Prim) and rhs.op == "floordiv" and len(rhs.args) == 2:
          num = _strip_i64(rhs.args[0])
          den = _strip_i64(rhs.args[1])
          if isinstance(num, (ir.Var, ssa.Val)) and num.uid in local_defs:
            num = _strip_i64(local_defs[num.uid])
          if isinstance(num, ir.Prim) and num.op == "add" and len(num.args) == 2:
            a0, a1 = _strip_i64(num.args[0]), _strip_i64(num.args[1])
            for mul_t, rem_t in ((a0, a1), (a1, a0)):
              rem_r = _resolve_coord(rem_t, depth - 1)
              if (
                isinstance(rem_r, ir.Var)
                and rem_r.uid in idx_pos
                and self._dims_equal(domain_shape[idx_pos[rem_r.uid]], den)
                and isinstance(mul_t, ir.Prim)
                and mul_t.op == "mul"
                and len(mul_t.args) == 2
              ):
                m0, m1 = _strip_i64(mul_t.args[0]), _strip_i64(mul_t.args[1])
                if self._dims_equal(m1, den):
                  return _resolve_coord(m0, depth - 1)
                if self._dims_equal(m0, den):
                  return _resolve_coord(m1, depth - 1)
        # r = sub(flat, mul(q, W)) -> b when flat = a * W + b and q resolves to a
        if isinstance(rhs, ir.Prim) and rhs.op == "sub" and len(rhs.args) == 2:
          lhs = _strip_i64(rhs.args[0])
          sub_r = _strip_i64(rhs.args[1])
          if isinstance(lhs, (ir.Var, ssa.Val)) and lhs.uid in local_defs:
            lhs = _strip_i64(local_defs[lhs.uid])
          if (
            isinstance(lhs, ir.Prim)
            and lhs.op == "add"
            and len(lhs.args) == 2
            and isinstance(sub_r, ir.Prim)
            and sub_r.op == "mul"
            and len(sub_r.args) == 2
          ):
            q_e, d_e = _strip_i64(sub_r.args[0]), _strip_i64(sub_r.args[1])
            q_r = _resolve_coord(q_e, depth - 1)
            a0, a1 = _strip_i64(lhs.args[0]), _strip_i64(lhs.args[1])
            for mul_t, rem_t in ((a0, a1), (a1, a0)):
              if isinstance(mul_t, ir.Prim) and mul_t.op == "mul" and len(mul_t.args) == 2:
                m0, m1 = _strip_i64(mul_t.args[0]), _strip_i64(mul_t.args[1])
                m0_r = _resolve_coord(m0, depth - 1)
                m1_r = _resolve_coord(m1, depth - 1)
                if (_dim_key(m0_r) == _dim_key(q_r) and self._dims_equal(m1, d_e)) or (
                  _dim_key(m1_r) == _dim_key(q_r) and self._dims_equal(m0, d_e)
                ):
                  return _resolve_coord(rem_t, depth - 1)
      return e

    # Group tensor contributions by (orig_target.uid, exact coords structural key)
    grouped_tensors: list[tuple[ssa.Val, tuple[ir.Expr, ...], list[ir.Expr]]] = []
    group_map: dict[tuple, int] = {}
    for raw_tgt, raw_coords, dval in pb.tensor_contribs:
      tgt = self.remat_to_orig.get(raw_tgt.uid, raw_tgt)
      if tgt.uid in self.non_wrt_param_uids or not _is_float_val(tgt):
        continue
      coords = tuple(_resolve_coord(c) for c in raw_coords)
      key = (tgt.uid, tuple(_dim_key(c) for c in coords))
      pos = group_map.get(key)
      if pos is None:
        group_map[key] = len(grouped_tensors)
        grouped_tensors.append((tgt, coords, [dval]))
      else:
        grouped_tensors[pos][2].append(dval)

    # Hoist expensive shared adjoint expressions (e.g. ``d_h * (1 - tanh(pre)^2)`` shared
    # between ``d(x @ w1)`` and ``d(b1)``) into a single ``ssa.Map`` so downstream consumers
    # (including broadcast reductions -> column_reduce) never recompute transcendental ops!
    _EXPENSIVE_OPS = frozenset(
      {
        "tanh",
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "asinh",
        "acosh",
        "atanh",
        "sqrt",
        "rsqrt",
        "cbrt",
        "erf",
        "erfc",
        "pow",
        "lgamma",
      }
    )
    shared_dval_tensors: dict[int, ssa.Val] = {}
    if len(grouped_tensors) >= 2 and domain_shape:
      dval_counts: dict[int, int] = {}
      dval_exprs: dict[int, tuple[ir.Expr, ScalarType]] = {}
      for tgt, _, dvals in grouped_tensors:
        if len(dvals) == 1 and isinstance(dvals[0], (ir.Var, ssa.Val)):
          uid = dvals[0].uid
          dval_counts[uid] = dval_counts.get(uid, 0) + 1
          dval_exprs.setdefault(uid, (dvals[0], tgt.dtype))
      for uid, cnt in dval_counts.items():
        if cnt < 2:
          continue
        dv_expr, dv_t = dval_exprs[uid]
        pruned = self._prune_local_stmts(local_stmts, (dv_expr, where))
        has_expensive = any(
          isinstance(n, ir.Prim) and n.op in _EXPENSIVE_OPS
          for st in pruned
          for e in ssa_stmt_reads(st)
          for n in walk_ssa_expr(e)
        )
        if not has_expensive:
          continue
        vm_sh: dict[int, ir.Expr] = {}
        sm_sh: dict[int, ir.Expr] = {}
        sh_idx = tuple(ir.Var(f"si{k}", Int64) for k in range(len(domain_indices)))
        for ov, nv in zip(domain_indices, sh_idx):
          vm_sh[ov.uid] = nv
        cloned_sh = _clone_ssa_block(pruned, vm_sh, sm_sh, suffix="_sh")
        val_sh = _cast_scalar(subst_ssa_expr(dv_expr, vm_sh, sm_sh), dv_t)
        if where is not None:
          w_sh = subst_ssa_expr(where, vm_sh, sm_sh)
          val_sh = ops.select(w_sh, val_sh, _zero_const(dv_t))
        sh_ty = TensorType(dv_t, domain_shape)
        sh_val = ssa.Val("g_shared", sh_ty)
        self.bwd_body.append(ssa.Map(domain_shape, sh_idx, cloned_sh, (sh_val,), (val_sh,)))
        shared_dval_tensors[uid] = sh_val

    for tgt, coords, dvals in grouped_tensors:
      assert isinstance(tgt.ty, TensorType)
      t = tgt.dtype
      if len(dvals) == 1 and isinstance(dvals[0], (ir.Var, ssa.Val)) and dvals[0].uid in shared_dval_tensors:
        summed_dval = TensorGet(shared_dval_tensors[dvals[0].uid], domain_indices)
      else:
        summed_dval = dvals[0]
        for dv in dvals[1:]:
          summed_dval = _fop("add", t, summed_dval, dv)

      # Check Rule 1: are all coords distinct ir.Vars in domain_indices with matching shape?
      # On unit-extent axes (`tgt.ty.shape[ax] == 1`), any pure coordinate expression (e.g. `0`
      # or `b + h` from consecutive unit axes) evaluates identically to 0 and bijects onto any
      # unused unit-extent axis of `domain_shape`.
      can_rule1 = len(coords) == tgt.ty.ndim
      used_axes: list[int] = []
      if can_rule1:
        seen_ax: set[int] = set()
        # First pass: bind exact ir.Var coordinates
        bound_ax: list[int | None] = [None] * len(coords)
        for ax, c in enumerate(coords):
          if isinstance(c, ir.Var) and c.uid in idx_pos and idx_pos[c.uid] not in seen_ax:
            d_ax = idx_pos[c.uid]
            if self._dims_equal(domain_shape[d_ax], tgt.ty.shape[ax]):
              seen_ax.add(d_ax)
              bound_ax[ax] = d_ax
        # Second pass: bind unit-extent axes (`dim == 1`) with pure coords to unused unit domain axes
        for ax, c in enumerate(coords):
          if bound_ax[ax] is not None:
            continue
          if _const_int(self._dim_canon_expr(tgt.ty.shape[ax])) == 1 and not any(
            isinstance(n, TensorGet) for n in walk_ssa_expr(c)
          ):
            unit_match = next(
              (
                d_ax
                for d_ax in range(len(domain_shape))
                if d_ax not in seen_ax and _const_int(self._dim_canon_expr(domain_shape[d_ax])) == 1
              ),
              None,
            )
            if unit_match is not None:
              seen_ax.add(unit_match)
              bound_ax[ax] = unit_match
              continue
          can_rule1 = False
          break
        if can_rule1:
          used_axes = [a for a in bound_ax if a is not None]

      if can_rule1:
        free_axes = [k for k in range(len(domain_indices)) if k not in used_axes]
        vm: dict[int, ir.Expr] = {}
        sm: dict[int, ir.Expr] = {}
        out_idx = tuple(ir.Var(f"bi{k}", Int64) for k in range(len(used_axes)))
        for ax_pos, nv in zip(used_axes, out_idx):
          vm[domain_indices[ax_pos].uid] = nv

        if not free_axes:
          # Bijective identity or axis transpose -> pure ssa.Map!
          pruned_local = self._prune_local_stmts(local_stmts, (summed_dval, where))
          pre_ids = {id(st) for st in pre_stmts} if pre_stmts is not None else set()
          pruned_body_if = (
            [st for st in pruned_local if id(st) not in pre_ids] if where is not None and pre_stmts is not None else []
          )
          if where is not None and pre_stmts is not None and pruned_body_if:
            pruned_pre_if = [st for st in pruned_local if id(st) in pre_ids]
            cloned_local = _clone_ssa_block(pruned_pre_if, vm, sm, suffix="_bm")
            w_v = _emit_const(cloned_local, subst_ssa_expr(where, vm, sm), "bm_w")
            then_b = _clone_ssa_block(pruned_body_if, vm, sm, suffix="_bm")
            val_e = _cast_scalar(subst_ssa_expr(summed_dval, vm, sm), t)
            tv = _emit_const(then_b, val_e, "bm_t")
            phi_v = ssa.Val(f"bm_p_{tgt.name}", t)
            cloned_local.append(ssa.If(w_v, then_b, [], (ssa.Phi(phi_v, tv, _zero_const(t)),)))
            res_v = ssa.Val(f"g_{tgt.name}", tgt.ty)
            self.bwd_body.append(ssa.Map(tgt.ty.shape, out_idx, cloned_local, (res_v,), (phi_v,)))
            self._add_tensor_adj(tgt, res_v)
          else:
            cloned_local = _clone_ssa_block(pruned_local, vm, sm, suffix="_bm")
            val_e = _cast_scalar(subst_ssa_expr(summed_dval, vm, sm), t)
            if where is not None:
              w_e = subst_ssa_expr(where, vm, sm)
              val_e = ops.select(w_e, val_e, _zero_const(t))
            res_v = ssa.Val(f"g_{tgt.name}", tgt.ty)
            self.bwd_body.append(ssa.Map(tgt.ty.shape, out_idx, cloned_local, (res_v,), (val_e,)))
            self._add_tensor_adj(tgt, res_v)
        else:
          # Contraction / unbroadcast -> ssa.Map(tgt.shape) containing ssa.Reduce(free_shape, add)!
          free_shape = tuple(domain_shape[k] for k in free_axes)
          free_idx = tuple(ir.Var(f"rk{k}", Int64) for k in range(len(free_axes)))
          for ax_pos, nv in zip(free_axes, free_idx):
            vm[domain_indices[ax_pos].uid] = nv
          pruned_local = self._prune_local_stmts(local_stmts, (summed_dval, where))
          if where is not None and pre_stmts is not None:
            pre_ids = {id(st) for st in pre_stmts}
            cloned_pre = _clone_ssa_block([st for st in pruned_local if id(st) in pre_ids], vm, sm, suffix="_br")
            w_e = subst_ssa_expr(where, vm, sm)
            cloned_local = _clone_ssa_block([st for st in pruned_local if id(st) not in pre_ids], vm, sm, suffix="_br")
          else:
            cloned_pre = []
            cloned_local = _clone_ssa_block(pruned_local, vm, sm, suffix="_br")
            w_e = None if where is None else subst_ssa_expr(where, vm, sm)
          val_e = _cast_scalar(subst_ssa_expr(summed_dval, vm, sm), t)
          fold = _make_simple_fold("add", val_e, t, _zero_const(t), "badd")
          red_out = ssa.Val(f"gr_{tgt.name}", t)
          red_stmt = ssa.Reduce(
            free_shape, free_idx, (fold,), cloned_local, (red_out,), where=w_e, pre=cloned_pre, parallel=False
          )
          res_v = ssa.Val(f"g_{tgt.name}", tgt.ty)
          self.bwd_body.append(ssa.Map(tgt.ty.shape, out_idx, [red_stmt], (res_v,), (red_out,)))
          self._add_tensor_adj(tgt, res_v)
      else:
        # Rule 1.5: Identity-prefix + 1-axis indirect gather on a rematerializable tensor
        # (e.g. picked[i] = logits[i, tgt[i]] in z-loss / label-smoothed CCE):
        # Since the non-gather axes bijectively match domain_indices, each (i, j) cell
        # receives at most one contribution: select(eq(j, col_e), dval, 0). Emitting a
        # pure ssa.Map avoids an O(M*V) Scatter buffer and fuses directly into dLogits!
        can_onehot = False
        oh_used: dict[int, int] = {}  # tgt_ax -> dom_ax
        oh_gather_ax = -1
        if tgt.uid in self.remat_set and len(coords) == tgt.ty.ndim and tgt.ty.ndim == len(domain_indices) + 1:
          loc_defs = {st.result.uid: st.value for st in local_stmts if isinstance(st, ssa.Const)}
          ir_loc_defs = {st.var.uid: st.value for st in local_stmts if isinstance(st, ir.Assign)}

          def _unwrap_dom_var(e: ir.Expr) -> ir.Var | None:
            cur = e
            for _ in range(8):
              if isinstance(cur, ir.Var) and cur.uid in idx_pos:
                return cur
              if isinstance(cur, ssa.Val) and cur.uid in loc_defs:
                cur = loc_defs[cur.uid]
                continue
              if isinstance(cur, ir.Var) and cur.uid in ir_loc_defs:
                cur = ir_loc_defs[cur.uid]
                continue
              if isinstance(cur, ir.Cast):
                cur = cur.arg
                continue
              break
            return None

          seen_d: set[int] = set()
          ok_oh = True
          for ax, c in enumerate(coords):
            dv = _unwrap_dom_var(c)
            if (
              dv is not None
              and idx_pos[dv.uid] not in seen_d
              and self._dims_equal(domain_shape[idx_pos[dv.uid]], tgt.ty.shape[ax])
            ):
              d_ax = idx_pos[dv.uid]
              seen_d.add(d_ax)
              oh_used[ax] = d_ax
            elif oh_gather_ax < 0:
              oh_gather_ax = ax
            else:
              ok_oh = False
              break
          if ok_oh and oh_gather_ax >= 0 and len(seen_d) == len(domain_indices):
            can_onehot = True

        if can_onehot:
          vm = {}
          sm = {}
          out_idx = tuple(ir.Var(f"bi{k}", Int64) for k in range(tgt.ty.ndim))
          for tgt_ax, dom_ax in oh_used.items():
            vm[domain_indices[dom_ax].uid] = out_idx[tgt_ax]
          pruned_local = self._prune_local_stmts(local_stmts, (summed_dval, coords[oh_gather_ax], where))
          cloned_local = _clone_ssa_block(pruned_local, vm, sm, suffix="_boh")
          # Drop bounds Checks that only existed for forward gather (already checked in primal)
          cloned_local = [st for st in cloned_local if not isinstance(st, ssa.Check)]
          col_e = subst_ssa_expr(coords[oh_gather_ax], vm, sm)
          val_e = _cast_scalar(subst_ssa_expr(summed_dval, vm, sm), t)
          cond = ops.cmp("eq", out_idx[oh_gather_ax], col_e)
          if where is not None:
            w_e = subst_ssa_expr(where, vm, sm)
            cond = ops.prim("and", (w_e, cond), Bool)
          oh_val = ops.select(cond, val_e, _zero_const(t))
          res_v = ssa.Val(f"g_{tgt.name}", tgt.ty)
          self.bwd_body.append(ssa.Map(tgt.ty.shape, out_idx, cloned_local, (res_v,), (oh_val,)))
          self._add_tensor_adj(tgt, res_v)
          continue

        # Rule 2: General / repeated gather / partial slice / indirect / diagonal -> ssa.Scatter(add)!
        vm = {}
        sm = {}
        sc_idx = tuple(ir.Var(f"si{k}", Int64) for k in range(len(domain_indices)))
        for ov, nv in zip(domain_indices, sc_idx):
          vm[ov.uid] = nv
        pruned_local = self._prune_local_stmts(local_stmts, (summed_dval, *coords, where))
        cloned_local = _clone_ssa_block(pruned_local, vm, sm, suffix="_bs")
        val_e = _cast_scalar(subst_ssa_expr(summed_dval, vm, sm), t)
        dests_e = tuple(subst_ssa_expr(c, vm, sm) for c in coords)
        w_e = None if where is None else subst_ssa_expr(where, vm, sm)
        init_t = self._ensure_tensor_adj(tgt)
        out_t = ssa.Val(f"g_{tgt.name}", tgt.ty)
        self.bwd_body.append(
          ssa.Scatter(
            shape=domain_shape,
            indices=sc_idx,
            updates=(ssa.ScatterUpdate(val_e, "add"),),
            dests=dests_e,
            init_tensor=init_t,
            result=out_t,
            where=w_e,
            ordered=False,
            body=cloned_local,
          )
        )
        self.adj[tgt.uid] = out_t

    # Outer scalar contributions -> ssa.Reduce(domain_shape, add)
    for _, (sv, dvals) in pb.scalar_contribs.items():
      if sv.uid in self.non_wrt_param_uids or not _is_float_val(sv):
        continue
      t = sv.dtype
      summed = dvals[0]
      for dv in dvals[1:]:
        summed = _fop("add", t, summed, dv)
      vm = {}
      sm = {}
      r_idx = tuple(ir.Var(f"ri{k}", Int64) for k in range(len(domain_indices)))
      for ov, nv in zip(domain_indices, r_idx):
        vm[ov.uid] = nv
      pruned_local = self._prune_local_stmts(local_stmts, (summed, where))
      cloned_local = _clone_ssa_block(pruned_local, vm, sm, suffix="_bsr")
      val_e = _cast_scalar(subst_ssa_expr(summed, vm, sm), t)
      w_e = None if where is None else subst_ssa_expr(where, vm, sm)
      fold = _make_simple_fold("add", val_e, t, _zero_const(t), "bsadd")
      red_v = ssa.Val(f"gs_{sv.name}", t)
      self.bwd_body.append(ssa.Reduce(domain_shape, r_idx, (fold,), cloned_local, (red_v,), where=w_e, parallel=True))
      self._add_scalar_adj(sv, red_v)

  @staticmethod
  def _shape_depends_on_outer(
    inner_shape: tuple[ir.Expr, ...],
    outer_indices: tuple[ir.Var, ...],
    outer_pre: list[ssa.Stmt],
  ) -> bool:
    """Return True if any inner-dimension expression references ``outer_indices`` or ``outer_pre`` defs."""
    if not outer_indices and not outer_pre:
      return False
    outer_var_uids = {v.uid for v in outer_indices}
    outer_ssa_uids = {v.uid for sub in walk_ssa_stmts(outer_pre) for v in ssa_stmt_defs(sub)}
    for dim in inner_shape:
      for node in walk_ssa_expr(dim):
        if isinstance(node, ir.Var) and node.uid in outer_var_uids:
          return True
        if isinstance(node, ssa.Val) and node.uid in outer_ssa_uids:
          return True
    return False

  def _emit_dependent_domain_pullback(
    self,
    outer_shape: tuple[ir.Expr, ...],
    outer_indices: tuple[ir.Var, ...],
    outer_pre: list[ssa.Stmt],
    inner_shape_raw: tuple[ir.Expr, ...],
    red_indices: tuple[ir.Var, ...],
    local_stmts: list[ssa.Stmt],
    pb: _DomainPullback,
    *,
    where: ir.Expr | None = None,
    inner_pre_ids: set[int] | None = None,
  ) -> None:
    """Emit pullback when an inner ``ssa.Reduce`` shape depends on ``outer_indices`` / ``outer_pre``
    (e.g. ``RaggedArray`` segments, CSR sparse rows, or variable-bound triangular reductions).

    Tensor contributions are lowered as nested ``ssa.ForRange`` loops over ``outer_shape``
    carrying target adjoint buffers, with an inner ``ssa.Scatter`` over the per-row ``inner_shape``.
    Outer scalar contributions are lowered as nested parallel ``ssa.Reduce`` statements.
    """
    if not pb.tensor_contribs and not pb.scalar_contribs:
      return

    inner_local = local_stmts[len(outer_pre) :]

    # 1. Group tensor contributions by (canonical target uid, coords key)
    grouped_tensors: list[tuple[ssa.Val, tuple[ir.Expr, ...], list[ir.Expr]]] = []
    group_map: dict[tuple, int] = {}
    targets_order: list[ssa.Val] = []
    seen_tgt_uids: set[int] = set()
    for raw_tgt, coords, dval in pb.tensor_contribs:
      tgt = self.remat_to_orig.get(raw_tgt.uid, raw_tgt)
      if tgt.uid in self.non_wrt_param_uids or not _is_float_val(tgt):
        continue
      if tgt.uid not in seen_tgt_uids:
        seen_tgt_uids.add(tgt.uid)
        targets_order.append(tgt)
      key = (tgt.uid, tuple(_dim_key(c) for c in coords))
      pos = group_map.get(key)
      if pos is None:
        group_map[key] = len(grouped_tensors)
        grouped_tensors.append((tgt, coords, [dval]))
      else:
        grouped_tensors[pos][2].append(dval)

    if targets_order:
      init_adjs = [self._ensure_tensor_adj(t) for t in targets_order]

      def _build_nested_outer(
        dim: int,
        loop_vars: list[ir.Var],
        cur_inits: list[ssa.Val],
        target_block: list[ssa.Stmt],
      ) -> list[ssa.Val]:
        if dim == len(outer_shape):
          vm_o: dict[int, ir.Expr] = {ov.uid: lv for ov, lv in zip(outer_indices, loop_vars)}
          sm_o: dict[int, ir.Expr] = {}
          emitted_outer = _clone_ssa_block(outer_pre, vm_o, sm_o, suffix="_dpo")
          target_block.extend(emitted_outer)
          inner_shape = tuple(subst_ssa_expr(d, vm_o, sm_o) for d in inner_shape_raw)
          cur_by_uid: dict[int, ssa.Val] = {t.uid: v for t, v in zip(targets_order, cur_inits)}
          for tgt, coords, dvals in grouped_tensors:
            assert isinstance(tgt.ty, TensorType)
            t = tgt.dtype
            summed_dval = dvals[0]
            for dv in dvals[1:]:
              summed_dval = _fop("add", t, summed_dval, dv)
            sc_idx = tuple(ir.Var(f"dsi{k}", Int64) for k in range(len(red_indices)))
            vm_i = dict(vm_o)
            for ov, nv in zip(red_indices, sc_idx):
              vm_i[ov.uid] = nv
            sm_i = dict(sm_o)
            pruned_in = self._prune_local_stmts(inner_local, (summed_dval, *coords, where))
            cloned_in = _clone_ssa_block(pruned_in, vm_i, sm_i, suffix="_dps")
            val_e = _cast_scalar(subst_ssa_expr(summed_dval, vm_i, sm_i), t)
            dests_e = tuple(subst_ssa_expr(c, vm_i, sm_i) for c in coords)
            w_e = None if where is None else subst_ssa_expr(where, vm_i, sm_i)
            out_t = ssa.Val(f"g_{tgt.name}", tgt.ty)
            target_block.append(
              ssa.Scatter(
                shape=inner_shape,
                indices=sc_idx,
                updates=(ssa.ScatterUpdate(val_e, "add"),),
                dests=dests_e,
                init_tensor=cur_by_uid[tgt.uid],
                result=out_t,
                where=w_e,
                ordered=False,
                body=cloned_in,
              )
            )
            cur_by_uid[tgt.uid] = out_t
          return [cur_by_uid[t.uid] for t in targets_order]

        lv = ir.Var(f"dpo_i{dim}", Int64)
        iter_args = [ssa.Val(f"dp_gi{dim}_{k}", v.ty) for k, v in enumerate(cur_inits)]
        res_args = [ssa.Val(f"dp_gr{dim}_{k}", v.ty) for k, v in enumerate(cur_inits)]
        body_stmts: list[ssa.Stmt] = []
        next_args = _build_nested_outer(dim + 1, [*loop_vars, lv], iter_args, body_stmts)
        carries = tuple(
          ssa.LoopCarry(init_v, ia, nx, rs) for init_v, ia, nx, rs in zip(cur_inits, iter_args, next_args, res_args)
        )
        target_block.append(ssa.ForRange(lv, ops.ZERO, outer_shape[dim], ops.ONE, body_stmts, carries=carries))
        return res_args

      final_adjs = _build_nested_outer(0, [], init_adjs, self.bwd_body)
      for tgt, fv in zip(targets_order, final_adjs):
        self.adj[tgt.uid] = fv

    # 2. Outer scalar contributions -> nested parallel ssa.Reduce
    for _, (raw_sv, dvals) in pb.scalar_contribs.items():
      sv = self.remat_to_orig.get(raw_sv.uid, raw_sv)
      if sv.uid in self.non_wrt_param_uids or not _is_float_val(sv):
        continue
      t = sv.dtype
      summed = dvals[0]
      for dv in dvals[1:]:
        summed = _fop("add", t, summed, dv)
      o_idx = tuple(ir.Var(f"dso{k}", Int64) for k in range(len(outer_shape)))
      r_idx = tuple(ir.Var(f"dsr{k}", Int64) for k in range(len(red_indices)))
      vm_o = {ov.uid: nv for ov, nv in zip(outer_indices, o_idx)}
      sm_o: dict[int, ir.Expr] = {}
      cloned_o = _clone_ssa_block(outer_pre, vm_o, sm_o, suffix="_dso")
      inner_shape = tuple(subst_ssa_expr(d, vm_o, sm_o) for d in inner_shape_raw)
      vm_i = dict(vm_o)
      for ov, nv in zip(red_indices, r_idx):
        vm_i[ov.uid] = nv
      sm_i = dict(sm_o)
      pruned_in = self._prune_local_stmts(inner_local, (summed, where))
      if where is not None and inner_pre_ids is not None:
        cloned_in_pre = _clone_ssa_block([st for st in pruned_in if id(st) in inner_pre_ids], vm_i, sm_i, suffix="_dsr")
        w_e = subst_ssa_expr(where, vm_i, sm_i)
        cloned_in_body = _clone_ssa_block(
          [st for st in pruned_in if id(st) not in inner_pre_ids], vm_i, sm_i, suffix="_dsr"
        )
      else:
        cloned_in_pre = []
        cloned_in_body = _clone_ssa_block(pruned_in, vm_i, sm_i, suffix="_dsr")
        w_e = None if where is None else subst_ssa_expr(where, vm_i, sm_i)
      val_e = _cast_scalar(subst_ssa_expr(summed, vm_i, sm_i), t)
      in_fold = _make_simple_fold("add", val_e, t, _zero_const(t), "dsin")
      in_v = ssa.Val(f"gsi_{sv.name}", t)
      in_red = ssa.Reduce(
        inner_shape, r_idx, (in_fold,), cloned_in_body, (in_v,), where=w_e, pre=cloned_in_pre, parallel=False
      )
      out_fold = _make_simple_fold("add", in_v, t, _zero_const(t), "dsout")
      out_v = ssa.Val(f"gs_{sv.name}", t)
      self.bwd_body.append(ssa.Reduce(outer_shape, o_idx, (out_fold,), [*cloned_o, in_red], (out_v,), parallel=True))
      self._add_scalar_adj(sv, out_v)

  # ---- Local scalar-block backpropagation ---------------------------------

  def _backprop_local_stmts(
    self,
    stmts: list[ssa.Stmt],
    local_adj: dict[int, ir.Expr],
    local_out: list[ssa.Stmt],
    pb: _DomainPullback,
    internal_uids: set[int],
  ) -> None:
    """Backpropagate ``local_adj`` in reverse through pure scalar local statements."""

    def _on_ssa(v: ssa.Val, a: ir.Expr) -> None:
      if v.uid in internal_uids:
        prev = local_adj.get(v.uid)
        if prev is None:
          local_adj[v.uid] = _emit_const(local_out, a, f"la_{v.name}")
        else:
          local_adj[v.uid] = _emit_const(local_out, _fop("add", v.dtype, prev, a), f"la_{v.name}")
      elif _is_float_val(v):
        entry = pb.scalar_contribs.get(v.uid)
        if entry is None:
          pb.scalar_contribs[v.uid] = (v, [a])
        else:
          entry[1].append(a)

    def _on_var(v: ir.Var, a: ir.Expr) -> None:
      if is_float(v):
        entry = pb.var_contribs.get(v.uid)
        if entry is None:
          pb.var_contribs[v.uid] = (v, [a])
        else:
          entry[1].append(a)

    def _on_get(g: TensorGet, a: ir.Expr) -> None:
      if _is_float_val(g.tensor):
        pb.tensor_contribs.append((g.tensor, g.coords, a))

    for st in reversed(stmts):
      if isinstance(st, ssa.Const):
        adj_v = local_adj.get(st.result.uid)
        if adj_v is not None:
          backprop_ssa(st.value, adj_v, local_out, _on_ssa, _on_var, _on_get, bound=st.result)
      elif isinstance(st, ssa.If):
        active_phis = [
          (p, local_adj[p.result.uid]) for p in st.phis if p.result.uid in local_adj and _is_float_val(p.result)
        ]
        if not active_phis:
          continue

        def _sum_branch_exprs(exprs: list[ir.Expr], t: ScalarType, out_blk: list[ssa.Stmt], name: str) -> ssa.Val:
          acc = _cast_scalar(exprs[0], t)
          for ex in exprs[1:]:
            acc = _fop("add", t, acc, _cast_scalar(ex, t))
          return _emit_const(out_blk, acc, name)

        def _run_local_branch(
          branch_stmts: list[ssa.Stmt],
          is_then: bool,
          suffix: str,
        ) -> tuple[list[ssa.Stmt], dict[int, ir.Expr], _DomainPullback, set[int]]:
          sm: dict[int, ir.Expr] = {}
          cloned_br = _clone_ssa_block(branch_stmts, {}, sm, suffix=suffix)
          br_uids = {v.uid for sub in walk_ssa_stmts(cloned_br) for v in ssa_stmt_defs(sub)}
          br_out: list[ssa.Stmt] = list(cloned_br)
          br_adj: dict[int, ir.Expr] = {}
          br_pb = _DomainPullback()
          br_internal = internal_uids | br_uids

          def _br_on_ssa(v: ssa.Val, a: ir.Expr) -> None:
            if v.uid in br_internal:
              prev = br_adj.get(v.uid)
              if prev is None:
                br_adj[v.uid] = _emit_const(br_out, a, f"la_{v.name}")
              else:
                br_adj[v.uid] = _emit_const(br_out, _fop("add", v.dtype, prev, a), f"la_{v.name}")
            elif _is_float_val(v):
              entry = br_pb.scalar_contribs.get(v.uid)
              if entry is None:
                br_pb.scalar_contribs[v.uid] = (v, [a])
              else:
                entry[1].append(a)

          def _br_on_var(v: ir.Var, a: ir.Expr) -> None:
            if is_float(v):
              entry = br_pb.var_contribs.get(v.uid)
              if entry is None:
                br_pb.var_contribs[v.uid] = (v, [a])
              else:
                entry[1].append(a)

          def _br_on_get(g: TensorGet, a: ir.Expr) -> None:
            if _is_float_val(g.tensor):
              br_pb.tensor_contribs.append((g.tensor, g.coords, a))

          for p, adj_p in active_phis:
            br_val = subst_ssa_expr(p.then_val if is_then else p.else_val, {}, sm)
            backprop_ssa(br_val, adj_p, br_out, _br_on_ssa, _br_on_var, _br_on_get)

          self._backprop_local_stmts(cloned_br, br_adj, br_out, br_pb, br_internal)
          return br_out, br_adj, br_pb, br_uids

        bwd_then, then_adj, then_pb, then_uids = _run_local_branch(st.then, True, "_lbt")
        bwd_else, else_adj, else_pb, else_uids = _run_local_branch(st.orelse, False, "_lbe")
        br_local_uids = then_uids | else_uids
        bwd_phis: list[ssa.Phi] = []

        # 1. Merge outer internal ssa.Val adjoint contributions
        outer_local_updates: list[tuple[int, ssa.Val, ScalarType]] = []
        for u in dict.fromkeys([*then_adj.keys(), *else_adj.keys()]):
          if u in br_local_uids:
            continue
          tv = then_adj.get(u)
          ev = else_adj.get(u)
          sample = tv if tv is not None else ev
          assert sample is not None and isinstance(sample.type, ScalarType)
          t = sample.type.strong
          z = _zero_const(t)
          mv = ssa.Val(f"la_if_{u}", t)
          bwd_phis.append(
            ssa.Phi(
              mv,
              _cast_scalar(tv, t) if tv is not None else z,
              _cast_scalar(ev, t) if ev is not None else z,
            )
          )
          outer_local_updates.append((u, mv, t))

        # 2. Merge outer scalar contributions
        outer_scalar_updates: list[tuple[ssa.Val, ssa.Val]] = []
        for u in dict.fromkeys([*then_pb.scalar_contribs.keys(), *else_pb.scalar_contribs.keys()]):
          t_ent = then_pb.scalar_contribs.get(u)
          e_ent = else_pb.scalar_contribs.get(u)
          sv = t_ent[0] if t_ent is not None else e_ent[0]  # type: ignore[index]
          t = sv.dtype
          z = _zero_const(t)
          t_e = _sum_branch_exprs(t_ent[1], t, bwd_then, f"ls_{sv.name}") if t_ent is not None else z
          e_e = _sum_branch_exprs(e_ent[1], t, bwd_else, f"ls_{sv.name}") if e_ent is not None else z
          mv = ssa.Val(f"ls_if_{sv.name}", t)
          bwd_phis.append(ssa.Phi(mv, t_e, e_e))
          outer_scalar_updates.append((sv, mv))

        # 3. Merge outer ir.Var contributions
        outer_var_updates: list[tuple[ir.Var, ssa.Val]] = []
        for u in dict.fromkeys([*then_pb.var_contribs.keys(), *else_pb.var_contribs.keys()]):
          t_ent_v = then_pb.var_contribs.get(u)
          e_ent_v = else_pb.var_contribs.get(u)
          vv = t_ent_v[0] if t_ent_v is not None else e_ent_v[0]  # type: ignore[index]
          t = vv.type.strong
          z = _zero_const(t)
          t_e = _sum_branch_exprs(t_ent_v[1], t, bwd_then, f"lv_{vv.name}") if t_ent_v is not None else z
          e_e = _sum_branch_exprs(e_ent_v[1], t, bwd_else, f"lv_{vv.name}") if e_ent_v is not None else z
          mv = ssa.Val(f"lv_if_{vv.name}", t)
          bwd_phis.append(ssa.Phi(mv, t_e, e_e))
          outer_var_updates.append((vv, mv))

        # 4. Merge TensorGet contributions grouped by (tensor.uid, coords key)
        t_groups: dict[tuple, tuple[ssa.Val, tuple[ir.Expr, ...], list[ir.Expr]]] = {}
        e_groups: dict[tuple, tuple[ssa.Val, tuple[ir.Expr, ...], list[ir.Expr]]] = {}
        for tgt, coords, dval in then_pb.tensor_contribs:
          k = (tgt.uid, tuple(_dim_key(c) for c in coords))
          if k not in t_groups:
            t_groups[k] = (tgt, coords, [dval])
          else:
            t_groups[k][2].append(dval)
        for tgt, coords, dval in else_pb.tensor_contribs:
          k = (tgt.uid, tuple(_dim_key(c) for c in coords))
          if k not in e_groups:
            e_groups[k] = (tgt, coords, [dval])
          else:
            e_groups[k][2].append(dval)

        outer_tensor_updates: list[tuple[ssa.Val, tuple[ir.Expr, ...], ssa.Val]] = []
        for k in dict.fromkeys([*t_groups.keys(), *e_groups.keys()]):
          tg = t_groups.get(k)
          eg = e_groups.get(k)
          tgt, coords = (tg[0], tg[1]) if tg is not None else (eg[0], eg[1])  # type: ignore[index]
          t = tgt.dtype
          z = _zero_const(t)
          t_e = _sum_branch_exprs(tg[2], t, bwd_then, f"lt_{tgt.name}") if tg is not None else z
          e_e = _sum_branch_exprs(eg[2], t, bwd_else, f"lt_{tgt.name}") if eg is not None else z
          # Phi-merge any coordinate expression referencing a branch-local SSA value so
          # downstream ssa.Scatter / ssa.Map dests remain strictly in SSA scope.
          t_coords = tg[1] if tg is not None else None
          e_coords = eg[1] if eg is not None else None
          merged_coords: list[ir.Expr] = []
          for ax, c in enumerate(coords):
            uses_local = any(isinstance(n, ssa.Val) and n.uid in br_local_uids for n in walk_ssa_expr(c))
            if uses_local:
              c_ty = c.type.strong
              ct_e = t_coords[ax] if t_coords is not None else ir.Const(0, c_ty)
              ce_e = e_coords[ax] if e_coords is not None else ir.Const(0, c_ty)
              mc = ssa.Val(f"lc_if_{tgt.name}_{ax}", c_ty)
              bwd_phis.append(ssa.Phi(mc, ct_e, ce_e))
              merged_coords.append(mc)
            else:
              merged_coords.append(c)
          mv = ssa.Val(f"lt_if_{tgt.name}", t)
          bwd_phis.append(ssa.Phi(mv, t_e, e_e))
          outer_tensor_updates.append((tgt, tuple(merged_coords), mv))

        if bwd_phis:
          local_out.append(ssa.If(st.cond, bwd_then, bwd_else, tuple(bwd_phis)))
          for u, mv, t in outer_local_updates:
            prev = local_adj.get(u)
            if prev is None:
              local_adj[u] = mv
            else:
              local_adj[u] = _emit_const(local_out, _fop("add", t, prev, mv), f"la_{u}")
          for sv, mv in outer_scalar_updates:
            entry = pb.scalar_contribs.get(sv.uid)
            if entry is None:
              pb.scalar_contribs[sv.uid] = (sv, [mv])
            else:
              entry[1].append(mv)
          for vv, mv in outer_var_updates:
            entry_v = pb.var_contribs.get(vv.uid)
            if entry_v is None:
              pb.var_contribs[vv.uid] = (vv, [mv])
            else:
              entry_v[1].append(mv)
          for tgt, coords, mv in outer_tensor_updates:
            pb.tensor_contribs.append((tgt, coords, mv))
      elif isinstance(st, ssa.Check):
        continue
      elif isinstance(st, (ssa.While, ssa.ForRange)) and not any(
        _is_float_val(c.iter_arg) or _is_float_val(c.result) for c in st.carries
      ):
        continue
      else:
        raise UnsupportedError(f"unsupported local statement in SSA VJP: {type(st).__name__}")

  # ---- Top-level statement VJP dispatch -----------------------------------

  def _backprop_top_level(self, expr: ir.Expr, seed: ir.Expr, bound: ir.Expr | None = None) -> None:
    """Backpropagate a top-level scalar expression, routing both scalar and ``TensorGet`` leaves."""
    pb = _DomainPullback()
    backprop_ssa(
      expr,
      seed,
      self.bwd_body,
      self._add_scalar_adj,
      lambda v, a: None,
      lambda g, a: pb.tensor_contribs.append((g.tensor, g.coords, a)),
      bound=bound,
    )
    for raw_tgt, coords, dval in pb.tensor_contribs:
      tgt = self.remat_to_orig.get(raw_tgt.uid, raw_tgt)
      if tgt.uid in self.non_wrt_param_uids or not _is_float_val(tgt):
        continue
      assert isinstance(tgt.ty, TensorType)
      init_t = self._ensure_tensor_adj(tgt)
      out_t = ssa.Val(f"g_{tgt.name}", tgt.ty)
      cur_val = _fop("add", tgt.dtype, TensorGet(init_t, coords), _cast_scalar(dval, tgt.dtype))
      self.bwd_body.append(SetItem(out_t, init_t, coords, cur_val))
      self.adj[tgt.uid] = out_t

  def _vjp_stmt(self, s: ssa.Stmt) -> None:
    if isinstance(s, ssa.Const):
      adj_v = self.adj.get(s.result.uid)
      if adj_v is None or not _is_float_val(s.result):
        return
      val = self._resolve_expr_remat(s.value)
      self._backprop_top_level(val, adj_v, bound=s.result if s.result.uid not in self.remat_set else None)
      return

    if isinstance(s, ssa.LiteralTensor):
      adj_t = self.adj.get(s.result.uid)
      if adj_t is None or s.fill_value is None or not _is_float_val(s.result):
        return
      assert isinstance(adj_t, ssa.Val) and isinstance(s.result.ty, TensorType)
      idx = tuple(ir.Var(f"lf{k}", Int64) for k in range(s.result.ty.ndim))
      fold = _make_simple_fold("add", TensorGet(adj_t, idx), s.result.dtype, _zero_const(s.result.dtype), "lfa")
      sum_v = ssa.Val(f"glf_{s.result.name}", s.result.dtype)
      self.bwd_body.append(ssa.Reduce(s.result.ty.shape, idx, (fold,), [], (sum_v,), parallel=True))
      fv = self._resolve_expr_remat(s.fill_value)
      self._backprop_top_level(fv, sum_v)
      return

    if isinstance(s, ssa.Check):
      return

    if isinstance(s, SliceView):
      adj_r = self.adj.get(s.result.uid)
      if adj_r is None or not _is_float_val(s.result):
        return
      assert isinstance(adj_r, ssa.Val) and isinstance(s.result.ty, TensorType) and isinstance(s.base.ty, TensorType)
      idx = tuple(ir.Var(f"sv{k}", Int64) for k in range(s.result.ty.ndim))
      dests = tuple(
        ops.iadd(st, iv if _is_const_val(step, 1) else ops.imul(iv, step))
        for st, step, iv in zip(s.starts, s.steps, idx)
      )
      base_orig = self.remat_to_orig.get(s.base.uid, s.base)
      if base_orig.uid in self.non_wrt_param_uids or not _is_float_val(base_orig):
        return
      init_b = self._ensure_tensor_adj(base_orig)
      out_b = ssa.Val(f"g_{base_orig.name}", base_orig.ty)
      self.bwd_body.append(
        ssa.Scatter(
          shape=s.result.ty.shape,
          indices=idx,
          updates=(ssa.ScatterUpdate(TensorGet(adj_r, idx), "add"),),
          dests=dests,
          init_tensor=init_b,
          result=out_b,
          ordered=False,
        )
      )
      self.adj[base_orig.uid] = out_b
      return

    if isinstance(s, SetItem):
      adj_r = self.adj.get(s.result.uid)
      if adj_r is None or not _is_float_val(s.result):
        return
      assert isinstance(adj_r, ssa.Val) and isinstance(s.result.ty, TensorType) and isinstance(s.base.ty, TensorType)
      # 1. Extract overwritten item cotangent -> s.value
      d_val = _emit_const(self.bwd_body, TensorGet(adj_r, s.coords), "g_si_val")
      val_e = self._resolve_expr_remat(s.value)
      self._backprop_top_level(val_e, d_val)
      # 2. Zero-masked pass-through to s.base
      masked_b = ssa.Val(f"g_{s.base.name}_m", s.base.ty)
      self.bwd_body.append(SetItem(masked_b, adj_r, s.coords, _zero_const(s.base.dtype)))
      self._add_tensor_adj(s.base, masked_b)
      return

    if isinstance(s, SetSlice):
      adj_r = self.adj.get(s.result.uid)
      if adj_r is None or not _is_float_val(s.result):
        return
      assert isinstance(adj_r, ssa.Val) and isinstance(s.result.ty, TensorType) and isinstance(s.base.ty, TensorType)
      sl_shape = (
        s.value.ty.shape
        if isinstance(s.value, ssa.Val) and isinstance(s.value.ty, TensorType)
        else tuple(_slice_len(a, b, st) for a, b, st in zip(s.starts, s.stops, s.steps))
      )
      sl_ty = TensorType(s.result.dtype, sl_shape)
      d_sl = ssa.Val("g_ss_sl", sl_ty)
      self.bwd_body.append(SliceView(d_sl, adj_r, s.starts, s.stops, s.steps, view_of=adj_r))
      if isinstance(s.value, ssa.Val) and s.value.is_tensor:
        self._add_tensor_adj(s.value, d_sl)
      elif is_float(s.value):
        idx = tuple(ir.Var(f"ssv{k}", Int64) for k in range(len(sl_shape)))
        fold = _make_simple_fold("add", TensorGet(d_sl, idx), s.result.dtype, _zero_const(s.result.dtype), "sssum")
        sum_v = ssa.Val("g_ss_val", s.result.dtype)
        self.bwd_body.append(ssa.Reduce(sl_shape, idx, (fold,), [], (sum_v,), parallel=True))
        val_e = self._resolve_expr_remat(s.value)
        self._backprop_top_level(val_e, sum_v)
      # Zero-masked pass-through to s.base
      masked_b = ssa.Val(f"g_{s.base.name}_m", s.base.ty)
      self.bwd_body.append(SetSlice(masked_b, adj_r, s.starts, s.stops, s.steps, _zero_const(s.base.dtype)))
      self._add_tensor_adj(s.base, masked_b)
      return

    if isinstance(s, ssa.Map):
      self._vjp_map(s)
      return

    if isinstance(s, ssa.Reduce):
      self._vjp_reduce(
        s,
        outer_shape=(),
        outer_indices=(),
        outer_pre=[],
        d_outs=tuple(self.adj.get(r.uid) for r in s.results),
        primal_outs=s.results,
      )
      return

    if isinstance(s, ssa.Recur):
      self._vjp_recur(s)
      return

    if isinstance(s, ssa.Expand):
      self._vjp_expand(s)
      return

    if isinstance(s, ssa.Scatter):
      self._vjp_scatter(s)
      return

    if isinstance(s, ssa.If):
      self._vjp_if(s)
      return

    if isinstance(s, ssa.StopGrad):
      return

    if isinstance(s, ssa.Checkpoint):
      self._vjp_checkpoint(s)
      return

    if isinstance(s, ssa.CustomAD):
      self._vjp_custom_ad(s)
      return

    if isinstance(s, ssa.CallSub):
      self._vjp_callsub(s)
      return

    if isinstance(s, ssa.ForRange):
      self._vjp_for_range(s)
      return

    if isinstance(s, ssa.While):
      self._vjp_while(s)
      return

    raise UnsupportedError(f"ssa_vjp does not support {type(s).__name__}")

  def _register_callsub_locs(self, block: list[ssa.Stmt]) -> None:
    """Record ``(owning_block, index)`` for every ``ssa.CallSub`` in ``block`` and nested blocks."""
    for pos, st in enumerate(block):
      if isinstance(st, ssa.CallSub):
        self._callsub_loc[id(st)] = (block, pos)
      elif isinstance(st, ssa.If):
        self._register_callsub_locs(st.then)
        self._register_callsub_locs(st.orelse)
      elif isinstance(st, (ssa.ForRange, ssa.While, ssa.Checkpoint)):
        self._register_callsub_locs(st.body)
        if isinstance(st, ssa.While):
          self._register_callsub_locs(st.cond_body)
      elif isinstance(st, ssa.CustomAD):
        self._register_callsub_locs(st.primal_body)

  def _remap_inert_callsubs(self, block: list[ssa.Stmt]) -> None:
    """Remap any un-differentiated ``ssa.CallSub`` in ``block`` (and nested blocks) to ``out_subfunctions``."""
    for pos, st in enumerate(block):
      if isinstance(st, ssa.CallSub):
        if id(st) in self._callsub_rewritten_ids:
          continue
        orig_idx = st.sub_idx
        if orig_idx not in self._inert_sub_cache:
          orig_sub = self.fn.subfunctions[orig_idx]
          if isinstance(orig_sub, ssa.Function):
            self._inert_sub_cache[orig_idx] = self._append_sub_with_nested(orig_sub)
          else:
            self._inert_sub_cache[orig_idx] = len(self.out_subfunctions)
            self.out_subfunctions.append(orig_sub)
        remapped = ssa.CallSub(self._inert_sub_cache[orig_idx], st.args, st.outs, st.slot_base)
        self._callsub_rewritten_ids.add(id(remapped))
        block[pos] = remapped
      elif isinstance(st, ssa.If):
        self._remap_inert_callsubs(st.then)
        self._remap_inert_callsubs(st.orelse)
      elif isinstance(st, (ssa.ForRange, ssa.While, ssa.Checkpoint)):
        self._remap_inert_callsubs(st.body)
        if isinstance(st, ssa.While):
          self._remap_inert_callsubs(st.cond_body)
      elif isinstance(st, ssa.CustomAD):
        self._remap_inert_callsubs(st.primal_body)

  def _append_sub_with_nested(self, sub: ssa.Function) -> int:
    """Append ``sub`` (and any nested modular subfunctions it calls) into ``self.out_subfunctions``."""
    if not sub.subfunctions:
      idx = len(self.out_subfunctions)
      self.out_subfunctions.append(sub)
      return idx
    nested_map: dict[int, int] = {}
    for ni, nsub in enumerate(sub.subfunctions):
      if isinstance(nsub, ssa.Function):
        nested_map[ni] = self._append_sub_with_nested(nsub)
      else:
        nested_map[ni] = len(self.out_subfunctions)
        self.out_subfunctions.append(nsub)
    for st in walk_ssa_stmts(sub.body):
      if isinstance(st, ssa.CallSub):
        st.sub_idx = nested_map[st.sub_idx]
    sub.subfunctions = []
    idx = len(self.out_subfunctions)
    self.out_subfunctions.append(sub)
    return idx

  def _build_modular_vjp_pair(self, sub_idx: int, wrt_sub: tuple[int, ...]) -> tuple:
    """Differentiate ``self.fn.subfunctions[sub_idx]`` ONCE into ``(sub_fwd, sub_vjp)``.

    ``sub_fwd`` returns ``(*primal_results, *minimal_saved_intermediates)``.
    ``sub_vjp`` takes ``(zero-copy param/primal residuals, saved intermediates, float out cotangents)``
    with all scalar parameters ordered before tensor parameters so every tensor shape/layout is in scope,
    and returns the ``len(wrt_sub)`` input cotangents.
    """
    sub_fn = self.fn.subfunctions[sub_idx]
    assert isinstance(sub_fn, ssa.Function)
    raw_vjp = ssa_vjp(
      sub_fn,
      wrt=wrt_sub,
      rematerialize=self.rematerialize,
      return_primals=True,
      name=f"{sub_fn.name}_vjp",
    )
    n_in = len(sub_fn.params)
    n_out = len(sub_fn.results)
    primal_params = list(raw_vjp.params[:n_in])
    cot_params = list(raw_vjp.params[n_in:])
    n_fwd = int((getattr(raw_vjp, "_ssa_ad_meta", None) or {}).get("n_fwd_stmts", 0))
    fwd_stmts = list(raw_vjp.body[:n_fwd])
    bwd_stmts = list(raw_vjp.body[n_fwd:])
    primal_results = list(raw_vjp.results[:n_out])
    grad_results = list(raw_vjp.results[n_out:])

    # Ensure every primal and gradient result is a clean ssa.Val
    for k, r in enumerate(primal_results):
      if not isinstance(r, ssa.Val):
        assert isinstance(r, ir.Expr)
        rv = ssa.Val(f"pr{k}", r.type.strong)
        fwd_stmts.append(ssa.Const(rv, r))
        primal_results[k] = rv
    for k, g in enumerate(grad_results):
      if not isinstance(g, ssa.Val):
        assert isinstance(g, ir.Expr)
        gv = ssa.Val(f"gr{k}", g.type.strong)
        bwd_stmts.append(ssa.Const(gv, g))
        grad_results[k] = gv

    # Identify all forward ssa.Vals defined in primal_params or fwd_stmts
    fwd_val_by_uid: dict[int, ssa.Val] = {}
    for p in primal_params:
      if isinstance(p, ssa.Val):
        fwd_val_by_uid[p.uid] = p
    fwd_def_order: list[ssa.Val] = []
    seen_fwd_def: set[int] = set(fwd_val_by_uid.keys())
    for st in fwd_stmts:
      for sub_st in walk_ssa_stmts([st]):
        for dv in ssa_stmt_defs(sub_st):
          fwd_val_by_uid[dv.uid] = dv
          if dv.uid not in seen_fwd_def:
            seen_fwd_def.add(dv.uid)
            fwd_def_order.append(dv)

    # Active float cotangents accepted by sub_vjp
    active_cot_out_indices = [k for k, r in enumerate(sub_fn.results) if isinstance(r, ssa.Val) and _is_float_val(r)]

    # Collect transitive closure of all forward ssa.Val uids needed by bwd_stmts / grad_results / cot_params
    needed_uids: set[int] = set()

    def _add_expr_uids(e: ir.Expr) -> None:
      for n in walk_ssa_expr(e):
        if isinstance(n, ssa.Val):
          needed_uids.add(n.uid)

    for st in bwd_stmts:
      for sub_st in walk_ssa_stmts([st]):
        for e in ssa_stmt_reads(sub_st):
          _add_expr_uids(e)
        for dv in ssa_stmt_defs(sub_st):
          if isinstance(dv.ty, TensorType):
            for d in dv.ty.shape:
              _add_expr_uids(d)
    for g in grad_results:
      _add_expr_uids(g)
      if isinstance(g, ssa.Val) and isinstance(g.ty, TensorType):
        for d in g.ty.shape:
          _add_expr_uids(d)
    for k in active_cot_out_indices:
      cp = cot_params[k]
      if isinstance(cp, ssa.Val) and isinstance(cp.ty, TensorType):
        for d in cp.ty.shape:
          _add_expr_uids(d)

    # Identify top-level pure scalar shape/index ssa.Const definitions in fwd_stmts so cheap
    # symbolic shape derivations (e.g. `dim = x_d0 * x_d1`, `head_dim = x_d2 // n_head`) stay
    # algebraically transparent inside sub_vjp instead of arriving as opaque saved parameters
    # (which would otherwise block bijective scatter promotion & dead-zero-alloc elision!).
    def _is_pure_scalar_shape_expr(e: ir.Expr) -> bool:
      n_nodes = 0
      for node in walk_ssa_expr(e):
        n_nodes += 1
        if n_nodes > 16 or isinstance(node, (TensorGet, ir.Load, ir.RtCall)):
          return False
      return True

    param_uid_to_idx = {p.uid: i for i, p in enumerate(primal_params) if isinstance(p, ssa.Val)}
    primal_out_uid_to_idx = {r.uid: i for i, r in enumerate(primal_results) if isinstance(r, ssa.Val)}

    pure_scalar_consts: dict[int, ssa.Const] = {}
    pure_scalar_order: list[ssa.Const] = []
    for st in fwd_stmts:
      if isinstance(st, ssa.Const) and st.result.is_scalar and _is_pure_scalar_shape_expr(st.value):
        pure_scalar_consts[st.result.uid] = st
        pure_scalar_order.append(st)

    remat_scalar_uids: set[int] = set()
    base_avail_uids = set(param_uid_to_idx.keys()) | set(primal_out_uid_to_idx.keys())
    while True:
      added_remat = False
      for st in pure_scalar_order:
        uid = st.result.uid
        if uid in remat_scalar_uids or uid in base_avail_uids:
          continue
        deps = {n.uid for n in walk_ssa_expr(st.value) if isinstance(n, ssa.Val)}
        if deps <= (base_avail_uids | remat_scalar_uids):
          remat_scalar_uids.add(uid)
          added_remat = True
      if not added_remat:
        break

    # Transitive shape + param_layout + rematerializable scalar closure over needed forward values
    while True:
      before = len(needed_uids)
      for u in list(needed_uids):
        if u in remat_scalar_uids:
          _add_expr_uids(pure_scalar_consts[u].value)
        fv = fwd_val_by_uid.get(u)
        if fv is None:
          continue
        if isinstance(fv.ty, TensorType):
          for d in fv.ty.shape:
            _add_expr_uids(d)
        if u in raw_vjp.param_layouts:
          off_e, str_es = raw_vjp.param_layouts[u]
          _add_expr_uids(off_e)
          for se in str_es:
            _add_expr_uids(se)
      if len(needed_uids) == before:
        break

    needed_fwd = needed_uids & set(fwd_val_by_uid.keys())

    # Only inline pure scalar shape defs whose expanded expression stays compact (<= 24 AST nodes).
    def _expr_size(e: ir.Expr) -> int:
      return sum(1 for _ in walk_ssa_expr(e))

    res_param_indices = [i for i, p in enumerate(primal_params) if isinstance(p, ssa.Val) and p.uid in needed_fwd]
    res_out_indices = [
      i
      for i, r in enumerate(primal_results)
      if isinstance(r, ssa.Val) and r.uid in needed_fwd and r.uid not in param_uid_to_idx
    ]
    # Tentatively expand remat_scalar_uids to drop any oversized expression back into saved residuals.
    remat_probe_env: dict[int, ir.Expr] = {p.uid: p for p in primal_params if isinstance(p, ssa.Val)}
    for r in primal_results:
      if isinstance(r, ssa.Val):
        remat_probe_env.setdefault(r.uid, r)
    kept_remat_uids: set[int] = set()
    for st in pure_scalar_order:
      u = st.result.uid
      if u not in remat_scalar_uids or u not in needed_fwd:
        continue
      expanded = subst_ssa_expr(st.value, {}, remat_probe_env)
      if _expr_size(expanded) <= 24:
        remat_probe_env[u] = expanded
        kept_remat_uids.add(u)
      else:
        remat_probe_env[u] = st.result

    raw_saved = [
      v
      for v in fwd_def_order
      if v.uid in needed_fwd
      and v.uid not in param_uid_to_idx
      and v.uid not in primal_out_uid_to_idx
      and v.uid not in kept_remat_uids
    ]
    # Order saved residuals with scalars BEFORE tensors so dynamic shape dims precede tensors!
    res_saved_vals = [v for v in raw_saved if v.is_scalar] + [v for v in raw_saved if not v.is_scalar]

    # Build sub_fwd: returns (*primal_results, *res_saved_vals)
    sub_fwd = ssa.Function(
      name=f"{sub_fn.name}_fwd",
      params=primal_params,
      body=fwd_stmts,
      results=[*primal_results, *res_saved_vals],
      loc=sub_fn.loc,
      dim_facts=dict(raw_vjp.dim_facts),
      dim_samples=dict(raw_vjp.dim_samples),
      order_guards=list(raw_vjp.order_guards),
      dim_guards=set(raw_vjp.dim_guards),
      subfunctions=list(raw_vjp.subfunctions),
      param_layouts=dict(raw_vjp.param_layouts),
    )

    # Build sub_vjp: order ALL scalar params before ALL tensor params!
    raw_specs: list[tuple[str, int, ssa.Val]] = []
    for p_idx in res_param_indices:
      pv = primal_params[p_idx]
      assert isinstance(pv, ssa.Val)
      raw_specs.append(("param", p_idx, pv))
    for r_idx in res_out_indices:
      rv = primal_results[r_idx]
      assert isinstance(rv, ssa.Val)
      raw_specs.append(("primal_out", r_idx, rv))
    for s_idx, sv in enumerate(res_saved_vals):
      raw_specs.append(("saved", s_idx, sv))
    for k in active_cot_out_indices:
      cp = cot_params[k]
      assert isinstance(cp, ssa.Val)
      raw_specs.append(("cot", k, cp))

    bwd_specs = [sp for sp in raw_specs if sp[2].is_scalar] + [sp for sp in raw_specs if not sp[2].is_scalar]

    bwd_sm: dict[int, ir.Expr] = {}
    bwd_params: list[ssa.Val] = []
    bwd_dim_samples: dict[int, int] = {}
    bwd_dim_facts: dict[int, tuple] = {}
    # Pass 1: bind scalar bwd_params first, then populate rematerialized scalar shape expressions
    # so tensor parameter shapes in Pass 2 directly inherit transparent algebraic dims!
    for _kind, _idx, orig in bwd_specs:
      if orig.is_scalar:
        npv = ssa.Val(f"bp_{orig.name}", orig.ty)
        bwd_sm[orig.uid] = npv
        bwd_params.append(npv)
        if orig.uid in raw_vjp.dim_samples:
          bwd_dim_samples[npv.uid] = raw_vjp.dim_samples[orig.uid]
        if orig.uid in raw_vjp.dim_facts:
          bwd_dim_facts[npv.uid] = raw_vjp.dim_facts[orig.uid]
    for st in pure_scalar_order:
      u = st.result.uid
      if u in kept_remat_uids:
        bwd_sm[u] = subst_ssa_expr(st.value, {}, bwd_sm)
    for _kind, _idx, orig in bwd_specs:
      if not orig.is_scalar:
        npv = ssa.Val(f"bp_{orig.name}", _clone_ssa_ty(orig.ty, {}, bwd_sm))
        bwd_sm[orig.uid] = npv
        bwd_params.append(npv)
        if orig.uid in raw_vjp.dim_samples:
          bwd_dim_samples[npv.uid] = raw_vjp.dim_samples[orig.uid]
        if orig.uid in raw_vjp.dim_facts:
          bwd_dim_facts[npv.uid] = raw_vjp.dim_facts[orig.uid]

    # Propagate pure scalar dimension-equality Checks from fwd_stmts whose operands resolve
    # into bwd_sm (transitively through fwd `eq(a, b)` Checks and pure scalar `ssa.Const`s)
    # so IndexFacts inside sub_vjp knows cross-parameter equalities (e.g. causal_d0 == x_d1,
    # B*T*H*head_dim == B*T*C for reshape bijective promotion and dead-zero-alloc elision).
    def _is_pure_scalar_check(e: ir.Expr) -> bool:
      return not any(isinstance(node, (TensorGet, ir.Load, ir.RtCall)) for node in walk_ssa_expr(e))

    check_sm: dict[int, ir.Expr] = dict(bwd_sm)
    while True:
      progressed = False
      for st in fwd_stmts:
        if isinstance(st, ssa.Check) and isinstance(st.cond, ir.Prim) and st.cond.op == "eq" and len(st.cond.args) == 2:
          lhs, rhs = st.cond.args
          if isinstance(lhs, ssa.Val) and isinstance(rhs, ssa.Val):
            if lhs.uid in check_sm and rhs.uid not in check_sm:
              check_sm[rhs.uid] = check_sm[lhs.uid]
              progressed = True
            elif rhs.uid in check_sm and lhs.uid not in check_sm:
              check_sm[lhs.uid] = check_sm[rhs.uid]
              progressed = True
        elif isinstance(st, ssa.Const) and st.result.is_scalar and st.result.uid not in check_sm:
          if _is_pure_scalar_shape_expr(st.value):
            deps = {n.uid for n in walk_ssa_expr(st.value) if isinstance(n, ssa.Val)}
            if deps <= set(check_sm.keys()):
              exp_v = subst_ssa_expr(st.value, {}, check_sm)
              if _expr_size(exp_v) <= 24:
                check_sm[st.result.uid] = exp_v
                progressed = True
      if not progressed:
        break

    bwd_dim_checks: list[ssa.Stmt] = []
    for st in fwd_stmts:
      if isinstance(st, ssa.Check) and _is_pure_scalar_check(st.cond):
        c_reads = {n.uid for n in walk_ssa_expr(st.cond) if isinstance(n, ssa.Val)}
        if c_reads and c_reads <= set(check_sm.keys()):
          new_cond = subst_ssa_expr(st.cond, {}, check_sm)
          if (
            isinstance(new_cond, ir.Prim)
            and new_cond.op == "eq"
            and len(new_cond.args) == 2
            and ir.same(new_cond.args[0], new_cond.args[1])
          ):
            continue
          c_args = tuple(subst_ssa_expr(a, {}, check_sm) for a in st.args)
          bwd_dim_checks.append(ssa.Check(new_cond, st.err, c_args))

    cloned_bwd_body = [*bwd_dim_checks, *_clone_ssa_block(bwd_stmts, {}, bwd_sm)]
    cloned_grad_results = [subst_ssa_expr(g, {}, bwd_sm) for g in grad_results]
    for k, cg in enumerate(cloned_grad_results):
      if not isinstance(cg, ssa.Val):
        gv = ssa.Val(f"bg{k}", cg.type.strong)
        cloned_bwd_body.append(ssa.Const(gv, cg))
        cloned_grad_results[k] = gv

    vjp_layouts: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...]]] = {}
    for orig_u, (off_e, str_es) in raw_vjp.param_layouts.items():
      mapped = bwd_sm.get(orig_u)
      if isinstance(mapped, ssa.Val):
        vjp_layouts[mapped.uid] = (
          subst_ssa_expr(off_e, {}, bwd_sm),
          tuple(subst_ssa_expr(se, {}, bwd_sm) for se in str_es),
        )

    sub_vjp = ssa.Function(
      name=f"{sub_fn.name}_bwd",
      params=bwd_params,  # type: ignore[arg-type]
      body=cloned_bwd_body,
      results=cloned_grad_results,  # type: ignore[arg-type]
      loc=sub_fn.loc,
      dim_facts=bwd_dim_facts,
      dim_samples=bwd_dim_samples,
      order_guards=list(raw_vjp.order_guards),
      dim_guards=set(raw_vjp.dim_guards),
      subfunctions=list(raw_vjp.subfunctions),
      param_layouts=vjp_layouts,
    )

    fwd_idx = self._append_sub_with_nested(sub_fwd)
    vjp_idx = self._append_sub_with_nested(sub_vjp)
    remat_fwd_exprs = tuple(
      (st.result.uid, remat_probe_env[st.result.uid]) for st in pure_scalar_order if st.result.uid in kept_remat_uids
    )
    entry = (
      fwd_idx,
      vjp_idx,
      sub_fwd,
      res_saved_vals,
      tuple((kind, idx) for kind, idx, _ in bwd_specs),
      wrt_sub,
      remat_fwd_exprs,
    )
    return entry

  def _vjp_callsub(self, s: ssa.CallSub) -> None:
    """Reverse-mode VJP for a modular ``ssa.CallSub`` (differentiating each unique subfunction ONCE)."""
    if not (0 <= s.sub_idx < len(self.fn.subfunctions)):
      raise UnsupportedError(f"ssa_vjp: invalid CallSub index {s.sub_idx}")
    sub_fn = self.fn.subfunctions[s.sub_idx]
    if not isinstance(sub_fn, ssa.Function):
      raise UnsupportedError("ssa_vjp does not support non-SSA CallSub")

    # Skip backward pass if no float output has an active cotangent
    if not any(o.uid in self.adj and _is_float_val(o) for o in s.outs):
      return

    # Determine active float inputs at this call site
    wrt_sub = tuple(
      i
      for i, (p, a) in enumerate(zip(sub_fn.params, s.args))
      if isinstance(p, ssa.Val)
      and _is_float_val(p)
      and any(isinstance(n, ssa.Val) and n.uid in self._active_uids for n in walk_ssa_expr(a))
    )
    if not wrt_sub:
      return

    cache_key = (s.sub_idx, wrt_sub)
    entry = self._vjp_sub_cache.get(cache_key)
    if entry is None:
      entry = self._build_modular_vjp_pair(s.sub_idx, wrt_sub)
      self._vjp_sub_cache[cache_key] = entry
    fwd_idx, vjp_idx, sub_fwd, res_saved_vals, bwd_arg_specs, _wrt, remat_fwd_exprs = entry

    # Build caller ssa.Vals for saved intermediate residuals returned by sub_fwd
    fwd_sm: dict[int, ir.Expr] = {sp.uid: sa for sp, sa in zip(sub_fwd.params, s.args) if isinstance(sp, ssa.Val)}
    for sr, co in zip(sub_fwd.results[: len(s.outs)], s.outs):
      if isinstance(sr, ssa.Val) and sr.is_scalar:
        fwd_sm[sr.uid] = co
    for r_uid, r_expr in remat_fwd_exprs:
      fwd_sm[r_uid] = subst_ssa_expr(r_expr, {}, fwd_sm)

    caller_saved_vals: list[ssa.Val] = []
    for rv in res_saved_vals:
      cv = ssa.Val(f"{rv.name}_c", _clone_ssa_ty(rv.ty, {}, fwd_sm))
      fwd_sm[rv.uid] = cv
      self.val_by_uid[cv.uid] = cv
      caller_saved_vals.append(cv)

    # Upgrade forward CallSub in its owning block (top-level fwd_body or nested branch/checkpoint)
    loc = self._callsub_loc.get(id(s))
    if loc is not None:
      blk, pos = loc
      upgraded = ssa.CallSub(fwd_idx, s.args, (*s.outs, *caller_saved_vals), s.slot_base)
      blk[pos] = upgraded
      self._callsub_rewritten_ids.add(id(upgraded))
    elif caller_saved_vals:
      raise UnsupportedError("ssa_vjp: modular CallSub requiring saved residuals inside untracked block")

    # Assemble backward CallSub arguments in sub_vjp.params order
    vjp_args: list[ir.Expr] = []
    for kind, idx in bwd_arg_specs:
      if kind == "param":
        arg_e = s.args[idx]
        if isinstance(arg_e, ssa.Val) and arg_e.uid in self.remat_set:
          arg_e = self._resolve_primal_val(arg_e)
        vjp_args.append(arg_e)
      elif kind == "primal_out":
        vjp_args.append(s.outs[idx])
      elif kind == "saved":
        vjp_args.append(caller_saved_vals[idx])
      elif kind == "cot":
        out_v = s.outs[idx]
        ct = self.adj.get(out_v.uid)
        if ct is None:
          if out_v.is_tensor:
            assert isinstance(out_v.ty, TensorType)
            ct = _emit_zero_tensor(self.bwd_body, out_v.ty, f"gz_{out_v.name}")
          else:
            ct = _zero_const(out_v.dtype)
        elif not isinstance(ct, ssa.Val):
          ct_v = ssa.Val(f"ct_{out_v.name}", out_v.dtype)
          self.bwd_body.append(ssa.Const(ct_v, _cast_scalar(ct, out_v.dtype)))
          ct = ct_v
        vjp_args.append(ct)

    # Emit CallSub to sub_vjp returning input cotangents for wrt_sub
    caller_in_cts: list[ssa.Val] = []
    for p_idx in wrt_sub:
      arg_e = s.args[p_idx]
      p_sub = sub_fn.params[p_idx]
      pname = p_sub.name if isinstance(p_sub, ssa.Val) else f"p{p_idx}"
      ct_ty = arg_e.ty if isinstance(arg_e, ssa.Val) else arg_e.type.strong
      in_ct = ssa.Val(f"g_{pname}", ct_ty)
      caller_in_cts.append(in_ct)

    bwd_call = ssa.CallSub(vjp_idx, tuple(vjp_args), tuple(caller_in_cts), s.slot_base)
    self._callsub_rewritten_ids.add(id(bwd_call))
    self.bwd_body.append(bwd_call)

    # Accumulate returned input cotangents into caller adjoints
    for p_idx, in_ct in zip(wrt_sub, caller_in_cts):
      arg_e = s.args[p_idx]
      if isinstance(arg_e, ssa.Val) and arg_e.is_tensor:
        self._add_tensor_adj(arg_e, in_ct)
      elif is_float(arg_e):
        self._backprop_top_level(self._resolve_expr_remat(arg_e), in_ct)

  def _vjp_checkpoint(self, s: ssa.Checkpoint) -> None:
    if not any(r.uid in self.adj and _is_float_val(r) for r in s.results):
      return
    remat_sm: dict[int, ir.Expr] = {}
    if self.remat_set:
      for st in s.body:
        for ext in _collect_external_tensor_reads(st):
          if ext.uid in self.remat_set and ext.uid not in remat_sm:
            remat_sm[ext.uid] = self._resolve_primal_val(ext)
    sm: dict[int, ir.Expr] = dict(remat_sm)
    cloned_body = _clone_ssa_block(s.body, {}, sm, suffix="_ck")
    for sub in walk_ssa_stmts(cloned_body):
      for v in ssa_stmt_defs(sub):
        self.val_by_uid[v.uid] = v
    self.bwd_body.extend(cloned_body)
    self._register_callsub_locs(self.bwd_body)
    for r, y in zip(s.results, s.yields):
      dr = self.adj.get(r.uid)
      if dr is None or not _is_float_val(r):
        continue
      cy = subst_ssa_expr(y, {}, sm)
      if r.is_tensor:
        assert isinstance(cy, ssa.Val) and isinstance(dr, ssa.Val)
        self._add_tensor_adj(cy, dr)
      else:
        self._backprop_top_level(self._resolve_expr_remat(cy), dr)
    for st in reversed(cloned_body):
      self._vjp_stmt(st)

  def _vjp_custom_ad(self, s: ssa.CustomAD) -> None:
    has_out_adj = any(o.uid in self.adj and _is_float_val(o) for o in s.outputs)
    has_res_adj = any(r.uid in self.adj and _is_float_val(r) for r in s.residuals)
    if not has_out_adj and not has_res_adj:
      return
    remaining_res: list[ssa.Val] = []
    remaining_yields: list[ir.Expr] = []
    if has_res_adj:
      # Map primal yields that are plain ssa.Vals back to their corresponding CustomAD outputs,
      # and collect locally defined ssa.Val uids in primal_body so passthrough outer-input
      # residuals and saved-output residuals differentiate directly without re-tracing primal_body.
      primal_out_by_uid: dict[int, ssa.Val] = {}
      for o, py in zip(s.outputs, s.primal_yields):
        if isinstance(py, ssa.Val) and _is_float_val(o):
          primal_out_by_uid[py.uid] = o
      body_defs = {v.uid for sub in walk_ssa_stmts(s.primal_body) for v in ssa_stmt_defs(sub)}
      for r, ry in zip(s.residuals, s.residual_yields):
        dr = self.adj.get(r.uid)
        if dr is None or not _is_float_val(r):
          continue
        if isinstance(ry, ssa.Val) and s.vjp_rule is not None and ry.uid in primal_out_by_uid:
          target_o = primal_out_by_uid[ry.uid]
          if target_o.is_tensor:
            assert isinstance(dr, ssa.Val)
            self._add_tensor_adj(target_o, dr)
          else:
            self._add_scalar_adj(target_o, dr)
          has_out_adj = True
        elif isinstance(ry, ssa.Val) and ry.uid not in body_defs:
          if ry.is_tensor:
            assert isinstance(dr, ssa.Val)
            self._add_tensor_adj(ry, dr)
          else:
            self._add_scalar_adj(ry, dr)
        else:
          remaining_res.append(r)
          remaining_yields.append(ry)
    if has_out_adj:
      if s.vjp_rule is not None:
        s.vjp_rule(self, s)
      else:
        # No custom VJP rule registered (e.g. @custom_jvp-only op): differentiate primal_body normally
        self._vjp_checkpoint(ssa.Checkpoint(s.primal_body, s.outputs, s.primal_yields))
    if remaining_res:
      # Higher-order AD differentiating through computed non-output residuals in primal_body
      self._vjp_checkpoint(ssa.Checkpoint(s.primal_body, tuple(remaining_res), tuple(remaining_yields)))

  def _collect_loop_outer_float_reads(
    self,
    body: list[ssa.Stmt],
    carries: tuple[ssa.LoopCarry, ...],
  ) -> list[ssa.Val]:
    """Collect all outer float ``ssa.Val``s read anywhere inside a loop body or carry ``next_val``s."""
    local_defs: set[int] = {c.iter_arg.uid for c in carries}
    for sub in walk_ssa_stmts(body):
      for v in ssa_stmt_defs(sub):
        local_defs.add(v.uid)
    outer: list[ssa.Val] = []
    seen: set[int] = set()

    def _visit_expr(e: ir.Expr) -> None:
      for n in walk_ssa_expr(e):
        if isinstance(n, ssa.Val) and n.uid not in local_defs and _is_float_val(n):
          canon = self.remat_to_orig.get(n.uid, n)
          if canon.uid not in local_defs and canon.uid not in seen:
            seen.add(canon.uid)
            outer.append(canon)

    for sub in walk_ssa_stmts(body):
      for ex in ssa_stmt_reads(sub):
        _visit_expr(ex)
    for c in carries:
      _visit_expr(c.next_val)
    return outer

  def _emit_ckpt_store(
    self,
    block: list[ssa.Stmt],
    ckpt_cur: ssa.Val,
    slot: ir.Expr,
    val: ssa.Val | ir.Expr,
    ty: ScalarType | TensorType,
    name: str,
  ) -> ssa.Val:
    assert isinstance(ckpt_cur.ty, TensorType)
    ckpt_next = ssa.Val(f"{name}_n", ckpt_cur.ty)
    if isinstance(ty, TensorType):
      assert isinstance(val, ssa.Val)
      rank = ty.ndim
      m_idx = (ir.Var("ck_z", Int64), *(ir.Var(f"ck_i{k}", Int64) for k in range(rank)))
      m_shp = (ops.ONE, *ty.shape)
      m_val = ssa.Val(f"{name}_1", TensorType(ty.dtype, m_shp))
      block.append(ssa.Map(m_shp, m_idx, [], (m_val,), (TensorGet(val, m_idx[1:]),)))
      starts = (slot, *(ops.ZERO for _ in range(rank)))
      stops = (ops.iadd(slot, ops.ONE), *ty.shape)
      steps = (ops.ONE,) * (rank + 1)
      block.append(SetSlice(ckpt_next, ckpt_cur, starts, stops, steps, m_val))
    else:
      block.append(SetItem(ckpt_next, ckpt_cur, (slot,), _cast_scalar(val, ty)))
    return ckpt_next

  def _emit_ckpt_load(
    self,
    block: list[ssa.Stmt],
    ckpt: ssa.Val,
    slot: ir.Expr,
    ty: ScalarType | TensorType,
    name: str,
  ) -> ssa.Val:
    if isinstance(ty, TensorType):
      idx = tuple(ir.Var(f"cl_i{k}", Int64) for k in range(ty.ndim))
      res = ssa.Val(name, ty)
      block.append(ssa.Map(ty.shape, idx, [], (res,), (TensorGet(ckpt, (slot, *idx)),)))
      return res
    res = ssa.Val(name, ty)
    block.append(ssa.Const(res, TensorGet(ckpt, (slot,))))
    return res

  def _emit_loop_reverse_segment(
    self,
    carries: tuple[ssa.LoopCarry, ...],
    float_carry_idx: list[int],
    outer_reads: list[ssa.Val],
    remat_sm: dict[int, ir.Expr],
    loop_var: ir.Var | None,
    loop_start: ir.Expr | None,
    loop_step: ir.Expr | None,
    body: list[ssa.Stmt],
    seg_start: ir.Expr,
    cur_len: ir.Expr,
    seg_cap: ir.Expr,
    seg_init_vals: list[ssa.Val],
    g_carry_in: list[ssa.Val],
    g_outer_in: list[ssa.Val],
    out_block: list[ssa.Stmt],
    prefix: str,
  ) -> tuple[list[ssa.Val], list[ssa.Val]]:
    """Replay one checkpoint segment of length ``cur_len`` into local ``seg_cap`` buffers,
    then run the local reverse ``ForRange`` accumulating carry & outer adjoints."""
    # 1. Allocate segment replay buffers of shape (seg_cap, *carry.shape)
    seg_bufs0: list[ssa.Val] = []
    for k_c, c in enumerate(carries):
      if isinstance(c.iter_arg.ty, TensorType):
        st_ty = TensorType(c.iter_arg.ty.dtype, (seg_cap, *c.iter_arg.ty.shape))
      else:
        st_ty = TensorType(c.iter_arg.dtype, (seg_cap,))
      sb = ssa.Val(f"{prefix}_sb{k_c}", st_ty)
      out_block.append(ssa.LiteralTensor(sb, zero=False))
      seg_bufs0.append(sb)

    # 2. Local forward replay over loc_k in 0..cur_len
    loc_k = ir.Var(f"{prefix}_lk", Int64)
    rep_carries: list[ssa.LoopCarry] = []
    rep_iter_vals: list[ssa.Val] = []
    rep_buf_iters: list[ssa.Val] = []
    for k_c, (c, _init_v, sb0) in enumerate(zip(carries, seg_init_vals, seg_bufs0)):
      it_v = ssa.Val(f"{prefix}_rc{k_c}", c.iter_arg.ty)
      sb_it = ssa.Val(f"{prefix}_sbi{k_c}", sb0.ty)
      rep_iter_vals.append(it_v)
      rep_buf_iters.append(sb_it)
    rep_body: list[ssa.Stmt] = []
    rep_buf_nexts: list[ssa.Val] = []
    for k_c, (c, it_v, sb_it) in enumerate(zip(carries, rep_iter_vals, rep_buf_iters)):
      rep_buf_nexts.append(self._emit_ckpt_store(rep_body, sb_it, loc_k, it_v, c.iter_arg.ty, f"{prefix}_sbs{k_c}"))
    rep_vm: dict[int, ir.Expr] = {}
    if loop_var is not None and loop_start is not None and loop_step is not None:
      k_glob = ops.iadd(seg_start, loc_k)
      iv_e = ops.iadd(loop_start, k_glob if _is_const_val(loop_step, 1) else ops.imul(k_glob, loop_step))
      rep_vm[loop_var.uid] = iv_e
    rep_sm: dict[int, ir.Expr] = dict(remat_sm)
    for c, it_v in zip(carries, rep_iter_vals):
      rep_sm[c.iter_arg.uid] = it_v
    rep_cloned = _clone_ssa_block(body, rep_vm, rep_sm, suffix=f"_{prefix}r")
    rep_body.extend(rep_cloned)
    seg_bufs_filled: list[ssa.Val] = []
    for k_c, (c, init_v, it_v) in enumerate(zip(carries, seg_init_vals, rep_iter_vals)):
      nx_v = subst_ssa_expr(c.next_val, rep_vm, rep_sm)
      res_v = ssa.Val(f"{prefix}_rcr{k_c}", c.iter_arg.ty)
      rep_carries.append(ssa.LoopCarry(init_v, it_v, nx_v, res_v))
    for k_c, (sb0, sb_it, sb_nx) in enumerate(zip(seg_bufs0, rep_buf_iters, rep_buf_nexts)):
      sb_res = ssa.Val(f"{prefix}_sbf{k_c}", sb0.ty)
      rep_carries.append(ssa.LoopCarry(sb0, sb_it, sb_nx, sb_res))
      seg_bufs_filled.append(sb_res)
    out_block.append(ssa.ForRange(loc_k, ops.ZERO, cur_len, ops.ONE, rep_body, carries=tuple(rep_carries)))

    # 3. Local reverse sweep over rloc in 0..cur_len (loc = cur_len - 1 - rloc)
    rloc = ir.Var(f"{prefix}_rl", Int64)
    rev_body: list[ssa.Stmt] = []
    loc_idx_v = _emit_const(rev_body, ops.isub(ops.isub(cur_len, ops.ONE), rloc), f"{prefix}_li")
    rev_carries_spec: list[ssa.LoopCarry] = []
    gc_iters: list[ssa.Val] = []
    gc_results: list[ssa.Val] = []
    for pos_f, f_idx in enumerate(float_carry_idx):
      c = carries[f_idx]
      gi = ssa.Val(f"{prefix}_gci{pos_f}", c.iter_arg.ty)
      gr = ssa.Val(f"{prefix}_gcr{pos_f}", c.iter_arg.ty)
      gc_iters.append(gi)
      gc_results.append(gr)
    go_iters: list[ssa.Val] = []
    go_results: list[ssa.Val] = []
    for pos_o, ov in enumerate(outer_reads):
      gi = ssa.Val(f"{prefix}_goi{pos_o}", ov.ty)
      gr = ssa.Val(f"{prefix}_gor{pos_o}", ov.ty)
      go_iters.append(gi)
      go_results.append(gr)

    # Restore carries at loc_idx_v
    restored: list[ssa.Val] = []
    for k_c, (c, sbf) in enumerate(zip(carries, seg_bufs_filled)):
      rv = self._emit_ckpt_load(rev_body, sbf, loc_idx_v, c.iter_arg.ty, f"{prefix}_rst{k_c}")
      restored.append(rv)
      self.val_by_uid[rv.uid] = rv

    # Clone body at (k_glob, restored) and reverse-differentiate!
    b_vm: dict[int, ir.Expr] = {}
    if loop_var is not None and loop_start is not None and loop_step is not None:
      k_glob_r = ops.iadd(seg_start, loc_idx_v)
      iv_r = ops.iadd(loop_start, k_glob_r if _is_const_val(loop_step, 1) else ops.imul(k_glob_r, loop_step))
      b_vm[loop_var.uid] = iv_r
    b_sm: dict[int, ir.Expr] = dict(remat_sm)
    for c, rv in zip(carries, restored):
      b_sm[c.iter_arg.uid] = rv
    b_cloned = _clone_ssa_block(body, b_vm, b_sm, suffix=f"_{prefix}b")
    for sub in walk_ssa_stmts(b_cloned):
      for v in ssa_stmt_defs(sub):
        self.val_by_uid[v.uid] = v
    rev_body.extend(b_cloned)

    saved_bwd = self.bwd_body
    saved_adj = self.adj
    try:
      self.bwd_body = rev_body
      step_adj: dict[int, ir.Expr] = {}
      for ov, goi in zip(outer_reads, go_iters):
        step_adj[ov.uid] = goi
      self.adj = step_adj
      for pos_f, f_idx in enumerate(float_carry_idx):
        c = carries[f_idx]
        nx_c = subst_ssa_expr(c.next_val, b_vm, b_sm)
        if c.iter_arg.is_tensor:
          assert isinstance(nx_c, ssa.Val)
          self._add_tensor_adj(nx_c, gc_iters[pos_f])
        else:
          self._backprop_top_level(self._resolve_expr_remat(nx_c), gc_iters[pos_f])
      for st in reversed(b_cloned):
        self._vjp_stmt(st)
      # Read next carry adjoints & next outer adjoints
      gc_nexts: list[ssa.Val | ir.Expr] = []
      for f_idx in float_carry_idx:
        rv = restored[f_idx]
        g_rv = self.adj.get(rv.uid)
        if g_rv is None:
          if rv.is_tensor:
            assert isinstance(rv.ty, TensorType)
            g_rv = _emit_zero_tensor(rev_body, rv.ty, f"{prefix}_gzc")
          else:
            g_rv = _zero_const(rv.dtype)
        gc_nexts.append(g_rv)
      go_nexts: list[ssa.Val | ir.Expr] = []
      for ov, goi in zip(outer_reads, go_iters):
        go_nexts.append(self.adj.get(ov.uid, goi))
    finally:
      self.bwd_body = saved_bwd
      self.adj = saved_adj

    for gin, gi, gnx, gr in zip(g_carry_in, gc_iters, gc_nexts, gc_results):
      rev_carries_spec.append(ssa.LoopCarry(gin, gi, gnx, gr))
    for gin, gi, gnx, gr in zip(g_outer_in, go_iters, go_nexts, go_results):
      rev_carries_spec.append(ssa.LoopCarry(gin, gi, gnx, gr))

    out_block.append(ssa.ForRange(rloc, ops.ZERO, cur_len, ops.ONE, rev_body, carries=tuple(rev_carries_spec)))
    return gc_results, go_results

  def _try_vjp_write_only_for_range(
    self,
    s: ssa.ForRange,
    float_carry_idx: list[int],
    outer_reads: list[ssa.Val],
    remat_sm: dict[int, ir.Expr],
    trip_v: ssa.Val,
  ) -> bool:
    """1-pass exact reverse-mode AD for ``ForRange`` loops whose carries are purely
    write-only ``SetItem`` / ``SetSlice`` updates (e.g. ``par.map`` loops).

    Because ``d(SetItem(A, idx, v))/dv = g[idx]`` and ``d(SetItem(A, idx, v))/dA = SetItem(g, idx, 0)``
    are completely independent of the previous buffer contents ``A``, no forward checkpointing
    or segment replay is needed — a single reverse pass over ``k = T-1 .. 0`` is exact even
    for overlapping writes and avoids ``3^depth`` code blowup on nested loops.
    """
    if not s.carries or not all(c.iter_arg.is_tensor for c in s.carries):
      return False
    iter_uids = {c.iter_arg.uid for c in s.carries}
    next_uids = {c.next_val.uid for c in s.carries if isinstance(c.next_val, ssa.Val)}
    if len(next_uids) != len(s.carries):
      return False

    # Match each carry to a single top-level SetItem / SetSlice updating c.iter_arg -> c.next_val
    write_stmt_idx: dict[int, int] = {}
    write_stmts: dict[int, ssa.SetItem | ssa.SetSlice] = {}
    for k_c, c in enumerate(s.carries):
      assert isinstance(c.next_val, ssa.Val)
      found_idx = -1
      for bi, st in enumerate(s.body):
        if (
          isinstance(st, (ssa.SetItem, ssa.SetSlice))
          and st.result.uid == c.next_val.uid
          and st.base.uid == c.iter_arg.uid
        ):
          found_idx = bi
          break
      if found_idx < 0:
        return False
      write_stmt_idx[k_c] = found_idx
      write_stmts[k_c] = s.body[found_idx]  # type: ignore[assignment]

    write_idx_set = set(write_stmt_idx.values())
    # Verify neither iter_arg nor next_val is read anywhere else in s.body (or in write RHS/coords)
    forbidden = iter_uids | next_uids
    for bi, st in enumerate(s.body):
      if bi in write_idx_set:
        if isinstance(st, ssa.SetItem):
          exprs_to_check: list[ir.Expr] = [*st.coords, st.value]
        else:
          assert isinstance(st, ssa.SetSlice)
          exprs_to_check = [*st.starts, *st.stops, *st.steps, st.value]
        for ex in exprs_to_check:
          if any(isinstance(n, ssa.Val) and n.uid in forbidden for n in walk_ssa_expr(ex)):
            return False
      else:
        for sub in walk_ssa_stmts([st]):
          for ex in ssa_stmt_reads(sub):
            if any(isinstance(n, ssa.Val) and n.uid in forbidden for n in walk_ssa_expr(ex)):
              return False

    prefix_body = [st for bi, st in enumerate(s.body) if bi not in write_idx_set]

    # Initial carry & outer adjoints
    g_carry0: list[ssa.Val] = []
    for k_c in float_carry_idx:
      c = s.carries[k_c]
      gc = self.adj.get(c.result.uid)
      if gc is None:
        assert isinstance(c.iter_arg.ty, TensorType)
        gc = _emit_zero_tensor(self.bwd_body, c.iter_arg.ty, f"gz_{c.result.name}")
      elif not isinstance(gc, ssa.Val):
        gc = _emit_const(self.bwd_body, _cast_scalar(gc, c.iter_arg.dtype), f"gc_{c.result.name}")
      g_carry0.append(gc)
    g_outer0: list[ssa.Val] = []
    for ov in outer_reads:
      if ov.is_tensor:
        g_outer0.append(self._ensure_tensor_adj(ov))
      else:
        go = self.adj.get(ov.uid)
        if go is None:
          go = _emit_const(self.bwd_body, _zero_const(ov.dtype), f"gzo_{ov.name}")
        elif not isinstance(go, ssa.Val):
          go = _emit_const(self.bwd_body, _cast_scalar(go, ov.dtype), f"go_{ov.name}")
        g_outer0.append(go)

    # Single reverse loop over rk in 0..trip_v (k = trip_v - 1 - rk)
    rk = ir.Var("for_wo_rk", Int64)
    rev_body: list[ssa.Stmt] = []
    k_idx = _emit_const(rev_body, ops.isub(ops.isub(trip_v, ops.ONE), rk), "wo_k")
    iv_r = ops.iadd(s.start, k_idx if _is_const_val(s.step, 1) else ops.imul(k_idx, s.step))
    b_vm: dict[int, ir.Expr] = {s.var.uid: iv_r}
    b_sm: dict[int, ir.Expr] = dict(remat_sm)
    b_cloned = _clone_ssa_block(prefix_body, b_vm, b_sm, suffix="_wob")
    for sub in walk_ssa_stmts(b_cloned):
      for v in ssa_stmt_defs(sub):
        self.val_by_uid[v.uid] = v
    rev_body.extend(b_cloned)

    gc_iters = [ssa.Val(f"wogc_i{p}", g.ty) for p, g in enumerate(g_carry0)]
    go_iters = [ssa.Val(f"wogo_i{p}", g.ty) for p, g in enumerate(g_outer0)]

    saved_bwd = self.bwd_body
    saved_adj = self.adj
    try:
      self.bwd_body = rev_body
      step_adj: dict[int, ir.Expr] = {}
      for ov, goi in zip(outer_reads, go_iters):
        step_adj[ov.uid] = goi
      self.adj = step_adj
      gc_nexts: list[ssa.Val] = []
      for pos_f, f_idx in enumerate(float_carry_idx):
        ws = write_stmts[f_idx]
        gci = gc_iters[pos_f]
        if isinstance(ws, ssa.SetItem):
          coords_c = tuple(subst_ssa_expr(cx, b_vm, b_sm) for cx in ws.coords)
          val_c = subst_ssa_expr(ws.value, b_vm, b_sm)
          g_val = _emit_const(rev_body, TensorGet(gci, coords_c), f"g_{ws.result.name}_el")
          self._backprop_top_level(val_c, g_val)
          g_prev = ssa.Val(f"g_{ws.base.name}", gci.ty)
          rev_body.append(ssa.SetItem(g_prev, gci, coords_c, _zero_const(gci.dtype)))
          gc_nexts.append(g_prev)
        else:
          assert isinstance(ws, ssa.SetSlice)
          starts_c = tuple(subst_ssa_expr(e, b_vm, b_sm) for e in ws.starts)
          stops_c = tuple(subst_ssa_expr(e, b_vm, b_sm) for e in ws.stops)
          steps_c = tuple(subst_ssa_expr(e, b_vm, b_sm) for e in ws.steps)
          val_c = subst_ssa_expr(ws.value, b_vm, b_sm)
          assert isinstance(val_c, ssa.Val) and isinstance(val_c.ty, TensorType)
          g_sl = ssa.Val(f"g_{ws.result.name}_sl", val_c.ty)
          rev_body.append(ssa.SliceView(g_sl, gci, starts_c, stops_c, steps_c))
          self._add_tensor_adj(val_c, g_sl)
          z_sl = _emit_zero_tensor(rev_body, val_c.ty, f"z_{ws.result.name}_sl")
          g_prev = ssa.Val(f"g_{ws.base.name}", gci.ty)
          rev_body.append(ssa.SetSlice(g_prev, gci, starts_c, stops_c, steps_c, z_sl))
          gc_nexts.append(g_prev)
      for st in reversed(b_cloned):
        self._vjp_stmt(st)
      go_nexts = [self.adj.get(ov.uid, goi) for ov, goi in zip(outer_reads, go_iters)]
    finally:
      self.bwd_body = saved_bwd
      self.adj = saved_adj

    rev_carries: list[ssa.LoopCarry] = []
    gc_final: list[ssa.Val] = []
    for p, (g0, gi, gnx) in enumerate(zip(g_carry0, gc_iters, gc_nexts)):
      gf = ssa.Val(f"wogc_f{p}", g0.ty)
      rev_carries.append(ssa.LoopCarry(g0, gi, gnx, gf))
      gc_final.append(gf)
    go_final: list[ssa.Val] = []
    for p, (g0, gi, gnx) in enumerate(zip(g_outer0, go_iters, go_nexts)):
      gf = ssa.Val(f"wogo_f{p}", g0.ty)
      rev_carries.append(ssa.LoopCarry(g0, gi, gnx, gf))
      go_final.append(gf)

    self.bwd_body.append(ssa.ForRange(rk, ops.ZERO, trip_v, ops.ONE, rev_body, carries=tuple(rev_carries)))
    for ov, gf in zip(outer_reads, go_final):
      self.adj[ov.uid] = gf
    for f_idx, gf in zip(float_carry_idx, gc_final):
      c = s.carries[f_idx]
      init_e = self._resolve_expr_remat(c.init)
      assert isinstance(init_e, ssa.Val)
      self._add_tensor_adj(init_e, gf)
    return True

  def _vjp_for_range(self, s: ssa.ForRange) -> None:
    """2-level ``O(sqrt(T))`` checkpointed reverse-mode AD for ``ssa.ForRange``."""
    float_carry_idx = [k for k, c in enumerate(s.carries) if _is_float_val(c.iter_arg)]
    if not any(s.carries[k].result.uid in self.adj for k in float_carry_idx):
      return

    remat_sm = self._resolve_stmt_remat(s)
    outer_reads = self._collect_loop_outer_float_reads(s.body, s.carries)
    for ov in outer_reads:
      if ov.uid in self.remat_set and ov.uid not in remat_sm:
        remat_sm[ov.uid] = self._resolve_primal_val(ov)

    # Trip count T (handles both positive and negative steps)
    pos_step = ops.cmp("gt", s.step, ops.ZERO)
    t_pos = ops.idiv(ops.iadd(ops.isub(s.stop, s.start), ops.isub(s.step, ops.ONE)), s.step)
    neg_s = ops.isub(ops.ZERO, s.step)
    t_neg = ops.idiv(ops.iadd(ops.isub(s.start, s.stop), ops.isub(neg_s, ops.ONE)), neg_s)
    trip_v = _emit_const(self.bwd_body, ops.imax(ops.ZERO, ops.select(pos_step, t_pos, t_neg)), "for_T")

    if self._try_vjp_write_only_for_range(s, float_carry_idx, outer_reads, remat_sm, trip_v):
      return

    # Segment length seg_len = max(1, isqrt(T)), n_segs = (T + seg_len - 1) // seg_len
    sqrt_t = ir.Cast(ir.Prim("sqrt", (ir.Cast(trip_v, Float64),), Float64), Int64)
    seg_len = _emit_const(self.bwd_body, ops.imax(ops.ONE, sqrt_t), "for_seglen")
    n_segs = _emit_const(
      self.bwd_body,
      ops.select(
        ops.cmp("gt", trip_v, ops.ZERO),
        ops.idiv(ops.iadd(trip_v, ops.isub(seg_len, ops.ONE)), seg_len),
        ops.ZERO,
      ),
      "for_nsegs",
    )

    # Allocate O(sqrt(T)) outer checkpoint buffers named `ckpt_*`
    ckpts0: list[ssa.Val] = []
    for _k_c, c in enumerate(s.carries):
      if isinstance(c.iter_arg.ty, TensorType):
        cty = TensorType(c.iter_arg.ty.dtype, (ops.imax(n_segs, ops.ONE), *c.iter_arg.ty.shape))
      else:
        cty = TensorType(c.iter_arg.dtype, (ops.imax(n_segs, ops.ONE),))
      ck = ssa.Val(f"ckpt_{c.iter_arg.name}", cty)
      self.bwd_body.append(ssa.LiteralTensor(ck, zero=False))
      ckpts0.append(ck)

    # Forward checkpointing sweep over k in 0..T
    fk = ir.Var("for_fk", Int64)
    f_body: list[ssa.Stmt] = []
    f_state_iters = [ssa.Val(f"fc_{k_c}", c.iter_arg.ty) for k_c, c in enumerate(s.carries)]
    f_ckpt_iters = [ssa.Val(f"fck_{k_c}", ck.ty) for k_c, ck in enumerate(ckpts0)]
    is_seg_start = _emit_const(f_body, ops.cmp("eq", ops.imod(fk, seg_len), ops.ZERO), "is_seg")
    seg_slot = _emit_const(f_body, ops.idiv(fk, seg_len), "seg_slot")
    f_then: list[ssa.Stmt] = []
    f_phis: list[ssa.Phi] = []
    f_ckpt_nexts: list[ssa.Val] = []
    for k_c, (c, st_it, ck_it) in enumerate(zip(s.carries, f_state_iters, f_ckpt_iters)):
      ck_upd = self._emit_ckpt_store(f_then, ck_it, seg_slot, st_it, c.iter_arg.ty, f"ckpt_s{k_c}")
      ck_m = ssa.Val(f"fck_m{k_c}", ck_it.ty)
      f_phis.append(ssa.Phi(ck_m, ck_upd, ck_it))
      f_ckpt_nexts.append(ck_m)
    f_body.append(ssa.If(is_seg_start, f_then, [], tuple(f_phis)))

    iv_f = ops.iadd(s.start, fk if _is_const_val(s.step, 1) else ops.imul(fk, s.step))
    f_vm: dict[int, ir.Expr] = {s.var.uid: iv_f}
    f_sm: dict[int, ir.Expr] = dict(remat_sm)
    for c, st_it in zip(s.carries, f_state_iters):
      f_sm[c.iter_arg.uid] = st_it
    f_body.extend(_clone_ssa_block(s.body, f_vm, f_sm, suffix="_fck"))
    f_carries: list[ssa.LoopCarry] = []
    for k_c, (c, st_it) in enumerate(zip(s.carries, f_state_iters)):
      init_c = self._resolve_expr_remat(c.init)
      nx_c = subst_ssa_expr(c.next_val, f_vm, f_sm)
      f_carries.append(ssa.LoopCarry(init_c, st_it, nx_c, ssa.Val(f"fcr_{k_c}", c.iter_arg.ty)))
    ckpts_filled: list[ssa.Val] = []
    for k_c, (ck0, ck_it, ck_nx) in enumerate(zip(ckpts0, f_ckpt_iters, f_ckpt_nexts)):
      ck_r = ssa.Val(f"ckpt_f{k_c}", ck0.ty)
      f_carries.append(ssa.LoopCarry(ck0, ck_it, ck_nx, ck_r))
      ckpts_filled.append(ck_r)
    self.bwd_body.append(ssa.ForRange(fk, ops.ZERO, trip_v, ops.ONE, f_body, carries=tuple(f_carries)))

    # Initial carry & outer adjoints entering reverse segment sweep
    g_carry0: list[ssa.Val] = []
    for k_c in float_carry_idx:
      c = s.carries[k_c]
      gc = self.adj.get(c.result.uid)
      if gc is None:
        if c.iter_arg.is_tensor:
          assert isinstance(c.iter_arg.ty, TensorType)
          gc = _emit_zero_tensor(self.bwd_body, c.iter_arg.ty, f"gz_{c.result.name}")
        else:
          gc = _emit_const(self.bwd_body, _zero_const(c.iter_arg.dtype), f"gz_{c.result.name}")
      elif not isinstance(gc, ssa.Val):
        gc = _emit_const(self.bwd_body, _cast_scalar(gc, c.iter_arg.dtype), f"gc_{c.result.name}")
      g_carry0.append(gc)
    g_outer0: list[ssa.Val] = []
    for ov in outer_reads:
      if ov.is_tensor:
        g_outer0.append(self._ensure_tensor_adj(ov))
      else:
        go = self.adj.get(ov.uid)
        if go is None:
          go = _emit_const(self.bwd_body, _zero_const(ov.dtype), f"gzo_{ov.name}")
        elif not isinstance(go, ssa.Val):
          go = _emit_const(self.bwd_body, _cast_scalar(go, ov.dtype), f"go_{ov.name}")
        g_outer0.append(go)

    # Outer reverse loop over rseg in 0..n_segs
    rseg = ir.Var("for_rseg", Int64)
    rseg_body: list[ssa.Stmt] = []
    seg_idx = _emit_const(rseg_body, ops.isub(ops.isub(n_segs, ops.ONE), rseg), "seg_idx")
    seg_start_v = _emit_const(rseg_body, ops.imul(seg_idx, seg_len), "seg_start")
    cur_len_v = _emit_const(rseg_body, ops.imin(seg_len, ops.isub(trip_v, seg_start_v)), "cur_len")
    seg_inits = [
      self._emit_ckpt_load(rseg_body, ckf, seg_idx, c.iter_arg.ty, f"sinit_{k_c}")
      for k_c, (c, ckf) in enumerate(zip(s.carries, ckpts_filled))
    ]
    gc_seg_iters = [ssa.Val(f"gsc_i{p}", g.ty) for p, g in enumerate(g_carry0)]
    go_seg_iters = [ssa.Val(f"gso_i{p}", g.ty) for p, g in enumerate(g_outer0)]
    gc_seg_nexts, go_seg_nexts = self._emit_loop_reverse_segment(
      s.carries,
      float_carry_idx,
      outer_reads,
      remat_sm,
      s.var,
      s.start,
      s.step,
      s.body,
      seg_start_v,
      cur_len_v,
      seg_len,
      seg_inits,
      gc_seg_iters,
      go_seg_iters,
      rseg_body,
      "fseg",
    )
    rseg_carries: list[ssa.LoopCarry] = []
    gc_final: list[ssa.Val] = []
    for p, (g0, gi, gnx) in enumerate(zip(g_carry0, gc_seg_iters, gc_seg_nexts)):
      gf = ssa.Val(f"gsc_f{p}", g0.ty)
      rseg_carries.append(ssa.LoopCarry(g0, gi, gnx, gf))
      gc_final.append(gf)
    go_final: list[ssa.Val] = []
    for p, (g0, gi, gnx) in enumerate(zip(g_outer0, go_seg_iters, go_seg_nexts)):
      gf = ssa.Val(f"gso_f{p}", g0.ty)
      rseg_carries.append(ssa.LoopCarry(g0, gi, gnx, gf))
      go_final.append(gf)
    self.bwd_body.append(ssa.ForRange(rseg, ops.ZERO, n_segs, ops.ONE, rseg_body, carries=tuple(rseg_carries)))

    # Write back updated outer adjoints and propagate final carry adjoints to carry inits!
    for ov, gf in zip(outer_reads, go_final):
      self.adj[ov.uid] = gf
    for f_idx, gf in zip(float_carry_idx, gc_final):
      c = s.carries[f_idx]
      init_e = self._resolve_expr_remat(c.init)
      if c.iter_arg.is_tensor:
        assert isinstance(init_e, ssa.Val)
        self._add_tensor_adj(init_e, gf)
      else:
        self._backprop_top_level(init_e, gf)

  def _vjp_while(self, s: ssa.While) -> None:
    """Stride-doubling online checkpointed reverse-mode AD for ``ssa.While`` (fixed 64 slots)."""
    float_carry_idx = [k for k, c in enumerate(s.carries) if _is_float_val(c.iter_arg)]
    if not any(s.carries[k].result.uid in self.adj for k in float_carry_idx):
      return
    if s.cond is None:
      raise UnsupportedError("ssa_vjp requires a structured While with explicit condition")

    slots_k = 64
    half_k = slots_k // 2
    slots_c = ir.Const(slots_k, Int64)
    half_c = ir.Const(half_k, Int64)

    remat_sm = self._resolve_stmt_remat(s)
    outer_reads = self._collect_loop_outer_float_reads(s.body, s.carries)
    for ov in outer_reads:
      if ov.uid in self.remat_set and ov.uid not in remat_sm:
        remat_sm[ov.uid] = self._resolve_primal_val(ov)

    # Allocate fixed-slot `wckpt_*` buffers of shape (64, *carry.shape)
    wckpts0: list[ssa.Val] = []
    for c in s.carries:
      if isinstance(c.iter_arg.ty, TensorType):
        cty = TensorType(c.iter_arg.ty.dtype, (slots_c, *c.iter_arg.ty.shape))
      else:
        cty = TensorType(c.iter_arg.dtype, (slots_c,))
      ck = ssa.Val(f"wckpt_{c.iter_arg.name}", cty)
      self.bwd_body.append(ssa.LiteralTensor(ck, zero=False))
      wckpts0.append(ck)

    # Forward While with online stride-doubling checkpointing
    w_state_iters = [ssa.Val(f"wc_{k}", c.iter_arg.ty) for k, c in enumerate(s.carries)]
    w_ckpt_iters = [ssa.Val(f"wck_{k}", ck.ty) for k, ck in enumerate(wckpts0)]
    tot_it = ssa.Val("w_tot_i", Int64)
    str_it = ssa.Val("w_str_i", Int64)
    nsv_it = ssa.Val("w_nsv_i", Int64)

    c_sm: dict[int, ir.Expr] = dict(remat_sm)
    for c, st_it in zip(s.carries, w_state_iters):
      c_sm[c.iter_arg.uid] = st_it
    w_cond_body = _clone_ssa_block(s.cond_body, {}, c_sm, suffix="_wc")
    w_cond = subst_ssa_expr(s.cond, {}, c_sm)

    w_body: list[ssa.Stmt] = []
    # Check if tot_it % str_it == 0
    need_save = _emit_const(w_body, ops.cmp("eq", ops.imod(tot_it, str_it), ops.ZERO), "w_save")
    save_then: list[ssa.Stmt] = []
    # If nsv_it == 64: thin checkpoints (wckpt[j] = wckpt[2*j] for j in 0..32), nsv=32, str*=2
    is_full = _emit_const(save_then, ops.cmp("eq", nsv_it, slots_c), "w_full")
    thin_then: list[ssa.Stmt] = []
    thinned_cks: list[ssa.Val] = []
    for k_c, (c, ck_it) in enumerate(zip(s.carries, w_ckpt_iters)):
      assert isinstance(ck_it.ty, TensorType)
      tj = ir.Var(f"wth_j{k_c}", Int64)
      if isinstance(c.iter_arg.ty, TensorType):
        t_rest = tuple(ir.Var(f"wth_r{d}", Int64) for d in range(c.iter_arg.ty.ndim))
        t_idx = (tj, *t_rest)
        t_shp = (half_c, *c.iter_arg.ty.shape)
        half_v = ssa.Val(f"wth_h{k_c}", TensorType(c.iter_arg.ty.dtype, t_shp))
        thin_then.append(
          ssa.Map(t_shp, t_idx, [], (half_v,), (TensorGet(ck_it, (ops.imul(tj, ir.Const(2, Int64)), *t_rest)),))
        )
        ck_th = ssa.Val(f"wth_c{k_c}", ck_it.ty)
        starts = (ops.ZERO,) * (c.iter_arg.ty.ndim + 1)
        stops = (half_c, *c.iter_arg.ty.shape)
        steps = (ops.ONE,) * (c.iter_arg.ty.ndim + 1)
        thin_then.append(SetSlice(ck_th, ck_it, starts, stops, steps, half_v))
      else:
        half_v = ssa.Val(f"wth_h{k_c}", TensorType(c.iter_arg.dtype, (half_c,)))
        thin_then.append(
          ssa.Map((half_c,), (tj,), [], (half_v,), (TensorGet(ck_it, (ops.imul(tj, ir.Const(2, Int64)),)),))
        )
        ck_th = ssa.Val(f"wth_c{k_c}", ck_it.ty)
        thin_then.append(SetSlice(ck_th, ck_it, (ops.ZERO,), (half_c,), (ops.ONE,), half_v))
      thinned_cks.append(ck_th)
    str_dbl = _emit_const(thin_then, ops.imul(str_it, ir.Const(2, Int64)), "w_str2")
    nsv_half = ssa.Val("w_nsv_a", Int64)
    str_after = ssa.Val("w_str_a", Int64)
    thin_phis: list[ssa.Phi] = [ssa.Phi(nsv_half, half_c, nsv_it), ssa.Phi(str_after, str_dbl, str_it)]
    cks_after_thin: list[ssa.Val] = []
    for k_c, (ck_it, ck_th) in enumerate(zip(w_ckpt_iters, thinned_cks)):
      ck_a = ssa.Val(f"wck_a{k_c}", ck_it.ty)
      thin_phis.append(ssa.Phi(ck_a, ck_th, ck_it))
      cks_after_thin.append(ck_a)
    save_then.append(ssa.If(is_full, thin_then, [], tuple(thin_phis)))

    # Store current state at slot nsv_half
    cks_saved: list[ssa.Val] = []
    for k_c, (c, st_it, ck_a) in enumerate(zip(s.carries, w_state_iters, cks_after_thin)):
      cks_saved.append(self._emit_ckpt_store(save_then, ck_a, nsv_half, st_it, c.iter_arg.ty, f"wck_s{k_c}"))
    nsv_inc = _emit_const(save_then, ops.iadd(nsv_half, ops.ONE), "w_nsv1")

    nsv_next = ssa.Val("w_nsv_n", Int64)
    str_next = ssa.Val("w_str_n", Int64)
    save_phis: list[ssa.Phi] = [ssa.Phi(nsv_next, nsv_inc, nsv_it), ssa.Phi(str_next, str_after, str_it)]
    w_ckpt_nexts: list[ssa.Val] = []
    for k_c, (ck_it, ck_sv) in enumerate(zip(w_ckpt_iters, cks_saved)):
      ck_m = ssa.Val(f"wck_m{k_c}", ck_it.ty)
      save_phis.append(ssa.Phi(ck_m, ck_sv, ck_it))
      w_ckpt_nexts.append(ck_m)
    w_body.append(ssa.If(need_save, save_then, [], tuple(save_phis)))

    # Execute primal loop body
    w_body.extend(_clone_ssa_block(s.body, {}, c_sm, suffix="_wck"))
    tot_next = _emit_const(w_body, ops.iadd(tot_it, ops.ONE), "w_tot_n")

    w_carries: list[ssa.LoopCarry] = []
    for k_c, (c, st_it) in enumerate(zip(s.carries, w_state_iters)):
      init_c = self._resolve_expr_remat(c.init)
      nx_c = subst_ssa_expr(c.next_val, {}, c_sm)
      w_carries.append(ssa.LoopCarry(init_c, st_it, nx_c, ssa.Val(f"wcr_{k_c}", c.iter_arg.ty)))
    tot_res = ssa.Val("w_tot_r", Int64)
    str_res = ssa.Val("w_str_r", Int64)
    nsv_res = ssa.Val("w_nsv_r", Int64)
    w_carries.append(ssa.LoopCarry(ops.ZERO, tot_it, tot_next, tot_res))
    w_carries.append(ssa.LoopCarry(ops.ONE, str_it, str_next, str_res))
    w_carries.append(ssa.LoopCarry(ops.ZERO, nsv_it, nsv_next, nsv_res))
    wckpts_filled: list[ssa.Val] = []
    for k_c, (ck0, ck_it, ck_nx) in enumerate(zip(wckpts0, w_ckpt_iters, w_ckpt_nexts)):
      ck_r = ssa.Val(f"wckpt_f{k_c}", ck0.ty)
      w_carries.append(ssa.LoopCarry(ck0, ck_it, ck_nx, ck_r))
      wckpts_filled.append(ck_r)
    self.bwd_body.append(ssa.While(w_body, None, w_cond, w_cond_body, tuple(w_carries)))

    # Initial carry & outer adjoints entering reverse segment sweep
    g_carry0: list[ssa.Val] = []
    for k_c in float_carry_idx:
      c = s.carries[k_c]
      gc = self.adj.get(c.result.uid)
      if gc is None:
        if c.iter_arg.is_tensor:
          assert isinstance(c.iter_arg.ty, TensorType)
          gc = _emit_zero_tensor(self.bwd_body, c.iter_arg.ty, f"gz_{c.result.name}")
        else:
          gc = _emit_const(self.bwd_body, _zero_const(c.iter_arg.dtype), f"gz_{c.result.name}")
      elif not isinstance(gc, ssa.Val):
        gc = _emit_const(self.bwd_body, _cast_scalar(gc, c.iter_arg.dtype), f"gc_{c.result.name}")
      g_carry0.append(gc)
    g_outer0: list[ssa.Val] = []
    for ov in outer_reads:
      if ov.is_tensor:
        g_outer0.append(self._ensure_tensor_adj(ov))
      else:
        go = self.adj.get(ov.uid)
        if go is None:
          go = _emit_const(self.bwd_body, _zero_const(ov.dtype), f"gzo_{ov.name}")
        elif not isinstance(go, ssa.Val):
          go = _emit_const(self.bwd_body, _cast_scalar(go, ov.dtype), f"go_{ov.name}")
        g_outer0.append(go)

    # Reverse segment sweep over rseg in 0..nsv_res
    rseg = ir.Var("w_rseg", Int64)
    rseg_body: list[ssa.Stmt] = []
    seg_idx = _emit_const(rseg_body, ops.isub(ops.isub(nsv_res, ops.ONE), rseg), "w_sidx")
    seg_start_v = _emit_const(rseg_body, ops.imul(seg_idx, str_res), "w_sstart")
    cur_len_v = _emit_const(rseg_body, ops.imin(str_res, ops.isub(tot_res, seg_start_v)), "w_clen")
    seg_inits = [
      self._emit_ckpt_load(rseg_body, ckf, seg_idx, c.iter_arg.ty, f"wsinit_{k_c}")
      for k_c, (c, ckf) in enumerate(zip(s.carries, wckpts_filled))
    ]
    gc_seg_iters = [ssa.Val(f"gwsc_i{p}", g.ty) for p, g in enumerate(g_carry0)]
    go_seg_iters = [ssa.Val(f"gwso_i{p}", g.ty) for p, g in enumerate(g_outer0)]
    gc_seg_nexts, go_seg_nexts = self._emit_loop_reverse_segment(
      s.carries,
      float_carry_idx,
      outer_reads,
      remat_sm,
      None,
      None,
      None,
      s.body,
      seg_start_v,
      cur_len_v,
      str_res,
      seg_inits,
      gc_seg_iters,
      go_seg_iters,
      rseg_body,
      "wseg",
    )
    rseg_carries: list[ssa.LoopCarry] = []
    gc_final: list[ssa.Val] = []
    for p, (g0, gi, gnx) in enumerate(zip(g_carry0, gc_seg_iters, gc_seg_nexts)):
      gf = ssa.Val(f"gwsc_f{p}", g0.ty)
      rseg_carries.append(ssa.LoopCarry(g0, gi, gnx, gf))
      gc_final.append(gf)
    go_final: list[ssa.Val] = []
    for p, (g0, gi, gnx) in enumerate(zip(g_outer0, go_seg_iters, go_seg_nexts)):
      gf = ssa.Val(f"gwso_f{p}", g0.ty)
      rseg_carries.append(ssa.LoopCarry(g0, gi, gnx, gf))
      go_final.append(gf)
    self.bwd_body.append(ssa.ForRange(rseg, ops.ZERO, nsv_res, ops.ONE, rseg_body, carries=tuple(rseg_carries)))

    for ov, gf in zip(outer_reads, go_final):
      self.adj[ov.uid] = gf
    for f_idx, gf in zip(float_carry_idx, gc_final):
      c = s.carries[f_idx]
      init_e = self._resolve_expr_remat(c.init)
      if c.iter_arg.is_tensor:
        assert isinstance(init_e, ssa.Val)
        self._add_tensor_adj(init_e, gf)
      else:
        self._backprop_top_level(init_e, gf)

  def _vjp_if(self, s: ssa.If) -> None:
    active_phis = [(p, self.adj[p.result.uid]) for p in s.phis if p.result.uid in self.adj and _is_float_val(p.result)]
    if not active_phis:
      return

    cond = self._resolve_expr_remat(s.cond)
    outer_bwd = self.bwd_body
    saved_adj = dict(self.adj)
    saved_remat_cache = dict(self.remat_cache)

    def _run_branch(
      branch_stmts: list[ssa.Stmt],
      is_then: bool,
      suffix: str,
    ) -> tuple[list[ssa.Stmt], dict[int, ir.Expr], set[int]]:
      branch_body: list[ssa.Stmt] = []
      self.bwd_body = branch_body
      self.adj = dict(saved_adj)
      self.remat_cache = dict(saved_remat_cache)

      # Remap any outer rematerializable tensors read inside this branch
      remat_sm: dict[int, ir.Expr] = {}
      if self.remat_set:
        for st in branch_stmts:
          for ext in _collect_external_tensor_reads(st):
            if ext.uid in self.remat_set and ext.uid not in remat_sm:
              remat_sm[ext.uid] = self._resolve_primal_val(ext)

      sm: dict[int, ir.Expr] = dict(remat_sm)
      cloned_branch = _clone_ssa_block(branch_stmts, {}, sm, suffix=suffix)
      local_uids: set[int] = set()
      for sub in walk_ssa_stmts(cloned_branch):
        for v in ssa_stmt_defs(sub):
          local_uids.add(v.uid)
          self.val_by_uid[v.uid] = v

      # Re-execute cloned branch primals under the taken condition so all
      # branch-local intermediates are in SSA scope for the reverse sweep.
      branch_body.extend(cloned_branch)
      self._register_callsub_locs(branch_body)

      # Seed cotangents from active ssa.Phi outputs into this branch's incoming values
      branch_results: list[ir.Expr] = []
      for p, adj_p in active_phis:
        raw_val = p.then_val if is_then else p.else_val
        branch_val = subst_ssa_expr(raw_val, {}, sm)
        branch_results.append(branch_val)
        if p.result.is_tensor:
          assert isinstance(branch_val, ssa.Val) and isinstance(adj_p, ssa.Val)
          assert isinstance(branch_val.ty, TensorType) and isinstance(adj_p.ty, TensorType)
          if not all(ir.same(a, b) for a, b in zip(branch_val.ty.shape, adj_p.ty.shape)):
            adj_br = ssa.Val(f"adj_{p.result.name}{suffix}", branch_val.ty)
            rank_p = branch_val.ty.ndim
            branch_body.append(
              SliceView(
                adj_br,
                adj_p,
                starts=(ops.ZERO,) * rank_p,
                stops=branch_val.ty.shape,
                steps=(ops.ONE,) * rank_p,
                view_of=adj_p,
              )
            )
            self._add_tensor_adj(branch_val, adj_br)
          else:
            self._add_tensor_adj(branch_val, adj_p)
        else:
          self._backprop_top_level(self._resolve_expr_remat(branch_val), adj_p)

      # Detect shift-invariant Softmax/Attention and LSE/CCE subgraphs inside this branch
      saved_softmax = dict(self._softmax_p_plans)
      saved_cce = dict(self._cce_out_plans)
      saved_skip = set(self._skip_vjp_stmt_ids)
      saved_attn_o = dict(self._attn_o_stmt_uids)
      saved_attn_go = dict(self._attn_saved_gO)
      saved_remat = set(self.remat_set)
      added_map_uids: list[int] = []
      for st in cloned_branch:
        if isinstance(st, ssa.Map):
          for rv in st.results:
            if rv.uid not in self.map_defs:
              self.map_defs[rv.uid] = st
              added_map_uids.append(rv.uid)
      try:
        self._init_shift_invariant_plans(cloned_branch, branch_results, fwd_body_target=branch_body)

        # Traverse branch statements in reverse under the branch condition
        for st in reversed(cloned_branch):
          sid = id(st)
          if sid in self._skip_vjp_stmt_ids:
            continue
          if sid in self._attn_o_stmt_uids:
            o_uid = self._attn_o_stmt_uids[sid]
            self._attn_saved_gO[o_uid] = self.adj.get(o_uid)
          if sid in self._softmax_p_plans:
            self._vjp_shift_invariant_softmax(self._softmax_p_plans[sid])
            continue
          if sid in self._cce_out_plans:
            self._vjp_shift_invariant_cce(self._cce_out_plans[sid])
            continue
          self._vjp_stmt(st)
      finally:
        self._softmax_p_plans = saved_softmax
        self._cce_out_plans = saved_cce
        self._skip_vjp_stmt_ids = saved_skip
        self._attn_o_stmt_uids = saved_attn_o
        self._attn_saved_gO = saved_attn_go
        self.remat_set = saved_remat
        for u in added_map_uids:
          self.map_defs.pop(u, None)

      # Include any internal VJP temporaries created inside branch_body (e.g. structured-reduce loops)
      for sub in walk_ssa_stmts(branch_body):
        for v in ssa_stmt_defs(sub):
          local_uids.add(v.uid)

      return branch_body, dict(self.adj), local_uids

    try:
      bwd_then, then_adj, then_local_uids = _run_branch(s.then, True, "_bt")
      bwd_else, else_adj, else_local_uids = _run_branch(s.orelse, False, "_be")
    finally:
      self.bwd_body = outer_bwd
      self.adj = dict(saved_adj)
      self.remat_cache = dict(saved_remat_cache)

    # Merge any outer primal values whose adjoints changed in either branch via ssa.Phi
    local_uids = then_local_uids | else_local_uids
    candidate_uids = [
      u for u in dict.fromkeys([*then_adj.keys(), *else_adj.keys()]) if u not in local_uids and u in self.val_by_uid
    ]

    bwd_phis: list[ssa.Phi] = []
    for u in candidate_uids:
      orig = saved_adj.get(u)
      t_val = then_adj.get(u)
      e_val = else_adj.get(u)
      if t_val is orig and e_val is orig:
        continue
      target = self.val_by_uid[u]
      if target.is_tensor:
        assert isinstance(target.ty, TensorType)
        if t_val is None:
          t_val = _emit_zero_tensor(bwd_then, target.ty, f"g0_{target.name}")
        if e_val is None:
          e_val = _emit_zero_tensor(bwd_else, target.ty, f"g0_{target.name}")
        assert isinstance(t_val, ssa.Val) and isinstance(e_val, ssa.Val)
        merged = ssa.Val(f"g_{target.name}", target.ty)
        bwd_phis.append(ssa.Phi(merged, t_val, e_val))
        self.adj[u] = merged
      else:
        t_type = target.dtype
        t_expr = _zero_const(t_type) if t_val is None else _cast_scalar(t_val, t_type)
        e_expr = _zero_const(t_type) if e_val is None else _cast_scalar(e_val, t_type)
        merged = ssa.Val(f"g_{target.name}", target.ty)
        bwd_phis.append(ssa.Phi(merged, t_expr, e_expr))
        self.adj[u] = merged

    if bwd_phis:
      self.bwd_body.append(ssa.If(cond, bwd_then, bwd_else, tuple(bwd_phis)))

  # ---- VJP of ssa.Map (including nested ssa.Reduce!) ------------------------

  def _vjp_map(self, s: ssa.Map) -> None:
    active_any = any(r.uid in self.adj and _is_float_val(r) for r in s.results)
    if not active_any:
      return

    # Remap any rematerializable external tensors read inside s
    remat_sm = self._resolve_stmt_remat(s)
    for st_in in s.body:
      if isinstance(st_in, (ssa.Map, ssa.Recur, ssa.Expand, ssa.Scatter, ssa.ForRange, ssa.While)):
        if isinstance(st_in, (ssa.ForRange, ssa.While)) and not any(
          _is_float_val(c.iter_arg) or _is_float_val(c.result) for c in st_in.carries
        ):
          continue
        raise UnsupportedError(f"SSA VJP does not support nested {type(st_in).__name__} inside ssa.Map")
    has_nested_reduce = any(isinstance(st, ssa.Reduce) for st in s.body)

    if not has_nested_reduce:
      # Fast path: pure scalar body inside ssa.Map!
      vm: dict[int, ir.Expr] = {}
      sm: dict[int, ir.Expr] = dict(remat_sm)
      idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
      for ov, nv in zip(s.indices, idx):
        vm[ov.uid] = nv
      cloned_body = _clone_ssa_block(s.body, vm, sm, suffix="_mb")
      internal_uids = {v.uid for sub in walk_ssa_stmts(cloned_body) for v in ssa_stmt_defs(sub)}
      local_out: list[ssa.Stmt] = list(cloned_body)
      local_adj: dict[int, ir.Expr] = {}
      pb = _DomainPullback()

      def _on_ssa(v: ssa.Val, a: ir.Expr) -> None:
        if v.uid in internal_uids:
          prev = local_adj.get(v.uid)
          if prev is None:
            local_adj[v.uid] = _emit_const(local_out, a, f"la_{v.name}")
          else:
            local_adj[v.uid] = _emit_const(local_out, _fop("add", v.dtype, prev, a), f"la_{v.name}")
        elif _is_float_val(v):
          entry = pb.scalar_contribs.get(v.uid)
          if entry is None:
            pb.scalar_contribs[v.uid] = (v, [a])
          else:
            entry[1].append(a)

      def _on_get(g: TensorGet, a: ir.Expr) -> None:
        if _is_float_val(g.tensor):
          pb.tensor_contribs.append((g.tensor, g.coords, a))

      for r, y in zip(s.results, s.yields):
        dr = self.adj.get(r.uid)
        if dr is None or not _is_float_val(r):
          continue
        assert isinstance(dr, ssa.Val) and dr.is_tensor
        y_c = subst_ssa_expr(y, vm, sm)
        bound_e = TensorGet(self._resolve_primal_val(r), idx) if r.uid not in self.remat_set else None
        backprop_ssa(y_c, TensorGet(dr, idx), local_out, _on_ssa, lambda v, a: None, _on_get, bound=bound_e)

      self._backprop_local_stmts(cloned_body, local_adj, local_out, pb, internal_uids)
      self._emit_domain_pullback(s.shape, idx, local_out, pb)
      return

    # General path: ssa.Map body contains one or more nested ssa.Reduce ops!
    # E.g.:
    #   S = Map((M,N), (i,j) -> Reduce((D,), add, k -> Q[i,k]*K[j,k]) * scale)
    #   m,l = Map((M,), i -> Reduce((N,), online_lse, j -> S[i,j]))
    #   O = Map((M,D), (i,d) -> Reduce((N,), add, j -> exp(S[i,j]-m[i])/l[i] * V[j,d]))
    #
    # Build a mapping from inner ssa.Reduce result ssa.Val -> outer tensor expr (if directly yielded)
    red_res_uids = {rr.uid for st in s.body if isinstance(st, ssa.Reduce) for rr in st.results}
    direct_yield_map: dict[int, ssa.Val] = {}
    for r, y in zip(s.results, s.yields):
      if isinstance(y, ssa.Val) and y.uid in red_res_uids:
        direct_yield_map[y.uid] = self._resolve_primal_val(r)

    vm = {}
    sm = dict(remat_sm)
    idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    for ov, nv in zip(s.indices, idx):
      vm[ov.uid] = nv

    # Partition body into segments separated by ssa.Reduce statements
    red_indices = [k for k, st in enumerate(s.body) if isinstance(st, ssa.Reduce)]
    # Check if any inner ssa.Reduce output that is NOT directly yielded is needed nonlinearly
    # by post-reduce statements/yields or by the reduction's own VJP (max/min/mul/online_lse).
    non_yielded_red_vals: dict[int, ssa.Val] = {}
    for k in red_indices:
      red_st = s.body[k]
      assert isinstance(red_st, ssa.Reduce)
      for rr in red_st.results:
        if rr.uid not in direct_yield_map:
          non_yielded_red_vals[rr.uid] = rr

    # Collect local statements before each reduce vs after the last reduce
    # If any non-yielded reduce output is needed by backward (either nonlinear post-op or
    # nonlinear reduce like max/min/mul/online_lse), materialize it in an O(map_shape) ssa.Map
    # so backward complexity stays O(map_shape * red_shape) instead of O(map_shape * red_shape^2)!
    last_red_pos = red_indices[-1]

    # First check whether post-reduce backward mentions any non-yielded reduce result!
    probe_vm = dict(vm)
    probe_sm = dict(sm)
    # Substitute reduce results with dummy ssa.Val markers to see if post-backprop reads them
    red_markers: dict[int, ssa.Val] = {}
    for k in red_indices:
      red_st = s.body[k]
      assert isinstance(red_st, ssa.Reduce)
      for rr in red_st.results:
        if rr.uid in direct_yield_map:
          probe_sm[rr.uid] = TensorGet(direct_yield_map[rr.uid], idx)
        else:
          mk = ssa.Val(f"mk_{rr.name}", rr.ty)
          probe_sm[rr.uid] = mk
          red_markers[mk.uid] = rr

    # Clone all non-reduce statements in s.body in forward order (preserving pre-, mid-, and post-reduce stmts!)
    red_idx_set = set(red_indices)
    first_red_pos = red_indices[0]
    cloned_non_red_by_pos: dict[int, ssa.Stmt] = {}
    for pos, st in enumerate(s.body):
      if pos in red_idx_set:
        continue
      suf = "_mpre" if pos < first_red_pos else "_mpost"
      cloned_non_red_by_pos[pos] = _clone_ssa_stmt(st, probe_vm, probe_sm, suffix=suf)
    cloned_pre = [cloned_non_red_by_pos[pos] for pos in range(first_red_pos)]
    cloned_post = [
      cloned_non_red_by_pos[pos] for pos in range(first_red_pos + 1, len(s.body)) if pos not in red_idx_set
    ]
    internal_post_uids = {v.uid for sub in walk_ssa_stmts(cloned_post) for v in ssa_stmt_defs(sub)}
    internal_pre_uids = {v.uid for sub in walk_ssa_stmts(cloned_pre) for v in ssa_stmt_defs(sub)}
    all_local_uids = internal_pre_uids | internal_post_uids | set(red_markers.keys())

    post_local_out: list[ssa.Stmt] = list(cloned_post)
    post_local_adj: dict[int, ir.Expr] = {}
    post_pb = _DomainPullback()

    def _on_post_ssa(v: ssa.Val, a: ir.Expr) -> None:
      if v.uid in all_local_uids:
        prev = post_local_adj.get(v.uid)
        if prev is None:
          post_local_adj[v.uid] = _emit_const(post_local_out, a, f"la_{v.name}")
        else:
          post_local_adj[v.uid] = _emit_const(post_local_out, _fop("add", v.dtype, prev, a), f"la_{v.name}")
      elif _is_float_val(v):
        entry = post_pb.scalar_contribs.get(v.uid)
        if entry is None:
          post_pb.scalar_contribs[v.uid] = (v, [a])
        else:
          entry[1].append(a)

    def _on_post_get(g: TensorGet, a: ir.Expr) -> None:
      if _is_float_val(g.tensor):
        post_pb.tensor_contribs.append((g.tensor, g.coords, a))

    for r, y in zip(s.results, s.yields):
      dr = self.adj.get(r.uid)
      if dr is None or not _is_float_val(r):
        continue
      assert isinstance(dr, ssa.Val) and dr.is_tensor
      y_c = subst_ssa_expr(y, probe_vm, probe_sm)
      # Direct yield of an ssa.Reduce result -> record cotangent directly on the marker!
      if isinstance(y, ssa.Val) and y.uid in direct_yield_map:
        post_local_adj[y.uid] = TensorGet(dr, idx)
      else:
        bound_e = TensorGet(self._resolve_primal_val(r), idx) if r.uid not in self.remat_set else None
        backprop_ssa(
          y_c, TensorGet(dr, idx), post_local_out, _on_post_ssa, lambda v, a: None, _on_post_get, bound=bound_e
        )

    self._backprop_local_stmts(cloned_post, post_local_adj, post_local_out, post_pb, all_local_uids)

    # Check if any marker (non-yielded reduce output) is READ in post_local_out / post_local_adj,
    # OR if any nested reduce is non-add and non-yielded.
    markers_read: set[int] = set()
    for st in walk_ssa_stmts(post_local_out):
      for e in ssa_stmt_reads(st):
        for n in walk_ssa_expr(e):
          if isinstance(n, ssa.Val) and n.uid in red_markers:
            markers_read.add(red_markers[n.uid].uid)
    for adj_e in post_local_adj.values():
      for n in walk_ssa_expr(adj_e):
        if isinstance(n, ssa.Val) and n.uid in red_markers:
          markers_read.add(red_markers[n.uid].uid)
    for _, cs, dv in post_pb.tensor_contribs:
      for e in (*cs, dv):
        for n in walk_ssa_expr(e):
          if isinstance(n, ssa.Val) and n.uid in red_markers:
            markers_read.add(red_markers[n.uid].uid)
    for _, dvs in post_pb.scalar_contribs.values():
      for dv in dvs:
        for n in walk_ssa_expr(dv):
          if isinstance(n, ssa.Val) and n.uid in red_markers:
            markers_read.add(red_markers[n.uid].uid)
    for k in red_indices:
      red_st = s.body[k]
      assert isinstance(red_st, ssa.Reduce)
      for f in red_st.folds:
        if f.op != "add" or f.carries or f.combine:
          for rr in red_st.results:
            if rr.uid not in direct_yield_map:
              markers_read.add(rr.uid)
      # Also materialize any earlier non-yielded reduce output read by this later reduce!
      for sub_r in walk_ssa_stmts([red_st]):
        for e in ssa_stmt_reads(sub_r):
          for n in walk_ssa_expr(e):
            if isinstance(n, ssa.Val) and n.uid in non_yielded_red_vals:
              markers_read.add(n.uid)

    # Materialize any needed non-yielded reduce results as O(map_shape) tensors!
    mat_red_tensors: dict[int, ssa.Val] = dict(direct_yield_map)
    if markers_read:
      m_vm: dict[int, ir.Expr] = {}
      m_sm: dict[int, ir.Expr] = dict(remat_sm)
      m_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
      for ov, nv in zip(s.indices, m_idx):
        m_vm[ov.uid] = nv
      m_body = _clone_ssa_block(s.body[: last_red_pos + 1], m_vm, m_sm, suffix="_mr")
      m_res: list[ssa.Val] = []
      m_yields: list[ir.Expr] = []
      for orig_uid in sorted(markers_read):
        rr = non_yielded_red_vals[orig_uid]
        tv = ssa.Val(f"mat_{rr.name}", TensorType(rr.dtype, s.shape))
        m_res.append(tv)
        m_yields.append(m_sm[orig_uid])
        mat_red_tensors[orig_uid] = tv
      self.bwd_body.append(ssa.Map(s.shape, m_idx, m_body, tuple(m_res), tuple(m_yields)))

    # Substitute markers with materialized TensorGet(mat_tensor, idx) in post_local_out & post_local_adj!
    mk_subst: dict[int, ir.Expr] = {}
    for mk_uid, orig_rr in red_markers.items():
      if orig_rr.uid in mat_red_tensors:
        mk_subst[mk_uid] = TensorGet(mat_red_tensors[orig_rr.uid], idx)

    # Emit post-reduce outer contributions (if any outer tensor/scalar was used after the reduce)
    if post_pb.tensor_contribs or post_pb.scalar_contribs:
      post_sm_emit: dict[int, ir.Expr] = dict(mk_subst)
      emitted_post = _clone_ssa_block(post_local_out, {}, post_sm_emit) if mk_subst else post_local_out
      full_post_local = [*cloned_pre, *emitted_post]
      # Update post_pb expressions with post_sm_emit (includes cloned local Vals!)
      if mk_subst:
        post_pb.tensor_contribs = [
          (t, tuple(subst_ssa_expr(c, ssa_map=post_sm_emit) for c in cs), subst_ssa_expr(dv, ssa_map=post_sm_emit))
          for t, cs, dv in post_pb.tensor_contribs
        ]
        post_pb.scalar_contribs = {
          u: (sv, [subst_ssa_expr(dv, ssa_map=post_sm_emit) for dv in dvs])
          for u, (sv, dvs) in post_pb.scalar_contribs.items()
        }
      self._emit_domain_pullback(s.shape, idx, full_post_local, post_pb)

    # Pull back through each nested ssa.Reduce in reverse order!
    for k in reversed(red_indices):
      red_st = s.body[k]
      assert isinstance(red_st, ssa.Reduce)
      # Collect cotangent expression (in `idx` scope) for each output of `red_st`
      d_red_outs: list[ir.Expr | None] = []
      p_red_outs: list[ir.Expr] = []
      needs_post_stmts = False
      for rr in red_st.results:
        if rr.uid in direct_yield_map:
          dr = post_local_adj.get(rr.uid)
          p_red_outs.append(TensorGet(direct_yield_map[rr.uid], idx))
        else:
          # Find marker uid for rr
          mk_u = next(u for u, orig in red_markers.items() if orig.uid == rr.uid)
          dr = post_local_adj.get(mk_u)
          if dr is not None:
            dr = subst_ssa_expr(dr, ssa_map=mk_subst)
            needs_post_stmts = True
          p_red_outs.append(TensorGet(mat_red_tensors[rr.uid], idx) if rr.uid in mat_red_tensors else rr)
        d_red_outs.append(dr)

      # Prepare outer_pre statements needed to evaluate `d_red_outs` and `red_st`
      # Include ALL non-reduce statements before `k` (both pre-reduce and mid-reduce stmts!)
      before_k_positions = [pos for pos in range(k) if pos not in red_idx_set]
      before_k_cloned = [cloned_non_red_by_pos[pos] for pos in before_k_positions]
      before_k_id_set = {id(st) for st in before_k_cloned}
      pre_k_sm: dict[int, ir.Expr] = dict(mk_subst)
      if mk_subst and any(pos > first_red_pos for pos in before_k_positions):
        before_k_emitted = [_clone_ssa_stmt(st, {}, pre_k_sm) for st in before_k_cloned]
      else:
        before_k_emitted = list(before_k_cloned)
      outer_pre_stmts: list[ssa.Stmt] = list(before_k_emitted)
      if needs_post_stmts:
        # Clone remaining post_local_out with pre_k_sm applied so d_red_outs ssa.Val references are defined!
        post_sm_local: dict[int, ir.Expr] = dict(pre_k_sm)
        for pst in post_local_out:
          if id(pst) in before_k_id_set:
            continue
          outer_pre_stmts.append(_clone_ssa_stmt(pst, {}, post_sm_local))
        d_red_outs = [None if d is None else subst_ssa_expr(d, ssa_map=post_sm_local) for d in d_red_outs]

      # Remap red_st's reads from s.indices -> idx, earlier reduce results -> mat_red_tensors,
      # and all pre/mid-reduce local ssa.Vals -> their emitted outer_pre counterparts!
      red_vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, idx)}
      red_sm: dict[int, ir.Expr] = dict(remat_sm)
      for prev_k in red_indices:
        if prev_k >= k:
          break
        prev_red = s.body[prev_k]
        assert isinstance(prev_red, ssa.Reduce)
        for prr in prev_red.results:
          if prr.uid in mat_red_tensors:
            red_sm[prr.uid] = TensorGet(mat_red_tensors[prr.uid], idx)
      for pos, em_st in zip(before_k_positions, before_k_emitted):
        orig_st = s.body[pos]
        for ov, nv in zip(ssa_stmt_defs(orig_st), ssa_stmt_defs(em_st)):
          red_sm[ov.uid] = nv
      cloned_red = _clone_ssa_stmt(red_st, red_vm, red_sm, suffix="_nr")
      assert isinstance(cloned_red, ssa.Reduce)

      self._vjp_reduce(
        cloned_red,
        outer_shape=s.shape,
        outer_indices=idx,
        outer_pre=outer_pre_stmts,
        d_outs=tuple(d_red_outs),
        primal_outs=tuple(p_red_outs),
      )

    # Finally, if any pre-reduce local ssa.Val received cotangents from post-reduce, backprop pre_stmts
    pre_has_adj = any(uid in post_local_adj for uid in internal_pre_uids)
    if pre_has_adj:
      pre_pb = _DomainPullback()
      pre_sm: dict[int, ir.Expr] = dict(mk_subst)
      cloned_post = _clone_ssa_block(post_local_out, {}, pre_sm) if mk_subst else list(post_local_out)
      pre_adj = (
        {u: subst_ssa_expr(v, ssa_map=pre_sm) for u, v in post_local_adj.items()} if mk_subst else dict(post_local_adj)
      )
      pre_out = [*cloned_pre, *cloned_post]
      self._backprop_local_stmts(cloned_pre, pre_adj, pre_out, pre_pb, all_local_uids)
      self._emit_domain_pullback(s.shape, idx, pre_out, pre_pb)

  # ---- VJP of ssa.Reduce (top-level OR nested inside ssa.Map!) --------------

  def _vjp_reduce(
    self,
    s: ssa.Reduce,
    *,
    outer_shape: tuple[ir.Expr, ...],
    outer_indices: tuple[ir.Var, ...],
    outer_pre: list[ssa.Stmt],
    d_outs: tuple[ir.Expr | None, ...],
    primal_outs: tuple[ir.Expr, ...],
  ) -> None:
    if not any(d is not None for d in d_outs):
      return

    remat_sm = self._resolve_stmt_remat(s)
    res_pos = 0
    for f in s.folds:
      d_p = d_outs[res_pos]
      p_out = primal_outs[res_pos]
      p_res = s.results[res_pos]
      res_pos += 1
      n_c = len(f.carries)
      d_cs = d_outs[res_pos : res_pos + n_c]
      p_cs = primal_outs[res_pos : res_pos + n_c]
      res_pos += n_c

      if d_p is None and all(dc is None for dc in d_cs):
        continue

      if f.op == "add" and not f.carries and not f.combine:
        self._vjp_reduce_add(s, f, p_res, d_p, outer_shape, outer_indices, outer_pre, remat_sm)
      elif f.op in ("max", "min") and not f.carries and not f.combine:
        self._vjp_reduce_minmax(s, f, p_res, p_out, d_p, outer_shape, outer_indices, outer_pre, remat_sm)
      elif f.op == "mul" and not f.carries and not f.combine:
        self._vjp_reduce_mul(s, f, p_res, d_p, outer_shape, outer_indices, outer_pre, remat_sm)
      elif _is_online_lse_fold(f):
        self._vjp_reduce_online_lse(
          s, f, p_res, p_out, p_cs[0], d_p, d_cs[0], outer_shape, outer_indices, outer_pre, remat_sm
        )
      else:
        self._vjp_reduce_general_via_recur(s, f, d_p, d_cs, outer_shape, outer_indices, outer_pre, remat_sm)

  def _vjp_reduce_body_with_dval(
    self,
    s: ssa.Reduce,
    val_exprs_and_adjs: list[tuple[ir.Expr, ir.Expr]],
    outer_shape: tuple[ir.Expr, ...],
    outer_indices: tuple[ir.Var, ...],
    outer_pre: list[ssa.Stmt],
    extra_local_stmts: list[ssa.Stmt],
    vm: dict[int, ir.Expr],
    sm: dict[int, ir.Expr],
    red_indices: tuple[ir.Var, ...],
    cloned_pre: list[ssa.Stmt],
    cloned_body: list[ssa.Stmt],
    where_c: ir.Expr | None,
  ) -> None:
    """Backpropagate ``val_exprs_and_adjs`` through ``cloned_body`` over ``(*outer, *red)``."""
    comb_shape = (*outer_shape, *s.shape)
    comb_indices = (*outer_indices, *red_indices)
    local_out: list[ssa.Stmt] = [*outer_pre, *cloned_pre, *cloned_body, *extra_local_stmts]
    internal_uids = {v.uid for sub in walk_ssa_stmts(local_out) for v in ssa_stmt_defs(sub)}
    local_adj: dict[int, ir.Expr] = {}
    pb = _DomainPullback()

    def _on_ssa(v: ssa.Val, a: ir.Expr) -> None:
      if v.uid in internal_uids:
        prev = local_adj.get(v.uid)
        if prev is None:
          local_adj[v.uid] = _emit_const(local_out, a, f"la_{v.name}")
        else:
          local_adj[v.uid] = _emit_const(local_out, _fop("add", v.dtype, prev, a), f"la_{v.name}")
      elif _is_float_val(v):
        entry = pb.scalar_contribs.get(v.uid)
        if entry is None:
          pb.scalar_contribs[v.uid] = (v, [a])
        else:
          entry[1].append(a)

    def _on_get(g: TensorGet, a: ir.Expr) -> None:
      if _is_float_val(g.tensor):
        pb.tensor_contribs.append((g.tensor, g.coords, a))

    for ve, ae in val_exprs_and_adjs:
      backprop_ssa(ve, ae, local_out, _on_ssa, lambda v, a: None, _on_get)

    self._backprop_local_stmts(cloned_body, local_adj, local_out, pb, internal_uids)
    self._backprop_local_stmts(cloned_pre, local_adj, local_out, pb, internal_uids)
    self._backprop_local_stmts(outer_pre, local_adj, local_out, pb, internal_uids)
    if outer_shape and self._shape_depends_on_outer(s.shape, outer_indices, outer_pre):
      self._emit_dependent_domain_pullback(
        outer_shape,
        outer_indices,
        outer_pre,
        s.shape,
        red_indices,
        local_out,
        pb,
        where=where_c,
        inner_pre_ids={id(st) for st in cloned_pre} if where_c is not None else None,
      )
      return
    pre_local = [*outer_pre, *cloned_pre]
    self._emit_domain_pullback(
      comb_shape, comb_indices, local_out, pb, where=where_c, pre_stmts=pre_local if where_c is not None else None
    )

  def _vjp_reduce_init(
    self,
    init_e: ir.Expr | None,
    d_init: ir.Expr,
    outer_shape: tuple[ir.Expr, ...],
    outer_indices: tuple[ir.Var, ...],
    outer_pre: list[ssa.Stmt],
    remat_sm: dict[int, ir.Expr],
  ) -> None:
    if init_e is None or isinstance(init_e, ir.Const) or not is_float(init_e):
      return
    ie = subst_ssa_expr(init_e, ssa_map=remat_sm)
    if not outer_shape:
      self._backprop_top_level(ie, d_init)
      return
    pb = _DomainPullback()
    local_out = list(outer_pre)
    internal_uids = {v.uid for sub in walk_ssa_stmts(local_out) for v in ssa_stmt_defs(sub)}
    local_adj: dict[int, ir.Expr] = {}

    def _on_init_ssa(v: ssa.Val, a: ir.Expr) -> None:
      if v.uid in internal_uids:
        prev = local_adj.get(v.uid)
        if prev is None:
          local_adj[v.uid] = _emit_const(local_out, a, f"ila_{v.name}")
        else:
          local_adj[v.uid] = _emit_const(local_out, _fop("add", v.dtype, prev, a), f"ila_{v.name}")
      elif _is_float_val(v):
        entry = pb.scalar_contribs.get(v.uid)
        if entry is None:
          pb.scalar_contribs[v.uid] = (v, [a])
        else:
          entry[1].append(a)

    backprop_ssa(
      ie,
      d_init,
      local_out,
      _on_init_ssa,
      lambda v, a: None,
      lambda g, a: pb.tensor_contribs.append((g.tensor, g.coords, a)) if _is_float_val(g.tensor) else None,
    )
    if local_adj:
      self._backprop_local_stmts(outer_pre, local_adj, local_out, pb, internal_uids)
    self._emit_domain_pullback(outer_shape, outer_indices, local_out, pb)

  def _vjp_reduce_add(
    self,
    s: ssa.Reduce,
    f: ir.Fold,
    p_res: ssa.Val,
    d_out: ir.Expr | None,
    outer_shape: tuple[ir.Expr, ...],
    outer_indices: tuple[ir.Var, ...],
    outer_pre: list[ssa.Stmt],
    remat_sm: dict[int, ir.Expr],
  ) -> None:
    assert d_out is not None
    self._vjp_reduce_init(f.init, d_out, outer_shape, outer_indices, outer_pre, remat_sm)
    red_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, red_idx)}
    sm: dict[int, ir.Expr] = dict(remat_sm)
    cloned_pre = _clone_ssa_block(s.pre, vm, sm, suffix="_ra")
    where_c = None if s.where is None else subst_ssa_expr(s.where, vm, sm)
    cloned_body = _clone_ssa_block(s.body, vm, sm, suffix="_ra")
    val_c = subst_ssa_expr(f.value, vm, sm)
    self._vjp_reduce_body_with_dval(
      s, [(val_c, d_out)], outer_shape, outer_indices, outer_pre, [], vm, sm, red_idx, cloned_pre, cloned_body, where_c
    )

  def _vjp_reduce_minmax(
    self,
    s: ssa.Reduce,
    f: ir.Fold,
    p_res: ssa.Val,
    p_out: ir.Expr,
    d_out: ir.Expr | None,
    outer_shape: tuple[ir.Expr, ...],
    outer_indices: tuple[ir.Var, ...],
    outer_pre: list[ssa.Stmt],
    remat_sm: dict[int, ir.Expr],
  ) -> None:
    """Tie-splitting VJP for ``max`` / ``min`` reductions (matching Parakeet's convention)."""
    assert d_out is not None
    t = p_res.dtype
    z = _zero_const(t)
    one = _one_const(t)

    # Count ties over red domain (producing scalar if top-level, or compact O(outer_shape) tensor if nested)
    if not outer_shape:
      c_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
      cvm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, c_idx)}
      csm: dict[int, ir.Expr] = dict(remat_sm)
      cpre = _clone_ssa_block(s.pre, cvm, csm, suffix="_tc")
      cwhere = None if s.where is None else subst_ssa_expr(s.where, cvm, csm)
      cbody = _clone_ssa_block(s.body, cvm, csm, suffix="_tc")
      cval = _cast_scalar(subst_ssa_expr(f.value, cvm, csm), t)
      hit_c = ops.select(ops.cmp("eq", cval, p_out), one, z)
      init_cnt = z
      if f.init is not None:
        init_c = _cast_scalar(subst_ssa_expr(f.init, ssa_map=remat_sm), t)
        init_cnt = ops.select(ops.cmp("eq", init_c, p_out), one, z)
      cnt_v = ssa.Val(f"ties_{p_res.name}", t)
      self.bwd_body.append(
        ssa.Reduce(
          s.shape,
          c_idx,
          (_make_simple_fold("add", hit_c, t, init_cnt, "ties"),),
          cbody,
          (cnt_v,),
          where=cwhere,
          pre=cpre,
          parallel=s.parallel,
        )
      )
      share_expr: ir.Expr = _emit_const(self.bwd_body, _fop("div", t, d_out, _fop("max", t, cnt_v, one)), "mm_share")
    else:
      # Nested inside ssa.Map(outer_shape): compute compact tie_count tensor of shape outer_shape!
      m_idx = tuple(ir.Var(f"tm{k}", Int64) for k in range(len(outer_shape)))
      c_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
      cvm = {ov.uid: nv for ov, nv in zip((*outer_indices, *s.indices), (*m_idx, *c_idx))}
      csm = dict(remat_sm)
      m_pre = _clone_ssa_block(outer_pre, cvm, csm, suffix="_tm")
      cpre = _clone_ssa_block(s.pre, cvm, csm, suffix="_tc")
      cwhere = None if s.where is None else subst_ssa_expr(s.where, cvm, csm)
      cbody = _clone_ssa_block(s.body, cvm, csm, suffix="_tc")
      p_out_m = subst_ssa_expr(p_out, cvm, csm)
      cval = _cast_scalar(subst_ssa_expr(f.value, cvm, csm), t)
      hit_c = ops.select(ops.cmp("eq", cval, p_out_m), one, z)
      init_cnt = z
      if f.init is not None:
        init_c = _cast_scalar(subst_ssa_expr(f.init, cvm, csm), t)
        init_cnt = ops.select(ops.cmp("eq", init_c, p_out_m), one, z)
      cnt_s = ssa.Val(f"ties_s_{p_res.name}", t)
      red_shape_m = tuple(subst_ssa_expr(d, cvm, csm) for d in s.shape)
      red_cnt = ssa.Reduce(
        red_shape_m,
        c_idx,
        (_make_simple_fold("add", hit_c, t, init_cnt, "ties"),),
        cbody,
        (cnt_s,),
        where=cwhere,
        pre=cpre,
      )
      ties_t = ssa.Val(f"ties_{p_res.name}", TensorType(t, outer_shape))
      self.bwd_body.append(ssa.Map(outer_shape, m_idx, [*m_pre, red_cnt], (ties_t,), (_fop("max", t, cnt_s, one),)))
      share_expr = _fop("div", t, d_out, TensorGet(ties_t, outer_indices))

    if f.init is not None:
      init_e = _cast_scalar(subst_ssa_expr(f.init, ssa_map=remat_sm), t)
      self._vjp_reduce_init(
        f.init, ops.select(ops.cmp("eq", init_e, p_out), share_expr, z), outer_shape, outer_indices, outer_pre, remat_sm
      )

    red_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, red_idx)}
    sm: dict[int, ir.Expr] = dict(remat_sm)
    cloned_pre = _clone_ssa_block(s.pre, vm, sm, suffix="_rmm")
    where_c = None if s.where is None else subst_ssa_expr(s.where, vm, sm)
    cloned_body = _clone_ssa_block(s.body, vm, sm, suffix="_rmm")
    val_c = subst_ssa_expr(f.value, vm, sm)
    extra: list[ssa.Stmt] = []
    val_ssa = _emit_const(extra, _cast_scalar(val_c, t), "mmv")
    d_val = ops.select(ops.cmp("eq", val_ssa, p_out), share_expr, z)
    self._vjp_reduce_body_with_dval(
      s,
      [(val_c, d_val)],
      outer_shape,
      outer_indices,
      outer_pre,
      extra,
      vm,
      sm,
      red_idx,
      cloned_pre,
      cloned_body,
      where_c,
    )

  def _vjp_reduce_mul(
    self,
    s: ssa.Reduce,
    f: ir.Fold,
    p_res: ssa.Val,
    d_out: ir.Expr | None,
    outer_shape: tuple[ir.Expr, ...],
    outer_indices: tuple[ir.Var, ...],
    outer_pre: list[ssa.Stmt],
    remat_sm: dict[int, ir.Expr],
  ) -> None:
    """Zero-safe VJP for product reductions (exact for 0, 1, or >=2 zeros)."""
    assert d_out is not None
    t = p_res.dtype
    z = _zero_const(t)
    one = _one_const(t)

    if not outer_shape:
      c_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
      cvm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, c_idx)}
      csm: dict[int, ir.Expr] = dict(remat_sm)
      cpre = _clone_ssa_block(s.pre, cvm, csm, suffix="_pz")
      cwhere = None if s.where is None else subst_ssa_expr(s.where, cvm, csm)
      cbody = _clone_ssa_block(s.body, cvm, csm, suffix="_pz")
      cv = _emit_const(cbody, _cast_scalar(subst_ssa_expr(f.value, cvm, csm), t), "pv")
      is_z = ops.cmp("eq", cv, z)
      safe_v = ops.select(is_z, one, cv)
      init_e = _cast_scalar(subst_ssa_expr(f.init, ssa_map=remat_sm), t) if f.init is not None else one
      init_is_z = ops.cmp("eq", init_e, z)
      safe_init = ops.select(init_is_z, one, init_e)
      r_nz = ssa.Val(f"nz_{p_res.name}", t)
      r_np = ssa.Val(f"np_{p_res.name}", t)
      self.bwd_body.append(
        ssa.Reduce(
          s.shape,
          c_idx,
          (
            _make_simple_fold("add", ops.select(is_z, one, z), t, ops.select(init_is_z, one, z), "nz"),
            _make_simple_fold("mul", safe_v, t, safe_init, "np"),
          ),
          cbody,
          (r_nz, r_np),
          where=cwhere,
          pre=cpre,
          parallel=s.parallel,
        )
      )
      nz_expr: ir.Expr = r_nz
      np_expr: ir.Expr = r_np
    else:
      m_idx = tuple(ir.Var(f"pm{k}", Int64) for k in range(len(outer_shape)))
      c_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
      cvm = {ov.uid: nv for ov, nv in zip((*outer_indices, *s.indices), (*m_idx, *c_idx))}
      csm = dict(remat_sm)
      m_pre = _clone_ssa_block(outer_pre, cvm, csm, suffix="_pm")
      cpre = _clone_ssa_block(s.pre, cvm, csm, suffix="_pz")
      cwhere = None if s.where is None else subst_ssa_expr(s.where, cvm, csm)
      cbody = _clone_ssa_block(s.body, cvm, csm, suffix="_pz")
      cv = _emit_const(cbody, _cast_scalar(subst_ssa_expr(f.value, cvm, csm), t), "pv")
      is_z = ops.cmp("eq", cv, z)
      safe_v = ops.select(is_z, one, cv)
      init_e = _cast_scalar(subst_ssa_expr(f.init, cvm, csm), t) if f.init is not None else one
      init_is_z = ops.cmp("eq", init_e, z)
      safe_init = ops.select(init_is_z, one, init_e)
      r_nz_s = ssa.Val(f"nzs_{p_res.name}", t)
      r_np_s = ssa.Val(f"nps_{p_res.name}", t)
      red_shape_p = tuple(subst_ssa_expr(d, cvm, csm) for d in s.shape)
      red_p = ssa.Reduce(
        red_shape_p,
        c_idx,
        (
          _make_simple_fold("add", ops.select(is_z, one, z), t, ops.select(init_is_z, one, z), "nz"),
          _make_simple_fold("mul", safe_v, t, safe_init, "np"),
        ),
        cbody,
        (r_nz_s, r_np_s),
        where=cwhere,
        pre=cpre,
      )
      nz_t = ssa.Val(f"nz_{p_res.name}", TensorType(t, outer_shape))
      np_t = ssa.Val(f"np_{p_res.name}", TensorType(t, outer_shape))
      self.bwd_body.append(ssa.Map(outer_shape, m_idx, [*m_pre, red_p], (nz_t, np_t), (r_nz_s, r_np_s)))
      nz_expr = TensorGet(nz_t, outer_indices)
      np_expr = TensorGet(np_t, outer_indices)

    if f.init is not None:
      init_o = _cast_scalar(subst_ssa_expr(f.init, ssa_map=remat_sm), t)
      i_is_z = ops.cmp("eq", init_o, z)
      safe_io = ops.select(i_is_z, one, init_o)
      p_other_i = ops.select(
        i_is_z,
        ops.select(ops.cmp("eq", nz_expr, one), np_expr, z),
        ops.select(ops.cmp("eq", nz_expr, z), _fop("div", t, np_expr, safe_io), z),
      )
      self._vjp_reduce_init(f.init, _fop("mul", t, d_out, p_other_i), outer_shape, outer_indices, outer_pre, remat_sm)

    red_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, red_idx)}
    sm: dict[int, ir.Expr] = dict(remat_sm)
    cloned_pre = _clone_ssa_block(s.pre, vm, sm, suffix="_rmul")
    where_c = None if s.where is None else subst_ssa_expr(s.where, vm, sm)
    cloned_body = _clone_ssa_block(s.body, vm, sm, suffix="_rmul")
    val_c = subst_ssa_expr(f.value, vm, sm)
    extra: list[ssa.Stmt] = []
    v_ssa = _emit_const(extra, _cast_scalar(val_c, t), "mv")
    v_is_z = ops.cmp("eq", v_ssa, z)
    safe_v2 = ops.select(v_is_z, one, v_ssa)
    at_z = ops.select(ops.cmp("eq", nz_expr, one), np_expr, z)
    at_nz = ops.select(ops.cmp("eq", nz_expr, z), _fop("div", t, np_expr, safe_v2), z)
    d_val = _fop("mul", t, d_out, ops.select(v_is_z, at_z, at_nz))
    self._vjp_reduce_body_with_dval(
      s,
      [(val_c, d_val)],
      outer_shape,
      outer_indices,
      outer_pre,
      extra,
      vm,
      sm,
      red_idx,
      cloned_pre,
      cloned_body,
      where_c,
    )

  def _vjp_reduce_online_lse(
    self,
    s: ssa.Reduce,
    f: ir.Fold,
    m_res: ssa.Val,
    m_out: ir.Expr,
    l_out: ir.Expr,
    d_m: ir.Expr | None,
    d_l: ir.Expr | None,
    outer_shape: tuple[ir.Expr, ...],
    outer_indices: tuple[ir.Var, ...],
    outer_pre: list[ssa.Stmt],
    remat_sm: dict[int, ir.Expr],
  ) -> None:
    """Exact shift-invariant VJP for ``online_lse`` ``(m, l)``."""
    t = m_res.dtype
    z = _zero_const(t)
    one = _one_const(t)
    carry = f.carries[0]
    dm_e = _cast_scalar(d_m, t) if d_m is not None else z
    dl_e = _cast_scalar(d_l, t) if d_l is not None else z

    # Effective max cotangent: tilde_dm = d_m - d_l * l
    tilde_dm = _fop("sub", t, dm_e, _fop("mul", t, dl_e, l_out))

    # Count ties at m_out (scalar if top-level, compact O(outer_shape) tensor if nested!)
    if not outer_shape:
      c_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
      cvm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, c_idx)}
      csm: dict[int, ir.Expr] = dict(remat_sm)
      cpre = _clone_ssa_block(s.pre, cvm, csm, suffix="_ltc")
      cwhere = None if s.where is None else subst_ssa_expr(s.where, cvm, csm)
      cbody = _clone_ssa_block(s.body, cvm, csm, suffix="_ltc")
      cval = _cast_scalar(subst_ssa_expr(f.value, cvm, csm), t)
      hit_c = ops.select(ops.cmp("eq", cval, m_out), one, z)
      cnt_v = ssa.Val(f"lties_{m_res.name}", t)
      self.bwd_body.append(
        ssa.Reduce(
          s.shape,
          c_idx,
          (_make_simple_fold("add", hit_c, t, z, "lties"),),
          cbody,
          (cnt_v,),
          where=cwhere,
          pre=cpre,
          parallel=s.parallel,
        )
      )
      m_share: ir.Expr = _emit_const(self.bwd_body, _fop("div", t, tilde_dm, _fop("max", t, cnt_v, one)), "lm_share")
    else:
      m_idx = tuple(ir.Var(f"lm{k}", Int64) for k in range(len(outer_shape)))
      c_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
      cvm = {ov.uid: nv for ov, nv in zip((*outer_indices, *s.indices), (*m_idx, *c_idx))}
      csm = dict(remat_sm)
      m_pre = _clone_ssa_block(outer_pre, cvm, csm, suffix="_lm")
      cpre = _clone_ssa_block(s.pre, cvm, csm, suffix="_ltc")
      cwhere = None if s.where is None else subst_ssa_expr(s.where, cvm, csm)
      cbody = _clone_ssa_block(s.body, cvm, csm, suffix="_ltc")
      m_out_m = subst_ssa_expr(m_out, cvm, csm)
      cval = _cast_scalar(subst_ssa_expr(f.value, cvm, csm), t)
      hit_c = ops.select(ops.cmp("eq", cval, m_out_m), one, z)
      cnt_s = ssa.Val(f"lties_s_{m_res.name}", t)
      red_shape_l = tuple(subst_ssa_expr(d, cvm, csm) for d in s.shape)
      red_cnt = ssa.Reduce(
        red_shape_l, c_idx, (_make_simple_fold("add", hit_c, t, z, "lties"),), cbody, (cnt_s,), where=cwhere, pre=cpre
      )
      ties_t = ssa.Val(f"lties_{m_res.name}", TensorType(t, outer_shape))
      self.bwd_body.append(ssa.Map(outer_shape, m_idx, [*m_pre, red_cnt], (ties_t,), (_fop("max", t, cnt_s, one),)))
      m_share = _fop("div", t, tilde_dm, TensorGet(ties_t, outer_indices))

    red_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, red_idx)}
    sm: dict[int, ir.Expr] = dict(remat_sm)
    cloned_pre = _clone_ssa_block(s.pre, vm, sm, suffix="_rlse")
    where_c = None if s.where is None else subst_ssa_expr(s.where, vm, sm)
    cloned_body = _clone_ssa_block(s.body, vm, sm, suffix="_rlse")
    x_c = subst_ssa_expr(f.value, vm, sm)
    w_c = subst_ssa_expr(carry.value, vm, sm)
    extra: list[ssa.Stmt] = []
    x_ssa = _emit_const(extra, _cast_scalar(x_c, t), "rlx")
    ex = _emit_const(extra, _fop("exp", t, _fop("sub", t, x_ssa, m_out)), "rlexp")
    d_x = _fop(
      "add",
      t,
      _fop("mul", t, dl_e, _fop("mul", t, _cast_scalar(w_c, t), ex)),
      ops.select(ops.cmp("eq", x_ssa, m_out), m_share, z),
    )
    pairs: list[tuple[ir.Expr, ir.Expr]] = [(x_c, d_x)]
    if not isinstance(w_c, ir.Const) and is_float(w_c):
      pairs.append((w_c, _fop("mul", t, dl_e, ex)))
    self._vjp_reduce_body_with_dval(
      s, pairs, outer_shape, outer_indices, outer_pre, extra, vm, sm, red_idx, cloned_pre, cloned_body, where_c
    )

  def _vjp_reduce_general_via_recur(
    self,
    s: ssa.Reduce,
    f: ir.Fold,
    d_p: ir.Expr | None,
    d_cs: tuple[ir.Expr | None, ...],
    outer_shape: tuple[ir.Expr, ...],
    outer_indices: tuple[ir.Var, ...],
    outer_pre: list[ssa.Stmt],
    remat_sm: dict[int, ir.Expr],
  ) -> None:
    """Exact VJP for arbitrary custom ``ir.Fold`` + ``Carry`` (1D, multi-axis, or nested in ``ssa.Map``)
    via ``ssa.Recur`` over ``(*outer_shape, prod(s.shape))`` with causal offset ``(0, ..., 0, -1)``."""
    # When s.shape depends on outer_indices or outer_pre (e.g. custom fold over RaggedArray),
    # iterate over outer_shape via nested ssa.ForRange so each slice's 1-D Recur shape is in scope.
    if outer_shape and self._shape_depends_on_outer(s.shape, outer_indices, outer_pre):
      fold_idx = next(idx_f for idx_f, fl in enumerate(s.folds) if fl is f)
      local_defs: set[int] = {v.uid for sub in walk_ssa_stmts([*outer_pre, s]) for v in ssa_stmt_defs(sub)}
      outer_reads: list[ssa.Val] = []
      seen_o: set[int] = set()

      def _collect_o(e: ir.Expr | None) -> None:
        if e is None:
          return
        for n in walk_ssa_expr(e):
          if isinstance(n, ssa.Val) and n.uid not in local_defs and _is_float_val(n):
            canon = self.remat_to_orig.get(n.uid, n)
            if canon.uid not in local_defs and canon.uid not in seen_o and canon.uid not in self.non_wrt_param_uids:
              seen_o.add(canon.uid)
              outer_reads.append(canon)

      for sub in walk_ssa_stmts([*outer_pre, s]):
        for ex in ssa_stmt_reads(sub):
          _collect_o(ex)
      _collect_o(d_p)
      for dc in d_cs:
        _collect_o(dc)
      if not outer_reads:
        return

      init_adjs: list[ssa.Val] = []
      for ov in outer_reads:
        if ov.is_tensor:
          init_adjs.append(self._ensure_tensor_adj(ov))
        else:
          cur = self.adj.get(ov.uid)
          if cur is None:
            init_adjs.append(_emit_const(self.bwd_body, _zero_const(ov.dtype), f"gz_{ov.name}"))
          elif isinstance(cur, ssa.Val):
            init_adjs.append(cur)
          else:
            init_adjs.append(_emit_const(self.bwd_body, _cast_scalar(cur, ov.dtype), f"g_{ov.name}"))

      def _build_gen_outer(
        dim: int,
        loop_vars: list[ir.Var],
        cur_inits: list[ssa.Val],
        target_block: list[ssa.Stmt],
      ) -> list[ssa.Val]:
        if dim == len(outer_shape):
          vm_o: dict[int, ir.Expr] = {ov.uid: lv for ov, lv in zip(outer_indices, loop_vars)}
          sm_o: dict[int, ir.Expr] = dict(remat_sm)
          emitted_outer = _clone_ssa_block(outer_pre, vm_o, sm_o, suffix="_dgo")
          cloned_s = _clone_ssa_stmt(s, vm_o, sm_o, suffix="_dgs")
          assert isinstance(cloned_s, ssa.Reduce)
          d_p_i = None if d_p is None else subst_ssa_expr(d_p, vm_o, sm_o)
          d_cs_i = tuple(None if dc is None else subst_ssa_expr(dc, vm_o, sm_o) for dc in d_cs)
          target_block.extend(emitted_outer)
          for sub in walk_ssa_stmts(emitted_outer):
            for dv in ssa_stmt_defs(sub):
              self.val_by_uid[dv.uid] = dv
          saved_bwd = self.bwd_body
          saved_adj = self.adj
          try:
            self.bwd_body = target_block
            self.adj = {ov.uid: cur for ov, cur in zip(outer_reads, cur_inits)}
            self._vjp_reduce_general_via_recur(cloned_s, cloned_s.folds[fold_idx], d_p_i, d_cs_i, (), (), [], {})
            for st_o in reversed(emitted_outer):
              self._vjp_stmt(st_o)
            next_vals: list[ssa.Val] = []
            for ov, cur in zip(outer_reads, cur_inits):
              nv = self.adj.get(ov.uid, cur)
              if isinstance(nv, ssa.Val):
                next_vals.append(nv)
              else:
                next_vals.append(_emit_const(target_block, _cast_scalar(nv, ov.dtype), f"g_{ov.name}"))
            return next_vals
          finally:
            self.bwd_body = saved_bwd
            self.adj = saved_adj

        lv = ir.Var(f"dgo_i{dim}", Int64)
        iter_args = [ssa.Val(f"dg_gi{dim}_{k}", v.ty) for k, v in enumerate(cur_inits)]
        res_args = [ssa.Val(f"dg_gr{dim}_{k}", v.ty) for k, v in enumerate(cur_inits)]
        body_stmts: list[ssa.Stmt] = []
        next_args = _build_gen_outer(dim + 1, [*loop_vars, lv], iter_args, body_stmts)
        carries = tuple(
          ssa.LoopCarry(init_v, ia, nx, rs) for init_v, ia, nx, rs in zip(cur_inits, iter_args, next_args, res_args)
        )
        target_block.append(ssa.ForRange(lv, ops.ZERO, outer_shape[dim], ops.ONE, body_stmts, carries=carries))
        return res_args

      final_adjs = _build_gen_outer(0, [], init_adjs, self.bwd_body)
      for ov, fv in zip(outer_reads, final_adjs):
        self.adj[ov.uid] = fv
      return

    # Flatten multi-axis reduction shape into a single linear reduction extent total_red
    if len(s.shape) == 1:
      total_red: ir.Expr = s.shape[0]
    else:
      total_red = s.shape[0]
      for d in s.shape[1:]:
        total_red = ops.imul(total_red, d)

    outer_r_idx = tuple(ir.Var(f"gro_{k}", Int64) for k in range(len(outer_shape)))
    i_var = ir.Var("gr_i", Int64)
    rec_shape = (*outer_shape, total_red)
    rec_indices = (*outer_r_idx, i_var)
    rec_offsets = ((*([0] * len(outer_shape)), -1),)
    rec_normal = (*([0] * len(outer_shape)), 1)

    vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(outer_indices, outer_r_idx)}
    sm: dict[int, ir.Expr] = dict(remat_sm)
    step_body: list[ssa.Stmt] = _clone_ssa_block(outer_pre, vm, sm, suffix="_gro") if outer_pre else []

    # Recover reduction coordinates from linear i_var in row-major order
    if len(s.shape) == 1:
      vm[s.indices[0].uid] = i_var
    else:
      strides: list[ir.Expr] = [ops.ONE] * len(s.shape)
      for k in range(len(s.shape) - 2, -1, -1):
        strides[k] = ops.imul(strides[k + 1], s.shape[k + 1])
      rem: ir.Expr = i_var
      for k, (idx_v, st_e) in enumerate(zip(s.indices, strides)):
        if k == len(s.shape) - 1:
          vm[idx_v.uid] = rem
        else:
          q_v = _emit_const(step_body, ops.idiv(rem, st_e), f"gr_c{k}")
          r_v = _emit_const(step_body, ops.imod(rem, st_e), f"gr_r{k}")
          vm[idx_v.uid] = q_v
          rem = r_v

    state_fields: list[ScalarType] = [f.a.type.strong, *(c.a.type.strong for c in f.carries)]
    n_state = len(state_fields)
    # When f.init is None and s.where is present, track a Bool `has_val` carry so the first
    # active element seeds directly even when s.where is False at i == 0 (fixes uninitialized
    # filtered fold mis-seeding).
    track_has_val = f.init is None and s.where is not None
    fields: list[ScalarType] = [*state_fields, Bool] if track_has_val else list(state_fields)
    preds = tuple(ir.Var(f"gr_p{k}", ft) for k, ft in enumerate(fields))
    zero_inits = tuple(ir.Const(False, Bool) if ft is Bool else _zero_const(ft) for ft in fields)

    step_body.extend(_clone_ssa_block(s.pre, vm, sm, suffix="_gr"))

    is_first_idx = ops.cmp("eq", i_var, ops.ZERO)
    # Seeded folds: inject f.init / c.init at i == 0 inside step_body so outer-dependent seeds
    # (referencing outer_indices / outer_pre) differentiate cleanly through _vjp_recur!
    if f.init is not None:
      init_exprs = tuple(
        _cast_scalar(subst_ssa_expr(ie, vm, sm), ft) if ie is not None else _zero_const(ft)
        for ie, ft in zip((f.init, *(c.init for c in f.carries)), state_fields)
      )
      eff_preds: tuple[ir.Expr, ...] = tuple(
        ops.select(is_first_idx, ie, pv) for ie, pv in zip(init_exprs, preds[:n_state])
      )
    else:
      init_exprs = ()
      eff_preds = preds[:n_state]

    if s.where is not None:
      # Guard s.body and f.combine inside ssa.If(where_cond, ...) so skipped lanes never execute
      # checks, loads, or combiner ops from s.body in either the forward grid or reverse sweep!
      w_val = _emit_const(step_body, subst_ssa_expr(s.where, vm, sm), "gr_where")
      then_vm = dict(vm)
      then_sm = dict(sm)
      then_body = _clone_ssa_block(s.body, then_vm, then_sm, suffix="_gr")
      cvm = dict(then_vm)
      cvm[f.a.uid] = eff_preds[0]
      cvm[f.b.uid] = subst_ssa_expr(f.value, then_vm, then_sm)
      for k, c in enumerate(f.carries):
        cvm[c.a.uid] = eff_preds[k + 1]
        cvm[c.b.uid] = subst_ssa_expr(c.value, then_vm, then_sm)
      _lower_combine_ir_to_ssa(f.combine, cvm, then_sm, then_body)
      raw_next: tuple[ir.Expr, ...] = (
        _cast_scalar(subst_ssa_expr(f.combined, cvm, then_sm), state_fields[0]),
        *(_cast_scalar(subst_ssa_expr(c.combined, cvm, then_sm), state_fields[k + 1]) for k, c in enumerate(f.carries)),
      )
      if f.init is None:
        first_vals = (
          _cast_scalar(cvm[f.b.uid], state_fields[0]),
          *(_cast_scalar(cvm[c.b.uid], state_fields[k + 1]) for k, c in enumerate(f.carries)),
        )
        pred_has_val = preds[n_state]
        first_active = ops.lnot(pred_has_val)
        then_state = tuple(ops.select(first_active, fv, nv) for fv, nv in zip(first_vals, raw_next))
        then_vals: tuple[ir.Expr, ...] = (*then_state, ir.Const(True, Bool))
        else_vals: tuple[ir.Expr, ...] = (*preds[:n_state], pred_has_val)
      else:
        then_vals = raw_next
        else_vals = eff_preds
      phi_vals: list[ssa.Val] = []
      phis: list[ssa.Phi] = []
      for k, (ft, tv, ev) in enumerate(zip(fields, then_vals, else_vals)):
        pv = ssa.Val(f"gr_nxt{k}", ft)
        tv_s = _emit_const(then_body, _cast_scalar(tv, ft), f"gr_nt{k}")
        phis.append(ssa.Phi(pv, tv_s, _cast_scalar(ev, ft)))
        phi_vals.append(pv)
      step_body.append(ssa.If(w_val, then_body, [], tuple(phis)))
      next_vals: tuple[ir.Expr, ...] = tuple(phi_vals)
    else:
      step_body.extend(_clone_ssa_block(s.body, vm, sm, suffix="_gr"))
      # Map fold.a / carries.a -> eff_preds, fold.b / carries.b -> step values
      cvm = dict(vm)
      cvm[f.a.uid] = eff_preds[0]
      cvm[f.b.uid] = subst_ssa_expr(f.value, vm, sm)
      for k, c in enumerate(f.carries):
        cvm[c.a.uid] = eff_preds[k + 1]
        cvm[c.b.uid] = subst_ssa_expr(c.value, vm, sm)
      _lower_combine_ir_to_ssa(f.combine, cvm, sm, step_body)
      raw_next = (
        _cast_scalar(subst_ssa_expr(f.combined, cvm, sm), state_fields[0]),
        *(_cast_scalar(subst_ssa_expr(c.combined, cvm, sm), state_fields[k + 1]) for k, c in enumerate(f.carries)),
      )
      if f.init is None:
        first_vals = (
          _cast_scalar(cvm[f.b.uid], state_fields[0]),
          *(_cast_scalar(cvm[c.b.uid], state_fields[k + 1]) for k, c in enumerate(f.carries)),
        )
        next_vals = tuple(ops.select(is_first_idx, fv, nv) for fv, nv in zip(first_vals, raw_next))
      else:
        next_vals = raw_next

    # Run forward grid ssa.Recur and differentiate it using our exact ssa.Recur VJP!
    grid_res = tuple(ssa.Val(f"gr_h{k}", TensorType(ft, rec_shape)) for k, ft in enumerate(fields))
    synth_recur = ssa.Recur(
      shape=rec_shape,
      indices=rec_indices,
      offsets=rec_offsets,
      fields=tuple(fields),
      init_regions=(RecurInitRegion(zero_inits),),
      step_body=step_body,
      results=grid_res,
      predecessors=(preds,),
      next_vals=next_vals,
      initial=zero_inits,
      normal=rec_normal,
    )
    self.bwd_body.append(synth_recur)

    # Seed cotangents at final element (total_red - 1) across all outer_shape coordinates
    all_d = (d_p, *d_cs)
    live_seed_specs = [
      (k, grid_res[k], dg, state_fields[k])
      for k, dg in enumerate(all_d)
      if dg is not None and state_fields[k].kind == "f"
    ]
    if live_seed_specs:
      s_outer_idx = tuple(ir.Var(f"grs_o{k}", Int64) for k in range(len(outer_shape)))
      ti = ir.Var("gr_ti", Int64)
      s_vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(outer_indices, s_outer_idx)}
      s_sm: dict[int, ir.Expr] = dict(remat_sm)
      s_body = _clone_ssa_block(outer_pre, s_vm, s_sm, suffix="_grs") if outer_pre else []
      at_last = ops.cmp("eq", ti, ops.isub(total_red, ops.ONE))
      seed_vals: list[ssa.Val] = []
      seed_yields: list[ir.Expr] = []
      for _, gr, dg, ft in live_seed_specs:
        dg_c = subst_ssa_expr(dg, s_vm, s_sm)
        st_val = ssa.Val(f"g_{gr.name}", TensorType(ft, rec_shape))
        seed_vals.append(st_val)
        seed_yields.append(ops.select(at_last, _cast_scalar(dg_c, ft), _zero_const(ft)))
        self.adj[gr.uid] = st_val
      self.bwd_body.append(ssa.Map(rec_shape, (*s_outer_idx, ti), s_body, tuple(seed_vals), tuple(seed_yields)))

    # If seeded and total_red == 0 (empty reduction), propagate d_p / d_cs directly to f.init / c.init
    if f.init is not None and live_seed_specs:
      is_empty = ops.cmp("le", total_red, ops.ZERO)
      e_outer_idx = tuple(ir.Var(f"gre_o{k}", Int64) for k in range(len(outer_shape)))
      e_vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(outer_indices, e_outer_idx)}
      e_sm: dict[int, ir.Expr] = dict(remat_sm)
      e_local: list[ssa.Stmt] = _clone_ssa_block(outer_pre, e_vm, e_sm, suffix="_gre") if outer_pre else []
      e_inits = (f.init, *(c.init for c in f.carries))
      if not outer_shape:
        for k, _, dg, ft in live_seed_specs:
          ie = e_inits[k]
          if ie is not None:
            d_empty = ops.select(is_empty, _cast_scalar(dg, ft), _zero_const(ft))
            self._backprop_top_level(subst_ssa_expr(ie, e_vm, e_sm), d_empty)
      else:
        internal_e_uids = {v.uid for sub in walk_ssa_stmts(e_local) for v in ssa_stmt_defs(sub)}
        e_adj: dict[int, ir.Expr] = {}
        e_pb = _DomainPullback()

        def _on_e_ssa(v: ssa.Val, a: ir.Expr) -> None:
          if v.uid in internal_e_uids:
            prev = e_adj.get(v.uid)
            e_adj[v.uid] = (
              _emit_const(e_local, a, f"lea_{v.name}")
              if prev is None
              else _emit_const(e_local, _fop("add", v.dtype, prev, a), f"lea_{v.name}")
            )
          elif _is_float_val(v):
            entry = e_pb.scalar_contribs.get(v.uid)
            if entry is None:
              e_pb.scalar_contribs[v.uid] = (v, [a])
            else:
              entry[1].append(a)

        def _on_e_get(g: TensorGet, a: ir.Expr) -> None:
          if _is_float_val(g.tensor):
            e_pb.tensor_contribs.append((g.tensor, g.coords, a))

        any_init_diff = False
        for k, _, dg, ft in live_seed_specs:
          ie = e_inits[k]
          if ie is not None:
            ie_c = subst_ssa_expr(ie, e_vm, e_sm)
            dg_c = subst_ssa_expr(dg, e_vm, e_sm)
            d_empty = ops.select(is_empty, _cast_scalar(dg_c, ft), _zero_const(ft))
            backprop_ssa(ie_c, d_empty, e_local, _on_e_ssa, lambda v, a: None, _on_e_get)
            any_init_diff = True
        if any_init_diff:
          self._backprop_local_stmts(e_local, e_adj, e_local, e_pb, internal_e_uids)
          if e_pb.scalar_contribs or e_pb.tensor_contribs:
            self._emit_domain_pullback(outer_shape, e_outer_idx, e_local, e_pb)

    self._vjp_recur(synth_recur)

  # ---- VJP of ssa.Recur (Reversed Offset Cone + O(sqrt(span)) Policy) ------

  def _vjp_recur(self, s: ssa.Recur) -> None:
    """Reverse-mode AD of ``ssa.Recur`` using a genuine reversed-cone ``ssa.Recur``
    with ``offsets = (-delta for delta in offsets)`` and ``normal = (-n for n in normal)``."""
    if s.scan_fold is not None:
      s = _normalize_scan_recur(s)

    if s.track_max and s.max_results is not None and any(mr.uid in self.adj for mr in s.max_results):
      raise UnsupportedError("differentiating a wavefront with tracked maximum is unsupported")

    if not any(r.uid in self.adj and _is_float_val(r) for r in s.results):
      return

    rank = len(s.shape)
    k_fields = len(s.fields)
    n_offs = len(s.offsets)

    # Prune statically dead fields (prevents NaNs from unused singular fields like sqrt(0.0)!)
    seed_fields = {f for f in range(k_fields) if s.results[f].uid in self.adj and _is_float_val(s.results[f])}
    live_fields = set(seed_fields)
    pred_uid_to_field = {s.predecessors[p][f].uid: f for p in range(n_offs) for f in range(k_fields)}
    stmt_deps: dict[int, set[int]] = {}
    for sub in walk_ssa_stmts(s.step_body):
      defs_u = [v.uid for v in ssa_stmt_defs(sub)]
      reads_u: set[int] = set()
      for ex in ssa_stmt_reads(sub):
        for n in walk_ssa_expr(ex):
          if isinstance(n, (ssa.Val, ir.Var)):
            reads_u.add(n.uid)
      for d_u in defs_u:
        stmt_deps.setdefault(d_u, set()).update(reads_u)
    changed_lf = True
    while changed_lf:
      changed_lf = False
      for g_f in list(live_fields):
        work_u = [n.uid for n in walk_ssa_expr(s.next_vals[g_f]) if isinstance(n, (ssa.Val, ir.Var))]
        seen_u = set(work_u)
        while work_u:
          u = work_u.pop()
          if u in pred_uid_to_field:
            pf = pred_uid_to_field[u]
            if pf not in live_fields and s.fields[pf].kind == "f":
              live_fields.add(pf)
              changed_lf = True
          for dep_u in stmt_deps.get(u, ()):
            if dep_u not in seen_u:
              seen_u.add(dep_u)
              work_u.append(dep_u)

    # Propagate cotangents to s.initial when scalar-returning domain is empty (e.g. shape=(3, 0, 5))
    if not all(r.is_tensor for r in s.results) and s.initial:
      nonempty_e: ir.Expr = ops.cmp("gt", s.shape[0], ops.ZERO)
      for d in s.shape[1:]:
        nonempty_e = ops.land(nonempty_e, ops.cmp("gt", d, ops.ZERO))
      is_empty_e = ops.lnot(nonempty_e)
      for f_idx in sorted(live_fields):
        r = s.results[f_idx]
        dr = self.adj.get(r.uid)
        if dr is not None and not r.is_tensor and f_idx < len(s.initial):
          ft = s.fields[f_idx]
          d_init_e = ops.select(is_empty_e, _cast_scalar(dr, ft), _zero_const(ft))
          self._backprop_top_level(self._resolve_expr_remat(s.initial[f_idx]), d_init_e)
    normal = s.normal if s.normal is not None else tuple(1 for _ in range(rank))
    rev_offsets = tuple(tuple(-d for d in delta) for delta in s.offsets)
    rev_normal = tuple(-n for n in normal)
    lags = tuple(-sum(a * b for a, b in zip(normal, delta)) for delta in s.offsets)
    max_lag = max(lags)
    const_dims = [_const_int(d) for d in s.shape]
    span_c: int | None = None
    stride_hint: int | None = None
    if all(c is not None for c in const_dims):
      span_c = sum(abs(w) * max(c - 1, 0) for w, c in zip(normal, const_dims) if c is not None) + 1
      stride_hint = max(max_lag, max(1, math.isqrt(span_c)))
    ckpt_info = _RecurCheckpointInfo(
      rank=rank,
      offsets=s.offsets,
      reversed_offsets=rev_offsets,
      normal=normal,
      reversed_normal=rev_normal,
      max_lag=max_lag,
      stride_hint=stride_hint,
    )
    for r in s.results:
      self.recur_checkpoints[r.uid] = ckpt_info

    remat_sm = self._resolve_stmt_remat(s)

    # Use 2-level O(sqrt(span) * L * W) hyperplane-band checkpointing for scalar-returning
    # N-D recurrences (rank >= 2) unless statically known to be tiny (span <= 2 * max_lag).
    if not all(r.is_tensor for r in s.results) and rank >= 2 and (span_c is None or span_c > 2 * max_lag):
      self._vjp_recur_checkpointed(s, normal, lags, max_lag, live_fields, remat_sm, span_c)
      return

    # Step 1: Ensure primal state grids H[f] of shape s.shape are available!
    if all(r.is_tensor for r in s.results):
      primal_grids = s.results
    else:
      # Forward ssa.Recur returned scalar final corner(s); re-run as tensor-returning
      # ssa.Recur (with checkpointing policy recorded above) so every cell has primal states!
      grid_vm: dict[int, ir.Expr] = {}
      grid_sm: dict[int, ir.Expr] = dict(remat_sm)
      g_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
      for ov, nv in zip(s.indices, g_idx):
        grid_vm[ov.uid] = nv
      g_preds: list[tuple[ir.Var, ...]] = []
      for pg in s.predecessors:
        npg = tuple(ir.Var(v.name, v.type) for v in pg)
        for ov, nv in zip(pg, npg):
          grid_vm[ov.uid] = nv
        g_preds.append(npg)
      g_inits = tuple(
        RecurInitRegion(
          tuple(subst_ssa_expr(e, {}, grid_sm) for e in reg.values),
          _clone_ssa_block(reg.body, {}, dict(grid_sm), suffix="_fg"),
        )
        for reg in s.init_regions
      )
      g_body = _clone_ssa_block(s.step_body, grid_vm, grid_sm, suffix="_fg")
      g_next = tuple(subst_ssa_expr(e, grid_vm, grid_sm) for e in s.next_vals)
      g_res = tuple(ssa.Val(f"grid_{r.name}", TensorType(ft, s.shape)) for r, ft in zip(s.results, s.fields))
      self.bwd_body.append(
        ssa.Recur(
          shape=s.shape,
          indices=g_idx,
          offsets=s.offsets,
          fields=s.fields,
          init_regions=g_inits,
          step_body=g_body,
          results=g_res,
          band=s.band,
          predecessors=tuple(g_preds),
          next_vals=g_next,
          initial=tuple(subst_ssa_expr(e, {}, remat_sm) for e in s.initial),
          normal=normal,
          legacy_edges=s.legacy_edges,
        )
      )
      primal_grids = g_res

    # Step 2: Build the reversed-cone ssa.Recur carrying:
    #   fields 0 .. K-1           : lambda_f(c) = total cotangent of state[f][c]
    #   fields K + p*K + f        : msg_{p,f}(c) = sum_g lambda_g(c) * d(next_g)/d(pred[p][f])
    # At cell c, reverse offset rev_offsets[p] = -offsets[p] reads cell (c - offsets[p]),
    # whose field (K + p*K + f) IS the exact message sent from (c - offsets[p]) to c!
    rev_fields: list[ScalarType] = [*s.fields]
    for _ in range(n_offs):
      rev_fields.extend(s.fields)
    n_rev_fields = len(rev_fields)

    r_idx = tuple(ir.Var(f"rev_{v.name}", Int64) for v in s.indices)
    # Reverse predecessor vars: one group per reverse offset p, each of length n_rev_fields
    rev_preds: list[tuple[ir.Var, ...]] = []
    for p in range(n_offs):
      rev_preds.append(tuple(ir.Var(f"rp{p}_{m}", rev_fields[m]) for m in range(n_rev_fields)))

    # Boundary init regions for reverse sweep: all zeros (cells beyond boundary send 0)
    rev_init_regions = tuple(RecurInitRegion(tuple(_zero_const(ft) for ft in rev_fields)) for _ in range(n_offs))

    # Inside reverse step_body at cell r_idx:
    # (a) Reconstruct forward predecessor values pred_vals[p][f] from primal_grids at (r_idx + offsets[p])
    #     or init_regions[p].values[f] when out-of-bounds (or out-of-band).
    rev_step_body: list[ssa.Stmt] = []
    fwd_pred_ssa: list[list[ssa.Val]] = []
    fwd_in_bounds: list[ssa.Val] = []

    def _bnd_val_expr(coords_v: tuple[ir.Var, ...], p_idx_off: int, f_i: int, sm_map: dict[int, ir.Expr]) -> ir.Expr:
      if s.legacy_edges and p_idx_off == 2 and len(s.init_regions) >= 3:
        top_e = subst_ssa_expr(s.init_regions[0].values[f_i], {}, sm_map)
        left_e = subst_ssa_expr(s.init_regions[1].values[f_i], {}, sm_map)
        cor_e = subst_ssa_expr(s.initial[f_i] if f_i < len(s.initial) else s.init_regions[2].values[f_i], {}, sm_map)
        ft_i = s.fields[f_i]
        return ops.select(
          ops.cmp("gt", coords_v[1], ops.ZERO),
          _cast_scalar(top_e, ft_i),
          ops.select(ops.cmp("gt", coords_v[0], ops.ZERO), _cast_scalar(left_e, ft_i), _cast_scalar(cor_e, ft_i)),
        )
      return subst_ssa_expr(s.init_regions[p_idx_off].values[f_i], {}, sm_map)

    for p, (delta, reg) in enumerate(zip(s.offsets, s.init_regions)):
      nbr_coords: list[ir.Expr] = []
      in_b: ir.Expr = ir.Const(True, Bool)
      for coord, dim, d_off in zip(r_idx, s.shape, delta):
        nc = coord if d_off == 0 else ops.iadd(coord, ir.Const(d_off, Int64))
        nbr_coords.append(nc)
        if d_off < 0:
          in_b = ops.land(in_b, ops.cmp("ge", nc, ops.ZERO))
        elif d_off > 0:
          in_b = ops.land(in_b, ops.cmp("lt", nc, dim))
      if s.band is not None and rank == 2:
        if s.legacy_edges:
          if p == 0:
            in_b = ops.land(in_b, ops.cmp("le", ops.isub(r_idx[1], ops.isub(r_idx[0], ops.ONE)), s.band))
          elif p == 1:
            in_b = ops.land(in_b, ops.cmp("le", ops.isub(r_idx[0], ops.isub(r_idx[1], ops.ONE)), s.band))
        else:
          diff_n = ops.isub(nbr_coords[0], nbr_coords[1])
          abs_n = ops.imax(diff_n, ops.isub(ops.ZERO, diff_n))
          in_b = ops.land(in_b, ops.cmp("le", abs_n, s.band))
      in_b_val = _emit_const(rev_step_body, in_b, f"inb_{p}")
      fwd_in_bounds.append(in_b_val)

      # Safe clamped coords + ssa.If to avoid out-of-bounds loads
      then_b: list[ssa.Stmt] = []
      else_b = _clone_ssa_block(reg.body, {}, dict(remat_sm), suffix=f"_rb{p}")
      phis: list[ssa.Phi] = []
      p_vals: list[ssa.Val] = []
      for f_idx in range(k_fields):
        ft = s.fields[f_idx]
        pv = ssa.Val(f"fp_{p}_{f_idx}", ft)
        tv = _emit_const(then_b, TensorGet(primal_grids[f_idx], tuple(nbr_coords)), f"fpl_{p}_{f_idx}")
        bv = _bnd_val_expr(r_idx, p, f_idx, remat_sm)
        ev = _emit_const(else_b, _cast_scalar(bv, ft), f"fpb_{p}_{f_idx}")
        phis.append(ssa.Phi(pv, tv, ev))
        p_vals.append(pv)
      rev_step_body.append(ssa.If(in_b_val, then_b, else_b, tuple(phis)))
      fwd_pred_ssa.append(p_vals)

    # (b) Compute incoming cotangent lambda_f(c) = dOut_f(c) + sum_p rev_preds[p][K + p*K + f]
    #     (for scalar-returning forward recur, final corner is always (dim - 1, ..., dim - 1)!)
    corner_cond: ir.Expr = ir.Const(True, Bool)
    for coord, dim in zip(r_idx, s.shape):
      corner_cond = ops.land(corner_cond, ops.cmp("eq", coord, ops.isub(dim, ops.ONE)))

    lam_vals: list[ssa.Val] = []
    for f_idx in range(k_fields):
      ft = s.fields[f_idx]
      if ft.kind != "f" or f_idx not in live_fields:
        lam_vals.append(_emit_const(rev_step_body, _zero_const(ft), f"lam_{f_idx}"))
        continue
      r = s.results[f_idx]
      dr = self.adj.get(r.uid)
      if dr is None:
        acc_e: ir.Expr = _zero_const(ft)
      elif r.is_tensor:
        assert isinstance(dr, ssa.Val) and dr.is_tensor
        acc_e = TensorGet(dr, r_idx)
      else:
        acc_e = ops.select(corner_cond, _cast_scalar(dr, ft), _zero_const(ft))
      for p in range(n_offs):
        msg_slot = k_fields + p * k_fields + f_idx
        acc_e = _fop("add", ft, acc_e, rev_preds[p][msg_slot])
      lam_vals.append(_emit_const(rev_step_body, acc_e, f"lam_{f_idx}"))

    # (c) Re-run forward step_body at r_idx with reconstructed predecessors and backprop
    #     from next_vals (seeded with lam_vals) to obtain msg_{p,f}(c) for all p, f!
    step_vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, r_idx)}
    for p in range(n_offs):
      for f_idx in range(k_fields):
        step_vm[s.predecessors[p][f_idx].uid] = fwd_pred_ssa[p][f_idx]
    step_sm: dict[int, ir.Expr] = dict(remat_sm)
    cloned_step = _clone_ssa_block(s.step_body, step_vm, step_sm, suffix="_rs")
    rev_step_body.extend(cloned_step)

    internal_step_uids = {v.uid for sub in walk_ssa_stmts(cloned_step) for v in ssa_stmt_defs(sub)}
    pred_ssa_uids = {pv.uid for grp in fwd_pred_ssa for pv in grp}
    local_track_uids = internal_step_uids | pred_ssa_uids
    local_adj: dict[int, ir.Expr] = {}
    dummy_pb = _DomainPullback()

    def _on_r_ssa(v: ssa.Val, a: ir.Expr) -> None:
      if v.uid in local_track_uids:
        prev = local_adj.get(v.uid)
        if prev is None:
          local_adj[v.uid] = _emit_const(rev_step_body, a, f"rla_{v.name}")
        else:
          local_adj[v.uid] = _emit_const(rev_step_body, _fop("add", v.dtype, prev, a), f"rla_{v.name}")

    for f_idx in range(k_fields):
      if s.fields[f_idx].kind != "f" or f_idx not in live_fields:
        continue
      nv_c = subst_ssa_expr(s.next_vals[f_idx], step_vm, step_sm)
      backprop_ssa(nv_c, lam_vals[f_idx], rev_step_body, _on_r_ssa, lambda v, a: None, lambda g, a: None)

    self._backprop_local_stmts(cloned_step, local_adj, rev_step_body, dummy_pb, local_track_uids)

    # Assemble next_vals for reverse ssa.Recur: (lam_0..lam_{K-1}, msg_{0,0}..msg_{P-1,K-1})
    rev_next_vals: list[ir.Expr] = [*lam_vals]
    for p in range(n_offs):
      for f_idx in range(k_fields):
        ft = s.fields[f_idx]
        pv = fwd_pred_ssa[p][f_idx]
        msg_e = local_adj.get(pv.uid, _zero_const(ft)) if f_idx in live_fields else _zero_const(ft)
        rev_next_vals.append(_cast_scalar(msg_e, ft))

    rev_results = tuple(ssa.Val(f"rev_f{m}", TensorType(rev_fields[m], s.shape)) for m in range(n_rev_fields))
    self.bwd_body.append(
      ssa.Recur(
        shape=s.shape,
        indices=r_idx,
        offsets=rev_offsets,
        fields=tuple(rev_fields),
        init_regions=rev_init_regions,
        step_body=rev_step_body,
        results=rev_results,
        band=s.band,
        predecessors=tuple(rev_preds),
        next_vals=tuple(rev_next_vals),
        initial=tuple(_zero_const(ft) for ft in rev_fields),
        normal=rev_normal,
      )
    )

    # Step 3: Parallel pullback over s.shape into outer inputs (step_body / next_vals)
    #         AND boundary init_regions!
    p_idx = tuple(ir.Var(f"rp_i{k}", Int64) for k in range(rank))
    p_local: list[ssa.Stmt] = []
    p_fwd_preds: list[list[ssa.Val]] = []
    p_in_bounds: list[ssa.Val] = []

    for p, (delta, reg) in enumerate(zip(s.offsets, s.init_regions)):
      nbr_coords = []
      in_b = ir.Const(True, Bool)
      for coord, dim, d_off in zip(p_idx, s.shape, delta):
        nc = coord if d_off == 0 else ops.iadd(coord, ir.Const(d_off, Int64))
        nbr_coords.append(nc)
        if d_off < 0:
          in_b = ops.land(in_b, ops.cmp("ge", nc, ops.ZERO))
        elif d_off > 0:
          in_b = ops.land(in_b, ops.cmp("lt", nc, dim))
      if s.band is not None and rank == 2:
        if s.legacy_edges:
          if p == 0:
            in_b = ops.land(in_b, ops.cmp("le", ops.isub(p_idx[1], ops.isub(p_idx[0], ops.ONE)), s.band))
          elif p == 1:
            in_b = ops.land(in_b, ops.cmp("le", ops.isub(p_idx[0], ops.isub(p_idx[1], ops.ONE)), s.band))
        else:
          diff_n = ops.isub(nbr_coords[0], nbr_coords[1])
          abs_n = ops.imax(diff_n, ops.isub(ops.ZERO, diff_n))
          in_b = ops.land(in_b, ops.cmp("le", abs_n, s.band))
      in_b_val = _emit_const(p_local, in_b, f"pinb_{p}")
      p_in_bounds.append(in_b_val)

      then_b = []
      else_b = _clone_ssa_block(reg.body, {}, dict(remat_sm), suffix=f"_pb{p}")
      phis = []
      p_vals = []
      for f_idx in range(k_fields):
        ft = s.fields[f_idx]
        pv = ssa.Val(f"pfp_{p}_{f_idx}", ft)
        tv = _emit_const(then_b, TensorGet(primal_grids[f_idx], tuple(nbr_coords)), f"pfpl_{p}_{f_idx}")
        bv = _bnd_val_expr(p_idx, p, f_idx, remat_sm)
        ev = _emit_const(else_b, _cast_scalar(bv, ft), f"pfpb_{p}_{f_idx}")
        phis.append(ssa.Phi(pv, tv, ev))
        p_vals.append(pv)
      p_local.append(ssa.If(in_b_val, then_b, else_b, tuple(phis)))
      p_fwd_preds.append(p_vals)

    p_vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, p_idx)}
    for p in range(n_offs):
      for f_idx in range(k_fields):
        p_vm[s.predecessors[p][f_idx].uid] = p_fwd_preds[p][f_idx]
    p_sm: dict[int, ir.Expr] = dict(remat_sm)
    p_cloned_step = _clone_ssa_block(s.step_body, p_vm, p_sm, suffix="_pstep")
    p_local.extend(p_cloned_step)
    p_internal = {v.uid for sub in walk_ssa_stmts(p_local) for v in ssa_stmt_defs(sub)}
    p_local_adj: dict[int, ir.Expr] = {}
    p_pb = _DomainPullback()

    def _on_p_ssa(v: ssa.Val, a: ir.Expr) -> None:
      if v.uid in p_internal:
        prev = p_local_adj.get(v.uid)
        if prev is None:
          p_local_adj[v.uid] = _emit_const(p_local, a, f"pla_{v.name}")
        else:
          p_local_adj[v.uid] = _emit_const(p_local, _fop("add", v.dtype, prev, a), f"pla_{v.name}")
      elif _is_float_val(v):
        entry = p_pb.scalar_contribs.get(v.uid)
        if entry is None:
          p_pb.scalar_contribs[v.uid] = (v, [a])
        else:
          entry[1].append(a)

    def _on_p_get(g: TensorGet, a: ir.Expr) -> None:
      if _is_float_val(g.tensor):
        p_pb.tensor_contribs.append((g.tensor, g.coords, a))

    # Band guard for cell p_idx
    band_ok: ir.Expr | None = None
    if s.band is not None and rank == 2:
      diff_c = ops.isub(p_idx[0], p_idx[1])
      abs_c = ops.imax(diff_c, ops.isub(ops.ZERO, diff_c))
      band_ok = ops.cmp("le", abs_c, s.band)

    for f_idx in range(k_fields):
      if s.fields[f_idx].kind != "f" or f_idx not in live_fields:
        continue
      lam_e: ir.Expr = TensorGet(rev_results[f_idx], p_idx)
      if band_ok is not None:
        lam_e = ops.select(band_ok, lam_e, _zero_const(s.fields[f_idx]))
      nv_c = subst_ssa_expr(s.next_vals[f_idx], p_vm, p_sm)
      backprop_ssa(nv_c, lam_e, p_local, _on_p_ssa, lambda v, a: None, _on_p_get)

    self._backprop_local_stmts(p_cloned_step, p_local_adj, p_local, p_pb, p_internal)

    # Also propagate boundary cotangents from msg_{p, f} where `not in_bounds(c + delta_p)`!
    for p, reg in enumerate(s.init_regions):
      not_inb = ops.prim("not", (p_in_bounds[p],), Bool)
      if band_ok is not None:
        not_inb = ops.land(band_ok, not_inb)
      reg_sm: dict[int, ir.Expr] = dict(remat_sm)
      reg_cloned = _clone_ssa_block(reg.body, {}, reg_sm, suffix=f"_pbr{p}") if reg.body else []
      if reg_cloned:
        p_local.extend(reg_cloned)
        p_internal.update(v.uid for sub in walk_ssa_stmts(reg_cloned) for v in ssa_stmt_defs(sub))
      for f_idx in range(k_fields):
        ft = s.fields[f_idx]
        if ft.kind != "f" or f_idx not in live_fields:
          continue
        msg_t = rev_results[k_fields + p * k_fields + f_idx]
        d_bnd = ops.select(not_inb, TensorGet(msg_t, p_idx), _zero_const(ft))
        bv = _bnd_val_expr(p_idx, p, f_idx, reg_sm)
        backprop_ssa(bv, d_bnd, p_local, _on_p_ssa, lambda v, a: None, _on_p_get)
      if reg_cloned:
        self._backprop_local_stmts(reg_cloned, p_local_adj, p_local, p_pb, p_internal)

    self._emit_domain_pullback(s.shape, p_idx, p_local, p_pb)

  def _vjp_recur_checkpointed(
    self,
    s: ssa.Recur,
    normal: tuple[int, ...],
    lags: tuple[int, ...],
    max_lag: int,
    live_fields: set[int],
    remat_sm: dict[int, ir.Expr],
    span_c: int | None,
  ) -> None:
    """2-level ``O(sqrt(span) * max_lag * plane_width)`` hyperplane-band checkpointed VJP
    for scalar-returning N-D ``ssa.Recur`` (rank >= 2).

    Emits pure 5-op SSA IR without materializing full N-D primal or reverse state grids:
      - Pass 1: Forward hyperplane sweep over ``p in 0..span`` updating rolling ``fwd_ring``
        of shape ``(L + 1, *tail_shape)`` and saving the ``L`` boundary hyperplanes preceding
        each segment into ``ckpt`` of shape ``(n_segs, L, *tail_shape)``.
      - Pass 2: Reverse segment sweep over ``seg = n_segs - 1 .. 0``:
        * Sub-pass 2a: Seed ``band[0..L-1]`` from ``ckpt[seg]`` and replay ``p in [p_start, p_end)``
          into ``band[L + dp]`` of shape ``(seg_len + L, *tail_shape)``.
        * Sub-pass 2b: Sweep ``p`` backwards from ``p_end - 1`` down to ``p_start``, computing
          incoming cotangents from ``rev_ring`` of shape ``(L + 1, *tail_shape)``, updating
          ``rev_ring[p % (L + 1)]``, and immediately accumulating outer tensor, scalar, and
          boundary cotangents.
    """
    rank = len(s.shape)
    k_fields = len(s.fields)
    n_offs = len(s.offsets)
    sorted_live = sorted(live_fields)
    if not sorted_live:
      return

    lag_cap = max_lag
    ring_slots = lag_cap + 1
    shape_e = tuple(subst_ssa_expr(d, {}, remat_sm) for d in s.shape)
    band_e = None if s.band is None else subst_ssa_expr(s.band, {}, remat_sm)

    # Hyperplane geometry matching bufferize._lower_recur_hyperplane
    pivot = min((i for i, h in enumerate(normal) if h), key=lambda i: abs(normal[i]))
    others = tuple(i for i in range(rank) if i != pivot)
    tail_shape = tuple(shape_e[i] for i in others)
    tail_rank = len(others)
    zeros_tail = (ops.ZERO,) * tail_rank
    ones_1tail = (ops.ONE,) * (1 + tail_rank)
    ones_2tail = (ops.ONE,) * (2 + tail_rank)

    def _field_zero(ft: ScalarType) -> ir.Const:
      return ir.Const(False, Bool) if ft.kind == "b" else _zero_const(ft)

    def _bnd_val_expr(coords_v: tuple[ir.Expr, ...], p_idx_off: int, f_i: int, sm_map: dict[int, ir.Expr]) -> ir.Expr:
      if s.legacy_edges and p_idx_off == 2 and len(s.init_regions) >= 3:
        top_e = subst_ssa_expr(s.init_regions[0].values[f_i], {}, sm_map)
        left_e = subst_ssa_expr(s.init_regions[1].values[f_i], {}, sm_map)
        cor_e = subst_ssa_expr(s.initial[f_i] if f_i < len(s.initial) else s.init_regions[2].values[f_i], {}, sm_map)
        ft_i = s.fields[f_i]
        return ops.select(
          ops.cmp("gt", coords_v[1], ops.ZERO),
          _cast_scalar(top_e, ft_i),
          ops.select(ops.cmp("gt", coords_v[0], ops.ZERO), _cast_scalar(left_e, ft_i), _cast_scalar(cor_e, ft_i)),
        )
      return subst_ssa_expr(s.init_regions[p_idx_off].values[f_i], {}, sm_map)

    # Guard entire checkpointed sweep by domain non-emptiness (empty domain already backpropped s.initial)
    nonempty_e: ir.Expr = ops.cmp("gt", shape_e[0], ops.ZERO)
    for d in shape_e[1:]:
      nonempty_e = ops.land(nonempty_e, ops.cmp("gt", d, ops.ZERO))

    # Materialize incoming scalar output cotangents before entering the guarded sweep
    dout_vals: dict[int, ssa.Val] = {}
    for f_idx in sorted_live:
      ft = s.fields[f_idx]
      dr = self.adj.get(s.results[f_idx].uid)
      if dr is None:
        dout_vals[f_idx] = _emit_const(self.bwd_body, _zero_const(ft), f"rc_dout_{f_idx}")
      elif isinstance(dr, ssa.Val):
        dout_vals[f_idx] = dr
      else:
        dout_vals[f_idx] = _emit_const(self.bwd_body, _cast_scalar(dr, ft), f"rc_dout_{f_idx}")

    live_body: list[ssa.Stmt] = []

    # Compute first_plane, span, seg_len, n_segs inside live_body (all dims >= 1 here)
    lo_e: ir.Expr = ops.ZERO
    hi_e: ir.Expr = ops.ZERO
    for weight, extent in zip(normal, shape_e):
      contrib = ops.imul(ir.Const(weight, Int64), ops.isub(extent, ops.ONE))
      if weight < 0:
        lo_e = ops.iadd(lo_e, contrib)
      else:
        hi_e = ops.iadd(hi_e, contrib)
    first_plane = _emit_const(live_body, lo_e, "rc_p0")
    span_v = _emit_const(live_body, ops.iadd(ops.isub(hi_e, first_plane), ops.ONE), "rc_span")

    if span_c is not None:
      seg_len_v = _emit_const(live_body, ir.Const(max(lag_cap, max(1, math.isqrt(span_c))), Int64), "rc_seglen")
    else:
      sqrt_sp = ir.Cast(ir.Prim("sqrt", (ir.Cast(span_v, Float64),), Float64), Int64)
      seg_len_v = _emit_const(live_body, ops.imax(ir.Const(lag_cap, Int64), sqrt_sp), "rc_seglen")
    n_segs_v = _emit_const(
      live_body,
      ops.idiv(ops.iadd(span_v, ops.isub(seg_len_v, ops.ONE)), seg_len_v),
      "rc_nsegs",
    )

    def _emit_cell_coords(
      blk: list[ssa.Stmt],
      p_expr: ir.Expr,
      tail_vars: tuple[ir.Var, ...],
      prefix: str,
    ) -> tuple[tuple[ir.Expr, ...], ssa.Val, ssa.Val]:
      num: ir.Expr = ops.iadd(p_expr, first_plane)
      for k_t, i_ax in enumerate(others):
        w = normal[i_ax]
        if w != 0:
          term = tail_vars[k_t] if w == 1 else ops.imul(ir.Const(w, Int64), tail_vars[k_t])
          num = ops.isub(num, term)
      coeff = normal[pivot]
      if coeff == 1:
        piv_e = num
      elif coeff == -1:
        piv_e = ops.isub(ops.ZERO, num)
      else:
        piv_e = ops.idiv(num, ir.Const(coeff, Int64))
      piv_v = _emit_const(blk, piv_e, f"{prefix}_piv")
      coords_list: list[ir.Expr] = [ops.ZERO] * rank
      coords_list[pivot] = piv_v
      for k_t, i_ax in enumerate(others):
        coords_list[i_ax] = tail_vars[k_t]
      coords = tuple(coords_list)

      valid_e: ir.Expr = ops.land(ops.cmp("ge", piv_v, ops.ZERO), ops.cmp("lt", piv_v, shape_e[pivot]))
      if abs(coeff) != 1:
        valid_e = ops.land(valid_e, ops.cmp("eq", ops.imul(piv_v, ir.Const(coeff, Int64)), num))
      if band_e is not None and rank == 2:
        diff_c = ops.isub(coords[0], coords[1])
        abs_c = ops.imax(diff_c, ops.isub(ops.ZERO, diff_c))
        valid_e = ops.land(valid_e, ops.cmp("le", abs_c, band_e))
      valid_v = _emit_const(blk, valid_e, f"{prefix}_val")
      return coords, valid_v, piv_v

    def _fwd_nbr_info(
      coords: tuple[ir.Expr, ...],
      tail_vars: tuple[ir.Var, ...],
      k_off: int,
    ) -> tuple[ir.Expr, tuple[ir.Expr, ...]]:
      delta = s.offsets[k_off]
      nbr_coords: list[ir.Expr] = []
      in_b: ir.Expr = ir.Const(True, Bool)
      for coord, dim, d_off in zip(coords, shape_e, delta):
        nc = coord if d_off == 0 else ops.iadd(coord, ir.Const(d_off, Int64))
        nbr_coords.append(nc)
        if d_off < 0:
          in_b = ops.land(in_b, ops.cmp("ge", nc, ops.ZERO))
        elif d_off > 0:
          in_b = ops.land(in_b, ops.cmp("lt", nc, dim))
      if band_e is not None and rank == 2:
        if s.legacy_edges:
          if k_off == 0:
            in_b = ops.land(in_b, ops.cmp("le", ops.isub(coords[1], ops.isub(coords[0], ops.ONE)), band_e))
          elif k_off == 1:
            in_b = ops.land(in_b, ops.cmp("le", ops.isub(coords[0], ops.isub(coords[1], ops.ONE)), band_e))
        else:
          diff_n = ops.isub(nbr_coords[0], nbr_coords[1])
          abs_n = ops.imax(diff_n, ops.isub(ops.ZERO, diff_n))
          in_b = ops.land(in_b, ops.cmp("le", abs_n, band_e))
      nbr_tail = tuple(
        tail_vars[t_i] if delta[i_ax] == 0 else ops.iadd(tail_vars[t_i], ir.Const(delta[i_ax], Int64))
        for t_i, i_ax in enumerate(others)
      )
      return in_b, nbr_tail

    def _rev_nbr_info(
      coords: tuple[ir.Expr, ...],
      tail_vars: tuple[ir.Var, ...],
      k_off: int,
    ) -> tuple[ir.Expr, tuple[ir.Expr, ...]]:
      delta = s.offsets[k_off]
      nbr_coords: list[ir.Expr] = []
      in_b: ir.Expr = ir.Const(True, Bool)
      for coord, dim, d_off in zip(coords, shape_e, delta):
        nc = coord if d_off == 0 else ops.isub(coord, ir.Const(d_off, Int64))
        nbr_coords.append(nc)
        if d_off > 0:
          in_b = ops.land(in_b, ops.cmp("ge", nc, ops.ZERO))
        elif d_off < 0:
          in_b = ops.land(in_b, ops.cmp("lt", nc, dim))
      if band_e is not None and rank == 2:
        diff_n = ops.isub(nbr_coords[0], nbr_coords[1])
        abs_n = ops.imax(diff_n, ops.isub(ops.ZERO, diff_n))
        in_b = ops.land(in_b, ops.cmp("le", abs_n, band_e))
      nbr_tail = tuple(
        tail_vars[t_i] if delta[i_ax] == 0 else ops.isub(tail_vars[t_i], ir.Const(delta[i_ax], Int64))
        for t_i, i_ax in enumerate(others)
      )
      return in_b, nbr_tail

    def _emit_fwd_hyperplane_map(
      out_blk: list[ssa.Stmt],
      p_expr: ir.Expr,
      src_tensors: list[ssa.Val],
      slot_fn,
      prefix: str,
    ) -> list[ssa.Val]:
      """Compute one forward hyperplane ``(1, *tail_shape)`` for all ``K`` fields."""
      m_idx = (ir.Var(f"{prefix}_z", Int64), *(ir.Var(f"{prefix}_t{k}", Int64) for k in range(tail_rank)))
      m_tail = m_idx[1:]
      m_body: list[ssa.Stmt] = []
      coords, valid_v, _ = _emit_cell_coords(m_body, p_expr, m_tail, prefix)

      then_b: list[ssa.Stmt] = []
      fwd_preds: list[list[ssa.Val]] = []
      for k_off, reg in enumerate(s.init_regions):
        in_b_e, nbr_tail = _fwd_nbr_info(coords, m_tail, k_off)
        in_b_v = _emit_const(then_b, in_b_e, f"{prefix}_inb{k_off}")
        src_slot = slot_fn(k_off)
        load_b: list[ssa.Stmt] = []
        bnd_sm: dict[int, ir.Expr] = dict(remat_sm)
        bnd_b = _clone_ssa_block(reg.body, {}, bnd_sm, suffix=f"_{prefix}b{k_off}") if reg.body else []
        p_phis: list[ssa.Phi] = []
        p_vals: list[ssa.Val] = []
        for f_idx in range(k_fields):
          ft = s.fields[f_idx]
          pv = ssa.Val(f"{prefix}_fp{k_off}_{f_idx}", ft)
          tv = _emit_const(load_b, TensorGet(src_tensors[f_idx], (src_slot, *nbr_tail)), f"{prefix}_l{k_off}_{f_idx}")
          bv = _bnd_val_expr(coords, k_off, f_idx, bnd_sm)
          ev = _emit_const(bnd_b, _cast_scalar(bv, ft), f"{prefix}_e{k_off}_{f_idx}")
          p_phis.append(ssa.Phi(pv, tv, ev))
          p_vals.append(pv)
        then_b.append(ssa.If(in_b_v, load_b, bnd_b, tuple(p_phis)))
        fwd_preds.append(p_vals)

      step_vm: dict[int, ir.Expr] = {ov.uid: cv for ov, cv in zip(s.indices, coords)}
      for k_off in range(n_offs):
        for f_idx in range(k_fields):
          step_vm[s.predecessors[k_off][f_idx].uid] = fwd_preds[k_off][f_idx]
      step_sm: dict[int, ir.Expr] = dict(remat_sm)
      then_b.extend(_clone_ssa_block(s.step_body, step_vm, step_sm, suffix=f"_{prefix}s"))

      val_phis: list[ssa.Phi] = []
      yield_vals: list[ssa.Val] = []
      for f_idx in range(k_fields):
        ft = s.fields[f_idx]
        nv_e = _cast_scalar(subst_ssa_expr(s.next_vals[f_idx], step_vm, step_sm), ft)
        nv_v = _emit_const(then_b, nv_e, f"{prefix}_nv{f_idx}")
        out_v = ssa.Val(f"{prefix}_out{f_idx}", ft)
        val_phis.append(ssa.Phi(out_v, nv_v, _field_zero(ft)))
        yield_vals.append(out_v)
      m_body.append(ssa.If(valid_v, then_b, [], tuple(val_phis)))

      m_shp = (ops.ONE, *tail_shape)
      m_res = [ssa.Val(f"{prefix}_pl{f_idx}", TensorType(s.fields[f_idx], m_shp)) for f_idx in range(k_fields)]
      out_blk.append(ssa.Map(m_shp, m_idx, m_body, tuple(m_res), tuple(yield_vals)))
      return m_res

    # ------------------------------------------------------------------
    # Pass 1: Forward Checkpointing Sweep over p in 0..span
    # ------------------------------------------------------------------
    ckpt_shape = (n_segs_v, ir.Const(lag_cap, Int64), *tail_shape)
    ring_shape = (ir.Const(ring_slots, Int64), *tail_shape)

    ckpt_0: list[ssa.Val] = []
    fwd_ring_0: list[ssa.Val] = []
    for f_idx in range(k_fields):
      ft = s.fields[f_idx]
      ck = ssa.Val(f"ckpt_f{f_idx}", TensorType(ft, ckpt_shape))
      live_body.append(ssa.LiteralTensor(ck, zero=False))
      ckpt_0.append(ck)
      fr = ssa.Val(f"fwd_ring_f{f_idx}", TensorType(ft, ring_shape))
      live_body.append(ssa.LiteralTensor(fr, zero=False))
      fwd_ring_0.append(fr)

    p1_var = ir.Var("rc_p1", Int64)
    p1_body: list[ssa.Stmt] = []
    fwd_ring_it = [ssa.Val(f"p1_fri{f}", fwd_ring_0[f].ty) for f in range(k_fields)]
    ckpt_it = [ssa.Val(f"p1_cki{f}", ckpt_0[f].ty) for f in range(k_fields)]

    p1_cur_slot = _emit_const(p1_body, ops.imod(p1_var, ir.Const(ring_slots, Int64)), "p1_slot")
    p1_planes = _emit_fwd_hyperplane_map(
      p1_body,
      p1_var,
      fwd_ring_it,
      lambda k_off: ops.imod(ops.iadd(p1_var, ir.Const(ring_slots - lags[k_off], Int64)), ir.Const(ring_slots, Int64)),
      "p1",
    )

    fwd_ring_nxt: list[ssa.Val] = []
    ring_starts = (p1_cur_slot, *zeros_tail)
    ring_stops = (ops.iadd(p1_cur_slot, ops.ONE), *tail_shape)
    for f_idx in range(k_fields):
      nxt = ssa.Val(f"p1_frn{f_idx}", fwd_ring_it[f_idx].ty)
      p1_body.append(SetSlice(nxt, fwd_ring_it[f_idx], ring_starts, ring_stops, ones_1tail, p1_planes[f_idx]))
      fwd_ring_nxt.append(nxt)

    # Save boundary hyperplanes p in [seg_len - L, seg_len - 1] (mod seg_len) for next_seg < n_segs
    next_seg_v = _emit_const(p1_body, ops.iadd(ops.idiv(p1_var, seg_len_v), ops.ONE), "p1_nseg")
    rem_v = _emit_const(p1_body, ops.imod(p1_var, seg_len_v), "p1_rem")
    thresh_v = _emit_const(p1_body, ops.isub(seg_len_v, ir.Const(lag_cap, Int64)), "p1_thr")
    do_ckpt_v = _emit_const(
      p1_body,
      ops.land(ops.cmp("ge", rem_v, thresh_v), ops.cmp("lt", next_seg_v, n_segs_v)),
      "p1_dock",
    )
    ck_then: list[ssa.Stmt] = []
    l_slot_v = _emit_const(ck_then, ops.isub(rem_v, thresh_v), "p1_lslot")
    ck_starts = (next_seg_v, l_slot_v, *zeros_tail)
    ck_stops = (ops.iadd(next_seg_v, ops.ONE), ops.iadd(l_slot_v, ops.ONE), *tail_shape)
    ck_phis: list[ssa.Phi] = []
    ckpt_nxt: list[ssa.Val] = []
    ck_src_shp = (ops.ONE, ops.ONE, *tail_shape)
    for f_idx in range(k_fields):
      ft = s.fields[f_idx]
      ck_idx = (
        ir.Var(f"ckz0_{f_idx}", Int64),
        ir.Var(f"ckz1_{f_idx}", Int64),
        *(ir.Var(f"ckt{k}_{f_idx}", Int64) for k in range(tail_rank)),
      )
      ck_src = ssa.Val(f"p1_cks{f_idx}", TensorType(ft, ck_src_shp))
      ck_then.append(
        ssa.Map(ck_src_shp, ck_idx, [], (ck_src,), (TensorGet(p1_planes[f_idx], (ops.ZERO, *ck_idx[2:])),))
      )
      ck_upd = ssa.Val(f"p1_cku{f_idx}", ckpt_it[f_idx].ty)
      ck_then.append(SetSlice(ck_upd, ckpt_it[f_idx], ck_starts, ck_stops, ones_2tail, ck_src))
      ck_m = ssa.Val(f"p1_ckm{f_idx}", ckpt_it[f_idx].ty)
      ck_phis.append(ssa.Phi(ck_m, ck_upd, ckpt_it[f_idx]))
      ckpt_nxt.append(ck_m)
    p1_body.append(ssa.If(do_ckpt_v, ck_then, [], tuple(ck_phis)))

    p1_carries: list[ssa.LoopCarry] = []
    for f_idx in range(k_fields):
      p1_carries.append(
        ssa.LoopCarry(
          fwd_ring_0[f_idx], fwd_ring_it[f_idx], fwd_ring_nxt[f_idx], ssa.Val(f"p1_frr{f_idx}", fwd_ring_0[f_idx].ty)
        )
      )
    ckpt_filled: list[ssa.Val] = []
    for f_idx in range(k_fields):
      ck_r = ssa.Val(f"ckpt_filled_f{f_idx}", ckpt_0[f_idx].ty)
      p1_carries.append(ssa.LoopCarry(ckpt_0[f_idx], ckpt_it[f_idx], ckpt_nxt[f_idx], ck_r))
      ckpt_filled.append(ck_r)
    live_body.append(ssa.ForRange(p1_var, ops.ZERO, span_v, ops.ONE, p1_body, carries=tuple(p1_carries)))

    # ------------------------------------------------------------------
    # Pass 2: Reverse Segment Sweep over seg = n_segs - 1 .. 0
    # ------------------------------------------------------------------
    band_shape = (ops.iadd(seg_len_v, ir.Const(lag_cap, Int64)), *tail_shape)
    band_0: list[ssa.Val] = []
    for f_idx in range(k_fields):
      bf = ssa.Val(f"band_f{f_idx}", TensorType(s.fields[f_idx], band_shape))
      live_body.append(ssa.LiteralTensor(bf, zero=False))
      band_0.append(bf)

    # Reverse message rings: one (L + 1, *tail_shape) ring per (offset, live_field)
    rev_msg_pairs: list[tuple[int, int]] = [(k_off, f_idx) for k_off in range(n_offs) for f_idx in sorted_live]
    rev_msg_index = {pair: m for m, pair in enumerate(rev_msg_pairs)}
    n_rev_msgs = len(rev_msg_pairs)
    rev_ring_0: list[ssa.Val] = []
    for _m, (k_off, f_idx) in enumerate(rev_msg_pairs):
      rr = ssa.Val(f"rev_ring_{k_off}_{f_idx}", TensorType(s.fields[f_idx], ring_shape))
      live_body.append(ssa.LiteralTensor(rr, zero=True))
      rev_ring_0.append(rr)

    rseg_var = ir.Var("rc_rseg", Int64)
    seg_body: list[ssa.Stmt] = []
    band_seg_it = [ssa.Val(f"p2_bsi{f}", band_0[f].ty) for f in range(k_fields)]
    rev_seg_it = [ssa.Val(f"p2_rsi{m}", rev_ring_0[m].ty) for m in range(n_rev_msgs)]

    seg_idx_v = _emit_const(seg_body, ops.isub(ops.isub(n_segs_v, ops.ONE), rseg_var), "p2_seg")
    p_start_v = _emit_const(seg_body, ops.imul(seg_idx_v, seg_len_v), "p2_pstart")
    cur_len_v = _emit_const(seg_body, ops.imin(seg_len_v, ops.isub(span_v, p_start_v)), "p2_clen")

    # Sub-pass 2a: Seed band[0..L-1] from ckpt[seg] and replay p in [p_start, p_end) into band[L + dp]
    seed_shp = (ir.Const(lag_cap, Int64), *tail_shape)
    seed_starts = (ops.ZERO, *zeros_tail)
    seed_stops = (ir.Const(lag_cap, Int64), *tail_shape)
    band_seeded: list[ssa.Val] = []
    for f_idx in range(k_fields):
      ft = s.fields[f_idx]
      sd_idx = (ir.Var(f"sdl_{f_idx}", Int64), *(ir.Var(f"sdt{k}_{f_idx}", Int64) for k in range(tail_rank)))
      sd_val = ssa.Val(f"p2a_sd{f_idx}", TensorType(ft, seed_shp))
      seg_body.append(ssa.Map(seed_shp, sd_idx, [], (sd_val,), (TensorGet(ckpt_filled[f_idx], (seg_idx_v, *sd_idx)),)))
      bs = ssa.Val(f"p2a_bs{f_idx}", band_seg_it[f_idx].ty)
      seg_body.append(SetSlice(bs, band_seg_it[f_idx], seed_starts, seed_stops, ones_1tail, sd_val))
      band_seeded.append(bs)

    dp_var = ir.Var("p2a_dp", Int64)
    rep_body: list[ssa.Stmt] = []
    band_rep_it = [ssa.Val(f"p2a_bri{f}", band_0[f].ty) for f in range(k_fields)]
    p_rep_v = _emit_const(rep_body, ops.iadd(p_start_v, dp_var), "p2a_p")
    rep_planes = _emit_fwd_hyperplane_map(
      rep_body,
      p_rep_v,
      band_rep_it,
      lambda k_off: ops.iadd(dp_var, ir.Const(lag_cap - lags[k_off], Int64)),
      "p2a",
    )
    dst_slot_v = _emit_const(rep_body, ops.iadd(dp_var, ir.Const(lag_cap, Int64)), "p2a_dst")
    dst_starts = (dst_slot_v, *zeros_tail)
    dst_stops = (ops.iadd(dst_slot_v, ops.ONE), *tail_shape)
    band_rep_nxt: list[ssa.Val] = []
    for f_idx in range(k_fields):
      bn = ssa.Val(f"p2a_brn{f_idx}", band_rep_it[f_idx].ty)
      rep_body.append(SetSlice(bn, band_rep_it[f_idx], dst_starts, dst_stops, ones_1tail, rep_planes[f_idx]))
      band_rep_nxt.append(bn)
    band_filled: list[ssa.Val] = []
    rep_carries: list[ssa.LoopCarry] = []
    for f_idx in range(k_fields):
      bf_r = ssa.Val(f"p2a_bf{f_idx}", band_0[f_idx].ty)
      rep_carries.append(ssa.LoopCarry(band_seeded[f_idx], band_rep_it[f_idx], band_rep_nxt[f_idx], bf_r))
      band_filled.append(bf_r)
    seg_body.append(ssa.ForRange(dp_var, ops.ZERO, cur_len_v, ops.ONE, rep_body, carries=tuple(rep_carries)))

    # Sub-pass 2b: Reverse hyperplane sweep over rdp in 0..cur_len (dp = cur_len - 1 - rdp, p = p_start + dp)
    rdp_var = ir.Var("p2b_rdp", Int64)
    rev_body: list[ssa.Stmt] = []
    rev_ring_it = [ssa.Val(f"p2b_rri{m}", rev_ring_0[m].ty) for m in range(n_rev_msgs)]

    dp_r_v = _emit_const(rev_body, ops.isub(ops.isub(cur_len_v, ops.ONE), rdp_var), "p2b_dp")
    p_r_v = _emit_const(rev_body, ops.iadd(p_start_v, dp_r_v), "p2b_p")
    p_r_slot_v = _emit_const(rev_body, ops.imod(p_r_v, ir.Const(ring_slots, Int64)), "p2b_slot")

    # Step 1 of 2b: Build the single fused reverse hyperplane ssa.Map over (1, *tail_shape)
    rm_idx = (ir.Var("p2b_z", Int64), *(ir.Var(f"p2b_t{k}", Int64) for k in range(tail_rank)))
    rm_tail = rm_idx[1:]
    rm_body: list[ssa.Stmt] = []
    r_coords, r_valid_v, r_piv_v = _emit_cell_coords(rm_body, p_r_v, rm_tail, "p2b")

    then_blk: list[ssa.Stmt] = []
    # (a) Reconstruct forward predecessors from band_filled[L + dp - lag] or init_regions
    r_fwd_preds: list[list[ssa.Val]] = []
    r_fwd_inb: list[ssa.Val] = []
    for k_off, reg in enumerate(s.init_regions):
      in_b_e, nbr_tail = _fwd_nbr_info(r_coords, rm_tail, k_off)
      in_b_v = _emit_const(then_blk, in_b_e, f"p2b_inb{k_off}")
      r_fwd_inb.append(in_b_v)
      band_slot = ops.iadd(dp_r_v, ir.Const(lag_cap - lags[k_off], Int64))
      load_b = []
      bnd_sm = dict(remat_sm)
      bnd_b = _clone_ssa_block(reg.body, {}, bnd_sm, suffix=f"_p2bb{k_off}") if reg.body else []
      p_phis = []
      p_vals = []
      for f_idx in range(k_fields):
        ft = s.fields[f_idx]
        pv = ssa.Val(f"p2b_fp{k_off}_{f_idx}", ft)
        tv = _emit_const(load_b, TensorGet(band_filled[f_idx], (band_slot, *nbr_tail)), f"p2b_fl{k_off}_{f_idx}")
        bv = _bnd_val_expr(r_coords, k_off, f_idx, bnd_sm)
        ev = _emit_const(bnd_b, _cast_scalar(bv, ft), f"p2b_fe{k_off}_{f_idx}")
        p_phis.append(ssa.Phi(pv, tv, ev))
        p_vals.append(pv)
      then_blk.append(ssa.If(in_b_v, load_b, bnd_b, tuple(p_phis)))
      r_fwd_preds.append(p_vals)

    # (b) Compute incoming reverse messages from rev_ring_it[(p + lag_k) % (L + 1), rev_nbr_tail]
    in_msgs: dict[tuple[int, int], ssa.Val] = {}
    for k_off in range(n_offs):
      rinb_e, rnbr_tail = _rev_nbr_info(r_coords, rm_tail, k_off)
      rinb_v = _emit_const(then_blk, rinb_e, f"p2b_rinb{k_off}")
      rslot_e = ops.imod(ops.iadd(p_r_v, ir.Const(lags[k_off], Int64)), ir.Const(ring_slots, Int64))
      rload_b: list[ssa.Stmt] = []
      r_phis: list[ssa.Phi] = []
      for f_idx in sorted_live:
        ft = s.fields[f_idx]
        m_idx_rev = rev_msg_index[(k_off, f_idx)]
        mv = ssa.Val(f"p2b_im{k_off}_{f_idx}", ft)
        tv = _emit_const(rload_b, TensorGet(rev_ring_it[m_idx_rev], (rslot_e, *rnbr_tail)), f"p2b_rl{k_off}_{f_idx}")
        r_phis.append(ssa.Phi(mv, tv, _zero_const(ft)))
        in_msgs[(k_off, f_idx)] = mv
      then_blk.append(ssa.If(rinb_v, rload_b, [], tuple(r_phis)))

    # (c) Compute total cell cotangent lam_f = select(corner, dOut_f, 0) + sum_k in_msgs[k, f]
    corner_cond: ir.Expr = ir.Const(True, Bool)
    for coord, dim in zip(r_coords, shape_e):
      corner_cond = ops.land(corner_cond, ops.cmp("eq", coord, ops.isub(dim, ops.ONE)))
    lam_vals: dict[int, ssa.Val] = {}
    for f_idx in sorted_live:
      ft = s.fields[f_idx]
      acc_e: ir.Expr = ops.select(corner_cond, _cast_scalar(dout_vals[f_idx], ft), _zero_const(ft))
      for k_off in range(n_offs):
        acc_e = _fop("add", ft, acc_e, in_msgs[(k_off, f_idx)])
      lam_vals[f_idx] = _emit_const(then_blk, acc_e, f"p2b_lam{f_idx}")

    # (d) Clone forward step_body at r_coords with r_fwd_preds and backprop next_vals -> msg + outer pullback
    step_vm_r: dict[int, ir.Expr] = {ov.uid: cv for ov, cv in zip(s.indices, r_coords)}
    for k_off in range(n_offs):
      for f_idx in range(k_fields):
        step_vm_r[s.predecessors[k_off][f_idx].uid] = r_fwd_preds[k_off][f_idx]
    step_sm_r: dict[int, ir.Expr] = dict(remat_sm)
    cloned_step_r = _clone_ssa_block(s.step_body, step_vm_r, step_sm_r, suffix="_p2bs")
    then_blk.extend(cloned_step_r)

    step_def_uids = {v.uid for sub in walk_ssa_stmts(cloned_step_r) for v in ssa_stmt_defs(sub)}
    pred_ssa_uids = {pv.uid for grp in r_fwd_preds for pv in grp}
    then_track_uids = step_def_uids | pred_ssa_uids
    then_local_adj: dict[int, ir.Expr] = {}
    then_pb = _DomainPullback()

    def _on_then_ssa(v: ssa.Val, a: ir.Expr) -> None:
      if v.uid in then_track_uids:
        prev = then_local_adj.get(v.uid)
        if prev is None:
          then_local_adj[v.uid] = _emit_const(then_blk, a, f"p2b_la_{v.name}")
        else:
          then_local_adj[v.uid] = _emit_const(then_blk, _fop("add", v.dtype, prev, a), f"p2b_la_{v.name}")
      elif _is_float_val(v):
        entry = then_pb.scalar_contribs.get(v.uid)
        if entry is None:
          then_pb.scalar_contribs[v.uid] = (v, [a])
        else:
          entry[1].append(a)

    def _on_then_get(g: TensorGet, a: ir.Expr) -> None:
      if _is_float_val(g.tensor):
        then_pb.tensor_contribs.append((g.tensor, g.coords, a))

    for f_idx in sorted_live:
      nv_c = subst_ssa_expr(s.next_vals[f_idx], step_vm_r, step_sm_r)
      backprop_ssa(nv_c, lam_vals[f_idx], then_blk, _on_then_ssa, lambda v, a: None, _on_then_get)

    self._backprop_local_stmts(cloned_step_r, then_local_adj, then_blk, then_pb, then_track_uids)

    # Extract outgoing reverse messages msg_{k, f}
    out_msg_vals: list[ssa.Val] = []
    for k_off, f_idx in rev_msg_pairs:
      ft = s.fields[f_idx]
      pv = r_fwd_preds[k_off][f_idx]
      msg_e = _cast_scalar(then_local_adj.get(pv.uid, _zero_const(ft)), ft)
      out_msg_vals.append(_emit_const(then_blk, msg_e, f"p2b_om{k_off}_{f_idx}"))

    # (e) Propagate boundary cotangents from out_msg_vals where not r_fwd_inb[k_off]
    for k_off, reg in enumerate(s.init_regions):
      not_inb = ops.prim("not", (r_fwd_inb[k_off],), Bool)
      reg_sm_r: dict[int, ir.Expr] = dict(remat_sm)
      reg_cloned = _clone_ssa_block(reg.body, {}, reg_sm_r, suffix=f"_p2br{k_off}") if reg.body else []
      if reg_cloned:
        then_blk.extend(reg_cloned)
        then_track_uids.update(v.uid for sub in walk_ssa_stmts(reg_cloned) for v in ssa_stmt_defs(sub))
      for f_idx in sorted_live:
        ft = s.fields[f_idx]
        m_idx_rev = rev_msg_index[(k_off, f_idx)]
        d_bnd = ops.select(not_inb, out_msg_vals[m_idx_rev], _zero_const(ft))
        bv = _bnd_val_expr(r_coords, k_off, f_idx, reg_sm_r)
        backprop_ssa(bv, d_bnd, then_blk, _on_then_ssa, lambda v, a: None, _on_then_get)
      if reg_cloned:
        self._backprop_local_stmts(reg_cloned, then_local_adj, then_blk, then_pb, then_track_uids)

    # Group outer tensor and scalar contributions discovered in then_pb
    grouped_tensors: list[tuple[ssa.Val, tuple[ir.Expr, ...], list[ir.Expr]]] = []
    t_group_map: dict[tuple, int] = {}
    for raw_tgt, g_coords, dval in then_pb.tensor_contribs:
      tgt = self.remat_to_orig.get(raw_tgt.uid, raw_tgt)
      if tgt.uid in self.non_wrt_param_uids or not _is_float_val(tgt):
        continue
      key = (tgt.uid, tuple(_dim_key(c) for c in g_coords))
      pos = t_group_map.get(key)
      if pos is None:
        t_group_map[key] = len(grouped_tensors)
        grouped_tensors.append((tgt, g_coords, [dval]))
      else:
        grouped_tensors[pos][2].append(dval)

    outer_tensors: list[ssa.Val] = []
    seen_ot: set[int] = set()
    for tgt, _, _ in grouped_tensors:
      if tgt.uid not in seen_ot:
        seen_ot.add(tgt.uid)
        outer_tensors.append(tgt)
    ot_index = {tgt.uid: idx for idx, tgt in enumerate(outer_tensors)}

    outer_scalars: list[tuple[ssa.Val, list[ir.Expr]]] = []
    seen_os: dict[int, int] = {}
    for _, (raw_sv, dvals) in then_pb.scalar_contribs.items():
      sv = self.remat_to_orig.get(raw_sv.uid, raw_sv)
      if sv.uid in self.non_wrt_param_uids or not _is_float_val(sv):
        continue
      pos_s = seen_os.get(sv.uid)
      if pos_s is None:
        seen_os[sv.uid] = len(outer_scalars)
        outer_scalars.append((sv, list(dvals)))
      else:
        outer_scalars[pos_s][1].extend(dvals)

    if not outer_tensors and not outer_scalars:
      return

    # Finalize valid_phis for Step 1's reverse hyperplane ssa.Map:
    #   [0 .. n_rev_msgs-1]         : outgoing reverse messages
    #   [tensor dvals]              : summed dval per grouped tensor contrib
    #   [optional indirect coords]  : Int64 coords depending on then_blk locals
    #   [scalar dvals]              : summed dval per outer scalar contrib
    then_all_defs = {v.uid for sub in walk_ssa_stmts(then_blk) for v in ssa_stmt_defs(sub)}
    r_valid_phis: list[ssa.Phi] = []
    rm_yields: list[ssa.Val] = []
    rm_res: list[ssa.Val] = []
    rm_shp = (ops.ONE, *tail_shape)

    msg_plane_idx: list[int] = []
    for m, (_k_off, f_idx) in enumerate(rev_msg_pairs):
      ft = s.fields[f_idx]
      phi_v = ssa.Val(f"p2b_pm{m}", ft)
      r_valid_phis.append(ssa.Phi(phi_v, out_msg_vals[m], _zero_const(ft)))
      msg_plane_idx.append(len(rm_yields))
      rm_yields.append(phi_v)
      rm_res.append(ssa.Val(f"p2b_mpl{m}", TensorType(ft, rm_shp)))

    tdval_plane_idx: list[int] = []
    tcoord_plane_map: dict[tuple[int, int], int] = {}
    for g_i, (tgt, g_coords, dvals) in enumerate(grouped_tensors):
      ft = tgt.dtype
      sum_e = _cast_scalar(dvals[0], ft)
      for dv in dvals[1:]:
        sum_e = _fop("add", ft, sum_e, _cast_scalar(dv, ft))
      sum_v = _emit_const(then_blk, sum_e, f"p2b_tdv{g_i}")
      phi_v = ssa.Val(f"p2b_ptd{g_i}", ft)
      r_valid_phis.append(ssa.Phi(phi_v, sum_v, _zero_const(ft)))
      tdval_plane_idx.append(len(rm_yields))
      rm_yields.append(phi_v)
      rm_res.append(ssa.Val(f"p2b_tdpl{g_i}", TensorType(ft, rm_shp)))

      for ax_i, c_e in enumerate(g_coords):
        if any(isinstance(n, ssa.Val) and n.uid in then_all_defs for n in walk_ssa_expr(c_e)):
          cv = _emit_const(then_blk, _cast_scalar(c_e, Int64), f"p2b_tc{g_i}_{ax_i}")
          cphi = ssa.Val(f"p2b_ptc{g_i}_{ax_i}", Int64)
          r_valid_phis.append(ssa.Phi(cphi, cv, ops.ZERO))
          tcoord_plane_map[(g_i, ax_i)] = len(rm_yields)
          rm_yields.append(cphi)
          rm_res.append(ssa.Val(f"p2b_tcpl{g_i}_{ax_i}", TensorType(Int64, rm_shp)))

    sdval_plane_idx: list[int] = []
    for u_i, (sv, dvals) in enumerate(outer_scalars):
      ft = sv.dtype
      sum_e = _cast_scalar(dvals[0], ft)
      for dv in dvals[1:]:
        sum_e = _fop("add", ft, sum_e, _cast_scalar(dv, ft))
      sum_v = _emit_const(then_blk, sum_e, f"p2b_sdv{u_i}")
      phi_v = ssa.Val(f"p2b_psd{u_i}", ft)
      r_valid_phis.append(ssa.Phi(phi_v, sum_v, _zero_const(ft)))
      sdval_plane_idx.append(len(rm_yields))
      rm_yields.append(phi_v)
      rm_res.append(ssa.Val(f"p2b_sdpl{u_i}", TensorType(ft, rm_shp)))

    rm_body.append(ssa.If(r_valid_v, then_blk, [], tuple(r_valid_phis)))
    rev_body.append(ssa.Map(rm_shp, rm_idx, rm_body, tuple(rm_res), tuple(rm_yields)))

    # Step 2 of 2b: In-place SetSlice writing new reverse messages into rev_ring_it[p_r_slot]
    rev_starts = (p_r_slot_v, *zeros_tail)
    rev_stops = (ops.iadd(p_r_slot_v, ops.ONE), *tail_shape)
    rev_ring_nxt: list[ssa.Val] = []
    for m in range(n_rev_msgs):
      rn = ssa.Val(f"p2b_rrn{m}", rev_ring_it[m].ty)
      rev_body.append(SetSlice(rn, rev_ring_it[m], rev_starts, rev_stops, ones_1tail, rm_res[msg_plane_idx[m]]))
      rev_ring_nxt.append(rn)

    # Allocate outer tensor & scalar adjoint initializers before ssa.If(nonempty)
    g_tensor0 = [self._ensure_tensor_adj(tgt) for tgt in outer_tensors]
    g_scalar0 = [
      _emit_const(self.bwd_body, _zero_const(sv.dtype), f"rc_gs0_{u}") for u, (sv, _) in enumerate(outer_scalars)
    ]

    g_tensor_seg_it = [ssa.Val(f"p2_gtsi{t}", g.ty) for t, g in enumerate(g_tensor0)]
    g_scalar_seg_it = [ssa.Val(f"p2_gssi{u}", g.ty) for u, g in enumerate(g_scalar0)]
    g_tensor_2b_it = [ssa.Val(f"p2b_gti{t}", g.ty) for t, g in enumerate(g_tensor0)]
    g_scalar_2b_it = [ssa.Val(f"p2b_gsi{u}", g.ty) for u, g in enumerate(g_scalar0)]

    # Step 3 of 2b: Accumulate outer tensor cotangents in-place via ssa.Scatter(add) over tail_shape
    g_tensor_cur = list(g_tensor_2b_it)
    for g_i, (tgt, g_coords, _) in enumerate(grouped_tensors):
      t_pos = ot_index[tgt.uid]
      sc_idx = tuple(ir.Var(f"p2b_sc{g_i}_{k}", Int64) for k in range(tail_rank))
      sc_body: list[ssa.Stmt] = []
      sc_coords, sc_valid, _ = _emit_cell_coords(sc_body, p_r_v, sc_idx, f"sc{g_i}")
      sc_vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(rm_tail, sc_idx)}
      sc_sm: dict[int, ir.Expr] = {r_piv_v.uid: sc_coords[pivot]}
      dests_e: list[ir.Expr] = []
      for ax_i, c_e in enumerate(g_coords):
        if (g_i, ax_i) in tcoord_plane_map:
          dests_e.append(TensorGet(rm_res[tcoord_plane_map[(g_i, ax_i)]], (ops.ZERO, *sc_idx)))
        else:
          dests_e.append(subst_ssa_expr(c_e, sc_vm, sc_sm))
      val_e = TensorGet(rm_res[tdval_plane_idx[g_i]], (ops.ZERO, *sc_idx))
      g_nxt = ssa.Val(f"p2b_gtn{t_pos}_{g_i}", g_tensor_cur[t_pos].ty)
      rev_body.append(
        ssa.Scatter(
          shape=tail_shape,
          indices=sc_idx,
          updates=(ssa.ScatterUpdate(val_e, "add"),),
          dests=tuple(dests_e),
          init_tensor=g_tensor_cur[t_pos],
          result=g_nxt,
          where=sc_valid,
          ordered=False,
          body=sc_body,
        )
      )
      g_tensor_cur[t_pos] = g_nxt

    # Step 4 of 2b: Accumulate outer scalar cotangents via ssa.Reduce(add) over tail_shape
    g_scalar_nxt: list[ssa.Val] = []
    for u_i, (sv, _) in enumerate(outer_scalars):
      ft = sv.dtype
      red_idx = tuple(ir.Var(f"p2b_sr{u_i}_{k}", Int64) for k in range(tail_rank))
      fold = _make_simple_fold(
        "add",
        TensorGet(rm_res[sdval_plane_idx[u_i]], (ops.ZERO, *red_idx)),
        ft,
        _zero_const(ft),
        f"p2b_sa{u_i}",
      )
      red_v = ssa.Val(f"p2b_sred{u_i}", ft)
      rev_body.append(ssa.Reduce(tail_shape, red_idx, (fold,), [], (red_v,), parallel=True))
      g_scalar_nxt.append(_emit_const(rev_body, _fop("add", ft, g_scalar_2b_it[u_i], red_v), f"p2b_gsn{u_i}"))

    # Wire inner Sub-pass 2b ForRange carries
    rev_carries: list[ssa.LoopCarry] = []
    rev_ring_2b_res: list[ssa.Val] = []
    for m in range(n_rev_msgs):
      rr_r = ssa.Val(f"p2b_rrr{m}", rev_ring_0[m].ty)
      rev_carries.append(ssa.LoopCarry(rev_seg_it[m], rev_ring_it[m], rev_ring_nxt[m], rr_r))
      rev_ring_2b_res.append(rr_r)
    g_tensor_2b_res: list[ssa.Val] = []
    for t_pos in range(len(outer_tensors)):
      gt_r = ssa.Val(f"p2b_gtr{t_pos}", g_tensor0[t_pos].ty)
      rev_carries.append(ssa.LoopCarry(g_tensor_seg_it[t_pos], g_tensor_2b_it[t_pos], g_tensor_cur[t_pos], gt_r))
      g_tensor_2b_res.append(gt_r)
    g_scalar_2b_res: list[ssa.Val] = []
    for u_i in range(len(outer_scalars)):
      gs_r = ssa.Val(f"p2b_gsr{u_i}", g_scalar0[u_i].ty)
      rev_carries.append(ssa.LoopCarry(g_scalar_seg_it[u_i], g_scalar_2b_it[u_i], g_scalar_nxt[u_i], gs_r))
      g_scalar_2b_res.append(gs_r)
    seg_body.append(ssa.ForRange(rdp_var, ops.ZERO, cur_len_v, ops.ONE, rev_body, carries=tuple(rev_carries)))

    # Wire outer Pass 2 ForRange carries
    seg_carries: list[ssa.LoopCarry] = []
    for f_idx in range(k_fields):
      seg_carries.append(
        ssa.LoopCarry(
          band_0[f_idx], band_seg_it[f_idx], band_filled[f_idx], ssa.Val(f"p2_bsr{f_idx}", band_0[f_idx].ty)
        )
      )
    for m in range(n_rev_msgs):
      seg_carries.append(
        ssa.LoopCarry(rev_ring_0[m], rev_seg_it[m], rev_ring_2b_res[m], ssa.Val(f"p2_rsr{m}", rev_ring_0[m].ty))
      )
    g_tensor_live: list[ssa.Val] = []
    for t_pos in range(len(outer_tensors)):
      gt_f = ssa.Val(f"p2_gtsr{t_pos}", g_tensor0[t_pos].ty)
      seg_carries.append(ssa.LoopCarry(g_tensor0[t_pos], g_tensor_seg_it[t_pos], g_tensor_2b_res[t_pos], gt_f))
      g_tensor_live.append(gt_f)
    g_scalar_live: list[ssa.Val] = []
    for u_i in range(len(outer_scalars)):
      gs_f = ssa.Val(f"p2_gssr{u_i}", g_scalar0[u_i].ty)
      seg_carries.append(ssa.LoopCarry(g_scalar0[u_i], g_scalar_seg_it[u_i], g_scalar_2b_res[u_i], gs_f))
      g_scalar_live.append(gs_f)
    live_body.append(ssa.ForRange(rseg_var, ops.ZERO, n_segs_v, ops.ONE, seg_body, carries=tuple(seg_carries)))

    # Wrap in nonempty guard and write back updated outer adjoints
    nonempty_v = _emit_const(self.bwd_body, nonempty_e, "rc_nonempty")
    outer_phis: list[ssa.Phi] = []
    g_tensor_final: list[ssa.Val] = []
    for t_pos, (g0, gl) in enumerate(zip(g_tensor0, g_tensor_live)):
      gf = ssa.Val(f"rc_gtf{t_pos}", g0.ty)
      outer_phis.append(ssa.Phi(gf, gl, g0))
      g_tensor_final.append(gf)
    g_scalar_final: list[ssa.Val] = []
    for u_i, (g0, gl) in enumerate(zip(g_scalar0, g_scalar_live)):
      gf = ssa.Val(f"rc_gsf{u_i}", g0.ty)
      outer_phis.append(ssa.Phi(gf, gl, g0))
      g_scalar_final.append(gf)
    self.bwd_body.append(ssa.If(nonempty_v, live_body, [], tuple(outer_phis)))

    for tgt, gf in zip(outer_tensors, g_tensor_final):
      self.adj[tgt.uid] = gf
    for (sv, _), gf in zip(outer_scalars, g_scalar_final):
      self._add_scalar_adj(sv, gf)

  # ---- VJP of ssa.Expand ---------------------------------------------------

  def _vjp_expand(self, s: ssa.Expand) -> None:
    if s.is_filter:
      # 0/1 filter outputs integer indices + total count (no float outputs)
      return

    active_flats = [
      (m, fr, ee)
      for m, (fr, ee) in enumerate(zip(s.flat_results, s.emit_exprs))
      if fr.uid in self.adj and _is_float_val(fr)
    ]
    if not active_flats:
      return

    remat_sm = self._resolve_stmt_remat(s)

    # Materialize parent index src_i[pos] and local emit index src_k[pos] via a
    # lightweight integer ssa.Expand with the exact same count_body / count_expr!
    c_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    cvm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, c_idx)}
    csm: dict[int, ir.Expr] = dict(remat_sm)
    c_body = _clone_ssa_block(s.count_body, cvm, csm, suffix="_ec")
    assert s.count_expr is not None
    c_expr = subst_ssa_expr(s.count_expr, cvm, csm)
    emit_k = ir.Var("ek", Int64)
    tot_v = ssa.Val("exp_btot", Int64)
    src_i = ssa.Val("exp_src_i", TensorType(Int64, (tot_v,)))
    src_k = ssa.Val("exp_src_k", TensorType(Int64, (tot_v,)))
    self.bwd_body.append(
      ssa.Expand(
        shape=s.shape,
        indices=c_idx,
        count_body=c_body,
        emit_body=[],
        flat_result=(src_i, src_k),
        offsets_result=None,
        total_result=tot_v,
        count_expr=c_expr,
        emit_index=emit_k,
        emit_exprs=(c_idx[0], emit_k),
        is_filter=False,
        parallel=s.parallel,
      )
    )

    # Now pull d_flat[m][pos] back over flat rectangular domain (tot_v,)!
    pos_v = ir.Var("epos", Int64)
    local_out: list[ssa.Stmt] = []
    i_ssa = _emit_const(local_out, TensorGet(src_i, (pos_v,)), "ei")
    k_ssa = _emit_const(local_out, TensorGet(src_k, (pos_v,)), "ek_v")
    evm: dict[int, ir.Expr] = {s.indices[0].uid: i_ssa}
    if s.emit_index is not None:
      evm[s.emit_index.uid] = k_ssa
    esm: dict[int, ir.Expr] = dict(remat_sm)
    cloned_emit = _clone_ssa_block(s.emit_body, evm, esm, suffix="_eb")
    local_out.extend(cloned_emit)
    internal_uids = {v.uid for sub in walk_ssa_stmts(local_out) for v in ssa_stmt_defs(sub)}
    local_adj: dict[int, ir.Expr] = {}
    pb = _DomainPullback()

    def _on_ssa(v: ssa.Val, a: ir.Expr) -> None:
      if v.uid in internal_uids:
        prev = local_adj.get(v.uid)
        if prev is None:
          local_adj[v.uid] = _emit_const(local_out, a, f"ela_{v.name}")
        else:
          local_adj[v.uid] = _emit_const(local_out, _fop("add", v.dtype, prev, a), f"ela_{v.name}")
      elif _is_float_val(v):
        entry = pb.scalar_contribs.get(v.uid)
        if entry is None:
          pb.scalar_contribs[v.uid] = (v, [a])
        else:
          entry[1].append(a)

    def _on_get(g: TensorGet, a: ir.Expr) -> None:
      if _is_float_val(g.tensor):
        pb.tensor_contribs.append((g.tensor, g.coords, a))

    for _, fr, ee in active_flats:
      d_fr = self.adj[fr.uid]
      assert isinstance(d_fr, ssa.Val) and d_fr.is_tensor
      ee_c = subst_ssa_expr(ee, evm, esm)
      backprop_ssa(ee_c, TensorGet(d_fr, (pos_v,)), local_out, _on_ssa, lambda v, a: None, _on_get)

    self._backprop_local_stmts(cloned_emit, local_adj, local_out, pb, internal_uids)
    self._emit_domain_pullback((tot_v,), (pos_v,), local_out, pb)

  # ---- VJP of ssa.Scatter (Fold(add) + ordered=True assign!) ---------------

  def _vjp_scatter(self, s: ssa.Scatter) -> None:
    active_any = any(rt.uid in self.adj and _is_float_val(rt) for rt in s.result_tensors)
    if not active_any:
      return

    remat_sm = self._resolve_stmt_remat(s)
    groups = _group_scatter_updates(s)

    # Check if any active update is an ordered assign, min/max/mul, or general Fold
    has_assign = False
    fold_gu_by_idx: dict[int, ssa.Val] = {}
    for op_name, grp in groups:
      if op_name == "fold":
        if any(rt.uid in self.adj and _is_float_val(rt) for _, _, _, rt in grp):
          grp_gu = self._vjp_scatter_fold_group(s, grp, remat_sm)
          fold_gu_by_idx.update(grp_gu)
        continue
      _, _, u, rt = grp[0]
      if rt.uid not in self.adj or not _is_float_val(rt):
        continue
      if op_name == "assign":
        has_assign = True
      elif op_name not in ("add", "min", "max", "mul"):
        raise UnsupportedError(f"ssa_vjp does not support ssa.Scatter op {op_name!r}")

    winner_tensor: ssa.Val | None = None
    if has_assign:
      # Compute exact last-write-wins flat iteration index per destination cell (-1 = untouched)
      res0_ty = s.result_tensors[0].ty
      assert isinstance(res0_ty, TensorType)
      w_ty = TensorType(Int64, res0_ty.shape)
      w_init = ssa.Val("scat_win0", w_ty)
      self.bwd_body.append(ssa.LiteralTensor(w_init, fill_value=ir.Const(-1, Int64)))
      w_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
      wvm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, w_idx)}
      wsm: dict[int, ir.Expr] = dict(remat_sm)
      w_body = _clone_ssa_block(s.body, wvm, wsm, suffix="_sw")
      w_dests = tuple(subst_ssa_expr(d, wvm, wsm) for d in s.dests)
      w_where = None if s.where is None else subst_ssa_expr(s.where, wvm, wsm)
      flat_t = _flat_index_expr(w_idx, s.shape)
      winner_tensor = ssa.Val("scat_win", w_ty)
      self.bwd_body.append(
        ssa.Scatter(
          shape=s.shape,
          indices=w_idx,
          updates=(ssa.ScatterUpdate(flat_t, "assign"),),
          dests=w_dests,
          init_tensor=w_init,
          result=winner_tensor,
          where=w_where,
          ordered=True,
          body=w_body,
          dest_size=s.dest_size,
          parallel=False,
        )
      )

    # Precompute tie-count tensors for min/max and (zero_count, nonzero_prod) for mul scatters
    minmax_counts: dict[int, ssa.Val] = {}
    mul_stats: dict[int, tuple[ssa.Val, ssa.Val]] = {}
    for op_name, grp in groups:
      if op_name not in ("min", "max", "mul"):
        continue
      _, init_t, u, res_t = grp[0]
      if res_t.uid not in self.adj or not _is_float_val(res_t):
        continue
      if op_name in ("min", "max"):
        assert isinstance(res_t.ty, TensorType)
        t = res_t.dtype
        mi = tuple(ir.Var(f"smc_i{k}", Int64) for k in range(res_t.ty.ndim))
        cnt0 = ssa.Val(f"sm_cnt0_{res_t.name}", res_t.ty)
        self.bwd_body.append(
          ssa.Map(
            res_t.ty.shape,
            mi,
            [],
            (cnt0,),
            (ops.select(ops.cmp("eq", TensorGet(init_t, mi), TensorGet(res_t, mi)), _one_const(t), _zero_const(t)),),
          )
        )
        c_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
        cvm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, c_idx)}
        csm: dict[int, ir.Expr] = dict(remat_sm)
        c_body = _clone_ssa_block(s.body, cvm, csm, suffix="_smc")
        c_dests = tuple(subst_ssa_expr(d, cvm, csm) for d in s.dests)
        c_where = None if s.where is None else subst_ssa_expr(s.where, cvm, csm)
        c_inb: ir.Expr = ir.Const(True, Bool)
        for dc, dim_e in zip(c_dests, res_t.ty.shape):
          c_inb = ops.land(c_inb, ops.land(ops.cmp("ge", dc, ops.ZERO), ops.cmp("lt", dc, dim_e)))
        if c_where is not None:
          c_inb = ops.land(c_inb, c_where)
        safe_cd = tuple(ops.select(c_inb, dc, ops.ZERO) for dc in c_dests)
        u_vc = _cast_scalar(subst_ssa_expr(u.value, cvm, csm), t)
        eq_c = ops.land(c_inb, ops.cmp("eq", u_vc, TensorGet(res_t, safe_cd)))
        cnt1 = ssa.Val(f"sm_cnt_{res_t.name}", res_t.ty)
        self.bwd_body.append(
          ssa.Scatter(
            shape=s.shape,
            indices=c_idx,
            updates=(ssa.ScatterUpdate(_one_const(t), "add"),),
            dests=safe_cd,
            init_tensor=cnt0,
            result=cnt1,
            where=eq_c,
            ordered=False,
            body=c_body,
            dest_size=s.dest_size,
            parallel=True,
          )
        )
        minmax_counts[res_t.uid] = cnt1
      elif op_name == "mul":
        assert isinstance(res_t.ty, TensorType)
        t = res_t.dtype
        mi = tuple(ir.Var(f"smz_i{k}", Int64) for k in range(res_t.ty.ndim))
        iv0 = TensorGet(init_t, mi)
        iv_is_z = ops.cmp("eq", iv0, _zero_const(t))
        z_ty = TensorType(Int64, res_t.ty.shape)
        z0 = ssa.Val(f"sm_z0_{res_t.name}", z_ty)
        nz0 = ssa.Val(f"sm_nz0_{res_t.name}", res_t.ty)
        self.bwd_body.append(
          ssa.Map(
            res_t.ty.shape,
            mi,
            [],
            (z0, nz0),
            (
              ops.select(iv_is_z, ops.ONE, ops.ZERO),
              ops.select(iv_is_z, _one_const(t), iv0),
            ),
          )
        )
        c_idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
        cvm = {ov.uid: nv for ov, nv in zip(s.indices, c_idx)}
        csm = dict(remat_sm)
        c_body = _clone_ssa_block(s.body, cvm, csm, suffix="_smz")
        c_dests = tuple(subst_ssa_expr(d, cvm, csm) for d in s.dests)
        c_where = None if s.where is None else subst_ssa_expr(s.where, cvm, csm)
        c_inb = ir.Const(True, Bool)
        for dc, dim_e in zip(c_dests, res_t.ty.shape):
          c_inb = ops.land(c_inb, ops.land(ops.cmp("ge", dc, ops.ZERO), ops.cmp("lt", dc, dim_e)))
        if c_where is not None:
          c_inb = ops.land(c_inb, c_where)
        safe_cd = tuple(ops.select(c_inb, dc, ops.ZERO) for dc in c_dests)
        u_vc = _cast_scalar(subst_ssa_expr(u.value, cvm, csm), t)
        u_is_z = ops.cmp("eq", u_vc, _zero_const(t))
        z1 = ssa.Val(f"sm_z_{res_t.name}", z_ty)
        nz1 = ssa.Val(f"sm_nz_{res_t.name}", res_t.ty)
        self.bwd_body.append(
          ssa.Scatter(
            shape=s.shape,
            indices=c_idx,
            updates=(
              ssa.ScatterUpdate(ops.select(u_is_z, ops.ONE, ops.ZERO), "add"),
              ssa.ScatterUpdate(ops.select(u_is_z, _one_const(t), u_vc), "mul"),
            ),
            dests=safe_cd,
            init_tensor=(z0, nz0),
            result=(z1, nz1),
            where=c_inb,
            ordered=False,
            body=c_body,
            dest_size=s.dest_size,
            parallel=True,
          )
        )
        mul_stats[res_t.uid] = (z1, nz1)

    # 1. Propagate dOut -> init_tensor
    for op_name, grp in groups:
      if op_name == "fold":
        # init_tensor cotangents for general Fold groups are already added by _vjp_scatter_fold_group
        continue
      _, init_t, u, res_t = grp[0]
      d_res = self.adj.get(res_t.uid)
      if d_res is None or not _is_float_val(res_t):
        continue
      assert isinstance(d_res, ssa.Val) and d_res.is_tensor and isinstance(init_t.ty, TensorType)
      if op_name == "add":
        self._add_tensor_adj(init_t, d_res)
      elif op_name == "assign":
        assert winner_tensor is not None
        mi = tuple(ir.Var(f"si_m{k}", Int64) for k in range(init_t.ty.ndim))
        t = init_t.dtype
        untouched = ops.cmp("eq", TensorGet(winner_tensor, mi), ir.Const(-1, Int64))
        masked_init = ssa.Val(f"g_{init_t.name}_m", init_t.ty)
        self.bwd_body.append(
          ssa.Map(
            init_t.ty.shape,
            mi,
            [],
            (masked_init,),
            (ops.select(untouched, TensorGet(d_res, mi), _zero_const(t)),),
          )
        )
        self._add_tensor_adj(init_t, masked_init)
      elif op_name in ("min", "max"):
        cnt_t = minmax_counts[res_t.uid]
        mi = tuple(ir.Var(f"smm_m{k}", Int64) for k in range(init_t.ty.ndim))
        t = init_t.dtype
        eq_i = ops.cmp("eq", TensorGet(init_t, mi), TensorGet(res_t, mi))
        c_v = TensorGet(cnt_t, mi)
        w_d = ops.select(
          ops.land(eq_i, ops.cmp("gt", c_v, _zero_const(t))),
          _fop("div", t, TensorGet(d_res, mi), c_v),
          _zero_const(t),
        )
        masked_init = ssa.Val(f"g_{init_t.name}_mm", init_t.ty)
        self.bwd_body.append(ssa.Map(init_t.ty.shape, mi, [], (masked_init,), (w_d,)))
        self._add_tensor_adj(init_t, masked_init)
      else:
        # op_name == "mul": zero-safe gradient w.r.t. init_tensor
        z_t, nz_t = mul_stats[res_t.uid]
        mi = tuple(ir.Var(f"smul_m{k}", Int64) for k in range(init_t.ty.ndim))
        t = init_t.dtype
        iv_e = TensorGet(init_t, mi)
        iv_is_z = ops.cmp("eq", iv_e, _zero_const(t))
        safe_iv = ops.select(iv_is_z, _one_const(t), iv_e)
        zc_e = TensorGet(z_t, mi)
        scale_e = ops.select(
          ops.cmp("eq", zc_e, ops.ZERO),
          _fop("mul", t, TensorGet(d_res, mi), _fop("div", t, TensorGet(res_t, mi), safe_iv)),
          ops.select(
            ops.land(ops.cmp("eq", zc_e, ops.ONE), iv_is_z),
            _fop("mul", t, TensorGet(d_res, mi), TensorGet(nz_t, mi)),
            _zero_const(t),
          ),
        )
        masked_init = ssa.Val(f"g_{init_t.name}_mul", init_t.ty)
        self.bwd_body.append(ssa.Map(init_t.ty.shape, mi, [], (masked_init,), (scale_e,)))
        self._add_tensor_adj(init_t, masked_init)

    # 2. Gather dOut at dests (with OOB bounds guard!) and propagate into updates & scatter body
    idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, idx)}
    sm: dict[int, ir.Expr] = dict(remat_sm)
    cloned_body = _clone_ssa_block(s.body, vm, sm, suffix="_sb")
    dests_c = tuple(subst_ssa_expr(d, vm, sm) for d in s.dests)
    where_c = None if s.where is None else subst_ssa_expr(s.where, vm, sm)
    flat_t_c = _flat_index_expr(idx, s.shape)

    res0_ty_g = s.result_tensors[0].ty
    assert isinstance(res0_ty_g, TensorType)
    in_bounds_c: ir.Expr = ir.Const(True, Bool)
    for dc, dim_e in zip(dests_c, res0_ty_g.shape):
      in_bounds_c = ops.land(in_bounds_c, ops.land(ops.cmp("ge", dc, ops.ZERO), ops.cmp("lt", dc, dim_e)))
    eff_where: ir.Expr = in_bounds_c if where_c is None else ops.land(where_c, in_bounds_c)

    local_out: list[ssa.Stmt] = list(cloned_body)
    eff_where_v = _emit_const(local_out, eff_where, "sc_inb")
    safe_dests = tuple(ops.select(eff_where_v, d, ops.ZERO) for d in dests_c)

    internal_uids = {v.uid for sub in walk_ssa_stmts(cloned_body) for v in ssa_stmt_defs(sub)}
    internal_uids.add(eff_where_v.uid)
    local_adj: dict[int, ir.Expr] = {}
    pb = _DomainPullback()

    def _on_ssa(v: ssa.Val, a: ir.Expr) -> None:
      if v.uid in internal_uids:
        prev = local_adj.get(v.uid)
        if prev is None:
          local_adj[v.uid] = _emit_const(local_out, a, f"sla_{v.name}")
        else:
          local_adj[v.uid] = _emit_const(local_out, _fop("add", v.dtype, prev, a), f"sla_{v.name}")
      elif _is_float_val(v):
        entry = pb.scalar_contribs.get(v.uid)
        if entry is None:
          pb.scalar_contribs[v.uid] = (v, [a])
        else:
          entry[1].append(a)

    def _on_get(g: TensorGet, a: ir.Expr) -> None:
      if _is_float_val(g.tensor):
        pb.tensor_contribs.append((g.tensor, g.coords, a))

    for op_name, grp in groups:
      if op_name == "fold":
        for ch_idx, _, u, res_t in grp:
          gu_buf = fold_gu_by_idx.get(ch_idx)
          if gu_buf is None:
            continue
          t = res_t.dtype
          u_val_c = subst_ssa_expr(u.value, vm, sm)
          g_val = ssa.Val(f"g_sc_{res_t.name}", t)
          local_out.append(
            ssa.If(eff_where_v, [], [], (ssa.Phi(g_val, TensorGet(gu_buf, (flat_t_c,)), _zero_const(t)),))
          )
          backprop_ssa(_cast_scalar(u_val_c, t), g_val, local_out, _on_ssa, lambda v, a: None, _on_get)
        continue
      _, _, u, res_t = grp[0]
      d_res = self.adj.get(res_t.uid)
      if d_res is None or not _is_float_val(res_t):
        continue
      assert isinstance(d_res, ssa.Val) and d_res.is_tensor
      t = res_t.dtype
      u_val_c = subst_ssa_expr(u.value, vm, sm)
      g_val = ssa.Val(f"g_sc_{res_t.name}", t)
      if op_name == "assign":
        assert winner_tensor is not None
        won = ops.cmp("eq", TensorGet(winner_tensor, safe_dests), flat_t_c)
        t_expr: ir.Expr = ops.select(won, TensorGet(d_res, safe_dests), _zero_const(t))
      elif op_name == "add":
        t_expr = TensorGet(d_res, safe_dests)
      elif op_name in ("min", "max"):
        cnt_t = minmax_counts[res_t.uid]
        eq_u = ops.cmp("eq", _cast_scalar(u_val_c, t), TensorGet(res_t, safe_dests))
        c_v = TensorGet(cnt_t, safe_dests)
        t_expr = ops.select(
          ops.land(eq_u, ops.cmp("gt", c_v, _zero_const(t))),
          _fop("div", t, TensorGet(d_res, safe_dests), c_v),
          _zero_const(t),
        )
      else:
        # op_name == "mul": zero-safe gradient w.r.t. scattered factor
        z_t, nz_t = mul_stats[res_t.uid]
        uv_cast = _cast_scalar(u_val_c, t)
        uv_is_z = ops.cmp("eq", uv_cast, _zero_const(t))
        safe_uv = ops.select(uv_is_z, _one_const(t), uv_cast)
        zc_e = TensorGet(z_t, safe_dests)
        t_expr = ops.select(
          ops.cmp("eq", zc_e, ops.ZERO),
          _fop("mul", t, TensorGet(d_res, safe_dests), _fop("div", t, TensorGet(res_t, safe_dests), safe_uv)),
          ops.select(
            ops.land(ops.cmp("eq", zc_e, ops.ONE), uv_is_z),
            _fop("mul", t, TensorGet(d_res, safe_dests), TensorGet(nz_t, safe_dests)),
            _zero_const(t),
          ),
        )
      local_out.append(ssa.If(eff_where_v, [], [], (ssa.Phi(g_val, t_expr, _zero_const(t)),)))
      backprop_ssa(u_val_c, g_val, local_out, _on_ssa, lambda v, a: None, _on_get)

    self._backprop_local_stmts(cloned_body, local_adj, local_out, pb, internal_uids)
    # Note: g_val is already zero-masked by `ssa.If(eff_where_v, t_expr, 0.0)` inside local_out,
    # so masked/OOB lanes contribute exact 0 without referencing local_out defs in Reduce.where!
    self._emit_domain_pullback(s.shape, idx, local_out, pb, where=None)

  def _vjp_scatter_fold_group(
    self,
    s: ssa.Scatter,
    grp: list[tuple[int, ssa.Val, ssa.ScatterUpdate, ssa.Val]],
    remat_sm: dict[int, ir.Expr],
  ) -> dict[int, ssa.Val]:
    """Exact O(N) forward-replay + reverse-sweep VJP for arbitrary scalar or coupled multi-field ``Fold`` scatters.

    Returns a mapping ``channel_idx -> g_u_buf`` (1D tensor of shape ``(total,)``) for every float
    channel in ``grp``, and adds the final bin cotangent to ``init_tensor`` for every float channel.
    """
    u0 = grp[0][2]
    assert u0.fold is not None
    fold = u0.fold
    float_pos = [k for k, (_, _, _, rt) in enumerate(grp) if _is_float_val(rt)]
    if not float_pos:
      return {}

    res0_ty = grp[0][3].ty
    assert isinstance(res0_ty, TensorType)
    total = _emit_const(self.bwd_body, _flat_total_expr(s.shape), "vscf_tot")
    dest_total = _emit_const(self.bwd_body, _flat_total_expr(res0_ty.shape), "vscf_dtot")
    loop_stop = _emit_const(
      self.bwd_body, ops.select(ops.cmp("gt", dest_total, ops.ZERO), total, ops.ZERO), "vscf_stop"
    )

    fold_a_vars = [fold.a, *(c.a for c in fold.carries)]
    fold_b_vars = [fold.b, *(c.b for c in fold.carries)]
    fold_comb_exprs = [fold.combined, *(c.combined for c in fold.carries)]

    # Step 1: Forward replay recording prev_state[t], u_val[t], safe_dests[t], eff_where[t]
    p_iter_args: list[ssa.Val] = []
    p_fin: list[ssa.Val] = []
    prev_inits: list[ssa.Val] = []
    prev_iters: list[ssa.Val] = []
    prev_fins: list[ssa.Val] = []
    uval_inits: list[ssa.Val] = []
    uval_iters: list[ssa.Val] = []
    uval_fins: list[ssa.Val] = []

    for k, (_, init_t, _, res_t) in enumerate(grp):
      assert isinstance(init_t.ty, TensorType) and isinstance(res_t.ty, TensorType)
      hist_ty = TensorType(res_t.dtype, (total,))
      p_iter_args.append(ssa.Val(f"vscf_p{k}_cur", res_t.ty))
      p_fin.append(ssa.Val(f"vscf_p{k}_fin", res_t.ty))
      pi0 = ssa.Val(f"vscf_prev{k}_0", hist_ty)
      self.bwd_body.append(ssa.LiteralTensor(pi0, zero=True))
      prev_inits.append(pi0)
      prev_iters.append(ssa.Val(f"vscf_prev{k}_cur", hist_ty))
      prev_fins.append(ssa.Val(f"vscf_prev{k}_fin", hist_ty))
      ui0 = ssa.Val(f"vscf_uval{k}_0", hist_ty)
      self.bwd_body.append(ssa.LiteralTensor(ui0, zero=True))
      uval_inits.append(ui0)
      uval_iters.append(ssa.Val(f"vscf_uval{k}_cur", hist_ty))
      uval_fins.append(ssa.Val(f"vscf_uval{k}_fin", hist_ty))

    dest_hist_ty = TensorType(Int64, (total,))
    dest_inits: list[ssa.Val] = []
    dest_iters: list[ssa.Val] = []
    dest_fins: list[ssa.Val] = []
    for d in range(res0_ty.ndim):
      di0 = ssa.Val(f"vscf_dst{d}_0", dest_hist_ty)
      self.bwd_body.append(ssa.LiteralTensor(di0, zero=True))
      dest_inits.append(di0)
      dest_iters.append(ssa.Val(f"vscf_dst{d}_cur", dest_hist_ty))
      dest_fins.append(ssa.Val(f"vscf_dst{d}_fin", dest_hist_ty))

    ew_hist_ty = TensorType(Bool, (total,))
    ew_init = ssa.Val("vscf_ew_0", ew_hist_ty)
    self.bwd_body.append(ssa.LiteralTensor(ew_init, zero=True))
    ew_iter = ssa.Val("vscf_ew_cur", ew_hist_ty)
    ew_fin = ssa.Val("vscf_ew_fin", ew_hist_ty)

    fwd_t = ir.Var("vscf_ft", Int64)
    fwd_body: list[ssa.Stmt] = []
    src_coords = _unravel_flat_index(fwd_t, s.shape, fwd_body, "vscf_f")
    fvm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, src_coords)}
    fsm: dict[int, ir.Expr] = dict(remat_sm)
    fwd_body.extend(_clone_ssa_block(s.body, fvm, fsm, suffix="_vsf"))
    f_dests = tuple(subst_ssa_expr(d, fvm, fsm) for d in s.dests)
    f_where = None if s.where is None else subst_ssa_expr(s.where, fvm, fsm)
    f_inb: ir.Expr = ir.Const(True, Bool)
    for dc, dim_e in zip(f_dests, res0_ty.shape):
      f_inb = ops.land(f_inb, ops.land(ops.cmp("ge", dc, ops.ZERO), ops.cmp("lt", dc, dim_e)))
    f_eff = f_inb if f_where is None else ops.land(f_where, f_inb)
    f_ew_v = _emit_const(fwd_body, f_eff, "vscf_few")
    f_safe_dests = tuple(ops.select(f_ew_v, dc, ops.ZERO) for dc in f_dests)

    f_cur_a: list[ssa.Val] = []
    f_cur_b: list[ssa.Val] = []
    for k, (_, _, uk, res_t) in enumerate(grp):
      tk = res_t.dtype
      f_cur_a.append(_emit_const(fwd_body, TensorGet(p_iter_args[k], f_safe_dests), f"vscf_fa{k}"))
      f_cur_b.append(_emit_const(fwd_body, _cast_scalar(subst_ssa_expr(uk.value, fvm, fsm), tk), f"vscf_fb{k}"))

    fcvm: dict[int, ir.Expr] = dict(fvm)
    for av, bv, ca, cb in zip(fold_a_vars, fold_b_vars, f_cur_a, f_cur_b):
      fcvm[av.uid] = ca
      fcvm[bv.uid] = cb
    f_then: list[ssa.Stmt] = []
    _lower_combine_to_ssa(fold.combine, fcvm, fsm, f_then)
    f_phis: list[ssa.Phi] = []
    f_next_a: list[ssa.Val] = []
    for k, (ce, (_, _, _, res_t)) in enumerate(zip(fold_comb_exprs, grp)):
      ta = _emit_const(f_then, _cast_scalar(subst_ssa_expr(ce, fcvm, fsm), res_t.dtype), f"vscf_fta{k}")
      na = ssa.Val(f"vscf_fna{k}", res_t.dtype)
      f_phis.append(ssa.Phi(na, ta, f_cur_a[k]))
      f_next_a.append(na)
    fwd_body.append(ssa.If(f_ew_v, f_then, [], tuple(f_phis)))

    fwd_carries: list[ssa.LoopCarry] = []
    for k, (_, init_t, _, res_t) in enumerate(grp):
      hist_ty = TensorType(res_t.dtype, (total,))
      p_nxt = ssa.Val(f"vscf_p{k}_nxt", res_t.ty)
      fwd_body.append(ssa.SetItem(p_nxt, p_iter_args[k], f_safe_dests, f_next_a[k]))
      fwd_carries.append(ssa.LoopCarry(init_t, p_iter_args[k], p_nxt, p_fin[k]))
      pr_nxt = ssa.Val(f"vscf_prev{k}_nxt", hist_ty)
      fwd_body.append(ssa.SetItem(pr_nxt, prev_iters[k], (fwd_t,), f_cur_a[k]))
      fwd_carries.append(ssa.LoopCarry(prev_inits[k], prev_iters[k], pr_nxt, prev_fins[k]))
      uv_nxt = ssa.Val(f"vscf_uval{k}_nxt", hist_ty)
      fwd_body.append(ssa.SetItem(uv_nxt, uval_iters[k], (fwd_t,), f_cur_b[k]))
      fwd_carries.append(ssa.LoopCarry(uval_inits[k], uval_iters[k], uv_nxt, uval_fins[k]))
    for d in range(res0_ty.ndim):
      dn = ssa.Val(f"vscf_dst{d}_nxt", dest_hist_ty)
      fwd_body.append(ssa.SetItem(dn, dest_iters[d], (fwd_t,), f_safe_dests[d]))
      fwd_carries.append(ssa.LoopCarry(dest_inits[d], dest_iters[d], dn, dest_fins[d]))
    ew_nxt = ssa.Val("vscf_ew_nxt", ew_hist_ty)
    fwd_body.append(ssa.SetItem(ew_nxt, ew_iter, (fwd_t,), f_ew_v))
    fwd_carries.append(ssa.LoopCarry(ew_init, ew_iter, ew_nxt, ew_fin))

    self.bwd_body.append(ssa.ForRange(fwd_t, ops.ZERO, loop_stop, ops.ONE, fwd_body, carries=tuple(fwd_carries)))

    # Identify any outer captured float scalars or float tensors referenced inside fold.combine / combined
    fold_all_exprs: list[ir.Expr] = list(fold_comb_exprs)
    for sub in ir.walk_stmts(fold.combine):
      fold_all_exprs.extend(ir.stmt_exprs(sub))
    outer_scalars: list[ssa.Val] = []
    seen_os: set[int] = set()
    outer_tensors: list[ssa.Val] = []
    seen_ot: set[int] = set()
    for ex in fold_all_exprs:
      for node in walk_ssa_expr(ex):
        if isinstance(node, ssa.Val) and not node.is_tensor and _is_float_val(node):
          resolved = remat_sm.get(node.uid, node)
          if isinstance(resolved, ssa.Val) and not resolved.is_tensor and resolved.uid not in seen_os:
            seen_os.add(resolved.uid)
            outer_scalars.append(resolved)
        elif isinstance(node, TensorGet) and _is_float_val(node.tensor):
          resolved_t = remat_sm.get(node.tensor.uid, node.tensor)
          if (
            isinstance(resolved_t, ssa.Val)
            and resolved_t.is_tensor
            and isinstance(resolved_t.ty, TensorType)
            and resolved_t.uid not in seen_ot
          ):
            seen_ot.add(resolved_t.uid)
            outer_tensors.append(resolved_t)

    # Step 2: Reverse sweep rev_t = 0 .. loop_stop - 1 (t = loop_stop - 1 - rev_t)
    dbin_inits: dict[int, ssa.Val] = {}
    dbin_iters: dict[int, ssa.Val] = {}
    dbin_fins: dict[int, ssa.Val] = {}
    gu_inits: dict[int, ssa.Val] = {}
    gu_iters: dict[int, ssa.Val] = {}
    gu_fins: dict[int, ssa.Val] = {}
    for k in float_pos:
      _, _, _, res_t = grp[k]
      assert isinstance(res_t.ty, TensorType)
      d_res = self.adj.get(res_t.uid)
      if d_res is None:
        d_res = _emit_zero_tensor(self.bwd_body, res_t.ty, f"dz_sc_{res_t.name}")
      assert isinstance(d_res, ssa.Val) and d_res.is_tensor
      dbin_inits[k] = d_res
      dbin_iters[k] = ssa.Val(f"vscf_db{k}_cur", res_t.ty)
      dbin_fins[k] = ssa.Val(f"vscf_db{k}_fin", res_t.ty)
      gu_ty = TensorType(res_t.dtype, (total,))
      gu0 = ssa.Val(f"vscf_gu{k}_0", gu_ty)
      self.bwd_body.append(ssa.LiteralTensor(gu0, zero=True))
      gu_inits[k] = gu0
      gu_iters[k] = ssa.Val(f"vscf_gu{k}_cur", gu_ty)
      gu_fins[k] = ssa.Val(f"vscf_gu{k}_fin", gu_ty)

    os_iters: dict[int, ssa.Val] = {}
    os_fins: dict[int, ssa.Val] = {}
    for sv in outer_scalars:
      os_iters[sv.uid] = ssa.Val(f"vscf_os_{sv.name}_cur", sv.dtype)
      os_fins[sv.uid] = ssa.Val(f"vscf_os_{sv.name}_fin", sv.dtype)

    # Flat 1D gradient buffer carries of size max(1, flat_total(ot)) for captured float tensors
    ot_totals: dict[int, ssa.Val] = {}
    ot_inits: dict[int, ssa.Val] = {}
    ot_iters: dict[int, ssa.Val] = {}
    ot_fins: dict[int, ssa.Val] = {}
    ot_flat_tys: dict[int, TensorType] = {}
    for ot in outer_tensors:
      assert isinstance(ot.ty, TensorType)
      ot_tot = _emit_const(self.bwd_body, _flat_total_expr(ot.ty.shape), f"vscf_otot_{ot.name}")
      ot_alloc_n = _emit_const(self.bwd_body, ops.imax(ot_tot, ops.ONE), f"vscf_oan_{ot.name}")
      ot_fty = TensorType(ot.dtype, (ot_alloc_n,))
      ot0 = ssa.Val(f"vscf_ot_{ot.name}_0", ot_fty)
      self.bwd_body.append(ssa.LiteralTensor(ot0, zero=True))
      ot_totals[ot.uid] = ot_tot
      ot_inits[ot.uid] = ot0
      ot_iters[ot.uid] = ssa.Val(f"vscf_ot_{ot.name}_cur", ot_fty)
      ot_fins[ot.uid] = ssa.Val(f"vscf_ot_{ot.name}_fin", ot_fty)
      ot_flat_tys[ot.uid] = ot_fty

    rev_t = ir.Var("vscf_rt", Int64)
    rev_body: list[ssa.Stmt] = []
    t_idx = _emit_const(rev_body, ops.isub(ops.isub(loop_stop, ops.ONE), rev_t), "vscf_t")
    r_ew = _emit_const(rev_body, TensorGet(ew_fin, (t_idx,)), "vscf_rew")
    r_dests = tuple(
      _emit_const(rev_body, TensorGet(dest_fins[d], (t_idx,)), f"vscf_rd{d}") for d in range(res0_ty.ndim)
    )
    r_prev_a = [_emit_const(rev_body, TensorGet(prev_fins[k], (t_idx,)), f"vscf_rpa{k}") for k in range(len(grp))]
    r_u_b = [_emit_const(rev_body, TensorGet(uval_fins[k], (t_idx,)), f"vscf_rub{k}") for k in range(len(grp))]
    r_g_next = {k: _emit_const(rev_body, TensorGet(dbin_iters[k], r_dests), f"vscf_gn{k}") for k in float_pos}

    # Inside r_ew: re-evaluate combine(r_prev_a, r_u_b) and pull back r_g_next
    rcvm: dict[int, ir.Expr] = {}
    for av, bv, pa, ub in zip(fold_a_vars, fold_b_vars, r_prev_a, r_u_b):
      rcvm[av.uid] = pa
      rcvm[bv.uid] = ub
    r_then: list[ssa.Stmt] = []
    comb_stmts: list[ssa.Stmt] = []
    _lower_combine_to_ssa(fold.combine, rcvm, remat_sm, comb_stmts)
    r_then.extend(comb_stmts)

    comb_internal = {v.uid for sub in walk_ssa_stmts(comb_stmts) for v in ssa_stmt_defs(sub)}
    for k in float_pos:
      comb_internal.add(r_prev_a[k].uid)
      comb_internal.add(r_u_b[k].uid)
    comb_adj: dict[int, ir.Expr] = {}
    comb_pb = _DomainPullback()

    def _c_on_ssa(v: ssa.Val, a: ir.Expr) -> None:
      if v.uid in comb_internal:
        prev = comb_adj.get(v.uid)
        if prev is None:
          comb_adj[v.uid] = _emit_const(r_then, a, f"ca_{v.name}")
        else:
          comb_adj[v.uid] = _emit_const(r_then, _fop("add", v.dtype, prev, a), f"ca_{v.name}")
      elif _is_float_val(v):
        entry = comb_pb.scalar_contribs.get(v.uid)
        if entry is None:
          comb_pb.scalar_contribs[v.uid] = (v, [a])
        else:
          entry[1].append(a)

    def _c_on_get(g: TensorGet, a: ir.Expr) -> None:
      if _is_float_val(g.tensor):
        comb_pb.tensor_contribs.append((g.tensor, g.coords, a))

    for k in float_pos:
      tk = grp[k][3].dtype
      ce_sub = _cast_scalar(subst_ssa_expr(fold_comb_exprs[k], rcvm, remat_sm), tk)
      backprop_ssa(ce_sub, r_g_next[k], r_then, _c_on_ssa, lambda v, a: None, _c_on_get)

    self._backprop_local_stmts(comb_stmts, comb_adj, r_then, comb_pb, comb_internal)

    rev_phis: list[ssa.Phi] = []
    new_dbin_vals: dict[int, ssa.Val] = {}
    new_gu_vals: dict[int, ssa.Val] = {}
    for k in float_pos:
      tk = grp[k][3].dtype
      gp_e = comb_adj.get(r_prev_a[k].uid)
      gu_e = comb_adj.get(r_u_b[k].uid)
      ndb = ssa.Val(f"vscf_ndb{k}", tk)
      ngu = ssa.Val(f"vscf_ngu{k}", tk)
      rev_phis.append(ssa.Phi(ndb, _cast_scalar(gp_e, tk) if gp_e is not None else _zero_const(tk), r_g_next[k]))
      rev_phis.append(ssa.Phi(ngu, _cast_scalar(gu_e, tk) if gu_e is not None else _zero_const(tk), _zero_const(tk)))
      new_dbin_vals[k] = ndb
      new_gu_vals[k] = ngu

    new_os_vals: dict[int, ssa.Val] = {}
    for sv in outer_scalars:
      entry = comb_pb.scalar_contribs.get(sv.uid)
      nos = ssa.Val(f"vscf_nos_{sv.name}", sv.dtype)
      if entry is not None:
        acc_c: ir.Expr = _cast_scalar(entry[1][0], sv.dtype)
        for ex in entry[1][1:]:
          acc_c = _fop("add", sv.dtype, acc_c, _cast_scalar(ex, sv.dtype))
        added_v = _emit_const(r_then, _fop("add", sv.dtype, os_iters[sv.uid], acc_c), f"vscf_osa_{sv.name}")
        rev_phis.append(ssa.Phi(nos, added_v, os_iters[sv.uid]))
      else:
        rev_phis.append(ssa.Phi(nos, os_iters[sv.uid], os_iters[sv.uid]))
      new_os_vals[sv.uid] = nos

    # Pass captured-tensor cotangent contributions (safe_flat_idx, masked_adj) out via scalar Phis
    ot_updates_by_uid: dict[int, list[tuple[ssa.Val, ssa.Val]]] = {ot.uid: [] for ot in outer_tensors}
    for c_i, (ot_raw, coords, adj_e) in enumerate(comb_pb.tensor_contribs):
      ot_res = remat_sm.get(ot_raw.uid, ot_raw)
      if not isinstance(ot_res, ssa.Val) or ot_res.uid not in ot_updates_by_uid:
        continue
      assert isinstance(ot_res.ty, TensorType)
      ot_inb: ir.Expr = ops.cmp("gt", ot_totals[ot_res.uid], ops.ZERO)
      for cc, dim_e in zip(coords, ot_res.ty.shape):
        ot_inb = ops.land(ot_inb, ops.land(ops.cmp("ge", cc, ops.ZERO), ops.cmp("lt", cc, dim_e)))
      safe_cs = tuple(ops.select(ot_inb, cc, ops.ZERO) for cc in coords)
      flat_c = _emit_const(r_then, _flat_index_expr(safe_cs, ot_res.ty.shape), f"vscf_otc_{c_i}")
      safe_flat_c = _emit_const(r_then, ops.select(ot_inb, flat_c, ops.ZERO), f"vscf_otsc_{c_i}")
      eff_adj = _emit_const(
        r_then, ops.select(ot_inb, _cast_scalar(adj_e, ot_res.dtype), _zero_const(ot_res.dtype)), f"vscf_ota_{c_i}"
      )
      c_phi = ssa.Val(f"vscf_otcp_{c_i}", Int64)
      a_phi = ssa.Val(f"vscf_otap_{c_i}", ot_res.dtype)
      rev_phis.append(ssa.Phi(c_phi, safe_flat_c, ops.ZERO))
      rev_phis.append(ssa.Phi(a_phi, eff_adj, _zero_const(ot_res.dtype)))
      ot_updates_by_uid[ot_res.uid].append((c_phi, a_phi))

    rev_body.append(ssa.If(r_ew, r_then, [], tuple(rev_phis)))

    rev_carries: list[ssa.LoopCarry] = []
    for k in float_pos:
      _, _, _, res_t = grp[k]
      assert isinstance(res_t.ty, TensorType)
      gu_ty = TensorType(res_t.dtype, (total,))
      db_nxt = ssa.Val(f"vscf_db{k}_nxt", res_t.ty)
      rev_body.append(ssa.SetItem(db_nxt, dbin_iters[k], r_dests, new_dbin_vals[k]))
      rev_carries.append(ssa.LoopCarry(dbin_inits[k], dbin_iters[k], db_nxt, dbin_fins[k]))
      gu_nxt = ssa.Val(f"vscf_gu{k}_nxt", gu_ty)
      rev_body.append(ssa.SetItem(gu_nxt, gu_iters[k], (t_idx,), new_gu_vals[k]))
      rev_carries.append(ssa.LoopCarry(gu_inits[k], gu_iters[k], gu_nxt, gu_fins[k]))
    for sv in outer_scalars:
      rev_carries.append(ssa.LoopCarry(_zero_const(sv.dtype), os_iters[sv.uid], new_os_vals[sv.uid], os_fins[sv.uid]))
    for ot in outer_tensors:
      cur_ot = ot_iters[ot.uid]
      ot_fty = ot_flat_tys[ot.uid]
      for m_i, (c_phi, a_phi) in enumerate(ot_updates_by_uid[ot.uid]):
        prev_v = _emit_const(rev_body, TensorGet(cur_ot, (c_phi,)), f"vscf_otp_{ot.name}_{m_i}")
        sum_v = _emit_const(rev_body, _fop("add", ot.dtype, prev_v, a_phi), f"vscf_ots_{ot.name}_{m_i}")
        nxt_ot = ssa.Val(f"vscf_ot_{ot.name}_n{m_i}", ot_fty)
        rev_body.append(ssa.SetItem(nxt_ot, cur_ot, (c_phi,), sum_v))
        cur_ot = nxt_ot
      rev_carries.append(ssa.LoopCarry(ot_inits[ot.uid], ot_iters[ot.uid], cur_ot, ot_fins[ot.uid]))

    self.bwd_body.append(ssa.ForRange(rev_t, ops.ZERO, loop_stop, ops.ONE, rev_body, carries=tuple(rev_carries)))

    for k in float_pos:
      _, init_t, _, _ = grp[k]
      self._add_tensor_adj(init_t, dbin_fins[k])
    for sv in outer_scalars:
      self._add_scalar_adj(sv, os_fins[sv.uid])
    for ot in outer_tensors:
      assert isinstance(ot.ty, TensorType)
      mi = tuple(ir.Var(f"vscf_omi_{ot.name}_{d}", Int64) for d in range(ot.ty.ndim))
      d_ot_shaped = ssa.Val(f"g_sc_{ot.name}", ot.ty)
      self.bwd_body.append(
        ssa.Map(
          ot.ty.shape,
          mi,
          [],
          (d_ot_shaped,),
          (TensorGet(ot_fins[ot.uid], (_flat_index_expr(mi, ot.ty.shape),)),),
        )
      )
      self._add_tensor_adj(ot, d_ot_shaped)

    return {grp[k][0]: gu_fins[k] for k in float_pos}

  # ---- Shift-invariant Softmax / Attention & LSE / CCE algebraic VJP --------

  def _init_shift_invariant_plans(
    self,
    cloned_body: list[ssa.Stmt],
    cloned_results: list,
    *,
    fwd_body_target: list[ssa.Stmt] | None = None,
  ) -> None:
    """Detect shift-invariant Softmax (with optional attention ``O = P @ V``) and
    LogSumExp / Cut Cross-Entropy subgraphs in the cloned 5-op SSA forward body.

    Both emit 100% pure 5-op SSA backward graphs with zero tie-counting passes,
    zero redundant ``exp``/``online_lse`` recomputation, zero ``Scatter`` for
    CCE target indexing, and zero backward reads of forward ``O(T^2)``/``O(M*V)``
    intermediates (so ``monoid_tile.py`` fuses both forward and backward into
    zero-quadratic SRAM tiles).
    """
    fwd_target = self.fwd_body if fwd_body_target is None else fwd_body_target
    result_uids: set[int] = set()
    for r in cloned_results:
      if isinstance(r, ir.Expr):
        for n in walk_ssa_expr(r):
          if isinstance(n, ssa.Val):
            result_uids.add(n.uid)

    # Count distinct top-level statement consumers of every ssa.Val
    consumers: dict[int, list[ssa.Stmt]] = {}
    for st in cloned_body:
      seen_in_st: set[int] = set()
      for sub in walk_ssa_stmts([st]):
        for e in ssa_stmt_reads(sub):
          for n in walk_ssa_expr(e):
            if isinstance(n, ssa.Val) and n.uid not in seen_in_st:
              seen_in_st.add(n.uid)
              consumers.setdefault(n.uid, []).append(st)

    def _resolve_consts(e: ir.Expr, cmap: dict[int, ir.Expr], budget: int = 12) -> ir.Expr:
      cur = e
      for _ in range(budget):
        if isinstance(cur, ssa.Val) and cur.uid in cmap:
          cur = cmap[cur.uid]
        else:
          break
      return cur

    def _unwrap_int_cast(e: ir.Expr, cmap: dict[int, ir.Expr]) -> ir.Expr:
      cur = e
      for _ in range(12):
        cur = _resolve_consts(cur, cmap)
        if isinstance(cur, ir.Cast):
          cur = cur.arg
          continue
        # Unwrap identity broadcast clamp: mul(x, select(eq(d, 1), 0, 1)) -> x
        if isinstance(cur, ir.Prim) and cur.op == "mul" and len(cur.args) == 2:
          a0, a1 = _resolve_consts(cur.args[0], cmap), _resolve_consts(cur.args[1], cmap)

          def _is_bmul_flag(ex: ir.Expr) -> bool:
            ex_c = self._dim_canon_expr(ex)
            return (
              isinstance(ex_c, ir.Prim)
              and ex_c.op == "select"
              and len(ex_c.args) == 3
              and _const_int(ex_c.args[1]) == 0
              and _const_int(ex_c.args[2]) == 1
            )

          if _is_bmul_flag(a1):
            cur = a0
            continue
          if _is_bmul_flag(a0):
            cur = a1
            continue
        break
      return cur

    def _coords_match(
      coords: tuple[ir.Expr, ...],
      vars_t: tuple[ir.Var, ...],
      cmap: dict[int, ir.Expr],
      shape: tuple[ir.Expr, ...] | None = None,
    ) -> bool:
      if len(coords) != len(vars_t):
        return False
      for ax, (c, v) in enumerate(zip(coords, vars_t)):
        r = _unwrap_int_cast(c, cmap)
        if isinstance(r, ir.Var) and r.uid == v.uid:
          continue
        if shape is not None and ax < len(shape) and _const_int(self._dim_canon_expr(shape[ax])) == 1:
          if not any(isinstance(n, TensorGet) for n in walk_ssa_expr(r)):
            continue
        return False
      return True

    def _shapes_equal(a: tuple[ir.Expr, ...], b: tuple[ir.Expr, ...]) -> bool:
      return len(a) == len(b) and all(self._dims_equal(x, y) for x, y in zip(a, b))

    # --- 1. Shift-invariant Softmax: (m, l) = online_lse(S) -> P = exp(S - m) / l [-> O = P @ V] ---
    for st in cloned_body:
      if not (
        isinstance(st, ssa.Map)
        and len(st.results) == 2
        and len(st.shape) >= 1
        and len(st.body) == 1
        and isinstance(st.body[0], ssa.Reduce)
      ):
        continue
      red = st.body[0]
      if len(red.shape) != 1 or len(red.folds) != 1 or red.where is not None or red.pre:
        continue
      fold = red.folds[0]
      if not _is_online_lse_fold(fold):
        continue
      if not (isinstance(fold.carries[0].value, ir.Const) and float(fold.carries[0].value.value) == 1.0):
        continue
      m_val, l_val = st.results
      if st.yields != (red.results[0], red.results[1]):
        continue
      if m_val.uid in result_uids or l_val.uid in result_uids:
        continue
      rcmap = {b.result.uid: b.value for b in red.body if isinstance(b, ssa.Const)}
      fv = _resolve_consts(fold.value, rcmap)
      if not isinstance(fv, TensorGet) or not fv.tensor.is_tensor:
        continue
      s_val = fv.tensor
      assert isinstance(s_val.ty, TensorType)
      if not _coords_match(fv.coords, (*st.indices, red.indices[0]), rcmap, s_val.ty.shape):
        continue
      if not _shapes_equal(s_val.ty.shape, (*st.shape, red.shape[0])):
        continue

      m_cons = consumers.get(m_val.uid, [])
      l_cons = consumers.get(l_val.uid, [])
      if len(m_cons) != 1 or len(l_cons) != 1 or m_cons[0] is not l_cons[0]:
        continue
      p_stmt = m_cons[0]
      if not (isinstance(p_stmt, ssa.Map) and len(p_stmt.results) == 1 and _is_pure_map_for_remat(p_stmt)):
        continue
      if not _shapes_equal(p_stmt.shape, s_val.ty.shape):
        continue
      if any(isinstance(b, ssa.Reduce) for b in p_stmt.body):
        continue
      pcmap = {b.result.uid: b.value for b in p_stmt.body if isinstance(b, ssa.Const)}
      py = _resolve_consts(p_stmt.yields[0], pcmap)
      if not (isinstance(py, ir.Prim) and py.op == "div" and len(py.args) == 2):
        continue
      num = _resolve_consts(py.args[0], pcmap)
      den = _resolve_consts(py.args[1], pcmap)
      if not (
        isinstance(den, TensorGet)
        and den.tensor.uid == l_val.uid
        and _coords_match(den.coords, p_stmt.indices[:-1], pcmap, p_stmt.shape[:-1])
      ):
        continue
      if not (isinstance(num, ir.Prim) and num.op == "exp" and len(num.args) == 1):
        continue
      sub_e = _resolve_consts(num.args[0], pcmap)
      if not (isinstance(sub_e, ir.Prim) and sub_e.op == "sub" and len(sub_e.args) == 2):
        continue
      lhs = _resolve_consts(sub_e.args[0], pcmap)
      rhs = _resolve_consts(sub_e.args[1], pcmap)
      if not (
        isinstance(lhs, TensorGet)
        and lhs.tensor.uid == s_val.uid
        and _coords_match(lhs.coords, p_stmt.indices, pcmap, p_stmt.shape)
      ):
        continue
      if not (
        isinstance(rhs, TensorGet)
        and rhs.tensor.uid == m_val.uid
        and _coords_match(rhs.coords, p_stmt.indices[:-1], pcmap, p_stmt.shape[:-1])
      ):
        continue

      p_val = p_stmt.results[0]
      # Check if P uniquely feeds an attention value contraction O = P @ V
      # (either pure `yields=(red,)` or with a fused pointwise epilogue like `(P @ V) * w`).
      o_val: ssa.Val | None = None
      o_stmt: ssa.Map | None = None
      p_cons = consumers.get(p_val.uid, [])
      if len(p_cons) == 1 and p_val.uid not in result_uids:
        cand_o = p_cons[0]
        if isinstance(cand_o, ssa.Map) and len(cand_o.results) == 1 and len(cand_o.shape) == len(st.shape) + 1:
          if _shapes_equal(cand_o.shape[:-1], st.shape):
            o_reds = [b for b in cand_o.body if isinstance(b, ssa.Reduce)]
            if len(o_reds) == 1:
              ored = o_reds[0]
              if (
                len(ored.shape) == 1
                and self._dims_equal(ored.shape[0], red.shape[0])
                and len(ored.folds) == 1
                and ored.folds[0].op == "add"
                and not ored.folds[0].carries
                and ored.where is None
                and isinstance(ored.folds[0].init, ir.Const)
                and float(ored.folds[0].init.value) == 0.0
              ):
                ocmap = {b.result.uid: b.value for b in (*cand_o.body, *ored.body) if isinstance(b, ssa.Const)}
                ov = _resolve_consts(ored.folds[0].value, ocmap)
                if isinstance(ov, ir.Prim) and ov.op == "mul" and len(ov.args) == 2:
                  a0 = _resolve_consts(ov.args[0], ocmap)
                  a1 = _resolve_consts(ov.args[1], ocmap)
                  exp_p_coords = (*cand_o.indices[:-1], ored.indices[0])
                  p_on_0 = (
                    isinstance(a0, TensorGet)
                    and a0.tensor.uid == p_val.uid
                    and _coords_match(a0.coords, exp_p_coords, ocmap, p_val.ty.shape)
                  )
                  p_on_1 = (
                    isinstance(a1, TensorGet)
                    and a1.tensor.uid == p_val.uid
                    and _coords_match(a1.coords, exp_p_coords, ocmap, p_val.ty.shape)
                  )
                  other = a1 if p_on_0 else (a0 if p_on_1 else None)
                  if other is not None and not any(
                    isinstance(n, ssa.Val) and n.uid == p_val.uid for n in walk_ssa_expr(other)
                  ):
                    if cand_o.yields == (ored.results[0],):
                      o_stmt = cand_o
                      o_val = cand_o.results[0]
                    elif not any(
                      isinstance(n, ssa.Val) and n.uid == p_val.uid for n in walk_ssa_expr(cand_o.yields[0])
                    ):
                      # Split fused epilogue (e.g. `(P @ V) * w`) into pure O = P @ V + epilogue Map
                      # so both forward flash_monoid and backward flash_monoid_bwd see clean O!
                      ored_r = ored.results[0]
                      o_pure_val = ssa.Val(f"attn_O_{cand_o.results[0].name}", cand_o.results[0].ty)
                      self.val_by_uid[o_pure_val.uid] = o_pure_val
                      o_pure_body = [b for b in cand_o.body if b is ored or isinstance(b, ssa.Const)]
                      o_pure_stmt = ssa.Map(
                        shape=cand_o.shape,
                        indices=cand_o.indices,
                        body=o_pure_body,
                        results=(o_pure_val,),
                        yields=(ored_r,),
                        ordered=cand_o.ordered,
                        parallel=cand_o.parallel,
                        loc=cand_o.loc,
                      )
                      ep_idx = tuple(ir.Var(f"aep_{k}", Int64) for k in range(len(cand_o.shape)))
                      ep_vm: dict[int, ir.Expr] = {ov_.uid: nv_ for ov_, nv_ in zip(cand_o.indices, ep_idx)}
                      ep_sm: dict[int, ir.Expr] = {ored_r.uid: TensorGet(o_pure_val, ep_idx)}
                      ep_body: list[ssa.Stmt] = []
                      for b in cand_o.body:
                        if b is ored:
                          continue
                        if isinstance(b, ssa.Const):
                          nv = ssa.Val(f"{b.result.name}_ep", b.result.ty)
                          ep_body.append(ssa.Const(nv, subst_ssa_expr(b.value, ep_vm, ep_sm)))
                          ep_sm[b.result.uid] = nv
                        elif isinstance(b, ssa.Check):
                          ep_body.append(
                            ssa.Check(
                              subst_ssa_expr(b.cond, ep_vm, ep_sm),
                              b.err,
                              tuple(subst_ssa_expr(a, ep_vm, ep_sm) for a in b.args),
                            )
                          )
                      ep_yield = subst_ssa_expr(cand_o.yields[0], ep_vm, ep_sm)
                      ep_stmt = ssa.Map(
                        shape=cand_o.shape,
                        indices=ep_idx,
                        body=ep_body,
                        results=cand_o.results,
                        yields=(ep_yield,),
                        ordered=cand_o.ordered,
                        parallel=cand_o.parallel,
                        loc=cand_o.loc,
                      )
                      c_pos = cloned_body.index(cand_o)
                      cloned_body[c_pos : c_pos + 1] = [o_pure_stmt, ep_stmt]
                      f_pos = fwd_target.index(cand_o)
                      fwd_target[f_pos : f_pos + 1] = [o_pure_stmt, ep_stmt]
                      self.map_defs[o_pure_val.uid] = o_pure_stmt
                      self.map_defs[cand_o.results[0].uid] = ep_stmt
                      o_stmt = o_pure_stmt
                      o_val = o_pure_val

      self.remat_set.discard(m_val.uid)
      self.remat_set.discard(l_val.uid)
      if o_val is not None and o_stmt is not None:
        self.remat_set.discard(o_val.uid)
        self._attn_o_stmt_uids[id(o_stmt)] = o_val.uid
        # Always rematerialize attention S and P in backward (even when an (M, N) pair bias
        # or mask is passed as input!) so forward flash_monoid drops both O(T^2) buffers.
        if self.rematerialize:
          s_def = self.map_defs.get(s_val.uid)
          if s_def is not None and _is_pure_map_for_remat(s_def) and s_val.uid not in result_uids:
            self.remat_set.add(s_val.uid)
          if p_val.uid not in result_uids:
            self.remat_set.add(p_val.uid)
      self._softmax_p_plans[id(p_stmt)] = (st, p_stmt, s_val, m_val, l_val, p_val, o_val)
      self._skip_vjp_stmt_ids.add(id(st))

    # --- 2. Shift-invariant LogSumExp / Cut Cross-Entropy: m = max(S) -> out = (S[i, tgt] - m) - log(sum(exp(S - m))) ---
    for _fwd_idx, st in enumerate(cloned_body):
      if not (
        isinstance(st, ssa.Map)
        and len(st.results) == 1
        and len(st.shape) >= 1
        and len(st.body) == 1
        and isinstance(st.body[0], ssa.Reduce)
      ):
        continue
      m_red = st.body[0]
      if len(m_red.shape) != 1 or len(m_red.folds) != 1 or m_red.where is not None or m_red.pre:
        continue
      mf = m_red.folds[0]
      if mf.op != "max" or mf.carries or st.yields != (m_red.results[0],):
        continue
      m_val = st.results[0]
      if m_val.uid in result_uids:
        continue
      mcmap = {b.result.uid: b.value for b in m_red.body if isinstance(b, ssa.Const)}
      mfv = _resolve_consts(mf.value, mcmap)
      if not (
        isinstance(mfv, TensorGet)
        and mfv.tensor.is_tensor
        and _coords_match(mfv.coords, (*st.indices, m_red.indices[0]), mcmap)
      ):
        continue
      s_val = mfv.tensor
      assert isinstance(s_val.ty, TensorType)
      if not _shapes_equal(s_val.ty.shape, (*st.shape, m_red.shape[0])):
        continue

      m_cons = consumers.get(m_val.uid, [])
      if len(m_cons) != 1:
        continue
      out_stmt = m_cons[0]
      if not (isinstance(out_stmt, ssa.Map) and len(out_stmt.results) == 1 and len(out_stmt.shape) == len(st.shape)):
        continue
      if not _shapes_equal(out_stmt.shape, st.shape):
        # Allow broadcast-resolved dim (e.g. select(eq(dim_808, 1), dim_778, dim_808) in nanoGPT)
        # whenever out_stmt directly indexes both m_val and s_val with out_stmt.indices!
        pass
      out_reds = [b for b in out_stmt.body if isinstance(b, ssa.Reduce)]
      # Locate unique sum(exp(S - m)) reduce inside out_stmt
      l_red: ssa.Reduce | None = None
      for cand_r in out_reds:
        if (
          len(cand_r.shape) == 1
          and self._dims_equal(cand_r.shape[0], m_red.shape[0])
          and len(cand_r.folds) == 1
          and cand_r.folds[0].op == "add"
          and not cand_r.folds[0].carries
          and cand_r.where is None
          and isinstance(cand_r.folds[0].init, ir.Const)
          and float(cand_r.folds[0].init.value) == 0.0
        ):
          lcmap = {b.result.uid: b.value for b in (*out_stmt.body, *cand_r.body) if isinstance(b, ssa.Const)}
          lv = _resolve_consts(cand_r.folds[0].value, lcmap)
          if isinstance(lv, ir.Prim) and lv.op == "exp" and len(lv.args) == 1:
            lsub = _resolve_consts(lv.args[0], lcmap)
            if isinstance(lsub, ir.Prim) and lsub.op == "sub" and len(lsub.args) == 2:
              la = _resolve_consts(lsub.args[0], lcmap)
              lb = _resolve_consts(lsub.args[1], lcmap)
              if (
                isinstance(la, TensorGet)
                and la.tensor.uid == s_val.uid
                and _coords_match(la.coords, (*out_stmt.indices, cand_r.indices[0]), lcmap)
                and isinstance(lb, TensorGet)
                and lb.tensor.uid == m_val.uid
                and _coords_match(lb.coords, out_stmt.indices, lcmap)
              ):
                l_red = cand_r
                break
      if l_red is None:
        continue
      l_s = l_red.results[0]
      ocmap = {b.result.uid: b.value for b in out_stmt.body if isinstance(b, ssa.Const)}
      oy = _resolve_consts(out_stmt.yields[0], ocmap)

      def _is_m_get(e: ir.Expr) -> bool:
        r = _resolve_consts(e, ocmap)
        return (
          isinstance(r, TensorGet) and r.tensor.uid == m_val.uid and _coords_match(r.coords, out_stmt.indices, ocmap)
        )

      def _is_log_l(e: ir.Expr) -> bool:
        r = _resolve_consts(e, ocmap)
        return (
          isinstance(r, ir.Prim) and r.op == "log" and len(r.args) == 1 and _resolve_consts(r.args[0], ocmap) is l_s
        )

      def _is_lse_expr(e: ir.Expr) -> bool:
        r = _resolve_consts(e, ocmap)
        return (
          isinstance(r, ir.Prim)
          and r.op == "add"
          and len(r.args) == 2
          and ((_is_m_get(r.args[0]) and _is_log_l(r.args[1])) or (_is_log_l(r.args[0]) and _is_m_get(r.args[1])))
        )

      def _extract_picked_idx(e: ir.Expr) -> ir.Expr | None:
        r = _resolve_consts(e, ocmap)
        if not (isinstance(r, TensorGet) and r.tensor.uid == s_val.uid and len(r.coords) == len(out_stmt.indices) + 1):
          return None
        if not _coords_match(r.coords[:-1], out_stmt.indices, ocmap):
          return None
        t_coord = r.coords[-1]
        # Target coordinate must not depend on S, m, or l_s
        for n in walk_ssa_expr(t_coord):
          if isinstance(n, ssa.Val) and n.uid in (s_val.uid, m_val.uid, l_s.uid):
            return None
        return t_coord

      # Unwrap optional outer `select(keep, inner, 0)` (e.g. ignore_index masking) and `neg(inner)`.
      keep_cond: ir.Expr | None = None
      keep_negated = False
      oy_negated = False
      oy_cur = oy
      if isinstance(oy_cur, ir.Prim) and oy_cur.op == "select" and len(oy_cur.args) == 3:
        s_cond = _resolve_consts(oy_cur.args[0], ocmap)
        s_t = _resolve_consts(oy_cur.args[1], ocmap)
        s_f = _resolve_consts(oy_cur.args[2], ocmap)
        cond_ok = not any(
          isinstance(n, ssa.Val) and n.uid in (s_val.uid, m_val.uid, l_s.uid) for n in walk_ssa_expr(s_cond)
        )
        if cond_ok and isinstance(s_f, ir.Const) and float(s_f.value) == 0.0:
          keep_cond = oy_cur.args[0]
          oy_cur = s_t
        elif cond_ok and isinstance(s_t, ir.Const) and float(s_t.value) == 0.0:
          keep_cond = oy_cur.args[0]
          keep_negated = True
          oy_cur = s_f
      if isinstance(oy_cur, ir.Prim) and oy_cur.op == "neg" and len(oy_cur.args) == 1:
        oy_negated = True
        oy_cur = _resolve_consts(oy_cur.args[0], ocmap)

      cce_mode: str | None = None
      t_idx_expr: ir.Expr | None = None
      extra_expr: ir.Expr | None = None
      extra_sign: float = 1.0

      if len(out_reds) == 1:
        # Case 2A: (S[i, t] - m[i]) - log(l)  OR  S[i, t] - (m[i] + log(l))
        if isinstance(oy_cur, ir.Prim) and oy_cur.op == "sub" and len(oy_cur.args) == 2:
          a0, a1 = _resolve_consts(oy_cur.args[0], ocmap), _resolve_consts(oy_cur.args[1], ocmap)
          if (
            isinstance(a0, ir.Prim) and a0.op == "sub" and len(a0.args) == 2 and _is_m_get(a0.args[1]) and _is_log_l(a1)
          ):
            t_idx_expr = _extract_picked_idx(a0.args[0])
            if t_idx_expr is not None:
              cce_mode = "lse_minus_picked" if oy_negated else "picked_minus_lse"
          elif _is_lse_expr(a1):
            t_idx_expr = _extract_picked_idx(a0)
            if t_idx_expr is not None:
              cce_mode = "lse_minus_picked" if oy_negated else "picked_minus_lse"
          # Case 2B: (m[i] + log(l)) - S[i, t]  OR  log(l) - (S[i, t] - m[i])
          elif _is_lse_expr(a0):
            t_idx_expr = _extract_picked_idx(a1)
            if t_idx_expr is not None:
              cce_mode = "picked_minus_lse" if oy_negated else "lse_minus_picked"
          elif (
            _is_log_l(a0) and isinstance(a1, ir.Prim) and a1.op == "sub" and len(a1.args) == 2 and _is_m_get(a1.args[1])
          ):
            t_idx_expr = _extract_picked_idx(a1.args[0])
            if t_idx_expr is not None:
              cce_mode = "picked_minus_lse" if oy_negated else "lse_minus_picked"
        # Case 2C-pure: standalone LSE = m[i] + log(l)
        elif _is_lse_expr(oy_cur) and not oy_negated:
          cce_mode = "pure_lse"
      elif (
        keep_cond is None
        and not oy_negated
        and isinstance(oy_cur, ir.Prim)
        and oy_cur.op in ("sub", "add")
        and len(oy_cur.args) == 2
      ):
        # Case 2C-split: (m[i] + log(l)) +/- extra_term (e.g. lse - sum_k(H[i,k] * W[tgt[i],k]))
        a0, a1 = _resolve_consts(oy_cur.args[0], ocmap), _resolve_consts(oy_cur.args[1], ocmap)
        if _is_lse_expr(a0):
          if not any(isinstance(n, ssa.Val) and n.uid in (s_val.uid, m_val.uid, l_s.uid) for n in walk_ssa_expr(a1)):
            cce_mode = "lse_plus_extra"
            extra_expr = oy_cur.args[1]
            extra_sign = -1.0 if oy_cur.op == "sub" else 1.0
        elif oy_cur.op == "add" and _is_lse_expr(a1):
          if not any(isinstance(n, ssa.Val) and n.uid in (s_val.uid, m_val.uid, l_s.uid) for n in walk_ssa_expr(a0)):
            cce_mode = "lse_plus_extra"
            extra_expr = oy_cur.args[0]
            extra_sign = 1.0

      if cce_mode is None:
        continue

      # Augment forward out_stmt to also yield l_val (compact O(M) residual!)
      out_val = out_stmt.results[0]
      l_val = ssa.Val(f"lse_sum_{out_val.name}", TensorType(l_s.dtype, out_stmt.shape))
      self.val_by_uid[l_val.uid] = l_val
      aug_out_stmt = ssa.Map(
        shape=out_stmt.shape,
        indices=out_stmt.indices,
        body=out_stmt.body,
        results=(out_val, l_val),
        yields=(out_stmt.yields[0], l_s),
        ordered=out_stmt.ordered,
        parallel=out_stmt.parallel,
        schedule_hint=out_stmt.schedule_hint,
        loc=out_stmt.loc,
      )
      out_fwd_pos = fwd_target.index(out_stmt)
      fwd_target[out_fwd_pos] = aug_out_stmt
      self.map_defs[out_val.uid] = aug_out_stmt
      self.map_defs[l_val.uid] = aug_out_stmt
      self.remat_set.discard(m_val.uid)
      self.remat_set.discard(l_val.uid)
      self._cce_out_plans[id(out_stmt)] = (
        st,
        out_stmt,
        s_val,
        m_val,
        l_val,
        out_val,
        l_red,
        cce_mode,
        t_idx_expr,
        extra_expr,
        extra_sign,
        keep_cond,
        keep_negated,
      )
      self._skip_vjp_stmt_ids.add(id(st))

  def _vjp_shift_invariant_softmax(self, plan: tuple) -> None:
    """Emit pure 5-op SSA shift-invariant Softmax / Attention VJP:
    ``D = sum(dO * O)`` (or ``sum(dP * P)``), ``dS = P * (dP - D)``."""
    _ml_stmt, _p_stmt, s_val, _m_val, _l_val, p_val, o_val = plan
    g_p = self.adj.get(p_val.uid)
    if g_p is None:
      return
    assert isinstance(p_val.ty, TensorType) and isinstance(s_val.ty, TensorType)
    assert isinstance(g_p, ssa.Val)
    t = p_val.dtype
    z = _zero_const(t)
    outer_shape = p_val.ty.shape[:-1]
    n_dim = p_val.ty.shape[-1]

    # Resolve P (reusing remat_cache if dV already rematerialized P_remat!)
    p_bwd = self._resolve_primal_val(p_val)

    # Compute compact O(*outer_shape) row dot D:
    # For attention (O = P @ V), D = sum_d(dO * O); for standalone softmax, D = sum_j(dP * P).
    d_idx = tuple(ir.Var(f"sm_di{k}", Int64) for k in range(len(outer_shape)))
    d_val = ssa.Val(f"sm_D_{p_val.name}", TensorType(t, outer_shape))
    g_o = self._attn_saved_gO.get(o_val.uid) if o_val is not None else None
    if o_val is not None and isinstance(g_o, ssa.Val) and isinstance(o_val.ty, TensorType):
      d_dim = o_val.ty.shape[-1]
      dd = ir.Var("sm_dd", Int64)
      d_red_s = ssa.Val(f"sm_dr_{p_val.name}", t)
      prod_e = _fop("mul", t, TensorGet(g_o, (*d_idx, dd)), TensorGet(o_val, (*d_idx, dd)))
      d_red = ssa.Reduce((d_dim,), (dd,), (_make_simple_fold("add", prod_e, t, z, "smd"),), [], (d_red_s,))
      self.bwd_body.append(ssa.Map(outer_shape, d_idx, [d_red], (d_val,), (d_red_s,)))
    else:
      dj = ir.Var("sm_dj", Int64)
      d_red_s = ssa.Val(f"sm_dr_{p_val.name}", t)
      prod_e = _fop("mul", t, TensorGet(g_p, (*d_idx, dj)), TensorGet(p_bwd, (*d_idx, dj)))
      d_red = ssa.Reduce((n_dim,), (dj,), (_make_simple_fold("add", prod_e, t, z, "smd"),), [], (d_red_s,))
      self.bwd_body.append(ssa.Map(outer_shape, d_idx, [d_red], (d_val,), (d_red_s,)))

    # Emit dS[*B, i, j] = P[*B, i, j] * (dP[*B, i, j] - D[*B, i])
    ds_idx = tuple(ir.Var(f"sm_si{k}", Int64) for k in range(len(s_val.ty.shape)))
    ds_val = ssa.Val(f"dS_{s_val.name}", s_val.ty)
    ds_expr = _fop(
      "mul",
      t,
      TensorGet(p_bwd, ds_idx),
      _fop("sub", t, TensorGet(g_p, ds_idx), TensorGet(d_val, ds_idx[:-1])),
    )
    self.bwd_body.append(ssa.Map(s_val.ty.shape, ds_idx, [], (ds_val,), (ds_expr,)))
    self._add_tensor_adj(s_val, ds_val)

  def _vjp_shift_invariant_cce(self, plan: tuple) -> None:
    """Emit pure 5-op SSA shift-invariant LSE / Cut Cross-Entropy VJP:
    ``dS[i, v] = g[i] * (select(v == tgt, ±1, 0) ∓ exp(S[i, v] - m[i]) / l[i])``."""
    (
      _m_stmt,
      out_stmt,
      s_val,
      m_val,
      l_val,
      out_val,
      l_red,
      cce_mode,
      t_idx_expr,
      extra_expr,
      extra_sign,
      keep_cond,
      keep_negated,
    ) = plan
    g_out = self.adj.get(out_val.uid)
    if g_out is None:
      return
    assert isinstance(s_val.ty, TensorType) and isinstance(g_out, ssa.Val)
    t = s_val.dtype
    z = _zero_const(t)
    one = _one_const(t)
    s_bwd = self._resolve_primal_val(s_val)

    ds_idx = tuple(ir.Var(f"cce_i{k}", Int64) for k in range(len(s_val.ty.shape)))
    row_idx = ds_idx[:-1]
    v_idx = ds_idx[-1]
    ds_body: list[ssa.Stmt] = []
    vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(out_stmt.indices, row_idx)}
    sm: dict[int, ir.Expr] = {}
    if t_idx_expr is not None:
      # Clone pure Const prefix statements computing t_idx (skip Check/Reduce)
      for bs in out_stmt.body:
        if isinstance(bs, ssa.Const):
          nv = ssa.Val(f"{bs.result.name}_cb", bs.result.ty)
          ds_body.append(ssa.Const(nv, subst_ssa_expr(bs.value, vm, sm)))
          sm[bs.result.uid] = nv
      t_idx_sub = subst_ssa_expr(t_idx_expr, vm, sm)
    else:
      t_idx_sub = None

    # Lift per-row masking `select(keep, g_out[i], 0)` out of the O(N*V) vocab loop into a compact O(N) Map
    # so `keep` is evaluated once per token and `dLogits` has clean `g_eff[i] * (p - 1_{v==tgt})` form.
    if keep_cond is not None:
      k_idx = tuple(ir.Var(f"cce_ki{k}", Int64) for k in range(len(out_stmt.shape)))
      k_vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(out_stmt.indices, k_idx)}
      k_sm: dict[int, ir.Expr] = {}
      k_body: list[ssa.Stmt] = []
      for bs in out_stmt.body:
        if isinstance(bs, ssa.Const):
          nv = ssa.Val(f"{bs.result.name}_km", bs.result.ty)
          k_body.append(ssa.Const(nv, subst_ssa_expr(bs.value, k_vm, k_sm)))
          k_sm[bs.result.uid] = nv
      keep_sub = subst_ssa_expr(keep_cond, k_vm, k_sm)
      raw_gi = TensorGet(g_out, k_idx)
      masked_gi = ops.select(keep_sub, z, raw_gi) if keep_negated else ops.select(keep_sub, raw_gi, z)
      g_eff_val = ssa.Val(f"g_eff_{out_val.name}", g_out.ty)
      self.bwd_body.append(ssa.Map(out_stmt.shape, k_idx, k_body, (g_eff_val,), (masked_gi,)))
      g_i: ir.Expr = TensorGet(g_eff_val, row_idx)
    else:
      g_i = TensorGet(g_out, row_idx)

    p_iv = _fop(
      "div",
      t,
      _fop("exp", t, _fop("sub", t, TensorGet(s_bwd, ds_idx), TensorGet(m_val, row_idx))),
      TensorGet(l_val, row_idx),
    )
    if cce_mode == "picked_minus_lse" and t_idx_sub is not None:
      ind = ops.select(ops.cmp("eq", v_idx, t_idx_sub), one, z)
      ds_e = _fop("mul", t, g_i, _fop("sub", t, ind, p_iv))
    elif cce_mode == "lse_minus_picked" and t_idx_sub is not None:
      ind = ops.select(ops.cmp("eq", v_idx, t_idx_sub), one, z)
      ds_e = _fop("mul", t, g_i, _fop("sub", t, p_iv, ind))
    else:
      ds_e = _fop("mul", t, g_i, p_iv)

    ds_val = ssa.Val(f"dLogits_{s_val.name}", s_val.ty)
    self.bwd_body.append(ssa.Map(s_val.ty.shape, ds_idx, ds_body, (ds_val,), (ds_e,)))
    self._add_tensor_adj(s_val, ds_val)

    # For split LSE +/- extra_term (e.g. lse - sum_k(H[i,k] * W[tgt[i],k])), differentiate the non-LSE part normally!
    if cce_mode == "lse_plus_extra" and extra_expr is not None:
      extra_body = [bs for bs in out_stmt.body if bs is not l_red]
      extra_val = ssa.Val(f"cce_ex_{out_val.name}", out_val.ty)
      extra_map = ssa.Map(
        shape=out_stmt.shape,
        indices=out_stmt.indices,
        body=extra_body,
        results=(extra_val,),
        yields=(extra_expr,),
        ordered=out_stmt.ordered,
        parallel=out_stmt.parallel,
        loc=out_stmt.loc,
      )
      if extra_sign < 0.0:
        g_neg = ssa.Val(f"g_neg_{out_val.name}", g_out.ty)
        n_idx = tuple(ir.Var(f"gn{k}", Int64) for k in range(len(out_stmt.shape)))
        self.bwd_body.append(ssa.Map(out_stmt.shape, n_idx, [], (g_neg,), (_fop("neg", t, TensorGet(g_out, n_idx)),)))
        self.adj[extra_val.uid] = g_neg
      else:
        self.adj[extra_val.uid] = g_out
      self._vjp_map(extra_map)

  # ---- Build complete VJP ssa.Function -------------------------------------

  def build(self) -> ssa.Function:
    # Clone the primal function cleanly so the input ssa.Function is untouched
    vm: dict[int, ir.Expr] = {}
    sm: dict[int, ir.Expr] = {}
    # Two-pass param clone: clone ir.Var and scalar ssa.Val shape/scalar params FIRST so
    # tensor ssa.Val TensorTypes declared before their shape params receive the cloned dims!
    for p in self.fn.params:
      if isinstance(p, ir.Var):
        vm[p.uid] = ir.Var(p.name, p.type)
      elif isinstance(p, ssa.Val) and p.is_scalar:
        sm[p.uid] = ssa.Val(p.name, p.ty)
    primal_params: list[ssa.Val | ir.Var | ir.ArrayParam] = []
    for p in self.fn.params:
      if isinstance(p, ir.Var):
        primal_params.append(vm[p.uid])  # type: ignore[arg-type]
      elif isinstance(p, ssa.Val):
        if p.is_scalar:
          primal_params.append(sm[p.uid])  # type: ignore[arg-type]
        else:
          nv_ssa = ssa.Val(p.name, _clone_ssa_ty(p.ty, vm, sm))
          sm[p.uid] = nv_ssa
          primal_params.append(nv_ssa)
      else:
        primal_params.append(p)

    cloned_body = _clone_ssa_block(self.fn.body, vm, sm)
    cloned_results = [subst_ssa_expr(r, vm, sm) if isinstance(r, ir.Expr) else r for r in self.fn.results]

    wrt_set = set(self.wrt_indices)
    active_uids: set[int] = {
      p.uid for i, p in enumerate(primal_params) if i in wrt_set and isinstance(p, ssa.Val) and _is_float_val(p)
    }
    self.non_wrt_param_uids = {
      p.uid for i, p in enumerate(primal_params) if i not in wrt_set and isinstance(p, ssa.Val)
    }

    # Forward activity propagation over cloned_body: any top-level ssa.Val that does not
    # transitively depend on any wrt parameter (e.g. Cast(int_dim, float32), 1.0/sqrt(head_dim),
    # or tensors built solely from non-wrt inputs) has identically zero derivative w.r.t. wrt,
    # so skip emitting dead adjoint reductions/scatters for it.
    for st in cloned_body:
      if isinstance(st, ssa.LiteralTensor):
        has_act = st.fill_value is not None and any(
          isinstance(n, ssa.Val) and n.uid in active_uids for n in walk_ssa_expr(st.fill_value)
        )
        if has_act and _is_float_val(st.result):
          active_uids.add(st.result.uid)
        else:
          self.non_wrt_param_uids.add(st.result.uid)
        continue
      reads_active = False
      for sub in walk_ssa_stmts([st]):
        for e in ssa_stmt_reads(sub):
          for n in walk_ssa_expr(e):
            if isinstance(n, ssa.Val) and n.uid in active_uids:
              reads_active = True
              break
          if reads_active:
            break
        if reads_active:
          break
      if reads_active:
        for sub in walk_ssa_stmts([st]):
          for dv in ssa_stmt_defs(sub):
            if _is_float_val(dv):
              active_uids.add(dv.uid)
          if isinstance(sub, (ssa.ForRange, ssa.While)):
            for c in sub.carries:
              if _is_float_val(c.iter_arg):
                active_uids.add(c.iter_arg.uid)
              if _is_float_val(c.result):
                active_uids.add(c.result.uid)
      else:
        for dv in ssa_stmt_defs(st):
          self.non_wrt_param_uids.add(dv.uid)

    self._active_uids = active_uids
    for p in primal_params:
      if isinstance(p, ssa.Val):
        self.val_by_uid[p.uid] = p
    for st in cloned_body:
      for sub in walk_ssa_stmts([st]):
        for v in ssa_stmt_defs(sub):
          self.val_by_uid[v.uid] = v

    cloned_dim_samples: dict[int, int] = {}
    for u, sv in self.fn.dim_samples.items():
      mv = vm.get(u) or sm.get(u)
      cloned_dim_samples[mv.uid if isinstance(mv, (ir.Var, ssa.Val)) else u] = sv
    cloned_dim_facts: dict[int, tuple] = {}
    for u, fv in self.fn.dim_facts.items():
      mv = vm.get(u) or sm.get(u)
      cloned_dim_facts[mv.uid if isinstance(mv, (ir.Var, ssa.Val)) else u] = fv

    cloned_fn = ssa.Function(
      name=self.fn.name,
      params=primal_params,
      body=cloned_body,
      results=cloned_results,
      dim_samples=cloned_dim_samples,
      dim_facts=cloned_dim_facts,
    )

    # Run general structural rematerialization policy (zero domain-specific matchers!)
    if self.explicit_remat_uids is not None:
      # Map original uids to cloned uids
      self.remat_set = {sm[u].uid if u in sm and isinstance(sm[u], ssa.Val) else u for u in self.explicit_remat_uids}
    elif self.rematerialize:
      self.remat_set = select_rematerializable_maps(cloned_fn, self.wrt_indices)
    else:
      self.remat_set = set()

    # Index pure ssa.Map definitions for rematerialization & collect proven dim equalities from Check(eq(a, b))
    for st in cloned_body:
      if isinstance(st, ssa.Map):
        for r in st.results:
          self.map_defs[r.uid] = st
      elif isinstance(st, ssa.Const):
        self._dim_const_defs[st.result.uid] = st.value
        if st.ir_var is not None:
          self._dim_const_defs[st.ir_var.uid] = st.value
      elif isinstance(st, ssa.Check) and isinstance(st.cond, ir.Prim) and st.cond.op == "eq" and len(st.cond.args) == 2:
        ca, cb = st.cond.args
        self._dim_union(ca, cb)
        # Cancel common trailing/leading factor in reshape size checks: eq(mul(a, c), mul(b, c)) => eq(a, b)
        ca_c, cb_c = self._dim_canon_expr(ca), self._dim_canon_expr(cb)
        if (
          isinstance(ca_c, ir.Prim)
          and ca_c.op == "mul"
          and len(ca_c.args) == 2
          and isinstance(cb_c, ir.Prim)
          and cb_c.op == "mul"
          and len(cb_c.args) == 2
        ):
          if self._dims_equal(ca_c.args[1], cb_c.args[1]):
            self._dim_union(ca_c.args[0], cb_c.args[0])
          elif self._dims_equal(ca_c.args[0], cb_c.args[0]):
            self._dim_union(ca_c.args[1], cb_c.args[1])

    # Unify duplicate scalar dim exports yielding the same expression inside ssa.CustomAD / ssa.Checkpoint
    for st in walk_ssa_stmts(cloned_body):
      if isinstance(st, ssa.CustomAD):
        yield_to_res: dict[int, ssa.Val] = {}
        for rv, ry in zip((*st.outputs, *st.residuals), (*st.primal_yields, *st.residual_yields)):
          if not rv.is_tensor and isinstance(ry, (ir.Var, ssa.Val)):
            prev_rv = yield_to_res.get(ry.uid)
            if prev_rv is None:
              yield_to_res[ry.uid] = rv
            else:
              self._dim_union(prev_rv, rv)
      elif isinstance(st, ssa.Checkpoint):
        yield_to_res_ck: dict[int, ssa.Val] = {}
        for rv, ry in zip(st.results, st.yields):
          if not rv.is_tensor and isinstance(ry, (ir.Var, ssa.Val)):
            prev_rv = yield_to_res_ck.get(ry.uid)
            if prev_rv is None:
              yield_to_res_ck[ry.uid] = rv
            else:
              self._dim_union(prev_rv, rv)

    # Forward section
    self.fwd_body = list(cloned_body)
    self._register_callsub_locs(self.fwd_body)

    # Detect shift-invariant Softmax/Attention and LSE/CCE subgraphs (100% pure 5-op SSA)
    self._init_shift_invariant_plans(cloned_body, cloned_results)

    # Create cotangent parameters for every output in cloned_results
    cot_params: list[ssa.Val] = []
    for idx_r, r in enumerate(cloned_results):
      if isinstance(r, ssa.Val):
        cp = ssa.Val(f"cot_{r.name}", r.ty)
        cot_params.append(cp)
        if self.unit_cotangent and not r.is_tensor and _is_float_val(r):
          self.unit_cot_uids.add(cp.uid)
        if _is_float_val(r):
          if r.is_tensor:
            self._add_tensor_adj(r, cp)
          else:
            self._add_scalar_adj(r, cp)
      elif isinstance(r, ir.Expr):
        ty = r.type
        assert isinstance(ty, ScalarType)
        cp = ssa.Val(f"cot_out{idx_r}", ty.strong)
        cot_params.append(cp)
        if self.unit_cotangent and is_float(r):
          self.unit_cot_uids.add(cp.uid)
        if is_float(r):
          self._backprop_top_level(self._resolve_expr_remat(r), cp)
      else:
        raise UnsupportedError(f"unsupported result type in ssa_vjp: {type(r).__name__}")

    # Reverse sweep over forward statements!
    for st in reversed(cloned_body):
      sid = id(st)
      if sid in self._skip_vjp_stmt_ids:
        continue
      if sid in self._attn_o_stmt_uids:
        o_uid = self._attn_o_stmt_uids[sid]
        self._attn_saved_gO[o_uid] = self.adj.get(o_uid)
      if sid in self._softmax_p_plans:
        self._vjp_shift_invariant_softmax(self._softmax_p_plans[sid])
        continue
      if sid in self._cce_out_plans:
        self._vjp_shift_invariant_cce(self._cce_out_plans[sid])
        continue
      self._vjp_stmt(st)

    # Forward any un-differentiated CallSub statements (top-level or nested inside If/ForRange/While/Checkpoint)
    # into self.out_subfunctions so every surviving CallSub points to a valid inert subfunction index.
    if self.out_subfunctions or any(
      isinstance(st, ssa.CallSub) for st in walk_ssa_stmts([*self.fwd_body, *self.bwd_body])
    ):
      self._remap_inert_callsubs(self.fwd_body)
      self._remap_inert_callsubs(self.bwd_body)

    # Collect gradient outputs for wrt parameters
    grad_results: list[ir.Expr] = []
    for idx in self.wrt_indices:
      p = primal_params[idx]
      assert isinstance(p, ssa.Val)
      g = self.adj.get(p.uid)
      if g is None:
        if p.is_tensor:
          assert isinstance(p.ty, TensorType)
          g = _emit_zero_tensor(self.bwd_body, p.ty, f"gz_{p.name}")
        else:
          g = _zero_const(p.dtype)
      grad_results.append(g)

    # Compute exact saved residuals across the forward -> backward boundary!
    fwd_param_uids = {p.uid for p in primal_params if isinstance(p, ssa.Val)}
    fwd_def_uids = {v.uid for st in self.fwd_body for sub in walk_ssa_stmts([st]) for v in ssa_stmt_defs(sub)}
    bwd_read_uids: set[int] = set()
    for st in self.bwd_body:
      for sub in walk_ssa_stmts([st]):
        for e in ssa_stmt_reads(sub):
          for n in walk_ssa_expr(e):
            if isinstance(n, ssa.Val):
              bwd_read_uids.add(n.uid)
    for gr in grad_results:
      for n in walk_ssa_expr(gr):
        if isinstance(n, ssa.Val):
          bwd_read_uids.add(n.uid)
    saved_intermediate_uids = fwd_def_uids & bwd_read_uids
    saved_residual_uids = (fwd_def_uids | fwd_param_uids) & bwd_read_uids

    # When return_primals=False, prune dead forward statements not read by backward!
    fwd_emitted = list(self.fwd_body)
    if not self.return_primals:
      live_fwd = set(saved_intermediate_uids)
      kept_fwd: list[ssa.Stmt] = []
      for st in reversed(self.fwd_body):
        defs = {v.uid for sub in walk_ssa_stmts([st]) for v in ssa_stmt_defs(sub)}
        if defs & live_fwd or isinstance(st, ssa.Check):
          kept_fwd.append(st)
          for sub in walk_ssa_stmts([st]):
            for e in ssa_stmt_reads(sub):
              for n in walk_ssa_expr(e):
                if isinstance(n, ssa.Val):
                  live_fwd.add(n.uid)
      fwd_emitted = list(reversed(kept_fwd))

    final_results: list[ssa.Val | ir.Expr | ir.ArrayResult] = (
      [*cloned_results, *grad_results] if self.return_primals else list(grad_results)
    )
    vjp_layouts: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...]]] = {}
    for orig_uid, (off_e, str_es) in self.fn.param_layouts.items():
      mapped = sm.get(orig_uid)
      if isinstance(mapped, ssa.Val):
        vjp_layouts[mapped.uid] = (
          subst_ssa_expr(off_e, vm, sm),
          tuple(subst_ssa_expr(se, vm, sm) for se in str_es),
        )

    vjp_fn = ssa.Function(
      name=self.name,
      params=[*primal_params, *cot_params],
      body=[*fwd_emitted, *self.bwd_body],
      results=final_results,
      loc=self.fn.loc,
      dim_facts=cloned_dim_facts,
      dim_samples=cloned_dim_samples,
      order_guards=list(self.fn.order_guards),
      dim_guards=set(self.fn.dim_guards),
      subfunctions=list(self.out_subfunctions) if self.out_subfunctions else list(self.fn.subfunctions),
      param_layouts=vjp_layouts,
    )

    # Map cloned uids back to original names for easy diagnostic/test inspection
    fwd_uid_to_val: dict[int, ssa.Val] = {}
    for p in primal_params:
      if isinstance(p, ssa.Val):
        fwd_uid_to_val[p.uid] = p
    for st in self.fwd_body:
      for sub in walk_ssa_stmts([st]):
        for v in ssa_stmt_defs(sub):
          fwd_uid_to_val[v.uid] = v

    vjp_fn._ssa_ad_meta = {
      "mode": "vjp",
      "n_fwd_stmts": len(fwd_emitted),
      "wrt_indices": list(self.wrt_indices),
      "n_primals": len(cloned_results) if self.return_primals else 0,
      "rematerialized_uids": set(self.remat_set),
      "rematerialized_names": {fwd_uid_to_val[u].name for u in self.remat_set if u in fwd_uid_to_val},
      "saved_intermediate_uids": set(saved_intermediate_uids),
      "saved_intermediate_names": {fwd_uid_to_val[u].name for u in saved_intermediate_uids if u in fwd_uid_to_val},
      "saved_residual_uids": set(saved_residual_uids),
      "saved_residual_names": {fwd_uid_to_val[u].name for u in saved_residual_uids if u in fwd_uid_to_val},
      "saved_intermediate_shapes": {
        fwd_uid_to_val[u].name: fwd_uid_to_val[u].ty.shape
        for u in saved_intermediate_uids
        if u in fwd_uid_to_val and isinstance(fwd_uid_to_val[u].ty, TensorType)
      },
      "saved_residual_shapes": {
        fwd_uid_to_val[u].name: fwd_uid_to_val[u].ty.shape
        for u in saved_residual_uids
        if u in fwd_uid_to_val and isinstance(fwd_uid_to_val[u].ty, TensorType)
      },
      "saved_residual_dtypes": {
        fwd_uid_to_val[u].name: fwd_uid_to_val[u].ty.dtype
        for u in saved_residual_uids
        if u in fwd_uid_to_val and isinstance(fwd_uid_to_val[u].ty, TensorType)
      },
      "recur_checkpoints": dict(self.recur_checkpoints),
    }
    return vjp_fn


def ssa_vjp(
  ssa_fn: ssa.Function,
  wrt: Sequence[int | ssa.Val] | None = None,
  *,
  rematerialize: bool = True,
  remat_uids: set[int] | None = None,
  return_primals: bool = True,
  name: str | None = None,
  unit_cotangent: bool = False,
) -> ssa.Function:
  """Structural reverse-mode AD (VJP) directly on a 5-op :class:`~parakeet.ssa.ir.Function`
  with general size-based rematerialization (zero domain-specific matchers).

  Parameters
  ----------
  ssa_fn:
    Input 5-op SSA function (direct or emitted via :class:`~parakeet.frontend.ssa_emit.DirectSSAEmitter`).
  wrt:
    Parameter indices or ``ssa.Val`` parameters to differentiate with respect to.
    Defaults to all float-typed ``ssa.Val`` parameters.
  rematerialize:
    When ``True`` (default), runs :func:`select_rematerializable_maps` so
    dominating pure ``ssa.Map`` tensors (e.g. ``S: (M, N)``) are rematerialized
    in the backward pass instead of saved as residuals.
  remat_uids:
    Optional explicit override set of ``ssa.Val.uid``s to rematerialize.
  return_primals:
    When ``True`` (default), returns ``[*primal_results, *grad_results]``;
    when ``False``, returns only ``[*grad_results]`` (pruning dead forward ops).
  name:
    Optional name for the returned VJP ``ssa.Function``.

  Returns
  -------
  ssa.Function
    Function with parameters ``[*primal_params, *cotangent_params]`` returning
    ``[*primal_results, *grad_results]`` (or ``[*grad_results]``).
  """
  fn = _normalize_ssa_for_ad(ssa_fn)
  wrt_indices = _resolve_wrt(fn, wrt)
  return _VJPBuilder(
    fn,
    wrt_indices,
    rematerialize=rematerialize,
    remat_uids=remat_uids,
    return_primals=return_primals,
    name=name or f"{fn.name}_vjp",
    unit_cotangent=unit_cotangent,
  ).build()


# ---------------------------------------------------------------------------
# Higher-Order AD: ssa_hvp = JVP-over-VJP
# ---------------------------------------------------------------------------


def ssa_hvp(
  ssa_fn: ssa.Function,
  wrt: Sequence[int | ssa.Val] | None = None,
  *,
  rematerialize: bool = True,
  name: str | None = None,
) -> ssa.Function:
  """Higher-order Hessian-vector product via forward-over-reverse composition
  (``ssa_jvp(ssa_vjp(ssa_fn, return_primals=False), wrt=wrt)``).

  Parameters
  ----------
  ssa_fn:
    Input 5-op SSA function.
  wrt:
    Parameter indices or ``ssa.Val`` parameters to differentiate twice with respect to.
    Defaults to all float-typed ``ssa.Val`` parameters.
  rematerialize:
    Whether to apply general rematerialization in the inner ``ssa_vjp``.
  name:
    Optional name for the returned HVP ``ssa.Function``.

  Returns
  -------
  ssa.Function
    Function with parameters ``[*primal_params, *cotangent_params, *tangent_params]``
    returning ``[*grads, *hvps]`` (for scalar ``f(x)``, pass ``cot = 1.0``).
  """
  fn = _normalize_ssa_for_ad(ssa_fn)
  wrt_indices = _resolve_wrt(fn, wrt)
  vjp_fn = ssa_vjp(
    fn,
    wrt=wrt_indices,
    rematerialize=rematerialize,
    return_primals=False,
    name=f"{fn.name}_vjp_for_hvp",
  )
  # Differentiate vjp_fn w.r.t. the same primal wrt_indices (holding cotangent params constant)
  hvp_fn = ssa_jvp(vjp_fn, wrt=wrt_indices, name=name or f"{fn.name}_hvp")
  hvp_fn._ssa_ad_meta = {
    "mode": "hvp",
    "wrt_indices": list(wrt_indices),
    "vjp_meta": getattr(vjp_fn, "_ssa_ad_meta", {}),
  }
  return hvp_fn


__all__ = [
  "make_online_lse_fold",
  "select_rematerializable_maps",
  "ssa_hvp",
  "ssa_jvp",
  "ssa_vjp",
]
