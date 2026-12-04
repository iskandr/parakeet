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


def _emit_const(block: list[ssa.Stmt], expr: ir.Expr, name: str = "t") -> ssa.Val:
  if isinstance(expr, ssa.Val) and expr.is_scalar:
    return expr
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


def _is_online_lse_fold(fold: ir.Fold) -> bool:
  """Detect an ``online_lse`` fold either by explicit tag or structurally."""
  if fold.op == "online_lse" and len(fold.carries) == 1:
    return True
  if len(fold.carries) != 1:
    return False
  c = fold.carries[0]
  # Check primary combiner is max(a, b) (possibly via Assign in fold.combine)
  local_assigns = {st.var.uid: st.value for st in fold.combine if isinstance(st, ir.Assign)}

  def _resolve(e: ir.Expr) -> ir.Expr:
    seen: set[int] = set()
    while isinstance(e, ir.Var) and e.uid in local_assigns and e.uid not in seen:
      seen.add(e.uid)
      e = local_assigns[e.uid]
    return e

  prim_comb = _resolve(fold.combined)
  is_max = (
    isinstance(prim_comb, ir.Prim)
    and prim_comb.op == "max"
    and len(prim_comb.args) == 2
    and {getattr(prim_comb.args[0], "uid", -1), getattr(prim_comb.args[1], "uid", -1)} == {fold.a.uid, fold.b.uid}
  )
  if not is_max:
    return False
  # Check carry combiner uses exp(...) and mentions c.a and c.b
  has_exp = False
  mentions_ca = False
  mentions_cb = False

  def _scan(e: ir.Expr) -> None:
    nonlocal has_exp, mentions_ca, mentions_cb
    for node in walk_ssa_expr(e):
      if isinstance(node, ir.Prim) and node.op == "exp":
        has_exp = True
      elif isinstance(node, ir.Var):
        if node.uid == c.a.uid:
          mentions_ca = True
        elif node.uid == c.b.uid:
          mentions_cb = True
        elif node.uid in local_assigns:
          _scan(local_assigns[node.uid])

  _scan(c.combined)
  return has_exp and mentions_ca and mentions_cb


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


def _clone_legacy_stmt(s: ir.Stmt, vm: dict[int, ir.Expr], sm: dict[int, ir.Expr]) -> ir.Stmt:
  if isinstance(s, ir.Assign):
    nv = ir.Var(s.var.name, s.var.type)
    rhs = subst_ssa_expr(s.value, vm, sm)
    vm[s.var.uid] = nv
    return ir.Assign(nv, rhs)
  if isinstance(s, ir.If):
    cond = subst_ssa_expr(s.cond, vm, sm)
    t_vm, e_vm = dict(vm), dict(vm)
    tb = [_clone_legacy_stmt(st, t_vm, sm) for st in s.then]
    eb = [_clone_legacy_stmt(st, e_vm, sm) for st in s.orelse]
    return ir.If(cond, tb, eb)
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
    return ssa.Const(_fresh_val(s.result), val)

  if isinstance(s, ssa.LiteralTensor):
    fv = None if s.fill_value is None else subst_ssa_expr(s.fill_value, vm, sm)
    return ssa.LiteralTensor(_fresh_val(s.result), fill_value=fv, zero=s.zero, stack=s.stack)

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

  raise UnsupportedError(f"SSA autodiff does not support cloning {type(s).__name__}")


def _clone_ssa_block(
  block: list[ssa.Stmt],
  vm: dict[int, ir.Expr],
  sm: dict[int, ir.Expr],
  suffix: str = "",
) -> list[ssa.Stmt]:
  return [_clone_ssa_stmt(st, vm, sm, suffix=suffix) for st in block]


# ---------------------------------------------------------------------------
# Normalize lifted ssa.Function (from lift_ir_to_ssa) into pure value-level SSA
# ---------------------------------------------------------------------------


def _normalize_ssa_for_ad(fn: ssa.Function) -> ssa.Function:
  """Convert a bridged ``ssa.Function`` (from ``lift_ir_to_ssa``) into a pure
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

  if var_to_ssa:
    body = _clone_ssa_block(body, var_to_ssa, {})

  new_results: list[ssa.Val | ir.Expr | ir.ArrayResult] = []
  for r in fn.results:
    if isinstance(r, ir.ArrayResult):
      if isinstance(r.buf, ssa.Val):
        new_results.append(r.buf)
      elif isinstance(r.buf, ir.Var) and r.buf.uid in buf_to_ssa:
        new_results.append(buf_to_ssa[r.buf.uid])
      else:
        raise UnsupportedError(f"cannot normalize ArrayResult {r!r} for SSA autodiff")
    elif isinstance(r, ir.Expr):
      new_results.append(subst_ssa_expr(r, var_to_ssa, {}))
    else:
      new_results.append(r)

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
  """Reverse-mode scalar backpropagation of SSA expression ``root`` from ``seed``."""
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

  stack: list[tuple[ir.Expr, ir.Expr]] = [(root, seed)]
  while stack:
    e, adj = stack.pop()
    if isinstance(e, (ir.Const, ir.Null)) or not is_float(e):
      continue
    if isinstance(e, ssa.Val):
      on_ssa(e, _cast_scalar(adj, e.dtype))
    elif isinstance(e, TensorGet):
      on_get(e, _cast_scalar(adj, e.tensor.dtype))
    elif isinstance(e, ir.Var):
      on_var(e, _cast_scalar(adj, e.type))
    elif isinstance(e, ir.Cast):
      if is_float(e.arg):
        stack.append((e.arg, _cast_scalar(adj, e.arg.type)))
    elif isinstance(e, ir.Prim):
      t = e.type
      assert isinstance(t, ScalarType)
      if e.op in _FLAT_OPS:
        continue
      if e.op == "select":
        c, a, b = e.args
        z = ir.Const(0.0, t)
        adj_v = _emit_const(block, _cast_scalar(adj, t), "adj")
        stack.append((a, ops.select(c, adj_v, z)))
        stack.append((b, ops.select(c, z, adj_v)))
        continue
      if e.op in ("min", "max"):
        a, b = e.args
        first = ops.cmp("le" if e.op == "min" else "ge", a, b)
        z = ir.Const(0.0, t)
        adj_v = _emit_const(block, _cast_scalar(adj, t), "adj")
        stack.append((a, ops.select(first, adj_v, z)))
        stack.append((b, ops.select(first, z, adj_v)))
        continue
      r = eval_once(e) if e.op in _USES_RESULT else e
      parts = _ssa_partials(e, r)
      singular = e.op in _SINGULAR_PARTIAL_OPS
      if sum(1 for p in parts if p is not None) > 1:
        adj = _emit_const(block, _cast_scalar(adj, t), "adj")
      for arg, p in zip(e.args, parts):
        if p is None or not is_float(arg) or isinstance(arg, ir.Const):
          continue
        contrib = _guarded_mul(adj, p, t, singular)
        stack.append((arg, _cast_scalar(contrib, arg.type)))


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

  # Map ssa.Val.uid -> defining top-level ssa.Map (if pure)
  remat_uids: set[int] = set()
  effective_producers: dict[int, list[ssa.Val]] = {}

  for s in fn.body:
    if not isinstance(s, ssa.Map) or not _is_pure_map_for_remat(s):
      continue
    direct_prods = _collect_external_tensor_reads(s)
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

      t_axes = _axis_multiset(t_shape)
      if sum(t_axes.values()) < 2:
        # 1D compact summary tensor (e.g. m: (M,), l: (M,)) -> save as residual!
        continue
      covered_by_single_producer = any(
        isinstance(p.ty, TensorType) and _multiset_covers(_axis_multiset(p.ty.shape), t_axes) for p in eff_prods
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

    raise UnsupportedError(f"ssa_jvp does not support {type(s).__name__}")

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
          if dt_then_t is None:
            dt_then_t = _emit_zero_tensor(then_out, p.result.ty, f"dz_{p.result.name}")
          if dt_else_t is None:
            dt_else_t = _emit_zero_tensor(else_out, p.result.ty, f"dz_{p.result.name}")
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

    def _push_ir_expr(expr: ir.Expr) -> ir.Expr | None:
      tmp_blk: list[ssa.Stmt] = []
      res = self._push_expr(expr, tmp_blk)
      for st in tmp_blk:
        assert isinstance(st, ssa.Const)
        nv = ir.Var(st.result.name, st.result.dtype)
        rhs = subst_ssa_expr(st.value, ssa_map=ssa_to_var)
        comb_stmts.append(ir.Assign(nv, rhs))
        ssa_to_var[st.result.uid] = nv
      if res is not None:
        res = subst_ssa_expr(res, ssa_map=ssa_to_var)
      return res

    for st in f_clone.combine:
      comb_stmts.append(st)
      if isinstance(st, ir.Assign) and is_float(st.var):
        dt = _push_ir_expr(st.value)
        if dt is not None:
          dv = ir.Var(f"d_{st.var.name}", st.var.type)
          comb_stmts.append(ir.Assign(dv, _cast_scalar(dt, st.var.type)))
          self.tang_var[st.var.uid] = dv

    extra_carries: list[ir.Carry] = []
    extra_results: list[ssa.Val] = []
    for k in float_fields:
      rv, _, _, val_e, comb_e, init_e = all_fields[k]
      t = rv.dtype
      dval = self._push_expr(val_e, jbody)
      dcomb = _push_ir_expr(comb_e)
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

    for init_t, u, res_t in zip(s.init_tensors, s.updates, s.result_tensors):
      if not _is_float_val(res_t):
        continue
      op_name = u.op
      if op_name == "fold" and u.fold is not None and u.fold.op is not None:
        op_name = u.fold.op
      if op_name not in ("add", "assign"):
        raise UnsupportedError(f"ssa_jvp does not support ssa.Scatter op {op_name!r}")
      d_init = saved_ssa.get(init_t.uid)
      u_val_c = subst_ssa_expr(u.value, vm, sm)
      d_val = self._push_expr(u_val_c, jbody)
      if d_init is None and d_val is None:
        continue
      assert isinstance(init_t.ty, TensorType) and isinstance(res_t.ty, TensorType)
      if d_init is None:
        d_init = _emit_zero_tensor(out, init_t.ty, f"dz_{init_t.name}")
      d_val_e = _cast_scalar(d_val, res_t.dtype) if d_val is not None else _zero_const(res_t.dtype)
      d_res = ssa.Val(f"d_{res_t.name}", res_t.ty)
      d_inits.append(d_init)
      d_updates.append(ssa.ScatterUpdate(d_val_e, op_name))
      d_results.append(d_res)
      res_pairs.append((res_t, d_res))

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

  def build(self) -> ssa.Function:
    # Clone the primal function body so original ssa.Function is never mutated
    vm: dict[int, ir.Expr] = {}
    sm: dict[int, ir.Expr] = {}
    primal_params: list[ssa.Val | ir.Var | ir.ArrayParam] = []
    for p in self.fn.params:
      if isinstance(p, ir.Var):
        nv = ir.Var(p.name, p.type)
        vm[p.uid] = nv
        primal_params.append(nv)
      elif isinstance(p, ssa.Val):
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
      subfunctions=list(self.fn.subfunctions),
    )
    jvp_fn._ssa_ad_meta = {
      "mode": "jvp",
      "wrt_indices": list(self.wrt_indices),
      "n_primals": len(cloned_results),
    }
    return jvp_fn


def _normalize_scan_recur(s: ssa.Recur) -> ssa.Recur:
  """Normalize a 1D ``ssa.Recur`` with ``scan_fold`` into explicit ``predecessors`` + ``next_vals``."""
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
  for st in f.combine:
    if isinstance(st, ir.Assign):
      nv = ssa.Val(st.var.name, st.var.type.strong)
      step_body.append(ssa.Const(nv, subst_ssa_expr(st.value, bvm)))
      bvm[st.var.uid] = nv
    else:
      raise UnsupportedError(f"unsupported statement in scan_fold.combine: {type(st).__name__}")
  next_vals = (
    subst_ssa_expr(f.combined, bvm),
    *(subst_ssa_expr(c.combined, bvm) for c in f.carries),
  )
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
    Input 5-op SSA function (direct or lifted via :func:`~parakeet.ssa.lift.lift_ir_to_ssa`).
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
  ) -> None:
    self.fn = fn
    self.wrt_indices = wrt_indices
    self.rematerialize = rematerialize
    self.explicit_remat_uids = remat_uids
    self.return_primals = return_primals
    self.name = name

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
    if not _is_float_val(target):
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
    if not _is_float_val(target):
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

  def _emit_domain_pullback(
    self,
    domain_shape: tuple[ir.Expr, ...],
    domain_indices: tuple[ir.Var, ...],
    local_stmts: list[ssa.Stmt],
    pb: _DomainPullback,
    where: ir.Expr | None = None,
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

    # Group tensor contributions by (orig_target.uid, exact coords structural key)
    grouped_tensors: list[tuple[ssa.Val, tuple[ir.Expr, ...], list[ir.Expr]]] = []
    group_map: dict[tuple, int] = {}
    for raw_tgt, coords, dval in pb.tensor_contribs:
      tgt = self.remat_to_orig.get(raw_tgt.uid, raw_tgt)
      if not _is_float_val(tgt):
        continue
      key = (tgt.uid, tuple(_dim_key(c) for c in coords))
      pos = group_map.get(key)
      if pos is None:
        group_map[key] = len(grouped_tensors)
        grouped_tensors.append((tgt, coords, [dval]))
      else:
        grouped_tensors[pos][2].append(dval)

    for tgt, coords, dvals in grouped_tensors:
      assert isinstance(tgt.ty, TensorType)
      t = tgt.dtype
      summed_dval = dvals[0]
      for dv in dvals[1:]:
        summed_dval = _fop("add", t, summed_dval, dv)

      # Check Rule 1: are all coords distinct ir.Vars in domain_indices with matching shape?
      can_rule1 = len(coords) == tgt.ty.ndim
      used_axes: list[int] = []
      if can_rule1:
        seen_ax: set[int] = set()
        for ax, c in enumerate(coords):
          if isinstance(c, ir.Var) and c.uid in idx_pos and idx_pos[c.uid] not in seen_ax:
            d_ax = idx_pos[c.uid]
            if _same_dim(domain_shape[d_ax], tgt.ty.shape[ax]):
              seen_ax.add(d_ax)
              used_axes.append(d_ax)
            else:
              can_rule1 = False
              break
          else:
            can_rule1 = False
            break

      if can_rule1:
        free_axes = [k for k in range(len(domain_indices)) if k not in used_axes]
        vm: dict[int, ir.Expr] = {}
        sm: dict[int, ir.Expr] = {}
        out_idx = tuple(ir.Var(f"bi{k}", Int64) for k in range(len(used_axes)))
        for ax_pos, nv in zip(used_axes, out_idx):
          vm[domain_indices[ax_pos].uid] = nv

        if not free_axes:
          # Bijective identity or axis transpose -> pure ssa.Map!
          cloned_local = _clone_ssa_block(local_stmts, vm, sm, suffix="_bm")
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
          cloned_local = _clone_ssa_block(local_stmts, vm, sm, suffix="_br")
          val_e = _cast_scalar(subst_ssa_expr(summed_dval, vm, sm), t)
          w_e = None if where is None else subst_ssa_expr(where, vm, sm)
          fold = _make_simple_fold("add", val_e, t, _zero_const(t), "badd")
          red_out = ssa.Val(f"gr_{tgt.name}", t)
          red_stmt = ssa.Reduce(free_shape, free_idx, (fold,), cloned_local, (red_out,), where=w_e, parallel=False)
          res_v = ssa.Val(f"g_{tgt.name}", tgt.ty)
          self.bwd_body.append(ssa.Map(tgt.ty.shape, out_idx, [red_stmt], (res_v,), (red_out,)))
          self._add_tensor_adj(tgt, res_v)
      else:
        # Rule 2: General / repeated gather / partial slice / indirect / diagonal -> ssa.Scatter(add)!
        vm = {}
        sm = {}
        sc_idx = tuple(ir.Var(f"si{k}", Int64) for k in range(len(domain_indices)))
        for ov, nv in zip(domain_indices, sc_idx):
          vm[ov.uid] = nv
        cloned_local = _clone_ssa_block(local_stmts, vm, sm, suffix="_bs")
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
      if not _is_float_val(sv):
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
      cloned_local = _clone_ssa_block(local_stmts, vm, sm, suffix="_bsr")
      val_e = _cast_scalar(subst_ssa_expr(summed, vm, sm), t)
      w_e = None if where is None else subst_ssa_expr(where, vm, sm)
      fold = _make_simple_fold("add", val_e, t, _zero_const(t), "bsadd")
      red_v = ssa.Val(f"gs_{sv.name}", t)
      self.bwd_body.append(ssa.Reduce(domain_shape, r_idx, (fold,), cloned_local, (red_v,), where=w_e, parallel=True))
      self._add_scalar_adj(sv, red_v)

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
          mv = ssa.Val(f"lt_if_{tgt.name}", t)
          bwd_phis.append(ssa.Phi(mv, t_e, e_e))
          outer_tensor_updates.append((tgt, coords, mv))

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
      if not _is_float_val(tgt):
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
      init_b = self._ensure_tensor_adj(s.base)
      out_b = ssa.Val(f"g_{s.base.name}", s.base.ty)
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
      self.adj[s.base.uid] = out_b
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

    raise UnsupportedError(f"ssa_vjp does not support {type(s).__name__}")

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

      # Seed cotangents from active ssa.Phi outputs into this branch's incoming values
      for p, adj_p in active_phis:
        raw_val = p.then_val if is_then else p.else_val
        branch_val = subst_ssa_expr(raw_val, {}, sm)
        if p.result.is_tensor:
          assert isinstance(branch_val, ssa.Val) and isinstance(adj_p, ssa.Val)
          self._add_tensor_adj(branch_val, adj_p)
        else:
          self._backprop_top_level(self._resolve_expr_remat(branch_val), adj_p)

      # Traverse branch statements in reverse under the branch condition
      for st in reversed(cloned_branch):
        self._vjp_stmt(st)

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
    candidate_uids = [u for u in dict.fromkeys([*then_adj.keys(), *else_adj.keys()]) if u not in local_uids]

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
        backprop_ssa(y_c, TensorGet(dr, idx), local_out, _on_ssa, lambda v, a: None, _on_get)

      self._backprop_local_stmts(cloned_body, local_adj, local_out, pb, internal_uids)
      self._emit_domain_pullback(s.shape, idx, local_out, pb)
      return

    # General path: ssa.Map body contains one or more nested ssa.Reduce ops!
    # E.g.:
    #   S = Map((M,N), (i,j) -> Reduce((D,), add, k -> Q[i,k]*K[j,k]) * scale)
    #   m,l = Map((M,), i -> Reduce((N,), online_lse, j -> S[i,j]))
    #   O = Map((M,D), (i,d) -> Reduce((N,), add, j -> exp(S[i,j]-m[i])/l[i] * V[j,d]))
    #
    # Build a mapping from inner local ssa.Val -> outer tensor expr (if directly yielded)
    direct_yield_map: dict[int, ssa.Val] = {}
    for r, y in zip(s.results, s.yields):
      if isinstance(y, ssa.Val):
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
    post_stmts = s.body[last_red_pos + 1 :]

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

    # Pre-reduce scalar stmts (cloned into probe)
    pre_stmts = s.body[: red_indices[0]]
    cloned_pre = _clone_ssa_block(pre_stmts, probe_vm, probe_sm, suffix="_mpre")
    cloned_post = _clone_ssa_block(post_stmts, probe_vm, probe_sm, suffix="_mpost")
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
        backprop_ssa(y_c, TensorGet(dr, idx), post_local_out, _on_post_ssa, lambda v, a: None, _on_post_get)

    self._backprop_local_stmts(cloned_post, post_local_adj, post_local_out, post_pb, all_local_uids)

    # Check if any marker (non-yielded reduce output) is READ in post_local_out / post_local_adj,
    # OR if any nested reduce is non-add and non-yielded.
    markers_read: set[int] = set()
    for st in post_local_out:
      for e in ssa_stmt_reads(st):
        for n in walk_ssa_expr(e):
          if isinstance(n, ssa.Val) and n.uid in red_markers:
            markers_read.add(red_markers[n.uid].uid)
    for adj_e in post_local_adj.values():
      for n in walk_ssa_expr(adj_e):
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

    def _subst_mk_stmts(stmts_in: list[ssa.Stmt]) -> list[ssa.Stmt]:
      if not mk_subst:
        return stmts_in
      return _clone_ssa_block(stmts_in, {}, dict(mk_subst))

    # Emit post-reduce outer contributions (if any outer tensor/scalar was used after the reduce)
    if post_pb.tensor_contribs or post_pb.scalar_contribs:
      full_post_local = [*cloned_pre, *_subst_mk_stmts(post_local_out)]
      # Update post_pb expressions with mk_subst if needed
      if mk_subst:
        post_pb.tensor_contribs = [
          (t, tuple(subst_ssa_expr(c, ssa_map=mk_subst) for c in cs), subst_ssa_expr(dv, ssa_map=mk_subst))
          for t, cs, dv in post_pb.tensor_contribs
        ]
        post_pb.scalar_contribs = {
          u: (sv, [subst_ssa_expr(dv, ssa_map=mk_subst) for dv in dvs])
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
      outer_pre_stmts: list[ssa.Stmt] = list(cloned_pre)
      if needs_post_stmts:
        # Clone post_local_out with mk_subst applied so d_red_outs ssa.Val references are defined!
        post_sm_local: dict[int, ir.Expr] = dict(mk_subst)
        for pst in post_local_out:
          outer_pre_stmts.append(_clone_ssa_stmt(pst, {}, post_sm_local))
        d_red_outs = [None if d is None else subst_ssa_expr(d, ssa_map=post_sm_local) for d in d_red_outs]

      # Remap red_st's reads from s.indices -> idx and rematerialized tensors!
      red_vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, idx)}
      red_sm: dict[int, ir.Expr] = dict(remat_sm)
      # Also map any pre-reduce local ssa.Val to its cloned_pre counterpart
      for orig_st, cl_st in zip(pre_stmts, cloned_pre):
        for ov, nv in zip(ssa_stmt_defs(orig_st), ssa_stmt_defs(cl_st)):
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
      pre_out = [*cloned_pre, *_subst_mk_stmts(post_local_out)]
      self._backprop_local_stmts(cloned_pre, post_local_adj, pre_out, pre_pb, all_local_uids)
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
        if outer_shape:
          raise UnsupportedError("general custom Fold+Carry VJP nested inside ssa.Map is not yet supported")
        self._vjp_reduce_general_via_recur(s, f, d_p, d_cs, remat_sm)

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
    self._emit_domain_pullback(comb_shape, comb_indices, local_out, pb, where=where_c)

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
      red_cnt = ssa.Reduce(
        s.shape, c_idx, (_make_simple_fold("add", hit_c, t, init_cnt, "ties"),), cbody, (cnt_s,), where=cwhere, pre=cpre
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
      red_p = ssa.Reduce(
        s.shape,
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
      red_cnt = ssa.Reduce(
        s.shape, c_idx, (_make_simple_fold("add", hit_c, t, z, "lties"),), cbody, (cnt_s,), where=cwhere, pre=cpre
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
    remat_sm: dict[int, ir.Expr],
  ) -> None:
    """Exact VJP for arbitrary custom ``ir.Fold`` + ``Carry`` (e.g. Welford) via 1D ``ssa.Recur``."""
    if len(s.shape) != 1:
      raise UnsupportedError("general custom Fold+Carry VJP currently supports 1D reductions")
    n_expr = s.shape[0]
    i_var = ir.Var("gr_i", Int64)
    vm: dict[int, ir.Expr] = {s.indices[0].uid: i_var}
    sm: dict[int, ir.Expr] = dict(remat_sm)
    fields: list[ScalarType] = [f.a.type.strong, *(c.a.type.strong for c in f.carries)]
    preds = tuple(ir.Var(f"gr_p{k}", ft) for k, ft in enumerate(fields))
    inits = tuple(
      subst_ssa_expr(ie, ssa_map=remat_sm) if ie is not None else _zero_const(ft)
      for ie, ft in zip((f.init, *(c.init for c in f.carries)), fields)
    )
    step_body = _clone_ssa_block(s.pre, vm, sm, suffix="_gr")
    step_body.extend(_clone_ssa_block(s.body, vm, sm, suffix="_gr"))
    # Map fold.a / carries.a -> preds, fold.b / carries.b -> step values
    cvm = dict(vm)
    cvm[f.a.uid] = preds[0]
    cvm[f.b.uid] = subst_ssa_expr(f.value, vm, sm)
    for k, c in enumerate(f.carries):
      cvm[c.a.uid] = preds[k + 1]
      cvm[c.b.uid] = subst_ssa_expr(c.value, vm, sm)
    for st in f.combine:
      if isinstance(st, ir.Assign):
        nv = ssa.Val(st.var.name, st.var.type.strong)
        step_body.append(ssa.Const(nv, subst_ssa_expr(st.value, cvm, sm)))
        cvm[st.var.uid] = nv
      else:
        raise UnsupportedError(f"unsupported combine stmt in general Fold VJP: {type(st).__name__}")
    raw_next = (
      subst_ssa_expr(f.combined, cvm, sm),
      *(subst_ssa_expr(c.combined, cvm, sm) for c in f.carries),
    )
    if s.where is not None:
      w_e = subst_ssa_expr(s.where, vm, sm)
      next_vals = tuple(ops.select(w_e, nv, pv) for nv, pv in zip(raw_next, preds))
    else:
      next_vals = raw_next

    # Run forward grid ssa.Recur and differentiate it using our exact ssa.Recur VJP!
    grid_res = tuple(ssa.Val(f"gr_h{k}", TensorType(ft, (n_expr,))) for k, ft in enumerate(fields))
    synth_recur = ssa.Recur(
      shape=(n_expr,),
      indices=(i_var,),
      offsets=((-1,),),
      fields=tuple(fields),
      init_regions=(RecurInitRegion(inits),),
      step_body=step_body,
      results=grid_res,
      predecessors=(preds,),
      next_vals=next_vals,
      initial=inits,
    )
    self.bwd_body.append(synth_recur)
    # Seed cotangents at final element (n_expr - 1)
    all_d = (d_p, *d_cs)
    for gr, dg, ft in zip(grid_res, all_d, fields):
      if dg is not None and ft.kind == "f":
        ti = ir.Var("gr_ti", Int64)
        seed_t = ssa.Val(f"g_{gr.name}", TensorType(ft, (n_expr,)))
        self.bwd_body.append(
          ssa.Map(
            (n_expr,),
            (ti,),
            [],
            (seed_t,),
            (ops.select(ops.cmp("eq", ti, ops.isub(n_expr, ops.ONE)), _cast_scalar(dg, ft), _zero_const(ft)),),
          )
        )
        self.adj[gr.uid] = seed_t
    self._vjp_recur(synth_recur)

  # ---- VJP of ssa.Recur (Reversed Offset Cone + O(sqrt(span)) Policy) ------

  def _vjp_recur(self, s: ssa.Recur) -> None:
    """Reverse-mode AD of ``ssa.Recur`` using a genuine reversed-cone ``ssa.Recur``
    with ``offsets = (-delta for delta in offsets)`` and ``normal = (-n for n in normal)``."""
    if s.scan_fold is not None:
      s = _normalize_scan_recur(s)

    if not any(r.uid in self.adj and _is_float_val(r) for r in s.results):
      return

    rank = len(s.shape)
    k_fields = len(s.fields)
    n_offs = len(s.offsets)
    normal = s.normal if s.normal is not None else tuple(1 for _ in range(rank))
    rev_offsets = tuple(tuple(-d for d in delta) for delta in s.offsets)
    rev_normal = tuple(-n for n in normal)
    lags = tuple(-sum(a * b for a, b in zip(normal, delta)) for delta in s.offsets)
    max_lag = max(lags)
    const_dims = [_const_int(d) for d in s.shape]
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
        bv = subst_ssa_expr(reg.values[f_idx], {}, remat_sm)
        ev = _emit_const(else_b, _cast_scalar(bv, ft), f"fpb_{p}_{f_idx}")
        phis.append(ssa.Phi(pv, tv, ev))
        p_vals.append(pv)
      rev_step_body.append(ssa.If(in_b_val, then_b, else_b, tuple(phis)))
      fwd_pred_ssa.append(p_vals)

    # (b) Compute incoming cotangent lambda_f(c) = dOut_f(c) + sum_p rev_preds[p][K + p*K + f]
    #     (for scalar-returning forward recur, final corner is (shape[ax]-1 if normal[ax]>=0 else 0))
    corner_cond: ir.Expr = ir.Const(True, Bool)
    for coord, dim, w in zip(r_idx, s.shape, normal):
      target_c = ops.ZERO if w < 0 else ops.isub(dim, ops.ONE)
      corner_cond = ops.land(corner_cond, ops.cmp("eq", coord, target_c))

    lam_vals: list[ssa.Val] = []
    for f_idx in range(k_fields):
      ft = s.fields[f_idx]
      if ft.kind != "f":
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
      if s.fields[f_idx].kind != "f":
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
        msg_e = local_adj.get(pv.uid, _zero_const(ft))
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
        bv = subst_ssa_expr(reg.values[f_idx], {}, remat_sm)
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
      if s.fields[f_idx].kind != "f":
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
        if ft.kind != "f":
          continue
        msg_t = rev_results[k_fields + p * k_fields + f_idx]
        d_bnd = ops.select(not_inb, TensorGet(msg_t, p_idx), _zero_const(ft))
        bv = subst_ssa_expr(reg.values[f_idx], {}, reg_sm)
        backprop_ssa(bv, d_bnd, p_local, _on_p_ssa, lambda v, a: None, _on_p_get)
      if reg_cloned:
        self._backprop_local_stmts(reg_cloned, p_local_adj, p_local, p_pb, p_internal)

    self._emit_domain_pullback(s.shape, p_idx, p_local, p_pb)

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

    # Check if any active update is an ordered assign (needs last-write-wins tracking)
    has_assign = False
    for u, rt in zip(s.updates, s.result_tensors):
      if rt.uid not in self.adj or not _is_float_val(rt):
        continue
      op_name = u.op
      if op_name == "fold" and u.fold is not None and u.fold.op is not None:
        op_name = u.fold.op
      if op_name == "assign":
        has_assign = True
      elif op_name != "add":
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

    # 1. Propagate dOut -> init_tensor
    for init_t, u, res_t in zip(s.init_tensors, s.updates, s.result_tensors):
      d_res = self.adj.get(res_t.uid)
      if d_res is None or not _is_float_val(res_t):
        continue
      assert isinstance(d_res, ssa.Val) and d_res.is_tensor and isinstance(init_t.ty, TensorType)
      op_name = u.op
      if op_name == "fold" and u.fold is not None and u.fold.op is not None:
        op_name = u.fold.op
      if op_name == "add":
        # Additive scatter: full dOut passes through to init_tensor!
        self._add_tensor_adj(init_t, d_res)
      else:
        # Ordered assign: only untouched cells (winner == -1) pass through to init_tensor!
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

    # 2. Gather dOut at dests and propagate into updates & scatter body
    idx = tuple(ir.Var(v.name, v.type) for v in s.indices)
    vm: dict[int, ir.Expr] = {ov.uid: nv for ov, nv in zip(s.indices, idx)}
    sm: dict[int, ir.Expr] = dict(remat_sm)
    cloned_body = _clone_ssa_block(s.body, vm, sm, suffix="_sb")
    dests_c = tuple(subst_ssa_expr(d, vm, sm) for d in s.dests)
    where_c = None if s.where is None else subst_ssa_expr(s.where, vm, sm)
    flat_t_c = _flat_index_expr(idx, s.shape)

    local_out: list[ssa.Stmt] = list(cloned_body)
    internal_uids = {v.uid for sub in walk_ssa_stmts(cloned_body) for v in ssa_stmt_defs(sub)}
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

    for u, res_t in zip(s.updates, s.result_tensors):
      d_res = self.adj.get(res_t.uid)
      if d_res is None or not _is_float_val(res_t):
        continue
      assert isinstance(d_res, ssa.Val) and d_res.is_tensor
      t = res_t.dtype
      op_name = u.op
      if op_name == "fold" and u.fold is not None and u.fold.op is not None:
        op_name = u.fold.op
      # Safely gather d_res[dests] guarded by where (never reads OOB when where is False)
      if where_c is not None:
        g_val = ssa.Val(f"g_sc_{res_t.name}", t)
        if op_name == "assign":
          assert winner_tensor is not None
          won = ops.cmp("eq", TensorGet(winner_tensor, dests_c), flat_t_c)
          t_expr = ops.select(won, TensorGet(d_res, dests_c), _zero_const(t))
        else:
          t_expr = TensorGet(d_res, dests_c)
        local_out.append(ssa.If(where_c, [], [], (ssa.Phi(g_val, t_expr, _zero_const(t)),)))
        seed_e: ir.Expr = g_val
      else:
        if op_name == "assign":
          assert winner_tensor is not None
          won = ops.cmp("eq", TensorGet(winner_tensor, dests_c), flat_t_c)
          seed_e = ops.select(won, TensorGet(d_res, dests_c), _zero_const(t))
        else:
          seed_e = TensorGet(d_res, dests_c)
      u_val_c = subst_ssa_expr(u.value, vm, sm)
      backprop_ssa(u_val_c, seed_e, local_out, _on_ssa, lambda v, a: None, _on_get)

    self._backprop_local_stmts(cloned_body, local_adj, local_out, pb, internal_uids)
    self._emit_domain_pullback(s.shape, idx, local_out, pb, where=where_c)

  # ---- Build complete VJP ssa.Function -------------------------------------

  def build(self) -> ssa.Function:
    # Clone the primal function cleanly so the input ssa.Function is untouched
    vm: dict[int, ir.Expr] = {}
    sm: dict[int, ir.Expr] = {}
    primal_params: list[ssa.Val | ir.Var | ir.ArrayParam] = []
    for p in self.fn.params:
      if isinstance(p, ir.Var):
        nv = ir.Var(p.name, p.type)
        vm[p.uid] = nv
        primal_params.append(nv)
      elif isinstance(p, ssa.Val):
        nv_ssa = ssa.Val(p.name, _clone_ssa_ty(p.ty, vm, sm))
        sm[p.uid] = nv_ssa
        primal_params.append(nv_ssa)
      else:
        primal_params.append(p)

    cloned_body = _clone_ssa_block(self.fn.body, vm, sm)
    cloned_results = [subst_ssa_expr(r, vm, sm) if isinstance(r, ir.Expr) else r for r in self.fn.results]

    for p in primal_params:
      if isinstance(p, ssa.Val):
        self.val_by_uid[p.uid] = p
    for st in cloned_body:
      for sub in walk_ssa_stmts([st]):
        for v in ssa_stmt_defs(sub):
          self.val_by_uid[v.uid] = v

    cloned_fn = ssa.Function(
      name=self.fn.name,
      params=primal_params,
      body=cloned_body,
      results=cloned_results,
    )

    # Run general structural rematerialization policy (zero domain-specific matchers!)
    if self.explicit_remat_uids is not None:
      # Map original uids to cloned uids
      self.remat_set = {sm[u].uid if u in sm and isinstance(sm[u], ssa.Val) else u for u in self.explicit_remat_uids}
    elif self.rematerialize:
      self.remat_set = select_rematerializable_maps(cloned_fn, self.wrt_indices)
    else:
      self.remat_set = set()

    # Index pure ssa.Map definitions for rematerialization
    for st in cloned_body:
      if isinstance(st, ssa.Map):
        for r in st.results:
          self.map_defs[r.uid] = st

    # Forward section
    self.fwd_body = list(cloned_body)

    # Create cotangent parameters for every output in cloned_results
    cot_params: list[ssa.Val] = []
    for idx_r, r in enumerate(cloned_results):
      if isinstance(r, ssa.Val):
        cp = ssa.Val(f"cot_{r.name}", r.ty)
        cot_params.append(cp)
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
        if is_float(r):
          self._backprop_top_level(self._resolve_expr_remat(r), cp)
      else:
        raise UnsupportedError(f"unsupported result type in ssa_vjp: {type(r).__name__}")

    # Reverse sweep over forward statements!
    for st in reversed(cloned_body):
      self._vjp_stmt(st)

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
    vjp_fn = ssa.Function(
      name=self.name,
      params=[*primal_params, *cot_params],
      body=[*fwd_emitted, *self.bwd_body],
      results=final_results,
      loc=self.fn.loc,
      dim_facts=dict(self.fn.dim_facts),
      dim_samples=dict(self.fn.dim_samples),
      order_guards=list(self.fn.order_guards),
      dim_guards=set(self.fn.dim_guards),
      subfunctions=list(self.fn.subfunctions),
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
) -> ssa.Function:
  """Structural reverse-mode AD (VJP) directly on a 5-op :class:`~parakeet.ssa.ir.Function`
  with general size-based rematerialization (zero domain-specific matchers).

  Parameters
  ----------
  ssa_fn:
    Input 5-op SSA function (direct or lifted via :func:`~parakeet.ssa.lift.lift_ir_to_ssa`).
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
