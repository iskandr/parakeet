"""SSA-native loop lifting directly over 5-op Value-Level SSA IR.

Recognizes canonical :class:`~parakeet.ssa.ir.ForRange` loops carrying tensor
and/or scalar SSA values and lifts them bottom-up into the 5 core SSA operators:

1. **Elementwise fill (DOALL)** -> :class:`~parakeet.ssa.ir.Map` (including
   1-D elementwise fills and N-D nested row/slice fills via bottom-up
   ``SetSlice`` collapse).
2. **Scalar / multi-accumulator / coupled reduction** -> :class:`~parakeet.ssa.ir.Reduce`
   with associativity, commutativity, and identities inferred from general IR
   analysis via :func:`~parakeet.transforms.algebraic_properties.analyze_combiner_ir`
   (supporting arbitrary user-defined scalar combiners, multi-accumulators, and
   ``argmin``/``argmax`` winner-carry patterns).
3. **1-D prefix recurrence** -> 1-D :class:`~parakeet.ssa.ir.Recur`
   (``offsets=((-1,),)``) for running-state prefix loops and self-referencing
   ``out[i] = f(out[i - 1], x[i])`` recurrences.
4. **2-D / N-D causal stencil** -> N-D :class:`~parakeet.ssa.ir.Recur`
   with strictly causal negative offsets for nested dynamic-programming and
   Gauss-Seidel stencil loops.
5. **Indexed associative scatter** -> :class:`~parakeet.ssa.ir.Scatter`
   for histogram and guarded indexed-accumulation loops.
"""

from __future__ import annotations

from ..ndtypes import Int64, ScalarType
from ..syntax import ir, ops
from ..transforms.algebraic_properties import analyze_combiner_ir
from . import ir as ssa
from .analysis import count_ssa_uses
from .ir import (
  RecurInitRegion,
  SetItem,
  SetSlice,
  TensorGet,
  TensorType,
  ssa_stmt_defs,
  ssa_stmt_reads,
  subst_ssa_expr,
  walk_ssa_expr,
  walk_ssa_stmts,
)


def _is_const_int(e: ir.Expr, val: int) -> bool:
  return isinstance(e, ir.Const) and not isinstance(e.value, bool) and int(e.value) == val


def _const_int(e: ir.Expr) -> int | None:
  if isinstance(e, ir.Const) and not isinstance(e.value, bool) and isinstance(e.value, int):
    return int(e.value)
  return None


def _same_expr(a: ir.Expr, b: ir.Expr) -> bool:
  if a is b:
    return True
  if type(a) is not type(b):
    return False
  if isinstance(a, ssa.Val) and isinstance(b, ssa.Val):
    return a.uid == b.uid
  if isinstance(a, ir.Var) and isinstance(b, ir.Var):
    return a.uid == b.uid
  if isinstance(a, ir.Const) and isinstance(b, ir.Const):
    return a.type is b.type and a.value == b.value and type(a.value) is type(b.value)
  if isinstance(a, TensorGet) and isinstance(b, TensorGet):
    return (
      a.tensor.uid == b.tensor.uid
      and len(a.coords) == len(b.coords)
      and all(_same_expr(x, y) for x, y in zip(a.coords, b.coords))
    )
  if isinstance(a, ir.Prim) and isinstance(b, ir.Prim):
    return (
      a.op == b.op
      and a.type is b.type
      and len(a.args) == len(b.args)
      and all(_same_expr(x, y) for x, y in zip(a.args, b.args))
    )
  if isinstance(a, ir.Cast) and isinstance(b, ir.Cast):
    return a.type is b.type and _same_expr(a.arg, b.arg)
  return ir.same(a, b)


def _expr_uses_ssa(e: ir.Expr, uids: set[int]) -> bool:
  if not uids:
    return False
  return any(isinstance(n, ssa.Val) and n.uid in uids for n in walk_ssa_expr(e))


def _expr_uses_var(e: ir.Expr, uids: set[int]) -> bool:
  if not uids:
    return False
  return any(isinstance(n, ir.Var) and n.uid in uids for n in walk_ssa_expr(e))


def _stmts_use_ssa(stmts: list[ssa.Stmt], uids: set[int]) -> bool:
  if not uids:
    return False
  for st in walk_ssa_stmts(stmts):
    for e in ssa_stmt_reads(st):
      if _expr_uses_ssa(e, uids):
        return True
  return False


def _same_dim(a: ir.Expr, b: ir.Expr, const_defs: dict[int, ir.Expr]) -> bool:
  if _same_expr(a, b):
    return True
  ca = const_defs.get(a.uid, a) if isinstance(a, ssa.Val) else a
  cb = const_defs.get(b.uid, b) if isinstance(b, ssa.Val) else b
  return _same_expr(ca, cb) or _same_expr(ca, b) or _same_expr(a, cb)


def _extract_const_offset(
  coord: ir.Expr,
  iv: ir.Var,
  const_defs: dict[int, ir.Expr] | None = None,
  *,
  min_iv: int = 0,
  depth: int = 0,
) -> int | None:
  """If ``coord`` is ``iv + c`` (unwrapping safe negative-wrap ``select`` and ``ssa.Const`` aliases), return ``c``."""
  if depth > 8:
    return None
  if isinstance(coord, ssa.Val) and const_defs and coord.uid in const_defs:
    return _extract_const_offset(const_defs[coord.uid], iv, const_defs, min_iv=min_iv, depth=depth + 1)
  if isinstance(coord, ir.Var) and coord.uid == iv.uid:
    return 0
  if isinstance(coord, ir.Cast) and coord.type.strong is Int64:
    return _extract_const_offset(coord.arg, iv, const_defs, min_iv=min_iv, depth=depth + 1)
  if isinstance(coord, ir.Prim) and coord.op == "select" and len(coord.args) == 3:
    cond, t_br, f_br = coord.args
    if (
      isinstance(cond, ir.Prim)
      and cond.op == "lt"
      and len(cond.args) == 2
      and _is_const_int(cond.args[1], 0)
      and _same_expr(cond.args[0], f_br)
    ):
      off = _extract_const_offset(f_br, iv, const_defs, min_iv=min_iv, depth=depth + 1)
      if off is not None and min_iv + off >= 0:
        return off
  if isinstance(coord, ir.Prim) and len(coord.args) == 2:
    a, b = coord.args
    if coord.op == "add":
      if (oa := _extract_const_offset(a, iv, const_defs, min_iv=min_iv, depth=depth + 1)) is not None and (
        cb := _const_int(b)
      ) is not None:
        return oa + cb
      if (ob := _extract_const_offset(b, iv, const_defs, min_iv=min_iv, depth=depth + 1)) is not None and (
        ca := _const_int(a)
      ) is not None:
        return ob + ca
    elif coord.op == "sub":
      if (oa := _extract_const_offset(a, iv, const_defs, min_iv=min_iv, depth=depth + 1)) is not None and (
        cb := _const_int(b)
      ) is not None:
        return oa - cb
  return None


def _is_strictly_lex_negative(delta: tuple[int, ...]) -> bool:
  for d in delta:
    if d < 0:
      return True
    if d > 0:
      return False
  return False


def _subst_stmt(
  st: ssa.Stmt,
  vm: dict[int, ir.Expr],
  sm: dict[int, ir.Expr],
) -> ssa.Stmt:
  def se(e: ir.Expr) -> ir.Expr:
    return subst_ssa_expr(e, vm, sm)

  if isinstance(st, ssa.Const):
    return ssa.Const(st.result, se(st.value), ir_var=st.ir_var)
  if isinstance(st, ssa.Check):
    return ssa.Check(se(st.cond), st.err, tuple(se(a) for a in st.args))
  if isinstance(st, ssa.If):
    return ssa.If(
      cond=se(st.cond),
      then=[_subst_stmt(t, vm, sm) for t in st.then],
      orelse=[_subst_stmt(t, vm, sm) for t in st.orelse],
      phis=tuple(ssa.Phi(p.result, se(p.then_val), se(p.else_val)) for p in st.phis),
    )
  if isinstance(st, ssa.Map):
    return ssa.Map(
      shape=tuple(se(d) for d in st.shape),
      indices=st.indices,
      body=[_subst_stmt(b, vm, sm) for b in st.body],
      results=st.results,
      yields=tuple(se(y) for y in st.yields),
      ordered=st.ordered,
      parallel=st.parallel,
      schedule_hint=st.schedule_hint,
      op_schedule=st.op_schedule,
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
      shape=tuple(se(d) for d in st.shape),
      indices=st.indices,
      folds=new_folds,
      body=[_subst_stmt(b, vm, sm) for b in st.body],
      results=st.results,
      where=None if st.where is None else se(st.where),
      pre=[_subst_stmt(b, vm, sm) for b in st.pre],
      parallel=st.parallel,
      schedule_hint=st.schedule_hint,
      op_schedule=st.op_schedule,
      loc=st.loc,
    )
  return st


def _has_impure_or_control(stmts: list[ssa.Stmt]) -> bool:
  for st in walk_ssa_stmts(stmts):
    if isinstance(
      st,
      (
        ssa.ForRange,
        ssa.While,
        ssa.LegacyStmt,
        ssa.CallSub,
        ssa.BridgeFromBuf,
        ssa.BridgeToBuf,
        ssa.CustomAD,
        ssa.Checkpoint,
        ssa.Scatter,
        ssa.Expand,
        ssa.Recur,
      ),
    ):
      return True
    for e in ssa_stmt_reads(st):
      for n in walk_ssa_expr(e):
        if isinstance(n, ir.RtCall) and not n.pure:
          return True
  return False


# ---------------------------------------------------------------------------
# Pattern 1: Elementwise Fill / DOALL (ssa.ForRange -> ssa.Map / SetSlice)
# ---------------------------------------------------------------------------


def _try_lift_doall(
  loop: ssa.ForRange,
  const_defs: dict[int, ir.Expr],
) -> list[ssa.Stmt] | None:
  """Lift a tensor-carrying ``ssa.ForRange`` with zero cross-iteration dependences to ``ssa.Map`` (+ optional ``SetSlice``)."""
  if not loop.carries or not _is_const_int(loop.step, 1):
    return None
  if not all(c.iter_arg.is_tensor for c in loop.carries):
    return None
  if _has_impure_or_control(loop.body):
    return None
  if any(isinstance(st, ssa.LiteralTensor) for st in walk_ssa_stmts(loop.body)):
    return None

  iv = loop.var
  iter_to_carry = {c.iter_arg.uid: c for c in loop.carries}
  iter_uids = set(iter_to_carry)
  next_uids = {c.next_val.uid for c in loop.carries if isinstance(c.next_val, ssa.Val)}
  if len(next_uids) != len(loop.carries):
    return None

  # Case 1A: SetItem writes at exact coordinate `(..., iv, ...)` (1-D full fill or N-D slice along 1 axis)
  setitems: dict[int, SetItem] = {}
  setitem_ids: set[int] = set()
  for st in loop.body:
    if isinstance(st, SetItem) and st.result.uid in next_uids and st.base.uid in iter_uids:
      c = iter_to_carry[st.base.uid]
      if c.next_val is st.result and c.iter_arg.uid not in setitems:
        setitems[c.iter_arg.uid] = st
        setitem_ids.add(id(st))

  if len(setitems) == len(loop.carries):
    pre_stmts = [st for st in loop.body if id(st) not in setitem_ids]
    # All non-SetItem statements must be pure scalar/reduce/if/check/const
    if any(isinstance(st, (SetItem, SetSlice, ssa.LiteralTensor)) for st in walk_ssa_stmts(pre_stmts)):
      return None

    # Check every carry writes at a unique axis matching `iv`, and `iter_arg` is only read at that SAME coord
    target_axis: int | None = None
    fixed_coords_by_carry: list[tuple[ir.Expr, ...]] = []
    for c in loop.carries:
      si = setitems[c.iter_arg.uid]
      ty = c.iter_arg.ty
      assert isinstance(ty, TensorType)
      iv_axes = [ax for ax, ce in enumerate(si.coords) if isinstance(ce, ir.Var) and ce.uid == iv.uid]
      if len(iv_axes) != 1:
        return None
      ax = iv_axes[0]
      if target_axis is None:
        target_axis = ax
      elif target_axis != ax:
        return None
      # Other coords must be loop-invariant (not using iv or local defs)
      for k, ce in enumerate(si.coords):
        if k != ax and _expr_uses_var(ce, {iv.uid}):
          return None
        if k != ax and _expr_uses_ssa(ce, iter_uids):
          return None
      fixed_coords_by_carry.append(si.coords)

      # Ensure `c.iter_arg` is NEVER read anywhere except at exact `si.coords`
      for st_c in walk_ssa_stmts(pre_stmts):
        for ex in ssa_stmt_reads(st_c):
          for node in walk_ssa_expr(ex):
            if isinstance(node, TensorGet) and node.tensor.uid == c.iter_arg.uid:
              if len(node.coords) != len(si.coords) or not all(
                _same_expr(a, b) for a, b in zip(node.coords, si.coords)
              ):
                return None
            elif isinstance(node, ssa.Val) and node.uid == c.iter_arg.uid:
              # Only allowed as TensorGet.tensor (already checked above)
              pass
      # Check value expression of all setitems for bad reads of `c.iter_arg`
      for si_other in setitems.values():
        for node in walk_ssa_expr(si_other.value):
          if isinstance(node, TensorGet) and node.tensor.uid == c.iter_arg.uid:
            if len(node.coords) != len(si.coords) or not all(_same_expr(a, b) for a, b in zip(node.coords, si.coords)):
              return None
      # Also verify no bare non-TensorGet reference to `c.iter_arg`
      for st_c in walk_ssa_stmts(pre_stmts):
        if isinstance(st_c, (ssa.SliceView, ssa.StopGrad)):
          if _expr_uses_ssa(st_c.base if isinstance(st_c, ssa.SliceView) else st_c.value, {c.iter_arg.uid}):
            return None

    assert target_axis is not None
    # Substitute `iter_arg -> init` everywhere in pre_stmts and yields (safe because only same-coord reads exist!)
    sm_init: dict[int, ir.Expr] = {c.iter_arg.uid: c.init for c in loop.carries}
    is_zero_start = _is_const_int(loop.start, 0)
    all_full_1d = is_zero_start and all(
      isinstance(c.iter_arg.ty, TensorType)
      and c.iter_arg.ty.ndim == 1
      and _same_dim(loop.stop, c.iter_arg.ty.shape[0], const_defs)
      for c in loop.carries
    )
    if all_full_1d:
      new_body = [_subst_stmt(st, {}, sm_init) for st in pre_stmts]
      yields = tuple(subst_ssa_expr(setitems[c.iter_arg.uid].value, {}, sm_init) for c in loop.carries)
      return [
        ssa.Map(
          shape=(loop.stop,),
          indices=(iv,),
          body=new_body,
          results=tuple(c.result for c in loop.carries),
          yields=yields,
          ordered=False,
          parallel=True,
        )
      ]

    # Partial range or N-D inner axis fill -> Map + SetSlice (enabling bottom-up N-D collapse!)
    if len(loop.carries) == 1:
      c = loop.carries[0]
      si = setitems[c.iter_arg.uid]
      ty = c.iter_arg.ty
      assert isinstance(ty, TensorType)
      trip = loop.stop if is_zero_start else ops.imax(ops.isub(loop.stop, loop.start), ops.ZERO)
      k_idx = iv if is_zero_start else ir.Var(f"{iv.name}_off", Int64)
      vm_shift: dict[int, ir.Expr] = {} if is_zero_start else {iv.uid: ops.iadd(loop.start, k_idx)}
      map_shape: list[ir.Expr] = []
      map_indices: list[ir.Var] = []
      starts: list[ir.Expr] = []
      stops: list[ir.Expr] = []
      steps: list[ir.Expr] = []
      for ax_i, ce in enumerate(si.coords):
        if ax_i == target_axis:
          map_shape.append(trip)
          map_indices.append(k_idx)
          starts.append(loop.start)
          stops.append(loop.stop)
          steps.append(ops.ONE)
        else:
          map_shape.append(ops.ONE)
          map_indices.append(ir.Var(f"ll_f{ax_i}", Int64))
          starts.append(ce)
          stops.append(ops.iadd(ce, ops.ONE))
          steps.append(ops.ONE)
      new_body = [_subst_stmt(st, vm_shift, sm_init) for st in pre_stmts]
      y_expr = subst_ssa_expr(si.value, vm_shift, sm_init)
      sl_val = ssa.Val(f"{c.result.name}_sl", TensorType(ty.dtype, tuple(map_shape)))
      return [
        ssa.Map(
          shape=tuple(map_shape),
          indices=tuple(map_indices),
          body=new_body,
          results=(sl_val,),
          yields=(y_expr,),
          ordered=False,
          parallel=True,
        ),
        SetSlice(c.result, c.init, tuple(starts), tuple(stops), tuple(steps), sl_val),  # type: ignore[arg-type]
      ]

  # Case 1B: Bottom-up N-D collapse!
  # ForRange(i, 0, D0, 1, carries=[out]): [pre..., Map((1, D1, ...), (f0, j, ...), ... -> sl_val), SetSlice(out_next, out_iter, (i, 0, ...), (i+1, D1, ...), (1, 1, ...), sl_val)]
  if len(loop.carries) == 1 and _is_const_int(loop.start, 0):
    c = loop.carries[0]
    ty = c.iter_arg.ty
    assert isinstance(ty, TensorType)
    if ty.ndim >= 2 and _same_dim(loop.stop, ty.shape[0], const_defs) and len(loop.body) >= 2:
      last = loop.body[-1]
      prev = loop.body[-2]
      if (
        isinstance(last, SetSlice)
        and last.result is c.next_val
        and last.base is c.iter_arg
        and isinstance(prev, ssa.Map)
        and len(prev.results) == 1
        and last.value is prev.results[0]
        and len(last.starts) == ty.ndim
        and isinstance(last.starts[0], ir.Var)
        and last.starts[0].uid == iv.uid
        and _same_expr(last.stops[0], ops.iadd(iv, ops.ONE))
        and all(_is_const_int(st_e, 1) for st_e in last.steps)
        and all(_is_const_int(st_a, 0) for st_a in last.starts[1:])
        and all(_same_dim(st_b, d, const_defs) for st_b, d in zip(last.stops[1:], ty.shape[1:]))
        and _is_const_int(prev.shape[0], 1)
      ):
        outer_pre = loop.body[:-2]
        # Verify c.iter_arg is not read in outer_pre or prev (no cross-row dependence!)
        if not _stmts_use_ssa([*outer_pre, prev], {c.iter_arg.uid}):
          # Ensure no outer_pre statement defines something unused or side-effecting
          if not any(isinstance(st, (SetItem, SetSlice, ssa.LiteralTensor)) for st in walk_ssa_stmts(outer_pre)):
            # Collapse! Replace prev.indices[0] (size 1 dummy) with 0, prepend iv and loop.stop!
            vm_drop = {prev.indices[0].uid: ops.ZERO}
            merged_body = [
              *outer_pre,
              *[_subst_stmt(st, vm_drop, {}) for st in prev.body],
            ]
            merged_yield = subst_ssa_expr(prev.yields[0], vm_drop, {})
            return [
              ssa.Map(
                shape=(loop.stop, *prev.shape[1:]),
                indices=(iv, *prev.indices[1:]),
                body=merged_body,
                results=(c.result,),
                yields=(merged_yield,),
                ordered=False,
                parallel=True,
                loc=prev.loc,
              )
            ]

  return None


# ---------------------------------------------------------------------------
# Pattern 2: Scalar / Multi-Accumulator / Coupled Reduction (ForRange -> Reduce)
# ---------------------------------------------------------------------------


def _ssa_stmt_to_ir_combiner(
  st: ssa.Stmt,
  ssa_to_var: dict[int, ir.Var],
  out: list[ir.Stmt],
) -> bool:
  """Translate a pure scalar SSA statement inside a reduction combiner into ``ir.Stmt`` for ``analyze_combiner_ir``."""

  def to_ir(e: ir.Expr) -> ir.Expr | None:
    if isinstance(e, ssa.Val):
      return ssa_to_var.get(e.uid)
    if isinstance(e, (ir.Const, ir.Var)):
      return e
    if isinstance(e, ir.Prim):
      args = [to_ir(a) for a in e.args]
      if any(a is None for a in args):
        return None
      return ir.Prim(e.op, tuple(a for a in args if a is not None), e.type)
    if isinstance(e, ir.Cast):
      a = to_ir(e.arg)
      return None if a is None else ir.Cast(a, e.type)
    return None

  if isinstance(st, ssa.Const):
    rhs = to_ir(st.value)
    if rhs is None:
      return False
    v = ir.Var(st.result.name, st.result.dtype)
    ssa_to_var[st.result.uid] = v
    out.append(ir.Assign(v, rhs))
    return True
  if isinstance(st, ssa.If):
    cond = to_ir(st.cond)
    if cond is None:
      return False
    tb: list[ir.Stmt] = []
    eb: list[ir.Stmt] = []
    t_map = dict(ssa_to_var)
    e_map = dict(ssa_to_var)
    for sub in st.then:
      if not _ssa_stmt_to_ir_combiner(sub, t_map, tb):
        return False
    for sub in st.orelse:
      if not _ssa_stmt_to_ir_combiner(sub, e_map, eb):
        return False
    for phi in st.phis:
      if not phi.result.is_scalar:
        return False
      pv = ir.Var(phi.result.name, phi.result.dtype)
      tv = to_ir(phi.then_val) if isinstance(phi.then_val, ir.Expr) else None
      # Re-lookup in branch maps!
      if isinstance(phi.then_val, ssa.Val) and phi.then_val.uid in t_map:
        tv = t_map[phi.then_val.uid]
      ev = to_ir(phi.else_val) if isinstance(phi.else_val, ir.Expr) else None
      if isinstance(phi.else_val, ssa.Val) and phi.else_val.uid in e_map:
        ev = e_map[phi.else_val.uid]
      if tv is None or ev is None:
        return False
      tb.append(ir.Assign(pv, tv))
      eb.append(ir.Assign(pv, ev))
      ssa_to_var[phi.result.uid] = pv
    out.append(ir.If(cond, tb, eb))
    return True
  return False


def _try_lift_reduction(
  loop: ssa.ForRange,
  preceding_stmts: list[ssa.Stmt] | None = None,
) -> list[ssa.Stmt] | None:
  """Lift a scalar-carrying ``ssa.ForRange`` into ``ssa.Reduce`` using general ``analyze_combiner_ir``."""
  if not loop.carries or not _is_const_int(loop.step, 1):
    return None
  if not all(c.iter_arg.is_scalar for c in loop.carries):
    return None
  if _has_impure_or_control(loop.body):
    return None
  if any(isinstance(st, ssa.LiteralTensor) for st in walk_ssa_stmts(loop.body)):
    return None

  iv = loop.var
  iter_uids = {c.iter_arg.uid for c in loop.carries}
  # Split body into:
  #   - `elem_stmts`: statements NOT depending on any `iter_arg` (or vals derived from `iter_arg`)
  #   - `comb_stmts`: statements depending on `iter_arg` (or derived vals)
  dep_uids: set[int] = set(iter_uids)
  elem_stmts: list[ssa.Stmt] = []
  comb_stmts: list[ssa.Stmt] = []
  for st in loop.body:
    reads_dep = any(_expr_uses_ssa(e, dep_uids) for sub in walk_ssa_stmts([st]) for e in ssa_stmt_reads(sub))
    if reads_dep:
      comb_stmts.append(st)
      for sub in walk_ssa_stmts([st]):
        for dv in ssa_stmt_defs(sub):
          dep_uids.add(dv.uid)
    else:
      if comb_stmts:
        # Interleaved non-dependent stmt after dependent stmt: keep in elem_stmts only if it doesn't fail ordering
        if isinstance(st, ssa.Check):
          return None
      elem_stmts.append(st)

  # Check whether every carry's next_val is a scalar expression
  if not all(isinstance(c.next_val, ir.Expr) for c in loop.carries):
    return None

  # Case 2A: Independent per-carry reductions (e.g., sum, prod, min, max, custom scalar combiner, multi-accumulator)
  # Check if every carry's update uses ONLY its own iter_arg and zero other iter_args
  def _build_single_fold(c: ssa.LoopCarry, c_stmts: list[ssa.Stmt]) -> ir.Fold | None:
    ty = c.result.dtype
    a_var = ir.Var(f"{c.result.name}_a", ty)
    b_var = ir.Var(f"{c.result.name}_b", ty)
    r_var = ir.Var(f"{c.result.name}_r", ty)

    # Identify the external (non-dep) leaf expression(s) fed into this carry's combiner!
    # Replace maximal non-dep subexpressions inside c_stmts / c.next_val.
    elem_def_uids = {dv.uid for st_e in elem_stmts for sub in walk_ssa_stmts([st_e]) for dv in ssa_stmt_defs(sub)}
    ext_exprs: list[ir.Expr] = []

    def _collect_ext(e: ir.Expr) -> ir.Expr | None:
      if not _expr_uses_ssa(e, dep_uids) and not _expr_uses_ssa(e, elem_def_uids) and not _expr_uses_var(e, {iv.uid}):
        # Loop-invariant constant/outer scalar: leave directly in combiner (unless it's a TensorGet)
        if not any(isinstance(n, TensorGet) for n in walk_ssa_expr(e)):
          return e
      if not _expr_uses_ssa(e, dep_uids):
        # Element-dependent value!
        for k, prev_e in enumerate(ext_exprs):
          if _same_expr(prev_e, e):
            return b_var if k == 0 else None
        if len(ext_exprs) >= 1:
          return None  # more than 1 distinct element input in single-field combiner
        ext_exprs.append(e)
        return b_var
      if isinstance(e, ssa.Val):
        if e.uid == c.iter_arg.uid:
          return a_var
        return ssa_to_ir.get(e.uid)
      if isinstance(e, ir.Prim):
        args = [_collect_ext(a) for a in e.args]
        if any(a is None for a in args):
          return None
        return ir.Prim(e.op, tuple(a for a in args if a is not None), e.type)
      if isinstance(e, ir.Cast):
        arg = _collect_ext(e.arg)
        return None if arg is None else ir.Cast(arg, e.type)
      return None

    ssa_to_ir: dict[int, ir.Var] = {c.iter_arg.uid: a_var}
    comb_ir: list[ir.Stmt] = []
    for st in c_stmts:
      if isinstance(st, ssa.Const):
        rhs = _collect_ext(st.value)
        if rhs is None:
          return None
        lv = ir.Var(st.result.name, st.result.dtype)
        ssa_to_ir[st.result.uid] = lv
        comb_ir.append(ir.Assign(lv, rhs))
      elif isinstance(st, ssa.If) and len(st.phis) == 1 and st.phis[0].result.is_scalar:
        # Handle scalar `if cond: acc = ...` -> `select(cond, then_val, else_val)`!
        if st.then or st.orelse:
          return None
        cond_ir = _collect_ext(st.cond)
        t_ir = _collect_ext(st.phis[0].then_val)  # type: ignore[arg-type]
        e_ir = _collect_ext(st.phis[0].else_val)  # type: ignore[arg-type]
        if cond_ir is None or t_ir is None or e_ir is None:
          return None
        lv = ir.Var(st.phis[0].result.name, st.phis[0].result.dtype)
        ssa_to_ir[st.phis[0].result.uid] = lv
        comb_ir.append(ir.Assign(lv, ops.select(cond_ir, t_ir, e_ir)))
      else:
        return None

    combined_ir = _collect_ext(c.next_val)  # type: ignore[arg-type]
    if combined_ir is None or len(ext_exprs) != 1:
      return None
    elem_e = ext_exprs[0]
    if isinstance(elem_e.type, ScalarType) and elem_e.type.strong is not ty.strong:
      elem_e = ir.Cast(elem_e, ty.strong)
    if isinstance(combined_ir.type, ScalarType) and combined_ir.type.strong is not ty.strong:
      combined_ir = ir.Cast(combined_ir, ty.strong)

    laws = analyze_combiner_ir(comb_ir, [a_var], [b_var], [combined_ir])
    if not laws or not laws[0].associative:
      return None
    canon_op = laws[0].canonical_op if laws[0].canonical_op in ops.ASSOCIATIVE else "structured"
    if laws[0].proof_method == "primitive" and canon_op in ops.ASSOCIATIVE:
      # Normalize proven primitive binary combiners to empty combine=[] so
      # lowering.hint() emits SIMD reduction pragmas and downstream passes
      # match standard primitive folds without chasing SSA copy chains.
      comb_ir = []
      combined_ir = ir.Prim(canon_op, (a_var, b_var), ty)
    init_e = c.init
    if isinstance(init_e, ir.Expr) and isinstance(init_e.type, ScalarType) and init_e.type.strong is not ty.strong:
      init_e = ir.Cast(init_e, ty.strong)
    return ir.Fold(
      result=r_var,
      value=elem_e,
      a=a_var,
      b=b_var,
      combine=comb_ir,
      combined=combined_ir,
      init=init_e,  # type: ignore[arg-type]
      op=canon_op,
      empty=None,
    )

  # Try independent single-carry folds first
  folds: list[ir.Fold] = []
  indep_ok = True
  for c in loop.carries:
    # Filter comb_stmts relevant to `c` (only those reachable from c.next_val)
    needed: set[int] = set()
    for n in walk_ssa_expr(c.next_val):  # type: ignore[arg-type]
      if isinstance(n, ssa.Val):
        needed.add(n.uid)
    c_stmts: list[ssa.Stmt] = []
    for st in reversed(comb_stmts):
      defs = {v.uid for sub in walk_ssa_stmts([st]) for v in ssa_stmt_defs(sub)}
      if defs & needed:
        c_stmts.append(st)
        for sub in walk_ssa_stmts([st]):
          for ex in ssa_stmt_reads(sub):
            for n in walk_ssa_expr(ex):
              if isinstance(n, ssa.Val):
                needed.add(n.uid)
    c_stmts.reverse()
    # Ensure no other carry's iter_arg is referenced
    other_iters = iter_uids - {c.iter_arg.uid}
    if any(
      _expr_uses_ssa(e, other_iters) for sub in walk_ssa_stmts(c_stmts) for e in ssa_stmt_reads(sub)
    ) or _expr_uses_ssa(c.next_val, other_iters):  # type: ignore[arg-type]
      indep_ok = False
      break
    fld = _build_single_fold(c, c_stmts)
    if fld is None:
      indep_ok = False
      break
    folds.append(fld)

  if indep_ok and folds:
    is_zero_start = _is_const_int(loop.start, 0)
    trip = loop.stop if is_zero_start else ops.imax(ops.isub(loop.stop, loop.start), ops.ZERO)
    r_idx = iv if is_zero_start else ir.Var(f"{iv.name}_r", Int64)
    vm_shift: dict[int, ir.Expr] = {} if is_zero_start else {iv.uid: ops.iadd(loop.start, r_idx)}
    new_body = [_subst_stmt(st, vm_shift, {}) for st in elem_stmts]
    if vm_shift:
      folds = [
        ir.Fold(
          result=f.result,
          value=subst_ssa_expr(f.value, vm_shift, {}),
          a=f.a,
          b=f.b,
          combine=f.combine,
          combined=f.combined,
          init=f.init,
          op=f.op,
          empty=f.empty,
          carries=f.carries,
        )
        for f in folds
      ]
    return [
      ssa.Reduce(
        shape=(trip,),
        indices=(r_idx,),
        folds=tuple(folds),
        body=new_body,
        results=tuple(c.result for c in loop.carries),
        parallel=True,
      )
    ]

  # Case 2B: Coupled multi-field reduction (e.g., argmin / argmax: (best_val, best_idx))
  if len(loop.carries) >= 2:
    # Build coupled combiner `(a_0, ..., a_{k-1}), (b_0, ..., b_{k-1}) -> (c_0, ..., c_{k-1})`
    a_vars = [ir.Var(f"{c.result.name}_a", c.result.dtype) for c in loop.carries]
    b_vars = [ir.Var(f"{c.result.name}_b", c.result.dtype) for c in loop.carries]
    r_vars = [ir.Var(f"{c.result.name}_r", c.result.dtype) for c in loop.carries]
    # Collect distinct non-dep element expressions aligned by dtype to b_vars slots
    elem_slots: list[ir.Expr | None] = [None] * len(b_vars)
    ssa_to_ir: dict[int, ir.Var] = {c.iter_arg.uid: av for c, av in zip(loop.carries, a_vars)}

    # Map pure scalar Consts in elem_stmts (e.g. `cond = isnan(dist)`) so they inline cleanly into combiner,
    # and all Consts in elem_stmts (including TensorGet loads) so duplicate loads deduplicate to one b_var.
    elem_const_defs: dict[int, ir.Expr] = {}
    elem_const_all: dict[int, ir.Expr] = {}
    for est in elem_stmts:
      if isinstance(est, ssa.Const):
        elem_const_all[est.result.uid] = est.value
        if not any(isinstance(n, (TensorGet, ir.Load)) for n in walk_ssa_expr(est.value)):
          elem_const_defs[est.result.uid] = est.value

    def _unfold_elem(e: ir.Expr) -> ir.Expr:
      return elem_const_all.get(e.uid, e) if isinstance(e, ssa.Val) else e

    def _map_coupled_expr(
      e: ir.Expr, env_map: dict[int, ir.Var], depth: int = 0, *, expand: bool = False
    ) -> ir.Expr | None:
      if isinstance(e, ssa.Val) and e.uid in elem_const_defs and depth < 6:
        inlined = _map_coupled_expr(elem_const_defs[e.uid], env_map, depth + 1, expand=True)
        if inlined is not None:
          return inlined
      if not expand and not _expr_uses_ssa(e, dep_uids):
        if not _expr_uses_var(e, {iv.uid}) and not any(isinstance(n, TensorGet) for n in walk_ssa_expr(e)):
          if not (isinstance(e, ssa.Val) and any(e.uid == dv.uid for st_e in elem_stmts for dv in ssa_stmt_defs(st_e))):
            return e
        ue = _unfold_elem(e)
        for k, prev_e in enumerate(elem_slots):
          if prev_e is not None and (_same_expr(prev_e, e) or _same_expr(_unfold_elem(prev_e), ue)):
            return b_vars[k]
        # Assign to first unused b_var slot with matching strong dtype
        for k, prev_e in enumerate(elem_slots):
          if prev_e is None and isinstance(e.type, ScalarType) and e.type.strong is b_vars[k].type.strong:
            elem_slots[k] = e
            return b_vars[k]
        return None
      if isinstance(e, ssa.Val):
        if e.uid in env_map:
          return env_map[e.uid]
        if expand:
          return _map_coupled_expr(e, env_map, depth + 1, expand=False)
        return None
      if isinstance(e, ir.Prim):
        args = [_map_coupled_expr(a, env_map, depth + 1, expand=False) for a in e.args]
        if any(a is None for a in args):
          return None
        return ir.Prim(e.op, tuple(a for a in args if a is not None), e.type)
      if isinstance(e, ir.Cast):
        arg = _map_coupled_expr(e.arg, env_map, depth + 1, expand=False)
        return None if arg is None else ir.Cast(arg, e.type)
      if expand:
        return _map_coupled_expr(e, env_map, depth + 1, expand=False)
      return None

    comb_ir = []
    ok_coupled = True
    for st in comb_stmts:
      if isinstance(st, ssa.Const):
        rhs = _map_coupled_expr(st.value, ssa_to_ir)
        if rhs is None:
          ok_coupled = False
          break
        lv = ir.Var(st.result.name, st.result.dtype)
        ssa_to_ir[st.result.uid] = lv
        comb_ir.append(ir.Assign(lv, rhs))
      elif isinstance(st, ssa.If) and all(p.result.is_scalar for p in st.phis):
        cond_ir = _map_coupled_expr(st.cond, ssa_to_ir)
        if cond_ir is None:
          ok_coupled = False
          break
        t_env = dict(ssa_to_ir)
        e_env = dict(ssa_to_ir)
        tb: list[ir.Stmt] = []
        eb: list[ir.Stmt] = []
        for sub in st.then:
          if not isinstance(sub, ssa.Const):
            ok_coupled = False
            break
          rhs = _map_coupled_expr(sub.value, t_env)
          if rhs is None:
            ok_coupled = False
            break
          lv = ir.Var(sub.result.name, sub.result.dtype)
          t_env[sub.result.uid] = lv
          tb.append(ir.Assign(lv, rhs))
        for sub in st.orelse:
          if not isinstance(sub, ssa.Const):
            ok_coupled = False
            break
          rhs = _map_coupled_expr(sub.value, e_env)
          if rhs is None:
            ok_coupled = False
            break
          lv = ir.Var(sub.result.name, sub.result.dtype)
          e_env[sub.result.uid] = lv
          eb.append(ir.Assign(lv, rhs))
        if not ok_coupled:
          break
        for p in st.phis:
          tv = _map_coupled_expr(p.then_val, t_env)  # type: ignore[arg-type]
          ev = _map_coupled_expr(p.else_val, e_env)  # type: ignore[arg-type]
          if tv is None or ev is None:
            ok_coupled = False
            break
          pv = ir.Var(p.result.name, p.result.dtype)
          ssa_to_ir[p.result.uid] = pv
          tb.append(ir.Assign(pv, tv))
          eb.append(ir.Assign(pv, ev))
        if not ok_coupled:
          break
        comb_ir.append(ir.If(cond_ir, tb, eb))
      else:
        ok_coupled = False
        break

    if ok_coupled and all(x is not None for x in elem_slots):
      elem_inputs: list[ir.Expr] = [x for x in elem_slots if x is not None]
      # Check dtype alignment between elem_inputs and b_vars
      combined_vals: list[ir.Expr] = []
      for c in loop.carries:
        ce = _map_coupled_expr(c.next_val, ssa_to_ir)  # type: ignore[arg-type]
        if ce is None:
          ok_coupled = False
          break
        if isinstance(ce.type, ScalarType) and ce.type.strong is not c.result.dtype.strong:
          ce = ir.Cast(ce, c.result.dtype.strong)
        combined_vals.append(ce)
      if ok_coupled and all(
        isinstance(ei.type, ScalarType) and ei.type.strong is bv.type.strong for ei, bv in zip(elem_inputs, b_vars)
      ):
        laws = analyze_combiner_ir(comb_ir, a_vars, b_vars, combined_vals)
        if laws and all(law.associative for law in laws):
          is_zero_start = _is_const_int(loop.start, 0)
          # Check if a `range(1, M)` coupled reduction is seeded with the exact `j = 0` element
          # (e.g. `best = elem(0); best_j = 0; for j in range(1, M): ...`): collapse into unseeded `0..M`!
          collapse_to_zero = False
          if _is_const_int(loop.start, 1) and preceding_stmts:
            prec_defs: dict[int, ssa.Stmt] = {}
            for pst in preceding_stmts:
              for dv in ssa_stmt_defs(pst):
                prec_defs[dv.uid] = pst

            def _chase_prec_const(e: ir.Expr, depth: int = 0) -> ir.Expr:
              if depth > 6:
                return e
              if isinstance(e, ssa.Val) and isinstance((ps := prec_defs.get(e.uid)), ssa.Const):
                return _chase_prec_const(ps.value, depth + 1)
              return e

            def _same_reduce_at_zero(seed_st: ssa.Reduce, body_st: ssa.Reduce) -> bool:
              if len(seed_st.shape) != len(body_st.shape) or len(seed_st.folds) != len(body_st.folds):
                return False
              if not all(_same_expr(a, b) for a, b in zip(seed_st.shape, body_st.shape)):
                return False
              if len(seed_st.indices) != len(body_st.indices) or len(seed_st.body) != len(body_st.body):
                return False
              vm0: dict[int, ir.Expr] = {iv.uid: ops.ZERO}
              for bi, si in zip(body_st.indices, seed_st.indices):
                vm0[bi.uid] = si
              sm0: dict[int, ir.Expr] = {}
              for bs, ss in zip(body_st.body, seed_st.body):
                if type(bs) is not type(ss):
                  return False
                if isinstance(bs, ssa.Const) and isinstance(ss, ssa.Const):
                  if not _same_expr(subst_ssa_expr(bs.value, vm0, sm0), ss.value):
                    return False
                  sm0[bs.result.uid] = ss.result
                else:
                  return False
              for bf, sf in zip(body_st.folds, seed_st.folds):
                if bf.op != sf.op or not _same_expr(subst_ssa_expr(bf.value, vm0, sm0), sf.value):
                  return False
              return True

            all_seed_match = True
            for c_k, ei_k in zip(loop.carries, elem_inputs):
              init_k = _chase_prec_const(c_k.init)  # type: ignore[arg-type]
              if isinstance(ei_k, ir.Var) and ei_k.uid == iv.uid:
                if not _is_const_int(init_k, 0):
                  all_seed_match = False
                  break
              elif isinstance(ei_k, ssa.Val):
                body_def = next(
                  (st_e for st_e in elem_stmts if any(dv.uid == ei_k.uid for dv in ssa_stmt_defs(st_e))), None
                )
                seed_def = prec_defs.get(init_k.uid) if isinstance(init_k, ssa.Val) else None
                if isinstance(body_def, ssa.Reduce) and isinstance(seed_def, ssa.Reduce):
                  if not _same_reduce_at_zero(seed_def, body_def):
                    all_seed_match = False
                    break
                elif isinstance(body_def, ssa.Const):
                  if not _same_expr(subst_ssa_expr(body_def.value, {iv.uid: ops.ZERO}, {}), init_k):
                    all_seed_match = False
                    break
                else:
                  all_seed_match = False
                  break
              else:
                if not _same_expr(subst_ssa_expr(ei_k, {iv.uid: ops.ZERO}, {}), init_k):
                  all_seed_match = False
                  break
            collapse_to_zero = all_seed_match

          if collapse_to_zero:
            carries_ir = [
              ir.Carry(
                result=r_vars[k],
                value=elem_inputs[k],
                a=a_vars[k],
                b=b_vars[k],
                combined=combined_vals[k],
                init=None,
              )
              for k in range(1, len(loop.carries))
            ]
            fold = ir.Fold(
              result=r_vars[0],
              value=elem_inputs[0],
              a=a_vars[0],
              b=b_vars[0],
              combine=comb_ir,
              combined=combined_vals[0],
              init=None,
              op="structured",
              empty=ir.ErrorInfo("ValueError", "attempt to reduce an empty sequence", None),
              carries=carries_ir,
            )
            return [
              ssa.Reduce(
                shape=(loop.stop,),
                indices=(iv,),
                folds=(fold,),
                body=elem_stmts,
                results=tuple(c.result for c in loop.carries),
                parallel=True,
              )
            ]

          trip = loop.stop if is_zero_start else ops.imax(ops.isub(loop.stop, loop.start), ops.ZERO)
          r_idx = iv if is_zero_start else ir.Var(f"{iv.name}_r", Int64)
          vm_shift = {} if is_zero_start else {iv.uid: ops.iadd(loop.start, r_idx)}
          new_body = [_subst_stmt(st, vm_shift, {}) for st in elem_stmts]
          shifted_elems = [subst_ssa_expr(ei, vm_shift, {}) for ei in elem_inputs]
          carries_ir = [
            ir.Carry(
              result=r_vars[k],
              value=shifted_elems[k],
              a=a_vars[k],
              b=b_vars[k],
              combined=combined_vals[k],
              init=loop.carries[k].init,  # type: ignore[arg-type]
            )
            for k in range(1, len(loop.carries))
          ]
          fold = ir.Fold(
            result=r_vars[0],
            value=shifted_elems[0],
            a=a_vars[0],
            b=b_vars[0],
            combine=comb_ir,
            combined=combined_vals[0],
            init=loop.carries[0].init,  # type: ignore[arg-type]
            op="structured",
            empty=None,
            carries=carries_ir,
          )
          return [
            ssa.Reduce(
              shape=(trip,),
              indices=(r_idx,),
              folds=(fold,),
              body=new_body,
              results=tuple(c.result for c in loop.carries),
              parallel=True,
            )
          ]

  return None


# ---------------------------------------------------------------------------
# Pattern 3: 1-D Prefix Carry Recurrence (ForRange -> 1D ssa.Recur)
# ---------------------------------------------------------------------------


def _try_lift_1d_recur(
  loop: ssa.ForRange,
  const_defs: dict[int, ir.Expr],
  use_counts: dict[int, int],
  *,
  for_ad: bool = False,
) -> list[ssa.Stmt] | None:
  """Lift a canonical 1-D prefix recurrence loop into ``ssa.Recur(offsets=((-1,),))``."""
  if not loop.carries or not _is_const_int(loop.step, 1):
    return None
  if _has_impure_or_control(loop.body):
    return None
  if any(isinstance(st, ssa.LiteralTensor) for st in walk_ssa_stmts(loop.body)):
    return None
  iv = loop.var

  # Form 3A: Running scalar state `s` + 1D output tensor `out` storing `out[i] = s_next` over `range(0, N)`
  if _is_const_int(loop.start, 0) and len(loop.carries) == 2:
    sc_carries = [c for c in loop.carries if c.iter_arg.is_scalar]
    tn_carries = [c for c in loop.carries if c.iter_arg.is_tensor]
    if len(sc_carries) == 1 and len(tn_carries) == 1:
      sc, tc = sc_carries[0], tn_carries[0]
      ty = tc.iter_arg.ty
      assert isinstance(ty, TensorType)
      if ty.ndim == 1 and _same_dim(loop.stop, ty.shape[0], const_defs):
        # Find the single SetItem in loop.body (allowing trailing scalar Const carry copies after it)
        si_idxs = [k for k, st in enumerate(loop.body) if isinstance(st, SetItem)]
        if len(si_idxs) == 1 and all(isinstance(st, ssa.Const) for st in loop.body[si_idxs[0] + 1 :]):
          si_k = si_idxs[0]
          si = loop.body[si_k]
          assert isinstance(si, SetItem)
          local_c: dict[int, ir.Expr] = {st.result.uid: st.value for st in loop.body if isinstance(st, ssa.Const)}

          def _chase_local(e: ir.Expr, depth: int = 0) -> ir.Expr:
            if depth > 6:
              return e
            if isinstance(e, ssa.Val) and e.uid in local_c and isinstance(local_c[e.uid], ssa.Val):
              return _chase_local(local_c[e.uid], depth + 1)
            return e

          si_val_unwrapped = si.value.arg if isinstance(si.value, ir.Cast) else si.value
          if (
            si.result is tc.next_val
            and si.base is tc.iter_arg
            and len(si.coords) == 1
            and isinstance(si.coords[0], ir.Var)
            and si.coords[0].uid == iv.uid
            and _same_expr(_chase_local(si_val_unwrapped), _chase_local(sc.next_val))  # type: ignore[arg-type]
          ):
            step_stmts = [*loop.body[:si_k], *loop.body[si_k + 1 :]]
            # Ensure tc.iter_arg is not read in step_stmts and sc.next_val does not use tc.iter_arg
            if not _stmts_use_ssa(step_stmts, {tc.iter_arg.uid}) and not _expr_uses_ssa(
              sc.next_val,
              {tc.iter_arg.uid},  # type: ignore[arg-type]
            ):
              # Outside AD, leave associative single-input scans (e.g. logaddexp/bitxor) and
              # multi-input affine/tropical scans (e.g. max(a[i] + s, b[i])) as ForRange so
              # tile_scan can parallelize them across chunks (`ts_chS` / `ts_chA`).
              if not for_ad:
                # Count distinct loop-varying TensorGets (e.g. a[i], b[i]) in the step
                lv_tgets: list[TensorGet] = []
                for sub_e in (sc.next_val, *(ex for st_s in step_stmts for ex in ssa_stmt_reads(st_s))):
                  if isinstance(sub_e, ir.Expr):
                    for nd in walk_ssa_expr(sub_e):
                      if isinstance(nd, TensorGet) and any(
                        isinstance(cv, ir.Var) and cv.uid == iv.uid for c_e in nd.coords for cv in walk_ssa_expr(c_e)
                      ):
                        if not any(
                          tg.tensor.uid == nd.tensor.uid
                          and len(tg.coords) == len(nd.coords)
                          and all(_same_expr(a_c, b_c) for a_c, b_c in zip(tg.coords, nd.coords))
                          for tg in lv_tgets
                        ):
                          lv_tgets.append(nd)
                if len(lv_tgets) >= 2:
                  return None
                probe = ssa.ForRange(loop.var, loop.start, loop.stop, loop.step, (sc,), step_stmts)
                if _try_lift_reduction(probe) is not None:
                  return None
                # Also check associativity when the single loop-varying TensorGet is referenced
                # multiple times (e.g. logaddexp(s, x[i]) expands x[i] in multiple sub-exprs).
                if len(lv_tgets) == 1:
                  a_v = ir.Var("_sa", sc.iter_arg.dtype)
                  b_v = ir.Var("_sb", lv_tgets[0].type.strong)
                  elem_uids = {
                    st_s.result.uid
                    for st_s in step_stmts
                    if isinstance(st_s, ssa.Const)
                    and isinstance(st_s.value, TensorGet)
                    and st_s.value.tensor.uid == lv_tgets[0].tensor.uid
                    and len(st_s.value.coords) == len(lv_tgets[0].coords)
                    and all(_same_expr(a_c, b_c) for a_c, b_c in zip(st_s.value.coords, lv_tgets[0].coords))
                  }
                  sm_chk: dict[int, ir.Expr] = {sc.iter_arg.uid: a_v, **{u: b_v for u in elem_uids}}
                  c_ir: list[ir.Stmt] = []
                  c_ok = True
                  for st_s in step_stmts:
                    if isinstance(st_s, ssa.Const):
                      if st_s.result.uid in elem_uids:
                        continue
                      val_c = subst_ssa_expr(st_s.value, {}, sm_chk)
                      if any(isinstance(n_c, (TensorGet, ssa.Val)) for n_c in walk_ssa_expr(val_c)):
                        c_ok = False
                        break
                      lv_c = ir.Var(st_s.result.name, st_s.result.dtype)
                      sm_chk[st_s.result.uid] = lv_c
                      c_ir.append(ir.Assign(lv_c, val_c))
                    else:
                      c_ok = False
                      break
                  if c_ok and isinstance(sc.next_val, ir.Expr):
                    comb_e = subst_ssa_expr(sc.next_val, {}, sm_chk)
                    if not any(isinstance(n_c, (TensorGet, ssa.Val)) for n_c in walk_ssa_expr(comb_e)):
                      laws_chk = analyze_combiner_ir(c_ir, [a_v], [b_v], [comb_e])
                      if laws_chk and laws_chk[0].associative:
                        return None
              ft = ty.dtype
              pred_var = ir.Var(f"{sc.iter_arg.name}_prev", ft)
              sm_prev: dict[int, ir.Expr] = {sc.iter_arg.uid: pred_var}
              new_body = [_subst_stmt(st, {}, sm_prev) for st in step_stmts]
              next_e = subst_ssa_expr(sc.next_val, {}, sm_prev)  # type: ignore[arg-type]
              if isinstance(next_e.type, ScalarType) and next_e.type.strong is not ft.strong:
                next_e = ir.Cast(next_e, ft.strong)
              init_e = sc.init
              if (
                isinstance(init_e, ir.Expr)
                and isinstance(init_e.type, ScalarType)
                and init_e.type.strong is not ft.strong
              ):
                init_e = ir.Cast(init_e, ft.strong)
              recur = ssa.Recur(
                shape=(loop.stop,),
                indices=(iv,),
                offsets=((-1,),),
                fields=(ft,),
                init_regions=(RecurInitRegion((init_e,)),),  # type: ignore[arg-type]
                step_body=new_body,
                results=(tc.result,),
                predecessors=((pred_var,),),
                next_vals=(next_e,),
                initial=(init_e,),  # type: ignore[arg-type]
                parallel=False,
              )
              out_stmts: list[ssa.Stmt] = [recur]
              if use_counts.get(sc.result.uid, 0) > 0:
                # Final scalar state = select(N > 0, out[N - 1], init)
                last_idx = ops.imax(ops.isub(loop.stop, ops.ONE), ops.ZERO)
                final_e = ops.select(
                  ops.cmp("gt", loop.stop, ops.ZERO),
                  TensorGet(tc.result, (last_idx,)),
                  init_e,  # type: ignore[arg-type]
                )
                if isinstance(sc.result.dtype, ScalarType) and final_e.type.strong is not sc.result.dtype.strong:
                  final_e = ir.Cast(final_e, sc.result.dtype.strong)
                out_stmts.append(ssa.Const(sc.result, final_e))
              return out_stmts

  # Form 3B: Single 1D tensor carry with `out[i] = f(out[i - 1], ...)` over `range(0, N)` (guarded `i > 0`)
  # or `range(1, N)` with constant initial value at `out[0]`
  if len(loop.carries) == 1 and loop.carries[0].iter_arg.is_tensor and _is_const_int(loop.start, 0):
    tc = loop.carries[0]
    ty = tc.iter_arg.ty
    assert isinstance(ty, TensorType)
    if (
      ty.ndim == 1
      and _same_dim(loop.stop, ty.shape[0], const_defs)
      and loop.body
      and isinstance(loop.body[-1], SetItem)
    ):
      si = loop.body[-1]
      if (
        si.result is tc.next_val
        and si.base is tc.iter_arg
        and len(si.coords) == 1
        and isinstance(si.coords[0], ir.Var)
        and si.coords[0].uid == iv.uid
      ):
        step_stmts = loop.body[:-1]
        # Look for guarded predecessor read: `select(i > 0, TensorGet(tc.iter_arg, (i - 1,)), init_expr)`
        # or `If(i > 0, [prev = tc.iter_arg[i - 1]], [prev = init_expr])`
        init_found: list[ir.Expr] = []
        pred_var = ir.Var(f"{tc.iter_arg.name}_prev", ty.dtype)
        bad_read = False

        def _replace_guarded_prev(e: ir.Expr) -> ir.Expr:
          nonlocal bad_read
          if isinstance(e, ir.Prim) and e.op == "select" and len(e.args) == 3:
            cond, t_br, f_br = e.args
            if (
              isinstance(cond, ir.Prim)
              and cond.op == "gt"
              and len(cond.args) == 2
              and isinstance(cond.args[0], ir.Var)
              and cond.args[0].uid == iv.uid
              and _is_const_int(cond.args[1], 0)
              and isinstance(t_br, TensorGet)
              and t_br.tensor.uid == tc.iter_arg.uid
              and len(t_br.coords) == 1
              and _extract_const_offset(t_br.coords[0], iv) == -1
              and not _expr_uses_ssa(f_br, {tc.iter_arg.uid})
              and not _expr_uses_var(f_br, {iv.uid})
            ):
              init_found.append(f_br)
              return pred_var
          if isinstance(e, TensorGet):
            if e.tensor.uid == tc.iter_arg.uid:
              bad_read = True
            return TensorGet(e.tensor, tuple(_replace_guarded_prev(c) for c in e.coords))
          if isinstance(e, ir.Prim):
            return ir.Prim(e.op, tuple(_replace_guarded_prev(a) for a in e.args), e.type)
          if isinstance(e, ir.Cast):
            return ir.Cast(_replace_guarded_prev(e.arg), e.type)
          return e

        new_step: list[ssa.Stmt] = []
        for st in step_stmts:
          if isinstance(st, ssa.Const):
            new_step.append(ssa.Const(st.result, _replace_guarded_prev(st.value), ir_var=st.ir_var))
          elif (
            isinstance(st, ssa.If)
            and len(st.phis) == 1
            and isinstance(st.cond, ir.Prim)
            and st.cond.op == "gt"
            and len(st.cond.args) == 2
            and isinstance(st.cond.args[0], ir.Var)
            and st.cond.args[0].uid == iv.uid
            and _is_const_int(st.cond.args[1], 0)
            and not st.orelse
            and len(st.then) <= 1
          ):
            # If(i > 0, [t = tc[i-1]], []) with Phi(res, t, init)
            t_val = st.phis[0].then_val
            e_val = st.phis[0].else_val
            if len(st.then) == 1 and isinstance(st.then[0], ssa.Const) and st.then[0].result is t_val:
              t_val = st.then[0].value
            if (
              isinstance(t_val, TensorGet)
              and t_val.tensor.uid == tc.iter_arg.uid
              and len(t_val.coords) == 1
              and _extract_const_offset(t_val.coords[0], iv) == -1
              and isinstance(e_val, ir.Expr)
              and not _expr_uses_ssa(e_val, {tc.iter_arg.uid})
              and not _expr_uses_var(e_val, {iv.uid})
            ):
              init_found.append(e_val)
              new_step.append(ssa.Const(st.phis[0].result, pred_var))
            else:
              bad_read = True
              break
          else:
            bad_read = True
            break
        new_next = _replace_guarded_prev(si.value)
        if not bad_read and init_found and all(_same_expr(x, init_found[0]) for x in init_found):
          init_e = init_found[0]
          if isinstance(init_e.type, ScalarType) and init_e.type.strong is not ty.dtype.strong:
            init_e = ir.Cast(init_e, ty.dtype.strong)
          return [
            ssa.Recur(
              shape=(loop.stop,),
              indices=(iv,),
              offsets=((-1,),),
              fields=(ty.dtype,),
              init_regions=(RecurInitRegion((init_e,)),),
              step_body=new_step,
              results=(tc.result,),
              predecessors=((pred_var,),),
              next_vals=(new_next,),
              initial=(init_e,),
              parallel=False,
            )
          ]

  return None


# ---------------------------------------------------------------------------
# Pattern 4: 2-D / N-D Causal Stencil (nested ForRange -> N-D ssa.Recur)
# ---------------------------------------------------------------------------


def _try_lift_nd_stencil(
  outer: ssa.ForRange,
  const_defs: dict[int, ir.Expr],
  lit_inits: dict[int, ir.Expr],
  use_counts: dict[int, int],
  following_stmts: list[ssa.Stmt],
  fn_results: list,
  corner_replacements: dict[int, ssa.Val],
  *,
  for_ad: bool = False,
) -> list[ssa.Stmt] | None:
  """Lift a nested causal stencil ``ForRange`` nest (rank >= 2) into N-D ``ssa.Recur``."""
  if len(outer.carries) != 1 or not outer.carries[0].iter_arg.is_tensor:
    return None
  if not _is_const_int(outer.step, 1):
    return None
  # Unwrap a pure nest of single-tensor-carry ForRanges (hoisting loop-invariant pure ssa.Consts)
  loops: list[ssa.ForRange] = [outer]
  hoisted_consts: list[ssa.Stmt] = []
  cur = outer
  outer_var_uids: set[int] = {outer.var.uid}
  while cur.body and isinstance(cur.body[-1], ssa.ForRange):
    pre_c = cur.body[:-1]
    nxt = cur.body[-1]
    if not (
      len(nxt.carries) == 1
      and nxt.carries[0].init is cur.carries[0].iter_arg
      and nxt.carries[0].result is cur.carries[0].next_val
      and _is_const_int(nxt.step, 1)
    ):
      break
    if not all(
      isinstance(st, ssa.Const)
      and not _expr_uses_var(st.value, outer_var_uids)
      and not _expr_uses_ssa(st.value, {cur.carries[0].iter_arg.uid})
      and not any(isinstance(n, (TensorGet, ir.Load)) for n in walk_ssa_expr(st.value))
      for st in pre_c
    ):
      break
    hoisted_consts.extend(pre_c)
    cur = nxt
    loops.append(cur)
    outer_var_uids.add(cur.var.uid)

  rank = len(loops)
  if rank < 2:
    return None
  outer_c = outer.carries[0]
  inner_c = loops[-1].carries[0]
  ty = outer_c.iter_arg.ty
  assert isinstance(ty, TensorType)
  if ty.ndim != rank:
    return None
  if _has_impure_or_control(loops[-1].body):
    return None
  if not loops[-1].body or not isinstance(loops[-1].body[-1], SetItem):
    return None
  si = loops[-1].body[-1]
  idxs = tuple(lp.var for lp in loops)
  if not (
    si.result is inner_c.next_val
    and si.base is inner_c.iter_arg
    and len(si.coords) == rank
    and all(isinstance(ce, ir.Var) and ce.uid == iv.uid for ce, iv in zip(si.coords, idxs))
  ):
    return None

  # Form 4B: Padded causal stencil `for i in range(s0, D0): for j in range(s1, D1): dp[i, j] = ... dp[i+d0, j+d1] ...`
  # where `outer_c.init` is a constant-initialized LiteralTensor and `s_k >= 1` covers all boundary lags!
  start_ints = [_const_int(lp.start) for lp in loops]
  if (
    all(sk is not None and sk >= 1 for sk in start_ints)
    and all(_same_dim(lp.stop, ty.shape[k], const_defs) for k, lp in enumerate(loops))
    and isinstance(outer_c.init, ssa.Val)
    and outer_c.init.uid in lit_inits
  ):
    s_ints = [int(sk) for sk in start_ints if sk is not None]
    bound_val = lit_inits[outer_c.init.uid]
    if isinstance(bound_val.type, ScalarType) and bound_val.type.strong is not ty.dtype.strong:
      bound_val = ir.Cast(bound_val, ty.dtype.strong)
    offsets_pad: list[tuple[int, ...]] = []
    pred_pad: dict[tuple[int, ...], ir.Var] = {}
    bad_pad = False

    def _rewrite_padded_expr(e: ir.Expr) -> ir.Expr:
      nonlocal bad_pad
      if isinstance(e, TensorGet):
        if e.tensor.uid == inner_c.iter_arg.uid:
          if len(e.coords) != rank:
            bad_pad = True
            return e
          delta_opts = [
            _extract_const_offset(ce, iv, const_defs, min_iv=sk) for ce, iv, sk in zip(e.coords, idxs, s_ints)
          ]
          if any(d is None for d in delta_opts):
            bad_pad = True
            return e
          delta = tuple(int(d) for d in delta_opts if d is not None)
          if not _is_strictly_lex_negative(delta) or any(d > 0 or s_ints[ax] + d < 0 for ax, d in enumerate(delta)):
            bad_pad = True
            return e
          if delta not in pred_pad:
            offsets_pad.append(delta)
            pred_pad[delta] = ir.Var(f"dp_p{len(offsets_pad) - 1}", ty.dtype)
          return pred_pad[delta]
        return TensorGet(e.tensor, tuple(_rewrite_padded_expr(c) for c in e.coords))
      if isinstance(e, ir.Prim):
        return ir.Prim(e.op, tuple(_rewrite_padded_expr(a) for a in e.args), e.type)
      if isinstance(e, ir.Cast):
        return ir.Cast(_rewrite_padded_expr(e.arg), e.type)
      return e

    # Substitute shifted loop vars `i_k -> start_k + k_k`
    shifted_idxs = tuple(ir.Var(f"{iv.name}_wf", Int64) for iv in idxs)
    vm_shift = {iv.uid: ops.iadd(ir.Const(sk, Int64), siv) for iv, sk, siv in zip(idxs, s_ints, shifted_idxs)}
    shifted_shape = tuple(ops.imax(ops.isub(lp.stop, ir.Const(sk, Int64)), ops.ZERO) for lp, sk in zip(loops, s_ints))

    step_pad: list[ssa.Stmt] = []
    for st in loops[-1].body[:-1]:
      if isinstance(st, ssa.Const):
        step_pad.append(
          ssa.Const(st.result, subst_ssa_expr(_rewrite_padded_expr(st.value), vm_shift, {}), ir_var=st.ir_var)
        )
      elif isinstance(st, ssa.Check):
        step_pad.append(
          ssa.Check(
            subst_ssa_expr(_rewrite_padded_expr(st.cond), vm_shift, {}),
            st.err,
            tuple(subst_ssa_expr(_rewrite_padded_expr(a), vm_shift, {}) for a in st.args),
          )
        )
      else:
        bad_pad = True
        break
    next_pad = subst_ssa_expr(_rewrite_padded_expr(si.value), vm_shift, {})
    if not bad_pad and offsets_pad:
      init_regs = tuple(RecurInitRegion((bound_val,)) for _ in offsets_pad)
      preds_pad = tuple((pred_pad[d],) for d in offsets_pad)
      # Check if `outer_c.result` is ONLY read at the final corner `(stop_0 - 1, ..., stop_{r-1} - 1)`
      # and never escapes in `fn_results` -> emit scalar-returning `ssa.Recur` (lowers to O(M) IndexWavefront!).
      res_uid = outer_c.result.uid
      escapes = any(
        (isinstance(r, ssa.Val) and r.uid == res_uid)
        or (isinstance(r, ir.ArrayResult) and isinstance(r.buf, ssa.Val) and r.buf.uid == res_uid)
        for r in fn_results
      )
      corner_const_uid: int | None = None
      if not escapes and use_counts.get(res_uid, 0) == 1:
        # Find the single TensorGet reading `outer_c.result` in `following_stmts`
        expected_corner = []
        for lp in loops:
          c_stop = const_defs.get(lp.stop.uid, lp.stop) if isinstance(lp.stop, ssa.Val) else lp.stop
          if (
            isinstance(c_stop, ir.Prim)
            and c_stop.op == "add"
            and len(c_stop.args) == 2
            and _is_const_int(c_stop.args[1], 1)
          ):
            expected_corner.append(c_stop.args[0])
          else:
            expected_corner.append(ops.isub(lp.stop, ops.ONE))
        post_cdefs = dict(const_defs)
        for fst in following_stmts:
          if isinstance(fst, ssa.Const):
            post_cdefs[fst.result.uid] = fst.value

        def _unwrap_neg_norm(ce: ir.Expr, dim_e: ir.Expr) -> ir.Expr:
          cur = post_cdefs.get(ce.uid, ce) if isinstance(ce, ssa.Val) else ce
          if (
            isinstance(cur, ir.Prim)
            and cur.op == "select"
            and len(cur.args) == 3
            and isinstance(cur.args[0], ir.Prim)
            and cur.args[0].op == "lt"
            and len(cur.args[0].args) == 2
            and _is_const_int(cur.args[0].args[1], 0)
            and _same_dim(cur.args[0].args[0], cur.args[2], post_cdefs)
            and isinstance(cur.args[1], ir.Prim)
            and cur.args[1].op == "add"
            and len(cur.args[1].args) == 2
            and _same_dim(cur.args[1].args[0], cur.args[2], post_cdefs)
            and _same_dim(cur.args[1].args[1], dim_e, post_cdefs)
          ):
            return cur.args[2]
          return cur

        for fst in following_stmts:
          if (
            isinstance(fst, ssa.Const)
            and isinstance(fst.value, TensorGet)
            and fst.value.tensor.uid == res_uid
            and len(fst.value.coords) == rank
            and all(
              _same_dim(_unwrap_neg_norm(ce, lp.stop), ec, post_cdefs)
              for ce, ec, lp in zip(fst.value.coords, expected_corner, loops)
            )
          ):
            corner_const_uid = fst.result.uid
            break
      if corner_const_uid is not None:
        wf_scalar = ssa.Val(f"{outer_c.result.name}_wf", ty.dtype)
        corner_replacements[corner_const_uid] = wf_scalar
        return [
          *hoisted_consts,
          ssa.Recur(
            shape=shifted_shape,
            indices=shifted_idxs,
            offsets=tuple(offsets_pad),
            fields=(ty.dtype,),
            init_regions=init_regs,
            step_body=step_pad,
            results=(wf_scalar,),
            predecessors=preds_pad,
            next_vals=(next_pad,),
            initial=(bound_val,),
            parallel=True,
          ),
        ]

      if not for_ad:
        return None

      recur_t = ssa.Val(f"{outer_c.result.name}_wf", TensorType(ty.dtype, shifted_shape))
      return [
        *hoisted_consts,
        ssa.Recur(
          shape=shifted_shape,
          indices=shifted_idxs,
          offsets=tuple(offsets_pad),
          fields=(ty.dtype,),
          init_regions=init_regs,
          step_body=step_pad,
          results=(recur_t,),
          predecessors=preds_pad,
          next_vals=(next_pad,),
          initial=(bound_val,),
          parallel=True,
        ),
        SetSlice(
          outer_c.result,
          outer_c.init,
          tuple(ir.Const(sk, Int64) for sk in s_ints),
          tuple(lp.stop for lp in loops),
          tuple(ops.ONE for _ in loops),
          recur_t,
        ),
      ]

  if not all(_is_const_int(lp.start, 0) and _same_dim(lp.stop, ty.shape[k], const_defs) for k, lp in enumerate(loops)):
    return None

  # Match guarded causal predecessor reads:
  #   `select(cond_in_bounds, TensorGet(inner_c.iter_arg, (i0 + d0, i1 + d1, ...)), boundary_val)`
  # where every `(d0, d1, ...)` is strictly lexicographically negative!
  idx_uids = {iv.uid for iv in idxs}
  offsets_list: list[tuple[int, ...]] = []
  init_by_offset: dict[tuple[int, ...], ir.Expr] = {}
  pred_by_offset: dict[tuple[int, ...], ir.Var] = {}
  bad = False

  def _is_inbounds_guard(cond: ir.Expr, delta: tuple[int, ...]) -> bool:
    # Accept conjunction of `i_k >= -d_k` or `i_k > (-d_k - 1)` for all axes with `d_k < 0`
    # and `i_k + d_k < D_k` for axes with `d_k > 0`.
    atoms: list[ir.Expr] = []

    def _split_and(e: ir.Expr) -> None:
      if isinstance(e, ir.Prim) and e.op == "and" and len(e.args) == 2:
        _split_and(e.args[0])
        _split_and(e.args[1])
      else:
        atoms.append(e)

    _split_and(cond)
    checked_lo: dict[int, int] = {}
    for at in atoms:
      if isinstance(at, ir.Prim) and len(at.args) == 2:
        lhs, rhs = at.args
        if isinstance(lhs, ir.Var) and (cv := _const_int(rhs)) is not None:
          for ax_i, iv in enumerate(idxs):
            if lhs.uid == iv.uid:
              if at.op == "ge":
                checked_lo[ax_i] = max(checked_lo.get(ax_i, -(10**9)), cv)
              elif at.op == "gt":
                checked_lo[ax_i] = max(checked_lo.get(ax_i, -(10**9)), cv + 1)
    for ax_i, d in enumerate(delta):
      if d < 0 and checked_lo.get(ax_i, -(10**9)) < -d:
        return False
      if d > 0:
        return False  # positive offsets require upper-bound guard too; keep strictly non-positive axes here
    return True

  def _rewrite_stencil_expr(e: ir.Expr) -> ir.Expr:
    nonlocal bad
    if isinstance(e, ir.Prim) and e.op == "select" and len(e.args) == 3:
      cond, t_br, f_br = e.args
      if isinstance(t_br, TensorGet) and t_br.tensor.uid == inner_c.iter_arg.uid and len(t_br.coords) == rank:
        delta_opts = [_extract_const_offset(ce, iv) for ce, iv in zip(t_br.coords, idxs)]
        if all(d is not None for d in delta_opts):
          delta = tuple(int(d) for d in delta_opts if d is not None)
          if (
            _is_strictly_lex_negative(delta)
            and _is_inbounds_guard(cond, delta)
            and not _expr_uses_ssa(f_br, {inner_c.iter_arg.uid})
            and not _expr_uses_var(f_br, idx_uids)
          ):
            if delta not in pred_by_offset:
              offsets_list.append(delta)
              init_by_offset[delta] = f_br
              pred_by_offset[delta] = ir.Var(f"st_p{len(offsets_list) - 1}", ty.dtype)
            elif not _same_expr(init_by_offset[delta], f_br):
              bad = True
            return pred_by_offset[delta]
    if isinstance(e, TensorGet):
      if e.tensor.uid == inner_c.iter_arg.uid:
        bad = True
      return TensorGet(e.tensor, tuple(_rewrite_stencil_expr(c) for c in e.coords))
    if isinstance(e, ir.Prim):
      return ir.Prim(e.op, tuple(_rewrite_stencil_expr(a) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ir.Cast(_rewrite_stencil_expr(e.arg), e.type)
    return e

  step_stmts: list[ssa.Stmt] = []
  for st in loops[-1].body[:-1]:
    if isinstance(st, ssa.Const):
      step_stmts.append(ssa.Const(st.result, _rewrite_stencil_expr(st.value), ir_var=st.ir_var))
    else:
      bad = True
      break
  next_val = _rewrite_stencil_expr(si.value)
  if bad or not offsets_list:
    return None

  init_regions = tuple(
    RecurInitRegion(
      (
        ir.Cast(init_by_offset[d], ty.dtype.strong)
        if isinstance(init_by_offset[d].type, ScalarType) and init_by_offset[d].type.strong is not ty.dtype.strong
        else init_by_offset[d],
      )
    )
    for d in offsets_list
  )
  preds = tuple((pred_by_offset[d],) for d in offsets_list)
  return [
    ssa.Recur(
      shape=tuple(lp.stop for lp in loops),
      indices=idxs,
      offsets=tuple(offsets_list),
      fields=(ty.dtype,),
      init_regions=init_regions,
      step_body=step_stmts,
      results=(outer_c.result,),
      predecessors=preds,
      next_vals=(next_val,),
      initial=init_regions[0].values,
      parallel=True,
    )
  ]


# ---------------------------------------------------------------------------
# Pattern 5: Indexed Associative Scatter (ForRange -> ssa.Scatter)
# ---------------------------------------------------------------------------


def _try_lift_scatter(loop: ssa.ForRange) -> list[ssa.Stmt] | None:
  """Lift ``for i in range(0, N): [if cond:] out[idx[i]] op= val`` into ``ssa.Scatter``."""
  if not loop.carries or not _is_const_int(loop.start, 0) or not _is_const_int(loop.step, 1):
    return None
  if not all(
    c.iter_arg.is_tensor and isinstance(c.iter_arg.ty, TensorType) and c.iter_arg.ty.ndim == 1 for c in loop.carries
  ):
    return None
  if _has_impure_or_control(loop.body):
    return None
  if any(isinstance(st, ssa.LiteralTensor) for st in walk_ssa_stmts(loop.body)):
    return None

  iter_to_carry = {c.iter_arg.uid: c for c in loop.carries}
  iter_uids = set(iter_to_carry)
  next_uids = {c.next_val.uid for c in loop.carries if isinstance(c.next_val, ssa.Val)}
  if len(next_uids) != len(loop.carries):
    return None

  # Unwrap optional single top-level guard `If(where, [...setitems...], [])`
  where_expr: ir.Expr | None = None
  setup_stmts: list[ssa.Stmt] = []
  inner_stmts = loop.body
  if (
    loop.body
    and isinstance(loop.body[-1], ssa.If)
    and not loop.body[-1].orelse
    and len(loop.body[-1].phis) == len(loop.carries)
    and all(
      isinstance(p.else_val, ssa.Val) and p.else_val.uid in iter_uids and p.result.uid in next_uids
      for p in loop.body[-1].phis
    )
  ):
    guard_if = loop.body[-1]
    setup_stmts = loop.body[:-1]
    if _stmts_use_ssa(setup_stmts, iter_uids) or _expr_uses_ssa(guard_if.cond, iter_uids):
      return None
    where_expr = guard_if.cond
    # Remap next_uids to phi.then_val
    carry_target_val = {}
    for p in guard_if.phis:
      assert isinstance(p.else_val, ssa.Val) and isinstance(p.then_val, ssa.Val)
      c = iter_to_carry[p.else_val.uid]
      if c.next_val is not p.result:
        return None
      carry_target_val[c.iter_arg.uid] = p.then_val
    inner_stmts = guard_if.then
  else:
    carry_target_val = {c.iter_arg.uid: c.next_val for c in loop.carries}  # type: ignore[misc]

  # Collect SetItems updating each carry tensor
  setitems: dict[int, SetItem] = {}
  setitem_ids: set[int] = set()
  for st in inner_stmts:
    if isinstance(st, SetItem) and st.base.uid in iter_uids and carry_target_val.get(st.base.uid) is st.result:
      if st.base.uid in setitems:
        return None
      setitems[st.base.uid] = st
      setitem_ids.add(id(st))
  if len(setitems) != len(loop.carries):
    return None

  extra_inner = [st for st in inner_stmts if id(st) not in setitem_ids]
  if any(isinstance(st, (SetItem, SetSlice, ssa.LiteralTensor, ssa.If)) for st in walk_ssa_stmts(extra_inner)):
    return None

  # Build local Const definition map so duplicate index normalizations compare equal
  local_consts: dict[int, ir.Expr] = {}
  for st in (*setup_stmts, *extra_inner):
    if isinstance(st, ssa.Const):
      local_consts[st.result.uid] = st.value

  def _same_local_expr(a: ir.Expr, b: ir.Expr, depth: int = 0) -> bool:
    if _same_expr(a, b):
      return True
    if depth > 6:
      return False
    if isinstance(a, ssa.Val) and a.uid in local_consts:
      return _same_local_expr(local_consts[a.uid], b, depth + 1)
    if isinstance(b, ssa.Val) and b.uid in local_consts:
      return _same_local_expr(a, local_consts[b.uid], depth + 1)
    if isinstance(a, ir.Prim) and isinstance(b, ir.Prim) and a.op == b.op and len(a.args) == len(b.args):
      return all(_same_local_expr(x, y, depth + 1) for x, y in zip(a.args, b.args))
    if isinstance(a, ir.Cast) and isinstance(b, ir.Cast) and a.type is b.type:
      return _same_local_expr(a.arg, b.arg, depth + 1)
    return False

  # Verify all SetItems share the SAME 1D destination coordinate (not depending on iter_args)
  shared_dest: ir.Expr | None = None
  for c in loop.carries:
    si = setitems[c.iter_arg.uid]
    if len(si.coords) != 1 or _expr_uses_ssa(si.coords[0], iter_uids):
      return None
    if shared_dest is None:
      shared_dest = si.coords[0]
    elif not _same_local_expr(shared_dest, si.coords[0]):
      return None
  assert shared_dest is not None
  # Avoid lifting injective `out[i] += x[i]` into Scatter (that's DOALL Map!)
  if isinstance(shared_dest, ir.Var) and shared_dest.uid == loop.var.uid:
    return None

  # Map any local `ssa.Const` loading `TensorGet(iter_k, (shared_dest,))`
  load_alias: dict[int, int] = {}  # ssa.Val.uid -> carry.iter_arg.uid
  body_out: list[ssa.Stmt] = list(setup_stmts)
  for st in extra_inner:
    if (
      isinstance(st, ssa.Const)
      and isinstance(st.value, TensorGet)
      and st.value.tensor.uid in iter_uids
      and len(st.value.coords) == 1
      and _same_local_expr(st.value.coords[0], shared_dest)
    ):
      load_alias[st.result.uid] = st.value.tensor.uid
    elif _stmts_use_ssa([st], iter_uids):
      return None
    elif where_expr is not None and isinstance(st, ssa.Check):
      body_out.append(ssa.Check(ops.lor(ops.lnot(where_expr), st.cond), st.err, st.args))
    else:
      body_out.append(st)

  # Extract combiner for each carry via general analyze_combiner_ir
  updates: list[ssa.ScatterUpdate] = []
  for c in loop.carries:
    si = setitems[c.iter_arg.uid]
    ty = c.iter_arg.ty
    assert isinstance(ty, TensorType)
    a_var = ir.Var(f"{c.result.name}_a", ty.dtype)
    b_var = ir.Var(f"{c.result.name}_b", ty.dtype)
    r_var = ir.Var(f"{c.result.name}_r", ty.dtype)
    contrib: list[ir.Expr] = []

    def _extract_sc(e: ir.Expr) -> ir.Expr | None:
      if (
        isinstance(e, TensorGet)
        and e.tensor.uid == c.iter_arg.uid
        and len(e.coords) == 1
        and _same_local_expr(e.coords[0], shared_dest)
      ):
        return a_var
      if isinstance(e, ssa.Val) and load_alias.get(e.uid) == c.iter_arg.uid:
        return a_var
      if _expr_uses_ssa(e, iter_uids | set(load_alias)):
        if isinstance(e, ir.Prim):
          args = [_extract_sc(a) for a in e.args]
          if any(a is None for a in args):
            return None
          return ir.Prim(e.op, tuple(a for a in args if a is not None), e.type)
        if isinstance(e, ir.Cast):
          arg = _extract_sc(e.arg)
          return None if arg is None else ir.Cast(arg, e.type)
        return None
      if len(contrib) >= 1:
        if _same_expr(contrib[0], e):
          return b_var
        return None
      contrib.append(e)
      return b_var

    comb_e = _extract_sc(si.value)
    if comb_e is None or len(contrib) != 1:
      return None
    val_e = contrib[0]
    if isinstance(val_e.type, ScalarType) and val_e.type.strong is not ty.dtype.strong:
      val_e = ir.Cast(val_e, ty.dtype.strong)
    if isinstance(comb_e.type, ScalarType) and comb_e.type.strong is not ty.dtype.strong:
      comb_e = ir.Cast(comb_e, ty.dtype.strong)
    # Floating-point select(cond, x, y) has asymmetric IEEE-754 NaN tie-breaking
    # and is neither associative nor commutative when NaN is present (A12).
    if ty.dtype.kind == "f" and any(isinstance(n, ir.Prim) and n.op == "select" for n in walk_ssa_expr(comb_e)):
      return None
    laws = analyze_combiner_ir([], [a_var], [b_var], [comb_e])
    if not laws:
      return None
    law = laws[0]
    if (
      law.associative
      and law.commutative
      and law.canonical_op
      in (
        "add",
        "mul",
        "min",
        "max",
        "bitand",
        "bitor",
        "bitxor",
        "and",
        "or",
        "xor",
      )
    ):
      updates.append(ssa.ScatterUpdate(val_e, law.canonical_op, fold=None, associative=True, commutative=True))
    elif comb_e is b_var:
      updates.append(ssa.ScatterUpdate(val_e, "assign", fold=None, associative=True, commutative=False))
    elif law.associative:
      fld = ir.Fold(r_var, val_e, a_var, b_var, [], comb_e, init=None, op=None)
      updates.append(
        ssa.ScatterUpdate(val_e, "fold", fold=fld, associative=law.associative, commutative=law.commutative)
      )
    else:
      return None

  all_par = all(u.associative and u.commutative for u in updates)
  inits = tuple(c.init for c in loop.carries)
  results = tuple(c.result for c in loop.carries)
  dest_size = loop.carries[0].iter_arg.ty.shape[0]  # type: ignore[union-attr]
  safe_dest = shared_dest if where_expr is None else ops.select(where_expr, shared_dest, ops.ZERO)
  return [
    ssa.Scatter(
      shape=(loop.stop,),
      indices=(loop.var,),
      updates=tuple(updates),
      dests=(safe_dest,),
      init_tensor=inits[0] if len(inits) == 1 else inits,  # type: ignore[arg-type]
      result=results[0] if len(results) == 1 else results,
      where=where_expr,
      ordered=not all_par,
      body=body_out,
      dest_size=dest_size,
      parallel=all_par,
    )
  ]


# ---------------------------------------------------------------------------
# Bottom-up Driver: lift_ssa_loops
# ---------------------------------------------------------------------------


def lift_ssa_loops(fn: ssa.Function, *, for_ad: bool = False) -> bool:
  """Lift canonical ``ssa.ForRange`` loops inside ``fn`` into 5-op SSA ops in place.

  Returns ``True`` if any loop was lifted.
  """
  const_defs: dict[int, ir.Expr] = {}
  lit_inits: dict[int, ir.Expr] = {}
  for st in walk_ssa_stmts(fn.body):
    if isinstance(st, ssa.Const):
      const_defs[st.result.uid] = st.value
    elif isinstance(st, ssa.LiteralTensor) and isinstance(st.result.ty, TensorType):
      if st.zero:
        dt = st.result.ty.dtype
        lit_inits[st.result.uid] = ir.Const(False if dt.kind == "b" else (0.0 if dt.kind == "f" else 0), dt)
      elif st.fill_value is not None:
        lit_inits[st.result.uid] = st.fill_value
  use_counts = count_ssa_uses(fn)
  changed = False
  corner_replacements: dict[int, ssa.Val] = {}

  def _rewrite_block(block: list[ssa.Stmt]) -> list[ssa.Stmt]:
    nonlocal changed
    out: list[ssa.Stmt] = []
    for idx_b, st in enumerate(block):
      if isinstance(st, ssa.Const) and st.result.uid in corner_replacements:
        out.append(ssa.Const(st.result, corner_replacements[st.result.uid], ir_var=st.ir_var))
        continue
      if isinstance(st, ssa.ForRange):
        # First check multi-level N-D causal stencil before altering inner loop!
        lifted = _try_lift_nd_stencil(
          st, const_defs, lit_inits, use_counts, block[idx_b + 1 :], fn.results, corner_replacements, for_ad=for_ad
        )
        if lifted is not None:
          changed = True
          out.extend(lifted)
          continue
        # Bottom-up: lift inner loops inside body first
        st.body = _rewrite_block(st.body)
        # Try DOALL -> Reduce -> 1D Recur -> Scatter
        lifted = (
          _try_lift_doall(st, const_defs)
          or _try_lift_reduction(st, out)
          or _try_lift_1d_recur(st, const_defs, use_counts, for_ad=for_ad)
          or _try_lift_scatter(st)
        )
        if lifted is not None:
          changed = True
          out.extend(lifted)
          continue
        out.append(st)
      elif isinstance(st, ssa.If):
        st.then = _rewrite_block(st.then)
        st.orelse = _rewrite_block(st.orelse)
        out.append(st)
      elif isinstance(st, ssa.While):
        st.cond_body = _rewrite_block(st.cond_body)
        st.body = _rewrite_block(st.body)
        out.append(st)
      elif isinstance(st, ssa.Map):
        st.body = _rewrite_block(st.body)
        out.append(st)
      elif isinstance(st, ssa.Checkpoint):
        st.body = _rewrite_block(st.body)
        out.append(st)
      else:
        out.append(st)
    return out

  for sub in fn.subfunctions:
    if isinstance(sub, ssa.Function):
      if lift_ssa_loops(sub, for_ad=for_ad):
        changed = True
  fn.body = _rewrite_block(fn.body)
  fn._ssa_loop_lift_changed = changed
  return changed


__all__ = ["lift_ssa_loops"]
