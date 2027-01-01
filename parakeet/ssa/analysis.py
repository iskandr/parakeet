"""Shared Value-Level SSA IR analyses and cloning utilities.

Provides reusable, operator-agnostic building blocks shared across SSA
simplification, rematerialization, autodiff, and future SSA optimization passes:

* `count_ssa_uses` and `collect_ssa_defs`: use-def chains over
  `Function`.
* `collect_external_tensor_reads`: distinct external tensor inputs read
  by an SSA statement.
* `clone_ssa_block` and `clone_ssa_stmt`: general alpha-renaming
  SSA cloner supporting all 5 core SSA ops, views/mutations, and structured
  control flow.
* `ssa_expr_cost`, `ssa_block_cost`, `ssa_map_cost`, and
  `ssa_map_is_pure`: purity and compute-cost estimation.
* `is_expanding_map`: general symbolic/concrete size-and-rank expansion
  detector for pure `Map` operators.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

from ..syntax import ir
from ..transforms.analysis import _EXPENSIVE_PRIMS, CHEAP_FUSE_COST, LOOP_COST
from . import ir as ssa
from .ir import (
  RecurInitRegion,
  ScatterUpdate,
  TensorGet,
  TensorType,
  ssa_stmt_defs,
  ssa_stmt_reads,
  subst_ssa_expr,
  walk_ssa_expr,
  walk_ssa_stmts,
)

# ---------------------------------------------------------------------------
# Use-def chains and external tensor reads
# ---------------------------------------------------------------------------


def count_ssa_uses(fn: ssa.Function) -> dict[int, int]:
  """Count total occurrences of every `ssa.Val` uid across `fn.body` and `fn.results`."""
  counts: dict[int, int] = {}

  def _add_expr(e: ir.Expr) -> None:
    for node in walk_ssa_expr(e):
      if isinstance(node, ssa.Val):
        counts[node.uid] = counts.get(node.uid, 0) + 1

  for s in walk_ssa_stmts(fn.body):
    for e in ssa_stmt_reads(s):
      _add_expr(e)

  for r in fn.results:
    if isinstance(r, ir.ArrayResult):
      _add_expr(r.buf)
      _add_expr(r.offset)
      for d in r.shape:
        _add_expr(d)
      for st in r.strides:
        _add_expr(st)
    elif isinstance(r, ir.Expr):
      _add_expr(r)
  return counts


def collect_ssa_defs(fn: ssa.Function) -> dict[int, ssa.Stmt]:
  """Map every defined `ssa.Val.uid` in `fn.body` to its defining `ssa.Stmt`."""
  defs: dict[int, ssa.Stmt] = {}
  for s in walk_ssa_stmts(fn.body):
    for v in ssa_stmt_defs(s):
      defs[v.uid] = s
  return defs


def collect_external_tensor_reads(stmt: ssa.Stmt) -> list[ssa.Val]:
  """Collect distinct external tensor `ssa.Val`s read inside `stmt` in encounter order."""
  local_defs: set[int] = set()
  for sub in walk_ssa_stmts([stmt]):
    for d in ssa_stmt_defs(sub):
      local_defs.add(d.uid)
  seen: set[int] = set()
  out: list[ssa.Val] = []
  for sub in walk_ssa_stmts([stmt]):
    for e in ssa_stmt_reads(sub):
      for node in walk_ssa_expr(e):
        if isinstance(node, ssa.Val) and node.is_tensor and node.uid not in local_defs and node.uid not in seen:
          seen.add(node.uid)
          out.append(node)
  return out


# ---------------------------------------------------------------------------
# General alpha-renaming SSA cloner
# ---------------------------------------------------------------------------


def _clone_val_type(ty: ssa.ValueType, vm: dict[int, ir.Expr], sm: dict[int, ir.Expr]) -> ssa.ValueType:
  if isinstance(ty, TensorType):
    new_shape = tuple(subst_ssa_expr(d, vm, sm) for d in ty.shape)
    return TensorType(ty.dtype, new_shape)
  return ty


def _fresh_val(v: ssa.Val, vm: dict[int, ir.Expr], sm: dict[int, ir.Expr], suffix: str) -> ssa.Val:
  return ssa.Val(f"{v.name}{suffix}", _clone_val_type(v.ty, vm, sm))


def _fresh_var(v: ir.Var, suffix: str) -> ir.Var:
  return ir.Var(f"{v.name}{suffix}", v.type)


def _clone_ir_combine_block(
  stmts: list[ir.Stmt],
  vm: dict[int, ir.Expr],
  sm: dict[int, ir.Expr],
  suffix: str,
) -> list[ir.Stmt]:
  """Clone scalar IR statements inside a `Fold.combine` block with fresh local `ir.Var`s."""
  out: list[ir.Stmt] = []
  for st in stmts:
    if isinstance(st, ir.Assign):
      val = subst_ssa_expr(st.value, vm, sm)
      existing = vm.get(st.var.uid)
      if isinstance(existing, ir.Var):
        nv = existing
      else:
        nv = _fresh_var(st.var, suffix)
        vm[st.var.uid] = nv
      out.append(ir.Assign(nv, val))
    elif isinstance(st, ir.If):
      cond = subst_ssa_expr(st.cond, vm, sm)
      # Pre-bind any vars assigned in either branch so branch-merged scalars stay linked
      branch_vars: dict[int, ir.Var] = {}
      for sub in (*ir.walk_stmts(st.then), *ir.walk_stmts(st.orelse)):
        if isinstance(sub, ir.Assign) and sub.var.uid not in vm and sub.var.uid not in branch_vars:
          nv = _fresh_var(sub.var, suffix)
          branch_vars[sub.var.uid] = nv
      vm.update(branch_vars)
      then_b = _clone_ir_combine_block(st.then, dict(vm), sm, suffix)
      else_b = _clone_ir_combine_block(st.orelse, dict(vm), sm, suffix)
      out.append(ir.If(cond, then_b, else_b))
    elif isinstance(st, ir.Check):
      out.append(
        ir.Check(
          subst_ssa_expr(st.cond, vm, sm),
          st.err,
          tuple(subst_ssa_expr(a, vm, sm) for a in st.args),
        )
      )
    elif isinstance(st, ir.Comment):
      out.append(ir.Comment(st.text))
    else:
      out.append(st)
  return out


def _clone_fold(
  f: ir.Fold,
  outer_vm: dict[int, ir.Expr],
  outer_sm: dict[int, ir.Expr],
  body_vm: dict[int, ir.Expr],
  body_sm: dict[int, ir.Expr],
  suffix: str,
) -> ir.Fold:
  new_a = _fresh_var(f.a, suffix)
  new_b = _fresh_var(f.b, suffix)
  new_res = _fresh_var(f.result, suffix)
  comb_vm = dict(outer_vm)
  comb_vm[f.a.uid] = new_a
  comb_vm[f.b.uid] = new_b
  carry_triples: list[tuple[ir.Carry, ir.Var, ir.Var, ir.Var]] = []
  for c in f.carries:
    ca = _fresh_var(c.a, suffix)
    cb = _fresh_var(c.b, suffix)
    cr = _fresh_var(c.result, suffix)
    comb_vm[c.a.uid] = ca
    comb_vm[c.b.uid] = cb
    carry_triples.append((c, ca, cb, cr))
  new_combine = _clone_ir_combine_block(f.combine, comb_vm, outer_sm, suffix)
  new_combined = subst_ssa_expr(f.combined, comb_vm, outer_sm)
  new_carries = [
    ir.Carry(
      result=cr,
      value=subst_ssa_expr(c.value, body_vm, body_sm),
      a=ca,
      b=cb,
      combined=subst_ssa_expr(c.combined, comb_vm, outer_sm),
      init=None if c.init is None else subst_ssa_expr(c.init, outer_vm, outer_sm),
    )
    for c, ca, cb, cr in carry_triples
  ]
  return ir.Fold(
    result=new_res,
    value=subst_ssa_expr(f.value, body_vm, body_sm),
    a=new_a,
    b=new_b,
    combine=new_combine,
    combined=new_combined,
    init=None if f.init is None else subst_ssa_expr(f.init, outer_vm, outer_sm),
    op=f.op,
    empty=f.empty,
    carries=new_carries,
  )


def _clone_tile_hint(
  hint: ssa.IndexTileHint | None,
  vm: dict[int, ir.Expr],
  sm: dict[int, ir.Expr],
) -> ssa.IndexTileHint | None:
  if hint is None:
    return None
  new_tile = tuple(subst_ssa_expr(t, vm, sm) if isinstance(t, ir.Expr) else t for t in hint.tile_shape)
  return ssa.IndexTileHint(tile_shape=new_tile, stages=hint.stages, monoidal_tile=hint.monoidal_tile)


def clone_ssa_stmt(
  s: ssa.Stmt,
  var_map: dict[int, ir.Expr] | None = None,
  ssa_map: dict[int, ir.Expr] | None = None,
  *,
  suffix: str = "",
) -> ssa.Stmt:
  """Clone a single SSA statement with fresh SSA/Var binders, recording its outputs in `ssa_map`."""
  vm = var_map if var_map is not None else {}
  sm = ssa_map if ssa_map is not None else {}

  if isinstance(s, ssa.Const):
    nv = _fresh_val(s.result, vm, sm, suffix)
    val = subst_ssa_expr(s.value, vm, sm)
    sm[s.result.uid] = nv
    new_ir_var = None
    if s.ir_var is not None:
      new_ir_var = ir.Var(f"{s.ir_var.name}{suffix}", s.ir_var.type)
      vm[s.ir_var.uid] = new_ir_var
    return ssa.Const(nv, val, ir_var=new_ir_var)

  if isinstance(s, ssa.Map):
    new_shape = tuple(subst_ssa_expr(d, vm, sm) for d in s.shape)
    inner_vm = dict(vm)
    inner_sm = dict(sm)
    new_indices = tuple(_fresh_var(v, suffix) for v in s.indices)
    for old_v, new_v in zip(s.indices, new_indices):
      inner_vm[old_v.uid] = new_v
    new_body = clone_ssa_block(s.body, inner_vm, inner_sm, suffix=suffix)
    new_yields = tuple(subst_ssa_expr(y, inner_vm, inner_sm) for y in s.yields)
    new_results = tuple(_fresh_val(r, vm, sm, suffix) for r in s.results)
    for old_r, new_r in zip(s.results, new_results):
      sm[old_r.uid] = new_r
    return ssa.Map(
      shape=new_shape,
      indices=new_indices,
      body=new_body,
      results=new_results,
      yields=new_yields,
      ordered=s.ordered,
      parallel=s.parallel,
      schedule_hint=_clone_tile_hint(s.schedule_hint, vm, sm),
      op_schedule=s.op_schedule,
      loc=s.loc,
    )

  if isinstance(s, ssa.Reduce):
    new_shape = tuple(subst_ssa_expr(d, vm, sm) for d in s.shape)
    inner_vm = dict(vm)
    inner_sm = dict(sm)
    new_indices = tuple(_fresh_var(v, suffix) for v in s.indices)
    for old_v, new_v in zip(s.indices, new_indices):
      inner_vm[old_v.uid] = new_v
    new_pre = clone_ssa_block(s.pre, inner_vm, inner_sm, suffix=suffix)
    new_where = None if s.where is None else subst_ssa_expr(s.where, inner_vm, inner_sm)
    new_body = clone_ssa_block(s.body, inner_vm, inner_sm, suffix=suffix)
    new_folds = tuple(_clone_fold(f, vm, sm, inner_vm, inner_sm, suffix) for f in s.folds)
    new_results = tuple(_fresh_val(r, vm, sm, suffix) for r in s.results)
    for old_r, new_r in zip(s.results, new_results):
      sm[old_r.uid] = new_r
    return ssa.Reduce(
      shape=new_shape,
      indices=new_indices,
      folds=new_folds,
      body=new_body,
      results=new_results,
      where=new_where,
      pre=new_pre,
      parallel=s.parallel,
      schedule_hint=_clone_tile_hint(s.schedule_hint, vm, sm),
      op_schedule=s.op_schedule,
      loc=s.loc,
    )

  if isinstance(s, ssa.Recur):
    new_shape = tuple(subst_ssa_expr(d, vm, sm) for d in s.shape)
    new_band = None if s.band is None else subst_ssa_expr(s.band, vm, sm)
    new_initial = tuple(subst_ssa_expr(e, vm, sm) for e in s.initial)
    inner_vm = dict(vm)
    inner_sm = dict(sm)
    new_indices = tuple(_fresh_var(v, suffix) for v in s.indices)
    for old_v, new_v in zip(s.indices, new_indices):
      inner_vm[old_v.uid] = new_v
    new_init_regions: list[RecurInitRegion] = []
    for reg in s.init_regions:
      r_vm = dict(inner_vm)
      r_sm = dict(inner_sm)
      r_body = clone_ssa_block(reg.body, r_vm, r_sm, suffix=suffix)
      r_vals = tuple(subst_ssa_expr(v, r_vm, r_sm) for v in reg.values)
      new_init_regions.append(RecurInitRegion(values=r_vals, body=r_body))
    new_preds: list[tuple[ir.Var, ...]] = []
    for grp in s.predecessors:
      ngrp = tuple(_fresh_var(v, suffix) for v in grp)
      for old_v, new_v in zip(grp, ngrp):
        inner_vm[old_v.uid] = new_v
      new_preds.append(ngrp)
    new_step_body = clone_ssa_block(s.step_body, inner_vm, inner_sm, suffix=suffix)
    new_next_vals = tuple(subst_ssa_expr(e, inner_vm, inner_sm) for e in s.next_vals)
    new_scan_fold = None
    if s.scan_fold is not None:
      new_scan_fold = _clone_fold(s.scan_fold, vm, sm, inner_vm, inner_sm, suffix)
      inner_vm[s.scan_fold.result.uid] = new_scan_fold.result
      for oc, nc in zip(s.scan_fold.carries, new_scan_fold.carries):
        inner_vm[oc.result.uid] = nc.result
    new_scan_emit = clone_ssa_block(s.scan_emit, inner_vm, inner_sm, suffix=suffix)
    new_results = tuple(_fresh_val(r, vm, sm, suffix) for r in s.results)
    for old_r, new_r in zip(s.results, new_results):
      sm[old_r.uid] = new_r
    new_max_results: tuple[ssa.Val, ssa.Val, ssa.Val] | None = None
    if s.max_results is not None:
      mr0 = _fresh_val(s.max_results[0], vm, sm, suffix)
      mr1 = _fresh_val(s.max_results[1], vm, sm, suffix)
      mr2 = _fresh_val(s.max_results[2], vm, sm, suffix)
      sm[s.max_results[0].uid] = mr0
      sm[s.max_results[1].uid] = mr1
      sm[s.max_results[2].uid] = mr2
      new_max_results = (mr0, mr1, mr2)
    return ssa.Recur(
      shape=new_shape,
      indices=new_indices,
      offsets=s.offsets,
      fields=s.fields,
      init_regions=tuple(new_init_regions),
      step_body=new_step_body,
      results=new_results,
      band=new_band,
      predecessors=tuple(new_preds),
      next_vals=new_next_vals,
      initial=new_initial,
      normal=s.normal,
      scan_fold=new_scan_fold,
      scan_emit=new_scan_emit,
      legacy_edges=s.legacy_edges,
      track_max=s.track_max,
      max_results=new_max_results,
      parallel=s.parallel,
      schedule_hint=_clone_tile_hint(s.schedule_hint, vm, sm),
      op_schedule=s.op_schedule,
      loc=s.loc,
    )

  if isinstance(s, ssa.Expand):
    new_shape = tuple(subst_ssa_expr(d, vm, sm) for d in s.shape)
    cnt_vm = dict(vm)
    cnt_sm = dict(sm)
    new_indices = tuple(_fresh_var(v, suffix) for v in s.indices)
    for old_v, new_v in zip(s.indices, new_indices):
      cnt_vm[old_v.uid] = new_v
    new_count_body = clone_ssa_block(s.count_body, cnt_vm, cnt_sm, suffix=suffix)
    new_count_expr = None if s.count_expr is None else subst_ssa_expr(s.count_expr, cnt_vm, cnt_sm)
    new_keep_expr = None if s.keep_expr is None else subst_ssa_expr(s.keep_expr, cnt_vm, cnt_sm)
    emit_vm = dict(cnt_vm)
    emit_sm = dict(cnt_sm)
    new_emit_index: ir.Var | None = None
    if s.emit_index is not None:
      new_emit_index = _fresh_var(s.emit_index, suffix)
      emit_vm[s.emit_index.uid] = new_emit_index
    new_emit_body = clone_ssa_block(s.emit_body, emit_vm, emit_sm, suffix=suffix)
    new_emit_exprs = tuple(subst_ssa_expr(e, emit_vm, emit_sm) for e in s.emit_exprs)
    # Create total_result first so flat_result TensorType shapes referencing total_result remap cleanly
    new_total = _fresh_val(s.total_result, vm, sm, suffix)
    sm[s.total_result.uid] = new_total
    new_offsets: ssa.Val | None = None
    if s.offsets_result is not None:
      new_offsets = _fresh_val(s.offsets_result, vm, sm, suffix)
      sm[s.offsets_result.uid] = new_offsets
    if isinstance(s.flat_result, ssa.Val):
      nf = _fresh_val(s.flat_result, vm, sm, suffix)
      sm[s.flat_result.uid] = nf
      new_flat: ssa.Val | tuple[ssa.Val, ...] = nf
    else:
      nfs = tuple(_fresh_val(r, vm, sm, suffix) for r in s.flat_result)
      for old_r, new_r in zip(s.flat_result, nfs):
        sm[old_r.uid] = new_r
      new_flat = nfs
    return ssa.Expand(
      shape=new_shape,
      indices=new_indices,
      count_body=new_count_body,
      emit_body=new_emit_body,
      flat_result=new_flat,
      offsets_result=new_offsets,
      total_result=new_total,
      count_expr=new_count_expr,
      emit_index=new_emit_index,
      emit_exprs=new_emit_exprs,
      is_filter=s.is_filter,
      keep_expr=new_keep_expr,
      parallel=s.parallel,
      schedule_hint=_clone_tile_hint(s.schedule_hint, vm, sm),
      op_schedule=s.op_schedule,
      loc=s.loc,
    )

  if isinstance(s, ssa.Scatter):
    new_shape = tuple(subst_ssa_expr(d, vm, sm) for d in s.shape)
    inner_vm = dict(vm)
    inner_sm = dict(sm)
    new_indices = tuple(_fresh_var(v, suffix) for v in s.indices)
    for old_v, new_v in zip(s.indices, new_indices):
      inner_vm[old_v.uid] = new_v
    new_body = clone_ssa_block(s.body, inner_vm, inner_sm, suffix=suffix)
    new_dests = tuple(subst_ssa_expr(d, inner_vm, inner_sm) for d in s.dests)
    new_where = None if s.where is None else subst_ssa_expr(s.where, inner_vm, inner_sm)
    new_dest_size = None if s.dest_size is None else subst_ssa_expr(s.dest_size, vm, sm)
    new_updates = tuple(
      ScatterUpdate(
        value=subst_ssa_expr(u.value, inner_vm, inner_sm),
        op=u.op,
        fold=None if u.fold is None else _clone_fold(u.fold, vm, sm, inner_vm, inner_sm, suffix),
        associative=u.associative,
        commutative=u.commutative,
      )
      for u in s.updates
    )
    if isinstance(s.init_tensor, ssa.Val):
      it = subst_ssa_expr(s.init_tensor, vm, sm)
      assert isinstance(it, ssa.Val)
      new_init: ssa.Val | tuple[ssa.Val, ...] = it
    else:
      its = []
      for t in s.init_tensor:
        nt = subst_ssa_expr(t, vm, sm)
        assert isinstance(nt, ssa.Val)
        its.append(nt)
      new_init = tuple(its)
    if isinstance(s.result, ssa.Val):
      nr = _fresh_val(s.result, vm, sm, suffix)
      sm[s.result.uid] = nr
      new_res: ssa.Val | tuple[ssa.Val, ...] = nr
    else:
      nrs = tuple(_fresh_val(r, vm, sm, suffix) for r in s.result)
      for old_r, new_r in zip(s.result, nrs):
        sm[old_r.uid] = new_r
      new_res = nrs
    return ssa.Scatter(
      shape=new_shape,
      indices=new_indices,
      updates=new_updates,
      dests=new_dests,
      init_tensor=new_init,
      result=new_res,
      where=new_where,
      ordered=s.ordered,
      body=new_body,
      dest_size=new_dest_size,
      parallel=s.parallel,
      injective=s.injective,
      schedule_hint=_clone_tile_hint(s.schedule_hint, vm, sm),
      op_schedule=s.op_schedule,
      loc=s.loc,
    )

  if isinstance(s, ssa.SliceView):
    new_base = subst_ssa_expr(s.base, vm, sm)
    new_vo = None if s.view_of is None else subst_ssa_expr(s.view_of, vm, sm)
    assert isinstance(new_base, ssa.Val)
    assert new_vo is None or isinstance(new_vo, ssa.Val)
    nv = _fresh_val(s.result, vm, sm, suffix)
    sm[s.result.uid] = nv
    return ssa.SliceView(
      result=nv,
      base=new_base,
      starts=tuple(subst_ssa_expr(e, vm, sm) for e in s.starts),
      stops=tuple(subst_ssa_expr(e, vm, sm) for e in s.stops),
      steps=tuple(subst_ssa_expr(e, vm, sm) for e in s.steps),
      view_of=new_vo,
    )

  if isinstance(s, ssa.SetItem):
    new_base = subst_ssa_expr(s.base, vm, sm)
    assert isinstance(new_base, ssa.Val)
    nv = _fresh_val(s.result, vm, sm, suffix)
    sm[s.result.uid] = nv
    return ssa.SetItem(
      result=nv,
      base=new_base,
      coords=tuple(subst_ssa_expr(c, vm, sm) for c in s.coords),
      value=subst_ssa_expr(s.value, vm, sm),
    )

  if isinstance(s, ssa.SetSlice):
    new_base = subst_ssa_expr(s.base, vm, sm)
    assert isinstance(new_base, ssa.Val)
    nv = _fresh_val(s.result, vm, sm, suffix)
    sm[s.result.uid] = nv
    return ssa.SetSlice(
      result=nv,
      base=new_base,
      starts=tuple(subst_ssa_expr(e, vm, sm) for e in s.starts),
      stops=tuple(subst_ssa_expr(e, vm, sm) for e in s.stops),
      steps=tuple(subst_ssa_expr(e, vm, sm) for e in s.steps),
      value=subst_ssa_expr(s.value, vm, sm),
    )

  if isinstance(s, ssa.LiteralTensor):
    nv = _fresh_val(s.result, vm, sm, suffix)
    sm[s.result.uid] = nv
    nb = None
    if s.backing_buf is not None:
      nb = _fresh_var(s.backing_buf, suffix)
      vm[s.backing_buf.uid] = nb
    return ssa.LiteralTensor(
      result=nv,
      fill_value=None if s.fill_value is None else subst_ssa_expr(s.fill_value, vm, sm),
      zero=s.zero,
      stack=s.stack,
      backing_buf=nb,
    )

  if isinstance(s, ssa.Check):
    return ssa.Check(
      cond=subst_ssa_expr(s.cond, vm, sm),
      err=s.err,
      args=tuple(subst_ssa_expr(a, vm, sm) for a in s.args),
    )

  if isinstance(s, ssa.If):
    new_cond = subst_ssa_expr(s.cond, vm, sm)
    then_vm, then_sm = dict(vm), dict(sm)
    else_vm, else_sm = dict(vm), dict(sm)
    new_then = clone_ssa_block(s.then, then_vm, then_sm, suffix=suffix)
    new_else = clone_ssa_block(s.orelse, else_vm, else_sm, suffix=suffix)
    new_phis: list[ssa.Phi] = []
    for p in s.phis:
      nr = _fresh_val(p.result, vm, sm, suffix)
      tv = subst_ssa_expr(p.then_val, then_vm, then_sm)
      ev = subst_ssa_expr(p.else_val, else_vm, else_sm)
      sm[p.result.uid] = nr
      new_phis.append(ssa.Phi(nr, tv, ev))
    return ssa.If(cond=new_cond, then=new_then, orelse=new_else, phis=tuple(new_phis))

  if isinstance(s, ssa.ForRange):
    new_start = subst_ssa_expr(s.start, vm, sm)
    new_stop = subst_ssa_expr(s.stop, vm, sm)
    new_step = subst_ssa_expr(s.step, vm, sm)
    inner_vm = dict(vm)
    inner_sm = dict(sm)
    new_var = _fresh_var(s.var, suffix)
    inner_vm[s.var.uid] = new_var
    carry_inits: list[tuple[ssa.LoopCarry, ir.Expr, ssa.Val]] = []
    for c in s.carries:
      ni = subst_ssa_expr(c.init, vm, sm)
      nia = _fresh_val(c.iter_arg, vm, sm, suffix)
      inner_sm[c.iter_arg.uid] = nia
      carry_inits.append((c, ni, nia))
    new_body = clone_ssa_block(s.body, inner_vm, inner_sm, suffix=suffix)
    new_carries: list[ssa.LoopCarry] = []
    for c, ni, nia in carry_inits:
      nnv = subst_ssa_expr(c.next_val, inner_vm, inner_sm)
      nr = _fresh_val(c.result, vm, sm, suffix)
      sm[c.result.uid] = nr
      new_carries.append(ssa.LoopCarry(init=ni, iter_arg=nia, next_val=nnv, result=nr))
    return ssa.ForRange(
      var=new_var,
      start=new_start,
      stop=new_stop,
      step=new_step,
      body=new_body,
      simd=s.simd,
      reduction=s.reduction,
      scope=None,
      carries=tuple(new_carries),
    )

  if isinstance(s, ssa.While):
    inner_vm = dict(vm)
    inner_sm = dict(sm)
    carry_inits_w: list[tuple[ssa.LoopCarry, ir.Expr, ssa.Val]] = []
    for c in s.carries:
      ni = subst_ssa_expr(c.init, vm, sm)
      nia = _fresh_val(c.iter_arg, vm, sm, suffix)
      inner_sm[c.iter_arg.uid] = nia
      carry_inits_w.append((c, ni, nia))
    new_cond_body = clone_ssa_block(s.cond_body, inner_vm, inner_sm, suffix=suffix)
    new_cond = None if s.cond is None else subst_ssa_expr(s.cond, inner_vm, inner_sm)
    new_body = clone_ssa_block(s.body, inner_vm, inner_sm, suffix=suffix)
    new_carries_w: list[ssa.LoopCarry] = []
    for c, ni, nia in carry_inits_w:
      nnv = subst_ssa_expr(c.next_val, inner_vm, inner_sm)
      nr = _fresh_val(c.result, vm, sm, suffix)
      sm[c.result.uid] = nr
      new_carries_w.append(ssa.LoopCarry(init=ni, iter_arg=nia, next_val=nnv, result=nr))
    return ssa.While(
      body=new_body,
      scope=None,
      cond=new_cond,
      cond_body=new_cond_body,
      carries=tuple(new_carries_w),
    )

  if isinstance(s, ssa.StopGrad):
    nv = _fresh_val(s.result, vm, sm, suffix)
    val = subst_ssa_expr(s.value, vm, sm)
    sm[s.result.uid] = nv
    return ssa.StopGrad(nv, val)

  if isinstance(s, ssa.Checkpoint):
    inner_vm, inner_sm = dict(vm), dict(sm)
    new_body = clone_ssa_block(s.body, inner_vm, inner_sm, suffix=suffix)
    new_yields = tuple(subst_ssa_expr(y, inner_vm, inner_sm) for y in s.yields)
    new_res_list: list[ssa.Val | None] = [None] * len(s.results)
    for idx_r, r in enumerate(s.results):
      if r.is_scalar:
        nr = _fresh_val(r, vm, sm, suffix)
        new_res_list[idx_r] = nr
        sm[r.uid] = nr
    for idx_r, r in enumerate(s.results):
      if not r.is_scalar:
        nr = _fresh_val(r, vm, sm, suffix)
        new_res_list[idx_r] = nr
        sm[r.uid] = nr
    new_results = tuple(nr for nr in new_res_list if nr is not None)
    return ssa.Checkpoint(body=new_body, results=new_results, yields=new_yields)

  if isinstance(s, ssa.CustomAD):
    inner_vm, inner_sm = dict(vm), dict(sm)
    new_inputs = tuple(subst_ssa_expr(a, vm, sm) for a in s.inputs)
    new_body = clone_ssa_block(s.primal_body, inner_vm, inner_sm, suffix=suffix)
    new_py = tuple(subst_ssa_expr(y, inner_vm, inner_sm) for y in s.primal_yields)
    new_ry = tuple(subst_ssa_expr(y, inner_vm, inner_sm) for y in s.residual_yields)
    # Clone scalar outputs/residuals first so tensor output shapes referencing exported dim scalars
    # resolve to the freshly cloned SSA dim values.
    new_outs_list: list[ssa.Val | None] = [None] * len(s.outputs)
    new_res_list_c: list[ssa.Val | None] = [None] * len(s.residuals)
    for idx_r, r in enumerate(s.outputs):
      if r.is_scalar:
        nr = _fresh_val(r, vm, sm, suffix)
        new_outs_list[idx_r] = nr
        sm[r.uid] = nr
    for idx_r, r in enumerate(s.residuals):
      if r.is_scalar:
        nr = _fresh_val(r, vm, sm, suffix)
        new_res_list_c[idx_r] = nr
        sm[r.uid] = nr
    for idx_r, r in enumerate(s.outputs):
      if not r.is_scalar:
        nr = _fresh_val(r, vm, sm, suffix)
        new_outs_list[idx_r] = nr
        sm[r.uid] = nr
    for idx_r, r in enumerate(s.residuals):
      if not r.is_scalar:
        nr = _fresh_val(r, vm, sm, suffix)
        new_res_list_c[idx_r] = nr
        sm[r.uid] = nr
    new_outs = tuple(nr for nr in new_outs_list if nr is not None)
    new_res = tuple(nr for nr in new_res_list_c if nr is not None)
    return ssa.CustomAD(
      name=s.name,
      inputs=new_inputs,
      outputs=new_outs,
      primal_body=new_body,
      primal_yields=new_py,
      residuals=new_res,
      residual_yields=new_ry,
      vjp_rule=s.vjp_rule,
      jvp_rule=s.jvp_rule,
    )

  if isinstance(s, ssa.CallSub):
    new_args = tuple(subst_ssa_expr(a, vm, sm) for a in s.args)
    new_outs_list: list[ssa.Val | None] = [None] * len(s.outs)
    for k, o in enumerate(s.outs):
      if o.is_scalar:
        no = _fresh_val(o, vm, sm, suffix)
        sm[o.uid] = no
        new_outs_list[k] = no
    for k, o in enumerate(s.outs):
      if new_outs_list[k] is None:
        no = _fresh_val(o, vm, sm, suffix)
        sm[o.uid] = no
        new_outs_list[k] = no
    return ssa.CallSub(sub_idx=s.sub_idx, args=new_args, outs=tuple(new_outs_list), slot_base=s.slot_base, ir_outs=())  # type: ignore[arg-type]

  if isinstance(s, ssa.BridgeFromBuf):
    nv = _fresh_val(s.result, vm, sm, suffix)
    sm[s.result.uid] = nv
    nb = subst_ssa_expr(s.buf, vm, sm)
    assert isinstance(nb, ir.Var)
    return ssa.BridgeFromBuf(
      result=nv,
      buf=nb,
      offset=subst_ssa_expr(s.offset, vm, sm),
      strides=None if s.strides is None else tuple(subst_ssa_expr(e, vm, sm) for e in s.strides),
      writable=s.writable,
    )

  if isinstance(s, ssa.BridgeToBuf):
    nt = subst_ssa_expr(s.tensor, vm, sm)
    if s.define_buf:
      nb: ir.Expr = _fresh_var(s.buf, suffix)
      vm[s.buf.uid] = nb
    else:
      nb = subst_ssa_expr(s.buf, vm, sm)
    assert isinstance(nt, ssa.Val) and isinstance(nb, ir.Var)
    return ssa.BridgeToBuf(
      tensor=nt,
      buf=nb,
      offset=None if s.offset is None else subst_ssa_expr(s.offset, vm, sm),
      strides=None if s.strides is None else tuple(subst_ssa_expr(e, vm, sm) for e in s.strides),
      define_buf=s.define_buf,
    )

  if isinstance(s, ssa.LegacyStmt):
    return ssa.LegacyStmt(_subst_legacy_ir_stmt(s.stmt, vm, sm))

  return s


_UNSET = object()


def rebuild_index_scatter(
  s: ir.IndexScatter,
  *,
  subst_expr: Callable[[ir.Expr], ir.Expr],
  subst_buf: Callable[[ir.Var], ir.Var],
  subst_stmt: Callable[[ir.Stmt], ir.Stmt],
  subst_fold: Callable[[ir.Fold], ir.Fold],
  index: tuple[ir.Var, ...] | None = None,
  scope: ir.Scope | None = None,
  schedule_hint: Any = _UNSET,
) -> ir.IndexScatter:
  """Reconstruct an `ir.IndexScatter` using named fields, preserving per-update `target`
  overrides, `where`, `parallel`, `loc`, `schedule`, and `schedule_hint`."""
  if schedule_hint is _UNSET:
    hint = s.schedule_hint
    if isinstance(hint, ssa.IndexTileHint):
      hint = ssa.IndexTileHint(
        tile_shape=tuple(subst_expr(t) if isinstance(t, ir.Expr) else t for t in hint.tile_shape),
        stages=hint.stages,
        monoidal_tile=hint.monoidal_tile,
      )
  else:
    hint = schedule_hint
  return ir.IndexScatter(
    shape=tuple(subst_expr(d) for d in s.shape),
    index=s.index if index is None else index,
    body=[subst_stmt(st) for st in s.body],
    dest_size=subst_expr(s.dest_size),
    target=subst_expr(s.target),
    updates=[
      ir.ScatterUpdate(
        buf=subst_buf(u.buf),
        value=subst_expr(u.value),
        op=u.op,
        fold=None if u.fold is None else subst_fold(u.fold),
        associative=u.associative,
        commutative=u.commutative,
        target=None if u.target is None else subst_expr(u.target),
      )
      for u in s.updates
    ],
    scope=s.scope if scope is None else scope,
    parallel=s.parallel,
    loc=s.loc,
    where=None if s.where is None else subst_expr(s.where),
    schedule=s.schedule,
    schedule_hint=hint,
  )


def _subst_legacy_ir_stmt(s: ir.Stmt, vm: dict[int, ir.Expr], sm: dict[int, ir.Expr]) -> ir.Stmt:
  """Substitute outer `vm`/`sm` into an opaque `ssa.LegacyStmt` (e.g. inside `CustomAD.primal_body`)."""

  def se(e: ir.Expr) -> ir.Expr:
    return subst_ssa_expr(e, vm, sm)

  def sv(v: ir.Var) -> ir.Var:
    mapped = se(v)
    return mapped if isinstance(mapped, ir.Var) else v

  def sf(f: ir.Fold) -> ir.Fold:
    return ir.Fold(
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

  if isinstance(s, ir.Assign):
    return ir.Assign(sv(s.var), se(s.value))
  if isinstance(s, ir.Alloc):
    return ir.Alloc(sv(s.var), se(s.count), s.zero, s.stack)
  if isinstance(s, ir.Store):
    return ir.Store(sv(s.buf), se(s.index), se(s.value), s.atomic)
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
      [sf(f) for f in s.folds],
      s.scope,
      s.home,
      s.parallel,
      s.loc,
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.pre],
      None if s.where is None else se(s.where),
      schedule=s.schedule,
    )
  if isinstance(s, ir.IndexScan):
    return ir.IndexScan(
      se(s.n),
      s.index,
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.body],
      sf(s.fold),
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.emit],
      s.scope,
      s.parallel,
      s.loc,
      schedule=s.schedule,
    )
  if isinstance(s, ir.IndexFilter):
    return ir.IndexFilter(
      se(s.n),
      s.index,
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.body],
      se(s.keep),
      sv(s.out),
      sv(s.count),
      s.scope,
      s.parallel,
      s.loc,
      schedule=s.schedule,
    )
  if isinstance(s, ir.IndexExpand):
    return ir.IndexExpand(
      se(s.n),
      s.index,
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.count_body],
      se(s.count),
      s.emit_index,
      [_subst_legacy_ir_stmt(st, vm, sm) for st in s.emit_body],
      [(sv(b), se(val)) for b, val in s.values],
      sv(s.offsets),
      sv(s.total),
      s.count_scope,
      s.emit_scope,
      s.parallel,
      s.loc,
      schedule=s.schedule,
    )
  if isinstance(s, ir.IndexScatter):
    return rebuild_index_scatter(
      s,
      subst_expr=se,
      subst_buf=sv,
      subst_stmt=lambda st: _subst_legacy_ir_stmt(st, vm, sm),
      subst_fold=sf,
    )
  if isinstance(s, ir.IndexTile):
    from dataclasses import replace as _dc_replace

    def _subst_stage(st: ir.TileStage) -> ir.TileStage:
      return ir.TileStage(
        sv(st.buf),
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
        mask_buf=None if mt.mask_buf is None else sv(mt.mask_buf),
        mask_index=None if mt.mask_index is None else se(mt.mask_index),
        mask_fill=None if mt.mask_fill is None else se(mt.mask_fill),
        tile_false_guard=None if mt.tile_false_guard is None else se(mt.tile_false_guard),
        tile_true_guard=None if mt.tile_true_guard is None else se(mt.tile_true_guard),
        tile_origin_vars=mt.tile_origin_vars,
        out_bufs={k: sv(v) for k, v in mt.out_bufs.items()},
        aux_exprs={k: se(v) for k, v in mt.aux_exprs.items()},
        split_k=mt.split_k,
      )
    return _dc_replace(
      s,
      shape=tuple(se(d) for d in s.shape),
      tile_shape=tuple(None if ts is None else se(ts) for ts in s.tile_shape),
      stages=new_stages,
      body=[_subst_legacy_ir_stmt(st, vm, sm) for st in s.body],
      monoidal_tile=mt,
    )
  if isinstance(s, ir.Release):
    return ir.Release(sv(s.var))
  if isinstance(s, ir.Incref):
    return ir.Incref(se(s.buf))
  if isinstance(s, ir.CallSub):
    return ir.CallSub(s.sub_idx, tuple(se(a) for a in s.args), tuple(sv(o) for o in s.outs), s.slot_base)
  return s


def clone_ssa_block(
  block: list[ssa.Stmt],
  var_map: dict[int, ir.Expr] | None = None,
  ssa_map: dict[int, ir.Expr] | None = None,
  *,
  suffix: str = "",
) -> list[ssa.Stmt]:
  """Clone an SSA statement block with fresh SSA/Var binders.

  Populates `ssa_map` (if provided) with `{orig_val.uid: fresh_val}` for
  statements defined directly in `block`, while keeping nested loop/operator
  binders scoped to their own inner blocks.
  """
  vm = var_map if var_map is not None else {}
  sm = ssa_map if ssa_map is not None else {}
  return [clone_ssa_stmt(st, vm, sm, suffix=suffix) for st in block]


# ---------------------------------------------------------------------------
# Purity & Cost Estimation
# ---------------------------------------------------------------------------


def ssa_expr_cost(e: ir.Expr) -> int:
  """Approximate scalar compute cost of an SSA expression (aligned with middle-end `expr_cost`)."""
  cost = 0
  for node in walk_ssa_expr(e):
    if isinstance(node, (TensorGet, ir.Load)):
      cost += 2
    elif isinstance(node, ir.Prim):
      cost += 12 if node.op in _EXPENSIVE_PRIMS else 1
    elif isinstance(node, ir.RtCall):
      cost += 12
  return cost


def ssa_block_cost(stmts: list[ssa.Stmt]) -> int:
  """Approximate compute cost of a straight-line SSA block; returns `LOOP_COST` for control flow or inner ops."""
  total = 0
  for s in stmts:
    if isinstance(s, ssa.Const):
      total += ssa_expr_cost(s.value)
    elif isinstance(s, ssa.Check):
      total += ssa_expr_cost(s.cond)
    elif isinstance(s, ssa.StopGrad):
      total += ssa_expr_cost(s.value)
    else:
      return LOOP_COST
  return total


def ssa_map_cost(m: ssa.Map) -> int:
  """Approximate per-element compute cost of an `ssa.Map`."""
  bc = ssa_block_cost(m.body)
  if bc >= LOOP_COST:
    return LOOP_COST
  return bc + sum(ssa_expr_cost(y) for y in m.yields)


def _expr_is_pure_ssa(e: ir.Expr) -> bool:
  for node in walk_ssa_expr(e):
    if isinstance(node, ir.RtCall) and not node.pure:
      return False
    if isinstance(node, ir.Load):
      return False
  return True


def _stmts_are_pure_ssa(stmts: list[ssa.Stmt]) -> bool:
  for s in stmts:
    if isinstance(s, (ssa.Const, ssa.StopGrad)):
      if not _expr_is_pure_ssa(s.value):
        return False
    elif isinstance(s, ssa.If):
      if not _expr_is_pure_ssa(s.cond):
        return False
      if not (_stmts_are_pure_ssa(s.then) and _stmts_are_pure_ssa(s.orelse)):
        return False
      for p in s.phis:
        if not (_expr_is_pure_ssa(p.then_val) and _expr_is_pure_ssa(p.else_val)):
          return False
    elif isinstance(s, ssa.Reduce):
      if s.where is not None and not _expr_is_pure_ssa(s.where):
        return False
      if not (_stmts_are_pure_ssa(s.pre) and _stmts_are_pure_ssa(s.body)):
        return False
      for e in ssa_stmt_reads(s):
        if not _expr_is_pure_ssa(e):
          return False
    elif isinstance(s, ssa.Map):
      if not ssa_map_is_pure(s):
        return False
    else:
      # Reject Check, LegacyStmt, Bridge*, CallSub, SetItem, SetSlice,
      # Scatter, Expand, Recur, LiteralTensor, SliceView, ForRange, While, etc.
      return False
  return True


def ssa_map_is_pure(m: ssa.Map) -> bool:
  """Return True iff `m` is an unordered, side-effect-free, check-free pure value-level `ssa.Map`."""
  if m.ordered:
    return False
  if not all(_expr_is_pure_ssa(d) for d in m.shape):
    return False
  if not all(_expr_is_pure_ssa(y) for y in m.yields):
    return False
  return _stmts_are_pure_ssa(m.body)


# ---------------------------------------------------------------------------
# General Expanding-Map Detection
# ---------------------------------------------------------------------------


def _const_int(e: ir.Expr) -> int | None:
  if isinstance(e, ir.Const) and isinstance(e.value, int) and not isinstance(e.value, bool):
    return int(e.value)
  return None


def _shape_numel_const(shape: tuple[ir.Expr, ...]) -> int | None:
  acc = 1
  for d in shape:
    ci = _const_int(d)
    if ci is None or ci < 0:
      return None
    acc *= ci
  return acc


def _dim_key(e: ir.Expr) -> tuple:
  ci = _const_int(e)
  if ci is not None:
    return ("c", ci)
  if isinstance(e, ssa.Val):
    return ("s", e.uid)
  if isinstance(e, ir.Var):
    return ("v", e.uid)
  if isinstance(e, ir.Cast):
    return ("cast", e.type.name, _dim_key(e.arg))
  if isinstance(e, ir.Prim):
    args = tuple(_dim_key(a) for a in e.args)
    if e.op in ("add", "mul", "min", "max"):
      args = tuple(sorted(args, key=repr))
    return ("p", e.op, args)
  return ("o", repr(e))


def _multiset_le(small: Counter[tuple], big: Counter[tuple]) -> bool:
  return all(big.get(k, 0) >= cnt for k, cnt in small.items())


def _has_indirect_gather(m: ssa.Map) -> bool:
  """Return True if `m` performs an indirect data-dependent gather `table[idx[...]]`."""
  local_tget_vals: set[int] = set()
  for sub in walk_ssa_stmts([m]):
    if isinstance(sub, ssa.Const):
      if any(
        isinstance(n, TensorGet) or (isinstance(n, ssa.Val) and n.uid in local_tget_vals)
        for n in walk_ssa_expr(sub.value)
      ):
        local_tget_vals.add(sub.result.uid)
  for sub in walk_ssa_stmts([m]):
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


def _build_dim_context(
  fn: ssa.Function | None,
  const_defs: dict[tuple, ir.Expr] | None,
  dim_equivs: dict[tuple, tuple] | None,
) -> tuple[dict[tuple, ir.Expr], dict[tuple, tuple]]:
  cdefs: dict[tuple, ir.Expr] = dict(const_defs) if const_defs is not None else {}
  parent: dict[tuple, tuple] = dict(dim_equivs) if dim_equivs is not None else {}

  def _dfind(k: tuple) -> tuple:
    while parent.get(k, k) != k:
      parent[k] = parent.get(parent[k], parent[k])
      k = parent[k]
    return k

  if fn is not None:
    for s in fn.body:
      if isinstance(s, ssa.Const):
        cdefs.setdefault(("s", s.result.uid), s.value)
        if s.ir_var is not None:
          cdefs.setdefault(("v", s.ir_var.uid), s.value)
      elif isinstance(s, ssa.Check) and isinstance(s.cond, ir.Prim) and s.cond.op == "eq" and len(s.cond.args) == 2:
        ka, kb = _dfind(_dim_key(s.cond.args[0])), _dfind(_dim_key(s.cond.args[1]))
        if ka != kb:
          parent[kb] = ka
  return cdefs, parent


def is_expanding_map(
  m: ssa.Map,
  dim_samples: dict[int, int] | None = None,
  *,
  fn: ssa.Function | None = None,
  const_defs: dict[tuple, ir.Expr] | None = None,
  dim_equivs: dict[tuple, tuple] | None = None,
) -> bool:
  """Return True iff pure `ssa.Map` `m` produces a strictly expanding tensor relative to its inputs.

  Uses general symbolic dimension-factor multiset dominance (and optional
  `dim_samples` when available) with zero operator-specific heuristics:

  * Requires `m` to be pure (`ssa_map_is_pure`) with no indirect gather.
  * For concrete constant shapes: requires `>= 2` non-unit dimensions and
    `numel(output) > sum(numel(inp) for inp in inputs)`.
  * For symbolic shapes: requires `>= 2` non-unit symbolic dimension factors
    where no single input tensor covers the output's canonical axis multiset
    (e.g. `(M, N)` from `(M, D)` + `(N, D)` or `(B, H, T, T)` from
    `(B, H, T, D)`). When `dim_samples` resolves both output and input sizes,
    additionally requires `sample_numel(output) > sum(sample_numel(inp))`.
  """
  if not ssa_map_is_pure(m) or not m.results or _has_indirect_gather(m):
    return False
  t_shape = m.shape
  if not t_shape:
    return False

  samples = dim_samples if dim_samples is not None else (fn.dim_samples if fn is not None else None)
  cdefs, parent = _build_dim_context(fn, const_defs, dim_equivs)

  def _dfind(k: tuple) -> tuple:
    while parent.get(k, k) != k:
      parent[k] = parent.get(parent[k], parent[k])
      k = parent[k]
    return k

  def _expand_factors(d: ir.Expr, depth: int = 0) -> list[ir.Expr]:
    if depth > 8:
      return [d]
    if isinstance(d, ssa.Val):
      k = ("s", d.uid)
      if k in cdefs:
        return _expand_factors(cdefs[k], depth + 1)
    elif isinstance(d, ir.Var):
      k = ("v", d.uid)
      if k in cdefs:
        return _expand_factors(cdefs[k], depth + 1)
    if isinstance(d, ir.Prim) and d.op == "mul" and len(d.args) == 2:
      return _expand_factors(d.args[0], depth + 1) + _expand_factors(d.args[1], depth + 1)
    return [d]

  def _canon_axis_multiset(shape: tuple[ir.Expr, ...]) -> Counter[tuple]:
    c: Counter[tuple] = Counter()
    for d in shape:
      for fac in _expand_factors(d):
        if _const_int(fac) == 1:
          continue
        c[_dfind(_dim_key(fac))] += 1
    return c

  def _eval_sample_dim(d: ir.Expr, depth: int = 0) -> int | None:
    if depth > 8:
      return None
    ci = _const_int(d)
    if ci is not None:
      return ci
    if isinstance(d, ir.Var):
      if samples is not None and d.uid in samples:
        return int(samples[d.uid])
      k = ("v", d.uid)
      if k in cdefs:
        return _eval_sample_dim(cdefs[k], depth + 1)
      if samples is not None:
        root = _dfind(k)
        for k_uid, sv in samples.items():
          if _dfind(("v", k_uid)) == root:
            return int(sv)
      return None
    if isinstance(d, ssa.Val):
      k = ("s", d.uid)
      if k in cdefs:
        return _eval_sample_dim(cdefs[k], depth + 1)
      if samples is not None:
        root = _dfind(k)
        for k_uid, sv in samples.items():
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

  t_axes = _canon_axis_multiset(t_shape)
  # Require at least 2 non-unit dimension factors (excludes 1D vectors and (1, N) / (N, 1) views)
  if sum(t_axes.values()) < 2:
    return False

  inputs = collect_external_tensor_reads(m)

  # Exact concrete constant shapes
  t_numel = _shape_numel_const(t_shape)
  if t_numel is not None:
    inp_numels = [_shape_numel_const(p.ty.shape) for p in inputs if isinstance(p.ty, TensorType)]
    if all(n is not None for n in inp_numels):
      return t_numel > sum(n for n in inp_numels if n is not None)

  # Pure coordinate-generated >= 2D tensor (no input tensors)
  if not inputs:
    return True

  # Single non-reducing unary 1-to-1 map is never an expanding map
  if len(inputs) == 1 and not any(isinstance(sub, ssa.Reduce) for sub in walk_ssa_stmts(m.body)):
    tget_cnt = sum(
      1
      for sub in walk_ssa_stmts([m])
      for e in ssa_stmt_reads(sub)
      for n in walk_ssa_expr(e)
      if isinstance(n, TensorGet)
    )
    if tget_cnt <= 1:
      return False

  # Symbolic axis-multiset expansion: no single input tensor covers output's axis multiset
  for p in inputs:
    if isinstance(p.ty, TensorType) and _multiset_le(t_axes, _canon_axis_multiset(p.ty.shape)):
      return False

  # If concrete sample dimensions are known, verify output strictly exceeds total input elements
  # (every input has non-negative numel, so even a partial known sum >= output proves non-expansion).
  if samples:
    t_snum = _sample_numel(t_shape)
    if t_snum is not None:
      p_snums = [_sample_numel(p.ty.shape) for p in inputs if isinstance(p.ty, TensorType)]
      known_p_snums = [n for n in p_snums if n is not None]
      if known_p_snums and t_snum <= sum(known_p_snums):
        return False

  return True


__all__ = [
  "CHEAP_FUSE_COST",
  "LOOP_COST",
  "clone_ssa_block",
  "clone_ssa_stmt",
  "collect_external_tensor_reads",
  "collect_ssa_defs",
  "count_ssa_uses",
  "is_expanding_map",
  "rebuild_index_scatter",
  "ssa_block_cost",
  "ssa_expr_cost",
  "ssa_map_cost",
  "ssa_map_is_pure",
]
