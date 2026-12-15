"""Comprehensive tests for Single-IR Unification (#301 Part A):
- Unified scheduling annotations (``op_schedule`` + ``schedule_hint``) across all 5 core SSA ops,
  ``verify_ssa`` validation, ``bufferize_ssa_to_ir`` propagation, and ``ssa_attach_schedules``.
- 5-op Value-SSA Vertical Fusion (``ssa_fuse_vertical``).
- 5-op Value-SSA Sibling Fusion (``ssa_fuse_siblings``).
- 5-op Value-SSA Algebraic Reassociation (``ssa_algebraic_reassociate``).
- End-to-end CPU ``c`` and ``multicore`` compiled execution with ``verify=True``.
"""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.errors import InternalError
from parakeet.ndtypes import Bool, Float32, Float64, Int64
from parakeet.ssa import (
  Const,
  Expand,
  Function,
  IndexTileHint,
  LiteralTensor,
  Map,
  Recur,
  RecurInitRegion,
  Reduce,
  Scatter,
  ScatterUpdate,
  TensorGet,
  TensorType,
  Val,
  bufferize_ssa_to_ir,
  fmt_ssa_function,
  ssa_algebraic_reassociate,
  ssa_algebraic_simplify,
  ssa_attach_schedules,
  ssa_fuse_siblings,
  ssa_fuse_vertical,
  ssa_stmt_reads,
  verify_ssa,
  walk_ssa_expr,
  walk_ssa_stmts,
)
from parakeet.syntax import ir, ops
from parakeet.syntax.ir import AxisBinding, OpSchedule
from parakeet.target import TargetProfile
from parakeet.transforms.verify import verify as verify_ir
from parakeet.transforms.verify import verify_schedule


def _cpu_target() -> TargetProfile:
  return TargetProfile(kind="cpu", name="test-cpu", num_compute_units=8, vector_width=8)


def _gpu_target() -> TargetProfile:
  return TargetProfile(kind="cuda", name="test-gpu", num_compute_units=108, vector_width=32)


def _prim_fold(op: str, val: ir.Expr, init: ir.Expr | None, dtype=Float32, *, empty=None) -> ir.Fold:
  a = ir.Var("fa", dtype)
  b = ir.Var("fb", dtype)
  r = ir.Var("fr", dtype)
  return ir.Fold(r, val, a, b, [], ops.prim(op, (a, b), dtype), init, op=op, empty=empty)


def _custom_assoc_fold(val: ir.Expr, init: ir.Expr | None = None, dtype=Float64) -> ir.Fold:
  """User-defined associative & commutative combiner: ``a + b + 0.25 * a * b`` (op=None)."""
  a = ir.Var("ca", dtype)
  b = ir.Var("cb", dtype)
  r = ir.Var("cr", dtype)
  t = ir.Var("ct", dtype)
  prod = ops.prim("mul", (ops.prim("mul", (a, b), dtype), ir.Const(0.25, dtype)), dtype)
  comb = [ir.Assign(t, ops.prim("add", (a, b), dtype))]
  combined = ops.prim("add", (t, prod), dtype)
  return ir.Fold(r, val, a, b, comb, combined, init, op=None)


def _custom_nonassoc_fold(val: ir.Expr, init: ir.Expr | None = None, dtype=Float64) -> ir.Fold:
  """User-defined non-associative combiner: ``a - b``."""
  a = ir.Var("na", dtype)
  b = ir.Var("nb", dtype)
  r = ir.Var("nr", dtype)
  return ir.Fold(r, val, a, b, [], ops.prim("sub", (a, b), dtype), init, op=None)


# ---------------------------------------------------------------------------
# 1. Unified Scheduling Annotations across all 5 Core SSA Ops
# ---------------------------------------------------------------------------


def _build_all_5_ops_ssa() -> tuple[Function, dict[str, object]]:
  n_dim = ir.Var("N", Int64)
  m_dim = ir.Var("M", Int64)
  x = Val("x", TensorType(Float32, (n_dim,)))
  idx_arr = Val("idx_arr", TensorType(Int64, (n_dim,)))
  grid = Val("grid", TensorType(Float32, (n_dim, m_dim)))

  # 1. Map (1D)
  i = ir.Var("i", Int64)
  y = Val("y", TensorType(Float32, (n_dim,)))
  s_map = Map(
    shape=(n_dim,),
    indices=(i,),
    body=[],
    results=(y,),
    yields=(ops.prim("add", (TensorGet(x, (i,)), ir.Const(1.0, Float32)), Float32),),
  )

  # 2. Reduce (1D)
  j = ir.Var("j", Int64)
  red_out = Val("red_out", Float32)
  s_red = Reduce(
    shape=(n_dim,),
    indices=(j,),
    folds=(_prim_fold("add", TensorGet(y, (j,)), ir.Const(0.0, Float32)),),
    body=[],
    results=(red_out,),
    parallel=True,
  )

  # 3a. Recur (1D scan)
  k = ir.Var("k", Int64)
  scan_out = Val("scan_out", TensorType(Float32, (n_dim,)))
  s_scan = Recur(
    shape=(n_dim,),
    indices=(k,),
    offsets=((-1,),),
    fields=(Float32,),
    init_regions=(RecurInitRegion((ir.Const(0.0, Float32),)),),
    step_body=[],
    results=(scan_out,),
    scan_fold=_prim_fold("add", TensorGet(y, (k,)), ir.Const(0.0, Float32)),
    parallel=True,
  )

  # 3b. Recur (2D wavefront)
  wi, wj = ir.Var("wi", Int64), ir.Var("wj", Int64)
  p0, p1 = ir.Var("p0", Float32), ir.Var("p1", Float32)
  wf_out = Val("wf_out", Float32)
  s_wf = Recur(
    shape=(n_dim, m_dim),
    indices=(wi, wj),
    offsets=((-1, 0), (0, -1)),
    fields=(Float32,),
    init_regions=(
      RecurInitRegion((ir.Const(0.0, Float32),)),
      RecurInitRegion((ir.Const(0.0, Float32),)),
    ),
    step_body=[],
    results=(wf_out,),
    predecessors=((p0,), (p1,)),
    next_vals=(ops.prim("add", (ops.prim("max", (p0, p1), Float32), TensorGet(grid, (wi, wj))), Float32),),
    initial=(ir.Const(0.0, Float32),),
    normal=(1, 1),
    parallel=True,
  )

  # 4a. Expand (filter)
  fi = ir.Var("fi", Int64)
  f_tot = Val("f_tot", Int64)
  f_flat = Val("f_flat", TensorType(Int64, (f_tot,)))
  s_filt = Expand(
    shape=(n_dim,),
    indices=(fi,),
    count_body=[],
    emit_body=[],
    flat_result=f_flat,
    offsets_result=None,
    total_result=f_tot,
    count_expr=ir.Cast(ops.cmp("gt", TensorGet(y, (fi,)), ir.Const(0.0, Float32)), Int64),
    emit_exprs=(fi,),
    is_filter=True,
    keep_expr=ops.cmp("gt", TensorGet(y, (fi,)), ir.Const(0.0, Float32)),
  )

  # 4b. Expand (general ragged)
  ei = ir.Var("ei", Int64)
  ek = ir.Var("ek", Int64)
  e_tot = Val("e_tot", Int64)
  e_off = Val("e_off", TensorType(Int64, (ops.iadd(n_dim, ops.ONE),)))
  e_flat = Val("e_flat", TensorType(Float32, (e_tot,)))
  s_exp = Expand(
    shape=(n_dim,),
    indices=(ei,),
    count_body=[],
    emit_body=[],
    flat_result=e_flat,
    offsets_result=e_off,
    total_result=e_tot,
    count_expr=ir.Const(2, Int64),
    emit_index=ek,
    emit_exprs=(TensorGet(y, (ei,)),),
    is_filter=False,
  )

  # 5. Scatter (1D add)
  si = ir.Var("si", Int64)
  sc_init = Val("sc_init", TensorType(Float32, (n_dim,)))
  s_lit = LiteralTensor(sc_init, zero=True)
  sc_out = Val("sc_out", TensorType(Float32, (n_dim,)))
  s_scat = Scatter(
    shape=(n_dim,),
    indices=(si,),
    updates=(ScatterUpdate(TensorGet(y, (si,)), "add", associative=True, commutative=True),),
    dests=(TensorGet(idx_arr, (si,)),),
    init_tensor=sc_init,
    result=sc_out,
    dest_size=n_dim,
  )

  fn = Function(
    "all_five",
    [n_dim, m_dim, x, idx_arr, grid],
    [s_map, s_red, s_scan, s_wf, s_filt, s_exp, s_lit, s_scat],
    [red_out, wf_out, scan_out, f_flat, e_flat, sc_out],
  )
  ops_dict = {
    "map": s_map,
    "reduce": s_red,
    "scan": s_scan,
    "wavefront": s_wf,
    "filter": s_filt,
    "expand": s_exp,
    "scatter": s_scat,
  }
  return fn, ops_dict


def test_verify_ssa_schedule_annotations_all_5_ops():
  # Positive case: attach CPU and GPU schedules across all 5 ops and verify
  for target, exp_disp in ((_cpu_target(), AxisBinding.THREAD_POOL), (_gpu_target(), AxisBinding.GPU_GRID)):
    fn, ops_dict = _build_all_5_ops_ssa()
    verify_ssa(fn, "before schedule")
    ssa_attach_schedules(fn, target=target)
    verify_ssa(fn, f"after ssa_attach_schedules({target.kind})")
    for name, op in ops_dict.items():
      assert op.op_schedule is not None, f"{name} missing op_schedule"
      assert op.op_schedule.dispatch == exp_disp
      assert len(op.op_schedule.axes) == len(op.shape)
      assert op.schedule_hint is not None, f"{name} missing schedule_hint"
      assert len(op.schedule_hint.tile_shape) == len(op.shape)
    txt = fmt_ssa_function(fn)
    assert "sched=" in txt and "tile=" in txt

  # Negative cases: IndexTileHint rank mismatch caught on EVERY ONE of the 5 ops
  for key in ("map", "reduce", "scan", "wavefront", "filter", "expand", "scatter"):
    fn, ops_dict = _build_all_5_ops_ssa()
    op = ops_dict[key]
    bad_rank = len(op.shape) + 1
    op.schedule_hint = IndexTileHint(tile_shape=(32,) * bad_rank)
    with pytest.raises(InternalError, match="IndexTileHint rank"):
      verify_ssa(fn, f"bad hint rank on {key}")

  # Negative cases: non-positive tile size caught
  fn, ops_dict = _build_all_5_ops_ssa()
  ops_dict["reduce"].schedule_hint = IndexTileHint(tile_shape=(0,))
  with pytest.raises(InternalError, match="tile size must be > 0"):
    verify_ssa(fn, "zero tile")

  # Negative cases: OpSchedule rank mismatch caught on EVERY ONE of the 5 ops
  for key in ("map", "reduce", "scan", "wavefront", "filter", "expand", "scatter"):
    fn, ops_dict = _build_all_5_ops_ssa()
    op = ops_dict[key]
    bad_rank = len(op.shape) + 1
    op.op_schedule = OpSchedule((AxisBinding.SERIAL,) * bad_rank, AxisBinding.SERIAL, "bad")
    with pytest.raises(InternalError, match="OpSchedule has"):
      verify_ssa(fn, f"bad schedule rank on {key}")

  # Negative case: ordered Map or ordered Scatter scheduled in parallel
  fn, ops_dict = _build_all_5_ops_ssa()
  ops_dict["map"].ordered = True
  ops_dict["map"].op_schedule = OpSchedule((AxisBinding.THREAD_POOL,), AxisBinding.THREAD_POOL, "bad")
  with pytest.raises(InternalError, match="ordered ssa.Map must not be scheduled in parallel"):
    verify_ssa(fn, "ordered map parallel")

  fn, ops_dict = _build_all_5_ops_ssa()
  ops_dict["scatter"].ordered = True
  ops_dict["scatter"].op_schedule = OpSchedule((AxisBinding.THREAD_POOL,), AxisBinding.THREAD_POOL, "bad")
  with pytest.raises(InternalError, match="ordered ssa.Scatter must not be scheduled in parallel"):
    verify_ssa(fn, "ordered scatter parallel")

  # Negative case: nested parallel ops caught by verify_ssa
  n_dim = ir.Var("N", Int64)
  x = Val("x", TensorType(Float32, (n_dim, n_dim)))
  i, k = ir.Var("i", Int64), ir.Var("k", Int64)
  inner_r = Val("inner_r", Float32)
  outer_y = Val("outer_y", TensorType(Float32, (n_dim,)))
  inner = Reduce(
    shape=(n_dim,),
    indices=(k,),
    folds=(_prim_fold("add", TensorGet(x, (i, k)), ir.Const(0.0, Float32)),),
    body=[],
    results=(inner_r,),
    op_schedule=OpSchedule((AxisBinding.THREAD_POOL,), AxisBinding.THREAD_POOL),
  )
  outer = Map(
    shape=(n_dim,),
    indices=(i,),
    body=[inner],
    results=(outer_y,),
    yields=(inner_r,),
    op_schedule=OpSchedule((AxisBinding.THREAD_POOL,), AxisBinding.THREAD_POOL),
  )
  fn_nested = Function("nested_par", [n_dim, x], [outer], [outer_y])
  with pytest.raises(InternalError, match="nested parallel"):
    verify_ssa(fn_nested, "nested parallel")

  # ssa_attach_schedules resolves nested parallelism cleanly
  outer.op_schedule = None
  inner.op_schedule = None
  ssa_attach_schedules(fn_nested, target=_cpu_target())
  verify_ssa(fn_nested, "nested resolved")
  assert outer.op_schedule is not None and outer.op_schedule.is_parallel
  assert inner.op_schedule is not None and not inner.op_schedule.is_parallel
  assert inner.op_schedule.reason == "nested"


def test_ssa_attach_schedules_respects_combiner_associativity():
  n_dim = ir.Var("N", Int64)
  x = Val("x", TensorType(Float64, (n_dim,)))
  i1, i2 = ir.Var("i1", Int64), ir.Var("i2", Int64)
  r_assoc = Val("r_assoc", Float64)
  r_nonassoc = Val("r_nonassoc", Float64)
  red_a = Reduce(
    shape=(n_dim,),
    indices=(i1,),
    folds=(_custom_assoc_fold(TensorGet(x, (i1,)), ir.Const(0.0, Float64)),),
    body=[],
    results=(r_assoc,),
  )
  red_na = Reduce(
    shape=(n_dim,),
    indices=(i2,),
    folds=(_custom_nonassoc_fold(TensorGet(x, (i2,)), ir.Const(0.0, Float64)),),
    body=[],
    results=(r_nonassoc,),
  )
  fn = Function("custom_sched", [n_dim, x], [red_a, red_na], [r_assoc, r_nonassoc])
  ssa_attach_schedules(fn, target=_cpu_target())
  verify_ssa(fn, "custom combiner schedules")
  assert red_a.op_schedule is not None and red_a.op_schedule.is_parallel
  assert red_na.op_schedule is not None and not red_na.op_schedule.is_parallel
  assert red_na.op_schedule.reason == "non_associative"


def test_schedule_annotations_propagate_through_bufferize():
  fn, ops_dict = _build_all_5_ops_ssa()
  # Attach custom user hints on all 5 ops before scheduling + bufferizing
  ops_dict["map"].schedule_hint = IndexTileHint(tile_shape=(64,), stages=("stage_map",))
  ops_dict["reduce"].schedule_hint = IndexTileHint(tile_shape=(128,))
  ops_dict["scan"].schedule_hint = IndexTileHint(tile_shape=(256,))
  ops_dict["wavefront"].schedule_hint = IndexTileHint(tile_shape=(16, 16))
  ops_dict["filter"].schedule_hint = IndexTileHint(tile_shape=(512,))
  ops_dict["expand"].schedule_hint = IndexTileHint(tile_shape=(512,))
  ops_dict["scatter"].schedule_hint = IndexTileHint(tile_shape=(256,))

  ssa_attach_schedules(fn, target=_cpu_target())
  verify_ssa(fn, "pre-bufferize scheduled")

  ir_fn = bufferize_ssa_to_ir(fn)
  verify_ir(ir_fn, "after bufferize scheduled")
  verify_schedule(ir_fn, "after bufferize scheduled")

  by_type = {type(s): s for s in ir.walk_stmts(ir_fn.body)}
  assert ir.IndexMap in by_type
  assert ir.IndexReduce in by_type
  assert ir.IndexScan in by_type
  assert ir.IndexWavefront in by_type
  assert ir.IndexFilter in by_type
  assert ir.IndexExpand in by_type
  assert ir.IndexScatter in by_type

  assert by_type[ir.IndexMap].schedule == ops_dict["map"].op_schedule
  assert by_type[ir.IndexMap].schedule_hint == IndexTileHint(tile_shape=(64,), stages=("stage_map",))
  assert by_type[ir.IndexReduce].schedule == ops_dict["reduce"].op_schedule
  assert by_type[ir.IndexReduce].schedule_hint == IndexTileHint(tile_shape=(128,))
  assert by_type[ir.IndexScan].schedule == ops_dict["scan"].op_schedule
  assert by_type[ir.IndexScan].schedule_hint == IndexTileHint(tile_shape=(256,))
  assert by_type[ir.IndexWavefront].schedule == ops_dict["wavefront"].op_schedule
  assert by_type[ir.IndexWavefront].schedule_hint == IndexTileHint(tile_shape=(16, 16))
  assert by_type[ir.IndexFilter].schedule == ops_dict["filter"].op_schedule
  assert by_type[ir.IndexFilter].schedule_hint == IndexTileHint(tile_shape=(512,))
  assert by_type[ir.IndexExpand].schedule == ops_dict["expand"].op_schedule
  assert by_type[ir.IndexExpand].schedule_hint == IndexTileHint(tile_shape=(512,))
  assert by_type[ir.IndexScatter].schedule == ops_dict["scatter"].op_schedule
  assert by_type[ir.IndexScatter].schedule_hint == IndexTileHint(tile_shape=(256,))


# ---------------------------------------------------------------------------
# 2. Value-SSA Vertical Fusion (ssa_fuse_vertical)
# ---------------------------------------------------------------------------


def test_ssa_fuse_vertical_map_into_all_5_consumers():
  n_dim = ir.Var("N", Int64)
  x = Val("x", TensorType(Float32, (n_dim,)))

  def _make_prod() -> tuple[Map, Val]:
    i = ir.Var("pi", Int64)
    t = Val("pt", Float32)
    y = Val("py", TensorType(Float32, (n_dim,)))
    m = Map(
      shape=(n_dim,),
      indices=(i,),
      body=[Const(t, ops.prim("mul", (TensorGet(x, (i,)), ir.Const(2.0, Float32)), Float32))],
      results=(y,),
      yields=(ops.prim("add", (t, ir.Const(1.0, Float32)), Float32),),
    )
    return m, y

  # (a) Map -> Map (including same-coord multi-use deduplication: y[j] * y[j])
  p1, y1 = _make_prod()
  j = ir.Var("j", Int64)
  z1 = Val("z1", TensorType(Float32, (n_dim,)))
  c1 = Map(
    shape=(n_dim,),
    indices=(j,),
    body=[],
    results=(z1,),
    yields=(ops.prim("mul", (TensorGet(y1, (j,)), TensorGet(y1, (j,))), Float32),),
  )
  fn1 = Function("v_map_map", [n_dim, x], [p1, c1], [z1])
  verify_ssa(fn1, "before v_map_map")
  assert ssa_fuse_vertical(fn1)
  verify_ssa(fn1, "after v_map_map")
  maps = [s for s in walk_ssa_stmts(fn1.body) if isinstance(s, Map)]
  assert len(maps) == 1
  # Producer evaluated once (1 TensorGet(x) inside fused map, not duplicated!)
  x_reads = sum(
    1
    for st in walk_ssa_stmts(maps[0].body)
    for e in ssa_stmt_reads(st)
    for n in walk_ssa_expr(e)
    if isinstance(n, TensorGet) and n.tensor.uid == x.uid
  )
  assert x_reads == 1

  # (b) Map -> Reduce
  p2, y2 = _make_prod()
  j2 = ir.Var("j2", Int64)
  r2 = Val("r2", Float32)
  c2 = Reduce(
    shape=(n_dim,),
    indices=(j2,),
    folds=(_prim_fold("add", TensorGet(y2, (j2,)), ir.Const(0.0, Float32)),),
    body=[],
    results=(r2,),
  )
  fn2 = Function("v_map_red", [n_dim, x], [p2, c2], [r2])
  verify_ssa(fn2, "before v_map_red")
  assert ssa_fuse_vertical(fn2)
  verify_ssa(fn2, "after v_map_red")
  assert not any(isinstance(s, Map) for s in walk_ssa_stmts(fn2.body))
  assert any(isinstance(s, Reduce) for s in walk_ssa_stmts(fn2.body))

  # (c) Map -> Expand (filter)
  p3, y3 = _make_prod()
  j3 = ir.Var("j3", Int64)
  tot3 = Val("tot3", Int64)
  flat3 = Val("flat3", TensorType(Int64, (tot3,)))
  c3 = Expand(
    shape=(n_dim,),
    indices=(j3,),
    count_body=[],
    emit_body=[],
    flat_result=flat3,
    offsets_result=None,
    total_result=tot3,
    count_expr=ir.Cast(ops.cmp("gt", TensorGet(y3, (j3,)), ir.Const(0.0, Float32)), Int64),
    emit_exprs=(j3,),
    is_filter=True,
    keep_expr=ops.cmp("gt", TensorGet(y3, (j3,)), ir.Const(0.0, Float32)),
  )
  fn3 = Function("v_map_exp", [n_dim, x], [p3, c3], [flat3])
  verify_ssa(fn3, "before v_map_exp")
  assert ssa_fuse_vertical(fn3)
  verify_ssa(fn3, "after v_map_exp")
  assert not any(isinstance(s, Map) for s in walk_ssa_stmts(fn3.body))
  assert any(isinstance(s, Expand) for s in walk_ssa_stmts(fn3.body))

  # (d) Map -> Scatter
  p4, y4 = _make_prod()
  idx4 = Val("idx4", TensorType(Int64, (n_dim,)))
  init4 = Val("init4", TensorType(Float32, (n_dim,)))
  out4 = Val("out4", TensorType(Float32, (n_dim,)))
  j4 = ir.Var("j4", Int64)
  c4 = Scatter(
    shape=(n_dim,),
    indices=(j4,),
    updates=(ScatterUpdate(TensorGet(y4, (j4,)), "add"),),
    dests=(TensorGet(idx4, (j4,)),),
    init_tensor=init4,
    result=out4,
    dest_size=n_dim,
  )
  fn4 = Function("v_map_scat", [n_dim, x, idx4], [p4, LiteralTensor(init4, zero=True), c4], [out4])
  verify_ssa(fn4, "before v_map_scat")
  assert ssa_fuse_vertical(fn4)
  verify_ssa(fn4, "after v_map_scat")
  assert not any(isinstance(s, Map) for s in walk_ssa_stmts(fn4.body))
  assert any(isinstance(s, Scatter) for s in walk_ssa_stmts(fn4.body))

  # (e) Map -> Recur (1D scan)
  p5, y5 = _make_prod()
  j5 = ir.Var("j5", Int64)
  out5 = Val("out5", TensorType(Float32, (n_dim,)))
  c5 = Recur(
    shape=(n_dim,),
    indices=(j5,),
    offsets=((-1,),),
    fields=(Float32,),
    init_regions=(RecurInitRegion((ir.Const(0.0, Float32),)),),
    step_body=[],
    results=(out5,),
    scan_fold=_prim_fold("add", TensorGet(y5, (j5,)), ir.Const(0.0, Float32)),
    parallel=True,
  )
  fn5 = Function("v_map_recur", [n_dim, x], [p5, c5], [out5])
  verify_ssa(fn5, "before v_map_recur")
  assert ssa_fuse_vertical(fn5)
  verify_ssa(fn5, "after v_map_recur")
  assert not any(isinstance(s, Map) for s in walk_ssa_stmts(fn5.body))
  assert any(isinstance(s, Recur) for s in walk_ssa_stmts(fn5.body))


def test_ssa_fuse_vertical_skips_asymptotic_blowup():
  """Do not fuse a Map(Reduce) contraction (A @ B) into a downstream contraction ((A @ B) @ C)."""
  m_d, k_d, n_d, p_d = ir.Var("M", Int64), ir.Var("K", Int64), ir.Var("N", Int64), ir.Var("P", Int64)
  a = Val("a", TensorType(Float32, (m_d, k_d)))
  b = Val("b", TensorType(Float32, (k_d, n_d)))
  c = Val("c", TensorType(Float32, (n_d, p_d)))

  i1, j1, k1 = ir.Var("i1", Int64), ir.Var("j1", Int64), ir.Var("k1", Int64)
  d1 = Val("d1", Float32)
  ab = Val("ab", TensorType(Float32, (m_d, n_d)))
  m1 = Map(
    shape=(m_d, n_d),
    indices=(i1, j1),
    body=[
      Reduce(
        shape=(k_d,),
        indices=(k1,),
        folds=(
          _prim_fold(
            "add", ops.prim("mul", (TensorGet(a, (i1, k1)), TensorGet(b, (k1, j1))), Float32), ir.Const(0.0, Float32)
          ),
        ),
        body=[],
        results=(d1,),
      )
    ],
    results=(ab,),
    yields=(d1,),
  )

  i2, j2, k2 = ir.Var("i2", Int64), ir.Var("j2", Int64), ir.Var("k2", Int64)
  d2 = Val("d2", Float32)
  abc = Val("abc", TensorType(Float32, (m_d, p_d)))
  m2 = Map(
    shape=(m_d, p_d),
    indices=(i2, j2),
    body=[
      Reduce(
        shape=(n_d,),
        indices=(k2,),
        folds=(
          _prim_fold(
            "add", ops.prim("mul", (TensorGet(ab, (i2, k2)), TensorGet(c, (k2, j2))), Float32), ir.Const(0.0, Float32)
          ),
        ),
        body=[],
        results=(d2,),
      )
    ],
    results=(abc,),
    yields=(d2,),
  )

  fn = Function("chained_mm", [m_d, k_d, n_d, p_d, a, b, c], [m1, m2], [abc])
  verify_ssa(fn, "before chained_mm")
  assert not ssa_fuse_vertical(fn)
  verify_ssa(fn, "after chained_mm")
  assert len([s for s in fn.body if isinstance(s, Map)]) == 2


# ---------------------------------------------------------------------------
# 3. Value-SSA Sibling Fusion (ssa_fuse_siblings)
# ---------------------------------------------------------------------------


def test_ssa_fuse_siblings_maps_and_reduces_including_custom_combiners():
  n_dim = ir.Var("N", Int64)
  x = Val("x", TensorType(Float64, (n_dim,)))

  # (a) Sibling Map + Map -> single multi-output Map
  i1, i2 = ir.Var("i1", Int64), ir.Var("i2", Int64)
  y1 = Val("y1", TensorType(Float64, (n_dim,)))
  y2 = Val("y2", TensorType(Float64, (n_dim,)))
  m1 = Map(
    shape=(n_dim,),
    indices=(i1,),
    body=[],
    results=(y1,),
    yields=(ops.prim("add", (TensorGet(x, (i1,)), ir.Const(1.0, Float64)), Float64),),
  )
  m2 = Map(
    shape=(n_dim,),
    indices=(i2,),
    body=[],
    results=(y2,),
    yields=(ops.prim("mul", (TensorGet(x, (i2,)), ir.Const(2.0, Float64)), Float64),),
  )
  fn_m = Function("sib_maps", [n_dim, x], [m1, m2], [y1, y2])
  verify_ssa(fn_m, "before sib_maps")
  assert ssa_fuse_siblings(fn_m)
  verify_ssa(fn_m, "after sib_maps")
  maps = [s for s in fn_m.body if isinstance(s, Map)]
  assert len(maps) == 1
  assert maps[0].results == (y1, y2)

  # (b) Sibling Reduce + Reduce with custom associative combiner + matching where mask
  j1, j2 = ir.Var("j1", Int64), ir.Var("j2", Int64)
  r1 = Val("r1", Float64)
  r2 = Val("r2", Float64)
  w1 = ops.cmp("gt", TensorGet(x, (j1,)), ir.Const(0.0, Float64))
  w2 = ops.cmp("gt", TensorGet(x, (j2,)), ir.Const(0.0, Float64))
  red1 = Reduce(
    shape=(n_dim,),
    indices=(j1,),
    folds=(_prim_fold("add", TensorGet(x, (j1,)), ir.Const(0.0, Float64), Float64),),
    body=[],
    results=(r1,),
    where=w1,
    parallel=True,
  )
  red2 = Reduce(
    shape=(n_dim,),
    indices=(j2,),
    folds=(_custom_assoc_fold(TensorGet(x, (j2,)), ir.Const(0.0, Float64), Float64),),
    body=[],
    results=(r2,),
    where=w2,
    parallel=True,
  )
  fn_r = Function("sib_reds", [n_dim, x], [red1, red2], [r1, r2])
  verify_ssa(fn_r, "before sib_reds")
  assert ssa_fuse_siblings(fn_r)
  verify_ssa(fn_r, "after sib_reds")
  reds = [s for s in fn_r.body if isinstance(s, Reduce)]
  assert len(reds) == 1
  assert len(reds[0].folds) == 2
  assert reds[0].results == (r1, r2)

  # (c) Associative + non-associative siblings must NOT merge
  k1, k2 = ir.Var("k1", Int64), ir.Var("k2", Int64)
  ra, rna = Val("ra", Float64), Val("rna", Float64)
  fn_mix = Function(
    "sib_mix",
    [n_dim, x],
    [
      Reduce(
        shape=(n_dim,),
        indices=(k1,),
        folds=(_custom_assoc_fold(TensorGet(x, (k1,)), ir.Const(0.0, Float64), Float64),),
        body=[],
        results=(ra,),
      ),
      Reduce(
        shape=(n_dim,),
        indices=(k2,),
        folds=(_custom_nonassoc_fold(TensorGet(x, (k2,)), ir.Const(0.0, Float64), Float64),),
        body=[],
        results=(rna,),
      ),
    ],
    [ra, rna],
  )
  verify_ssa(fn_mix, "before sib_mix")
  assert not ssa_fuse_siblings(fn_mix)
  assert len([s for s in fn_mix.body if isinstance(s, Reduce)]) == 2


# ---------------------------------------------------------------------------
# 4. Value-SSA Algebraic Reassociation (ssa_algebraic_reassociate)
# ---------------------------------------------------------------------------


def test_ssa_reassociate_flatten_nested_reduces_and_custom_monoid():
  m_d, n_d = ir.Var("M", Int64), ir.Var("N", Int64)
  x = Val("x", TensorType(Float64, (m_d, n_d)))

  # (a) Reduce(Map(..., Reduce(...))) with custom associative combiner -> flat 2D Reduce!
  i, j, i_out = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("i_out", Int64)
  row_r = Val("row_r", Float64)
  rows = Val("rows", TensorType(Float64, (m_d,)))
  total = Val("total", Float64)
  m_rows = Map(
    shape=(m_d,),
    indices=(i,),
    body=[
      Reduce(
        shape=(n_d,),
        indices=(j,),
        folds=(_custom_assoc_fold(TensorGet(x, (i, j)), ir.Const(0.0, Float64), Float64),),
        body=[],
        results=(row_r,),
        parallel=True,
      )
    ],
    results=(rows,),
    yields=(row_r,),
  )
  r_tot = Reduce(
    shape=(m_d,),
    indices=(i_out,),
    folds=(_custom_assoc_fold(TensorGet(rows, (i_out,)), ir.Const(0.0, Float64), Float64),),
    body=[],
    results=(total,),
    parallel=True,
  )
  fn = Function("flat_custom", [m_d, n_d, x], [m_rows, r_tot], [total])
  verify_ssa(fn, "before flat_custom")
  assert ssa_algebraic_reassociate(fn)
  verify_ssa(fn, "after flat_custom")
  assert not any(isinstance(s, Map) for s in walk_ssa_stmts(fn.body))
  reds = [s for s in walk_ssa_stmts(fn.body) if isinstance(s, Reduce)]
  assert len(reds) == 1
  assert len(reds[0].shape) == 2

  # (b) Direct nested Reduce inside Reduce
  di, dj = ir.Var("di", Int64), ir.Var("dj", Int64)
  din = Val("din", Float64)
  dout = Val("dout", Float64)
  fn_dir = Function(
    "flat_direct",
    [m_d, n_d, x],
    [
      Reduce(
        shape=(m_d,),
        indices=(di,),
        folds=(_prim_fold("max", din, ir.Const(float("-inf"), Float64), Float64),),
        body=[
          Reduce(
            shape=(n_d,),
            indices=(dj,),
            folds=(_prim_fold("max", TensorGet(x, (di, dj)), ir.Const(float("-inf"), Float64), Float64),),
            body=[],
            results=(din,),
          )
        ],
        results=(dout,),
      )
    ],
    [dout],
  )
  verify_ssa(fn_dir, "before flat_direct")
  assert ssa_algebraic_reassociate(fn_dir)
  verify_ssa(fn_dir, "after flat_direct")
  reds2 = [s for s in walk_ssa_stmts(fn_dir.body) if isinstance(s, Reduce)]
  assert len(reds2) == 1
  assert len(reds2[0].shape) == 2


def test_ssa_reassociate_distributive_factor_hoisting_general_semirings():
  n_dim = ir.Var("N", Int64)
  c = Val("c", Float64)
  x = Val("x", TensorType(Float64, (n_dim,)))

  # (a) Standard (+, *): reduce(add, c * x[i]) -> c * reduce(add, x[i])
  i = ir.Var("i", Int64)
  s_out = Val("s_out", Float64)
  fn_add = Function(
    "hoist_add_mul",
    [n_dim, c, x],
    [
      Reduce(
        shape=(n_dim,),
        indices=(i,),
        folds=(_prim_fold("add", ops.prim("mul", (c, TensorGet(x, (i,))), Float64), ir.Const(0.0, Float64), Float64),),
        body=[],
        results=(s_out,),
      )
    ],
    [s_out],
  )
  verify_ssa(fn_add, "before hoist_add_mul")
  assert ssa_algebraic_reassociate(fn_add)
  verify_ssa(fn_add, "after hoist_add_mul")
  reds = [s for s in fn_add.body if isinstance(s, Reduce)]
  consts = [s for s in fn_add.body if isinstance(s, Const)]
  assert len(reds) == 1 and isinstance(reds[0].folds[0].value, TensorGet)
  assert len(consts) == 1 and isinstance(consts[0].value, ir.Prim) and consts[0].value.op == "select"
  assert isinstance(consts[0].value.args[1], ir.Prim) and consts[0].value.args[1].op == "mul"

  # (b) Tropical semiring (max, +): reduce(max, c + x[i]) -> c + reduce(max, x[i])
  j = ir.Var("j", Int64)
  m_out = Val("m_out", Float64)
  fn_trop = Function(
    "hoist_max_add",
    [n_dim, c, x],
    [
      Reduce(
        shape=(n_dim,),
        indices=(j,),
        folds=(
          _prim_fold(
            "max", ops.prim("add", (c, TensorGet(x, (j,))), Float64), ir.Const(float("-inf"), Float64), Float64
          ),
        ),
        body=[],
        results=(m_out,),
      )
    ],
    [m_out],
  )
  verify_ssa(fn_trop, "before hoist_max_add")
  assert ssa_algebraic_reassociate(fn_trop)
  verify_ssa(fn_trop, "after hoist_max_add")
  reds_t = [s for s in fn_trop.body if isinstance(s, Reduce)]
  consts_t = [s for s in fn_trop.body if isinstance(s, Const)]
  assert len(reds_t) == 1 and isinstance(reds_t[0].folds[0].value, TensorGet)
  assert len(consts_t) == 1 and isinstance(consts_t[0].value, ir.Prim) and consts_t[0].value.op == "select"
  assert isinstance(consts_t[0].value.args[1], ir.Prim) and consts_t[0].value.args[1].op == "add"

  # (c) Soundness guard: non-neutral init=10.0 must NOT hoist c * x[k] out of add!
  k = ir.Var("k", Int64)
  bad_out = Val("bad_out", Float64)
  fn_nonneutral = Function(
    "no_hoist_nonneutral",
    [n_dim, c, x],
    [
      Reduce(
        shape=(n_dim,),
        indices=(k,),
        folds=(_prim_fold("add", ops.prim("mul", (c, TensorGet(x, (k,))), Float64), ir.Const(10.0, Float64), Float64),),
        body=[],
        results=(bad_out,),
      )
    ],
    [bad_out],
  )
  verify_ssa(fn_nonneutral, "before nonneutral")
  assert not ssa_algebraic_reassociate(fn_nonneutral)
  verify_ssa(fn_nonneutral, "after nonneutral")


def test_ssa_reassociate_terminal_scan_elimination():
  n_dim = ir.Var("N", Int64)
  x = Val("x", TensorType(Float32, (n_dim,)))
  k = ir.Var("k", Int64)
  scan_t = Val("scan_t", TensorType(Float32, (n_dim,)))
  last_v = Val("last_v", Float32)

  rec = Recur(
    shape=(n_dim,),
    indices=(k,),
    offsets=((-1,),),
    fields=(Float32,),
    init_regions=(),
    step_body=[],
    results=(scan_t,),
    scan_fold=_prim_fold("add", TensorGet(x, (k,)), None, Float32),
    parallel=True,
  )
  read_last = Const(last_v, TensorGet(scan_t, (ops.isub(n_dim, ops.ONE),)))
  fn = Function("term_scan", [n_dim, x], [rec, read_last], [last_v])
  verify_ssa(fn, "before term_scan")
  assert ssa_algebraic_reassociate(fn)
  verify_ssa(fn, "after term_scan")
  assert not any(isinstance(s, Recur) for s in walk_ssa_stmts(fn.body))
  reds = [s for s in walk_ssa_stmts(fn.body) if isinstance(s, Reduce)]
  assert len(reds) == 1
  assert reds[0].results == (last_v,)


# ---------------------------------------------------------------------------
# 5. End-to-End Compiled Execution (CPU c & multicore with verify=True)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_end_to_end_ssa_vertical_sibling_and_reassoc_parity(backend):
  @par.jit
  def fused_map_chain(x):
    y = x * 2.0 + 1.0
    return y * y + 3.0

  @par.jit
  def fused_map_reduce(x):
    y = x * 3.0 + 0.5
    return np.sum(y)

  @par.jit
  def fused_map_filter(x):
    y = x * 2.0 - 0.5
    return y[y > 0.0]

  @par.jit
  def fused_map_scatter(x, idx, n_bins):
    vals = x * 2.0 + 1.0
    return par.scatter_add(n_bins, idx, vals)

  @par.jit
  def sibling_maps(x):
    return x + 1.0, x * 2.0

  @par.jit
  def sibling_reduces_custom(x):
    s = np.sum(x)
    c = par.reduce(lambda a, b: a + b + a * b * 0.01, x, init=0.0)
    return s, c

  @par.jit
  def nested_reduce_2d(mat):
    row_sums = np.sum(mat, axis=1)
    return np.sum(row_sums)

  @par.jit
  def hoisted_scale_and_shift(x, c):
    return np.sum(c * x), np.max(c + x)

  @par.jit
  def terminal_cumsum(x):
    s = np.cumsum(x)
    return s[-1]

  @par.jit
  def terminal_cumsum_explicit(x):
    s = np.cumsum(x)
    return s[len(x) - 1]

  rng = np.random.default_rng(301)
  x = rng.standard_normal(512).astype(np.float64)
  mat = rng.standard_normal((32, 48)).astype(np.float64)
  idx = rng.integers(0, 16, size=512, dtype=np.int64)
  c_val = 2.5

  with par.options(backend=backend, verify=True):
    np.testing.assert_allclose(fused_map_chain(x), (x * 2.0 + 1.0) ** 2 + 3.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(fused_map_reduce(x), np.sum(x * 3.0 + 0.5), rtol=1e-10, atol=1e-10)
    y_ref = x * 2.0 - 0.5
    np.testing.assert_allclose(fused_map_filter(x), y_ref[y_ref > 0.0], rtol=1e-10, atol=1e-10)

    sc_ref = np.zeros(16, dtype=np.float64)
    np.add.at(sc_ref, idx, x * 2.0 + 1.0)
    np.testing.assert_allclose(fused_map_scatter(x, idx, 16), sc_ref, rtol=1e-10, atol=1e-10)

    s1, s2 = sibling_maps(x)
    np.testing.assert_allclose(s1, x + 1.0, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(s2, x * 2.0, rtol=1e-10, atol=1e-10)

    r_sum, r_cust = sibling_reduces_custom(x)
    acc = 0.0
    for v in x:
      acc = acc + v + acc * v * 0.01
    np.testing.assert_allclose(r_sum, np.sum(x), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r_cust, acc, rtol=1e-9, atol=1e-9)

    np.testing.assert_allclose(nested_reduce_2d(mat), np.sum(mat), rtol=1e-10, atol=1e-10)

    hs1, hs2 = hoisted_scale_and_shift(x, c_val)
    np.testing.assert_allclose(hs1, np.sum(c_val * x), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(hs2, np.max(c_val + x), rtol=1e-10, atol=1e-10)

    np.testing.assert_allclose(terminal_cumsum(x), np.cumsum(x)[-1], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(terminal_cumsum_explicit(x), np.cumsum(x)[-1], rtol=1e-10, atol=1e-10)

    # Verify terminal scan buffer was completely eliminated (no O(N) scan alloc in compiled IR!)
    spec_tc = terminal_cumsum.specialize(x)
    ir_str = str(spec_tc.ir)
    assert "IndexScan" not in ir_str
    # Only optional multicore partials alloc (sized by nchunks), never an alloc of x_n0!
    assert "alloc(float64, x_n0" not in ir_str

    # Verify empty-array IndexError semantics preserved on terminal cumsum
    with pytest.raises(IndexError):
      terminal_cumsum(np.empty(0, dtype=np.float64))


def test_ssa_algebraic_simplify_respects_flags_and_skip_transforms():
  n_dim = ir.Var("N", Int64)
  x = Val("x", TensorType(Float32, (n_dim,)))
  i, j = ir.Var("i", Int64), ir.Var("j", Int64)
  y = Val("y", TensorType(Float32, (n_dim,)))
  z = Val("z", TensorType(Float32, (n_dim,)))

  fn = Function(
    "flag_test",
    [n_dim, x],
    [
      Map((n_dim,), (i,), [], (y,), (ops.prim("add", (TensorGet(x, (i,)), ir.Const(1.0, Float32)), Float32),)),
      Map((n_dim,), (j,), [], (z,), (ops.prim("mul", (TensorGet(y, (j,)), ir.Const(2.0, Float32)), Float32),)),
    ],
    [z],
  )
  # With all rewrites disabled, nothing changes
  ssa_algebraic_simplify(
    fn,
    fuse_filters=False,
    rematerialize_maps=False,
    fuse_vertical=False,
    fuse_siblings=False,
    algebraic_reassociate=False,
  )
  assert len([s for s in fn.body if isinstance(s, Map)]) == 2

  # With fuse_vertical=True, fuses into 1 Map
  ssa_algebraic_simplify(fn, fuse_vertical=True)
  verify_ssa(fn, "after flag_test simplify")
  assert len([s for s in fn.body if isinstance(s, Map)]) == 1

  # Verify end-to-end skip_transforms works cleanly
  @par.jit
  def simple_chain(a):
    b = a + 1.0
    return np.sum(b * 2.0)

  arr = np.arange(64, dtype=np.float64)
  with par.options(verify=True, skip_transforms=("vertical fusion", "sibling fusion", "algebraic graph rewrites")):
    np.testing.assert_allclose(simple_chain(arr), np.sum((arr + 1.0) * 2.0))


@pytest.mark.parametrize("backend", ["c", "multicore"])
@pytest.mark.parametrize("fusion", [True, False])
def test_copy_returns_independent_storage_for_compiled_outputs(backend, fusion):
  """Regression test for #360: returned arrays and their explicit .copy() must never share storage."""

  @par.jit
  def pair_cumsum(x):
    b = np.cumsum(x)
    return b, b.copy()

  @par.jit
  def pair_matmul(x, y):
    b = x @ y
    return b, b.copy()

  @par.jit
  def pair_scatter(n, idx, vals):
    b = par.scatter_add(n, idx, vals)
    return b, b.copy()

  @par.jit
  def pair_param(x):
    return x, x.copy()

  @par.jit
  def pair_slice_and_copy(x):
    b = np.cumsum(x)
    v = b[1:]
    return b, v.copy()

  @par.jit
  def pair_view_and_copy(x):
    b = np.cumsum(x)
    v = b[1:]
    return v, b.copy()

  @par.jit
  def pair_two_copies(x):
    b = np.cumsum(x)
    return b.copy(), b.copy()

  @par.jit
  def pair_branch_copy(x, flag):
    b = np.cumsum(x)
    if flag:
      c = b.copy()
    else:
      c = np.zeros_like(b)
    return b, c

  x = np.arange(20.0)
  mat = np.arange(16.0, dtype=np.float64).reshape(4, 4)
  idx = np.array([0, 1, 0, 2, 1], dtype=np.int64)
  vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)

  with par.options(backend=backend, fusion=fusion, blas=False, verify=True):
    for name, fn, args in [
      ("cumsum", pair_cumsum, (x,)),
      ("matmul", pair_matmul, (mat, mat)),
      ("scatter", pair_scatter, (4, idx, vals)),
      ("param", pair_param, (x.copy(),)),
      ("slice_copy", pair_slice_and_copy, (x,)),
      ("view_copy", pair_view_and_copy, (x,)),
      ("two_copies", pair_two_copies, (x,)),
      ("branch_copy", pair_branch_copy, (x, True)),
    ]:
      b, c = fn(*args)
      assert not np.shares_memory(b, c), f"{name} shared storage ({backend}, fusion={fusion})"
      if name == "param":
        assert not np.shares_memory(args[0], c)
      orig_b = b.copy()
      c.flat[0] = 456.0
      np.testing.assert_array_equal(b, orig_b)


def test_terminal_scan_elimination_rejects_narrowing_int_cast():
  """Regression test for #361: narrowing/wrapping integer casts must not trigger terminal scan elimination,
  while lossless integer casts remain eligible in both SSA and bufferized passes."""
  import copy

  from parakeet.transforms import algebraic_rewrites as ar

  @par.jit
  def indexed_prefix_u8(a):
    i = np.uint8(np.int64(len(a) - 1))
    return np.cumsum(a)[i], i

  @par.jit
  def indexed_prefix_i8(a):
    i = np.int8(np.int64(len(a) - 1))
    return np.cumsum(a)[i], i

  @par.jit
  def lossless_last_prefix(a):
    i = np.int64(len(a) - 1)
    return np.cumsum(a)[i]

  x = np.arange(300.0)
  for fusion in (True, False):
    with par.options(backend="c", fusion=fusion, verify=True):
      val_u8, idx_u8 = indexed_prefix_u8(x)
      assert idx_u8 == 43
      assert val_u8 == 946.0

      val_i8, idx_i8 = indexed_prefix_i8(x)
      assert idx_i8 == 43
      assert val_i8 == 946.0

      assert lossless_last_prefix(x) == 44850.0

  with par.options(backend="c", fusion=True):
    ssa_stages: dict[str, tuple[bool, bool]] = {}

    def _cap(stage, fn):
      if stage == "ssa ir":
        ssa_stages["ssa ir"] = (
          any(isinstance(s, ir.IndexScan) for s in ir.walk_stmts(fn.body)),
          any(isinstance(s, ir.IndexReduce) for s in ir.walk_stmts(fn.body)),
        )

    lossless_last_prefix.trace_passes(x, _trace=_cap)
    assert ssa_stages["ssa ir"] == (False, True)

    ssa_stages.clear()
    indexed_prefix_u8.trace_passes(x, _trace=_cap)
    assert ssa_stages["ssa ir"][0] is True

    # Verify bufferized `_eliminate_terminal_scan` also rejects narrowing casts and keeps lossless ones
    pre_u8: dict[str, ir.Function] = {}
    indexed_prefix_u8.trace_passes(
      x, _trace=lambda st, fn: pre_u8.setdefault(st, copy.deepcopy(fn)) if st == "before passes" else None
    )
    assert not ar._eliminate_terminal_scan(pre_u8["before passes"])

    pre_last: dict[str, ir.Function] = {}
    lossless_last_prefix.trace_passes(
      x, _trace=lambda st, fn: pre_last.setdefault(st, copy.deepcopy(fn)) if st == "before passes" else None
    )
    assert ar._eliminate_terminal_scan(pre_last["before passes"])
    assert not any(isinstance(s, ir.IndexScan) for s in ir.walk_stmts(pre_last["before passes"].body))
    assert any(isinstance(s, ir.IndexReduce) for s in ir.walk_stmts(pre_last["before passes"].body))


@par.jit
def _independent_maps_32(x):
  return (
    x + 1.0,
    x + 2.0,
    x + 3.0,
    x + 4.0,
    x + 5.0,
    x + 6.0,
    x + 7.0,
    x + 8.0,
    x + 9.0,
    x + 10.0,
    x + 11.0,
    x + 12.0,
    x + 13.0,
    x + 14.0,
    x + 15.0,
    x + 16.0,
    x + 17.0,
    x + 18.0,
    x + 19.0,
    x + 20.0,
    x + 21.0,
    x + 22.0,
    x + 23.0,
    x + 24.0,
    x + 25.0,
    x + 26.0,
    x + 27.0,
    x + 28.0,
    x + 29.0,
    x + 30.0,
    x + 31.0,
    x + 32.0,
  )


@par.jit
def _independent_maps_128(x):
  return (
    x + 1.0,
    x + 2.0,
    x + 3.0,
    x + 4.0,
    x + 5.0,
    x + 6.0,
    x + 7.0,
    x + 8.0,
    x + 9.0,
    x + 10.0,
    x + 11.0,
    x + 12.0,
    x + 13.0,
    x + 14.0,
    x + 15.0,
    x + 16.0,
    x + 17.0,
    x + 18.0,
    x + 19.0,
    x + 20.0,
    x + 21.0,
    x + 22.0,
    x + 23.0,
    x + 24.0,
    x + 25.0,
    x + 26.0,
    x + 27.0,
    x + 28.0,
    x + 29.0,
    x + 30.0,
    x + 31.0,
    x + 32.0,
    x + 33.0,
    x + 34.0,
    x + 35.0,
    x + 36.0,
    x + 37.0,
    x + 38.0,
    x + 39.0,
    x + 40.0,
    x + 41.0,
    x + 42.0,
    x + 43.0,
    x + 44.0,
    x + 45.0,
    x + 46.0,
    x + 47.0,
    x + 48.0,
    x + 49.0,
    x + 50.0,
    x + 51.0,
    x + 52.0,
    x + 53.0,
    x + 54.0,
    x + 55.0,
    x + 56.0,
    x + 57.0,
    x + 58.0,
    x + 59.0,
    x + 60.0,
    x + 61.0,
    x + 62.0,
    x + 63.0,
    x + 64.0,
    x + 65.0,
    x + 66.0,
    x + 67.0,
    x + 68.0,
    x + 69.0,
    x + 70.0,
    x + 71.0,
    x + 72.0,
    x + 73.0,
    x + 74.0,
    x + 75.0,
    x + 76.0,
    x + 77.0,
    x + 78.0,
    x + 79.0,
    x + 80.0,
    x + 81.0,
    x + 82.0,
    x + 83.0,
    x + 84.0,
    x + 85.0,
    x + 86.0,
    x + 87.0,
    x + 88.0,
    x + 89.0,
    x + 90.0,
    x + 91.0,
    x + 92.0,
    x + 93.0,
    x + 94.0,
    x + 95.0,
    x + 96.0,
    x + 97.0,
    x + 98.0,
    x + 99.0,
    x + 100.0,
    x + 101.0,
    x + 102.0,
    x + 103.0,
    x + 104.0,
    x + 105.0,
    x + 106.0,
    x + 107.0,
    x + 108.0,
    x + 109.0,
    x + 110.0,
    x + 111.0,
    x + 112.0,
    x + 113.0,
    x + 114.0,
    x + 115.0,
    x + 116.0,
    x + 117.0,
    x + 118.0,
    x + 119.0,
    x + 120.0,
    x + 121.0,
    x + 122.0,
    x + 123.0,
    x + 124.0,
    x + 125.0,
    x + 126.0,
    x + 127.0,
    x + 128.0,
  )


def test_independent_map_outputs_avoid_repeated_whole_function_use_counts(monkeypatch):
  """Regression test for #370 / #363: nested-reduction and terminal-scan passes must not
  perform O(N) whole-function use counts per candidate-free map block."""
  from parakeet.ssa import passes as ssa_passes

  orig_count = ssa_passes.count_ssa_uses
  orig_flatten = ssa_passes._flatten_reduce_map_reduce_in_block
  orig_term = ssa_passes._eliminate_terminal_scans_in_block

  depth = [0]
  counts: dict[str, int] = {"flatten": 0, "terminal_scan": 0}
  active = [None]

  def wrap_flatten(*args, **kwargs):
    prev = active[0]
    active[0] = "flatten"
    depth[0] += 1
    try:
      return orig_flatten(*args, **kwargs)
    finally:
      depth[0] -= 1
      active[0] = prev

  def wrap_term(*args, **kwargs):
    prev = active[0]
    active[0] = "terminal_scan"
    depth[0] += 1
    try:
      return orig_term(*args, **kwargs)
    finally:
      depth[0] -= 1
      active[0] = prev

  def wrap_count(fn):
    if depth[0] > 0 and active[0] is not None:
      counts[active[0]] += 1
    return orig_count(fn)

  monkeypatch.setattr(ssa_passes, "_flatten_reduce_map_reduce_in_block", wrap_flatten)
  monkeypatch.setattr(ssa_passes, "_eliminate_terminal_scans_in_block", wrap_term)
  monkeypatch.setattr(ssa_passes, "count_ssa_uses", wrap_count)

  x = np.arange(16, dtype=np.float64)
  recorded: list[tuple[int, int]] = []
  with par.options(backend="c", verify=True):
    for fn, n_out in ((_independent_maps_32, 32), (_independent_maps_128, 128)):
      counts["flatten"] = 0
      counts["terminal_scan"] = 0
      outs = fn(x)
      recorded.append((counts["flatten"], counts["terminal_scan"]))
      assert len(outs) == n_out
      for k, arr_k in enumerate(outs, 1):
        np.testing.assert_allclose(arr_k, x + float(k))

  # Zero whole-function use-count scans on candidate-free maps, independent of 32 vs 128 outputs
  assert recorded == [(0, 0), (0, 0)]
