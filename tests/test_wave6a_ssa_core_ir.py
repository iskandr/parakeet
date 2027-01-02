"""Wave 6A tests (Part of #253): 5-op Value-Level SSA IR, Verifier, Algebraic
Simplification, Late Bufferization (view-across-mutation & copy-on-write),
and always-on dual-pipeline parity (default SSA vs ``skip_transforms=("ssa ir",)``)."""

from __future__ import annotations

import inspect
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.errors import InternalError
from parakeet.ndtypes import Bool, BufType, Float32, Float64, Int64
from parakeet.ssa import ir as ssa
from parakeet.ssa import (
  IndexTileHint,
  RecurInitRegion,
  SetItem,
  SetSlice,
  SliceView,
  TensorGet,
  TensorType,
  bufferize_ssa_to_ir,
  classify_fold_laws,
  fmt_ssa_function,
  lift_ssa_loops,
  ssa_algebraic_simplify,
  verify_ssa,
  walk_ssa_expr,
  walk_ssa_stmts,
)
from parakeet.syntax import ir, ops
from parakeet.transforms import pipeline
from parakeet.transforms.verify import verify as verify_ir

_SKIP_NON_POSIX = pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX C++")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _capture_pre_pipeline_ir(fn, *args, backend: str = "c") -> ir.Function:
  """Elaborate ``fn`` and capture its pre-pipeline ``ir.Function`` via ``trace_passes``."""
  captured: list[ir.Function] = []

  def _on_trace(name: str, f: ir.Function) -> None:
    if name == "before passes" and not captured:
      # Snapshot via lift immediately before pipeline mutates `f` in place
      captured.append(f)
      raise _StopTrace()

  class _StopTrace(Exception):
    pass

  j = par.jit(fn, backend=backend)
  try:
    j.trace_passes(*args, _backend=backend, _trace=_on_trace)
  except _StopTrace:
    pass
  assert captured, "failed to capture pre-pipeline IR"
  return captured[0]


def _capture_direct_ssa(fn, *args, backend: str = "c", run_loop_lift: bool = False) -> ssa.Function:
  """Elaborate ``fn`` and return its directly emitted 5-op Value SSA function."""
  pre = _capture_pre_pipeline_ir(fn, *args, backend=backend)
  ssa_fn = getattr(pre, "_ssa_function", None)
  assert ssa_fn is not None, (
    f"expected direct SSA emission for {fn.__name__}, bailout={getattr(pre, '_ssa_direct_bailout_reason', None)!r}"
  )
  if run_loop_lift:
    if lift_ssa_loops(ssa_fn):
      stats = getattr(ssa_fn, "_ssa_lift_stats", None)
      if isinstance(stats, dict):
        op_counts = {"Map": 0, "Reduce": 0, "Recur": 0, "Expand": 0, "Scatter": 0}
        for st in walk_ssa_stmts(ssa_fn.body):
          if isinstance(st, ssa.Map):
            op_counts["Map"] += 1
          elif isinstance(st, ssa.Reduce):
            op_counts["Reduce"] += 1
          elif isinstance(st, ssa.Recur):
            op_counts["Recur"] += 1
          elif isinstance(st, ssa.Expand):
            op_counts["Expand"] += 1
          elif isinstance(st, ssa.Scatter):
            op_counts["Scatter"] += 1
        stats["lifted_ops"] = op_counts
  return ssa_fn


def _assert_dual_parity(fn, *args, backends=("c", "multicore"), rtol=1e-10, atol=1e-10, check_mutations=False):
  """Run ``fn`` with SSA skipped vs always-on default SSA and assert parity."""
  for bk in backends:
    args_leg = tuple(a.copy() if isinstance(a, np.ndarray) else a for a in args)
    args_ssa = tuple(a.copy() if isinstance(a, np.ndarray) else a for a in args)
    j_fn = par.jit(fn, backend=bk)
    with par.options(skip_transforms=("ssa ir",)):
      r_leg = j_fn(*args_leg)
    r_ssa = j_fn(*args_ssa)
    if isinstance(r_leg, tuple):
      assert isinstance(r_ssa, tuple) and len(r_leg) == len(r_ssa)
      for a, b in zip(r_leg, r_ssa):
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)
    else:
      np.testing.assert_allclose(r_leg, r_ssa, rtol=rtol, atol=atol)
    if check_mutations:
      for a, b in zip(args_leg, args_ssa):
        if isinstance(a, np.ndarray):
          np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)


def _make_add_fold(val_expr: ir.Expr, dtype=Float64, init_val: float = 0.0) -> ir.Fold:
  a = ir.Var("acc", dtype)
  b = ir.Var("x", dtype)
  res = ir.Var("red", dtype)
  return ir.Fold(
    result=res,
    value=val_expr,
    a=a,
    b=b,
    combine=[],
    combined=ops.prim("add", (a, b), dtype),
    init=ir.Const(init_val, dtype),
    op="add",
  )


def _compile_and_run_scalar_ir_fn(ir_fn: ir.Function, *, fusion=True) -> float:
  """Compile a 0-arg scalar-returning ``ir.Function`` via the C backend and return its float64 result."""
  import ctypes

  from parakeet.api import get_backend
  from parakeet.frontend.elab import Options
  from parakeet.target import TargetProfile

  backend = get_backend("c")
  opts = Options(parallel=False, fusion=fusion, tiling=False, target=TargetProfile(kind="cpu"))
  pipeline.run(ir_fn, opts)
  mod = backend.build(ir_fn, opts.target)
  ia = backend.header()
  ia_c = (ctypes.c_int64 * len(ia))(*ia)
  fa_c = (ctypes.c_double * 1)()
  io = (ctypes.c_int64 * max(mod.n_io, 1))()
  fo = (ctypes.c_double * max(mod.n_fo, 1))()
  eo = (ctypes.c_int64 * 5)()
  status = mod.entry(ia_c, fa_c, io, fo, eo)
  assert status == 0, f"native call failed with status {status}"
  return float(fo[0])


# ---------------------------------------------------------------------------
# 1. Direct Construction & Strict SSA Verifier (Positive + Negative)
# ---------------------------------------------------------------------------


def test_direct_5op_ssa_construction_and_verify_positive():
  n = ir.Var("N", Int64)
  m = ir.Var("M", Int64)
  x = ssa.Val("x", TensorType(Float64, (n, m)))
  i = ir.Var("i", Int64)
  j = ir.Var("j", Int64)

  # 1. ssa.Map with IndexTileHint
  y = ssa.Val("y", TensorType(Float64, (n, m)))
  mp = ssa.Map(
    shape=(n, m),
    indices=(i, j),
    body=[],
    results=(y,),
    yields=(ops.prim("mul", (TensorGet(x, (i, j)), ir.Const(2.0, Float64)), Float64),),
    schedule_hint=IndexTileHint(tile_shape=(32, 32), stages=("x",)),
  )

  # 2. ssa.Reduce with Fold + classify_fold_laws
  ri, rj = ir.Var("ri", Int64), ir.Var("rj", Int64)
  fold = _make_add_fold(TensorGet(y, (ri, rj)))
  laws = classify_fold_laws(fold)
  assert len(laws) == 1 and laws[0].associative and laws[0].commutative
  s_out = ssa.Val("s", Float64)
  red = ssa.Reduce(shape=(n, m), indices=(ri, rj), folds=(fold,), body=[], results=(s_out,))

  # 3. ssa.Recur (2D multi-field DP with band)
  wi, wj = ir.Var("wi", Int64), ir.Var("wj", Int64)
  top0, top1 = ir.Var("t0", Float64), ir.Var("t1", Float64)
  left0, left1 = ir.Var("l0", Float64), ir.Var("l1", Float64)
  r0, r1 = ssa.Val("dp0", Float64), ssa.Val("dp1", Float64)
  recur = ssa.Recur(
    shape=(n, m),
    indices=(wi, wj),
    offsets=((-1, 0), (0, -1)),
    fields=(Float64, Float64),
    init_regions=(
      RecurInitRegion((ir.Const(0.0, Float64), ir.Const(1.0, Float64))),
      RecurInitRegion((ir.Const(0.0, Float64), ir.Const(1.0, Float64))),
    ),
    step_body=[],
    results=(r0, r1),
    band=ir.Const(4, Int64),
    predecessors=((top0, top1), (left0, left1)),
    next_vals=(
      ops.prim("add", (top0, left0), Float64),
      ops.prim("max", (top1, left1), Float64),
    ),
    initial=(ir.Const(0.0, Float64), ir.Const(1.0, Float64)),
  )

  # 4. ssa.Expand (0/1 filter + general ragged)
  fi = ir.Var("fi", Int64)
  nnz = ssa.Val("nnz", Int64)
  f_idx = ssa.Val("f_idx", TensorType(Int64, (nnz,)))
  exp_filt = ssa.Expand(
    shape=(n,),
    indices=(fi,),
    count_body=[],
    emit_body=[],
    flat_result=f_idx,
    offsets_result=None,
    total_result=nnz,
    is_filter=True,
    keep_expr=ops.cmp("gt", TensorGet(x, (fi, ops.ZERO)), ir.Const(0.0, Float64)),
  )

  # 5. ssa.Scatter (ordered assign)
  si = ir.Var("si", Int64)
  sc_init = ssa.Val("sc_init", TensorType(Float64, (n,)))
  sc_res = ssa.Val("sc_res", TensorType(Float64, (n,)))
  lit = ssa.LiteralTensor(sc_init, zero=True)
  scat = ssa.Scatter(
    shape=(nnz,),
    indices=(si,),
    updates=(ssa.ScatterUpdate(ir.Const(1.0, Float64), "assign"),),
    dests=(TensorGet(f_idx, (si,)),),
    init_tensor=sc_init,
    result=sc_res,
    ordered=True,
    dest_size=n,
  )

  # SliceView + SetItem
  sv = ssa.Val("sv", TensorType(Float64, (n,)))
  view = SliceView(sv, sc_res, (ops.ZERO,), (n,), (ops.ONE,), view_of=sc_res)
  sc_mut = ssa.Val("sc_mut", TensorType(Float64, (n,)))
  si_op = SetItem(sc_mut, sc_res, (ops.ZERO,), s_out)
  out_val = ssa.Val("total_out", Float64)
  c_op = ssa.Const(out_val, ops.prim("add", (r0, TensorGet(sc_mut, (ops.ZERO,))), Float64))

  fn = ssa.Function(
    name="all_five_ops",
    params=[n, m, x],
    body=[mp, red, recur, exp_filt, lit, scat, view, si_op, c_op],
    results=[out_val],
  )
  verify_ssa(fn, "direct 5-op construction")
  text = fmt_ssa_function(fn)
  assert "ssa.map" in text
  assert "ssa.reduce" in text
  assert "ssa.recur" in text
  assert "ssa.expand[filter]" in text
  assert "ssa.scatter[assign] ordered" in text
  assert "slice_view" in text
  assert "set_item" in text


def test_verify_ssa_rejects_duplicate_definition():
  v = ssa.Val("dup", Float64)
  fn = ssa.Function(
    name="dup_def",
    params=[],
    body=[
      ssa.Const(v, ir.Const(1.0, Float64)),
      ssa.Const(v, ir.Const(2.0, Float64)),
    ],
    results=[v],
  )
  with pytest.raises(InternalError, match="duplicate SSA definition"):
    verify_ssa(fn)


def test_verify_ssa_rejects_use_before_def():
  v = ssa.Val("late", Float64)
  u = ssa.Val("early", Float64)
  fn = ssa.Function(
    name="use_before_def",
    params=[],
    body=[
      ssa.Const(u, ops.prim("add", (v, ir.Const(1.0, Float64)), Float64)),
      ssa.Const(v, ir.Const(2.0, Float64)),
    ],
    results=[u],
  )
  with pytest.raises(InternalError, match="used before definition"):
    verify_ssa(fn)


def test_verify_ssa_rejects_tensor_get_rank_mismatch():
  n, m = ir.Var("N", Int64), ir.Var("M", Int64)
  x = ssa.Val("x", TensorType(Float64, (n, m)))
  out = ssa.Val("out", Float64)
  fn = ssa.Function(
    name="bad_rank",
    params=[n, m, x],
    body=[ssa.Const(out, TensorGet(x, (ops.ZERO,)))],  # 1 coord on 2D tensor!
    results=[out],
  )
  with pytest.raises(InternalError, match="rank mismatch"):
    verify_ssa(fn)


@pytest.mark.parametrize("bad_offset", [(0, 0), (1, 0), (0, 1), (1, -1)])
def test_verify_ssa_rejects_non_causal_recur_offsets(bad_offset):
  n, m = ir.Var("N", Int64), ir.Var("M", Int64)
  wi, wj = ir.Var("i", Int64), ir.Var("j", Int64)
  p0 = ir.Var("p0", Float64)
  res = ssa.Val("r", Float64)
  recur = ssa.Recur(
    shape=(n, m),
    indices=(wi, wj),
    offsets=(bad_offset,),
    fields=(Float64,),
    init_regions=(RecurInitRegion((ir.Const(0.0, Float64),)),),
    step_body=[],
    results=(res,),
    predecessors=((p0,),),
    next_vals=(p0,),
  )
  fn = ssa.Function(name="bad_recur", params=[n, m], body=[recur], results=[res])
  with pytest.raises(InternalError, match="non-causal|lexicographically negative"):
    verify_ssa(fn)


def test_verify_ssa_rejects_recur_field_count_mismatch():
  n, m = ir.Var("N", Int64), ir.Var("M", Int64)
  wi, wj = ir.Var("i", Int64), ir.Var("j", Int64)
  res = ssa.Val("r", Float64)
  recur = ssa.Recur(
    shape=(n, m),
    indices=(wi, wj),
    offsets=((-1, 0),),
    fields=(Float64, Float64),  # 2 fields
    init_regions=(RecurInitRegion((ir.Const(0.0, Float64),)),),
    step_body=[],
    results=(res,),  # only 1 result!
  )
  fn = ssa.Function(name="bad_recur_fields", params=[n, m], body=[recur], results=[res])
  with pytest.raises(InternalError, match="field count mismatch"):
    verify_ssa(fn)


def test_verify_ssa_rejects_unordered_assign_scatter():
  n = ir.Var("N", Int64)
  idx = ssa.Val("idx", TensorType(Int64, (n,)))
  init_t = ssa.Val("init", TensorType(Float64, (n,)))
  res_t = ssa.Val("res", TensorType(Float64, (n,)))
  i = ir.Var("i", Int64)
  scat = ssa.Scatter(
    shape=(n,),
    indices=(i,),
    updates=(ssa.ScatterUpdate(ir.Const(1.0, Float64), "assign"),),
    dests=(TensorGet(idx, (i,)),),
    init_tensor=init_t,
    result=res_t,
    ordered=False,  # MUST be rejected!
  )
  fn = ssa.Function(
    name="bad_assign_scatter", params=[n, idx], body=[ssa.LiteralTensor(init_t, zero=True), scat], results=[res_t]
  )
  with pytest.raises(InternalError, match="ordered=True"):
    verify_ssa(fn)


def test_verify_ssa_rejects_invalid_slice_view_lineage():
  n = ir.Var("N", Int64)
  x = ssa.Val("x", TensorType(Float64, (n,)))
  y = ssa.Val("y", TensorType(Float64, (n,)))
  sv = ssa.Val("sv", TensorType(Float64, (n,)))
  fn = ssa.Function(
    name="bad_lineage",
    params=[n, x, y],
    body=[SliceView(sv, x, (ops.ZERO,), (n,), (ops.ONE,), view_of=y)],  # y is not an ancestor of x!
    results=[sv],
  )
  with pytest.raises(InternalError, match="not in base lineage"):
    verify_ssa(fn)


# ---------------------------------------------------------------------------
# 2. Dual-Pipeline Parity Across All 5 Ops (lift -> verify -> simplify -> bufferize -> verify_ir)
# ---------------------------------------------------------------------------


def test_dual_pipeline_map_2d_matmul_broadcast():
  def elem2d(a, b):
    return np.sin(a) * b + 1.0

  def matmul_fn(a, b):
    return a @ b

  def bcast_fn(col, row):
    return col + row * 2.0

  rng = np.random.default_rng(42)
  a = rng.standard_normal((16, 20))
  b = rng.standard_normal((16, 20))
  c = rng.standard_normal((20, 12))
  col = rng.standard_normal((10, 1))
  row = rng.standard_normal((1, 8))

  # Verify matmul emits directly into ssa.Map + nested ssa.Reduce + TensorGet
  ssa_fn = verify_ssa(_capture_direct_ssa(matmul_fn, a, c), allow_legacy=False)
  stmts = list(walk_ssa_stmts(ssa_fn.body))
  assert any(isinstance(s, ssa.Map) for s in stmts)
  assert any(isinstance(s, ssa.Reduce) for s in stmts)
  verify_ir(bufferize_ssa_to_ir(ssa_fn))

  _assert_dual_parity(elem2d, a, b)
  _assert_dual_parity(matmul_fn, a, c)
  _assert_dual_parity(bcast_fn, col, row)


def test_dual_pipeline_reduce_sum_max_lse_welford_custom():
  def red_sum_max(x):
    return np.sum(x) + np.max(x)

  def red_lse(x):
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))

  def red_welford_var(x):
    return np.var(x)

  def red_custom_monoid(x):
    return par.reduce(lambda a, b: a + b + a * b * 0.01, x, init=0.0)

  rng = np.random.default_rng(7)
  x = rng.standard_normal(128)

  for fn in (red_sum_max, red_lse, red_welford_var, red_custom_monoid):
    ssa_fn = verify_ssa(_capture_direct_ssa(fn, x), allow_legacy=False)
    assert any(isinstance(s, ssa.Reduce) for s in walk_ssa_stmts(ssa_fn.body))
    verify_ir(bufferize_ssa_to_ir(ssa_fn))
    _assert_dual_parity(fn, x, rtol=1e-9, atol=1e-9)


def test_dual_pipeline_recur_1d_scan_and_affine_ema():
  def scan_cumsum(x):
    return np.cumsum(x)

  def scan_ema(x):
    return par.scan(lambda acc, val: 0.85 * acc + 0.15 * val, x, init=0.0)

  rng = np.random.default_rng(11)
  x = rng.standard_normal(64)

  for fn in (scan_cumsum, scan_ema):
    ssa_fn = verify_ssa(_capture_direct_ssa(fn, x), allow_legacy=False)
    recurs = [s for s in walk_ssa_stmts(ssa_fn.body) if isinstance(s, ssa.Recur)]
    assert recurs and recurs[0].is_1d_scan and recurs[0].offsets == ((-1,),)
    buf_fn = verify_ir(bufferize_ssa_to_ir(ssa_fn))
    # 1D ssa.Recur with offsets == ((-1,),) lowers back to IndexScan!
    assert any(isinstance(s, ir.IndexScan) for s in ir.walk_stmts(buf_fn.body))
    _assert_dual_parity(fn, x, rtol=1e-9, atol=1e-9)


def test_dual_pipeline_recur_2d_wavefront_multifield_and_band():
  def edit_distance_banded(a, b):
    def step(top, left, diag, i, j):
      cost = 0.0 if a[i] == b[j] else 1.0
      return min(min(top + 1.0, left + 1.0), diag + cost)

    return par.wavefront(step, (len(a), len(b)), init_top=0.0, init_left=0.0, band=4)

  def two_field_dp(a, b):
    def step(top, left, diag, i, j):
      m = 1.0 if a[i] == b[j] else -1.0
      s0 = max(max(top[0] - 0.5, left[0] - 0.5), diag[0] + m)
      s1 = max(s0, max(top[1], left[1]))
      return (s0, s1)

    return par.wavefront(step, (len(a), len(b)), init_top=(0.0, 0.0), init_left=(0.0, 0.0))

  a = np.array([1, 2, 3, 2, 1, 4, 5, 2], dtype=np.int64)
  b = np.array([1, 3, 2, 2, 4, 5, 2, 1], dtype=np.int64)

  for fn in (edit_distance_banded, two_field_dp):
    ssa_fn = verify_ssa(_capture_direct_ssa(fn, a, b), allow_legacy=False)
    recurs = [s for s in walk_ssa_stmts(ssa_fn.body) if isinstance(s, ssa.Recur)]
    assert recurs and not recurs[0].is_1d_scan
    # Causal offsets in SSA are negative
    assert all(all(d <= 0 for d in off) and any(d < 0 for d in off) for off in recurs[0].offsets)
    buf_fn = verify_ir(bufferize_ssa_to_ir(ssa_fn))
    # N-D ssa.Recur lowers back to IndexWavefront!
    assert any(isinstance(s, ir.IndexWavefront) for s in ir.walk_stmts(buf_fn.body))
    _assert_dual_parity(fn, a, b)


def test_direct_1d_ssa_recur_lowers_to_verified_index_scan():
  n = ir.Var("N", Int64)
  x = ssa.Val("x", TensorType(Float64, (n,)))
  i = ir.Var("i", Int64)
  prev = ir.Var("prev", Float64)
  y = ssa.Val("y", TensorType(Float64, (n,)))
  recur = ssa.Recur(
    shape=(n,),
    indices=(i,),
    offsets=((-1,),),
    fields=(Float64,),
    init_regions=(RecurInitRegion((ir.Const(0.0, Float64),)),),
    step_body=[],
    results=(y,),
    predecessors=((prev,),),
    next_vals=(
      ops.prim("add", (ops.prim("mul", (prev, ir.Const(0.5, Float64)), Float64), TensorGet(x, (i,))), Float64),
    ),
  )
  fn = ssa.Function(name="direct_1d_recur", params=[n, x], body=[recur], results=[y])
  verify_ssa(fn)
  ir_fn = verify_ir(bufferize_ssa_to_ir(fn))
  assert any(isinstance(s, ir.IndexScan) for s in ir.walk_stmts(ir_fn.body))


def test_dual_pipeline_expand_filter_and_algebraic_fusion():
  def filter_compact(x):
    return x[x > 2.5]

  def reduce_of_filter(x):
    return np.sum(x[x > 2.5])

  def ragged_expand(x):
    rag = par.flatmap(lambda v: int(v), lambda v, k: v * 10.0 + float(k), x)
    return rag.values, rag.offsets

  x = np.array([1.0, 3.0, 0.5, 4.0, 2.5, 6.0, -1.0, 5.0], dtype=np.float64)
  counts = np.array([2, 0, 3, 1, 2], dtype=np.int64)

  # 1. Boolean filter emits directly as ssa.Expand(is_filter=True)
  ssa_f = verify_ssa(_capture_direct_ssa(filter_compact, x), allow_legacy=False)
  exps = [s for s in walk_ssa_stmts(ssa_f.body) if isinstance(s, ssa.Expand)]
  assert exps and exps[0].is_filter
  _assert_dual_parity(filter_compact, x)

  # 2. Reduce(Expand(0/1, p)) -> Reduce(where=p) algebraic fusion!
  ssa_rf = verify_ssa(_capture_direct_ssa(reduce_of_filter, x), allow_legacy=False)
  assert any(isinstance(s, ssa.Expand) and s.is_filter for s in walk_ssa_stmts(ssa_rf.body))
  ssa_algebraic_simplify(ssa_rf)
  verify_ssa(ssa_rf, "after filter-reduce fusion", allow_legacy=False)
  # ssa.Expand MUST be fused away into ssa.Reduce(where=...)
  assert not any(isinstance(s, ssa.Expand) for s in walk_ssa_stmts(ssa_rf.body))
  reds = [s for s in walk_ssa_stmts(ssa_rf.body) if isinstance(s, ssa.Reduce)]
  assert len(reds) == 1 and reds[0].where is not None
  buf_rf = verify_ir(bufferize_ssa_to_ir(ssa_rf))
  assert not any(isinstance(s, ir.IndexFilter) for s in ir.walk_stmts(buf_rf.body))
  _assert_dual_parity(reduce_of_filter, x)

  # 3. 1-to-K ragged expansion preserves exact offsets, total, and flat values
  ssa_e = verify_ssa(_capture_direct_ssa(ragged_expand, counts), allow_legacy=False)
  exps_e = [s for s in walk_ssa_stmts(ssa_e.body) if isinstance(s, ssa.Expand)]
  assert exps_e and not exps_e[0].is_filter and exps_e[0].offsets_result is not None
  verify_ir(bufferize_ssa_to_ir(ssa_e))
  _assert_dual_parity(ragged_expand, counts)


def test_dual_pipeline_scatter_folds_and_ordered_assign():
  def sc_add(idx, vals):
    return par.scatter_add(6, idx, vals)

  def sc_max(idx, vals):
    return par.scatter_reduce(6, idx, vals, op="max")

  def sc_min(idx, vals):
    return par.scatter_reduce(6, idx, vals, op="min")

  def sc_mul(idx, vals):
    return par.scatter_reduce(6, idx, vals, op="mul")

  def sc_ordered_assign(idx, vals):
    out = np.zeros(6, dtype=np.float64)
    out[idx] = vals
    return out

  # Duplicate indices intentionally test commutative folds AND last-write-wins assign!
  idx = np.array([2, 0, 2, 4, 0, 2, 5, 4], dtype=np.int64)
  vals = np.array([1.5, 2.0, 7.5, -3.0, 9.0, -4.5, 11.0, 6.0], dtype=np.float64)

  for fn in (sc_add, sc_max, sc_min, sc_mul):
    ssa_fn = verify_ssa(_capture_direct_ssa(fn, idx, vals), allow_legacy=False)
    assert any(isinstance(s, ssa.Scatter) for s in walk_ssa_stmts(ssa_fn.body))
    verify_ir(bufferize_ssa_to_ir(ssa_fn))
    _assert_dual_parity(fn, idx, vals)

  # Ordered assign MUST emit as ssa.Scatter(ordered=True) and bufferize with parallel=False
  ssa_asgn = verify_ssa(_capture_direct_ssa(sc_ordered_assign, idx, vals), allow_legacy=False)
  scats = [s for s in walk_ssa_stmts(ssa_asgn.body) if isinstance(s, ssa.Scatter)]
  assert len(scats) == 1 and scats[0].ordered is True and scats[0].updates[0].op == "assign"
  buf_asgn = verify_ir(bufferize_ssa_to_ir(ssa_asgn))
  ir_scats = [s for s in ir.walk_stmts(buf_asgn.body) if isinstance(s, ir.IndexScatter)]
  assert len(ir_scats) == 1 and ir_scats[0].parallel is False

  _assert_dual_parity(sc_ordered_assign, idx, vals)
  # Check exact last-write-wins: idx 2 -> -4.5, idx 0 -> 9.0, idx 4 -> 6.0, idx 5 -> 11.0
  got = par.jit(sc_ordered_assign, backend="multicore")(idx, vals)
  np.testing.assert_allclose(got, [9.0, 0.0, -4.5, 0.0, 6.0, 11.0])


# ---------------------------------------------------------------------------
# 3. Views Across Mutation & Copy-On-Write vs In-Place Reuse
# ---------------------------------------------------------------------------


def test_view_across_mutation_reanchored_and_inplace_reuse():
  def f(x):
    v = x[1:5]
    a = np.sum(v)
    x[2] = 99.0
    b = np.sum(v)
    return a + b

  x0 = np.arange(8, dtype=np.float64)
  ssa_fn = verify_ssa(_capture_direct_ssa(f, x0.copy()), allow_legacy=False)
  stmts = list(walk_ssa_stmts(ssa_fn.body))
  reds = [s for s in stmts if isinstance(s, ssa.Reduce)]
  sets = [s for s in stmts if isinstance(s, SetItem)]
  assert len(reds) == 2
  assert len(sets) == 1
  # First reduce reads pre-mutation x0; second reduce reads post-mutation x1!
  r0_tensors = {
    n.tensor
    for st in walk_ssa_stmts([reds[0]])
    for ex in ssa.ssa_stmt_reads(st)
    for n in walk_ssa_expr(ex)
    if isinstance(n, TensorGet)
  }
  r1_tensors = {
    n.tensor
    for st in walk_ssa_stmts([reds[1]])
    for ex in ssa.ssa_stmt_reads(st)
    for n in walk_ssa_expr(ex)
    if isinstance(n, TensorGet)
  }
  assert sets[0].base in r0_tensors
  assert sets[0].result in r1_tensors

  buf_fn = verify_ir(bufferize_ssa_to_ir(ssa_fn))
  stats = getattr(buf_fn, "_ssa_bufferize_stats", {})
  assert stats["cow_allocs"] == 0
  assert stats["inplace_reuses"] >= 1

  # Numerical & visible-mutation parity across backends
  _assert_dual_parity(f, x0, check_mutations=True)
  # Expected: a = 1+2+3+4 = 10, b = 1+99+3+4 = 107 => 117.0
  xc = x0.copy()
  res = par.jit(f, backend="c")(xc)
  assert res == pytest.approx(117.0)
  assert xc[2] == 99.0


def test_bufferize_copy_on_write_when_prior_version_live():
  """Escaped prior SSA version ``x0`` still live after ``x1 = SetItem(x0, 2, 99.0)``
  MUST trigger copy-on-write so ``x0`` is never corrupted."""
  n = ir.Const(6, Int64)
  x0 = ssa.Val("x0", TensorType(Float64, (n,)))
  x1 = ssa.Val("x1", TensorType(Float64, (n,)))
  y = ssa.Val("y", TensorType(Float64, (n,)))
  i = ir.Var("i", Int64)
  # Also keep a pre-mutation SliceView v0 live past x1!
  v0 = ssa.Val("v0", TensorType(Float64, (ir.Const(4, Int64),)))
  ri = ir.Var("ri", Int64)
  s_v0 = ssa.Val("s_v0", Float64)
  s_y = ssa.Val("s_y", Float64)
  ri2 = ir.Var("ri2", Int64)
  out = ssa.Val("out", Float64)

  fn = ssa.Function(
    name="cow_escaped_version",
    params=[],
    body=[
      ssa.LiteralTensor(x0, fill_value=ir.Const(2.0, Float64)),
      SliceView(v0, x0, (ir.Const(1, Int64),), (ir.Const(5, Int64),), (ops.ONE,), view_of=x0),
      SetItem(x1, x0, (ir.Const(2, Int64),), ir.Const(99.0, Float64)),
      # Read BOTH x0 (pre-mutation) and x1 (post-mutation)
      ssa.Map((n,), (i,), [], (y,), yields=(ops.prim("add", (TensorGet(x0, (i,)), TensorGet(x1, (i,))), Float64),)),
      # Read pre-mutation view v0 after x1!
      ssa.Reduce((ir.Const(4, Int64),), (ri,), (_make_add_fold(TensorGet(v0, (ri,))),), [], (s_v0,)),
      ssa.Reduce((n,), (ri2,), (_make_add_fold(TensorGet(y, (ri2,))),), [], (s_y,)),
      ssa.Const(out, ops.prim("add", (s_v0, s_y), Float64)),
    ],
    results=[out],
  )
  verify_ssa(fn)
  ir_fn = verify_ir(bufferize_ssa_to_ir(fn))
  stats = getattr(ir_fn, "_ssa_bufferize_stats", {})
  assert stats["cow_allocs"] == 1
  assert stats["inplace_reuses"] == 0

  # Compile & execute via C backend to prove x0/v0 was untouched!
  # x0 = [2, 2, 2, 2, 2, 2], x1 = [2, 2, 99, 2, 2, 2]
  # v0 = [2, 2, 2, 2] -> sum = 8.0
  # y  = [4, 4, 101, 4, 4, 4] -> sum = 121.0
  # out = 129.0
  assert _compile_and_run_scalar_ir_fn(ir_fn) == pytest.approx(129.0)


def test_bufferize_inplace_reuse_when_prior_version_dead():
  """Dead prior SSA version ``x0`` after ``x1 = SetItem(x0, 2, 99.0)`` MUST reuse
  ``x0``'s backing buffer in-place with zero extra ``ir.Alloc``."""
  n = ir.Const(6, Int64)
  x0 = ssa.Val("x0", TensorType(Float64, (n,)))
  x1 = ssa.Val("x1", TensorType(Float64, (n,)))
  ri = ir.Var("ri", Int64)
  s_x1 = ssa.Val("s_x1", Float64)

  fn = ssa.Function(
    name="inplace_dead_version",
    params=[],
    body=[
      ssa.LiteralTensor(x0, fill_value=ir.Const(2.0, Float64)),
      SetItem(x1, x0, (ir.Const(2, Int64),), ir.Const(99.0, Float64)),
      ssa.Reduce((n,), (ri,), (_make_add_fold(TensorGet(x1, (ri,))),), [], (s_x1,)),
    ],
    results=[s_x1],
  )
  verify_ssa(fn)
  ir_fn = verify_ir(bufferize_ssa_to_ir(fn))
  stats = getattr(ir_fn, "_ssa_bufferize_stats", {})
  assert stats["cow_allocs"] == 0
  assert stats["inplace_reuses"] == 1
  allocs = [s for s in ir.walk_stmts(ir_fn.body) if isinstance(s, ir.Alloc)]
  assert len(allocs) == 1

  # Execute: sum([2, 2, 99, 2, 2, 2]) == 109.0
  assert _compile_and_run_scalar_ir_fn(ir_fn) == pytest.approx(109.0)


def test_bufferize_map_bridge_to_buf_preserves_live_ssa_values():
  """Regression #915: direct-write fusion of `Map + BridgeToBuf` MUST NOT overwrite a
  still-live SSA value (subsequent read, returned tensor, surviving slice, or nested block),
  while still fusing single-use exports with zero temporary `ir.Alloc`."""
  n = ir.Const(4, Int64)
  ty = TensorType(Float64, (n,))

  # 1. Exact #915 reproducer: two maps export to same `dst`, then `first[0]` is read.
  for ordered in (False, True):
    dst = ir.Var("dst", BufType(Float64))
    first, second = ssa.Val("first", ty), ssa.Val("second", ty)
    alloc = ssa.LiteralTensor(ssa.Val("storage", ty), backing_buf=dst)
    m1 = ssa.Map(
      (n,), (ir.Var("i1", Int64),), [], (first,), (ir.Const(1.0, Float64),), ordered=ordered, parallel=not ordered
    )
    m2 = ssa.Map(
      (n,), (ir.Var("i2", Int64),), [], (second,), (ir.Const(2.0, Float64),), ordered=ordered, parallel=not ordered
    )
    v = ssa.Val("v", Float64)
    fn = ssa.Function(
      "reuse_live_read",
      [],
      [
        alloc,
        m1,
        ssa.BridgeToBuf(first, dst),
        m2,
        ssa.BridgeToBuf(second, dst),
        ssa.Const(v, TensorGet(first, (ir.Const(0, Int64),))),
      ],
      [v],
    )
    verify_ssa(fn, allow_legacy=False)
    ir_fn = verify_ir(bufferize_ssa_to_ir(fn))
    assert _compile_and_run_scalar_ir_fn(ir_fn) == pytest.approx(1.0)

  # 2. Returned first tensor must not be clobbered by a later BridgeToBuf to the same dst.
  dst_ret = ir.Var("dst_ret", BufType(Float64))
  first_r, second_r = ssa.Val("first_r", ty), ssa.Val("second_r", ty)
  fn_ret = ssa.Function(
    "reuse_returned_first",
    [],
    [
      ssa.LiteralTensor(ssa.Val("storage_r", ty), backing_buf=dst_ret),
      ssa.Map((n,), (ir.Var("ir1", Int64),), [], (first_r,), (ir.Const(1.0, Float64),)),
      ssa.BridgeToBuf(first_r, dst_ret),
      ssa.Map((n,), (ir.Var("ir2", Int64),), [], (second_r,), (ir.Const(2.0, Float64),)),
      ssa.BridgeToBuf(second_r, dst_ret),
    ],
    [first_r],
  )
  verify_ssa(fn_ret, allow_legacy=False)
  ir_ret = verify_ir(bufferize_ssa_to_ir(fn_ret))
  assert len([st for st in ir.walk_stmts(ir_ret.body) if isinstance(st, ir.Alloc)]) >= 2
  # Wrap returned array to read element 0 cleanly through the C backend
  ret_res = ir_ret.results[0]
  assert isinstance(ret_res, ir.ArrayResult)
  assert ret_res.buf.uid != dst_ret.uid

  # 3. Surviving SliceView rooted in `first` must remain intact after `second` writes `dst`.
  dst_sl = ir.Var("dst_sl", BufType(Float64))
  first_s, second_s = ssa.Val("first_s", ty), ssa.Val("second_s", ty)
  sl = ssa.Val("sl", TensorType(Float64, (ir.Const(2, Int64),)))
  v_sl = ssa.Val("v_sl", Float64)
  fn_sl = ssa.Function(
    "reuse_surviving_slice",
    [],
    [
      ssa.LiteralTensor(ssa.Val("storage_s", ty), backing_buf=dst_sl),
      ssa.Map((n,), (ir.Var("is1", Int64),), [], (first_s,), (ir.Const(1.0, Float64),)),
      ssa.BridgeToBuf(first_s, dst_sl),
      SliceView(sl, first_s, (ir.Const(1, Int64),), (ir.Const(3, Int64),), (ops.ONE,), view_of=first_s),
      ssa.Map((n,), (ir.Var("is2", Int64),), [], (second_s,), (ir.Const(2.0, Float64),)),
      ssa.BridgeToBuf(second_s, dst_sl),
      ssa.Const(v_sl, TensorGet(sl, (ir.Const(0, Int64),))),
    ],
    [v_sl],
  )
  verify_ssa(fn_sl, allow_legacy=False)
  ir_sl = verify_ir(bufferize_ssa_to_ir(fn_sl))
  assert _compile_and_run_scalar_ir_fn(ir_sl) == pytest.approx(1.0)

  # 4. Nested block (`ssa.If` without liveness or yielding `first` via phi) keeps `first` intact.
  dst_if = ir.Var("dst_if", BufType(Float64))
  first_t, second_t = ssa.Val("first_t", ty), ssa.Val("second_t", ty)
  first_e = ssa.Val("first_e", ty)
  chosen = ssa.Val("chosen", ty)
  v_if = ssa.Val("v_if", Float64)
  fn_if = ssa.Function(
    "reuse_nested_if",
    [],
    [
      ssa.LiteralTensor(ssa.Val("storage_if", ty), backing_buf=dst_if),
      ssa.If(
        cond=ir.Const(True, Bool),
        then=[
          ssa.Map((n,), (ir.Var("it1", Int64),), [], (first_t,), (ir.Const(1.0, Float64),)),
          ssa.BridgeToBuf(first_t, dst_if),
          ssa.Map((n,), (ir.Var("it2", Int64),), [], (second_t,), (ir.Const(2.0, Float64),)),
          ssa.BridgeToBuf(second_t, dst_if),
        ],
        orelse=[
          ssa.Map((n,), (ir.Var("ie1", Int64),), [], (first_e,), (ir.Const(3.0, Float64),)),
        ],
        phis=(ssa.Phi(chosen, first_t, first_e),),
      ),
      ssa.Const(v_if, TensorGet(chosen, (ir.Const(0, Int64),))),
    ],
    [v_if],
  )
  verify_ssa(fn_if, allow_legacy=False)
  ir_if = verify_ir(bufferize_ssa_to_ir(fn_if))
  assert _compile_and_run_scalar_ir_fn(ir_if) == pytest.approx(1.0)

  # 5. Positive single-use case: `tmp` dies at `BridgeToBuf`, so direct write emits zero extra Alloc.
  dst_su = ir.Var("dst_su", BufType(Float64))
  tmp_su = ssa.Val("tmp_su", ty)
  v_su = ssa.Val("v_su", Float64)
  fn_su = ssa.Function(
    "single_use_direct_write",
    [],
    [
      ssa.LiteralTensor(ssa.Val("storage_su", ty), backing_buf=dst_su),
      ssa.Map((n,), (ir.Var("isu", Int64),), [], (tmp_su,), (ir.Const(7.0, Float64),)),
      ssa.BridgeToBuf(tmp_su, dst_su),
      ssa.Const(v_su, ir.Load(dst_su, ir.Const(0, Int64))),
    ],
    [v_su],
  )
  verify_ssa(fn_su, allow_legacy=False)
  ir_su = verify_ir(bufferize_ssa_to_ir(fn_su))
  allocs_su = [st for st in ir.walk_stmts(ir_su.body) if isinstance(st, ir.Alloc)]
  assert len(allocs_su) == 1 and allocs_su[0].var.uid == dst_su.uid
  assert _compile_and_run_scalar_ir_fn(ir_su) == pytest.approx(7.0)


def test_index_scatter_cloning_and_legacy_bufferize_preserve_fields():
  """Regression #907: SSA cloning (`analysis`, `autodiff`) and legacy bufferization preserve
  `IndexScatter` field order, per-update `target` overrides, `where`, `loc`, `schedule_hint`,
  and user-defined `Fold`+`Carry` with full mutation isolation."""
  from parakeet.errors import SourceLocation
  from parakeet.ssa import analysis, autodiff

  n, zero = ir.Const(8, Int64), ir.Const(0, Int64)
  i = ir.Var("i", Int64)
  dst = ir.Var("dest", BufType(Int64))
  dst2 = ir.Var("dest2", BufType(Int64))
  loc = SourceLocation("scatter_test.py", 42, "scatter_fn")
  hint = ssa.IndexTileHint(tile_shape=(n,), stages=())

  # 1. Exact #907 reproducer with empty substitutions
  s_simple = ir.IndexScatter(
    shape=(n,),
    index=(i,),
    body=[],
    dest_size=n,
    target=i,
    updates=[ir.ScatterUpdate(dst, i, "assign", target=zero)],
    scope=ir.Scope("loop"),
    parallel=False,
    loc=None,
    where=ir.Const(True, Bool),
  )
  for clone_fn in (analysis.clone_ssa_stmt, autodiff._clone_ssa_stmt):
    cloned = clone_fn(ssa.LegacyStmt(s_simple), {}, {})
    assert isinstance(cloned, ssa.LegacyStmt)
    x = cloned.stmt
    assert isinstance(x, ir.IndexScatter)
    assert x.dest_size is n and x.target is i
    assert x.parallel is False and x.loc is None
    assert isinstance(x.where, ir.Const) and x.where.value is True
    assert x.updates[0].target is zero

  f_buf = ssa.Function("scatter_buf", [dst], [ssa.LegacyStmt(s_simple)], [])
  g_buf = bufferize_ssa_to_ir(verify_ssa(f_buf))
  assert isinstance(g_buf.body[0], ir.IndexScatter)
  assert g_buf.body[0].updates[0].target is zero

  # 2. Nonempty substitution, mixed shared + overridden targets, real loc, schedule_hint, Fold+Carry
  n_var = ir.Var("n_var", Int64)
  t_override = ir.Var("t_ovr", Int64)
  w_var = ir.Var("w_var", Bool)
  f_init = ir.Var("f_init", Float64)
  c_init = ir.Var("c_init", Int64)
  fa, fb = ir.Var("fa", Float64), ir.Var("fb", Float64)
  ca, cb = ir.Var("ca", Int64), ir.Var("cb", Int64)
  ftmp = ir.Var("ftmp", Float64)
  fold = ir.Fold(
    result=ir.Var("fr", Float64),
    value=ops.prim("add", (f_init, ir.Const(1.0, Float64)), Float64),
    a=fa,
    b=fb,
    combine=[ir.Assign(ftmp, ops.prim("add", (fa, fb), Float64))],
    combined=ftmp,
    init=f_init,
    op="structured",
    carries=[ir.Carry(ir.Var("cr", Int64), c_init, ca, cb, ops.prim("add", (ca, cb), Int64), init=c_init)],
  )
  dst_f = ir.Var("dest_f", BufType(Float64))
  s_rich = ir.IndexScatter(
    shape=(n_var,),
    index=(i,),
    body=[ir.Assign(ir.Var("tmp_b", Int64), n_var)],
    dest_size=n_var,
    target=i,
    updates=[
      ir.ScatterUpdate(dst_f, f_init, "fold", fold=fold, associative=True, commutative=True, target=None),
      ir.ScatterUpdate(dst2, i, "add", associative=True, commutative=True, target=t_override),
    ],
    scope=ir.Scope("loop_rich"),
    parallel=False,
    loc=loc,
    where=w_var,
    schedule_hint=ssa.IndexTileHint(tile_shape=(n_var,), stages=()),
  )
  n_sub = ir.Const(16, Int64)
  t_sub = ir.Const(3, Int64)
  w_sub = ir.Const(False, Bool)
  f_sub = ir.Const(2.5, Float64)
  c_sub = ir.Const(7, Int64)
  dst2_sub = ir.Var("dest2_sub", BufType(Int64))
  vm = {
    n_var.uid: n_sub,
    t_override.uid: t_sub,
    w_var.uid: w_sub,
    f_init.uid: f_sub,
    c_init.uid: c_sub,
    dst2.uid: dst2_sub,
  }
  for clone_fn in (analysis.clone_ssa_stmt, autodiff._clone_ssa_stmt):
    cloned = clone_fn(ssa.LegacyStmt(s_rich), vm, {})
    assert isinstance(cloned, ssa.LegacyStmt)
    x = cloned.stmt
    assert isinstance(x, ir.IndexScatter)
    assert x.shape == (n_sub,) and x.dest_size is n_sub and x.target is i
    assert x.parallel is False and x.loc is loc and x.where is w_sub
    assert isinstance(x.schedule_hint, ssa.IndexTileHint) and x.schedule_hint.tile_shape == (n_sub,)
    assert x.updates[0].target is None and x.updates[1].target is t_sub and x.updates[1].buf is dst2_sub
    assert x.updates[0].fold is not None and x.updates[0].fold is not fold
    assert x.updates[0].fold.init is f_sub and x.updates[0].fold.carries[0].init is c_sub
    # Mutating cloned lists must leave the original intact
    x.body.clear()
    x.updates[0].fold.combine.clear()
    x.updates[0].fold.carries.clear()
    x.updates.clear()
    assert len(s_rich.body) == 1
    assert len(s_rich.updates) == 2
    assert len(fold.combine) == 1
    assert len(fold.carries) == 1

  # Legacy bufferization preserves per-update override, loc, and lowered schedule_hint
  f_rich = ssa.Function(
    "scatter_rich", [n_var, t_override, w_var, f_init, c_init, dst_f, dst2], [ssa.LegacyStmt(s_rich)], []
  )
  g_rich = bufferize_ssa_to_ir(verify_ssa(f_rich))
  gx = g_rich.body[0]
  assert isinstance(gx, ir.IndexScatter)
  assert gx.loc is loc and gx.where is w_var and gx.parallel is False
  assert gx.updates[0].target is None and gx.updates[1].target is t_override
  assert isinstance(gx.schedule_hint, ssa.IndexTileHint) and gx.schedule_hint.tile_shape == (n_var,)
  assert hint.tile_shape == (n,)


def test_verify_ssa_carries_parallel_and_legacy_context_into_recur_regions():
  """Regression #908: `verify_ssa` carries `in_parallel` and `allow_legacy` into `RecurInitRegion`
  and `scan_emit`, while explicitly allowing `LegacyStmt` only inside `CustomAD.primal_body`."""
  n, zero = ir.Const(8, Int64), ir.Const(0, Int64)
  axis = ir.AxisBinding.THREAD_POOL
  par_sched = ir.OpSchedule((axis,), axis)
  ser_sched = ir.OpSchedule((ir.AxisBinding.SERIAL,), ir.AxisBinding.SERIAL)

  def _make_map(body, *, sched):
    y = ssa.Val("y", TensorType(Int64, (n,)))
    return ssa.Map((n,), (ir.Var("j", Int64),), body, (y,), (zero,), op_schedule=sched)

  # 1. Nested parallel Map inside RecurInitRegion AND step_body MUST both be rejected.
  for place in ("init", "step"):
    inner = _make_map([], sched=par_sched)
    reg = ssa.RecurInitRegion((zero,), [inner] if place == "init" else [])
    r = ssa.Recur(
      (n,),
      (ir.Var("i", Int64),),
      ((-1,),),
      (Int64,),
      (reg,),
      [inner] if place == "step" else [],
      (ssa.Val("r", TensorType(Int64, (n,))),),
      next_vals=(zero,),
    )
    outer = _make_map([r], sched=par_sched)
    with pytest.raises(InternalError, match="nested parallel"):
      verify_ssa(ssa.Function(f"nested_par_{place}", [], [outer], list(outer.results)))

  # 2. Legal serial child Map inside RecurInitRegion and step_body under parallel outer Map succeeds.
  inner_ser_init = _make_map([], sched=ser_sched)
  inner_ser_step = _make_map([], sched=ser_sched)
  r_ok = ssa.Recur(
    (n,),
    (ir.Var("i", Int64),),
    ((-1,),),
    (Int64,),
    (ssa.RecurInitRegion((zero,), [inner_ser_init]),),
    [inner_ser_step],
    (ssa.Val("r_ok", TensorType(Int64, (n,))),),
    next_vals=(zero,),
  )
  outer_ok = _make_map([r_ok], sched=par_sched)
  verify_ssa(ssa.Function("legal_serial_child", [], [outer_ok], list(outer_ok.results)), allow_legacy=False)

  # 3. Strict `allow_legacy=False` rejects LegacyStmt at root, in RecurInitRegion, and in scan_emit,
  # while explicitly permitting opaque LegacyStmt inside CustomAD.primal_body (still enforcing parallelism).
  legacy_comment = ssa.LegacyStmt(ir.Comment("legacy_probe"))
  with pytest.raises(InternalError, match="disallowed ssa.LegacyStmt"):
    verify_ssa(ssa.Function("root_legacy", [], [legacy_comment], []), allow_legacy=False)

  r_init_legacy = ssa.Recur(
    (n,),
    (ir.Var("i", Int64),),
    ((-1,),),
    (Int64,),
    (ssa.RecurInitRegion((zero,), [legacy_comment]),),
    [],
    (ssa.Val("r_il", TensorType(Int64, (n,))),),
    next_vals=(zero,),
  )
  with pytest.raises(InternalError, match="disallowed ssa.LegacyStmt"):
    verify_ssa(ssa.Function("init_legacy", [], [r_init_legacy], list(r_init_legacy.results)), allow_legacy=False)

  fa, fb = ir.Var("fa", Int64), ir.Var("fb", Int64)
  scan_fold = ir.Fold(ir.Var("sf", Int64), zero, fa, fb, [], ops.prim("add", (fa, fb), Int64), zero, "add")
  r_scan_legacy = ssa.Recur(
    (n,),
    (ir.Var("i", Int64),),
    ((-1,),),
    (Int64,),
    (),
    [],
    (ssa.Val("r_sl", TensorType(Int64, (n,))),),
    scan_fold=scan_fold,
    scan_emit=[legacy_comment],
  )
  with pytest.raises(InternalError, match="disallowed ssa.LegacyStmt"):
    verify_ssa(ssa.Function("scan_emit_legacy", [], [r_scan_legacy], list(r_scan_legacy.results)), allow_legacy=False)

  cad_out = ssa.Val("cad_out", Int64)
  cad_ok = ssa.CustomAD(
    name="opaque_rule",
    inputs=(),
    outputs=(cad_out,),
    primal_body=[legacy_comment],
    primal_yields=(zero,),
  )
  verify_ssa(ssa.Function("custom_ad_legacy_ok", [], [cad_ok], [cad_out]), allow_legacy=False)

  cad_par_out = ssa.Val("cad_par_out", Int64)
  cad_nested_par = ssa.CustomAD(
    name="opaque_nested_par",
    inputs=(),
    outputs=(cad_par_out,),
    primal_body=[_make_map([], sched=par_sched)],
    primal_yields=(zero,),
  )
  outer_cad = _make_map([cad_nested_par], sched=par_sched)
  with pytest.raises(InternalError, match="nested parallel"):
    verify_ssa(ssa.Function("custom_ad_nested_par", [], [outer_cad], list(outer_cad.results)), allow_legacy=False)


def test_bufferize_set_slice_cow_and_inplace():
  """``SetSlice`` respects COW when base is live and in-place reuse when base is dead."""
  n = ir.Const(6, Int64)
  x0 = ssa.Val("x0", TensorType(Float64, (n,)))
  x1 = ssa.Val("x1", TensorType(Float64, (n,)))
  ri0, ri1 = ir.Var("i0", Int64), ir.Var("i1", Int64)
  s0, s1 = ssa.Val("s0", Float64), ssa.Val("s1", Float64)
  out = ssa.Val("out", Float64)

  fn_cow = ssa.Function(
    name="set_slice_cow",
    params=[],
    body=[
      ssa.LiteralTensor(x0, fill_value=ir.Const(1.0, Float64)),
      SetSlice(x1, x0, (ir.Const(1, Int64),), (ir.Const(4, Int64),), (ops.ONE,), ir.Const(10.0, Float64)),
      ssa.Reduce((n,), (ri0,), (_make_add_fold(TensorGet(x0, (ri0,))),), [], (s0,)),
      ssa.Reduce((n,), (ri1,), (_make_add_fold(TensorGet(x1, (ri1,))),), [], (s1,)),
      ssa.Const(out, ops.prim("add", (s0, s1), Float64)),
    ],
    results=[out],
  )
  verify_ssa(fn_cow)
  ir_cow = verify_ir(bufferize_ssa_to_ir(fn_cow))
  assert ir_cow._ssa_bufferize_stats["cow_allocs"] == 1
  # sum(x0)=6.0, sum(x1)=1+10+10+10+1+1=33.0 => 39.0
  assert _compile_and_run_scalar_ir_fn(ir_cow) == pytest.approx(39.0)


def _make_iota_ssa_fn(name: str, n_val: int, builder):
  """Helper: create an ssa.Function with ``base = [1., 2., ..., n_val]`` and run ``builder(base, n)``."""
  n = ir.Const(n_val, Int64)
  i = ir.Var("iota_i", Int64)
  base = ssa.Val("base", TensorType(Float64, (n,)))
  init_map = ssa.Map(
    shape=(n,),
    indices=(i,),
    body=[],
    results=(base,),
    yields=(ops.prim("add", (ir.Cast(i, Float64), ir.Const(1.0, Float64)), Float64),),
  )
  stmts, out_val = builder(base, n)
  fn = ssa.Function(name=name, params=[], body=[init_map, *stmts], results=[out_val])
  verify_ssa(fn)
  return fn


def test_bufferize_overlapping_set_slice_forces_cow_even_when_base_dead():
  """Regression (Codex P1): overlapping ``SetSlice`` from ``SliceView(base, ...)``
  MUST preserve the old slice values even when ``base`` is dead after the update."""

  # 1. Forward overlap: base=[1,2,3,4,5,6], src=base[0:5], dst=SetSlice(base, 1:6, src)
  # Expected dst = [1, 1, 2, 3, 4, 5], sum = 16.0 (NOT 6.0 from overwriting in-place!).
  def build_fwd(base, n):
    src = ssa.Val("src", TensorType(Float64, (ir.Const(5, Int64),)))
    dst = ssa.Val("dst", TensorType(Float64, (n,)))
    ri = ir.Var("ri", Int64)
    out = ssa.Val("out", Float64)
    return (
      [
        SliceView(src, base, (ir.Const(0, Int64),), (ir.Const(5, Int64),), (ops.ONE,), view_of=base),
        SetSlice(dst, base, (ir.Const(1, Int64),), (ir.Const(6, Int64),), (ops.ONE,), src),
        ssa.Reduce((n,), (ri,), (_make_add_fold(TensorGet(dst, (ri,))),), [], (out,)),
      ],
      out,
    )

  ir_fwd = verify_ir(bufferize_ssa_to_ir(_make_iota_ssa_fn("overlap_fwd", 6, build_fwd)))
  assert ir_fwd._ssa_bufferize_stats["cow_allocs"] >= 1
  assert ir_fwd._ssa_bufferize_stats["inplace_reuses"] == 0
  assert _compile_and_run_scalar_ir_fn(ir_fwd) == pytest.approx(16.0)

  # 2. Reverse overlap: base=[1,2,3,4,5,6], src=base[1:6], dst=SetSlice(base, 0:5, src)
  # Expected dst = [2, 3, 4, 5, 6, 6], sum = 26.0.
  def build_rev(base, n):
    src = ssa.Val("src", TensorType(Float64, (ir.Const(5, Int64),)))
    dst = ssa.Val("dst", TensorType(Float64, (n,)))
    ri = ir.Var("ri", Int64)
    out = ssa.Val("out", Float64)
    return (
      [
        SliceView(src, base, (ir.Const(1, Int64),), (ir.Const(6, Int64),), (ops.ONE,), view_of=base),
        SetSlice(dst, base, (ir.Const(0, Int64),), (ir.Const(5, Int64),), (ops.ONE,), src),
        ssa.Reduce((n,), (ri,), (_make_add_fold(TensorGet(dst, (ri,))),), [], (out,)),
      ],
      out,
    )

  ir_rev = verify_ir(bufferize_ssa_to_ir(_make_iota_ssa_fn("overlap_rev", 6, build_rev)))
  assert ir_rev._ssa_bufferize_stats["cow_allocs"] >= 1
  assert ir_rev._ssa_bufferize_stats["inplace_reuses"] == 0
  assert _compile_and_run_scalar_ir_fn(ir_rev) == pytest.approx(26.0)

  # 3. Statically disjoint slices: base=[1,2,3,4,5,6], src=base[0:2], dst=SetSlice(base, 3:5, src)
  # Strictly disjoint [0,2) vs [3,5) -> safe in-place reuse! Expected dst = [1,2,3,1,2,6], sum = 15.0.
  def build_disjoint(base, n):
    src = ssa.Val("src", TensorType(Float64, (ir.Const(2, Int64),)))
    dst = ssa.Val("dst", TensorType(Float64, (n,)))
    ri = ir.Var("ri", Int64)
    out = ssa.Val("out", Float64)
    return (
      [
        SliceView(src, base, (ir.Const(0, Int64),), (ir.Const(2, Int64),), (ops.ONE,), view_of=base),
        SetSlice(dst, base, (ir.Const(3, Int64),), (ir.Const(5, Int64),), (ops.ONE,), src),
        ssa.Reduce((n,), (ri,), (_make_add_fold(TensorGet(dst, (ri,))),), [], (out,)),
      ],
      out,
    )

  ir_disj = verify_ir(bufferize_ssa_to_ir(_make_iota_ssa_fn("disjoint_slice", 6, build_disjoint)))
  assert ir_disj._ssa_bufferize_stats["cow_allocs"] == 0
  assert ir_disj._ssa_bufferize_stats["inplace_reuses"] == 1
  assert _compile_and_run_scalar_ir_fn(ir_disj) == pytest.approx(15.0)


def test_bufferize_self_reading_scatter_forces_cow():
  """``ssa.Scatter`` whose RHS reads from ``init_tensor`` MUST copy-on-write so
  later iterations never read partially overwritten elements."""

  # base = [1, 2, 3, 4, 5, 6]; for i in 0..5: dst[i+1] = base[i] (ordered assign)
  # Expected dst = [1, 1, 2, 3, 4, 5], sum = 16.0.
  def build_self_scatter(base, n):
    si = ir.Var("si", Int64)
    dst = ssa.Val("dst", TensorType(Float64, (n,)))
    ri = ir.Var("ri", Int64)
    out = ssa.Val("out", Float64)
    scat = ssa.Scatter(
      shape=(ir.Const(5, Int64),),
      indices=(si,),
      updates=(ssa.ScatterUpdate(TensorGet(base, (si,)), "assign"),),
      dests=(ops.iadd(si, ops.ONE),),
      init_tensor=base,
      result=dst,
      ordered=True,
      dest_size=n,
    )
    return [scat, ssa.Reduce((n,), (ri,), (_make_add_fold(TensorGet(dst, (ri,))),), [], (out,))], out

  ir_sc = verify_ir(bufferize_ssa_to_ir(_make_iota_ssa_fn("self_scatter", 6, build_self_scatter)))
  assert ir_sc._ssa_bufferize_stats["cow_allocs"] >= 1
  assert ir_sc._ssa_bufferize_stats["inplace_reuses"] == 0
  assert _compile_and_run_scalar_ir_fn(ir_sc) == pytest.approx(16.0)


def test_bufferize_aliased_multi_output_scatter_independent_storage():
  """Regression (Codex P1): multi-output ``ssa.Scatter`` with aliased ``init_tensor``s
  MUST give every output independent storage (at most one in-place reuse per backing
  buffer, with all COW copies reading pristine initial contents before scatter writes)."""

  # 1. Exact Codex repro: init_tensor=(base, base) with 6 elements, two ordered assigns
  #    writing 1.0 and 2.0 to dest=i, reducing sum(a[i] + b[i]) -> 6*(1+2) = 18.0 (NOT 24.0!).
  def build_aliased_full(base, n):
    si = ir.Var("si", Int64)
    a = ssa.Val("a", TensorType(Float64, (n,)))
    b = ssa.Val("b", TensorType(Float64, (n,)))
    ri = ir.Var("ri", Int64)
    out = ssa.Val("out", Float64)
    scat = ssa.Scatter(
      shape=(n,),
      indices=(si,),
      updates=(
        ssa.ScatterUpdate(ir.Const(1.0, Float64), "assign"),
        ssa.ScatterUpdate(ir.Const(2.0, Float64), "assign"),
      ),
      dests=(si,),
      init_tensor=(base, base),
      result=(a, b),
      ordered=True,
      dest_size=n,
    )
    red = ssa.Reduce(
      (n,),
      (ri,),
      (_make_add_fold(ops.prim("add", (TensorGet(a, (ri,)), TensorGet(b, (ri,))), Float64)),),
      [],
      (out,),
    )
    return [scat, red], out

  ir_full = verify_ir(bufferize_ssa_to_ir(_make_iota_ssa_fn("aliased_scatter_full", 6, build_aliased_full)))
  assert ir_full._ssa_bufferize_stats["cow_allocs"] >= 1
  assert ir_full._ssa_bufferize_stats["inplace_reuses"] <= 1
  assert _compile_and_run_scalar_ir_fn(ir_full) == pytest.approx(18.0)

  # 2. Sparse update on init_tensor=(base, base) proving COW copy happens BEFORE in-place write:
  #    base = [1, 2, 3, 4, 5, 6] (sum = 21); scatter only updates index 0 with (100.0, 200.0).
  #    a = [100, 2, 3, 4, 5, 6] (sum = 120), b = [200, 2, 3, 4, 5, 6] (sum = 220) => total 340.0!
  def build_aliased_sparse(base, n):
    si = ir.Var("si", Int64)
    a = ssa.Val("a", TensorType(Float64, (n,)))
    b = ssa.Val("b", TensorType(Float64, (n,)))
    ri = ir.Var("ri", Int64)
    out = ssa.Val("out", Float64)
    scat = ssa.Scatter(
      shape=(ir.Const(1, Int64),),
      indices=(si,),
      updates=(
        ssa.ScatterUpdate(ir.Const(100.0, Float64), "assign"),
        ssa.ScatterUpdate(ir.Const(200.0, Float64), "assign"),
      ),
      dests=(ops.ZERO,),
      init_tensor=(base, base),
      result=(a, b),
      ordered=True,
      dest_size=n,
    )
    red = ssa.Reduce(
      (n,),
      (ri,),
      (_make_add_fold(ops.prim("add", (TensorGet(a, (ri,)), TensorGet(b, (ri,))), Float64)),),
      [],
      (out,),
    )
    return [scat, red], out

  ir_sparse = verify_ir(bufferize_ssa_to_ir(_make_iota_ssa_fn("aliased_scatter_sparse", 6, build_aliased_sparse)))
  assert ir_sparse._ssa_bufferize_stats["cow_allocs"] >= 1
  assert ir_sparse._ssa_bufferize_stats["inplace_reuses"] <= 1
  assert _compile_and_run_scalar_ir_fn(ir_sparse) == pytest.approx(340.0)

  # 3. Overlapping SliceViews of the same backing buffer:
  #    base = [1, 2, 3, 4, 5, 6]; v0 = base[0:4] ([1,2,3,4]), v1 = base[2:6] ([3,4,5,6]).
  #    Update index 0 of both with (10.0, 20.0):
  #    a = [10, 2, 3, 4] (sum = 19), b = [20, 4, 5, 6] (sum = 35) => total 54.0!
  def build_aliased_views(base, n):
    vlen = ir.Const(4, Int64)
    v0 = ssa.Val("v0", TensorType(Float64, (vlen,)))
    v1 = ssa.Val("v1", TensorType(Float64, (vlen,)))
    si = ir.Var("si", Int64)
    a = ssa.Val("a", TensorType(Float64, (vlen,)))
    b = ssa.Val("b", TensorType(Float64, (vlen,)))
    ri = ir.Var("ri", Int64)
    out = ssa.Val("out", Float64)
    return (
      [
        SliceView(v0, base, (ir.Const(0, Int64),), (ir.Const(4, Int64),), (ops.ONE,), view_of=base),
        SliceView(v1, base, (ir.Const(2, Int64),), (ir.Const(6, Int64),), (ops.ONE,), view_of=base),
        ssa.Scatter(
          shape=(ir.Const(1, Int64),),
          indices=(si,),
          updates=(
            ssa.ScatterUpdate(ir.Const(10.0, Float64), "assign"),
            ssa.ScatterUpdate(ir.Const(20.0, Float64), "assign"),
          ),
          dests=(ops.ZERO,),
          init_tensor=(v0, v1),
          result=(a, b),
          ordered=True,
          dest_size=vlen,
        ),
        ssa.Reduce(
          (vlen,),
          (ri,),
          (_make_add_fold(ops.prim("add", (TensorGet(a, (ri,)), TensorGet(b, (ri,))), Float64)),),
          [],
          (out,),
        ),
      ],
      out,
    )

  ir_views = verify_ir(bufferize_ssa_to_ir(_make_iota_ssa_fn("aliased_scatter_views", 6, build_aliased_views)))
  assert ir_views._ssa_bufferize_stats["cow_allocs"] == 2
  assert ir_views._ssa_bufferize_stats["inplace_reuses"] == 0
  assert _compile_and_run_scalar_ir_fn(ir_views) == pytest.approx(54.0)


def test_fancy_indexing_set_dual_pipeline():
  """Regression (Codex P1): combined integer-array and boolean-mask assignments
  where lifted ``ssa.Expand`` total feeds a legacy ``IndexMap`` shape."""

  def f(x, idx, mask):
    x[idx] = -1
    x[mask, 0] = 5
    x[x > 15] = 0
    x[[1, 2], 3] = np.array([7.0, 8.0])
    return x

  x = np.arange(20.0).reshape(5, 4)
  idx = np.array([0, 3])
  mask = np.array([False, True, False, False, True])

  ssa_fn = verify_ssa(_capture_direct_ssa(f, x.copy(), idx, mask), allow_legacy=False)
  verify_ir(bufferize_ssa_to_ir(ssa_fn))
  _assert_dual_parity(f, x, idx, mask, check_mutations=True)


# ---------------------------------------------------------------------------
# 4. Runtime Check Exception Parity, Options/Env Hook & Pipeline Signature
# ---------------------------------------------------------------------------


def test_runtime_check_exception_parity():
  def oob_index(x, k):
    return x[k]

  def bad_matmul(a, b):
    return a @ b

  x = np.arange(5, dtype=np.float64)
  a = np.ones((3, 4), dtype=np.float64)
  b = np.ones((5, 2), dtype=np.float64)

  for fn, args, exc_cls in (
    (oob_index, (x, 10), IndexError),
    (bad_matmul, (a, b), ValueError),
  ):
    with par.options(skip_transforms=("ssa ir",)):
      with pytest.raises(exc_cls):
        par.jit(fn, backend="c")(*args)
    with pytest.raises(exc_cls):
      par.jit(fn, backend="c")(*args)


def test_always_on_ssa_skip_bisection_and_pipeline_signature():
  sig = inspect.signature(pipeline.run)
  assert list(sig.parameters) == ["fn", "options", "trace"]
  assert sig.parameters["trace"].default is None

  # Legacy ssa_ir toggle has been removed; 5-op SSA is always-on unconditionally
  assert not hasattr(par.config, "ssa_ir")

  def f(x):
    return np.sum(x * 2.0 + 1.0)

  x = np.arange(16, dtype=np.float64)
  seen_default: list[str] = []
  seen_skipped: list[str] = []

  j = par.jit(f, backend="c")
  j.trace_passes(x, _backend="c", _trace=lambda name, _fn: seen_default.append(name))
  assert "ssa ir" in seen_default

  with par.options(skip_transforms=("ssa ir",)):
    j.trace_passes(x, _backend="c", _trace=lambda name, _fn: seen_skipped.append(name))
  assert "ssa ir" not in seen_skipped


# ---------------------------------------------------------------------------
# 5. CUDA Simulator Smoke Test (Always-On SSA)
# ---------------------------------------------------------------------------


@_SKIP_NON_POSIX
def test_cuda_simulator_smoke_with_ssa_ir(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.api import _backends
  from parakeet.backends import cuda

  cuda.CudaDevice._instance = None
  _backends.pop("cuda", None)

  def saxpy_and_sum(x, y):
    z = x * np.float32(2.0) + y
    return np.sum(z[z > np.float32(0.0)])

  rng = np.random.default_rng(253)
  x = rng.standard_normal(64).astype(np.float32)
  y = rng.standard_normal(64).astype(np.float32)

  with par.options(device_threshold=1, device_fallback="error", blas=False):
    j = par.jit(saxpy_and_sum, backend="cuda")
    with par.options(skip_transforms=("ssa ir",)):
      r_leg = j(x, y)
    r_ssa = j(x, y)

  ref = float(np.sum((x * np.float32(2.0) + y)[(x * np.float32(2.0) + y) > np.float32(0.0)]))
  np.testing.assert_allclose(r_ssa, r_leg, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(r_ssa, ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 6. Stage 1 Regressions: Lift Stats, Strict Verify, & Fixed Edge Cases
# ---------------------------------------------------------------------------


def test_lift_stats_and_strict_allow_legacy_false():
  def pure_map_reduce(x):
    return np.sum(x * 2.0 + 1.0)

  x = np.arange(32, dtype=np.float64)
  ssa_fn = _capture_direct_ssa(pure_map_reduce, x)
  verify_ssa(ssa_fn, "strict pure", allow_legacy=False)
  stats = getattr(ssa_fn, "_ssa_lift_stats", None)
  assert isinstance(stats, dict)
  assert stats["lifted_ops"]["Reduce"] >= 1
  assert stats["legacy_stmts"] == {}
  assert stats["bridge_from_buf"] >= 1
  assert isinstance(stats["bridge_to_buf"], int)

  # Propagated onto ir.Function in pipeline.run
  captured_stats: list[dict | None] = []
  j = par.jit(pure_map_reduce, backend="c")
  j.trace_passes(
    x,
    _backend="c",
    _trace=lambda name, fn: captured_stats.append(getattr(fn, "_ssa_lift_stats", None)) if name == "ssa ir" else None,
  )
  assert len(captured_stats) == 1 and isinstance(captured_stats[0], dict)
  assert captured_stats[0]["legacy_stmts"] == {}

  # Structured while loops emit natively to ssa.While with zero LegacyStmt!
  def has_while(a):
    total = 0.0
    i = 0
    while i < len(a):
      total = total + a[i]
      i = i + 1
    return total

  ssa_w = _capture_direct_ssa(has_while, x)
  verify_ssa(ssa_w, "strict while", allow_legacy=False)
  w_stats = getattr(ssa_w, "_ssa_lift_stats", None)
  assert isinstance(w_stats, dict) and w_stats["legacy_stmts"] == {}

  # Mid-loop while break now lifts cleanly to pure Value-SSA with zero LegacyStmt (#680)
  def has_mid_break(a):
    total = 0.0
    i = 0
    while i < len(a):
      if a[i] > 10.0:
        break
      total = total + a[i]
      i = i + 1
    return total

  ssa_b = _capture_direct_ssa(has_mid_break, x)
  verify_ssa(ssa_b, "strict mid-break while", allow_legacy=False)
  b_stats = getattr(ssa_b, "_ssa_lift_stats", None)
  assert isinstance(b_stats, dict) and b_stats["legacy_stmts"] == {}

  # Strict allow_legacy=False still rejects any function containing an ssa.LegacyStmt
  legacy_fn = ssa.Function(
    name="has_legacy",
    params=(),
    body=[ssa.LegacyStmt(ir.Comment("synthetic legacy"))],
    results=(),
  )
  verify_ssa(legacy_fn, "permissive", allow_legacy=True)
  with pytest.raises(InternalError, match="allow_legacy=False"):
    verify_ssa(legacy_fn, "strict", allow_legacy=False)


def test_stage1_nested_sync_rtcall_and_partial_alloc_regressions():
  # 1. Impure RtCall taking lifted BufType var (local set sorted())
  def unique_sorted(a):
    s = set()
    for i in range(len(a)):
      s.add(a[i])
    return sorted(s)

  arr = np.array([3, 1, 2, 1, 5, 2], dtype=np.int64)
  assert par.jit(unique_sorted, backend="c")(arr) == [1, 2, 3, 5]

  # 2. Nested Reduce inside Map reading a lifted buffer across multiple maps
  def two_proj(x, w1, w2):
    h = np.tanh(x + 1.0)
    return h @ w1, h @ w2

  rng = np.random.default_rng(146)
  x = rng.standard_normal((8, 6))
  w1 = rng.standard_normal((6, 4))
  w2 = rng.standard_normal((6, 5))
  _assert_dual_parity(two_proj, x, w1, w2)

  # 3. Partial-write Alloc + IndexMap (vstack and literal 2D array) must not shrink Alloc
  def partial_allocs(a, b, r, v):
    cat = np.vstack((a, b))
    rot = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]) @ r @ v
    return cat, rot

  A = np.arange(20.0).reshape(4, 5)
  B = np.arange(20.0, 40.0).reshape(4, 5)
  R = np.arange(9.0).reshape(3, 3)
  V = np.ones(3)
  cat, rot = par.jit(partial_allocs, backend="c")(A, B, R, V)
  np.testing.assert_allclose(cat, np.vstack((A, B)))
  np.testing.assert_allclose(rot, R @ V)


def test_stage1_wavefront_filter_second_deriv_and_fixed_list_regressions():
  # 1. Negative-normal N-D wavefront preserves (-1, ..., -1) corner semantics
  def reverse_axis(x):
    def step(p, coord):
      return x[coord] + 0.25 * p[0] + 0.125 * p[1]

    return par.wavefront(step, x.shape, 0.0, offsets=((0, -1, 0, 0), (1, 0, 0, 1)), normal=(0, -2, 0, 3))

  x4 = np.arange(4 * 6 * 2 * 3, dtype="d").reshape((4, 6, 2, 3)) / 7.0
  expected = np.zeros_like(x4)
  for i, r, k, t in np.ndindex(x4.shape):
    j = x4.shape[1] - 1 - r
    a = expected[i, j + 1, k, t] if r else 0.0
    b = expected[i - 1, j, k, t - 1] if i and t else 0.0
    expected[i, j, k, t] = x4[i, j, k, t] + 0.25 * a + 0.125 * b
  np.testing.assert_allclose(par.jit(reverse_axis, backend="c")(x4), expected[-1, -1, -1, -1])

  # 2. Chained filter-filter-reduce fuses into 1 loop and respects skip_transforms=("filter fusion",)
  def double_filter_sum(x):
    y = par.filter(lambda v: v > 0.0, x)
    return np.sum(par.filter(lambda v: v < 0.75, y))

  xf = np.random.default_rng(21).uniform(-1.0, 1.0, 500)
  jdf = par.jit(double_filter_sum, backend="c")
  np.testing.assert_allclose(jdf(xf), xf[(xf > 0.0) & (xf < 0.75)].sum())
  spec_fused = jdf.specialize(xf)
  assert spec_fused.ir.count("for ") == 1

  def single_filter_sum(x):
    return np.sum(x[x > 0.5])

  jsf = par.jit(single_filter_sum, backend="c")
  with par.options(skip_transforms=("filter fusion",)):
    np.testing.assert_allclose(jsf(xf), xf[xf > 0.5].sum())
    assert jsf.specialize(xf).ir.count("for ") >= 2

  # 3. Second derivatives (self-reading ordered map scalar adjoint accumulation)
  def lse(v):
    return np.log(np.sum(np.exp(v)))

  def penalty(v):
    g = par.grad(lse)(v)
    return np.sum(g * g)

  xv = np.array([0.7, 0.9, 1.1, 1.2, 0.6])
  g_ssa = par.grad(penalty)(xv)
  with par.options(skip_transforms=("ssa ir",)):
    g_leg = par.grad(penalty)(xv)
  np.testing.assert_allclose(g_ssa, g_leg, rtol=1e-10, atol=1e-10)

  # 4. Stack-allocated Alloc (fixed_list) must not emit parakeet_release(&buf)
  def fixed_list_sum(n):
    stk = par.fixed_list(4, np.int64)
    for k in range(n):
      stk.append(k + 1)
    total = 0
    for k in range(len(stk)):
      total += stk[k]
    return total

  assert int(par.jit(fixed_list_sum, backend="c")(4)) == 10


# ---------------------------------------------------------------------------
# 7. Stage 2a: Loop-Lift Before SSA + Zero-Legacy Core Workloads (#301)
# ---------------------------------------------------------------------------


def _capture_post_loop_lift_ir(fn, *args, backend: str = "c") -> ir.Function:
  """Elaborate ``fn`` and capture its IR right after ``loop lift`` (immediately before ``ssa ir``)."""
  captured: list[ir.Function] = []

  class _StopTrace(Exception):
    pass

  def _on_trace(name: str, f: ir.Function) -> None:
    if name == "loop lift" and not captured:
      captured.append(f)
      raise _StopTrace()

  j = par.jit(fn, backend=backend)
  try:
    j.trace_passes(*args, _backend=backend, _trace=_on_trace)
  except _StopTrace:
    pass
  assert captured, "failed to capture post-loop-lift IR"
  return captured[0]


def test_stage2a_loop_lift_precedes_ssa_ir():
  def dp_2d_padded(x):
    m, n = x.shape
    dp = np.zeros((m + 1, n + 1), dtype=np.float64)
    for i in range(1, m + 1):
      for j in range(1, n + 1):
        dp[i, j] = x[i - 1, j - 1] + 0.25 * dp[i - 1, j] + 0.2 * dp[i, j - 1] + 0.15 * dp[i - 1, j - 1]
    return dp[m, n]

  def loop_reduce(x):
    acc = 0.0
    for i in range(len(x)):
      acc += x[i] * x[i]
    return acc

  rng = np.random.default_rng(301)
  grid = rng.standard_normal((8, 9))
  vec = rng.standard_normal(32)

  seen_order: list[str] = []
  captured_stats: dict[str, dict | None] = {}

  def _trace(name: str, fn_ir: ir.Function) -> None:
    seen_order.append(name)
    if name == "ssa ir":
      captured_stats[fn_ir.name] = getattr(fn_ir, "_ssa_lift_stats", None)

  par.jit(dp_2d_padded, backend="c").trace_passes(grid, _backend="c", _trace=_trace)
  assert "loop lift" in seen_order and "ssa ir" in seen_order
  assert seen_order.index("loop lift") < seen_order.index("ssa ir")

  wf_stats = captured_stats["dp_2d_padded"]
  assert isinstance(wf_stats, dict)
  assert wf_stats["lifted_ops"]["Recur"] >= 1
  assert wf_stats["legacy_stmts"] == {}

  # Strict allow_legacy=False verification on both loop-lifted wavefront DP and loop-lifted reduction
  ssa_wf = _capture_direct_ssa(dp_2d_padded, grid, run_loop_lift=True)
  verify_ssa(ssa_wf, "lifted wavefront DP", allow_legacy=False)
  assert ssa_wf._ssa_lift_stats["lifted_ops"]["Recur"] >= 1

  ssa_red = _capture_direct_ssa(loop_reduce, vec, run_loop_lift=True)
  verify_ssa(ssa_red, "lifted reduction loop", allow_legacy=False)
  assert ssa_red._ssa_lift_stats["lifted_ops"]["Reduce"] >= 1

  _assert_dual_parity(dp_2d_padded, grid)
  _assert_dual_parity(loop_reduce, vec)


def test_stage2a_zero_legacy_core_workloads():
  """Strict allow_legacy=False verification across all core operator workloads."""
  rng = np.random.default_rng(2026)

  def matmul_2d(a, b):
    return a @ b

  def causal_attn(q, k, v):
    scores = (q @ k.swapaxes(-2, -1)) * np.float32(0.125)
    t = scores.shape[-1]
    mask = np.arange(t)[:, None] >= np.arange(t)[None, :]
    scores = np.where(mask, scores, np.float32(-1e30))
    m = np.max(scores, axis=-1, keepdims=True)
    p = np.exp(scores - m)
    return (p / np.sum(p, axis=-1, keepdims=True)) @ v

  def cut_cross_entropy(h, w, targets):
    logits = h @ w
    m = np.max(logits, axis=1, keepdims=True)
    lse = np.log(np.sum(np.exp(logits - m), axis=1)) + m[:, 0]
    row_idx = np.arange(h.shape[0])
    return np.mean(lse - logits[row_idx, targets])

  def pairwise_1nn(queries, refs):
    d = queries[:, None, :] - refs[None, :, :]
    return np.argmin(np.sum(d * d, axis=2), axis=1)

  def gbdt_split(ids, g, h):
    gs = par.scatter_reduce(32, ids, g, op="add")
    hs = par.scatter_reduce(32, ids, h, op="add")
    gl = np.cumsum(gs)
    hl = np.cumsum(hs)
    gt = gl[-1]
    ht = hl[-1]
    gain = (gl * gl) / (hl + np.float32(1.0)) + ((gt - gl) * (gt - gl)) / (ht - hl + np.float32(1.0))
    return np.argmax(gain)

  def explicit_wavefront(a, b):
    def step(p, coord):
      i, j = coord
      match = np.int32(2) if a[i] == b[j] else np.int32(-1)
      return max(p[0] + match, max(p[1] - np.int32(2), p[2] - np.int32(2)))

    return par.wavefront(step, (a.shape[0], b.shape[0]), np.int32(0), offsets=((1, 1), (1, 0), (0, 1)))

  def nested_inner_map(x, y):
    def center(row):
      values = np.array([np.sum((row + other) ** 2) for other in y])
      return np.sum(values - np.max(values))

    return par.map(center, x)

  a2 = rng.standard_normal((16, 12)).astype(np.float32)
  b2 = rng.standard_normal((12, 10)).astype(np.float32)
  q = (rng.standard_normal((1, 2, 16, 8)) * 0.2).astype(np.float32)
  k = (rng.standard_normal((1, 2, 16, 8)) * 0.2).astype(np.float32)
  v = (rng.standard_normal((1, 2, 16, 8)) * 0.2).astype(np.float32)
  h_cce = (rng.standard_normal((16, 12)) * 0.05).astype(np.float32)
  w_cce = (rng.standard_normal((12, 24)) * 0.05).astype(np.float32)
  t_cce = rng.integers(24, size=16, dtype=np.int64)
  q_nn = rng.standard_normal((16, 8)).astype(np.float32)
  r_nn = rng.standard_normal((32, 8)).astype(np.float32)
  bins = rng.integers(32, size=512, dtype=np.int64)
  grad = rng.standard_normal(512).astype(np.float32)
  hess = rng.uniform(0.1, 1.0, 512).astype(np.float32)
  seq_a = rng.integers(4, size=16, dtype=np.int32)
  seq_b = rng.integers(4, size=16, dtype=np.int32)
  nx = rng.standard_normal((6, 4)).astype(np.float32)
  ny = rng.standard_normal((8, 4)).astype(np.float32)

  cases = [
    ("matmul_2d", matmul_2d, (a2, b2), {"Map": 1, "Reduce": 1}),
    ("causal_attn", causal_attn, (q, k, v), {"Map": 4, "Reduce": 4}),
    ("cut_cross_entropy", cut_cross_entropy, (h_cce, w_cce, t_cce), {"Map": 3, "Reduce": 4}),
    ("pairwise_1nn", pairwise_1nn, (q_nn, r_nn), {"Map": 1, "Reduce": 2}),
    ("gbdt_split", gbdt_split, (bins, grad, hess), {"Scatter": 2, "Recur": 2, "Reduce": 1}),
    ("explicit_wavefront", explicit_wavefront, (seq_a, seq_b), {"Recur": 1}),
    ("nested_inner_map", nested_inner_map, (nx, ny), {"Map": 2, "Reduce": 3}),
  ]

  for label, fn, args, min_ops in cases:
    ssa_fn = _capture_direct_ssa(fn, *args, run_loop_lift=True)
    verify_ssa(ssa_fn, f"strict zero-legacy ({label})", allow_legacy=False)
    stats = ssa_fn._ssa_lift_stats
    assert stats["legacy_stmts"] == {}, f"{label} had unexpected legacy_stmts: {stats['legacy_stmts']}"
    for op_name, min_cnt in min_ops.items():
      assert stats["lifted_ops"][op_name] >= min_cnt, f"{label}: expected {op_name} >= {min_cnt}, got {stats}"
    _assert_dual_parity(fn, *args, backends=("c",), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize("case", ["transpose", "rewrite", "readonly", "offset", "padded"])
def test_defining_export_preserves_layout_and_live_source(ordered, case):
  n = ir.Const(2, Int64)
  ty = TensorType(Float64, (n, n))
  dst = ir.Var("dst", BufType(Float64))
  a, b = ssa.Val("a", ty), ssa.Val("b", ty)
  i, j = ir.Var("i", Int64), ir.Var("j", Int64)
  strides = {"transpose": (ops.ONE, n), "padded": (ir.Const(4, Int64), ops.ONE)}.get(case)
  offset = ops.ONE if case == "offset" else ops.ZERO
  body = [
    ssa.Map((n, n), (i, j), [], (a,), (ir.Cast(i, Float64),), ordered=ordered, parallel=not ordered),
    ssa.BridgeToBuf(a, dst, offset=offset, strides=strides, define_buf=True),
  ]
  if case == "rewrite":
    body.extend(
      [
        ssa.Map(
          (n, n),
          (ir.Var("k", Int64), ir.Var("l", Int64)),
          [],
          (b,),
          (ir.Const(2.0, Float64),),
          ordered=ordered,
          parallel=not ordered,
        ),
        ssa.BridgeToBuf(b, dst),
      ]
    )
    value = TensorGet(a, (ops.ONE, ops.ZERO))
  else:
    index = {"transpose": 1, "readonly": 2, "offset": 3, "padded": 4}[case]
    value = ir.Load(dst, ir.Const(index, Int64))
  result = ssa.Val("result", Float64)
  body.append(ssa.Const(result, value))
  fn = ssa.Function("defining_export", [], body, [result])
  verify_ssa(fn, allow_legacy=False)
  lowered = verify_ir(bufferize_ssa_to_ir(fn))
  aliases = [s for s in lowered.body if isinstance(s, ir.Assign) and s.var is dst]
  assert bool(aliases) == (case == "readonly")
  assert _compile_and_run_scalar_ir_fn(lowered) == 1.0


@pytest.mark.parametrize(
  "case, expected", [("cross", 4), ("self", 8), ("independent", 4), ("suffix", 3), ("prefix", 3), ("override", 3)]
)
@pytest.mark.parametrize("fusion", [True, False])
def test_sibling_scatter_dependencies_and_targets(case, expected, fusion):
  root = ir.Scope("fn")
  dst = ir.Var("dst", BufType(Float64))
  root.owned.append(dst)
  n = ir.Const(2, Int64)
  one = ir.Const(1.0, Float64)

  def scatter(name, second):
    i, k, t = (ir.Var(f"{v}_{name}", Int64) for v in ("i", "k", "t"))
    body = []
    base = i
    if case == "prefix":
      body.append(ir.Assign(k, ops.isub(ops.ONE, i)))
      base = k
    target, override, value = ops.ZERO, None, one
    if second:
      if case in ("cross", "self"):
        value = ir.Load(dst, ops.ZERO)
        if case == "cross":
          target = ops.ONE
      elif case in ("suffix", "prefix", "override"):
        body.append(ir.Assign(t, ops.isub(ops.ONE, base)))
        if case == "override":
          override = t
        else:
          target = t
    update = ir.ScatterUpdate(dst, value, "add", target=override)
    return ir.IndexScatter((n,), (i,), body, n, target, [update], ir.Scope("scatter", root), parallel=False)

  fn = ir.Function(
    "siblings",
    [],
    [ir.Alloc(dst, n, zero=True), scatter("a", False), scatter("b", True)],
    [ir.Load(dst, ops.ONE if case == "cross" else ops.ZERO)],
    root,
  )
  verify_ir(fn)
  assert _compile_and_run_scalar_ir_fn(fn, fusion=fusion) == expected


def test_defining_export_owns_original_storage_after_rebinding():
  n = ir.Const(2, Int64)
  ty = TensorType(Float64, (n,))
  dst = ir.Var("dst", BufType(Float64))
  a = ssa.Val("a", ty)
  b = ssa.Val("b", ty)
  other = ir.Var("other", BufType(Float64))
  value = ssa.Val("value", Float64)
  body = [
    ssa.Map((n,), (ir.Var("i", Int64),), [], (a,), (ir.Const(1.0, Float64),)),
    ssa.BridgeToBuf(a, dst, define_buf=True),
    ssa.Map((n,), (ir.Var("j", Int64),), [], (b,), (ir.Const(2.0, Float64),)),
    ssa.BridgeToBuf(b, other, define_buf=True),
    ssa.LegacyStmt(ir.Assign(dst, other)),
    ssa.Const(value, ops.prim("add", (TensorGet(a, (ops.ZERO,)), ir.Load(dst, ops.ZERO)), Float64)),
  ]
  fn = ssa.Function("rebind_export", [], body, [value])
  lowered = verify_ir(bufferize_ssa_to_ir(fn))
  assert dst not in lowered.scope.owned
  assert _compile_and_run_scalar_ir_fn(lowered) == 3.0


@pytest.mark.parametrize("rewrite", [True, False])
def test_checkpoint_export_accounts_for_writes_after_the_region(rewrite):
  n = ir.Const(2, Int64)
  ty = TensorType(Float64, (n,))
  src, dst = ir.Var("src", BufType(Float64)), ir.Var("dst", BufType(Float64))
  a, x, y, saved = (ssa.Val(name, ty) for name in ("a", "x", "y", "saved"))
  body = [
    ssa.LiteralTensor(ssa.Val("storage", ty), backing_buf=src),
    ssa.Map((n,), (ir.Var("i", Int64),), [], (a,), (ir.Const(1.0, Float64),)),
    ssa.BridgeToBuf(a, src),
    ssa.BridgeFromBuf(x, src),
    ssa.Checkpoint([ssa.BridgeToBuf(x, dst, define_buf=True), ssa.BridgeFromBuf(y, dst)], (saved,), (y,)),
  ]
  if rewrite:
    b = ssa.Val("b", ty)
    body.extend(
      [
        ssa.Map((n,), (ir.Var("j", Int64),), [], (b,), (ir.Const(2.0, Float64),)),
        ssa.BridgeToBuf(b, src),
      ]
    )
  result = ssa.Val("result", Float64)
  body.append(ssa.Const(result, TensorGet(saved, (ops.ZERO,))))
  fn = ssa.Function("checkpoint_export", [], body, [result])
  verify_ssa(fn, allow_legacy=False)
  lowered = verify_ir(bufferize_ssa_to_ir(fn))
  assert any(isinstance(s, ir.Assign) and s.var is dst for s in lowered.body) == (not rewrite)
  assert _compile_and_run_scalar_ir_fn(lowered) == 1.0


def test_export_call_effects_distinguish_reads_writes_and_pointer_escapes():
  from parakeet.ssa.bufferize import _Bufferizer

  arg, out, buf = (ir.Var(name, BufType(Float64)) for name in ("arg", "out", "buf"))
  read = ir.Load(arg, ops.ZERO)
  call = ssa.LegacyStmt(ir.CallSub(0, (buf,), (out,)))
  for extra, result, unsafe in [
    ([], out, False),
    ([ir.Store(arg, ops.ZERO, read)], out, True),
    ([], arg, True),
    ([ir.Assign(ir.Var("alias", arg.type), arg)], out, True),
  ]:
    lower = _Bufferizer(ssa.Function("caller", [], [], []))
    body = [ir.Alloc(out, ops.ONE), ir.Store(out, ops.ZERO, read), *extra]
    lower._bufferized_subs.append(ir.Function("callee", [arg], body, [result], ir.Scope("fn")))
    assert lower._buf_may_be_written_in(buf.uid, [call]) == unsafe


def test_export_runtime_call_needs_local_allocations_on_every_path():
  from parakeet.ssa.bufferize import _Bufferizer

  buf, tmp = (ir.Var(name, BufType(Float64)) for name in ("buf", "tmp"))
  lower = _Bufferizer(ssa.Function("caller", [], [], []))
  use = ir.Assign(ir.Var("status", Int64), ir.RtCall("update", (tmp,), Int64, pure=False))
  alloc = ir.Alloc(tmp, ops.ONE)
  for prefix, unsafe in [
    ([alloc], False),
    ([], True),
    ([ir.If(ops.TRUE, [alloc], [])], True),
    ([alloc, ir.Assign(tmp, buf)], True),
  ]:
    region = ssa.LegacyStmt(ir.If(ops.TRUE, [*prefix, use], []))
    assert lower._buf_may_be_written_in(buf.uid, [region]) == unsafe
