"""Tests for Issue #155: decoupling operator dependence semantics from
target-aware execution scheduling (parakeet/transforms/schedule.py).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import parakeet as par
from parakeet.errors import InternalError
from parakeet.ndtypes import BufType, Float32, Int64
from parakeet.syntax import ir
from parakeet.syntax.ir import AxisBinding, OpSchedule
from parakeet.syntax.ops import ZERO, I
from parakeet.target import TargetProfile
from parakeet.transforms.schedule import schedule_ops
from parakeet.transforms.verify import verify_schedule


def _cpu_target() -> TargetProfile:
  return TargetProfile(kind="cpu", name="test-cpu", num_compute_units=8, vector_width=8)


def _gpu_target() -> TargetProfile:
  return TargetProfile(kind="cuda", name="test-gpu", num_compute_units=108, vector_width=32)


def _make_fn(body: list[ir.Stmt], params: list | None = None) -> ir.Function:
  return ir.Function("test_sched", params or [], body, [], ir.Scope("fn"))


def test_schedule_cpu_vs_gpu_and_ordered_semantics():
  n = ir.Var("n", I)
  d = ir.Var("d", I)
  i, j = ir.Var("i", I), ir.Var("j", I)
  m = ir.IndexMap((n, d), (i, j), [], ir.Scope("loop"), ordered=False, parallel=True)
  fn = _make_fn([m], [n, d])

  # Multicore CPU
  schedule_ops(fn, SimpleNamespace(parallel=True, target=_cpu_target()))
  verify_schedule(fn)
  assert m.schedule is not None
  assert m.schedule.dispatch == AxisBinding.THREAD_POOL
  assert m.schedule.axes == (AxisBinding.THREAD_POOL, AxisBinding.SIMD)
  assert m.schedule.is_parallel and m.parallel

  # Serial C backend
  schedule_ops(fn, SimpleNamespace(parallel=False, target=_cpu_target()))
  verify_schedule(fn)
  assert m.schedule.dispatch == AxisBinding.SERIAL
  assert m.schedule.axes == (AxisBinding.SERIAL, AxisBinding.SIMD)
  assert m.schedule.reason == "backend_serial"
  assert not m.schedule.is_parallel and not m.parallel

  # GPU target
  schedule_ops(fn, SimpleNamespace(parallel=True, target=_gpu_target()))
  verify_schedule(fn)
  assert m.schedule.dispatch == AxisBinding.GPU_GRID
  assert m.schedule.axes == (AxisBinding.GPU_GRID, AxisBinding.GPU_LANE)
  assert m.schedule.is_parallel and m.parallel

  # Ordered map is NEVER scheduled parallel or SIMD, even on GPU
  m_ord = ir.IndexMap((n, d), (i, j), [], ir.Scope("loop"), ordered=True, parallel=True)
  fn_ord = _make_fn([m_ord], [n, d])
  schedule_ops(fn_ord, SimpleNamespace(parallel=True, target=_gpu_target()))
  verify_schedule(fn_ord)
  assert m_ord.schedule is not None
  assert m_ord.schedule.dispatch == AxisBinding.SERIAL
  assert m_ord.schedule.axes == (AxisBinding.SERIAL, AxisBinding.SERIAL)
  assert m_ord.schedule.reason == "ordered"
  assert not m_ord.parallel


def test_single_output_with_a_dynamic_inner_loop_stays_on_gpu():
  n = ir.Var("n", I)
  for target, parallel in ((_gpu_target(), True), (_cpu_target(), False)):
    i, j = ir.Var("i", I), ir.Var("j", I)
    body = [ir.ForRange(j, ir.Const(0, I), n, ir.Const(1, I), [], ir.Scope("loop"))]
    op = ir.IndexMap((ir.Const(1, I),), (i,), body, ir.Scope("loop"), ordered=False, parallel=True)
    fn = _make_fn([op], [n])
    schedule_ops(fn, SimpleNamespace(parallel=True, target=target))
    verify_schedule(fn)
    assert op.schedule.is_parallel == parallel


def test_schedule_resolves_nested_parallel_and_tiny_vs_heavy():
  n = ir.Var("n", I)
  i, j = ir.Var("i", I), ir.Var("j", I)

  # Nested IndexMap(parallel=True) inside IndexMap(parallel=True) is cleanly resolved
  inner = ir.IndexMap((n,), (j,), [], ir.Scope("loop"), ordered=False, parallel=True)
  outer = ir.IndexMap((n,), (i,), [inner], ir.Scope("loop"), ordered=False, parallel=True)
  fn = _make_fn([outer], [n])
  schedule_ops(fn, SimpleNamespace(parallel=True, target=_cpu_target()))
  verify_schedule(fn)
  assert outer.schedule is not None and outer.schedule.is_parallel
  assert inner.schedule is not None and not inner.schedule.is_parallel
  assert inner.schedule.reason == "nested"
  assert inner.schedule.axes == (AxisBinding.SIMD,)

  # Statically tiny flat map (16 elements, no inner loops) -> SERIAL/SIMD ("tiny")
  tiny = ir.IndexMap((ir.Const(16, I),), (i,), [], ir.Scope("loop"), ordered=False, parallel=True)
  fn_tiny = _make_fn([tiny])
  schedule_ops(fn_tiny, SimpleNamespace(parallel=True, target=_cpu_target()))
  verify_schedule(fn_tiny)
  assert tiny.schedule is not None and not tiny.schedule.is_parallel
  assert tiny.schedule.reason == "tiny"
  assert tiny.schedule.axes == (AxisBinding.SIMD,)

  # Statically small outer map (16 elements) with heavy inner loop -> PARALLEL!
  inner_heavy = ir.IndexMap((n,), (j,), [], ir.Scope("loop"), ordered=False, parallel=True)
  outer_heavy = ir.IndexMap((ir.Const(16, I),), (i,), [inner_heavy], ir.Scope("loop"), ordered=False, parallel=True)
  fn_heavy = _make_fn([outer_heavy], [n])
  schedule_ops(fn_heavy, SimpleNamespace(parallel=True, target=_cpu_target()))
  verify_schedule(fn_heavy)
  assert outer_heavy.schedule is not None and outer_heavy.schedule.is_parallel
  assert inner_heavy.schedule is not None and not inner_heavy.schedule.is_parallel

  # Unit outer map (1 element) stays SERIAL even with inner loop
  inner_u = ir.IndexMap((n,), (j,), [], ir.Scope("loop"), ordered=False, parallel=True)
  outer_u = ir.IndexMap((ir.Const(1, I),), (i,), [inner_u], ir.Scope("loop"), ordered=False, parallel=True)
  fn_u = _make_fn([outer_u], [n])
  schedule_ops(fn_u, SimpleNamespace(parallel=True, target=_cpu_target()))
  verify_schedule(fn_u)
  assert outer_u.schedule is not None and not outer_u.schedule.is_parallel
  assert outer_u.schedule.reason == "unit"
  # Because outer_u was scheduled SERIAL, inner_u is now eligible for top-level parallelism!
  assert inner_u.schedule is not None and inner_u.schedule.is_parallel


def test_verify_schedule_catches_invalid_schedules():
  n = ir.Var("n", I)
  i, j = ir.Var("i", I), ir.Var("j", I)

  # 1. Missing schedule
  m = ir.IndexMap((n,), (i,), [], ir.Scope("loop"))
  with pytest.raises(InternalError, match="missing an OpSchedule"):
    verify_schedule(_make_fn([m], [n]))

  # 2. Ordered map marked parallel
  m_ord = ir.IndexMap((n,), (i,), [], ir.Scope("loop"), ordered=True)
  m_ord.schedule = OpSchedule((AxisBinding.THREAD_POOL,), AxisBinding.THREAD_POOL)
  with pytest.raises(InternalError, match="ordered IndexMap"):
    verify_schedule(_make_fn([m_ord], [n]))

  # 3. Nested parallel operator
  inner = ir.IndexMap((n,), (j,), [], ir.Scope("loop"))
  inner.schedule = OpSchedule((AxisBinding.THREAD_POOL,), AxisBinding.THREAD_POOL)
  outer = ir.IndexMap((n,), (i,), [inner], ir.Scope("loop"))
  outer.schedule = OpSchedule((AxisBinding.THREAD_POOL,), AxisBinding.THREAD_POOL)
  with pytest.raises(InternalError, match="nested parallel"):
    verify_schedule(_make_fn([outer], [n]))

  # 4. Axis count mismatch
  m_bad = ir.IndexMap((n, n), (i, j), [], ir.Scope("loop"))
  m_bad.schedule = OpSchedule((AxisBinding.THREAD_POOL,), AxisBinding.THREAD_POOL)
  with pytest.raises(InternalError, match="has rank 2"):
    verify_schedule(_make_fn([m_bad], [n]))


def test_schedule_gpu_shared_tile_and_warp_reduce_plans():
  n, m_dim, k_dim = ir.Var("n", I), ir.Var("m", I), ir.Var("k", I)
  b, i, j, k = ir.Var("b", I), ir.Var("i", I), ir.Var("j", I), ir.Var("k", I)
  acc = ir.Var("acc", Float32)
  a_v, b_v = ir.Var("a", Float32), ir.Var("b", Float32)
  fold = ir.Fold(acc, ZERO, a_v, b_v, [], a_v, init=ir.Const(0.0, Float32), op="add")
  red = ir.IndexReduce((k_dim,), (k,), [], [fold], ir.Scope("loop"), ir.Scope("fn"))

  # GPU SharedTilePlan on IndexTile
  plan = ir.SharedTilePlan((n, m_dim, k_dim), (b, i, j), [], red, [], [], (), (), [], [fold])
  tile = ir.IndexTile(
    (n, m_dim, k_dim),
    (None, ir.Const(64, I), ir.Const(64, I)),
    (ir.Var("o0", I), ir.Var("o1", I), ir.Var("o2", I)),
    (ir.Var("e0", I), ir.Var("e1", I), ir.Var("e2", I)),
    [],
    [],
    ir.Scope("loop"),
    level="shared",
    shared_tile=plan,
  )
  fn_t = _make_fn([tile], [n, m_dim, k_dim])
  schedule_ops(fn_t, SimpleNamespace(parallel=True, target=_gpu_target()))
  verify_schedule(fn_t)
  assert tile.schedule is not None
  assert tile.schedule.dispatch == AxisBinding.GPU_SHARED
  assert tile.schedule.axes == (AxisBinding.GPU_GRID, AxisBinding.GPU_SHARED, AxisBinding.GPU_SHARED)
  assert tile.schedule.reason == "gpu_shared_tile"

  # GPU WarpRowReducePlan on IndexMap
  wplan = ir.WarpRowReducePlan((n, m_dim), (b, i), k_dim, [ir.WarpRowStage([], red, [])])
  wmap = ir.IndexMap((n, m_dim), (b, i), [red], ir.Scope("loop"), warp_reduce=wplan)
  fn_w = _make_fn([wmap], [n, m_dim, k_dim])
  schedule_ops(fn_w, SimpleNamespace(parallel=True, target=_gpu_target()))
  verify_schedule(fn_w)
  assert wmap.schedule is not None
  assert wmap.schedule.dispatch == AxisBinding.GPU_WARP
  assert wmap.schedule.axes == (AxisBinding.GPU_GRID, AxisBinding.GPU_WARP)
  assert wmap.schedule.reason == "gpu_warp_reduce"
  # Inner reduction is nested inside GPU_WARP -> bound to GPU_REG, not a nested parallel launch
  assert red.schedule is not None and not red.schedule.is_parallel
  assert red.schedule.axes == (AxisBinding.GPU_REG,)


def test_end_to_end_scheduling_verified_across_operators():
  """Compile map, reduce, scan, filter, scatter, tiny, and heavy-loop functions with verify=True."""

  @par.jit(backend="auto")
  def pipeline_mix(x, idx):
    # Tiny 4x4 elementwise + heavy outer 8-row reduction + scan + filter + scatter
    y = np.sum(x * x, axis=1)
    cs = np.cumsum(y)
    pos = cs[cs > 0.0]
    hist = np.zeros(8, dtype=np.float32)
    for i in range(len(idx)):
      hist[idx[i]] += y[i]
    return y, cs, pos, hist

  rng = np.random.default_rng(123)
  x = rng.standard_normal((8, 512)).astype(np.float32)
  idx = rng.integers(0, 8, size=8, dtype=np.int64)

  with par.options(verify=True):
    y, cs, pos, hist = pipeline_mix(x, idx)

  ref_y = np.sum(x * x, axis=1)
  ref_cs = np.cumsum(ref_y)
  ref_pos = ref_cs[ref_cs > 0.0]
  ref_hist = np.zeros(8, dtype=np.float32)
  for i in range(len(idx)):
    ref_hist[idx[i]] += ref_y[i]

  np.testing.assert_allclose(y, ref_y, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(cs, ref_cs, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(pos, ref_pos, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(hist, ref_hist, rtol=1e-4, atol=1e-4)

  # Verify IndexScan carries semantic fold.op = "add" for cumsum
  @par.jit(backend="c")
  def scan_add(a):
    return np.cumsum(a)

  a = np.arange(128, dtype=np.float32)
  with par.options(verify=True):
    np.testing.assert_allclose(scan_add(a), np.cumsum(a), rtol=1e-5)

  _ = BufType, Int64
