"""Tests for GPU loop-carried scalar promotion, in-loop PARAKEET_DEV_ONLY arena
slots, loop-invariant contraction/transpose rematerialization guards, and
WarpRowReducePlan vs Split-K / column-reduction dispatch."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import c as c_backend
from parakeet.syntax import ir
from parakeet.transforms import lowering, pipeline


@pytest.fixture
def cuda_sim(monkeypatch):
  if sys.platform == "win32":
    pytest.skip("CUDA simulator is only available on POSIX")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")


def _compile_cuda_and_inspect(fn, *args, **kwargs):
  orig_lower = lowering.lower
  orig_analyze = c_backend.HostEmitter._analyze_device_temps
  stats: dict = {"for_range_host_loops": 0, "graph_safe": None, "n_dev_slots": 0, "pre_top_ops": 0, "fr_warp_maps": 0}

  def spy_lower(ir_fn, *a, **kw):
    top_ops = 0
    fr_warp = 0
    for s in ir_fn.body:
      if isinstance(s, (ir.IndexMap, ir.IndexTile, ir.IndexReduce)):
        top_ops += 1
      elif isinstance(s, ir.ForRange):
        for t in s.body:
          if isinstance(t, ir.IndexMap) and t.warp_reduce is not None:
            fr_warp += 1
          elif isinstance(t, ir.If):
            for x in t.orelse:
              if isinstance(x, ir.IndexMap) and x.warp_reduce is not None:
                fr_warp += 1
    res = orig_lower(ir_fn, *a, **kw)
    fr_host_loops = 0
    for s in ir_fn.body:
      if isinstance(s, ir.ForRange):
        for t in s.body:
          if isinstance(t, ir.ForRange):
            fr_host_loops += 1
    stats["pre_top_ops"] = top_ops
    stats["fr_warp_maps"] = fr_warp
    stats["for_range_host_loops"] = fr_host_loops
    return res

  def spy_analyze(self):
    res = orig_analyze(self)
    stats["graph_safe"] = self.graph_safe
    stats["n_dev_slots"] = self._total_dev_slots
    stats["dynamic_device_allocations"] = sum(slot < 0 for slot in self.dev_only_bufs.values())
    return res

  lowering.lower = spy_lower
  pipeline.lower = spy_lower
  c_backend.HostEmitter._analyze_device_temps = spy_analyze
  try:
    out = fn(*args, **kwargs)
  finally:
    lowering.lower = orig_lower
    pipeline.lower = orig_lower
    c_backend.HostEmitter._analyze_device_temps = orig_analyze
  return out, stats


def test_gpu_zeroed_loop_workspace_uses_dynamic_device_allocation(cuda_sim):
  from benchmarks.scientific_suite import kmeans_step_numpy

  rng = np.random.default_rng(51)
  points = rng.standard_normal((257, 7), dtype=np.float32)
  centers = points[:5].copy()
  labels = np.argmin(np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=-1), axis=1)
  expected = np.stack([points[labels == i].mean(axis=0) for i in range(len(centers))])
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    run = par.jit(kmeans_step_numpy.fn)
    result, stats = _compile_cuda_and_inspect(run, points, centers)
    assert stats["dynamic_device_allocations"] > 0
    assert stats["n_dev_slots"] > 0
    np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(run(-points, -centers), -expected, rtol=1e-4, atol=1e-6)


def test_gpu_loop_carried_scalar_reduction_stays_on_device(cuda_sim):
  """Iterative gradient descent with scalar bias updated by np.sum(diff) must
  promote the loop-carried scalar to a 1-element device buffer with zero
  mid-loop host reduction loops."""

  def logreg_manual(X, y, lr=0.5, lam=1e-3, n_steps=6):
    n = X.shape[0]
    d = X.shape[1]
    inv_n = 1.0 / np.float64(n)
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    for _ in range(n_steps):
      z = X @ w + b
      p = 1.0 / (1.0 + np.exp(-z))
      diff = (p - y) * inv_n
      gb = np.sum(diff)
      gw = X.T @ diff + lam * w
      w = w - lr * gw
      b = b - lr * gb
    return w, b

  rng = np.random.default_rng(11)
  X = rng.standard_normal((128, 16)).astype(np.float64)
  y = (rng.random(128) < 0.5).astype(np.float64)

  f_cpu = par.jit(logreg_manual, backend="c")
  f_gpu = par.jit(logreg_manual, backend="cuda")
  w_ref, b_ref = f_cpu(X, y, lr=0.5, lam=1e-3, n_steps=6)
  (w_gpu, b_gpu), stats = _compile_cuda_and_inspect(f_gpu, X, y, lr=0.5, lam=1e-3, n_steps=6)

  np.testing.assert_allclose(w_gpu, w_ref, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(float(b_gpu), float(b_ref), rtol=1e-6, atol=1e-6)
  assert stats["for_range_host_loops"] == 0
  assert stats["graph_safe"] is True
  assert stats["n_dev_slots"] >= 2


def test_gpu_loop_carried_custom_associative_scalar_fold(cuda_sim):
  """Loop-carried scalar promotion works for arbitrary user-defined associative
  par.reduce combiners (not hardcoded to sum)."""

  def custom_loop(x, n_steps=5):
    scale = np.float32(0.25)
    out = x
    for _ in range(n_steps):
      out = out * np.float32(0.9) + scale
      m = par.reduce(lambda a, b: np.logaddexp(a, b), out, init=np.float32(-1e30))
      scale = scale + np.float32(0.01) * m
    return out, scale

  rng = np.random.default_rng(12)
  x = rng.standard_normal((256,)).astype(np.float32) * np.float32(0.1)

  f_cpu = par.jit(custom_loop, backend="c")
  f_gpu = par.jit(custom_loop, backend="cuda")
  o_ref, s_ref = f_cpu(x, n_steps=5)
  (o_gpu, s_gpu), stats = _compile_cuda_and_inspect(f_gpu, x, n_steps=5)

  np.testing.assert_allclose(o_gpu, o_ref, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(float(s_gpu), float(s_ref), rtol=1e-4, atol=1e-4)
  assert stats["for_range_host_loops"] == 0
  assert stats["graph_safe"] is True


def test_gpu_loop_carried_scalar_zero_trips(cuda_sim):
  """Zero-trip ForRange preserves the initial scalar value after promotion."""

  def zero_trip(x, n_steps=0):
    b = np.float64(3.25)
    for _ in range(n_steps):
      b = b + np.sum(x + b)
    return b

  x = np.ones((64,), dtype=np.float64)
  f_gpu = par.jit(zero_trip, backend="cuda")
  assert float(f_gpu(x, n_steps=0)) == pytest.approx(3.25)


def test_gpu_sinkhorn_precomp_preserves_hoisted_cost_and_transpose(cuda_sim):
  """Precomputed pairwise cost matrix c_xy and contiguous transpose c_yx stay
  hoisted outside the Sinkhorn ForRange loop and both updates use WarpRowReducePlan."""

  def sinkhorn_precomp(x, y, eps=0.1, n_iters=6):
    n = x.shape[0]
    m = y.shape[0]
    eps32 = np.float32(eps)
    inv_eps = np.float32(-1.0 / eps)
    c_xy = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1) * inv_eps
    c_yx = np.ascontiguousarray(c_xy.T)
    log_a = np.full(n, np.float32(-np.log(float(n))), dtype=np.float32)
    log_b = np.full(m, np.float32(-np.log(float(m))), dtype=np.float32)
    f = np.zeros(n, dtype=np.float32)
    g = np.zeros(m, dtype=np.float32)
    for _ in range(n_iters):
      s_x = c_xy + g[None, :]
      m_x = np.max(s_x, axis=1)
      f = eps32 * (log_a - (m_x + np.log(np.sum(np.exp(s_x - m_x[:, None]), axis=1))))
      s_y = c_yx + f[None, :]
      m_y = np.max(s_y, axis=1)
      g = eps32 * (log_b - (m_y + np.log(np.sum(np.exp(s_y - m_y[:, None]), axis=1))))
    return f, g

  rng = np.random.default_rng(13)
  x = rng.standard_normal((64, 8)).astype(np.float32)
  y = rng.standard_normal((64, 8)).astype(np.float32)

  f_cpu = par.jit(sinkhorn_precomp, backend="c")
  f_gpu = par.jit(sinkhorn_precomp, backend="cuda")
  f_ref, g_ref = f_cpu(x, y, eps=0.1, n_iters=6)
  (f_gpu_out, g_gpu_out), stats = _compile_cuda_and_inspect(f_gpu, x, y, eps=0.1, n_iters=6)

  np.testing.assert_allclose(f_gpu_out, f_ref, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(g_gpu_out, g_ref, rtol=1e-4, atol=1e-4)
  # c_xy (IndexTile) + c_yx (IndexMap) must remain hoisted outside ForRange
  assert stats["pre_top_ops"] >= 2
  # Both f and g updates must have WarpRowReducePlan
  assert stats["fr_warp_maps"] >= 2
  assert stats["graph_safe"] is True


def test_gpu_column_lse_not_misclassified_as_warp_row_reduce(cuda_sim):
  """A 2-D axis-0 reduction with a broadcast 1-D vector (C[k, j] + f[k]) must
  not be misclassified as WarpRowReducePlan (which would do uncoalesced stride-N reads)."""

  def col_lse(C, f):
    s = C + f[:, None]
    m = np.max(s, axis=0)
    return m + np.log(np.sum(np.exp(s - m[None, :]), axis=0))

  rng = np.random.default_rng(14)
  C = rng.standard_normal((64, 64)).astype(np.float32)
  f = rng.standard_normal((64,)).astype(np.float32)

  orig_lower = lowering.lower
  saw_warp = [False]

  def spy_lower(ir_fn, *a, **kw):
    for s in ir.walk_stmts(ir_fn.body):
      if isinstance(s, ir.IndexMap) and s.warp_reduce is not None:
        saw_warp[0] = True
    return orig_lower(ir_fn, *a, **kw)

  lowering.lower = spy_lower
  pipeline.lower = spy_lower
  try:
    out = par.jit(col_lse, backend="cuda")(C, f)
  finally:
    lowering.lower = orig_lower
    pipeline.lower = orig_lower

  s_ref = C + f[:, None]
  m_ref = np.max(s_ref, axis=0)
  ref = m_ref + np.log(np.sum(np.exp(s_ref - m_ref[None, :]), axis=0))
  np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
  assert saw_warp[0] is False
