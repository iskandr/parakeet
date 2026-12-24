"""Tests for GPU SMEM-privatized BlockScatterPlan, single-tile pairwise row-fold,
and data-parallel EWM.mean/var/std + non-zero start affine ChainedScan (#651, #650)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
import parakeet.pandas as ppd
from parakeet.backends.cuda import CudaPlanner
from parakeet.backends.ptx import emit_ptx_kernel, verify_ptx
from parakeet.syntax import ir

_SKIP_WIN32_SIM = pytest.mark.skipif(
  sys.platform == "win32",
  reason="CUDA C++ thread-barrier simulator is POSIX-only on CI",
)


def _cuda_plans(fn, *args):
  with par.options(backend="cuda", device_threshold=1):
    spec = fn.specialize(*args)
  loops = [st for st in ir.walk_stmts(spec.function.body) if isinstance(st, ir.ParLoop)]
  planner = CudaPlanner(device=None)
  plans = []
  for lp in loops:
    free = CudaPlanner.free_vars(lp)
    plans.append(planner.generate(lp, free))
  return spec, loops, plans


# ---------------------------------------------------------------------------
# 1. GPU SMEM-privatized BlockScatterPlan (CUDA C++ simulator + Direct PTX)
# ---------------------------------------------------------------------------


@_SKIP_WIN32_SIM
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.uint32, np.int64, np.uint64])
def test_block_scatter_add_all_dtypes_and_ptx(monkeypatch, dtype):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def hist(bins, vals):
    return par.scatter_add(32, bins, vals)

  rng = np.random.default_rng(11)
  bins = rng.integers(0, 32, size=512, dtype=np.int64)
  if np.issubdtype(dtype, np.floating):
    vals = rng.standard_normal(512).astype(dtype)
  else:
    vals = rng.integers(1, 50, size=512).astype(dtype)

  _spec, loops, plans = _cuda_plans(hist, bins, vals)
  bs_plans = [p for p in plans if p.extra.get("block_scatter")]
  assert bs_plans, "expected BlockScatterPlan for small-bin CUDA scatter_add"
  ptx = emit_ptx_kernel(bs_plans[0])
  assert ptx is not None
  verify_ptx(ptx)
  if dtype is np.float64:
    # sm_80 uses portable atom.shared.cas.b64 in SMEM and atom.global.add.f64 on flush/fallback
    assert "atom.shared.cas.b64" in ptx
    assert "atom.global.add.f64" in ptx
  elif dtype is np.float32:
    assert "atom.shared.add.f32" in ptx
    assert "atom.global.add.f32" in ptx

  expected = np.zeros(32, dtype=dtype)
  np.add.at(expected, bins, vals)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    got = hist(bins, vals)
  if np.issubdtype(dtype, np.floating):
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)
  else:
    np.testing.assert_array_equal(got, expected)


@_SKIP_WIN32_SIM
@pytest.mark.parametrize("op", ["min", "max", "mul"])
def test_block_scatter_reduce_ops_and_where(monkeypatch, op):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def scatter_op(n_bins, bins, vals, mask):
    return par.scatter_reduce(n_bins, bins, vals, op=op, where=mask)

  rng = np.random.default_rng(22)
  n_bins = 24
  bins = rng.integers(0, n_bins, size=384, dtype=np.int64)
  vals = rng.uniform(0.5, 1.5, size=384).astype(np.float32)
  mask = rng.random(384) > 0.3

  _spec, _loops, plans = _cuda_plans(scatter_op, n_bins, bins, vals, mask)
  bs_plans = [p for p in plans if p.extra.get("block_scatter")]
  assert bs_plans
  ptx = emit_ptx_kernel(bs_plans[0])
  assert ptx is not None
  verify_ptx(ptx)

  with par.options(backend="multicore"):
    ref = scatter_op(n_bins, bins, vals, mask)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    got = scatter_op(n_bins, bins, vals, mask)
  np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


@_SKIP_WIN32_SIM
def test_block_scatter_custom_user_fold_combiner(monkeypatch):
  """Arbitrary user-defined associative+commutative scalar combiner runs through BlockScatterPlan + SMEM CAS."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  # Custom associative+commutative monoid: a ⊕ b = a + b + a * b, identity = 0.0
  def custom_poly(a, b):
    return a + b + a * b

  @par.jit
  def scatter_custom(bins, vals):
    return par.scatter_reduce(16, bins, vals, custom_poly, init=np.float32(0.0))

  rng = np.random.default_rng(33)
  bins = rng.integers(0, 16, size=300, dtype=np.int64)
  vals = rng.uniform(-0.02, 0.02, size=300).astype(np.float32)

  _spec, _loops, plans = _cuda_plans(scatter_custom, bins, vals)
  bs_plans = [p for p in plans if p.extra.get("block_scatter")]
  assert bs_plans
  ptx = emit_ptx_kernel(bs_plans[0])
  assert ptx is not None
  verify_ptx(ptx)
  assert "atom.shared.cas.b32" in ptx

  with par.options(backend="multicore"):
    ref = scatter_custom(bins, vals)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    got = scatter_custom(bins, vals)
  np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)

  # Non-identity init must soundly skip SMEM privatization and still compute exact results via global CAS
  def logaddexp_comb(a, b):
    hi = a if a > b else b
    lo = b if a > b else a
    return hi + np.log1p(np.exp(lo - hi))

  @par.jit
  def scatter_nonid(bins, vals):
    return par.scatter_reduce(16, bins, vals, logaddexp_comb, init=np.float32(-1e30))

  vals2 = rng.uniform(-2.0, 2.0, size=300).astype(np.float32)
  with par.options(backend="multicore"):
    ref2 = scatter_nonid(bins, vals2)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    got2 = scatter_nonid(bins, vals2)
  np.testing.assert_allclose(got2, ref2, rtol=1e-5, atol=1e-5)


@_SKIP_WIN32_SIM
def test_block_scatter_runtime_large_dest_fallback_and_empty(monkeypatch):
  """Runtime dest_size exceeding SMEM budget falls back cleanly to global atomics in the same kernel."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def dyn_hist(k, bins, vals):
    return par.scatter_add(k, bins, vals)

  rng = np.random.default_rng(44)
  # Case A: fits in SMEM (k=32, n=512 >= 4*32)
  b_small = rng.integers(0, 32, size=512, dtype=np.int64)
  v_small = rng.standard_normal(512).astype(np.float32)
  # Case B: exceeds SMEM budget (k=4000 * 4B = 16000B > 12288B) -> global fallback in same kernel
  b_large = rng.integers(0, 4000, size=512, dtype=np.int64)
  v_large = rng.standard_normal(512).astype(np.float32)
  # Case C: total < 4*k -> global fallback in same kernel
  b_sparse = rng.integers(0, 64, size=32, dtype=np.int64)
  v_sparse = rng.standard_normal(32).astype(np.float32)
  # Case D: empty input
  b_empty = np.empty(0, dtype=np.int64)
  v_empty = np.empty(0, dtype=np.float32)

  for k, b, v in [(32, b_small, v_small), (4000, b_large, v_large), (64, b_sparse, v_sparse), (16, b_empty, v_empty)]:
    expected = np.zeros(k, dtype=np.float32)
    np.add.at(expected, b, v)
    with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
      got = dyn_hist(k, b, v)
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-5)


@_SKIP_WIN32_SIM
def test_block_scatter_deadlock_free_oob_check(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def hist(k, bins, vals):
    return par.scatter_add(k, bins, vals)

  bins = np.zeros(256, dtype=np.int64)
  bins[137] = 999
  vals = np.ones(256, dtype=np.float32)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    with pytest.raises(IndexError):
      hist(32, bins, vals)


@_SKIP_WIN32_SIM
def test_block_scatter_groupby_multikey_cuda_parity(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def gb(dept, region, salary):
    df = ppd.DataFrame.from_dict({"dept": dept, "region": region, "salary": salary})
    return df.groupby(["dept", "region"]).agg({"salary": ["sum", "mean", "count"]})

  rng = np.random.default_rng(55)
  dept = rng.integers(0, 8, size=512, dtype=np.int64)
  region = rng.integers(0, 4, size=512, dtype=np.int64)
  salary = rng.uniform(10.0, 100.0, size=512)

  with par.options(backend="multicore"):
    ref = gb(dept, region, salary)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    got = gb(dept, region, salary)
  for col in ref.columns:
    np.testing.assert_allclose(got[col].values, ref[col].values, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------------------
# 2. Single-tile (nr <= bn) direct output in monoid_tile (K-Means)
# ---------------------------------------------------------------------------


@_SKIP_WIN32_SIM
@pytest.mark.parametrize("k_centroids", [16, 64, 80])
def test_kmeans_single_and_multi_tile_parity(monkeypatch, k_centroids):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def kmeans_step(points, centroids):
    k = centroids.shape[0]
    d = centroids.shape[1]
    delta = points[:, None, :] - centroids[None, :, :]
    labels = np.argmin(np.sum(delta * delta, axis=2), axis=1)
    counts = par.scatter_add(k, labels, np.ones(len(points), dtype=np.float32))
    sums = np.empty((k, d), dtype=np.float32)
    for col in range(d):
      sums[:, col] = par.scatter_add(k, labels, points[:, col])
    return sums / np.maximum(counts[:, None], np.float32(1.0))

  rng = np.random.default_rng(66 + k_centroids)
  pts = rng.standard_normal((192, 16)).astype(np.float32)
  cts = rng.standard_normal((k_centroids, 16)).astype(np.float32)

  # Exact NumPy reference
  d2 = np.sum((pts[:, None, :] - cts[None, :, :]) ** 2, axis=2)
  ref_labels = np.argmin(d2, axis=1)
  ref_counts = np.zeros(k_centroids, dtype=np.float32)
  np.add.at(ref_counts, ref_labels, 1.0)
  ref_sums = np.zeros((k_centroids, 16), dtype=np.float32)
  np.add.at(ref_sums, ref_labels, pts)
  ref = ref_sums / np.maximum(ref_counts[:, None], np.float32(1.0))

  with par.options(backend="multicore"):
    got_cpu = kmeans_step(pts, cts)
  np.testing.assert_allclose(got_cpu, ref, rtol=1e-5, atol=1e-5)

  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    got_gpu = kmeans_step(pts, cts)
  np.testing.assert_allclose(got_gpu, ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Data-parallel EWM.mean/var/std & non-zero start affine ChainedScan
# ---------------------------------------------------------------------------


def _ref_ewm(arr: np.ndarray, alpha: float, valid: np.ndarray | None = None):
  """Exact sequential reference for adjust=False EWM mean, unbiased var, biased var, and std."""
  n = len(arr)
  out_m = np.full(n, np.nan, dtype=np.float64)
  out_vu = np.full(n, np.nan, dtype=np.float64)
  out_vb = np.full(n, np.nan, dtype=np.float64)
  decay = 1.0 - alpha
  mean = 0.0
  v = 0.0
  sum_w2 = 1.0
  count = 0
  cur_vu = np.nan
  cur_vb = np.nan
  for t in range(n):
    if valid is None or valid[t]:
      xt = float(arr[t])
      if count == 0:
        mean = xt
        v = 0.0
        sum_w2 = 1.0
        count = 1
        cur_vb = 0.0
        cur_vu = np.nan
      else:
        diff = xt - mean
        mean = mean + alpha * diff
        v = decay * (v + alpha * diff * diff)
        sum_w2 = decay * decay * sum_w2 + alpha * alpha
        count += 1
        cur_vb = v
        denom = 1.0 - sum_w2
        cur_vu = v / denom if denom > 0.0 else np.nan
    if count > 0:
      out_m[t] = mean
      out_vb[t] = cur_vb
      out_vu[t] = cur_vu
  return out_m, out_vu, out_vb, np.sqrt(out_vu)


@_SKIP_WIN32_SIM
def test_ewm_dense_and_masked_cuda_chained_scan_and_pandas_parity(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  alpha = 2.0 / (19.0 + 1.0)

  @par.jit
  def ewm_bundle(s):
    e = s.ewm(span=19)
    return e.mean(), e.var(bias=False), e.var(bias=True), e.std(bias=False)

  rng = np.random.default_rng(77)
  arr = rng.standard_normal(320)
  s_pk = ppd.Series(arr)
  ref_m, ref_vu, ref_vb, ref_s = _ref_ewm(arr, alpha)
  try:
    import pandas as pd

    s_pd = pd.Series(arr)
    np.testing.assert_allclose(ref_m, s_pd.ewm(span=19, adjust=False).mean().to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(
      ref_vu, s_pd.ewm(span=19, adjust=False).var(bias=False).to_numpy(), equal_nan=True, rtol=1e-11
    )
  except ImportError:
    pass

  # Verify CUDA lowers every EWM scan directly to ChainedScanPlan
  _spec, loops, _plans = _cuda_plans(ewm_bundle, s_pk)
  cs_loops = [lp for lp in loops if lp.chained_scan is not None]
  assert len(cs_loops) >= 4, f"expected >=4 ChainedScanPlans for EWM bundle, got {len(cs_loops)}"

  for backend in ("multicore", "cuda"):
    opts = {"backend": backend, "device_threshold": 1}
    if backend == "cuda":
      opts["device_fallback"] = "error"
    with par.options(**opts):
      m, vu, vb, sd = ewm_bundle(s_pk)
    np.testing.assert_allclose(m.values, ref_m, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(vu.values, ref_vu, equal_nan=True, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(vb.values, ref_vb, equal_nan=True, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(sd.values, ref_s, equal_nan=True, rtol=1e-9, atol=1e-11)

  # Masked Series with leading, trailing, and interior nulls
  valid = rng.random(256) > 0.25
  valid[:5] = False
  valid[-3:] = False
  arr_m = rng.standard_normal(256)
  arr_m[~valid] = np.nan
  ms_pk = ppd.Series(par.MaskedArray(arr_m.copy(), valid))
  ref_mm, ref_mvu, ref_mvb, ref_ms = _ref_ewm(arr_m, alpha, valid=valid)

  _spec_m, loops_m, _plans_m = _cuda_plans(ewm_bundle, ms_pk)
  assert len([lp for lp in loops_m if lp.chained_scan is not None]) >= 6

  for backend in ("multicore", "cuda"):
    opts = {"backend": backend, "device_threshold": 1}
    if backend == "cuda":
      opts["device_fallback"] = "error"
    with par.options(**opts):
      mm, mvu, mvb, msd = ewm_bundle(ms_pk)
    np.testing.assert_allclose(mm.values.fillna(np.nan), ref_mm, equal_nan=True, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(mvu.values.fillna(np.nan), ref_mvu, equal_nan=True, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(mvb.values.fillna(np.nan), ref_mvb, equal_nan=True, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(msd.values.fillna(np.nan), ref_ms, equal_nan=True, rtol=1e-9, atol=1e-11)


@_SKIP_WIN32_SIM
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_ewm_edge_alphas_and_small_lengths(monkeypatch, alpha):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def ewm_alpha(s):
    e = s.ewm(alpha=alpha)
    return e.mean(), e.var(bias=False), e.var(bias=True)

  for n in (0, 1, 2, 17):
    arr = np.linspace(1.0, 5.0, n, dtype=np.float64)
    s_pk = ppd.Series(arr)
    ref_m, ref_vu, ref_vb, _ = _ref_ewm(arr, alpha)
    with par.options(backend="multicore"):
      m_c, vu_c, vb_c = ewm_alpha(s_pk)
    with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
      m_g, vu_g, vb_g = ewm_alpha(s_pk)
    np.testing.assert_allclose(m_g.values, m_c.values, equal_nan=True, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vu_g.values, vu_c.values, equal_nan=True, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(vb_g.values, vb_c.values, equal_nan=True, rtol=1e-12, atol=1e-12)
    if n > 0:
      np.testing.assert_allclose(m_c.values, ref_m, rtol=1e-12)
      np.testing.assert_allclose(vu_c.values, ref_vu, equal_nan=True, rtol=1e-10)
      np.testing.assert_allclose(vb_c.values, ref_vb, equal_nan=True, rtol=1e-10)


@_SKIP_WIN32_SIM
def test_nonzero_start_affine_for_range_gpu_chained_scan(monkeypatch):
  """User-written `for t in range(1, n): s = decay * s + a * x[t]; out[t] = s` lowers to ChainedScan on CUDA."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def custom_ema(x):
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
      return out
    s = x[0]
    out[0] = s
    for t in range(1, n):
      s = 0.85 * s + 0.15 * x[t]
      out[t] = s
    return out

  x = np.random.default_rng(88).standard_normal(300)
  _spec, loops, _plans = _cuda_plans(custom_ema, x)
  assert any(lp.chained_scan is not None for lp in loops), "expected ChainedScanPlan for range(1, n) affine loop"

  ref = np.empty_like(x)
  ref[0] = x[0]
  for t in range(1, len(x)):
    ref[t] = 0.85 * ref[t - 1] + 0.15 * x[t]

  with par.options(backend="multicore"):
    np.testing.assert_allclose(custom_ema(x), ref, rtol=1e-11, atol=1e-11)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    np.testing.assert_allclose(custom_ema(x), ref, rtol=1e-11, atol=1e-11)

  # Returning final scalar state must preserve exact final value (not leave it at init)
  @par.jit
  def custom_ema_with_final(arr, init_s):
    n = len(arr)
    out = np.empty(n, dtype=np.float64)
    s = init_s
    for t in range(n):
      s = 0.85 * s + 0.15 * arr[t]
      out[t] = s
    return out, s

  ref2 = np.empty_like(x)
  s_ref = 0.5
  for t in range(len(x)):
    s_ref = 0.85 * s_ref + 0.15 * x[t]
    ref2[t] = s_ref
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    out2, fin2 = custom_ema_with_final(x, np.float64(0.5))
  np.testing.assert_allclose(out2, ref2, rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(fin2, s_ref, rtol=1e-11, atol=1e-11)
