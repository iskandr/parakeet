"""Regression and codegen tests for exact 1-exp online-LSE (CPU & GPU), warp row pipelines
with pure nested reductions (e.g. Sinkhorn online D=16), nonpos SIMD expf + GCC SIMD
block_max, and iterative-loop CUDA const __restrict__ propagation."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from examples.diverse_algorithms import sinkhorn_online_par, sinkhorn_precomp_numpy
from parakeet.backends import runtime_c


# ---------------------------------------------------------------------------
# 1. Exact IEEE-754 parity for 1-exp online-LSE across all edge cases
# ---------------------------------------------------------------------------


@par.jit
def _row_lse_f32(x):
  m = np.max(x, axis=1)
  return m + np.log(np.sum(np.exp(x - m[:, None]), axis=1))


@par.jit
def _row_lse_f64(x):
  m = np.max(x, axis=1)
  return m + np.log(np.sum(np.exp(x - m[:, None]), axis=1))


@par.jit
def _row_lse_custom_unguarded(x):
  n = x.shape[0]
  m = x.shape[1]
  out_m = np.empty(n, dtype=np.float32)
  out_s = np.empty(n, dtype=np.float32)

  def _row(i):
    mx = np.float32(-1e30)
    se = np.float32(0.0)
    for j in range(m):
      v = x[i, j]
      if v > mx:
        se = se * np.exp(mx - v) + np.float32(1.0)
        mx = v
      else:
        se += np.exp(v - mx)
    out_m[i] = mx
    out_s[i] = se

  par.parfor(_row, n)
  return out_m, out_s


@par.jit
def _row_lse_weighted(x, w):
  m = np.max(x, axis=1)
  return m + np.log(np.sum(w * np.exp(x - m[:, None]), axis=1))


@par.jit
def _inplace_aliased_scale(a, b):
  n = len(a)

  def _step(i):
    b[i] = a[i] * np.float32(2.0)

  par.parfor(_step, n)
  return b


def _ref_lse_rows(x: np.ndarray) -> np.ndarray:
  out = np.empty(x.shape[0], dtype=x.dtype)
  for i in range(x.shape[0]):
    row = x[i]
    if np.any(np.isnan(row)):
      out[i] = np.nan
    else:
      m = np.max(row)
      if np.isinf(m):
        out[i] = np.nan if m > 0 else np.float64("-inf")
      else:
        with np.errstate(over="ignore", under="ignore"):
          s = np.sum(np.exp(row.astype(np.float64) - float(m)))
        out[i] = float(m) + np.log(s)
  return out


def _make_edge_matrix(dtype, cols: int = 128) -> np.ndarray:
  rng = np.random.default_rng(42)
  rows = []
  # Normal finite random rows
  rows.append(rng.normal(size=cols).astype(dtype))
  # Extreme spread crossing the -87.0 nonpos threshold
  r_spread = np.full(cols, -200.0, dtype=dtype)
  r_spread[0] = -86.5
  r_spread[17] = -87.5
  r_spread[63] = 0.0
  r_spread[99] = -0.5
  rows.append(r_spread)
  # All equal & large shift
  rows.append(np.full(cols, 50.0, dtype=dtype))
  # Mix of -inf and finite
  r_ninf = rng.normal(size=cols).astype(dtype)
  r_ninf[::2] = dtype(-np.inf)
  rows.append(r_ninf)
  # All -inf
  rows.append(np.full(cols, dtype(-np.inf), dtype=dtype))
  # Mix of +inf and finite (must produce NaN in m + log(sum(exp(x - m)))!)
  r_pinf = rng.normal(size=cols).astype(dtype)
  r_pinf[5] = dtype(np.inf)
  rows.append(r_pinf)
  # NaN in first, middle, last
  for pos in (0, cols // 2, cols - 1):
    r_nan = rng.normal(size=cols).astype(dtype)
    r_nan[pos] = dtype(np.nan)
    rows.append(r_nan)
  return np.stack(rows, axis=0)


@pytest.mark.parametrize("dtype,fn", [(np.float32, _row_lse_f32), (np.float64, _row_lse_f64)])
def test_online_lse_edge_cases_cpu(dtype, fn):
  x = _make_edge_matrix(dtype, cols=300)
  got = fn(x)
  ref = _ref_lse_rows(x)
  # For all -inf rows, m + log(0) = -inf + -inf = -inf (or NaN if guarded to nan on inf).
  # Match NumPy's direct evaluation element-by-element.
  with np.errstate(invalid="ignore", divide="ignore"):
    m_np = np.max(x, axis=1)
    ref_np = m_np + np.log(np.sum(np.exp(x - m_np[:, None]), axis=1))
  tol = 2e-5 if dtype is np.float32 else 1e-11
  np.testing.assert_allclose(got, ref_np, rtol=tol, atol=tol, equal_nan=True)
  # Finite rows also match float64 high-precision reference.
  np.testing.assert_allclose(got[:4], ref[:4], rtol=tol, atol=tol)


def test_online_lse_custom_combiner_and_weighted_cpu():
  rng = np.random.default_rng(99)
  x32 = rng.normal(size=(8, 300)).astype(np.float32)
  w32 = rng.uniform(0.5, 2.0, size=(8, 300)).astype(np.float32)
  # Include a row with +inf to verify (mlo - mnew) + (mnew - mnew) preserves NaN on +inf.
  x32[7, 13] = np.float32(np.inf)

  m_got, s_got = _row_lse_custom_unguarded(x32)
  with np.errstate(invalid="ignore"):
    m_ref = np.max(x32, axis=1)
    s_ref = np.sum(np.exp(x32 - m_ref[:, None]), axis=1)
  np.testing.assert_allclose(m_got, m_ref, rtol=1e-5, atol=1e-5, equal_nan=True)
  np.testing.assert_allclose(s_got, s_ref, rtol=2e-5, atol=2e-5, equal_nan=True)
  assert np.isnan(s_got[7])

  x_fin = x32[:7]
  w_fin = w32[:7]
  got_w = _row_lse_weighted(x_fin, w_fin)
  m_w = np.max(x_fin, axis=1)
  ref_w = m_w + np.log(np.sum(w_fin * np.exp(x_fin - m_w[:, None]), axis=1))
  np.testing.assert_allclose(got_w, ref_w, rtol=2e-5, atol=2e-5)


def test_cpu_codegen_uses_nonpos_expf_and_gcc_simd_block_max():
  assert "parakeet_simd_expf_nonpos(" in runtime_c.HELPERS_F32
  assert "#pragma omp simd reduction(max:res) reduction(|:any_nan)" in runtime_c.HELPERS_F32
  assert "#pragma omp simd reduction(max:res) reduction(|:any_nan)" in runtime_c.HELPERS_F64

  rng = np.random.default_rng(3)
  x = rng.normal(size=(32, 16)).astype(np.float32)
  y = rng.normal(size=(32, 16)).astype(np.float32)
  spec = par.jit(sinkhorn_precomp_numpy.fn, backend="multicore").specialize(x, y, 0.1, 10)
  assert "parakeet_simd_expf_nonpos(" in spec.source


# ---------------------------------------------------------------------------
# 2. CUDA simulator parity, 1-exp warp & split-K codegen, D=16 online warp, restrict
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test uses POSIX compiler")
def test_cuda_1exp_online_lse_warp_and_splitk_and_online_d16(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(17)

  # A. Edge-case parity on CUDA simulator for both float32 and float64 (warp row pipeline AND split-K)
  for dtype, fn in [(np.float32, _row_lse_f32), (np.float64, _row_lse_f64)]:
    x = _make_edge_matrix(dtype, cols=128)
    cu_fn = par.jit(fn.fn, backend="cuda")
    got = cu_fn(x)
    with np.errstate(invalid="ignore", divide="ignore"):
      m_np = np.max(x, axis=1)
      ref_np = m_np + np.log(np.sum(np.exp(x - m_np[:, None]), axis=1))
    tol = 2e-5 if dtype is np.float32 else 1e-11
    np.testing.assert_allclose(got, ref_np, rtol=tol, atol=tol, equal_nan=True)

  # B. sinkhorn_precomp_numpy: warp kernel has 1 expf per step, peel-first, and const __restrict__
  x = rng.normal(size=(300, 16)).astype(np.float32)
  y = rng.normal(size=(300, 16)).astype(np.float32)
  f_ref, g_ref = sinkhorn_precomp_numpy(x, y, 0.1, 5)

  cu_pre = par.jit(sinkhorn_precomp_numpy.fn, backend="cuda")
  f_cu, g_cu = cu_pre(x, y, 0.1, 5)
  np.testing.assert_allclose(f_cu, f_ref, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(g_cu, g_ref, rtol=1e-4, atol=1e-4)

  spec_pre = cu_pre.specialize(x, y, 0.1, 5)
  warp_srcs = [
    k.device.source
    for k in spec_pre.module.kernels
    if k.device is not None and "parakeet_wid = parakeet_tid >> 5" in k.device.source
  ]
  assert len(warp_srcs) >= 2
  for wsrc in warp_srcs:
    gbody = wsrc[wsrc.find("__global__") :]
    hdr = gbody[: gbody.find(") {")]
    assert "const float* __restrict__" in hdr
    assert "float* __restrict__" in hdr
    # Peel-first removes `if (!parakeet_has_0)` from the inner loop; only 1 expf in loop + 1 in shfl.
    loop_start = gbody.find("parakeet_lane + 32LL")
    assert loop_start != -1
    shfl_start = gbody.find("for (int parakeet_off = 16;")
    assert shfl_start > loop_start
    inner_loop = gbody[loop_start:shfl_start]
    assert inner_loop.count("expf(") == 1
    assert "if (!parakeet_has_0)" not in inner_loop
    assert gbody.count("expf(") == 2

  # Split-K kernels also emit 1 expf per step instead of 2!
  split_srcs = [
    k.device.source for k in spec_pre.module.kernels if k.device is not None and "gpart_" in k.device.source
  ]
  assert len(split_srcs) >= 2
  for ssrc in split_srcs:
    gbody = ssrc[ssrc.find("__global__") :]
    assert gbody.count("expf(") == 1

  # C. sinkhorn_online_par at D=16: uses 32-thread warp row pipeline with inner ForRange + const __restrict__ + 1 expf
  x_op = rng.normal(size=(100, 16)).astype(np.float32)
  y_op = rng.normal(size=(100, 16)).astype(np.float32)
  f_op_ref, g_op_ref = sinkhorn_precomp_numpy(x_op, y_op, 0.1, 5)
  cu_op = par.jit(sinkhorn_online_par.fn, backend="cuda")
  f_op, g_op = cu_op(x_op, y_op, 0.1, 5)
  np.testing.assert_allclose(f_op, f_op_ref, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(g_op, g_op_ref, rtol=1e-4, atol=1e-4)

  spec_op = cu_op.specialize(x_op, y_op, 0.1, 5)
  op_warp_srcs = [
    k.device.source
    for k in spec_op.module.kernels
    if k.device is not None and "parakeet_wid = parakeet_tid >> 5" in k.device.source
  ]
  assert len(op_warp_srcs) >= 2
  for wsrc in op_warp_srcs:
    gbody = wsrc[wsrc.find("__global__") :]
    hdr = gbody[: gbody.find(") {")]
    assert "const float* __restrict__" in hdr
    loop_start = gbody.find("parakeet_lane + 32LL")
    assert loop_start != -1
    shfl_start = gbody.find("for (int parakeet_off = 16;")
    assert shfl_start > loop_start
    assert gbody[loop_start:shfl_start].count("expf(") == 1

  # D. Soundness: potentially aliased external buffers must NOT receive __restrict__ on CUDA.
  a = rng.normal(size=128).astype(np.float32)
  b = np.empty_like(a)
  spec_alias = par.jit(_inplace_aliased_scale.fn, backend="cuda").specialize(a, b)
  for k in spec_alias.module.kernels:
    if k.device is not None:
      gbody = k.device.source[k.device.source.find("__global__") :]
      hdr = gbody[: gbody.find(") {")]
      assert "__restrict__" not in hdr
