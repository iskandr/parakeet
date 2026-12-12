"""Tests for single-pass GPU decoupled look-back (chained) scan for associative IndexScan."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.cuda import CudaDevice


@pytest.fixture(autouse=True)
def _enable_cuda_sim(monkeypatch):
  if sys.platform == "win32":
    pytest.skip("CUDA simulator requires a POSIX C++ toolchain")
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")


def _ref_ema(x: np.ndarray, alpha: np.float32) -> np.ndarray:
  out = np.empty_like(x)
  decay = np.float32(1.0) - alpha
  s = np.float32(0.0)
  for t in range(len(x)):
    s = np.float32(decay * s + alpha * x[t])
    out[t] = s
  return out


def test_gpu_chained_scan_ema_single_launch():
  @par.jit
  def ema_scan(x, alpha):
    n = x.shape[0]
    out = np.empty(n, dtype=np.float32)
    decay = np.float32(1.0) - alpha
    s = np.float32(0.0)
    for t in range(n):
      s = decay * s + alpha * x[t]
      out[t] = s
    return out

  rng = np.random.default_rng(42)
  alpha = np.float32(0.1)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    dev = CudaDevice.get()
    # Empty case
    empty_out = np.asarray(ema_scan(np.empty(0, dtype=np.float32), alpha))
    assert empty_out.shape == (0,)

    for n in (1, 17, 31, 32, 33, 255, 256, 1023, 1024, 1025, 2048, 2049, 4500):
      x = rng.standard_normal(n).astype(np.float32)
      before = dev.launches
      got = np.asarray(ema_scan(x, alpha))
      launches = dev.launches - before
      np.testing.assert_allclose(got, _ref_ema(x, alpha), rtol=1e-4, atol=1e-4)
      if n >= 2:
        assert launches == 1, f"Expected 1 GPU launch for ema_scan(n={n}), got {launches}"


def test_gpu_chained_scan_cumsum_and_cumprod():
  @par.jit
  def cs_fn(x):
    return np.cumsum(x)

  @par.jit
  def cp_fn(x):
    return np.cumprod(x)

  rng = np.random.default_rng(123)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    dev = CudaDevice.get()
    for dtype in (np.float32, np.float64, np.int64, np.int32):
      for n in (1, 31, 32, 33, 255, 256, 1023, 1024, 1025, 3100):
        if np.issubdtype(dtype, np.floating):
          x = rng.standard_normal(n).astype(dtype)
        else:
          x = rng.integers(-5, 6, size=n, dtype=dtype)
        before = dev.launches
        got = np.asarray(cs_fn(x))
        if n >= 2:
          assert dev.launches - before == 1
        if np.issubdtype(dtype, np.floating):
          np.testing.assert_allclose(got, np.cumsum(x), rtol=1e-4, atol=1e-4)
        else:
          np.testing.assert_array_equal(got, np.cumsum(x))

    # cumprod over small well-conditioned floats
    x_p = (1.0 + 0.001 * rng.standard_normal(2500)).astype(np.float64)
    before = dev.launches
    got_p = np.asarray(cp_fn(x_p))
    assert dev.launches - before == 1
    np.testing.assert_allclose(got_p, np.cumprod(x_p), rtol=1e-10, atol=1e-10)


def test_gpu_chained_scan_unseeded_custom_associative_nonzero_identity():
  """Custom associative op (a, b) -> a + b + 1 (identity is -1, NOT 0), unseeded.
  Verifies partial tiles do not assume a zero identity."""

  def shifted_add(a, b):
    return a + b + np.int64(1)

  @par.jit
  def custom_scan(x):
    return par.scan(shifted_add, x)

  rng = np.random.default_rng(7)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    dev = CudaDevice.get()
    for n in (1, 7, 32, 33, 256, 1023, 1024, 1025, 2600):
      x = rng.integers(-10, 10, size=n, dtype=np.int64)
      before = dev.launches
      got = np.asarray(custom_scan(x))
      if n >= 2:
        assert dev.launches - before == 1
      expected = np.empty(n, dtype=np.int64)
      acc = x[0]
      expected[0] = acc
      for i in range(1, n):
        acc = acc + x[i] + np.int64(1)
        expected[i] = acc
      np.testing.assert_array_equal(got, expected)


def test_gpu_chained_scan_noncommutative_2x2_matrix_monoid():
  """Non-commutative 4-field 2x2 matrix multiplication scan verifies exact left-to-right ordering
  across thread, warp, block, and decoupled look-back stages."""

  def matmul2x2(lhs, rhs):
    a00, a01, a10, a11 = lhs
    b00, b01, b10, b11 = rhs
    return (
      a00 * b00 + a01 * b10,
      a00 * b01 + a01 * b11,
      a10 * b00 + a11 * b10,
      a10 * b01 + a11 * b11,
    )

  @par.jit
  def scan_mats(m00, m01, m10, m11):
    return par.scan(matmul2x2, (m00, m01, m10, m11))

  rng = np.random.default_rng(99)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    dev = CudaDevice.get()
    for n in (1, 15, 33, 513, 1300):
      # Near-orthogonal small perturbations so products stay well-conditioned
      ang = rng.uniform(-0.1, 0.1, size=n)
      scale = rng.uniform(0.995, 1.005, size=n)
      m00 = (scale * np.cos(ang)).astype(np.float64)
      m01 = (-scale * np.sin(ang) + 0.01 * rng.standard_normal(n)).astype(np.float64)
      m10 = (scale * np.sin(ang) - 0.01 * rng.standard_normal(n)).astype(np.float64)
      m11 = (scale * np.cos(ang)).astype(np.float64)

      before = dev.launches
      g00, g01, g10, g11 = (np.asarray(a) for a in scan_mats(m00, m01, m10, m11))
      if n >= 2:
        assert dev.launches - before == 1

      e00, e01, e10, e11 = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
      cur = np.array([[m00[0], m01[0]], [m10[0], m11[0]]], dtype=np.float64)
      e00[0], e01[0], e10[0], e11[0] = cur[0, 0], cur[0, 1], cur[1, 0], cur[1, 1]
      for i in range(1, n):
        nxt = np.array([[m00[i], m01[i]], [m10[i], m11[i]]], dtype=np.float64)
        cur = cur @ nxt
        e00[i], e01[i], e10[i], e11[i] = cur[0, 0], cur[0, 1], cur[1, 0], cur[1, 1]
      np.testing.assert_allclose(g00, e00, rtol=1e-9, atol=1e-9)
      np.testing.assert_allclose(g01, e01, rtol=1e-9, atol=1e-9)
      np.testing.assert_allclose(g10, e10, rtol=1e-9, atol=1e-9)
      np.testing.assert_allclose(g11, e11, rtol=1e-9, atol=1e-9)


def test_gpu_chained_scan_tropical_semiring_recurrence():
  """Tropical semiring affine recurrence s[t] = max(s[t-1] + delta, b[t]) via par.scan in 1 GPU launch."""

  @par.jit
  def tropical_scan(b, delta):
    return par.scan(lambda s, x: max(s + delta, x), b, init=np.float32(-1e20))

  rng = np.random.default_rng(55)
  delta = np.float32(-0.25)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    dev = CudaDevice.get()
    for n in (1, 65, 1025, 2500):
      b = rng.standard_normal(n).astype(np.float32)
      before = dev.launches
      got = np.asarray(tropical_scan(b, delta))
      if n >= 2:
        assert dev.launches - before == 1
      exp = np.empty(n, dtype=np.float32)
      s = np.float32(-1e20)
      for t in range(n):
        s = np.maximum(np.float32(s + delta), b[t])
        exp[t] = s
      np.testing.assert_allclose(got, exp, rtol=1e-4, atol=1e-4)
