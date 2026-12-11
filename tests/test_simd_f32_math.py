"""Accuracy, special-value, and sign-bit tests for SIMD-vectorizable float32 math helpers."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par


def _ulp_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  ai = a.view(np.int32).astype(np.int64)
  bi = b.view(np.int32).astype(np.int64)
  ai = np.where(ai < 0, 0x80000000 - ai, ai)
  bi = np.where(bi < 0, 0x80000000 - bi, bi)
  return np.abs(ai - bi)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_simd_f32_exp_accuracy_and_specials(backend):
  @par.jit
  def fn(x):
    return np.exp(x)

  pts = np.concatenate(
    [
      np.linspace(-110.0, 90.0, 100_000, dtype=np.float32),
      np.linspace(-104.5, -86.5, 50_000, dtype=np.float32),
      np.linspace(-1.0, 1.0, 50_000, dtype=np.float32),
      np.array(
        [0.0, -0.0, -np.inf, np.inf, np.nan, -110.0, -103.97208, -87.33654, 88.72283, 88.72284, 1e-30, -1e-30, 1e-44],
        dtype=np.float32,
      ),
    ]
  )
  with par.options(backend=backend, verify=True):
    spec = fn.specialize(pts)
    assert "parakeet_simd_expf(" in spec.module.source
    got = fn(pts)
  with np.errstate(over="ignore"):
    ref = np.exp(pts)
  assert np.array_equal(np.isnan(got), np.isnan(ref))
  assert np.array_equal(np.isinf(got), np.isinf(ref))
  fin = np.isfinite(got) & np.isfinite(ref)
  assert int(_ulp_diff(got[fin], ref[fin]).max()) <= 4
  # Exact float32 underflow at -110.0 (#396)
  with par.options(backend=backend):
    assert float(fn(np.array([-110.0], dtype=np.float32))[0]) == 0.0


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_simd_f32_tanh_accuracy_and_specials(backend):
  @par.jit
  def fn(x):
    return np.tanh(x)

  pts = np.concatenate(
    [
      np.linspace(-12.0, 12.0, 100_000, dtype=np.float32),
      np.linspace(-0.6, 0.6, 50_000, dtype=np.float32),
      np.linspace(-1e-3, 1e-3, 20_000, dtype=np.float32),
      np.array(
        [0.0, -0.0, -np.inf, np.inf, np.nan, 9.010913, -9.010913, 100.0, -100.0, 1e-38, -1e-38, 1e-44, -1e-44],
        dtype=np.float32,
      ),
    ]
  )
  with par.options(backend=backend, verify=True):
    spec = fn.specialize(pts)
    assert "parakeet_simd_tanhf(" in spec.module.source
    got = fn(pts)
  ref = np.tanh(pts)
  assert np.array_equal(np.isnan(got), np.isnan(ref))
  assert np.array_equal(np.isinf(got), np.isinf(ref))
  fin = np.isfinite(got) & np.isfinite(ref)
  assert int(_ulp_diff(got[fin], ref[fin]).max()) <= 4
  # Preserve signed zero and saturation at +-inf
  specials = np.array([0.0, -0.0, np.inf, -np.inf], dtype=np.float32)
  with par.options(backend=backend):
    s_got = fn(specials)
  assert not np.signbit(s_got[0]) and s_got[0] == 0.0
  assert np.signbit(s_got[1]) and s_got[1] == 0.0
  assert s_got[2] == 1.0 and s_got[3] == -1.0


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_simd_f32_log_accuracy_and_specials(backend):
  @par.jit
  def fn(x):
    return np.log(x)

  pts = np.concatenate(
    [
      np.exp(np.linspace(-103.0, 88.0, 100_000, dtype=np.float32)).astype(np.float32),
      np.linspace(0.5, 2.5, 50_000, dtype=np.float32),
      np.ldexp(np.ones(150, dtype=np.float32), np.arange(-149, 1)),
      np.array(
        [0.0, -0.0, -1.0, -np.inf, np.inf, np.nan, 1.0, np.float32(np.finfo(np.float32).tiny)],
        dtype=np.float32,
      ),
    ]
  )
  with par.options(backend=backend, verify=True):
    spec = fn.specialize(pts)
    assert "parakeet_simd_logf(" in spec.module.source
    got = fn(pts)
  with np.errstate(divide="ignore", invalid="ignore"):
    ref = np.log(pts)
  assert np.array_equal(np.isnan(got), np.isnan(ref))
  assert np.array_equal(np.isinf(got), np.isinf(ref))
  assert np.array_equal(np.signbit(got[np.isinf(ref)]), np.signbit(ref[np.isinf(ref)]))
  fin = np.isfinite(got) & np.isfinite(ref)
  assert int(_ulp_diff(got[fin], ref[fin]).max()) <= 4
