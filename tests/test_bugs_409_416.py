"""Regression tests for SciPy and NumPy compatibility issues #409-#416."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet import scipy as psp


# ---------------------------------------------------------------------------
# #409: SciPy upper Cholesky reads upper triangle and preserves Hermitian conj
# ---------------------------------------------------------------------------


def test_issue_409_scipy_upper_cholesky_real_and_complex():
  a_real = np.array([[4.0, 2.0], [0.0, 4.0]])
  expected = np.array([[2.0, 1.0], [0.0, np.sqrt(3.0)]])

  @par.jit(backend="c")
  def compiled_chol(x):
    return psp.linalg.cholesky(x)

  np.testing.assert_allclose(compiled_chol(a_real), expected, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(psp.linalg.cholesky(a_real), expected, rtol=1e-12, atol=1e-12)

  # Eager complex Hermitian reconstruction: U^H @ U == A
  a_c = np.array([[4.0 + 0j, 1.0 + 1j], [1.0 - 1j, 4.0 + 0j]])
  u = psp.linalg.cholesky(a_c)
  np.testing.assert_allclose(u.conj().T @ u, a_c, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# #410: SciPy qr defaults to mode='full' and lstsq returns scalar residual
# ---------------------------------------------------------------------------


def test_issue_410_scipy_qr_and_lstsq_shapes():
  @par.jit(backend="c")
  def compiled_qr(a):
    q, r = psp.linalg.qr(a)
    return q.shape, r.shape

  @par.jit(backend="c")
  def compiled_lstsq_res(a, b):
    return psp.linalg.lstsq(a, b)[1]

  assert compiled_qr(np.ones((3, 2))) == ((3, 3), (3, 2))

  a = np.array([[1.0], [2.0], [3.0]])
  b = np.array([1.0, 2.0, 4.0])
  res = compiled_lstsq_res(a, b)
  assert np.ndim(res) == 0
  # Residual sum of squares for fitting y = c*x to (1,1), (2,2), (3,4) -> c = 17/14, rss = 21 - 289/14 = 5/14
  assert float(res) == pytest.approx(5.0 / 14.0, rel=1e-10)


# ---------------------------------------------------------------------------
# #411: SciPy identity lfilter preserves [inf, 2., 3.] without NaN contamination
# ---------------------------------------------------------------------------


def test_issue_411_scipy_lfilter_inf_first_sample():
  @par.jit(backend="c")
  def compiled_lfilter(b, a, x):
    return psp.signal.lfilter(b, a, x)

  got = compiled_lfilter(np.array([1.0]), np.array([1.0]), np.array([np.inf, 2.0, 3.0]))
  assert np.isposinf(got[0])
  np.testing.assert_allclose(got[1:], [2.0, 3.0])


# ---------------------------------------------------------------------------
# #412: SciPy logsumexp handles empty reduction axes cleanly
# ---------------------------------------------------------------------------


def test_issue_412_scipy_logsumexp_empty_axis():
  @par.jit(backend="c")
  def compiled_lse(x):
    return psp.special.logsumexp(x, axis=1)

  got = compiled_lse(np.empty((2, 0), dtype=np.float64))
  assert got.shape == (2,)
  assert np.all(np.isneginf(got))


# ---------------------------------------------------------------------------
# #413: Eager SciPy gamma and logit return inf at boundary inputs
# ---------------------------------------------------------------------------


def test_issue_413_eager_scipy_gamma_and_logit_boundaries():
  g = psp.special.gamma(np.array([0.0, 1.0]))
  assert np.isposinf(g[0]) and g[1] == pytest.approx(1.0)
  with np.errstate(divide="ignore"):
    assert np.isposinf(psp.special.logit(1.0))
    assert np.isneginf(psp.special.logit(0.0))


# ---------------------------------------------------------------------------
# #414: Float32 QR avoids norm overflow for finite representable factors
# ---------------------------------------------------------------------------


def test_issue_414_float32_qr_large_norm_no_overflow():
  @par.jit(backend="c")
  def compiled_qr(x):
    return np.linalg.qr(x)

  x = np.array([[1e20], [1e20]], dtype=np.float32)
  q, r = compiled_qr(x)
  assert np.all(np.isfinite(q))
  assert np.all(np.isfinite(r))
  np.testing.assert_allclose(q @ r, x, rtol=1e-5, atol=1e14)


# ---------------------------------------------------------------------------
# #415: np.random.normal and np.random.randint validate parameters and bounds
# ---------------------------------------------------------------------------


def test_issue_415_random_normal_and_randint_validation():
  @par.jit(backend="c")
  def bad_normal(s):
    return np.random.normal(scale=s, size=3)

  @par.jit(backend="c")
  def bad_u8_bound(n):
    return np.random.randint(255, 257, size=n, dtype=np.uint8)

  @par.jit(backend="c")
  def bad_float_dtype(n):
    return np.random.randint(1, 5, size=n, dtype=np.float32)

  with pytest.raises(ValueError, match="scale"):
    bad_normal(-1.0)
  with pytest.raises(ValueError, match="out of bounds"):
    bad_u8_bound(4)
  with pytest.raises(TypeError, match="Unsupported dtype"):
    bad_float_dtype(4)

  # Valid uint8 [255, 256) succeeds and yields 255
  @par.jit(backend="c")
  def ok_u8(n):
    return np.random.randint(255, 256, size=n, dtype=np.uint8)

  np.testing.assert_array_equal(ok_u8(4), np.full(4, 255, dtype=np.uint8))


# ---------------------------------------------------------------------------
# #416: np.convolve raises ValueError (not IndexError) on empty operand
# ---------------------------------------------------------------------------


def test_issue_416_convolve_empty_operand_raises_value_error():
  @par.jit(backend="c")
  def compiled_conv(x, y):
    return np.convolve(x, y)

  with pytest.raises(ValueError, match="empty"):
    compiled_conv(np.array([1.0, 2.0]), np.array([]))
  with pytest.raises(ValueError, match="empty"):
    compiled_conv(np.array([]), np.array([1.0, 2.0]))
