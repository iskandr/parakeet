"""Regression tests for P1 numerical correctness, dtype promotion, and ignored arguments (#542-#547).

Covers:
  - #542: Ufunc ``dtype=`` selects the calculation dtype before arithmetic
    (no narrow int8 / float32 overflow before widening).
  - #543: Runtime negative Python integer exponents return float (not 0), and
    negative integer exponents on integer arrays raise ValueError.
  - #544: ``np.isclose`` / ``np.allclose`` reject finite values and opposite
    infinities against infinite references while preserving ``inf == inf``.
  - #545: Integer ``np.round`` handles negative ``decimals`` with exact
    round-half-to-even and returns a fresh array copy (not a writable alias).
  - #546: ``np.mean`` with explicit integer ``dtype=`` truncates toward zero
    and returns the requested integer dtype.
  - #547: ``np.sum`` (and sibling reductions/scans/clip/round) reject
    unsupported ``out=`` loudly with ``UnsupportedError`` instead of silently
    ignoring it.
"""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par


# ===================================================================== #542


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_542_multiply_uses_requested_dtype(backend):
  def square_i64(x):
    return np.multiply(x, x, dtype=np.int64)

  def square_f64(x):
    return np.multiply(x, x, dtype=np.float64)

  x = np.array([12, -15], dtype=np.int8)
  got = par.jit(square_i64)(x, _backend=backend)
  np.testing.assert_array_equal(got, square_i64(x), strict=True)

  xf = np.array([1e20], dtype=np.float32)
  got_f = par.jit(square_f64)(xf, _backend=backend)
  np.testing.assert_allclose(got_f, square_f64(xf))
  assert got_f.dtype == np.float64
  assert np.isfinite(got_f).all()


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_542_ufunc_dtype_rejects_unsafe_same_kind_and_preserves_cmp(backend):
  def bad_mul(x):
    return np.multiply(x, x, dtype=np.int64)

  def cmp_bool(a, b):
    return np.less(a, b, dtype=bool)

  with pytest.raises(TypeError):
    par.jit(bad_mul)(np.array([1.5], dtype=np.float64), _backend=backend)

  a = np.array([2, 5], dtype=np.int8)
  b = np.array([3, 4], dtype=np.int8)
  np.testing.assert_array_equal(par.jit(cmp_bool)(a, b, _backend=backend), cmp_bool(a, b), strict=True)


# ===================================================================== #543


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_543_runtime_negative_exponent(backend):
  def power(base, exponent):
    return base**exponent

  compiled = par.jit(power)
  assert compiled(2, 3, _backend=backend) == power(2, 3)
  assert compiled(2, -1, _backend=backend) == power(2, -1)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_543_negative_exponent_on_integer_array(backend):
  def reciprocal(x):
    return x**-1

  def dynamic_pow(x, e):
    return x**e

  x = np.array([2, 3], dtype=np.int64)
  with pytest.raises(ValueError):
    reciprocal(x)
  with pytest.raises(ValueError):
    par.jit(reciprocal)(x, _backend=backend)

  with pytest.raises(ValueError):
    par.jit(dynamic_pow)(x, np.array([2, -1], dtype=np.int64), _backend=backend)

  # Positive exponents still work cleanly, and empty arrays with -1 succeed like NumPy
  np.testing.assert_array_equal(par.jit(dynamic_pow)(x, np.array([2, 3], dtype=np.int64), _backend=backend), [4, 27])
  empty = np.array([], dtype=np.int64)
  np.testing.assert_array_equal(par.jit(reciprocal)(empty, _backend=backend), reciprocal(empty), strict=True)


# ===================================================================== #544


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_544_isclose_infinite_reference(backend):
  def compare(a, b):
    return np.isclose(a, b), np.allclose(a, b)

  a = np.array([1.0, np.inf, np.inf, -np.inf, np.inf])
  b = np.array([np.inf, -np.inf, np.inf, -np.inf, 1.0])
  mask, all_close = par.jit(compare)(a, b, _backend=backend)
  expected_mask, expected_all = compare(a, b)
  np.testing.assert_array_equal(mask, expected_mask)
  assert all_close == expected_all


# ===================================================================== #545


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_545_round_integer_tens(backend):
  def round_tens(x):
    return np.round(x, decimals=-1)

  x = np.array([-25, -15, -14, 0, 15, 25, 26], dtype=np.int64)
  got = par.jit(round_tens)(x, _backend=backend)
  np.testing.assert_array_equal(got, round_tens(x), strict=True)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_545_round_integer_copy(backend):
  def edit_rounded(x):
    rounded = np.round(x)
    rounded[0] = 33
    return x

  x = np.array([1, 2, 3])
  expected = edit_rounded(x.copy())
  got = par.jit(edit_rounded)(x, _backend=backend)
  np.testing.assert_array_equal(got, expected)
  np.testing.assert_array_equal(x, expected)


# ===================================================================== #546


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_546_mean_respects_integer_dtype(backend):
  def row_means(x):
    return np.mean(x, axis=1, dtype=np.int64)

  def full_mean(x):
    return np.mean(x, dtype=np.int64)

  x = np.array([[1, 2], [-1, -2]], dtype=np.int64)
  got = par.jit(row_means)(x, _backend=backend)
  np.testing.assert_array_equal(got, row_means(x), strict=True)

  v = np.array([1, 2], dtype=np.int64)
  got_s = par.jit(full_mean)(v, _backend=backend)
  assert type(got_s) is np.int64 or np.asarray(got_s).dtype == np.int64
  assert got_s == full_mean(v)


# ===================================================================== #547


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_547_reductions_do_not_silently_ignore_out(backend):
  def sum_into(x, dest):
    return np.sum(x, axis=0, out=dest)

  def mean_into(x, dest):
    return np.mean(x, axis=0, out=dest)

  def clip_into(x, dest):
    return np.clip(x, 0, 1, out=dest)

  x = np.arange(6).reshape(3, 2)
  dest = np.zeros(2, dtype=np.int64)
  for fn, d in ((sum_into, dest), (mean_into, np.zeros(2)), (clip_into, np.zeros_like(x))):
    with pytest.raises(par.UnsupportedError, match="out"):
      par.jit(fn)(x, d, _backend=backend)
