"""Regression tests for P2 indexing and dimension edge cases (#539-#541, #548-#549).

Covers:
  - #539: Full-array boolean mask indexing preserves leading and trailing
    ``None`` (newaxis) dimensions.
  - #540: Zero-width ``...`` still separates advanced indices (moving the
    broadcast index axis to the front) and preserves 0-d writable view
    semantics for ``x[1, ...]``.
  - #541: Valid large int64 slice steps (``±(2**63 - 1)``) do not overflow
    slice length arithmetic.
  - #548: ``np.cumsum`` / ``np.cumprod`` validate explicit ``axis=`` even on
    1-D vectors (rejecting out-of-range axes while keeping ``None``, ``0``,
    and ``-1`` valid).
  - #549: Zero-length boolean mask selects 0 rows from a non-empty array
    without raising ``IndexError``, while non-empty mismatched masks still
    raise ``IndexError``.
"""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par


# ===================================================================== #539


@pytest.mark.parametrize("backend", ["c", "multicore"])
@pytest.mark.parametrize("leading", [False, True])
def test_issue_539_full_mask_with_new_axis(backend, leading):
  def prepend(x):
    return x[None, x > 1]

  def append(x):
    return x[x > 1, None]

  select = prepend if leading else append
  x = np.arange(6).reshape(2, 3)
  got = par.jit(select)(x, _backend=backend)
  np.testing.assert_array_equal(got, select(x))


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_539_full_mask_both_new_axes(backend):
  def wrap(x):
    return x[None, x > 1, None]

  x = np.arange(6).reshape(2, 3)
  got = par.jit(wrap)(x, _backend=backend)
  np.testing.assert_array_equal(got, wrap(x))


# ===================================================================== #540


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_540_ellipsis_separates_advanced_indices(backend):
  def select(x, i, j):
    return x[:, i, ..., j]

  x = np.arange(24).reshape(2, 3, 4)
  i = np.array([1, 2, 0])
  j = np.array([1, 2, 0])
  got = par.jit(select)(x, i, j, _backend=backend)
  np.testing.assert_array_equal(got, select(x, i, j))


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_540_ellipsis_retains_writable_zero_dimensional_view(backend):
  def select(x):
    return x[1, ...]

  x = np.arange(3)
  result = par.jit(select)(x, _backend=backend)
  assert isinstance(result, np.ndarray)
  assert result.shape == ()
  assert np.shares_memory(result, x)
  result[...] = 9
  assert x[1] == 9


# ===================================================================== #541


@pytest.mark.parametrize("backend", ["c", "multicore"])
@pytest.mark.parametrize("step", [2**63 - 1, -(2**63 - 1)])
def test_issue_541_large_slice_step_length(backend, step):
  def length(x, stride):
    return x[::stride].shape[0]

  def length_const(x):
    return x[:: 2**63 - 1].shape[0]

  x = np.arange(3)
  assert length(x, step) == 1
  assert par.jit(length)(x, step, _backend=backend) == 1
  assert par.jit(length_const)(x, _backend=backend) == 1


# ===================================================================== #548


@pytest.mark.parametrize("backend", ["c", "multicore"])
@pytest.mark.parametrize("product", [False, True])
def test_issue_548_cumulative_vector_rejects_invalid_axis(backend, product):
  def cumulative_sum(x):
    return np.cumsum(x, axis=3)

  def cumulative_product(x):
    return np.cumprod(x, axis=3)

  def valid_axes(x):
    return np.cumsum(x, axis=0), np.cumsum(x, axis=-1), np.cumprod(x, axis=0)

  fn = cumulative_product if product else cumulative_sum
  x = np.array([1, 2, 3])
  with pytest.raises(np.exceptions.AxisError):
    fn(x)
  with pytest.raises((ValueError, IndexError)):
    par.jit(fn)(x, _backend=backend)

  s0, sm1, p0 = par.jit(valid_axes)(x, _backend=backend)
  np.testing.assert_array_equal(s0, [1, 3, 6])
  np.testing.assert_array_equal(sm1, [1, 3, 6])
  np.testing.assert_array_equal(p0, [1, 2, 6])


# ===================================================================== #549


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_549_zero_length_boolean_mask(backend):
  def rows(x, mask):
    return x[mask]

  x = np.arange(6).reshape(3, 2)
  mask = np.array([], dtype=bool)
  expected = rows(x, mask)
  assert expected.shape == (0, 2)
  compiled = par.jit(rows)
  got = compiled(x, mask, _backend=backend)
  np.testing.assert_array_equal(got, expected, strict=True)
  with pytest.raises(IndexError):
    compiled(x, np.array([True, False]), _backend=backend)
