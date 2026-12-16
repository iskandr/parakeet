"""Regression tests for P1 ownership, in-place, and evaluation semantics (#533-#538).

Covers:
  - #533: Indexing with a 0-d integer ndarray copies (advanced indexing), while
    plain scalar integer indexing retains view semantics.
  - #534: A passing ``assert`` must not evaluate its message expression.
  - #535: ``x += ...`` mutates 0-d arrays in place and rejects rank-increasing
    broadcasts with ValueError.
  - #536: Augmented assignment to integer slices and fancy-indexed arrays
    rejects non-same_kind float results with TypeError.
  - #537: ``np.ravel`` of a non-contiguous stepped slice returns a contiguous
    independent copy (while contiguous inputs still return a view).
  - #538: ``np.broadcast_to`` returns a read-only view (rejecting stores inside
    JIT and preserving ``flags.writeable == False`` on return without freezing
    the source).
"""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par


# ===================================================================== #533


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_533_zero_dimensional_integer_index_copies_row(backend):
  def select_row(x, idx):
    return x[idx]

  x = np.arange(6).reshape(2, 3)
  idx = np.array(1, dtype=np.int64)
  expected = x.copy()
  row = par.jit(select_row)(x, idx, _backend=backend)
  np.testing.assert_array_equal(row, expected[idx])
  assert not np.shares_memory(expected[idx], expected)
  row[0] = 99
  np.testing.assert_array_equal(x, expected)
  assert not np.shares_memory(row, x)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_533_scalar_int_index_still_returns_view(backend):
  def select_row(x):
    return x[1]

  x = np.arange(6).reshape(2, 3)
  row = par.jit(select_row)(x, _backend=backend)
  assert np.shares_memory(row, x)
  row[0] = 99
  assert x[1, 0] == 99


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_533_zero_dimensional_index_inplace_mutation_does_not_alias(backend):
  def edit_selected(x, idx):
    row = x[idx]
    row[0] = 99
    return row

  x = np.arange(6).reshape(2, 3)
  expected_x = x.copy()
  row = par.jit(edit_selected)(x, np.array(1, dtype=np.int64), _backend=backend)
  np.testing.assert_array_equal(x, expected_x)
  np.testing.assert_array_equal(row, [99, 4, 5])


# ===================================================================== #534


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_534_assert_message_only_runs_on_failure(backend):
  def validate(x):
    def explain():
      x[0] += 1
      return "invalid input"

    assert x[0] > 0, explain()
    return x[0]

  x = np.array([2])
  expected = validate(x.copy())
  got = par.jit(validate)(x, _backend=backend)
  assert got == expected
  np.testing.assert_array_equal(x, [2])


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_534_assert_message_oob_skipped_when_true_and_runs_when_false(backend):
  def check_len(x):
    assert len(x) > 0, x[99]
    return x[0]

  def fail_with_effect(x):
    def explain():
      x[0] += 10
      return "bad value"

    assert x[0] > 0, explain()
    return x[0]

  x = np.array([5])
  assert par.jit(check_len)(x, _backend=backend) == 5

  bad = np.array([-1])
  with pytest.raises(AssertionError, match="bad value"):
    par.jit(fail_with_effect)(bad, _backend=backend)
  assert bad[0] == 9


# ===================================================================== #535


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_535_zero_dimensional_inplace_add(backend):
  def increment(x):
    x += 1
    return x

  x = np.array(3)
  result = par.jit(increment)(x, _backend=backend)
  assert x.item() == 4
  assert result is x


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_535_inplace_add_cannot_increase_rank(backend):
  def add(x, y):
    x += y
    return x

  x = np.array([1, 2, 3])
  y = np.arange(6).reshape(2, 3)
  with pytest.raises(ValueError):
    add(x.copy(), y)
  with pytest.raises(ValueError):
    par.jit(add)(x, y, _backend=backend)
  np.testing.assert_array_equal(x, [1, 2, 3])


# ===================================================================== #536


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_536_slice_inplace_cast(backend):
  def update(x):
    x[:] += 1.5

  x = np.array([1, 2, 3])
  with pytest.raises(TypeError):
    update(x.copy())
  with pytest.raises(TypeError):
    par.jit(update)(x, _backend=backend)
  np.testing.assert_array_equal(x, [1, 2, 3])


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_536_indexed_inplace_cast(backend):
  def update(x, idx):
    x[idx] += 1.5

  x = np.array([1, 2, 3])
  idx = np.array([2, 0])
  with pytest.raises(TypeError):
    update(x.copy(), idx)
  with pytest.raises(TypeError):
    par.jit(update)(x, idx, _backend=backend)
  np.testing.assert_array_equal(x, [1, 2, 3])


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_536_scalar_element_inplace_still_allowed(backend):
  def update(x):
    x[0] += 1.5
    return x

  x = np.array([1, 2, 3])
  expected = update(x.copy())
  got = par.jit(update)(x.copy(), _backend=backend)
  np.testing.assert_array_equal(got, expected)


# ===================================================================== #537


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_537_ravel_stepped_slice_is_independent(backend):
  def flatten(x):
    return np.ravel(x[::2])

  x = np.arange(6, dtype=np.int64)
  flat = par.jit(flatten)(x, _backend=backend)
  np.testing.assert_array_equal(flat, flatten(x))
  flat[0] = 42
  np.testing.assert_array_equal(x, np.arange(6))
  assert flat.flags.c_contiguous
  assert not np.shares_memory(flat, x)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_537_ravel_contiguous_remains_view(backend):
  def flatten(x):
    return np.ravel(x)

  x = np.arange(6, dtype=np.int64).reshape(2, 3)
  flat = par.jit(flatten)(x, _backend=backend)
  np.testing.assert_array_equal(flat, flatten(x))
  assert flat.flags.c_contiguous
  assert np.shares_memory(flat, x)


# ===================================================================== #538


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_538_broadcast_result_is_read_only(backend):
  def expand(x):
    return np.broadcast_to(x, (2, 3))

  def expand_same(x):
    return np.broadcast_to(x, (3,))

  x = np.arange(3)
  result = par.jit(expand)(x, _backend=backend)
  np.testing.assert_array_equal(result, expand(x))
  assert not result.flags.writeable
  assert x.flags.writeable

  same_res = par.jit(expand_same)(x, _backend=backend)
  np.testing.assert_array_equal(same_res, expand_same(x))
  assert not same_res.flags.writeable
  assert x.flags.writeable


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_538_broadcast_store_is_rejected(backend):
  def write(x):
    view = np.broadcast_to(x, (2, 3))
    view[0, 0] = 33
    return x

  def write_subslice(x):
    view = np.broadcast_to(x, (2, 3))
    sub = view[0]
    sub[0] = 33
    return x

  x = np.arange(3)
  for fn in (write, write_subslice):
    with pytest.raises(ValueError):
      fn(x.copy())
    with pytest.raises(ValueError):
      par.jit(fn)(x, _backend=backend)
    np.testing.assert_array_equal(x, np.arange(3))
