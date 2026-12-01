"""Affine reshapes of a strided subarray remain views during differentiation."""

import numpy as np
import pytest

import parakeet as par


@par.jit
def split_tail(x, groups):
  return x[:, 1:7].reshape((x.shape[0], groups, 6 // groups))


@par.jit
def split_middle(x):
  view = x[::2, :, ::-1]
  return view.reshape((view.shape[0], 2, 3, x.shape[-1]))


def strided_loss(x):
  y = x[:, 1:7].reshape((x.shape[0], 2, 3)).transpose((1, 0, 2))
  return np.sum(y * y)


def test_split_view_and_reverse_derivative():
  x = np.arange(35.0, dtype=np.float32).reshape(5, 7)
  y = split_tail(x, 2)
  np.testing.assert_array_equal(y, split_tail.fn(x, 2))
  assert np.shares_memory(y, x)
  with pytest.raises(ValueError):
    split_tail(x, 4)
  grad = par.grad(strided_loss)(x)
  expect = 2 * x
  expect[:, 0] = 0
  np.testing.assert_array_equal(grad, expect)


def test_axis_split_preserves_unrelated_negative_and_nonunit_strides():
  x = np.arange(144.0).reshape(8, 6, 3)
  y = split_middle(x)
  np.testing.assert_array_equal(y, split_middle.fn(x))
  assert np.shares_memory(y, x)


def test_non_affine_merge_copies_in_logical_order():
  @par.jit
  def merged(x):
    return x[:, ::2].reshape((-1,))

  x = np.arange(21.0).reshape(3, 7)
  y = merged(x)
  np.testing.assert_array_equal(y, merged.fn(x))
  assert not np.shares_memory(y, x)
