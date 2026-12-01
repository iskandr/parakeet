import numpy as np
import pytest

import parakeet as par


@pytest.mark.parametrize("shared", [False, True])
def test_packed_rows_share_offsets_and_support_empty_groups(shared):
  rng = np.random.default_rng(152)
  x = rng.normal(size=(13, 5))
  offsets = np.array([0, 0, 3, 3, 12, 13, 13], dtype=np.int32)
  weights = rng.normal(size=(6, 5, 7))
  w = weights[0] if shared else weights
  result = par.grouped_matmul(par.RaggedArray(x, offsets), w)
  np.testing.assert_array_equal(result.offsets, offsets)
  for i in range(6):
    np.testing.assert_allclose(result[i], x[offsets[i] : offsets[i + 1]] @ (w if shared else w[i]))


def test_grouped_matmul_rejects_mismatched_axes():
  batch = par.RaggedArray(np.arange(15.0).reshape((3, 5)), np.array([0, 1, 3]))
  with pytest.raises(ValueError, match="group counts"):
    par.grouped_matmul(batch, np.zeros((1, 5, 3)))
  with pytest.raises(ValueError, match="inner dimensions"):
    par.grouped_matmul(batch, np.zeros((2, 6, 3)))


def test_grouped_gradients_with_empty_group_and_strided_views():
  offsets = np.array([0, 2, 2, 5], dtype=np.int64)
  values = np.arange(30.0).reshape(5, 6)[:, ::2]
  weights = np.arange(36.0).reshape(3, 3, 4)[:, :, ::2]
  batch = par.RaggedArray(values, offsets)

  def loss(b, w):
    return np.sum(par.grouped_matmul(b, w).values)

  dw = par.grad(loss, 1)(batch, weights)
  dx = par.grad(loss)(batch, weights).values
  for group, (a, b) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
    ones = np.ones((b - a, 2))
    np.testing.assert_allclose(dw[group], values[a:b].T @ ones)
    np.testing.assert_allclose(dx[a:b], ones @ weights[group].T)
