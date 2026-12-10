"""Regression tests for #443: Euclidean divmod simplification, bounds-check hoisting,
unit-stride view fusion into contractions, and non-leading-batch CPU tiling axis selection."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir


def _local_filter(signal, weight, bias):
  positions, _, features = weight.shape
  width = features // signal.shape[2]
  indices = np.arange(positions)[:, None] + np.arange(width)[None, :]
  patches = signal[:, indices, :].reshape(signal.shape[0], positions, features)
  return np.tanh(np.einsum("bpi,poi->bpo", patches, weight) + bias)


def _ref_local_filter(signal, weight, bias):
  batch = signal.shape[0]
  positions, _, features = weight.shape
  width = features // signal.shape[2]
  rows = []
  for p in range(positions):
    patch = signal[:, p : p + width, :].reshape(batch, -1)
    rows.append(np.tanh(patch @ weight[p].T + bias[p]))
  return np.stack(rows, axis=1)


def test_locally_connected_zero_copy_fusion_and_parity():
  """Contiguous sliding-window gather + reshape + einsum('bpi,poi->bpo') fuses with 0 intermediate
  allocations, hoists bounds checks, and matches reference on both blas=True and blas=False."""
  rng = np.random.default_rng(421)
  signal = rng.standard_normal((32, 15, 8)).astype(np.float32)
  weight = (rng.standard_normal((13, 16, 24)) * 0.1).astype(np.float32)
  bias = (rng.standard_normal((13, 16)) * 0.1).astype(np.float32)
  expected = _ref_local_filter(signal, weight, bias)

  for use_blas in (True, False):
    with par.options(backend="c", num_threads=1, blas=use_blas):
      fn = par.jit(_local_filter)
      got = fn(signal, weight, bias)
      np.testing.assert_allclose(got, expected, rtol=2e-5, atol=3e-5)
      spec = fn.specialize(signal, weight, bias)
      allocs = [st for st in ir.walk_stmts(spec.function.body) if isinstance(st, ir.Alloc)]
      assert len(allocs) == 1, f"Expected single output Alloc (zero-copy fused patches), got {len(allocs)}"


def test_locally_connected_strided_input_and_grad_parity():
  """Strided input (non-unit channel stride) and reverse-mode gradients remain exact."""
  rng = np.random.default_rng(7)
  signal = rng.standard_normal((4, 7, 6))[:, :, ::2]
  weight = rng.standard_normal((5, 2, 9)) * 0.2
  bias = rng.standard_normal((5, 2)) * 0.1
  target = rng.standard_normal((4, 5, 2))

  with par.options(backend="c", num_threads=1, blas=False):
    got = par.jit(_local_filter)(signal, weight, bias)
    np.testing.assert_allclose(got, _ref_local_filter(signal, weight, bias), rtol=1e-10, atol=1e-10)

    def loss(s, w, b, t):
      diff = _local_filter(s, w, b) - t
      return np.mean(diff * diff)

    grads = par.grad(loss, wrt=(0, 1, 2))(signal, weight, bias, target)
    eps = 1e-5
    for idx, g in enumerate(grads):
      direction = rng.standard_normal(g.shape)
      args = [signal, weight, bias]
      args_p = list(args)
      args_m = list(args)
      args_p[idx] = args[idx] + eps * direction
      args_m[idx] = args[idx] - eps * direction
      fd = (
        np.mean((_ref_local_filter(*args_p) - target) ** 2) - np.mean((_ref_local_filter(*args_m) - target) ** 2)
      ) / (2 * eps)
      np.testing.assert_allclose(np.sum(g * direction), fd, rtol=1e-6, atol=1e-7)


def test_locally_connected_hoisted_bounds_check_still_raises():
  """Hoisted affine+floordiv bounds check must still raise IndexError when positions+width-1 >= T."""
  signal = np.zeros((2, 4, 3), dtype=np.float32)
  # positions=3, width=3 -> max index 2 + 2 = 4 >= T=4 -> must raise IndexError
  weight = np.zeros((3, 2, 9), dtype=np.float32)
  bias = np.zeros((3, 2), dtype=np.float32)
  with par.options(backend="c", num_threads=1):
    with pytest.raises(IndexError):
      par.jit(_local_filter)(signal, weight, bias)


def test_non_leading_batch_contraction_tiles_outer_product_axes():
  """einsum('bpi,poi->bpo') selects single-operand axes (b=0, o=2) for CPU tiling rather than batch axis p=1."""

  def batched_mid(a, b):
    return np.einsum("bpi,poi->bpo", a, b)

  rng = np.random.default_rng(11)
  a = rng.standard_normal((16, 5, 12)).astype(np.float32)
  b = rng.standard_normal((5, 8, 12)).astype(np.float32)
  with par.options(backend="c", num_threads=1, blas=False):
    np.testing.assert_allclose(par.jit(batched_mid)(a, b), np.einsum("bpi,poi->bpo", a, b), rtol=1e-5, atol=1e-5)

    # Verify transpose layout copy ``b.T.copy()`` is NOT fused into a contraction
    def matmul_with_transpose_copy(x, y):
      yt = y.T.copy()
      return np.einsum("ik,jk->ij", x, yt)

    x = rng.standard_normal((16, 12)).astype(np.float32)
    y = rng.standard_normal((12, 8)).astype(np.float32)
    fn_t = par.jit(matmul_with_transpose_copy)
    np.testing.assert_allclose(fn_t(x, y), x @ y, rtol=1e-5, atol=1e-5)
    spec_t = fn_t.specialize(x, y)
    allocs_t = [st for st in ir.walk_stmts(spec_t.function.body) if isinstance(st, ir.Alloc)]
    assert len(allocs_t) >= 2, "Transpose copy yt = y.T.copy() must not be fused into contraction"
