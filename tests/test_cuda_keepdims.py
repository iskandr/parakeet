"""A retained reduction dimension should keep a tensor result on the GPU."""

import os

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir

pytestmark = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")


def _masked_mean(values, mask):
  total = np.sum(np.where(mask, values, 0), axis=0, keepdims=True)
  count = np.sum(mask, axis=0, keepdims=True).astype(values.dtype)
  return (total / count).reshape(())


def _all_axes(x):
  return np.sum(x, keepdims=True), np.max(x, axis=(0, 1), keepdims=True)


@pytest.mark.parametrize("blas", [True, False])
def test_retained_quotient_has_no_host_store(monkeypatch, blas):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=blas):
    compiled = par.jit(_masked_mean)
    x = np.arange(65, dtype=np.float32)
    mask = (x % 3) != 0
    result = compiled(x, mask)
    assert result.shape == ()
    np.testing.assert_allclose(result, _masked_mean(x, mask))
    spec = compiled.specialize(x, mask)
    assert spec.kernels
    assert not any(isinstance(stmt, ir.Store) for stmt in spec.function.body)


def test_all_axes_keepdims_preserves_shape(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    f = par.jit(_all_axes)
    for x in (np.arange(77, dtype=np.float32).reshape(7, 11), np.ones((1, 1), dtype=np.float32)):
      for out, expected in zip(f(x), _all_axes(x), strict=True):
        assert out.shape == (1, 1)
        np.testing.assert_array_equal(out, expected)
      # Reading partial accumulators on the host forces a device synchronization.
      body = f.specialize(x).function.body
      assert not any(
        isinstance(node, ir.Load) for stmt in body for expr in ir.stmt_exprs(stmt) for node in ir.walk_expr(expr)
      )
    with pytest.raises(ValueError, match="zero-size"):
      f(np.zeros((2, 0), dtype=np.float32))


def _with_initial(x):
  return np.sum(x, axis=None, keepdims=True, initial=7)


def test_retained_empty_reduction_uses_initial(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    compiled = par.jit(_with_initial)
    for shape in ((2, 0, 5), (2, 3, 5)):
      x = np.ones(shape, dtype=np.int64)
      out = compiled(x)
      assert out.shape == (1, 1, 1)
      np.testing.assert_array_equal(out, _with_initial(x))
