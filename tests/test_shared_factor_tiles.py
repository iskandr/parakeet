import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir


@par.jit
def siblings(x, a, b, c):
  return x @ a, x @ b, x @ c


@par.jit
def dependent(x, a, b):
  first = x @ a
  return first, first @ b


@pytest.mark.parametrize("fn,expected_groups", [(siblings, 1), (dependent, 0)])
def test_virtual_column_groups_and_rectangular_tails(monkeypatch, fn, expected_groups):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  sizes = ((32, 17), (17, 19), (17, 22), (17, 33)) if fn is siblings else ((32, 17), (17, 19), (19, 22))
  rng = np.random.default_rng(93)
  args = tuple(rng.normal(size=s).astype("f") for s in sizes)
  groups = []

  def trace(stage, fn_ir):
    if stage == "tiling":
      groups.extend(
        t
        for t in fn_ir.body
        if isinstance(t, ir.IndexTile) and t.shared_tile and any(isinstance(s, ir.If) for s in t.shared_tile.after)
      )

  with par.options(backend="cuda", tensor_cores=True, verify=True, device_threshold=1):
    fn.trace_passes(*args, _backend="cuda", _trace=trace)
    assert len(groups) == expected_groups
    for got, ref in zip(fn(*args), fn.fn(*args), strict=True):
      np.testing.assert_allclose(got, ref, atol=2e-5, rtol=1e-4)


@par.jit
def projected_moments(a, b):
  return np.sum(a * b, axis=(0, 1)), np.sum(b * b, axis=(0, 1))


@pytest.mark.parametrize("rows", [3, 0])
def test_projected_folds_keep_multiple_accumulators_and_column_tails(monkeypatch, rows):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  a = np.arange(rows * 5 * 7, dtype=np.float32).reshape(rows, 5, 7) * 0.1
  b = np.cos(a)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    spec = projected_moments.specialize(a, b)
    assert any(k.loop.column_reduce for k in spec.module.kernels)
    result = projected_moments(a, b)
  for actual, expected in zip(result, projected_moments.fn(a, b), strict=True):
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
