import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir


BACKENDS = (
  "c",
  pytest.param("cuda", marks=pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")),
)


@par.jit
def stencil(x):
  def step(p, coord):
    i, j, k = coord
    return x[i, j, k] + (p[0] + 2 * p[1] + p[2]) * 0.125

  return par.wavefront(step, x.shape, 0.25, offsets=((2, 0, 0), (0, 1, 0), (1, 0, 2)))


def reference(x):
  if not x.size:
    return 0.25
  out = np.empty_like(x)
  for i, j, k in np.ndindex(x.shape):
    a = out[i - 2, j, k] if i >= 2 else 0.25
    b = out[i, j - 1, k] if j else 0.25
    c = out[i - 1, j, k - 2] if i and k >= 2 else 0.25
    out[i, j, k] = x[i, j, k] + (a + 2 * b + c) * 0.125
  return out[-1, -1, -1]


@pytest.mark.parametrize("shape", [(4, 5, 6), (1, 2, 3), (3, 0, 2)])
@pytest.mark.parametrize("backend", BACKENDS)
def test_stencil_wraparound_empty_and_hyperplane_parallelism(monkeypatch, shape, backend):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  x = np.random.default_rng(315).normal(size=shape)
  with par.options(backend=backend, device_threshold=1, verify=True):
    spec = stencil.specialize(x)
    if backend == "cuda":
      assert any(k.device for k in spec.module.kernels)
    np.testing.assert_allclose(stencil(x), reference(x))


@par.jit
def invalid(x):
  return par.wavefront(lambda p, c: p[0], x.shape, 0, offsets=((0, 0),))


def test_reject_same_plane_dependency():
  with pytest.raises(par.UnsupportedError, match="must be nonzero"):
    invalid(np.ones((2, 3)))


@par.jit
def skew(x):
  def step(p, coord):
    i, j = coord
    return 0.3 * p[0] + p[1] * 0.2 + x[i, j]

  return par.wavefront(step, x.shape, 0.0, offsets=((1, -2), (0, 1)))


@par.jit
def reverse_axis(x):
  def step(p, coord):
    return x[coord] + 0.25 * p[0] + 0.125 * p[1]

  return par.wavefront(step, x.shape, 0.0, offsets=((0, -1, 0, 0), (1, 0, 0, 1)), normal=(0, -2, 0, 3))


@pytest.mark.parametrize("backend", BACKENDS)
def test_skewed_stencils_and_early_corner(monkeypatch, backend):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  with par.options(backend=backend, device_threshold=1):
    x = np.arange(63, dtype="d").reshape(7, 9) / 17
    expected = np.zeros_like(x)
    for i, j in np.ndindex(x.shape):
      a = expected[i - 1, j + 2] if i and j + 2 < x.shape[1] else 0.0
      b = expected[i, j - 1] if j else 0.0
      expected[i, j] = x[i, j] + 0.3 * a + 0.2 * b
    np.testing.assert_allclose(skew(x), expected[-1, -1])
    x = np.arange(4 * 6 * 2 * 3, dtype="d").reshape((4, 6, 2, 3)) / 7
    expected = np.zeros_like(x)
    for i, r, k, t in np.ndindex(x.shape):
      j = x.shape[1] - 1 - r
      a = expected[i, j + 1, k, t] if r else 0.0
      b = expected[i - 1, j, k, t - 1] if i and t else 0.0
      expected[i, j, k, t] = x[i, j, k, t] + 0.25 * a + 0.125 * b
    np.testing.assert_allclose(reverse_axis(x), expected[-1, -1, -1, -1])
