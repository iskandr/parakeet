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


def nonlinear_causal(grid, bias):
  def step(prev, coord):
    a, b = prev
    u = grid[coord] + 0.25 * a[0] + 0.125 * b[1]
    v = a[1] - 0.25 * b[0]
    if grid[coord] > 0.0:
      u = np.tanh(u + v)
    return (u, v + 0.5 * u)

  return par.wavefront(step, grid.shape, (bias, bias * 2.0), offsets=((1, 0, 0), (0, 1, 1)))


@par.jit
def linearized_causal(grid, bias, dx, db):
  return par.jvp(nonlinear_causal, (grid, bias), (dx, db))


@pytest.mark.parametrize("backend", BACKENDS)
def test_wavefront_jvp_matches_finite_differences(backend, monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(3116)
  for shape in ((3, 4, 5), (3, 0, 5)):
    x = rng.normal(size=shape)
    dx = rng.normal(size=shape)
    b, db, eps = 0.3, 0.6, 1e-5
    fn = par.jit(nonlinear_causal)
    with par.options(backend=backend, device_threshold=1, verify=True):
      value, dv = linearized_causal(x, b, dx, db)
      np.testing.assert_allclose(value, fn(x, b))
      plus = np.asarray(fn(x + eps * dx, b + eps * db))
      minus = np.asarray(fn(x - eps * dx, b - eps * db))
      np.testing.assert_allclose(dv, (plus - minus) / (2 * eps), rtol=1e-6, atol=1e-8)


def test_second_directional_derivative_of_wavefront():
  def f(bias):
    def update(p, c):
      return np.tanh(0.3 * p[0] + 0.4 * p[1] + 0.17)

    return par.wavefront(update, (4, 3), bias, offsets=((1, 0), (0, 1)))

  def first(bias):
    return par.jvp(f, (bias,), (1.0,))[1]

  x, eps = 0.51, 1e-4
  _, second = par.jvp(first, (x,), (1.0,))
  compiled = par.jit(first)
  expected = (compiled(x + eps) - compiled(x - eps)) / (2 * eps)
  assert abs(expected) > 1e-4
  np.testing.assert_allclose(second, expected, rtol=2e-5, atol=1e-7)


def nested_stencil(x):
  table = np.empty_like(x)
  for i in range(x.shape[0]):
    for j in range(x.shape[1]):
      for k in range(x.shape[2]):
        a = table[i - 2, j, k] if i >= 2 else 0.25
        b = table[i, j - 1, k] if j > 0 else 0.25
        c = table[i - 1, j, k - 2] if i > 0 and k >= 2 else 0.25
        table[i, j, k] = x[i, j, k] + (a + 2 * b + c) * 0.125
  return table[-1, -1, -1]


@pytest.mark.parametrize("backend", BACKENDS)
def test_nested_loop_dependences_schedule_and_preserve_empty_error(backend, monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  x = np.arange(120, dtype="d").reshape(4, 5, 6) / 19
  with par.options(backend=backend, device_threshold=1, verify=True):
    kernel = par.jit(nested_stencil)
    spec = kernel.specialize(x)
    assert "wf_ring" in spec.ir
    np.testing.assert_allclose(kernel(x), reference(x))
    with pytest.raises(IndexError):
      kernel(x[:0])


def test_retain_materialized_or_periodic_tables():
  @par.jit
  def full(x):
    table = np.empty_like(x)
    for i in range(x.shape[0]):
      for j in range(x.shape[1]):
        v = table[i - 1, j] if i else 0.0
        table[i, j] = x[i, j] + 0.5 * v
    return table

  @par.jit
  def periodic(x):
    table = np.zeros_like(x)
    for i in range(x.shape[0]):
      for j in range(x.shape[1]):
        table[i, j] = table[i, j - 1] + x[i, j]
    return table[-1, -1]

  x = np.arange(20, dtype="d").reshape(4, 5)
  for f in (full, periodic):
    assert "wf_ring" not in f.specialize(x).ir
    np.testing.assert_allclose(f(x), f.fn(x))


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shape", [(4, 5, 6), (1, 3, 4), (3, 0, 5)])
def test_checkpointed_wavefront_pullback(backend, shape, monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  def loss(x, b):
    a, c = nonlinear_causal(x, b)
    return 0.4 * a - 0.7 * c

  rng = np.random.default_rng(7116)
  x = rng.normal(size=shape)
  dx = rng.normal(size=shape)
  b, db = 0.31, -0.4
  with par.options(backend=backend, device_threshold=1, verify=True):
    f, eps = par.jit(loss), 1e-5
    gx, gb = par.grad(loss, 0)(x, b), par.grad(loss, 1)(x, b)
    plus, minus = f(x + eps * dx, b + eps * db), f(x - eps * dx, b - eps * db)
    np.testing.assert_allclose(np.sum(gx * dx) + gb * db, (plus - minus) / (2 * eps), rtol=2e-5, atol=1e-8)


def test_checkpointed_signed_normal_corner_and_repeated_capture():
  @par.jit
  def step_loss(x, b):
    def update(p, c):
      return np.tanh(x[c[0], 0] + b * p[0] + 0.4 * p[1])

    return par.wavefront(update, x.shape, b, offsets=((0, -1), (1, 0)), normal=(2, -1))

  rng = np.random.default_rng(7117)
  x, direction = rng.normal(size=(2, 5, 8))
  b, eps = 0.23, 1e-5
  gx, gb = par.grad(step_loss.fn, 0)(x, b), par.grad(step_loss.fn, 1)(x, b)
  plus = step_loss(x + eps * direction, b + eps)
  minus = step_loss(x - eps * direction, b - eps)
  np.testing.assert_allclose(np.sum(gx * direction) + gb, (plus - minus) / (2 * eps), rtol=2e-5)
  assert np.all(gx[:, 1:] == 0)


def test_dead_wavefront_cells_with_singular_local_derivative():
  def loss(x):
    def step(p, c):
      return np.sqrt(x[c]) + 0.5 * p[0]

    return par.wavefront(step, x.shape, 0.0, offsets=((1, 0),))

  x = np.zeros((5, 4))
  x[:, -1] = 4.0
  expected = np.zeros_like(x)
  expected[:, -1] = 0.25 * 0.5 ** np.arange(4, -1, -1)
  np.testing.assert_allclose(par.grad(loss)(x), expected)
