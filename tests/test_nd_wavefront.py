import os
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
  if backend == "cuda":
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
  if backend == "cuda":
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
  if backend == "cuda":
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


# ---------------------------------------------------------------------------
# Checkpointed reverse-mode AD (par.grad / par.value_and_grad / par.vjp)
# ---------------------------------------------------------------------------

VJP_BACKENDS = (
  "c",
  "multicore",
  pytest.param(
    "cuda",
    marks=pytest.mark.skipif(os.name != "posix", reason="the CUDA simulator requires a POSIX C++ toolchain"),
  ),
)


def _vjp_options(backend):
  opts = {"backend": backend, "device_threshold": 1, "verify": True}
  if backend == "cuda":
    opts["device_fallback"] = "error"
  return opts


def _dp2d_single(x, w, bias, alpha):
  def step(p, coord):
    i, j = coord
    return x[i, j] + w[i] + alpha * np.tanh(0.3 * p[0] + 0.25 * p[1] + 0.15 * p[2])

  return par.wavefront(step, x.shape, bias, offsets=((1, 0), (0, 1), (1, 1)))


def _dp2d_multifield(x, bias):
  def step(prev, coord):
    top, left, diag = prev
    u = x[coord] + 0.3 * top[0] + 0.2 * left[1] + 0.1 * diag[0]
    v = np.tanh(0.25 * top[1] - 0.2 * left[0] + 0.15 * diag[1] + 0.5 * x[coord])
    if x[coord] > 0.0:
      u = np.tanh(u + 0.4 * v)
    return (u, v + 0.2 * u)

  u, v = par.wavefront(step, x.shape, (bias, -0.5 * bias), offsets=((1, 0), (0, 1), (1, 1)))
  return u + 0.6 * v


def _wf3d_stencil(grid, bias):
  def step(prev, coord):
    a, b, c = prev
    u = grid[coord] + np.tanh(0.25 * a[0] + 0.2 * b[0] + 0.15 * c[1])
    v = 0.2 * a[1] - 0.15 * b[1] + 0.3 * c[0] + 0.25 * u
    return (u, v)

  u, v = par.wavefront(step, grid.shape, (bias, bias * 1.5), offsets=((2, 0, 0), (0, 1, 0), (1, 0, 2)))
  return u - 0.3 * v


def _wf_unused_sqrt_zero(grid, bias):
  def step(prev, coord):
    a, b = prev
    u = grid[coord] + 0.25 * a[0] + 0.125 * b[0]
    if grid[coord] > 0.0:
      u = np.tanh(u)
    unused = np.sqrt(a[1] + 0.0 * grid[coord])
    return (u, unused)

  u, _unused = par.wavefront(step, grid.shape, (bias, 0.0), offsets=((1, 0, 0), (0, 1, 1)))
  return u


def _wf_unused_sqrt_zero_pair(grid, bias):
  def step(prev, coord):
    a, b = prev
    u = grid[coord] + 0.25 * a[0] + 0.125 * b[0]
    unused = np.sqrt(a[1] + 0.0 * grid[coord])
    return (u, unused)

  return par.wavefront(step, grid.shape, (bias, 0.0), offsets=((1, 0), (0, 1)))


def _wf_legacy_2d(x, t0, l0, c0):
  def step(top, left, diag, i, j):
    return x[i, j] + 0.3 * top + 0.2 * left + 0.1 * diag

  return par.wavefront(step, x.shape, t0, l0, init_corner=c0, band=2)


@pytest.mark.parametrize("backend", VJP_BACKENDS)
def test_wavefront_vjp_2d_single_and_multifield(monkeypatch, backend):
  if backend == "cuda":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(11601)
  x = rng.normal(size=(7, 8))
  w = rng.normal(size=(7,))
  bias, alpha, eps = 0.35, 0.8, 1e-5

  with par.options(**_vjp_options(backend)):
    val, (gx, gw, gb, ga) = par.value_and_grad(_dp2d_single, argnum=(0, 1, 2, 3))(x, w, bias, alpha)
    fn = par.jit(_dp2d_single)
    np.testing.assert_allclose(val, fn(x, w, bias, alpha))

    ref_gx = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
      xp = x.copy()
      xp[idx] += eps
      xm = x.copy()
      xm[idx] -= eps
      ref_gx[idx] = (fn(xp, w, bias, alpha) - fn(xm, w, bias, alpha)) / (2 * eps)
    ref_gw = np.zeros_like(w)
    for i in range(w.shape[0]):
      wp = w.copy()
      wp[i] += eps
      wm = w.copy()
      wm[i] -= eps
      ref_gw[i] = (fn(x, wp, bias, alpha) - fn(x, wm, bias, alpha)) / (2 * eps)
    ref_gb = (fn(x, w, bias + eps, alpha) - fn(x, w, bias - eps, alpha)) / (2 * eps)
    ref_ga = (fn(x, w, bias, alpha + eps) - fn(x, w, bias, alpha - eps)) / (2 * eps)

    np.testing.assert_allclose(gx, ref_gx, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gw, ref_gw, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gb, ref_gb, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(ga, ref_ga, rtol=1e-5, atol=1e-6)

    # Multi-field 2D recurrence with branching
    x2 = rng.normal(size=(6, 7))
    val2, (gx2, gb2) = par.value_and_grad(_dp2d_multifield, argnum=(0, 1))(x2, bias)
    fn2 = par.jit(_dp2d_multifield)
    np.testing.assert_allclose(val2, fn2(x2, bias))
    for idx in ((0, 0), (2, 4), (5, 6)):
      xp = x2.copy()
      xp[idx] += eps
      xm = x2.copy()
      xm[idx] -= eps
      np.testing.assert_allclose(gx2[idx], (fn2(xp, bias) - fn2(xm, bias)) / (2 * eps), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(gb2, (fn2(x2, bias + eps) - fn2(x2, bias - eps)) / (2 * eps), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("backend", VJP_BACKENDS)
def test_wavefront_vjp_3d_stencil_and_checkpointed_span(monkeypatch, backend):
  if backend == "cuda":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(11602)
  grid = rng.normal(size=(5, 4, 6))
  bias, eps = 0.25, 1e-5

  with par.options(**_vjp_options(backend)):
    val, (dg, db) = par.value_and_grad(_wf3d_stencil, argnum=(0, 1))(grid, bias)
    fn = par.jit(_wf3d_stencil)
    np.testing.assert_allclose(val, fn(grid, bias))
    for idx in ((0, 0, 0), (1, 2, 3), (3, 1, 4), (4, 3, 5)):
      gp = grid.copy()
      gp[idx] += eps
      gm = grid.copy()
      gm[idx] -= eps
      np.testing.assert_allclose(dg[idx], (fn(gp, bias) - fn(gm, bias)) / (2 * eps), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(db, (fn(grid, bias + eps) - fn(grid, bias - eps)) / (2 * eps), rtol=1e-5, atol=1e-6)

    # Larger 2D grid exercising multi-segment O(sqrt(span)) checkpoint replay
    big = rng.normal(size=(18, 19))
    w_big = rng.normal(size=(18,))
    g_big = par.grad(_dp2d_single, argnum=0)(big, w_big, 0.2, 0.7)
    fn_big = par.jit(_dp2d_single)
    for idx in ((0, 0), (8, 9), (17, 18)):
      bp = big.copy()
      bp[idx] += eps
      bm = big.copy()
      bm[idx] -= eps
      np.testing.assert_allclose(
        g_big[idx], (fn_big(bp, w_big, 0.2, 0.7) - fn_big(bm, w_big, 0.2, 0.7)) / (2 * eps), rtol=1e-5, atol=1e-6
      )


@pytest.mark.parametrize("backend", VJP_BACKENDS)
def test_wavefront_vjp_inactive_sqrt_zero_no_nan(monkeypatch, backend):
  if backend == "cuda":
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(11603)
  grid = rng.normal(size=(4, 5, 5))
  bias, eps = 0.3, 1e-5

  with par.options(**_vjp_options(backend)):
    # Statically unused sqrt(0.0) field must not poison active field gradients
    val, (dg, db) = par.value_and_grad(_wf_unused_sqrt_zero, argnum=(0, 1))(grid, bias)
    assert np.all(np.isfinite(dg)) and np.isfinite(db)
    fn = par.jit(_wf_unused_sqrt_zero)
    np.testing.assert_allclose(val, fn(grid, bias))
    for idx in ((0, 0, 0), (2, 2, 2), (3, 4, 4)):
      gp = grid.copy()
      gp[idx] += eps
      gm = grid.copy()
      gm[idx] -= eps
      np.testing.assert_allclose(dg[idx], (fn(gp, bias) - fn(gm, bias)) / (2 * eps), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(db, (fn(grid, bias + eps) - fn(grid, bias - eps)) / (2 * eps), rtol=1e-5, atol=1e-6)

    # Runtime-zero cotangent (1.0, 0.0) via par.vjp must also remain finite
    x2 = rng.normal(size=(5, 6))
    _, pb = par.vjp(_wf_unused_sqrt_zero_pair, x2, bias)
    dx2, db2 = pb((1.0, 0.0))
    assert np.all(np.isfinite(dx2)) and np.isfinite(db2)


def test_wavefront_vjp_multioutput_empty_negative_normal_and_legacy_banded():
  rng = np.random.default_rng(11604)
  eps = 1e-5

  with par.options(backend="multicore", verify=True):
    # Multi-output VJP on both non-empty and empty 3D domains
    for shape in ((3, 4, 5), (3, 0, 5)):
      g = rng.normal(size=shape)
      out, pb = par.vjp(nonlinear_causal, g, 0.3)
      dg, db = pb((0.7, -0.4))
      fn = par.jit(nonlinear_causal)
      np.testing.assert_allclose(out, fn(g, 0.3))
      up, vp = fn(g, 0.3 + eps)
      um, vm = fn(g, 0.3 - eps)
      np.testing.assert_allclose(db, 0.7 * (up - um) / (2 * eps) - 0.4 * (vp - vm) / (2 * eps), rtol=1e-5, atol=1e-6)
      if g.size:
        for idx in ((0, 0, 0), (1, 2, 3), (2, 3, 4)):
          gp = g.copy()
          gp[idx] += eps
          gm = g.copy()
          gm[idx] -= eps
          up, vp = fn(gp, 0.3)
          um, vm = fn(gm, 0.3)
          np.testing.assert_allclose(
            dg[idx], 0.7 * (up - um) / (2 * eps) - 0.4 * (vp - vm) / (2 * eps), rtol=1e-5, atol=1e-6
          )

    # 4D negative/non-unit normal (early corner)
    x4 = rng.normal(size=(4, 6, 2, 3))
    gx4 = par.grad(reverse_axis)(x4)
    for idx in ((0, 5, 0, 0), (2, 3, 1, 1), (3, 5, 1, 2)):
      xp = x4.copy()
      xp[idx] += eps
      xm = x4.copy()
      xm[idx] -= eps
      np.testing.assert_allclose(gx4[idx], (reverse_axis(xp) - reverse_axis(xm)) / (2 * eps), rtol=1e-5, atol=1e-6)

    # Legacy 2D banded wavefront with distinct top/left/corner boundaries
    xb = rng.normal(size=(7, 7))
    val, (gxb, gtb, glb, gcb) = par.value_and_grad(_wf_legacy_2d, argnum=(0, 1, 2, 3))(xb, 0.5, -0.3, 0.7)
    fn_l = par.jit(_wf_legacy_2d)
    np.testing.assert_allclose(val, fn_l(xb, 0.5, -0.3, 0.7))
    for idx in ((0, 0), (3, 4), (0, 5), (6, 6)):
      xp = xb.copy()
      xp[idx] += eps
      xm = xb.copy()
      xm[idx] -= eps
      np.testing.assert_allclose(
        gxb[idx], (fn_l(xp, 0.5, -0.3, 0.7) - fn_l(xm, 0.5, -0.3, 0.7)) / (2 * eps), rtol=1e-5, atol=1e-6
      )
    np.testing.assert_allclose(
      gtb, (fn_l(xb, 0.5 + eps, -0.3, 0.7) - fn_l(xb, 0.5 - eps, -0.3, 0.7)) / (2 * eps), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
      glb, (fn_l(xb, 0.5, -0.3 + eps, 0.7) - fn_l(xb, 0.5, -0.3 - eps, 0.7)) / (2 * eps), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
      gcb, (fn_l(xb, 0.5, -0.3, 0.7 + eps) - fn_l(xb, 0.5, -0.3, 0.7 - eps)) / (2 * eps), rtol=1e-5, atol=1e-6
    )
