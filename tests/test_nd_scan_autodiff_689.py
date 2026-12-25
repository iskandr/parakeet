"""Tests for #689: reverse-mode (par.grad) and forward-mode (par.jvp) autodiff
through N-D / axis par.scan, multi-field par.scan, np.cumprod, and np.cumsum.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par


def _fd_grad(fn, *args, argnum=0, eps=1e-6):
  x = np.asarray(args[argnum], dtype=np.float64)
  if x.ndim == 0:
    a_p = list(args)
    a_m = list(args)
    a_p[argnum] = float(x) + eps
    a_m[argnum] = float(x) - eps
    return (float(fn(*a_p)) - float(fn(*a_m))) / (2 * eps)
  out = np.zeros_like(x)
  it = np.nditer(x, flags=["multi_index"])
  while not it.finished:
    idx = it.multi_index
    xp, xm = x.copy(), x.copy()
    xp[idx] += eps
    xm[idx] -= eps
    a_p, a_m = list(args), list(args)
    a_p[argnum] = xp
    a_m[argnum] = xm
    out[idx] = (float(fn(*a_p)) - float(fn(*a_m))) / (2 * eps)
    it.iternext()
  return out


def test_cumprod_2d_and_3d_grad_with_zeros():
  w2 = np.arange(1.0, 13.0).reshape(3, 4)

  def loss_ax1(x):
    return np.sum(np.cumprod(x, axis=1) * w2)

  def loss_ax0(x):
    return np.sum(np.cumprod(x, axis=0) * w2)

  # Includes rows with 0, 1, and 2 zeros — must never divide by zero or produce NaN.
  x2 = np.array(
    [
      [2.0, 0.0, 3.0, 4.0],
      [1.5, 2.0, -0.5, 3.0],
      [0.0, 2.5, 0.0, 4.0],
    ],
    dtype=np.float64,
  )
  with par.options(verify=True):
    g1 = par.grad(loss_ax1)(x2)
    g0 = par.grad(loss_ax0)(x2)
  assert not np.any(np.isnan(g1)) and not np.any(np.isnan(g0))
  np.testing.assert_allclose(g1, _fd_grad(loss_ax1, x2), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(g0, _fd_grad(loss_ax0, x2), rtol=1e-5, atol=1e-6)

  # 3-D cumprod along middle axis
  rng = np.random.default_rng(1)
  x3 = rng.uniform(0.5, 1.5, size=(2, 3, 4))
  x3[0, 1, 2] = 0.0
  w3 = rng.standard_normal((2, 3, 4))

  def loss_3d(x):
    return np.sum(np.cumprod(x, axis=1) * w3)

  with par.options(verify=True):
    g3 = par.grad(loss_3d)(x3)
  np.testing.assert_allclose(g3, _fd_grad(loss_3d, x3), rtol=1e-5, atol=1e-6)


def test_cumprod_axis_jvp():
  x2 = np.array([[2.0, 0.0, 3.0], [1.5, -2.0, 4.0]])
  dx = np.array([[0.3, -0.7, 1.1], [-0.2, 0.5, 0.8]])

  with par.options(verify=True):
    y, dy = par.jvp(lambda a: np.cumprod(a, axis=1), (x2,), (dx,))

  eps = 1e-6
  dy_fd = (np.cumprod(x2 + eps * dx, axis=1) - np.cumprod(x2 - eps * dx, axis=1)) / (2 * eps)
  np.testing.assert_allclose(y, np.cumprod(x2, axis=1), rtol=1e-12)
  np.testing.assert_allclose(dy, dy_fd, rtol=1e-5, atol=1e-6)


def test_scan_axis_nonlinear_rnn_grad_and_jvp_with_init():
  rng = np.random.default_rng(2)
  x = rng.standard_normal((4, 5))
  w = rng.standard_normal((4, 5))

  def rnn_loss(xs, h0):
    ys = par.scan(lambda h, u: np.tanh(0.6 * h + u), xs, init=h0, axis=1)
    return np.sum(ys * w)

  def rnn_loss_unseeded(xs):
    ys = par.scan(lambda h, u: 0.7 * h + u * u, xs, axis=0)
    return np.sum(ys * w)

  with par.options(verify=True):
    gx, gh0 = par.grad(rnn_loss, argnum=(0, 1))(x, 0.25)
    gu = par.grad(rnn_loss_unseeded)(x)

  np.testing.assert_allclose(gx, _fd_grad(rnn_loss, x, 0.25, argnum=0), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(gh0, _fd_grad(rnn_loss, x, 0.25, argnum=1), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(gu, _fd_grad(rnn_loss_unseeded, x, argnum=0), rtol=1e-5, atol=1e-6)

  # Forward-mode JVP through axis scan with init
  dx = rng.standard_normal((4, 5))
  dh0 = 0.4
  with par.options(verify=True):
    val, dval = par.jvp(rnn_loss, (x, 0.25), (dx, dh0))
  eps = 1e-6
  dval_fd = (rnn_loss(x + eps * dx, 0.25 + eps * dh0) - rnn_loss(x - eps * dx, 0.25 - eps * dh0)) / (2 * eps)
  np.testing.assert_allclose(val, rnn_loss(x, 0.25), rtol=1e-12)
  np.testing.assert_allclose(dval, dval_fd, rtol=1e-5, atol=1e-6)


def test_scan_axis_multifield_structured_state_grad():
  """Differentiate through batched 2-field state recurrence along axis=1 w.r.t. x, h0, c0."""
  rng = np.random.default_rng(3)
  x = rng.standard_normal((3, 5))
  w_h = rng.standard_normal((3, 5))
  w_c = rng.standard_normal((3, 5))

  def step(state, u):
    h, c = state
    c_new = 0.8 * c + 0.2 * u
    h_new = np.tanh(0.5 * h + c_new)
    return (h_new, c_new)

  def loss(xs, h0, c0):
    hs, cs = par.scan(step, xs, init=(h0, c0), axis=1)
    return np.sum(hs * w_h + cs * w_c)

  with par.options(verify=True):
    gx, gh0, gc0 = par.grad(loss, argnum=(0, 1, 2))(x, 0.1, -0.3)

  np.testing.assert_allclose(gx, _fd_grad(loss, x, 0.1, -0.3, argnum=0), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(gh0, _fd_grad(loss, x, 0.1, -0.3, argnum=1), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(gc0, _fd_grad(loss, x, 0.1, -0.3, argnum=2), rtol=1e-5, atol=1e-6)


def test_scan_axis_3d_all_axes_and_single_parallel_launch():
  rng = np.random.default_rng(4)
  x3 = rng.standard_normal((2, 3, 4))
  w3 = rng.standard_normal((2, 3, 4))

  for ax in (0, 1, 2):

    def loss(a, _ax=ax):
      return np.sum(par.scan(lambda h, u: 0.5 * h + u, a, init=0.1, axis=_ax) * w3)

    with par.options(verify=True):
      g = par.grad(loss)(x3)
    np.testing.assert_allclose(g, _fd_grad(loss, x3), rtol=1e-5, atol=1e-6)

  # Verify the reverse single-axis scan hoists parallel[map] outside the sequential scan loop
  def loss_2d(a):
    return np.sum(par.scan(lambda h, u: 0.5 * h + u, a, init=0.0, axis=1) ** 2)

  g_jit = par.jit(lambda a: par.grad(loss_2d)(a))
  ir_txt = g_jit.specialize(np.ones((32, 16))).ir
  assert "parallel[map]" in ir_txt


def test_scan_axis_empty_shapes_grad():
  def loss(a):
    return np.sum(par.scan(lambda h, u: 0.5 * h + u, a, init=1.0, axis=1))

  with par.options(verify=True):
    g0 = par.grad(loss)(np.empty((0, 4), dtype=np.float64))
    g1 = par.grad(loss)(np.empty((3, 0), dtype=np.float64))
  assert g0.shape == (0, 4)
  assert g1.shape == (3, 0)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX compiler")
def test_scan_axis_grad_cuda_simulate(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(5)
  x = rng.standard_normal((4, 6))
  x[1, 2] = 0.0
  w = rng.standard_normal((4, 6))

  def loss_cp(a):
    return np.sum(np.cumprod(a, axis=1) * w)

  def loss_rnn(a):
    return np.sum(par.scan(lambda h, u: np.tanh(0.5 * h + u), a, init=0.2, axis=1) * w)

  with par.options(backend="cuda"):
    g_cp = par.grad(loss_cp)(x)
    g_rnn = par.grad(loss_rnn)(x)
  np.testing.assert_allclose(g_cp, _fd_grad(loss_cp, x), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(g_rnn, _fd_grad(loss_rnn, x), rtol=1e-5, atol=1e-6)


def test_closure_defaults_and_kwdefaults_cache_isolation_691():
  """Regression test for #691: closures sharing __code__ with different __defaults__
  or __kwdefaults__ must never collide on stale default values."""
  w = np.array([1.0, 2.0, 3.0, 4.0])

  @par.jit
  def apply_fn(fn, x):
    return fn(x)

  x = np.array([2.0, 3.0, 4.0, 5.0])
  outs = []
  for scale, bias in ((1.0, 0.0), (2.5, 10.0), (-0.5, 3.0)):

    def f(a, s=scale, *, b=bias):
      return np.sum((a * s + b) * w)

    outs.append(float(apply_fn(f, x)))
    np.testing.assert_allclose(outs[-1], float(np.sum((x * scale + bias) * w)), rtol=1e-12)
    np.testing.assert_allclose(par.grad(f)(x), scale * w, rtol=1e-12)

  # Runtime scalar defaults share a single compiled specialization (no extra recompilations).
  assert len(apply_fn.specializations) == 1

  # Static defaults (used as compile-time axis) specialize distinctly without stale hits.
  x2 = np.arange(6.0).reshape(2, 3)
  w2 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
  for ax in (0, 1):

    def g_fn(a, _ax=ax):
      return np.sum(np.cumsum(a, axis=_ax) * w2)

    np.testing.assert_allclose(par.grad(g_fn)(x2), _fd_grad(g_fn, x2), rtol=1e-5, atol=1e-6)
