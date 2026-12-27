"""Tests for #698: digamma & gamma/gammaln AD, np.convolve AD, par.map(scan) AD, and float-carry break/continue AD."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet import scipy as psp


def _fd_grad(fn, x, eps=1e-6):
  jf = par.jit(fn)
  fd = np.zeros_like(x, dtype=np.float64)
  for idx in np.ndindex(x.shape):
    xp = x.copy()
    xm = x.copy()
    xp[idx] += eps
    xm[idx] -= eps
    fd[idx] = (jf(xp) - jf(xm)) / (2.0 * eps)
  return fd


# ---------------------------------------------------------------------------
# 1. digamma + gamma / gammaln first- and second-order AD
# ---------------------------------------------------------------------------


def test_digamma_values_and_dtype():
  euler_gamma = 0.5772156649015329
  # Exact values: psi(1) = -gamma, psi(2) = 1 - gamma, psi(0.5) = -gamma - 2*ln(2),
  # psi(-0.5) = psi(1.5) = 2 - gamma - 2*ln(2)
  pts = np.array([0.5, 1.0, 2.0, -0.5, 10.0], dtype=np.float64)
  expected = np.array(
    [
      -euler_gamma - 2.0 * math.log(2.0),
      -euler_gamma,
      1.0 - euler_gamma,
      2.0 - euler_gamma - 2.0 * math.log(2.0),
      sum(1.0 / k for k in range(1, 10)) - euler_gamma,
    ],
    dtype=np.float64,
  )
  np.testing.assert_allclose(psp.special.digamma(pts), expected, rtol=1e-13, atol=1e-13)
  np.testing.assert_allclose(par.jit(psp.special.digamma)(pts), expected, rtol=1e-13, atol=1e-13)
  # Large x (no shift)
  x_big = np.array([100.0], dtype=np.float64)
  exp_big = sum(1.0 / k for k in range(1, 100)) - euler_gamma
  np.testing.assert_allclose(par.jit(psp.special.digamma)(x_big), [exp_big], rtol=1e-13, atol=1e-13)
  # Scalar float32 preservation
  s32 = psp.special.digamma(np.float32(2.0))
  assert np.asarray(s32).dtype == np.float32


def test_gamma_gammaln_digamma_vjp_jvp_and_second_order():
  x = np.array([0.4, 1.0, 2.5, 9.5], dtype=np.float64)
  dx = np.array([0.3, -0.5, 1.2, 0.7], dtype=np.float64)

  def f_gammaln(a):
    return np.sum(psp.special.gammaln(a))

  def f_gamma(a):
    return np.sum(psp.special.gamma(a))

  def f_digamma(a):
    return np.sum(psp.special.digamma(a))

  # VJP and JVP for gammaln, gamma, digamma
  for fn in (f_gammaln, f_gamma, f_digamma):
    g = par.grad(fn)(x)
    fd = _fd_grad(fn, x)
    np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-5)
    _, tan = par.jvp(fn, (x,), (dx,))
    np.testing.assert_allclose(tan, np.sum(g * dx), rtol=1e-6, atol=1e-7)

  # Second-order AD of gammaln = trigamma: psi_1(1) = pi^2/6, psi_1(0.5) = pi^2/2 (no NaN at integer x=1!)
  pts = np.array([0.5, 1.0, 2.0], dtype=np.float64)
  H = par.hessian(f_gammaln)(pts)
  expected_trigamma = np.array([math.pi**2 / 2.0, math.pi**2 / 6.0, math.pi**2 / 6.0 - 1.0], dtype=np.float64)
  np.testing.assert_allclose(np.diag(H), expected_trigamma, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(H - np.diag(np.diag(H)), 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. np.convolve AD (all modes, both operands, both length orderings, VJP + JVP)
# ---------------------------------------------------------------------------


def test_convolve_vjp_jvp_and_modes():
  a = np.array([3.0, -1.0, 2.0, 0.5, 4.0], dtype=np.float64)
  k = np.array([0.2, 0.5, 0.3], dtype=np.float64)

  def f_full(x, y):
    return np.sum(np.convolve(x, y, mode="full") ** 2)

  def f_same(x, y):
    return np.sum(np.convolve(x, y, mode="same") ** 2)

  def f_valid(x, y):
    return np.sum(np.convolve(x, y, mode="valid") ** 2)

  for fn in (f_full, f_same, f_valid):
    # len(a) > len(k)
    ga, gk = par.grad(fn, argnum=(0, 1))(a, k)
    np.testing.assert_allclose(ga, _fd_grad(lambda x: fn(x, k), a), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(gk, _fd_grad(lambda y: fn(a, y), k), rtol=1e-4, atol=1e-5)
    # len(k) < len(a) swapped argument order
    gk2, ga2 = par.grad(fn, argnum=(0, 1))(k, a)
    np.testing.assert_allclose(gk2, gk, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ga2, ga, rtol=1e-10, atol=1e-10)
    # JVP parity
    da = np.ones_like(a)
    dk = np.ones_like(k)
    _, tan = par.jvp(fn, (a, k), (da, dk))
    np.testing.assert_allclose(tan, np.sum(ga * da) + np.sum(gk * dk), rtol=1e-9, atol=1e-9)

  # Integer convolution parity
  ai = np.array([1, 2, 3, 4], dtype=np.int64)
  ki = np.array([5, 6], dtype=np.int64)
  np.testing.assert_array_equal(par.jit(lambda x, y: np.convolve(x, y, mode="full"))(ai, ki), np.convolve(ai, ki))


# ---------------------------------------------------------------------------
# 3. par.map over scan / cumsum / sort / solve AD
# ---------------------------------------------------------------------------


def test_map_over_scan_cumsum_and_sort_ad():
  rng = np.random.default_rng(23)
  M = rng.normal(size=(5, 8))
  dM = rng.normal(size=(5, 8))

  def f_map_scan(x):
    return np.sum(par.map(lambda row: par.scan(lambda a, b: 0.9 * a + b, row), x) ** 2)

  def f_map_cumsum(x):
    return np.sum(par.map(lambda row: np.cumsum(row), x) ** 2)

  def f_map_sort(x):
    w = np.arange(1.0, 9.0)
    return np.sum(par.map(lambda row: np.sort(row) * w, x))

  def f_map_custom_scan(x):
    # General non-linear user-defined scan combiner inside par.map
    return np.sum(par.map(lambda row: par.scan(lambda a, b: np.tanh(0.5 * a + b), row, init=0.1), x) ** 2)

  for fn in (f_map_scan, f_map_cumsum, f_map_sort, f_map_custom_scan):
    g = par.grad(fn)(M)
    fd = _fd_grad(fn, M)
    np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-5)
    _, tan = par.jvp(fn, (M,), (dM,))
    np.testing.assert_allclose(tan, np.sum(g * dM), rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. Float-carry for/while loops with break and continue AD
# ---------------------------------------------------------------------------


def test_for_and_while_break_continue_float_carry_ad():
  def f_for_break(x):
    s = 0.0
    for i in range(len(x)):
      if x[i] < 0.0:
        break
      s = s + x[i] * x[i]
    return s

  def f_for_continue(x):
    s = 0.0
    for i in range(len(x)):
      if x[i] < 0.0:
        continue
      s = s + x[i] * x[i] * (i + 1.0)
    return s

  def f_while_continue_and_break(x):
    s = 0.0
    i = 0
    while i < len(x):
      v = x[i]
      i = i + 1
      if v < 0.0:
        continue
      if v > 4.0:
        break
      s = s + v * v
    return s

  x = np.array([1.0, 2.0, -1.0, 3.0, 5.0, 2.0], dtype=np.float64)
  dx = np.array([0.5, -1.0, 0.2, 0.7, -0.3, 1.1], dtype=np.float64)

  g_b = par.grad(f_for_break)(x)
  np.testing.assert_allclose(g_b, [2.0, 4.0, 0.0, 0.0, 0.0, 0.0], rtol=1e-10)
  _, tan_b = par.jvp(f_for_break, (x,), (dx,))
  np.testing.assert_allclose(tan_b, np.sum(g_b * dx), rtol=1e-10)

  g_c = par.grad(f_for_continue)(x)
  # i=0: 2*1*1=2, i=1: 2*2*2=8, i=2: skipped, i=3: 2*3*4=24, i=4: 2*5*5=50, i=5: 2*2*6=24
  np.testing.assert_allclose(g_c, [2.0, 8.0, 0.0, 24.0, 50.0, 24.0], rtol=1e-10)
  _, tan_c = par.jvp(f_for_continue, (x,), (dx,))
  np.testing.assert_allclose(tan_c, np.sum(g_c * dx), rtol=1e-10)

  g_wc = par.grad(f_while_continue_and_break)(x)
  # i=0(1)->+1, i=1(2)->+4, i=2(-1)->continue, i=3(3)->+9, i=4(5>4)->break
  np.testing.assert_allclose(g_wc, [2.0, 4.0, 0.0, 6.0, 0.0, 0.0], rtol=1e-10)
  _, tan_wc = par.jvp(f_while_continue_and_break, (x,), (dx,))
  np.testing.assert_allclose(tan_wc, np.sum(g_wc * dx), rtol=1e-10)

  def f_for_early_return(a):
    acc = 0.0
    for i in range(len(a)):
      if a[i] < 0.0:
        return acc + 3.0 * a[i]
      acc = acc + a[i] * a[i]
    return acc

  g_ret = par.grad(f_for_early_return)(x)
  # i=0(1)->+1, i=1(2)->+4, i=2(-1<0)->early return acc + 3*x[2]
  np.testing.assert_allclose(g_ret, [2.0, 4.0, 3.0, 0.0, 0.0, 0.0], rtol=1e-10)
  val_ret, tan_ret = par.jvp(f_for_early_return, (x,), (dx,))
  np.testing.assert_allclose(val_ret, 1.0 + 4.0 - 3.0, rtol=1e-10)
  np.testing.assert_allclose(tan_ret, np.sum(g_ret * dx), rtol=1e-10)


def test_local_if_branch_local_index_grad():
  """Local ssa.If inside Map/Reduce whose branch computes a local gather index differentiates cleanly."""

  def f(x):
    n = len(x)
    return np.sum(par.imap(lambda i: x[i + 1] * (i + 1.0) if i + 1 < n else 0.0, n))

  x = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
  g = par.grad(f)(x)
  np.testing.assert_allclose(g, [0.0, 1.0, 2.0, 3.0, 4.0], rtol=1e-10)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator runs on POSIX")
def test_cuda_sim_gamma_convolve_map_scan_break_ad(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  x = np.array([0.6, 1.5, 2.8, 4.2], dtype=np.float64)
  k = np.array([0.2, 0.5, 0.3], dtype=np.float64)
  M = np.arange(1.0, 13.0, dtype=np.float64).reshape(3, 4) * 0.25

  def f_gl(a):
    return np.sum(psp.special.gammaln(a))

  def f_cv(a):
    return np.sum(np.convolve(a, k, mode="same") ** 2)

  def f_ms(m):
    return np.sum(par.map(lambda row: par.scan(lambda acc, v: 0.8 * acc + v, row), m) ** 2)

  for fn, inp in ((f_gl, x), (f_cv, x), (f_ms, M)):
    g_cpu = par.grad(fn)(inp)
    with par.options(backend="cuda"):
      g_gpu = par.grad(fn)(inp)
    np.testing.assert_allclose(g_gpu, g_cpu, rtol=1e-6, atol=1e-6)
