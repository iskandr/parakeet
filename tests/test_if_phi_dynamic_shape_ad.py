"""Tests for #697: dynamic-shape and view-strided tensor Phis in ssa.If (VJP, JVP, higher-order, CUDA-sim)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par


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


def test_if_branch_transpose_vjp_jvp_and_offset_view():
  def f(x, flag):
    if flag:
      y = x.T
    else:
      y = x
    w = np.arange(1.0, 17.0).reshape(4, 4)
    return np.sum(y * w)

  x = np.arange(1.0, 17.0).reshape(4, 4)
  w = np.arange(1.0, 17.0).reshape(4, 4)
  gf = par.grad(f, argnum=0)
  np.testing.assert_allclose(gf(x, True), w.T, rtol=1e-10)
  np.testing.assert_allclose(gf(x, False), w, rtol=1e-10)

  # Non-zero offset input view
  big = np.arange(1.0, 37.0).reshape(6, 6)
  x_view = big[1:5, 1:5]
  np.testing.assert_allclose(gf(x_view, True), w.T, rtol=1e-10)
  np.testing.assert_allclose(gf(x_view, False), w, rtol=1e-10)

  # Dynamic bool JVP
  dx = np.arange(0.5, 8.5, 0.5).reshape(4, 4)
  val_t, tan_t = par.jvp(f, (x, True), (dx, False))
  val_f, tan_f = par.jvp(f, (x, False), (dx, False))
  np.testing.assert_allclose(val_t, np.sum(x.T * w), rtol=1e-10)
  np.testing.assert_allclose(tan_t, np.sum(dx.T * w), rtol=1e-10)
  np.testing.assert_allclose(val_f, np.sum(x * w), rtol=1e-10)
  np.testing.assert_allclose(tan_f, np.sum(dx * w), rtol=1e-10)


def test_if_branch_nonsquare_transpose_vjp_and_jvp():
  def f(x, flag):
    if flag:
      y = x.T
    else:
      y = x
    return np.sum(y * y * 0.5 + np.sin(y))

  rng = np.random.default_rng(7)
  x = rng.normal(size=(3, 5))
  dx = rng.normal(size=(3, 5))
  expected_grad = x + np.cos(x)
  gf = par.grad(f, argnum=0)
  np.testing.assert_allclose(gf(x, True), expected_grad, rtol=1e-10)
  np.testing.assert_allclose(gf(x, False), expected_grad, rtol=1e-10)
  _, tan_t = par.jvp(f, (x, True), (dx, False))
  _, tan_f = par.jvp(f, (x, False), (dx, False))
  np.testing.assert_allclose(tan_t, np.sum(expected_grad * dx), rtol=1e-10)
  np.testing.assert_allclose(tan_f, np.sum(expected_grad * dx), rtol=1e-10)


def test_if_branch_dynamic_slices_and_different_lengths():
  def f_slice(x, flag):
    if flag:
      y = x[:4]
    else:
      y = x[2:6]
    return np.sum(y * y)

  def f_dyn_alloc(x, flag):
    if flag:
      y = x[: len(x) // 2] * 2.0
    else:
      y = x[len(x) // 2 :] * 3.0
    return np.sum(y)

  def f_diff_len(x, flag):
    if flag:
      y = x[:3] * 2.0
    else:
      y = x[:5] * 3.0
    return np.sum(y)

  def f_const_branch(x, flag):
    if flag:
      y = np.zeros(3, dtype=x.dtype)
    else:
      y = x[:5] * 3.0
    return np.sum(y * y)

  x8 = np.arange(1.0, 9.0)
  x10 = np.arange(1.0, 11.0)

  gf_s = par.grad(f_slice, argnum=0)
  exp_st = np.zeros_like(x8)
  exp_st[:4] = 2.0 * x8[:4]
  exp_sf = np.zeros_like(x8)
  exp_sf[2:6] = 2.0 * x8[2:6]
  np.testing.assert_allclose(gf_s(x8, True), exp_st)
  np.testing.assert_allclose(gf_s(x8, False), exp_sf)

  gf_d = par.grad(f_dyn_alloc, argnum=0)
  np.testing.assert_allclose(gf_d(x10, True), np.array([2] * 5 + [0] * 5, dtype=float))
  np.testing.assert_allclose(gf_d(x10, False), np.array([0] * 5 + [3] * 5, dtype=float))

  gf_l = par.grad(f_diff_len, argnum=0)
  np.testing.assert_allclose(gf_l(x8, True), np.array([2, 2, 2, 0, 0, 0, 0, 0], dtype=float))
  np.testing.assert_allclose(gf_l(x8, False), np.array([3, 3, 3, 3, 3, 0, 0, 0], dtype=float))

  # Constant branch vs dynamic-length branch: both VJP and JVP
  gf_c = par.grad(f_const_branch, argnum=0)
  np.testing.assert_allclose(gf_c(x8, True), np.zeros_like(x8))
  exp_cf = np.zeros_like(x8)
  exp_cf[:5] = 18.0 * x8[:5]
  np.testing.assert_allclose(gf_c(x8, False), exp_cf)
  dx8 = np.ones_like(x8)
  _, tan_ct = par.jvp(f_const_branch, (x8, True), (dx8, False))
  _, tan_cf = par.jvp(f_const_branch, (x8, False), (dx8, False))
  np.testing.assert_allclose(tan_ct, 0.0)
  np.testing.assert_allclose(tan_cf, np.sum(exp_cf))


def test_nested_if_inside_for_with_reversed_view():
  def f(x, flag):
    acc = x
    for _ in range(4):
      if flag:
        acc = acc * 0.5 + x[::-1]
      else:
        acc = acc * 0.5 + x
    return np.sum(acc * np.arange(1.0, 7.0))

  x = np.arange(1.0, 7.0)
  gf = par.grad(f, argnum=0)
  np.testing.assert_allclose(gf(x, True), _fd_grad(lambda a: f(a, True), x), rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(gf(x, False), _fd_grad(lambda a: f(a, False), x), rtol=1e-5, atol=1e-6)


def test_higher_order_hvp_through_dynamic_shape_if():
  def f(x, flag):
    if flag:
      y = x[:3]
    else:
      y = x[1:5]
    return np.sum(y * y * y)

  x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  v = np.array([0.5, -1.0, 2.0, 0.25, -0.5, 1.0])
  # HVP of sum(y^3) is 6 * y * v on the active slice (both static and dynamic flag)
  hv_t = par.hvp(lambda a: f(a, True), x, v)
  hv_f = par.hvp(lambda a: f(a, False), x, v)
  exp_t = np.zeros_like(x)
  exp_t[:3] = 6.0 * x[:3] * v[:3]
  exp_f = np.zeros_like(x)
  exp_f[1:5] = 6.0 * x[1:5] * v[1:5]
  np.testing.assert_allclose(hv_t, exp_t, rtol=1e-9)
  np.testing.assert_allclose(hv_f, exp_f, rtol=1e-9)

  # Dynamic bool second-order JVP-of-VJP
  g_fn = par.grad(f, argnum=0)
  _, dhv_t = par.jvp(g_fn, (x, True), (v, False))
  _, dhv_f = par.jvp(g_fn, (x, False), (v, False))
  np.testing.assert_allclose(dhv_t, exp_t, rtol=1e-9)
  np.testing.assert_allclose(dhv_f, exp_f, rtol=1e-9)


def test_if_elif_else_three_way_dynamic_lengths_and_direct_return():
  def f_three(x, mode):
    if mode == 0:
      y = x[:2] * 2.0
    elif mode == 1:
      y = x[1:5] * 3.0
    else:
      y = x[2:] * 4.0
    z = y * y + 1.0
    return np.sum(z)

  x = np.arange(1.0, 8.0)
  gf = par.grad(f_three, argnum=0)
  for m, fn_ref in (
    (0, lambda a: f_three(a, 0)),
    (1, lambda a: f_three(a, 1)),
    (2, lambda a: f_three(a, 2)),
  ):
    np.testing.assert_allclose(gf(x, m), _fd_grad(fn_ref, x), rtol=1e-5, atol=1e-6)

  @par.jit
  def f_ret(x, flag):
    if flag:
      y = x[:3] * 2.0
    else:
      y = x[2:7] * 3.0
    return y

  np.testing.assert_allclose(f_ret(x, True), x[:3] * 2.0)
  np.testing.assert_allclose(f_ret(x, False), x[2:7] * 3.0)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator runs on POSIX")
def test_cuda_sim_if_dynamic_shape_ad(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  def f(x, flag):
    if flag:
      y = x[:3] * 2.0
    else:
      y = x[:5] * 3.0
    return np.sum(y * y)

  x = np.arange(1.0, 9.0)
  for fl in (True, False):
    g_cpu = par.grad(f, argnum=0)(x, fl)
    with par.options(backend="cuda"):
      g_gpu = par.grad(f, argnum=0)(x, fl)
    np.testing.assert_allclose(g_gpu, g_cpu, rtol=1e-6, atol=1e-6)
