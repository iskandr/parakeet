"""5-Op SSA Autodiff Verification & Numerical Parity Test Suite.

Exercises the unified 5-op SSA AD engine with ``verify=True`` and validates
every gradient, JVP, VJP, and HVP numerically against analytical formulas or
central finite differences across:
  * All Codex `#301` Criterion 2 required cases:
      1. Aliased & strided views (``X[::2, ::-1]``, transposed/reshaped/sliced
         views, ``grad(f, (0, 1))(X, X)``)
      2. Repeated-index scatter (``np.add.at``, ``par.scatter_add``,
         ``ignore_oob=True``, fancy gather)
      3. Custom derivative rules (``@custom_vjp``, ``@custom_jvp``,
         ``@vjp_for``, ``@jvp_for``)
      4. Multi-output wavefront recurrence with unused singular ``sqrt(0.0)``
         field, runtime-zero VJP cotangent ``(1.0, 0.0)``, empty domain
         ``(3, 0, 5)``, negative normal, and legacy banded 2D wavefront
  * ``stop_gradient``, ``checkpoint``, ``If``, ``ForRange``, ``While``
  * ``par.grad``, ``par.value_and_grad``, ``par.vjp``, ``par.jvp``, ``par.hvp``
  * Higher-order ``grad(grad(f))``, ``mlp_loss``, and FlashAttention
    ``causal_attn`` (verifying zero ``O(T^2)`` intermediate allocation!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pytest

import parakeet as par
from parakeet.ssa import ad_stats, reset_ad_stats
from parakeet.syntax import ir

# ---------------------------------------------------------------------------
# Differential Oracle Helpers
# ---------------------------------------------------------------------------


def _assert_tree_allclose(a, b, *, rtol=1e-5, atol=1e-6):
  if isinstance(a, tuple) and isinstance(b, tuple):
    assert len(a) == len(b)
    for x, y in zip(a, b):
      _assert_tree_allclose(x, y, rtol=rtol, atol=atol)
    return
  if isinstance(a, par.RaggedArray) and isinstance(b, par.RaggedArray):
    np.testing.assert_allclose(a.values, b.values, rtol=rtol, atol=atol)
    np.testing.assert_array_equal(a.offsets, b.offsets)
    return
  np.testing.assert_allclose(a, b, rtol=rtol, atol=atol)


def _run_verified_ssa_ad(call_fn, *, expect_compile=True):
  """Run `call_fn()` under the unified 5-op SSA AD engine with `verify=True`,
  asserting SSA elaboration occurred when `expect_compile=True`."""
  reset_ad_stats()
  with par.options(verify=True):
    ssa_out = call_fn()
  snap = ad_stats.snapshot()
  if expect_compile:
    assert snap["ssa_calls"] >= 1, f"Expected SSA AD to handle call, got stats={snap}"
    assert snap["last_engine"] == "ssa", f"Expected SSA engine, got stats={snap}"
  return ssa_out


def _fd_grad(fn, *args, argnum=0, eps=1e-5):
  args_l = list(args)
  x = args_l[argnum]
  if np.isscalar(x):
    a1, a2 = list(args_l), list(args_l)
    a1[argnum] = x + eps
    a2[argnum] = x - eps
    return (fn(*a1) - fn(*a2)) / (2 * eps)
  x_arr = np.asarray(x, dtype=np.float64)
  g = np.zeros_like(x_arr)
  for idx in np.ndindex(x_arr.shape):
    xp, xm = x_arr.copy(), x_arr.copy()
    xp[idx] += eps
    xm[idx] -= eps
    a1, a2 = list(args_l), list(args_l)
    a1[argnum], a2[argnum] = xp, xm
    g[idx] = (fn(*a1) - fn(*a2)) / (2 * eps)
  return g


# ---------------------------------------------------------------------------
# 1. Codex #301 C2.1: Aliased & Strided Views
# ---------------------------------------------------------------------------


def _strided_view_inner_loss(x):
  v = x[::2, ::-1]
  return np.sum(v * v + np.sin(v))


def _strided_reshape_transpose_loss(x):
  y = x[:, 1:7].reshape((x.shape[0], 2, 3)).transpose((1, 0, 2))
  return np.sum(y * y * 0.5 + y)


def _strided_input_loss(x):
  return np.sum(x * x * 1.5 - np.cos(x))


def _aliased_pair_loss(a, b):
  return np.sum(a * b * b + np.sin(a) * b)


def test_c2_strided_and_negative_stride_views():
  rng = np.random.default_rng(101)
  x = rng.normal(size=(6, 7))
  v = rng.normal(size=(6, 7))

  # Inner strided + negative stride view: grad, jvp, hvp
  g1 = _run_verified_ssa_ad(lambda: par.grad(_strided_view_inner_loss)(x))
  np.testing.assert_allclose(g1, _fd_grad(_strided_view_inner_loss, x), rtol=1e-4, atol=1e-5)
  p1, t1 = _run_verified_ssa_ad(lambda: par.jvp(_strided_view_inner_loss, (x,), (v,)))
  np.testing.assert_allclose(p1, _strided_view_inner_loss(x), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(t1, float(np.sum(g1 * v)), rtol=1e-10, atol=1e-10)
  h1 = _run_verified_ssa_ad(lambda: par.hvp(_strided_view_inner_loss, x, v))
  h1_ref = np.zeros_like(x)
  h1_ref[::2, ::-1] = (2.0 - np.sin(x[::2, ::-1])) * v[::2, ::-1]
  np.testing.assert_allclose(h1, h1_ref, rtol=1e-10, atol=1e-10)

  # Reshape + transpose of strided slice
  x2 = np.arange(35.0, dtype=np.float64).reshape(5, 7) / 10.0
  g2 = _run_verified_ssa_ad(lambda: par.grad(_strided_reshape_transpose_loss)(x2))
  np.testing.assert_allclose(g2, _fd_grad(_strided_reshape_transpose_loss, x2), rtol=1e-4, atol=1e-5)

  # Non-contiguous negative-stride view passed directly as input argument!
  x_view = x[::2, ::-1]
  v_view = v[::2, ::-1]
  gv = _run_verified_ssa_ad(lambda: par.grad(_strided_input_loss)(x_view))
  expected_gv = 3.0 * x_view + np.sin(x_view)
  np.testing.assert_allclose(gv, expected_gv, rtol=1e-5, atol=1e-6)
  pv, tv = _run_verified_ssa_ad(lambda: par.jvp(_strided_input_loss, (x_view,), (v_view,)))
  np.testing.assert_allclose(pv, _strided_input_loss(x_view), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(tv, float(np.sum(expected_gv * v_view)), rtol=1e-10, atol=1e-10)
  hv = _run_verified_ssa_ad(lambda: par.hvp(_strided_input_loss, x_view, v_view))
  np.testing.assert_allclose(hv, (3.0 + np.cos(x_view)) * v_view, rtol=1e-10, atol=1e-10)


def test_c2_aliased_arguments_grad_and_hvp():
  rng = np.random.default_rng(102)
  x = rng.normal(size=(4, 5))
  v1 = rng.normal(size=(4, 5))
  v2 = rng.normal(size=(4, 5))

  val, (g0, g1) = _run_verified_ssa_ad(lambda: par.value_and_grad(_aliased_pair_loss, (0, 1))(x, x))
  np.testing.assert_allclose(val, _aliased_pair_loss(x, x))
  np.testing.assert_allclose(g0, x * x + np.cos(x) * x, rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(g1, 2.0 * x * x + np.sin(x), rtol=1e-5, atol=1e-6)

  h0, h1 = _run_verified_ssa_ad(lambda: par.hvp(_aliased_pair_loss, (x, x), (v1, v2)))
  h0_ref = (-np.sin(x) * x) * v1 + (2.0 * x + np.cos(x)) * v2
  h1_ref = (2.0 * x + np.cos(x)) * v1 + (2.0 * x) * v2
  np.testing.assert_allclose(h0, h0_ref, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(h1, h1_ref, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 2. Codex #301 C2.2: Repeated-Index Scatter & Fancy Gather
# ---------------------------------------------------------------------------


def _add_at_loss(vals, idx):
  out = np.zeros(4, dtype=np.float64)
  np.add.at(out, idx, vals * vals)
  return np.sum(out * np.array([1.0, 2.0, 3.0, 4.0]))


def _scatter_add_masked_loss(vals, idx, mask):
  out = par.scatter_add(4, idx, vals * 2.5, where=mask)
  return np.sum(out * out)


def _fancy_gather_loss(table, idx):
  gathered = table[idx]
  return np.sum(gathered * gathered * 0.5 + gathered)


def test_c2_repeated_index_scatter_and_gather():
  vals = np.array([1.2, -0.5, 2.0, 0.7, -1.3, 0.9], dtype=np.float64)
  idx = np.array([1, 3, 1, 0, 3, 1], dtype=np.int64)
  v_vals = np.array([0.3, -0.4, 0.5, 0.2, -0.1, 0.6], dtype=np.float64)

  g_at = _run_verified_ssa_ad(lambda: par.grad(_add_at_loss, 0)(vals, idx))
  np.testing.assert_allclose(g_at, _fd_grad(_add_at_loss, vals, idx, argnum=0), rtol=1e-4, atol=1e-5)
  p_at, t_at = _run_verified_ssa_ad(lambda: par.jvp(_add_at_loss, (vals, idx), (v_vals, idx)))
  np.testing.assert_allclose(p_at, _add_at_loss(vals, idx), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(t_at, float(np.sum(g_at * v_vals)), rtol=1e-10, atol=1e-10)

  mask = np.array([True, False, True, False, True, True], dtype=np.bool_)

  def _scatter_add_masked_ref(vs, ix, msk):
    out = np.zeros(4, dtype=np.float64)
    np.add.at(out, ix[msk], vs[msk] * 2.5)
    return float(np.sum(out * out))

  g_masked = _run_verified_ssa_ad(lambda: par.grad(_scatter_add_masked_loss, 0)(vals, idx, mask))
  assert g_masked[1] == 0.0 and g_masked[3] == 0.0
  np.testing.assert_allclose(
    g_masked, _fd_grad(_scatter_add_masked_ref, vals, idx, mask, argnum=0), rtol=1e-5, atol=1e-6
  )
  p_m, t_m = _run_verified_ssa_ad(lambda: par.jvp(_scatter_add_masked_loss, (vals, idx, mask), (v_vals, idx, mask)))
  np.testing.assert_allclose(p_m, _scatter_add_masked_ref(vals, idx, mask), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(t_m, float(np.sum(g_masked * v_vals)), rtol=1e-10, atol=1e-10)

  table = np.array([0.5, -1.2, 2.3, 0.8], dtype=np.float64)
  v_tab = np.array([0.1, 0.2, -0.3, 0.4], dtype=np.float64)
  g_tab = _run_verified_ssa_ad(lambda: par.grad(_fancy_gather_loss, 0)(table, idx))
  np.testing.assert_allclose(g_tab, _fd_grad(_fancy_gather_loss, table, idx, argnum=0), rtol=1e-4, atol=1e-5)
  p_tab, t_tab = _run_verified_ssa_ad(lambda: par.jvp(_fancy_gather_loss, (table, idx), (v_tab, idx)))
  np.testing.assert_allclose(p_tab, _fancy_gather_loss(table, idx), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(t_tab, float(np.sum(g_tab * v_tab)), rtol=1e-10, atol=1e-10)
  h_tab = _run_verified_ssa_ad(lambda: par.hvp(_fancy_gather_loss, (table, idx), (v_tab, idx), argnum=0))
  np.testing.assert_allclose(h_tab, np.bincount(idx, minlength=len(table)) * v_tab, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 3. Codex #301 C2.3: Custom Derivative Rules
# ---------------------------------------------------------------------------


@par.custom_vjp
def _custom_scaled_sq(x, c):
  return c * x * x


_custom_scaled_sq.defvjp(
  lambda x, c: (c * x * x, (x, c)),
  lambda res, g: (g * 3.0 * res[1] * res[0], np.sum(g * res[0] * res[0])),
)


@par.custom_jvp
def _custom_cube_jvp(x):
  return x * x * x


_custom_cube_jvp.defjvp(lambda primals, tangents: (primals[0] ** 3, 5.0 * primals[0] * primals[0] * tangents[0]))


def _vjp_for_target(x):
  return x * x + 1.0


@par.vjp_for(_vjp_for_target)
def _vjp_for_rule(x):
  y = x * x + 1.0
  return y, lambda g: g * (4.0 * x)


def _jvp_for_target(x):
  return np.sin(x)


@par.jvp_for(_jvp_for_target)
def _jvp_for_rule(x, dx):
  return np.sin(x), 7.0 * np.cos(x) * dx


def _loss_custom_vjp(x, c):
  return np.sum(_custom_scaled_sq(x, c))


def _loss_vjp_for(x):
  return np.sum(_vjp_for_target(x))


def _fn_custom_jvp(x):
  return np.sum(_custom_cube_jvp(x))


def _fn_jvp_for(x):
  return np.sum(_jvp_for_target(x))


def test_c2_custom_vjp_jvp_and_decorators():
  x = np.array([1.0, -2.0, 3.0], dtype=np.float64)
  dx = np.array([0.5, 0.25, -0.75], dtype=np.float64)
  c = 2.5

  # @custom_vjp (verifying custom 3x multiplier fired)
  gx, gc = _run_verified_ssa_ad(lambda: par.grad(_loss_custom_vjp, (0, 1))(x, c))
  np.testing.assert_allclose(gx, 3.0 * c * x)
  assert np.isclose(gc, np.sum(x * x))

  # @vjp_for (closure pullback, verifying 4x multiplier fired!)
  gvf = _run_verified_ssa_ad(lambda: par.grad(_loss_vjp_for)(x))
  np.testing.assert_allclose(gvf, 4.0 * x)

  # @custom_jvp (verifying 5x multiplier fired!)
  p1, t1 = _run_verified_ssa_ad(lambda: par.jvp(_fn_custom_jvp, (x,), (dx,)))
  np.testing.assert_allclose(p1, float(np.sum(x**3)))
  np.testing.assert_allclose(t1, np.sum(5.0 * x * x * dx))

  # @jvp_for (verifying 7x multiplier fired!)
  p2, t2 = _run_verified_ssa_ad(lambda: par.jvp(_fn_jvp_for, (x,), (dx,)))
  np.testing.assert_allclose(p2, float(np.sum(np.sin(x))))
  np.testing.assert_allclose(t2, np.sum(7.0 * np.cos(x) * dx))


# ---------------------------------------------------------------------------
# 4. Codex #301 C2.4: Multi-Output Wavefront with Unused Singular Field & Edge Cases
# ---------------------------------------------------------------------------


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


def _wf_nonlinear_pair(grid, bias):
  def step(prev, coord):
    a, b = prev
    u = grid[coord] + 0.25 * a[0] + 0.125 * b[1]
    v = a[1] - 0.25 * b[0]
    if grid[coord] > 0.0:
      u = np.tanh(u + v)
    return (u, v + 0.5 * u)

  return par.wavefront(step, grid.shape, (bias, bias * 2.0), offsets=((1, 0, 0), (0, 1, 1)))


def _wf_reverse_axis(x):
  def step(p, coord):
    return x[coord] + 0.25 * p[0] + 0.125 * p[1]

  return par.wavefront(step, x.shape, 0.0, offsets=((0, -1, 0, 0), (1, 0, 0, 1)), normal=(0, -2, 0, 3))


def _wf_legacy_2d(x, t0, l0, c0):
  def step(top, left, diag, i, j):
    return x[i, j] + 0.3 * top + 0.2 * left + 0.1 * diag

  return par.wavefront(step, x.shape, t0, l0, init_corner=c0, band=2)


def test_c2_wavefront_singular_unused_empty_negative_normal_and_legacy():
  rng = np.random.default_rng(104)

  # Statically unused sqrt(0.0) field -> finite and matches central FD!
  grid = rng.normal(size=(4, 5, 5))
  val, (dg, db) = _run_verified_ssa_ad(lambda: par.value_and_grad(_wf_unused_sqrt_zero, (0, 1))(grid, 0.3))
  assert np.all(np.isfinite(dg)) and np.isfinite(db)
  wf_u_jit = par.jit(_wf_unused_sqrt_zero)
  np.testing.assert_allclose(val, wf_u_jit(grid, 0.3), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(dg, _fd_grad(wf_u_jit, grid, 0.3, argnum=0), rtol=1e-4, atol=1e-5)
  np.testing.assert_allclose(db, _fd_grad(wf_u_jit, grid, 0.3, argnum=1), rtol=1e-4, atol=1e-5)

  # Runtime-zero cotangent (1.0, 0.0) via par.vjp -> finite and matches central FD of first output!
  g2 = rng.normal(size=(5, 6))

  def _run_vjp_zero():
    _, pb = par.vjp(_wf_unused_sqrt_zero_pair, g2, 0.3)
    return pb((1.0, 0.0))

  dx2, db2 = _run_verified_ssa_ad(_run_vjp_zero)
  assert np.all(np.isfinite(dx2)) and np.isfinite(db2)
  wf_p_jit = par.jit(_wf_unused_sqrt_zero_pair)
  wf_p_first = lambda arr, b: float(wf_p_jit(arr, b)[0])
  np.testing.assert_allclose(dx2, _fd_grad(wf_p_first, g2, 0.3, argnum=0), rtol=1e-4, atol=1e-5)
  np.testing.assert_allclose(db2, _fd_grad(wf_p_first, g2, 0.3, argnum=1), rtol=1e-4, atol=1e-5)

  # Empty domain (3, 0, 5) -> cotangents propagate cleanly to initial!
  g_empty = rng.normal(size=(3, 0, 5))

  def _run_empty_vjp():
    _, pb = par.vjp(_wf_nonlinear_pair, g_empty, 0.3)
    return pb((0.7, -0.4))

  _, db_empty = _run_verified_ssa_ad(_run_empty_vjp)
  assert np.isclose(db_empty, 0.7 * 1.0 - 0.4 * 2.0)

  # 4D negative normal
  x4 = rng.normal(size=(3, 5, 2, 3))
  g4 = _run_verified_ssa_ad(lambda: par.grad(_wf_reverse_axis)(x4))
  wf_rev_jit = par.jit(_wf_reverse_axis)
  np.testing.assert_allclose(g4, _fd_grad(wf_rev_jit, x4, argnum=0), rtol=1e-4, atol=1e-5)

  # Legacy banded 2D wavefront with distinct top/left/corner boundaries
  xb = rng.normal(size=(6, 6))
  val_b, (g_xb, g_t0, g_l0, g_c0) = _run_verified_ssa_ad(
    lambda: par.value_and_grad(_wf_legacy_2d, (0, 1, 2, 3))(xb, 0.5, -0.3, 0.7)
  )
  wf_leg_jit = par.jit(_wf_legacy_2d)
  np.testing.assert_allclose(val_b, wf_leg_jit(xb, 0.5, -0.3, 0.7), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(g_xb, _fd_grad(wf_leg_jit, xb, 0.5, -0.3, 0.7, argnum=0), rtol=1e-4, atol=1e-5)
  np.testing.assert_allclose(g_t0, _fd_grad(wf_leg_jit, xb, 0.5, -0.3, 0.7, argnum=1), rtol=1e-4, atol=1e-5)
  np.testing.assert_allclose(g_l0, _fd_grad(wf_leg_jit, xb, 0.5, -0.3, 0.7, argnum=2), rtol=1e-4, atol=1e-5)
  np.testing.assert_allclose(g_c0, _fd_grad(wf_leg_jit, xb, 0.5, -0.3, 0.7, argnum=3), rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. StopGrad, Checkpoint, Control Flow (If, ForRange, While), Higher-Order AD
# ---------------------------------------------------------------------------


def _ste_loss(x):
  y = x + par.stop_gradient(np.round(x) - x)
  return np.sum(y * y)


def _sg_second_order_inner(x):
  return x * par.stop_gradient(x)


def _sg_second_order_outer(x):
  return par.grad(_sg_second_order_inner)(x)


@par.checkpoint
def _ckpt_mlp_block(h, w):
  return h + np.tanh(h @ w) * 0.25


def _ckpt_loss(x, w1, w2):
  h = _ckpt_mlp_block(x, w1)
  h = _ckpt_mlp_block(h, w2)
  return np.sum(h * h)


def _branch_array_loss(x, flag):
  if flag:
    y = x * x * 2.0
  else:
    y = np.sin(x)
  return np.sum(y)


def _for_iir_loss(a, b, s0):
  s = s0
  for t in range(a.shape[0]):
    s = a[t] * s + b[t]
  return s * s


def _for_rollout_loss(h0, W, n_steps):
  h = h0
  for _ in range(n_steps):
    h = h + 0.05 * np.tanh(h @ W)
  return np.sum(h * h)


def _while_newton_sqrt(x):
  y = x * 0.5 + 0.5
  i = 0
  while np.abs(y * y - x) > 1e-10 and i < 100:
    y = 0.5 * (y + x / y)
    i = i + 1
  return y


def _while_stride_doubling(w, limit):
  s = np.sum(w)
  i = 0
  while i < limit:
    s = s * 1.01 + 0.5
    i = i + 1
  return s


def _cube_poly(x):
  return x * x * x + 2.0 * x * x


def _grad_cube_poly(x):
  return par.grad(_cube_poly)(x)


def test_stop_grad_checkpoint_control_flow_and_higher_order():
  rng = np.random.default_rng(105)

  # stop_gradient (STE + 2nd-order derivative of x * stop_gradient(x) == 0!)
  x = np.array([1.2, 2.7, -0.4], dtype=np.float64)
  val, g = _run_verified_ssa_ad(lambda: par.value_and_grad(_ste_loss)(x))
  np.testing.assert_allclose(val, float(np.sum(np.round(x) ** 2)))
  np.testing.assert_allclose(g, 2.0 * np.round(x))
  d2_sg = _run_verified_ssa_ad(lambda: par.grad(_sg_second_order_outer)(3.0))
  assert np.isclose(d2_sg, 0.0)

  # checkpoint
  xh = rng.normal(size=(8, 4))
  w1 = rng.normal(size=(4, 4)) * 0.3
  w2 = rng.normal(size=(4, 4)) * 0.3
  g_xh, g_w1, g_w2 = _run_verified_ssa_ad(lambda: par.grad(_ckpt_loss, (0, 1, 2))(xh, w1, w2))

  def _ckpt_loss_ref(a_x, a_w1, a_w2):
    h = a_x + np.tanh(a_x @ a_w1) * 0.25
    h = h + np.tanh(h @ a_w2) * 0.25
    return float(np.sum(h * h))

  np.testing.assert_allclose(g_xh, _fd_grad(_ckpt_loss_ref, xh, w1, w2, argnum=0), rtol=1e-4, atol=1e-5)
  np.testing.assert_allclose(g_w1, _fd_grad(_ckpt_loss_ref, xh, w1, w2, argnum=1), rtol=1e-4, atol=1e-5)
  np.testing.assert_allclose(g_w2, _fd_grad(_ckpt_loss_ref, xh, w1, w2, argnum=2), rtol=1e-4, atol=1e-5)

  # If branches (both arms, including cached second call with expect_compile=False)
  for idx_f, flag in enumerate((True, False)):
    expected_branch_g = (4.0 * x) if flag else np.cos(x)
    g_br = _run_verified_ssa_ad(lambda: par.grad(_branch_array_loss, 0)(x, flag), expect_compile=(idx_f == 0))
    np.testing.assert_allclose(g_br, expected_branch_g, rtol=1e-12, atol=1e-12)
    p_br, t_br = _run_verified_ssa_ad(
      lambda: par.jvp(_branch_array_loss, (x, flag), (np.ones_like(x), flag)), expect_compile=(idx_f == 0)
    )
    np.testing.assert_allclose(p_br, _branch_array_loss(x, flag), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(t_br, float(np.sum(expected_branch_g)), rtol=1e-12, atol=1e-12)

  # ForRange (scalar IIR + array RNN rollout)
  a = rng.uniform(0.5, 0.95, size=(40,))
  b = rng.normal(size=(40,))
  ga, gb, gs0 = _run_verified_ssa_ad(lambda: par.grad(_for_iir_loss, (0, 1, 2))(a, b, 1.25))
  np.testing.assert_allclose(ga, _fd_grad(_for_iir_loss, a, b, 1.25, argnum=0), rtol=1e-4, atol=1e-5)
  np.testing.assert_allclose(gb, _fd_grad(_for_iir_loss, a, b, 1.25, argnum=1), rtol=1e-4, atol=1e-5)
  np.testing.assert_allclose(gs0, _fd_grad(_for_iir_loss, a, b, 1.25, argnum=2), rtol=1e-4, atol=1e-5)

  h0 = rng.normal(size=(4, 3))
  W = rng.normal(size=(3, 3)) * 0.4
  gh0, gW = _run_verified_ssa_ad(lambda: par.grad(_for_rollout_loss, (0, 1))(h0, W, 20))
  np.testing.assert_allclose(gh0, _fd_grad(_for_rollout_loss, h0, W, 20, argnum=0), rtol=1e-4, atol=1e-5)
  np.testing.assert_allclose(gW, _fd_grad(_for_rollout_loss, h0, W, 20, argnum=1), rtol=1e-4, atol=1e-5)
  p_r, t_r = _run_verified_ssa_ad(
    lambda: par.jvp(_for_rollout_loss, (h0, W, 20), (np.ones_like(h0), np.ones_like(W), 20))
  )
  np.testing.assert_allclose(p_r, _for_rollout_loss(h0, W, 20), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(t_r, float(np.sum(gh0) + np.sum(gW)), rtol=1e-10, atol=1e-10)

  # While (Newton sqrt + stride-doubling limit=160)
  v_sq, g_sq = _run_verified_ssa_ad(lambda: par.value_and_grad(_while_newton_sqrt)(9.0))
  assert np.isclose(v_sq, 3.0) and np.isclose(g_sq, 1.0 / 6.0, rtol=1e-5)
  g_ws = _run_verified_ssa_ad(lambda: par.grad(_while_stride_doubling, 0)(x, 160))
  np.testing.assert_allclose(g_ws, np.full_like(x, 1.01**160), rtol=1e-9, atol=1e-9)

  # Higher-order grad(grad(f))
  d2 = _run_verified_ssa_ad(lambda: par.grad(_grad_cube_poly)(2.5))
  assert np.isclose(d2, 6.0 * 2.5 + 4.0)


# ---------------------------------------------------------------------------
# 6. Real ML Workloads: MLP Loss & Causal FlashAttention (Zero O(T^2) Alloc!)
# ---------------------------------------------------------------------------


def _mlp_loss(x, w1, b1, w2, b2, target):
  h = np.maximum(x @ w1 + b1, 0.0)
  pred = h @ w2 + b2
  diff = pred - target
  return np.mean(diff * diff)


def _causal_attn_loss(q, k, v):
  t = q.shape[0]
  d = q.shape[1]
  scale = 1.0 / np.sqrt(np.float64(d))
  scores = (q @ k.T) * scale
  # Causal upper-triangular mask
  i_idx = np.arange(t)[:, None]
  j_idx = np.arange(t)[None, :]
  masked = np.where(j_idx <= i_idx, scores, -1e30)
  m = np.max(masked, axis=-1, keepdims=True)
  e = np.exp(masked - m)
  p = e / np.sum(e, axis=-1, keepdims=True)
  out = p @ v
  return np.sum(out * out)


def test_mlp_and_causal_attention_parity_and_zero_t2_alloc():
  rng = np.random.default_rng(106)
  x = rng.normal(size=(16, 8))
  w1 = rng.normal(size=(8, 12)) * 0.3
  b1 = rng.normal(size=(12,)) * 0.1
  w2 = rng.normal(size=(12, 4)) * 0.3
  b2 = rng.normal(size=(4,)) * 0.1
  target = rng.normal(size=(16, 4))

  mlp_val, (gw1, gb1, gw2, gb2) = _run_verified_ssa_ad(
    lambda: par.value_and_grad(_mlp_loss, (1, 2, 3, 4))(x, w1, b1, w2, b2, target)
  )
  # Analytical MLP backprop reference
  z1 = x @ w1 + b1
  h_ref = np.maximum(z1, 0.0)
  diff_ref = (h_ref @ w2 + b2) - target
  np.testing.assert_allclose(mlp_val, float(np.mean(diff_ref * diff_ref)), rtol=1e-12, atol=1e-12)
  d_pred = (2.0 / diff_ref.size) * diff_ref
  gw2_ref = h_ref.T @ d_pred
  gb2_ref = np.sum(d_pred, axis=0)
  d_z1 = (d_pred @ w2.T) * (z1 > 0.0)
  gw1_ref = x.T @ d_z1
  gb1_ref = np.sum(d_z1, axis=0)
  np.testing.assert_allclose(gw1, gw1_ref, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gb1, gb1_ref, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gw2, gw2_ref, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gb2, gb2_ref, rtol=1e-10, atol=1e-10)

  dw1 = rng.normal(size=w1.shape)
  # Full directional derivative of grad(_mlp_loss, 1) along all input tangents (x, dw1, b1, w2, b2, target)
  h_w1_all = _run_verified_ssa_ad(
    lambda: par.hvp(_mlp_loss, (x, w1, b1, w2, b2, target), (x, dw1, b1, w2, b2, target), argnum=1)
  )
  eps_m = 1e-6
  gp_all = par.grad(_mlp_loss, 1)(
    x + eps_m * x,
    w1 + eps_m * dw1,
    b1 + eps_m * b1,
    w2 + eps_m * w2,
    b2 + eps_m * b2,
    target + eps_m * target,
  )
  gm_all = par.grad(_mlp_loss, 1)(
    x - eps_m * x,
    w1 - eps_m * dw1,
    b1 - eps_m * b1,
    w2 - eps_m * w2,
    b2 - eps_m * b2,
    target - eps_m * target,
  )
  np.testing.assert_allclose(h_w1_all, (gp_all - gm_all) / (2.0 * eps_m), rtol=1e-5, atol=1e-6)
  # Pure H_{w1, w1} @ dw1 with zero tangents on non-w1 inputs
  h_w1_only = _run_verified_ssa_ad(
    lambda: par.hvp(
      _mlp_loss,
      (x, w1, b1, w2, b2, target),
      (np.zeros_like(x), dw1, np.zeros_like(b1), np.zeros_like(w2), np.zeros_like(b2), np.zeros_like(target)),
      argnum=1,
    ),
    expect_compile=False,
  )
  gp_m = par.grad(_mlp_loss, 1)(x, w1 + eps_m * dw1, b1, w2, b2, target)
  gm_m = par.grad(_mlp_loss, 1)(x, w1 - eps_m * dw1, b1, w2, b2, target)
  np.testing.assert_allclose(h_w1_only, (gp_m - gm_m) / (2.0 * eps_m), rtol=1e-5, atol=1e-6)

  # Causal FlashAttention: VJP + JVP + HVP numerical parity AND zero O(T^2) allocation check!
  T, D = 16, 8
  q = rng.normal(size=(T, D)) * 0.5
  k = rng.normal(size=(T, D)) * 0.5
  v = rng.normal(size=(T, D)) * 0.5
  dq = rng.normal(size=(T, D)) * 0.1
  dk = rng.normal(size=(T, D)) * 0.1
  dv = rng.normal(size=(T, D)) * 0.1

  attn_val, (gq, gk, gv) = _run_verified_ssa_ad(lambda: par.value_and_grad(_causal_attn_loss, (0, 1, 2))(q, k, v))
  # Analytical causal attention backprop reference
  scale = 1.0 / np.sqrt(float(D))
  scores_ref = (q @ k.T) * scale
  mask_ref = np.arange(T)[None, :] <= np.arange(T)[:, None]
  masked_ref = np.where(mask_ref, scores_ref, -1e30)
  m_ref = np.max(masked_ref, axis=-1, keepdims=True)
  e_ref = np.exp(masked_ref - m_ref)
  p_ref = e_ref / np.sum(e_ref, axis=-1, keepdims=True)
  o_ref = p_ref @ v
  np.testing.assert_allclose(attn_val, float(np.sum(o_ref * o_ref)), rtol=1e-10, atol=1e-10)
  do_ref = 2.0 * o_ref
  gv_ref = p_ref.T @ do_ref
  dp_ref = do_ref @ v.T
  dscores_ref = p_ref * (dp_ref - np.sum(dp_ref * p_ref, axis=-1, keepdims=True))
  dscores_ref = np.where(mask_ref, dscores_ref, 0.0) * scale
  gq_ref = dscores_ref @ k
  gk_ref = dscores_ref.T @ q
  np.testing.assert_allclose(gq, gq_ref, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(gk, gk_ref, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(gv, gv_ref, rtol=1e-6, atol=1e-6)

  p_attn, t_attn = _run_verified_ssa_ad(lambda: par.jvp(_causal_attn_loss, (q, k, v), (dq, dk, dv)))
  np.testing.assert_allclose(p_attn, attn_val, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(
    t_attn, float(np.sum(gq_ref * dq) + np.sum(gk_ref * dk) + np.sum(gv_ref * dv)), rtol=1e-6, atol=1e-6
  )

  # Causal FlashAttention HVP verified against central finite differences of grad
  h_ssa = _run_verified_ssa_ad(lambda: par.hvp(_causal_attn_loss, (q, k, v), (dq, dk, dv)))
  eps = 1e-6
  gp = par.grad(_causal_attn_loss, (0, 1, 2))(q + eps * dq, k + eps * dk, v + eps * dv)
  gm = par.grad(_causal_attn_loss, (0, 1, 2))(q - eps * dq, k - eps * dk, v - eps * dv)
  h_fd = tuple((a - b) / (2.0 * eps) for a, b in zip(gp, gm))
  _assert_tree_allclose(h_ssa, h_fd, rtol=1e-5, atol=1e-6)

  # Verify FlashAttention VJP saves ZERO O(T^2) forward residuals (only O(T) m, l and O(T*D) O),
  # fuses BOTH forward `flash_monoid` and backward `flash_monoid_bwd`, and uses zero atomic Scatter ops!
  reset_ad_stats()
  with par.options(verify=True):
    r_attn = par.show_rewrite(par.grad(_causal_attn_loss, (0, 1, 2)), q, k, v)
  meta = ad_stats.last_vjp_meta
  assert meta is not None
  for name, shp in meta["saved_intermediate_shapes"].items():
    assert not (len(shp) >= 2 and shp[-1] == shp[-2]), (
      f"Unexpected O(T^2) saved residual {name} with shape {shp} in FlashAttention VJP"
    )
  assert r_attn.after_scatters == 0, f"Expected 0 scatters (all Rule 1 Map+Reduce), got {r_attn.after_scatters}"
  assert "flash_monoid" in r_attn.monoidal_plans and "flash_monoid_bwd" in r_attn.monoidal_plans, (
    f"Expected flash_monoid + flash_monoid_bwd, got {r_attn.monoidal_plans}"
  )


def _argmax_carry_with_map_loss(w, x, t):
  p = w * x + 0.5 * w
  hits = np.sum(np.argmax(p, axis=1) == np.argmax(t, axis=1))
  return np.sum(p * p) + 0.0 * hits


def test_pre_ad_simplify_map_into_reduce_with_carry():
  """Regression: substituting a Map into a Reduce with ir.Carry (np.argmax/argmin) must not access Carry.empty."""
  rng = np.random.default_rng(107)
  w = rng.normal(size=(4, 5))
  x = rng.normal(size=(4, 5))
  t = rng.normal(size=(4, 5))
  g_ssa = _run_verified_ssa_ad(lambda: par.grad(_argmax_carry_with_map_loss, 0)(w, x, t))
  p = w * x + 0.5 * w
  expected = 2.0 * p * (x + 0.5)
  np.testing.assert_allclose(g_ssa, expected, rtol=1e-5, atol=1e-6)


def test_ssa_ad_unsupported_raises_error_and_stats_clean():
  """Regression #910: ADStats retires stale legacy/fallback counters and unsupported
  differentiation surfaces `UnsupportedError` directly."""
  reset_ad_stats()
  snap = ad_stats.snapshot()
  assert set(snap.keys()) == {"ssa_calls", "last_engine"}
  assert not hasattr(ad_stats, "fallback_calls")
  assert not hasattr(ad_stats, "legacy_calls")

  # Differentiating a custom_vjp backward rule that captures an outer buffer raises UnsupportedError
  @par.custom_vjp
  def _bad_capture(x):
    return x * x

  outer = np.ones(4, dtype=np.float64)
  _bad_capture.defvjp(
    lambda x: (x * x, (x,)),
    lambda res, g: (g * 2.0 * res[0] + outer,),
  )

  def _loss_bad_capture(x):
    return np.sum(_bad_capture(x))

  with pytest.raises(par.UnsupportedError):
    par.grad(_loss_bad_capture)(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64))


@par.jit
def _split_mlp(x, w):
  return np.tanh(x @ w)


@par.jit
def _split_multi_out(x, y):
  return x * y + np.sin(x), np.cos(y) * x


@par.jit
def _split_flash_attn(q, k, v):
  scale = np.float64(1.0 / np.sqrt(np.float64(q.shape[-1])))
  s = (q @ k.T) * scale
  e = np.exp(s - np.max(s, axis=-1, keepdims=True))
  return (e / np.sum(e, axis=-1, keepdims=True)) @ v


def test_vjp_split_ssa_direct():
  """Verify SSA-backed ``compile_split_vjp`` (used by ``torch_op``) directly on NumPy arrays,
  including zero-O(T^2) FlashAttention saved residuals."""
  from parakeet.transforms.vjp_split import compile_split_vjp

  def _run_split(jit_fn, inputs, cts):
    built = compile_split_vjp(jit_fn, inputs, "c")
    assert built is not None, f"compile_split_vjp returned None for {jit_fn.fn.__name__}"
    split, passed = built
    raw_out, saved_bufs, saved_scalars = split.fwd_spec.run(passed)
    outs = raw_out if split.multiple else (raw_out,)
    bwd_leaves = list(inputs)
    for kind, idx in split.res_sources:
      bwd_leaves.append(saved_bufs[idx] if kind == "res" else outs[idx])
    bwd_leaves.extend(saved_scalars)
    for out_i in split.ct_out_indices:
      bwd_leaves.append(cts[out_i])
    grads = split.bwd_spec.run(bwd_leaves)
    return outs, grads, saved_bufs

  rng = np.random.default_rng(142)

  # 1. MLP (reuses output directly -> 0 extra saved buffers)
  x, w, ct = rng.normal(size=(8, 6)), rng.normal(size=(6, 4)), rng.normal(size=(8, 4))
  (y,), (gx, gw), sbufs = _run_split(_split_mlp, (x, w), (ct,))
  ry, pb = par.vjp(_split_mlp.fn, x, w)
  rgx, rgw = pb(ct)
  np.testing.assert_allclose(y, ry, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(gx, rgx, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(gw, rgw, rtol=1e-12, atol=1e-12)
  assert len(sbufs) == 0

  # 2. Multi-output
  a, b = rng.normal(size=(5, 7)), rng.normal(size=(5, 7))
  ca, cb = rng.normal(size=(5, 7)), rng.normal(size=(5, 7))
  (y0, y1), (ga, gb), _ = _run_split(_split_multi_out, (a, b), (ca, cb))
  (ry0, ry1), pb2 = par.vjp(_split_multi_out.fn, a, b)
  rga, rgb = pb2((ca, cb))
  np.testing.assert_allclose(y0, ry0, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(y1, ry1, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(ga, rga, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(gb, rgb, rtol=1e-12, atol=1e-12)

  # 3. FlashAttention (only O(T) m and l saved across fwd -> bwd boundary, ZERO O(T^2)!)
  T, D = 32, 8
  q, k, v, do = [rng.normal(size=(T, D)) for _ in range(4)]
  (o,), (gq, gk, gv), sbufs3 = _run_split(_split_flash_attn, (q, k, v), (do,))
  ro, pb3 = par.vjp(_split_flash_attn.fn, q, k, v)
  rgq, rgk, rgv = pb3(do)
  np.testing.assert_allclose(o, ro, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gq, rgq, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gk, rgk, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gv, rgv, rtol=1e-10, atol=1e-10)
  assert all(b.size <= T * D for b in sbufs3), f"Expected O(T) saved residuals, got {[b.shape for b in sbufs3]}"


def test_split_residual_shape_uses_caller_dimensions():
  from parakeet.syntax import ir, ops
  from parakeet.transforms.vjp_split import _bind_result_dimensions

  batch, length, rows, count = (ir.Var(name, ops.I) for name in ("batch", "length", "rows", "count"))
  actual_batch, actual_length = ir.Var("b", ops.I), ir.Var("t", ops.I)
  body = [ir.Assign(rows, ops.imul(batch, length)), ir.Assign(count, ops.iadd(rows, ops.ONE))]
  sub = ir.Function("block", [batch, length], body, [], ir.Scope("function"))
  args = {batch.uid: actual_batch, length.uid: actual_length}
  bindings = args.copy()
  _bind_result_dimensions(sub, bindings, [(count,)])
  assert {v.uid for v in ir.walk_expr(bindings[count.uid]) if isinstance(v, ir.Var)} == {
    actual_batch.uid,
    actual_length.uid,
  }
  # A mutable intermediate cannot be substituted by its final definition.
  body.append(ir.Assign(rows, ops.ZERO))
  bindings = args.copy()
  _bind_result_dimensions(sub, bindings, [(count,)])
  assert count.uid not in bindings
