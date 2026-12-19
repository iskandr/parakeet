"""Regression tests for simultaneous loop-carry buffer moves, shift chains, and aliasing."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par


@par.jit
def _cycle3_buf_rotation(a, steps):
  x = a.copy()
  y = a.copy()
  z = a.copy()
  n = len(a)
  for _ in range(steps):
    for i in range(n):
      z[i] = x[i] + 0.5 * y[i]
    x, y, z = y, z, x
  return x


@par.jit
def _fib_arrays_copy(a, b, steps):
  prev = a.copy()
  cur = b.copy()
  for _ in range(steps):
    nxt = prev + cur
    prev, cur = cur, nxt
  return prev, cur


@par.jit
def _fib_arrays_readonly_inputs(a, b, steps):
  prev = a
  cur = b
  for _ in range(steps):
    nxt = prev + cur
    prev, cur = cur, nxt
  return prev, cur


@par.jit
def _shift3_recurrence(a, b, c, steps):
  x = a.copy()
  y = b.copy()
  z = c.copy()
  for _ in range(steps):
    w = x + 0.5 * y + 0.25 * z
    x, y, z = y, z, w
  return x, y, z


@par.jit
def _fanout_carry_overwrite(a, b, c, steps):
  x = a.copy()
  y = b.copy()
  z = c.copy()
  for _ in range(steps):
    nxt = z + 1.0
    x, y, z = z, z, nxt
  return x, y, z


@par.jit
def _fanout_carry_overwrite_reversed(a, b, c, steps):
  x = a.copy()
  y = b.copy()
  z = c.copy()
  for _ in range(steps):
    nxt = z + 1.0
    z, x, y = nxt, z, z
  return x, y, z


@par.jit
def _mutated_swap_with_readonly_input(a, b, steps):
  # u is mutated in place while v starts as read-only caller input b;
  # swapping u, v = v, u MUST NOT mutate caller's b!
  u = a.copy()
  v = b
  for _ in range(steps):
    u[0] = u[0] + 10.0
    u, v = v, u
  return u, v


@par.jit
def _while_shift_recurrence(a, b, steps):
  prev = a.copy()
  cur = b.copy()
  k = 0
  while k < steps:
    nxt = prev + 2.0 * cur
    prev, cur = cur, nxt
    k += 1
  return prev, cur


@par.jit
def _sliced_view_shift_recurrence(a, steps):
  prev = a[:-1]
  cur = a[1:]
  for _ in range(steps):
    nxt = prev + cur
    prev, cur = cur, nxt
  return prev, cur


def test_unread_loop_carry_keeps_ownership_after_buffer_move():
  """An overwritten workspace still owns the previous iteration's result."""
  from examples.diverse_algorithms import make_pagerank_graph, pagerank_csr_par
  from parakeet.syntax import ir

  args = make_pagerank_graph(256, 4, seed=0)
  offsets, src, weights, dangling = args
  dst = np.repeat(np.arange(256), np.diff(offsets))
  with par.options(backend="multicore", num_threads=2, verify=True):
    for steps in (0, 1, 5):
      scores = np.full(256, 1 / 256)
      for _ in range(steps):
        incoming = np.bincount(dst, weights * scores[src], minlength=256)
        scores = 0.15 / 256 + 0.85 * (scores[dangling].sum() / 256 + incoming)
      np.testing.assert_allclose(pagerank_csr_par(*args, steps), scores)

    fn = pagerank_csr_par.specialize(*args, 5).function
    owners = {v.uid for v in fn.scope.owned}
    loop = next(s for s in fn.body if isinstance(s, ir.ForRange))
    moves = [s for s in loop.body if isinstance(s, ir.Assign) and isinstance(s.var.type, ir.BufType)]
    destinations = {s.var.uid for s in moves if isinstance(s.value, ir.Var)}
    releases = {s.var.uid for s in loop.body if isinstance(s, ir.Release)}
    assert destinations and destinations <= owners
    assert destinations & releases


def test_cycle3_buffer_rotation_exact_and_zero_copy():
  rng = np.random.default_rng(0)
  a = rng.random(32, dtype=np.float64)
  for steps in (0, 1, 2, 4, 7):
    got = _cycle3_buf_rotation(a, steps)
    x, y, z = a.copy(), a.copy(), a.copy()
    for _ in range(steps):
      z[:] = x + 0.5 * y
      x, y, z = y, z, x
    np.testing.assert_allclose(got, x, rtol=1e-13, atol=1e-13)
  # Shift-chain transfer eliminates the O(N) loop-body buffer copy
  ir_text = _cycle3_buf_rotation.specialize(a, 4).ir
  assert "cp_i0" not in ir_text


@pytest.mark.parametrize("steps", [0, 1, 2, 5, 8])
def test_fib_arrays_copy_and_readonly_inputs(steps):
  a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
  b = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64)
  a_orig = a.copy()
  b_orig = b.copy()

  ref_p, ref_c = a.copy(), b.copy()
  for _ in range(steps):
    ref_p, ref_c = ref_c, ref_p + ref_c

  gp1, gc1 = _fib_arrays_copy(a, b, steps)
  np.testing.assert_allclose(gp1, ref_p, rtol=1e-13, atol=1e-13)
  np.testing.assert_allclose(gc1, ref_c, rtol=1e-13, atol=1e-13)

  gp2, gc2 = _fib_arrays_readonly_inputs(a, b, steps)
  np.testing.assert_allclose(gp2, ref_p, rtol=1e-13, atol=1e-13)
  np.testing.assert_allclose(gc2, ref_c, rtol=1e-13, atol=1e-13)
  np.testing.assert_array_equal(a, a_orig)
  np.testing.assert_array_equal(b, b_orig)


def test_shift3_and_while_recurrences():
  rng = np.random.default_rng(1)
  a = rng.random(16, dtype=np.float64)
  b = rng.random(16, dtype=np.float64)
  c = rng.random(16, dtype=np.float64)

  gx, gy, gz = _shift3_recurrence(a, b, c, 6)
  rx, ry, rz = a.copy(), b.copy(), c.copy()
  for _ in range(6):
    rw = rx + 0.5 * ry + 0.25 * rz
    rx, ry, rz = ry, rz, rw
  np.testing.assert_allclose(gx, rx, rtol=1e-13, atol=1e-13)
  np.testing.assert_allclose(gy, ry, rtol=1e-13, atol=1e-13)
  np.testing.assert_allclose(gz, rz, rtol=1e-13, atol=1e-13)

  wp, wc = _while_shift_recurrence(a, b, 5)
  rp, rc = a.copy(), b.copy()
  for _ in range(5):
    rp, rc = rc, rp + 2.0 * rc
  np.testing.assert_allclose(wp, rp, rtol=1e-13, atol=1e-13)
  np.testing.assert_allclose(wc, rc, rtol=1e-13, atol=1e-13)


def test_fanout_carry_overwrite_both_orders():
  a = np.array([1.0, 2.0, 3.0], dtype=np.float64)
  b = np.array([4.0, 5.0, 6.0], dtype=np.float64)
  c = np.array([10.0, 20.0, 30.0], dtype=np.float64)

  rx, ry, rz = a.copy(), b.copy(), c.copy()
  for _ in range(4):
    rx, ry, rz = rz, rz, rz + 1.0

  for fn in (_fanout_carry_overwrite, _fanout_carry_overwrite_reversed):
    gx, gy, gz = fn(a, b, c, 4)
    np.testing.assert_allclose(gx, rx, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gy, ry, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gz, rz, rtol=1e-13, atol=1e-13)


def test_mutated_swap_with_input_matches_python():
  a1 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
  b1 = np.array([100.0, 200.0, 300.0], dtype=np.float64)
  a2, b2 = a1.copy(), b1.copy()

  gu, gv = _mutated_swap_with_readonly_input(a1, b1, 3)
  ru, rv = _mutated_swap_with_readonly_input.fn(a2, b2, 3)

  np.testing.assert_allclose(gu, ru, rtol=1e-13, atol=1e-13)
  np.testing.assert_allclose(gv, rv, rtol=1e-13, atol=1e-13)
  np.testing.assert_array_equal(a1, a2)
  np.testing.assert_array_equal(b1, b2)


@par.jit
def _tuple_state_swap_and_fib(a, b, steps):
  state = (a, b)
  for _ in range(steps):
    state = (state[1], state[0] + state[1])
  return state[0], state[1]


@par.jit
def _tuple_state_pure_swap(a, b, steps):
  state = (a, b)
  for _ in range(steps):
    state = (state[1], state[0])
  return state[0], state[1]


def test_sliced_view_shift_recurrence():
  a = np.array([1.0, 2.0, 4.0, 8.0, 16.0], dtype=np.float64)
  a_orig = a.copy()
  gp, gc = _sliced_view_shift_recurrence(a, 4)
  rp, rc = a[:-1].copy(), a[1:].copy()
  for _ in range(4):
    rp, rc = rc, rp + rc
  np.testing.assert_allclose(gp, rp, rtol=1e-13, atol=1e-13)
  np.testing.assert_allclose(gc, rc, rtol=1e-13, atol=1e-13)
  np.testing.assert_array_equal(a, a_orig)


def test_tuple_carried_array_swap_and_fib():
  a = np.array([1.0, 2.0, 3.0], dtype=np.float64)
  b = np.array([10.0, 20.0, 30.0], dtype=np.float64)
  a_orig, b_orig = a.copy(), b.copy()

  for steps in (0, 1, 2, 5):
    gp, gc = _tuple_state_swap_and_fib(a, b, steps)
    rp, rc = a.copy(), b.copy()
    for _ in range(steps):
      rp, rc = rc, rp + rc
    np.testing.assert_allclose(gp, rp, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(gc, rc, rtol=1e-13, atol=1e-13)

  for steps in (0, 1, 2, 3):
    s0, s1 = _tuple_state_pure_swap(a, b, steps)
    if steps % 2 == 0:
      np.testing.assert_array_equal(s0, a_orig)
      np.testing.assert_array_equal(s1, b_orig)
    else:
      np.testing.assert_array_equal(s0, b_orig)
      np.testing.assert_array_equal(s1, a_orig)
  np.testing.assert_array_equal(a, a_orig)
  np.testing.assert_array_equal(b, b_orig)
