"""Regression and feature tests for v1.55.10 (#676, #675, #674, #664, #672)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par

# ---------------------------------------------------------------------------
# #676: Exact mixed signed / unsigned integer comparisons
# ---------------------------------------------------------------------------


def test_uint64_int64_scalar_comparisons():
  @par.jit
  def cmp_all_u_s(u, s):
    return (u == s, u != s, u < s, u <= s, u > s, u >= s)

  @par.jit
  def cmp_all_s_u(s, u):
    return (s == u, s != u, s < u, s <= u, s > u, s >= u)

  u_vals = [
    np.uint64(0),
    np.uint64(1),
    np.uint64((1 << 63) - 1),
    np.uint64(1 << 63),
    np.uint64((1 << 64) - 1),
  ]
  s_vals = [
    np.int64(-(1 << 63)),
    np.int64(-1),
    np.int64(0),
    np.int64(1),
    np.int64((1 << 63) - 1),
  ]
  for u in u_vals:
    for s in s_vals:
      expected_us = (bool(u == s), bool(u != s), bool(u < s), bool(u <= s), bool(u > s), bool(u >= s))
      expected_su = (bool(s == u), bool(s != u), bool(s < u), bool(s <= u), bool(s > u), bool(s >= u))
      assert tuple(bool(v) for v in cmp_all_u_s(u, s)) == expected_us, f"u={u}, s={s}"
      assert tuple(bool(v) for v in cmp_all_s_u(s, u)) == expected_su, f"s={s}, u={u}"


def test_uint64_mixed_signed_array_and_weak_int_comparisons():
  @par.jit
  def cmp_arrays(u, s):
    return (u == s, u != s, u < s, u <= s, u > s, u >= s, s < u, s >= u)

  @par.jit
  def cmp_weak_const(u, u8, i8):
    return (u < -1, u == -1, u > -1, u8 < -1, u8 < 300, i8 < 200, i8 > -200)

  @par.jit
  def cmp_weak_runtime(u, u8, i8, thresh):
    return (u < thresh, u == thresh, u8 < thresh, i8 < thresh)

  u = np.array([0, 1, (1 << 63) - 1, 1 << 63, (1 << 64) - 1], dtype=np.uint64)
  s = np.array([-1, -1, (1 << 63) - 1, (1 << 63) - 1, -1], dtype=np.int64)
  got = cmp_arrays(u, s)
  exp = (u == s, u != s, u < s, u <= s, u > s, u >= s, s < u, s >= u)
  for g, e in zip(got, exp, strict=True):
    np.testing.assert_array_equal(g, e)

  # Also test uint64 vs int8 / int16 / int32
  for st in (np.int8, np.int16, np.int32):
    s_narrow = np.array([-1, 0, 1, 5, -5], dtype=st)
    got_n = cmp_arrays(u, s_narrow)
    exp_n = (
      u == s_narrow,
      u != s_narrow,
      u < s_narrow,
      u <= s_narrow,
      u > s_narrow,
      u >= s_narrow,
      s_narrow < u,
      s_narrow >= u,
    )
    for g, e in zip(got_n, exp_n, strict=True):
      np.testing.assert_array_equal(g, e)

  u8 = np.array([0, 50, 255], dtype=np.uint8)
  i8 = np.array([-128, 50, 127], dtype=np.int8)
  c_got = cmp_weak_const(u, u8, i8)
  c_exp = (u < -1, u == -1, u > -1, u8 < -1, u8 < 300, i8 < 200, i8 > -200)
  for g, e in zip(c_got, c_exp, strict=True):
    np.testing.assert_array_equal(g, e)

  for thresh in (-5, -1, 0, 1, 50, 300):
    r_got = cmp_weak_runtime(u, u8, i8, thresh)
    r_exp = (u < thresh, u == thresh, u8 < thresh, i8 < thresh)
    for g, e in zip(r_got, r_exp, strict=True):
      np.testing.assert_array_equal(g, e)


# ---------------------------------------------------------------------------
# #674: par.grad / par.value_and_grad / par.jvp through np.linalg.qr
# ---------------------------------------------------------------------------


def _fd_grad(fn, x, eps=1e-6):
  g = np.zeros_like(x)
  it = np.nditer(x, flags=["multi_index"])
  while not it.finished:
    idx = it.multi_index
    xp = x.copy()
    xm = x.copy()
    xp[idx] += eps
    xm[idx] -= eps
    g[idx] = (fn(xp) - fn(xm)) / (2.0 * eps)
    it.iternext()
  return g


@pytest.mark.parametrize("shape", [(4, 4), (5, 3), (3, 5)])
def test_qr_grad_and_jvp(shape):
  rng = np.random.default_rng(100 + shape[0] * 10 + shape[1])
  A = rng.normal(size=shape)
  W_q = rng.normal(size=(shape[0], min(shape)))
  W_r = rng.normal(size=(min(shape), shape[1]))

  # Direct Q & R linear loss (exercises every entry of dQ and dR; uses Parakeet's
  # compiled primal for FD because QR column signs are convention-dependent).
  def loss(a):
    Q, R = np.linalg.qr(a)
    return np.sum(Q * W_q) + np.sum(R * W_r)

  primal_jit = par.jit(loss)
  val, grad_a = par.value_and_grad(loss)(A)
  expected_val = primal_jit(A)
  expected_grad = _fd_grad(primal_jit, A)
  np.testing.assert_allclose(val, expected_val, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(grad_a, expected_grad, rtol=1e-5, atol=1e-5)

  dA = rng.normal(size=shape)
  p_val, p_tan = par.jvp(loss, (A,), (dA,))
  np.testing.assert_allclose(p_val, expected_val, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(p_tan, float(np.sum(grad_a * dA)), rtol=1e-6, atol=1e-6)

  # Sign-invariant loss compared directly against NumPy's np.linalg.qr
  S_q = rng.normal(size=(shape[0], shape[0]))
  S_r = rng.normal(size=(shape[1], shape[1]))

  def sign_inv_loss(a):
    Q, R = np.linalg.qr(a)
    return np.sum((Q @ Q.T) * S_q) + np.sum((R.T @ R) * S_r)

  v_inv, g_inv = par.value_and_grad(sign_inv_loss)(A)
  np.testing.assert_allclose(v_inv, sign_inv_loss(A), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(g_inv, _fd_grad(sign_inv_loss, A), rtol=1e-5, atol=1e-5)


def test_qr_grad_complete_and_batched_and_float32():
  rng = np.random.default_rng(42)
  # Complete mode m > n with orthogonal-projection invariant loss using Q[:, n:]
  A_tall = rng.normal(size=(5, 3))
  S = rng.normal(size=(5, 5))
  S = 0.5 * (S + S.T)

  def loss_complete(a):
    Q, R = np.linalg.qr(a, mode="complete")
    Q2 = Q[:, 3:]
    P2 = Q2 @ Q2.T
    return np.sum(P2 * S) + np.sum(R * R)

  g_comp = par.grad(loss_complete)(A_tall)
  np.testing.assert_allclose(g_comp, _fd_grad(loss_complete, A_tall), rtol=1e-5, atol=1e-5)

  # Batched 3-D QR grad
  B = rng.normal(size=(3, 4, 3))

  def loss_batch(b):
    Q, R = np.linalg.qr(b)
    return np.sum(Q[:, :, 0] * R[:, 0, 0:1]) + np.sum(R * R)

  g_b = par.grad(loss_batch)(B)
  np.testing.assert_allclose(g_b, _fd_grad(loss_batch, B), rtol=1e-5, atol=1e-5)

  # Float32 precision preserved
  A32 = rng.normal(size=(4, 3)).astype(np.float32)

  def loss_f32(a):
    Q, R = np.linalg.qr(a)
    return np.sum(Q * Q) + np.sum(R * R)

  g32 = par.grad(loss_f32)(A32)
  assert g32.dtype == np.float32
  np.testing.assert_allclose(g32, _fd_grad(loss_f32, A32.astype(np.float64)), rtol=1e-3, atol=1e-3)


# ---------------------------------------------------------------------------
# #675: Mutated list comprehensions
# ---------------------------------------------------------------------------


def test_mutated_list_comprehension():
  @par.jit
  def comp_append(x):
    lst = [float(xi) * 2.0 for xi in x]
    lst.append(99.0)
    return lst

  @par.jit
  def comp_filter_extend_pop(x):
    lst = [xi for xi in x if xi > 0.0]
    lst.extend(np.array([10.0, 20.0]))
    last = lst.pop()
    return np.array(lst), last

  @par.jit
  def comp_widen_int_to_float(n):
    lst = [i for i in range(n)]
    lst.append(1.5)
    return lst

  x = np.array([-2.0, 1.0, 3.0, -1.0, 4.0])
  np.testing.assert_allclose(comp_append(x), [-4.0, 2.0, 6.0, -2.0, 8.0, 99.0])
  arr, last = comp_filter_extend_pop(x)
  np.testing.assert_allclose(arr, [1.0, 3.0, 4.0, 10.0])
  assert last == 20.0
  np.testing.assert_allclose(comp_widen_int_to_float(4), [0.0, 1.0, 2.0, 3.0, 1.5])


# ---------------------------------------------------------------------------
# #664: sorted/min/max(key=..., default=...), starred unpacking, roll/pad/take/digitize/quantile/percentile
# ---------------------------------------------------------------------------


def test_starred_unpacking():
  @par.jit
  def unpack_tuple(t):
    a, *mid, b = t
    return a, sum(mid), b

  @par.jit
  def unpack_array(x):
    first, *rest = x
    *head, last = x
    a, *mid, b = x
    return first, np.sum(rest), np.sum(head), last, a + b, mid

  @par.jit
  def unpack_empty_star(x):
    a, *mid, b = x
    return a + b, len(mid)

  assert unpack_tuple((10, 20, 30, 40)) == (10, 50, 40)
  x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
  first, s_rest, s_head, last, ab, mid = unpack_array(x)
  assert first == 1.0 and s_rest == 14.0 and s_head == 10.0 and last == 5.0 and ab == 6.0
  np.testing.assert_allclose(mid, [2.0, 3.0, 4.0])
  ab2, mlen = unpack_empty_star(np.array([7.0, 8.0]))
  assert ab2 == 15.0 and mlen == 0


def test_sorted_min_max_key_and_default():
  @par.jit
  def sort_by_abs(x):
    return sorted(x, key=abs), sorted(x, key=abs, reverse=True)

  @par.jit
  def sort_rows_by_col(m):
    return sorted(m, key=lambda r: r[1])

  @par.jit
  def minmax_key_default(x, a, b, c):
    lo_x = min(x, key=abs, default=-999.0)
    hi_x = max(x, key=abs, default=999.0)
    lo_args = min(a, b, c, key=lambda v: v * v)
    hi_args = max(a, b, c, key=lambda v: -v)
    return lo_x, hi_x, lo_args, hi_args

  # Verify Python stability on ties for both reverse=False and reverse=True!
  x = np.array([-3.0, 1.0, -2.0, 2.0, -1.0])
  s_asc, s_desc = sort_by_abs(x)
  np.testing.assert_array_equal(s_asc, sorted(x.tolist(), key=abs))
  np.testing.assert_array_equal(s_desc, sorted(x.tolist(), key=abs, reverse=True))

  m = np.array([[10.0, 3.0], [20.0, 1.0], [30.0, 2.0]])
  np.testing.assert_array_equal(sort_rows_by_col(m), np.array([[20.0, 1.0], [30.0, 2.0], [10.0, 3.0]]))

  lo_x, hi_x, lo_a, hi_a = minmax_key_default(x, -4.0, 2.0, -2.0)
  assert lo_x == 1.0  # first element with |v| == 1.0
  assert hi_x == -3.0
  assert lo_a == 2.0  # tie with -2.0 keeps first
  assert hi_a == -4.0

  # Empty runtime array triggers default!
  empty = np.array([], dtype=np.float64)
  lo_e, hi_e, _, _ = minmax_key_default(empty, -4.0, 2.0, -2.0)
  assert lo_e == -999.0 and hi_e == 999.0


def test_roll_pad_take_digitize_quantile_percentile():
  @par.jit
  def test_roll(a):
    return (
      np.roll(a, 2),
      np.roll(a, -1, axis=0),
      np.roll(a, (1, -2), axis=(0, 1)),
    )

  a = np.arange(12, dtype=np.float64).reshape(3, 4)
  r0, r1, r2 = test_roll(a)
  np.testing.assert_array_equal(r0, np.roll(a, 2))
  np.testing.assert_array_equal(r1, np.roll(a, -1, axis=0))
  np.testing.assert_array_equal(r2, np.roll(a, (1, -2), axis=(0, 1)))

  @par.jit
  def test_pads(x):
    return (
      np.pad(x, ((1, 2), (2, 1)), mode="constant", constant_values=((10.0, 20.0), (30.0, 40.0))),
      np.pad(x, (1, 2), mode="edge"),
      np.pad(x, 2, mode="reflect"),
      np.pad(x, 2, mode="symmetric"),
      np.pad(x, ((1, 2), (2, 1)), mode="wrap"),
    )

  p_got = test_pads(a)
  p_exp = (
    np.pad(a, ((1, 2), (2, 1)), mode="constant", constant_values=((10.0, 20.0), (30.0, 40.0))),
    np.pad(a, (1, 2), mode="edge"),
    np.pad(a, 2, mode="reflect"),
    np.pad(a, 2, mode="symmetric"),
    np.pad(a, ((1, 2), (2, 1)), mode="wrap"),
  )
  for g, e in zip(p_got, p_exp, strict=True):
    np.testing.assert_array_equal(g, e)

  # Empty array constant pad (must not OOB read!)
  @par.jit
  def pad_empty(x):
    return np.pad(x, (2, 3), mode="constant", constant_values=7.0)

  np.testing.assert_array_equal(pad_empty(np.array([], dtype=np.float64)), np.full(5, 7.0))

  @par.jit
  def test_take(x, idx):
    return (
      np.take(x, idx),
      np.take(x, np.array([2, 0]), axis=0),
      np.take(x, np.array([-1, 5]), axis=1, mode="wrap"),
      np.take(x, np.array([-5, 10]), axis=1, mode="clip"),
      np.take(x, 5),
    )

  t_idx = np.array([0, 5, -1, 3])
  t_got = test_take(a, t_idx)
  t_exp = (
    np.take(a, t_idx),
    np.take(a, np.array([2, 0]), axis=0),
    np.take(a, np.array([-1, 5]), axis=1, mode="wrap"),
    np.take(a, np.array([-5, 10]), axis=1, mode="clip"),
    np.take(a, 5),
  )
  for g, e in zip(t_got, t_exp, strict=True):
    np.testing.assert_array_equal(g, e)

  @par.jit
  def test_digitize(xs, bins_inc, bins_dec):
    return (
      np.digitize(xs, bins_inc, right=False),
      np.digitize(xs, bins_inc, right=True),
      np.digitize(xs, bins_dec, right=False),
      np.digitize(xs, bins_dec, right=True),
    )

  xs = np.array([-1.0, 0.0, 1.0, 2.0, 5.0, 7.0, 10.0, 12.0])
  b_inc = np.array([0.0, 2.0, 5.0, 10.0])
  b_dec = np.array([10.0, 5.0, 2.0, 0.0])
  for g, e in zip(
    test_digitize(xs, b_inc, b_dec),
    (
      np.digitize(xs, b_inc, right=False),
      np.digitize(xs, b_inc, right=True),
      np.digitize(xs, b_dec, right=False),
      np.digitize(xs, b_dec, right=True),
    ),
    strict=True,
  ):
    np.testing.assert_array_equal(g, e)

  @par.jit
  def test_quantiles(x):
    return (
      np.quantile(x, 0.25),
      np.quantile(x, np.array([0.0, 0.25, 0.5, 0.75, 1.0]), axis=1),
      np.percentile(x, 75.0, axis=0, keepdims=True),
      np.quantile(x, 0.4, method="lower"),
      np.quantile(x, 0.4, method="higher"),
      np.quantile(x, 0.4, method="midpoint"),
      np.quantile(x, 0.4, method="nearest"),
    )

  q_in = np.array([[10.0, 2.0, 8.0, 4.0], [1.0, 9.0, 3.0, 7.0]])
  q_got = test_quantiles(q_in)
  q_exp = (
    np.quantile(q_in, 0.25),
    np.quantile(q_in, np.array([0.0, 0.25, 0.5, 0.75, 1.0]), axis=1),
    np.percentile(q_in, 75.0, axis=0, keepdims=True),
    np.quantile(q_in, 0.4, method="lower"),
    np.quantile(q_in, 0.4, method="higher"),
    np.quantile(q_in, 0.4, method="midpoint"),
    np.quantile(q_in, 0.4, method="nearest"),
  )
  for g, e in zip(q_got, q_exp, strict=True):
    np.testing.assert_allclose(g, e, rtol=1e-12, atol=1e-12)

  # Differentiability through roll, pad, take, and quantile!
  def ad_fn(x):
    y = np.roll(x, 1)
    p = np.pad(y, (1, 1), mode="edge")
    t = np.take(p, np.array([0, 2, 4, 5]))
    return np.sum(t * t) + np.quantile(x, 0.3)

  x0 = np.array([3.5, 1.2, 4.8, 2.1, 6.0])
  np.testing.assert_allclose(par.grad(ad_fn)(x0), _fd_grad(ad_fn, x0), rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# #672: convolve(mode=...), 3-arg pow, nan* reductions, split/interp/isin/select/meshgrid/logspace
# ---------------------------------------------------------------------------


def test_convolve_modes_and_pow_mod():
  @par.jit
  def conv_all(a, v):
    return (
      np.convolve(a, v, mode="full"),
      np.convolve(a, v, mode="same"),
      np.convolve(a, v, mode="valid"),
    )

  for n, m in ((5, 3), (3, 5), (6, 4), (4, 6)):
    a = np.arange(1.0, n + 1.0)
    v = np.arange(1.0, m + 1.0) * 0.5
    c_f, c_s, c_v = conv_all(a, v)
    np.testing.assert_allclose(c_f, np.convolve(a, v, mode="full"))
    np.testing.assert_allclose(c_s, np.convolve(a, v, mode="same"))
    np.testing.assert_allclose(c_v, np.convolve(a, v, mode="valid"))

  @par.jit
  def pow3(a, b, m):
    return pow(a, b, m)

  for args in [
    (2, 10, 1000),
    (2, 0, 1),
    (2, 0, -1),
    (2, 0, 5),
    (2, 0, -5),
    (2, 3, -5),
    (-2, 3, 5),
    (3, -1, 7),
    (3, -2, 7),
    (3, -1, -7),
    (7, 123456, 1000000007),
    (1234567890123, 5, 1000000000039),
  ]:
    assert pow3(*args) == pow(*args), f"args={args}"


def test_nan_reductions():
  @par.jit
  def nan_ops(x):
    return (
      np.nansum(x),
      np.nansum(x, axis=1),
      np.nanmean(x),
      np.nanmean(x, axis=0),
      np.nanmin(x),
      np.nanmin(x, axis=1),
      np.nanmax(x),
      np.nanmax(x, axis=0),
      np.nanvar(x, ddof=1),
      np.nanstd(x, axis=1),
    )

  x = np.array([[1.0, np.nan, 3.0, 5.0], [np.nan, np.nan, np.nan, np.nan], [2.0, 4.0, np.nan, 8.0]])
  got = nan_ops(x)
  with np.errstate(all="ignore"):
    import warnings

    with warnings.catch_warnings():
      warnings.simplefilter("ignore", RuntimeWarning)
      exp = (
        np.nansum(x),
        np.nansum(x, axis=1),
        np.nanmean(x),
        np.nanmean(x, axis=0),
        np.nanmin(x),
        np.nanmin(x, axis=1),
        np.nanmax(x),
        np.nanmax(x, axis=0),
        np.nanvar(x, ddof=1),
        np.nanstd(x, axis=1),
      )
  for g, e in zip(got, exp, strict=True):
    np.testing.assert_allclose(g, e, rtol=1e-12, atol=1e-12, equal_nan=True)


def test_split_interp_isin_select_meshgrid_logspace():
  @par.jit
  def test_splits(x1, x2):
    a, b = np.split(x1, 2)
    c, d, e = np.array_split(x1, 3)
    p0, p1, p2 = np.split(x1, (2, 5))
    h0, h1 = np.hsplit(x2, 2)
    v0, v1 = np.vsplit(x2, 2)
    return a, b, c, d, e, p0, p1, p2, h0, h1, v0, v1

  x1 = np.arange(8.0)
  x2 = np.arange(16.0).reshape(4, 4)
  s_got = test_splits(x1, x2)
  s_exp = (
    *np.split(x1, 2),
    *np.array_split(x1, 3),
    *np.split(x1, (2, 5)),
    *np.hsplit(x2, 2),
    *np.vsplit(x2, 2),
  )
  for g, e in zip(s_got, s_exp, strict=True):
    np.testing.assert_array_equal(g, e)

  @par.jit
  def test_interp(xs, xp, fp):
    return (
      np.interp(xs, xp, fp),
      np.interp(xs, xp, fp, left=-10.0, right=99.0),
      np.interp(2.5, xp, fp),
    )

  xp = np.array([0.0, 1.0, 3.0, 6.0])
  fp = np.array([0.0, 2.0, 2.0, 11.0])
  xs = np.array([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.5, 6.0, 9.0, np.nan])
  i0, i1, i2 = test_interp(xs, xp, fp)
  np.testing.assert_allclose(i0, np.interp(xs, xp, fp), equal_nan=True)
  np.testing.assert_allclose(i1, np.interp(xs, xp, fp, left=-10.0, right=99.0), equal_nan=True)
  np.testing.assert_allclose(i2, np.interp(2.5, xp, fp))

  # AD through np.interp (leverages v1.55.9 searchsorted AD!)
  def interp_loss(fp_in):
    return np.sum(np.interp(np.array([0.5, 2.0, 4.5]), xp, fp_in) ** 2)

  np.testing.assert_allclose(par.grad(interp_loss)(fp), _fd_grad(interp_loss, fp), rtol=1e-5, atol=1e-5)

  @par.jit
  def test_isin(el, te):
    return np.isin(el, te), np.isin(el, te, invert=True)

  el = np.array([[1, 2, 3], [4, 5, 6]])
  te = np.array([2, 4, 6, 8])
  in0, in1 = test_isin(el, te)
  np.testing.assert_array_equal(in0, np.isin(el, te))
  np.testing.assert_array_equal(in1, np.isin(el, te, invert=True))
  # Empty test_elements must not OOB read
  in_e0, in_e1 = test_isin(el, np.array([], dtype=np.int64))
  np.testing.assert_array_equal(in_e0, np.zeros_like(el, dtype=bool))
  np.testing.assert_array_equal(in_e1, np.ones_like(el, dtype=bool))

  @par.jit
  def test_select(x):
    return np.select([x < 0.0, x < 3.0], [-x, x * 2.0], default=100.0)

  sx = np.array([-2.0, 0.0, 1.5, 3.0, 5.0])
  np.testing.assert_allclose(test_select(sx), np.select([sx < 0.0, sx < 3.0], [-sx, sx * 2.0], default=100.0))

  @par.jit
  def test_meshgrid(x, y):
    X, Y = np.meshgrid(x, y)
    Xi, Yi = np.meshgrid(x, y, indexing="ij")
    Xs, Ys = np.meshgrid(x, y, sparse=True)
    return X, Y, Xi, Yi, Xs, Ys

  mx = np.array([1.0, 2.0, 3.0])
  my = np.array([10.0, 20.0])
  mg_got = test_meshgrid(mx, my)
  mg_exp = (
    *np.meshgrid(mx, my),
    *np.meshgrid(mx, my, indexing="ij"),
    *np.meshgrid(mx, my, sparse=True),
  )
  for g, e in zip(mg_got, mg_exp, strict=True):
    np.testing.assert_array_equal(g, e)

  @par.jit
  def test_logspace():
    return np.logspace(0.0, 3.0, 4), np.logspace(1.0, 4.0, 4, base=2.0, endpoint=False)

  l0, l1 = test_logspace()
  np.testing.assert_allclose(l0, np.logspace(0.0, 3.0, 4))
  np.testing.assert_allclose(l1, np.logspace(1.0, 4.0, 4, base=2.0, endpoint=False))


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_cuda_simulator_parity_v15510(monkeypatch):
  """Verify GPU codegen & execution on the CUDA simulator for key v1.55.10 ops."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def gpu_bundle(u, s, x, xp, fp):
    c = (u < s).astype(np.float64)
    r = np.roll(x, 1)
    p = np.pad(r, (1, 1), mode="reflect")
    q = np.interp(x, xp, fp)
    m = np.select([x < 0.0, x > 2.0], [-x, x * 2.0], default=x)
    return np.sum(c) + np.sum(p) + np.sum(q) + np.sum(m) + float(np.nansum(x))

  u = np.array([0, 1, 1 << 63, (1 << 64) - 1], dtype=np.uint64)
  s = np.array([-1, 0, (1 << 63) - 1, -1], dtype=np.int64)
  x = np.array([-1.0, 0.5, 1.5, 3.0])
  xp = np.array([0.0, 1.0, 2.0])
  fp = np.array([0.0, 10.0, 20.0])

  cpu_res = gpu_bundle(u, s, x, xp, fp)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    gpu_res = gpu_bundle(u, s, x, xp, fp)
  np.testing.assert_allclose(gpu_res, cpu_res, rtol=1e-12, atol=1e-12)
