"""Tests for #690: np.linalg.slogdet (+ AD), np.histogram (array bins, weights, density),
np.median(axis/keepdims), np.nanprod, np.nanmedian, np.interp(period=...),
and parakeet.pandas Series.rolling(min_periods=...) / Series.ewm(adjust=..., min_periods=...).
"""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet import pandas as ppd


def _fd_grad(fn, x, eps=1e-6):
  out = np.zeros_like(x, dtype=np.float64)
  it = np.nditer(x, flags=["multi_index"])
  while not it.finished:
    idx = it.multi_index
    xp, xm = x.copy(), x.copy()
    xp[idx] += eps
    xm[idx] -= eps
    out[idx] = (float(fn(xp)) - float(fn(xm))) / (2 * eps)
    it.iternext()
  return out


# ---------------------------------------------------------------------------
# 1. np.linalg.slogdet (2-D, batched 3-D, singular, empty, grad & JVP)
# ---------------------------------------------------------------------------


def test_slogdet_and_autodiff():
  @par.jit
  def j_slogdet(a):
    return np.linalg.slogdet(a)

  rng = np.random.default_rng(10)
  a_pos = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 2.5]])
  a_neg = a_pos.copy()
  a_neg[0] = -a_neg[0]
  a_sing = np.array([[1.0, 2.0], [2.0, 4.0]])
  a_batch = rng.standard_normal((5, 4, 4)) + np.eye(4)[None, :, :] * 3.0

  for mat in (a_pos, a_neg, a_pos.astype(np.float32), a_batch):
    s_g, ld_g = j_slogdet(mat)
    s_r, ld_r = np.linalg.slogdet(mat)
    rtol = 1e-5 if mat.dtype == np.float32 else 1e-11
    np.testing.assert_allclose(s_g, s_r, rtol=rtol, atol=1e-6)
    np.testing.assert_allclose(ld_g, ld_r, rtol=rtol, atol=1e-6)

  # Singular matrix returns (0.0, -inf)
  s_s, ld_s = j_slogdet(a_sing)
  assert float(s_s) == 0.0 and np.isneginf(float(ld_s))

  # Empty 0x0 matrix returns (1.0, 0.0)
  s_e, ld_e = j_slogdet(np.empty((0, 0), dtype=np.float64))
  assert float(s_e) == 1.0 and float(ld_e) == 0.0

  # Reverse-mode grad and forward-mode JVP (2-D and batched 3-D)
  def loss_2d(a):
    _, ld = np.linalg.slogdet(a)
    return ld

  def loss_3d(a):
    _, ld = np.linalg.slogdet(a)
    return np.sum(ld * np.arange(1.0, 6.0))

  g2 = par.grad(loss_2d)(a_neg)
  np.testing.assert_allclose(g2, np.linalg.inv(a_neg).T, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(g2, _fd_grad(loss_2d, a_neg), rtol=1e-5, atol=1e-6)

  g3 = par.grad(loss_3d)(a_batch)
  np.testing.assert_allclose(g3, _fd_grad(loss_3d, a_batch), rtol=1e-5, atol=1e-5)

  da = rng.standard_normal((3, 3))
  (s_v, ld_v), (ds_v, dld_v) = par.jvp(lambda a: np.linalg.slogdet(a), (a_pos,), (da,))
  np.testing.assert_allclose(s_v, 1.0)
  np.testing.assert_allclose(ds_v, 0.0)
  np.testing.assert_allclose(dld_v, float(np.sum(np.linalg.inv(a_pos).T * da)), rtol=1e-10)


# ---------------------------------------------------------------------------
# 2. np.median(axis, keepdims), np.nanmedian, np.nanprod
# ---------------------------------------------------------------------------


def test_median_nanmedian_and_nanprod():
  @par.jit
  def j_med_all(x):
    return np.median(x)

  @par.jit
  def j_med_ax0(x):
    return np.median(x, axis=0)

  @par.jit
  def j_med_ax1_kd(x):
    return np.median(x, axis=1, keepdims=True)

  @par.jit
  def j_nanmed_all(x):
    return np.nanmedian(x)

  @par.jit
  def j_nanmed_ax1(x):
    return np.nanmedian(x, axis=1)

  @par.jit
  def j_nanmed_ax0_kd(x):
    return np.nanmedian(x, axis=0, keepdims=True)

  @par.jit
  def j_nanprod_all(x):
    return np.nanprod(x)

  @par.jit
  def j_nanprod_ax1(x):
    return np.nanprod(x, axis=1)

  rng = np.random.default_rng(11)
  x2 = rng.standard_normal((4, 7))
  np.testing.assert_allclose(j_med_all(x2), np.median(x2))
  np.testing.assert_allclose(j_med_ax0(x2), np.median(x2, axis=0))
  np.testing.assert_allclose(j_med_ax1_kd(x2), np.median(x2, axis=1, keepdims=True))
  assert np.isnan(j_med_all(np.empty(0, dtype=np.float64)))
  # Integer overflow avoidance (int16 max)
  xi16 = np.array([30000, 31000], dtype=np.int16)
  np.testing.assert_allclose(j_med_all(xi16), np.median(xi16))

  # NaN-aware median & product including an all-NaN row
  nx = np.array(
    [
      [5.0, np.nan, 1.0, 3.0],
      [np.nan, np.nan, np.nan, np.nan],
      [-2.0, 4.0, np.nan, 0.0],
      [2.0, 3.0, 4.0, 5.0],
    ],
    dtype=np.float64,
  )
  np.testing.assert_allclose(j_nanmed_all(nx), np.nanmedian(nx), equal_nan=True)
  np.testing.assert_allclose(j_nanmed_ax1(nx), np.nanmedian(nx, axis=1), equal_nan=True)
  np.testing.assert_allclose(j_nanmed_ax0_kd(nx), np.nanmedian(nx, axis=0, keepdims=True), equal_nan=True)
  assert np.isnan(j_nanmed_all(np.array([np.nan, np.nan])))

  np.testing.assert_allclose(j_nanprod_all(nx), np.nanprod(nx))
  np.testing.assert_allclose(j_nanprod_ax1(nx), np.nanprod(nx, axis=1))
  np.testing.assert_allclose(j_nanprod_all(np.array([np.nan, np.nan])), 1.0)


# ---------------------------------------------------------------------------
# 3. np.histogram (integer bins, array bin edges, range, weights, density)
# ---------------------------------------------------------------------------


def test_histogram_array_bins_weights_and_density():
  @par.jit
  def h_int(x):
    return np.histogram(x, bins=4)

  @par.jit
  def h_int_range(x):
    return np.histogram(x, bins=4, range=(0.0, 4.0))

  @par.jit
  def h_edges(x, b):
    return np.histogram(x, bins=b)

  @par.jit
  def h_weights(x, b, w):
    return np.histogram(x, bins=b, weights=w)

  @par.jit
  def h_density(x, b):
    return np.histogram(x, bins=b, density=True)

  @par.jit
  def h_density_w(x, b, w):
    return np.histogram(x, bins=b, weights=w, density=True)

  x = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, -1.0, 4.0, np.nan])
  b_nonunif = np.array([0.0, 0.5, 2.0, 3.0])
  w = np.array([1.0, 2.0, 0.5, 1.5, 3.0, 4.0, 10.0, 10.0, 99.0])

  x_clean = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
  c_g, e_g = h_int(x_clean)
  c_r, e_r = np.histogram(x_clean, bins=4)
  np.testing.assert_array_equal(c_g, c_r)
  np.testing.assert_allclose(e_g, e_r)

  c_g, e_g = h_int_range(x)
  c_r, e_r = np.histogram(x, bins=4, range=(0.0, 4.0))
  np.testing.assert_array_equal(c_g, c_r)
  np.testing.assert_allclose(e_g, e_r)

  # Non-uniform bin edges with exact right-edge (3.0) included in last bin, out-of-range & NaN ignored
  c_g, e_g = h_edges(x, b_nonunif)
  c_r, e_r = np.histogram(x, bins=b_nonunif)
  np.testing.assert_array_equal(c_g, c_r)
  np.testing.assert_allclose(e_g, e_r)

  c_g, e_g = h_weights(x, b_nonunif, w)
  c_r, e_r = np.histogram(x, bins=b_nonunif, weights=w)
  np.testing.assert_allclose(c_g, c_r)
  np.testing.assert_allclose(e_g, e_r)

  c_g, e_g = h_density(x, b_nonunif)
  c_r, e_r = np.histogram(x, bins=b_nonunif, density=True)
  np.testing.assert_allclose(c_g, c_r)
  np.testing.assert_allclose(e_g, e_r)

  c_g, e_g = h_density_w(x, b_nonunif, w)
  c_r, e_r = np.histogram(x, bins=b_nonunif, weights=w, density=True)
  np.testing.assert_allclose(c_g, c_r)

  # Non-monotonic bins raise ValueError
  with pytest.raises(ValueError, match="monotonically"):
    h_edges(x_clean, np.array([0.0, 2.0, 1.0, 3.0]))


# ---------------------------------------------------------------------------
# 4. np.interp(period=...)
# ---------------------------------------------------------------------------


def test_interp_period():
  @par.jit
  def j_interp_p(x, xp, fp):
    return np.interp(x, xp, fp, period=360.0)

  @par.jit
  def j_interp_p_scalar(x, xp, fp):
    return np.interp(x, xp, fp, period=2.0 * np.pi)

  xs = np.array([-180.0, -45.0, 0.0, 90.0, 270.0, 360.0, 450.0, np.nan])
  xp = np.array([180.0, 0.0, 90.0])  # intentionally unsorted modulo period
  fp = np.array([1.0, 0.0, 0.5])
  np.testing.assert_allclose(j_interp_p(xs, xp, fp), np.interp(xs, xp, fp, period=360.0), equal_nan=True)

  # Single sample point with period
  np.testing.assert_allclose(
    j_interp_p(np.array([-10.0, 0.0, 500.0]), np.array([45.0]), np.array([7.0])),
    np.interp(np.array([-10.0, 0.0, 500.0]), np.array([45.0]), np.array([7.0]), period=360.0),
  )

  # Scalar query with period = 2*pi
  xp2 = np.array([0.0, np.pi / 2.0, np.pi, 1.5 * np.pi])
  fp2 = np.array([0.0, 1.0, 0.0, -1.0])
  np.testing.assert_allclose(
    j_interp_p_scalar(-0.5, xp2, fp2),
    np.interp(-0.5, xp2, fp2, period=2.0 * np.pi),
  )


# ---------------------------------------------------------------------------
# 5. parakeet.pandas Rolling(min_periods=...) and EWM(adjust=..., min_periods=...)
# ---------------------------------------------------------------------------


def test_pandas_rolling_min_periods_and_ewm_adjust():
  s = ppd.Series(np.array([1.0, np.nan, 3.0, 4.0, 5.0]))

  # Eager Python execution
  np.testing.assert_allclose(s.rolling(3, min_periods=1).mean().values, [1.0, 1.0, 2.0, 3.5, 4.0], equal_nan=True)
  np.testing.assert_allclose(s.rolling(3, min_periods=2).sum().values, [np.nan, np.nan, 4.0, 7.0, 12.0], equal_nan=True)
  np.testing.assert_allclose(s.rolling(3, min_periods=1).min().values, [1.0, 1.0, 1.0, 3.0, 3.0], equal_nan=True)
  np.testing.assert_allclose(s.rolling(3, min_periods=1).max().values, [1.0, 1.0, 3.0, 4.0, 5.0], equal_nan=True)
  np.testing.assert_allclose(
    s.rolling(3, min_periods=2).var(ddof=1).values, [np.nan, np.nan, 2.0, 0.5, 1.0], equal_nan=True
  )

  # Compiled @par.jit execution
  @par.jit
  def j_roll_ewm(ser):
    r = ser.rolling(3, min_periods=1).mean()
    e = ser.ewm(alpha=0.5, adjust=True, min_periods=2).mean()
    return r.values, e.values

  r_c, e_c = j_roll_ewm(s)
  np.testing.assert_allclose(r_c, [1.0, 1.0, 2.0, 3.5, 4.0], equal_nan=True)

  # Exact adjust=True EWM with NaN & min_periods=2 on [1.0, 2.0, nan, 4.0]
  s_ew = ppd.Series(np.array([1.0, 2.0, np.nan, 4.0]))
  e_adj = s_ew.ewm(alpha=0.5, adjust=True).mean().values
  ref_ew = np.array([1.0, 5.0 / 3.0, 5.0 / 3.0, 4.625 / 1.375])
  np.testing.assert_allclose(e_adj, ref_ew, rtol=1e-12)

  # min_periods=2 masks t=0 (count=1) to NaN
  e_mp2 = s_ew.ewm(alpha=0.5, adjust=True, min_periods=2).mean().values
  np.testing.assert_allclose(e_mp2, [np.nan, 5.0 / 3.0, 5.0 / 3.0, 4.625 / 1.375], equal_nan=True)

  # Compiled check on s: [1.0, nan, 3.0, 4.0, 5.0] with alpha=0.5, min_periods=2
  # t0: num=1, den=1 (cnt=1 -> nan); t1(nan): num=0.5, den=0.5 (cnt=1 -> nan);
  # t2: num=0.25+3=3.25, den=0.25+1=1.25 -> 2.6;
  # t3: num=1.625+4=5.625, den=0.625+1=1.625;
  # t4: num=2.8125+5=7.8125, den=0.8125+1=1.8125
  np.testing.assert_allclose(e_c, [np.nan, np.nan, 3.25 / 1.25, 5.625 / 1.625, 7.8125 / 1.8125], equal_nan=True)
