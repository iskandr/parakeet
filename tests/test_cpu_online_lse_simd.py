"""Regression and IEEE-754 soundness tests for CPU L1-chunked SIMD online_lse lowering."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par


@par.jit
def _lse_1d(x):
  m = np.max(x)
  return m + np.log(np.sum(np.exp(x - m)))


@par.jit
def _lse_2d_row(x):
  m = np.max(x, axis=-1)
  return m + np.log(np.sum(np.exp(x - m[:, None]), axis=-1))


@par.jit
def _lse_2d_col(x):
  m = np.max(x, axis=0)
  return m + np.log(np.sum(np.exp(x - m[None, :]), axis=0))


@par.jit
def _lse_3d_axes12(x):
  m = np.max(x, axis=(1, 2))
  return m + np.log(np.sum(np.exp(x - m[:, None, None]), axis=(1, 2)))


@par.jit
def _weighted_lse_row(x, w):
  m = np.max(x, axis=-1)
  return m + np.log(np.sum(w * np.exp(x - m[:, None]), axis=-1))


@par.jit
def _softmax_row(x):
  m = np.max(x, axis=-1, keepdims=True)
  e = np.exp(x - m)
  return e / np.sum(e, axis=-1, keepdims=True)


@par.jit
def _lse_custom_body(a, b):
  v = a * b + np.sin(a)
  m = np.max(v, axis=-1)
  return m + np.log(np.sum(np.exp(v - m[:, None]), axis=-1))


@par.jit
def _user_guarded_online_lse_1d(x):
  def _comb(a, b):
    ma, sa = a
    mb, sb = b
    m = np.maximum(ma, mb)
    both_ni = m == np.float32(-np.inf)
    da = np.where(both_ni, np.float32(-np.inf), ma - m)
    db = np.where(both_ni, np.float32(-np.inf), mb - m)
    return (m, sa * np.exp(da) + sb * np.exp(db))

  return par.fold(lambda v: (v, np.float32(1.0)), _comb, x, init=(np.float32(-np.inf), np.float32(0.0)))


@par.jit
def _user_unguarded_online_lse_1d(x):
  def _comb(a, b):
    ma, sa = a
    mb, sb = b
    m = np.maximum(ma, mb)
    return (m, sa * np.exp(ma - m) + sb * np.exp(mb - m))

  return par.fold(lambda v: (v, np.float32(1.0)), _comb, x)


@par.jit
def _user_weighted_online_lse_1d(x):
  def _comb(a, b):
    ma, sa = a
    mb, sb = b
    m = np.maximum(ma, mb)
    both_ni = m == np.float32(-np.inf)
    da = np.where(both_ni, np.float32(-np.inf), ma - m)
    db = np.where(both_ni, np.float32(-np.inf), mb - m)
    return (m, sa * np.exp(da) + sb * np.exp(db))

  return par.fold(
    lambda v: (v, np.float32(0.25) * np.sin(v) + np.float32(1.5)),
    _comb,
    x,
    init=(np.float32(-np.inf), np.float32(0.0)),
  )


@par.jit
def _user_scaled_temp_lse_1d(x):
  def _comb(a, b):
    ma, sa = a
    mb, sb = b
    m = np.maximum(ma, mb)
    return (m, sa * np.exp(np.float32(2.0) * (ma - m)) + sb * np.exp(np.float32(2.0) * (mb - m)))

  return par.fold(lambda v: (v, np.float32(1.0)), _comb, x)


def _ref_lse(x, axis=None):
  x = np.asarray(x)
  m = np.max(x, axis=axis)
  if axis is None:
    return m + np.log(np.sum(np.exp(x - m)))
  if isinstance(axis, tuple):
    m_exp = np.expand_dims(m, axis=axis)
  else:
    m_exp = np.expand_dims(m, axis=axis)
  return m + np.log(np.sum(np.exp(x - m_exp), axis=axis))


def _body_src(spec) -> str:
  src = spec.source
  idx = src.find("static void parakeet_body_")
  if idx < 0:
    idx = src.find("int32_t parakeet_entry")
  return src[idx:]


def test_chunked_simd_online_lse_codegen():
  rng = np.random.default_rng(0)
  z32 = rng.standard_normal((64, 512)).astype(np.float32)
  z64 = z32.astype(np.float64)
  _lse_2d_row(z32)
  _lse_2d_row(z64)
  bodies = [_body_src(spec) for spec in _lse_2d_row.specializations]
  assert any("parakeet_block_max_f32(" in s and "lse_x_" in s for s in bodies)
  assert any("parakeet_block_max_f64(" in s and "lse_x_" in s for s in bodies)

  # User-defined par.fold online LSE combiners (unit & non-unit weight) are recognized via general IR analysis.
  v32 = rng.standard_normal(512).astype(np.float32)
  _user_guarded_online_lse_1d(v32)
  us = _body_src(_user_guarded_online_lse_1d.specializations[-1])
  assert "parakeet_block_max_f32(" in us and "lse_x_" in us

  _user_weighted_online_lse_1d(v32)
  ws = _body_src(_user_weighted_online_lse_1d.specializations[-1])
  assert "parakeet_block_max_f32(" in ws and "lse_w_" in ws

  # Non-unit-temperature LSE combiner must NOT be lowered as unit-temperature online_lse.
  m_sc, s_sc = _user_scaled_temp_lse_1d(v32)
  sc_body = _body_src(_user_scaled_temp_lse_1d.specializations[-1])
  assert "parakeet_block_max_f32(" not in sc_body
  ref_m = np.max(v32)
  ref_s = np.sum(np.exp(np.float32(2.0) * (v32 - ref_m)))
  np.testing.assert_allclose(m_sc, ref_m, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(s_sc, ref_s, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [1, 2, 3, 7, 8, 9, 15, 16, 255, 256, 257, 511, 512, 513, 2047, 2048, 2049, 4096])
def test_lse_1d_all_block_boundaries(dtype, n):
  rng = np.random.default_rng(n)
  x = rng.standard_normal(n).astype(dtype)
  got = _lse_1d(x)
  ref = _ref_lse(x)
  tol = 1e-4 if dtype is np.float32 else 1e-11
  np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_lse_2d_row_col_3d_and_strided(dtype):
  rng = np.random.default_rng(7)
  z = rng.standard_normal((33, 515)).astype(dtype)
  tol = 1e-4 if dtype is np.float32 else 1e-11
  np.testing.assert_allclose(_lse_2d_row(z), _ref_lse(z, axis=-1), rtol=tol, atol=tol)
  np.testing.assert_allclose(_lse_2d_col(z), _ref_lse(z, axis=0), rtol=tol, atol=tol)
  # Non-contiguous / negative-stride views
  z_rev = z[::-1, ::-2]
  np.testing.assert_allclose(_lse_2d_row(z_rev), _ref_lse(z_rev, axis=-1), rtol=tol, atol=tol)
  # Multi-axis 3D reduction (len(shape) == 2)
  z3 = rng.standard_normal((5, 17, 33)).astype(dtype)
  np.testing.assert_allclose(_lse_3d_axes12(z3), _ref_lse(z3, axis=(1, 2)), rtol=tol, atol=tol)
  # Non-trivial body expression
  a = rng.standard_normal((16, 300)).astype(dtype)
  b = rng.standard_normal((16, 300)).astype(dtype)
  np.testing.assert_allclose(_lse_custom_body(a, b), _ref_lse(a * b + np.sin(a), axis=-1), rtol=tol, atol=tol)
  # Softmax row parity
  sm_ref = np.exp(z - z.max(axis=-1, keepdims=True))
  sm_ref = sm_ref / sm_ref.sum(axis=-1, keepdims=True)
  np.testing.assert_allclose(_softmax_row(z), sm_ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_lse_ieee754_infinities_nans_and_extremes(dtype):
  tol = 1e-4 if dtype is np.float32 else 1e-11
  neg_inf = dtype(-np.inf)
  pos_inf = dtype(np.inf)
  nan_val = dtype(np.nan)

  # 1. All -inf across serial, single-element, block-boundary, and parallel sizes
  for n in (1, 2, 256, 257, 3000):
    arr = np.full(n, neg_inf, dtype=dtype)
    got = _lse_1d(arr)
    ref = _lse_1d(arr, _backend="python")
    assert np.isnan(got) == np.isnan(ref)
    if not np.isnan(ref):
      assert got == ref

  # 2. First 256 elements all -inf, element 256 finite (all-(-inf) block -> finite block)
  arr = np.full(257, neg_inf, dtype=dtype)
  arr[256] = dtype(3.25)
  np.testing.assert_allclose(_lse_1d(arr), dtype(3.25), rtol=tol, atol=tol)

  # 3. First block finite, second block all -inf (finite block -> all-(-inf) block)
  arr = np.full(512, neg_inf, dtype=dtype)
  arr[5] = dtype(-4.5)
  arr[100] = dtype(-4.5)
  np.testing.assert_allclose(_lse_1d(arr), dtype(-4.5 + np.log(2.0)), rtol=tol, atol=tol)

  # 4. Large parallel reduction with first 2048 elements all -inf, last element finite
  arr = np.full(3000, neg_inf, dtype=dtype)
  arr[2999] = dtype(1.5)
  np.testing.assert_allclose(_lse_1d(arr), dtype(1.5), rtol=tol, atol=tol)

  # 5. +inf in various positions (lone element, block 0, tail element at 256)
  for n, pos in ((1, 0), (2, 0), (257, 0), (257, 256), (3000, 2999)):
    arr = np.zeros(n, dtype=dtype)
    arr[pos] = pos_inf
    got = _lse_1d(arr)
    ref = _lse_1d(arr, _backend="python")
    assert np.isnan(got) == np.isnan(ref)
    if not np.isnan(ref):
      assert got == ref

  # 6. NaN propagation at every lane position (vector lanes 0..7 + scalar tail + second block)
  for pos in (0, 1, 3, 7, 8, 255, 256, 260):
    arr = np.linspace(-2.0, 2.0, 265, dtype=dtype)
    arr[pos] = nan_val
    assert np.isnan(_lse_1d(arr)), f"NaN lost at pos={pos} dtype={dtype}"

  # 7. NaN must dominate +inf
  arr = np.zeros(260, dtype=dtype)
  arr[10] = pos_inf
  arr[250] = nan_val
  assert np.isnan(_lse_1d(arr))

  # 8. Extreme finite dynamic range and signed zeros
  big = dtype(1e30 if dtype is np.float32 else 1e200)
  arr = np.full(260, -big, dtype=dtype)
  arr[130] = big
  np.testing.assert_allclose(_lse_1d(arr), big, rtol=tol, atol=tol)

  zeros_neg = np.full(260, dtype(-0.0), dtype=dtype)
  np.testing.assert_allclose(_lse_1d(zeros_neg), dtype(np.log(260.0)), rtol=tol, atol=tol)

  # 9. Empty unseeded reduction still raises ValueError
  with pytest.raises(ValueError):
    _lse_1d(np.empty(0, dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_weighted_lse_and_edge_cases(dtype):
  rng = np.random.default_rng(11)
  x = rng.standard_normal((12, 300)).astype(dtype)
  w = np.abs(rng.standard_normal((12, 300)).astype(dtype)) + dtype(0.05)
  # Include an all-(-inf) first block with finite tail, and a row with all -inf + NaN weight
  x[0, :256] = dtype(-np.inf)
  x[0, 256] = dtype(2.0)
  w[0, 256] = dtype(3.0)
  x[1, :] = dtype(-np.inf)
  w[1, 5] = dtype(np.nan)
  got = _weighted_lse_row(x, w)
  ref = _weighted_lse_row(x, w, _backend="python")
  tol = 1e-4 if dtype is np.float32 else 1e-11
  np.testing.assert_allclose(got[~np.isnan(ref)], ref[~np.isnan(ref)], rtol=tol, atol=tol)
  assert np.array_equal(np.isnan(got), np.isnan(ref))


def test_user_guarded_and_unguarded_online_lse_combiners():
  rng = np.random.default_rng(19)
  x = rng.standard_normal(513).astype(np.float32)

  # Guarded seeded combiner: empty -> (-inf, 0.0), all -inf -> (-inf, 0.0), finite -> exact match
  m_e, s_e = _user_guarded_online_lse_1d(np.empty(0, dtype=np.float32))
  assert m_e == np.float32(-np.inf) and s_e == np.float32(0.0)

  m_ni, s_ni = _user_guarded_online_lse_1d(np.full(300, np.float32(-np.inf), dtype=np.float32))
  assert m_ni == np.float32(-np.inf) and s_ni == np.float32(0.0)

  m_ni1, s_ni1 = _user_guarded_online_lse_1d(np.array([np.float32(-np.inf)], dtype=np.float32))
  assert m_ni1 == np.float32(-np.inf) and s_ni1 == np.float32(0.0)

  m_g, s_g = _user_guarded_online_lse_1d(x)
  ref_m = np.max(x)
  ref_s = np.sum(np.exp(x - ref_m))
  np.testing.assert_allclose(m_g, ref_m, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(s_g, ref_s, rtol=1e-4, atol=1e-4)

  # Unguarded unseeded combiner: [-inf] -> (-inf, 1.0), [-inf, -inf] -> (-inf, NaN)
  m_u1, s_u1 = _user_unguarded_online_lse_1d(np.array([np.float32(-np.inf)], dtype=np.float32))
  assert m_u1 == np.float32(-np.inf) and s_u1 == np.float32(1.0)

  m_u2, s_u2 = _user_unguarded_online_lse_1d(np.full(300, np.float32(-np.inf), dtype=np.float32))
  assert m_u2 == np.float32(-np.inf) and np.isnan(s_u2)

  m_uf, s_uf = _user_unguarded_online_lse_1d(x)
  np.testing.assert_allclose(m_uf, ref_m, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(s_uf, ref_s, rtol=1e-4, atol=1e-4)


def test_sinkhorn_and_ad_parity():
  from examples.diverse_algorithms import sinkhorn_online_par, sinkhorn_precomp_numpy

  rng = np.random.default_rng(23)
  x = rng.standard_normal((128, 16)).astype(np.float32)
  y = rng.standard_normal((128, 16)).astype(np.float32)
  for fn in (sinkhorn_precomp_numpy, sinkhorn_online_par):
    f_ref, g_ref = fn(x, y, 0.1, 10, _backend="python")
    f_got, g_got = fn(x, y, 0.1, 10)
    np.testing.assert_allclose(f_got, f_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(g_got, g_ref, rtol=1e-4, atol=1e-4)

  @par.jit
  def loss_lse(z):
    m = np.max(z, axis=-1)
    return np.sum(m + np.log(np.sum(np.exp(z - m[:, None]), axis=-1)))

  grad_lse = par.grad(loss_lse)
  for dtype in (np.float32, np.float64):
    z = rng.standard_normal((16, 300)).astype(dtype)
    g = grad_lse(z)
    sm = np.exp(z - z.max(axis=-1, keepdims=True))
    sm = sm / sm.sum(axis=-1, keepdims=True)
    tol = 1e-4 if dtype is np.float32 else 1e-11
    np.testing.assert_allclose(g, sm, rtol=tol, atol=tol)
