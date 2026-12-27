"""Tests for multi-variable affine interval bounds elimination, float64 SIMD
exp/log/tanh lowering and accuracy, and binary-search delayed array cost/roots."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet import pandas as ppd


@par.jit
def _conv3x3(x, w):
  def pixel(i, j):
    total = 0.0
    for a in range(3):
      for b in range(3):
        total += w[a, b] * x[i - a + 1, j - b + 1]
    return total

  return np.array([[pixel(i, j) for j in range(1, x.shape[1] - 1)] for i in range(1, x.shape[0] - 1)])


@par.jit
def _conv5x5(x, w):
  def pixel(i, j):
    total = 0.0
    for a in range(5):
      for b in range(5):
        total += w[a, b] * x[i - a + 2, j - b + 2]
    return total

  return np.array([[pixel(i, j) for j in range(2, x.shape[1] - 2)] for i in range(2, x.shape[0] - 2)])


@par.jit
def _strided_2i_plus_k(x):
  m = x.shape[0] // 2
  out = np.empty(m, dtype=np.float64)
  for i in range(m):
    s = 0.0
    for k in range(2):
      s += x[2 * i + k]
    out[i] = s
  return out


@par.jit
def _triangular_inner_bound(x):
  n = x.shape[0]
  out = np.zeros(n, dtype=np.float64)
  for i in range(n):
    s = 0.0
    for k in range(n - 1 - i):
      s += x[i + 1 + k]
    out[i] = s
  return out


@par.jit
def _oob_stencil(x):
  n = x.shape[0]
  out = np.zeros(max(n - 2, 0), dtype=np.float64)
  for i in range(n - 2):
    s = 0.0
    for a in range(4):
      # At i = n - 3, a = 0 -> i + 3 = n (out of bounds!)
      s += x[i + 3 - a]
    out[i] = s
  return out


def _worker_body(src: str) -> str:
  idx = src.find("static void parakeet_body_0(")
  assert idx != -1
  end = src.find("PARAKEET_EXPORT", idx)
  return src[idx:end]


def test_multivar_stencil_and_triangular_bounds_elimination():
  rng = np.random.default_rng(7)
  img = rng.random((32, 32), dtype=np.float64)
  w3 = rng.random((3, 3), dtype=np.float64)
  w5 = rng.random((5, 5), dtype=np.float64)

  with par.options(backend="multicore", num_threads=2):
    got3 = np.asarray(_conv3x3(img, w3))
    wsrc3 = _worker_body(_conv3x3.specialize(img, w3).source)
    got5 = np.asarray(_conv5x5(img, w5))
    wsrc5 = _worker_body(_conv5x5.specialize(img, w5).source)

  ref3 = sum(w3[a, b] * img[2 - a : 32 - a, 2 - b : 32 - b] for a in range(3) for b in range(3))
  ref5 = sum(w5[a, b] * img[4 - a : 32 - a, 4 - b : 32 - b] for a in range(5) for b in range(5))
  np.testing.assert_allclose(got3, ref3, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(got5, ref5, rtol=1e-12, atol=1e-12)

  # Zero inner-loop bounds checks and zero negative-index selects in stencil workers
  assert "parakeet_fail" not in wsrc3
  assert " ? " not in wsrc3
  assert "parakeet_fail" not in wsrc5
  assert " ? " not in wsrc5

  # Strided and triangular loops keep exact numerical results without inner checks
  v = rng.random(40, dtype=np.float64)
  with par.options(backend="c"):
    got_st = np.asarray(_strided_2i_plus_k(v))
    got_tr = np.asarray(_triangular_inner_bound(v))
  np.testing.assert_allclose(got_st, v.reshape(-1, 2).sum(axis=1), rtol=1e-12)
  ref_tr = np.array([v[i + 1 :].sum() for i in range(len(v))], dtype=np.float64)
  np.testing.assert_allclose(got_tr, ref_tr, rtol=1e-12)

  # Soundness: genuinely out-of-bounds stencil MUST still raise IndexError
  with pytest.raises(IndexError):
    _oob_stencil(np.arange(10, dtype=np.float64))


@par.jit
def _f64_exp(x):
  return np.exp(x)


@par.jit
def _f64_log(x):
  return np.log(x)


@par.jit
def _f64_tanh(x):
  return np.tanh(x)


@par.jit
def _f64_select_math(x):
  def _elem(i):
    v = x[i]
    return np.exp(-v) if v > 0.0 else np.tanh(v)

  return par.imap(_elem, x.shape[0])


def test_f64_simd_exp_log_tanh_accuracy_and_select_hoisting():
  exp_xs = np.concatenate(
    [
      np.linspace(-746.0, 711.0, 40000),
      np.linspace(-1.0, 1.0, 10000),
      np.array(
        [
          -np.inf,
          -745.2,
          -745.1332191019412,
          -744.44,
          -709.0,
          -0.0,
          0.0,
          709.7827128933839,
          709.7827128933841,
          710.0,
          np.inf,
          np.nan,
        ]
      ),
    ]
  )
  log_xs = np.concatenate(
    [
      np.exp(np.linspace(-744.0, 709.0, 40000)),
      np.linspace(0.5, 2.0, 10000),
      np.array(
        [
          -np.inf,
          -1.0,
          -0.0,
          0.0,
          np.finfo(np.float64).smallest_subnormal,
          1e-315,
          2.225073858507201e-308,
          2.2250738585072014e-308,
          1.0,
          np.finfo(np.float64).max,
          np.inf,
          np.nan,
        ]
      ),
    ]
  )
  tanh_xs = np.concatenate(
    [
      np.linspace(-25.0, 25.0, 40000),
      np.linspace(-1.0, 1.0, 10000),
      np.array([-np.inf, -20.0, -19.07, -0.5, -1e-10, -0.0, 0.0, 1e-10, 0.5, 19.07, 20.0, np.inf, np.nan]),
    ]
  )

  with par.options(backend="multicore", num_threads=2):
    for fn, npfn, xs, helper, max_ulp_lim in (
      (_f64_exp, np.exp, exp_xs, "parakeet_simd_exp(", 2.0),
      (_f64_log, np.log, log_xs, "parakeet_simd_log(", 2.0),
      (_f64_tanh, np.tanh, tanh_xs, "parakeet_simd_tanh(", 3.0),
    ):
      got = np.asarray(fn(xs))
      wsrc = _worker_body(fn.specialize(xs).source)
      assert helper in wsrc
      with np.errstate(all="ignore"):
        ref = npfn(xs)
      assert np.array_equal(np.isnan(got), np.isnan(ref))
      assert np.array_equal(np.isinf(got), np.isinf(ref))
      assert np.array_equal(np.sign(got[np.isinf(ref)]), np.sign(ref[np.isinf(ref)]))
      assert np.array_equal(got[ref == 0.0], ref[ref == 0.0])
      fin = np.isfinite(ref) & (ref != 0.0)
      ulps = np.abs(got[fin] - ref[fin]) / np.spacing(np.abs(ref[fin]))
      assert float(ulps.max()) <= max_ulp_lim

    # Signed zero preserved by tanh
    z_out = np.asarray(_f64_tanh(np.array([-0.0, 0.0])))
    assert np.array_equal(np.signbit(z_out), [True, False])

    # Float64 select-math hoisting emits hoisted temporaries inside SIMD loops
    sel_x = np.linspace(-3.0, 3.0, 256)
    sel_got = np.asarray(_f64_select_math(sel_x))
    sel_ref = np.where(sel_x > 0.0, np.exp(-sel_x), np.tanh(sel_x))
    np.testing.assert_allclose(sel_got, sel_ref, rtol=1e-14, atol=1e-14)
    sel_wsrc = _worker_body(_f64_select_math.specialize(sel_x).source)
    assert "double _sm_" in sel_wsrc


@par.jit
def _multiuse_searchsorted(a, v):
  pos = np.searchsorted(a, v, side="right") - 1
  ok = pos >= 0
  idx = np.where(ok, pos, 0)
  return ok, a[idx]


@par.jit
def _searchsorted_aliasing(a, v):
  buf = a.copy()
  pos = np.searchsorted(buf, v, side="left")
  buf[0] = 999999
  return pos


@par.jit
def _merge_asof_smoke(trades, quotes):
  joined = ppd.merge_asof(trades, quotes, on="ts", direction="backward")
  return joined.assign(slippage=joined["trade_px"] - joined["quote_px"])


def test_searchsorted_single_loop_and_aliasing_soundness():
  rng = np.random.default_rng(11)
  a = np.cumsum(rng.integers(1, 10, size=256, dtype=np.int64))
  v = np.cumsum(rng.integers(1, 10, size=256, dtype=np.int64)) - 5

  with par.options(backend="multicore", num_threads=2):
    ok, vals = _multiuse_searchsorted(a, v)
    src = _multiuse_searchsorted.specialize(a, v).source
    # Binary search loop must not be duplicated across multiple uses of pos
    assert _worker_body(src).count("for (;;)") == 1

    ref_pos = np.searchsorted(a, v, side="right") - 1
    ref_ok = ref_pos >= 0
    np.testing.assert_array_equal(np.asarray(ok), ref_ok)
    np.testing.assert_array_equal(np.asarray(vals), a[np.where(ref_ok, ref_pos, 0)])

    # Aliasing soundness: mutating buf after np.searchsorted must not affect pos
    pos_got = np.asarray(_searchsorted_aliasing(a, v))
    np.testing.assert_array_equal(pos_got, np.searchsorted(a, v, side="left"))

    # merge_asof must also emit only 1 binary search loop per row
    pt = ppd.DataFrame.from_dict({"ts": v, "trade_px": rng.random(len(v))})
    pq = ppd.DataFrame.from_dict({"ts": a, "quote_px": rng.random(len(a))})
    out = _merge_asof_smoke(pt, pq)
    asof_src = _merge_asof_smoke.specialize(pt, pq).source
    assert _worker_body(asof_src).count("for (;;)") == 1
    assert np.array_equal(np.asarray(out["slippage"].values.valid), ref_ok)
