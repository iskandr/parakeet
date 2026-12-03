"""Adversarial semantic-deviation test suite for Parakeet under default ``fast_math=False``.

Systematically probes compiled ``@par.jit`` execution against NumPy across
``backend="c"``, ``backend="multicore"``, and the POSIX CUDA simulator for:
1. Integer overflow & two's-complement wraparound (int8/16/32/64).
2. IEEE-754 floating-point edge cases (NaN, +/-inf, signed zero, subnormals,
   extreme dynamic range, fractional/signed Lp, strict left-to-right cancellation).
3. Boundary, degenerate, and prime/odd SIMD-tail shapes.
4. Aliased buffers, view mutation, overlapping slices, and fusion/reassociate safety.
5. Gather, scatter (duplicate targets & last-write-wins), and pairwise/VJP indexing.
6. Mixed multi-monoid reductions (sum, prod, min, max, Welford var) on CPU & CUDA sim.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir

_BACKENDS = ["c", "multicore"]
_SKIP_NON_POSIX = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX")
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _assert_ieee_equal(got, ref, *, rtol: float = 1e-12, atol: float = 0.0, check_signed_zero: bool = False):
  """Compare ``got`` and ``ref`` with strict NaN, +/-inf, and optional signed-zero parity."""
  g = np.asarray(got)
  r = np.asarray(ref)
  assert g.shape == r.shape, f"shape mismatch: got {g.shape}, expected {r.shape}"
  np.testing.assert_array_equal(np.isnan(g), np.isnan(r), err_msg=f"NaN mask mismatch: got={g!r}, ref={r!r}")
  np.testing.assert_array_equal(np.isposinf(g), np.isposinf(r), err_msg=f"+inf mismatch: got={g!r}, ref={r!r}")
  np.testing.assert_array_equal(np.isneginf(g), np.isneginf(r), err_msg=f"-inf mismatch: got={g!r}, ref={r!r}")
  finite = np.isfinite(r)
  if np.any(finite):
    np.testing.assert_allclose(g[finite], r[finite], rtol=rtol, atol=atol)
  if check_signed_zero:
    zero_mask = r == 0
    if np.any(zero_mask):
      np.testing.assert_array_equal(
        np.signbit(g[zero_mask]),
        np.signbit(r[zero_mask]),
        err_msg=f"signed zero mismatch: got={g[zero_mask]!r}, ref={r[zero_mask]!r}",
      )


def _assert_finite_diff(fn, args, argnums, grads, *, eps: float = 1e-5, rtol: float = 1e-4, atol: float = 1e-4):
  args64 = [
    a.astype(np.float64) if isinstance(a, np.ndarray) and np.issubdtype(a.dtype, np.floating) else a for a in args
  ]
  if not isinstance(argnums, tuple):
    argnums = (argnums,)
    grads = (grads,)
  for an, g in zip(argnums, grads, strict=True):
    arr = args64[an]
    idxs = np.linspace(0, arr.size - 1, min(16, arr.size), dtype=int)
    for flat_i in idxs:
      delta = np.zeros_like(arr)
      delta.ravel()[flat_i] = eps
      xp = list(args64)
      xm = list(args64)
      xp[an] = arr + delta
      xm[an] = arr - delta
      num = (float(fn(*xp)) - float(fn(*xm))) / (2.0 * eps)
      got = float(g.ravel()[flat_i])
      np.testing.assert_allclose(got, num, rtol=rtol, atol=atol, err_msg=f"arg {an} flat idx {flat_i}")


# ===========================================================================
# Module-level compiled kernels (reused across parametrized test cases)
# ===========================================================================


@par.jit
def _sq_elem(x):
  return x * x


@par.jit
def _sum_sq(x):
  return np.sum(x * x)


@par.jit
def _reduce_add_sq(x):
  return par.reduce(par.add, x * x)


@par.jit
def _rescaled_sq_lp(x):
  a = (x * x).astype(np.float64)
  return np.sum((a / np.max(a)) ** 2)


@par.jit
def _abs_elem(x):
  return np.abs(x)


@par.jit
def _l1_sum(x):
  return np.sum(np.abs(x))


@par.jit
def _abs_max_min(x):
  a = np.abs(x)
  return np.max(a), np.min(a)


@par.jit
def _rescaled_abs_lp2(x):
  a = np.abs(x).astype(np.float64)
  return np.sum((a / np.max(a)) ** 2)


@par.jit
def _rescaled_abs_lp3(x):
  a = np.abs(x).astype(np.float64)
  return np.sum((a / np.max(a)) ** 3)


@par.jit
def _prod_np(x):
  return np.prod(x)


@par.jit
def _prod_reduce(x):
  return par.reduce(par.multiply, x)


@par.jit
def _tropical_max_loop(a, b, s0):
  T = a.shape[0]
  out = np.empty_like(b)
  s = s0
  for t in range(T):
    s = np.maximum(a[t] + s, b[t])
    out[t] = s
  return out, s


@par.jit
def _tropical_min_loop(a, b, s0):
  T = a.shape[0]
  out = np.empty_like(b)
  s = s0
  for t in range(T):
    s = np.minimum(a[t] + s, b[t])
    out[t] = s
  return out, s


@par.jit
def _tropical_max_iscan(x, step, s0):
  return par.scan(lambda acc, v: np.maximum(acc + step, v), x, init=s0)


@par.jit
def _tropical_min_iscan(x, step, s0):
  return par.scan(lambda acc, v: np.minimum(acc + step, v), x, init=s0)


@par.jit
def _f_sum(x):
  return np.sum(x)


@par.jit
def _f_prod(x):
  return np.prod(x)


@par.jit
def _f_max(x):
  return np.max(x)


@par.jit
def _f_min(x):
  return np.min(x)


@par.jit
def _f_lse(x):
  m = np.max(x)
  return m + np.log(np.sum(np.exp(x - m)))


@par.jit
def _f_logaddexp(x):
  return par.reduce(np.logaddexp, x)


@par.jit
def _f_softmin(x):
  m = np.min(x)
  return m - np.log(np.sum(np.exp(m - x)))


@par.jit
def _f_softmax(x):
  m = np.max(x)
  e = np.exp(x - m)
  return e / np.sum(e)


@par.jit
def _f_argmax(x):
  return np.argmax(x)


@par.jit
def _f_argmin(x):
  return np.argmin(x)


@par.jit
def _f_mean_var(x):
  return np.mean(x), np.var(x)


@par.jit
def _f_var(x):
  return np.var(x)


@par.jit
def _f_shared_mean_var(x):
  mu = np.sum(x) / x.shape[0]
  v = np.sum((x - mu) * (x - mu)) / x.shape[0]
  return mu, v


@par.jit
def _f_welford_loop(x):
  n = x[0] * 0.0
  mean = x[0] * 0.0
  m2 = x[0] * 0.0
  for i in range(x.shape[0]):
    xi = x[i]
    n = n + 1.0
    delta = xi - mean
    mean = mean + delta / n
    delta2 = xi - mean
    m2 = m2 + delta * delta2
  return mean, m2 / n


@par.jit
def _f_welford_loop_zero_init(x):
  n = np.float64(0.0)
  mean = np.float64(0.0)
  m2 = np.float64(0.0)
  for i in range(x.shape[0]):
    xi = x[i]
    n = n + 1.0
    delta = xi - mean
    mean = mean + delta / n
    delta2 = xi - mean
    m2 = m2 + delta * delta2
  return mean, m2 / n


@par.jit
def _f_welford_loop_f32(x):
  n = np.float32(0.0)
  mean = np.float32(0.0)
  m2 = np.float32(0.0)
  for i in range(x.shape[0]):
    xi = x[i]
    n = n + np.float32(1.0)
    delta = xi - mean
    mean = mean + delta / n
    delta2 = xi - mean
    m2 = m2 + delta * delta2
  return mean, m2 / n


@par.jit
def _f_lp2(x):
  a = np.abs(x)
  m = np.max(a)
  return m * np.sqrt(np.sum((a / m) ** 2))


@par.jit
def _f_lp3(x):
  a = np.abs(x)
  m = np.max(a)
  return m * (np.sum((a / m) ** 3) ** (1.0 / 3.0))


@par.jit
def _weighted_lp(x, w):
  a = np.abs(x)
  return np.sum(w * ((a / np.max(a)) ** 2))


@par.jit
def _weighted_lse(x, w):
  m = np.max(x)
  return m + np.log(np.sum(w * np.exp(x - m)))


@par.jit
def _elem_neg(x):
  return -x


@par.jit
def _elem_recip_f32(x):
  return np.float32(1.0) / x


@par.jit
def _elem_recip_f64(x):
  return np.float64(1.0) / x


@par.jit
def _max_min_pair(x):
  return np.max(x), np.min(x)


@par.jit
def _naive_l2(x):
  return np.sqrt(np.sum(x * x))


@par.jit
def _frac_lp_half(x):
  a = np.abs(x)
  return np.sum((a / np.max(a)) ** 0.5)


@par.jit
def _frac_lp_tiny(x):
  a = np.abs(x)
  return np.sum((a / np.max(a)) ** 0.0001)


@par.jit
def _signed_p2(x):
  m = np.max(x)
  return np.sum((x / m) ** 2)


@par.jit
def _signed_p3(x):
  m = np.max(x)
  return np.sum((x / m) ** 3)


@par.jit
def _signed_p4(x):
  m = np.max(x)
  return np.sum((x / m) ** 4)


@par.jit
def _abs_p2(x):
  a = np.abs(x)
  return np.sum((a / np.max(a)) ** 2)


@par.jit
def _abs_p3(x):
  a = np.abs(x)
  return np.sum((a / np.max(a)) ** 3)


@par.jit
def _abs_p4(x):
  a = np.abs(x)
  return np.sum((a / np.max(a)) ** 4)


# ===========================================================================
# 1. Integer overflow & wraparound
# ===========================================================================


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize(
  "dtype,vals",
  [
    (np.int8, [12, -12, 16, -128, 127, 0, 1]),
    (np.int16, [200, -200, 256, -32768, 32767, 0, 1]),
    (np.int32, [50000, -50000, 46341, -2147483648, 2147483647, 0, 1]),
    (np.int64, [3037000500, -3037000500, 1 << 32, -(1 << 63), (1 << 63) - 1, 0, 1]),
  ],
)
def test_integer_square_and_sum_of_squares_wraparound(backend, dtype, vals):
  """Signed two's-complement x*x wraps negative; elementwise, reduction, and rescaled Lp must match NumPy."""
  x = np.array(vals, dtype=dtype)
  with np.errstate(over="ignore"):
    ref_sq = x * x
    ref_sum_sq = np.sum(ref_sq)
    ref_same_sq = ref_sq[0]
    for v in ref_sq[1:]:
      ref_same_sq = dtype(ref_same_sq + v)
    a_ref = ref_sq.astype(np.float64)
    ref_lp = float(np.sum((a_ref / np.max(a_ref)) ** 2))

  with par.options(backend=backend, fast_math=False, verify=True):
    np.testing.assert_array_equal(_sq_elem(x), ref_sq)
    assert int(_sum_sq(x)) == int(ref_sum_sq)
    assert int(_reduce_add_sq(x)) == int(ref_same_sq)
    _assert_ieee_equal(_rescaled_sq_lp(x), ref_lp, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_integer_abs_int_min_and_lp_wraparound(backend, dtype):
  """abs(INT_MIN) wraps to INT_MIN in two's-complement; L1/L2/Lp reductions must match NumPy."""
  info = np.iinfo(dtype)
  x = np.array([info.min, 0, 1, -1, info.max, -5, 7], dtype=dtype)

  with np.errstate(over="ignore"):
    ref_abs = np.abs(x)
    ref_l1 = np.sum(ref_abs)
    ref_max = np.max(ref_abs)
    ref_min = np.min(ref_abs)
    af = ref_abs.astype(np.float64)
    ref_lp2 = float(np.sum((af / np.max(af)) ** 2))
    ref_lp3 = float(np.sum((af / np.max(af)) ** 3))

  with par.options(backend=backend, fast_math=False, verify=True):
    np.testing.assert_array_equal(_abs_elem(x), ref_abs)
    assert int(_l1_sum(x)) == int(ref_l1)
    gmax, gmin = _abs_max_min(x)
    assert int(gmax) == int(ref_max)
    assert int(gmin) == int(ref_min)
    _assert_ieee_equal(_rescaled_abs_lp2(x), ref_lp2, rtol=1e-12, atol=1e-12)
    _assert_ieee_equal(_rescaled_abs_lp3(x), ref_lp3, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_integer_product_reduction_overflow(backend, dtype):
  """Signed integer product reductions must wrap identically to two's-complement NumPy."""
  x_odd = np.array([3, 5, -7, 11, 13, -17, 19, 23, 29, 31, -37], dtype=dtype)
  rng = np.random.default_rng(1001)
  x_long = (rng.integers(-3, 4, size=2053) * 2 + 1).astype(dtype)
  x_pow2 = np.full(70, 2, dtype=dtype)

  with np.errstate(over="ignore"):
    for arr in (x_odd, x_long, x_pow2):
      ref_np = np.prod(arr)
      ref_same = arr[0]
      for v in arr[1:]:
        ref_same = dtype(ref_same * v)
      with par.options(backend=backend, fast_math=False, verify=True):
        assert int(_prod_np(arr)) == int(ref_np)
        assert int(_prod_reduce(arr)) == int(ref_same)


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_integer_tropical_scans_wraparound(backend, dtype):
  """Tropical (max, +) and (min, +) scans on wrapping signed ints must preserve exact wraparound."""
  info = np.iinfo(dtype)
  T = 137  # spans multiple tile_scan chunks (64) + odd tail
  a_max = np.zeros(T, dtype=dtype)
  a_max[1] = dtype(1)
  a_max[65] = dtype(3)
  b_max = np.zeros(T, dtype=dtype)
  b_max[0] = dtype(5)
  b_max[64] = dtype(info.max - 1)
  s0_max = dtype(info.max)

  a_min = np.zeros(T, dtype=dtype)
  a_min[1] = dtype(-1)
  a_min[65] = dtype(-3)
  b_min = np.zeros(T, dtype=dtype)
  b_min[0] = dtype(-5)
  b_min[64] = dtype(info.min + 1)
  s0_min = dtype(info.min)

  with np.errstate(over="ignore"):
    ref_max = np.empty(T, dtype=dtype)
    sm = s0_max
    for t in range(T):
      sm = max(dtype(a_max[t] + sm), b_max[t])
      ref_max[t] = sm

    ref_min = np.empty(T, dtype=dtype)
    sn = s0_min
    for t in range(T):
      sn = min(dtype(a_min[t] + sn), b_min[t])
      ref_min[t] = sn

    x_sc = np.zeros(T, dtype=dtype)
    x_sc[0] = dtype(info.max - 2)
    x_sc[63] = dtype(info.max)
    step_p = dtype(2)
    ref_imax = np.empty(T, dtype=dtype)
    acc = s0_max
    for t in range(T):
      acc = max(dtype(acc + step_p), x_sc[t])
      ref_imax[t] = acc

    x_sc_min = np.zeros(T, dtype=dtype)
    x_sc_min[0] = dtype(info.min + 2)
    x_sc_min[63] = dtype(info.min)
    step_n = dtype(-2)
    ref_imin = np.empty(T, dtype=dtype)
    acc = s0_min
    for t in range(T):
      acc = min(dtype(acc + step_n), x_sc_min[t])
      ref_imin[t] = acc

  with par.options(backend=backend, fast_math=False, verify=True):
    om, fm = _tropical_max_loop(a_max, b_max, s0_max)
    on, fn = _tropical_min_loop(a_min, b_min, s0_min)
    im = _tropical_max_iscan(x_sc, step_p, s0_max)
    in_ = _tropical_min_iscan(x_sc_min, step_n, s0_min)

  np.testing.assert_array_equal(om, ref_max)
  assert int(fm) == int(sm)
  np.testing.assert_array_equal(on, ref_min)
  assert int(fn) == int(sn)
  np.testing.assert_array_equal(im, ref_imax)
  np.testing.assert_array_equal(in_, ref_imin)


# ===========================================================================
# 2. IEEE-754 floating-point edge cases (float32 & float64)
# ===========================================================================


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ieee_nan_propagation_reductions(backend, dtype):
  """NaN must propagate cleanly across all reductions, coupled folds, and singleton/parallel inputs."""
  welford_fn = _f_welford_loop_f32 if dtype is np.float32 else _f_welford_loop_zero_init
  nan = dtype(np.nan)
  rng = np.random.default_rng(2001)
  long_first = rng.standard_normal(2051).astype(dtype)
  long_first[0] = nan
  long_mid = rng.standard_normal(2051).astype(dtype)
  long_mid[1027] = nan
  long_mid[1500] = nan  # first-NaN tie-break for argmax/argmin
  long_last = rng.standard_normal(2051).astype(dtype)
  long_last[-1] = nan

  arrays = [
    np.array([nan], dtype=dtype),
    np.array([nan, 1.0, -2.0, 3.0], dtype=dtype),
    np.array([1.0, nan, -2.0, 3.0], dtype=dtype),
    np.array([1.0, -2.0, 3.0, nan], dtype=dtype),
    np.array([nan, nan, nan], dtype=dtype),
    long_first,
    long_mid,
    long_last,
  ]

  with par.options(backend=backend, fast_math=False, verify=True):
    for x in arrays:
      assert np.isnan(_f_sum(x))
      assert np.isnan(_f_prod(x))
      assert np.isnan(_f_max(x))
      assert np.isnan(_f_min(x))
      assert np.isnan(_f_lse(x))
      assert np.isnan(_f_logaddexp(x))
      assert np.isnan(_f_softmin(x))
      assert np.all(np.isnan(_f_softmax(x)))
      assert int(_f_argmax(x)) == int(np.argmax(x))
      assert int(_f_argmin(x)) == int(np.argmin(x))
      mu, var = _f_mean_var(x)
      assert np.isnan(mu) and np.isnan(var)
      smu, svar = _f_shared_mean_var(x)
      assert np.isnan(smu) and np.isnan(svar)
      wmu, wvar = welford_fn(x)
      assert np.isnan(wmu) and np.isnan(wvar)
      assert np.isnan(_f_lp2(x))
      assert np.isnan(_f_lp3(x))


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ieee_weighted_reductions_special_weights(backend, dtype):
  """Weighted Lp and weighted LSE must propagate NaN from w * 0.0 for w in {nan, inf, -inf}."""
  rng = np.random.default_rng(2002)
  x_small = np.array([0.0, 1.0], dtype=dtype)
  x_inf_small = np.array([-np.inf, 0.0], dtype=dtype)
  x_long = np.concatenate([np.zeros(1025, dtype=dtype), rng.uniform(0.5, 2.0, size=1028).astype(dtype)])
  x_inf_long = np.concatenate([np.full(1025, -np.inf, dtype=dtype), rng.standard_normal(1028).astype(dtype)])
  w_long_base = rng.uniform(0.5, 2.0, size=2053).astype(dtype)

  with par.options(backend=backend, fast_math=False, verify=True):
    for bad_w in (np.nan, np.inf, -np.inf):
      w_small = np.array([bad_w, 1.0], dtype=dtype)
      w_long = w_long_base.copy()
      w_long[0] = dtype(bad_w)
      assert np.isnan(_weighted_lp(x_small, w_small)), f"small weighted_lp w0={bad_w}"
      assert np.isnan(_weighted_lp(x_long, w_long)), f"long weighted_lp w0={bad_w}"
      assert np.isnan(_weighted_lse(x_inf_small, w_small)), f"small weighted_lse w0={bad_w}"
      assert np.isnan(_weighted_lse(x_inf_long, w_long)), f"long weighted_lse w0={bad_w}"


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ieee_infinities_handling(backend, dtype):
  """+/-inf edge cases across sum, prod, max, min, LSE, logaddexp, softmin, softmax, Lp, var, and Welford."""
  rtol = 1e-5 if dtype is np.float32 else 1e-12
  atol = 1e-5 if dtype is np.float32 else 1e-12
  welford_fn = _f_welford_loop_f32 if dtype is np.float32 else _f_welford_loop_zero_init

  inf = dtype(np.inf)
  ninf = dtype(-np.inf)
  cases = [
    np.array([inf], dtype=dtype),
    np.array([ninf], dtype=dtype),
    np.array([ninf, ninf, ninf], dtype=dtype),
    np.array([inf, inf, inf], dtype=dtype),
    np.array([ninf, ninf, 0.0], dtype=dtype),
    np.array([0.0, ninf, ninf], dtype=dtype),
    np.array([inf, ninf], dtype=dtype),
    np.array([inf, ninf, 1.0], dtype=dtype),
    np.array([inf, 1.0], dtype=dtype),
    np.array([1.0, inf], dtype=dtype),
    np.array([1.0, 2.0, inf], dtype=dtype),
    np.array([inf, inf, 0.0], dtype=dtype),
    np.array([inf, 0.0], dtype=dtype),
    np.concatenate([np.full(1025, ninf, dtype=dtype), np.array([0.0, 1.0, -2.0], dtype=dtype)]),
    np.concatenate([np.ones(1025, dtype=dtype), np.array([inf], dtype=dtype), np.ones(1025, dtype=dtype)]),
    np.full(2049, ninf, dtype=dtype),
  ]

  fns = [
    (_f_sum, np.sum),
    (_f_prod, np.prod),
    (_f_max, np.max),
    (_f_min, np.min),
    (_f_lse, lambda a: np.max(a) + np.log(np.sum(np.exp(a - np.max(a))))),
    (_f_logaddexp, np.logaddexp.reduce),
    (_f_softmin, lambda a: np.min(a) - np.log(np.sum(np.exp(np.min(a) - a)))),
    (_f_softmax, lambda a: np.exp(a - np.max(a)) / np.sum(np.exp(a - np.max(a)))),
    (_f_lp2, lambda a: np.max(np.abs(a)) * np.sqrt(np.sum((np.abs(a) / np.max(np.abs(a))) ** 2))),
    (_f_var, np.var),
  ]

  with np.errstate(invalid="ignore", over="ignore", under="ignore", divide="ignore"):
    with par.options(backend=backend, fast_math=False, verify=True):
      for x in cases:
        for jfn, rfn in fns:
          _assert_ieee_equal(jfn(x), rfn(x), rtol=rtol, atol=atol)

        # Shared 2-pass mean + var (fused into Chan's Welford by fusion.py Case 3)
        gmu, gvar = _f_shared_mean_var(x)
        _assert_ieee_equal(gmu, np.mean(x), rtol=rtol, atol=atol)
        _assert_ieee_equal(gvar, np.var(x), rtol=rtol, atol=atol)

        # Explicit Welford loop (lifted to Chan's Welford by loop_lift.py) -> var must be NaN on any +/-inf
        _, wvar = welford_fn(x)
        assert np.isnan(wvar), f"Welford loop var must be NaN on inf-bearing input {x[:4]}..."


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ieee_signed_zero_and_subnormals(backend, dtype):
  """Signed zero (-0.0 vs +0.0) and subnormal arithmetic must match IEEE-754 / NumPy."""
  recip_fn = _elem_recip_f32 if dtype is np.float32 else _elem_recip_f64
  z = np.array([-0.0, +0.0], dtype=dtype)
  p_neg = np.array([-0.0, 1.0, 2.0], dtype=dtype)
  p_pos = np.array([-0.0, -1.0, 2.0], dtype=dtype)
  sub_val = dtype(1e-42) if dtype is np.float32 else dtype(1e-320)
  tiny_val = np.nextafter(dtype(0.0), dtype(1.0))
  sub_arr = np.array([sub_val, dtype(2.0) * sub_val, tiny_val, dtype(3.0) * sub_val], dtype=dtype)

  rtol = 1e-5 if dtype is np.float32 else 1e-12
  with np.errstate(divide="ignore", under="ignore"):
    with par.options(backend=backend, fast_math=False, verify=True):
      _assert_ieee_equal(_elem_neg(z), -z, check_signed_zero=True)
      _assert_ieee_equal(recip_fn(z), dtype(1.0) / z)
      _assert_ieee_equal(_f_prod(p_neg), np.prod(p_neg), check_signed_zero=True)
      _assert_ieee_equal(_f_prod(p_pos), np.prod(p_pos), check_signed_zero=True)

      # Subnormals must not flush-to-zero!
      assert sub_val > 0 and tiny_val > 0
      g_sum = _f_sum(sub_arr)
      assert float(g_sum) > 0.0
      _assert_ieee_equal(g_sum, np.sum(sub_arr), rtol=rtol)
      g_max, g_min = _max_min_pair(sub_arr)
      assert float(g_min) == float(tiny_val)
      assert float(g_max) == float(np.max(sub_arr))
      _assert_ieee_equal(
        _f_lp2(sub_arr), np.max(sub_arr) * np.sqrt(np.sum((sub_arr / np.max(sub_arr)) ** 2)), rtol=rtol
      )


@pytest.mark.parametrize("backend", _BACKENDS)
def test_ieee_extreme_dynamic_range_and_overflow_safety(backend):
  """Extreme dynamic range ([1e-200, 1, 1e200], [1e308, 1e308, 1] weights, 1e200 rescaled Lp)."""
  x_dr = np.array([1e-200, 1.0, 1e200], dtype=np.float64)
  x_dr_rev = x_dr[::-1].copy()
  x_huge = np.array([1e200, 2e200, -2e200], dtype=np.float64)
  x_ovf_lp = np.array([1.0, 1.0, 2.0], dtype=np.float64)
  w_ovf = np.array([1e308, 1e308, 1.0], dtype=np.float64)
  x_ovf_lse = np.array([0.0, 0.0, 1.0], dtype=np.float64)

  x32_huge = np.array([1e25, 2e25, -2e25], dtype=np.float32)
  x32_ovf_lp = np.array([1.0, 1.0, 2.0], dtype=np.float32)
  w32_ovf = np.array([1e38, 1e38, 1.0], dtype=np.float32)

  with np.errstate(over="ignore", under="ignore"):
    with par.options(backend=backend, fast_math=False, verify=True):
      for arr in (x_dr, x_dr_rev, x_huge):
        ref = float(np.max(np.abs(arr)) * np.sqrt(np.sum((np.abs(arr) / np.max(np.abs(arr))) ** 2)))
        got = _f_lp2(arr)
        assert np.isfinite(got)
        _assert_ieee_equal(got, ref, rtol=1e-12)
        _assert_ieee_equal(_naive_l2(arr), np.sqrt(np.sum(arr * arr)))

      got_wlp = _weighted_lp(x_ovf_lp, w_ovf)
      ref_wlp = float(np.sum(w_ovf * ((np.abs(x_ovf_lp) / np.max(np.abs(x_ovf_lp))) ** 2)))
      assert np.isfinite(got_wlp)
      _assert_ieee_equal(got_wlp, ref_wlp, rtol=1e-12)

      got_wlse = _weighted_lse(x_ovf_lse, w_ovf)
      ref_wlse = float(np.max(x_ovf_lse) + np.log(np.sum(w_ovf * np.exp(x_ovf_lse - np.max(x_ovf_lse)))))
      assert np.isfinite(got_wlse)
      _assert_ieee_equal(got_wlse, ref_wlse, rtol=1e-12)

      ref32 = np.float32(np.max(np.abs(x32_huge)) * np.sqrt(np.sum((np.abs(x32_huge) / np.max(np.abs(x32_huge))) ** 2)))
      _assert_ieee_equal(_f_lp2(x32_huge), ref32, rtol=1e-5)
      got32_w = _weighted_lp(x32_ovf_lp, w32_ovf)
      ref32_w = np.float32(np.sum(w32_ovf * ((np.abs(x32_ovf_lp) / np.max(np.abs(x32_ovf_lp))) ** 2)))
      assert np.isfinite(got32_w)
      _assert_ieee_equal(got32_w, ref32_w, rtol=1e-5)

      # Finite-overflow mean & variance semantics: [1e308, -1e308], [1e308, 1e308], [-1e308, -1e308]
      # Under default fast_math=False, 2-pass mean/var must match NumPy finite/infinite classification.
      for arr in (
        np.array([1e308, -1e308], dtype=np.float64),
        np.array([1e308, 1e308], dtype=np.float64),
        np.array([-1e308, -1e308], dtype=np.float64),
        np.array([1e38, -1e38], dtype=np.float32),
        np.array([1e38, 1e38], dtype=np.float32),
      ):
        g_mu, g_v = _f_shared_mean_var(arr)
        r_mu, r_v = _f_shared_mean_var.fn(arr)
        _assert_ieee_equal(g_mu, r_mu)
        _assert_ieee_equal(g_v, r_v)
        _assert_ieee_equal(_f_var(arr), np.var(arr))
        gm2, gv2 = _f_mean_var(arr)
        _assert_ieee_equal(gm2, np.mean(arr))
        _assert_ieee_equal(gv2, np.var(arr))

    # Even under fast_math=True (Welford fusion), [1e308, -1e308] must not overflow mb - ma to -inf
    with par.options(backend=backend, fast_math=True, verify=True):
      x_opp = np.array([1e308, -1e308], dtype=np.float64)
      fm_mu, fm_v = _f_shared_mean_var(x_opp)
      _assert_ieee_equal(fm_mu, np.float64(0.0))
      _assert_ieee_equal(fm_v, np.float64(np.inf))


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ieee_fractional_and_signed_lp_norms(backend, dtype):
  """Fractional 0 < p < 1 Lp norms (forward & reverse) and p=2/3/4 with negative inputs."""
  rtol = 1e-5 if dtype is np.float32 else 1e-12
  atol = 1e-5 if dtype is np.float32 else 1e-12
  x_fwd = (
    np.array([1e-200, 1.0, 1e200], dtype=dtype) if dtype is np.float64 else np.array([1e-30, 1.0, 1e30], dtype=dtype)
  )
  x_rev = x_fwd[::-1].copy()

  x_neg_all = np.array([-5.0, -2.0, -1.0, -0.5], dtype=dtype)
  x_neg_mix = np.array([-5.0, 1.0, -3.0, 2.0], dtype=dtype)

  with par.options(backend=backend, fast_math=False, verify=True):
    for arr in (x_fwd, x_rev):
      _assert_ieee_equal(_frac_lp_half(arr), _frac_lp_half.fn(arr), rtol=rtol, atol=atol)
      _assert_ieee_equal(_frac_lp_tiny(arr), _frac_lp_tiny.fn(arr), rtol=rtol, atol=atol)

    for arr in (x_neg_all, x_neg_mix):
      for fn in (_signed_p2, _signed_p3, _signed_p4, _abs_p2, _abs_p3, _abs_p4):
        _assert_ieee_equal(fn(arr), fn.fn(arr), rtol=rtol, atol=atol)


def test_ieee_strict_left_to_right_cancellation_backend_c():
  """Strict left-to-right catastrophic cancellation holds on backend='c' (fast_math=False).

  Note: Parallel tree reductions on ``backend='multicore'`` / GPU are permitted to
  reassociate floating-point additions (documented in docs/algebra.md#assumptions).
  """

  @par.jit
  def cumsum_1d(x):
    return np.cumsum(x)

  @par.jit
  def loop_sum(x):
    s = x[0] * 0.0
    for i in range(x.shape[0]):
      s = s + x[i]
    return s

  for dtype, big in ((np.float64, 1e16), (np.float64, 1e20), (np.float32, 1e8)):
    a = np.array([big, 1.0, -big], dtype=dtype)
    b = np.array([big, -big, 1.0], dtype=dtype)
    with par.options(backend="c", fast_math=False, verify=True):
      assert float(_f_sum(a)) == 0.0
      assert float(_f_sum(b)) == 1.0
      assert float(loop_sum(a)) == 0.0
      assert float(loop_sum(b)) == 1.0
      np.testing.assert_array_equal(cumsum_1d(a), np.cumsum(a))
      np.testing.assert_array_equal(cumsum_1d(b), np.cumsum(b))


# ===========================================================================
# 3. Boundary, degenerate, and odd-tail shapes
# ===========================================================================


@par.jit
def _ops_1d_empty_safe(x):
  return np.sum(x), np.prod(x), np.cumsum(x), np.cumprod(x), x * 2.0 + 1.0


@par.jit
def _ops_1d_nonempty(x):
  m = np.max(x)
  lse = m + np.log(np.sum(np.exp(x - m)))
  return np.sum(x), np.prod(x), m, np.min(x), np.mean(x), np.var(x), np.argmax(x), np.argmin(x), lse


@par.jit
def _sum_ax0(x):
  return np.sum(x, axis=0)


@par.jit
def _sum_ax1(x):
  return np.sum(x, axis=1)


@par.jit
def _prod_ax0(x):
  return np.prod(x, axis=0)


@par.jit
def _prod_ax1(x):
  return np.prod(x, axis=1)


@par.jit
def _matmul_op(a, b):
  return a @ b


@par.jit
def _pair_1nn(x, y):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
  return np.argmin(d2, axis=1)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_empty_and_singleton_shapes(backend):
  """Empty (N=0, (0,4), (4,0)) and singleton (N=1, (1,1)) shapes across ops."""
  x0 = np.empty(0, dtype=np.float64)
  x1 = np.array([3.5], dtype=np.float64)
  a04 = np.empty((0, 4), dtype=np.float64)
  a40 = np.empty((4, 0), dtype=np.float64)
  b43 = np.ones((4, 3), dtype=np.float64)
  b03 = np.empty((0, 3), dtype=np.float64)
  m11 = np.array([[2.5]], dtype=np.float64)
  n11 = np.array([[-4.0]], dtype=np.float64)

  with par.options(backend=backend, fast_math=False, verify=True):
    s0, p0, cs0, cp0, mp0 = _ops_1d_empty_safe(x0)
    assert float(s0) == 0.0 and float(p0) == 1.0
    assert cs0.shape == (0,) and cp0.shape == (0,) and mp0.shape == (0,)

    with pytest.raises(ValueError):
      _f_max(x0)
    with pytest.raises(ValueError):
      _f_argmax(x0)

    np.testing.assert_array_equal(_sum_ax0(a04), np.sum(a04, axis=0))
    np.testing.assert_array_equal(_sum_ax1(a04), np.sum(a04, axis=1))
    np.testing.assert_array_equal(_sum_ax0(a40), np.sum(a40, axis=0))
    np.testing.assert_array_equal(_sum_ax1(a40), np.sum(a40, axis=1))
    np.testing.assert_array_equal(_prod_ax0(a04), np.prod(a04, axis=0))
    np.testing.assert_array_equal(_prod_ax1(a04), np.prod(a04, axis=1))
    np.testing.assert_array_equal(_prod_ax0(a40), np.prod(a40, axis=0))
    np.testing.assert_array_equal(_prod_ax1(a40), np.prod(a40, axis=1))

    np.testing.assert_array_equal(_matmul_op(a04, b43), np.zeros((0, 3), dtype=np.float64))
    np.testing.assert_array_equal(_matmul_op(a40, b03), np.zeros((4, 3), dtype=np.float64))
    np.testing.assert_allclose(_matmul_op(m11, n11), m11 @ n11, rtol=1e-12)

    got1 = _ops_1d_nonempty(x1)
    ref1 = (3.5, 3.5, 3.5, 3.5, 3.5, 0.0, 0, 0, 3.5)
    for g, r in zip(got1, ref1, strict=True):
      np.testing.assert_allclose(g, r, rtol=1e-12, atol=1e-12)

    p1 = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
    np.testing.assert_array_equal(_pair_1nn(p1, p1), np.array([0], dtype=np.int64))


@par.jit
def _tail_reductions(x, xi):
  return (
    np.sum(x),
    np.prod(x),
    np.max(x),
    np.min(x),
    np.mean(x),
    np.var(x),
    np.argmax(x),
    np.argmin(x),
    par.reduce(np.logaddexp, x),
    par.reduce(np.bitwise_xor, xi),
  )


@par.jit
def _tail_scans(x, x_pos):
  return np.cumsum(x), np.cumprod(x_pos), par.scan(np.maximum, x), par.scan(np.logaddexp, x)


@par.jit
def _tail_affine_scan(x):
  T = x.shape[0]
  out = np.empty_like(x)
  s = np.float64(0.0)
  for t in range(T):
    s = 0.9 * s + x[t]
    out[t] = s
  return out


@par.jit
def _tail_fused_map(x):
  y = np.sin(x) * x + np.exp(-x * x)
  return y - np.abs(x) * 0.5


@par.jit
def _tail_pairwise(x, y):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=-1)
  return np.argmin(d2, axis=1), np.sum(np.exp(-d2), axis=1)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_prime_and_odd_simd_tail_lengths(backend):
  """Prime and non-power-of-two SIMD-tail lengths across reductions, scans, fused maps, pairwise, and matmul."""
  rng = np.random.default_rng(3001)
  tail_lengths = (3, 7, 15, 17, 31, 33, 63, 65, 127, 129, 257)

  with par.options(backend=backend, fast_math=False, verify=True):
    for n in tail_lengths:
      x = rng.uniform(-1.2, 1.2, size=n).astype(np.float64)
      x_pos = rng.uniform(0.95, 1.05, size=n).astype(np.float64)
      xi = rng.integers(0, 1 << 30, size=n, dtype=np.int64)

      got_r = _tail_reductions(x, xi)
      ref_r = (
        np.sum(x),
        np.prod(x),
        np.max(x),
        np.min(x),
        np.mean(x),
        np.var(x),
        np.argmax(x),
        np.argmin(x),
        np.logaddexp.reduce(x),
        np.bitwise_xor.reduce(xi),
      )
      for idx, (g, r) in enumerate(zip(got_r, ref_r, strict=True)):
        if idx in (6, 7, 9):
          assert int(g) == int(r), f"n={n}, reduction #{idx}"
        else:
          np.testing.assert_allclose(g, r, rtol=1e-10, atol=1e-10, err_msg=f"n={n}, reduction #{idx}")

      c1, c2, c3, c4 = _tail_scans(x, x_pos)
      np.testing.assert_allclose(c1, np.cumsum(x), rtol=1e-10, atol=1e-10)
      np.testing.assert_allclose(c2, np.cumprod(x_pos), rtol=1e-10, atol=1e-10)
      np.testing.assert_allclose(c3, np.maximum.accumulate(x), rtol=1e-12, atol=1e-12)
      np.testing.assert_allclose(c4, np.logaddexp.accumulate(x), rtol=1e-10, atol=1e-10)

      ref_aff = np.empty(n, dtype=np.float64)
      s = 0.0
      for t in range(n):
        s = 0.9 * s + x[t]
        ref_aff[t] = s
      np.testing.assert_allclose(_tail_affine_scan(x), ref_aff, rtol=1e-10, atol=1e-10)
      np.testing.assert_allclose(_tail_fused_map(x), _tail_fused_map.fn(x), rtol=1e-11, atol=1e-11)

    for m, k, n_dim in ((7, 5, 17), (15, 7, 65), (33, 9, 129)):
      px = rng.standard_normal((m, k)).astype(np.float64) * 0.4
      py = rng.standard_normal((n_dim, k)).astype(np.float64) * 0.4
      d2 = np.sum((px[:, None, :] - py[None, :, :]) ** 2, axis=-1)
      nn, rbf = _tail_pairwise(px, py)
      np.testing.assert_array_equal(nn, np.argmin(d2, axis=1))
      np.testing.assert_allclose(rbf, np.sum(np.exp(-d2), axis=1), rtol=1e-10, atol=1e-10)

    for m, k, n_dim in ((7, 17, 31), (33, 65, 15), (127, 3, 129)):
      ma = rng.standard_normal((m, k)).astype(np.float64)
      mb = rng.standard_normal((k, n_dim)).astype(np.float64)
      for blas in (False, True):
        with par.options(blas=blas):
          np.testing.assert_allclose(_matmul_op(ma, mb), ma @ mb, rtol=1e-10, atol=1e-10)


# ===========================================================================
# 4. Aliased buffers & view mutation semantics
# ===========================================================================


@par.jit
def _slice_mutate_reduce(x):
  v = x[1:5]
  a = np.sum(v)
  x[2] = 99.0
  b = np.sum(v)
  return a, b


@par.jit
def _strided_mutate_reduce(x):
  v = x[::2]
  a = np.sum(v)
  x[4] = 99.0
  b = np.sum(v)
  return a, b


@par.jit
def _transpose_mutate_reduce(x):
  vt = x.T
  a = np.sum(vt)
  x[1, 2] = 99.0
  b = np.sum(vt)
  return a, b


@par.jit
def _sibling_barrier_via_alias(x):
  v = x[1:6]
  a = np.sum(v)
  x[3] = 500.0
  b = np.max(v)
  return a, b


@par.jit
def _producer_consumer_alias_barrier(x):
  v = x[1:6]
  y = v * 2.0
  x[2] = 99.0
  return y + v


@pytest.mark.parametrize("backend", _BACKENDS)
def test_view_mutation_before_and_after_reductions(backend):
  """Mutating an array through its base must be observed by subsequent reads through slice/transpose views."""
  with par.options(backend=backend, fast_math=False, verify=True):
    for fn, shape in (
      (_slice_mutate_reduce, (8,)),
      (_strided_mutate_reduce, (10,)),
      (_sibling_barrier_via_alias, (8,)),
      (_producer_consumer_alias_barrier, (8,)),
    ):
      x1 = np.arange(shape[0], dtype=np.float64) + 1.0
      x2 = x1.copy()
      got = fn(x1)
      ref = fn.fn(x2)
      np.testing.assert_array_equal(x1, x2)
      if isinstance(ref, tuple):
        for g, r in zip(got, ref, strict=True):
          np.testing.assert_allclose(g, r, rtol=1e-12)
      else:
        np.testing.assert_allclose(got, ref, rtol=1e-12)

    m1 = np.arange(12, dtype=np.float64).reshape(3, 4) + 1.0
    m2 = m1.copy()
    ga, gb = _transpose_mutate_reduce(m1)
    ra, rb = _transpose_mutate_reduce.fn(m2)
    np.testing.assert_allclose(ga, ra, rtol=1e-12)
    np.testing.assert_allclose(gb, rb, rtol=1e-12)
    np.testing.assert_array_equal(m1, m2)


@par.jit
def _shift_right(x):
  x[1:15] = x[0:14]
  return x


@par.jit
def _shift_left(x):
  x[0:14] = x[1:15]
  return x


@par.jit
def _reverse_inplace(x):
  x[:] = x[::-1]
  return x


@par.jit
def _strided_overlap(x):
  x[2:16:2] = x[0:14:2] + 10.0
  return x


@par.jit
def _transpose_inplace(a):
  a[:] = a.T
  return a


@par.jit
def _aliased_two_views(a, b):
  s_before = np.sum(b)
  a[:] = a * 2.0 + 1.0
  s_after = np.sum(b)
  return s_before, s_after


@pytest.mark.parametrize("backend", _BACKENDS)
def test_overlapping_slice_updates_and_aliased_args(backend):
  """Overlapping slice copies (forward, backward, reverse, strided, transpose) match NumPy exactly."""
  with par.options(backend=backend, fast_math=False, verify=True):
    for fn in (_shift_right, _shift_left, _reverse_inplace, _strided_overlap):
      x1 = np.arange(16, dtype=np.float64) + 1.0
      x2 = x1.copy()
      np.testing.assert_array_equal(fn(x1), fn.fn(x2))
      np.testing.assert_array_equal(x1, x2)

    m1 = np.arange(25, dtype=np.float64).reshape(5, 5)
    m2 = m1.copy()
    np.testing.assert_array_equal(_transpose_inplace(m1), _transpose_inplace.fn(m2))
    np.testing.assert_array_equal(m1, m2)

    for offset in (0, 2, 5, 8):
      buf1 = np.arange(20, dtype=np.float64) + 1.0
      buf2 = buf1.copy()
      g1, g2 = _aliased_two_views(buf1[:8], buf1[offset : offset + 8])
      r1, r2 = _aliased_two_views.fn(buf2[:8], buf2[offset : offset + 8])
      np.testing.assert_allclose(g1, r1, rtol=1e-12)
      np.testing.assert_allclose(g2, r2, rtol=1e-12)
      np.testing.assert_array_equal(buf1, buf2)


@par.jit
def _chain_across_alias_write(x, b, c):
  v = x[0:4, :]
  r1 = (v @ b) @ c
  x[1, 2] = 50.0
  r2 = (v @ b) @ c
  return r1, r2


@par.jit
def _mla_across_alias_write(q, c_kv, w_uk, w_uv):
  k1 = c_kv @ w_uk
  v1 = c_kv @ w_uv
  s1 = q @ k1.T
  out1 = s1 @ v1
  w_uk[0, 0] = 25.0
  k2 = c_kv @ w_uk
  v2 = c_kv @ w_uv
  s2 = q @ k2.T
  out2 = s2 @ v2
  return out1, out2


@pytest.mark.parametrize("backend", _BACKENDS)
def test_reassociate_never_reorders_reads_past_aliased_writes(backend):
  """Contraction reassociation & MLA-style chains must respect aliased mutations between reads."""
  rng = np.random.default_rng(4001)
  x0 = rng.standard_normal((6, 8)).astype(np.float64)
  b0 = rng.standard_normal((8, 8)).astype(np.float64)
  c0 = rng.standard_normal((8, 3)).astype(np.float64)

  q0 = rng.standard_normal((6, 8)).astype(np.float64)
  ckv0 = rng.standard_normal((12, 4)).astype(np.float64)
  wuk0 = rng.standard_normal((4, 8)).astype(np.float64)
  wuv0 = rng.standard_normal((4, 6)).astype(np.float64)

  with par.options(backend=backend, blas=False, fast_math=False, verify=True):
    x1, x2 = x0.copy(), x0.copy()
    gr1, gr2 = _chain_across_alias_write(x1, b0, c0)
    rr1, rr2 = _chain_across_alias_write.fn(x2, b0, c0)
    np.testing.assert_allclose(gr1, rr1, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(gr2, rr2, rtol=1e-11, atol=1e-11)

    w1, w2 = wuk0.copy(), wuk0.copy()
    go1, go2 = _mla_across_alias_write(q0, ckv0, w1, wuv0)
    ro1, ro2 = _mla_across_alias_write.fn(q0, ckv0, w2, wuv0)
    np.testing.assert_allclose(go1, ro1, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(go2, ro2, rtol=1e-11, atol=1e-11)


# ===========================================================================
# 5. Gather / Scatter / VJP indexing edge cases
# ===========================================================================


def _gather_1d_weighted_lse(x, idx, w):
  g = x[idx]
  m = np.max(g)
  lse = m + np.log(np.sum(np.exp(g - m)))
  return lse + np.sum(g * w)


def _gather_2d_lse(h, wt, rows, cols):
  logits = h @ wt
  m = np.max(logits, axis=1, keepdims=True)
  lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1))
  picked = logits[rows, cols]
  return np.sum(lse) - np.sum(picked)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_gather_repeated_permuted_negative_indices_and_vjp(backend):
  """Repeated, permuted, and negative indices in 1D/2D gathers feeding reductions, LSE/softmax, and grad."""
  rng = np.random.default_rng(5001)
  x = rng.standard_normal(5).astype(np.float64)
  w = rng.standard_normal(4).astype(np.float64)

  idx_cases_1d = [
    np.array([0, 0, 2, 0], dtype=np.int64),
    np.array([3, 1, 0, 2], dtype=np.int64),
    np.array([-1, -2, 0, -1], dtype=np.int64),
  ]

  with par.options(backend=backend, fast_math=False, verify=True):
    for idx in idx_cases_1d:
      val, gx = par.value_and_grad(_gather_1d_weighted_lse, argnum=0)(x, idx, w)
      ref_val = _gather_1d_weighted_lse(x, idx, w)
      np.testing.assert_allclose(float(val), float(ref_val), rtol=1e-12, atol=1e-12)
      _assert_finite_diff(_gather_1d_weighted_lse, (x, idx, w), 0, gx, eps=1e-6, rtol=1e-6, atol=1e-6)

    h = rng.standard_normal((4, 5)).astype(np.float64) * 0.5
    wt = rng.standard_normal((5, 6)).astype(np.float64) * 0.5
    row_col_cases = [
      (np.array([0, 0, 2, 0], dtype=np.int64), np.array([1, 1, 3, 2], dtype=np.int64)),
      (np.array([3, 1, 0, 2], dtype=np.int64), np.array([5, 0, 4, 2], dtype=np.int64)),
      (np.array([-1, -2, 0, -1], dtype=np.int64), np.array([-1, 0, -3, -1], dtype=np.int64)),
    ]
    for rows, cols in row_col_cases:
      val, (dh, dw) = par.value_and_grad(_gather_2d_lse, argnum=(0, 1))(h, wt, rows, cols)
      ref_val = _gather_2d_lse(h, wt, rows, cols)
      np.testing.assert_allclose(float(val), float(ref_val), rtol=1e-11, atol=1e-11)
      _assert_finite_diff(_gather_2d_lse, (h, wt, rows, cols), (0, 1), (dh, dw), eps=1e-6, rtol=1e-6, atol=1e-6)


@par.jit
def _sc_add(n, idx, vals):
  return par.scatter_add(n, idx, vals)


@par.jit
def _sc_max(n, idx, vals):
  return par.scatter_reduce(n, idx, vals, op="max")


@par.jit
def _sc_min(n, idx, vals):
  return par.scatter_reduce(n, idx, vals, op="min")


@par.jit
def _sc_mul(n, idx, vals):
  return par.scatter_reduce(n, idx, vals, op="mul")


@par.jit
def _sc_bitxor_loop(n, idx, vals):
  out = np.zeros(n, dtype=np.int64)
  for i in range(idx.shape[0]):
    k = idx[i]
    out[k] = out[k] ^ vals[i]
  return out


@par.jit
def _sc_bitor_loop(n, idx, vals):
  out = np.zeros(n, dtype=np.int64)
  for i in range(idx.shape[0]):
    k = idx[i]
    out[k] = out[k] | vals[i]
  return out


@par.jit
def _sc_bitand_loop(n, idx, vals):
  out = np.full(n, np.int64(-1), dtype=np.int64)
  for i in range(idx.shape[0]):
    k = idx[i]
    out[k] = out[k] & vals[i]
  return out


@par.jit
def _sc_assign_fancy(n, idx, vals):
  out = np.full(n, -1.0, dtype=np.float64)
  out[idx] = vals
  return out


@par.jit
def _sc_assign_loop(n, idx, vals):
  out = np.full(n, -1.0, dtype=np.float64)
  for i in range(idx.shape[0]):
    out[idx[i]] = vals[i]
  return out


@pytest.mark.parametrize("backend", _BACKENDS)
def test_scatter_duplicate_targets_all_ops_and_assign_order(backend):
  """Duplicate targets in scatter add/max/min/mul, bitwise, and last-write-wins assign (small & parallel)."""
  rng = np.random.default_rng(5002)
  M = 7
  for N in (13, 5003):
    idx = rng.integers(0, M, size=N, dtype=np.int64)
    if N == 13:
      idx = np.array([0, 0, 2, 0, 2, 1, 0, 3, 2, 1, 0, 3, 2], dtype=np.int64)
    vals_f = rng.standard_normal(N).astype(np.float64)
    vals_mul = rng.uniform(0.99, 1.01, size=N).astype(np.float64)
    vals_i = rng.integers(0, 1 << 24, size=N, dtype=np.int64)

    ref_add = np.zeros(M, dtype=np.float64)
    np.add.at(ref_add, idx, vals_f)
    ref_max = np.full(M, -np.inf, dtype=np.float64)
    np.maximum.at(ref_max, idx, vals_f)
    ref_min = np.full(M, np.inf, dtype=np.float64)
    np.minimum.at(ref_min, idx, vals_f)
    ref_mul = np.ones(M, dtype=np.float64)
    np.multiply.at(ref_mul, idx, vals_mul)
    ref_xor = np.zeros(M, dtype=np.int64)
    np.bitwise_xor.at(ref_xor, idx, vals_i)
    ref_or = np.zeros(M, dtype=np.int64)
    np.bitwise_or.at(ref_or, idx, vals_i)
    ref_and = np.full(M, -1, dtype=np.int64)
    np.bitwise_and.at(ref_and, idx, vals_i)
    ref_assign = np.full(M, -1.0, dtype=np.float64)
    ref_assign[idx] = vals_f

    with par.options(backend=backend, fast_math=False, verify=True):
      np.testing.assert_allclose(_sc_add(M, idx, vals_f), ref_add, rtol=1e-11, atol=1e-11)
      _assert_ieee_equal(_sc_max(M, idx, vals_f), ref_max, rtol=1e-12)
      _assert_ieee_equal(_sc_min(M, idx, vals_f), ref_min, rtol=1e-12)
      np.testing.assert_allclose(_sc_mul(M, idx, vals_mul), ref_mul, rtol=1e-10, atol=1e-10)
      np.testing.assert_array_equal(_sc_bitxor_loop(M, idx, vals_i), ref_xor)
      np.testing.assert_array_equal(_sc_bitor_loop(M, idx, vals_i), ref_or)
      np.testing.assert_array_equal(_sc_bitand_loop(M, idx, vals_i), ref_and)
      np.testing.assert_array_equal(_sc_assign_fancy(M, idx, vals_f), ref_assign)
      np.testing.assert_array_equal(_sc_assign_loop(M, idx, vals_f), ref_assign)

  idx_dup = np.array([0, 0, 2, 0, 2, 1], dtype=np.int64)
  vals_dup = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
  w_bins = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)

  def scatter_loss(v):
    h = par.scatter_add(4, idx_dup, v)
    return np.sum(h * h * w_bins)

  with par.options(backend=backend, fast_math=False, verify=True):
    lv, gv = par.value_and_grad(scatter_loss, argnum=0)(vals_dup)
    _assert_finite_diff(scatter_loss, (vals_dup,), 0, gv, eps=1e-6, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(float(lv), float(scatter_loss(vals_dup)), rtol=1e-12)


def _masked_attn_loss(q, k, v, mask):
  sc = np.float32(1.0 / np.sqrt(q.shape[-1]))
  s = (q @ k.transpose((0, 1, 3, 2))) * sc
  s = np.where(mask, s, np.float32(-1e9))
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  p = e / np.sum(e, axis=-1, keepdims=True)
  return np.sum(p @ v)


@par.jit
def _masked_attn_neginf(q, k, v, mask):
  sc = np.float32(1.0 / np.sqrt(q.shape[-1]))
  s = (q @ k.transpose((0, 1, 3, 2))) * sc
  s = np.where(mask, s, np.float32(-np.inf))
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  p = e / np.sum(e, axis=-1, keepdims=True)
  return p @ v


@par.jit
def _pairwise_1nn_ties(x, y):
  d2 = np.sum((x[:, None, :] - y[None, :, :]) ** np.float32(2.0), axis=-1)
  return np.argmin(d2, axis=1)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_pairwise_reductions_and_vjp_repeated_masked_and_batch1(backend):
  """Pairwise reductions & VJPs with repeated rows, batch=1 multi-tile, and all-masked rows."""
  rng = np.random.default_rng(5003)

  q = rng.standard_normal((1, 1, 130, 8)).astype(np.float32) * np.float32(0.3)
  k = rng.standard_normal((1, 1, 130, 8)).astype(np.float32) * np.float32(0.3)
  v = rng.standard_normal((1, 1, 130, 6)).astype(np.float32) * np.float32(0.3)
  q[0, 0, 65] = q[0, 0, 1]
  k[0, 0, 70] = k[0, 0, 2]
  mask = (np.arange(130)[None, :] <= np.arange(130)[:, None]).copy()
  mask[0, :] = False  # all-masked row at start
  mask[64, :] = False  # all-masked row at tile boundary

  with par.options(backend=backend, blas=False, fast_math=False, verify=True):
    val, (dq, dk, dv) = par.value_and_grad(_masked_attn_loss, argnum=(0, 1, 2))(q, k, v, mask)
    ref_val = float(_masked_attn_loss(q, k, v, mask))
    np.testing.assert_allclose(float(val), ref_val, rtol=1e-4, atol=1e-4)
    assert np.all(np.isfinite(dq)) and np.all(np.isfinite(dk)) and np.all(np.isfinite(dv))
    np.testing.assert_allclose(dq[0, 0, 0], 0.0, atol=1e-5)
    np.testing.assert_allclose(dq[0, 0, 64], 0.0, atol=1e-5)

    # Small shape finite-diff check with all-masked rows (verifies exp(s - m) / l avoids m + log(l) ULP loss)
    qs = q[:, :, :10, :].copy()
    ks = k[:, :, :12, :].copy()
    vs = v[:, :, :12, :].copy()
    ms = (np.arange(12)[None, :] <= np.arange(10)[:, None]).copy()
    ms[0, :] = False
    ms[5, :] = False
    vs_out, (dqs, dks, dvs) = par.value_and_grad(_masked_attn_loss, argnum=(0, 1, 2))(qs, ks, vs, ms)
    np.testing.assert_allclose(float(vs_out), float(_masked_attn_loss(qs, ks, vs, ms)), rtol=1e-4, atol=1e-4)
    _assert_finite_diff(_masked_attn_loss, (qs, ks, vs, ms), (0, 1, 2), (dqs, dks, dvs), eps=1e-3, rtol=3e-3, atol=3e-3)

    with np.errstate(invalid="ignore"):
      got_ninf = _masked_attn_neginf(qs, ks, vs, ms)
      ref_ninf = _masked_attn_neginf.fn(qs, ks, vs, ms)
    _assert_ieee_equal(got_ninf, ref_ninf, rtol=1e-4, atol=1e-4)

    x_dup = rng.standard_normal((19, 4)).astype(np.float32)
    y_dup = rng.standard_normal((140, 4)).astype(np.float32)
    y_dup[3] = x_dup[2]
    y_dup[67] = x_dup[2]
    y_dup[131] = x_dup[2]
    d2_ref = np.sum((x_dup[:, None, :] - y_dup[None, :, :]) ** 2, axis=-1)
    np.testing.assert_array_equal(_pairwise_1nn_ties(x_dup, y_dup), np.argmin(d2_ref, axis=1))


def _shift_invariant_attn_sq_loss(q, k, v):
  s = q @ k.T
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  p = e / np.sum(e, axis=-1, keepdims=True)
  o = p @ v
  return np.sum(o * o)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_flash_attention_hvp_shift_invariance_float32(backend):
  """Higher-order HVP (JVP-over-VJP) for FlashAttention must be shift-invariant for large float32 logits.

  When all logits equal ``c = -1e9`` (or ``+1e9``), ``m + log(l)`` would absorb ``log(4)`` into ``m``'s
  float32 ULP and produce unit weights (V-HVP = [4, 4, 4, 4]) instead of 1/4 (V-HVP = [1, 1, 1, 1]).
  """
  q = np.ones((2, 1), dtype=np.float32)
  v = np.ones((4, 1), dtype=np.float32)
  tq = np.zeros_like(q)
  tk = np.zeros((4, 1), dtype=np.float32)
  tv = np.ones_like(v)

  with par.options(backend=backend, blas=False, fast_math=False, verify=True):
    for c in (0.0, -1e9, 1e9):
      k = np.full((4, 1), np.float32(c), dtype=np.float32)
      hq, hk, hv = par.hvp(_shift_invariant_attn_sq_loss, (q, k, v), (tq, tk, tv))
      np.testing.assert_allclose(hv, np.ones((4, 1), dtype=np.float32), rtol=1e-5, atol=1e-5, err_msg=f"c={c}")
      np.testing.assert_allclose(hq, np.zeros_like(q), atol=1e-5, err_msg=f"c={c}")
      np.testing.assert_allclose(hk, np.zeros_like(k), atol=1e-5, err_msg=f"c={c}")


# ===========================================================================
# 6. Mixed multi-monoid reductions (CPU & CUDA simulator)
# ===========================================================================


@par.jit
def _mixed_row_monoids(x):
  s = np.sum(x, axis=1)
  p = np.prod(x, axis=1)
  mn = np.min(x, axis=1)
  mx = np.max(x, axis=1)
  v = np.var(x, axis=1)
  return s, p, mn, mx, v


def _make_adversarial_rows(k: int, dtype) -> np.ndarray:
  """Build 7 adversarial rows of length ``k``: normal, zero-bearing, all-negative,
  mixed-sign, NaN, +inf, and constant negative."""
  rng = np.random.default_rng(6000 + k)
  rows = np.empty((7, k), dtype=dtype)
  rows[0] = rng.uniform(0.92, 1.08, size=k).astype(dtype)
  rows[1] = rng.uniform(0.9, 1.1, size=k).astype(dtype)
  rows[1, k // 2] = dtype(0.0)
  rows[2] = -rng.uniform(0.92, 1.08, size=k).astype(dtype)
  rows[3] = rng.uniform(0.92, 1.08, size=k).astype(dtype) * np.where(np.arange(k) % 3 == 0, -1, 1).astype(dtype)
  rows[4] = rng.uniform(0.92, 1.08, size=k).astype(dtype)
  rows[4, k // 3] = dtype(np.nan)
  rows[5] = rng.uniform(0.92, 1.08, size=k).astype(dtype)
  rows[5, k // 2] = dtype(np.inf)
  rows[6] = np.full(k, dtype(-1.0), dtype=dtype)
  return rows


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("k", [21, 33, 65])
def test_mixed_multi_monoid_reductions_cpu(backend, dtype, k):
  """Simultaneous (sum, prod, min, max, Welford var) across 0, negatives, NaN, +inf, and prime lengths."""
  x = _make_adversarial_rows(k, dtype)
  rtol = 1e-4 if dtype is np.float32 else 1e-11
  atol = 1e-4 if dtype is np.float32 else 1e-11

  with par.options(backend=backend, fast_math=False, verify=True):
    s, p, mn, mx, v = _mixed_row_monoids(x)

  with np.errstate(invalid="ignore", over="ignore"):
    _assert_ieee_equal(s, np.sum(x, axis=1), rtol=rtol, atol=atol)
    _assert_ieee_equal(p, np.prod(x, axis=1), rtol=rtol, atol=atol)
    _assert_ieee_equal(mn, np.min(x, axis=1), rtol=rtol, atol=atol)
    _assert_ieee_equal(mx, np.max(x, axis=1), rtol=rtol, atol=atol)
    _assert_ieee_equal(v, np.var(x, axis=1), rtol=rtol, atol=atol)

  if backend == "c" and dtype is np.float64 and k == 21:
    fold_counts: list[int] = []

    def _tr(name, fn):
      if name == "sibling fusion":
        fold_counts.extend(len(st.folds) for st in ir.walk_stmts(fn.body) if isinstance(st, ir.IndexReduce))

    with par.options(backend="c", fast_math=False, verify=True):
      _mixed_row_monoids.trace_passes(x, _trace=_tr)
    assert any(fc >= 4 for fc in fold_counts), f"expected fused multi-monoid IndexReduce, got fold_counts={fold_counts}"


@_SKIP_NON_POSIX
def test_cuda_simulator_mixed_monoids_and_all_masked_vjp(tmp_path):
  """Run mixed multi-monoid rows (K=21, 33, 65) and all-masked attention VJP on POSIX CUDA simulator."""
  code = """
import numpy as np
import parakeet as par
from tests.test_semantic_edge_cases import (
  _assert_ieee_equal,
  _make_adversarial_rows,
  _masked_attn_loss,
  _mixed_row_monoids,
)

for k in (21, 33, 65):
  for dtype, rtol, atol in ((np.float32, 1e-4, 1e-4), (np.float64, 1e-11, 1e-11)):
    x = _make_adversarial_rows(k, dtype)
    with par.options(backend="cuda", fast_math=False, device_threshold=1, device_fallback="error", verify=True):
      s, p, mn, mx, v = _mixed_row_monoids(x)
    with np.errstate(invalid="ignore", over="ignore"):
      _assert_ieee_equal(np.asarray(s), np.sum(x, axis=1), rtol=rtol, atol=atol)
      _assert_ieee_equal(np.asarray(p), np.prod(x, axis=1), rtol=rtol, atol=atol)
      _assert_ieee_equal(np.asarray(mn), np.min(x, axis=1), rtol=rtol, atol=atol)
      _assert_ieee_equal(np.asarray(mx), np.max(x, axis=1), rtol=rtol, atol=atol)
      _assert_ieee_equal(np.asarray(v), np.var(x, axis=1), rtol=rtol, atol=atol)

# All-masked -1e9 attention VJP on CUDA simulator (verifies monoidal_gpu exp(s - m) / l)
rng = np.random.default_rng(6099)
qs = rng.standard_normal((1, 1, 10, 8)).astype(np.float32) * np.float32(0.3)
ks = rng.standard_normal((1, 1, 12, 8)).astype(np.float32) * np.float32(0.3)
vs = rng.standard_normal((1, 1, 12, 6)).astype(np.float32) * np.float32(0.3)
ms = (np.arange(12)[None, :] <= np.arange(10)[:, None]).copy()
ms[0, :] = False
ms[5, :] = False

with par.options(backend="cuda", blas=False, fast_math=False, device_threshold=1, device_fallback="error", verify=True):
  val_gpu, (dq_gpu, dk_gpu, dv_gpu) = par.value_and_grad(_masked_attn_loss, argnum=(0, 1, 2))(qs, ks, vs, ms)
with par.options(backend="c", blas=False, fast_math=False, verify=True):
  val_cpu, (dq_cpu, dk_cpu, dv_cpu) = par.value_and_grad(_masked_attn_loss, argnum=(0, 1, 2))(qs, ks, vs, ms)

np.testing.assert_allclose(float(val_gpu), float(val_cpu), rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(np.asarray(dq_gpu), dq_cpu, rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(np.asarray(dk_gpu), dk_cpu, rtol=1e-4, atol=1e-4)
np.testing.assert_allclose(np.asarray(dv_gpu), dv_cpu, rtol=1e-4, atol=1e-4)
print("cuda-sim-semantic-edge-ok")
"""
  script = tmp_path / "run_cuda_sim_semantic_edge.py"
  script.write_text(code)
  env = dict(os.environ, PARAKEET_CUDA_SIMULATE="1", PYTHONPATH=_REPO_ROOT)
  proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, check=False)
  assert proc.returncode == 0 and "cuda-sim-semantic-edge-ok" in proc.stdout, proc.stdout + proc.stderr
