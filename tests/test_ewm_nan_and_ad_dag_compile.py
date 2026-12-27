"""Regression tests for EWM NaN semantics, parallel Rolling(min_periods),
AD DAG unsharing, vertical-fusion let-binding, and memoized LICM CSE."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet import pandas as ppd


def _ref_ewm_mean(x: np.ndarray, alpha: float, *, adjust: bool, min_periods: int, ignore_na: bool) -> np.ndarray:
  n = len(x)
  req = max(1, int(min_periods))
  out = np.full(n, np.nan, dtype=np.float64)
  decay = 1.0 - alpha
  cnt = 0
  if adjust:
    num = 0.0
    den = 0.0
    last_val = np.nan
    for t in range(n):
      v = not np.isnan(x[t])
      if v:
        cnt += 1
        last_val = float(x[t])
      if decay == 0.0:
        out[t] = last_val if cnt >= req else np.nan
      else:
        sd = decay if (v or not ignore_na) else 1.0
        num = sd * num + (float(x[t]) if v else 0.0)
        den = sd * den + (1.0 if v else 0.0)
        out[t] = (num / den) if (cnt >= req and den > 0.0) else np.nan
    return out
  s = 0.0
  prev_valid = -1
  for t in range(n):
    v = not np.isnan(x[t])
    if v:
      cnt += 1
      if cnt == 1:
        s = float(x[t])
      elif ignore_na:
        s = decay * s + alpha * float(x[t])
      else:
        gap = float(t - prev_valid)
        w_prev = decay**gap
        w_tot = w_prev + alpha
        s = (w_prev * s + alpha * float(x[t])) / w_tot if w_tot > 0.0 else float(x[t])
      prev_valid = t
    out[t] = s if cnt >= req else np.nan
  return out


@par.jit
def _ewm_mean_compiled(s, alpha, adjust, min_periods, ignore_na):
  return s.ewm(alpha=alpha, adjust=adjust, min_periods=min_periods, ignore_na=ignore_na).mean().values


@pytest.mark.parametrize("alpha", [0.0, 0.3, 0.5, 1.0])
@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("ignore_na", [False, True])
@pytest.mark.parametrize("min_periods", [0, 2])
def test_ewm_float_nan_parity(alpha: float, adjust: bool, ignore_na: bool, min_periods: int):
  arr = np.array([np.nan, 1.0, np.nan, np.nan, 3.0, 2.0, np.nan, 5.0, np.nan], dtype=np.float64)
  s_pk = ppd.Series(arr)
  ref = _ref_ewm_mean(arr, alpha, adjust=adjust, min_periods=min_periods, ignore_na=ignore_na)

  # Eager parity
  eager = s_pk.ewm(alpha=alpha, adjust=adjust, min_periods=min_periods, ignore_na=ignore_na).mean().values
  np.testing.assert_allclose(eager, ref, rtol=1e-11, atol=1e-12, equal_nan=True)

  # Compiled parity
  with par.options(backend="multicore", num_threads=2):
    got = np.asarray(_ewm_mean_compiled(s_pk, alpha, adjust, min_periods, ignore_na))
  np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12, equal_nan=True)

  # Cross-check against real pandas when installed (pandas requires 0 < alpha <= 1)
  if alpha > 0.0:
    try:
      import pandas as pd

      pd_ref = (
        pd.Series(arr)
        .ewm(alpha=alpha, adjust=adjust, min_periods=min_periods, ignore_na=ignore_na)
        .mean()
        .to_numpy(dtype=np.float64)
      )
      np.testing.assert_allclose(got, pd_ref, rtol=1e-11, atol=1e-12, equal_nan=True)
    except ImportError:
      pass


@par.jit
def _rolling_mp_mean(s):
  return s.rolling(5, min_periods=2).mean().values


def test_rolling_min_periods_parallel_lowering():
  arr = np.array([1.0, np.nan, 3.0, 4.0, np.nan, 6.0, 7.0, 8.0], dtype=np.float64)
  s_pk = ppd.Series(arr)
  with par.options(backend="multicore", num_threads=2):
    got = np.asarray(_rolling_mp_mean(s_pk))
    src = _rolling_mp_mean.specialize(s_pk).source
  assert "static void parakeet_body_" in src
  expected = np.array([np.nan, np.nan, 2.0, 8.0 / 3.0, 8.0 / 3.0, 13.0 / 3.0, 5.0, 25.0 / 4.0])
  np.testing.assert_allclose(got, expected, rtol=1e-12, equal_nan=True)


@par.jit
def _lgamma_tgamma_loss(x):
  return (par.scipy.gammaln(x) + par.scipy.gamma(x) + par.scipy.digamma(x)).sum()


@par.jit
def _lgamma_tgamma_grad(x):
  return par.grad(_lgamma_tgamma_loss)(x)


@par.jit
def _lgamma_sum(x):
  return par.scipy.gammaln(x).sum()


def test_ad_dag_unsharing_prevents_exponential_c_bloat():
  x = np.array([0.25, 0.75, 1.5, 3.0, 6.5], dtype=np.float64)
  with par.options(backend="multicore", num_threads=2):
    g = np.asarray(_lgamma_tgamma_grad(x))
    src = _lgamma_tgamma_grad.specialize(x).source

  # Finite-difference accuracy check
  eps = 1e-6
  fd = np.zeros_like(x)
  for i in range(len(x)):
    xp, xm = x.copy(), x.copy()
    xp[i] += eps
    xm[i] -= eps
    fd[i] = (float(_lgamma_tgamma_loss(xp)) - float(_lgamma_tgamma_loss(xm))) / (2.0 * eps)
  np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-5)

  # Unshared DAG keeps max C line length tiny (was ~40,488 chars before unsharing)
  max_line = max(len(line) for line in src.splitlines())
  assert max_line < 4000, f"expected compact unshared C code, got max line length {max_line}"

  # Second-order derivative of gammaln (trigamma) via finite difference
  g1 = par.grad(_lgamma_sum)

  @par.jit
  def _g2_sum(z):
    return g1(z).sum()

  g2 = np.asarray(par.grad(_g2_sum)(x))
  fd2 = np.zeros_like(x)
  for i in range(len(x)):
    xp, xm = x.copy(), x.copy()
    xp[i] += eps
    xm[i] -= eps
    fd2[i] = (float(_g2_sum(xp)) - float(_g2_sum(xm))) / (2.0 * eps)
  np.testing.assert_allclose(g2, fd2, rtol=1e-4, atol=1e-5)


def _jvp_softmax_cumsum_loss(x, w):
  h = np.tanh(x @ w)
  mx = np.max(h, axis=1, keepdims=True)
  ex = np.exp(h - mx)
  sm = ex / np.sum(ex, axis=1, keepdims=True)
  return np.sum(np.cumsum(sm, axis=1) ** 2)


@par.jit
def _jvp_softmax_cumsum(x, w, dx, dw):
  return par.jvp(_jvp_softmax_cumsum_loss, (x, w), (dx, dw))


def test_licm_cse_memo_no_id_reuse_corruption():
  """Regression test for Python id() reuse inside LICM _ekey memoization
  when CSE replaces a child expression and constructs a fresh parent Prim."""
  rng = np.random.default_rng(2026)
  xm = (rng.standard_normal((12, 8)) * 0.4).astype(np.float32)
  wm = (rng.standard_normal((8, 6)) * 0.4).astype(np.float32)
  dxm = (rng.standard_normal((12, 8)) * 0.2).astype(np.float32)
  dwm = (rng.standard_normal((8, 6)) * 0.2).astype(np.float32)

  ref_val = float(_jvp_softmax_cumsum_loss(xm.astype(np.float64), wm.astype(np.float64)))
  eps = 1e-4
  ref_df = (
    float(_jvp_softmax_cumsum_loss(xm.astype(np.float64) + eps * dxm, wm.astype(np.float64) + eps * dwm))
    - float(_jvp_softmax_cumsum_loss(xm.astype(np.float64) - eps * dxm, wm.astype(np.float64) - eps * dwm))
  ) / (2 * eps)

  for opts in (
    dict(backend="c", fusion=False),
    dict(backend="c", fusion=True),
    dict(backend="multicore", num_threads=2),
  ):
    with par.options(**opts):
      val, df = _jvp_softmax_cumsum(xm, wm, dxm, dwm)
    np.testing.assert_allclose(float(val), ref_val, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(float(df), ref_df, rtol=1e-3, atol=1e-3)
