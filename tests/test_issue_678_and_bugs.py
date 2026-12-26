"""Tests for issue #678 (multi-field par.reduce, np.diff prepend/append,
N-D np.nonzero/np.argwhere, np.trapezoid, np.gradient, np.cov/np.corrcoef)
and DataFrame EncodedArray column construction.
"""

from __future__ import annotations

import dataclasses
import functools
import sys
from typing import NamedTuple

import numpy as np
import pytest

import parakeet as par
from parakeet import pandas as ppd


class _PairNT(NamedTuple):
  m: float
  l: float


@par.record
@dataclasses.dataclass(frozen=True)
class _WelfordState:
  n: float
  mean: float
  m2: float


# ---------------------------------------------------------------------------
# 1. Multi-field par.reduce and functools.reduce (#678)
# ---------------------------------------------------------------------------


def _online_softmax_comb(a, b):
  m1, l1 = a
  m2, l2 = b
  m = max(m1, m2)
  return (m, l1 * np.exp(m1 - m) + l2 * np.exp(m2 - m))


def _welford_comb(a, b):
  n1, m1, s1 = a
  n2, m2, s2 = b
  n = n1 + n2
  delta = m2 - m1
  mean = m1 + delta * (n2 / n)
  m2_out = s1 + s2 + delta * delta * (n1 * n2 / n)
  return (n, mean, m2_out)


def _welford_record_comb(a: _WelfordState, b: _WelfordState) -> _WelfordState:
  n = a.n + b.n
  delta = b.mean - a.mean
  mean = a.mean + delta * (b.n / n)
  m2_out = a.m2 + b.m2 + delta * delta * (a.n * b.n / n)
  return _WelfordState(n, mean, m2_out)


def _minmax_comb(a, b):
  lo1, hi1 = a
  lo2, hi2 = b
  return (lo1 if lo1 < lo2 else lo2, hi1 if hi1 > hi2 else hi2)


def _nonassoc_comb(a, b):
  x1, y1 = a
  x2, y2 = b
  return (x1 - x2, y1 - 2.0 * y2)


def test_multifield_reduce_online_softmax_parallel_ir():
  @par.jit
  def fn(scores, weights):
    return par.reduce(_online_softmax_comb, (scores, weights))

  rng = np.random.default_rng(1)
  scores = rng.standard_normal(512)
  weights = rng.uniform(0.1, 2.0, size=512)

  m_out, l_out = fn(scores, weights)
  m_ref = np.max(scores)
  l_ref = np.sum(weights * np.exp(scores - m_ref))
  np.testing.assert_allclose(m_out, m_ref, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(l_out, l_ref, rtol=1e-11, atol=1e-11)

  # Verify general IR associativity analysis proved it associative and parallel.
  spec = fn.specialize(scores, weights)
  assert "fold(structured," in spec.operators
  assert "parallel[reduce]" in spec.ir or "parallel" in spec.operators


def test_multifield_reduce_welford_tuple_and_record():
  @par.jit
  def fn_tuple(xs):
    ones = np.ones_like(xs)
    zeros = np.zeros_like(xs)
    return par.reduce(_welford_comb, (ones, xs, zeros))

  @par.jit
  def fn_record(xs):
    st = _WelfordState(np.ones_like(xs), xs, np.zeros_like(xs))
    return par.reduce(_welford_record_comb, st)

  rng = np.random.default_rng(2)
  xs = rng.standard_normal(257) * 3.5 + 7.2
  n_t, mean_t, m2_t = fn_tuple(xs)
  res_r = fn_record(xs)

  np.testing.assert_allclose(n_t, float(len(xs)), rtol=1e-12)
  np.testing.assert_allclose(mean_t, np.mean(xs), rtol=1e-12)
  np.testing.assert_allclose(m2_t, np.sum((xs - np.mean(xs)) ** 2), rtol=1e-11)
  assert isinstance(res_r, _WelfordState)
  np.testing.assert_allclose(res_r.n, n_t, rtol=1e-12)
  np.testing.assert_allclose(res_r.mean, mean_t, rtol=1e-12)
  np.testing.assert_allclose(res_r.m2, m2_t, rtol=1e-11)

  spec = fn_tuple.specialize(xs)
  assert "fold(structured," in spec.operators


def test_multifield_reduce_namedtuple_and_dict():
  def nt_comb(a: _PairNT, b: _PairNT) -> _PairNT:
    m = a.m if a.m > b.m else b.m
    return _PairNT(m, a.l * np.exp(a.m - m) + b.l * np.exp(b.m - m))

  def dict_comb(a, b):
    return {"s": a["s"] + b["s"], "p": a["p"] * b["p"]}

  @par.jit
  def fn_nt(s, w):
    return par.reduce(nt_comb, _PairNT(s, w))

  @par.jit
  def fn_dict(a, b):
    return par.reduce(dict_comb, {"s": a, "p": b})

  s = np.array([1.0, 3.0, 2.0, -0.5])
  w = np.array([0.5, 1.5, 2.0, 1.0])
  out_nt = fn_nt(s, w)
  assert isinstance(out_nt, _PairNT)
  np.testing.assert_allclose(out_nt.m, 3.0)
  np.testing.assert_allclose(out_nt.l, np.sum(w * np.exp(s - 3.0)))

  a = np.array([1.0, 2.0, 3.0, 4.0])
  b = np.array([2.0, 3.0, 0.5, 1.5])
  out_d = fn_dict(a, b)
  assert isinstance(out_d, dict)
  np.testing.assert_allclose(out_d["s"], 10.0)
  np.testing.assert_allclose(out_d["p"], 4.5)


def test_multifield_reduce_nd_and_axes():
  @par.jit
  def fn_all(a, b):
    return par.reduce(_minmax_comb, (a, b))

  @par.jit
  def fn_ax0(a, b):
    return par.reduce(_minmax_comb, (a, b), axis=0)

  @par.jit
  def fn_ax1(a, b):
    return par.reduce(_minmax_comb, (a, b), axis=1)

  @par.jit
  def fn_ax_tuple(a, b):
    return par.reduce(_minmax_comb, (a, b), axis=(0, 2))

  rng = np.random.default_rng(3)
  x2 = rng.standard_normal((5, 7))
  y2 = rng.standard_normal((5, 7))
  lo, hi = fn_all(x2, y2)
  np.testing.assert_allclose(lo, np.min(x2))
  np.testing.assert_allclose(hi, np.max(y2))

  lo0, hi0 = fn_ax0(x2, y2)
  np.testing.assert_allclose(lo0, np.min(x2, axis=0))
  np.testing.assert_allclose(hi0, np.max(y2, axis=0))

  lo1, hi1 = fn_ax1(x2, y2)
  np.testing.assert_allclose(lo1, np.min(x2, axis=1))
  np.testing.assert_allclose(hi1, np.max(y2, axis=1))

  x3 = rng.standard_normal((3, 4, 5))
  y3 = rng.standard_normal((3, 4, 5))
  lo_t, hi_t = fn_ax_tuple(x3, y3)
  np.testing.assert_allclose(lo_t, np.min(x3, axis=(0, 2)))
  np.testing.assert_allclose(hi_t, np.max(y3, axis=(0, 2)))


def test_multifield_reduce_init_empty_and_nonassociative():
  def sum_pair(a, b):
    return (a[0] + b[0], a[1] + b[1])

  @par.jit
  def fn_seeded(a, b):
    return par.reduce(sum_pair, (a, b), init=(10.0, 20.0))

  @par.jit
  def fn_seeded_ax1(a, b):
    return par.reduce(sum_pair, (a, b), init=(10.0, 20.0), axis=1)

  @par.jit
  def fn_unseeded(a, b):
    return par.reduce(sum_pair, (a, b))

  @par.jit
  def fn_unseeded_ax1(a, b):
    return par.reduce(sum_pair, (a, b), axis=1)

  @par.jit
  def fn_nonassoc(a, b):
    return par.reduce(_nonassoc_comb, (a, b), init=(100.0, 50.0))

  @par.jit
  def fn_functools(a, b):
    return functools.reduce(_nonassoc_comb, (a, b), (100.0, 50.0))

  a = np.array([1.0, 2.0, 3.0, 4.0])
  b = np.array([5.0, 6.0, 7.0, 8.0])
  np.testing.assert_allclose(fn_seeded(a, b), (20.0, 46.0))
  np.testing.assert_allclose(fn_seeded(np.empty(0), np.empty(0)), (10.0, 20.0))

  s0, s1 = fn_seeded_ax1(np.empty((3, 0)), np.empty((3, 0)))
  np.testing.assert_allclose(s0, [10.0, 10.0, 10.0])
  np.testing.assert_allclose(s1, [20.0, 20.0, 20.0])

  with pytest.raises(ValueError, match="empty"):
    fn_unseeded(np.empty(0), np.empty(0))
  with pytest.raises(ValueError, match="empty"):
    fn_unseeded_ax1(np.empty((3, 0)), np.empty((3, 0)))
  # 0 output lanes with 0-length reduced axis has no empty lane to fail on.
  e0, e1 = fn_unseeded_ax1(np.empty((0, 0)), np.empty((0, 0)))
  assert e0.shape == (0,) and e1.shape == (0,)

  # Exact sequential left-fold check for non-associative combiner with init.
  ref = functools.reduce(_nonassoc_comb, zip(a.tolist(), b.tolist(), strict=True), (100.0, 50.0))
  np.testing.assert_allclose(fn_nonassoc(a, b), ref, rtol=1e-12)
  np.testing.assert_allclose(fn_functools(a, b), ref, rtol=1e-12)

  spec = fn_nonassoc.specialize(a, b)
  assert "fold(structured," not in spec.operators
  assert "parallel[reduce]" not in spec.ir


def test_multifield_reduce_heterogeneous_init():
  def weighted_dot(acc, pair):
    return acc + pair[0] * pair[1]

  def triple_acc(acc, pair):
    s, sq, cnt = acc
    x, w = pair
    return (s + x * w, sq + x * x * w, cnt + w)

  @par.jit
  def fn_scalar(a, b):
    return par.reduce(weighted_dot, (a, b), init=0.0)

  @par.jit
  def fn_scalar_ax1(a, b):
    return par.reduce(weighted_dot, (a, b), init=1.5, axis=1)

  @par.jit
  def fn_triple(a, b):
    return par.reduce(triple_acc, (a, b), init=(0.0, 0.0, 0.0), axis=1)

  a = np.array([1.0, 2.0, 3.0])
  b = np.array([4.0, 5.0, 6.0])
  np.testing.assert_allclose(fn_scalar(a, b), np.dot(a, b))
  np.testing.assert_allclose(fn_scalar(np.empty(0), np.empty(0)), 0.0)

  a2 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
  b2 = np.array([[0.5, 1.0, 1.5], [2.0, 0.5, 1.0]])
  np.testing.assert_allclose(fn_scalar_ax1(a2, b2), 1.5 + np.sum(a2 * b2, axis=1))

  s, sq, cnt = fn_triple(a2, b2)
  np.testing.assert_allclose(s, np.sum(a2 * b2, axis=1))
  np.testing.assert_allclose(sq, np.sum(a2 * a2 * b2, axis=1))
  np.testing.assert_allclose(cnt, np.sum(b2, axis=1))


def test_multifield_reduce_autodiff():
  def loss_lse(scores, weights):
    m, l = par.reduce(_online_softmax_comb, (scores, weights))
    return m + np.log(l)

  def loss_hetero(a, b):
    return par.reduce(lambda acc, p: acc + p[0] * p[1] * p[1], (a, b), init=0.0)

  rng = np.random.default_rng(4)
  scores = rng.standard_normal(16)
  weights = rng.uniform(0.5, 2.0, size=16)

  ds, dw = par.grad(loss_lse, argnum=(0, 1))(scores, weights)
  # Analytical gradient of log(sum(w_i * exp(s_i)))
  p = weights * np.exp(scores - np.max(scores))
  z = np.sum(p)
  np.testing.assert_allclose(ds, p / z, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(dw, np.exp(scores - np.max(scores)) / z, rtol=1e-6, atol=1e-6)

  da, db = par.grad(loss_hetero, argnum=(0, 1))(scores, weights)
  np.testing.assert_allclose(da, weights * weights, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(db, 2.0 * scores * weights, rtol=1e-6, atol=1e-6)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX compiler")
def test_multifield_reduce_cuda_simulate(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit(backend="cuda")
  def fn_1d(scores, weights):
    return par.reduce(_online_softmax_comb, (scores, weights))

  @par.jit(backend="cuda")
  def fn_ax1(a, b):
    return par.reduce(_minmax_comb, (a, b), axis=1)

  rng = np.random.default_rng(5)
  scores = rng.standard_normal(64)
  weights = rng.uniform(0.2, 1.5, size=64)
  m_out, l_out = fn_1d(scores, weights)
  m_ref = np.max(scores)
  np.testing.assert_allclose(m_out, m_ref, rtol=1e-11)
  np.testing.assert_allclose(l_out, np.sum(weights * np.exp(scores - m_ref)), rtol=1e-10)

  x2 = rng.standard_normal((8, 16))
  y2 = rng.standard_normal((8, 16))
  lo, hi = fn_ax1(x2, y2)
  np.testing.assert_allclose(lo, np.min(x2, axis=1))
  np.testing.assert_allclose(hi, np.max(y2, axis=1))


# ---------------------------------------------------------------------------
# 2. np.diff with prepend / append (#678)
# ---------------------------------------------------------------------------


def test_diff_prepend_append():
  @par.jit
  def d_pre_scalar(x):
    return np.diff(x, prepend=0.0)

  @par.jit
  def d_app_scalar(x):
    return np.diff(x, append=10.0)

  @par.jit
  def d_both_n2(x):
    return np.diff(x, n=2, prepend=1.0, append=5.0)

  @par.jit
  def d_n0(x):
    return np.diff(x, n=0, prepend=99.0)

  @par.jit
  def d_novalue(x):
    return np.diff(x, prepend=np._NoValue, append=np._NoValue)

  @par.jit
  def d_2d_arrays(x, pre, app):
    return np.diff(x, axis=1, prepend=pre, append=app)

  @par.jit
  def d_2d_ax0_scalar(x):
    return np.diff(x, axis=0, prepend=-1.0, append=2.0)

  @par.jit
  def d_bool(x):
    return np.diff(x, prepend=True)

  x = np.array([1.0, 4.0, 9.0, 16.0])
  np.testing.assert_allclose(d_pre_scalar(x), np.diff(x, prepend=0.0))
  np.testing.assert_allclose(d_app_scalar(x), np.diff(x, append=10.0))
  np.testing.assert_allclose(d_both_n2(x), np.diff(x, n=2, prepend=1.0, append=5.0))
  np.testing.assert_allclose(d_n0(x), np.diff(x, n=0, prepend=99.0))
  np.testing.assert_allclose(d_novalue(x), np.diff(x))

  # Empty inputs
  e = np.empty(0, dtype=np.float64)
  np.testing.assert_allclose(d_pre_scalar(e), np.diff(e, prepend=0.0))
  np.testing.assert_allclose(d_novalue(e), np.diff(e))

  x2 = np.arange(12.0).reshape(3, 4)
  pre = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
  app = np.array([[-1.0], [-2.0], [-3.0]])
  np.testing.assert_allclose(d_2d_arrays(x2, pre, app), np.diff(x2, axis=1, prepend=pre, append=app))
  np.testing.assert_allclose(d_2d_ax0_scalar(x2), np.diff(x2, axis=0, prepend=-1.0, append=2.0))

  b = np.array([True, False, False, True])
  np.testing.assert_array_equal(d_bool(b), np.diff(b, prepend=True))


def test_diff_prepend_append_autodiff():
  def loss(x, p, a):
    d = np.diff(x, prepend=p, append=a)
    return np.sum(d * d)

  x = np.array([1.5, -2.0, 3.5, 0.5])
  p = np.array([0.25])
  a = np.array([4.0, -1.0])
  dx, dp, da = par.grad(loss, argnum=(0, 1, 2))(x, p, a)
  eps = 1e-6
  for i in range(len(x)):
    xp, xm = x.copy(), x.copy()
    xp[i] += eps
    xm[i] -= eps
    num = (np.sum(np.diff(xp, prepend=p, append=a) ** 2) - np.sum(np.diff(xm, prepend=p, append=a) ** 2)) / (2 * eps)
    np.testing.assert_allclose(dx[i], num, rtol=1e-5, atol=1e-5)
  pp_p, pm_p = p + eps, p - eps
  num_p = (np.sum(np.diff(x, prepend=pp_p, append=a) ** 2) - np.sum(np.diff(x, prepend=pm_p, append=a) ** 2)) / (
    2 * eps
  )
  np.testing.assert_allclose(dp[0], num_p, rtol=1e-5, atol=1e-5)
  for i in range(len(a)):
    ap, am = a.copy(), a.copy()
    ap[i] += eps
    am[i] -= eps
    num_a = (np.sum(np.diff(x, prepend=p, append=ap) ** 2) - np.sum(np.diff(x, prepend=p, append=am) ** 2)) / (2 * eps)
    np.testing.assert_allclose(da[i], num_a, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. N-D np.nonzero, 1-arg np.where, and np.argwhere (#678)
# ---------------------------------------------------------------------------


def test_nd_nonzero_where_and_argwhere():
  @par.jit
  def fn_nz(a):
    return np.nonzero(a)

  @par.jit
  def fn_where1(a):
    return np.where(a)

  @par.jit
  def fn_method(a):
    return a.nonzero()

  @par.jit
  def fn_aw(a):
    return np.argwhere(a)

  a1 = np.array([0, 2, 0, 5, 0])
  a2 = np.array([[0, 1, 0], [3, 0, 4], [0, 0, 0]])
  a3 = np.arange(24).reshape(2, 3, 4) % 5 == 0
  empty_false = np.zeros((3, 4), dtype=bool)
  empty_ax0 = np.zeros((0, 3), dtype=np.int64)
  empty_ax1 = np.zeros((3, 0), dtype=np.int64)

  for arr in (a1, a2, a3, empty_false, empty_ax0, empty_ax1):
    ref_nz = np.nonzero(arr)
    for out in (fn_nz(arr), fn_where1(arr), fn_method(arr)):
      assert len(out) == len(ref_nz)
      for o, r in zip(out, ref_nz, strict=True):
        np.testing.assert_array_equal(o, r)
    np.testing.assert_array_equal(fn_aw(arr), np.argwhere(arr))

  # 0-D semantics match NumPy 2.x
  with pytest.raises(ValueError):
    fn_nz(np.array(True))
  assert fn_aw(np.array(True)).shape == (1, 0)
  assert fn_aw(np.array(False)).shape == (0, 0)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX compiler")
def test_nd_nonzero_argwhere_cuda_simulate(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit(backend="cuda")
  def fn_nz2(a):
    return np.nonzero(a)

  @par.jit(backend="cuda")
  def fn_aw2(a):
    return np.argwhere(a)

  a2 = np.array([[0, 1, 0, 2], [3, 0, 4, 0], [0, 0, 0, 5]])
  r0, r1 = fn_nz2(a2)
  ref0, ref1 = np.nonzero(a2)
  np.testing.assert_array_equal(r0, ref0)
  np.testing.assert_array_equal(r1, ref1)
  np.testing.assert_array_equal(fn_aw2(a2), np.argwhere(a2))


# ---------------------------------------------------------------------------
# 4. np.trapezoid (#678)
# ---------------------------------------------------------------------------


def test_trapezoid_and_autodiff():
  @par.jit
  def trap_dx(y, dx):
    return np.trapezoid(y, dx=dx)

  @par.jit
  def trap_x(y, x):
    return np.trapezoid(y, x=x)

  @par.jit
  def trap_ax0(y, x):
    return np.trapezoid(y, x=x, axis=0)

  @par.jit
  def trap_ax1(y):
    return np.trapezoid(y, dx=0.5, axis=1)

  y1 = np.array([1.0, 2.0, 4.0, 7.0])
  x1 = np.array([0.0, 0.5, 2.0, 5.0])
  np.testing.assert_allclose(trap_dx(y1, 0.25), np.trapezoid(y1, dx=0.25))
  np.testing.assert_allclose(trap_x(y1, x1), np.trapezoid(y1, x=x1))

  # float32 and int64 dtypes
  y_f32 = np.array([1.0, 2.0, 4.0], dtype=np.float32)
  res_f32 = trap_dx(y_f32, np.float32(0.5))
  assert np.asarray(res_f32).dtype == np.float32
  np.testing.assert_allclose(res_f32, np.trapezoid(y_f32, dx=np.float32(0.5)))

  y_i64 = np.array([1, 2, 4], dtype=np.int64)
  res_i64 = trap_dx(y_i64, 2)
  assert np.asarray(res_i64).dtype == np.float64
  np.testing.assert_allclose(res_i64, np.trapezoid(y_i64, dx=2))

  # 2-D with 1-D x and matching 2-D x
  y2 = np.arange(12.0).reshape(3, 4)
  x_ax0 = np.array([0.0, 1.5, 4.0])
  x_2d = np.array([[0.0, 0.5, 1.0, 1.5], [1.0, 2.0, 3.0, 4.0], [2.5, 4.0, 6.0, 8.5]])
  np.testing.assert_allclose(trap_ax0(y2, x_ax0), np.trapezoid(y2, x=x_ax0, axis=0))
  np.testing.assert_allclose(trap_ax0(y2, x_2d), np.trapezoid(y2, x=x_2d, axis=0))
  np.testing.assert_allclose(trap_ax1(y2), np.trapezoid(y2, dx=0.5, axis=1))

  # Length-0 and length-1 edge cases
  np.testing.assert_allclose(trap_dx(np.empty(0), 1.0), 0.0)
  np.testing.assert_allclose(trap_dx(np.array([5.0]), 1.0), 0.0)
  np.testing.assert_allclose(trap_x(np.empty(0), np.empty(0)), 0.0)
  np.testing.assert_allclose(trap_x(np.array([5.0]), np.array([2.0])), 0.0)
  np.testing.assert_allclose(trap_ax1(np.empty((3, 0))), np.zeros(3))
  np.testing.assert_allclose(trap_ax1(np.ones((3, 1))), np.zeros(3))

  # Autodiff w.r.t. y and x
  def loss_tx(y, x):
    return np.trapezoid(y * y, x=x)

  dy, dx = par.grad(loss_tx, argnum=(0, 1))(y1, x1)
  eps = 1e-6
  for i in range(len(y1)):
    yp, ym = y1.copy(), y1.copy()
    yp[i] += eps
    ym[i] -= eps
    np.testing.assert_allclose(
      dy[i], (np.trapezoid(yp * yp, x=x1) - np.trapezoid(ym * ym, x=x1)) / (2 * eps), rtol=1e-5
    )
    xp, xm = x1.copy(), x1.copy()
    xp[i] += eps
    xm[i] -= eps
    np.testing.assert_allclose(
      dx[i], (np.trapezoid(y1 * y1, x=xp) - np.trapezoid(y1 * y1, x=xm)) / (2 * eps), rtol=1e-5
    )


# ---------------------------------------------------------------------------
# 5. np.gradient (#678)
# ---------------------------------------------------------------------------


def test_gradient_uniform_nonuniform_and_autodiff():
  @par.jit
  def g1_e1(f):
    return np.gradient(f, 0.5, edge_order=1)

  @par.jit
  def g1_e2(f):
    return np.gradient(f, 0.5, edge_order=2)

  @par.jit
  def g1_x_e1(f, x):
    return np.gradient(f, x, edge_order=1)

  @par.jit
  def g1_x_e2(f, x):
    return np.gradient(f, x, edge_order=2)

  @par.jit
  def g2_all(f, x0, x1):
    return np.gradient(f, x0, x1, edge_order=2)

  @par.jit
  def g2_ax1(f):
    return np.gradient(f, 2.0, axis=1, edge_order=2)

  @par.jit
  def g3_axes(f):
    return np.gradient(f, 0.5, 2.0, axis=(0, 2), edge_order=1)

  # Exact quadratic test: edge_order=2 is exact even at endpoints!
  x_u = np.arange(6, dtype=np.float64) * 0.5
  f_u = 3.0 * x_u * x_u - 2.0 * x_u + 1.0
  np.testing.assert_allclose(g1_e1(f_u), np.gradient(f_u, 0.5, edge_order=1), rtol=1e-12)
  np.testing.assert_allclose(g1_e2(f_u), np.gradient(f_u, 0.5, edge_order=2), rtol=1e-12)
  np.testing.assert_allclose(g1_e2(f_u), 6.0 * x_u - 2.0, rtol=1e-12)

  x_nu = np.array([0.0, 0.3, 1.1, 2.5, 4.0, 6.2])
  f_nu = 2.5 * x_nu * x_nu + 0.7 * x_nu - 4.0
  np.testing.assert_allclose(g1_x_e1(f_nu, x_nu), np.gradient(f_nu, x_nu, edge_order=1), rtol=1e-12)
  np.testing.assert_allclose(g1_x_e2(f_nu, x_nu), np.gradient(f_nu, x_nu, edge_order=2), rtol=1e-12)
  np.testing.assert_allclose(g1_x_e2(f_nu, x_nu), 5.0 * x_nu + 0.7, rtol=1e-12)

  # 2-D mixed (coordinate array + scalar) and 3-D multi-axis
  rng = np.random.default_rng(6)
  f2 = rng.standard_normal((5, 6))
  x0 = np.array([0.0, 0.4, 1.0, 2.1, 3.5])
  g0, g1 = g2_all(f2, x0, 1.5)
  ref0, ref1 = np.gradient(f2, x0, 1.5, edge_order=2)
  np.testing.assert_allclose(g0, ref0, rtol=1e-12)
  np.testing.assert_allclose(g1, ref1, rtol=1e-12)
  np.testing.assert_allclose(g2_ax1(f2), np.gradient(f2, 2.0, axis=1, edge_order=2), rtol=1e-12)

  f3 = rng.standard_normal((4, 3, 5))
  ga, gc = g3_axes(f3)
  ra, rc = np.gradient(f3, 0.5, 2.0, axis=(0, 2), edge_order=1)
  np.testing.assert_allclose(ga, ra, rtol=1e-12)
  np.testing.assert_allclose(gc, rc, rtol=1e-12)

  # Exact dtype preservation matching NumPy 2.x
  f32 = np.array([1.0, 3.0, 7.0, 13.0], dtype=np.float32)
  x64 = np.array([0.0, 1.0, 2.5, 5.0], dtype=np.float64)
  assert g1_e2(f32).dtype == np.float32
  assert g1_x_e2(f32, x64).dtype == np.float32
  assert g1_e1(np.array([1, 2, 4], dtype=np.int64)).dtype == np.float64

  # Too small raises ValueError
  with pytest.raises(ValueError, match="too small"):
    g1_e1(np.array([1.0]))
  with pytest.raises(ValueError, match="too small"):
    g1_e2(np.array([1.0, 2.0]))

  # Autodiff w.r.t. f and non-uniform x
  def loss_g(f, x):
    g = np.gradient(f, x, edge_order=2)
    return np.sum(g * g)

  df, dx = par.grad(loss_g, argnum=(0, 1))(f_nu, x_nu)
  eps = 1e-6
  for i in range(len(f_nu)):
    fp, fm = f_nu.copy(), f_nu.copy()
    fp[i] += eps
    fm[i] -= eps
    np.testing.assert_allclose(
      df[i],
      (np.sum(np.gradient(fp, x_nu, edge_order=2) ** 2) - np.sum(np.gradient(fm, x_nu, edge_order=2) ** 2)) / (2 * eps),
      rtol=1e-5,
      atol=1e-5,
    )
    xp, xm = x_nu.copy(), x_nu.copy()
    xp[i] += eps
    xm[i] -= eps
    np.testing.assert_allclose(
      dx[i],
      (np.sum(np.gradient(f_nu, xp, edge_order=2) ** 2) - np.sum(np.gradient(f_nu, xm, edge_order=2) ** 2)) / (2 * eps),
      rtol=1e-5,
      atol=1e-5,
    )


# ---------------------------------------------------------------------------
# 6. np.cov and np.corrcoef (#678)
# ---------------------------------------------------------------------------


def test_cov_and_corrcoef_and_autodiff():
  @par.jit
  def cov_1d(x):
    return np.cov(x)

  @par.jit
  def cov_xy(x, y):
    return np.cov(x, y)

  @par.jit
  def cov_rowvar_false(x):
    return np.cov(x, rowvar=False, bias=True)

  @par.jit
  def cov_ddof(x):
    return np.cov(x, ddof=2)

  @par.jit
  def cov_weighted(x, fw, aw):
    return np.cov(x, fweights=fw, aweights=aw)

  @par.jit
  def cov_f32(x):
    return np.cov(x, dtype=np.float32)

  @par.jit
  def corr_1d(x):
    return np.corrcoef(x)

  @par.jit
  def corr_2d(x):
    return np.corrcoef(x)

  @par.jit
  def corr_xy_rf(x, y):
    return np.corrcoef(x, y, rowvar=False)

  rng = np.random.default_rng(7)
  x1 = rng.standard_normal(12)
  y1 = rng.standard_normal(12)
  x2 = rng.standard_normal((4, 15))
  y2 = rng.standard_normal((2, 15))
  fw = np.array([1, 2, 1, 3, 2, 1, 1, 2, 3, 1, 2, 1, 2, 1, 3], dtype=np.int64)
  aw = rng.uniform(0.2, 2.5, size=15)

  c1 = cov_1d(x1)
  assert np.asarray(c1).shape == ()
  np.testing.assert_allclose(c1, np.cov(x1), rtol=1e-12)
  np.testing.assert_allclose(cov_xy(x1, y1), np.cov(x1, y1), rtol=1e-12)
  np.testing.assert_allclose(cov_xy(x2, y2), np.cov(x2, y2), rtol=1e-12)
  np.testing.assert_allclose(cov_rowvar_false(x2), np.cov(x2, rowvar=False, bias=True), rtol=1e-12)
  np.testing.assert_allclose(cov_ddof(x2), np.cov(x2, ddof=2), rtol=1e-12)
  np.testing.assert_allclose(cov_weighted(x2, fw, aw), np.cov(x2, fweights=fw, aweights=aw), rtol=1e-11)

  # Default float64 on float32, and explicit dtype=np.float32
  x2_f32 = x2.astype(np.float32)
  assert np.asarray(cov_1d(x1.astype(np.float32))).dtype == np.float64
  assert cov_f32(x2_f32).dtype == np.float32
  np.testing.assert_allclose(cov_f32(x2_f32), np.cov(x2_f32, dtype=np.float32), rtol=1e-5, atol=1e-6)

  # corrcoef
  r1 = corr_1d(x1)
  assert np.asarray(r1).shape == ()
  np.testing.assert_allclose(r1, np.corrcoef(x1), rtol=1e-12)
  np.testing.assert_allclose(corr_2d(x2), np.corrcoef(x2), rtol=1e-12)
  np.testing.assert_allclose(corr_xy_rf(x2.T, y2.T), np.corrcoef(x2.T, y2.T, rowvar=False), rtol=1e-12)

  # Constant row produces NaN matching NumPy
  const_m = np.array([[2.0, 2.0, 2.0, 2.0], [1.0, 2.0, 4.0, 7.0]])
  r_const = corr_2d(const_m)
  assert np.isnan(r_const[0, 0]) and np.isnan(r_const[0, 1]) and np.isnan(r_const[1, 0])
  np.testing.assert_allclose(r_const[1, 1], 1.0, rtol=1e-12)

  # Autodiff through np.cov and np.corrcoef
  def loss_cov(x):
    c = np.cov(x)
    return np.sum(c * c)

  def loss_corr(x):
    r = np.corrcoef(x)
    return np.sum(r * r)

  small = rng.standard_normal((3, 5))
  dc = par.grad(loss_cov)(small)
  dr = par.grad(loss_corr)(small)
  eps = 1e-6
  for i in range(small.shape[0]):
    for j in range(small.shape[1]):
      sp, sm = small.copy(), small.copy()
      sp[i, j] += eps
      sm[i, j] -= eps
      np.testing.assert_allclose(dc[i, j], (np.sum(np.cov(sp) ** 2) - np.sum(np.cov(sm) ** 2)) / (2 * eps), rtol=1e-5)
      np.testing.assert_allclose(
        dr[i, j], (np.sum(np.corrcoef(sp) ** 2) - np.sum(np.corrcoef(sm) ** 2)) / (2 * eps), rtol=1e-5, atol=1e-5
      )


# ---------------------------------------------------------------------------
# 7. DataFrame construction with EncodedArray columns (bug fix)
# ---------------------------------------------------------------------------


def test_dataframe_accepts_encoded_array():
  codes = np.array([0, 1, 0, 2], dtype=np.int8)
  labels = ("us", "eu", "apac")
  enc = par.EncodedArray(codes, labels, value_format="u")
  vals = np.array([1.0, 2.0, 3.0, 4.0])

  df1 = ppd.DataFrame({"region": enc, "val": vals})
  df2 = ppd.DataFrame.from_dict({"region": enc, "val": vals})
  assert isinstance(df1["region"].values, par.EncodedArray)
  assert isinstance(df2["region"].values, par.EncodedArray)
  np.testing.assert_array_equal(df1["region"].values.codes, codes)
  assert df1["region"].values.domain == labels
  np.testing.assert_allclose(df1["val"].values, vals)

  # End-to-end get_dummies works directly on the constructed DataFrame.
  dummies = ppd.get_dummies(df1, columns=["region"])
  assert "val" in dummies.columns
  assert any(c.startswith("region_") for c in dummies.columns)


def test_centered_gram_ephemeral_bwd_soundness():
  """Regression test: fuse_ephemeral_pairwise_bwd must not fuse a consumer
  that reads an earlier reduction consumer's output buffer into the same inner
  reduction loop (silent partial-sum corruption on centered Gram / cov AD)."""

  def loss_centered_gram(x):
    xc = x - np.mean(x, axis=1, keepdims=True)
    c = xc @ xc.T
    return np.sum(c * c)

  rng = np.random.default_rng(11)
  x = rng.standard_normal((4, 7))
  g = par.grad(loss_centered_gram)(x)
  eps = 1e-6
  num = np.zeros_like(x)
  for i in range(x.shape[0]):
    for j in range(x.shape[1]):
      xp, xm = x.copy(), x.copy()
      xp[i, j] += eps
      xm[i, j] -= eps
      num[i, j] = (loss_centered_gram(xp) - loss_centered_gram(xm)) / (2 * eps)
  np.testing.assert_allclose(g, num, rtol=1e-6, atol=1e-6)
