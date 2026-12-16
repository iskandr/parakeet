"""Deep compiler soundness tests covering five high-risk areas:

1. Algebraic rewrites (IEEE-754 empty/masked homomorphism hoisting, non-associative
   and non-commutative combiners, negative scaling on min/max/abs).
2. Loop lifting with loop-carried forward/backward/overlapping/indirect dependencies.
3. Reverse-mode (`par.grad`) and forward-mode (`par.jvp`) AD against finite differences.
4. CPU (`c`/`multicore`) vs CUDA simulator differential testing.
5. Specialization cache across layouts, strides, aliasing, writeability, and closures.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par


# ===================================================================== 1. Algebraic rewrites


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_homomorphism_hoisting_empty_and_masked_ieee_soundness(backend):
  def f_sum_scale(x, k):
    return np.sum(x * k)

  def f_sum_div(x, k):
    return np.sum(x / k)

  def f_masked_scale(x, k):
    return np.sum((x * k)[x > 0.0])

  def f_max_shift(x, c):
    return np.max(x + c, initial=-np.inf)

  def f_min_shift(x, c):
    return np.min(x + c, initial=np.inf)

  empty = np.array([], dtype=np.float64)
  neg = np.array([-1.0, -2.0, -3.0], dtype=np.float64)
  pos = np.array([1.0, 2.0, 3.0], dtype=np.float64)

  # Empty and all-false masked reductions must return the neutral identity, not NaN
  assert par.jit(f_sum_scale)(empty, np.inf, _backend=backend) == 0.0
  assert par.jit(f_sum_scale)(empty, np.nan, _backend=backend) == 0.0
  assert par.jit(f_sum_div)(empty, 0.0, _backend=backend) == 0.0
  assert par.jit(f_masked_scale)(neg, np.inf, _backend=backend) == 0.0
  assert par.jit(f_masked_scale)(neg, np.nan, _backend=backend) == 0.0
  assert par.jit(f_max_shift)(empty, np.inf, _backend=backend) == -np.inf
  assert par.jit(f_min_shift)(empty, -np.inf, _backend=backend) == np.inf

  # Non-empty cases still compute exact results and preserve O(1) hoisted multiplication
  j_scale = par.jit(f_sum_scale)
  np.testing.assert_allclose(j_scale(pos, 2.5, _backend=backend), 15.0)
  np.testing.assert_allclose(par.jit(f_masked_scale)(pos, 2.5, _backend=backend), 15.0)
  np.testing.assert_allclose(par.jit(f_max_shift)(pos, 4.0, _backend=backend), 7.0)
  np.testing.assert_allclose(par.jit(f_min_shift)(pos, 4.0, _backend=backend), 5.0)
  spec = j_scale.specialize(pos, 2.5, _backend=backend)
  assert "hom_red" in spec.ir


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_non_associative_and_non_commutative_combiners(backend):
  def sub_fold(x):
    return par.reduce(lambda a, b: a - b, x)

  def weighted_fold(x):
    return par.reduce(lambda a, b: 0.5 * a + b, x)

  def last_wins_scatter(idx, vals):
    return par.scatter_reduce(8, idx, vals, op=lambda acc, x: x, init=-1.0)

  def affine_2field_fold(s, t):
    # Associative, non-commutative 2-field monoid: (a1, b1) o (a2, b2) = (a1*a2, b1*a2 + b2)
    def lift(i):
      return (s[i], t[i])

    def merge(p, q):
      return (p[0] * q[0], p[1] * q[0] + q[1])

    return par.fold(lift, merge, np.arange(s.shape[0]), init=(1.0, 0.0))

  x = np.array([10.0, 3.0, 2.0, 1.0, 4.0, 5.0, 2.0, 1.0] * 32)
  ref_sub = float(np.frompyfunc(lambda u, v: u - v, 2, 1).reduce(x))
  ref_w = float(np.frompyfunc(lambda u, v: 0.5 * u + v, 2, 1).reduce(x))
  np.testing.assert_allclose(par.jit(sub_fold)(x, _backend=backend), ref_sub, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(par.jit(weighted_fold)(x, _backend=backend), ref_w, rtol=1e-10, atol=1e-10)

  idx = np.array([0, 1, 0, 2, 1, 0, 3, 2, 1, 0] * 20, dtype=np.int64)
  vals = np.arange(len(idx), dtype=np.float64)
  ref_sc = np.full(8, -1.0)
  for k, v in zip(idx, vals):
    ref_sc[k] = v
  np.testing.assert_array_equal(par.jit(last_wins_scatter)(idx, vals, _backend=backend), ref_sc)

  rng = np.random.default_rng(123)
  s = rng.uniform(0.8, 1.2, 257)
  t = rng.standard_normal(257)
  a_ref, b_ref = 1.0, 0.0
  for si, ti in zip(s, t):
    a_ref, b_ref = a_ref * si, b_ref * si + ti
  ga, gb = par.jit(affine_2field_fold)(s, t, _backend=backend)
  np.testing.assert_allclose(ga, a_ref, rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(gb, b_ref, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_negative_factor_minmax_and_abs(backend):
  def f_max(x, k):
    return np.max(x * k)

  def f_min(x, k):
    return np.min(x * k)

  def f_abs(x, k):
    return np.sum(np.abs(x * k))

  x = np.array([-3.0, 1.0, 5.0])
  for k in (-2.5, 2.5, 0.0):
    np.testing.assert_allclose(par.jit(f_max)(x, k, _backend=backend), f_max(x, k))
    np.testing.assert_allclose(par.jit(f_min)(x, k, _backend=backend), f_min(x, k))
    np.testing.assert_allclose(par.jit(f_abs)(x, k, _backend=backend), f_abs(x, k))


# ===================================================================== 2. Loop lifting


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_loop_lifting_hidden_dependencies_and_overlapping_writes(backend):
  def dep_back(x):
    a = x.copy()
    for i in range(1, len(a) - 1):
      a[i] = a[i - 1] + a[i + 1]
    return a

  def rev_prefix(x):
    a = x.copy()
    for i in range(len(a) - 2, -1, -1):
      a[i] = a[i] + a[i + 1]
    return a

  def two_writes(x):
    a = x.copy()
    for i in range(1, len(a) - 1):
      a[i] = a[i - 1] + 1.0
      a[i + 1] = a[i] * 2.0
    return a

  def ordered_scatter(idx, vals):
    out = np.zeros(8, dtype=np.float64)
    for i in range(len(idx)):
      out[idx[i]] = vals[i]
    return out

  def aliased_inputs(a, b):
    for i in range(len(a)):
      a[i] = b[i] + 1.0
    return a

  x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
  for fn in (dep_back, rev_prefix, two_writes):
    np.testing.assert_allclose(par.jit(fn)(x.copy(), _backend=backend), fn(x.copy()))

  idx = np.array([0, 3, 0, 5, 3, 0, 7, 5, 3], dtype=np.int64)
  vals = np.arange(1, len(idx) + 1, dtype=np.float64)
  np.testing.assert_array_equal(par.jit(ordered_scatter)(idx, vals, _backend=backend), ordered_scatter(idx, vals))

  buf1 = np.arange(8, dtype=np.float64)
  buf2 = buf1.copy()
  par.jit(aliased_inputs)(buf1[1:], buf1[:-1], _backend=backend)
  aliased_inputs(buf2[1:], buf2[:-1])
  np.testing.assert_allclose(buf1, buf2)


# ===================================================================== 3. Reverse & forward AD


def _fd_grad(fn, x, eps=1e-6):
  x = np.asarray(x, dtype=np.float64)
  g = np.zeros_like(x)
  it = np.nditer(x, flags=["multi_index"])
  while not it.finished:
    idx = it.multi_index
    xp, xm = x.copy(), x.copy()
    xp[idx] += eps
    xm[idx] -= eps
    g[idx] = (float(fn(xp)) - float(fn(xm))) / (2.0 * eps)
    it.iternext()
  return g


def test_ad_reverse_and_forward_vs_finite_differences():
  rng = np.random.default_rng(11)
  x1 = rng.uniform(0.5, 2.0, 6)
  x2 = rng.uniform(-1.5, 1.5, (4, 5))
  idx = np.array([0, 2, 1, 2, 0, 3], dtype=np.int64)

  def f_scan(x):
    y = par.scan(lambda a, b: 0.7 * a + b, x)
    return np.sum(y**2)

  def f_aug_inplace(x):
    y = x.copy()
    y += x * x
    return np.sum(y**3)

  def f_scatter_ad(x):
    bins = par.scatter_add(4, idx, x * x)
    return np.sum(np.exp(bins * 0.2))

  def f_where_safe(x):
    safe = np.where(x > 0.0, x, 1.0)
    return np.sum(np.where(x > 0.0, np.log(safe), x * x))

  def f_while_ad(x):
    h = x
    i = 0
    while i < 3:
      h = h * 0.8 + np.sin(h)
      i += 1
    return np.sum(h**2)

  def f_masked_ad(x):
    return np.sum(x[x > 0.0] ** 2)

  def f_cumsum2d(x):
    return np.sum(np.cumsum(x, axis=1) * np.arange(1.0, 6.0))

  cases = [
    ("scan", f_scan, x1),
    ("aug_inplace", f_aug_inplace, x1),
    ("scatter_ad", f_scatter_ad, x1),
    ("where_safe", f_where_safe, np.array([-2.0, -0.5, 0.5, 2.0])),
    ("while_ad", f_while_ad, x1),
    ("masked_ad", f_masked_ad, np.array([-1.5, -0.3, 0.7, 1.8, -0.9, 2.1])),
    ("cumsum2d", f_cumsum2d, x2),
  ]
  for name, fn, inp in cases:
    ref = _fd_grad(fn, inp)
    got_rev = par.grad(fn)(inp.copy())
    np.testing.assert_allclose(got_rev, ref, rtol=1e-4, atol=1e-5, err_msg=f"rev {name}")
    v = rng.standard_normal(inp.shape)
    _, dy = par.jvp(fn, (inp.copy(),), (v,))
    np.testing.assert_allclose(float(dy), float(np.sum(ref * v)), rtol=1e-4, atol=1e-5, err_msg=f"jvp {name}")

  # stop_gradient and second derivative
  def f_sg(x):
    return np.sum(x * par.stop_gradient(x**2))

  np.testing.assert_allclose(par.grad(f_sg)(x1), x1**2, rtol=1e-6, atol=1e-6)

  def f_cubic(x):
    return np.sum(x**3 + np.sin(x))

  g1 = par.grad(f_cubic)
  g2 = par.grad(lambda x: np.sum(g1(x)))(x1)
  np.testing.assert_allclose(g2, 6.0 * x1 - np.sin(x1), rtol=1e-5, atol=1e-5)


# ===================================================================== 4. Cross-backend differential


def test_cpu_vs_cuda_simulator_differential(monkeypatch):
  if sys.platform == "win32":
    pytest.skip("CUDA simulator differential test uses POSIX shared library loading")

  from parakeet.backends.cuda import CudaDevice

  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  par.api._backends.pop("cuda", None)
  CudaDevice._instance = None
  try:

    def fn_masked_sum(x):
      return np.sum(x[x > 0.0])

    def fn_scan_ema(x):
      return par.scan(lambda a, b: 0.9 * a + b, x)

    def fn_scatter_max(idx, vals):
      return par.scatter_reduce(12, idx, vals, op=lambda a, b: a if a > b else b, init=-1e9)

    def fn_argmax_tie(x):
      return np.argmax(x, axis=1)

    def fn_3d_reduce(x):
      return np.sum(x * x, axis=1)

    rng = np.random.default_rng(99)
    x1 = rng.standard_normal(137).astype(np.float32)
    x3 = rng.standard_normal((7, 13, 11)).astype(np.float32)
    idx = rng.integers(0, 12, size=100, dtype=np.int64)
    vals = rng.standard_normal(100).astype(np.float32)
    x_ties = np.array([[1.0, 5.0, 5.0, 2.0], [3.0, np.nan, 4.0, np.nan]], dtype=np.float32)

    for name, fn, args in [
      ("masked_sum", fn_masked_sum, (x1,)),
      ("masked_empty", fn_masked_sum, (np.array([], dtype=np.float32),)),
      ("scan_ema", fn_scan_ema, (x1,)),
      ("scatter_max", fn_scatter_max, (idx, vals)),
      ("argmax_tie", fn_argmax_tie, (x_ties,)),
      ("3d_reduce", fn_3d_reduce, (x3,)),
    ]:
      ref = par.jit(fn)(*args, _backend="c")
      for b in ("multicore", "cuda"):
        got = par.jit(fn)(*(a.copy() for a in args), _backend=b)
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4, equal_nan=True, err_msg=f"{name}/{b}")
  finally:
    par.api._backends.pop("cuda", None)
    CudaDevice._instance = None


# ===================================================================== 5. Specialization cache


def test_specialization_cache_layouts_aliasing_and_flags():
  @par.jit
  def add_into(a, b):
    a[:] = a + b
    return a

  a1 = np.array([1.0, 2.0, 3.0, 4.0])
  b1 = np.array([10.0, 20.0, 30.0, 40.0])
  np.testing.assert_allclose(add_into(a1, b1), [11.0, 22.0, 33.0, 44.0])

  a2 = np.array([1.0, 2.0, 3.0, 4.0])
  np.testing.assert_allclose(add_into(a2, a2), [2.0, 4.0, 6.0, 8.0])

  base_got = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
  base_exp = base_got.copy()
  add_into(base_got[1:], base_got[:-1])
  base_exp[1:] = base_exp[1:] + base_exp[:-1]
  np.testing.assert_allclose(base_got, base_exp)

  rev_got = np.array([1.0, 2.0, 3.0, 4.0])
  rev_exp = rev_got.copy()
  add_into(rev_got, rev_got[::-1])
  rev_exp[:] = rev_exp + rev_exp[::-1]
  np.testing.assert_allclose(rev_got, rev_exp)

  ro = np.array([1.0, 2.0, 3.0, 4.0])
  ro.flags.writeable = False
  with pytest.raises(ValueError):
    add_into(ro, b1)

  @par.jit
  def mm(a, b):
    return a @ b

  rng = np.random.default_rng(5)
  A = rng.standard_normal((8, 6))
  B = rng.standard_normal((6, 7))
  for a, b in [
    (A, B),
    (np.asfortranarray(A), B),
    (A, np.asfortranarray(B)),
    (A[::-1, ::-1], B[::-1, :]),
    (A.astype(np.float32), B.astype(np.float32)),
    (np.zeros((4, 0)), np.zeros((0, 5))),
  ]:
    np.testing.assert_allclose(mm(a, b), a @ b, rtol=1e-5, atol=1e-5)
