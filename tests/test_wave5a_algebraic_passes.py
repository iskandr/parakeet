"""Tests for Wave 5A (#248): Unify algebraic inference across middle-end transforms.

Covers:
1. loop_lift.py   — general symbolic combiner lifting + rank-d / multi-field wavefront lifting.
2. fusion.py      — general 2-pass-to-1-pass monoid fusion, broadened sibling fusion,
                    and generalized row-pipeline matching (coupled folds + multi-axis inner shapes).
3. reassociate.py — general semiring contraction chains + def-use generalized MLA absorption.
4. memory_budget.py — compiled associative monoid chunk merging, non-0 reduction axes,
                      multi-output tuples, and batched 2D scans.
"""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir


def _inspect_pass(jfn, args, target_pass: str, inspector, **opts):
  """Run ``jfn.trace_passes`` and evaluate ``inspector(fn)`` right after ``target_pass``."""
  results = []

  def _trace(name, fn):
    if name == target_pass:
      results.append(inspector(fn))

  with par.options(verify=True, **opts):
    jfn.trace_passes(*args, _trace=_trace)
  assert results, f"pass {target_pass!r} was not observed for {jfn.fn.__name__}"
  return results[-1]


# =============================================================================
# 1. loop_lift.py — General symbolic combiner & generalized wavefront lifting
# =============================================================================


def test_loop_lift_general_scalar_combiners():
  """Bitwise AND/OR/XOR, logaddexp, and custom associative scalar combiners all lift."""

  @par.jit
  def bitand_loop(x):
    acc = np.int64(-1)
    for i in range(x.shape[0]):
      acc = acc & x[i]
    return acc

  @par.jit
  def bitor_loop(x):
    acc = np.int64(0)
    for i in range(x.shape[0]):
      acc = acc | x[i]
    return acc

  @par.jit
  def bitxor_loop(x):
    acc = np.int64(0)
    for i in range(x.shape[0]):
      acc = acc ^ x[i]
    return acc

  @par.jit
  def logaddexp_loop(x):
    acc = np.float64(-np.inf)
    for i in range(x.shape[0]):
      acc = np.logaddexp(acc, x[i])
    return acc

  @par.jit
  def custom_assoc_loop(x):
    # (a, b) -> a + b + a*b  is associative on R with identity 0
    acc = 0.0
    for i in range(x.shape[0]):
      xi = x[i]
      acc = acc + xi + acc * xi
    return acc

  rng = np.random.default_rng(10)
  xi = rng.integers(0, 1 << 20, size=64, dtype=np.int64)
  xf = rng.uniform(-0.1, 0.1, size=64).astype(np.float64)

  cases = [
    (bitand_loop, (xi,), int(np.bitwise_and.reduce(xi)), True),
    (bitor_loop, (xi,), int(np.bitwise_or.reduce(xi)), True),
    (bitxor_loop, (xi,), int(np.bitwise_xor.reduce(xi)), True),
    (logaddexp_loop, (xf,), float(np.logaddexp.reduce(xf)), False),
    (custom_assoc_loop, (xf,), float(np.prod(1.0 + xf) - 1.0), False),
  ]

  for jfn, args, ref, exact in cases:
    has_for, has_red = _inspect_pass(
      jfn,
      args,
      "loop lift",
      lambda fn: (
        any(isinstance(s, ir.ForRange) for s in ir.walk_stmts(fn.body)),
        any(isinstance(s, ir.IndexReduce) for s in ir.walk_stmts(fn.body)),
      ),
    )
    assert not has_for, f"{jfn.fn.__name__} was not lifted"
    assert has_red, f"{jfn.fn.__name__} emitted no IndexReduce"
    with par.options(verify=True):
      got = jfn(*args)
    if exact:
      assert int(got) == ref
    else:
      np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-10)


def test_loop_lift_coupled_combiners_welford_online_lse_top2():
  """Welford (n, mean, m2), online LSE (m, l), and top-2 (t1, t2) lift to coupled IndexReduce."""

  @par.jit
  def welford_loop(x):
    n = 0.0
    mean = 0.0
    m2 = 0.0
    for i in range(x.shape[0]):
      xi = x[i]
      n = n + 1.0
      delta = xi - mean
      mean = mean + delta / n
      delta2 = xi - mean
      m2 = m2 + delta * delta2
    return n, mean, m2

  @par.jit
  def online_lse_loop(x):
    m = np.float64(-np.inf)
    l = 0.0
    for i in range(x.shape[0]):
      xi = x[i]
      m_new = np.maximum(m, xi)
      l = l * np.exp(m - m_new) + np.exp(xi - m_new)
      m = m_new
    return m, l

  @par.jit
  def top2_loop(x):
    t1 = np.float64(-np.inf)
    t2 = np.float64(-np.inf)
    for i in range(x.shape[0]):
      xi = x[i]
      if xi > t1:
        t2 = t1
        t1 = xi
      elif xi > t2:
        t2 = xi
    return t1, t2

  rng = np.random.default_rng(11)
  x = rng.standard_normal(128).astype(np.float64)

  # Welford
  has_for_w, has_carry_w = _inspect_pass(
    welford_loop,
    (x,),
    "loop lift",
    lambda fn: (
      any(isinstance(s, ir.ForRange) for s in ir.walk_stmts(fn.body)),
      any(f.carries for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexReduce) for f in s.folds),
    ),
  )
  assert not has_for_w and has_carry_w
  with par.options(verify=True):
    n_g, mean_g, m2_g = welford_loop(x)
  np.testing.assert_allclose(n_g, float(len(x)), rtol=1e-12)
  np.testing.assert_allclose(mean_g, np.mean(x), rtol=1e-10, atol=1e-10)
  np.testing.assert_allclose(m2_g, np.sum((x - np.mean(x)) ** 2), rtol=1e-10, atol=1e-10)

  # Online LSE
  has_for_l = _inspect_pass(
    online_lse_loop, (x,), "loop lift", lambda fn: any(isinstance(s, ir.ForRange) for s in ir.walk_stmts(fn.body))
  )
  assert not has_for_l
  with par.options(verify=True):
    m_g, l_g = online_lse_loop(x)
  m_ref = float(np.max(x))
  l_ref = float(np.sum(np.exp(x - m_ref)))
  np.testing.assert_allclose(m_g, m_ref, rtol=1e-12)
  np.testing.assert_allclose(l_g, l_ref, rtol=1e-10)

  # Top-2
  has_for_t = _inspect_pass(
    top2_loop, (x,), "loop lift", lambda fn: any(isinstance(s, ir.ForRange) for s in ir.walk_stmts(fn.body))
  )
  assert not has_for_t
  with par.options(verify=True):
    t1_g, t2_g = top2_loop(x)
  sx = np.sort(x)
  np.testing.assert_allclose(t1_g, sx[-1], rtol=1e-12)
  np.testing.assert_allclose(t2_g, sx[-2], rtol=1e-12)


def test_loop_lift_rejects_non_associative_combiner():
  """A genuinely non-associative loop recurrence must NOT be lifted to IndexReduce."""

  @par.jit
  def non_assoc_loop(x):
    acc = 0.0
    for i in range(x.shape[0]):
      acc = 0.5 * acc - x[i] * x[i]
    return acc

  x = np.arange(16, dtype=np.float64)
  has_for = _inspect_pass(
    non_assoc_loop, (x,), "loop lift", lambda fn: any(isinstance(s, ir.ForRange) for s in ir.walk_stmts(fn.body))
  )
  assert has_for
  ref = non_assoc_loop.fn(x)
  np.testing.assert_allclose(non_assoc_loop(x), ref, rtol=1e-12)


def test_loop_lift_wavefront_3d_and_multibuffer_gotoh():
  """Wavefront lifter generalizes to rank-3 causal DP and 3-buffer affine-gap Gotoh DP."""

  @par.jit
  def dp_3d(a):
    D0, D1, D2 = a.shape
    out = np.zeros((D0, D1, D2), dtype=np.float64)
    for i in range(1, D0):
      for j in range(1, D1):
        for k in range(1, D2):
          out[i, j, k] = a[i, j, k] + 0.25 * (out[i - 1, j, k] + out[i, j - 1, k] + out[i, j, k - 1])
    return out[D0 - 1, D1 - 1, D2 - 1]

  @par.jit
  def gotoh_dp(score, gap_open, gap_ext):
    M, N = score.shape
    H = np.zeros((M + 1, N + 1), dtype=np.float64)
    E = np.full((M + 1, N + 1), -1e9, dtype=np.float64)
    F = np.full((M + 1, N + 1), -1e9, dtype=np.float64)
    for i in range(1, M + 1):
      for j in range(1, N + 1):
        e_val = np.maximum(H[i, j - 1] - gap_open, E[i, j - 1] - gap_ext)
        f_val = np.maximum(H[i - 1, j] - gap_open, F[i - 1, j] - gap_ext)
        h_val = np.maximum(0.0, np.maximum(H[i - 1, j - 1] + score[i - 1, j - 1], np.maximum(e_val, f_val)))
        E[i, j] = e_val
        F[i, j] = f_val
        H[i, j] = h_val
    return H[M, N]

  rng = np.random.default_rng(12)
  a = rng.standard_normal((8, 7, 6)).astype(np.float64)
  wf_ranks = _inspect_pass(
    dp_3d,
    (a,),
    "loop lift",
    lambda fn: [len(s.shape) for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexWavefront)],
  )
  assert wf_ranks == [3]
  with par.options(verify=True):
    got3 = dp_3d(a)
  np.testing.assert_allclose(got3, dp_3d.fn(a), rtol=1e-10, atol=1e-10)

  score = rng.standard_normal((10, 12)).astype(np.float64)
  wf_fields = _inspect_pass(
    gotoh_dp,
    (score, 2.0, 0.5),
    "loop lift",
    lambda fn: [len(s.next_vals) for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexWavefront)],
  )
  assert wf_fields == [3]
  with par.options(verify=True):
    got_g = gotoh_dp(score, 2.0, 0.5)
  np.testing.assert_allclose(got_g, gotoh_dp.fn(score, 2.0, 0.5), rtol=1e-10, atol=1e-10)


# =============================================================================
# 2. fusion.py — General 2-pass monoid fusion, sibling fusion, row pipelines
# =============================================================================


def test_fusion_two_pass_to_one_pass_monoids():
  """Online LSE, weighted LSE, softmin, 2-pass variance / np.var, and rescaled Lp-norm fuse to 1 pass."""

  @par.jit
  def lse_2pass(x):
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))

  @par.jit
  def weighted_lse(x, w):
    m = np.max(x)
    return m + np.log(np.sum(w * np.exp(x - m)))

  @par.jit
  def softmin_2pass(x):
    m = np.min(x)
    return m - np.log(np.sum(np.exp(m - x)))

  @par.jit
  def var_2pass(x):
    mu = np.sum(x) / x.shape[0]
    return np.sum((x - mu) * (x - mu)) / x.shape[0]

  @par.jit
  def np_var_1d(x):
    return np.var(x)

  @par.jit
  def lp_norm_2(x):
    ax = np.abs(x)
    m = np.max(ax)
    return m * np.sqrt(np.sum((ax / m) ** 2))

  @par.jit
  def lp_norm_3(x):
    ax = np.abs(x)
    m = np.max(ax)
    return m * (np.sum((ax / m) ** 3) ** (1.0 / 3.0))

  rng = np.random.default_rng(20)
  x = rng.standard_normal(256).astype(np.float64) * 5.0
  w = rng.uniform(0.1, 2.0, size=256).astype(np.float64)

  cases = [
    (lse_2pass, (x,), float(np.logaddexp.reduce(x)), False),
    (weighted_lse, (x, w), float(np.max(x) + np.log(np.sum(w * np.exp(x - np.max(x))))), True),
    (softmin_2pass, (x,), float(np.min(x) - np.log(np.sum(np.exp(np.min(x) - x)))), False),
    (var_2pass, (x,), float(np.var(x)), True),
    (np_var_1d, (x,), float(np.var(x)), True),
    (lp_norm_2, (x,), float(np.linalg.norm(x, ord=2)), False),
    (lp_norm_3, (x,), float(np.linalg.norm(x, ord=3)), False),
  ]

  for jfn, args, ref, needs_fast_math in cases:
    with par.options(fast_math=needs_fast_math):
      n_reds, has_carry = _inspect_pass(
        jfn,
        args,
        "sibling fusion",
        lambda fn: (
          sum(1 for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexReduce)),
          any(f.carries for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexReduce) for f in s.folds),
        ),
      )
      assert n_reds == 1, f"{jfn.fn.__name__} expected 1 fused IndexReduce, got {n_reds}"
      assert has_carry, f"{jfn.fn.__name__} did not emit coupled Fold+Carry"
      with par.options(verify=True, fast_math=needs_fast_math):
        got = jfn(*args)
      np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-9)


def test_fusion_lp_norm_soundness_and_zero_denom_ieee():
  """Rescaled Lp fusion rejects signed max(x) and preserves exact IEEE NaN on 0/0."""

  @par.jit
  def ratio_signed(x):
    m = np.max(x)
    y = x / m
    return np.sum(y * y)

  @par.jit
  def lp_norm_abs(x):
    a = np.abs(x)
    m = np.max(a)
    return m * np.sqrt(np.sum((a / m) ** 2))

  @par.jit
  def weighted_lp(x, w):
    a = np.abs(x)
    return np.sum(w * ((a / np.max(a)) ** 2))

  # Raw signed x must NOT fuse as rescaled Lp-norm (keeps 2-pass semantics)
  x_neg = np.array([-2.0, -1.0], dtype=np.float64)
  x_mix = np.array([-2.0, 1.0], dtype=np.float64)
  n_reds_signed = _inspect_pass(
    ratio_signed,
    (x_neg,),
    "sibling fusion",
    lambda fn: sum(1 for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexReduce)),
  )
  assert n_reds_signed == 2
  with par.options(verify=True):
    np.testing.assert_allclose(ratio_signed(x_neg), 5.0, rtol=1e-12)
    np.testing.assert_allclose(ratio_signed(x_mix), 5.0, rtol=1e-12)

  # Provably nonnegative abs(x) DOES fuse, AND matches NumPy NaN on all-zeros & +inf
  x_zero = np.array([0.0, 0.0, 0.0], dtype=np.float64)
  x_mixed_zero = np.array([0.0, 3.0, 0.0], dtype=np.float64)
  x_inf = np.array([np.inf, 1.0], dtype=np.float64)
  n_reds_abs = _inspect_pass(
    lp_norm_abs,
    (x_mixed_zero,),
    "sibling fusion",
    lambda fn: sum(1 for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexReduce)),
  )
  assert n_reds_abs == 1
  with par.options(verify=True):
    assert np.isnan(lp_norm_abs(x_zero))
    assert np.isnan(lp_norm_abs(x_inf))
    np.testing.assert_allclose(lp_norm_abs(x_mixed_zero), 3.0, rtol=1e-12)

  # Singleton [np.nan] must propagate NaN on unweighted Lp, LSE, and softmin (no combine step!)
  @par.jit
  def lp_sum_only(x):
    a = np.abs(x)
    return np.sum((a / np.max(a)) ** 2)

  @par.jit
  def exp_sum_only(x):
    return np.sum(np.exp(x - np.max(x)))

  @par.jit
  def softmin_sum_only(x):
    return np.sum(np.exp(np.min(x) - x))

  x_nan1 = np.array([np.nan], dtype=np.float64)
  with par.options(verify=True):
    assert np.isnan(lp_sum_only(x_nan1))
    assert np.isnan(lp_norm_abs(x_nan1))
    assert np.isnan(exp_sum_only(x_nan1))
    assert np.isnan(softmin_sum_only(x_nan1))

  # Fractional unweighted Lp (0 < p < 1) must NOT drift on extreme underflow under default fast_math=False
  @par.jit
  def frac_lp(x):
    a = np.abs(x)
    return np.sum((a / np.max(a)) ** 0.0001)

  x_underflow = np.array([1e-200, 1.0, 1e200], dtype=np.float64)
  with par.options(verify=True, fast_math=False):
    n_reds_frac = _inspect_pass(
      frac_lp,
      (x_underflow,),
      "sibling fusion",
      lambda fn: sum(1 for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexReduce)),
    )
    assert n_reds_frac == 2
    np.testing.assert_allclose(frac_lp(x_underflow), frac_lp.fn(x_underflow), rtol=1e-12, atol=1e-12)

  # Issue #260 regression 1: signed integer square / abs wraparound must NOT be treated as provably nonnegative
  @par.jit
  def squared_int(x):
    a = (x * x).astype(np.float64)
    return np.sum((a / np.max(a)) ** 2)

  @par.jit
  def abs_int32(x):
    a = np.abs(x).astype(np.float64)
    return np.sum((a / np.max(a)) ** 2)

  i_wrap = np.array([50000, 0, 1], dtype=np.int32)
  i_min = np.array([np.int32(-2147483648), 0, 1], dtype=np.int32)
  with par.options(verify=True):
    n_reds_sqint = _inspect_pass(
      squared_int,
      (i_wrap,),
      "sibling fusion",
      lambda fn: sum(1 for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexReduce)),
    )
    assert n_reds_sqint == 2, "signed int32 x*x wraps negative and must not fuse as nonnegative Lp"
    np.testing.assert_allclose(squared_int(i_wrap), squared_int.fn(i_wrap), rtol=1e-12, atol=1e-12)

    n_reds_absint = _inspect_pass(
      abs_int32,
      (i_min,),
      "sibling fusion",
      lambda fn: sum(1 for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexReduce)),
    )
    assert n_reds_absint == 2, "signed int32 abs(INT32_MIN) wraps negative and must not fuse as nonnegative Lp"
    np.testing.assert_allclose(abs_int32(i_min), abs_int32.fn(i_min), rtol=1e-12, atol=1e-12)

  # Issue #913 regression: fusion associativity must depend ONLY on the actual combiner IR and
  # its proven domain assumptions — never on private fusion cache history or substitute prototypes.
  from parakeet.transforms import algebraic_properties as ap, fusion

  assert not hasattr(fusion, "_FOLD_LAW_CACHE")

  @par.jit
  def lp_p20(x):
    a = np.abs(x)
    return np.sum((a / np.max(a)) ** 2.0)

  @par.jit
  def lp_p25(x):
    a = np.abs(x)
    return np.sum((a / np.max(a)) ** 2.5)

  @par.jit
  def lp_p15(x):
    a = np.abs(x)
    return np.sum((a / np.max(a)) ** 1.5)

  def _extract_carried_folds(jfn, sample_x, *, fast_math: bool):
    captured: list[tuple[bool, bool, bool, bool, bool, bool]] = []

    def _trace(name, fn):
      if name != "sibling fusion":
        return
      for st in ir.walk_stmts(fn.body):
        if isinstance(st, ir.IndexReduce):
          for fold in st.folds:
            if fold.carries:
              f_body = fusion._fold_is_associative(fold, st.body)
              a_body = ap.is_associative_fold(fold, st.body)[0]
              f_raw = fusion._fold_is_associative(fold)
              a_raw = ap.is_associative_fold(fold)[0]
              with ap._GLOBAL_COMBINER_LAW_CACHE_LOCK:
                ap._GLOBAL_COMBINER_LAW_CACHE.clear()
              f_body_after = fusion._fold_is_associative(fold, st.body)
              f_raw_after = fusion._fold_is_associative(fold)
              captured.append((f_body, a_body, f_body_after, f_raw, a_raw, f_raw_after))

    with par.options(backend="c", fast_math=fast_math, disk_cache=False):
      jfn.trace_passes(sample_x, _trace=_trace)
    return captured

  rng = np.random.default_rng(913)
  x_sample = rng.standard_normal(256).astype(np.float64) * 4.0

  # Test both compilation orders (p=2.0 -> p=2.5 AND p=2.5 -> p=2.0 after clearing shared cache)
  # under both strict (fast_math=False) and fast_math=True.
  for fm in (False, True):
    with ap._GLOBAL_COMBINER_LAW_CACHE_LOCK:
      ap._GLOBAL_COMBINER_LAW_CACHE.clear()
    c_20_first = _extract_carried_folds(lp_p20, x_sample, fast_math=fm)
    c_25_second = _extract_carried_folds(lp_p25, x_sample, fast_math=fm)

    with ap._GLOBAL_COMBINER_LAW_CACHE_LOCK:
      ap._GLOBAL_COMBINER_LAW_CACHE.clear()
    c_25_first = _extract_carried_folds(lp_p25, x_sample, fast_math=fm)
    c_15_next = _extract_carried_folds(lp_p15, x_sample, fast_math=fm)
    c_20_second = _extract_carried_folds(lp_p20, x_sample, fast_math=fm)

    for label, rows in (
      ("p20_first", c_20_first),
      ("p25_second", c_25_second),
      ("p25_first", c_25_first),
      ("p15_next", c_15_next),
      ("p20_second", c_20_second),
    ):
      assert len(rows) == 1, f"{label} (fast_math={fm}) expected 1 fused carried fold, got {rows}"
      f_body, a_body, f_body_after, f_raw, a_raw, f_raw_after = rows[0]
      assert f_body is True and a_body is True and f_body_after is True, f"{label}: {rows[0]}"
      assert f_raw == a_raw == f_raw_after, f"{label} history-dependent raw result: {rows[0]}"

    # Numerical parity against unfused NumPy across regular, zero, mixed-zero, and (under strict IEEE) non-finite inputs
    for jfn in (lp_p15, lp_p20, lp_p25):
      with par.options(backend="c", verify=True, fast_math=fm, disk_cache=False):
        np.testing.assert_allclose(jfn(x_sample), jfn.fn(x_sample), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(jfn(x_mixed_zero), jfn.fn(x_mixed_zero), rtol=1e-12, atol=1e-12)
        if not fm:
          assert np.isnan(jfn(x_zero))
          assert np.isnan(jfn(x_inf))
          assert np.isnan(jfn(x_nan1))

  # Issue #260 regression 2: unrestricted weighted Lp must NOT overflow at local max under default fast_math=False
  x_ovf = np.array([1.0, 1.0, 2.0], dtype=np.float64)
  w_ovf = np.array([1e308, 1e308, 1.0], dtype=np.float64)
  with par.options(verify=True, fast_math=False):
    n_reds_wlp_default = _inspect_pass(
      weighted_lp,
      (x_ovf, w_ovf),
      "sibling fusion",
      lambda fn: sum(1 for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexReduce)),
    )
    assert n_reds_wlp_default == 2
    got_ovf = weighted_lp(x_ovf, w_ovf)
    ref_ovf = weighted_lp.fn(x_ovf, w_ovf)
    assert np.isfinite(got_ovf)
    np.testing.assert_allclose(got_ovf, ref_ovf, rtol=1e-12)

  # Weighted Lp-norm: fuses to 1 pass under fast_math=True on finite inputs, and under default
  # fast_math=False preserves IEEE NaN from w * 0.0 (w in {nan, inf, -inf}) across scalar & parallel chunks.
  x_z1 = np.array([0.0, 1.0], dtype=np.float64)
  w_fin = np.array([3.5, 2.0], dtype=np.float64)
  rng = np.random.default_rng(2026)
  x_long_z = np.concatenate([np.zeros(1024, dtype=np.float64), rng.uniform(0.5, 2.0, size=1024)])
  w_long_fin = rng.uniform(0.5, 2.0, size=2048).astype(np.float64)
  ref_long_fin = float(np.sum(w_long_fin * ((np.abs(x_long_z) / np.max(np.abs(x_long_z))) ** 2)))

  with par.options(verify=True, fast_math=True):
    n_reds_wlp = _inspect_pass(
      weighted_lp,
      (x_z1, w_fin),
      "sibling fusion",
      lambda fn: sum(1 for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexReduce)),
    )
    assert n_reds_wlp == 1
    np.testing.assert_allclose(weighted_lp(x_z1, w_fin), 2.0, rtol=1e-12)
    np.testing.assert_allclose(weighted_lp(x_long_z, w_long_fin), ref_long_fin, rtol=1e-10, atol=1e-10)

  with par.options(verify=True, fast_math=False):
    np.testing.assert_allclose(weighted_lp(x_z1, w_fin), 2.0, rtol=1e-12)
    np.testing.assert_allclose(weighted_lp(x_long_z, w_long_fin), ref_long_fin, rtol=1e-10, atol=1e-10)
    for bad_w in (np.nan, np.inf, -np.inf):
      w_bad_small = np.array([bad_w, 1.0], dtype=np.float64)
      assert np.isnan(weighted_lp(x_z1, w_bad_small)), f"expected NaN for small w0={bad_w}"
      w_bad_long = w_long_fin.copy()
      w_bad_long[0] = bad_w
      assert np.isnan(weighted_lp(x_long_z, w_bad_long)), f"expected NaN for parallel chunk w0={bad_w}"


def test_fusion_lse_and_softmin_masked_inf_scalar_and_parallel():
  """Weighted/unweighted LSE and softmin handle -inf/+inf prefixes across scalar and parallel chunks."""

  @par.jit
  def weighted_lse(x, w):
    m = np.max(x)
    return m + np.log(np.sum(w * np.exp(x - m)))

  @par.jit
  def unweighted_lse(x):
    m = np.max(x)
    return m + np.log(np.sum(np.exp(x - m)))

  @par.jit
  def softmin_2pass(x):
    m = np.min(x)
    return m - np.log(np.sum(np.exp(m - x)))

  x_masked = np.array([-np.inf, -np.inf, 0.0], dtype=np.float64)
  w_small = np.array([1.0, 1.0, 1.0], dtype=np.float64)
  x_all_neginf = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float64)

  # Long prefix (N = 2048) where first 1024 elements are -inf, spanning multiple parallel chunks
  rng = np.random.default_rng(2025)
  x_long_masked = np.concatenate([np.full(1024, -np.inf, dtype=np.float64), rng.standard_normal(1024)])
  w_long = rng.uniform(0.5, 2.0, size=2048).astype(np.float64)
  x_long_all_neginf = np.full(2048, -np.inf, dtype=np.float64)

  m_ref_long = float(np.max(x_long_masked))
  ref_wlse_long = float(m_ref_long + np.log(np.sum(w_long * np.exp(x_long_masked - m_ref_long))))
  ref_ulse_long = float(m_ref_long + np.log(np.sum(np.exp(x_long_masked - m_ref_long))))

  # Weighted LSE under default fast_math=False (exact IEEE masked -inf & large-weight overflow safety)
  with par.options(verify=True, fast_math=False):
    np.testing.assert_allclose(weighted_lse(x_masked, w_small), 0.0, rtol=1e-12, atol=1e-12)
    assert np.isnan(weighted_lse(x_all_neginf, w_small))
    np.testing.assert_allclose(weighted_lse(x_long_masked, w_long), ref_wlse_long, rtol=1e-10, atol=1e-10)
    assert np.isnan(weighted_lse(x_long_all_neginf, w_long))

    x_wlse_ovf = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    w_wlse_ovf = np.array([1e308, 1e308, 1.0], dtype=np.float64)
    got_wlse_ovf = weighted_lse(x_wlse_ovf, w_wlse_ovf)
    ref_wlse_ovf = float(np.max(x_wlse_ovf) + np.log(np.sum(w_wlse_ovf * np.exp(x_wlse_ovf - np.max(x_wlse_ovf)))))
    assert np.isfinite(got_wlse_ovf)
    np.testing.assert_allclose(got_wlse_ovf, ref_wlse_ovf, rtol=1e-12)

  with par.options(verify=True):
    # Unweighted LSE (always fused)
    np.testing.assert_allclose(unweighted_lse(x_masked), 0.0, rtol=1e-12, atol=1e-12)
    assert np.isnan(unweighted_lse(x_all_neginf))
    np.testing.assert_allclose(unweighted_lse(x_long_masked), ref_ulse_long, rtol=1e-10, atol=1e-10)
    assert np.isnan(unweighted_lse(x_long_all_neginf))
    # Softmin dual with +inf masked prefix (scalar & parallel)
    x_posinf_masked = np.array([np.inf, np.inf, 0.0], dtype=np.float64)
    x_all_posinf = np.array([np.inf, np.inf, np.inf], dtype=np.float64)
    x_long_posinf = np.concatenate([np.full(1024, np.inf, dtype=np.float64), rng.standard_normal(1024)])
    ms_ref = float(np.min(x_long_posinf))
    ref_sm_long = float(ms_ref - np.log(np.sum(np.exp(ms_ref - x_long_posinf))))
    np.testing.assert_allclose(softmin_2pass(x_posinf_masked), 0.0, rtol=1e-12, atol=1e-12)
    assert np.isnan(softmin_2pass(x_all_posinf))
    np.testing.assert_allclose(softmin_2pass(x_long_posinf), ref_sm_long, rtol=1e-10, atol=1e-10)


def test_fusion_broadened_sibling_reductions():
  """Mixed associative sibling reductions (add, max, min) fuse into a single IndexReduce."""

  @par.jit
  def sum_max_min(x):
    return np.sum(x), np.max(x), np.min(x)

  rng = np.random.default_rng(21)
  x = rng.standard_normal(512).astype(np.float64)
  fold_counts = _inspect_pass(
    sum_max_min,
    (x,),
    "sibling fusion",
    lambda fn: [len(s.folds) for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexReduce)],
  )
  assert fold_counts == [3]
  with par.options(verify=True):
    s, mx, mn = sum_max_min(x)
  np.testing.assert_allclose(s, np.sum(x), rtol=1e-10)
  np.testing.assert_allclose(mx, np.max(x), rtol=1e-12)
  np.testing.assert_allclose(mn, np.min(x), rtol=1e-12)


def test_fusion_row_pipeline_multi_axis_and_coupled_fold():
  """Row-pipeline fusion handles multi-axis inner reductions (GroupNorm / 2D LayerNorm) and coupled folds."""

  @par.jit
  def group_norm_2d(x, eps):
    # x: (N, G, Cg, H, W) -> normalize over last 3 axes (Cg, H, W)
    mu = np.mean(x, axis=(2, 3, 4), keepdims=True)
    var = np.mean((x - mu) ** 2, axis=(2, 3, 4), keepdims=True)
    return (x - mu) / np.sqrt(var + eps)

  @par.jit
  def layernorm_last2(x, eps):
    # x: (B, H, W) -> normalize over last 2 axes (H, W)
    mu = np.mean(x, axis=(1, 2), keepdims=True)
    var = np.mean((x - mu) ** 2, axis=(1, 2), keepdims=True)
    return (x - mu) / np.sqrt(var + eps)

  @par.jit
  def row_online_lse_div(x):
    def lse_row(row):
      m = np.max(row)
      return m + np.log(np.sum(np.exp(row - m)))

    lse = par.map(lse_row, x)
    return np.exp(x - lse[:, None])

  @par.jit
  def row_lse_sub(x):
    lse = par.reduce(np.logaddexp, x, axis=-1)
    return x - lse[:, None]

  @par.jit
  def row_xor_mask(x):
    r = par.reduce(np.bitwise_xor, x, axis=-1)
    return x ^ r[:, None]

  rng = np.random.default_rng(22)
  xg = rng.standard_normal((2, 4, 3, 4, 4)).astype(np.float32)
  xl = rng.standard_normal((4, 8, 8)).astype(np.float32)
  xs = rng.standard_normal((8, 64)).astype(np.float32)
  xi = rng.integers(0, 1000, size=(8, 64), dtype=np.int64)

  # GroupNorm & 2D LayerNorm should fuse into a single outer IndexMap
  for jfn, args in [(group_norm_2d, (xg, np.float32(1e-5))), (layernorm_last2, (xl, np.float32(1e-5)))]:
    n_maps = _inspect_pass(
      jfn, args, "row pipeline fusion", lambda fn: sum(1 for s in fn.body if isinstance(s, ir.IndexMap))
    )
    assert n_maps == 1, f"{jfn.fn.__name__} expected 1 fused row-pipeline IndexMap, got {n_maps}"
    with par.options(verify=True):
      got = jfn(*args)
    ref = jfn.fn(*args)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)

  # Coupled online_lse, structured logaddexp, and bitwise XOR all participate in 1-map row pipelines
  n_maps_c, has_carry_c = _inspect_pass(
    row_online_lse_div,
    (xs,),
    "row pipeline fusion",
    lambda fn: (
      sum(1 for s in fn.body if isinstance(s, ir.IndexMap)),
      any(f.carries for s in ir.walk_stmts(fn.body) if isinstance(s, ir.IndexReduce) for f in s.folds),
    ),
  )
  assert n_maps_c == 1 and has_carry_c
  with par.options(verify=True):
    got_c = row_online_lse_div(xs)
  ref_lse = np.logaddexp.reduce(xs, axis=-1, keepdims=True)
  np.testing.assert_allclose(got_c, np.exp(xs - ref_lse), rtol=1e-5, atol=1e-5)

  n_maps_l = _inspect_pass(
    row_lse_sub, (xs,), "row pipeline fusion", lambda fn: sum(1 for s in fn.body if isinstance(s, ir.IndexMap))
  )
  assert n_maps_l == 1
  with par.options(verify=True):
    np.testing.assert_allclose(row_lse_sub(xs), xs - ref_lse, rtol=1e-5, atol=1e-5)

  n_maps_x = _inspect_pass(
    row_xor_mask, (xi,), "row pipeline fusion", lambda fn: sum(1 for s in fn.body if isinstance(s, ir.IndexMap))
  )
  assert n_maps_x == 1
  with par.options(verify=True):
    np.testing.assert_array_equal(row_xor_mask(xi), xi ^ np.bitwise_xor.reduce(xi, axis=-1, keepdims=True))


# =============================================================================
# 3. reassociate.py — General semiring chains & def-use MLA absorption
# =============================================================================


def test_reassociate_general_semiring_chains():
  """Tropical (min,+), tropical (max,+), boolean (or,and), and log-semiring (logaddexp,+) reassociate."""

  @par.jit
  def tropical_min_plus(a, b, c):
    t = np.min(a[:, :, None] + b[None, :, :], axis=1)
    return np.min(t[:, :, None] + c[None, :, :], axis=1)

  @par.jit
  def tropical_max_plus(a, b, c):
    t = np.max(a[:, :, None] + b[None, :, :], axis=1)
    return np.max(t[:, :, None] + c[None, :, :], axis=1)

  @par.jit
  def bool_or_and(a, b, c):
    t = np.any(a[:, :, None] & b[None, :, :], axis=1)
    return np.any(t[:, :, None] & c[None, :, :], axis=1)

  @par.jit
  def log_semiring(a, b, c):
    t = par.reduce(np.logaddexp, a[:, :, None] + b[None, :, :], axis=1).copy()
    return par.reduce(np.logaddexp, t[:, :, None] + c[None, :, :], axis=1)

  rng = np.random.default_rng(30)
  a = rng.standard_normal((32, 16)).astype(np.float32)
  b = rng.standard_normal((16, 16)).astype(np.float32)
  c = rng.standard_normal((16, 4)).astype(np.float32)
  ab = rng.random((32, 16)) > 0.7
  bb = rng.random((16, 16)) > 0.7
  cb = rng.random((16, 4)) > 0.7

  t_min = np.min(a[:, :, None] + b[None, :, :], axis=1)
  ref_min = np.min(t_min[:, :, None] + c[None, :, :], axis=1)

  t_max = np.max(a[:, :, None] + b[None, :, :], axis=1)
  ref_max = np.max(t_max[:, :, None] + c[None, :, :], axis=1)

  t_bool = np.any(ab[:, :, None] & bb[None, :, :], axis=1)
  ref_bool = np.any(t_bool[:, :, None] & cb[None, :, :], axis=1)

  t_log = np.logaddexp.reduce(a[:, :, None] + b[None, :, :], axis=1)
  ref_log = np.logaddexp.reduce(t_log[:, :, None] + c[None, :, :], axis=1)

  for jfn, args, ref in [
    (tropical_min_plus, (a, b, c), ref_min),
    (tropical_max_plus, (a, b, c), ref_max),
    (bool_or_and, (ab, bb, cb), ref_bool),
  ]:
    has_reassoc = _inspect_pass(
      jfn,
      args,
      "contraction reassociation",
      lambda fn: any(isinstance(s, ir.Alloc) and "reassoc_m" in s.var.name for s in ir.walk_stmts(fn.body)),
      blas=False,
    )
    assert has_reassoc, f"{jfn.fn.__name__} did not emit reassociated contraction"
    with par.options(blas=False, verify=True):
      got = jfn(*args)
    if ref.dtype == np.bool_:
      np.testing.assert_array_equal(got, ref)
    else:
      np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)

  # Log-semiring (logaddexp, +): verify reassociate_contractions handles it directly via infer_semiring_ir
  # AND full pipeline executes accurately without double-wrapping index_network's planned factor buffer
  from parakeet.transforms.algebraic_properties import _elaborate_no_jit
  from parakeet.transforms.reassociate import reassociate_contractions

  el_ls, _, _ = _elaborate_no_jit(log_semiring.fn, (a, b, c), {})
  with par.options(fusion=True, blas=False):
    reassociate_contractions(el_ls.function, par.config)
  assert any(isinstance(s, ir.Alloc) and "reassoc_m" in s.var.name for s in ir.walk_stmts(el_ls.function.body))
  with par.options(blas=False, verify=True):
    got_log = log_semiring(a, b, c)
  np.testing.assert_allclose(got_log, ref_log, rtol=1e-4, atol=1e-4)


def test_reassociate_generalized_mla_absorption_variants():
  """Def-use MLA weight absorption works across sigmoid, ReLU^2, tanh softcap, ALiBi, and RoPE."""

  @par.jit
  def sigmoid_mla(q, c_kv, w_uk, w_uv):
    k = c_kv @ w_uk
    v = c_kv @ w_uv
    s = (q @ k.T) * np.float32(0.125)
    p = np.float32(1.0) / (np.float32(1.0) + np.exp(-s))
    return p @ v

  @par.jit
  def relu2_mla(q, c_kv, w_uk, w_uv):
    k = c_kv @ w_uk
    v = c_kv @ w_uv
    s = (q @ k.T) * np.float32(0.125)
    r = np.maximum(s, np.float32(0.0))
    return (r * r) @ v

  @par.jit
  def softcap_mla(q, c_kv, w_uk, w_uv):
    k = c_kv @ w_uk
    v = c_kv @ w_uv
    s = (q @ k.T) * np.float32(0.125)
    sc = np.float32(50.0) * np.tanh(s / np.float32(50.0))
    e = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
    p = e / np.sum(e, axis=-1, keepdims=True)
    return p @ v

  @par.jit
  def alibi_mla(q, c_kv, w_uk, w_uv, bias):
    k = c_kv @ w_uk
    v = c_kv @ w_uv
    s = (q @ k.T) * np.float32(0.125) + bias
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    p = e / np.sum(e, axis=-1, keepdims=True)
    return p @ v

  @par.jit
  def rope_mla(q_nope, q_pe, c_kv, k_pe, w_uk, w_uv):
    k_nope = c_kv @ w_uk
    v = c_kv @ w_uv
    s = (q_nope @ k_nope.T + q_pe @ k_pe.T) * np.float32(0.125)
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    p = e / np.sum(e, axis=-1, keepdims=True)
    return p @ v

  rng = np.random.default_rng(31)
  q = rng.standard_normal((2, 48)).astype(np.float32)
  qp = rng.standard_normal((2, 16)).astype(np.float32)
  ckv = rng.standard_normal((128, 16)).astype(np.float32)
  kp = rng.standard_normal((128, 16)).astype(np.float32)
  wuk = rng.standard_normal((16, 48)).astype(np.float32)
  wuv = rng.standard_normal((16, 48)).astype(np.float32)
  bias = rng.standard_normal((2, 128)).astype(np.float32)

  k = ckv @ wuk
  v = ckv @ wuv
  s0 = (q @ k.T) * np.float32(0.125)
  ref_sig = (1.0 / (1.0 + np.exp(-s0))) @ v
  r0 = np.maximum(s0, np.float32(0.0))
  ref_r2 = (r0 * r0) @ v
  sc0 = np.float32(50.0) * np.tanh(s0 / np.float32(50.0))
  ec0 = np.exp(sc0 - np.max(sc0, axis=-1, keepdims=True))
  ref_sc = (ec0 / np.sum(ec0, axis=-1, keepdims=True)) @ v
  sa0 = s0 + bias
  ea0 = np.exp(sa0 - np.max(sa0, axis=-1, keepdims=True))
  ref_al = (ea0 / np.sum(ea0, axis=-1, keepdims=True)) @ v
  sr0 = (q @ k.T + qp @ kp.T) * np.float32(0.125)
  er0 = np.exp(sr0 - np.max(sr0, axis=-1, keepdims=True))
  ref_rp = (er0 / np.sum(er0, axis=-1, keepdims=True)) @ v

  for jfn, args, ref in [
    (sigmoid_mla, (q, ckv, wuk, wuv), ref_sig),
    (relu2_mla, (q, ckv, wuk, wuv), ref_r2),
    (softcap_mla, (q, ckv, wuk, wuv), ref_sc),
    (alibi_mla, (q, ckv, wuk, wuv, bias), ref_al),
    (rope_mla, (q, qp, ckv, kp, wuk, wuv), ref_rp),
  ]:
    has_reassoc = _inspect_pass(
      jfn,
      args,
      "contraction reassociation",
      lambda fn: any(isinstance(s, ir.Alloc) and "reassoc_m" in s.var.name for s in ir.walk_stmts(fn.body)),
      blas=False,
    )
    assert has_reassoc, f"{jfn.fn.__name__} did not absorb MLA projection"
    with par.options(blas=False, verify=True):
      got = jfn(*args)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


# =============================================================================
# 4. memory_budget.py — General compiled monoids, non-0 axes, tuples, 2D scans
# =============================================================================


def test_memory_budget_general_compiled_combiners():
  """Chunk merging works for Welford, affine scan, logaddexp, and bitwise XOR."""

  @par.jit
  def welford_stream(x):
    n = 0.0
    mean = 0.0
    m2 = 0.0
    for i in range(x.shape[0]):
      xi = x[i]
      n = n + 1.0
      delta = xi - mean
      mean = mean + delta / n
      delta2 = xi - mean
      m2 = m2 + delta * delta2
    return n, mean, m2

  @par.jit
  def affine_scan_stream(a, b):
    def combine(p, q):
      pa, pb = p
      qa, qb = q
      return (qa * pa, qa * pb + qb)

    return par.scan(combine, (a, b))

  @par.jit
  def xor_stream(x):
    acc = np.int64(0)
    for i in range(x.shape[0]):
      acc = acc ^ x[i]
    return acc

  @par.jit
  def logaddexp_stream(x):
    return par.reduce(np.logaddexp, x)

  rng = np.random.default_rng(40)
  xf = rng.standard_normal(4096).astype(np.float64)  # 32 KiB
  xi = rng.integers(0, 1 << 30, size=4096, dtype=np.int64)  # 32 KiB
  a = (0.9 + 0.05 * rng.standard_normal(2048)).astype(np.float64)
  b = rng.standard_normal(2048).astype(np.float64)

  # Ensure budgets are strictly tighter than full peak footprint so streaming actually runs
  assert par.estimate_memory_footprint(welford_stream, xf).peak_bytes > 8192
  assert par.estimate_memory_footprint(affine_scan_stream, a, b).peak_bytes > 16384

  ref_af = affine_scan_stream(a, b)
  with par.options(vram_budget_bytes=8192):
    nw, mw, m2w = welford_stream(xf)
    got_xor = xor_stream(xi)
    got_lae = logaddexp_stream(xf)
  with par.options(vram_budget_bytes=16384):
    got_af = affine_scan_stream(a, b)

  np.testing.assert_allclose(nw, float(len(xf)), rtol=1e-12)
  np.testing.assert_allclose(mw, np.mean(xf), rtol=1e-9, atol=1e-9)
  np.testing.assert_allclose(m2w, np.sum((xf - np.mean(xf)) ** 2), rtol=1e-9, atol=1e-9)
  assert int(got_xor) == int(np.bitwise_xor.reduce(xi))
  np.testing.assert_allclose(got_lae, np.logaddexp.reduce(xf), rtol=1e-10)
  for g, r in zip(got_af, ref_af, strict=True):
    np.testing.assert_allclose(g, r, rtol=1e-9, atol=1e-9)


def test_memory_budget_non0_axis_multi_output_and_batched_2d_scans():
  """Supports non-0 reduction axis (vocab V), multi-output tuples (sum, max), and batched 2D scans."""

  @par.jit
  def vocab_sum(logits):
    return np.sum(logits, axis=1)

  @par.jit
  def vocab_lse(logits):
    return par.reduce(np.logaddexp, logits, axis=1)

  @par.jit
  def sum_and_max_axis0(x):
    return np.sum(x), np.max(x)

  @par.jit
  def sum_and_max_vocab(logits):
    return np.sum(logits, axis=1), np.max(logits, axis=1)

  @par.jit
  def cumsum_2d(x):
    return np.cumsum(x, axis=0)

  @par.jit
  def logaddexp_scan_2d(x):
    return par.scan(np.logaddexp, x, axis=0)

  @par.jit
  def xor_scan_2d(x):
    return par.scan(np.bitwise_xor, x, axis=0)

  rng = np.random.default_rng(41)
  logits = rng.standard_normal((4, 4096)).astype(np.float32)  # 64 KiB
  x1d = rng.standard_normal(4096).astype(np.float64)  # 32 KiB
  x2d = rng.standard_normal((1024, 16)).astype(np.float32)  # 64 KiB
  xi2d = rng.integers(0, 1 << 30, size=(1024, 8), dtype=np.int64)  # 64 KiB

  assert par.estimate_memory_footprint(vocab_sum, logits).peak_bytes > 16384
  assert par.estimate_memory_footprint(cumsum_2d, x2d).peak_bytes > 16384

  with par.options(vram_budget_bytes=16384):
    got_vs = vocab_sum(logits)
    got_vl = vocab_lse(logits)
    got_sm1_s, got_sm1_m = sum_and_max_vocab(logits)
    got_cs2 = cumsum_2d(x2d)
    got_ls2 = logaddexp_scan_2d(x2d)
    got_xs2 = xor_scan_2d(xi2d)

  with par.options(vram_budget_bytes=8192):
    got_sm0_s, got_sm0_m = sum_and_max_axis0(x1d)

  np.testing.assert_allclose(got_vs, np.sum(logits, axis=1), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(got_vl, np.logaddexp.reduce(logits, axis=1), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(got_sm0_s, np.sum(x1d), rtol=1e-10)
  np.testing.assert_allclose(got_sm0_m, np.max(x1d), rtol=1e-12)
  np.testing.assert_allclose(got_sm1_s, np.sum(logits, axis=1), rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(got_sm1_m, np.max(logits, axis=1), rtol=1e-6)
  np.testing.assert_allclose(got_cs2, np.cumsum(x2d, axis=0), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_ls2, np.logaddexp.accumulate(x2d, axis=0), rtol=1e-4, atol=1e-4)
  np.testing.assert_array_equal(got_xs2, np.bitwise_xor.accumulate(xi2d, axis=0))


def test_memory_budget_rejects_partial_coupled_state():
  """Dropping part of a coupled monoid state (e.g. Welford returning only mean) cannot stream."""

  @par.jit
  def welford_mean_only(x):
    n = 0.0
    mean = 0.0
    for i in range(x.shape[0]):
      xi = x[i]
      n = n + 1.0
      mean = mean + (xi - mean) / n
    return mean

  x = np.random.default_rng(42).standard_normal(4096).astype(np.float64)
  with par.options(vram_budget_bytes=8192):
    with pytest.raises(MemoryError, match=r"vram_budget_bytes="):
      welford_mean_only(x)


def test_reassociate_hoist_preserves_aliases_filter_and_callsub():
  """_hoist_preserves_deps must respect BufferInfo aliases (Store(source)->Load(alias)),
  IndexFilter.out definitions, and CallSub.outs definitions (PR #261 review regressions)."""
  import copy

  from parakeet.backends.c import CModule
  from parakeet.ndtypes import Bool, BufType, Int64
  from parakeet.syntax import ops
  from parakeet.transforms import lowering, reassociate
  from parakeet.transforms.verify import verify

  @par.jit
  def _mla_base(q, c_kv, w_uk, w_uv):
    k = c_kv @ w_uk
    v = c_kv @ w_uv
    s = q @ k.T
    m = np.max(s, axis=-1, keepdims=True)
    e = np.exp(s - m)
    p = e / np.sum(e, axis=-1, keepdims=True)
    return p @ v

  rng = np.random.default_rng(261)
  q = rng.standard_normal((2, 16)).astype(np.float64)
  c_kv = rng.standard_normal((64, 4)).astype(np.float64)
  w_uk = rng.standard_normal((4, 16)).astype(np.float64)
  w_uv = rng.standard_normal((4, 16)).astype(np.float64)

  # Capture verified IR right before contraction reassociation
  captured: list[ir.Function] = []

  def _trace(stage, fn_ir):
    if stage == "shared-factor tiling" or stage == "before passes":
      pass
    if stage == "algebraic graph rewrites":
      captured.append(copy.deepcopy(fn_ir))

  with par.options(blas=False, verify=True):
    _mla_base.trace_passes(q, c_kv, w_uk, w_uv, _trace=_trace)
  assert captured, "failed to capture pre-reassociation MLA IR"
  base_fn = captured[-1]

  # Locate insertion slot strictly between MLA producer k = c_kv @ w_uk and score s = q @ k.T
  map_positions = [i for i, st in enumerate(base_fn.body) if isinstance(st, ir.IndexMap)]
  assert len(map_positions) >= 6
  ins_pos = map_positions[-6] + 1

  opts = type("Opts", (), {"fusion": True, "tiling": True, "target": None})()

  # --- Case 1: Aliased buffer Store(source, 0, 1) -> Load(alias, 0) compiled & executed ---
  def _build_aliased_fn():
    fn = copy.deepcopy(base_fn)
    src = ir.Var("src_alias", BufType(Int64))
    alias = ir.Var("alias_buf", BufType(Int64))
    item = ir.Var("item_val", Int64)
    z0 = ir.Const(0, Int64)
    c1 = ir.Const(1, Int64)
    # Allocate & zero-initialize before the candidate span; mutate & read via alias inside span
    pre = [ir.Alloc(src, c1), ir.Store(src, z0, z0), ir.Assign(alias, src)]
    mid = [ir.Store(src, z0, c1), ir.Assign(item, ir.Load(alias, z0))]
    fn.scope.owned.append(src)
    fn.body = [*pre, *fn.body[:ins_pos], *mid, *fn.body[ins_pos:], ir.Release(src)]
    fn.results = [*fn.results, item]
    verify(fn, "aliased test input")
    return fn

  fn_off = _build_aliased_fn()
  fn_on = _build_aliased_fn()
  reassociate.reassociate_contractions(fn_on, opts)
  verify(fn_on, "after reassociation (aliased)")

  # Lower & compile both with CModule and execute to compare scalar result (must both be 1)
  def _exec_item(fn_ir):
    import ctypes

    lowering.lower(fn_ir, target=None, tiling=False)
    verify(fn_ir, "after lowering")
    backend = par.api.get_backend("c")
    mod = CModule(fn_ir, None)
    arrs = [q, c_kv, w_uk, w_uv]
    ia = list(backend.header())
    for a in arrs:
      ia += [a.ctypes.data, a.nbytes, 0, *a.shape]
    ia_arr = (ctypes.c_int64 * max(len(ia), mod.n_ia))(*ia)
    fa_arr = (ctypes.c_double * max(1, mod.n_fa))()
    out_i = (ctypes.c_int64 * mod.n_io)()
    out_f = (ctypes.c_double * mod.n_fo)()
    eo = (ctypes.c_int64 * 5)()
    rc = mod.entry(ia_arr, fa_arr, out_i, out_f, eo)
    assert rc == 0, f"compiled call failed with rc={rc}, eo={list(eo)}"
    val = int(out_i[mod.n_io - 1])
    if out_i[0]:
      mod.decref(ctypes.c_void_p(out_i[0]))
    return val

  res_off = _exec_item(fn_off)
  res_on = _exec_item(fn_on)
  assert res_off == 1 and res_on == 1, f"aliased store/load drifted: off={res_off}, on={res_on}"

  # --- Case 2: Intervening IndexFilter with consumer reading only filter.out ---
  fn_filt = copy.deepcopy(base_fn)
  f_idx = ir.Var("fi", Int64)
  f_out = ir.Var("selected", BufType(Int64))
  f_cnt = ir.Var("sel_cnt", Int64)
  f_item = ir.Var("f_item", Int64)
  z0 = ir.Const(0, Int64)
  c1 = ir.Const(1, Int64)
  flt = ir.IndexFilter(
    n=c1,
    index=f_idx,
    body=[],
    keep=ops.cmp("eq", f_idx, z0),
    out=f_out,
    count=f_cnt,
    scope=ir.Scope("loop"),
  )
  fn_filt.scope.owned.append(f_out)
  fn_filt.body = [
    *fn_filt.body[:ins_pos],
    flt,
    ir.Assign(f_item, ir.Load(f_out, z0)),
    *fn_filt.body[ins_pos:],
    ir.Release(f_out),
  ]
  fn_filt.results = [*fn_filt.results, f_item]
  verify(fn_filt, "filter test input")
  reassociate.reassociate_contractions(fn_filt, opts)
  verify(fn_filt, "after reassociation (IndexFilter)")

  # --- Case 3: Intervening empty outlined CallSub(0, (), ()) ---
  fn_sub = copy.deepcopy(base_fn)
  empty_sub = ir.Function(
    name="_empty_sub",
    params=[],
    body=[],
    results=[],
    scope=ir.Scope("function"),
  )
  empty_sub._is_subfunction = True
  fn_sub.subfunctions = [*fn_sub.subfunctions, empty_sub]
  sub_idx = len(fn_sub.subfunctions) - 1
  fn_sub.body = [*fn_sub.body[:ins_pos], ir.CallSub(sub_idx, (), ()), *fn_sub.body[ins_pos:]]
  verify(fn_sub, "CallSub test input")
  reassociate.reassociate_contractions(fn_sub, opts)
  verify(fn_sub, "after reassociation (CallSub)")
  assert Bool is not None


def test_coupled_identity_probes_built_once_per_domain(monkeypatch):
  from parakeet.ndtypes import Float64
  from parakeet.syntax import ops
  from parakeet.transforms import algebraic_properties as laws

  left = [ir.Var(f"a{i}", Float64) for i in range(7)]
  right = [ir.Var(f"b{i}", Float64) for i in range(7)]
  outputs = [left[0]] + [
    ops.prim("add", (left[0], ops.prim("sub", (v, right[0]), Float64)), Float64) for v in right[1:]
  ]
  original = laws._identity_probe_states
  domains = []

  def record(types, positive, nonnegative):
    domains.append((positive, nonnegative))
    return original(types, positive, nonnegative)

  monkeypatch.setattr(laws, "_identity_probe_states", record)
  expected = [(frozenset(p), frozenset(n)) for p, n in [((), ()), ((1,), ()), ((), (3,))]]
  for pos, nn in expected:
    assert laws._synthesize_identity([], left, right, outputs, None, pos, nn) is None
  assert domains == expected
