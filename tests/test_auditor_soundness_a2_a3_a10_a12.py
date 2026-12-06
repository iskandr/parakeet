"""Regression tests for compiler soundness fixes A2, A3, A10, and A12.

- A2: Symbolic associativity prover & concrete pre-probe must reject non-associative
  signed/zero-guarded combiners while still proving Chan's parallel Welford and online-LSE.
- A3: Symbolic prover & single-primitive fast path must never treat lossy/narrowing/truncating
  ``ir.Cast`` as identity while still supporting lossless widening casts.
- A10: ``AlgebraicGraph`` ``EqualReduction`` must require proven associativity + commutativity
  and structural/symbolic fold equivalence rather than matching ``op == "structured"`` by tag.
- A12: ``loop_lift._match_rmw_expr`` must not rewrite NaN-ignoring float
  ``select(rhs > old, rhs, old)`` into NaN-propagating ``ScatterUpdate(op="max"/"min")``,
  while keeping the rewrite for integer buffers and explicit ``np.maximum``/``np.minimum``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import parakeet as par
from parakeet import EqualReduction
from parakeet.ndtypes import BFloat16, Float16, Float32, Float64, Int8, Int16, Int32, Int64, UInt16, UInt64
from parakeet.syntax import ir, ops
from parakeet.transforms.algebraic_properties import (
  _is_lossless_sym_cast,
  analyze_combiner_ir,
)


@dataclass
class _WelfordState:
  n: float
  mean: float
  m2: float


def _welford_gt0(a: _WelfordState, b: _WelfordState) -> _WelfordState:
  n = a.n + b.n
  delta = b.mean - a.mean
  mean = a.mean + delta * (b.n / n) if n > 0.0 else 0.0
  m2 = a.m2 + b.m2 + delta * delta * a.n * b.n / n if n > 0.0 else 0.0
  return _WelfordState(n, mean, m2)


def _welford_eq0(a: _WelfordState, b: _WelfordState) -> _WelfordState:
  n = a.n + b.n
  if n == 0.0:
    return _WelfordState(0.0, 0.0, 0.0)
  delta = b.mean - a.mean
  mean = a.mean + delta * (b.n / n)
  m2 = a.m2 + b.m2 + delta * delta * a.n * b.n / n
  return _WelfordState(n, mean, m2)


def _guarded_flash(a, b):
  m = np.maximum(a[0], b[0])
  ea = np.exp(a[0] - m)
  eb = np.exp(b[0] - m)
  l = a[1] * ea + b[1] * eb
  o = (a[1] * ea * a[2] + b[1] * eb * b[2]) / l if l > 0.0 else 0.0
  return (m, l, o)


# ---------------------------------------------------------------------------
# A2: Signed / zero-guarded non-associative combiners
# ---------------------------------------------------------------------------


def test_a2_rejects_signed_and_zero_guarded_non_associative_combiners():
  def clamp_pos_sum(a, b):
    s = a + b
    return s if s > 0.0 else 0.0

  def nonzero_or_one_sum(a, b):
    s = a + b
    return s if s != 0.0 else 1.0

  def clamp_pos_sum_int(a, b):
    s = a + b
    return s if s > 0 else 0

  def coupled_nodiv_guard(a, b):
    s = a[0] + b[0]
    return (s if s > 0.0 else 0.0, (a[1] + b[1] + s) if s > 0.0 else 0.0)

  def coupled_mismatched_guard(a, b):
    n = a[0] + b[0]
    s = a[1] + b[1]
    return (n, (s / n) if s > 0.0 else 0.0)

  s1 = par.inspect_algebraic_properties(clamp_pos_sum, 1.0, 2.0)
  assert not s1.is_associative
  assert s1.combiner_laws[0].counterexample is not None

  s2 = par.inspect_algebraic_properties(nonzero_or_one_sum, 1.0, 2.0)
  assert not s2.is_associative
  assert s2.combiner_laws[0].counterexample is not None

  s3 = par.inspect_algebraic_properties(clamp_pos_sum_int, np.int64(1), np.int64(2))
  assert not s3.is_associative
  assert s3.combiner_laws[0].counterexample is not None

  s4 = par.inspect_algebraic_properties(coupled_nodiv_guard, (1.0, 2.0), (3.0, 4.0))
  assert not s4.is_associative
  assert s4.combiner_laws[0].counterexample is not None

  s5 = par.inspect_algebraic_properties(coupled_mismatched_guard, (1.0, 2.0), (3.0, 4.0))
  assert not s5.is_associative
  assert s5.combiner_laws[0].counterexample is not None

  # End-to-end execution must remain sequential and match exact left-fold semantics
  @par.jit
  def scan_clamp(x):
    return par.scan(clamp_pos_sum, x)

  @par.jit
  def scan_nz(x):
    return par.scan(nonzero_or_one_sum, x)

  arr1 = np.array([1.0, -2.0, 3.0], dtype=np.float64)
  assert "ParLoop" not in scan_clamp.specialize(arr1).ir
  np.testing.assert_allclose(scan_clamp(arr1), np.array([1.0, 0.0, 3.0]))

  arr2 = np.array([1.0, -1.0, 2.0], dtype=np.float64)
  assert "ParLoop" not in scan_nz.specialize(arr2).ir
  np.testing.assert_allclose(scan_nz(arr2), np.array([1.0, 1.0, 3.0]))


def test_a2_preserves_welford_and_guarded_online_lse():
  # Standalone guarded Welford and guarded FlashAttention combiners are NOT associative
  # on unconstrained signed counts/normalizers (negative n / l trigger the zero branch and
  # break associativity), so unconstrained inspection must soundly report is_associative=False.
  for wf in (_welford_gt0, _welford_eq0):
    sw = par.inspect_algebraic_properties(wf, _WelfordState(1.0, 2.0, 0.5), _WelfordState(2.0, 3.0, 1.0))
    assert not sw.is_associative
    assert sw.combiner_laws[0].counterexample is not None

  sf = par.inspect_algebraic_properties(_guarded_flash, (1.0, 2.0, 0.5), (1.5, 3.0, -0.25))
  assert not sf.is_associative
  assert sf.combiner_laws[0].counterexample is not None

  # When the producer / map body proves positive counts (n=1.0) or nonnegative normalizers
  # (l=exp(...) >= 0), both guarded Welford and guarded online-LSE prove associative and
  # compile to parallel ParLoop reductions / scans!
  from parakeet.transforms.algebraic_properties import _elaborate_no_jit

  for wf in (_welford_gt0, _welford_eq0):
    el_w, _, _ = _elaborate_no_jit(wf, (_WelfordState(1.0, 2.0, 0.5), _WelfordState(2.0, 3.0, 1.0)), {})
    fn_w = el_w.function
    body_w = [st for st in fn_w.body if not isinstance(st, (ir.ReleaseScope, ir.Comment, ir.Incref, ir.Release))]
    laws_w = analyze_combiner_ir(
      body_w, list(fn_w.params[:3]), list(fn_w.params[3:]), list(fn_w.results), positive_fields={0}
    )
    assert len(laws_w) == 1
    assert laws_w[0].associative and laws_w[0].commutative
    assert laws_w[0].identity == (0.0, 0.0, 0.0)
    assert laws_w[0].stability.division_guarded

  el_f, _, _ = _elaborate_no_jit(_guarded_flash, ((1.0, 2.0, 0.5), (1.5, 3.0, -0.25)), {})
  fn_f = el_f.function
  body_f = [st for st in fn_f.body if not isinstance(st, (ir.ReleaseScope, ir.Comment, ir.Incref, ir.Release))]
  laws_f = analyze_combiner_ir(
    body_f, list(fn_f.params[:3]), list(fn_f.params[3:]), list(fn_f.results), nonneg_fields={1}
  )
  assert len(laws_f) == 1
  assert laws_f[0].associative and laws_f[0].commutative
  assert laws_f[0].kind == "rescaled_monoid"

  @par.jit
  def fold_welford_gt0(x):
    return par.fold(lambda v: _WelfordState(1.0, v, 0.0), _welford_gt0, x)

  @par.jit
  def fold_guarded_flash(x):
    return par.fold(lambda v: (v, np.exp(v * 0.1), v * 2.0), _guarded_flash, x)

  arr = np.linspace(-1.0, 2.0, 256, dtype=np.float64)
  with par.options(backend="multicore"):
    spec_w = fold_welford_gt0.specialize(arr)
    spec_f = fold_guarded_flash.specialize(arr)
    assert "parallel reduce" in spec_w.operators and "parallel[" in spec_w.ir
    assert "parallel reduce" in spec_f.operators and "parallel[" in spec_f.ir
    w_res = fold_welford_gt0(arr)
  np.testing.assert_allclose(w_res.mean, np.mean(arr), rtol=1e-11)
  np.testing.assert_allclose(w_res.m2 / w_res.n, np.var(arr), rtol=1e-10)


# ---------------------------------------------------------------------------
# A3: Lossy / narrowing / truncating ir.Cast in symbolic prover & fast path
# ---------------------------------------------------------------------------


def test_a3_rejects_lossy_casts_and_allows_lossless_widening():
  # 1. float32(int32(a + b)): non-associative on (0.6, 0.4, 0.4)
  a_f32, b_f32 = ir.Var("a", Float32), ir.Var("b", Float32)
  trunc_sum = ir.Cast(ir.Cast(ops.prim("add", (a_f32, b_f32), Float32), Int32), Float32)
  laws_trunc = analyze_combiner_ir([], [a_f32], [b_f32], [trunc_sum])
  assert len(laws_trunc) == 1
  assert not laws_trunc[0].associative
  assert laws_trunc[0].canonical_op != "add"

  # 2. int64(int8(a + b)): narrowing wrap mod 256 must NOT be proved as canonical int64 add
  a_i64, b_i64 = ir.Var("a", Int64), ir.Var("b", Int64)
  narrow_sum = ir.Cast(ir.Cast(ops.prim("add", (a_i64, b_i64), Int64), Int8), Int64)
  laws_narrow = analyze_combiner_ir([], [a_i64], [b_i64], [narrow_sum])
  assert len(laws_narrow) == 1
  assert not laws_narrow[0].associative
  assert laws_narrow[0].canonical_op != "add"

  # 3. int64(int8(a)) + int64(int8(b)): concretely non-associative on (200, 100, 100)
  narrow_args_sum = ops.prim(
    "add",
    (ir.Cast(ir.Cast(a_i64, Int8), Int64), ir.Cast(ir.Cast(b_i64, Int8), Int64)),
    Int64,
  )
  laws_narrow_args = analyze_combiner_ir([], [a_i64], [b_i64], [narrow_args_sum])
  assert len(laws_narrow_args) == 1
  assert not laws_narrow_args[0].associative
  assert laws_narrow_args[0].counterexample is not None

  # 4. float64(float32(a + b)): narrowing float cast must not be treated as exact identity
  a_f64, b_f64 = ir.Var("a", Float64), ir.Var("b", Float64)
  narrow_f = ir.Cast(ir.Cast(ops.prim("add", (a_f64, b_f64), Float64), Float32), Float64)
  laws_nf = analyze_combiner_ir([], [a_f64], [b_f64], [narrow_f])
  assert len(laws_nf) == 1
  assert not laws_nf[0].associative

  # 5. Signed <-> unsigned cast of same width is lossy
  sign_flip = ir.Cast(ir.Cast(ops.prim("add", (a_i64, b_i64), Int64), UInt64), Int64)
  laws_sf = analyze_combiner_ir([], [a_i64], [b_i64], [sign_flip])
  assert len(laws_sf) == 1
  assert not laws_sf[0].associative

  # 6. End-to-end Python combiners with lossy casts
  def trunc_add(a, b):
    return np.float32(np.int32(a + b))

  def byte_add(a, b):
    return np.int64(np.int8(a + b))

  assert not par.inspect_algebraic_properties(trunc_add, np.float32(1.0), np.float32(2.0)).is_associative
  assert not par.inspect_algebraic_properties(byte_add, np.int64(1), np.int64(2)).is_associative

  @par.jit
  def scan_trunc(x):
    return par.scan(trunc_add, x)

  @par.jit
  def reduce_byte(x):
    return par.reduce(byte_add, x)

  x_f = np.array([0.6, 0.4, 0.4], dtype=np.float32)
  np.testing.assert_allclose(scan_trunc(x_f), np.array([0.6, 1.0, 1.0], dtype=np.float32))

  x_i = np.array([100, 100, 100], dtype=np.int64)
  assert int(reduce_byte(x_i)) == 44  # int8(int8(100+100) + 100) = int8(-56 + 100) = 44

  # 7. Lossless widening casts are still accepted, while float16 <-> bfloat16 is rejected
  assert _is_lossless_sym_cast(Int8, Int32)
  assert _is_lossless_sym_cast(UInt16, Int32)
  assert _is_lossless_sym_cast(Float32, Float64)
  assert _is_lossless_sym_cast(Int16, Float32)
  assert _is_lossless_sym_cast(Int32, Float64)
  assert not _is_lossless_sym_cast(Float16, BFloat16)
  assert not _is_lossless_sym_cast(BFloat16, Float16)
  assert not _is_lossless_sym_cast(Float64, Float32)
  assert not _is_lossless_sym_cast(Float32, Int32)
  assert not _is_lossless_sym_cast(Int64, Int8)


# ---------------------------------------------------------------------------
# A10: AlgebraicGraph EqualReduction soundness for structured & non-commutative folds
# ---------------------------------------------------------------------------


def test_a10_equal_reduction_distinguishes_structured_and_non_commutative_folds():
  X = np.arange(1, 13, dtype=np.float64).reshape(3, 4)

  def comb_a(u, v):
    return u + v + u * v

  def comb_b(u, v):
    return u + v + 2.0 * u * v

  def left_zero(u, v):
    return u

  # 1. Two distinct commutative "structured" combiners over the same axis must NOT equate
  def distinct_same_axis(x):
    r1 = par.reduce(comb_a, x, axis=0)
    r2 = par.reduce(comb_b, x, axis=0)
    return r1, r2

  s_diff_ax = par.inspect_algebraic_properties(distinct_same_axis, X)
  assert not [r for r in s_diff_ax.graph.relations if isinstance(r, EqualReduction)]

  # 2. Two distinct chained "structured" combiners over (0, 1) must NOT equate
  def distinct_chained(x):
    a = par.reduce(comb_a, x, axis=0)
    r1 = par.reduce(comb_a, a)
    b = par.reduce(comb_b, x, axis=1)
    r2 = par.reduce(comb_b, b)
    return r1, r2

  s_diff_ch = par.inspect_algebraic_properties(distinct_chained, X)
  assert not [r for r in s_diff_ch.graph.relations if isinstance(r, EqualReduction)]

  # 3. Mixed inner/outer "structured" combiners must NOT chain to equal a uniform reduction
  def mixed_chain(x):
    a = par.reduce(comb_a, x, axis=0)
    r1 = par.reduce(comb_b, a)
    b = par.reduce(comb_a, x, axis=1)
    r2 = par.reduce(comb_a, b)
    return r1, r2

  s_mixed = par.inspect_algebraic_properties(mixed_chain, X)
  assert not [r for r in s_mixed.graph.relations if isinstance(r, EqualReduction)]

  # 4. Non-commutative associative combiner must NOT produce EqualReduction across axis permutations
  def non_comm_chained(x):
    a = par.reduce(left_zero, x, axis=0)
    r1 = par.reduce(left_zero, a)
    b = par.reduce(left_zero, x, axis=1)
    r2 = par.reduce(left_zero, b)
    return r1, r2

  s_nc = par.inspect_algebraic_properties(non_comm_chained, X)
  assert not [r for r in s_nc.graph.relations if isinstance(r, EqualReduction)]

  # 5. Legitimate equal custom commutative structured reductions STILL produce EqualReduction
  def same_structured_chained(x):
    a = par.reduce(comb_a, x, axis=0)
    r1 = par.reduce(comb_a, a)
    b = par.reduce(comb_a, x, axis=1)
    r2 = par.reduce(comb_a, b)
    return r1, r2

  s_same = par.inspect_algebraic_properties(same_structured_chained, X)
  eq_rels = [r for r in s_same.graph.relations if isinstance(r, EqualReduction)]
  assert len(eq_rels) == 1
  assert eq_rels[0].root_source == "x"
  assert eq_rels[0].elim_axes == (0, 1)


# ---------------------------------------------------------------------------
# A12: loop_lift select(rhs > old, rhs, old) float NaN semantics
# ---------------------------------------------------------------------------


def test_a12_float_select_scatter_preserves_nan_ignoring_semantics():
  @par.jit
  def scatter_select_max_f(idx, vals, n):
    out = np.full(n, -1e9, dtype=np.float64)
    for i in range(len(idx)):
      k = idx[i]
      v = vals[i]
      old = out[k]
      out[k] = np.where(v > old, v, old)
    return out

  @par.jit
  def scatter_select_min_f(idx, vals, n):
    out = np.full(n, 1e9, dtype=np.float64)
    for i in range(len(idx)):
      k = idx[i]
      v = vals[i]
      old = out[k]
      out[k] = np.where(v < old, v, old)
    return out

  @par.jit
  def scatter_np_maximum_f(idx, vals, n):
    out = np.full(n, -1e9, dtype=np.float64)
    for i in range(len(idx)):
      k = idx[i]
      out[k] = np.maximum(out[k], vals[i])
    return out

  @par.jit
  def scatter_select_max_i(idx, vals, n):
    out = np.full(n, -999999, dtype=np.int64)
    for i in range(len(idx)):
      k = idx[i]
      v = vals[i]
      old = out[k]
      out[k] = np.where(v > old, v, old)
    return out

  @par.jit
  def scatter_select_min_i(idx, vals, n):
    out = np.full(n, 999999, dtype=np.int64)
    for i in range(len(idx)):
      k = idx[i]
      v = vals[i]
      old = out[k]
      out[k] = np.where(v < old, v, old)
    return out

  idx = np.array([0, 0, 1, 0, 1, 2], dtype=np.int64)
  vals_f = np.array([1.0, np.nan, 4.0, 3.0, np.nan, np.nan], dtype=np.float64)

  # Float select must NOT be rewritten to NaN-propagating IndexScatter(op="max"/"min")
  assert par.show_rewrite(scatter_select_max_f, idx, vals_f, 3).after_scatters == 0
  assert par.show_rewrite(scatter_select_min_f, idx, vals_f, 3).after_scatters == 0

  got_max = scatter_select_max_f(idx, vals_f, 3)
  np.testing.assert_allclose(got_max, np.array([3.0, 4.0, -1e9]))

  got_min = scatter_select_min_f(idx, vals_f, 3)
  np.testing.assert_allclose(got_min, np.array([1.0, 4.0, 1e9]))

  # Explicit np.maximum on float STILL lifts to IndexScatter and propagates NaN
  assert par.show_rewrite(scatter_np_maximum_f, idx, vals_f, 3).after_scatters == 1
  got_np_max = scatter_np_maximum_f(idx, vals_f, 3)
  assert np.all(np.isnan(got_np_max))

  # Integer select max/min STILL lifts to IndexScatter(op="max"/"min")
  vals_i = np.array([1, 7, 4, 3, 2, -5], dtype=np.int64)
  assert par.show_rewrite(scatter_select_max_i, idx, vals_i, 3).after_scatters == 1
  np.testing.assert_array_equal(scatter_select_max_i(idx, vals_i, 3), np.array([7, 4, -5], dtype=np.int64))
  assert par.show_rewrite(scatter_select_min_i, idx, vals_i, 3).after_scatters == 1
  np.testing.assert_array_equal(scatter_select_min_i(idx, vals_i, 3), np.array([1, 2, -5], dtype=np.int64))
