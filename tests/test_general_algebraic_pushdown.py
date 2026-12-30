"""Tests for Wave 4E: general symbolic homomorphism & distributivity inference,
cross-statement multi-tensor pushdown / GVE lifting, bounds_check=True planning,
and custom scalar par.reduce(..., axis=k) lowering.
"""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.ndtypes import Bool, Float32, Float64, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms.algebraic_properties import (
  Exactness,
  HomomorphismLaw,
  folds_equivalent_ir,
  infer_general_distributivity_ir,
  infer_homomorphism_ir,
  infer_semiring_ir,
)


def _prim_fold(op: str, tp) -> ir.Fold:
  a, b, r = ir.Var("a", tp), ir.Var("b", tp), ir.Var("r", tp)
  return ir.Fold(r, a, a, b, [], ops.prim(op, (a, b), tp), None, op, None)


@pytest.mark.parametrize("seed", [True, False])
def test_homomorphism_reuses_fold_laws(seed):
  from parakeet.transforms.algebraic_rewrites import _rewrite_reduce_homomorphism
  from parakeet.transforms.analysis_context import AnalysisContext

  x = ir.Var("x", Bool)
  fold = _prim_fold("and", Bool)
  value = fold.value = ops.prim("not", (x,), Bool)
  init = fold.init = ir.Const(seed, Bool)
  red = ir.IndexReduce((ir.Const(3, ops.I),), (ir.Var("i", ops.I),), [], [fold], ir.Scope("r"), ir.Scope("f"))
  ctx = AnalysisContext(ir.Function("probe", [x], [red], [fold.result], red.home))

  with ctx.activate():
    for attempt in range(2):
      result = _rewrite_reduce_homomorphism(red, {}, {}, False)
      assert red.folds[0] is fold and fold.value is value and fold.init is init
      if seed:
        assert result is not None
        inner, post = result
        source = inner.folds[0]
        assert inner.body[-1].value is x and source.value is inner.body[-1].var
        assert source.op == "or" and source.init.value is False
        assert post.var is fold.result and post.value.op == "not"
        assert post.value.args[0] is source.result
      else:
        assert result is None
      # One lookup per fold, including key construction on a cache hit.
      assert ctx.stats["law_cache_misses"] == 2
      assert ctx.stats["law_cache_hits"] == 2 * attempt


def test_homomorphism_no_candidate_skips_law_lookup():
  from parakeet.transforms.algebraic_rewrites import _rewrite_reduce_homomorphism
  from parakeet.transforms.analysis_context import AnalysisContext

  x = ir.Var("x", Float64)
  fold = _prim_fold("mul", Float64)
  fold.value = ops.prim("exp", (x,), Float64)
  fold.init = ir.Const(1.0, Float64)
  red = ir.IndexReduce((ir.Const(3, ops.I),), (ir.Var("i", ops.I),), [], [fold], ir.Scope("r"), ir.Scope("f"))
  ctx = AnalysisContext(ir.Function("probe", [x], [red], [fold.result], red.home))
  with ctx.activate():
    assert _rewrite_reduce_homomorphism(red, {}, {}, fast_math=False) is None
  assert ctx.stats["law_cache_misses"] == ctx.stats["law_cache_hits"] == 0


def test_homomorphism_reuses_fold_laws_for_custom_combiner():
  """Arbitrary user-defined producer-guided combiners reuse both fold laws without extra lookups."""
  from parakeet.ndtypes import BufType
  from parakeet.transforms.algebraic_rewrites import _rewrite_reduce_homomorphism
  from parakeet.transforms.analysis_context import AnalysisContext

  buf = ir.Var("buf", BufType(Int64))
  idx = ir.Var("i", ops.I)
  ai, bi, ri = ir.Var("ai", Int64), ir.Var("bi", Int64), ir.Var("ri", Int64)
  # Custom associative source combiner: a + b + 1 (identity = -1)
  fold_in = ir.Fold(
    ri,
    ai,
    ai,
    bi,
    [],
    ops.prim("add", (ops.prim("add", (ai, bi), Int64), ir.Const(1, Int64)), Int64),
    None,
    "custom_in",
    None,
  )
  ao, bo, ro = ir.Var("ao", Int64), ir.Var("bo", Int64), ir.Var("ro", Int64)
  # Custom associative destination combiner: a + b - 1 (identity = +1); neg(a+b+1) == (-a)+(-b)-1
  fold_out = ir.Fold(
    ro,
    ao,
    ao,
    bo,
    [],
    ops.prim("sub", (ops.prim("add", (ao, bo), Int64), ir.Const(1, Int64)), Int64),
    ir.Const(1, Int64),
    "custom_out",
    None,
  )
  val = fold_out.value = ops.prim("neg", (ir.Load(buf, idx),), Int64)
  red = ir.IndexReduce((ir.Const(4, ops.I),), (idx,), [], [fold_out], ir.Scope("r"), ir.Scope("f"))
  ctx = AnalysisContext(ir.Function("probe_custom", [buf], [red], [fold_out.result], red.home))

  with ctx.activate():
    for attempt in range(2):
      result = _rewrite_reduce_homomorphism(red, {}, {buf.uid: fold_in}, fast_math=False)
      assert red.folds[0] is fold_out and fold_out.value is val
      assert result is not None
      inner, post = result
      source = inner.folds[0]
      assert source.op == "custom_in" and source.init is not None and source.init.value == -1
      assert post.var is fold_out.result and post.value.op == "neg" and post.value.args[0] is source.result
      assert ctx.stats["law_cache_misses"] == 2
      assert ctx.stats["law_cache_hits"] == 2 * attempt


def _lse_fold(tp) -> ir.Fold:
  a, b, m, r = ir.Var("a", tp), ir.Var("b", tp), ir.Var("m", tp), ir.Var("r", tp)
  comb = [ir.Assign(m, ops.prim("max", (a, b), tp))]
  body = ops.prim(
    "add",
    (
      m,
      ops.prim(
        "log1p",
        (ops.prim("exp", (ops.prim("neg", (ops.prim("abs", (ops.prim("sub", (a, b), tp),), tp),), tp),), tp),),
        tp,
      ),
    ),
    tp,
  )
  return ir.Fold(r, a, a, b, comb, body, None, "structured", None)


def _alloc_lines(ir_text: str) -> list[str]:
  return [line.strip() for line in ir_text.splitlines() if "alloc(" in line]


# ---------------------------------------------------------------------------
# 1. Symbolic homomorphism & general distributivity prover (zero hardcoding)
# ---------------------------------------------------------------------------


def test_symbolic_homomorphisms_positive_and_exactness():
  f_add = _prim_fold("add", Float64)
  f_mul = _prim_fold("mul", Float64)
  f_min = _prim_fold("min", Float64)
  f_max = _prim_fold("max", Float64)
  f_or = _prim_fold("or", Bool)
  f_and = _prim_fold("and", Bool)
  f_bitor = _prim_fold("bitor", Int64)
  f_bitxor = _prim_fold("bitxor", Int64)
  f_lse = _lse_fold(Float64)

  y = ir.Var("y", Float64)
  x = ir.Var("x", Float64)
  c = ir.Var("c", Float64)
  yb = ir.Var("yb", Bool)
  xb = ir.Var("xb", Bool)
  yi = ir.Var("yi", Int64)
  xi = ir.Var("xi", Int64)

  # Cross-monoid homomorphisms
  h_exp = infer_homomorphism_ir(ops.prim("exp", (y,), Float64), y, f_add, f_mul, Float64, Float64)
  assert isinstance(h_exp, HomomorphismLaw)
  assert h_exp.in_op == "add" and h_exp.out_op == "mul"
  assert h_exp.preserves_identity is True
  assert h_exp.exactness == Exactness.FP_RESCALED

  h_exp2 = infer_homomorphism_ir(ops.prim("exp2", (y,), Float64), y, f_add, f_mul, Float64, Float64)
  assert h_exp2 is not None and h_exp2.preserves_identity is True

  h_log = infer_homomorphism_ir(ops.prim("log", (y,), Float64), y, f_mul, f_add, Float64, Float64)
  assert h_log is not None and h_log.preserves_identity is True

  h_neg_min = infer_homomorphism_ir(ops.prim("neg", (y,), Float64), y, f_min, f_max, Float64, Float64)
  assert h_neg_min is not None and h_neg_min.preserves_identity is True and h_neg_min.exactness == Exactness.EXACT

  h_neg_max = infer_homomorphism_ir(ops.prim("neg", (y,), Float64), y, f_max, f_min, Float64, Float64)
  assert h_neg_max is not None and h_neg_max.preserves_identity is True and h_neg_max.exactness == Exactness.EXACT

  h_neg_add = infer_homomorphism_ir(ops.prim("neg", (y,), Float64), y, f_add, f_add, Float64, Float64)
  assert h_neg_add is not None and h_neg_add.preserves_identity is True

  h_not_or = infer_homomorphism_ir(ops.prim("not", (yb,), Bool), yb, f_or, f_and, Bool, Bool)
  assert h_not_or is not None and h_not_or.preserves_identity is True and h_not_or.exactness == Exactness.EXACT

  h_not_and = infer_homomorphism_ir(ops.prim("not", (yb,), Bool), yb, f_and, f_or, Bool, Bool)
  assert h_not_and is not None and h_not_and.preserves_identity is True and h_not_and.exactness == Exactness.EXACT

  h_inv = infer_homomorphism_ir(
    ops.prim("div", (ir.Const(1.0, Float64), y), Float64), y, f_mul, f_mul, Float64, Float64
  )
  assert h_inv is not None and h_inv.preserves_identity is True

  # Parametric distributivity: custom h(x, y) = c * x * y under (+, +)
  scaled_mul = ops.prim("mul", (c, ops.prim("mul", (x, y), Float64)), Float64)
  h_sc = infer_homomorphism_ir(scaled_mul, y, f_add, f_add, Float64, Float64)
  assert h_sc is not None and h_sc.preserves_identity is True

  sr_sc = infer_general_distributivity_ir(f_add, scaled_mul, x, y, Float64)
  assert sr_sc is not None and sr_sc.left_distributive and sr_sc.right_distributive
  assert infer_semiring_ir(f_add, elt=Float64, combine_expr=scaled_mul, lhs_var=x, rhs_var=y) is not None

  # Custom h(x, y) = x + y + bias under lse, min, max
  shifted_add = ops.prim("add", (ops.prim("add", (x, y), Float64), c), Float64)
  for fld in (f_lse, f_min, f_max):
    h_sh = infer_homomorphism_ir(shifted_add, y, fld, fld, Float64, Float64)
    assert h_sh is not None and h_sh.preserves_identity is True
    sr_sh = infer_semiring_ir(fld, elt=Float64, combine_expr=shifted_add, lhs_var=x, rhs_var=y)
    assert sr_sh is not None and sr_sh.left_distributive and sr_sh.right_distributive

  # Bottleneck (min, max) and (max, min)
  h_bot = infer_homomorphism_ir(ops.prim("max", (x, y), Float64), y, f_min, f_min, Float64, Float64)
  assert h_bot is not None and h_bot.preserves_identity is True and h_bot.exactness == Exactness.EXACT

  # Boolean (or, and) and bitwise (bitor/bitxor, bitand)
  h_band = infer_homomorphism_ir(ops.prim("and", (xb, yb), Bool), yb, f_or, f_or, Bool, Bool)
  assert h_band is not None and h_band.preserves_identity is True and h_band.exactness == Exactness.EXACT
  h_bit = infer_homomorphism_ir(ops.prim("bitand", (xi, yi), Int64), yi, f_bitor, f_bitor, Int64, Int64)
  assert h_bit is not None and h_bit.preserves_identity is True
  h_bxor = infer_homomorphism_ir(ops.prim("bitand", (xi, yi), Int64), yi, f_bitxor, f_bitxor, Int64, Int64)
  assert h_bxor is not None and h_bxor.preserves_identity is True

  # Symbolic equivalence of two distinct LSE fold definitions
  f_lse_2 = _lse_fold(Float64)
  equiv, law = folds_equivalent_ir(f_lse, f_lse_2, Float64)
  assert equiv is True and law is not None and law.canonical_op == "logaddexp"


def test_symbolic_homomorphisms_negative_rejections():
  f_add = _prim_fold("add", Float64)
  f_min = _prim_fold("min", Float64)
  f_max = _prim_fold("max", Float64)
  f_min_i = _prim_fold("min", Int64)
  f_lse = _lse_fold(Float64)

  y = ir.Var("y", Float64)
  x = ir.Var("x", Float64)
  yi = ir.Var("yi", Int64)
  xi = ir.Var("xi", Int64)

  # (x - y)^2 does NOT distribute over sum
  diff = ops.prim("sub", (x, y), Float64)
  sq_diff = ops.prim("mul", (diff, diff), Float64)
  assert infer_homomorphism_ir(sq_diff, y, f_add, f_add, Float64, Float64) is None
  assert infer_semiring_ir(f_add, elt=Float64, combine_expr=sq_diff, lhs_var=x, rhs_var=y) is None

  # relu(x + y) = max(0, x + y) does NOT distribute over sum
  relu = ops.prim("max", (ir.Const(0.0, Float64), ops.prim("add", (x, y), Float64)), Float64)
  assert infer_homomorphism_ir(relu, y, f_add, f_add, Float64, Float64) is None

  # min pushed into max (max_j min_k != min_k max_j)
  assert infer_homomorphism_ir(y, y, f_min, f_max, Float64, Float64) is None
  assert folds_equivalent_ir(f_min, f_max, Float64)[0] is False

  # x * y under min fails because x may be negative
  assert infer_homomorphism_ir(ops.prim("mul", (x, y), Float64), y, f_min, f_min, Float64, Float64) is None

  # x + y under sum is NOT a homomorphism: (a + b) + x != (a + x) + (b + x)
  assert infer_homomorphism_ir(ops.prim("add", (x, y), Float64), y, f_add, f_add, Float64, Float64) is None

  # Fixed-width integer wraparound: min + add on Int64 must be rejected
  assert infer_homomorphism_ir(ops.prim("add", (xi, yi), Int64), yi, f_min_i, f_min_i, Int64, Int64) is None

  # neg is NOT a homomorphism from lse to lse
  assert infer_homomorphism_ir(ops.prim("neg", (y,), Float64), y, f_lse, f_lse, Float64, Float64) is None


# ---------------------------------------------------------------------------
# 2. Cross-statement pushdown across diverse semirings + negative & cross-monoid
# ---------------------------------------------------------------------------


def _lse(a, b):
  m = np.maximum(a, b)
  return m + np.log1p(np.exp(-np.abs(a - b)))


def _shifted_add(x, y):
  return x + y + np.float32(0.5)


@par.jit
def min_plus_min1(X, Y):
  M, K = X.shape
  _, N = Y.shape
  S = par.imap(lambda i, j: par.reduce(par.minimum, par.imap(lambda k: X[i, k] + Y[k, j], K)), (M, N))
  return S.min(axis=1)


@par.jit
def max_plus_max1(X, Y):
  M, K = X.shape
  _, N = Y.shape
  S = par.imap(lambda i, j: par.reduce(par.maximum, par.imap(lambda k: X[i, k] + Y[k, j], K)), (M, N))
  return S.max(axis=1)


@par.jit
def bottleneck_min_max_min1(X, Y):
  M, K = X.shape
  _, N = Y.shape
  S = par.imap(
    lambda i, j: par.reduce(par.minimum, par.imap(lambda k: np.maximum(X[i, k], Y[k, j]), K)),
    (M, N),
  )
  return S.min(axis=1)


@par.jit
def or_and_any1(X, Y):
  M, K = X.shape
  _, N = Y.shape
  S = par.imap(
    lambda i, j: par.reduce(np.logical_or, par.imap(lambda k: X[i, k] & Y[k, j], K)),
    (M, N),
  )
  return S.any(axis=1)


@par.jit
def min_plus_max1_invalid(X, Y):
  M, K = X.shape
  _, N = Y.shape
  S = par.imap(lambda i, j: par.reduce(par.minimum, par.imap(lambda k: X[i, k] + Y[k, j], K)), (M, N))
  return S.max(axis=1)


@par.jit
def neg_min_plus_max1(X, Y):
  M, K = X.shape
  _, N = Y.shape
  S = par.imap(lambda i, j: par.reduce(par.minimum, par.imap(lambda k: X[i, k] + Y[k, j], K)), (M, N))
  return (-S).max(axis=1)


@par.jit
def sq_diff_sum_invalid(X, Y):
  M, K = X.shape
  _, N = Y.shape
  S = par.imap(
    lambda i, j: par.reduce(par.add, par.imap(lambda k: (X[i, k] - Y[k, j]) ** 2, K), init=0.0),
    (M, N),
  )
  return S.sum(axis=1)


@par.jit
def prod_exp_vec(x):
  return np.prod(np.exp(x))


def test_cross_statement_general_semiring_pushdowns():
  rng = np.random.default_rng(42)
  X = rng.normal(size=(32, 8)).astype(np.float32)
  Y = rng.normal(size=(8, 48)).astype(np.float32)

  with par.options(backend="c", bounds_check=True, verify=True):
    # min-plus .min(1)
    s_min = min_plus_min1.specialize(X, Y)
    assert "marg_b" in s_min.ir
    assert not any("X_n0" in line and "Y_n1" in line for line in _alloc_lines(s_min.ir))
    ref_min = np.min(X[:, :, None] + Y[None, :, :], axis=1).min(axis=1)
    np.testing.assert_allclose(min_plus_min1(X, Y), ref_min, rtol=1e-5, atol=1e-5)

    # max-plus .max(1)
    s_max = max_plus_max1.specialize(X, Y)
    assert "marg_b" in s_max.ir
    assert not any("X_n0" in line and "Y_n1" in line for line in _alloc_lines(s_max.ir))
    ref_max = np.max(X[:, :, None] + Y[None, :, :], axis=1).max(axis=1)
    np.testing.assert_allclose(max_plus_max1(X, Y), ref_max, rtol=1e-5, atol=1e-5)

    # bottleneck (min, max) .min(1)
    s_bot = bottleneck_min_max_min1.specialize(X, Y)
    assert "marg_b" in s_bot.ir
    assert not any("X_n0" in line and "Y_n1" in line for line in _alloc_lines(s_bot.ir))
    ref_bot = np.min(np.maximum(X[:, :, None], Y[None, :, :]), axis=1).min(axis=1)
    np.testing.assert_allclose(bottleneck_min_max_min1(X, Y), ref_bot, rtol=1e-6, atol=1e-6)

    # boolean (or, and) .any(1)
    Xb = rng.random((32, 8)) > 0.7
    Yb = rng.random((8, 48)) > 0.7
    s_or = or_and_any1.specialize(Xb, Yb)
    assert "marg_b" in s_or.ir
    assert not any("X_n0" in line and "Y_n1" in line for line in _alloc_lines(s_or.ir))
    ref_or = np.any(Xb[:, :, None] & Yb[None, :, :], axis=1).any(axis=1)
    np.testing.assert_array_equal(or_and_any1(Xb, Yb), ref_or)


def test_negative_invalid_pushdowns_not_misrewritten():
  rng = np.random.default_rng(77)
  X = rng.normal(size=(24, 6)).astype(np.float32)
  Y = rng.normal(size=(6, 20)).astype(np.float32)

  with par.options(backend="c", bounds_check=True, verify=True):
    # min_plus(X, Y).max(axis=1): max_j min_k != min_k max_j -> MUST NOT factor!
    s_bad = min_plus_max1_invalid.specialize(X, Y)
    assert "marg_b" not in s_bad.ir
    ref_bad = np.min(X[:, :, None] + Y[None, :, :], axis=1).max(axis=1)
    np.testing.assert_allclose(min_plus_max1_invalid(X, Y), ref_bad, rtol=1e-5, atol=1e-5)

    # ((X - Y)**2).sum: non-distributive -> MUST NOT factor!
    s_sq = sq_diff_sum_invalid.specialize(X, Y)
    assert "marg_b" not in s_sq.ir
    ref_sq = np.sum((X[:, :, None] - Y[None, :, :]) ** 2, axis=1).sum(axis=1)
    np.testing.assert_allclose(sq_diff_sum_invalid(X, Y), ref_sq, rtol=1e-4, atol=1e-4)


def test_cross_monoid_homomorphism_pushdowns():
  rng = np.random.default_rng(91)
  X = rng.normal(size=(32, 8)).astype(np.float32)
  Y = rng.normal(size=(8, 48)).astype(np.float32)

  with par.options(backend="c", bounds_check=True, verify=True):
    # (-min_plus(X, Y)).max(axis=1) -> pushes neg through max->min (EXACT!), then factors!
    s = neg_min_plus_max1.specialize(X, Y)
    assert "marg_b" in s.ir
    assert not any("X_n0" in line and "Y_n1" in line for line in _alloc_lines(s.ir))
    ref = (-np.min(X[:, :, None] + Y[None, :, :], axis=1)).max(axis=1)
    np.testing.assert_allclose(neg_min_plus_max1(X, Y), ref, rtol=1e-5, atol=1e-5)

  # prod(exp(x)) -> exp(sum(x)) gated on fast_math (FP_RESCALED overflow soundness)
  v = rng.normal(scale=0.1, size=64).astype(np.float64)
  with par.options(backend="c", fast_math=True, verify=True):
    sf = prod_exp_vec.specialize(v)
    assert "hom_red" in sf.ir
    np.testing.assert_allclose(prod_exp_vec(v), np.prod(np.exp(v)), rtol=1e-11, atol=1e-11)

  # Strict IEEE (fast_math=False): overflow [1000, -1000] yields inf * 0 = nan, NOT exp(0) = 1.0
  extreme = np.array([1000.0, -1000.0], dtype=np.float64)
  with par.options(backend="c", fast_math=False, verify=True):
    ss = prod_exp_vec.specialize(extreme)
    assert "hom_red" not in ss.ir
    assert np.isnan(prod_exp_vec(extreme))


# ---------------------------------------------------------------------------
# 3. 3-tensor custom lse (imap bounds_check=True + idiomatic par.reduce)
#    and 3-tensor mixed-rank custom lse + shifted_add
# ---------------------------------------------------------------------------


@par.jit
def three_lse_single_imap(A, B, C):
  I, K = A.shape
  J, L = C.shape
  return par.imap(
    lambda i, l: par.reduce(_lse, par.imap(lambda k, j: A[i, k] + B[k, j] + C[j, l], (K, J))),
    (I, L),
  )


@par.jit
def three_lse_two_stmt_imap(A, B, C):
  I, K = A.shape
  J, L = C.shape
  S = par.imap(lambda i, j: par.reduce(_lse, par.imap(lambda k: A[i, k] + B[k, j], K)), (I, J))
  return par.imap(lambda i, l: par.reduce(_lse, par.imap(lambda j: S[i, j] + C[j, l], J)), (I, L))


@par.jit
def three_lse_idiomatic_reduce(A, B, C):
  S = par.reduce(_lse, A[:, None, :] + B.T[None, :, :], axis=2)
  return par.reduce(_lse, S[:, :, None] + C[None, :, :], axis=1)


@par.jit
def mixed_rank_lse_shifted_imap(A, B, w):
  I, K = A.shape
  _, J, M = B.shape
  S = par.imap(
    lambda i, j, m: par.reduce(_lse, par.imap(lambda k: _shifted_add(A[i, k], B[k, j, m]), K)),
    (I, J, M),
  )
  return par.imap(
    lambda i: par.reduce(_lse, par.imap(lambda j, m: S[i, j, m] + w[j, m], (J, M))),
    I,
  )


@par.jit
def mixed_rank_lse_shifted_reduce(A, B, w):
  S = par.reduce(_lse, _shifted_add(A[:, None, None, :], B.transpose(1, 2, 0)[None, :, :, :]), axis=3)
  return par.reduce(_lse, S + w[None, :, :], axis=(1, 2))


def test_three_tensor_custom_lse_imap_and_reduce_with_bounds_check():
  rng = np.random.default_rng(123)
  A = rng.normal(size=(16, 8)).astype(np.float32)
  B = rng.normal(size=(8, 64)).astype(np.float32)
  C = rng.normal(size=(64, 8)).astype(np.float32)
  ref = np.logaddexp.reduce(A[:, :, None, None] + B[None, :, :, None] + C[None, None, :, :], axis=(1, 2))

  for fn in (three_lse_single_imap, three_lse_two_stmt_imap, three_lse_idiomatic_reduce):
    with par.options(backend="c", bounds_check=True, verify=True):
      spec = fn.specialize(A, B, C)
      # Must choose (0, (1, 2)) -> K x L (8x8) factor buffer, NOT I x J (16x64)!
      assert any(g.chosen == (0, (1, 2)) for g in spec.function.order_guards), fn.fn.__name__
      allocs = _alloc_lines(spec.ir)
      assert any("factor_" in ln and "A_n1" in ln and "C_n1" in ln for ln in allocs), (fn.fn.__name__, allocs)
      assert not any("A_n0" in ln and ("C_n0" in ln or "B_n1" in ln) for ln in allocs), (fn.fn.__name__, allocs)
      np.testing.assert_allclose(fn(A, B, C), ref, rtol=1e-5, atol=1e-5)

  # Verify bounds_check=True still raises IndexError on out-of-bounds B!
  B_small = np.ones((4, 64), dtype=np.float32)
  with par.options(backend="c", bounds_check=True, verify=True):
    with pytest.raises(IndexError):
      three_lse_single_imap(A, B_small, C)
    with pytest.raises(IndexError):
      three_lse_two_stmt_imap(A, B_small, C)


def test_three_tensor_mixed_rank_lse_and_shifted_add():
  rng = np.random.default_rng(321)
  A = rng.normal(size=(16, 6)).astype(np.float32)
  B = rng.normal(size=(6, 20, 12)).astype(np.float32)
  w = rng.normal(size=(20, 12)).astype(np.float32)
  # Reference: lse_{j,m} (lse_k (A[i,k] + B[k,j,m] + 0.5) + w[j,m])
  S_ref = np.logaddexp.reduce(A[:, :, None, None] + B[None, :, :, :] + np.float32(0.5), axis=1)
  ref = np.logaddexp.reduce(S_ref + w[None, :, :], axis=(1, 2))

  for fn in (mixed_rank_lse_shifted_imap, mixed_rank_lse_shifted_reduce):
    with par.options(backend="c", bounds_check=True, verify=True):
      spec = fn.specialize(A, B, w)
      assert any(g.chosen is not None for g in spec.function.order_guards), fn.fn.__name__
      allocs = _alloc_lines(spec.ir)
      # Temp factor must be size K (A_n1), NEVER size I*J*M!
      assert any("factor_" in ln and "A_n1" in ln for ln in allocs), (fn.fn.__name__, allocs)
      assert not any("B_n1" in ln and "B_n2" in ln for ln in allocs), (fn.fn.__name__, allocs)
      np.testing.assert_allclose(fn(A, B, w), ref, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 4. Empty-axis, mutation/aliasing, multi-use, and non-scalar fallback safety
# ---------------------------------------------------------------------------


@par.jit
def mutated_input_min_plus(X, Y):
  M, K = X.shape
  _, N = Y.shape
  S = par.imap(lambda i, j: par.reduce(par.minimum, par.imap(lambda k: X[i, k] + Y[k, j], K)), (M, N))
  X[0, 0] = np.float32(-1e6)
  return S.min(axis=1)


@par.jit
def multi_use_min_plus(X, Y):
  M, K = X.shape
  _, N = Y.shape
  S = par.imap(lambda i, j: par.reduce(par.minimum, par.imap(lambda k: X[i, k] + Y[k, j], K)), (M, N))
  return S, S.min(axis=1)


@par.jit
def non_scalar_matmul_reduce(mats):
  return par.reduce(lambda a, b: a @ b, mats, axis=0)


@par.jit
def non_elementwise_reverse_reduce(rows):
  return par.reduce(lambda a, b: a + b[::-1], rows, axis=0)


def test_empty_axis_mutation_multiuse_and_fallback_safety():
  rng = np.random.default_rng(555)
  X = rng.normal(size=(8, 4)).astype(np.float32)
  Y = rng.normal(size=(4, 10)).astype(np.float32)

  with par.options(backend="c", bounds_check=True, verify=True):
    # Empty reduction axes (K=0 or J=0) raise ValueError for min_plus and lse
    with pytest.raises(ValueError):
      min_plus_min1(np.zeros((4, 0), dtype=np.float32), np.zeros((0, 6), dtype=np.float32))
    with pytest.raises(ValueError):
      min_plus_min1(np.zeros((4, 3), dtype=np.float32), np.zeros((3, 0), dtype=np.float32))
    # Empty output axis I=0 with J>0 and K=0 returns empty (0,) without spurious ValueError!
    # (Whereas J=0 raises ValueError in S.min(axis=1), matching NumPy's np.zeros((0, 0)).min(axis=1).)
    out_empty = min_plus_min1(np.zeros((0, 0), dtype=np.float32), np.zeros((0, 5), dtype=np.float32))
    assert out_empty.shape == (0,)
    with pytest.raises(ValueError):
      min_plus_min1(np.zeros((0, 3), dtype=np.float32), np.zeros((3, 0), dtype=np.float32))

    # Empty boolean or_and.any(1): J=0 returns False; K=0 with J>0 raises ValueError (matching producer!)
    assert np.array_equal(
      or_and_any1(np.ones((4, 3), dtype=np.bool_), np.ones((3, 0), dtype=np.bool_)),
      np.zeros(4, dtype=np.bool_),
    )
    with pytest.raises(ValueError):
      or_and_any1(np.ones((4, 0), dtype=np.bool_), np.ones((0, 3), dtype=np.bool_))

    # 3-tensor LSE empty output I=0 with J=0 does NOT raise
    lse_empty = three_lse_two_stmt_imap(
      np.zeros((0, 4), dtype=np.float32),
      np.zeros((4, 0), dtype=np.float32),
      np.zeros((0, 5), dtype=np.float32),
    )
    assert lse_empty.shape == (0, 5)
    # 3-tensor LSE non-empty output with J=0 or K=0 raises ValueError
    with pytest.raises(ValueError):
      three_lse_two_stmt_imap(
        np.ones((4, 4), dtype=np.float32),
        np.ones((4, 0), dtype=np.float32),
        np.ones((0, 5), dtype=np.float32),
      )

    # Intervening mutation of X blocks pushdown and preserves original value of S
    got_mut = mutated_input_min_plus(X.copy(), Y.copy())
    ref_mut = np.min(X[:, :, None] + Y[None, :, :], axis=1).min(axis=1)
    np.testing.assert_allclose(got_mut, ref_mut, rtol=1e-5, atol=1e-5)

    # Multi-use intermediate S stays alive and returns exact values
    S_got, m_got = multi_use_min_plus(X, Y)
    S_ref = np.min(X[:, :, None] + Y[None, :, :], axis=1)
    np.testing.assert_allclose(S_got, S_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(m_got, S_ref.min(axis=1), rtol=1e-5, atol=1e-5)

    # Non-scalar / non-elementwise custom par.reduce falls back to reduce_arrays cleanly
    mats = rng.normal(size=(4, 5, 5)).astype(np.float64)
    np.testing.assert_allclose(non_scalar_matmul_reduce(mats), mats[0] @ mats[1] @ mats[2] @ mats[3], rtol=1e-11)
    rows = rng.normal(size=(5, 7)).astype(np.float64)
    ref_rev = rows[0].copy()
    for r in rows[1:]:
      ref_rev = ref_rev + r[::-1]
    np.testing.assert_allclose(non_elementwise_reverse_reduce(rows), ref_rev, rtol=1e-12)


# ---------------------------------------------------------------------------
# #862 PR 2 / #849: preserves_identity soundness & checked homomorphism rewrite
# ---------------------------------------------------------------------------


def test_preserves_identity_nonfinite_symbolic_soundness():
  """Non-finite identity preservation (±inf) is proven symbolically, never by sampling (#862 PR 2)."""
  from parakeet.transforms.algebraic_properties import _prove_nonfinite_identity_preservation

  y = ir.Var("y", Float64)
  a = ir.Var("a", Float64)
  f_min = _prim_fold("min", Float64)
  f_max = _prim_fold("max", Float64)

  # Adversarial branch that previously slipped past 3-point finite sampling (1.5, -2.5, 0.0):
  # select(a == 42.0, 0.0, -y) evaluates to -inf at a in {1.5, -2.5, 0.0} when y=+inf,
  # but returns 0.0 != -inf when a == 42.0!
  sneaky_select = ops.select(
    ops.cmp("eq", a, ir.Const(42.0, Float64)), ir.Const(0.0, Float64), ops.prim("neg", (y,), Float64)
  )
  assert not _prove_nonfinite_identity_preservation([], sneaky_select, y, [a], float("inf"), float("-inf"))

  # Unknown-sign parameter scaling a * y on min (+inf -> +inf) must NOT claim preserves_identity:
  # a <= 0 yields -inf or NaN!
  assert not _prove_nonfinite_identity_preservation(
    [], ops.prim("mul", (a, y), Float64), y, [a], float("inf"), float("inf")
  )
  # Zero constant scaling 0.0 * (+inf) == NaN must NOT claim preserves_identity.
  assert not _prove_nonfinite_identity_preservation(
    [], ops.prim("mul", (ir.Const(0.0, Float64), y), Float64), y, [], float("inf"), float("inf")
  )
  # Positive constant scaling 2.0 * (+inf) == +inf IS symbolically proven, as is (-2.0) * (+inf) == -inf.
  assert _prove_nonfinite_identity_preservation(
    [], ops.prim("mul", (ir.Const(2.0, Float64), y), Float64), y, [], float("inf"), float("inf")
  )
  assert _prove_nonfinite_identity_preservation(
    [], ops.prim("mul", (ir.Const(-2.0, Float64), y), Float64), y, [], float("inf"), float("-inf")
  )
  # Closed unary exp(-inf) == 0.0 and neg(+inf) == -inf remain proven.
  h_neg = infer_homomorphism_ir(ops.prim("neg", (y,), Float64), y, f_min, f_max, Float64, Float64)
  assert h_neg is not None and h_neg.preserves_identity is True
  assert _prove_nonfinite_identity_preservation([], ops.prim("exp", (y,), Float64), y, [], float("-inf"), 0.0)
  # Finite shift x + y preserves +inf / -inf symbolically for finite parameter a.
  assert _prove_nonfinite_identity_preservation(
    [], ops.prim("add", (a, y), Float64), y, [a], float("inf"), float("inf")
  )
  assert _prove_nonfinite_identity_preservation(
    [], ops.prim("add", (a, y), Float64), y, [a], float("-inf"), float("-inf")
  )


def test_preserves_identity_rejects_overflowing_finite_intermediates():
  """Finite-parameter intermediates that can overflow in Float32/Float64 (e.g. a*a, a+a,
  2*a, narrowing cast) must NOT prove preserves_identity on ±inf identities (#888)."""
  from parakeet.ndtypes import Float32

  for fty in (Float32, Float64):
    x = ir.Var("x", fty)
    a = ir.Var("a", fty)
    f_min = _prim_fold("min", fty)
    f_max = _prim_fold("max", fty)

    # Simple finite shift x - a and x + a remain sound in IEEE 754: (+inf) - finite == +inf.
    for op in ("add", "sub"):
      for fld in (f_min, f_max):
        law_simple = infer_homomorphism_ir(ops.prim(op, (x, a), fty), x, fld, fld, fty, fty)
        assert law_simple is not None and law_simple.preserves_identity is True

    # Overflowing finite intermediates: a*a, a+a, 2.0*a can reach +inf for finite a near finfo.max,
    # making (+inf) - (+inf) = NaN!
    for bad_shift in (
      ops.prim("mul", (a, a), fty),
      ops.prim("add", (a, a), fty),
      ops.prim("mul", (ir.Const(2.0, fty), a), fty),
    ):
      expr = ops.prim("sub", (x, bad_shift), fty)
      law_min = infer_homomorphism_ir(expr, x, f_min, f_min, fty, fty)
      assert law_min is not None and law_min.preserves_identity is False
      law_max = infer_homomorphism_ir(expr, x, f_max, f_max, fty, fty)
      assert law_max is not None and law_max.preserves_identity is False

  # Narrowing cast Float64 -> Float32 can overflow finite Float64 to ±inf; widening Float32 -> Float64 cannot.
  from parakeet.transforms.algebraic_properties import _prove_nonfinite_identity_preservation

  x32 = ir.Var("x32", Float32)
  a64 = ir.Var("a64", Float64)
  f_min32 = _prim_fold("min", Float32)
  narrow_expr = ops.prim("sub", (x32, ir.Cast(a64, Float32)), Float32)
  law_narrow = infer_homomorphism_ir(narrow_expr, x32, f_min32, f_min32, Float32, Float32)
  assert law_narrow is None or law_narrow.preserves_identity is False
  assert not _prove_nonfinite_identity_preservation([], narrow_expr, x32, [a64], float("inf"), float("inf"))

  x64 = ir.Var("x64", Float64)
  a32 = ir.Var("a32", Float32)
  widen_expr = ops.prim("sub", (x64, ir.Cast(a32, Float64)), Float64)
  assert _prove_nonfinite_identity_preservation([], widen_expr, x64, [a32], float("inf"), float("inf"))

  # Local Assign intermediate in body_stmts that overflows (shift = a * a; x - shift) is also rejected.
  shift_v = ir.Var("shift", Float64)
  f_min64 = _prim_fold("min", Float64)
  law_body = infer_homomorphism_ir(
    ops.prim("sub", (x64, shift_v), Float64),
    x64,
    f_min64,
    f_min64,
    Float64,
    Float64,
    body_stmts=[ir.Assign(shift_v, ops.prim("mul", (a64, a64), Float64))],
  )
  assert law_body is not None and law_body.preserves_identity is False

  # Constant overflow in Float32: 1e20 * 1e20 overflows Float32 to +inf (even though finite in Float64).
  c32 = ir.Const(1e20, Float32)
  const_over = ops.prim("sub", (x32, ops.prim("mul", (c32, c32), Float32)), Float32)
  law_c32 = infer_homomorphism_ir(const_over, x32, f_min32, f_min32, Float32, Float32)
  assert law_c32 is not None and law_c32.preserves_identity is False


def test_homomorphism_rewrite_preserves_nested_dependencies_and_errors():
  """Reduction homomorphism rewrite must retain transitive defs for kept nested reductions
  and refuse to discard nested reductions with observable errors (#887)."""
  from parakeet.transforms.algebraic_rewrites import _make_prim_fold, _push_homomorphisms
  from parakeet.transforms.lowering import lower
  from parakeet.transforms.verify import verify

  # 1. Retained nested reduction depends on local Assign(tmp, not(x)): must keep tmp in order and verify.
  x, tmp = ir.Var("x", Bool), ir.Var("tmp", Bool)
  scope = ir.Scope("outer")
  inner = _make_prim_fold("or", Bool)
  inner.value = tmp
  inner.init = ir.Const(False, Bool)
  nested = ir.IndexReduce((ops.ONE,), (ir.Var("j", ops.I),), [], [inner], ir.Scope("inner"), scope)
  outer = _make_prim_fold("and", Bool)
  outer.value = ops.prim("not", (inner.result,), Bool)
  outer.init = ir.Const(True, Bool)
  body = [ir.Assign(tmp, ops.prim("not", (x,), Bool)), nested]
  red = ir.IndexReduce((ops.ONE,), (ir.Var("i", ops.I),), body, [outer], scope, ir.Scope("fn"))
  fn_dep = ir.Function("probe_dep", [x], [red], [outer.result], red.home)
  verify(fn_dep)
  assert _push_homomorphisms(fn_dep, None)
  verify(fn_dep)
  # Ensure tmp assignment still precedes nested inside the rewritten outer reduction.
  rewritten_red = fn_dep.body[0]
  assert isinstance(rewritten_red, ir.IndexReduce)
  tmp_pos = next(i for i, st in enumerate(rewritten_red.body) if isinstance(st, ir.Assign) and st.var is tmp)
  nested_pos = next(i for i, st in enumerate(rewritten_red.body) if st is nested)
  assert tmp_pos < nested_pos

  # 2. Unused nested reduction has empty error (ValueError): must NOT discard its observable check.
  def _make_err_fn():
    xv = ir.Var("x", Bool)
    sc = ir.Scope("outer")
    inn = _make_prim_fold("max", Float64)
    inn.value = ir.Const(1.0, Float64)
    inn.empty = ir.ErrorInfo("ValueError", "empty")
    nst = ir.IndexReduce((ops.ZERO,), (ir.Var("j", ops.I),), [], [inn], ir.Scope("inner"), sc)
    out = _make_prim_fold("and", Bool)
    out.value = ops.prim("not", (xv,), Bool)
    out.init = ir.Const(True, Bool)
    rd = ir.IndexReduce((ops.ONE,), (ir.Var("i", ops.I),), [nst], [out], sc, ir.Scope("fn"))
    return ir.Function("probe_err", [xv], [rd], [out.result], rd.home)

  fn_ref = _make_err_fn()
  verify(fn_ref)
  lower(fn_ref)
  ref_checks = [s.err.fmt for s in ir.walk_stmts(fn_ref.body) if isinstance(s, ir.Check)]
  assert ref_checks == ["empty"]

  fn_opt = _make_err_fn()
  verify(fn_opt)
  assert not _push_homomorphisms(fn_opt, None)
  verify(fn_opt)
  lower(fn_opt)
  verify(fn_opt)
  opt_checks = [s.err.fmt for s in ir.walk_stmts(fn_opt.body) if isinstance(s, ir.Check)]
  assert opt_checks == ref_checks


def test_checked_homomorphism_rewrite_rejects_mutated_candidates_and_stale_epoch():
  """Mutating just the candidate initializer, result binding, operand order, nonempty guard,
  exactness mode, or AnalysisContext epoch must be rejected even with a genuine source law (#849)."""
  from dataclasses import replace

  from parakeet.transforms.algebraic_properties import _analyze_associative_fold, _infer_homomorphism_from_folds
  from parakeet.transforms.algebraic_rewrites import (
    _build_homomorphism_candidate,
    check_homomorphism_rewrite,
  )
  from parakeet.transforms.analysis_context import AnalysisContext

  x = ir.Var("x", Bool)
  n_var = ir.Var("n", ops.I)
  fold_out = _prim_fold("and", Bool)
  fold_out.value = ops.prim("not", (x,), Bool)
  fold_out.init = ir.Const(True, Bool)
  fold_in = _prim_fold("or", Bool)
  red = ir.IndexReduce((n_var,), (ir.Var("i", ops.I),), [], [fold_out], ir.Scope("r"), ir.Scope("f"))
  fn = ir.Function("checked_hom", [x, n_var], [red], [fold_out.result], red.home)
  ctx = AnalysisContext(fn)

  with ctx.activate():
    src = _analyze_associative_fold(fold_in)
    dst = _analyze_associative_fold(fold_out)
    assert src is not None and dst is not None
    y = ir.Var("y", Bool)
    f_expr = ops.prim("not", (y,), Bool)
    hom = _infer_homomorphism_from_folds(f_expr, y, src, dst, Bool, Bool)
    assert hom is not None
    cand = _build_homomorphism_candidate(
      red,
      fold_out,
      fold_in,
      f_expr,
      y,
      x,
      False,
      src[1],
      dst[1],
      hom,
      ir.Const(False, Bool),
      None,
      False,
    )
    misses_before = ctx.stats["law_cache_misses"]
    hits_before = ctx.stats["law_cache_hits"]

    # 1. Valid candidate passes with zero additional law-cache lookups.
    ok_res = check_homomorphism_rewrite(cand, fast_math=False)
    assert ok_res.ok and ok_res.status == "proven"
    assert ctx.stats["law_cache_misses"] == misses_before
    assert ctx.stats["law_cache_hits"] == hits_before

    # 2. Mutated initializer (True instead of False for 'or') -> refuted.
    bad_init_fold = replace(cand.proposed_reduce.folds[0], init=ir.Const(True, Bool))
    bad_init_red = replace(cand.proposed_reduce, folds=[bad_init_fold])
    r_init = check_homomorphism_rewrite(replace(cand, proposed_reduce=bad_init_red), fast_math=False)
    assert r_init.status == "refuted" and "initializer" in r_init.reason

    # 3. Mutated result binding (wrong target var in post-assignment) -> refuted.
    wrong_res = ir.Var("wrong_out", Bool)
    bad_post = ir.Assign(wrong_res, cand.proposed_post.value)
    r_bind = check_homomorphism_rewrite(replace(cand, proposed_post=bad_post), fast_math=False)
    assert r_bind.status == "refuted" and "result" in r_bind.reason

    # 4. Mutated combiner operand order on non-commutative associative combiner (select-second vs select-first) -> refuted.
    a1, b1, r1 = ir.Var("a1", Int64), ir.Var("b1", Int64), ir.Var("r1", Int64)
    # Non-commutative associative combiner: f(a, b) = b (right projection)
    nc_in = ir.Fold(r1, a1, a1, b1, [], b1, None, "last", None)
    a2, b2, r2 = ir.Var("a2", Int64), ir.Var("b2", Int64), ir.Var("r2", Int64)
    nc_out = ir.Fold(r2, a2, a2, b2, [], b2, None, "last", None)
    xi = ir.Var("xi", Int64)
    yi = ir.Var("yi", Int64)
    fi = ops.prim("neg", (yi,), Int64)
    nc_out.value = ops.prim("neg", (xi,), Int64)
    nc_red = ir.IndexReduce((n_var,), (ir.Var("j", ops.I),), [], [nc_out], ir.Scope("r2"), ir.Scope("f2"))
    nc_src = _analyze_associative_fold(nc_in)
    nc_dst = _analyze_associative_fold(nc_out)
    assert nc_src is not None and nc_dst is not None
    nc_hom = _infer_homomorphism_from_folds(fi, yi, nc_src, nc_dst, Int64, Int64)
    assert nc_hom is not None
    nc_cand = _build_homomorphism_candidate(
      nc_red, nc_out, nc_in, fi, yi, xi, True, nc_src[1], nc_dst[1], nc_hom, None, None, False
    )
    assert check_homomorphism_rewrite(nc_cand, fast_math=False).ok
    # Swap combiner result from b -> a (left projection instead of right projection!)
    pf = nc_cand.proposed_reduce.folds[0]
    swapped_fold = replace(pf, combined=pf.a)
    swapped_red = replace(nc_cand.proposed_reduce, folds=[swapped_fold])
    r_swap = check_homomorphism_rewrite(replace(nc_cand, proposed_reduce=swapped_red), fast_math=False)
    assert r_swap.status == "refuted" and "combiner" in r_swap.reason

    # 5. Dropped or constant-false empty-reduction guard on dynamic-shape guarded rewrite -> refuted (#889).
    cand_guarded = replace(cand, needs_nonempty_guard=True)
    r_guard = check_homomorphism_rewrite(cand_guarded, fast_math=False)
    assert r_guard.status == "refuted" and "guard" in r_guard.reason

    guarded = _build_homomorphism_candidate(
      red, fold_out, fold_in, f_expr, y, x, False, src[1], dst[1], hom, ir.Const(False, Bool), None, True
    )
    assert check_homomorphism_rewrite(guarded, fast_math=False).ok
    g_post = guarded.proposed_post
    bad_guard_val = ir.Prim("select", (ir.Const(False, Bool), *g_post.value.args[1:]), Bool)
    r_false_guard = check_homomorphism_rewrite(
      replace(guarded, proposed_post=replace(g_post, value=bad_guard_val)), fast_math=False
    )
    assert r_false_guard.status == "refuted" and "guard" in r_false_guard.reason

    # 6. Newly introduced failing Check in proposed pre or body -> refuted (#889).
    boom = ir.Check(ir.Const(False, Bool), ir.ErrorInfo("ValueError", "extra"))
    r_pre_check = check_homomorphism_rewrite(
      replace(cand, proposed_reduce=replace(cand.proposed_reduce, pre=[boom])), fast_math=False
    )
    assert r_pre_check.status == "refuted" and "pre" in r_pre_check.reason

    r_body_check = check_homomorphism_rewrite(
      replace(cand, proposed_reduce=replace(cand.proposed_reduce, body=[boom, *cand.proposed_reduce.body])),
      fast_math=False,
    )
    assert r_body_check.status == "refuted" and "body" in r_body_check.reason

    # 7. Relaxed exactness (FP_RESCALED) rejected under fast_math=False -> refuted.
    rescaled_hom = replace(hom, exactness=Exactness.FP_RESCALED)
    r_fm = check_homomorphism_rewrite(replace(cand, hom=rescaled_hom), fast_math=False)
    assert r_fm.status == "refuted" and "fast_math" in r_fm.reason

    # 8. Stale AnalysisContext mutation epoch -> unknown (never commits stale proof).
    ctx.notify_expr_changed(red)
    r_stale = check_homomorphism_rewrite(cand, fast_math=False)
    assert r_stale.status == "unknown" and "epoch" in r_stale.reason
