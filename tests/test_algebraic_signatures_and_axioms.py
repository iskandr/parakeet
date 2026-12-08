"""Tests for authoritative PRIMITIVE_AXIOMS, generalized fold/expression properties,
eliminated hardcoded allowlists, and post-specialization AlgebraicSignature."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import parakeet as par
from parakeet.ndtypes import Bool, Float32, Float64, Int8, Int64, UInt8
from parakeet.syntax import ir, ops
from parakeet.transforms import algebraic_properties, loop_lift, tiling
from parakeet.transforms.algebraic_properties import (
  PRIMITIVE_AXIOMS,
  AlgebraicSignature,
  ElementProof,
  FoldAlgebraicSummary,
  OperatorAlgebraicProfile,
  PropertyProof,
  analyze_fold_properties,
  analyze_function_algebraic_signature,
  infer_expr_monotonicity,
  infer_fold_absorbing,
  infer_fold_identity,
  is_commutative_fold,
  is_idempotent_fold,
  lookup_primitive_axiom,
)

# ---------------------------------------------------------------------------
# 1. Authoritative PRIMITIVE_AXIOMS exactness & caveats
# ---------------------------------------------------------------------------


def test_primitive_axioms_broad_coverage():
  expected_ops = {
    "add",
    "sub",
    "mul",
    "div",
    "floordiv",
    "mod",
    "pow",
    "neg",
    "abs",
    "fabs",
    "min",
    "max",
    "and",
    "or",
    "xor",
    "not",
    "bitand",
    "bitor",
    "bitxor",
    "bitnot",
    "exp",
    "exp2",
    "log",
    "log2",
    "log1p",
    "expm1",
    "sqrt",
    "tanh",
    "atan",
    "hypot",
    "logaddexp",
    "select",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
  }
  assert expected_ops <= set(PRIMITIVE_AXIOMS)


def test_primitive_axioms_int_vs_float_exactness_and_caveats():
  # int64 add: exact associativity (with modular-wraparound caveat), exact 0 identity, no absorbing
  ax_iadd = lookup_primitive_axiom("add", Int64)
  assert ax_iadd is not None
  assert ax_iadd.associative.holds and ax_iadd.associative.exactness == "exact"
  assert "modular-wraparound" in ax_iadd.associative.caveats
  assert ax_iadd.commutative.holds and ax_iadd.commutative.exactness == "exact"
  assert not ax_iadd.idempotent.holds
  assert ax_iadd.identity == ElementProof(0, "exact", (), "axiom")
  assert ax_iadd.absorbing is None

  # float64 add: float_approx associativity, exact commutativity (nan-payload), signed-zero identity
  ax_fadd = lookup_primitive_axiom("add", Float64)
  assert ax_fadd is not None
  assert ax_fadd.associative.holds and ax_fadd.associative.exactness == "float_approx"
  assert "float-rounding-order" in ax_fadd.associative.caveats
  assert "nan-propagation" in ax_fadd.associative.caveats
  assert ax_fadd.commutative.holds and ax_fadd.commutative.exactness == "exact"
  assert ax_fadd.identity is not None
  assert ax_fadd.identity.value == 0.0
  assert ax_fadd.identity.exactness == "float_approx"
  assert "signed-zero" in ax_fadd.identity.caveats
  assert ax_fadd.absorbing is None

  # fast_math upgrades float_approx -> fast_math
  ax_fadd_fm = lookup_primitive_axiom("add", Float64, fast_math=True)
  assert ax_fadd_fm is not None
  assert ax_fadd_fm.associative.exactness == "fast_math"
  assert ax_fadd_fm.identity is not None and ax_fadd_fm.identity.exactness == "fast_math"

  # int64 mul has exact absorbing 0; float64 mul has NO absorbing element (0.0 * inf = nan!)
  ax_imul = lookup_primitive_axiom("mul", Int64)
  ax_fmul = lookup_primitive_axiom("mul", Float64)
  assert ax_imul is not None and ax_fmul is not None
  assert ax_imul.identity == ElementProof(1, "exact", (), "axiom")
  assert ax_imul.absorbing == ElementProof(0, "exact", (), "axiom")
  assert ax_fmul.identity == ElementProof(1.0, "exact", (), "axiom")
  assert ax_fmul.absorbing is None
  assert "zero-times-inf-nan" in ax_fmul.caveats

  # bool and/or/xor
  ax_and = lookup_primitive_axiom("and", Bool)
  assert ax_and is not None
  assert ax_and.associative.holds and ax_and.associative.exactness == "exact"
  assert ax_and.commutative.holds and ax_and.idempotent.holds
  assert ax_and.identity == ElementProof(True, "exact", (), "axiom")
  assert ax_and.absorbing == ElementProof(False, "exact", (), "axiom")

  # bitwise signed vs unsigned all-ones
  ax_band_i64 = lookup_primitive_axiom("bitand", Int64)
  ax_band_u8 = lookup_primitive_axiom("bitand", UInt8)
  assert ax_band_i64 is not None and ax_band_i64.identity is not None and ax_band_i64.identity.value == -1
  assert ax_band_u8 is not None and ax_band_u8.identity is not None and ax_band_u8.identity.value == 255
  assert ax_band_u8.absorbing == ElementProof(0, "exact", (), "axiom")

  # float64 min/max: exact up to nan-propagation/signed-zero, +/-inf identity & absorbing
  ax_fmin = lookup_primitive_axiom("min", Float64)
  ax_fmax = lookup_primitive_axiom("max", Float64)
  assert ax_fmin is not None and ax_fmax is not None
  assert ax_fmin.associative.exactness == "exact" and ax_fmin.idempotent.exactness == "exact"
  assert "nan-propagation" in ax_fmin.associative.caveats
  assert "signed-zero" in ax_fmin.associative.caveats
  assert ax_fmin.identity is not None and math.isinf(ax_fmin.identity.value) and ax_fmin.identity.value > 0
  assert ax_fmin.identity.exactness == "float_approx" and "nan-propagation" in ax_fmin.identity.caveats
  assert ax_fmin.absorbing is not None and math.isinf(ax_fmin.absorbing.value) and ax_fmin.absorbing.value < 0
  assert ax_fmax.identity is not None and math.isinf(ax_fmax.identity.value) and ax_fmax.identity.value < 0
  assert ax_fmax.absorbing is not None and math.isinf(ax_fmax.absorbing.value) and ax_fmax.absorbing.value > 0

  # int8 INT_MIN overflow caveats on neg/abs/floordiv/mod
  for op in ("neg", "abs", "floordiv", "mod"):
    ax_i8 = lookup_primitive_axiom(op, Int8)
    assert ax_i8 is not None
    assert "signed-int-min-overflow" in ax_i8.caveats


# ---------------------------------------------------------------------------
# 2. Compositional fold & expression property inference
# ---------------------------------------------------------------------------


def _make_por_fold(tp):
  """Build a Fold for custom combiner ``a + b + a * b``."""
  a, b, r, v = ir.Var("a", tp), ir.Var("b", tp), ir.Var("r", tp), ir.Var("v", tp)
  t1 = ir.Var("t1", tp)
  t2 = ir.Var("t2", tp)
  t3 = ir.Var("t3", tp)
  combine = [
    ir.Assign(t1, ops.prim("add", (a, b), tp)),
    ir.Assign(t2, ops.prim("mul", (a, b), tp)),
    ir.Assign(t3, ops.prim("add", (t1, t2), tp)),
  ]
  return ir.Fold(r, v, a, b, combine, t3, init=None, op="structured")


def test_fold_property_helpers_general_combiners():
  f_int = _make_por_fold(Int64)
  s_int = analyze_fold_properties(f_int)
  assert isinstance(s_int, FoldAlgebraicSummary)
  assert s_int.associative.holds and s_int.associative.exactness == "exact"
  assert s_int.commutative.holds and not s_int.idempotent.holds
  assert s_int.monoid_kind == "commutative_monoid"
  assert s_int.identity is not None and s_int.identity.value == 0 and s_int.identity.exactness == "exact"
  assert s_int.absorbing is not None and s_int.absorbing.value == -1 and s_int.absorbing.exactness == "exact"
  assert is_commutative_fold(f_int)
  assert not is_idempotent_fold(f_int)
  assert infer_fold_identity(f_int) == s_int.identity
  assert infer_fold_absorbing(f_int) == s_int.absorbing

  # Float64 version: absorbing -1.0 is qualified as float_approx with inf/nan caveats (never exact!)
  f_flt = _make_por_fold(Float64)
  s_flt = analyze_fold_properties(f_flt)
  assert s_flt.associative.holds and s_flt.associative.exactness == "float_approx"
  assert s_flt.identity is not None and s_flt.identity.value == 0.0
  assert s_flt.absorbing is not None and s_flt.absorbing.value == -1.0
  assert s_flt.absorbing.exactness == "float_approx"
  assert "inf-cancellation" in s_flt.absorbing.caveats or "nan-propagation" in s_flt.absorbing.caveats

  # Primitive float64 mul fold: NO absorbing element
  a, b, r, v = ir.Var("a", Float64), ir.Var("b", Float64), ir.Var("r", Float64), ir.Var("v", Float64)
  f_fmul = ir.Fold(r, v, a, b, [], ops.prim("mul", (a, b), Float64), init=None, op="mul")
  assert infer_fold_absorbing(f_fmul) is None

  # Primitive min fold: idempotent
  f_min = ir.Fold(r, v, a, b, [], ops.prim("min", (a, b), Float64), init=None, op="min")
  assert is_idempotent_fold(f_min) and is_commutative_fold(f_min)


def test_compositional_monotonicity_inference():
  x = ir.Var("x", Float64)
  xi8 = ir.Var("xi8", Int8)

  m_lin = infer_expr_monotonicity(ops.prim("mul", (ir.Const(2.0, Float64), x), Float64), x.uid)
  assert m_lin.holds and m_lin.detail == "nondecreasing"
  assert "nan-propagation" in m_lin.caveats

  m_neg_lin = infer_expr_monotonicity(ops.prim("mul", (ir.Const(-3.0, Float64), x), Float64), x.uid)
  assert m_neg_lin.holds and m_neg_lin.detail == "nonincreasing"

  m_exp = infer_expr_monotonicity(ops.prim("exp", (x,), Float64), x.uid)
  assert m_exp.holds and m_exp.detail == "nondecreasing"

  m_log = infer_expr_monotonicity(ops.prim("log", (x,), Float64), x.uid)
  assert m_log.holds and m_log.detail == "nondecreasing"
  assert "domain-restriction" in m_log.caveats

  m_sq = infer_expr_monotonicity(ops.prim("mul", (x, x), Float64), x.uid)
  assert not m_sq.holds and m_sq.detail == "unknown"

  # On proven nonneg x, x * x IS nondecreasing!
  m_sq_nn = infer_expr_monotonicity(ops.prim("mul", (x, x), Float64), x.uid, var_signs={x.uid: "nonneg"})
  assert m_sq_nn.holds and m_sq_nn.detail == "nondecreasing"

  m_abs = infer_expr_monotonicity(ops.prim("abs", (x,), Float64), x.uid)
  assert not m_abs.holds and m_abs.detail == "unknown"

  m_neg_i8 = infer_expr_monotonicity(ops.prim("neg", (xi8,), Int8), xi8.uid)
  assert m_neg_i8.holds and m_neg_i8.detail == "nonincreasing"
  assert "signed-int-min-overflow" in m_neg_i8.caveats


# ---------------------------------------------------------------------------
# 3. Post-specialization AlgebraicSignature (scalar, structured, unary, array)
# ---------------------------------------------------------------------------


def _add(a, b):
  return a + b


def _por(a, b):
  return a + b + a * b


def _sub(a, b):
  return a - b


def _min_op(a, b):
  return np.minimum(a, b)


def _max_if(a, b):
  return a if a >= b else b


def _logaddexp_op(a, b):
  return np.logaddexp(a, b)


def _argmax_pair(a, b):
  if np.isnan(a[0]) or (not np.isnan(b[0]) and a[0] >= b[0]):
    return a
  return b


def _online_lse_pair(a, b):
  m = np.maximum(a[0], b[0])
  return (m, a[1] * np.exp(a[0] - m) + b[1] * np.exp(b[0] - m))


def _welford_combine(a, b):
  na, ma, m2a = a
  nb, mb, m2b = b
  n = na + nb
  if n == 0.0:
    return (0.0, 0.0, 0.0)
  delta = mb - ma
  m = ma + delta * (nb / n)
  m2 = m2a + m2b + delta * delta * (na * nb / n)
  return (n, m, m2)


def _welford_fold_kernel(x):
  return par.fold(lambda v: (1.0, v, 0.0), _welford_combine, x)


def _scale2(x):
  return 2.0 * x


def _exp_unary(x):
  return np.exp(x)


def _square_unary(x):
  return x * x


def _sum_kernel(x):
  return np.sum(x)


def _custom_reduce_kernel(x):
  return par.reduce(lambda a, b: a + b + a * b, x)


def _custom_scatter_kernel(idx, vals):
  return par.scatter_reduce(8, idx, vals, op=lambda a, b: a + b + a * b)


def test_algebraic_signature_scalar_combiners():
  # int64 add vs float64 add
  s_iadd = par.algebraic_signature(_add, np.int64(1), np.int64(2))
  assert isinstance(s_iadd, AlgebraicSignature)
  assert s_iadd.kind == "binary_combiner"
  assert s_iadd.monoid_kind == "commutative_monoid"
  assert s_iadd.pure and not s_iadd.mutates_inputs
  assert s_iadd.associative is not None and s_iadd.associative.holds and s_iadd.associative.exactness == "exact"
  assert s_iadd.identity is not None and s_iadd.identity.value == 0 and s_iadd.identity.exactness == "exact"
  assert s_iadd.absorbing is None

  s_fadd = par.algebraic_signature(_add, 1.0, 2.0)
  assert s_fadd.monoid_kind == "commutative_monoid"
  assert s_fadd.associative is not None and s_fadd.associative.exactness == "float_approx"
  assert "float-rounding-order" in s_fadd.associative.caveats
  assert s_fadd.identity is not None and s_fadd.identity.value == 0.0 and "signed-zero" in s_fadd.identity.caveats

  # Custom polynomial combiner a + b + a * b
  s_por_i = par.algebraic_signature(_por, np.int64(1), np.int64(2))
  assert s_por_i.monoid_kind == "commutative_monoid"
  assert s_por_i.associative is not None and s_por_i.associative.holds
  assert s_por_i.commutative is not None and s_por_i.commutative.holds
  assert s_por_i.identity is not None and s_por_i.identity.value == 0
  assert s_por_i.absorbing is not None and s_por_i.absorbing.value == -1 and s_por_i.absorbing.exactness == "exact"

  s_por_f = par.algebraic_signature(_por, 1.0, 2.0)
  assert s_por_f.monoid_kind == "commutative_monoid"
  assert s_por_f.identity is not None and s_por_f.identity.value == 0.0
  assert s_por_f.absorbing is not None and s_por_f.absorbing.value == -1.0
  assert s_por_f.absorbing.exactness == "float_approx"

  # Non-associative a - b with concrete counterexample
  s_sub = par.algebraic_signature(_sub, 1.0, 2.0)
  assert s_sub.monoid_kind == "non_associative"
  assert s_sub.associative is not None and not s_sub.associative.holds
  assert s_sub.commutative is not None and not s_sub.commutative.holds
  assert s_sub.counterexample is not None
  assert "left" in s_sub.counterexample and "right" in s_sub.counterexample
  assert "counterexample:" in str(s_sub)

  # min(a, b) -> semilattice
  s_min = par.algebraic_signature(_min_op, 1.0, 2.0)
  assert s_min.monoid_kind == "semilattice"
  assert s_min.idempotent is not None and s_min.idempotent.holds
  assert s_min.identity is not None and math.isinf(s_min.identity.value) and s_min.identity.value > 0
  assert s_min.absorbing is not None and math.isinf(s_min.absorbing.value) and s_min.absorbing.value < 0

  # a if a >= b else b -> exact semilattice on integers, non-associative on floats (NaN breaks regrouping)
  s_maxif_i = par.algebraic_signature(_max_if, np.int64(1), np.int64(2))
  assert s_maxif_i.monoid_kind == "semilattice"
  assert s_maxif_i.associative is not None and s_maxif_i.associative.holds
  assert s_maxif_i.commutative is not None and s_maxif_i.commutative.holds
  assert s_maxif_i.idempotent is not None and s_maxif_i.idempotent.holds

  s_maxif_f = par.algebraic_signature(_max_if, 1.0, 2.0)
  assert s_maxif_f.monoid_kind == "non_associative"
  assert s_maxif_f.associative is not None and not s_maxif_f.associative.holds

  # logaddexp
  s_lae = par.algebraic_signature(_logaddexp_op, 1.0, 2.0)
  assert s_lae.monoid_kind == "commutative_monoid"
  assert s_lae.identity is not None and math.isinf(s_lae.identity.value) and s_lae.identity.value < 0
  assert s_lae.absorbing is not None and math.isinf(s_lae.absorbing.value) and s_lae.absorbing.value > 0


def test_algebraic_signature_structured_combiners():
  # Coupled (score, idx) argmax: associative, non-commutative tie-break, idempotent
  s_arg = par.algebraic_signature(_argmax_pair, (1.0, np.int64(0)), (2.0, np.int64(1)))
  assert s_arg.kind == "binary_combiner"
  assert s_arg.associative is not None and s_arg.associative.holds
  assert s_arg.commutative is not None and not s_arg.commutative.holds
  assert s_arg.idempotent is not None and s_arg.idempotent.holds

  # Online LSE (m, l)
  s_lse = par.algebraic_signature(_online_lse_pair, (1.0, 1.0), (2.0, 1.0))
  assert s_lse.kind == "binary_combiner"
  assert s_lse.associative is not None and s_lse.associative.holds
  assert s_lse.commutative is not None and s_lse.commutative.holds

  # Welford (n, mean, m2):
  # Standalone unconstrained signed n soundly reports non_associative with counterexample,
  # while inside par.fold with n=1.0 > 0 it certifies commutative_monoid with identity (0, 0, 0)!
  s_wf_raw = par.algebraic_signature(_welford_combine, (1.0, 2.0, 0.5), (2.0, 3.0, 1.0))
  assert s_wf_raw.monoid_kind == "non_associative"
  assert s_wf_raw.counterexample is not None

  s_wf_fold = par.algebraic_signature(_welford_fold_kernel, np.ones(16, dtype=np.float64))
  assert s_wf_fold.kind == "array_kernel"
  assert len(s_wf_fold.operators) >= 1
  wf_op = s_wf_fold.operators[0]
  assert wf_op.associative.holds and wf_op.commutative.holds
  assert wf_op.monoid_kind == "commutative_monoid"
  assert wf_op.identity is not None and wf_op.identity.value == (0.0, 0.0, 0.0)


def test_algebraic_signature_unary_functions():
  # 2 * x: additive homomorphism + nondecreasing
  s_lin = par.algebraic_signature(_scale2, 1.5)
  assert s_lin.kind == "unary_scalar" and s_lin.pure
  assert s_lin.monotonicity is not None and s_lin.monotonicity.holds and s_lin.monotonicity.detail == "nondecreasing"
  hom_pairs = {(h.in_op, h.out_op) for h in s_lin.homomorphisms}
  assert ("add", "add") in hom_pairs

  # exp(x): positive sign + nondecreasing + (add) -> (mul) homomorphism
  s_exp = par.algebraic_signature(_exp_unary, 1.5)
  assert s_exp.kind == "unary_scalar" and s_exp.pure
  assert s_exp.sign == "positive"
  assert s_exp.sign_proof is not None and "float-underflow" in s_exp.sign_proof.caveats
  assert s_exp.monotonicity is not None and s_exp.monotonicity.holds and s_exp.monotonicity.detail == "nondecreasing"
  exp_homs = {(h.in_op, h.out_op) for h in s_exp.homomorphisms}
  assert ("add", "mul") in exp_homs

  # x * x: nonneg sign, non-monotonic, (mul) -> (mul) homomorphism
  s_sq = par.algebraic_signature(_square_unary, 1.5)
  assert s_sq.kind == "unary_scalar" and s_sq.pure
  assert s_sq.sign == "nonneg"
  assert s_sq.monotonicity is not None and not s_sq.monotonicity.holds and s_sq.monotonicity.detail == "unknown"
  sq_homs = {(h.in_op, h.out_op) for h in s_sq.homomorphisms}
  assert ("mul", "mul") in sq_homs


def test_algebraic_signature_array_kernels_and_specialization_caching():
  x = np.linspace(0.1, 0.5, 16, dtype=np.float64)
  idx = np.array([0, 1, 0, 2, 1, 3, 2, 0], dtype=np.int64)
  vals = np.linspace(0.1, 0.8, 8, dtype=np.float64)

  # np.sum
  s_sum = par.algebraic_signature(_sum_kernel, x)
  assert s_sum.kind == "array_kernel" and s_sum.pure
  assert len(s_sum.operators) == 1
  op_sum = s_sum.operators[0]
  assert isinstance(op_sum, OperatorAlgebraicProfile)
  assert op_sum.op_kind == "IndexReduce" and op_sum.op_name == "add"
  assert op_sum.associative.holds and op_sum.associative.exactness == "float_approx"
  assert op_sum.identity is not None and op_sum.identity.value == 0.0

  # Custom par.reduce via both par.algebraic_signature and compiled Specialization.algebraic_signature
  s_red = par.algebraic_signature(_custom_reduce_kernel, x)
  assert s_red.kind == "array_kernel" and len(s_red.operators) == 1
  assert s_red.operators[0].associative.holds and s_red.operators[0].commutative.holds
  assert s_red.operators[0].identity is not None and s_red.operators[0].identity.value == 0.0
  assert s_red.operators[0].absorbing is not None and s_red.operators[0].absorbing.value == -1.0

  spec_red = par.specialize(_custom_reduce_kernel, (x,))
  s_spec = spec_red.algebraic_signature
  assert s_spec is spec_red.algebraic_signature  # cached on Specialization
  assert par.algebraic_signature(spec_red) is s_spec
  assert s_spec.kind == "array_kernel" and len(s_spec.operators) == 1
  assert s_spec.operators[0].associative.holds and s_spec.operators[0].commutative.holds
  assert s_spec.operators[0].absorbing is not None and s_spec.operators[0].absorbing.value == -1.0

  # Custom par.scatter_reduce
  s_scat = par.algebraic_signature(_custom_scatter_kernel, idx, vals)
  assert s_scat.kind == "array_kernel" and len(s_scat.operators) == 1
  assert s_scat.operators[0].op_kind == "IndexScatter"
  assert s_scat.operators[0].associative.holds and s_scat.operators[0].commutative.holds
  assert s_scat.operators[0].absorbing is not None and s_scat.operators[0].absorbing.value == -1.0

  # Scan operator (IndexScan) via compiled Specialization.algebraic_signature
  @par.jit
  def scan_kernel(arr):
    return par.scan(lambda a, b: a + b + a * b, arr)

  spec_scan = scan_kernel.specialize(x)
  s_scan = spec_scan.algebraic_signature
  assert s_scan.kind == "array_kernel"
  assert any(op.op_kind == "IndexScan" and op.associative.holds for op in s_scan.operators)

  # Formatting & JSON-serializable to_dict()
  formatted = str(s_spec)
  assert "_custom_reduce_kernel :" in formatted
  assert "IndexReduce" in formatted
  payload = json.dumps(s_spec.to_dict())
  assert "commutative_monoid" in payload


# ---------------------------------------------------------------------------
# 4. Eliminated hardcoded allowlists & custom-fold tiling/interchange & scatter
# ---------------------------------------------------------------------------


def test_hardcoded_allowlists_eliminated():
  assert not hasattr(tiling, "COMMUTATIVE_OPS")
  assert not hasattr(tiling, "SAFE_IDENTITY_OPS")
  assert not hasattr(loop_lift, "_SCATTER_OPS")
  assert not hasattr(algebraic_properties, "_IMPURE_RTCALLS")


def test_custom_commutative_fold_tiling_and_interchange():
  @par.jit(tiling=True)
  def col_por_tiled(mat):
    return par.reduce(lambda a, b: a + b + a * b, mat, axis=0)

  @par.jit(tiling=False)
  def col_por_untiled(mat):
    return par.reduce(lambda a, b: a + b + a * b, mat, axis=0)

  rng = np.random.default_rng(42)
  mat = rng.uniform(-0.05, 0.05, size=(64, 128)).astype(np.float64)

  # Reference: prod_i (1 + mat[i, j]) - 1
  ref = np.prod(1.0 + mat, axis=0) - 1.0
  out_tiled = col_por_tiled(mat)
  out_untiled = col_por_untiled(mat)
  np.testing.assert_allclose(out_tiled, ref, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(out_tiled, out_untiled, rtol=1e-12, atol=1e-12)

  # Verify reduction interchange actually matches the custom fold (zero hardcoded COMMUTATIVE_OPS!)
  from parakeet.transforms.algebraic_properties import _elaborate_no_jit

  elab, _, _ = _elaborate_no_jit(col_por_tiled.__parakeet_fn__, (mat,), {})
  imaps = [st for st in ir.walk_stmts(elab.function.body) if isinstance(st, ir.IndexMap)]
  matched_shapes = [(im, tiling.match(im, {}, min_rank=1)) for im in imaps]
  assert any(m is not None and tiling.should_interchange(im, m, {}) for im, m in matched_shapes)

  spec_tiled = col_por_tiled.specialize(mat)
  assert spec_tiled.algebraic_signature.operators
  assert spec_tiled.algebraic_signature.operators[0].associative.holds
  assert spec_tiled.algebraic_signature.operators[0].commutative.holds


def test_loop_lift_custom_associative_scatter():
  @par.jit
  def custom_rmw_scatter(idx, vals, n):
    out = np.zeros(n, dtype=np.float64)
    for i in range(len(idx)):
      k = idx[i]
      v = vals[i]
      out[k] = out[k] + v + out[k] * v
    return out

  idx = np.array([0, 2, 0, 1, 2, 0, 3, 1], dtype=np.int64)
  vals = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.25, 0.15, 0.05], dtype=np.float64)
  ref = np.zeros(4, dtype=np.float64)
  for k, v in zip(idx, vals, strict=True):
    ref[k] = ref[k] + v + ref[k] * v

  got = custom_rmw_scatter(idx, vals, 4)
  np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
  spec = custom_rmw_scatter.specialize(idx, vals, 4)
  assert any(op.op_kind == "IndexScatter" and op.associative.holds for op in spec.algebraic_signature.operators)


def test_scalar_combiner_compiled_specialization_signature():
  @par.jit
  def compiled_por(a, b):
    return a + b + a * b

  spec = compiled_por.specialize(np.int64(3), np.int64(4))
  sig = spec.algebraic_signature
  assert sig.kind == "binary_combiner"
  assert sig.monoid_kind == "commutative_monoid"
  assert sig.associative is not None and sig.associative.exactness == "exact"
  assert sig.identity is not None and sig.identity.value == 0
  assert sig.absorbing is not None and sig.absorbing.value == -1
  assert compiled_por(np.int64(3), np.int64(4)) == 19


# ---------------------------------------------------------------------------
# 5. Control-flow soundness & impure runtime-call effect tracking
# ---------------------------------------------------------------------------


def _absolute_branch(x):
  if x < 0:
    y = -x
  else:
    y = x
  return y


def _repeated_square_loop(x):
  for i in range(4):
    x = x * x
  return x


def _while_reassign_param(x):
  i = 0
  while i < 3:
    x = -x
    i = i + 1
  return x


def _straight_line_reassign_sq(x):
  x = x * x
  return x


def _straight_line_reassign_neg(x):
  x = x + 1.0
  x = -x
  return x


def _general_scalar_loop_mut(x, n):
  z = np.exp(x)
  for i in range(n):
    z = z - 10.0
  return z


def _add_one_unary(x):
  return x + 1.0


def _const_five_unary(x):
  return 5.0


def _draw_scalar(x):
  return x + np.random.random()


def _draw_array(x):
  return x + np.random.random(x.shape)


def test_algebraic_signature_control_flow_soundness():
  # Branching absolute(x): must NOT falsely report constant / nondecreasing / nonincreasing
  for sig in (
    par.algebraic_signature(_absolute_branch, 1.0),
    par.jit(_absolute_branch).specialize(1.0).algebraic_signature,
  ):
    assert sig.kind == "unary_scalar" and sig.pure
    assert sig.monotonicity is not None
    assert not sig.monotonicity.holds
    assert sig.monotonicity.detail == "unknown"

  # Loop parameter reassignment repeated_square(x): must NOT report nondecreasing / constant
  for sig in (
    par.algebraic_signature(_repeated_square_loop, 1.0),
    par.jit(_repeated_square_loop).specialize(1.0).algebraic_signature,
  ):
    assert sig.kind == "unary_scalar" and sig.pure
    assert sig.monotonicity is not None
    assert not sig.monotonicity.holds
    assert sig.monotonicity.detail == "unknown"

  # While-loop parameter reassignment: must NOT report nondecreasing / constant
  for sig in (
    par.algebraic_signature(_while_reassign_param, 1.0),
    par.jit(_while_reassign_param).specialize(1.0).algebraic_signature,
  ):
    assert sig.kind == "unary_scalar" and sig.pure
    assert sig.monotonicity is not None
    assert not sig.monotonicity.holds
    assert sig.monotonicity.detail == "unknown"

  # Straight-line parameter reassignments track the updated value, not the entry param
  for sig in (
    par.algebraic_signature(_straight_line_reassign_sq, 1.0),
    par.jit(_straight_line_reassign_sq).specialize(1.0).algebraic_signature,
  ):
    assert sig.kind == "unary_scalar" and sig.pure
    assert sig.sign == "nonneg"
    assert sig.monotonicity is not None and not sig.monotonicity.holds and sig.monotonicity.detail == "unknown"

  for sig in (
    par.algebraic_signature(_straight_line_reassign_neg, 1.0),
    par.jit(_straight_line_reassign_neg).specialize(1.0).algebraic_signature,
  ):
    assert sig.kind == "unary_scalar" and sig.pure
    assert sig.monotonicity is not None and sig.monotonicity.holds and sig.monotonicity.detail == "nonincreasing"

  # Lambda x * x is never monotonic on all reals
  s_sq_lam = par.algebraic_signature(lambda x: x * x, 1.0)
  assert s_sq_lam.monotonicity is not None and not s_sq_lam.monotonicity.holds
  assert s_sq_lam.monotonicity.detail == "unknown"

  # Multi-param general scalar with loop mutation must NOT keep stale positive sign
  for sig in (
    par.algebraic_signature(_general_scalar_loop_mut, 1.0, np.int64(4)),
    par.jit(_general_scalar_loop_mut).specialize(1.0, np.int64(4)).algebraic_signature,
  ):
    assert sig.kind == "scalar_function" and sig.pure
    assert sig.sign is None
    assert sig.sign_proof is not None and not sig.sign_proof.holds and sig.sign_proof.detail == "unknown"


def test_infer_expr_monotonicity_unresolved_var_soundness():
  x = ir.Var("x", Float64)
  y = ir.Var("y", Float64)
  c = ir.Var("c", Float64)

  # Unresolved local Var (not in body_defs and not in const_var_uids) -> unknown, NEVER constant!
  m_unres = infer_expr_monotonicity(y, x.uid)
  assert not m_unres.holds and m_unres.detail == "unknown"

  # Cyclic definition -> unknown, NEVER constant!
  m_cyc = infer_expr_monotonicity(y, x.uid, body_defs={y.uid: y})
  assert not m_cyc.holds and m_cyc.detail == "unknown"

  # Distinct certified-invariant parameter IS constant w.r.t. x
  m_inv = infer_expr_monotonicity(c, x.uid, const_var_uids={c.uid})
  assert m_inv.holds and m_inv.detail == "constant"
  m_add_inv = infer_expr_monotonicity(ops.prim("add", (x, c), Float64), x.uid, const_var_uids={c.uid})
  assert m_add_inv.holds and m_add_inv.detail == "nondecreasing"


def test_algebraic_signature_impure_rtcalls_and_rng():
  # Scalar RNG draw: pure=False via both par.algebraic_signature and compiled Specialization
  for sig in (
    par.algebraic_signature(_draw_scalar, 1.0),
    par.jit(_draw_scalar).specialize(1.0).algebraic_signature,
  ):
    assert sig.kind == "unary_scalar"
    assert sig.pure is False
    assert "impure-runtime-call" in sig.caveats
    assert sig.monotonicity is not None and not sig.monotonicity.holds and sig.monotonicity.detail == "unknown"
    assert sig.homomorphisms == ()

  # Array RNG draw: pure=False via both par.algebraic_signature and compiled Specialization
  arr = np.ones(8, dtype=np.float64)
  for sig in (
    par.algebraic_signature(_draw_array, arr),
    par.jit(_draw_array).specialize(arr).algebraic_signature,
  ):
    assert sig.kind == "array_kernel"
    assert sig.pure is False
    assert "impure-runtime-call" in sig.caveats

  # Arbitrary impure RtCall (any name, pure=False) inside a nested subfunction called via CallSub
  sub_in = ir.Var("sx", Float64)
  sub_out = ir.Var("sy", Float64)
  sub_fn = ir.Function(
    name="impure_sub",
    params=[sub_in],
    body=[ir.Assign(sub_out, ir.RtCall("arbitrary_stateful_rtcall", (sub_in,), Float64, pure=False))],
    results=[sub_out],
    scope=ir.Scope("sub"),
  )
  top_in = ir.Var("x", Float64)
  top_out = ir.Var("y", Float64)
  top_fn = ir.Function(
    name="calls_impure_sub",
    params=[top_in],
    body=[ir.CallSub(0, (top_in,), (top_out,))],
    results=[top_out],
    scope=ir.Scope("top"),
    subfunctions=[sub_fn],
  )
  sig_sub = analyze_function_algebraic_signature(top_fn)
  assert sig_sub.pure is False
  assert "impure-runtime-call" in sig_sub.caveats
  assert (
    sig_sub.monotonicity is not None and not sig_sub.monotonicity.holds and sig_sub.monotonicity.detail == "unknown"
  )


def test_algebraic_signature_pure_straight_line_sanity():
  # Positive sanity checks via both par.algebraic_signature and compiled Specialization
  for sig in (
    par.algebraic_signature(_exp_unary, 1.0),
    par.jit(_exp_unary).specialize(1.0).algebraic_signature,
  ):
    assert sig.pure is True
    assert sig.sign == "positive"
    assert sig.monotonicity is not None and sig.monotonicity.holds and sig.monotonicity.detail == "nondecreasing"

  for sig in (
    par.algebraic_signature(_add_one_unary, 1.0),
    par.jit(_add_one_unary).specialize(1.0).algebraic_signature,
  ):
    assert sig.pure is True
    assert sig.monotonicity is not None and sig.monotonicity.holds and sig.monotonicity.detail == "nondecreasing"

  for sig in (
    par.algebraic_signature(_const_five_unary, 1.0),
    par.jit(_const_five_unary).specialize(1.0).algebraic_signature,
    par.algebraic_signature(lambda x: 5.0, 1.0),
  ):
    assert sig.pure is True
    assert sig.sign == "positive"
    assert sig.monotonicity is not None and sig.monotonicity.holds and sig.monotonicity.detail == "constant"

  # Pure array reduction remains pure=True even after lowering synthesizes num_chunks
  arr = np.ones(16, dtype=np.float64)
  assert par.algebraic_signature(_sum_kernel, arr).pure is True
  assert par.jit(_sum_kernel).specialize(arr).algebraic_signature.pure is True
