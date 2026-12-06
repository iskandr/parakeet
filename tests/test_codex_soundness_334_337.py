"""Regression tests for Codex soundness issues #334, #335, #336, and #337.

- #334: Never infer ``positive_vars`` solely from a division guard inside a combiner
  when input domains are unconstrained; require proven producer sign facts (``positive_fields``
  / ``nonneg_fields``) to parallelize guarded Welford / FlashAttention / weighted-mean folds.
- #335: ``_is_online_lse_fold`` must verify all ``-inf`` sentinel boundary worlds instead of
  blindly stripping ``x == -inf`` guards, so live user sentinel branches fall back to general AD.
- #336: Infer and verify combiner identities in the exact payload dtype (rejecting non-dyadic
  float identities like ``1/41`` in ``Float32``, and solving exact modular wraparound identities
  modulo ``2**bits`` for fixed-width integer dtypes like ``UInt8`` / ``UInt64``).
- #337: Guard filtered ``ssa.Reduce`` body and combiner execution inside ``ssa.If(where, ...)``
  in pullback paths so skipped elements never execute ``ssa.Check`` or body loads.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

import parakeet as par
from parakeet import ssa
from parakeet.ndtypes import Float16, Float32, Float64, Int8, Int64, UInt8, UInt16, UInt32, UInt64
from parakeet.ssa.autodiff import _is_online_lse_fold, make_online_lse_fold, ssa_vjp
from parakeet.ssa.verify import verify_ssa
from parakeet.syntax import ir, ops
from parakeet.transforms.algebraic_properties import analyze_combiner_ir


# ---------------------------------------------------------------------------
# Issue #334: Weighted-mean combiner with negative weights & producer domain proofs
# ---------------------------------------------------------------------------


def _weighted_mean_merge(a, b):
  w = a[0] + b[0]
  mean = (a[0] * a[1] + b[0] * b[1]) / w if w > 0.0 else 0.0
  return w, mean


@dataclass
class _Welford334:
  n: float
  mean: float
  m2: float


def _welford_merge_334(a: _Welford334, b: _Welford334) -> _Welford334:
  n = a.n + b.n
  delta = b.mean - a.mean
  mean = a.mean + delta * (b.n / n) if n > 0.0 else 0.0
  m2 = a.m2 + b.m2 + delta * delta * a.n * b.n / n if n > 0.0 else 0.0
  return _Welford334(n, mean, m2)


def test_334_weighted_mean_negative_weights_rejected_and_ordered_scan():
  # Exact 3-element counterexample proving non-associativity on signed weights
  a, b, c = (-2.0, 1.0), (1.0, 4.0), (2.0, 3.0)
  assert _weighted_mean_merge(_weighted_mean_merge(a, b), c) == (1.0, 6.0)
  assert _weighted_mean_merge(a, _weighted_mean_merge(b, c)) == (1.0, 8.0)

  summary = par.inspect_algebraic_properties(_weighted_mean_merge, a, b)
  assert not summary.is_associative
  assert summary.combiner_laws[0].counterexample is not None

  @par.jit
  def scan_weighted_mean(w, x):
    return par.scan(_weighted_mean_merge, (w, x))

  # 129-element multicore scan with negative weights must stay sequential & match exact left-fold
  w = np.full(129, 1.0, dtype=np.float64)
  x = np.linspace(0.1, 1.5, 129, dtype=np.float64)
  w[0] = -2.0
  w[1] = 1.0
  w[2] = 2.0
  w[64] = -5.0
  w[65] = 2.0
  w[66] = 4.0

  ref_w = np.empty_like(w)
  ref_m = np.empty_like(x)
  acc = (float(w[0]), float(x[0]))
  ref_w[0], ref_m[0] = acc
  for i in range(1, len(w)):
    acc = _weighted_mean_merge(acc, (float(w[i]), float(x[i])))
    ref_w[i], ref_m[i] = acc

  with par.options(backend="multicore"):
    spec = scan_weighted_mean.specialize(w, x)
    assert "parallel scan" not in spec.operators
    assert "parallel[" not in spec.ir
    got_w, got_m = scan_weighted_mean(w, x)

  np.testing.assert_allclose(got_w, ref_w, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(got_m, ref_m, rtol=1e-12, atol=1e-12)


def test_334_producer_proven_nonneg_and_positive_domains_and_cache_isolation():
  # 1. Producer-proven nonnegative weights (abs(w) >= 0) allow parallel weighted-mean scan,
  #    while unconstrained weights stay sequential, AND law cache never leaks across domains!
  @par.jit
  def scan_abs_weights(w, x):
    return par.scan(_weighted_mean_merge, (np.abs(w), x))

  @par.jit
  def scan_raw_weights(w, x):
    return par.scan(_weighted_mean_merge, (w, x))

  @par.jit
  def fold_welford_pos(x):
    return par.fold(lambda v: _Welford334(1.0, v, 0.0), _welford_merge_334, x)

  @par.jit
  def scan_welford_pos(x):
    return par.scan(_welford_merge_334, x, map=lambda v: _Welford334(1.0, v, 0.0))

  rng = np.random.default_rng(334)
  w = rng.normal(size=256).astype(np.float64)
  x = rng.normal(size=256).astype(np.float64)

  with par.options(backend="multicore"):
    # Compile positive/nonneg paths FIRST, then unconstrained path to verify cache isolation!
    spec_abs = scan_abs_weights.specialize(w, x)
    spec_wf = fold_welford_pos.specialize(x)
    spec_ws = scan_welford_pos.specialize(x)
    spec_raw = scan_raw_weights.specialize(w, x)
    assert "parallel scan" in spec_abs.operators and "parallel[" in spec_abs.ir
    assert "parallel reduce" in spec_wf.operators and "parallel[" in spec_wf.ir
    assert "parallel scan" in spec_ws.operators and "parallel[" in spec_ws.ir
    assert "parallel scan" not in spec_raw.operators and "parallel[" not in spec_raw.ir

    aw_w, aw_m = scan_abs_weights(w, x)
    aw_ref = np.cumsum(np.abs(w) * x) / np.cumsum(np.abs(w))
    np.testing.assert_allclose(aw_w, np.cumsum(np.abs(w)), rtol=1e-12)
    np.testing.assert_allclose(aw_m, aw_ref, rtol=1e-11)

    wf = fold_welford_pos(x)
    np.testing.assert_allclose(wf.mean, np.mean(x), rtol=1e-12)
    np.testing.assert_allclose(wf.m2 / wf.n, np.var(x), rtol=1e-11)

  # 2. Verify nonneg_fields (allows n == 0 with arbitrary m2) soundly rejects Welford
  #    (a=(0,0,0), b=(0,1,5), c=(1,3,0) has lhs.m2=0 != rhs.m2=5), whereas positive_fields accepts it!
  from parakeet.transforms.algebraic_properties import _elaborate_no_jit

  el_w, _, _ = _elaborate_no_jit(_welford_merge_334, (_Welford334(1.0, 2.0, 0.5), _Welford334(2.0, 3.0, 1.0)), {})
  fn_w = el_w.function
  body_w = [st for st in fn_w.body if not isinstance(st, (ir.ReleaseScope, ir.Comment, ir.Incref, ir.Release))]
  lv, rv, outs = list(fn_w.params[:3]), list(fn_w.params[3:]), list(fn_w.results)

  assert not analyze_combiner_ir(body_w, lv, rv, outs)[0].associative
  assert not analyze_combiner_ir(body_w, lv, rv, outs, nonneg_fields={0})[0].associative
  law_pos = analyze_combiner_ir(body_w, lv, rv, outs, positive_fields={0})[0]
  assert law_pos.associative and law_pos.commutative and law_pos.identity == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Issue #335: Fold AD must not drop a live -inf sentinel branch
# ---------------------------------------------------------------------------


def test_335_fold_ad_preserves_live_neginf_sentinel_branch():
  @par.jit
  def f_left_sentinel(w):
    def merge(a, b):
      m = np.maximum(a[0], b[0])
      v = a[1] * np.exp(a[0] - m) + b[1] * np.exp(b[0] - m)
      return m, np.where(a[0] == -np.inf, 2.0 * b[1], v)

    return par.fold(lambda v, i: (np.where(i == 0, -np.inf, 0.0), v), merge, w, indexed=True)[1]

  @par.jit
  def f_right_sentinel(w):
    def merge(a, b):
      m = np.maximum(a[0], b[0])
      v = a[1] * np.exp(a[0] - m) + b[1] * np.exp(b[0] - m)
      return m, np.where(b[0] == -np.inf, 3.0 * a[1], v)

    return par.fold(lambda v, i: (np.where(i == 1, -np.inf, 0.0), v), merge, w, indexed=True)[1]

  w = np.array([1.0, 3.0], dtype=np.float64)

  # Exact Codex repro: primal=6.0, grad=[0.0, 2.0], jvp along [0.0, 1.0]=2.0, along [1.0, 0.0]=0.0
  np.testing.assert_allclose(f_left_sentinel(w), 6.0, rtol=1e-12)
  np.testing.assert_allclose(par.grad(f_left_sentinel)(w), [0.0, 2.0], rtol=1e-6, atol=1e-6)
  p1, j1 = par.jvp(f_left_sentinel, (w,), (np.array([0.0, 1.0]),))
  p0, j0 = par.jvp(f_left_sentinel, (w,), (np.array([1.0, 0.0]),))
  np.testing.assert_allclose(p1, 6.0, rtol=1e-12)
  np.testing.assert_allclose(j1, 2.0, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(p0, 6.0, rtol=1e-12)
  np.testing.assert_allclose(j0, 0.0, rtol=1e-6, atol=1e-6)

  # Symmetric right-sentinel branch: f([1., 3.]) == 3.0 * w[0] == 3.0, grad == [3.0, 0.0]
  np.testing.assert_allclose(f_right_sentinel(w), 3.0, rtol=1e-12)
  np.testing.assert_allclose(par.grad(f_right_sentinel)(w), [3.0, 0.0], rtol=1e-6, atol=1e-6)
  _, jr = par.jvp(f_right_sentinel, (w,), (np.array([1.0, 0.0]),))
  np.testing.assert_allclose(jr, 3.0, rtol=1e-6, atol=1e-6)


def test_335_is_online_lse_fold_accepts_valid_guards_and_rejects_custom_sentinels():
  t = Float64
  # 1. Valid make_online_lse_fold (la == 0 guard) must be accepted
  valid_lse = make_online_lse_fold(ir.Var("x", t), t)
  assert _is_online_lse_fold(valid_lse)

  # 2. Valid fusion.py both-(-inf) NaN guard: both_ext = eq(mnew, -inf); select(both_ext, -inf, da)
  ma, mb = ir.Var("ma", t), ir.Var("mb", t)
  la, lb = ir.Var("la", t), ir.Var("lb", t)
  mnew = ir.Var("mnew", t)
  both_ext = ir.Var("both_ext", ir.Bool)
  ni = ir.Const(float("-inf"), t)
  comb_valid = [
    ir.Assign(mnew, ops.prim("max", (ma, mb), t)),
    ir.Assign(both_ext, ops.cmp("eq", mnew, ni)),
  ]
  g_da = ops.select(both_ext, ni, ops.prim("sub", (ma, mnew), t))
  g_db = ops.select(both_ext, ni, ops.prim("sub", (mb, mnew), t))
  lnew_valid = ops.prim(
    "add",
    (
      ops.prim("mul", (la, ops.prim("exp", (g_da,), t)), t),
      ops.prim("mul", (lb, ops.prim("exp", (g_db,), t)), t),
    ),
    t,
  )
  fold_valid_guard = ir.Fold(
    ir.Var("rm", t),
    ir.Var("xv", t),
    ma,
    mb,
    comb_valid,
    mnew,
    init=None,
    carries=[ir.Carry(ir.Var("rl", t), ir.Const(1.0, t), la, lb, lnew_valid)],
  )
  assert _is_online_lse_fold(fold_valid_guard)

  # 3. Non-LSE both-(-inf) branch returning 5.0 instead of 0.0 must be rejected!
  lnew_bad_both = ops.select(both_ext, ir.Const(5.0, t), lnew_valid)
  fold_bad_both = ir.Fold(
    ir.Var("rm2", t),
    ir.Var("xv2", t),
    ma,
    mb,
    comb_valid,
    mnew,
    init=None,
    carries=[ir.Carry(ir.Var("rl2", t), ir.Const(1.0, t), la, lb, lnew_bad_both)],
  )
  assert not _is_online_lse_fold(fold_bad_both)


# ---------------------------------------------------------------------------
# Issue #336: Payload-dtype identity inference & verification
# ---------------------------------------------------------------------------


def test_336_float_payload_dtype_identity_verification():
  # Float32 (41 * a) * b: 1/41 is not exact in float32 (41 * float32(1/41) == 0.99999994 != 1.0) -> None!
  a32, b32 = ir.Var("a", Float32), ir.Var("b", Float32)
  mul41_f32 = ops.prim("mul", (ops.prim("mul", (ir.Const(41.0, Float32), a32), Float32), b32), Float32)
  law41 = analyze_combiner_ir([], [a32], [b32], [mul41_f32])[0]
  assert law41.associative and law41.commutative
  assert law41.identity is None

  # Float32 (3 * a) * b and Float64 (49 * a) * b: non-dyadic inverses -> None!
  mul3_f32 = ops.prim("mul", (ops.prim("mul", (ir.Const(3.0, Float32), a32), Float32), b32), Float32)
  assert analyze_combiner_ir([], [a32], [b32], [mul3_f32])[0].identity is None

  a64, b64 = ir.Var("a", Float64), ir.Var("b", Float64)
  mul49_f64 = ops.prim("mul", (ops.prim("mul", (ir.Const(49.0, Float64), a64), Float64), b64), Float64)
  assert analyze_combiner_ir([], [a64], [b64], [mul49_f64])[0].identity is None

  # Float16 (41 * a) * b -> None, whereas exact dyadic (2 * a) * b -> (0.5,) in Float16 & Float32!
  a16, b16 = ir.Var("a", Float16), ir.Var("b", Float16)
  mul41_f16 = ops.prim("mul", (ops.prim("mul", (ir.Const(41.0, Float16), a16), Float16), b16), Float16)
  assert analyze_combiner_ir([], [a16], [b16], [mul41_f16])[0].identity is None

  for tp in (Float16, Float32, Float64):
    av, bv = ir.Var("a", tp), ir.Var("b", tp)
    mul2 = ops.prim("mul", (ops.prim("mul", (ir.Const(2.0, tp), av), tp), bv), tp)
    law2 = analyze_combiner_ir([], [av], [bv], [mul2])[0]
    assert law2.associative and law2.identity == (0.5,)


@pytest.mark.parametrize(
  ("tp", "expected"),
  [
    (UInt8, 255),
    (UInt16, 65535),
    (UInt32, (1 << 32) - 1),
    (UInt64, (1 << 64) - 1),
    (Int8, -1),
    (Int64, -1),
  ],
)
def test_336_fixed_width_integer_modular_add_identity(tp, expected):
  a, b = ir.Var("a", tp), ir.Var("b", tp)
  out = ops.prim("add", (ops.prim("add", (a, b), tp), ir.Const(1, tp)), tp)
  law = analyze_combiner_ir([], [a], [b], [out])[0]
  assert law.associative and law.commutative
  assert law.identity == (expected,)
  assert isinstance(law.identity[0], int)


def test_336_uint8_exhaustive_modular_identities():
  # Exhaustively verify UInt8 identities across all 256 byte inputs
  a, b = ir.Var("a", UInt8), ir.Var("b", UInt8)

  # (a + b) + 1 -> 255
  add1 = ops.prim("add", (ops.prim("add", (a, b), UInt8), ir.Const(1, UInt8)), UInt8)
  id_add1 = analyze_combiner_ir([], [a], [b], [add1])[0].identity
  assert id_add1 == (255,)
  e = np.uint8(id_add1[0])
  xs = np.arange(256, dtype=np.uint8)
  with np.errstate(over="ignore"):
    assert np.array_equal(np.uint8(e + xs + np.uint8(1)), xs)
    assert np.array_equal(np.uint8(xs + e + np.uint8(1)), xs)

  # (3 * a) * b -> 3^(-1) mod 256 == 171
  mul3 = ops.prim("mul", (ops.prim("mul", (ir.Const(3, UInt8), a), UInt8), b), UInt8)
  id_mul3 = analyze_combiner_ir([], [a], [b], [mul3])[0].identity
  assert id_mul3 == (171,)
  e3 = np.uint8(id_mul3[0])
  with np.errstate(over="ignore"):
    assert np.array_equal(np.uint8(np.uint8(3) * e3 * xs), xs)
    assert np.array_equal(np.uint8(np.uint8(3) * xs * e3), xs)

  # (2 * a) * b -> no modular inverse mod 256 -> None!
  mul2 = ops.prim("mul", (ops.prim("mul", (ir.Const(2, UInt8), a), UInt8), b), UInt8)
  assert analyze_combiner_ir([], [a], [b], [mul2])[0].identity is None


# ---------------------------------------------------------------------------
# Issue #337: Filtered fold pullback must not execute checks on skipped elements
# ---------------------------------------------------------------------------


def test_337_filtered_seeded_and_add_fold_vjp_skips_inactive_checks():
  from tests.test_wave6c_ssa_autodiff import _compile_ssa

  n_v = ir.Var("N", Int64)
  x_t = ssa.Val("x", ssa.TensorType(Float64, (n_v,)))
  i_v = ir.Var("i", Int64)
  xv = ssa.Val("xv", Float64)
  chk = ssa.Check(ops.cmp("ge", i_v, ops.ONE), ir.ErrorInfo("ValueError", "inactive lane executed"))

  # 1. Seeded filtered custom Fold+Carry (goes through _vjp_reduce_general_via_recur)
  a0, b0 = ir.Var("a0", Float64), ir.Var("b0", Float64)
  a1, b1 = ir.Var("a1", Float64), ir.Var("b1", Float64)
  seeded_fold = ir.Fold(
    result=ir.Var("r0", Float64),
    value=xv,
    a=a0,
    b=b0,
    combine=[],
    combined=ops.prim("mul", (a0, b0), Float64),
    init=ir.Const(2.0, Float64),
    op=None,
    carries=[
      ir.Carry(
        result=ir.Var("r1", Float64),
        value=xv,
        a=a1,
        b=b1,
        combined=ops.prim("add", (a1, b1), Float64),
        init=ir.Const(0.0, Float64),
      )
    ],
  )
  r0, r1 = ssa.Val("res0", Float64), ssa.Val("res1", Float64)
  red_seeded = ssa.Reduce(
    shape=(n_v,),
    indices=(i_v,),
    folds=(seeded_fold,),
    body=[chk, ssa.Const(xv, ssa.TensorGet(x_t, (i_v,)))],
    results=(r0, r1),
    where=ops.cmp("ge", i_v, ops.ONE),
  )
  fn_seeded = ssa.Function("filtered_seeded_check", [x_t, n_v], [red_seeded], [r0])
  verify_ssa(fn_seeded, "filtered_seeded_primal")
  vjp_seeded = ssa_vjp(fn_seeded, wrt=(0,))
  verify_ssa(vjp_seeded, "filtered_seeded_vjp")

  x = np.array([10.0, 2.0, 3.0], dtype=np.float64)
  p_s, gx_s = _compile_ssa(vjp_seeded, "c")(x, np.int64(3), np.float64(1.0))
  np.testing.assert_allclose(float(p_s), 12.0, rtol=1e-6)
  np.testing.assert_allclose(gx_s, [0.0, 6.0, 4.0], rtol=1e-6, atol=1e-6)

  # 2. Filtered primitive add reduction (goes through _vjp_reduce_body_with_dval -> bijective Map pullback)
  i2 = ir.Var("i2", Int64)
  xv2 = ssa.Val("xv2", Float64)
  a2, b2 = ir.Var("a2", Float64), ir.Var("b2", Float64)
  add_fold = ir.Fold(
    result=ir.Var("rs", Float64),
    value=ops.prim("mul", (xv2, xv2), Float64),
    a=a2,
    b=b2,
    combine=[],
    combined=ops.prim("add", (a2, b2), Float64),
    init=ir.Const(0.0, Float64),
    op="add",
  )
  r_add = ssa.Val("r_add", Float64)
  red_add = ssa.Reduce(
    shape=(n_v,),
    indices=(i2,),
    folds=(add_fold,),
    body=[
      ssa.Check(ops.cmp("ge", i2, ops.ONE), ir.ErrorInfo("ValueError", "inactive add lane executed")),
      ssa.Const(xv2, ssa.TensorGet(x_t, (i2,))),
    ],
    results=(r_add,),
    where=ops.cmp("ge", i2, ops.ONE),
  )
  fn_add = ssa.Function("filtered_add_check", [x_t, n_v], [red_add], [r_add])
  verify_ssa(fn_add, "filtered_add_primal")
  vjp_add = ssa_vjp(fn_add, wrt=(0,))
  verify_ssa(vjp_add, "filtered_add_vjp")

  p_a, gx_a = _compile_ssa(vjp_add, "c")(x, np.int64(3), np.float64(1.0))
  np.testing.assert_allclose(float(p_a), 13.0, rtol=1e-6)
  np.testing.assert_allclose(gx_a, [0.0, 4.0, 6.0], rtol=1e-6, atol=1e-6)
