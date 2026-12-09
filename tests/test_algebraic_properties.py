"""Tests for unified algebraic properties inference and compiler integration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

import parakeet as par
from parakeet import Exactness, PrimarySummary, RecordSummary, StaticSummary, TupleSummary


@dataclass
class WelfordState:
  n: float
  mean: float
  m2: float


@dataclass
class FlashState:
  m: np.ndarray
  l: np.ndarray
  O: np.ndarray


@dataclass
class KalmanState:
  A: np.ndarray
  b: np.ndarray


def _welford_combine(a: WelfordState, b: WelfordState) -> WelfordState:
  n = a.n + b.n
  delta = b.mean - a.mean
  mean = a.mean + delta * (b.n / n) if n > 0.0 else 0.0
  m2 = a.m2 + b.m2 + delta * delta * a.n * b.n / n if n > 0.0 else 0.0
  return WelfordState(n, mean, m2)


def _flash_combine_record(a: FlashState, b: FlashState) -> FlashState:
  m = np.maximum(a.m, b.m)
  ea = np.exp(a.m - m)
  eb = np.exp(b.m - m)
  l = a.l * ea + b.l * eb
  O = (a.l[:, :, :, None] * ea[:, :, :, None] * a.O + b.l[:, :, :, None] * eb[:, :, :, None] * b.O) / l[:, :, :, None]
  return FlashState(m, l, O)


def _flash_combine_tuple(a, b):
  m = np.maximum(a[0], b[0])
  ea = np.exp(a[0] - m)
  eb = np.exp(b[0] - m)
  l = a[1] * ea + b[1] * eb
  O = (a[1][:, :, :, None] * ea[:, :, :, None] * a[2] + b[1][:, :, :, None] * eb[:, :, :, None] * b[2]) / l[
    :, :, :, None
  ]
  return (m, l, O)


def _flash_combine_loose(m1, l1, O1, m2, l2, O2):
  m = np.maximum(m1, m2)
  ea = np.exp(m1 - m)
  eb = np.exp(m2 - m)
  l = l1 * ea + l2 * eb
  O = (l1[:, :, :, None] * ea[:, :, :, None] * O1 + l2[:, :, :, None] * eb[:, :, :, None] * O2) / l[:, :, :, None]
  return (m, l, O)


def _kalman_combine(s1: KalmanState, s2: KalmanState) -> KalmanState:
  return KalmanState(s2.A @ s1.A, (s2.A @ s1.b[..., None])[..., 0] + s2.b)


def _ffill_masked_record(a: par.MaskedArray, b: par.MaskedArray) -> par.MaskedArray:
  return par.MaskedArray(np.where(b.valid, b.data, a.data), a.valid | b.valid)


def _ffill_masked_loose(d1, v1, d2, v2):
  return np.where(v2, d2, d1), v1 | v2


def _masked_sum_combine(a: par.MaskedArray, b: par.MaskedArray) -> par.MaskedArray:
  both = a.valid & b.valid
  val = np.where(both, a.data + b.data, np.where(a.valid, a.data, np.where(b.valid, b.data, 0.0)))
  return par.MaskedArray(val, a.valid | b.valid)


# ---------------------------------------------------------------------------
# 1. No-JIT guarantee & plain Python functions / lambdas / ufuncs
# ---------------------------------------------------------------------------


def test_inspect_never_triggers_jit_compilation(monkeypatch):
  def _forbid(*args, **kwargs):
    raise AssertionError("inspect_algebraic_properties must not compile native code")

  monkeypatch.setattr(par.api.jit, "_compile", _forbid)

  summary = par.inspect_algebraic_properties(lambda a, b: a + b + a * b, 1.0, 2.0)
  assert summary.is_associative
  assert summary.is_commutative
  assert summary.exactness is Exactness.FP_REASSOC
  assert summary.combiner_laws[0].identity == (0.0,)
  assert "associative" in str(summary)


def test_inspect_builtin_and_user_logaddexp():
  s_np = par.inspect_algebraic_properties(np.logaddexp, 1.0, 2.0)
  assert s_np.is_associative and s_np.is_commutative
  assert s_np.combiner_laws[0].kind == "rescaled_monoid"
  assert s_np.combiner_laws[0].canonical_op == "logaddexp"
  assert s_np.combiner_laws[0].identity == (float("-inf"),)
  assert s_np.combiner_laws[0].exactness is Exactness.FP_RESCALED

  def user_lae(a, b):
    return np.maximum(a, b) + np.log1p(np.exp(-np.abs(a - b)))

  s_usr = par.inspect_algebraic_properties(user_lae, 1.0, 2.0)
  assert s_usr.is_associative and s_usr.is_commutative
  assert s_usr.combiner_laws[0].canonical_op == "logaddexp"
  assert s_usr.combiner_laws[0].identity == (float("-inf"),)


# ---------------------------------------------------------------------------
# 2. Custom struct / tuple / scalar combiners (Welford, Kadane, Witness, Affine, Quaternion)
# ---------------------------------------------------------------------------


def test_inspect_welford_kadane_witness_affine_quaternion():
  # Guarded Welford dataclass: unconstrained signed counts `n` are NOT associative
  # (e.g. a=(-2,1,0), b=(1,4,0), c=(2,3,0)), so standalone inspection soundly rejects it;
  # with proven strictly-positive count `n > 0` (as in par.fold / par.scan with n=1.0),
  # analyze_combiner_ir proves associativity, commutativity, identity (0, 0, 0), and division_guarded.
  s_w = par.inspect_algebraic_properties(_welford_combine, WelfordState(1.0, 2.0, 0.5), WelfordState(2.0, 3.0, 1.0))
  assert isinstance(s_w.output, RecordSummary)
  assert s_w.output.record_type is WelfordState
  assert not s_w.is_associative
  assert s_w.combiner_laws[0].counterexample is not None

  from parakeet.transforms.algebraic_properties import _elaborate_no_jit, analyze_combiner_ir

  el_w, _, _ = _elaborate_no_jit(_welford_combine, (WelfordState(1.0, 2.0, 0.5), WelfordState(2.0, 3.0, 1.0)), {})
  fn_w = el_w.function
  body_w = [
    st
    for st in fn_w.body
    if not isinstance(
      st, (par.syntax.ir.ReleaseScope, par.syntax.ir.Comment, par.syntax.ir.Incref, par.syntax.ir.Release)
    )
  ]
  laws_w_pos = analyze_combiner_ir(
    body_w,
    list(fn_w.params[:3]),
    list(fn_w.params[3:]),
    list(fn_w.results),
    leaf_paths=("out.n", "out.mean", "out.m2"),
    positive_fields={0},
  )
  assert len(laws_w_pos) == 1
  assert laws_w_pos[0].associative and laws_w_pos[0].commutative
  assert laws_w_pos[0].identity == (0.0, 0.0, 0.0)
  assert laws_w_pos[0].control_paths == ("out.n",)
  assert laws_w_pos[0].payload_paths == ("out.mean", "out.m2")
  assert laws_w_pos[0].stability.division_guarded

  # Kadane tuple
  def kadane(a, b):
    return (
      a[0] + b[0],
      np.maximum(a[1], a[0] + b[1]),
      np.maximum(b[2], a[2] + b[0]),
      np.maximum(np.maximum(a[3], b[3]), a[2] + b[1]),
    )

  s_k = par.inspect_algebraic_properties(kadane, (1.0, 1.0, 1.0, 1.0), (2.0, 2.0, 2.0, 2.0))
  assert s_k.is_associative and not s_k.is_commutative

  # Carried witness (val, argmin) with deterministic tie-break
  def argmin_left(a, b):
    if a[0] <= b[0]:
      return a
    return b

  def argmin_right(a, b):
    if a[0] < b[0]:
      return a
    return b

  def argmin_left_nan_safe(a, b):
    if np.isnan(a[0]) or (not np.isnan(b[0]) and a[0] <= b[0]):
      return a
    return b

  def argmin_right_nan_safe(a, b):
    if (np.isnan(b[0]) or b[0] <= a[0]) and not np.isnan(a[0]):
      return b
    return a

  for fn in (argmin_left, argmin_right):
    s_arg_int = par.inspect_algebraic_properties(fn, (1, 0), (2, 1))
    assert s_arg_int.is_associative
    assert s_arg_int.combiner_laws[0].kind == "witnessed_monoid"
    assert s_arg_int.combiner_laws[0].idempotent
    assert s_arg_int.combiner_laws[0].exactness is Exactness.EXACT
    # Unguarded float comparisons are non-associative under IEEE NaN.
    s_arg_flt = par.inspect_algebraic_properties(fn, (1.0, 0), (2.0, 1))
    assert not s_arg_flt.is_associative

  for fn in (argmin_left_nan_safe, argmin_right_nan_safe):
    s_arg = par.inspect_algebraic_properties(fn, (1.0, 0), (2.0, 1))
    assert s_arg.is_associative
    assert s_arg.combiner_laws[0].kind == "witnessed_monoid"
    assert s_arg.combiner_laws[0].idempotent
    assert s_arg.combiner_laws[0].exactness is Exactness.EXACT

  # Affine EMA
  def affine(a, b):
    return (b[0] * a[0], b[0] * a[1] + b[1])

  s_aff = par.inspect_algebraic_properties(affine, (0.9, 1.0), (0.8, 2.0))
  assert s_aff.is_associative and not s_aff.is_commutative
  assert s_aff.combiner_laws[0].kind == "semidirect"
  assert s_aff.combiner_laws[0].identity == (1.0, 0.0)

  # Quaternion multiplication
  def qmul(p, q):
    w1, x1, y1, z1 = p
    w2, x2, y2, z2 = q
    return (
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )

  s_q = par.inspect_algebraic_properties(qmul, (1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0))
  assert s_q.is_associative and not s_q.is_commutative
  assert s_q.combiner_laws[0].identity == (1.0, 0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# 3. Container transparency & axis-level (pointwise, core) decomposition
# ---------------------------------------------------------------------------


def test_container_transparency_flash_and_masked_array():
  m = np.zeros((2, 4, 8), np.float32)
  l = np.ones((2, 4, 8), np.float32)
  O = np.zeros((2, 4, 8, 16), np.float32)

  s_rec = par.inspect_algebraic_properties(_flash_combine_record, FlashState(m, l, O), FlashState(m, l, O))
  s_tup = par.inspect_algebraic_properties(_flash_combine_tuple, (m, l, O), (m, l, O))
  s_loo = par.inspect_algebraic_properties(_flash_combine_loose, m, l, O, m, l, O)

  for summary in (s_rec, s_tup, s_loo):
    assert summary.is_associative and summary.is_commutative
    law = summary.combiner_laws[0]
    assert law.kind == "rescaled_monoid"
    assert law.exactness is Exactness.FP_RESCALED
    assert law.pointwise_axes == (0, 1, 2)
    assert law.core_axes == ()

  # MaskedArray ffill: record vs loose variables
  d = np.array([1.0, 2.0, 3.0], dtype=np.float64)
  v = np.array([True, False, True], dtype=np.bool_)
  ma = par.MaskedArray(d, v)
  s_mrec = par.inspect_algebraic_properties(_ffill_masked_record, ma, ma)
  s_mloo = par.inspect_algebraic_properties(_ffill_masked_loose, d, v, d, v)

  assert isinstance(s_mrec.output, RecordSummary)
  assert any(inv.kind == "nullable_mask" for inv in s_mrec.output.invariants)
  for summary in (s_mrec, s_mloo):
    assert summary.is_associative and not summary.is_commutative
    law = summary.combiner_laws[0]
    assert law.kind == "masked_monoid"
    assert law.idempotent
    assert law.exactness is Exactness.EXACT

  # Masked sum is associative AND commutative
  s_msum = par.inspect_algebraic_properties(_masked_sum_combine, ma, ma)
  assert s_msum.is_associative and s_msum.is_commutative
  assert s_msum.combiner_laws[0].kind == "masked_monoid"


def test_batched_kalman_pointwise_and_core_axes():
  A = np.broadcast_to(np.eye(4, dtype=np.float32), (2, 3, 4, 4)).copy()
  b = np.zeros((2, 3, 4), dtype=np.float32)
  k = KalmanState(A, b)

  s = par.inspect_algebraic_properties(_kalman_combine, k, k)
  assert isinstance(s.output, RecordSummary)
  a_sum = s.output.fields["A"]
  b_sum = s.output.fields["b"]
  assert isinstance(a_sum, PrimarySummary) and isinstance(b_sum, PrimarySummary)
  assert tuple(ax.axis for ax in a_sum.pointwise_axes) == (0, 1)
  assert tuple(ax.axis for ax in a_sum.core_axes) == (2, 3)
  assert tuple(ax.axis for ax in b_sum.pointwise_axes) == (0, 1)
  assert tuple(ax.axis for ax in b_sum.core_axes) == (2,)
  assert s.is_associative and not s.is_commutative
  assert s.combiner_laws[0].kind == "semidirect"
  assert s.combiner_laws[0].pointwise_axes == (0, 1)
  assert s.combiner_laws[0].core_axes == (2, 3)


# ---------------------------------------------------------------------------
# 4. Multi-output functions, DataFrame / RaggedArray records, and counterexamples
# ---------------------------------------------------------------------------


def test_multi_output_and_dataframe_summaries():
  def multi(x, y):
    return x.sum(), np.tanh(y)

  x = np.arange(8, dtype=np.float32)
  y = np.arange(8, dtype=np.float32)
  s = par.inspect_algebraic_properties(multi, x, y)
  assert isinstance(s.output, TupleSummary)
  o0, o1 = s.output.items
  assert isinstance(o0, PrimarySummary) and isinstance(o1, PrimarySummary)
  assert o0.depends_on == frozenset({"x"})
  assert o1.depends_on == frozenset({"y"})
  assert "IndexReduce" in o0.operator_kinds
  assert "IndexMap" in o1.operator_kinds

  # Parakeet DataFrame transform
  df = par.pandas.DataFrame({"a": np.array([1.0, 2.0, 3.0]), "b": np.array([4.0, 5.0, 6.0])})

  def df_pipe(frame):
    return frame.assign(c=frame["a"] + frame["b"])

  s_df = par.inspect_algebraic_properties(df_pipe, df)
  assert isinstance(s_df.output, RecordSummary)
  assert s_df.output.record_type.__name__ == "DataFrame"
  assert any(inv.kind == "aligned_row_axis" for inv in s_df.output.invariants)

  # RaggedArray record summary
  ra = par.RaggedArray(np.array([1.0, 2.0, 3.0, 4.0]), np.array([0, 2, 4], dtype=np.int64))
  s_ra = par.inspect_algebraic_properties(lambda r: par.RaggedArray(r.values * 2.0, r.offsets), ra)
  assert isinstance(s_ra.output, RecordSummary)
  assert any(inv.kind == "ragged_segments" for inv in s_ra.output.invariants)


def test_non_associative_counterexamples_and_partial_group_isolation():
  for fn in (
    lambda a, b: a - b,
    lambda a, b: 0.5 * (a + b),
    lambda a, b: a * a + b,
  ):
    s = par.inspect_algebraic_properties(fn, 1.0, 2.0)
    assert not s.is_associative
    law = s.combiner_laws[0]
    assert law.kind == "opaque"
    assert law.counterexample is not None

  # Buggy witness tie-breaker refuted on ties
  def buggy_witness(a, b):
    if a[0] < b[0]:
      return a
    if b[0] < a[0]:
      return b
    return (a[0], a[1] + 2 * b[1])

  s_bug = par.inspect_algebraic_properties(buggy_witness, (1.0, 0), (2.0, 1))
  assert not s_bug.is_associative
  assert s_bug.combiner_laws[0].counterexample is not None

  # Partial group isolation: field 0 is valid add monoid, field 1 is non-associative sub
  def mixed(a, b):
    return (a[0] + b[0], a[1] - b[1])

  s_mix = par.inspect_algebraic_properties(mixed, (1.0, 2.0), (3.0, 4.0))
  assert not s_mix.is_associative
  assert len(s_mix.combiner_laws) == 2
  assert s_mix.combiner_laws[0].associative and s_mix.combiner_laws[0].canonical_op == "add"
  assert not s_mix.combiner_laws[1].associative and s_mix.combiner_laws[1].counterexample is not None


# ---------------------------------------------------------------------------
# 5. End-to-end execution: custom parallel reduce, scan, dataclass fold, & log-space GVE
# ---------------------------------------------------------------------------


def test_parallel_custom_scalar_reduce_and_scan():
  rng = np.random.default_rng(7)
  x = rng.normal(size=2048).astype(np.float64)

  @par.jit
  def red_lae(a):
    return par.reduce(np.logaddexp, a)

  @par.jit
  def red_poly(a):
    return par.reduce(lambda u, v: u + v + u * v, a)

  @par.jit
  def scan_lae(a):
    return par.scan(np.logaddexp, a)

  @par.jit
  def scan_poly(a):
    return par.scan(lambda u, v: u + v + u * v, a)

  # Confirm IR got parallel reduction / parallel scan (ParLoop emitted in lowered IR!)
  spec_r = red_lae.specialize(x)
  spec_s = scan_lae.specialize(x)
  assert "ParLoop" in spec_r.ir or "parallel" in spec_r.operators
  assert "ParLoop" in spec_s.ir or "parallel" in spec_s.operators

  np.testing.assert_allclose(red_lae(x), np.logaddexp.reduce(x), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(scan_lae(x), np.logaddexp.accumulate(x), rtol=1e-12, atol=1e-12)

  small = np.array([0.1, 0.2, -0.05, 0.3, 0.15], dtype=np.float64)
  ref_red = np.prod(1.0 + small) - 1.0
  ref_scan = np.cumprod(1.0 + small) - 1.0
  np.testing.assert_allclose(red_poly(small), ref_red, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(scan_poly(small), ref_scan, rtol=1e-12, atol=1e-12)


def test_dataclass_fold_and_structured_parallel_scan():
  rng = np.random.default_rng(42)
  x = rng.normal(loc=2.5, scale=1.7, size=512).astype(np.float64)

  # 1. Dataclass par.fold (Welford)
  @par.jit
  def welford_fold(arr):
    return par.fold(lambda v: WelfordState(1.0, v, 0.0), _welford_combine, arr)

  res = welford_fold(x)
  assert isinstance(res, WelfordState)
  np.testing.assert_allclose(res.n, float(len(x)), rtol=1e-12)
  np.testing.assert_allclose(res.mean, np.mean(x), rtol=1e-12)
  np.testing.assert_allclose(res.m2 / res.n, np.var(x), rtol=1e-11)

  # 2. Structured parallel par.scan with Welford dataclass
  @par.jit
  def welford_scan(arr):
    return par.scan(_welford_combine, arr, map=lambda v: WelfordState(1.0, v, 0.0))

  running = welford_scan(x)
  assert isinstance(running, WelfordState)
  spec_ws = welford_scan.specialize(x)
  assert "ParLoop" in spec_ws.ir or "parallel" in spec_ws.operators
  np.testing.assert_allclose(running.n, np.arange(1, len(x) + 1, dtype=np.float64), rtol=1e-12)
  np.testing.assert_allclose(running.mean[-1], np.mean(x), rtol=1e-11)
  np.testing.assert_allclose(running.m2[-1] / running.n[-1], np.var(x), rtol=1e-10)

  # 3. Structured parallel par.scan with MaskedArray ffill
  vals = np.array([10.0, 0.0, 0.0, 25.0, 0.0, 7.0, 0.0, 0.0], dtype=np.float64)
  valid = np.array([True, False, False, True, False, True, False, False], dtype=np.bool_)

  @par.jit
  def masked_ffill(ma):
    return par.scan(_ffill_masked_record, ma)

  filled = masked_ffill(par.MaskedArray(vals, valid))
  assert isinstance(filled, par.MaskedArray)
  np.testing.assert_allclose(filled.data, np.array([10.0, 10.0, 10.0, 25.0, 25.0, 7.0, 7.0, 7.0]))
  np.testing.assert_array_equal(filled.valid, np.ones(len(vals), dtype=np.bool_))

  # 4. Non-associative structured tuple scan stays sequential & exact
  @par.jit
  def non_assoc_scan(arr):
    return par.scan(lambda a, b: (a[0] - b[0], a[1] + b[1]), arr, map=lambda v: (v, v))

  s_na = non_assoc_scan.specialize(x[:32])
  assert "ParLoop" not in s_na.ir
  na_out = non_assoc_scan(x[:32])
  ref0 = np.empty(32, dtype=np.float64)
  acc = x[0]
  ref0[0] = acc
  for i in range(1, 32):
    acc = acc - x[i]
    ref0[i] = acc
  np.testing.assert_allclose(na_out[0], ref0, rtol=1e-12)
  np.testing.assert_allclose(na_out[1], np.cumsum(x[:32]), rtol=1e-12)


def test_gve_inferred_log_space_semiring():
  """Generalized Variable Elimination factors a 3-tensor log-space (logaddexp, +) chain."""
  rng = np.random.default_rng(123)
  I, J, K, L = 6, 12, 14, 5
  A = rng.normal(scale=0.5, size=(I, J)).astype(np.float64)
  B = rng.normal(scale=0.5, size=(J, K)).astype(np.float64)
  C = rng.normal(scale=0.5, size=(K, L)).astype(np.float64)

  @par.jit
  def log_chain_np(a, b, c):
    return par.reduce(
      np.logaddexp,
      a[:, :, None, None] + b[None, :, :, None] + c[None, None, :, :],
      axis=(1, 2),
    )

  def user_lae(u, v):
    return np.maximum(u, v) + np.log1p(np.exp(-np.abs(u - v)))

  @par.jit
  def log_chain_user(a, b, c):
    return par.reduce(
      user_lae,
      a[:, :, None, None] + b[None, :, :, None] + c[None, None, :, :],
      axis=(1, 2),
    )

  # Exact reference via logsumexp over (j, k)
  full = A[:, :, None, None] + B[None, :, :, None] + C[None, None, :, :]
  m = np.max(full, axis=(1, 2))
  ref = m + np.log(np.sum(np.exp(full - m[:, None, None, :]), axis=(1, 2)))

  for fn in (log_chain_np, log_chain_user):
    spec = fn.specialize(A, B, C)
    # GVE must factor the 4D reduction into two 3D stages via an intermediate `factor` buffer!
    assert "factor" in spec.ir
    got = fn(A, B, C)
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)


def test_specialization_algebra_and_footprint_properties():
  """Specialization exposes lazy, cached `.algebra` and `.footprint` properties."""

  @par.jit
  def logaddexp_combine(a, b):
    return np.maximum(a, b) + np.log1p(np.exp(-np.abs(a - b)))

  @par.jit
  def matmul_and_sum(a, b):
    return np.sum(a @ b, axis=0)

  spec_comb = logaddexp_combine.specialize(1.0, 2.0)
  alg = spec_comb.algebra
  assert alg is spec_comb.algebra  # cached
  assert isinstance(alg, par.FunctionAlgebraicSummary)
  assert len(alg.combiner_laws) == 1
  assert alg.combiner_laws[0].associative
  assert alg.combiner_laws[0].commutative
  assert alg.combiner_laws[0].canonical_op == "logaddexp"
  assert isinstance(alg.graph, par.AlgebraicGraph)

  x = np.ones((16, 8), dtype=np.float32)
  y = np.ones((8, 12), dtype=np.float32)
  spec_mm = matmul_and_sum.specialize(x, y)
  alg_mm = spec_mm.algebra
  assert alg_mm is spec_mm.algebra
  assert isinstance(alg_mm.graph, par.AlgebraicGraph)
  fp = spec_mm.footprint
  assert fp is spec_mm.footprint  # cached
  assert isinstance(fp, par.FootprintReport)
  assert fp.input_bytes == x.nbytes + y.nbytes
  assert fp.peak_bytes >= fp.input_bytes


def test_float32_infinity_comparison_not_falsely_associative():
  """Regression test for #366: infinity comparisons on potentially-overflowing or
  cast-through-bool expressions and non-associative sentinel branches must never be
  falsely proven associative, while sound extended-real monoids (online_lse, logaddexp) remain proven."""
  from parakeet import prims
  from parakeet.syntax import ir
  from parakeet.transforms import algebraic_properties as ap

  f32 = ap.Float32
  b_t = ap.Bool
  a, b = ir.Var("a", f32), ir.Var("b", f32)
  twice_b = ir.Prim("mul", (ir.Const(2.0, f32), b), f32)
  max_ab = ir.Prim("max", (a, b), f32)

  # Witness 1: exp(a) overflows to +inf on finite float32 input a = 100.0 (4.0 vs 6.0)
  cond_overflow = ir.Prim("eq", (ir.Prim("exp", (a,), f32), ir.Const(float("inf"), f32)), b_t)
  out_overflow = ir.Prim("select", (cond_overflow, twice_b, max_ab), f32)
  (law_overflow,) = ap.analyze_combiner_ir([], [a], [b], [out_overflow], use_cache=False)
  assert not law_overflow.associative
  f_ov = lambda x, y: ap._eval_ir_expr_ieee(out_overflow, {a.uid: x, b.uid: y})  # noqa: E731
  assert f_ov(f_ov(100.0, 2.0), 3.0) == 4.0 and f_ov(100.0, f_ov(2.0, 3.0)) == 6.0

  # Witness 2: float32(bool(+inf)) == 1.0, not +inf (4.0 vs 6.0 on (124, 2, 3))
  cast_bool_inf = ir.Cast(ir.Cast(ir.Const(float("inf"), f32), b_t), f32)
  cond_cast = ir.Prim("eq", (ir.Prim("sub", (a, ir.Const(123.0, f32)), f32), cast_bool_inf), b_t)
  out_cast = ir.Prim("select", (cond_cast, twice_b, max_ab), f32)
  (law_cast,) = ap.analyze_combiner_ir([], [a], [b], [out_cast], use_cache=False)
  assert not law_cast.associative
  f_ca = lambda x, y: ap._eval_ir_expr_ieee(out_cast, {a.uid: x, b.uid: y})  # noqa: E731
  assert f_ca(f_ca(124.0, 2.0), 3.0) == 4.0 and f_ca(124.0, f_ca(2.0, 3.0)) == 6.0

  # Witness 3: isinf(exp(a)) must also reject potentially-overflowing intermediates
  cond_isinf = ir.Prim("isinf", (ir.Prim("exp", (a,), f32),), b_t)
  out_isinf = ir.Prim("select", (cond_isinf, twice_b, max_ab), f32)
  (law_isinf,) = ap.analyze_combiner_ir([], [a], [b], [out_isinf], use_cache=False)
  assert not law_isinf.associative

  # Witness 4: non-associative -inf sentinel branches on direct input a
  for bad_branch in (twice_b, a):
    cond_ninf = ir.Prim("eq", (a, ir.Const(float("-inf"), f32)), b_t)
    out_ninf = ir.Prim("select", (cond_ninf, bad_branch, max_ab), f32)
    (law_ninf,) = ap.analyze_combiner_ir([], [a], [b], [out_ninf], use_cache=False)
    assert not law_ninf.associative

  # Positive extended-real monoids: logaddexp, logaddexp2, and -inf-guarded online_lse stay proven
  for base2, canon in ((False, "logaddexp"), (True, "logaddexp2")):
    lae = prims._logaddexp(base2)((a, b), f32)
    (law_lae,) = ap.analyze_combiner_ir([], [a], [b], [lae], use_cache=False)
    assert law_lae.associative and law_lae.commutative and law_lae.canonical_op == canon

  ma, mb = ir.Var("ma", f32), ir.Var("mb", f32)
  sa, sb = ir.Var("sa", f32), ir.Var("sb", f32)
  mnew, mext = ir.Var("mnew", f32), ir.Var("mext", b_t)
  ninf = ir.Const(float("-inf"), f32)
  lse_comb = [ir.Assign(mnew, ir.Prim("max", (ma, mb), f32)), ir.Assign(mext, ir.Prim("eq", (mnew, ninf), b_t))]
  lse_s = ir.Prim(
    "add",
    (
      ir.Prim(
        "mul", (sa, ir.Prim("exp", (ir.Prim("select", (mext, ninf, ir.Prim("sub", (ma, mnew), f32)), f32),), f32)), f32
      ),
      ir.Prim(
        "mul", (sb, ir.Prim("exp", (ir.Prim("select", (mext, ninf, ir.Prim("sub", (mb, mnew), f32)), f32),), f32)), f32
      ),
    ),
    f32,
  )
  (law_lse,) = ap.analyze_combiner_ir(lse_comb, [ma, sa], [mb, sb], [mnew, lse_s], use_cache=False)
  assert law_lse.associative and law_lse.commutative and law_lse.kind == "rescaled_monoid"


def test_negated_infinity_guard_rejects_reassociation():
  """Regression test for #367: `-a == +inf` is reached by `a = -inf`, so sign-reversing
  expressions must propagate the negated sentinel sign and reject reassociation."""
  from parakeet.syntax import ir
  from parakeet.transforms import algebraic_properties as ap

  f = ap.Float32
  a, b = ir.Var("a", f), ir.Var("b", f)
  c = lambda v: ir.Const(float(v), f)  # noqa: E731
  cond = ir.Prim("eq", (ir.Prim("neg", (a,), f), c(float("inf"))), ap.Bool)
  out = ir.Prim("select", (cond, ir.Prim("mul", (c(2), b), f), ir.Prim("max", (a, b), f)), f)
  (law,) = ap.analyze_combiner_ir([], [a], [b], [out], use_cache=False)

  def combine(x, y):
    return ap._eval_ir_expr_ieee(out, {a.uid: x, b.uid: y})

  x, y, z = float("-inf"), 2, 3
  assert (combine(combine(x, y), z), combine(x, combine(y, z))) == (4.0, 6.0)
  assert not law.associative


def test_nan_guard_rejects_reassociation():
  """Regression test for #368: an unconstrained float32 combiner branching on `isnan(a)`
  must not discard the NaN branch or prove associativity."""
  from parakeet.syntax import ir
  from parakeet.transforms import algebraic_properties as ap

  f = ap.Float32
  a, b = ir.Var("a", f), ir.Var("b", f)
  c = lambda v: ir.Const(float(v), f)  # noqa: E731
  cond = ir.Prim("isnan", (a,), ap.Bool)
  out = ir.Prim("select", (cond, ir.Prim("mul", (c(2), b), f), ir.Prim("max", (a, b), f)), f)
  (law,) = ap.analyze_combiner_ir([], [a], [b], [out], use_cache=False)

  def combine(x, y):
    return ap._eval_ir_expr_ieee(out, {a.uid: x, b.uid: y})

  x, y, z = float("nan"), 2, 3
  assert (combine(combine(x, y), z), combine(x, combine(y, z))) == (4.0, 6.0)
  assert not law.associative


def test_issue_372_float32_select_comparison_scan_and_reduce():
  """Regression test for #372: unguarded float comparisons (`a if a >= b else b` and
  self-comparison `a != a`) are non-associative under NaN; neither `analyze_combiner_ir`
  nor `tile_scan` may regroup or rewrite them into NaN-propagating `max`/`min`."""
  from parakeet.syntax import ir
  from parakeet.transforms import algebraic_properties as ap

  f = ap.Float32
  a, b = ir.Var("a", f), ir.Var("b", f)
  c = lambda v: ir.Const(float(v), f)  # noqa: E731

  # Witness 1: a if a >= b else b (fails associativity on (1.0, nan, 0.0))
  out_prefer = ir.Prim("select", (ir.Prim("ge", (a, b), ap.Bool), a, b), f)
  (law_prefer,) = ap.analyze_combiner_ir([], [a], [b], [out_prefer], use_cache=False)
  assert not law_prefer.associative
  f_pref = lambda x, y: ap._eval_ir_expr_ieee(out_prefer, {a.uid: x, b.uid: y})  # noqa: E731
  assert (f_pref(f_pref(1.0, float("nan")), 0.0), f_pref(1.0, f_pref(float("nan"), 0.0))) == (0.0, 1.0)

  # Witness 2: self-comparison NaN guard `a != a`
  out_self_ne = ir.Prim(
    "select", (ir.Prim("ne", (a, a), ap.Bool), ir.Prim("mul", (c(2), b), f), ir.Prim("max", (a, b), f)), f
  )
  (law_ne,) = ap.analyze_combiner_ir([], [a], [b], [out_self_ne], use_cache=False)
  assert not law_ne.associative
  f_ne = lambda x, y: ap._eval_ir_expr_ieee(out_self_ne, {a.uid: x, b.uid: y})  # noqa: E731
  assert (f_ne(f_ne(float("nan"), 2.0), 3.0), f_ne(float("nan"), f_ne(2.0, 3.0))) == (4.0, 6.0)

  # End-to-end scan and reduce differential check on both C and multicore backends
  def prefer(x, y):
    return x if x >= y else y

  @par.jit
  def scan_prefer(arr):
    return par.scan(prefer, arr)

  @par.jit
  def reduce_prefer(arr):
    return par.reduce(prefer, arr)

  x = np.zeros(4096, dtype=np.float32)
  x[0] = np.float32(1.0)
  x[2048] = np.float32(np.nan)
  ref_scan = np.empty_like(x)
  acc = x[0]
  ref_scan[0] = acc
  for i in range(1, len(x)):
    acc = acc if acc >= x[i] else x[i]
    ref_scan[i] = acc

  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      got_scan = scan_prefer(x)
    np.testing.assert_equal(got_scan, ref_scan)

  x_red = np.zeros(8192, dtype=np.float32)
  x_red[0] = np.float32(1.0)
  x_red[4096] = np.float32(np.nan)
  for backend in ("c", "multicore"):
    with par.options(backend=backend, verify=True):
      got_red = reduce_prefer(x_red)
    np.testing.assert_equal(got_red, np.float32(0.0))


def test_issue_373_isfinite_and_isinf_nan_branch_rejects_reassociation():
  """Regression test for #373: `isfinite`/`isinf` combiners that branch on NaN must
  include the NaN sentinel world and reject false associativity proofs."""
  from parakeet.syntax import ir
  from parakeet.transforms import algebraic_properties as ap

  f = ap.Float32
  a, b = ir.Var("a", f), ir.Var("b", f)
  c = lambda v: ir.Const(float(v), f)  # noqa: E731
  not_fin = ir.Prim("not", (ir.Prim("isfinite", (a,), ap.Bool),), ap.Bool)
  not_inf = ir.Prim("not", (ir.Prim("isinf", (a,), ap.Bool),), ap.Bool)
  cond_nan_via_fin_inf = ir.Prim("and", (not_fin, not_inf), ap.Bool)
  out = ir.Prim("select", (cond_nan_via_fin_inf, ir.Prim("mul", (c(2), b), f), ir.Prim("max", (a, b), f)), f)
  (law,) = ap.analyze_combiner_ir([], [a], [b], [out], use_cache=False)

  def combine(x, y):
    return ap._eval_ir_expr_ieee(out, {a.uid: x, b.uid: y})

  x, y, z = float("nan"), 2, 3
  assert (combine(combine(x, y), z), combine(x, combine(y, z))) == (4.0, 6.0)
  assert not law.associative


def test_issue_377_sentinel_analysis_linear_on_reconvergent_dag():
  """Regression test for #377: `_collect_inf_sentinel_fields` must memoize `(var, sign)`
  expansions so reconvergent assignment DAGs run in linear rather than `O(2^N)` time."""
  from parakeet.syntax import ir
  from parakeet.transforms import algebraic_properties as ap

  f = ap.Float32
  a, b = ir.Var("a", f), ir.Var("b", f)
  depth = 20
  block: list[ir.Stmt] = []
  cur = a
  for i in range(depth):
    nxt = ir.Var(f"x{i}", f)
    block.append(ir.Assign(nxt, ir.Prim("max", (cur, cur), f)))
    cur = nxt
  cond = ir.Prim("eq", (cur, ir.Const(float("-inf"), f)), ap.Bool)
  out = ir.Prim("select", (cond, b, ir.Prim("max", (a, b), f)), f)

  stats: dict[str, int] = {}
  sentinels = ap._collect_inf_sentinel_fields(block, [a], [b], [out], _stats=stats)
  assert sentinels == {0: {-1, 0}}
  # Linear in depth * |sentinel tags| (at most 3 tags per var), never exponential 2^20.
  assert stats["var_expansions"] <= 3 * (depth + 1)
  assert stats["work_pops"] <= 20 * (depth + 1)

  # Confirm full combiner analysis also completes cleanly and proves associativity for max
  # when the `-inf` branch matches `max(-inf, b) == b` (or rejects when non-associative).
  out_assoc = ir.Prim("select", (cond, ir.Prim("max", (a, b), f), ir.Prim("max", (a, b), f)), f)
  (law_assoc,) = ap.analyze_combiner_ir(block, [a], [b], [out_assoc], use_cache=False)
  assert law_assoc.associative


@pytest.mark.parametrize("backend", ["c", "multicore"])
def test_issue_380_intermediate_nan_from_infinity_scan_and_reduce(backend):
  """Regression test for #380: an intermediate NaN produced from infinite operands
  (e.g. `a - a` with `a = -inf`, `a * 0`, `a / a`, or overflowed `(a+a)-(a+a)`) must
  reject false associativity proofs and preserve exact left-to-right scan/reduce prefixes."""
  from parakeet.syntax import ir
  from parakeet.transforms import algebraic_properties as ap

  def combine(a, b):
    if not np.isnan(a) and np.isnan(a - a):
      return np.float32(2) * b
    return np.maximum(a, b)

  @par.jit
  def prefixes(x):
    return par.scan(combine, x)

  @par.jit
  def reduced(x):
    return par.reduce(combine, x)

  # 1. Three-element witness and scalar IR law-analysis rejection
  with np.errstate(invalid="ignore"):
    assert combine(combine(np.float32(-np.inf), np.float32(2)), np.float32(3)) == np.float32(4)
    assert combine(np.float32(-np.inf), combine(np.float32(2), np.float32(3))) == np.float32(6)

  f = ap.Float32
  a, b = ir.Var("a", f), ir.Var("b", f)
  c = lambda v: ir.Const(float(v), f)  # noqa: E731
  d = ir.Var("d", f)
  cond_cases = [
    (
      [],
      ir.Prim(
        "and",
        (
          ir.Prim("not", (ir.Prim("isnan", (a,), ap.Bool),), ap.Bool),
          ir.Prim("isnan", (ir.Prim("sub", (a, a), f),), ap.Bool),
        ),
        ap.Bool,
      ),
    ),
    ([ir.Assign(d, ir.Prim("sub", (a, a), f))], ir.Prim("ne", (d, c(0.0)), ap.Bool)),
    ([], ir.Prim("ne", (ir.Prim("sub", (a, a), f), ir.Prim("sub", (a, a), f)), ap.Bool)),
    ([], ir.Prim("ne", (ir.Prim("mul", (a, c(0.0)), f), c(0.0)), ap.Bool)),
    ([], ir.Prim("ne", (ir.Prim("div", (a, a), f), c(1.0)), ap.Bool)),
    (
      [],
      ir.Prim(
        "ne",
        (ir.Prim("sub", (ir.Prim("add", (a, a), f), ir.Prim("add", (a, a), f)), f), c(0.0)),
        ap.Bool,
      ),
    ),
  ]
  for blk, cond in cond_cases:
    out = ir.Prim("select", (cond, ir.Prim("mul", (c(2), b), f), ir.Prim("max", (a, b), f)), f)
    (law,) = ap.analyze_combiner_ir(blk, [a], [b], [out], use_cache=False)
    assert not law.associative

  # 2. Public scan check comparing every prefix across all 4,096 elements
  x = np.full(4096, -np.inf, dtype=np.float32)
  x[2048] = np.float32(2)
  x[2049:] = np.float32(3)
  expected = x.copy()
  with np.errstate(invalid="ignore"):
    for i in range(1, len(x)):
      expected[i] = combine(expected[i - 1], x[i])
  with par.options(backend=backend, blas=False, verify=True):
    got = prefixes(x)
  np.testing.assert_array_equal(got, expected)

  # 3. Large reduction check (131,072 elements)
  x_big = np.full(131072, -np.inf, dtype=np.float32)
  x_big[65536] = np.float32(2)
  x_big[65537:] = np.float32(3)
  with par.options(backend=backend, blas=False, verify=True):
    got_red = reduced(x_big)
  assert got_red == np.float32(4.0)
