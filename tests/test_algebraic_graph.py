"""Tests for core AlgebraicGraph lifting, cross-statement relations, and algebraic rewrites."""

from __future__ import annotations

import numpy as np

import parakeet as par
from parakeet import (
  AlgebraicGraph,
  EqualReduction,
  ExpandExpr,
  Normalized,
  RecurrenceExpr,
  ReduceExpr,
  Separable,
  SharedInputs,
)


# ---------------------------------------------------------------------------
# 1. Core AlgebraicGraph lifting & relations
# ---------------------------------------------------------------------------


def test_index_only_coord_map_and_reduce():
  def sum_squares(n):
    return par.reduce(par.add, par.imap(lambda i: i * i, (n,)))

  summary = par.inspect_algebraic_properties(sum_squares, 16)
  g = summary.graph
  assert isinstance(g, AlgebraicGraph)
  reds = [n for n in g.nodes.values() if isinstance(n, ReduceExpr)]
  assert len(reds) == 1
  assert reds[0].uses_coords is True
  assert reds[0].op == "add"


def test_overlapping_multi_input_reductions_and_tuple_composition():
  def two_reds(X, Y, Z, A, B):
    r1 = par.reduce(par.add, X, Y, Z, map=lambda x, y, z: x * y + z)
    r2 = par.reduce(np.logaddexp, X, Y, A, B, map=lambda x, y, a, b: x + y + a * b)
    return r1, r2

  arr = np.ones(16, dtype=np.float64)
  s = par.inspect_algebraic_properties(two_reds, arr, arr, arr, arr, arr)
  g = s.graph
  assert isinstance(g, AlgebraicGraph)
  reds = [n for n in g.nodes.values() if isinstance(n, ReduceExpr)]
  assert len(reds) == 2
  assert set(reds[0].sources) == {"X", "Y", "Z"}
  assert set(reds[1].sources) == {"X", "Y", "A", "B"}
  shared = [r for r in g.relations if isinstance(r, SharedInputs)]
  assert any(set(r.shared_sources) == {"X", "Y"} for r in shared)
  assert "SharedInputs" in str(s)


def test_dual_marginal_equal_reduction_normalization_and_separable():
  def total_both(X):
    a = X.sum(axis=0)
    b = X.sum(axis=1)
    return a.sum(), b.sum()

  X = np.ones((8, 12), dtype=np.float64)
  s_eq = par.inspect_algebraic_properties(total_both, X)
  eq_rels = [r for r in s_eq.graph.relations if isinstance(r, EqualReduction)]
  assert len(eq_rels) == 1
  assert eq_rels[0].root_source == "X"
  assert eq_rels[0].op == "add"
  assert eq_rels[0].elim_axes == (0, 1)

  # Row normalization: P = X / X.sum(axis=1)[:, None]
  def row_norm(M):
    denom = M.sum(axis=1)
    return M / denom[:, None]

  s_norm = par.inspect_algebraic_properties(row_norm, X)
  norm_rels = [r for r in s_norm.graph.relations if isinstance(r, Normalized)]
  assert any(r.op == "add" and r.axis == 1 and r.constant == 1.0 for r in norm_rels)

  # Separable outer product: u[:, None] * v[None, :]
  def outer_prod(u, v):
    return u[:, None] * v[None, :]

  s_sep = par.inspect_algebraic_properties(outer_prod, np.ones(8), np.ones(12))
  sep_rels = [r for r in s_sep.graph.relations if isinstance(r, Separable)]
  assert any(r.combine_op == "mul" and set(r.factor_sources) == {"u", "v"} for r in sep_rels)


def test_unified_recurrence_and_expand_nodes():
  # 1D scan -> RecurrenceExpr with offsets ((-1,),)
  s_scan = par.inspect_algebraic_properties(lambda x: np.cumsum(x), np.ones(16, dtype=np.float64))
  recs = [n for n in s_scan.graph.nodes.values() if isinstance(n, RecurrenceExpr)]
  assert len(recs) == 1
  assert recs[0].offsets == ((-1,),)

  # Filter -> ExpandExpr(is_filter=True)
  s_flt = par.inspect_algebraic_properties(lambda x: x[x > 0.0], np.ones(16, dtype=np.float64))
  exps = [n for n in s_flt.graph.nodes.values() if isinstance(n, ExpandExpr)]
  assert len(exps) == 1
  assert exps[0].is_filter is True


# ---------------------------------------------------------------------------
# 2. Cross-statement algebraic rewrites (end-to-end execution + IR checks)
# ---------------------------------------------------------------------------


def test_contraction_marginal_pushdown_across_statements_and_helpers():
  rng = np.random.default_rng(11)
  A = rng.normal(size=(32, 16)).astype(np.float64)
  B = rng.normal(size=(16, 24)).astype(np.float64)

  def helper_mm(x, y):
    return x @ y

  @par.jit
  def mm_sum0(x, y):
    z = helper_mm(x, y)
    return z.sum(axis=0)

  @par.jit
  def mm_sum1(x, y):
    z = helper_mm(x, y)
    return z.sum(axis=1)

  @par.jit
  def mm_sum_all(x, y):
    z = helper_mm(x, y)
    return z.sum()

  with par.options(blas=False):
    s0 = mm_sum0.specialize(A, B)
    s1 = mm_sum1.specialize(A, B)
    sa = mm_sum_all.specialize(A, B)
    assert "marg_a" in s0.ir
    assert "marg_b" in s1.ir
    assert "marg_a" in sa.ir and "marg_b" in sa.ir
    np.testing.assert_allclose(mm_sum0(A, B), (A @ B).sum(axis=0), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(mm_sum1(A, B), (A @ B).sum(axis=1), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(mm_sum_all(A, B), (A @ B).sum(), rtol=1e-11, atol=1e-11)


def test_contraction_scan_pushdown():
  rng = np.random.default_rng(19)
  A = rng.normal(size=(24, 8)).astype(np.float64)
  B = rng.normal(size=(8, 20)).astype(np.float64)

  @par.jit
  def mm_cumsum0(x, y):
    z = x @ y
    return np.cumsum(z, axis=0)

  @par.jit
  def mm_cumsum1(x, y):
    z = x @ y
    return np.cumsum(z, axis=1)

  with par.options(blas=False):
    s0 = mm_cumsum0.specialize(A, B)
    s1 = mm_cumsum1.specialize(A, B)
    assert "scan_a" in s0.ir
    assert "scan_b" in s1.ir
    np.testing.assert_allclose(mm_cumsum0(A, B), np.cumsum(A @ B, axis=0), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(mm_cumsum1(A, B), np.cumsum(A @ B, axis=1), rtol=1e-11, atol=1e-11)


def test_terminal_scan_elimination_and_equal_total_dedup():
  rng = np.random.default_rng(23)
  x = rng.normal(size=256).astype(np.float64)

  @par.jit
  def last_cumsum(a):
    s = np.cumsum(a)
    return s[len(a) - 1]

  @par.jit
  def last_neg_idx(a):
    s = np.cumsum(a)
    return s[-1]

  for fn in (last_cumsum, last_neg_idx):
    spec = fn.specialize(x)
    assert "scan_" not in spec.ir
    np.testing.assert_allclose(fn(x), np.sum(x), rtol=1e-12, atol=1e-12)

  # Equal total reduction deduplication
  M = rng.normal(size=(32, 24)).astype(np.float64)

  @par.jit
  def both_totals(m):
    a = m.sum(axis=0)
    b = m.sum(axis=1)
    return a.sum(), b.sum()

  t0, t1 = both_totals(M)
  np.testing.assert_allclose(t0, M.sum(), rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(t1, M.sum(), rtol=1e-12, atol=1e-12)


def test_single_pass_dual_marginal_fusion():
  rng = np.random.default_rng(31)
  S = rng.normal(scale=0.5, size=(150, 96)).astype(np.float64)

  @par.jit
  def dual_exp_marginals(scores):
    w = np.exp(scores)
    return w.sum(axis=0), w.sum(axis=1)

  spec = dual_exp_marginals.specialize(S)
  assert "dual_part" in spec.ir
  col_s, row_s = dual_exp_marginals(S)
  W = np.exp(S)
  np.testing.assert_allclose(col_s, W.sum(axis=0), rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(row_s, W.sum(axis=1), rtol=1e-11, atol=1e-11)

  # Edge case: 0 rows
  empty = np.zeros((0, 16), dtype=np.float64)
  ec, er = dual_exp_marginals(empty)
  np.testing.assert_array_equal(ec, np.zeros(16, dtype=np.float64))
  np.testing.assert_array_equal(er, np.zeros(0, dtype=np.float64))


def test_multi_rank_reductions_and_4d_attention_graph():
  rng = np.random.default_rng(42)

  # 1. Mixed-rank (3D + 2D + 1D) overlapping reductions with np.logaddexp along single int axis
  def multi_rank_lse(X_3d, Y_2d, Z_1d, A_2d, B_3d):
    r1 = (X_3d * Y_2d[None, :, :] + Z_1d[None, None, :]).sum(axis=2)
    r2 = par.reduce(
      np.logaddexp,
      X_3d[:, :, :, None] + Y_2d[None, :, :, None] + A_2d[:, :, None, None] + B_3d[:, :, None, :],
      axis=2,
    )
    return r1, r2

  X3 = rng.normal(size=(2, 4, 6)).astype(np.float32)
  Y2 = rng.normal(size=(4, 6)).astype(np.float32)
  Z1 = rng.normal(size=(6,)).astype(np.float32)
  A2 = rng.normal(size=(2, 4)).astype(np.float32)
  B3 = rng.normal(size=(2, 4, 3)).astype(np.float32)

  summary = par.inspect_algebraic_properties(multi_rank_lse, X3, Y2, Z1, A2, B3)
  g = summary.graph
  assert isinstance(g.nodes["out[0]"], ReduceExpr)
  assert isinstance(g.nodes["out[1]"], ReduceExpr)
  assert g.nodes["out[1]"].semiring is not None
  assert (g.nodes["out[1]"].semiring.add_op, g.nodes["out[1]"].semiring.mul_op) == ("logaddexp", "add")
  assert any(isinstance(r, SharedInputs) and set(r.shared_sources) >= {"X_3d", "Y_2d"} for r in g.relations)

  # Execute compiled multi-rank logaddexp reduction and verify numerical match
  got_r1, got_r2 = par.jit(multi_rank_lse)(X3, Y2, Z1, A2, B3)
  ref_r1 = (X3 * Y2[None, :, :] + Z1[None, None, :]).sum(axis=2)
  ref_t = X3[:, :, :, None] + Y2[None, :, :, None] + A2[:, :, None, None] + B3[:, :, None, :]
  ref_r2 = np.logaddexp.reduce(ref_t, axis=2)
  np.testing.assert_allclose(got_r1, ref_r1, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(got_r2, ref_r2, rtol=1e-5, atol=1e-5)

  # 2. Mixed-rank (4D + 3D + 2D + 1D) attention exposes inner contractions and 4D axis-3 normalization
  def attention_4d(Q, K, V, mask_2d, bias_3d, head_w_1d):
    scores = (Q @ K.transpose(0, 1, 3, 2)) + bias_3d[None, :, :, :]
    scores = np.where(mask_2d[None, None, :, :], scores, -1e9)
    m = scores.max(axis=-1, keepdims=True)
    e = np.exp(scores - m)
    probs = e / e.sum(axis=-1, keepdims=True)
    out = probs @ V
    return (out * head_w_1d[None, :, None, None]).sum(axis=1)

  Q = rng.normal(size=(2, 3, 4, 8)).astype(np.float32)
  K = rng.normal(size=(2, 3, 4, 8)).astype(np.float32)
  V = rng.normal(size=(2, 3, 4, 8)).astype(np.float32)
  mask2 = np.ones((4, 4), dtype=np.bool_)
  bias3 = rng.normal(size=(3, 4, 4)).astype(np.float32)
  hw1 = rng.normal(size=(3,)).astype(np.float32)

  att_summary = par.inspect_algebraic_properties(attention_4d, Q, K, V, mask2, bias3, hw1)
  att_g = att_summary.graph
  semiring_reds = [n for n in att_g.nodes.values() if isinstance(n, ReduceExpr) and n.semiring is not None]
  assert len(semiring_reds) >= 2
  assert any(isinstance(r, Normalized) and r.op == "add" and r.axis == 3 and r.constant == 1.0 for r in att_g.relations)
