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


def test_algebraic_rewrites_soundness_dedup_init_mutation_empty_and_select():
  """Regression tests for Issue #223 Bug #5(a)-(e)."""
  rng = np.random.default_rng(223)

  # 5(a): Equal total-reduction dedup rejects non-identity init, mutation, and non-full traversal
  X = rng.normal(size=(8, 8)).astype(np.float64)

  @par.jit
  def diff_inner_init(x):
    a = x.sum(axis=0, initial=10.0)
    b = x.sum(axis=1)
    return a.sum(), b.sum()

  @par.jit
  def diff_outer_init(x):
    a = x.sum(axis=0)
    b = x.sum(axis=1)
    return a.sum(initial=5.0), b.sum(initial=100.0)

  @par.jit
  def mutated_between_marginals(x):
    a = x.sum(axis=0)
    x[0, 0] = 999.0
    b = x.sum(axis=1)
    return a.sum(), b.sum()

  @par.jit
  def mutated_marginal(x):
    a = x.sum(axis=0)
    b = x.sum(axis=1)
    a[0] = 500.0
    return a.sum(), b.sum()

  ga, gb = diff_inner_init(X)
  np.testing.assert_allclose(ga, X.sum(axis=0, initial=10.0).sum(), rtol=1e-12)
  np.testing.assert_allclose(gb, X.sum(axis=1).sum(), rtol=1e-12)

  ga, gb = diff_outer_init(X)
  np.testing.assert_allclose(ga, X.sum(axis=0).sum(initial=5.0), rtol=1e-12)
  np.testing.assert_allclose(gb, X.sum(axis=1).sum(initial=100.0), rtol=1e-12)

  X_mut = X.copy()
  ga, gb = mutated_between_marginals(X_mut)
  X_ref = X.copy()
  ra = X_ref.sum(axis=0).sum()
  X_ref[0, 0] = 999.0
  rb = X_ref.sum(axis=1).sum()
  np.testing.assert_allclose(ga, ra, rtol=1e-12)
  np.testing.assert_allclose(gb, rb, rtol=1e-12)

  ga, gb = mutated_marginal(X)
  a_ref = X.sum(axis=0)
  a_ref[0] = 500.0
  np.testing.assert_allclose(ga, a_ref.sum(), rtol=1e-12)
  np.testing.assert_allclose(gb, X.sum(axis=1).sum(), rtol=1e-12)

  # 5(a) IR-level test: diagonal load X[i, i] must NOT be deduplicated with full marginal
  from parakeet.ndtypes import BufType, Float64, Int64
  from parakeet.syntax import ir, ops
  from parakeet.transforms.algebraic_rewrites import _deduplicate_equal_total_reductions

  f_sc = ir.Scope("function")
  x_buf = ir.Var("x", BufType(Float64))
  x_off = ir.Var("x_off", Int64)
  n_dim = ir.Var("n", Int64)
  a_buf = ir.Var("a", BufType(Float64))
  b_buf = ir.Var("b", BufType(Float64))
  f_sc.owned.extend([a_buf, b_buf])
  # a[j] = sum_i X[i, j] (full marginal)
  s_a = ir.Scope("loop", f_sc)
  ja, ia = ir.Var("ja", Int64), ir.Var("ia", Int64)
  ra_res = ir.Var("ra", Float64)
  ra_a, ra_b = ir.Var("aa", Float64), ir.Var("ab", Float64)
  idx_full = ops.iadd(x_off, ops.iadd(ops.imul(ia, n_dim), ja))
  fold_a = ir.Fold(
    ra_res,
    ir.Load(x_buf, idx_full),
    ra_a,
    ra_b,
    [],
    ops.prim("add", (ra_a, ra_b), Float64),
    ir.Const(0.0, Float64),
    "add",
    None,
  )
  map_a = ir.IndexMap(
    (n_dim,),
    (ja,),
    [ir.IndexReduce((n_dim,), (ia,), [], [fold_a], ir.Scope("loop", s_a), s_a), ir.Store(a_buf, ja, ra_res)],
    s_a,
  )
  # b[i] = sum_j X[i, i] (diagonal-only, NOT full marginal!)
  s_b = ir.Scope("loop", f_sc)
  ib, jb = ir.Var("ib", Int64), ir.Var("jb", Int64)
  rb_res = ir.Var("rb", Float64)
  rb_a, rb_b = ir.Var("ba", Float64), ir.Var("bb", Float64)
  idx_diag = ops.iadd(x_off, ops.iadd(ops.imul(ib, n_dim), ib))
  fold_b = ir.Fold(
    rb_res,
    ir.Load(x_buf, idx_diag),
    rb_a,
    rb_b,
    [],
    ops.prim("add", (rb_a, rb_b), Float64),
    ir.Const(0.0, Float64),
    "add",
    None,
  )
  map_b = ir.IndexMap(
    (n_dim,),
    (ib,),
    [ir.IndexReduce((n_dim,), (jb,), [], [fold_b], ir.Scope("loop", s_b), s_b), ir.Store(b_buf, ib, rb_res)],
    s_b,
  )
  # Totals over a and b
  ta_i, ta_res, ta_a, ta_b = ir.Var("tai", Int64), ir.Var("ta", Float64), ir.Var("taa", Float64), ir.Var("tab", Float64)
  tb_i, tb_res, tb_a, tb_b = ir.Var("tbi", Int64), ir.Var("tb", Float64), ir.Var("tba", Float64), ir.Var("tbb", Float64)
  red_ta = ir.IndexReduce(
    (n_dim,),
    (ta_i,),
    [],
    [
      ir.Fold(
        ta_res,
        ir.Load(a_buf, ta_i),
        ta_a,
        ta_b,
        [],
        ops.prim("add", (ta_a, ta_b), Float64),
        ir.Const(0.0, Float64),
        "add",
        None,
      )
    ],
    ir.Scope("loop", f_sc),
    f_sc,
  )
  red_tb = ir.IndexReduce(
    (n_dim,),
    (tb_i,),
    [],
    [
      ir.Fold(
        tb_res,
        ir.Load(b_buf, tb_i),
        tb_a,
        tb_b,
        [],
        ops.prim("add", (tb_a, tb_b), Float64),
        ir.Const(0.0, Float64),
        "add",
        None,
      )
    ],
    ir.Scope("loop", f_sc),
    f_sc,
  )
  diag_fn = ir.Function(
    "diag_check",
    [ir.ArrayParam(x_buf, x_off, (n_dim, n_dim), None)],
    [ir.Alloc(a_buf, n_dim, False), map_a, ir.Alloc(b_buf, n_dim, False), map_b, red_ta, red_tb],
    [ta_res, tb_res],
    f_sc,
  )
  assert _deduplicate_equal_total_reductions(diag_fn) is False

  # 5(b): Dual-marginal fusion rejects non-identity initial=10.0
  S = rng.normal(scale=0.5, size=(150, 32)).astype(np.float64)

  @par.jit
  def dual_with_initial(scores):
    w = np.exp(scores)
    return w.sum(axis=0, initial=10.0), w.sum(axis=1, initial=10.0)

  spec_init = dual_with_initial.specialize(S)
  assert "dual_part" not in spec_init.ir
  c0, c1 = dual_with_initial(S)
  W = np.exp(S)
  np.testing.assert_allclose(c0, W.sum(axis=0, initial=10.0), rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(c1, W.sum(axis=1, initial=10.0), rtol=1e-11, atol=1e-11)

  # 5(c): Intervening mutation blocks contraction-marginal, contraction-scan, and terminal-scan motion
  A0 = rng.normal(size=(16, 8)).astype(np.float64)
  B0 = rng.normal(size=(8, 12)).astype(np.float64)
  v0 = rng.normal(size=(16,)).astype(np.float64)

  @par.jit
  def mutate_before_marginal(a, b):
    y = a @ b
    a[0, 0] = 999.0
    return y.sum(axis=0)

  @par.jit
  def mutate_before_scan(a, b):
    y = a @ b
    a[0, 0] = 999.0
    return np.cumsum(y, axis=0)

  @par.jit
  def mutate_before_terminal_scan(x):
    s = np.cumsum(x)
    x[0] = 999.0
    return s[-1]

  with par.options(blas=False):
    got_m = mutate_before_marginal(A0.copy(), B0.copy())
    got_s = mutate_before_scan(A0.copy(), B0.copy())
  got_t = mutate_before_terminal_scan(v0.copy())
  np.testing.assert_allclose(got_m, (A0 @ B0).sum(axis=0), rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(got_s, np.cumsum(A0 @ B0, axis=0), rtol=1e-11, atol=1e-11)
  np.testing.assert_allclose(got_t, np.cumsum(v0)[-1], rtol=1e-11, atol=1e-11)

  # 5(d): Empty-axis 0 * inf guard in contraction-marginal pushdown
  @par.jit
  def mm_sum0(a, b):
    y = a @ b
    return y.sum(axis=0)

  @par.jit
  def mm_sum1(a, b):
    y = a @ b
    return y.sum(axis=1)

  @par.jit
  def mm_sum_all(a, b):
    y = a @ b
    return y.sum()

  with par.options(blas=False):
    a_empty = np.zeros((0, 4), dtype=np.float64)
    b_inf = np.full((4, 3), np.inf, dtype=np.float64)
    np.testing.assert_array_equal(mm_sum0(a_empty, b_inf), np.zeros(3, dtype=np.float64))
    assert mm_sum_all(a_empty, b_inf) == 0.0

    a_inf = np.full((3, 4), np.inf, dtype=np.float64)
    b_empty = np.zeros((4, 0), dtype=np.float64)
    np.testing.assert_array_equal(mm_sum1(a_inf, b_empty), np.zeros(3, dtype=np.float64))
    assert mm_sum_all(a_inf, b_empty) == 0.0

  # 5(e): _is_last_index Case B must verify select condition tests f_br, not an unrelated flag
  @par.jit
  def conditional_scan_index(x, flag):
    s = np.cumsum(x)
    idx = 0 if flag < 0 else (len(x) - 1)
    return s[idx]

  v_chk = np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float64)
  assert conditional_scan_index(v_chk, -1) == 1.0
  assert conditional_scan_index(v_chk, 1) == 15.0

  # Unit-axis strided ArrayParam (len(p.strides) == 1 with stride_axes=(0,)) must not crash dedup
  X_wide = rng.normal(size=(8, 12)).astype(np.float64)
  X_unit_inner = X_wide[:, :6]  # inner-unit strided view: layout U(1), len(strides) == 1

  @par.jit
  def dual_totals(x):
    a = x.sum(axis=0)
    b = x.sum(axis=1)
    return a.sum(), b.sum()

  g0, g1 = dual_totals(X_unit_inner)
  np.testing.assert_allclose(g0, X_unit_inner.sum(), rtol=1e-12)
  np.testing.assert_allclose(g1, X_unit_inner.sum(), rtol=1e-12)
