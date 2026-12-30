"""Tests for StreamedAxis algebraic StreamPlan decomposition and execution (#765)."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.arrow import ArrowStreamSource, Table
from parakeet.runtime.engine import SpillableGroupMap, get_execution_engine
from parakeet.transforms.algebraic_graph import StreamedAxis
from parakeet.transforms.streaming_plan import (
  NonRewindableStreamError,
  NonStreamableError,
  PredicateClause,
  StreamingCombiner,
  analyze_stream_plan,
  global_argmax_combiner,
  gram_matrix_combiner,
  logsumexp_combiner,
  stream_prefix_scan,
  stream_reduce,
  stream_two_pass,
  topk_combiner,
  welford_combiner,
)


def _lower_ir(fn, *args):
  with par.options(backend="c", verify=False):
    return fn.specialize(*args)


def test_stream_plan_classifies_chunk_local_map_and_filter() -> None:
  @par.jit
  def scale_and_filter(x):
    y = x * np.float32(2.0) + np.float32(1.0)
    return y[y > np.float32(0.0)]

  sample = np.linspace(-2.0, 2.0, 64, dtype=np.float32)
  fn_ir = _lower_ir(scale_and_filter, sample)
  plan = analyze_stream_plan(fn_ir)
  assert plan.mode == "chunk_local"
  assert plan.num_passes == 1
  assert isinstance(plan.stream_axis, StreamedAxis)
  assert any(st.kind == "filter" for st in plan.stages)


def test_stream_plan_classifies_scalar_and_custom_user_monoid_reduce() -> None:
  @par.jit
  def sum_reduce(x):
    return np.sum(x)

  @par.jit
  def custom_user_monoid(x):
    # Custom associative/commutative user combiner: (a + b + a*b) is associative & commutative!
    return par.reduce(lambda a, b: a + b + a * b, x, init=np.float64(0.0))

  sample = np.linspace(0.01, 0.05, 32, dtype=np.float64)
  p_sum = analyze_stream_plan(_lower_ir(sum_reduce, sample))
  assert p_sum.mode == "monoid_reduce"
  assert any(st.witness in ("CommAssoc", "Assoc") for st in p_sum.stages)

  p_custom = analyze_stream_plan(_lower_ir(custom_user_monoid, sample))
  assert p_custom.mode == "monoid_reduce"
  assert any(st.kind == "reduce" and st.witness in ("CommAssoc", "Assoc") for st in p_custom.stages)

  # Execute the same custom user monoid over variable-size chunks and check exact parity
  def _comb(a: float, b: float) -> float:
    return a + b + a * b

  chunks = [sample[:7], sample[7:21], sample[21:]]
  comb = StreamingCombiner(
    init=lambda: 0.0,
    update_chunk=lambda st, ch, _off: _comb(st, float(custom_user_monoid(ch))),
    merge_states=_comb,
  )
  got = stream_reduce(chunks, comb)
  ref = float(custom_user_monoid(sample))
  assert got == pytest.approx(ref, rel=1e-12, abs=1e-12)


def test_stream_plan_welford_logsumexp_global_argmax_topk_and_gram() -> None:
  rng = np.random.default_rng(765)
  full = rng.standard_normal(500).astype(np.float64) * 5.0 + 12.0
  # Inject an exact tie in global maximum across two different chunks to verify lowest-index tie break
  full[42] = 999.5
  full[317] = 999.5

  splits = [0, 17, 89, 250, 333, 500]
  tables = [Table({"x": full[a:b]}) for a, b in zip(splits[:-1], splits[1:], strict=True)]
  src = ArrowStreamSource.from_tables(tables, rewindable=True, prefetch=2)

  # 1. Welford (count, mean, M2) variance parity
  mean_s, var_s = stream_reduce(src, welford_combiner("x"))
  assert mean_s == pytest.approx(float(np.mean(full)), rel=1e-12, abs=1e-12)
  assert var_s == pytest.approx(float(np.var(full)), rel=1e-12, abs=1e-12)

  # 2. Rescaled-monoid logsumexp parity (including large values)
  src.rewind()
  big_tables = [Table({"x": full[a:b] + 500.0}) for a, b in zip(splits[:-1], splits[1:], strict=True)]
  src_big = ArrowStreamSource.from_tables(big_tables, rewindable=True, prefetch=2)
  lse_s = stream_reduce(src_big, logsumexp_combiner("x"))
  m_ref = float(np.max(full + 500.0))
  lse_ref = m_ref + float(np.log(np.sum(np.exp((full + 500.0) - m_ref))))
  assert lse_s == pytest.approx(lse_ref, rel=1e-12, abs=1e-12)

  # 3. Exact global argmax with global_row_offset + tie breaking
  src.rewind()
  best_val, best_idx = stream_reduce(src, global_argmax_combiner("x"))
  assert best_val == 999.5
  assert best_idx == 42

  # 4. Bounded Top-K heap merge
  src.rewind()
  top_vals, top_idxs = stream_reduce(src, topk_combiner(5, "x"))
  expected_order = np.lexsort((np.arange(len(full)), -full))[:5]
  np.testing.assert_allclose(top_vals, full[expected_order], rtol=0.0, atol=0.0)
  np.testing.assert_array_equal(top_idxs, expected_order)

  # 5. Out-of-core Gram matrix X.T @ X and X.T @ y in O(d^2) memory
  X = rng.standard_normal((400, 6)).astype(np.float64)
  y = rng.standard_normal(400).astype(np.float64)
  g_splits = [0, 31, 140, 275, 400]
  g_tables = [
    Table({f"f{j}": X[a:b, j] for j in range(6)} | {"y": y[a:b]})
    for a, b in zip(g_splits[:-1], g_splits[1:], strict=True)
  ]
  g_src = ArrowStreamSource.from_tables(g_tables, rewindable=True, prefetch=2)
  xtx, xty = stream_reduce(g_src, gram_matrix_combiner([f"f{j}" for j in range(6)], y_col="y"))
  np.testing.assert_allclose(xtx, X.T @ X, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(xty, X.T @ y, rtol=1e-12, atol=1e-12)


def test_stream_plan_prefix_scan_and_groupby_scatter() -> None:
  @par.jit
  def cumsum_fn(x):
    return np.cumsum(x)

  @par.jit
  def groupby_sum_fn(keys, vals):
    return par.scatter_reduce(16, keys, vals, init=np.float64(0.0), op=lambda a, b: a + b)

  x = np.arange(1, 101, dtype=np.float64)
  k = np.arange(100, dtype=np.int64) % 16

  p_scan = analyze_stream_plan(_lower_ir(cumsum_fn, x))
  assert p_scan.mode == "prefix_scan"
  assert any(st.kind == "scan" and st.state_kind == "carry" for st in p_scan.stages)

  p_grp = analyze_stream_plan(_lower_ir(groupby_sum_fn, k, x))
  assert p_grp.mode == "monoid_reduce"
  assert any(st.kind == "scatter" for st in p_grp.stages)

  # Streaming prefix scan parity across variable chunks
  chunks = [x[:13], x[13:57], x[57:]]
  out_chunks = stream_prefix_scan(
    chunks,
    chunk_scan=lambda c: np.cumsum(c),
    apply_carry=lambda carry, sc: sc + carry,
    extract_carry=lambda sc: sc[-1],
  )
  np.testing.assert_allclose(np.concatenate(out_chunks), np.cumsum(x), rtol=0.0, atol=0.0)


def test_stream_plan_two_pass_zscore_and_non_rewindable_error() -> None:
  @par.jit
  def center(x):
    return x - np.mean(x)

  @par.jit
  def zscore(x):
    mu = np.mean(x)
    sd = np.sqrt(np.mean((x - mu) ** np.float64(2.0)))
    return (x - mu) / sd

  x = np.linspace(-10.0, 25.0, 200, dtype=np.float64)
  c_plan = analyze_stream_plan(_lower_ir(center, x), rewindable=True)
  assert c_plan.mode == "two_pass"
  assert c_plan.num_passes == 2

  ir_fn = _lower_ir(zscore, x)

  plan = analyze_stream_plan(ir_fn, rewindable=True)
  assert plan.mode == "two_pass"
  assert plan.num_passes == 3
  assert len(plan.pass1_nodes) >= 1

  with pytest.raises(NonRewindableStreamError) as exc_nr:
    analyze_stream_plan(ir_fn, rewindable=False)
  assert exc_nr.value.required_passes == 3

  # End-to-end 2-pass streaming z-score via rewind()
  splits = [0, 23, 91, 160, 200]
  tables = [Table({"x": x[a:b]}) for a, b in zip(splits[:-1], splits[1:], strict=True)]
  src = ArrowStreamSource.from_tables(tables, rewindable=True, prefetch=2)
  z_chunks = stream_two_pass(
    src,
    pass1_combiner=welford_combiner("x"),
    pass2_chunk_map=lambda ch, stats, _off: (np.asarray(ch["x"]) - stats[0]) / np.sqrt(stats[1]),
  )
  ref_z = (x - np.mean(x)) / np.std(x)
  np.testing.assert_allclose(np.concatenate(z_chunks), ref_z, rtol=1e-12, atol=1e-12)

  # Non-rewindable source raises NonRewindableStreamError cleanly
  pipe = ArrowStreamSource.from_tables(tables, rewindable=False, prefetch=1)
  with pytest.raises(NonRewindableStreamError):
    stream_two_pass(
      pipe,
      pass1_combiner=welford_combiner("x"),
      pass2_chunk_map=lambda ch, stats, _off: ch["x"],
    )


def test_stream_plan_rejects_global_sort_and_cross_chunk_gather() -> None:
  @par.jit
  def global_sort_fn(x):
    return np.sort(x)

  @par.jit
  def random_gather_fn(x, idx):
    return x[idx]

  x = np.linspace(1.0, 10.0, 64, dtype=np.float32)
  idx = np.arange(63, -1, -1, dtype=np.int64)

  with pytest.raises(NonStreamableError) as exc_sort:
    analyze_stream_plan(_lower_ir(global_sort_fn, x))
  assert exc_sort.value.blocking_ops

  with pytest.raises(NonStreamableError) as exc_gather:
    analyze_stream_plan(_lower_ir(random_gather_fn, x, idx), streamed_param_names=["x"])
  assert any("gather" in b for b in exc_gather.value.blocking_ops)

  # Non-throwing inspection mode reports mode == "non_streamable" with exact blocking_ops
  plan_inspect = analyze_stream_plan(_lower_ir(global_sort_fn, x), raise_on_error=False)
  assert plan_inspect.mode == "non_streamable"
  assert plan_inspect.blocking_ops


def test_predicate_clause_conservative_row_group_pruning_and_spillable_groupmap() -> None:
  c_ge = PredicateClause("ts", "ge", 100)
  assert not c_ge.may_match_stats(0, 99)
  assert c_ge.may_match_stats(50, 100)
  assert c_ge.may_match_stats(None, None)  # conservative on missing stats

  c_eq = PredicateClause("region", "eq", 3)
  assert not c_eq.may_match_stats(0, 2)
  assert not c_eq.may_match_stats(4, 9)
  assert c_eq.may_match_stats(2, 5)

  # SpillableGroupMap with arbitrary custom associative tuple combiner (sum, count, max)
  def _merge_stats(a: tuple[float, int, float], b: tuple[float, int, float]) -> tuple[float, int, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] if a[2] >= b[2] else b[2])

  gmap = SpillableGroupMap(watermark_bytes=320, merge_value=_merge_stats, entry_bytes=64, spill_to_disk=True)
  rng = np.random.default_rng(7651)
  keys = rng.integers(0, 40, size=500)
  vals = rng.standard_normal(500)
  gmap.update_entries((int(k), (float(v), 1, float(v))) for k, v in zip(keys, vals, strict=True))
  assert gmap.spill_count >= 3
  assert gmap.peak_active_bytes <= 320
  merged = gmap.finalize_merged()

  ref: dict[int, tuple[float, int, float]] = {}
  for k, v in zip(keys, vals, strict=True):
    ik, fv = int(k), float(v)
    ref[ik] = _merge_stats(ref[ik], (fv, 1, fv)) if ik in ref else (fv, 1, fv)
  assert set(merged.keys()) == set(ref.keys())
  for k in ref:
    assert merged[k][0] == pytest.approx(ref[k][0], rel=1e-12, abs=1e-12)
    assert merged[k][1] == ref[k][1]
    assert merged[k][2] == pytest.approx(ref[k][2], rel=1e-12, abs=1e-12)

  # Verify ExecutionEngine 3-stage overlap stats tracking (host callbacks do not inflate gpu_updates)
  eng = get_execution_engine()
  state, stats = eng.run_streaming_3stage(
    [np.ones(10, dtype=np.float32), np.ones(25, dtype=np.float32)],
    init_state=lambda: 0.0,
    update_chunk=lambda s, ch, _off: s + float(np.sum(ch)),
    merge_states=lambda a, b: a + b,
  )
  assert state == pytest.approx(35.0)
  assert stats.chunks_processed == 2
  assert stats.rows_processed == 35
  assert stats.h2d_transfers == 0
  assert stats.gpu_updates == 0


# ---------------------------------------------------------------------------
# Audit regressions: #776, #778, #779, #782, #802, #803, #804
# ---------------------------------------------------------------------------


def test_predicate_pushdown_intersection_and_cast_safety_776() -> None:
  @par.jit(backend="c")
  def f_where(x):
    return np.where(x > 0.0, x, -x)

  @par.jit(backend="c")
  def f_disjoint(x):
    return x[x > 0.0], x[x < 0.0]

  @par.jit(backend="c")
  def f_filter_and_sum(x):
    return x[x > 0.0], np.sum(x)

  @par.jit(backend="c")
  def f_filter_and_len(x):
    return x[x > 0.0], len(x)

  @par.jit(backend="c")
  def f_partial_overlap(x, y):
    return x[(x > 0.0) & (y > 5.0)], x[x > 0.0]

  @par.jit(backend="c")
  def f_single_filter(x):
    return x[x > 0.0]

  @par.jit(backend="c")
  def f_single_filter_sum(x):
    return np.sum(x[x > 0.0])

  @par.jit(backend="c")
  def f_narrow_cast(x):
    return x[x.astype(np.int8) > np.int8(0)]

  @par.jit(backend="c")
  def f_lossless_widen(x):
    return x[x.astype(np.float64) > 0.0]

  @par.jit(backend="c")
  def f_int64_to_f64_lossy(x):
    return x[x.astype(np.float64) > 0.0]

  x_neg = np.array([-2.0, -1.0], dtype=np.float64)
  y_neg = np.array([1.0, 2.0], dtype=np.float64)

  # np.where produces rows on the false branch -> NEVER push down
  p_where = analyze_stream_plan(f_where.specialize(x_neg), column_names=("x",))
  assert p_where.predicate_clauses == ()
  src_where = ArrowStreamSource.from_tables([Table({"x": x_neg})], prefetch=0)
  src_where.set_row_group_predicates(p_where.predicate_clauses)
  kept = [f_where(tbl["x"]) for tbl, _ in src_where]
  assert len(kept) == 1
  np.testing.assert_allclose(kept[0], f_where(x_neg))

  # Disjoint filters, filter+unguarded sum, filter+len -> intersection is empty
  assert analyze_stream_plan(f_disjoint.specialize(x_neg), column_names=("x",)).predicate_clauses == ()
  assert analyze_stream_plan(f_filter_and_sum.specialize(x_neg), column_names=("x",)).predicate_clauses == ()
  assert analyze_stream_plan(f_filter_and_len.specialize(x_neg), column_names=("x",)).predicate_clauses == ()

  # Shared clause across outputs is preserved by intersection
  p_part = analyze_stream_plan(f_partial_overlap.specialize(x_neg, y_neg), column_names=("x", "y"))
  assert p_part.predicate_clauses == (PredicateClause("x", "gt", 0.0),)

  # Single filter and filtered sum preserve pushdown and match pushdown-disabled output
  for fn in (f_single_filter, f_single_filter_sum):
    p = analyze_stream_plan(fn.specialize(x_neg), column_names=("x",))
    assert p.predicate_clauses == (PredicateClause("x", "gt", 0.0),)
  batches = [Table({"x": np.array([-5.0, -1.0])}), Table({"x": np.array([-2.0, 3.0, 4.0])})]
  src_on = ArrowStreamSource.from_tables(batches, prefetch=0)
  src_on.set_row_group_predicates((PredicateClause("x", "gt", 0.0),))
  src_off = ArrowStreamSource.from_tables(batches, prefetch=0)
  assert sum(float(f_single_filter_sum(t["x"])) for t, _ in src_on) == pytest.approx(
    sum(float(f_single_filter_sum(t["x"])) for t, _ in src_off)
  )
  assert src_on.row_groups_skipped == 1

  # Narrowing / lossy casts must NOT strip cast; lossless widening float32->float64 MAY propagate
  x_wrap = np.array([-255.0, -254.0], dtype=np.float64)
  assert analyze_stream_plan(f_narrow_cast.specialize(x_wrap), column_names=("x",)).predicate_clauses == ()
  assert (
    analyze_stream_plan(
      f_narrow_cast.specialize(np.array([-255, -254], dtype=np.int64)), column_names=("x",)
    ).predicate_clauses
    == ()
  )
  assert (
    analyze_stream_plan(
      f_int64_to_f64_lossy.specialize(np.array([1, 2], dtype=np.int64)), column_names=("x",)
    ).predicate_clauses
    == ()
  )
  assert analyze_stream_plan(
    f_lossless_widen.specialize(np.array([-1.0, 2.0], dtype=np.float32)), column_names=("x",)
  ).predicate_clauses == (PredicateClause("x", "gt", 0.0),)


def test_stream_plan_rejects_nonlocal_views_shifts_strides_and_scalar_loads_778() -> None:
  @par.jit(backend="c")
  def f_diff(x):
    return x[1:] - x[:-1]

  @par.jit(backend="c")
  def f_rev(x):
    return x[::-1]

  @par.jit(backend="c")
  def f_rev_map(x):
    return x[::-1] + 1.0

  @par.jit(backend="c")
  def f_stride2(x):
    return x[::2]

  @par.jit(backend="c")
  def f_stride2_map(x):
    return x[::2] + 1.0

  @par.jit(backend="c")
  def f_elem0(x):
    return x[0]

  @par.jit(backend="c")
  def f_elem0_plus(x):
    return x[0] + x

  @par.jit(backend="c")
  def f_shift_view(x):
    return x[1:]

  @par.jit(backend="c")
  def f_drop_last(x):
    return x[:-1]

  @par.jit(backend="c")
  def f_local_map(x):
    return x * 2.0 + 1.0

  x = np.array([1.0, 2.0, 4.0, 8.0, 16.0], dtype=np.float64)
  for fn in (f_diff, f_rev, f_rev_map, f_stride2, f_stride2_map, f_elem0, f_elem0_plus, f_shift_view, f_drop_last):
    plan = analyze_stream_plan(fn.specialize(x), raise_on_error=False)
    assert plan.mode == "non_streamable", f"{fn.__name__} was certified as {plan.mode}"
    assert plan.blocking_ops
    with pytest.raises(NonStreamableError):
      analyze_stream_plan(fn.specialize(x), raise_on_error=True)

  # 2D non-local outer Gram (x @ x.T) and bare transpose (x.T) are also non-streamable
  @par.jit(backend="c")
  def f_outer_gram(a):
    return a @ a.T

  @par.jit(backend="c")
  def f_transpose(a):
    return a.T

  m = np.ones((5, 3), dtype=np.float64)
  for fn in (f_outer_gram, f_transpose):
    plan = analyze_stream_plan(fn.specialize(m), raise_on_error=False)
    assert plan.mode == "non_streamable"
    assert plan.blocking_ops

  # Positive check: valid chunk-local map matches across odd and uneven splits
  assert analyze_stream_plan(f_local_map.specialize(x)).mode == "chunk_local"
  for splits in ([0, 1, 3, 5], [0, 2, 5]):
    got = np.concatenate([f_local_map(x[a:b]) for a, b in zip(splits[:-1], splits[1:], strict=True)])
    np.testing.assert_allclose(got, f_local_map(x))


def test_stream_plan_distinguishes_streamed_vs_inner_axes_for_reduce_and_scan_803() -> None:
  def rows(x):
    return x.sum(axis=1)

  def cols(x):
    return x.sum(axis=0)

  def row_scan(x):
    return np.cumsum(x, axis=1)

  def col_scan(x):
    return np.cumsum(x, axis=0)

  def t_sum0(x):
    return x.T.sum(axis=0)

  def t_sum1(x):
    return x.T.sum(axis=1)

  def t_row_scan(x):
    return np.cumsum(x.T, axis=0).T

  def rows_then_map(x):
    return x.sum(axis=1) * 2.0 + 1.0

  def rows_then_sum(x):
    return np.sum(x.sum(axis=1))

  expected = {
    "rows": ("chunk_local", ["none"]),
    "cols": ("monoid_reduce", ["fixed"]),
    "row_scan": ("chunk_local", ["none"]),
    "col_scan": ("prefix_scan", ["carry"]),
    "t_sum0": ("chunk_local", ["none"]),
    "t_sum1": ("monoid_reduce", ["fixed"]),
    "t_row_scan": ("chunk_local", ["none"]),
    "rows_then_map": ("chunk_local", ["none", "none"]),
    "rows_then_sum": ("monoid_reduce", ["none", "fixed"]),
  }
  # Verify on both rectangular (8, 2) and square (4, 4) matrices
  for shape in ((8, 2), (4, 4)):
    sample = np.ones(shape, dtype=np.float64)
    for fn in (rows, cols, row_scan, col_scan, t_sum0, t_sum1, t_row_scan, rows_then_map, rows_then_sum):
      spec = par.jit(backend="c")(fn).specialize(sample)
      plan = analyze_stream_plan(spec, column_names=["x"])
      assert (plan.mode, [s.state_kind for s in plan.stages]) == expected[fn.__name__], (
        f"{fn.__name__} {shape}: got {(plan.mode, [s.state_kind for s in plan.stages])}"
      )

  # Verify uneven 3+5 split execution parity for row-wise vs column-wise ops
  x = np.arange(16, dtype=np.float64).reshape(8, 2)
  c0, c1 = x[:3], x[3:]
  j_rows = par.jit(backend="c")(rows)
  j_cols = par.jit(backend="c")(cols)
  j_rscan = par.jit(backend="c")(row_scan)
  np.testing.assert_allclose(np.concatenate([j_rows(c0), j_rows(c1)]), j_rows(x))
  np.testing.assert_allclose(j_cols(c0) + j_cols(c1), j_cols(x))
  np.testing.assert_allclose(np.concatenate([j_rscan(c0), j_rscan(c1)], axis=0), j_rscan(x))


def _mod_square_helper(y):
  return np.sum(y * y)


def _mod_blocking_sort_helper(y):
  return np.sort(y)


def test_stream_plan_propagates_modular_callnodes_802() -> None:
  @par.jit(backend="c")
  def two_squares(x):
    return _mod_square_helper(x), _mod_square_helper(x)

  @par.jit(backend="c")
  def two_sorts(x):
    return _mod_blocking_sort_helper(x), _mod_blocking_sort_helper(x)

  x = np.arange(6.0, dtype=np.float64)
  p_mod = analyze_stream_plan(two_squares.specialize(x), column_names=["x"])
  assert any(type(n).__name__ == "CallNode" for n in p_mod.graph.nodes.values())
  assert p_mod.mode == "monoid_reduce"
  assert len(p_mod.stages) == 2
  assert all(s.kind == "reduce" and s.state_kind == "fixed" for s in p_mod.stages)

  with par.options(skip_transforms=("modular subfunctions",)):
    p_nomod = analyze_stream_plan(two_squares.specialize(x), column_names=["x"])
  assert p_mod.mode == p_nomod.mode == "monoid_reduce"
  assert [s.state_kind for s in p_mod.stages] == [s.state_kind for s in p_nomod.stages]

  # Blocking op inside modularized helper must propagate as non_streamable
  p_block = analyze_stream_plan(two_sorts.specialize(x), column_names=["x"], raise_on_error=False)
  assert p_block.mode == "non_streamable"
  assert p_block.blocking_ops
  with pytest.raises(NonStreamableError):
    analyze_stream_plan(two_sorts.specialize(x), column_names=["x"], raise_on_error=True)


def test_compute_live_columns_uses_direct_live_fields_import_804() -> None:
  import inspect

  from parakeet.transforms import streaming_plan as sp

  src = inspect.getsource(sp._compute_live_columns)
  assert "ImportError" not in src


def test_ordered_spill_merge_and_bounded_live_memory_779() -> None:
  eng = get_execution_engine()

  # 1. Non-commutative associative payload without unspilled tail
  state, stats = eng.run_streaming_3stage(
    ["a", "b", "c"],
    init_state=str,
    update_chunk=lambda s, ch, _off: s + ch,
    merge_states=lambda left, right: left + right,
    state_bytes_fn=len,
    spill_watermark_bytes=1,
  )
  assert state == "abc"
  assert stats.spill_count == 3

  # 2. Non-commutative associative payload WITH an unspilled tail
  state_tail, stats_tail = eng.run_streaming_3stage(
    ["a", "b", "c", "d", "e"],
    init_state=str,
    update_chunk=lambda s, ch, _off: s + ch,
    merge_states=lambda left, right: left + right,
    state_bytes_fn=len,
    spill_watermark_bytes=2,
  )
  assert state_tail == "abcde"
  assert stats_tail.spill_count == 2

  # 3. Simultaneous live bytes stay O(1) across many disk spills of fixed-size state
  chunks = [np.full(128, float(i), dtype=np.float64) for i in range(25)]
  sum_state, sum_stats = eng.run_streaming_3stage(
    chunks,
    init_state=lambda: np.zeros(128, dtype=np.float64),
    update_chunk=lambda s, ch, _off: s + ch,
    merge_states=lambda a, b: a + b,
    state_bytes_fn=lambda s: int(s.nbytes),
    spill_watermark_bytes=1024,
  )
  assert sum_stats.spill_count == 25
  assert sum_stats.peak_state_bytes <= 2 * 1024
  np.testing.assert_allclose(sum_state, np.full(128, sum(range(25)), dtype=np.float64))

  # 4. SpillableGroupMap preserves chronological input order for both disk and memory spills
  for disk in (True, False):
    g = SpillableGroupMap(watermark_bytes=128, merge_value=lambda a, b: a + b, spill_to_disk=disk)
    g.update_entries([("x", "a"), ("y", "-"), ("x", "b"), ("z", "!"), ("x", "c")])
    assert g.spill_count >= 2
    assert g.finalize_merged()["x"] == "abc"


def test_combiners_split_invariance_infs_nans_and_int64_precision_782() -> None:
  import math

  # 1. logsumexp_combiner across every split
  for arr in [
    np.array([-np.inf, 4.0]),
    np.array([1.0, np.inf]),
    np.array([-np.inf, -np.inf]),
    np.array([1.0, np.nan]),
    np.array([np.inf, np.nan]),
    np.array([-np.inf, 1.0, 4.0, -np.inf]),
  ]:
    with np.errstate(invalid="ignore"):
      ref = float(np.logaddexp.reduce(arr))
    comb = logsumexp_combiner()
    for split in range(len(arr) + 1):
      chunks = [np.empty(0, dtype=np.float64), arr[:split], np.empty(0, dtype=np.float64), arr[split:]]
      got = stream_reduce(chunks, comb)
      if math.isnan(ref):
        assert math.isnan(got), f"arr={arr}, split={split}: expected nan, got {got}"
      else:
        assert got == pytest.approx(ref, rel=1e-12, abs=1e-12) or got == ref

  # Empty stream -> -inf
  assert stream_reduce([np.empty(0, dtype=np.float64)], logsumexp_combiner()) == -np.inf

  # 2. global_argmax_combiner across every split (NaNs, ties, int64, uint64, int64.min)
  for arr in [
    np.array([1.0, np.nan]),
    np.array([np.nan, 1.0]),
    np.array([np.nan, np.nan, 5.0]),
    np.array([np.inf, np.nan]),
    np.array([2**53, 2**53 + 1], dtype=np.int64),
    np.array([2**63 - 2, 2**63 - 1, 2**63 - 1], dtype=np.int64),
    np.array([-(2**63), -(2**63) + 1], dtype=np.int64),
    np.array([2**64 - 2, 2**64 - 1], dtype=np.uint64),
    np.array([5.0, 5.0, 5.0]),
  ]:
    ref_i = int(np.argmax(arr))
    comb = global_argmax_combiner()
    for split in range(len(arr) + 1):
      chunks = [np.empty(0, dtype=arr.dtype), arr[:split], np.empty(0, dtype=arr.dtype), arr[split:]]
      got_val, got_idx = stream_reduce(chunks, comb)
      assert got_idx == ref_i, f"arr={arr}, split={split}: expected idx {ref_i}, got {got_idx}"
      if arr.dtype.kind in "iu":
        assert got_val == int(arr[ref_i])

  # 3. topk_combiner across every split (int64, int64.min, uint64, ±inf, NaN, ties, empty chunks)
  for arr in [
    np.array([2**53, 2**53 + 1, 2**53], dtype=np.int64),
    np.array([-(2**63), 0, -(2**63) + 1, 2**63 - 1], dtype=np.int64),
    np.array([0, 2**64 - 1, 2**64 - 2, 1], dtype=np.uint64),
    np.array([1.0, np.nan, np.inf, -np.inf, np.nan, 1.0]),
    np.array([7, 7, 7, 7, 7], dtype=np.int64),
  ]:
    for k in (1, 2, 3, len(arr) + 1):
      comb = topk_combiner(k)
      ref_vals, ref_idxs = stream_reduce([arr], comb)
      for split in range(len(arr) + 1):
        chunks = [np.empty(0, dtype=arr.dtype), arr[:split], np.empty(0, dtype=arr.dtype), arr[split:]]
        got_vals, got_idxs = stream_reduce(chunks, comb)
        assert got_vals.dtype == arr.dtype
        np.testing.assert_array_equal(got_idxs, ref_idxs)
        np.testing.assert_array_equal(got_vals, ref_vals)
      if arr.dtype == np.int64 and 2**53 + 1 in arr:
        assert int(ref_vals[0]) == 2**53 + 1 and int(ref_idxs[0]) == 1
