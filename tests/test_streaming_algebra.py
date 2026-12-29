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
  def zscore(x):
    mu = np.mean(x)
    sd = np.sqrt(np.mean((x - mu) ** np.float64(2.0)))
    return (x - mu) / sd

  x = np.linspace(-10.0, 25.0, 200, dtype=np.float64)
  ir_fn = _lower_ir(zscore, x)

  plan = analyze_stream_plan(ir_fn, rewindable=True)
  assert plan.mode == "two_pass"
  assert plan.num_passes == 2
  assert len(plan.pass1_nodes) >= 1

  with pytest.raises(NonRewindableStreamError):
    analyze_stream_plan(ir_fn, rewindable=False)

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

  # Verify ExecutionEngine 3-stage overlap stats tracking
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
  assert stats.gpu_updates == 2
