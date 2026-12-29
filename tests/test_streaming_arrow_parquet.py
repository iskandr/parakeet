"""End-to-end streaming Arrow / Parquet tests for Phase 5 (#765)."""

from __future__ import annotations

import ctypes
import os

import numpy as np
import pytest

import parakeet as par
from parakeet.arrow import (
  ArrowStreamSource,
  DictionaryRemapper,
  MaskedArray,
  PackedValidityColumn,
  Table,
  from_arrow_stream,
  scan_parquet,
  to_arrow_stream_batches,
)
from parakeet.backends import host_plan_exec as hpe
from parakeet.encoded import EncodedArray
from parakeet.ndtypes import BufType, Float32
from parakeet.runtime.engine import SpillableGroupMap, get_execution_engine
from parakeet.syntax import ir
from parakeet.syntax.ops import I
from parakeet.transforms.streaming_plan import (
  StreamingCombiner,
  analyze_stream_plan,
  stream_reduce,
)


def _make_variable_chunks(seed: int = 765) -> tuple[list[Table], Table]:
  rng = np.random.default_rng(seed)
  sizes = [17, 64, 131, 9, 250]
  batches: list[Table] = []
  ts_cursor = 0
  for bi, sz in enumerate(sizes):
    ts = np.arange(ts_cursor, ts_cursor + sz, dtype=np.int64)
    ts_cursor += sz
    region = np.full(sz, bi % 3, dtype=np.int64)
    x = rng.standard_normal(sz).astype(np.float32)
    y = rng.standard_normal(sz).astype(np.float32)
    unused_a = rng.standard_normal(sz).astype(np.float64)
    unused_b = rng.integers(0, 1000, size=sz, dtype=np.int64)
    batches.append(
      Table(
        {
          "ts": ts,
          "region": region,
          "x": x,
          "y": y,
          "unused_a": unused_a,
          "unused_b": unused_b,
        }
      )
    )
  full = ArrowStreamSource.from_tables(batches, prefetch=0).materialize()
  return batches, full


def test_lazy_arrow_stream_zero_recompilation_and_cpu_parity() -> None:
  batches, full = _make_variable_chunks(101)

  # Export multi-batch Arrow C Stream capsule and import lazily (no eager _concat_columns)
  stream_cap = to_arrow_stream_batches(batches)
  src = from_arrow_stream(stream_cap, lazy=True, prefetch=2)
  assert isinstance(src, ArrowStreamSource)
  assert src.batches_read == 0  # schema read up front without pulling batches
  assert src.column_names == ("ts", "region", "x", "y", "unused_a", "unused_b")

  @par.jit(backend="c")
  def chunk_dot(x, y):
    return np.sum(x * y)

  # Prime schema-first specialization once, then run all 5 variable-length chunks with 0 recompilations
  comb = StreamingCombiner(
    init=lambda: 0.0,
    update_chunk=lambda acc, tbl, _off: acc + float(chunk_dot(tbl["x"], tbl["y"])),
    merge_states=lambda a, b: a + b,
  )
  got = stream_reduce(src, comb)
  assert src.batches_read == len(batches)
  assert src.rows_read == len(full)
  # Symbolic runtime n_c ensures 1 single cached specialization across all 5 variable chunk sizes!
  assert len(chunk_dot.specializations) == 1
  ref = float(np.sum(np.asarray(full["x"], dtype=np.float64) * np.asarray(full["y"], dtype=np.float64)))
  assert got == pytest.approx(ref, rel=1e-5, abs=1e-5)


def test_dead_column_io_skipping_and_row_group_predicate_pruning() -> None:
  batches, full = _make_variable_chunks(202)
  read_log: list[tuple[int, tuple[str, ...]]] = []

  @par.jit(backend="c")
  def filtered_query(ts, region, x, y, unused_a, unused_b):
    mask = (ts >= np.int64(100)) & (region == np.int64(2))
    kept_x = x[mask]
    return np.sum(kept_x)

  sample_cols = [full[c] for c in ("ts", "region", "x", "y", "unused_a", "unused_b")]
  with par.options(backend="c", verify=False):
    spec = filtered_query.specialize(*sample_cols)
  plan = analyze_stream_plan(
    spec,
    column_names=("ts", "region", "x", "y", "unused_a", "unused_b"),
  )
  # LiveFields column pushdown prunes unused_a, unused_b, and y
  assert "unused_a" not in plan.live_columns
  assert "unused_b" not in plan.live_columns
  assert "y" not in plan.live_columns
  assert set(plan.live_columns) == {"ts", "region", "x"}
  # Conservative row-group predicates extracted from entry filter
  assert len(plan.predicate_clauses) >= 2

  src = ArrowStreamSource.from_tables(batches, prefetch=2, read_log=read_log)
  src.select_columns(plan.live_columns)
  src.set_row_group_predicates(plan.predicate_clauses)

  @par.jit(backend="c")
  def chunk_filtered_sum(ts, region, x):
    mask = (ts >= np.int64(100)) & (region == np.int64(2))
    return np.sum(np.where(mask, x, np.float32(0.0)))

  got = stream_reduce(
    src,
    StreamingCombiner(
      init=lambda: 0.0,
      update_chunk=lambda acc, tbl, _off: acc + float(chunk_filtered_sum(tbl["ts"], tbl["region"], tbl["x"])),
      merge_states=lambda a, b: a + b,
    ),
  )
  # Verify dead columns were NEVER read from any row group
  assert read_log
  for _rg_idx, cols_read in read_log:
    assert "unused_a" not in cols_read
    assert "unused_b" not in cols_read
    assert "y" not in cols_read
  # Verify row groups outside min/max range were skipped
  assert src.row_groups_skipped >= 2

  ref = float(filtered_query(*sample_cols))
  assert got == pytest.approx(ref, rel=1e-5, abs=1e-5)


def test_packed_1bit_validity_bitmap_and_dictionary_remapping() -> None:
  rng = np.random.default_rng(303)
  sizes = [65, 130, 33]
  batches: list[Table] = []
  for sz in sizes:
    vals = rng.standard_normal(sz).astype(np.float32)
    valid = rng.random(sz) > 0.25
    batches.append(Table({"v": MaskedArray(vals, valid)}, nullable_columns=("v",)))

  full = ArrowStreamSource.from_tables(batches, prefetch=0).materialize()
  src_packed = ArrowStreamSource.from_tables(batches, prefetch=2, packed_nulls=True)

  def _sum_packed(acc: tuple[float, int], tbl: Table, _off: int) -> tuple[float, int]:
    col = tbl["v"]
    assert isinstance(col, PackedValidityColumn)
    # 1-bit packed bitmap is ~8x smaller than bool[N]
    assert col.validity_nbytes == (len(col) + 7) // 8
    mask = col.unpack_valid()
    return (acc[0] + float(np.sum(col.data[mask], dtype=np.float64)), acc[1] + int(np.sum(mask)))

  s_val, s_cnt = stream_reduce(
    src_packed,
    StreamingCombiner(
      init=lambda: (0.0, 0),
      update_chunk=_sum_packed,
      merge_states=lambda a, b: (a[0] + b[0], a[1] + b[1]),
    ),
  )
  full_col = full["v"]
  assert isinstance(full_col, MaskedArray)
  assert s_cnt == int(np.sum(full_col.valid))
  assert s_val == pytest.approx(float(np.sum(full_col.data[full_col.valid], dtype=np.float64)), rel=1e-5, abs=1e-5)

  # Cross-chunk DictionaryRemapper reconciliation
  d0 = EncodedArray(np.array([0, 1, 0], dtype=np.int32), np.array([10, 20], dtype=np.int64), value_format="l")
  d1 = EncodedArray(np.array([0, 1, 2], dtype=np.int32), np.array([20, 30, 10], dtype=np.int64), value_format="l")
  rm = DictionaryRemapper()
  c0, _, _ = rm.remap_chunk(d0)
  c1, _, _ = rm.remap_chunk(d1)
  dom = rm.domain
  np.testing.assert_array_equal(dom[c0], np.array([10, 20, 10], dtype=np.int64))
  np.testing.assert_array_equal(dom[c1], np.array([20, 30, 10], dtype=np.int64))


def test_host_plan_executor_and_spillable_groupmap_variable_chunks() -> None:
  # Verify ExecutionEngine + libparakeet_exec HostPlan per-chunk symbolic n_c + SpillableGroupMap
  n_c = ir.Var("n_c", I)
  x_buf = ir.Var("x", BufType(Float32))
  y_buf = ir.Var("y", BufType(Float32))
  off_v = ir.Var("off", I)
  c_v, s_v, e_v, i_v = ir.Var("c", I), ir.Var("s", I), ir.Var("e", I), ir.Var("i", I)
  loop = ir.ParLoop(
    n_c,
    ir.Const(1, I),
    c_v,
    s_v,
    e_v,
    [
      ir.ForRange(
        i_v,
        s_v,
        e_v,
        ir.Const(1, I),
        [ir.Store(y_buf, i_v, ir.Prim("mul", (ir.Load(x_buf, i_v), ir.Const(2.0, Float32)), Float32))],
        ir.Scope("fl"),
      )
    ],
    ir.Scope("pl"),
  )
  fn = ir.Function(
    name="stream_chunk_host_plan",
    params=[ir.ArrayParam(x_buf, off_v, (n_c,), None)],
    body=[ir.Alloc(y_buf, n_c), loop],
    results=[ir.ArrayResult(y_buf, ir.Const(0, I), (n_c,), (ir.Const(1, I),), Float32)],
    scope=ir.Scope("stream_chunk_host_plan"),
  )
  plan = hpe.compile_host_plan(fn, kernel_dispatch="worker")
  assert plan is not None

  def _worker(wid: int, ptrs: list[int]) -> int:
    n_val = ctypes.c_int64.from_address(ptrs[0]).value
    src_a = np.ctypeslib.as_array((ctypes.c_float * n_val).from_address(ptrs[1]))
    dst_a = np.ctypeslib.as_array((ctypes.c_float * n_val).from_address(ptrs[2]))
    dst_a[:] = src_a * 2.0
    return 0

  eng = get_execution_engine()
  chunks = [np.arange(sz, dtype=np.float32) for sz in (13, 64, 127)]
  outs = eng.run_host_plan_chunked(plan, [((ch, 0, 0), len(ch)) for ch in chunks], worker_cb=_worker)
  for ch, (res,) in zip(chunks, outs, strict=True):
    np.testing.assert_allclose(res, ch * 2.0, rtol=0.0, atol=0.0)

  # Dynamic GroupMap spill + associative merge over variable chunks within tight watermark
  rng = np.random.default_rng(404)
  g_batches = [
    Table({"uid": rng.integers(0, 60, size=sz, dtype=np.int64), "v": rng.standard_normal(sz).astype(np.float64)})
    for sz in (35, 90, 55, 110)
  ]
  src = ArrowStreamSource.from_tables(g_batches, prefetch=2)
  gmap = SpillableGroupMap(watermark_bytes=512, merge_value=lambda a, b: a + b, entry_bytes=64, spill_to_disk=True)
  _, stats = eng.run_streaming_3stage(
    src,
    init_state=lambda: gmap,
    update_chunk=lambda gm, tbl, _off: (
      gm.update_entries(zip(tbl["uid"].tolist(), tbl["v"].tolist(), strict=True)),
      gm,
    )[1],
    state_bytes_fn=lambda gm: gm.active_bytes,
  )
  assert gmap.spill_count >= 4
  assert gmap.peak_active_bytes <= 512
  assert stats.chunks_processed == 4
  got_map = gmap.finalize_merged()

  full_g = ArrowStreamSource.from_tables(g_batches, prefetch=0).materialize()
  ref_map: dict[int, float] = {}
  for k, v in zip(full_g["uid"].tolist(), full_g["v"].tolist(), strict=True):
    ref_map[k] = ref_map.get(k, 0.0) + v
  assert set(got_map.keys()) == set(ref_map.keys())
  for k in ref_map:
    assert got_map[k] == pytest.approx(ref_map[k], rel=1e-12, abs=1e-12)


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX")
def test_streaming_arrow_cuda_simulator_zero_recompilation_parity(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.cuda import CudaDevice

  CudaDevice._instance = None
  try:
    batches, full = _make_variable_chunks(505)
    src = ArrowStreamSource.from_tables(batches, prefetch=2)

    @par.jit(backend="cuda")
    def cuda_chunk_sum_sq(x):
      return np.sum(x * x)

    with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
      got = stream_reduce(
        src,
        StreamingCombiner(
          init=lambda: 0.0,
          update_chunk=lambda acc, tbl, _off: acc + float(cuda_chunk_sum_sq(tbl["x"])),
          merge_states=lambda a, b: a + b,
        ),
      )
    assert len(cuda_chunk_sum_sq.specializations) == 1
    ref = float(np.sum(np.asarray(full["x"], dtype=np.float64) ** 2))
    assert got == pytest.approx(ref, rel=1e-4, abs=1e-4)
  finally:
    CudaDevice._instance = None


def test_scan_parquet_end_to_end_when_pyarrow_available(tmp_path) -> None:
  pa = pytest.importorskip("pyarrow")
  pq = pytest.importorskip("pyarrow.parquet")

  # Write a 3-row-group Parquet file with distinct timestamp ranges
  rgs = [
    pa.table(
      {
        "ts": pa.array(np.arange(0, 50, dtype=np.int64)),
        "x": pa.array(np.ones(50, dtype=np.float32)),
        "dead": pa.array(np.zeros(50, dtype=np.float64)),
      }
    ),
    pa.table(
      {
        "ts": pa.array(np.arange(100, 180, dtype=np.int64)),
        "x": pa.array(np.full(80, 2.0, dtype=np.float32)),
        "dead": pa.array(np.zeros(80, dtype=np.float64)),
      }
    ),
    pa.table(
      {
        "ts": pa.array(np.arange(200, 230, dtype=np.int64)),
        "x": pa.array(np.full(30, 3.0, dtype=np.float32)),
        "dead": pa.array(np.zeros(30, dtype=np.float64)),
      }
    ),
  ]
  pq_path = tmp_path / "sample.parquet"
  with pq.ParquetWriter(pq_path, rgs[0].schema) as w:
    for tbl in rgs:
      w.write_table(tbl)

  from parakeet.transforms.streaming_plan import PredicateClause

  src = scan_parquet(pq_path, columns=["ts", "x"], predicates=[PredicateClause("ts", "ge", 150)])
  assert src.all_column_names == ("ts", "x", "dead")
  assert src.column_names == ("ts", "x")
  tot = stream_reduce(
    src,
    StreamingCombiner(
      init=lambda: 0.0,
      update_chunk=lambda acc, tbl, _off: acc + float(np.sum(np.where(tbl["ts"] >= 150, tbl["x"], 0.0))),
      merge_states=lambda a, b: a + b,
    ),
  )
  assert src.row_groups_skipped == 1
  assert tot == pytest.approx(30 * 2.0 + 30 * 3.0)
