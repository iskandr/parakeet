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


# ---------------------------------------------------------------------------
# Audit regressions: #777, #780, #781, #798, #799, #800, #809, #812
# ---------------------------------------------------------------------------


def test_row_group_pruning_int64_precision_and_nan_safety_777(monkeypatch: pytest.MonkeyPatch) -> None:
  import sys
  import types

  from parakeet.transforms.streaming_plan import PredicateClause

  # Exact int64 bounds: 2**53 + 1 must NOT collapse to 2**53
  src_int = ArrowStreamSource.from_tables([Table({"x": np.array([2**53 + 1], dtype=np.int64)})], prefetch=0)
  src_int.set_row_group_predicates([PredicateClause("x", "eq", 2**53 + 1)])
  assert len(list(src_int)) == 1

  src_int_skip = ArrowStreamSource.from_tables([Table({"x": np.array([2**53 + 1], dtype=np.int64)})], prefetch=0)
  src_int_skip.set_row_group_predicates([PredicateClause("x", "eq", 2**53)])
  assert len(list(src_int_skip)) == 0
  assert src_int_skip.row_groups_skipped == 1

  # NaN bounds and inequality pruning
  for arr, pred in [
    (np.array([np.nan, 5.0]), PredicateClause("x", "gt", 3.0)),
    (np.array([np.nan, np.nan]), PredicateClause("x", "gt", 3.0)),
    (np.array([2.0, np.nan]), PredicateClause("x", "ne", 2.0)),
    (np.array([np.nan, np.nan]), PredicateClause("x", "ne", 2.0)),
    (MaskedArray(np.array([2.0, np.nan, 9.0]), np.array([True, True, False])), PredicateClause("x", "ne", 2.0)),
    (
      MaskedArray(np.array([2**53 + 1, 0], dtype=np.int64), np.array([True, False])),
      PredicateClause("x", "eq", 2**53 + 1),
    ),
    (MaskedArray(np.array([1.0, 2.0]), np.array([False, False])), PredicateClause("x", "gt", 0.0)),
  ]:
    src = ArrowStreamSource.from_tables([Table({"x": arr})], prefetch=0)
    src.set_row_group_predicates([pred])
    assert len(list(src)) == 1, f"False negative pruning for {arr!r} with {pred}"

  # Group with no NaNs and all values == 2.0 CAN be skipped for x != 2.0
  src_no_nan = ArrowStreamSource.from_tables([Table({"x": np.array([2.0, 2.0])})], prefetch=0)
  src_no_nan.set_row_group_predicates([PredicateClause("x", "ne", 2.0)])
  assert len(list(src_no_nan)) == 0
  assert src_no_nan.row_groups_skipped == 1

  # Direct PredicateClause.may_match_stats contract for has_nan
  c_ne = PredicateClause("x", "ne", 2.0)
  assert c_ne.may_match_stats(2.0, 2.0) is True  # has_nan=None is conservative
  assert c_ne.may_match_stats(2.0, 2.0, has_nan=True) is True
  assert c_ne.may_match_stats(2.0, 2.0, has_nan=False) is False

  # Parquet float statistics exclude NaNs -> scan_parquet must NOT skip [2.0, nan] for x != 2.0
  class _FakeField:
    name = "x"
    nullable = True

    class type:
      @staticmethod
      def to_pandas_dtype():
        return np.float64

  class _FakeSchema:
    names = ["x"]

    def __iter__(self):
      return iter([_FakeField()])

  class _FakeStats:
    has_min_max = True
    min = 2.0
    max = 2.0

  class _FakeColMeta:
    path_in_schema = "x"
    is_stats_set = True
    statistics = _FakeStats()

  class _FakeRG:
    num_columns = 1

    def column(self, _i):
      return _FakeColMeta()

  class _FakeMeta:
    num_row_groups = 1

    def row_group(self, _i):
      return _FakeRG()

  class _FakeParquetFile:
    def __init__(self, _path):
      self.schema_arrow = _FakeSchema()
      self.metadata = _FakeMeta()

    def iter_batches(self, batch_size, row_groups, columns):
      assert row_groups == [0]
      yield Table({"x": np.array([2.0, np.nan])})

  fake_pa = types.ModuleType("pyarrow")
  fake_pa.types = types.SimpleNamespace(is_floating=lambda _t: True)
  fake_pq = types.ModuleType("pyarrow.parquet")
  fake_pq.ParquetFile = _FakeParquetFile
  monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)
  monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)
  got_pq = list(scan_parquet("nan.parquet", prefetch=0, predicates=[PredicateClause("x", "ne", 2.0)]))
  assert len(got_pq) == 1


def test_prefetched_stream_early_close_and_consumer_error_no_thread_leak_780() -> None:
  import threading
  import time

  from parakeet.transforms.streaming_plan import NonRewindableStreamError

  t = Table({"x": np.arange(3, dtype=np.int64)})
  produced_second = threading.Event()
  raw_closed = threading.Event()

  def _factory(_selected, _preds):
    try:
      for i in range(10):
        if i == 2:
          produced_second.set()
        yield t
    finally:
      raw_closed.set()

  src = ArrowStreamSource(
    column_names=("x",),
    dtypes={"x": np.dtype(np.int64)},
    batch_iter_factory=_factory,
    rewindable=False,
    prefetch=1,
  )
  it = iter(src)
  next(it)
  assert produced_second.wait(timeout=2.0)
  time.sleep(0.05)  # allow producer to block on full queue
  t0 = time.monotonic()
  it.close()
  elapsed = time.monotonic() - t0
  assert elapsed < 0.5
  assert raw_closed.wait(timeout=1.0)
  assert not [th for th in threading.enumerate() if "_producer" in th.name]

  # One-shot source must reject a second iteration after partial consumption
  with pytest.raises(NonRewindableStreamError):
    list(src)

  # Failing consumer path also shuts down producer and closes raw_iter cleanly
  raw_closed_err = threading.Event()
  filled_err = threading.Event()

  def _factory_err(_selected, _preds):
    try:
      for i in range(10):
        if i == 2:
          filled_err.set()
        yield t
    finally:
      raw_closed_err.set()

  src_err = ArrowStreamSource(
    column_names=("x",),
    dtypes={"x": np.dtype(np.int64)},
    batch_iter_factory=_factory_err,
    rewindable=False,
    prefetch=1,
  )
  with pytest.raises(RuntimeError, match="consumer boom"):
    for _tbl, _off in src_err:
      assert filled_err.wait(timeout=2.0)
      time.sleep(0.05)
      raise RuntimeError("consumer boom")
  assert raw_closed_err.wait(timeout=1.0)
  assert not [th for th in threading.enumerate() if "_producer" in th.name]
  with pytest.raises(NonRewindableStreamError):
    list(src_err)


def test_lazy_arrow_stream_owner_releases_exactly_once_on_all_paths_781() -> None:
  import gc

  from parakeet import arrow as ar

  t = Table({"x": np.arange(3, dtype=np.int64)})
  gc.collect()
  before = len(ar._EXPORT_REGISTRY)
  for _ in range(5):
    from_arrow_stream(t)
  gc.collect()
  assert len(ar._EXPORT_REGISTRY) - before == 0

  # Deterministic context-manager close frees native entries immediately without GC
  before_cm = len(ar._EXPORT_REGISTRY)
  with from_arrow_stream(t) as src:
    assert src.column_names == ("x",)
  assert len(ar._EXPORT_REGISTRY) - before_cm == 0

  # Count exact native release callbacks across never-started GC, normal exhaustion, error, and early close
  def _make_counted_stream(*, fail_next: bool = False):
    counts = {"schema_rel": 0, "stream_rel": 0}
    state = {"idx": 0}

    @ar._SCHEMA_RELEASE
    def _sch_rel(ptr):
      counts["schema_rel"] += 1
      ptr.contents.release = ctypes.cast(0, ar._SCHEMA_RELEASE)

    @ar._STREAM_GET_SCHEMA
    def _get_schema(_sp, out_ptr):
      sch = ar._build_export_schema(t)

      @ar._SCHEMA_RELEASE
      def _wrap_rel(ptr):
        counts["schema_rel"] += 1
        ar._release_exported_schema(ptr)

      sch.release = _wrap_rel
      state["keep_sch_rel"] = _wrap_rel
      ctypes.memmove(out_ptr, ctypes.byref(sch), ctypes.sizeof(ar.ArrowSchema))
      return 0

    @ar._STREAM_GET_NEXT
    def _get_next(_sp, out_ptr):
      if fail_next:
        return 22
      if state["idx"] >= 3:
        out_ptr.contents.release = ctypes.cast(0, ar._ARRAY_RELEASE)
        return 0
      state["idx"] += 1
      sch, arr = ar._build_export_pair(t)
      if sch.release:
        sch.release(ctypes.byref(sch))
      ctypes.memmove(out_ptr, ctypes.byref(arr), ctypes.sizeof(ar.ArrowArray))
      return 0

    @ar._STREAM_GET_LAST_ERROR
    def _get_last_error(_sp):
      return 0

    @ar._STREAM_RELEASE
    def _st_rel(ptr):
      counts["stream_rel"] += 1
      tok = int(ptr.contents.private_data or 0)
      if tok:
        with ar._EXPORT_LOCK:
          ar._EXPORT_REGISTRY.pop(tok, None)
      ptr.contents.release = ctypes.cast(0, ar._STREAM_RELEASE)

    stream = ar.ArrowArrayStream()
    stream.get_schema = _get_schema
    stream.get_next = _get_next
    stream.get_last_error = _get_last_error
    stream.release = _st_rel
    stream.private_data = ar._alloc_export_token(
      {"keep": [state, _get_schema, _get_next, _get_last_error, _st_rel, _sch_rel]}
    )
    addr = ctypes.addressof(stream)
    with ar._EXPORT_LOCK:
      ar._CAPSULE_STRUCTS[addr] = stream
    cap = ar._PyCapsule_New(addr, ar._STREAM_NAME, ctypes.cast(ar._destroy_stream_capsule, ctypes.c_void_p))
    return cap, counts

  # Path 1: never-started GC
  cap1, c1 = _make_counted_stream()
  src1 = from_arrow_stream(cap1)
  del src1, cap1
  gc.collect()
  assert c1 == {"schema_rel": 1, "stream_rel": 1}

  # Path 2: normal exhaustion (prefetch=0 and prefetch=2)
  for pf in (0, 2):
    cap2, c2 = _make_counted_stream()
    assert len(list(from_arrow_stream(cap2, prefetch=pf))) == 3
    assert c2 == {"schema_rel": 1, "stream_rel": 1}

  # Path 3: error in get_next
  for pf in (0, 2):
    cap3, c3 = _make_counted_stream(fail_next=True)
    with pytest.raises(RuntimeError):
      list(from_arrow_stream(cap3, prefetch=pf))
    assert c3 == {"schema_rel": 1, "stream_rel": 1}

  # Path 4: early close
  for pf in (0, 2):
    cap4, c4 = _make_counted_stream()
    it4 = iter(from_arrow_stream(cap4, prefetch=pf))
    next(it4)
    it4.close()
    assert c4 == {"schema_rel": 1, "stream_rel": 1}


def test_arrow_stream_schema_validation_and_consolidated_exporter_798_809() -> None:
  import gc

  from parakeet import arrow as ar
  from parakeet.arrow import to_arrow_stream

  gc.collect()
  before = len(ar._EXPORT_REGISTRY)

  # Incompatible dtype
  with pytest.raises(ValueError, match=r"batch 1.*'x'"):
    to_arrow_stream_batches(
      [
        Table({"x": np.array([1, 2], dtype=np.int64)}),
        Table({"x": np.array([3.0, 4.0], dtype=np.float64)}),
      ]
    )

  # Incompatible column name
  with pytest.raises(ValueError, match=r"batch 1.*'x'"):
    to_arrow_stream_batches(
      [
        Table({"x": np.array([1, 2], dtype=np.int64)}),
        Table({"other": np.array([3, 4], dtype=np.int64)}),
      ]
    )

  # Incompatible column order
  with pytest.raises(ValueError, match=r"batch 1"):
    to_arrow_stream_batches(
      [
        Table({"a": np.array([1], dtype=np.int64), "b": np.array([2], dtype=np.int64)}),
        Table({"b": np.array([2], dtype=np.int64), "a": np.array([1], dtype=np.int64)}),
      ]
    )

  # Incompatible nullability flag
  with pytest.raises(ValueError, match=r"batch 1.*'x'"):
    to_arrow_stream_batches(
      [
        Table({"x": MaskedArray(np.array([1, 2], dtype=np.int64), np.array([True, False]))}),
        Table({"x": np.array([3, 4], dtype=np.int64)}),
      ]
    )

  # Empty sequence rejected
  with pytest.raises(ValueError):
    to_arrow_stream_batches([])

  # requested_schema still raises NotImplementedError on to_arrow_stream
  t1 = Table({"x": np.array([1, 2], dtype=np.int64)})
  t2 = Table({"x": np.array([3, 4, 5], dtype=np.int64)})
  with pytest.raises(NotImplementedError):
    to_arrow_stream(t1, requested_schema=object())

  # Single-batch via both entry points + variable row counts + early release -> zero registry leaks
  s_single = from_arrow_stream(to_arrow_stream(t1), prefetch=0)
  assert [b["x"].tolist() for b, _ in s_single] == [[1, 2]]
  s_multi = from_arrow_stream(to_arrow_stream_batches([t1, t2]), prefetch=0)
  assert [b["x"].tolist() for b, _ in s_multi] == [[1, 2], [3, 4, 5]]
  cap_dropped = to_arrow_stream_batches([t1, t2])
  del s_single, s_multi, cap_dropped
  gc.collect()
  assert len(ar._EXPORT_REGISTRY) - before == 0


def test_lazy_arrow_stream_non_struct_batches_799() -> None:
  from parakeet import arrow as ar
  from parakeet.ragged import RaggedArray

  def _non_struct_capsule(arrays, *, name: bytes = b""):
    state = {"arrays": list(arrays), "idx": 0}

    @ar._STREAM_GET_SCHEMA
    def _gs(_sp, out_ptr):
      sch = ar._build_export_schema(state["arrays"][0], name=name)
      ctypes.memmove(out_ptr, ctypes.byref(sch), ctypes.sizeof(ar.ArrowSchema))
      return 0

    @ar._STREAM_GET_NEXT
    def _gn(_sp, out_ptr):
      i = state["idx"]
      if i >= len(state["arrays"]):
        out_ptr.contents.release = ctypes.cast(0, ar._ARRAY_RELEASE)
        return 0
      state["idx"] = i + 1
      sch, arr = ar._build_export_pair(state["arrays"][i], name=name)
      if sch.release:
        sch.release(ctypes.byref(sch))
      ctypes.memmove(out_ptr, ctypes.byref(arr), ctypes.sizeof(ar.ArrowArray))
      return 0

    @ar._STREAM_GET_LAST_ERROR
    def _gle(_sp):
      return 0

    st = ar.ArrowArrayStream()
    st.get_schema = _gs
    st.get_next = _gn
    st.get_last_error = _gle
    st.release = ar._release_exported_stream
    st.private_data = ar._alloc_export_token({"keep": [state, _gs, _gn, _gle]})
    addr = ctypes.addressof(st)
    with ar._EXPORT_LOCK:
      ar._CAPSULE_STRUCTS[addr] = st
    return ar._PyCapsule_New(addr, ar._STREAM_NAME, ctypes.cast(ar._destroy_stream_capsule, ctypes.c_void_p))

  for pf in (0, 2):
    # Primitive non-struct stream
    src_prim = from_arrow_stream(
      _non_struct_capsule([np.array([1, 2], dtype=np.int64), np.array([3, 4], dtype=np.int64)]),
      prefetch=pf,
    )
    assert src_prim.schema == {"value": np.dtype(np.int64)}
    assert [tbl["value"].tolist() for tbl, _ in src_prim] == [[1, 2], [3, 4]]

    # String (UTF-8 RaggedArray) non-struct stream with custom field name
    r0_b = RaggedArray.from_sequences([np.frombuffer(b"ab", np.uint8), np.frombuffer(b"c", np.uint8)], dtype=np.uint8)
    r1_b = RaggedArray.from_sequences([np.frombuffer(b"def", np.uint8)], dtype=np.uint8)
    r0 = RaggedArray(r0_b.values, r0_b.offsets.astype(np.int32), "u")
    r1 = RaggedArray(r1_b.values, r1_b.offsets.astype(np.int32), "u")
    src_str = from_arrow_stream(_non_struct_capsule([r0, r1], name=b"word"), prefetch=pf)
    assert src_str.column_names == ("word",)
    assert [[bytes(tbl["word"][i]) for i in range(len(tbl["word"]))] for tbl, _ in src_str] == [
      [b"ab", b"c"],
      [b"def"],
    ]


def test_dictionary_remapper_ordered_equal_distinct_empty_and_nulls_800() -> None:
  col0 = EncodedArray(np.array([1, 0], np.int8), np.array([10, 20], np.int64), ordered=True)
  col1 = EncodedArray(np.array([0, 1], np.int8), np.array([10, 20], np.int64).copy(), ordered=True)
  col_empty = EncodedArray(np.empty(0, np.int8), np.array([10, 20], np.int64).copy(), ordered=True)
  col_nulls = EncodedArray(
    np.array([1, 0, 0], np.int8),
    np.array([10, 20], np.int64).copy(),
    valid=np.array([True, False, True]),
    ordered=True,
  )

  rm = DictionaryRemapper()
  c0, v0, _ = rm.remap_chunk(col0)
  c1, v1, _ = rm.remap_chunk(col1)
  ce, ve, _ = rm.remap_chunk(col_empty)
  cn, vn, _ = rm.remap_chunk(col_nulls)
  assert c0.tolist() == [1, 0] and v0 is None
  assert c1.tolist() == [0, 1] and v1 is None
  assert ce.tolist() == [] and ve is None
  assert cn[vn].tolist() == [1, 0] and vn.tolist() == [True, False, True]

  # Incompatible / reordered ordered dictionary must still fail
  bad = EncodedArray(np.array([0, 1], np.int8), np.array([20, 10], np.int64), ordered=True)
  with pytest.raises(ValueError, match="ordered dictionary"):
    rm.remap_chunk(bad)

  # Iterating two tables with equal ordered dictionaries works end-to-end
  src = ArrowStreamSource.from_tables([Table({"d": col0}), Table({"d": col1})], prefetch=0)
  got = [tbl["d"].tolist() for tbl, _ in src]
  assert got == [[1, 0], [0, 1]]


def test_automatic_jit_stream_query_and_h2d_lookahead_812() -> None:
  from parakeet.transforms.streaming_plan import NonRewindableStreamError, NonStreamableError

  batches = [
    Table({"x": np.array([-5.0, -1.0], dtype=np.float64), "dead": np.zeros(2, dtype=np.float64)}),
    Table({"x": np.array([2.0, 3.0, 4.0], dtype=np.float64), "dead": np.zeros(3, dtype=np.float64)}),
    Table({"x": np.array([-2.0, 5.0], dtype=np.float64), "dead": np.zeros(2, dtype=np.float64)}),
  ]
  full_x = np.concatenate([b["x"] for b in batches])

  # 1. Filtered reduction directly on ArrowStreamSource: auto live-column projection & row-group pruning
  read_log: list[tuple[int, tuple[str, ...]]] = []

  @par.jit(backend="c")
  def filtered_sum_q(t):
    x = t["x"]
    return np.sum(x[x > 0.0])

  src = ArrowStreamSource.from_tables(batches, prefetch=0, read_log=read_log)
  got = filtered_sum_q(src)
  assert float(got) == pytest.approx(float(np.sum(full_x[full_x > 0.0])))
  assert src.row_groups_skipped == 1
  assert read_log and all("dead" not in cols for _, cols in read_log)

  # 2. Arbitrary user-defined associative combiner (zero hardcoded allowlists)
  @par.jit(backend="c")
  def custom_monoid_q(t):
    return par.reduce(lambda a, b: a + b + a * b, t["x"] * 0.01, init=np.float64(0.0))

  got_custom = custom_monoid_q(ArrowStreamSource.from_tables(batches, prefetch=0))
  ref_custom = custom_monoid_q(Table({"x": full_x, "dead": np.zeros_like(full_x)}))
  assert float(got_custom) == pytest.approx(float(ref_custom), rel=1e-12, abs=1e-12)

  # 3. Chunk-local filter, prefix scan, and rewindable two-pass z-score
  @par.jit(backend="c")
  def chunk_filter_q(t):
    x = t["x"]
    return x[x > 0.0]

  @par.jit(backend="c")
  def scan_q(t):
    return np.cumsum(t["x"])

  @par.jit(backend="c")
  def zscore_q(t):
    x = t["x"]
    mu = np.mean(x)
    sd = np.sqrt(np.mean((x - mu) ** 2.0))
    return (x - mu) / sd

  np.testing.assert_allclose(chunk_filter_q(ArrowStreamSource.from_tables(batches, prefetch=0)), full_x[full_x > 0.0])
  np.testing.assert_allclose(scan_q(ArrowStreamSource.from_tables(batches, prefetch=0)), np.cumsum(full_x))
  np.testing.assert_allclose(
    zscore_q(ArrowStreamSource.from_tables(batches, prefetch=0, rewindable=True)),
    (full_x - np.mean(full_x)) / np.std(full_x),
    rtol=1e-12,
  )

  # Non-rewindable two-pass and non-streamable sort fail fast before pulling any batch
  src_oneshot = ArrowStreamSource.from_tables(batches, prefetch=0, rewindable=False)
  with pytest.raises(NonRewindableStreamError):
    zscore_q(src_oneshot)
  assert src_oneshot.batches_read == 0

  @par.jit(backend="c")
  def sort_q(t):
    return np.sort(t["x"])

  src_bad = ArrowStreamSource.from_tables(batches, prefetch=0)
  with pytest.raises(NonStreamableError):
    sort_q(src_bad)
  assert src_bad.batches_read == 0

  # 4. Genuine 1-chunk H2D lookahead & accurate transfer/GPU update counters
  eng = get_execution_engine()
  events: list[str] = []
  offsets_seen: list[int] = []
  res, st = eng.run_streaming_3stage(
    [np.array([1, 2]), np.array([3, 4, 5]), np.array([6])],
    init_state=lambda: 0,
    stage_h2d=lambda ch: (events.append(f"stage {len(ch)}"), ch)[1],
    update_chunk=lambda acc, ch, off: (
      events.append(f"update {len(ch)}"),
      offsets_seen.append(off),
      acc + int(np.sum(ch)),
    )[2],
    merge_states=lambda a, b: a + b,
  )
  assert res == 21
  assert events == ["stage 2", "stage 3", "update 2", "stage 1", "update 3", "update 1"]
  assert offsets_seen == [0, 2, 5]
  assert st.h2d_transfers == 3
  assert st.gpu_updates == 3
  assert st.chunks_processed == 3
  assert st.rows_processed == 6
