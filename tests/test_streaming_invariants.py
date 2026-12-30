"""Permanent differential invariant tests for streaming schema, queries, and combiners.

Covers issues #821-#827, #832, #833, #838-#843, #845, and #847 across:
- Pillar A: immutable logical schema, isolated per-query scan views, live pruning stats,
  ordered dictionary identity, zero-row schema construction, and multi-rank dense columns.
- Pillar B: extent dependencies, observable global row coordinates, ordered runtime checks,
  terminal execution failures, independent user kwarg binding, authoritative result trees,
  and unified multi-pass dependency scheduling.
- Pillar C: payload-independent spill presence, flat element index offsets, and
  byte-order-independent numeric top-k ordering.
"""

from __future__ import annotations

import ctypes
import math

import numpy as np
import pytest

import parakeet as par
from parakeet import arrow as ar
from parakeet.arrow import (
  ArrowStreamSource,
  DictionaryRemapper,
  MaskedArray,
  Table,
  from_arrow,
  from_arrow_stream,
)
from parakeet.encoded import EncodedArray
from parakeet.ragged import RaggedArray
from parakeet.runtime.engine import get_execution_engine
from parakeet.transforms.streaming_plan import (
  NonRewindableStreamError,
  NonStreamableError,
  PredicateClause,
  _descending_order_key,
  analyze_stream_plan,
  global_argmax_combiner,
  stream_reduce,
  topk_combiner,
)


def _source(x: np.ndarray, cuts: tuple[int, ...] | list[int], *, rewindable: bool = True, read_log=None):
  tables = [Table({"x": a}) for a in np.split(x, cuts)]
  return ArrowStreamSource.from_tables(tables, rewindable=rewindable, prefetch=0, read_log=read_log)


def _assert_same_tree(got, want, *, rtol: float = 0.0) -> None:
  assert type(got) is type(want), f"type mismatch: {type(got)} vs {type(want)}"
  if isinstance(want, tuple):
    assert len(got) == len(want)
    for a, b in zip(got, want, strict=True):
      _assert_same_tree(a, b, rtol=rtol)
  elif want is None:
    assert got is None
  elif rtol > 0.0:
    assert np.asarray(got).dtype == np.asarray(want).dtype
    assert np.asarray(got).shape == np.asarray(want).shape
    np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-14)
  else:
    np.testing.assert_array_equal(got, want, strict=True)


# ---------------------------------------------------------------------------
# Shared compiled query functions
# ---------------------------------------------------------------------------


@par.jit(backend="c")
def _positive(t):
  x = t["x"]
  return x[x > 0.0]


@par.jit(backend="c")
def _positive_sum(t):
  x = t["x"]
  return np.sum(x[x > 0.0])


@par.jit(backend="c")
def _sum_x(t):
  return np.sum(t["x"])


@par.jit(backend="c")
def _sum_y(t):
  return np.sum(t["y"])


@par.jit(backend="c")
def _fill_masked(t):
  return np.where(t["v"].valid, t["v"].data, t["other"])


@par.jit(backend="c")
def _valid_count(t):
  return np.sum(t["v"].valid)


@par.jit(backend="c")
def _row_sum(t):
  return np.sum(t["x"], axis=1)


@par.jit(backend="c")
def _col0(t):
  return t["x"][:, 0]


@par.jit(backend="c")
def _col1(t):
  return t["x"][:, 1]


@par.jit(backend="c")
def _axis0_sum(t):
  return np.sum(t["x"], axis=0)


@par.jit(backend="c")
def _length_as_data(t):
  x = t["x"]
  return x + len(x)


@par.jit(backend="c")
def _scalar_size(t):
  return t["x"].shape[0]


@par.jit(backend="c")
def _total_size(t):
  return t["x"].size


@par.jit(backend="c")
def _filter_by_len(t):
  x = t["x"]
  return x[x > len(x) / 2.0]


@par.jit(backend="c")
def _filtered_len_data(t):
  y = t["x"][t["x"] > 2.0]
  return y + len(y)


@par.jit(backend="c")
def _filtered_len_scalar(t):
  return len(t["x"][t["x"] > 2.0])


@par.jit(backend="c")
def _ones_like_col(t):
  return np.ones_like(t["x"])


@par.jit(backend="c")
def _positions(t):
  return np.nonzero(t["x"] > 2.0)[0]


@par.jit(backend="c")
def _where_positions(t):
  return np.where(t["x"] > 2.0)[0]


@par.jit(backend="c")
def _arange_only(t):
  return np.arange(len(t["x"]))


@par.jit(backend="c")
def _with_positions(t):
  x = t["x"]
  return x + np.arange(len(x))


@par.jit(backend="c")
def _weighted_positions_sum(t):
  x = t["x"]
  return np.sum(np.arange(len(x)) * x)


def _pos_escape_helper(y):
  return y + np.arange(len(y))


@par.jit(backend="c")
def _callee_escaping_positions(t):
  x = t["x"]
  return _pos_escape_helper(x), _pos_escape_helper(x)


@par.jit(backend="c")
def _checked_twopass(t):
  x = t["x"]
  assert np.sum(x) < 0, "unexpected nonnegative sum"
  return x - np.sum(x)


@par.jit(backend="c")
def _checked_reduce(t):
  x = t["x"]
  assert np.sum(x) < 0, "unexpected nonnegative sum"
  return np.sum(x * 2.0)


@par.jit(backend="c")
def _checked_two_order(t):
  x = t["x"]
  assert np.sum(x) < 0, "first failure"
  assert np.sum(x * x) < 0, "second failure"
  return x - np.sum(x)


@par.jit(backend="c")
def _checked_and_filtered(t):
  x = t["x"]
  assert np.sum(x) < 0, "need negative sum"
  return x[x > 10.0]


@par.jit(backend="c")
def _checked_length(t):
  x = t["x"]
  assert len(x) > 3, "too short"
  return x * 2.0


@par.jit(backend="c")
def _centered(t):
  x = t["x"]
  return x - np.mean(x)


@par.jit(backend="c")
def _independent_stats(t):
  x = t["x"]
  return (x - np.mean(x)) / (np.max(x) - np.min(x))


@par.jit(backend="c")
def _normalize(t):
  x = t["x"]
  return (x - np.mean(x)) / np.sqrt(np.mean((x - np.mean(x)) ** 2))


@par.jit(backend="c")
def _scaled_kwargs(t, is_gpu=1, stage_h2d=1, backend=1, spill_watermark_bytes=1, gain=1):
  return t["x"] * is_gpu * stage_h2d * backend * spill_watermark_bytes * gain


@par.jit(backend="c")
def _kwonly_required(t, *, is_gpu, stage_h2d):
  return t["x"] * is_gpu + stage_h2d


@par.jit(backend="c")
def _singleton_sum(t):
  return (np.sum(t["x"]),)


@par.jit(backend="c")
def _nested_sums(t):
  x = t["x"]
  return ((np.sum(x), np.sum(x**2)), np.sum(x**3))


@par.jit(backend="c")
def _repeated_and_static(t):
  s = np.sum(t["x"])
  return (s, s, 42, None)


@par.jit(backend="c")
def _custom_monoid_singleton(t):
  return (par.reduce(lambda a, b: a + b + a * b, t["x"] * 0.01, init=np.float64(0.0)),)


@par.jit(backend="c")
def _custom_monoid_twopass(t):
  x = t["x"]
  s = par.reduce(lambda a, b: a + b + a * b, x * 0.01, init=np.float64(0.0))
  return x - s


@par.jit(backend="c")
def _singleton_scan(t):
  return (np.cumsum(t["x"]),)


@par.jit(backend="c")
def _sort_nonstreamable(t):
  return np.sort(t["x"])


@par.jit(backend="c")
def _two_pass_2d_fallback(t):
  x = t["x"]
  return x - np.mean(x)


# ---------------------------------------------------------------------------
# Pillar A: One Immutable Logical Schema + Isolated Query State
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prefetch", [0, 2])
@pytest.mark.parametrize("next_query", [_sum_x, _sum_y], ids=["rows", "columns"])
def test_query_isolation_and_caller_config_preservation_821(prefetch: int, next_query) -> None:
  parts = [Table({"x": a, "y": a + 10}) for a in (np.array([-5.0, -1.0]), np.array([2.0, 3.0, 4.0]))]
  log: list[tuple[int, tuple[str, ...]]] = []
  src = ArrowStreamSource.from_tables(parts, prefetch=prefetch, read_log=log)
  assert _positive_sum(src) == 9.0
  assert log == [(1, ("x",))]
  src.rewind()
  ref = ArrowStreamSource.from_tables(parts, prefetch=prefetch)
  assert next_query(src) == next_query(ref)
  assert src.column_names == ref.column_names == ("x", "y")

  # Caller-configured projection and predicates survive planning errors, transfer errors, and rewinds
  parts3 = [
    Table({"x": np.array([-5.0, -1.0]), "y": np.array([1.0, 2.0]), "z": np.array([9.0, 9.0])}),
    Table({"x": np.array([2.0, 3.0]), "y": np.array([4.0, 5.0]), "z": np.array([8.0, 8.0])}),
  ]
  src_cfg = ArrowStreamSource.from_tables(parts3, prefetch=prefetch)
  src_cfg.select_columns(("x", "y"))
  src_cfg.set_row_group_predicates((PredicateClause("x", "gt", 0.0),))
  with pytest.raises(NonStreamableError):
    _sort_nonstreamable(src_cfg)
  assert src_cfg.column_names == ("x", "y")
  assert src_cfg._predicates == (PredicateClause("x", "gt", 0.0),)

  def _fail_transfer(_batch):
    raise RuntimeError("boom")

  with pytest.raises(RuntimeError, match="boom"):
    get_execution_engine().run_stream_query(_positive_sum, src_cfg, stage_h2d=_fail_transfer)
  src_cfg.rewind()
  assert src_cfg.column_names == ("x", "y")
  assert src_cfg._predicates == (PredicateClause("x", "gt", 0.0),)
  assert _sum_y(src_cfg) == pytest.approx(9.0)


@pytest.mark.parametrize("rewind", [False, True])
def test_pruning_observes_live_data_mutations_832(rewind: bool) -> None:
  a = np.array([-1.0, -2.0])
  parts = [Table({"x": a}), Table({"x": np.array([5.0])})]
  src = ArrowStreamSource.from_tables(parts, prefetch=0)
  if rewind:
    np.testing.assert_array_equal(_positive(src), [5.0])
    assert src.row_groups_skipped == 1
    src.rewind()
  a.view()[0] = 3.0
  expected = _positive(Table({"x": np.concatenate([t["x"] for t in parts])}))
  np.testing.assert_array_equal(_positive(src), expected)

  # Removing the old maximum enables pruning on a subsequent live scan
  a.view()[0] = -3.0
  src.rewind()
  before_skip = src.row_groups_skipped
  np.testing.assert_array_equal(_positive(src), [5.0])
  assert src.row_groups_skipped == before_skip + 1

  # Mutating MaskedArray validity bit to expose a positive value prevents stale pruning
  vals = np.array([7.0, -2.0])
  mask = np.array([False, True])
  m_src = ArrowStreamSource.from_tables([Table({"x": MaskedArray(vals, mask)}, ("x",))], prefetch=0)
  m_src.set_row_group_predicates((PredicateClause("x", "gt", 0.0),))
  assert len(list(m_src)) == 0
  mask[0] = True
  m_src.rewind()
  assert len(list(m_src)) == 1

  # Introducing a NaN into [2.0, 2.0] prevents pruning on x != 2.0
  arr_nan = np.array([2.0, 2.0])
  n_src = ArrowStreamSource.from_tables([Table({"x": arr_nan})], prefetch=0)
  n_src.set_row_group_predicates((PredicateClause("x", "ne", 2.0),))
  assert len(list(n_src)) == 0
  arr_nan[1] = np.nan
  n_src.rewind()
  assert len(list(n_src)) == 1


@pytest.mark.parametrize("types", [("i8", "f8"), ("f8", "i8"), ("f4", "f8")])
@pytest.mark.parametrize("empty", [False, True])
def test_schema_validation_before_planning_833(types: tuple[str, str], empty: bool) -> None:
  first = np.array([] if empty else [1, 2], dtype=types[0])
  second = np.array([3.25, 4.25] if types[1].startswith("f") else [3, 4], dtype=types[1])
  log: list[tuple[int, tuple[str, ...]]] = []
  parts = [Table({"x": a}) for a in (first, second)]
  with pytest.raises(ValueError) as caught:
    ArrowStreamSource.from_tables(parts, read_log=log)
  assert "x" in str(caught.value)
  assert "batch 1" in str(caught.value)
  assert log == []


def test_schema_validation_shapes_columns_and_variable_rows_833_847() -> None:
  # Variable axis-0 row counts are allowed
  xs = [np.arange(n, dtype=np.int64) for n in (0, 2, 5)]
  s = ArrowStreamSource.from_tables([Table({"x": a}) for a in xs], prefetch=0)
  np.testing.assert_array_equal(s.materialize()["x"], np.concatenate(xs))

  # Conflicting trailing shapes rejected upfront
  with pytest.raises(ValueError, match="x"):
    ArrowStreamSource.from_tables([Table({"x": np.zeros((2, 2))}), Table({"x": np.zeros((2, 3))})])

  # Missing or reordered columns rejected upfront
  with pytest.raises(ValueError, match="batch 1"):
    ArrowStreamSource.from_tables([Table({"x": np.ones(2), "y": np.ones(2)}), Table({"x": np.ones(2)})])

  # Lazy custom producer changing dtype mid-stream rejected before reaching compiled code
  def _bad_lazy(_sel, _preds):
    yield Table({"x": np.array([1, 2], dtype=np.int64)})
    yield Table({"x": np.array([3.5, 4.5], dtype=np.float64)})

  lazy_src = ArrowStreamSource(
    column_names=("x",), dtypes={"x": np.dtype(np.int64)}, batch_iter_factory=_bad_lazy, prefetch=0
  )
  with pytest.raises(ValueError, match="x"):
    _sum_x(lazy_src)


@pytest.mark.parametrize("packed", [False, True])
def test_nullable_projection_and_validity_leaves_838(packed: bool) -> None:
  data = np.arange(6, dtype=np.int64)
  mask = np.array([True, True, False, True, False, True])

  def part(sl: slice) -> Table:
    v = MaskedArray(data[sl], mask[sl])
    return Table({"v": v, "other": data[sl] + 100, "dead": data[sl] + 9}, ("v",))

  expected = np.where(mask, data, data + 100)
  np.testing.assert_array_equal(_fill_masked(part(slice(None))), expected)
  log: list[tuple[int, tuple[str, ...]]] = []
  src = ArrowStreamSource.from_tables(
    [part(slice(0)), part(slice(2)), part(slice(2, None))], packed_nulls=packed, prefetch=0, read_log=log
  )
  np.testing.assert_array_equal(_fill_masked(src), expected)
  assert log and all(set(cols) == {"v", "other"} for _, cols in log)

  # Validity-only query reads ONLY "v" (not "other" or "dead") and works across alternating null-free/masked batches
  log_v: list[tuple[int, tuple[str, ...]]] = []
  src_alt = ArrowStreamSource.from_tables(
    [
      Table({"v": data[:2], "other": data[:2], "dead": data[:2]}, ("v",)),
      part(slice(2, None)),
    ],
    packed_nulls=packed,
    prefetch=0,
    read_log=log_v,
  )
  assert int(_valid_count(src_alt)) == int(np.sum(mask))
  assert log_v and all(cols == ("v",) for _, cols in log_v)

  # Empty masked stream matches materialized empty table
  empty_t = part(slice(0))
  np.testing.assert_array_equal(
    _fill_masked(ArrowStreamSource.from_tables([empty_t], packed_nulls=packed, prefetch=0)),
    _fill_masked(empty_t),
    strict=True,
  )


@pytest.mark.parametrize("ordered", [False, True])
def test_dictionary_remapper_ordered_vs_unordered_identity_839(ordered: bool) -> None:
  rm = DictionaryRemapper()
  codes = np.array([1, 2, 0], dtype=np.int8)
  keys = np.array([10, 10, 20])
  for _ in range(2):
    col = EncodedArray(codes.copy(), keys.copy(), ordered=ordered)
    out, _, remap = rm.remap_chunk(col)
    np.testing.assert_array_equal(rm.domain[out], keys[codes])
    if ordered:
      np.testing.assert_array_equal(remap, np.arange(3))
      np.testing.assert_array_equal(rm.domain, keys)
      np.testing.assert_array_equal(out, codes)
    else:
      np.testing.assert_array_equal(rm.domain, [10, 20])

  if ordered:
    # Reordered dictionary with same multiset is rejected and leaves remapper state intact
    with pytest.raises(ValueError, match="ordered dictionary"):
      rm.remap_chunk(EncodedArray(codes, keys[[0, 2, 1]], ordered=True))
    # Subsequent valid chunk with null codes still succeeds
    null_col = EncodedArray(codes.copy(), keys.copy(), valid=np.array([True, False, True]), ordered=True)
    out_n, val_n, remap_n = rm.remap_chunk(null_col)
    np.testing.assert_array_equal(remap_n, np.arange(3))
    np.testing.assert_array_equal(out_n[val_n], codes[val_n])


def test_empty_arrow_c_stream_schema_containers_and_release_once_840() -> None:
  """Zero-PyArrow Arrow C Stream zero-batch parity & deterministic single-release check."""

  def _make_empty_capsule(proto_val, *, name: bytes = b""):
    counts = {"schema_rel": 0, "stream_rel": 0}
    state: dict[str, object] = {}

    @ar._STREAM_GET_SCHEMA
    def _gs(_sp, out_ptr):
      sch = ar._build_export_schema(proto_val, name=name)

      @ar._SCHEMA_RELEASE
      def _wrap_rel(ptr):
        counts["schema_rel"] += 1
        ar._release_exported_schema(ptr)

      sch.release = _wrap_rel
      state["keep_rel"] = _wrap_rel
      ctypes.memmove(out_ptr, ctypes.byref(sch), ctypes.sizeof(ar.ArrowSchema))
      return 0

    @ar._STREAM_GET_NEXT
    def _gn(_sp, out_ptr):
      out_ptr.contents.release = ctypes.cast(0, ar._ARRAY_RELEASE)
      return 0

    @ar._STREAM_GET_LAST_ERROR
    def _gle(_sp):
      return 0

    @ar._STREAM_RELEASE
    def _st_rel(ptr):
      counts["stream_rel"] += 1
      tok = int(ptr.contents.private_data or 0)
      if tok:
        with ar._EXPORT_LOCK:
          ar._EXPORT_REGISTRY.pop(tok, None)
      ptr.contents.release = ctypes.cast(0, ar._STREAM_RELEASE)

    st = ar.ArrowArrayStream()
    st.get_schema = _gs
    st.get_next = _gn
    st.get_last_error = _gle
    st.release = _st_rel
    st.private_data = ar._alloc_export_token({"keep": [state, _gs, _gn, _gle, _st_rel]})
    addr = ctypes.addressof(st)
    with ar._EXPORT_LOCK:
      ar._CAPSULE_STRUCTS[addr] = st
    return ar._PyCapsule_New(addr, ar._STREAM_NAME, ctypes.cast(ar._destroy_stream_capsule, ctypes.c_void_p)), counts

  protos = [
    np.empty(0, dtype=np.int64),
    RaggedArray(np.empty(0, dtype=np.uint8), np.zeros(1, dtype=np.int32), "u"),
    RaggedArray(np.empty(0, dtype=np.int64), np.zeros(1, dtype=np.int32), "+l"),
  ]
  for proto in protos:
    cap_eager, c_eager = _make_empty_capsule(proto)
    cap_lazy, c_lazy = _make_empty_capsule(proto)
    expected = from_arrow(cap_eager)
    got = from_arrow_stream(cap_lazy, prefetch=0).materialize()["value"]
    assert type(got) is type(expected)
    if isinstance(got, np.ndarray):
      np.testing.assert_array_equal(got, expected, strict=True)
    else:
      np.testing.assert_array_equal(got.values, expected.values, strict=True)
      np.testing.assert_array_equal(got.offsets, expected.offsets, strict=True)
    assert c_eager == {"schema_rel": 1, "stream_rel": 1}
    assert c_lazy == {"schema_rel": 1, "stream_rel": 1}

  # All-pruned in-memory source preserves exact schema (2D dense shape + RaggedArray)
  rag = RaggedArray(np.frombuffer(b"ab", dtype=np.uint8), np.array([0, 1, 2], dtype=np.int32), "u")
  src_pruned = ArrowStreamSource.from_tables(
    [Table({"x": np.array([-5.0, -1.0]), "m": np.zeros((2, 3), dtype=np.float32), "s": rag})],
    prefetch=0,
  )
  src_pruned.set_row_group_predicates((PredicateClause("x", "gt", 10.0),))
  mat = src_pruned.materialize()
  assert mat["x"].shape == (0,) and mat["x"].dtype == np.float64
  assert mat["m"].shape == (0, 3) and mat["m"].dtype == np.float32
  assert isinstance(mat["s"], RaggedArray) and len(mat["s"]) == 0


@pytest.mark.parametrize("kind", ["int64", "text", "list"])
def test_schema_only_pyarrow_stream_840(kind: str) -> None:
  pa = pytest.importorskip("pyarrow")
  dtype = {"int64": pa.int64(), "text": pa.string(), "list": pa.list_(pa.int64())}[kind]

  def source():
    return pa.chunked_array([], type=dtype)

  expected = par.from_arrow_stream(source(), lazy=False)
  got = par.from_arrow_stream(source(), prefetch=0).materialize()["value"]
  assert type(got) is type(expected)
  if isinstance(got, np.ndarray):
    np.testing.assert_array_equal(got, expected, strict=True)
  else:
    np.testing.assert_array_equal(got.values, expected.values, strict=True)
    np.testing.assert_array_equal(got.offsets, expected.offsets, strict=True)


@pytest.mark.parametrize("fn", [_row_sum, _col0], ids=["rows", "slice0"])
@pytest.mark.parametrize("shape", [(4, 1), (4, 2), (4, 2, 3)])
def test_dense_rank_preservation_847(fn, shape: tuple[int, ...]) -> None:
  x = np.arange(np.prod(shape), dtype=float).reshape(shape)
  expected = fn(Table({"x": x}))
  src = _source(x, [0, 1])
  np.testing.assert_array_equal(fn(src), expected, strict=True)
  plan = get_execution_engine().last_stream_plan
  assert plan.mode == "chunk_local" and plan.num_passes == 1


def test_dense_rank_inner_slice_and_axis0_reduce_847() -> None:
  x = np.arange(24.0).reshape(4, 2, 3)
  np.testing.assert_array_equal(_col1(_source(x, [0, 1, 3])), _col1(Table({"x": x})), strict=True)
  assert get_execution_engine().last_stream_plan.mode == "chunk_local"
  np.testing.assert_array_equal(_axis0_sum(_source(x, [0, 1, 3])), _axis0_sum(Table({"x": x})), strict=True)
  assert get_execution_engine().last_stream_plan.mode == "monoid_reduce"


# ---------------------------------------------------------------------------
# Pillar B: One Explicit Dependency Schedule & Observable Behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  "fn",
  [_length_as_data, _scalar_size, _filter_by_len, _filtered_len_data, _filtered_len_scalar, _ones_like_col],
  ids=["vector", "scalar", "filter_len", "filt_len_vec", "filt_len_scalar", "ones_like"],
)
@pytest.mark.parametrize("cuts", [(), (2,), (0, 1, 1, 5)])
def test_extent_dependencies_partition_invariance_822(fn, cuts: tuple[int, ...]) -> None:
  x = np.arange(1.0, 7.0)
  expected = fn(Table({"x": x}))
  got = fn(_source(x, cuts))
  assert np.isscalar(got) == np.isscalar(expected)
  np.testing.assert_array_equal(got, expected)


def test_extent_oneshot_and_2d_size_822() -> None:
  x = np.arange(1.0, 7.0)
  # Allocation-only ones_like stays single-pass chunk_local
  ones_src = _source(x, (2,), rewindable=False)
  np.testing.assert_array_equal(_ones_like_col(ones_src), np.ones_like(x))
  assert get_execution_engine().last_stream_plan.uses_global_extent is False
  assert get_execution_engine().last_stream_plan.num_passes == 1

  # Scalar extent succeeds in 1 pass even on a one-shot source
  assert _scalar_size(_source(x, (2,), rewindable=False)) == 6

  # Row-emitting extent-as-data rejects a one-shot source BEFORE pulling any batch
  one_shot = _source(x, (2,), rewindable=False)
  with pytest.raises(NonRewindableStreamError) as caught:
    _length_as_data(one_shot)
  assert caught.value.required_passes == 2
  assert one_shot.batches_read == 0

  # 2D .size counts axis 0 and multiplies by fixed trailing shape
  x2 = np.arange(12.0).reshape(4, 3)
  assert _total_size(_source(x2, (0, 1, 3))) == 12


@pytest.mark.parametrize(
  "fn",
  [_positions, _where_positions, _arange_only, _with_positions, _weighted_positions_sum],
  ids=["nonzero", "where", "arange", "arithmetic", "weighted_sum"],
)
@pytest.mark.parametrize("cuts", [(), (2,), (1, 1, 4)])
def test_global_coordinates_partition_invariance_823(fn, cuts: tuple[int, ...]) -> None:
  x = np.arange(1.0, 7.0)
  expected = fn(Table({"x": x}))
  np.testing.assert_array_equal(fn(_source(x, cuts)), expected)


def test_global_coordinates_planner_and_callee_escape_823() -> None:
  x = np.arange(1.0, 7.0)
  # Plain local map does NOT require global offsets
  p_plain = analyze_stream_plan(_ones_like_col.specialize(Table({"x": x})), column_names=("x",))
  assert p_plain.uses_global_positions is False

  # Escaping positions through a modular callee flags uses_global_positions=True and matches Table
  p_call = analyze_stream_plan(_callee_escaping_positions.specialize(Table({"x": x})), column_names=("x",))
  assert p_call.uses_global_positions is True
  _assert_same_tree(_callee_escaping_positions(_source(x, (2,))), _callee_escaping_positions(Table({"x": x})))

  # Custom source without skipped-row-offset tracking still returns exact global positions
  parts = [Table({"x": x[:2]}), Table({"x": x[2:]})]
  custom_src = ArrowStreamSource(
    column_names=("x",),
    dtypes={"x": np.dtype(np.float64)},
    batch_iter_factory=lambda _sel, _preds: iter(parts),
    prefetch=0,
    tracks_skipped_row_offsets=False,
  )
  np.testing.assert_array_equal(_positions(custom_src), _positions(Table({"x": x})))


@pytest.mark.parametrize("fn", [_checked_twopass, _checked_reduce], ids=["two_pass", "single_reduce"])
@pytest.mark.parametrize("xs", [[-4.0, 6.0], [4.0, -6.0]])
def test_runtime_checks_global_scope_824(fn, xs: list[float]) -> None:
  x = np.array(xs)
  full = Table({"x": x})
  source = _source(x, [1])
  if x.sum() < 0:
    np.testing.assert_array_equal(fn(source), fn(full))
  else:
    with pytest.raises(AssertionError) as ref:
      fn(full)
    with pytest.raises(AssertionError) as got:
      fn(source)
    assert got.value.args == ref.value.args


def test_runtime_checks_ordering_pruning_and_length_824() -> None:
  # Two failing checks preserve exact first exception and args
  x_bad = np.array([-4.0, 6.0])
  with pytest.raises(AssertionError) as ref:
    _checked_two_order(Table({"x": x_bad}))
  with pytest.raises(AssertionError) as got:
    _checked_two_order(_source(x_bad, [1]))
  assert got.value.args == ref.value.args == ("first failure",)

  # Check over unguarded sum prevents unsafe predicate pushdown from skipping negative rows
  x_cf = np.array([-100.0, 20.0])
  np.testing.assert_array_equal(_checked_and_filtered(_source(x_cf, [1])), _checked_and_filtered(Table({"x": x_cf})))

  # Global length guard matches Table on both failing and passing inputs
  with pytest.raises(AssertionError) as got_len:
    _checked_length(_source(np.array([1.0, 2.0]), [1]))
  assert got_len.value.args == ("too short",)
  x_ok = np.arange(1.0, 6.0)
  np.testing.assert_array_equal(_checked_length(_source(x_ok, [2])), _checked_length(Table({"x": x_ok})))

  # Empty stream still evaluates global check
  empty_t = Table({"x": np.empty(0, dtype=np.float64)})
  with pytest.raises(AssertionError, match="unexpected nonnegative sum"):
    _checked_twopass(ArrowStreamSource.from_tables([empty_t], prefetch=0))


@pytest.mark.parametrize("at", [1, 2, 3])
def test_transfer_failure_is_terminal_no_retry_825(at: int, monkeypatch: pytest.MonkeyPatch) -> None:
  src = _source(np.arange(6.0), [2])
  err = RuntimeError("transfer failed")
  calls: list[int] = []

  def transfer(batch):
    calls.append(len(batch))
    if len(calls) == at:
      raise err
    return batch

  def forbidden(*args, **kwargs):
    pytest.fail("retried a started plan by materializing")

  monkeypatch.setattr(ArrowStreamSource, "materialize", forbidden)
  with pytest.raises(RuntimeError) as caught:
    get_execution_engine().run_stream_query(_centered, src, stage_h2d=transfer)
  assert caught.value is err
  assert len(calls) == at


def test_producer_failure_is_terminal_and_preflight_fallback_works_825(monkeypatch: pytest.MonkeyPatch) -> None:
  err = IOError("disk read error")
  closed = [0]

  def _failing_factory(_sel, _preds):
    try:
      yield Table({"x": np.array([1.0, 2.0])})
      raise err
    finally:
      closed[0] += 1

  src = ArrowStreamSource(
    column_names=("x",), dtypes={"x": np.dtype(np.float64)}, batch_iter_factory=_failing_factory, prefetch=0
  )

  def forbidden(*args, **kwargs):
    pytest.fail("retried a started plan by materializing")

  monkeypatch.setattr(ArrowStreamSource, "materialize", forbidden)
  with pytest.raises(IOError) as caught:
    _centered(src)
  assert caught.value is err
  assert closed[0] == 1

  # Positive control: preflight-declined rewindable 2D two-pass fallback still succeeds cleanly
  x2 = np.arange(8.0).reshape(4, 2)
  np.testing.assert_allclose(_two_pass_2d_fallback(_source(x2, [2])), _two_pass_2d_fallback(Table({"x": x2})))


@pytest.mark.parametrize("name", ["gain", "is_gpu", "stage_h2d", "backend", "spill_watermark_bytes"])
def test_user_kwargs_bound_independently_of_engine_options_826(name: str) -> None:
  x = np.arange(1.0, 7.0)
  kw = {name: 5}
  expected = _scaled_kwargs(Table({"x": x}), **kw)
  np.testing.assert_array_equal(expected, x * 5)
  np.testing.assert_array_equal(_scaled_kwargs(_source(x, [2]), **kw), expected)
  stats = get_execution_engine().last_stream_stats
  assert stats is not None and stats.h2d_transfers == 0 and stats.gpu_updates == 0


def test_required_kwonly_and_named_stream_source_826() -> None:
  x = np.arange(1.0, 7.0)
  expected = _kwonly_required(t=Table({"x": x}), is_gpu=3, stage_h2d=10)
  got = _kwonly_required(t=_source(x, [2]), is_gpu=3, stage_h2d=10)
  np.testing.assert_array_equal(got, expected, strict=True)


@pytest.mark.parametrize(
  "fn",
  [_singleton_sum, _nested_sums, _repeated_and_static, _custom_monoid_singleton, _singleton_scan],
  ids=["singleton", "nested", "repeated_static", "custom_monoid", "scan_singleton"],
)
@pytest.mark.parametrize("cuts", [(), (2,), (0, 1, 4)])
def test_result_tree_preservation_827(fn, cuts: tuple[int, ...]) -> None:
  x = np.arange(1.0, 7.0)
  rtol = 1e-12 if fn is _custom_monoid_singleton else 0.0
  _assert_same_tree(fn(_source(x, cuts)), fn(Table({"x": x})), rtol=rtol)


def test_custom_user_combiner_twopass_parity() -> None:
  x = np.arange(1.0, 7.0)
  np.testing.assert_allclose(_custom_monoid_twopass(_source(x, [2, 4])), _custom_monoid_twopass(Table({"x": x})))


@pytest.mark.parametrize("fn", [_centered, _independent_stats, _normalize], ids=["center", "indep_stats", "dependent"])
def test_dependency_schedule_matches_observed_passes_845(fn) -> None:
  x = np.arange(7.0)
  expected = fn(Table({"x": x}))
  log: list[tuple[int, tuple[str, ...]]] = []
  src = _source(x, [3], read_log=log)
  np.testing.assert_allclose(fn(src), expected)
  plan = get_execution_engine().last_stream_plan
  assert [i for i, _ in log] == [0, 1] * plan.num_passes
  assert src.batches_read == len(log)

  # One-shot source reports the exact scheduled required_passes before pulling any batch
  one_shot = _source(x, [3], rewindable=False)
  with pytest.raises(NonRewindableStreamError) as caught:
    fn(one_shot)
  assert caught.value.required_passes == plan.num_passes
  assert one_shot.batches_read == 0


# ---------------------------------------------------------------------------
# Pillar C: Layout-Independent Combiners
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunks", [[], ["a", "b"], [None, "b"], ["a", None, "b"], ["a", "b", None]])
def test_spill_presence_independent_of_none_payload_841(chunks: list[str | None]) -> None:
  def append(a, b):
    return None if a is None or b is None else a + b

  expected = None if None in chunks else "".join(chunks)
  for limit in (None, 2, 1, 0):
    state, stats = get_execution_engine().run_streaming_3stage(
      chunks,
      init_state=str,
      update_chunk=lambda a, b, offset: append(a, b),
      merge_states=append,
      state_bytes_fn=lambda s: 0 if s is None else len(s),
      spill_watermark_bytes=limit,
    )
    assert state == expected, (chunks, limit, stats.spill_count)
    if chunks[:2] == ["a", "b"] and limit in (1, 2):
      assert stats.spill_count == 2 // limit


def test_spill_presence_inmemory_fallback_and_tuple_state_841() -> None:
  # Unpicklable callable forces in-memory spill fallback; active tail None must still be merged
  marker = lambda x: x  # noqa: E731

  def combine(a, b):
    if a is None or b is None:
      return None
    return (a[0] + b[0], marker)

  state, stats = get_execution_engine().run_streaming_3stage(
    [("x", marker), ("y", marker), None],
    init_state=lambda: ("", marker),
    update_chunk=lambda a, b, _off: combine(a, b),
    merge_states=combine,
    state_bytes_fn=lambda s: 0 if s is None else len(s[0]),
    spill_watermark_bytes=1,
  )
  assert stats.spill_count == 2
  assert state is None


@pytest.mark.parametrize("shape", [(4,), (4, 2), (4, 2, 3)])
@pytest.mark.parametrize("k", [1, 3])
def test_witness_flat_element_indices_842(shape: tuple[int, ...], k: int) -> None:
  a = np.arange(np.prod(shape), dtype=np.int64).reshape(shape)
  flat = a.ravel()
  flat[-2] = flat[-1]
  for split in range(len(a) + 1):
    parts = [a[:split], a[split:split], a[split:]]
    if k == 1:
      v, i = stream_reduce(parts, global_argmax_combiner())
      assert i == np.argmax(flat)
      assert flat[i] == v
    else:
      values, idx = stream_reduce(parts, topk_combiner(k))
      expected = sorted(range(flat.size), key=lambda j: -int(flat[j]))[:k]
      np.testing.assert_array_equal(idx, expected)
      np.testing.assert_array_equal(values, flat[idx])


def test_witness_strided_explicit_offset_nans_and_shape_validation_842() -> None:
  # Fortran-strided 2D array with explicit nonzero row offset and boundary tie
  a = np.asfortranarray(np.array([[1.0, 9.0], [9.0, 2.0], [3.0, np.nan]], dtype=np.float64))
  parts_with_off = [(a[:1], 10), (a[1:], 11)]
  v, idx = stream_reduce(parts_with_off, global_argmax_combiner())
  assert math.isnan(v) and idx == 10 * 2 + int(np.argmax(a.ravel(order="C")))

  top_v, top_i = stream_reduce(parts_with_off, topk_combiner(3))
  np.testing.assert_array_equal(top_i, [21, 22, 24])
  np.testing.assert_array_equal(top_v, [9.0, 9.0, 3.0])

  # Mismatched trailing shapes and 0-D arrays rejected explicitly
  for comb in (global_argmax_combiner(), topk_combiner(2)):
    with pytest.raises(ValueError, match="trailing shape"):
      stream_reduce([np.zeros((2, 2)), np.zeros((2, 3))], comb)
    with pytest.raises(ValueError, match="rank >= 1"):
      stream_reduce([np.array(5.0)], comb)


@pytest.mark.parametrize("width", [2, 4, 8])
@pytest.mark.parametrize("order", ["=", "S"])
@pytest.mark.parametrize("k", [2, 7])
def test_topk_byte_order_independent_numeric_order_843(width: int, order: str, k: int) -> None:
  dt = np.dtype(f"i{width}").newbyteorder(order)
  x = np.array([3, 4, 1, 256, 4, np.iinfo(dt).min, -2], dtype=dt)
  ref = sorted(range(len(x)), key=lambda i: (-int(x[i]), i))[:k]
  for chunks in ([x], [x[:3], x[3:]], [x[:0], x]):
    values, idx = stream_reduce(chunks, topk_combiner(k))
    np.testing.assert_array_equal(idx, ref)
    np.testing.assert_array_equal(values, x[ref])


def test_descending_order_key_monotonicity_across_byte_orders_843() -> None:
  for width in (2, 4, 8):
    for order in ("<", ">"):
      dt = np.dtype(f"i{width}").newbyteorder(order)
      info = np.iinfo(dt)
      asc = np.array([info.min, info.min + 1, -256, -1, 0, 1, 256, info.max - 1, info.max], dtype=dt)
      keys = _descending_order_key(asc)
      assert bool(np.all(keys[:-1] > keys[1:])), (dt, keys)


# ---------------------------------------------------------------------------
# Regression invariants for #880-#884 (scheduled stream execution correctness)
# ---------------------------------------------------------------------------


@par.jit(backend="c")
def _filtered_multi_consumer_positions(t):
  x = t["x"]
  y = x[x > 0.0]
  return np.arange(len(y)), y + np.arange(len(y)), y * 2.0 + np.arange(len(y))


@par.jit(backend="c")
def _direct_col_and_len(t):
  x = t["x"]
  return x, len(x)


@par.jit(backend="c")
def _direct_col_and_mean(t):
  x = t["x"]
  return x, np.mean(x)


@par.jit(backend="c")
def _checked_len_then_direct_col(t):
  x = t["x"]
  assert len(x) > 1, "too few rows"
  return x


@par.jit(backend="c")
def _max_and_len(t):
  x = t["x"]
  return np.max(x), len(x)


@par.jit(backend="c")
def _sum_and_len(t):
  x = t["x"]
  return np.sum(x), len(x)


@par.jit(backend="c")
def _sum_max_and_len(t):
  x = t["x"]
  return np.sum(x), np.max(x), len(x)


@par.jit(backend="c")
def _local_then_len_map(t):
  x = t["x"]
  return x + 1.0, x + len(x)


@par.jit(backend="c")
def _len_then_local_map(t):
  x = t["x"]
  return x + len(x), x + 1.0


@par.jit(backend="c")
def _direct_and_len_map(t):
  x = t["x"]
  return x, x + len(x)


@par.jit(backend="c")
def _reduce_check_then_scalar_check(t, ok=False):
  x = t["x"]
  assert np.sum(x) < 0.0, "first"
  assert ok, "second"
  return x * 2.0


@par.jit(backend="c")
def _len_check_then_max(t):
  x = t["x"]
  assert len(x) > 0, "empty len"
  return np.max(x)


@pytest.mark.parametrize(
  "cuts",
  [
    [],
    [2],
    [1, 1, 3],
    [0, 2, 2, 4, 4],
  ],
)
def test_filtered_multi_consumer_positions_880(cuts: list[int]) -> None:
  x = np.array([1.0, -1.0, 2.0, 3.0], dtype=np.float64)
  ref = _filtered_multi_consumer_positions(Table({"x": x}))
  got = _filtered_multi_consumer_positions(_source(x, cuts, rewindable=False))
  _assert_same_tree(got, ref)
  # Also verify all-filtered-out input
  x_neg = np.array([-1.0, -2.0, -3.0], dtype=np.float64)
  _assert_same_tree(
    _filtered_multi_consumer_positions(_source(x_neg, [1, 1], rewindable=False)),
    _filtered_multi_consumer_positions(Table({"x": x_neg})),
  )


@pytest.mark.parametrize("cuts", [[], [2], [0, 2, 2, 4]])
def test_direct_returned_input_column_with_scalars_881(cuts: list[int]) -> None:
  x = np.array([1.0, -1.0, 2.0, 3.0], dtype=np.float64)
  tbl = Table({"x": x})

  # Single-use AND rewindable sources work for `return x, len(x)` (single emit+count pass)
  ref_len = _direct_col_and_len(tbl)
  for rewindable in (False, True):
    _assert_same_tree(_direct_col_and_len(_source(x, cuts, rewindable=rewindable)), ref_len)

  # Empty batches with zero total rows also match materialized output
  x0 = np.empty(0, dtype=np.float64)
  _assert_same_tree(_direct_col_and_len(_source(x0, [0, 0], rewindable=False)), _direct_col_and_len(Table({"x": x0})))

  # Mixed reduction + direct input column (`return x, np.mean(x)`)
  ref_mean = _direct_col_and_mean(tbl)
  _assert_same_tree(_direct_col_and_mean(_source(x, cuts, rewindable=True)), ref_mean, rtol=1e-12)
  with pytest.raises(NonRewindableStreamError):
    _direct_col_and_mean(_source(x, cuts, rewindable=False))

  # Global check followed by direct returned column (`assert len(x) > 1; return x`)
  ref_chk = _checked_len_then_direct_col(tbl)
  _assert_same_tree(_checked_len_then_direct_col(_source(x, cuts, rewindable=True)), ref_chk)
  with pytest.raises(AssertionError, match="too few rows"):
    _checked_len_then_direct_col(_source(np.array([5.0]), [], rewindable=True))


def test_empty_non_identity_reduction_raises_declared_error_882() -> None:
  x0 = np.empty(0, dtype=np.float64)
  with pytest.raises(ValueError, match="zero-size array to maximum") as mat_exc:
    _max_and_len(Table({"x": x0}))

  for cuts in ([], [0], [0, 0]):
    with pytest.raises(ValueError, match="zero-size array to maximum") as stream_exc:
      _max_and_len(_source(x0, cuts, rewindable=True))
    assert str(stream_exc.value) == str(mat_exc.value)
    assert getattr(stream_exc.value, "__notes__", ()) == getattr(mat_exc.value, "__notes__", ())

    with pytest.raises(ValueError, match="zero-size array to maximum") as mix_exc:
      _sum_max_and_len(_source(x0, cuts, rewindable=True))
    assert str(mix_exc.value) == str(mat_exc.value)

    # Neutral initialized reduction (sum) still returns its identity (0.0) on empty input
    _assert_same_tree(_sum_and_len(_source(x0, cuts, rewindable=True)), _sum_and_len(Table({"x": x0})))

  # Empty batches around real rows succeed and match materialized output
  x = np.array([-3.0, 7.5, 2.0], dtype=np.float64)
  for cuts in ([0, 0, 1, 1, 3, 3], [0, 2, 3]):
    _assert_same_tree(_max_and_len(_source(x, cuts, rewindable=True)), _max_and_len(Table({"x": x})))

  # Earlier failing check before empty reduction preserves check order
  with pytest.raises(AssertionError, match="empty len"):
    _len_check_then_max(_source(x0, [0], rewindable=True))


@pytest.mark.parametrize("cuts", [[], [2], [0, 1, 1, 3, 4]])
def test_multi_emit_pass_output_collection_883(cuts: list[int]) -> None:
  x = np.array([1.0, -1.0, 2.0, 3.0], dtype=np.float64)
  tbl = Table({"x": x})
  for fn in (_local_then_len_map, _len_then_local_map, _direct_and_len_map):
    ref = fn(tbl)
    got = fn(_source(x, cuts, rewindable=True))
    _assert_same_tree(got, ref)

  # Empty stream matches materialized empty output for both tuple orders
  x0 = np.empty(0, dtype=np.float64)
  tbl0 = Table({"x": x0})
  for fn in (_local_then_len_map, _len_then_local_map, _direct_and_len_map):
    _assert_same_tree(fn(_source(x0, [0, 0], rewindable=True)), fn(tbl0))


@pytest.mark.parametrize("cuts", [[], [2]])
def test_check_source_order_preserved_across_dependencies_884(cuts: list[int]) -> None:
  x_pos = np.array([1.0, -1.0, 2.0, 3.0], dtype=np.float64)  # sum = 5.0 (fails "first")
  x_neg = np.array([-5.0, 1.0, -2.0, 1.0], dtype=np.float64)  # sum = -5.0 (passes "first")

  # 1. Both fail -> must raise "first" (matching materialized call & source notes), NOT "second"
  with pytest.raises(AssertionError, match="first") as mat_both:
    _reduce_check_then_scalar_check(Table({"x": x_pos}), ok=False)
  with pytest.raises(AssertionError, match="first") as stream_both:
    _reduce_check_then_scalar_check(_source(x_pos, cuts, rewindable=True), ok=False)
  assert stream_both.value.args == mat_both.value.args
  assert getattr(stream_both.value, "__notes__", ()) == getattr(mat_both.value, "__notes__", ())

  # 2. First fails, second passes -> raises "first"
  with pytest.raises(AssertionError, match="first") as stream_first:
    _reduce_check_then_scalar_check(_source(x_pos, cuts, rewindable=True), ok=True)
  assert stream_first.value.args == mat_both.value.args

  # 3. First passes, second fails -> raises "second"
  with pytest.raises(AssertionError, match="second") as mat_second:
    _reduce_check_then_scalar_check(Table({"x": x_neg}), ok=False)
  with pytest.raises(AssertionError, match="second") as stream_second:
    _reduce_check_then_scalar_check(_source(x_neg, cuts, rewindable=True), ok=False)
  assert stream_second.value.args == mat_second.value.args
  assert getattr(stream_second.value, "__notes__", ()) == getattr(mat_second.value, "__notes__", ())

  # 4. Both pass after earlier failures -> exact match with materialized output
  _assert_same_tree(
    _reduce_check_then_scalar_check(_source(x_neg, cuts, rewindable=True), ok=True),
    _reduce_check_then_scalar_check(Table({"x": x_neg}), ok=True),
  )
