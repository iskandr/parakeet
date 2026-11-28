"""Tests for Apache Arrow C Data Interface, core generalizations, and wrapper modules.

Covers:
1. Zero-dependency Apache Arrow C Data / PyCapsule Interface (primitives,
   booleans, validity bitmaps, MaskedArray, RaggedArray Binary/List, Table,
   ArrowArrayStream, non-zero offsets, zero-copy verification, lifetime/GC,
   and automatic @par.jit ingestion of foreign __arrow_c_array__/__arrow_c_stream__).
2. Core compiler & primitive generalizations: par.scatter_reduce (add/mul/min/max
   + where + sibling fusion), np.{multiply,minimum,maximum}.at, generic record
   dunder operator overloading on plain user @dataclasses, and compile-time
   dict literals/unpacking/comprehensions.
3. Explicit wrapper modules: parakeet.numpy, parakeet.scipy, parakeet.arrow,
   and parakeet.pandas (zero-sidecar columnar operations over core Index* IR).
"""

from __future__ import annotations

import ctypes
import gc
from dataclasses import dataclass

import numpy as np
import pytest

import parakeet as par
import parakeet.arrow as pa_pk
import parakeet.numpy as pnp
import parakeet.pandas as ppd
import parakeet.scipy as psp


# ---------------------------------------------------------------------------
# 1. Core generalizations: scatter_reduce, ufunc.at, record dunders, dict comps
# ---------------------------------------------------------------------------


def test_scatter_reduce_all_ops_and_where():
  @par.jit
  def agg_all(n, keys, vals, mask):
    s = par.scatter_reduce(n, keys, vals, op="add", where=mask)
    p = par.scatter_reduce(n, keys, vals, op="mul", where=mask)
    lo = par.scatter_reduce(n, keys, vals, op="min", where=mask)
    hi = par.scatter_reduce(n, keys, vals, op="max", where=mask)
    return s, p, lo, hi

  keys = np.array([0, 2, 0, 1, 2, 0], dtype=np.int64)
  vals = np.array([2.0, 5.0, 3.0, 7.0, 4.0, 100.0], dtype=np.float32)
  mask = np.array([True, True, True, True, True, False], dtype=np.bool_)

  s, p, lo, hi = agg_all(4, keys, vals, mask)
  np.testing.assert_allclose(s, [5.0, 7.0, 9.0, 0.0])
  np.testing.assert_allclose(p, [6.0, 7.0, 20.0, 1.0])
  np.testing.assert_allclose(lo[:3], [2.0, 7.0, 4.0])
  assert np.isposinf(lo[3])
  np.testing.assert_allclose(hi[:3], [3.0, 7.0, 5.0])
  assert np.isneginf(hi[3])

  # Verify all 4 sibling IndexScatters sharing (keys, mask) fuse into ONE pass!
  rep = par.show_rewrite(agg_all, 4, keys, vals, mask)
  assert rep.before_scatters == 4
  assert rep.after_scatters == 1


def test_ufunc_at_generalized_ops():
  @par.jit
  def apply_at(idx, vals):
    s = np.zeros(4, dtype=np.float32)
    p = np.ones(4, dtype=np.float32)
    lo = np.full(4, np.float32(np.inf), dtype=np.float32)
    hi = np.full(4, np.float32(-np.inf), dtype=np.float32)
    np.add.at(s, idx, vals)
    np.multiply.at(p, idx, vals)
    np.minimum.at(lo, idx, vals)
    np.maximum.at(hi, idx, vals)
    return s, p, lo, hi

  idx = np.array([1, 1, 3, 0, 3], dtype=np.int64)
  vals = np.array([2.0, 5.0, 3.0, 4.0, 9.0], dtype=np.float32)
  s, p, lo, hi = apply_at(idx, vals)
  np.testing.assert_allclose(s, [4.0, 7.0, 0.0, 12.0])
  np.testing.assert_allclose(p, [4.0, 10.0, 1.0, 27.0])
  np.testing.assert_allclose(lo[[0, 1, 3]], [4.0, 2.0, 3.0])
  np.testing.assert_allclose(hi[[0, 1, 3]], [4.0, 5.0, 9.0])


def test_generic_record_dunder_overloading():
  @dataclass(frozen=True)
  class Vec2:
    x: object
    y: object

    def __add__(self, other):
      if isinstance(other, Vec2):
        return Vec2(self.x + other.x, self.y + other.y)
      return Vec2(self.x + other, self.y + other)

    def __radd__(self, other):
      return Vec2(other + self.x, other + self.y)

    def __mul__(self, scale):
      return Vec2(self.x * scale, self.y * scale)

    def __neg__(self):
      return Vec2(-self.x, -self.y)

    def __abs__(self):
      return np.sqrt(self.x * self.x + self.y * self.y)

    def __len__(self):
      return len(self.x)

  @par.jit
  def compute(a, b):
    c = -(1.0 + (a + b) * 2.0)
    return abs(c), len(c)

  a = Vec2(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
  b = Vec2(np.array([0.5, -1.0]), np.array([-1.0, 0.5]))
  mag, n = compute(a, b)
  exp_x = -(1.0 + (a.x + b.x) * 2.0)
  exp_y = -(1.0 + (a.y + b.y) * 2.0)
  np.testing.assert_allclose(mag, np.sqrt(exp_x**2 + exp_y**2))
  assert n == 2


def test_compile_time_dict_literals_unpack_and_comp():
  @par.jit
  def transform(d, scale):
    doubled = {k: v * scale for k, v in d.items()}
    extended = {**doubled, "sum_ab": doubled["a"] + doubled["b"]}
    return extended, len(extended)

  d = {"a": np.array([1.0, 2.0, 3.0]), "b": np.array([10.0, 20.0, 30.0])}
  out, n = transform(d, 2.0)
  assert n == 3
  assert list(out.keys()) == ["a", "b", "sum_ab"]
  np.testing.assert_allclose(out["sum_ab"], [22.0, 44.0, 66.0])


# ---------------------------------------------------------------------------
# 2. Zero-dependency Apache Arrow C Data / PyCapsule Interface
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  "arr",
  [
    np.array([True, False, True, True, False, False, True, False, True], dtype=np.bool_),
    np.array([-5, 0, 127], dtype=np.int8),
    np.array([0, 42, 255], dtype=np.uint8),
    np.array([-1000, 0, 32000], dtype=np.int16),
    np.array([0, 65535], dtype=np.uint16),
    np.array([-100000, 7, 999999], dtype=np.int32),
    np.array([0, 123456], dtype=np.uint32),
    np.array([-(10**12), 0, 10**12], dtype=np.int64),
    np.array([0, 10**12], dtype=np.uint64),
    np.array([1.25, -3.5, 0.0], dtype=np.float32),
    np.array([1.25, -3.5, 0.0], dtype=np.float64),
    np.empty(0, dtype=np.float32),
  ],
)
def test_arrow_primitive_roundtrip_and_zero_copy(arr):
  gc.collect()
  before = len(pa_pk._EXPORT_REGISTRY)
  caps = pa_pk.to_arrow(arr)
  got = pa_pk.from_arrow(caps)
  assert isinstance(got, np.ndarray)
  assert got.dtype == arr.dtype
  np.testing.assert_array_equal(got, arr)
  # Non-empty non-bool numeric buffers are imported strictly zero-copy
  if len(arr) > 0 and arr.dtype != np.bool_:
    assert got.ctypes.data == arr.ctypes.data
  del got, caps
  gc.collect()
  assert len(pa_pk._EXPORT_REGISTRY) == before


def test_arrow_unconsumed_capsule_cleanup():
  gc.collect()
  before = len(pa_pk._EXPORT_REGISTRY)
  caps = pa_pk.to_arrow(np.arange(100, dtype=np.float64))
  assert len(pa_pk._EXPORT_REGISTRY) > before
  del caps
  gc.collect()
  assert len(pa_pk._EXPORT_REGISTRY) == before


def test_arrow_masked_array_roundtrip_and_jit():
  data = np.array([10.0, 999.0, 20.0, -50.0, 30.0], dtype=np.float64)
  valid = np.array([True, False, True, False, True], dtype=np.bool_)
  ma = pa_pk.MaskedArray(data, valid)

  # Round-trip through Arrow PyCapsules (with bit-packed LSB validity bitmap)
  got = pa_pk.from_arrow(ma.__arrow_c_array__())
  assert isinstance(got, pa_pk.MaskedArray)
  np.testing.assert_array_equal(got.data, data)
  np.testing.assert_array_equal(got.valid, valid)

  @par.jit
  def analyze(col):
    scaled = (col + 5.0) * 2.0
    return scaled.sum(), scaled.mean(), scaled.min(), scaled.max(), scaled.count(), scaled.fillna(-1.0), scaled.dropna()

  s, m, lo, hi, cnt, filled, dropped = analyze(got)
  # Valid elements: (10+5)*2=30, (20+5)*2=50, (30+5)*2=70
  assert np.isclose(s, 150.0)
  assert np.isclose(m, 50.0)
  assert np.isclose(lo, 30.0)
  assert np.isclose(hi, 70.0)
  assert cnt == 3
  np.testing.assert_allclose(filled, [30.0, -1.0, 50.0, -1.0, 70.0])
  np.testing.assert_allclose(dropped, [30.0, 50.0, 70.0])


def test_arrow_ragged_binary_and_list_roundtrip():
  # LargeBinary (int64 offsets + uint8 values)
  rag_bytes = par.RaggedArray.from_sequences(
    [
      np.frombuffer(b"ACGT", dtype=np.uint8),
      np.frombuffer(b"", dtype=np.uint8),
      np.frombuffer(b"TTAGGC", dtype=np.uint8),
    ]
  )
  got_bytes = par.RaggedArray.from_arrow(rag_bytes)
  assert isinstance(got_bytes, par.RaggedArray)
  assert got_bytes.values.ctypes.data == rag_bytes.values.ctypes.data
  assert got_bytes.offsets.ctypes.data == rag_bytes.offsets.ctypes.data
  np.testing.assert_array_equal(got_bytes[0], np.frombuffer(b"ACGT", dtype=np.uint8))
  assert len(got_bytes[1]) == 0
  np.testing.assert_array_equal(got_bytes[2], np.frombuffer(b"TTAGGC", dtype=np.uint8))

  # LargeList of float32
  rag_f32 = par.RaggedArray.from_sequences(
    [
      np.array([1.0, 2.0], dtype=np.float32),
      np.array([3.5, 4.5, 5.5], dtype=np.float32),
    ]
  )
  got_f32 = par.RaggedArray.from_arrow(rag_f32)
  assert isinstance(got_f32, par.RaggedArray)
  np.testing.assert_allclose(got_f32[0], [1.0, 2.0])
  np.testing.assert_allclose(got_f32[1], [3.5, 4.5, 5.5])

  # 32-bit offset Arrow Binary (z) round-trip
  rag_i32 = par.RaggedArray(
    np.frombuffer(b"hello!world", dtype=np.uint8).copy(),
    np.array([0, 6, 11], dtype=np.int32),
  )
  got_i32 = par.RaggedArray.from_arrow(rag_i32)
  assert got_i32.offsets.dtype == np.int32
  assert got_i32.values.ctypes.data == rag_i32.values.ctypes.data
  np.testing.assert_array_equal(got_i32[0], np.frombuffer(b"hello!", dtype=np.uint8))
  np.testing.assert_array_equal(got_i32[1], np.frombuffer(b"world", dtype=np.uint8))


def test_arrow_nonzero_offset_and_multibatch_stream():
  # Non-zero ArrowArray.offset on primitive + validity bitmap
  full = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float64)
  valid = np.array([True, False, True, False, True, True], dtype=np.bool_)
  sch, arr = pa_pk._build_export_pair(pa_pk.MaskedArray(full, valid))
  arr.offset = 2
  arr.length = 4
  arr.null_count = 1
  owner = pa_pk._ArrowOwner(arr, sch)
  got = pa_pk._import_array_node(sch, arr, owner)
  assert isinstance(got, pa_pk.MaskedArray)
  np.testing.assert_array_equal(got.data, full[2:])
  np.testing.assert_array_equal(got.valid, valid[2:])
  del got, owner
  gc.collect()

  # Multi-batch stream concatenation via _concat_columns
  t1 = pa_pk.Table(
    {
      "k": np.array([0, 1], dtype=np.int64),
      "v": pa_pk.MaskedArray(np.array([1.0, 2.0]), np.array([True, False])),
    }
  )
  t2 = pa_pk.Table(
    {
      "k": np.array([2, 3], dtype=np.int64),
      "v": pa_pk.MaskedArray(np.array([3.0, 4.0]), np.array([True, True])),
    }
  )
  merged = pa_pk._concat_columns([t1, t2])
  assert isinstance(merged, pa_pk.Table)
  np.testing.assert_array_equal(merged["k"], [0, 1, 2, 3])
  np.testing.assert_array_equal(merged["v"].data, [1.0, 2.0, 3.0, 4.0])
  np.testing.assert_array_equal(merged["v"].valid, [True, False, True, True])


def test_arrow_table_stream_and_foreign_jit_ingestion():
  tbl = pa_pk.Table(
    {
      "group": np.array([0, 1, 0, 1, 2], dtype=np.int64),
      "price": pa_pk.MaskedArray(
        np.array([10.0, 20.0, 999.0, 40.0, 50.0], dtype=np.float64),
        np.array([True, True, False, True, True], dtype=np.bool_),
      ),
      "qty": np.array([2.0, 3.0, 1.0, 1.0, 4.0], dtype=np.float64),
    }
  )

  # Simulate a foreign Arrow-exporting object (like pyarrow.Table or pandas 3 DataFrame)
  class ForeignArrowTable:
    def __arrow_c_stream__(self, requested_schema=None):
      return tbl.__arrow_c_stream__(requested_schema=requested_schema)

  class ForeignArrowColumn:
    def __init__(self, col):
      self._col = col

    def __arrow_c_array__(self, requested_schema=None):
      return pa_pk.to_arrow(self._col, requested_schema=requested_schema)

  @par.jit
  def total_revenue(table):
    filtered = table[table["qty"] >= 2.0]
    rev = filtered["price"] * filtered["qty"]
    return rev.sum(), len(filtered)

  @par.jit
  def double_col(col):
    return col * 2.0

  rev_sum, n_kept = total_revenue(ForeignArrowTable())
  # Rows with qty >= 2.0: idx 0 (10*2=20), idx 1 (20*3=60), idx 4 (50*4=200) -> 280
  assert n_kept == 3
  assert np.isclose(rev_sum, 280.0)

  doubled = double_col(ForeignArrowColumn(np.array([1.0, 2.5, 4.0], dtype=np.float32)))
  np.testing.assert_allclose(doubled, [2.0, 5.0, 8.0])


def test_arrow_unsupported_format_raises_cleanly():
  sch = pa_pk.ArrowSchema()
  arr = pa_pk.ArrowArray()
  sch.format = b"d:10,2"
  sch.name = b"amount"
  arr.length = 0
  arr.n_buffers = 0
  with pytest.raises(NotImplementedError, match="d:10,2"):
    pa_pk._import_array_node(sch, arr, None)


# ---------------------------------------------------------------------------
# 3. Explicit wrapper modules: parakeet.numpy, parakeet.scipy, parakeet.pandas
# ---------------------------------------------------------------------------


def test_parakeet_numpy_wrapper():
  @par.jit
  def kernel(x):
    return pnp.tanh(x * 0.5) + pnp.sqrt(pnp.abs(x))

  x = np.array([-4.0, 0.0, 9.0], dtype=np.float64)
  np.testing.assert_allclose(kernel(x), np.tanh(x * 0.5) + np.sqrt(np.abs(x)))

  sup = pnp.supported()
  assert "tanh" in sup["ufuncs"]
  assert "sum" in sup["functions"]
  assert "svd" in sup["linalg"]
  assert "rand" in sup["random"]
  assert "out" in pnp.unsupported_kwargs()
  assert "numpy.fft" in pnp.unsupported_submodules()


def test_parakeet_scipy_wrapper():
  @par.jit
  def special_kernel(x):
    return psp.special.expit(x), psp.special.ndtr(x), psp.special.logsumexp(x), psp.special.softmax(x)

  x = np.array([-1.5, 0.0, 2.0], dtype=np.float64)
  sig, cdf, lse, sm = special_kernel(x)
  np.testing.assert_allclose(sig, 1.0 / (1.0 + np.exp(-x)))
  np.testing.assert_allclose(cdf[1], 0.5)
  np.testing.assert_allclose(lse, np.log(np.sum(np.exp(x))))
  np.testing.assert_allclose(sm, np.exp(x) / np.sum(np.exp(x)))

  @par.jit
  def nearest_via_cdist(q, r):
    return np.argmin(psp.spatial.distance.cdist(q, r, metric="sqeuclidean"), axis=1)

  rng = np.random.default_rng(7)
  q = rng.standard_normal((16, 4)).astype(np.float32)
  r = rng.standard_normal((32, 4)).astype(np.float32)
  d2 = np.sum((q[:, None, :] - r[None, :, :]) ** 2, axis=2)
  np.testing.assert_array_equal(nearest_via_cdist(q, r), np.argmin(d2, axis=1))

  @par.jit
  def ema_lfilter(x):
    return psp.signal.lfilter(np.array([0.2], dtype=np.float32), np.array([1.0, -0.8], dtype=np.float32), x)

  xs = rng.standard_normal(512).astype(np.float32)
  got_ema = ema_lfilter(xs)
  ref_ema = np.empty_like(xs)
  s = np.float32(0.0)
  for t in range(len(xs)):
    s = np.float32(0.8) * s + np.float32(0.2) * xs[t]
    ref_ema[t] = s
  np.testing.assert_allclose(got_ema, ref_ema, rtol=1e-4, atol=1e-4)

  assert "expit" in psp.supported()["special"]
  assert "scipy.optimize" in psp.unsupported_submodules()


def test_parakeet_pandas_wrapper_groupby_filter_and_join():
  df = ppd.DataFrame.from_dict(
    {
      "dept": np.array([0, 1, 0, 1, 2, 0], dtype=np.int64),
      "salary": pa_pk.MaskedArray(
        np.array([100.0, 200.0, 999.0, 300.0, 150.0, 50.0], dtype=np.float64),
        np.array([True, True, False, True, True, True], dtype=np.bool_),
      ),
      "active": np.array([True, True, True, True, False, True], dtype=np.bool_),
    }
  )

  bonus_table = par.FrozenHashTable.from_items(
    np.array([0, 1, 2], dtype=np.int64),
    np.array([10.0, 25.0, 5.0], dtype=np.float64),
  )

  @par.jit
  def pipeline(frame, bonuses):
    active_df = frame[frame["active"]]
    with_bonus = active_df.assign(bonus=active_df.join_lookup("dept", bonuses, default=0.0))
    total_comp = with_bonus["salary"] + with_bonus["bonus"]
    enriched = with_bonus.assign(comp=total_comp)
    gb = enriched.groupby("dept", 3)
    return gb.sum("comp"), gb.mean("comp"), gb.max("comp"), gb.count("comp"), enriched["comp"].sum()

  g_sum, g_mean, g_max, g_cnt, tot = pipeline(df, bonus_table)
  # Active rows:
  # dept 0: idx 0 (100+10=110), idx 2 (NULL -> skipped), idx 5 (50+10=60) => sum=170, cnt=2, mean=85, max=110
  # dept 1: idx 1 (200+25=225), idx 3 (300+25=325) => sum=550, cnt=2, mean=275, max=325
  # dept 2: inactive => sum=0, cnt=0
  np.testing.assert_allclose(g_sum, [170.0, 550.0, 0.0])
  np.testing.assert_allclose(g_mean[:2], [85.0, 275.0])
  np.testing.assert_allclose(g_max[:2], [110.0, 325.0])
  np.testing.assert_array_equal(g_cnt, [2, 2, 0])
  assert np.isclose(tot, 720.0)

  # Verify zero-copy Arrow stream round-trip on DataFrame
  imported = ppd.from_pandas(df)
  assert isinstance(imported, ppd.DataFrame)
  assert imported.columns == ("dept", "salary", "active")
  assert "DataFrame GroupBy aggregations" in ppd.supported()
  assert "Index / MultiIndex alignment" in ppd.unsupported()


# ---------------------------------------------------------------------------
# 4. Regression tests for P0/P1/P2 audit findings
# ---------------------------------------------------------------------------


def test_arrow_capsule_inplace_release_and_name_preserved():
  """Simulate PyArrow's exact PyCapsule consumption protocol:
  1. PyArrow extracts the struct pointer and calls release(ptr) in-place (NOT freeing ptr).
  2. Capsule name MUST remain b'arrow_array' / b'arrow_schema' (spec requires not renaming).
  3. Only when the capsule is garbage-collected does its destructor free the struct.
  """
  gc.collect()
  before_reg = len(pa_pk._EXPORT_REGISTRY)
  before_structs = len(pa_pk._CAPSULE_STRUCTS)

  arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
  sch_cap, arr_cap = pa_pk.to_arrow(arr)

  # Verify capsule names are standard and NOT modified after import
  sch_ptr = pa_pk._PyCapsule_GetPointer(sch_cap, pa_pk._SCHEMA_NAME)
  arr_ptr = pa_pk._PyCapsule_GetPointer(arr_cap, pa_pk._ARRAY_NAME)
  sch = pa_pk.ArrowSchema.from_address(sch_ptr)
  c_arr = pa_pk.ArrowArray.from_address(arr_ptr)

  # Invoke release() directly in-place BEFORE dropping capsules (like PyArrow C++ does)
  assert sch.release
  assert c_arr.release
  sch.release(ctypes.byref(sch))
  c_arr.release(ctypes.byref(c_arr))
  assert not sch.release
  assert not c_arr.release

  # Capsules still have valid names and are safe to drop without double-free or UAF
  assert pa_pk._PyCapsule_IsValid(sch_cap, pa_pk._SCHEMA_NAME)
  assert pa_pk._PyCapsule_IsValid(arr_cap, pa_pk._ARRAY_NAME)
  del sch, c_arr, sch_cap, arr_cap
  gc.collect()
  assert len(pa_pk._EXPORT_REGISTRY) == before_reg
  assert len(pa_pk._CAPSULE_STRUCTS) == before_structs


def test_arrow_empty_binary_list_empty_stream_and_nullable_struct():
  # Empty Binary (length=0, buffers[1] may be NULL)
  empty_bin = par.RaggedArray(np.empty(0, dtype=np.uint8), np.zeros(1, dtype=np.int64))
  got_bin = pa_pk.from_arrow(pa_pk.to_arrow(empty_bin))
  assert isinstance(got_bin, par.RaggedArray)
  assert len(got_bin) == 0
  assert len(got_bin.offsets) == 1

  # Empty List (length=0)
  empty_lst = par.RaggedArray(np.empty(0, dtype=np.float32), np.zeros(1, dtype=np.int64))
  got_lst = pa_pk.from_arrow(pa_pk.to_arrow(empty_lst))
  assert isinstance(got_lst, par.RaggedArray)
  assert len(got_lst) == 0

  # Empty stream with mixed column types (primitive + list)
  empty_tbl = pa_pk.Table(
    {
      "x": np.empty(0, dtype=np.float64),
      "s": par.RaggedArray(np.empty(0, dtype=np.uint8), np.zeros(1, dtype=np.int64)),
    }
  )
  stream_cap = pa_pk.to_arrow_stream(empty_tbl)
  # Build a 0-batch stream from the same schema
  got_tbl = pa_pk.from_arrow(stream_cap)
  assert isinstance(got_tbl, pa_pk.Table)
  assert len(got_tbl) == 0
  assert got_tbl["x"].dtype == np.float64

  # Nullable struct with top-level nulls must raise NotImplementedError
  tbl = pa_pk.Table({"a": np.array([1, 2], dtype=np.int64)})
  sch, c_arr = pa_pk._build_export_pair(tbl)
  c_arr.null_count = 1
  owner = pa_pk._ArrowOwner(c_arr, sch)
  with pytest.raises(NotImplementedError, match="top-level nulls"):
    pa_pk._import_array_node(sch, c_arr, owner)
  del owner

  # RaggedArray.from_arrow rejects nullable ragged arrays
  rag = par.RaggedArray.from_sequences([np.frombuffer(b"ab", dtype=np.uint8), np.frombuffer(b"cd", dtype=np.uint8)])
  ma_rag = pa_pk.MaskedArray(rag, np.array([True, False], dtype=np.bool_))
  with pytest.raises(ValueError, match="nulls"):
    par.RaggedArray.from_arrow(ma_rag)

  # Python-side boolean mask indexing on RaggedArray
  kept = rag[np.array([False, True], dtype=np.bool_)]
  assert len(kept) == 1
  np.testing.assert_array_equal(kept[0], np.frombuffer(b"cd", dtype=np.uint8))


def test_scatter_reduce_numpy_ufunc_ops_bool_rejection_and_ufunc_at_ad():
  @par.jit
  def use_ufuncs(n, idx, vals):
    s = par.scatter_reduce(n, idx, vals, op=np.add)
    p = par.scatter_reduce(n, idx, vals, op=np.multiply)
    lo = par.scatter_reduce(n, idx, vals, op=np.minimum)
    hi = par.scatter_reduce(n, idx, vals, op=np.maximum)
    return s, p, lo, hi

  idx = np.array([0, 1, 0], dtype=np.int64)
  vals = np.array([2.0, 5.0, 3.0], dtype=np.float32)
  s, p, lo, hi = use_ufuncs(2, idx, vals)
  np.testing.assert_allclose(s, [5.0, 5.0])
  np.testing.assert_allclose(p, [6.0, 5.0])
  np.testing.assert_allclose(lo, [2.0, 5.0])
  np.testing.assert_allclose(hi, [3.0, 5.0])

  # Bool values must raise TypeInferenceError (not InternalError)
  @par.jit
  def bad_bool_scatter(idx, flags):
    return par.scatter_reduce(2, idx, flags, op="mul")

  with pytest.raises(par.TypeInferenceError):
    bad_bool_scatter(idx, np.array([True, False, True], dtype=np.bool_))

  # Differentiating non-add np.{multiply,minimum,maximum}.at() must raise UnsupportedError
  def mul_at_loss(v):
    out = np.ones(2, dtype=np.float64)
    np.multiply.at(out, np.array([0, 1, 0], dtype=np.int64), v)
    return np.sum(out)

  with pytest.raises(par.UnsupportedError):
    par.grad(mul_at_loss)(np.array([2.0, 3.0, 4.0], dtype=np.float64))

  with pytest.raises(par.UnsupportedError):
    par.jvp(mul_at_loss, (np.array([2.0, 3.0, 4.0], dtype=np.float64),), (np.ones(3, dtype=np.float64),))


def test_scipy_cholesky_float32_lfilter_xlogy_and_logsumexp():
  # scipy.linalg.cholesky defaults to upper triangular (lower=False)
  A = np.array([[4.0, 2.0], [2.0, 5.0]], dtype=np.float64)

  @par.jit
  def chol_both(M):
    return psp.linalg.cholesky(M), psp.linalg.cholesky(M, lower=True)

  U, L = chol_both(A)
  np.testing.assert_allclose(U.T @ U, A)
  np.testing.assert_allclose(L @ L.T, A)
  assert np.isclose(U[1, 0], 0.0) and U[0, 1] > 0.0
  assert np.isclose(L[0, 1], 0.0) and L[1, 0] > 0.0

  # float32 preservation in parakeet.scipy.special
  @par.jit
  def special_f32(x):
    return (
      psp.special.erf(x),
      psp.special.erfc(x),
      psp.special.gamma(x),
      psp.special.gammaln(x),
      psp.special.ndtr(x),
    )

  xf = np.array([0.5, 1.5, 2.5], dtype=np.float32)
  outs = special_f32(xf)
  for arr in outs:
    assert arr.dtype == np.float32
  # Python fallback also preserves float32
  assert psp.special.erf(xf).dtype == np.float32

  # lfilter promotes integer input to floating output instead of truncating
  @par.jit
  def int_lfilter(x):
    return psp.signal.lfilter(np.array([0.5], dtype=np.float64), np.array([1.0, -0.5], dtype=np.float64), x)

  y = int_lfilter(np.array([1, 2, 3, 4], dtype=np.int64))
  assert y.dtype == np.float64
  np.testing.assert_allclose(y, [0.5, 1.25, 2.125, 3.0625])

  # xlogy(0.0, nan) -> nan and xlogy(0.0, 0.0) -> 0.0 without warning
  @par.jit
  def xlogy_jit(x, y):
    return psp.special.xlogy(x, y)

  res = xlogy_jit(np.array([0.0, 0.0, 2.0]), np.array([0.0, np.nan, np.e]))
  assert res[0] == 0.0
  assert np.isnan(res[1])
  assert np.isclose(res[2], 2.0)

  # logsumexp on all -inf returns -inf (not nan)
  @par.jit
  def lse_jit(a):
    return psp.special.logsumexp(a)

  assert lse_jit(np.array([-np.inf, -np.inf], dtype=np.float64)) == -np.inf


def test_series_jit_isna_var_ddof_ndarray_interop_and_null_join():
  # Series.isna() / notna() / var(ddof=1) inside @par.jit (TypeVal.kind)
  @par.jit
  def series_ops(sf, si):
    return sf.isna().values, sf.notna().values, si.isna().values, si.notna().values, sf.var(), sf.std()

  sf = ppd.Series(np.array([1.0, 2.0, 4.0], dtype=np.float64))
  si = ppd.Series(np.array([10, 20, 30], dtype=np.int64))
  na_f, ok_f, na_i, ok_i, v, sd = series_ops(sf, si)
  np.testing.assert_array_equal(na_f, [False, False, False])
  np.testing.assert_array_equal(ok_f, [True, True, True])
  np.testing.assert_array_equal(na_i, [False, False, False])
  np.testing.assert_array_equal(ok_i, [True, True, True])
  assert np.isclose(v, np.var([1.0, 2.0, 4.0], ddof=1))
  assert np.isclose(sd, np.std([1.0, 2.0, 4.0], ddof=1))

  # ndarray + MaskedArray and ndarray + Series must not degrade to object arrays
  ma = pa_pk.MaskedArray(np.array([1.0, 2.0]), np.array([True, False]))
  res_ma = np.array([10.0, 20.0]) + ma
  assert isinstance(res_ma, pa_pk.MaskedArray)
  np.testing.assert_allclose(res_ma.data, [11.0, 22.0])
  np.testing.assert_array_equal(res_ma.valid, [True, False])

  ser = ppd.Series(ma, name="x")
  res_s = np.array([10.0, 20.0]) + ser
  assert isinstance(res_s, ppd.Series)
  assert isinstance(res_s.values, pa_pk.MaskedArray)
  np.testing.assert_allclose(res_s.values.data, [11.0, 22.0])

  with pytest.raises(ValueError, match="ambiguous"):
    bool(ma)
  with pytest.raises(ValueError, match="ambiguous"):
    bool(ser)

  # DataFrame.join_lookup must respect MaskedArray null keys
  idx = par.FrozenHashTable.from_items(np.array([0, 1], dtype=np.int64), np.array([100.0, 200.0], dtype=np.float64))
  df = ppd.DataFrame.from_dict(
    {
      "k": pa_pk.MaskedArray(np.array([0, 0, 1], dtype=np.int64), np.array([True, False, True], dtype=np.bool_)),
    }
  )

  @par.jit
  def do_join(frame, ht):
    return frame.join_lookup("k", ht, default=-1.0)

  joined = do_join(df, idx)
  assert isinstance(joined, pa_pk.MaskedArray)
  np.testing.assert_allclose(joined.data, [100.0, -1.0, 200.0])
  np.testing.assert_array_equal(joined.valid, [True, False, True])


def test_dataclass_order_true_does_not_crash_in_jit():
  @dataclass(order=True, frozen=True)
  class Point:
    x: object
    y: object

  @par.jit
  def same(a, b):
    return a == b

  assert bool(same(Point(1.0, 2.0), Point(1.0, 2.0))) is True
  assert bool(same(Point(1.0, 2.0), Point(1.0, 3.0))) is False
