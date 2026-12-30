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
  assert "Labeled Series arithmetic" in ppd.supported()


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

  # Value-level SSA AD differentiates np.multiply.at natively (exact VJP & JVP); legacy tape AD rejects it.
  def mul_at_loss(v):
    out = np.ones(2, dtype=np.float64)
    np.multiply.at(out, np.array([0, 1, 0], dtype=np.int64), v)
    return np.sum(out)

  v_mul = np.array([2.0, 3.0, 4.0], dtype=np.float64)
  np.testing.assert_allclose(par.grad(mul_at_loss)(v_mul), [4.0, 1.0, 2.0])
  p_mul, t_mul = par.jvp(mul_at_loss, (v_mul,), (np.ones(3, dtype=np.float64),))
  np.testing.assert_allclose([float(p_mul), float(t_mul)], [11.0, 7.0])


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


# ---------------------------------------------------------------------------
# 5. Cross-version NumPy compat kwargs, general Python idioms, and full pandas
# ---------------------------------------------------------------------------


def test_numpy_compat_kwargs_aliases_and_array_api():
  @par.jit
  def compat_fn(x):
    a = np.reshape(x, shape=(2, 3), copy=False)
    b = np.reshape(x, newshape=(2, 3))
    c = np.clip(a, min=0.0, max=4.0)
    s1 = np.std(c, correction=1, mean=None)
    v1 = np.var(c, correction=1, mean=None)
    z = np.zeros(2, dtype=np.float64, device="cpu", like=None)
    o = np.ones(2, dtype=np.float64, device=None)
    cat = np.concatenate((z, o))
    cs = np.cumsum(cat)
    return a + b, c, s1, v1, cs

  x = np.array([-2.0, 1.0, 3.0, 5.0, 2.0, 4.0], dtype=np.float64)
  ab, c, s1, v1, cs = compat_fn(x)
  np.testing.assert_allclose(ab, x.reshape(2, 3) * 2.0)
  np.testing.assert_allclose(c, np.clip(x.reshape(2, 3), 0.0, 4.0))
  assert np.isclose(s1, np.std(c, ddof=1))
  assert np.isclose(v1, np.var(c, ddof=1))
  np.testing.assert_allclose(cs, [0.0, 0.0, 1.0, 2.0])

  # Passing both old and new alias names must fail with TypeInferenceError
  @par.jit
  def dup_alias(v):
    return np.clip(v, a_min=0.0, min=1.0)

  with pytest.raises(par.TypeInferenceError):
    dup_alias(x)

  # Passing unsupported non-default compat kwarg must fail with UnsupportedError
  @par.jit
  def bad_device():
    return np.zeros(4, device="cuda")

  with pytest.raises(par.UnsupportedError):
    bad_device()

  # Optional Array API aliases (when present on installed NumPy 2.x)
  if hasattr(np, "matrix_transpose") and hasattr(np, "concat") and hasattr(np, "cumulative_sum"):

    @par.jit
    def array_api_aliases(m, u, v):
      return np.matrix_transpose(m), np.concat((u, v)), np.cumulative_sum(u, include_initial=False)

    mt, cat2, csum2 = array_api_aliases(
      np.arange(6, dtype=np.float64).reshape(2, 3),
      np.array([1.0, 2.0]),
      np.array([3.0, 4.0]),
    )
    assert mt.shape == (3, 2)
    np.testing.assert_allclose(cat2, [1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(csum2, [1.0, 3.0])

  # All four wrappers expose lightweight api_info() metadata
  for mod in (pnp, psp, pa_pk, ppd):
    info = mod.api_info()
    assert "library" in info and "target_api" in info


def test_unique_return_inverse_and_ragged_jit_indexing():
  @par.jit
  def uniq_inv(arr):
    u, inv, cnt = np.unique(arr, return_inverse=True, return_counts=True)
    return u, inv, cnt

  arr = np.array([30, 10, 30, 20, 10, 30], dtype=np.int64)
  u, inv, cnt = uniq_inv(arr)
  np.testing.assert_array_equal(u, [10, 20, 30])
  np.testing.assert_array_equal(u[inv], arr)
  np.testing.assert_array_equal(cnt, [2, 1, 3])

  # Empty array return_inverse
  u0, inv0, cnt0 = uniq_inv(np.empty(0, dtype=np.int64))
  assert len(u0) == 0 and len(inv0) == 0 and len(cnt0) == 0

  # RaggedArray boolean-mask and integer-array indexing inside @par.jit (via IndexExpand)
  @par.jit
  def ragged_ops(rag, mask, order):
    return rag[mask], rag[order]

  rag = par.RaggedArray.from_sequences(
    [
      np.frombuffer(b"alpha", dtype=np.uint8),
      np.frombuffer(b"", dtype=np.uint8),
      np.frombuffer(b"beta", dtype=np.uint8),
      np.frombuffer(b"gamma", dtype=np.uint8),
    ]
  )
  kept, reordered = ragged_ops(
    rag,
    np.array([True, False, True, False], dtype=np.bool_),
    np.array([3, -2, 0, 1], dtype=np.int64),
  )
  assert [bytes(s) for s in kept] == [b"alpha", b"beta"]
  assert [bytes(s) for s in reordered] == [b"gamma", b"beta", b"alpha", b""]

  # Empty mask / empty index array
  empty_kept, empty_ord = ragged_ops(
    rag,
    np.array([False, False, False, False], dtype=np.bool_),
    np.empty(0, dtype=np.int64),
  )
  assert len(empty_kept) == 0 and len(empty_ord) == 0


def test_python_generalizations_sets_fstrings_str_methods_and_sorted():
  @par.jit
  def idioms(nums, dna, d, allowed_set):
    hits = np.array([v in allowed_set for v in nums])
    lit_hits = np.array([v in {2, 4} for v in nums])
    gc_mask = np.array([ch in {"G", "C"} for ch in dna])
    has_a = "a" in d
    has_z = "z" in d
    names = sorted(d, reverse=True)
    derived = {f"{k.upper()}_x2": d[k] * 2.0 for k in names if k.startswith("a") or k.endswith("b")}
    comp_set = {k for k in d if k != "a"}
    desc = sorted(nums, reverse=True)
    return hits, lit_hits, gc_mask, has_a, has_z, derived, ("b" in comp_set), desc

  d = {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])}
  hits, lit_hits, gc_mask, has_a, has_z, derived, b_in_cs, desc = idioms(
    np.array([1, 2, 3, 4, 5], dtype=np.int64),
    np.frombuffer(b"ACGTGC", dtype=np.uint8),
    d,
    {1, 3, 5},
  )
  np.testing.assert_array_equal(hits, [True, False, True, False, True])
  np.testing.assert_array_equal(lit_hits, [False, True, False, True, False])
  np.testing.assert_array_equal(gc_mask, [False, True, True, False, True, True])
  assert has_a is True and has_z is False
  assert list(derived.keys()) == ["B_x2", "A_x2"]
  np.testing.assert_allclose(derived["A_x2"], [2.0, 4.0])
  assert b_in_cs is True
  np.testing.assert_array_equal(desc, [5, 4, 3, 2, 1])


def test_pandas_full_dataframe_and_series_in_jit():
  left = ppd.DataFrame.from_dict(
    {
      "dept": np.array([100, 200, 100, 200, 300, 100], dtype=np.int64),
      "name": par.RaggedArray.from_sequences(
        [np.frombuffer(s, np.uint8) for s in (b"alice", b"bob", b"carol", b"dave", b"eve", b"frank")]
      ),
      "salary": pa_pk.MaskedArray(
        np.array([100.0, 200.0, 999.0, 300.0, 150.0, 50.0], dtype=np.float64),
        np.array([True, True, False, True, True, True], dtype=np.bool_),
      ),
      "active": np.array([True, True, True, True, False, True], dtype=np.bool_),
    }
  )
  right = ppd.DataFrame.from_dict(
    {
      "dept": np.array([100, 200], dtype=np.int64),
      "bonus": np.array([10.0, 25.0], dtype=np.float64),
      "salary": np.array([1.0, 2.0], dtype=np.float64),  # overlapping name tests suffixes
    }
  )

  @par.jit
  def workflow(df, bonuses):
    kept = df[df["active"]]
    merged_left = kept.merge(bonuses, on="dept", how="left")
    merged_inner = kept.merge(bonuses, on="dept", how="inner")
    sorted_df = merged_left.sort_values("salary_x", ascending=False)
    top2 = merged_left.nlargest(2, "salary_x")
    sub = merged_left[["dept", "name", "bonus"]]
    renamed = sub.rename({"bonus": "award"}).drop("dept")
    gb = kept.groupby("dept")  # n_groups omitted: arbitrary sparse keys 100, 200
    summary = gb.agg(
      {
        "sum_sal": ("salary", "sum"),
        "avg_sal": ("salary", "mean"),
        "std_sal": ("salary", "std"),
        "cnt": ("salary", "count"),
      }
    )
    centered = kept["salary"] - gb.transform("salary", "mean")
    col_count = 0
    for _c in kept:
      col_count += 1
    return sorted_df, merged_inner, top2, renamed, summary, centered, col_count, ("salary" in kept)

  sorted_df, merged_inner, top2, renamed, summary, centered, col_count, has_sal = workflow(left, right)
  assert has_sal is True and col_count == 4
  assert renamed.columns == ("name", "award")
  assert len(merged_inner) == 5
  assert [bytes(x) for x in sorted_df["name"].values] == [b"dave", b"bob", b"alice", b"frank", b"carol"]
  assert [bytes(x) for x in top2["name"].values] == [b"dave", b"bob"]
  np.testing.assert_array_equal(summary["dept"].values, [100, 200])
  np.testing.assert_allclose(summary["sum_sal"].values, [150.0, 500.0])
  np.testing.assert_allclose(summary["avg_sal"].values, [75.0, 250.0])
  np.testing.assert_allclose(summary["std_sal"].values, [np.std([100.0, 50.0], ddof=1), np.std([200.0, 300.0], ddof=1)])
  np.testing.assert_array_equal(summary["cnt"].values, [2, 2])
  # centered valid rows: [100-75, 200-250, NULL, 300-250, 50-75] = [25, -50, NULL, 50, -25]
  np.testing.assert_allclose(centered.dropna().values, [25.0, -50.0, 50.0, -25.0])

  # Series windows, shifts, EWM, quantile, value_counts, isin, cum*
  @par.jit
  def series_suite(s):
    return (
      s.rolling(3).mean(),
      s.rolling(3).sum(),
      s.rolling(3).min(),
      s.rolling(3).max(),
      s.rolling(3).std(),
      s.ewm(alpha=0.4).mean(),
      s.shift(1),
      s.diff(1),
      s.pct_change(1),
      s.median(),
      s.quantile(0.25),
      s.isin({10.0, 40.0}),
      s.clip(lower=15.0, upper=35.0),
      s.cummax(),
      s.cummin(),
      s.value_counts(),
    )

  s = ppd.Series(np.array([10.0, 20.0, 30.0, 40.0, 10.0], dtype=np.float64), name="px")
  r_mean, r_sum, r_min, r_max, r_std, ema, sh, df1, pct, med, q25, isin_m, clipped, cmax, cmin, vc = series_suite(s)
  assert np.isnan(r_mean.values[0]) and np.isnan(r_mean.values[1])
  np.testing.assert_allclose(r_mean.values[2:], [20.0, 30.0, 80.0 / 3.0])
  np.testing.assert_allclose(r_sum.values[2:], [60.0, 90.0, 80.0])
  np.testing.assert_allclose(r_min.values[2:], [10.0, 20.0, 10.0])
  np.testing.assert_allclose(r_max.values[2:], [30.0, 40.0, 40.0])
  np.testing.assert_allclose(r_std.values[2], np.std([10.0, 20.0, 30.0], ddof=1))
  # Check EWM against reference recurrence
  ref_ema = np.empty(5)
  ref_ema[0] = 10.0
  for i in range(1, 5):
    ref_ema[i] = 0.6 * ref_ema[i - 1] + 0.4 * s.values[i]
  np.testing.assert_allclose(ema.values, ref_ema)
  assert np.isnan(sh.values[0]) and np.allclose(sh.values[1:], [10.0, 20.0, 30.0, 40.0])
  assert np.isnan(df1.values[0]) and np.allclose(df1.values[1:], [10.0, 10.0, 10.0, -30.0])
  assert np.isnan(pct.values[0]) and np.allclose(pct.values[1:], [1.0, 0.5, 1.0 / 3.0, -0.75])
  assert np.isclose(med, 20.0)
  assert np.isclose(q25, 10.0)
  np.testing.assert_array_equal(isin_m.values, [True, False, False, True, True])
  np.testing.assert_allclose(clipped.values, [15.0, 20.0, 30.0, 35.0, 15.0])
  np.testing.assert_allclose(cmax.values, [10.0, 20.0, 30.0, 40.0, 40.0])
  np.testing.assert_allclose(cmin.values, [10.0, 10.0, 10.0, 10.0, 10.0])
  assert vc["value"].values[0] == 10.0 and vc["count"].values[0] == 2

  # Concatenation helper
  c_df = ppd.concat([left.head(2), left.tail(2)])
  assert len(c_df) == 4
  assert [bytes(x) for x in c_df["name"].values] == [b"alice", b"bob", b"eve", b"frank"]


def test_pr124_audit_regressions():
  # #1: par.grad & par.jvp through RaggedArray[indices] and RaggedArray[mask]
  off = np.array([0, 2, 2, 5], dtype=np.int64)
  vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
  take_idx = np.array([2, 0, 2], dtype=np.int64)

  g = par.grad(lambda v: np.sum(par.RaggedArray(v, off)[take_idx].values))(vals)
  np.testing.assert_allclose(g, [1.0, 1.0, 2.0, 2.0, 2.0])

  _, dv = par.jvp(
    lambda v: np.sum(par.RaggedArray(v, off)[np.array([True, False, True], dtype=np.bool_)].values),
    (vals,),
    (np.ones_like(vals),),
  )
  assert np.isclose(dv, 5.0)

  # #2: EWM.mean() on MaskedArray Series compiles in @par.jit and carries state across nulls
  @par.jit
  def masked_ewm(s):
    return s.ewm(alpha=0.5).mean()

  ms = ppd.Series(
    pa_pk.MaskedArray(
      np.array([10.0, 999.0, 20.0], dtype=np.float64),
      np.array([True, False, True], dtype=np.bool_),
    )
  )
  ewm_out = masked_ewm(ms)
  assert isinstance(ewm_out.values, pa_pk.MaskedArray)
  np.testing.assert_array_equal(ewm_out.values.valid, [True, True, True])
  np.testing.assert_allclose(ewm_out.values.data, [10.0, 10.0, 15.0])

  # #3: DataFrame.merge() null right key with same masked payload must NOT shadow valid right key
  l_df = ppd.DataFrame.from_dict({"k": np.array([0, 1], dtype=np.int64)})
  r_df = ppd.DataFrame.from_dict(
    {
      "k": pa_pk.MaskedArray(np.array([0, 0, 1], dtype=np.int64), np.array([False, True, True], dtype=np.bool_)),
      "v": np.array([999.0, 10.0, 20.0], dtype=np.float64),
    }
  )

  @par.jit
  def merge_null_right(a, b):
    return a.merge(b, on="k", how="left"), a.merge(b, on="k", how="inner")

  ml, mi = merge_null_right(l_df, r_df)
  np.testing.assert_array_equal(ml["v"].values.valid, [True, True])
  np.testing.assert_allclose(ml["v"].values.data, [10.0, 20.0])
  assert len(mi) == 2
  np.testing.assert_allclose(mi["v"].values, [10.0, 20.0])

  # #5: np.unique(..., return_inverse=True) preserves ND shape (NumPy 2.0+)
  @par.jit
  def uniq_2d(m):
    return np.unique(m, return_inverse=True)

  m2d = np.array([[3, 1], [1, 3]], dtype=np.int64)
  u2, inv2 = uniq_2d(m2d)
  assert inv2.shape == (2, 2)
  np.testing.assert_array_equal(u2[inv2], m2d)

  # #6: compile-time set scalar lifting & len(set)
  @par.jit
  def set_ops():
    tot = 0
    for k in {1, 2, 3}:
      tot += k
    bumped = {k + 1 for k in {1, 2}}
    t = tuple({10, 20})
    s_lst = sorted({3, 1, 2})
    return tot, len({1, 2, 3}), len(bumped), (3 in bumped), t[0] + t[1], s_lst[0] + s_lst[2]

  tot, n3, nb, has3, tsum, ssum = set_ops()
  assert tot == 6 and n3 == 3 and nb == 2 and has3 is True and tsum == 30 and ssum == 4

  # #7: GroupBy.transform() on all-null keys and OOB masked keys
  @par.jit
  def safe_transform(frame):
    return frame.groupby("k").transform("v", "mean"), frame.groupby("k", 2).transform("v", "mean")

  all_null_df = ppd.DataFrame.from_dict(
    {
      "k": pa_pk.MaskedArray(np.array([999, 888], dtype=np.int64), np.array([False, False], dtype=np.bool_)),
      "v": np.array([1.0, 2.0], dtype=np.float64),
    }
  )
  t1, t2 = safe_transform(all_null_df)
  assert len(t1) == 2 and not bool(np.any(t1.values.valid))
  assert len(t2) == 2 and not bool(np.any(t2.values.valid))

  # #8: RaggedArray[[]] works in both @par.jit and Python
  rag = par.RaggedArray.from_sequences([np.frombuffer(b"hi", np.uint8)])
  assert len(rag[[]]) == 0

  @par.jit
  def empty_rag_index(r):
    return r[[]]

  assert len(empty_rag_index(rag)) == 0

  # #9 & #11 & #14: dense float Series NaN handling, Series.isin(MaskedArray), Series[0], int cummax
  @par.jit
  def series_edge_ops(sf, s_int_masked):
    return (
      sf.count(),
      sf.sum(),
      sf.mean(),
      sf.median(),
      sf.isin(s_int_masked),
      sf[0],
      s_int_masked.cummax(),
    )

  sf = ppd.Series(np.array([1.0, np.nan, 3.0], dtype=np.float64))
  sm = ppd.Series(
    pa_pk.MaskedArray(np.array([1, 99, 3], dtype=np.int64), np.array([True, False, True], dtype=np.bool_))
  )
  cnt, sm_sum, mn, med, isin_r, s0, cmax_i = series_edge_ops(sf, sm)
  assert cnt == 2 and np.isclose(sm_sum, 4.0) and np.isclose(mn, 2.0) and np.isclose(med, 2.0)
  np.testing.assert_array_equal(isin_r.values, [True, False, True])
  assert np.isclose(s0, 1.0)
  assert cmax_i.values.data.dtype == np.int64

  # Narrow int32 masked cummax / cummin must not truncate sentinels
  @par.jit
  def narrow_cum(s32):
    return s32.cummax(), s32.cummin()

  s32 = ppd.Series(
    pa_pk.MaskedArray(np.array([0, -5, 10], dtype=np.int32), np.array([False, True, True], dtype=np.bool_))
  )
  cmax32, cmin32 = narrow_cum(s32)
  assert cmax32.values.data.dtype == np.int32 and cmin32.values.data.dtype == np.int32
  np.testing.assert_array_equal(cmax32.dropna().values, [-5, 10])
  np.testing.assert_array_equal(cmin32.dropna().values, [-5, -5])

  # #10, #12, #13: ndarray.reshape method compat kwargs, str.split(None, 1), bad format spec, non-scalar compat_default
  @par.jit
  def method_and_str_ops(x):
    r1 = x.reshape((2, 3), copy=False)
    r2 = x.reshape(shape=(2, 3))
    parts = "a b c".split(None, 1)
    return r1 + r2, len(parts)

  out_r, n_parts = method_and_str_ops(np.arange(6, dtype=np.float64))
  assert out_r.shape == (2, 3) and n_parts == 2

  @par.jit
  def bad_fmt():
    return f"{'abc':.2f}"

  with pytest.raises(par.StaticValueError):
    bad_fmt()

  @par.jit
  def bad_device_series(s):
    return np.zeros(3, device=s)

  with pytest.raises(par.UnsupportedError):
    bad_device_series(sf)


def test_pandas_v112_expanded_ops_str_ewm_expanding_groupby_asof_cut():
  # 1. StringAccessor (dense & nullable)
  raw_strs = ["dept_01", "dept_04", "sales_04", "Dept_04", "x", ""]
  rag = par.RaggedArray.from_sequences([np.frombuffer(x.encode(), dtype=np.uint8) for x in raw_strs])
  s_str = ppd.Series(rag, "label")
  s_str_null = ppd.Series(
    pa_pk.MaskedArray(rag, np.array([True, True, False, True, True, True], dtype=np.bool_)),
    "label",
  )

  @par.jit
  def str_pipe(s, sn):
    return (
      s.str.len().values,
      s.str.startswith("dept_").values,
      s.str.endswith("_04").values,
      s.str.contains("04").values,
      s.str.upper().values,
      s.str.lower().values,
      sn.str.len().values,
      sn.str.startswith("dept_").values,
    )

  lens, sw, ew, ct, up, lo, n_lens, n_sw = str_pipe(s_str, s_str_null)
  np.testing.assert_array_equal(lens, [len(x) for x in raw_strs])
  np.testing.assert_array_equal(sw, [x.startswith("dept_") for x in raw_strs])
  np.testing.assert_array_equal(ew, [x.endswith("_04") for x in raw_strs])
  np.testing.assert_array_equal(ct, ["04" in x for x in raw_strs])
  assert [bytes(up[i]).decode() for i in range(len(up))] == [x.upper() for x in raw_strs]
  assert [bytes(lo[i]).decode() for i in range(len(lo))] == [x.lower() for x in raw_strs]
  np.testing.assert_array_equal(n_lens.valid, [True, True, False, True, True, True])
  np.testing.assert_array_equal(n_sw.valid, [True, True, False, True, True, True])

  # 2. EWM (span/halflife/com, mean/var/std) + Expanding
  rng = np.random.default_rng(7)
  arr = rng.normal(10.0, 3.0, size=32)

  @par.jit
  def win_pipe(s):
    return (
      s.ewm(span=9).mean().values,
      s.ewm(span=9).var(bias=False).values,
      s.ewm(span=9).std(bias=False).values,
      s.ewm(halflife=4.0).mean().values,
      s.ewm(com=4.0).mean().values,
      s.expanding().sum().values,
      s.expanding().mean().values,
      s.expanding(min_periods=3).mean().values,
      s.expanding().min().values,
      s.expanding().max().values,
    )

  ewm_m, ewm_v, ewm_s, ewm_hl, ewm_com, exp_sum, exp_mean, exp_mp3, exp_min, exp_max = win_pipe(ppd.Series(arr, "x"))
  assert np.isnan(ewm_v[0]) and np.all(ewm_v[1:] >= 0.0)
  np.testing.assert_allclose(ewm_s[1:], np.sqrt(ewm_v[1:]), rtol=1e-12)
  assert np.isfinite(ewm_hl).all() and np.isfinite(ewm_com).all() and np.isfinite(ewm_m).all()
  np.testing.assert_allclose(exp_sum, np.cumsum(arr))
  np.testing.assert_allclose(exp_mean, np.cumsum(arr) / np.arange(1, len(arr) + 1))
  assert np.isnan(exp_mp3[0]) and np.isnan(exp_mp3[1])
  np.testing.assert_allclose(exp_mp3[2:], exp_mean[2:])
  np.testing.assert_allclose(exp_min, np.minimum.accumulate(arr))
  np.testing.assert_allclose(exp_max, np.maximum.accumulate(arr))

  # 3. Series between, where, mask, map, rank (average/min/max/first), **, //, %, ffill, bfill
  @par.jit
  def series_ops(s, m, ties):
    return (
      s.between(2.0, 5.0).values,
      s.where(s > 3.0, -1.0).values,
      s.mask(s > 3.0, -1.0).values,
      s.map(lambda x: x * 2.0 + 1.0).values,
      ties.rank("average").values,
      ties.rank("min").values,
      ties.rank("max").values,
      ties.rank("first").values,
      (s**2).values,
      (s // 2.0).values,
      (s % 2.0).values,
      m.ffill().values,
      m.bfill().values,
    )

  vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
  m_vals = pa_pk.MaskedArray(
    np.array([0.0, 10.0, 0.0, 0.0, 20.0, 0.0]),
    np.array([False, True, False, False, True, False]),
  )
  ties = np.array([3.0, 1.0, 2.0, 2.0, 5.0, 2.0])
  btw, wh, msk, mp, r_avg, r_min, r_max, r_fst, pw, fdiv, modv, ff, bf = series_ops(
    ppd.Series(vals, "v"), ppd.Series(m_vals, "m"), ppd.Series(ties, "t")
  )
  np.testing.assert_array_equal(btw, [False, True, True, True, True, False])
  np.testing.assert_allclose(wh, [-1.0, -1.0, -1.0, 4.0, 5.0, 6.0])
  np.testing.assert_allclose(msk, [1.0, 2.0, 3.0, -1.0, -1.0, -1.0])
  np.testing.assert_allclose(mp, vals * 2.0 + 1.0)
  np.testing.assert_allclose(r_avg, [5.0, 1.0, 3.0, 3.0, 6.0, 3.0])
  np.testing.assert_allclose(r_min, [5.0, 1.0, 2.0, 2.0, 6.0, 2.0])
  np.testing.assert_allclose(r_max, [5.0, 1.0, 4.0, 4.0, 6.0, 4.0])
  np.testing.assert_allclose(r_fst, [5.0, 1.0, 2.0, 3.0, 6.0, 4.0])
  np.testing.assert_allclose(pw, vals**2)
  np.testing.assert_allclose(fdiv, vals // 2.0)
  np.testing.assert_allclose(modv, vals % 2.0)
  np.testing.assert_array_equal(ff.valid, [False, True, True, True, True, True])
  np.testing.assert_allclose(ff.data[1:], [10.0, 10.0, 10.0, 20.0, 20.0])
  np.testing.assert_array_equal(bf.valid, [True, True, True, True, True, False])
  np.testing.assert_allclose(bf.data[:5], [10.0, 10.0, 20.0, 20.0, 20.0])

  # 4. DataFrame dict construction in Python & @par.jit, loc, drop_duplicates, shape, SeriesGroupBy, multi-key groupby
  df = ppd.DataFrame(
    {
      "dept": np.array([2, 0, 2, 1, 0, 2], dtype=np.int64),
      "region": np.array([10, 20, 10, 10, 10, 20], dtype=np.int64),
      "salary": np.array([100.0, 40.0, 120.0, 60.0, 80.0, 140.0]),
    }
  )

  @par.jit
  def df_and_gb(frame):
    built = ppd.DataFrame({"dept": frame["dept"], "salary": frame["salary"] * 2.0})
    sg = frame.groupby("dept")["salary"].agg(["sum", "mean", "count"])
    mk = frame.groupby(["dept", "region"]).agg({"salary": ["sum", "mean", "count"]})
    sub = frame.loc[frame["salary"] > 50.0, ["dept", "salary"]]
    dedup = frame.drop_duplicates(subset=["dept"])
    nr, nc = built.copy().shape
    return sg.table, mk.table, sub.table, dedup.table, nr, nc

  sg_t, mk_t, sub_t, dedup_t, nr, nc = df_and_gb(df)
  assert nr == 6 and nc == 2
  np.testing.assert_allclose(sg_t.columns["sum"], [120.0, 60.0, 360.0])
  np.testing.assert_array_equal(mk_t.columns["dept"], [0, 0, 1, 2, 2])
  np.testing.assert_array_equal(mk_t.columns["region"], [10, 20, 10, 10, 20])
  np.testing.assert_allclose(mk_t.columns["salary_sum"], [80.0, 40.0, 60.0, 220.0, 140.0])
  assert len(sub_t.columns["salary"]) == 5
  assert len(dedup_t.columns["dept"]) == 3

  # 5. merge_asof (backward, forward, nearest, empty right) + cut (right=True/False)
  left = ppd.DataFrame({"ts": np.array([1, 5, 10, 15, 25], dtype=np.int64), "qty": np.array([1, 2, 3, 4, 5])})
  right = ppd.DataFrame({"ts": np.array([3, 10, 20], dtype=np.int64), "px": np.array([30.0, 100.0, 200.0])})
  empty_r = ppd.DataFrame({"ts": np.empty(0, dtype=np.int64), "px": np.empty(0, dtype=np.float64)})

  @par.jit
  def asof_and_cut(l_df, r_df, er_df, x, bins):
    b = ppd.merge_asof(l_df, r_df, on="ts", direction="backward")
    f = ppd.merge_asof(l_df, r_df, on="ts", direction="forward")
    n = ppd.merge_asof(l_df, r_df, on="ts", direction="nearest")
    e = ppd.merge_asof(l_df, er_df, on="ts", direction="backward")
    c_r = ppd.cut(x, bins, right=True)
    c_l = ppd.cut(x, bins, right=False)
    return b.table, f.table, n.table, e.table, c_r.values, c_l.values

  b_t, f_t, n_t, e_t, cr, cl = asof_and_cut(
    left, right, empty_r, ppd.Series(np.array([-1.0, 0.0, 0.5, 1.0, 2.5, 3.0, 4.0])), np.array([0.0, 1.0, 3.0])
  )
  np.testing.assert_array_equal(b_t.columns["px"].valid, [False, True, True, True, True])
  np.testing.assert_allclose(b_t.columns["px"].data[1:], [30.0, 100.0, 100.0, 200.0])
  np.testing.assert_array_equal(f_t.columns["px"].valid, [True, True, True, True, False])
  np.testing.assert_allclose(f_t.columns["px"].data[:4], [30.0, 100.0, 100.0, 200.0])
  np.testing.assert_allclose(n_t.columns["px"].data, [30.0, 30.0, 100.0, 100.0, 200.0])
  assert not np.any(e_t.columns["px"].valid)
  np.testing.assert_array_equal(cr.valid, [False, False, True, True, True, True, False])
  np.testing.assert_array_equal(cr.data[cr.valid], [0, 0, 1, 1])
  np.testing.assert_array_equal(cl.valid, [False, True, True, True, True, False, False])
  np.testing.assert_array_equal(cl.data[cl.valid], [0, 0, 1, 1])


def test_pandas_v112_review_edge_cases():
  # 1. MaskedArray **, //, % and Series.where with NaN / MaskedArray other
  ms = ppd.Series(
    pa_pk.MaskedArray(np.array([2.0, 5.0, 7.0, 9.0]), np.array([True, False, True, True], dtype=np.bool_)),
    "m",
  )
  ds = ppd.Series(np.array([1.0, 2.0, 3.0, 4.0]), "d")

  @par.jit
  def masked_arith_and_where(s_m, s_d):
    p = s_m**2.0
    fd = s_m // 2.0
    md = s_m % 2.0
    w_nan = s_m.where(s_m > 3.0)
    w_dm = s_d.where(s_d > 2.0, s_m)
    return p.values, fd.values, md.values, w_nan.values, w_dm.values

  p, fd, md, w_nan, w_dm = masked_arith_and_where(ms, ds)
  np.testing.assert_array_equal(p.valid, [True, False, True, True])
  np.testing.assert_allclose(p.data[p.valid], [4.0, 49.0, 81.0])
  np.testing.assert_allclose(fd.data[fd.valid], [1.0, 3.0, 4.0])
  np.testing.assert_allclose(md.data[md.valid], [0.0, 1.0, 1.0])
  np.testing.assert_array_equal(w_nan.valid, [False, False, True, True])
  np.testing.assert_array_equal(w_dm.valid, [True, False, True, True])
  np.testing.assert_allclose(w_dm.data[w_dm.valid], [2.0, 3.0, 4.0])

  # 2. Expanding & EWM with interior nulls and min_periods
  @par.jit
  def masked_win(s_m):
    return (
      s_m.expanding(1).sum().values,
      s_m.expanding(2).sum().values,
      s_m.expanding(1).min().values,
      s_m.ewm(alpha=0.5).mean().values,
      s_m.ewm(alpha=0.5).var(bias=False).values,
    )

  s_gap = ppd.Series(
    pa_pk.MaskedArray(np.array([0.0, 1.0, 2.0, 99.0, 4.0]), np.array([False, True, True, False, True], dtype=np.bool_))
  )
  es1, es2, emn, emean, evar = masked_win(s_gap)
  np.testing.assert_array_equal(es1.valid, [False, True, True, True, True])
  np.testing.assert_allclose(es1.data[1:], [1.0, 3.0, 3.0, 7.0])
  np.testing.assert_array_equal(es2.valid, [False, False, True, True, True])
  np.testing.assert_allclose(emn.data[1:], [1.0, 1.0, 1.0, 1.0])
  np.testing.assert_array_equal(emean.valid, [False, True, True, True, True])
  np.testing.assert_allclose(emean.data[1:], [1.0, 1.5, 1.5, 2.75])
  np.testing.assert_array_equal(evar.valid, [False, False, True, True, True])

  # 3. Series.rank with dense float NaNs & descending first-tie order
  @par.jit
  def rank_edge(sf, si):
    return sf.rank().values, si.rank(method="first", ascending=False).values

  rf, ri = rank_edge(
    ppd.Series(np.array([3.0, np.nan, 1.0, 2.0])),
    ppd.Series(np.array([10, 20, 20, 30], dtype=np.int64)),
  )
  np.testing.assert_allclose(rf, [3.0, np.nan, 1.0, 2.0], equal_nan=True)
  np.testing.assert_allclose(ri, [4.0, 2.0, 3.0, 1.0])

  # 4. DataFrame dict with Python lists, drop_duplicates multi-col + MaskedArray + NaN, SeriesGroupBy.agg(str), merge_asof masked right
  df_list = ppd.DataFrame({"a": [1, 1, 2], "b": [10, 20, 10]})
  assert df_list["a"].sum() == 4
  dd_multi = df_list.drop_duplicates(subset=["a", "b"])
  assert len(dd_multi) == 3
  assert len(df_list.drop_duplicates(subset=["a"])) == 2

  df_null = ppd.DataFrame(
    {
      "k": pa_pk.MaskedArray(np.array([0, 0, 5], dtype=np.int64), np.array([False, True, True], dtype=np.bool_)),
      "v": np.array([1.0, 2.0, 3.0]),
    }
  )

  @par.jit
  def dd_and_sgb_str(d_null, d_f, r_masked, l_df):
    dn = d_null.drop_duplicates(subset=["k"])
    df_dedup = d_f.drop_duplicates(subset=["x"])
    s_agg = d_f.groupby("g")["y"].agg("sum")
    asof_m = ppd.merge_asof(l_df, r_masked, on="ts", direction="backward")
    return dn.table, df_dedup.table, s_agg.values, asof_m.table

  df_nan = ppd.DataFrame(
    {"x": np.array([1.0, np.nan, np.nan, 1.0]), "g": np.array([0, 0, 1, 1], dtype=np.int64), "y": np.ones(4)}
  )
  r_m = ppd.DataFrame(
    {
      "ts": pa_pk.MaskedArray(np.array([1, 5, 10], dtype=np.int64), np.array([False, True, True], dtype=np.bool_)),
      "px": np.array([999.0, 50.0, 100.0]),
    }
  )
  l_m = ppd.DataFrame({"ts": np.array([2, 6, 12], dtype=np.int64)})
  dn_t, df_t, s_agg_v, am_t = dd_and_sgb_str(df_null, df_nan, r_m, l_m)
  assert len(dn_t) == 3  # NULL, 0, and 5 are all distinct!
  assert len(df_t) == 2  # 1.0 and NaN (only first NaN kept)
  np.testing.assert_allclose(s_agg_v, [2.0, 2.0])
  np.testing.assert_array_equal(am_t.columns["px"].valid, [False, True, True])
  np.testing.assert_allclose(am_t.columns["px"].data[1:], [50.0, 100.0])


def test_general_protocols_array_getattr_setitem_and_callable():
  """Verify the 3 general compiler protocols (__array__, __getattr__, _pk_setitem/dict setitem) + callable()."""
  from dataclasses import dataclass

  @par.record
  @dataclass
  class ScaledVec:
    data: np.ndarray
    scale: float

    def __array__(self, dtype=None):
      out = self.data * self.scale
      return out if dtype is None else out.astype(dtype)

    def __getattr__(self, name: str):
      if name == "doubled":
        return self.data * 2.0
      raise AttributeError(f"ScaledVec has no attribute {name!r}")

    def _pk_setitem(self, key: str, value):
      if key == "scale":
        return ScaledVec(self.data, value)
      raise KeyError(key)

  @par.record
  @dataclass
  class CallableBias:
    bias: float

    def __call__(self, x):
      return x + self.bias

  @par.jit
  def use_protocols(v, cb, d):
    logged = np.log(v)
    picked = np.where(v > 4.0, v, 0.0)
    dbl = v.doubled
    v["scale"] = 3.0
    d["c"] = d["a"] + d["b"]
    return (
      logged,
      picked,
      dbl,
      v.scale,
      d["c"],
      callable(cb),
      callable(v),
      callable(lambda z: z + 1.0),
    )

  sv = ScaledVec(np.array([1.0, 2.0, 3.0]), 2.0)
  d_in = {"a": 10.0, "b": 5.0}
  logged, picked, dbl, new_scale, d_c, cb_c, v_c, lam_c = use_protocols(sv, CallableBias(1.5), d_in)
  np.testing.assert_allclose(logged, np.log(np.array([2.0, 4.0, 6.0])))
  np.testing.assert_allclose(picked, [0.0, 0.0, 6.0])
  np.testing.assert_allclose(dbl, [2.0, 4.0, 6.0])
  assert new_scale == 3.0 and sv.scale == 2.0  # functional value semantics
  assert d_c == 15.0 and "c" not in d_in
  assert cb_c is True and v_c is False and lam_c is True

  # Missing attribute raised from __getattr__ produces clean TypeInferenceError
  @par.jit
  def bad_attr(v):
    return v.nonexistent

  with pytest.raises(par.TypeInferenceError, match="ScaledVec has no attribute"):
    bad_attr(sv)


def test_wild_pandas_string_keys_datetime_and_methods_zero_dep():
  """Zero-dependency tests for string-key groupby/merge/dedup, .dt calendar math, pivot_table, and DataFrame methods."""
  # Strings > 8 bytes with identical 8-byte prefix ("prefix_0...") to test exact lexicographic tie-breaking
  names = par.RaggedArray.from_sequences(
    [
      np.frombuffer(s, np.uint8)
      for s in (
        b"prefix_00_beta",
        b"prefix_00_alpha",
        b"prefix_00_beta",
        b"prefix_00_gamma",
        b"prefix_00_alpha",
        b"prefix_00_beta",
      )
    ]
  )
  df = ppd.DataFrame(
    {
      "country": names,
      "dept": np.array([1, 0, 1, 0, 1, 0], dtype=np.int64),
      "price": np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0]),
      "qty": np.array([2, 1, 3, 2, 1, 4], dtype=np.int64),
    }
  )
  lookup = ppd.DataFrame(
    {
      "country": par.RaggedArray.from_sequences(
        [np.frombuffer(s, np.uint8) for s in (b"prefix_00_gamma", b"prefix_00_alpha")]
      ),
      "tax": np.array([0.2, 0.1]),
    }
  )
  # Epoch nanoseconds: 1969-12-31T23:59:59, 1970-01-01T00:00:00, 2000-02-29T12:34:56.789, 2024-03-01T08:15:30
  ts_ns = np.array(
    [
      -1_000_000_000,
      0,
      951_827_696_789_000_000,
      1_709_280_930_000_000_000,
    ],
    dtype=np.int64,
  )
  ts_s = ppd.Series(ts_ns, name="ts")

  @par.jit
  def workflow(d, r, ts):
    d["total"] = d.price * d.qty
    d2 = d.assign(doubled=lambda x: x.total * 2.0).pipe(lambda x: x[x.price > 15.0])
    log_p = np.log(d.price)
    hi = np.where(d.price >= 30.0, 1.0, 0.0)
    gb_str = d.groupby("country").price.agg([len, min, max])
    gb_mk = d.groupby(["country", "dept"])["price"].sum()
    gb_sz = d.groupby("dept").size()
    gb_cnt = d.groupby("dept").count()
    gb_fl = (d.groupby("dept").price.first(), d.groupby("dept").price.last(), d.groupby("dept").price.nunique())
    gb_app = d.groupby("dept").apply(lambda g: g.price.mean())
    vc = d.country.value_counts()
    dd = d.drop_duplicates(subset=["country"])
    merged = ppd.merge(d, r, on="country", how="inner")
    piv = ppd.pivot_table(d, values="price", index="country", columns="dept", aggfunc="sum")
    col_rng = d[["price", "qty"]].apply(lambda c: c.max() - c.min(), axis=0)
    row_val = d.apply(lambda row: row["price"] * row["qty"], axis=1)
    desc = d[["price", "qty"]].describe()
    corr_df = d[["price", "qty"]].corr()
    cat_df = ppd.concat([r, r])
    binned = ppd.cut(d.price, 3)
    dt_parts = (
      ts.dt.year.values,
      ts.dt.month.values,
      ts.dt.day.values,
      ts.dt.dayofweek.values,
      ts.dt.hour.values,
      ts.dt.minute.values,
      ts.dt.second.values,
      ts.dt.is_leap_year.values,
    )
    return (
      d2.table,
      log_p,
      hi,
      gb_str.table,
      gb_mk.values,
      gb_sz.values,
      gb_cnt.table,
      gb_fl[0].values,
      gb_fl[1].values,
      gb_fl[2].values,
      gb_app.values,
      vc.table,
      dd.table,
      merged.table,
      piv,
      col_rng.values,
      row_val.values,
      desc.table,
      corr_df.table,
      cat_df.table,
      binned.values,
      dt_parts,
    )

  (
    d2_t,
    log_p,
    hi,
    gb_str_t,
    gb_mk_v,
    gb_sz_v,
    gb_cnt_t,
    gb_first,
    gb_last,
    gb_nuniq,
    gb_app_v,
    vc_t,
    dd_t,
    merged_t,
    piv,
    col_rng_v,
    row_val_v,
    desc_t,
    corr_t,
    cat_t,
    binned_v,
    dt_parts,
  ) = workflow(df, lookup, ts_s)

  assert len(d2_t) == 5
  np.testing.assert_allclose(log_p, np.log(df["price"].values))
  np.testing.assert_allclose(hi, [0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
  assert [bytes(s) for s in gb_str_t.columns["country"]] == [b"prefix_00_alpha", b"prefix_00_beta", b"prefix_00_gamma"]
  np.testing.assert_array_equal(gb_str_t.columns["len"], [2, 3, 1])
  np.testing.assert_allclose(gb_str_t.columns["min"], [20.0, 10.0, 40.0])
  np.testing.assert_allclose(gb_str_t.columns["max"], [50.0, 60.0, 40.0])
  assert len(gb_mk_v) == 5
  np.testing.assert_array_equal(gb_sz_v, [3, 3])
  np.testing.assert_array_equal(gb_cnt_t.columns["price"], [3, 3])
  np.testing.assert_allclose(gb_first, [20.0, 10.0])
  np.testing.assert_allclose(gb_last, [60.0, 50.0])
  np.testing.assert_array_equal(gb_nuniq, [3, 3])
  np.testing.assert_allclose(gb_app_v, [40.0, 30.0])
  assert [bytes(s) for s in vc_t.columns["value"]] == [b"prefix_00_beta", b"prefix_00_alpha", b"prefix_00_gamma"]
  np.testing.assert_array_equal(vc_t.columns["count"], [3, 2, 1])
  assert len(dd_t) == 3
  assert len(merged_t) == 3
  assert piv.values.shape == (3, 2)
  np.testing.assert_allclose(piv.values, [[20.0, 50.0], [60.0, 40.0], [40.0, 0.0]])
  np.testing.assert_allclose(col_rng_v, [50.0, 3.0])
  np.testing.assert_allclose(row_val_v, df["price"].values * df["qty"].values)
  assert len(desc_t.columns["price"]) == 8 and np.isclose(desc_t.columns["price"][1], 35.0)
  np.testing.assert_allclose(corr_t.columns["price"][0], 1.0)
  assert len(cat_t) == 4
  assert int(np.sum(binned_v.valid)) == 6
  yr, mo, dy, dow, hr, mn, sc, leap = dt_parts
  np.testing.assert_array_equal(yr, [1969, 1970, 2000, 2024])
  np.testing.assert_array_equal(mo, [12, 1, 2, 3])
  np.testing.assert_array_equal(dy, [31, 1, 29, 1])
  np.testing.assert_array_equal(dow, [2, 3, 1, 4])  # Wed, Thu, Tue, Fri
  np.testing.assert_array_equal(hr, [23, 0, 12, 8])
  np.testing.assert_array_equal(mn, [59, 0, 34, 15])
  np.testing.assert_array_equal(sc, [59, 0, 56, 30])
  np.testing.assert_array_equal(leap, [False, False, True, True])

  # Series.replace & Series.interpolate
  @par.jit
  def rep_interp(s_int, s_nan):
    return s_int.replace(0, 99).values, s_nan.interpolate().values

  r_out, i_out = rep_interp(
    ppd.Series(np.array([0, 1, 0, 2], dtype=np.int64)),
    ppd.Series(np.array([1.0, np.nan, np.nan, 4.0, np.nan, 6.0])),
  )
  np.testing.assert_array_equal(r_out, [99, 1, 99, 2])
  np.testing.assert_allclose(i_out, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])


def test_v116_reviewer_edge_cases():
  """Regression tests for all PR #132 review findings (loops, nulls, cut/qcut, corr, empty groups, precision)."""
  from dataclasses import dataclass

  # 1. Functional dict["k"] = v and df["col"] = expr carried cleanly across for/while loops
  @par.jit
  def loop_rebind(d, df, n):
    for _ in range(n):
      d["acc"] = d["acc"] + 1.0
      df["x"] = df.x + 1.0
    return d["acc"], df.x.values

  acc_v, df_x = loop_rebind({"acc": 0.0}, ppd.DataFrame({"x": np.array([1.0, 2.0])}), 4)
  assert np.isclose(acc_v, 4.0)
  np.testing.assert_allclose(df_x, [5.0, 6.0])

  # 2. hasattr / getattr respect __getattr__, callable respects ComplexTypeVal & __call__ = None
  @par.record
  @dataclass
  class NonCallableExplicit:
    x: float
    __call__ = None

  @par.jit
  def introspect(df, nc):
    return (
      hasattr(df, "x"),
      hasattr(df, "missing"),
      getattr(df, "x").sum(),
      getattr(df, "missing", -1.0),
      callable(np.complex64),
      callable(nc),
    )

  h1, h2, gx, gm, c_cplx, c_nc = introspect(ppd.DataFrame({"x": np.array([2.0, 3.0])}), NonCallableExplicit(1.0))
  assert h1 is True and h2 is False and np.isclose(gx, 5.0) and np.isclose(gm, -1.0)
  assert c_cplx is True and c_nc is False

  # 3. Recursive __array__ raises TypeInferenceError cleanly (no RecursionError)
  @par.record
  @dataclass
  class SelfArray:
    x: float

    def __array__(self, dtype=None):
      return self

  @par.jit
  def bad_arr(a):
    return np.log(a)

  with pytest.raises(par.TypeInferenceError, match="__array__"):
    bad_arr(SelfArray(1.0))

  # 4. Series.__array__ preserves MaskedArray null semantics, cut/qcut exact edges, corr on constant series,
  #    GroupBy empty frame & NaN handling, SeriesGroupBy.size(as_index=False), 64-bit timestamp argsort, NaT .dt
  @par.jit
  def edge_suite(s_mfloat, s_cut, s_large, s_const, df_empty, df_nan_gb, ts_masked):
    w_out = np.where(s_mfloat > 1.0, s_mfloat, 0.0)
    c_exact = ppd.cut(s_cut, 3)
    qc_large = ppd.qcut(s_large, 4)
    c_const = s_const.corr(s_const)
    gb_e = df_empty.groupby("k", 3)
    ef, el = gb_e.first("v"), gb_e.last("v")
    gb_nan = df_nan_gb.groupby("k", as_index=False)
    nan_sum = gb_nan.v.sum()
    nan_cnt = gb_nan.v.count()
    nan_sz = gb_nan.v.size()
    ts_ord = ts_masked.argsort()
    dt_yr = ts_masked.dt.year
    return (
      w_out,
      c_exact.values,
      qc_large.values,
      c_const,
      ef,
      el,
      nan_sum.table,
      nan_cnt.table,
      nan_sz.table,
      ts_ord,
      dt_yr.values,
    )

  s_mf = ppd.Series(
    pa_pk.MaskedArray(np.array([5.0, 10.0, 0.5]), np.array([True, False, True], dtype=np.bool_)),
    name="v",
  )
  df_e = ppd.DataFrame({"k": np.empty(0, dtype=np.int64), "v": np.empty(0, dtype=np.float64)})
  df_ngb = ppd.DataFrame({"k": np.array([0, 0, 1], dtype=np.int64), "v": np.array([2.0, np.nan, 4.0])})
  # Two timestamps 1ns apart (> 2^53) + an INT64_MIN NaT masked invalid
  t0 = np.int64(1_709_280_930_000_000_002)
  t1 = np.int64(1_709_280_930_000_000_001)
  nat = np.int64(-(1 << 63))
  ts_m = ppd.Series(
    pa_pk.MaskedArray(np.array([t0, nat, t1], dtype=np.int64), np.array([True, False, True], dtype=np.bool_)),
    name="ts",
  )

  w_out, c_ex, qc_l, c_const, ef, el, n_sum, n_cnt, n_sz, ts_ord, dt_yr = edge_suite(
    s_mf,
    ppd.Series(np.array([0.0, 1.0, 2.0, 3.0])),
    ppd.Series(np.array([50000.0, 50001.0, 50002.0, 50003.0, 50004.0])),
    ppd.Series(np.array([0.1, 0.1, 0.1])),
    df_e,
    df_ngb,
    ts_m,
  )
  # Null element (index 1, raw payload 10.0) must NOT trigger > 1.0!
  np.testing.assert_allclose(w_out, [5.0, 0.0, 0.0])
  # cut([0, 1, 2, 3], 3) matches pandas exact interior edges -> [0, 0, 1, 2]
  np.testing.assert_array_equal(c_ex.data, [0, 0, 1, 2])
  assert bool(qc_l.valid.all())  # min value 50000.0 is valid (no ULP underflow!)
  assert np.isnan(c_const)
  assert len(ef) == 3 and bool(np.all(np.isnan(ef))) and bool(np.all(np.isnan(el)))
  np.testing.assert_allclose(n_sum.columns["v"], [2.0, 4.0])
  np.testing.assert_array_equal(n_cnt.columns["v"], [1, 1])
  np.testing.assert_array_equal(n_sz.columns["v"], [2, 1])
  # 1ns precision preserved & NaT sorted last
  np.testing.assert_array_equal(ts_ord, [2, 0, 1])
  np.testing.assert_array_equal(dt_yr.valid, [True, False, True])
  np.testing.assert_array_equal(dt_yr.data[[0, 2]], [2024, 2024])


def test_pandas_bugfixes_135_to_140():
  """Regression tests for GitHub issues #135-#140 (nullable apply, shifted var, agg(len), replace(nan), dt.nanosecond, constant cut)."""
  import parakeet.arrow as pa_pk
  import parakeet.pandas as ppd

  @par.jit
  def check_all(df_apply, df_var, df_len, s_nan_unmasked, s_nan_masked, s_garbage_masked, s_dt, s_const, s_zero):
    # #135: apply(axis=1) on nullable integer must propagate missingness without reading backing payload
    a_add = df_apply.apply(lambda row: row["n"] + 1, axis=1).values
    a_div = df_apply.apply(lambda row: 100 // row["n"], axis=1).values
    # #136: GroupBy.var/std on large shifted values (no catastrophic cancellation)
    g_var = df_var.groupby("k").v.var().values
    g_std = df_var.groupby("k").v.std().values
    # #137: GroupBy.agg(len) counts total rows including NaNs; count counts valid rows only
    g_len = df_len.groupby("k").v.agg(len).values
    g_cnt = df_len.groupby("k").v.agg("count").values
    g_both = df_len.groupby("k").v.agg([len, "count"]).table
    # #138: Series.replace(np.nan, val) on unmasked float, masked NaN, and masked garbage payload
    r_unm = s_nan_unmasked.replace(np.nan, 7.0).values
    r_msk = s_nan_masked.replace(np.nan, 7.0).values
    r_gbg = s_garbage_masked.replace(np.nan, 7.0).values
    r_no_false = s_garbage_masked.replace(999.0, 7.0).values
    r_to_nan = s_nan_masked.replace(1.0, np.nan).values
    # #139: Series.dt.nanosecond (mod 1_000) and microsecond (mod 1_000_000)
    dt_ns = s_dt.dt.nanosecond.values
    dt_us = s_dt.dt.microsecond.values
    # #140: pd.cut on constant input expands both ends symmetrically
    cut_3_r = ppd.cut(s_const, 3, right=True).values
    cut_3_l = ppd.cut(s_const, 3, right=False).values
    cut_4_r = ppd.cut(s_const, 4, right=True).values
    cut_4_l = ppd.cut(s_const, 4, right=False).values
    cut_z = ppd.cut(s_zero, 3, right=True).values
    return (
      a_add,
      a_div,
      g_var,
      g_std,
      g_len,
      g_cnt,
      g_both,
      r_unm,
      r_msk,
      r_gbg,
      r_no_false,
      r_to_nan,
      dt_ns,
      dt_us,
      cut_3_r,
      cut_3_l,
      cut_4_r,
      cut_4_l,
      cut_z,
    )

  # Use non-zero garbage payload (999999) in the invalid slot to prove it is never read
  df_apply = ppd.DataFrame(
    {"n": pa_pk.MaskedArray(np.array([10, 999999, 30], dtype=np.int64), np.array([True, False, True], dtype=np.bool_))}
  )
  df_var = ppd.DataFrame(
    {"k": np.array([0, 0, 0, 1, 1], dtype=np.int64), "v": np.array([1e9, 1e9 + 1.0, 1e9 + 2.0, np.nan, np.nan])}
  )
  df_len = ppd.DataFrame({"k": np.array([1, 1, 2], dtype=np.int64), "v": np.array([4.0, np.nan, np.nan])})
  s_nan_unmasked = ppd.Series(np.array([1.0, np.nan]))
  s_nan_masked = ppd.Series(pa_pk.MaskedArray(np.array([1.0, np.nan]), np.array([True, False], dtype=np.bool_)))
  s_garbage_masked = ppd.Series(pa_pk.MaskedArray(np.array([1.0, 999.0]), np.array([True, False], dtype=np.bool_)))
  # 1970-01-01T00:00:00.123456789 and 1969-12-31T23:59:59.999999999
  s_dt = ppd.Series(np.array([123_456_789, -1], dtype=np.int64))
  s_const = ppd.Series(np.array([10.0, 10.0]))
  s_zero = ppd.Series(np.array([0.0, 0.0]))

  (
    a_add,
    a_div,
    g_var,
    g_std,
    g_len,
    g_cnt,
    g_both,
    r_unm,
    r_msk,
    r_gbg,
    r_no_false,
    r_to_nan,
    dt_ns,
    dt_us,
    cut_3_r,
    cut_3_l,
    cut_4_r,
    cut_4_l,
    cut_z,
  ) = check_all(df_apply, df_var, df_len, s_nan_unmasked, s_nan_masked, s_garbage_masked, s_dt, s_const, s_zero)

  # #135: missingness preserved independently of backing payload (and division doesn't crash on invalid slot)
  assert isinstance(a_add, pa_pk.MaskedArray)
  np.testing.assert_array_equal(a_add.valid, [True, False, True])
  np.testing.assert_array_equal(a_add.data[[0, 2]], [11, 31])
  assert a_add.data[1] != 1000000  # backing payload 999999 was never fed to callback
  np.testing.assert_array_equal(a_div.valid, [True, False, True])
  np.testing.assert_array_equal(a_div.data[[0, 2]], [10, 3])

  # #136: exact variance/std on shifted values, NaN on all-missing group
  np.testing.assert_allclose(g_var[0], 1.0, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(g_std[0], 1.0, rtol=1e-12, atol=1e-12)
  assert np.isnan(g_var[1])

  # #137: len -> total row count [2, 1], count -> valid row count [1, 0]
  np.testing.assert_array_equal(g_len, [2, 1])
  np.testing.assert_array_equal(g_cnt, [1, 0])
  np.testing.assert_array_equal(g_both.columns["len"], [2, 1])
  np.testing.assert_array_equal(g_both.columns["count"], [1, 0])

  # #138: replace(np.nan, 7.0) fills missing entries and sets valid=True; non-NaN key skips invalid slots
  np.testing.assert_allclose(r_unm, [1.0, 7.0])
  np.testing.assert_array_equal(r_msk.valid, [True, True])
  np.testing.assert_allclose(r_msk.data, [1.0, 7.0])
  np.testing.assert_array_equal(r_gbg.valid, [True, True])
  np.testing.assert_allclose(r_gbg.data, [1.0, 7.0])
  np.testing.assert_array_equal(r_no_false.valid, [True, False])
  np.testing.assert_array_equal(r_to_nan.valid, [False, False])

  # #139: nanosecond is mod 1_000, microsecond is mod 1_000_000
  np.testing.assert_array_equal(dt_ns, [789, 999])
  np.testing.assert_array_equal(dt_us, [123456, 999999])

  # #140: constant pd.cut matches pandas bin indices for right=True/False and bins=3/4
  np.testing.assert_array_equal(cut_3_r.data, [1, 1])
  np.testing.assert_array_equal(cut_3_l.data, [1, 1])
  np.testing.assert_array_equal(cut_4_r.data, [1, 1])
  np.testing.assert_array_equal(cut_4_l.data, [2, 2])
  np.testing.assert_array_equal(cut_z.data, [1, 1])
  assert bool(cut_3_r.valid.all() and cut_3_l.valid.all() and cut_z.valid.all())


def test_scipy_lfilter_parity_and_cuda_dev_out():
  """lfilter avoids host-touching output[0] so 1st-order IIR allocates device-resident output on CUDA."""
  import os
  import parakeet.scipy as psp

  @par.jit
  def ema_scipy_fn(x, alpha):
    b = np.array([alpha], dtype=x.dtype)
    a = np.array([x.dtype.type(1.0), -(x.dtype.type(1.0) - alpha)], dtype=x.dtype)
    return psp.signal.lfilter(b, a, x)

  jit_lfilter = par.jit(psp.signal.lfilter)
  for dt in (np.float32, np.float64):
    xx = np.linspace(0.0, 1.0, 256, dtype=dt)
    for b_arr, a_arr in [
      (np.array([0.05], dtype=dt), np.array([1.0, -0.95], dtype=dt)),
      (np.array([0.2, 0.3], dtype=dt), np.array([1.0, -0.5, 0.1], dtype=dt)),
    ]:
      py_res = psp.signal.lfilter(b_arr, a_arr, xx)
      jit_res = jit_lfilter(b_arr, a_arr, xx)
      assert py_res.dtype == jit_res.dtype == dt
      np.testing.assert_allclose(jit_res, py_res, rtol=1e-5, atol=1e-5)
    e_py = psp.signal.lfilter(np.array([0.05], dtype=dt), np.array([1.0, -0.95], dtype=dt), np.empty(0, dtype=dt))
    e_jit = jit_lfilter(np.array([0.05], dtype=dt), np.array([1.0, -0.95], dtype=dt), np.empty(0, dtype=dt))
    assert e_py.shape == e_jit.shape == (0,) and e_py.dtype == e_jit.dtype == dt

  # Verify CUDA codegen emits parakeet_alloc_dev_out without host-side DEV_SYNC_WRITE
  if os.name == "posix" and (os.environ.get("PARAKEET_CUDA_SIMULATE") == "1" or "cuda" in par.available_backends()):
    x_cu = np.ones(1024, dtype=np.float32)
    with par.options(backend="cuda"):
      spec_cu = ema_scipy_fn.specialize(x_cu, np.float32(0.05))
    body_start = spec_cu.source.rfind("parakeet_export(")
    assert body_start > 0
    fn_tail = spec_cu.source[max(0, body_start - 4000) : body_start + 200]
    assert "parakeet_alloc_dev_out(" in fn_tail
    assert "PARAKEET_DEV_SYNC_WRITE" not in fn_tail
