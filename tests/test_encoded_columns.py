import gc

import numpy as np
import pytest

import parakeet as par


@par.jit
def matches(column):
  return column == "é"


@par.jit
def matches_series(series):
  return (series == "é").values


def test_static_dictionary_order_and_missing():
  codes = np.array([0, 1, -1, 0], dtype=np.int8)
  for labels, expected in [(("é", "A"), [1, 0, 0, 1]), (("A", "é"), [0, 1, 0, 0])]:
    column = par.EncodedArray(codes, labels, codes >= 0, "u")
    np.testing.assert_array_equal(matches(column), expected)


def test_protocol_validates_live_codes_and_metadata():
  for column, error in [
    (par.EncodedArray(np.array([0.0]), ("A",), value_format="u"), TypeError),
    (par.EncodedArray(np.array([1]), ("A",), value_format="u"), ValueError),
    (par.EncodedArray(np.array([0]), ("A",), np.zeros(2, bool), "u"), ValueError),
    (par.EncodedArray(np.array([0]), np.array([3]), value_format="U"), ValueError),
  ]:
    with pytest.raises(error):
      par.to_arrow(column)


def test_arrow_dictionary_owner_slice_static_and_chunks():
  pa = pytest.importorskip("pyarrow")
  initial = pa.array(["unused", "é", None, "blue", "é"]).dictionary_encode()
  sliced = initial.slice(1, 3)
  encoded = par.from_arrow(sliced)
  assert np.shares_memory(encoded.codes, np.frombuffer(sliced.indices.buffers()[1], dtype=np.int32))
  del initial, sliced
  gc.collect()
  expected = ["é", None, "blue"]
  for x in (encoded, encoded.static_strings()):
    assert pa.array(x).to_pylist() == expected
    np.testing.assert_array_equal(matches(x), [True, False, False])
  chunks = pa.chunked_array([pa.array(expected).dictionary_encode(), pa.array(["blue", "new"]).dictionary_encode()])
  assert pa.array(par.from_arrow(chunks)).to_pylist() == chunks.to_pylist()
  ordered = [pa.DictionaryArray.from_arrays(pa.array([0]), pa.array([s]), ordered=True) for s in ("first", "next")]
  with pytest.raises(ValueError, match="ordered"):
    par.from_arrow(pa.chunked_array(ordered))
  empty = pa.array([None, None], type=pa.string()).dictionary_encode()
  np.testing.assert_array_equal(matches(par.from_arrow(empty)), [False, False])


def test_pandas_round_trip_and_direct_classification():
  pd = pytest.importorskip("pandas")
  from parakeet import pandas as pp

  cat = pd.Categorical(["blue", "é", None], categories=["é", "blue"], ordered=True)
  s = pd.Series(cat, name="tone")
  for got in (matches(cat), matches_series(s)):
    np.testing.assert_array_equal(got, [False, True, False])
  pd.testing.assert_series_equal(pp.to_pandas(pp.from_pandas(s)), s)
  mixed = pd.Categorical.from_codes([0, 1], categories=pd.Index(["a", b"a"], dtype=object))
  for container in (pd.Series(mixed), pd.DataFrame({"k": mixed})):
    with pytest.raises(TypeError, match="mixed binary"):
      pp.from_pandas(container)
  pd.testing.assert_frame_equal(pp.to_pandas(pp.from_pandas(s.to_frame())), s.to_frame())


def test_dynamic_dictionary_zero_one_two_and_many_hits_and_dtypes():
  @par.jit
  def eq_label(col):
    return col == "x"

  @par.jit
  def eq_num(col):
    return col == 20

  @par.jit
  def isna_col(col):
    return col.isna()

  # Duplicate dictionary domains exercising 0, 1, 2, and 3 matching domain indices
  for labels in (
    ("a", "b"),  # 0 hits
    ("a", "x", "b"),  # 1 hit (SIMD fast path)
    ("a", "x", "b", "x"),  # 2 hits (SIMD 2-target fast path)
    ("x", "a", "x", "b", "x"),  # 3 hits (general gather fallback)
  ):
    rag = par.RaggedArray.from_sequences([np.frombuffer(s.encode("utf-8"), dtype=np.uint8) for s in labels])
    for dt in (np.int8, np.uint8, np.int16, np.int32, np.int64):
      codes = np.array([0, 1, len(labels) - 1, 0], dtype=dt)
      valid = np.array([True, True, False, True], dtype=np.bool_)
      expected = np.array([(labels[int(c)] == "x") and bool(v) for c, v in zip(codes, valid)], dtype=np.bool_)
      col = par.EncodedArray(codes, rag, valid, "U")
      for be in ("c", "multicore"):
        with par.options(backend=be, num_threads=2):
          np.testing.assert_array_equal(eq_label(col), expected)

  # Hit index exceeding int8 max (127) must never wrap to negative codes
  big_labels = [f"k{i}" for i in range(135)]
  big_labels[130] = "x"
  big_rag = par.RaggedArray.from_sequences([np.frombuffer(s.encode("utf-8"), dtype=np.uint8) for s in big_labels])
  codes_i8 = np.array([-126, -1, 0, 127], dtype=np.int8)  # -126 == np.int8(130)
  col_oob = par.EncodedArray(codes_i8, big_rag, None, "U", False, "negative")
  np.testing.assert_array_equal(eq_label(col_oob), [False, False, False, False])
  np.testing.assert_array_equal(isna_col(col_oob), [True, True, False, False])

  # Numeric runtime dictionary domain
  num_col = par.EncodedArray(
    np.array([0, 1, -1, 2], dtype=np.int8), np.array([10, 20, 30], dtype=np.int64), None, "l", False, "negative"
  )
  np.testing.assert_array_equal(eq_num(num_col), [False, True, False, False])
  assert num_col[2] is None
  assert num_col[1] == 20


def test_negative_nulls_categorical_roundtrip_arrow_and_narrow_cmp():
  pd = pytest.importorskip("pandas")
  pa = pytest.importorskip("pyarrow")
  import parakeet.pandas as pp

  cat = pd.Categorical.from_codes(np.array([-1, 0, 1, -1, 2], dtype=np.int8), categories=["a", "é", "b"])
  imp = pp._import_pandas_column(cat)
  assert imp.valid is None and imp.null_mode == "negative"
  assert imp[0] is None and bytes(imp[1]) == b"a"

  @par.jit
  def check_ops(c):
    return c == "é", c.isna(), c.fillna("a") == "a"

  for be in ("c", "multicore"):
    with par.options(backend=be, num_threads=2):
      eq, na, filled = check_ops(cat)
      np.testing.assert_array_equal(eq, [False, False, True, False, False])
      np.testing.assert_array_equal(na, [True, False, False, True, False])
      np.testing.assert_array_equal(filled, [True, True, False, True, False])

  # Export negative-null EncodedArray to Arrow and pandas cleanly
  assert pa.array(imp).to_pylist() == [None, "a", "é", None, "b"]
  pd.testing.assert_series_equal(pd.Series(pp._col_to_pandas_values(imp)), pd.Series(cat))

  # Arrow dictionary OOB validation: OOB in null slots is valid, OOB in live slots raises
  codes_raw = np.array([-1, 0, 99, 1], dtype=np.int8)
  mask_ok = np.array([True, False, True, False])  # PyArrow mask=True means null
  pa_ok = pa.DictionaryArray.from_arrays(pa.array(codes_raw, mask=mask_ok), pa.array(["a", "é"]))
  imp_ok = par.from_arrow(pa_ok)
  np.testing.assert_array_equal(matches(imp_ok), [False, False, False, True])
  with pytest.raises(ValueError, match="out of bounds"):
    par.arrow._check_dictionary_bounds(np.array([-1, 0], dtype=np.int8), np.array([True, True]), 2)
  with pytest.raises(ValueError, match="out of bounds"):
    par.arrow._check_dictionary_bounds(np.array([0, 2], dtype=np.int8), np.array([True, True]), 2)
  with pytest.raises(ValueError, match="out of bounds"):
    par.arrow._check_dictionary_bounds(np.array([0, -1], dtype=np.int8), None, 2)

  # Unaligned bit-offset validity slice
  pa_slice = pa_ok.slice(1, 3)
  imp_slice = par.from_arrow(pa_slice)
  np.testing.assert_array_equal(matches(imp_slice), [False, False, True])

  # Narrow signed integer runtime comparison edge values (-128, -1, 0, 127 / -32768, 32767)
  @par.jit
  def cmp_narrow(x, target_i64):
    t = np.int8(target_i64) if x.dtype == np.int8 else np.int16(target_i64)
    return x == t, x != t

  a8 = np.array([-128, -1, 0, 1, 127], dtype=np.int8)
  for tv in (-128, -1, 0, 1, 127):
    eq, ne = cmp_narrow(a8, tv)
    np.testing.assert_array_equal(eq, a8 == np.int8(tv))
    np.testing.assert_array_equal(ne, a8 != np.int8(tv))
  a16 = np.array([-32768, -1, 0, 1, 32767], dtype=np.int16)
  for tv in (-32768, -1, 0, 1, 32767):
    eq, ne = cmp_narrow(a16, tv)
    np.testing.assert_array_equal(eq, a16 == np.int16(tv))
    np.testing.assert_array_equal(ne, a16 != np.int16(tv))
