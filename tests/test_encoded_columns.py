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
