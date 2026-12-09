"""Regression tests for Arrow schema preservation, aliased streams, and FASTQ streaming (#462-#469)."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.arrow import from_arrow


# ---------------------------------------------------------------------------
# Arrow logical schema preservation (#462-#466)
# ---------------------------------------------------------------------------


def test_arrow_empty_field_name_preserved_462():
  """An empty-string field name ('') must stay '' and not be renamed to 'col_0' (#462)."""
  pa = pytest.importorskip("pyarrow")
  tab = pa.table({"": [5, 6], "col_0": [7, 8]})
  imported = from_arrow(tab)
  assert list(imported.column_names) == ["", "col_0"]
  rt = pa.table(imported)
  assert rt.column_names == ["", "col_0"]
  assert rt[""].to_pylist() == [5, 6]
  assert rt["col_0"].to_pylist() == [7, 8]


def test_arrow_list_uint8_stays_list_not_binary_463():
  """list<uint8> round-trips as list<uint8> whether or not child nulls are present (#463)."""
  pa = pytest.importorskip("pyarrow")
  for rows in ([[65], [66, 67]], [[65], [66, None]], []):
    t = pa.table({"v": pa.array(rows, type=pa.list_(pa.uint8()))})
    out = pa.table(from_arrow(t))
    assert out["v"].type == t["v"].type
    assert out["v"].to_pylist() == rows


def test_arrow_ipc_nullable_schema_preserved_across_batches_464():
  """Batches from one nullable schema keep identical nullable schemas after round-trip (#464)."""
  pa = pytest.importorskip("pyarrow")
  table = pa.table({"v": pa.array([1, 2, None, 3], type=pa.int32())})
  before = table.to_batches(max_chunksize=2)
  after = [pa.record_batch(from_arrow(batch)) for batch in before]
  assert [b.schema.field("v").nullable for b in after] == [True, True]

  sink = pa.BufferOutputStream()
  with pa.ipc.new_stream(sink, after[0].schema) as writer:
    for batch in after:
      writer.write_batch(batch)
  roundtrip = pa.ipc.open_stream(sink.getvalue()).read_all()
  assert roundtrip["v"].to_pylist() == [1, 2, None, 3]


def test_arrow_stream_preserves_small_list_offset_width_465():
  """Concatenating small int32-offset list batches keeps list<...> instead of large_list (#465)."""
  pa = pytest.importorskip("pyarrow")
  table = pa.table({"v": pa.array([[1], [2, 3]], type=pa.list_(pa.int32()))})
  observed_types = []
  for chunk_size in (1, 2):
    reader = pa.RecordBatchReader.from_batches(table.schema, table.to_batches(max_chunksize=chunk_size))
    out = pa.table(from_arrow(reader))
    observed_types.append(out["v"].type)
    assert out["v"].to_pylist() == [[1], [2, 3]]
  assert observed_types[0] == observed_types[1]
  assert pa.types.is_list(observed_types[0])


def test_arrow_list_with_dictionary_child_row_access_and_slice_466():
  """Row indexing and slicing preserve dictionary domain and validity on list<dictionary> (#466)."""
  pa = pytest.importorskip("pyarrow")
  values = pa.DictionaryArray.from_arrays(pa.array([1, 0, 1, 2]), pa.array(["zero", "one", "two"]))
  rows = pa.ListArray.from_arrays(pa.array([0, 1, 4], type=pa.int32()), values)
  converted = from_arrow(rows)

  assert pa.array(converted[0]).to_pylist() == ["one"]
  assert pa.array(converted[1]).to_pylist() == ["zero", "one", "two"]
  assert pa.array(converted[1:2]).to_pylist() == [["zero", "one", "two"]]

  # Also verify with nullable dictionary child values.
  values_null = pa.DictionaryArray.from_arrays(pa.array([1, None, 0, 2]), pa.array(["zero", "one", "two"]))
  rows_null = pa.ListArray.from_arrays(pa.array([0, 2, 4], type=pa.int32()), values_null)
  conv_null = from_arrow(rows_null)
  assert pa.array(conv_null[0]).to_pylist() == ["one", None]
  assert pa.array(conv_null[1]).to_pylist() == ["zero", "two"]


# ---------------------------------------------------------------------------
# Aliased one-shot Arrow stream adaptation (#467)
# ---------------------------------------------------------------------------


def test_aliased_arrow_record_batch_reader_materialized_once_467():
  """Passing the same RecordBatchReader to two JIT parameters must not drain it twice (#467)."""
  pa = pytest.importorskip("pyarrow")

  @par.jit(backend="c")
  def sums(left, right):
    return np.sum(left["v"]), np.sum(right["v"])

  tab = pa.table({"v": [1, 2, 3]})
  reader = pa.RecordBatchReader.from_batches(tab.schema, tab.to_batches(max_chunksize=1))
  assert sums(tab, tab) == (np.int64(6), np.int64(6))
  assert sums(reader, reader) == (np.int64(6), np.int64(6))


# ---------------------------------------------------------------------------
# Stateful FASTQ BGZF streaming across slabs, empty records, wrapped lines, CRLF (#468, #469)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  ("text", "expected"),
  [
    ("@a\n\n+\n\n@b\nG\n+\nI\n", (2, 1, 1, 40)),
    ("@a\nAC\nGT\n+\n!!\nII\n@b\nG\n+\nI\n", (2, 5, 3, 120)),
    ("@a\nAC\n+\n!!\n@b\nG\n+\nI\n", (2, 3, 2, 40)),
    ("@a\r\nAC\r\n+\r\n!!\r\n@b\r\nG\r\n+\r\nI\r\n", (2, 3, 2, 40)),
    ("@a\r\n\r\n+\r\n\r\n@b\r\nG\r\n+\r\nI\r\n", (2, 1, 1, 40)),
    ("@a\nAC\n+\n!!", (1, 2, 1, 0)),
  ],
)
def test_bgzf_fastq_streaming_slab_invariant_and_crlf_468_469(text, expected):
  """BGZF FASTQ streaming matches reference across empty records, wrapped reads, CRLF, and slab sizes (#468, #469)."""
  from examples.bgzf_and_streaming_io import make_bgzf_bytes, stream_fastq_overlapped

  bgzf = make_bgzf_bytes(text.encode(), block_size=7)
  for blocks_per_slab in (1, 2, 5):
    assert stream_fastq_overlapped(bgzf, blocks_per_slab=blocks_per_slab) == expected
