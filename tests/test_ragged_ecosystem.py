from io import StringIO

import numpy as np
import pytest

import parakeet as par


def test_awkward_borrows_sliced_nested_field_buffers_and_compiles():
  ak = pytest.importorskip("awkward")
  a = ak.Array([[], [{"x": 1.0, "y": 3.0}, {"x": 4.0, "y": 2.0}], [], [{"x": 2.0, "y": 5.0}]])
  view = par.from_awkward(a)
  assert np.shares_memory(view.offsets, a.layout.offsets.data)
  assert np.shares_memory(view.values["x"], a.layout.content.content("x").data)
  sliced = par.from_awkward(a[2:])
  np.testing.assert_array_equal(sliced.offsets, [0, 0, 1])
  assert np.shares_memory(sliced.values["x"], view.values["x"])

  @par.jit
  def sums(arg):
    return par.imap(lambda i: np.sum(arg[i]["x"] * arg[i]["y"]), len(arg))

  np.testing.assert_array_equal(sums(a), [0.0, 11.0, 0.0, 10.0])
  nested = ak.Array([[[1.0, 2.0], []], [], [[4.0]]])
  assert par.from_awkward(nested)[0, 0, 1] == 2.0
  for bad in [ak.Array([[None, 1], []]), ak.Array([[[[1]]]])]:
    with pytest.raises(par.errors.UnsupportedError):
      par.from_awkward(bad)


def test_native_tokenizers_and_packed_boundaries():
  tokenizers = pytest.importorskip("tokenizers")
  from tokenizers.models import WordLevel

  tok = tokenizers.Tokenizer(WordLevel({"?": 0, "hello": 1, "world": 2}, unk_token="?"))
  tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
  runner = tok.compile() if hasattr(tok, "compile") else tok
  rows = par.TokenBatch.from_ids(runner.encode_batch(["hello world", "", "world"]))
  np.testing.assert_array_equal(rows.codes.values, [1, 2, 2])
  assert rows.codes.offsets.tolist() == [0, 2, 2, 3]
  ids = np.arange(5, dtype=np.int32)
  ptr = np.array([0, 0, 2, 5], dtype=np.int32)
  batch = par.TokenBatch.from_packed(ids, ptr, special_tokens={"pad": 0})
  assert batch.codes.values is ids and batch.codes.offsets is ptr
  for invalid in ([1, 5], [0, 4], [0, 4, 3, 5]):
    with pytest.raises(ValueError):
      par.TokenBatch.from_packed(ids, invalid)


def test_sequence_io_and_native_alignment():
  pytest.importorskip("Bio")
  sq = pytest.importorskip("biotite.sequence")
  aln = pytest.importorskip("biotite.sequence.align")
  fasta = par.read_sequences(StringIO(">read\nAC\nTA\n>empty\n"), "fasta")
  assert bytes(fasta.sequences[0]) == b"ACTA" and len(fasta.sequences[1]) == 0 and fasta.qualities is None
  fastq = par.read_sequences(StringIO("@read\nAC\n+\n!I\n"), "fastq")
  assert bytes(fastq.ids[0]) == b"read" and fastq.qualities[0].tolist() == [0, 40]
  rows = [sq.NucleotideSequence("GAC"), sq.NucleotideSequence("GC")]

  @par.jit
  def guanine(a):
    return np.sum(a[0] == "G")

  assert guanine(rows) == 1
  trace = np.array([[0, 0], [1, -1], [2, 1]], dtype=np.int64)
  original = aln.Alignment(rows, trace, score=5)
  view = par.from_sequence_alignment(original)
  assert np.shares_memory(view.trace, original.trace)

  @par.jit
  def counts(aligned):
    return np.sum(aligned.trace < 0), np.sum(aligned.sequences[1] == "C")

  assert counts(original) == (1, 1)


def test_event_partitions_and_interval_conventions():
  t = np.array([9, 10, 2, 4])
  codes = np.array([3, 1, 2, 1], dtype=np.int32)
  data = np.arange(8.0).reshape(4, 2)
  stream = par.EventStream.from_columns([0, 2, 2, 4], t, codes, data)
  assert stream.timestamps is t and stream.values is data
  with pytest.raises(ValueError, match="ordered"):
    par.EventStream.from_columns([0, 4], t, codes, data)
  par.EventStream.from_columns([0, 0], np.array([], np.int64), np.array([], np.int32), np.array([], np.float32))
  start, end = np.array([0, 4, 7]), np.array([3, 4, 9])
  iv = par.Intervals.from_columns(["a", "a", "b"], start, end, ["+", "-", "."])
  assert iv.start is start and iv.end is end
  assert iv.strand.tolist() == [1, -1, 0]

  @par.jit
  def bases(intervals):
    return np.sum(np.where(intervals.chrom == "a", intervals.end - intervals.start, 0))

  assert bases(iv) == 3
  closed = par.Intervals.from_columns(["a"], np.array([1]), np.array([1]), coordinates="gff")
  assert bases(closed) == 1
  with pytest.raises(ValueError):
    par.Intervals.from_columns(["a"], [0], [1], coordinates="gff")


def test_rolling_ids_derive_width_from_actual_ordered_domain():
  from parakeet.encoded import SymbolArray, rolling_symbol_ids

  for size, width in [(4, 2), (20, 5)]:
    symbols = tuple(chr(65 + i) for i in range(size))
    codes = np.arange(38, dtype=np.uint8) % size
    seq = SymbolArray(codes, symbols, None, "u")
    k = 64 // width
    packed = par.jit(rolling_symbol_ids)(seq, k)
    expected = [
      sum(int(c) << (width * (k - j - 1)) for j, c in enumerate(row))
      for row in np.lib.stride_tricks.sliding_window_view(codes, k)
    ]
    np.testing.assert_array_equal(packed, np.array(expected, dtype=np.uint64))
