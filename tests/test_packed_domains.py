import numpy as np
import pytest

import parakeet as par


@par.jit
def read(view, i):
  return view.unpack(), view[i]


@par.jit
def eq_g(seq, index):
  return seq[index] == "G"


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize("order", ["lsb", "msb"])
def test_subbyte_order_offsets_and_padding(dtype, width, order):
  words = np.array([0x9B, 0x45, 0xD1], dtype=dtype)
  bits = words.itemsize * 8
  digits = []
  for word in words:
    shifts = range(0, bits, width) if order == "lsb" else range(bits - width, -1, -width)
    digits.extend((int(word) >> shift) & ((1 << width) - 1) for shift in shifts)
  view = par.BitPackedArray(words, len(digits) - 3, width, order=order, item_offset=1)
  cropped = view.window(1, -1)
  assert np.shares_memory(cropped.words, words)
  expected = digits[2:-3]
  vals, last = read(cropped, -1)
  np.testing.assert_array_equal(vals, expected)
  assert last == expected[-1]
  with pytest.raises(IndexError):
    read(cropped, len(cropped))


def test_symbol_domains_reuse_keys_and_preserve_label_values():
  codes = np.array([2, 1, 0], dtype=np.uint8)
  alphabet = par.Alphabet("ACGT").tag(codes)
  other = par.Alphabet("TGCA").tag(codes)
  assert bool(eq_g(alphabet, 0))
  assert not eq_g(other, 0)
  assert eq_g.specialize(alphabet, 0) is not eq_g.specialize(other, 0)
  assert not eq_g(codes, 0)
  assert eq_g(np.array([ord("G")], dtype=np.uint8), 0)


def test_direct_biotite_shares_tagged_code():
  bs = pytest.importorskip("biotite.sequence")
  sequence = bs.NucleotideSequence("GCAT")
  tagged = par.Alphabet("ACGT").tag(sequence.code)
  assert np.shares_memory(par.from_biotite_sequence(sequence).codes, sequence.code)
  assert eq_g.specialize(sequence, 0) is eq_g.specialize(tagged, 0)
  assert eq_g(sequence, 0)


@par.jit
def distance(a, b):
  return par.packed_hamming(a, b)


@par.jit
def windows(a, k):
  return par.rolling_codes(a, k)


def test_word_interiors_different_alignments_and_full_width_windows():
  rng = np.random.default_rng(165)
  for width in (1, 2, 4):
    for offset in (0, 3, 4):
      x, y = rng.integers(0, 255, (2, 40), dtype=np.uint8)
      a = par.BitPackedArray(x, 66, width, item_offset=3)
      b = par.BitPackedArray(y, 66, width, item_offset=offset)
      u, v = a.unpack(), b.unpack()
      assert distance(a, b) == np.count_nonzero(u != v)
      k = 64 // width
      expected = [sum(int(s) << (width * (k - i - 1)) for i, s in enumerate(u[j : j + k])) for j in range(67 - k)]
      np.testing.assert_array_equal(windows(a, k), np.array(expected, np.uint64))


def test_rectangular_and_ragged_raw_lists_share_row_kernel():
  @par.jit
  def lengths(rows):
    return par.map(lambda row: len(row), rows)

  a, b = ["abc", "DEF"], ["a", "", "xyz"]
  np.testing.assert_array_equal(lengths(a), [3, 3])
  np.testing.assert_array_equal(lengths(b), [1, 0, 3])
  assert lengths.specialize(a) is lengths.specialize(b)


def test_dependent_tuple_outputs_reject_inconsistent_row_shapes():
  @par.jit
  def mix(rows):
    return par.map(lambda row: (row.copy(), len(row)), rows)

  arrays, lengths = mix(["a", "b"])
  np.testing.assert_array_equal(arrays, [[97], [98]])
  np.testing.assert_array_equal(lengths, [1, 1])
  with pytest.raises(ValueError, match="different shapes"):
    mix(["a", "bc"])


def test_ragged_tokens_and_static_specials():
  @par.jit
  def embed(batch, matrix):
    return matrix[batch.codes.values], batch.codes.offsets, batch.special_tokens["bos"]

  rows = [[3, 1], [], [2]]
  a = par.TokenBatch.from_ids(rows, special_tokens={"bos": 3})
  b = par.TokenBatch.from_ids(a.codes, special_tokens={"bos": 2})
  mat = np.arange(20).reshape(5, 4)
  values, offsets, bos = embed(a, mat)
  np.testing.assert_array_equal(values, mat[[3, 1, 2]])
  np.testing.assert_array_equal(offsets, [0, 2, 2, 3])
  assert bos == 3 and embed(b, mat)[2] == 2
  assert embed.specialize(a, mat) is not embed.specialize(b, mat)
  with pytest.raises(ValueError, match="int32"):
    par.TokenBatch.from_ids([[2**45]])


@par.jit
def rev(view, mask):
  return par.reverse_complement_words(view, mask)


@par.jit
def similarity(a, b):
  return par.packed_tanimoto(a, b)


def test_reverse_complement_word_fast_path_edges_and_alphabet():
  rng = np.random.default_rng(75418)
  for dtype in (np.uint8, np.uint64):
    words = rng.integers(0, 2**64, 8, dtype=np.uint64).view(dtype)
    for order in ("lsb", "msb"):
      for offset, size in [(0, 128), (3, 75), (4, 60), (0, 0)]:
        view = par.BitPackedArray(words, size, 2, order=order, item_offset=offset)
        for xor in (2, 3):
          words_out = rev(view, xor)
          actual = par.BitPackedArray(words_out, size, 2).unpack()
          np.testing.assert_array_equal(actual, view.unpack()[::-1] ^ xor)
          if size % 32:
            assert int(words_out[-1]) >> (2 * (size % 32)) == 0


def test_mask_similarity_padding_and_empty_sets():
  x = np.array([255, 31, 192, 27], dtype=np.uint8)
  y = x[::-1].copy()
  for offset in (1, 2):
    a = par.BitPackedArray(x, 25, 1, item_offset=1)
    b = par.BitPackedArray(y, 25, 1, item_offset=offset)
    u, v = a.unpack(), b.unpack()
    assert similarity(a, b) == pytest.approx((u & v).sum() / (u | v).sum())
  empty = par.BitPackedArray(x, 0, 1)
  assert similarity(empty, empty) == 1.0


def test_packed_and_ragged_symbol_labels():
  @par.jit
  def all_hits(seq):
    return seq == "G"

  alphabet = par.Alphabet("ACGT")
  seq = alphabet.tag(par.BitPackedArray(np.array([0b11100100], dtype=np.uint8), 4, 2))
  assert eq_g(seq, 2)
  np.testing.assert_array_equal(all_hits(seq), [False, False, True, False])
  ragged = alphabet.tag(alphabet.encode(["G", "AG"]))
  hits = all_hits(ragged)
  np.testing.assert_array_equal(hits.values, [True, False, True])
  np.testing.assert_array_equal(hits.offsets, [0, 1, 3])


def test_packed_row_boundaries_and_invalid_inputs():
  @par.jit
  def get(rows, i, j):
    return rows.get(i, j)

  a = par.BitPackedArray(np.array([0b11100100], dtype=np.uint8), 4, 2)
  rows = par.PackedRows(a, np.array([0, 1, 1, 4]))
  assert get(rows, -1, -1) == 3
  with pytest.raises(IndexError):
    get(rows, 1, 0)
  with pytest.raises(ValueError):
    par.BitPackedArray(a.words, 5, 2)
  with pytest.raises(ValueError):
    par.PackedRows(a, np.array([0, 5, 4]))


def test_multi_axis_ragged_scalar_index():
  @par.jit
  def read_byte(rows, i, j):
    return rows[i, j]

  assert read_byte(["ab", "XYZ"], 1, -1) == ord("Z")
  assert read_byte(["ab", "XY"], 0, 1) == ord("b")
