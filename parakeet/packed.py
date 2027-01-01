"""Logical views of sub-byte codes over unsigned integer storage."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .ndtypes import StaticInt


@dataclass(frozen=True, init=False, eq=False)
class BitPackedArray:
  """Unsigned 1-, 2- or 4-bit items, with the order specified within each word.

  Pass uint8 words for on-disk byte-oriented formats. An item offset can start
  partway through a word. Padding before and after the view is never a logical item.
  """

  __parakeet_record__ = True

  words: np.ndarray
  n_items: int
  item_offset: int
  bit_width: int
  order: str

  def __init__(self, words, n_items, bit_width, *, order="lsb", item_offset=0):
    words = np.asarray(words)
    width, size, offset = index(bit_width), index(n_items), index(item_offset)
    if words.ndim != 1 or words.dtype.kind != "u" or not words.dtype.isnative:
      raise TypeError("packed storage must be a one-dimensional native unsigned integer array")
    if width not in (1, 2, 4) or order not in ("msb", "lsb"):
      raise ValueError("packed layout requires a width of 1, 2 or 4 and msb or lsb order")
    if min(size, offset) < 0 or offset + size > words.size * (words.itemsize * 8 // width):
      raise ValueError("packed view exceeds its storage")
    object.__setattr__(self, "words", words)
    object.__setattr__(self, "n_items", size)
    object.__setattr__(self, "item_offset", offset)
    object.__setattr__(self, "bit_width", StaticInt(width))
    object.__setattr__(self, "order", order)

  def __len__(self):
    return self.n_items

  def _get_scalar(self, i):
    idx = np.int64(i)
    if idx < 0:
      idx += self.n_items
    if idx < 0 or idx >= self.n_items:
      raise IndexError("packed index out of range")
    return self._read(idx + self.item_offset)

  def __getitem__(self, i):
    if isinstance(i, slice):
      n = self.n_items
      step = 1 if i.step is None else np.int64(i.step)
      if step == 0:
        raise ValueError("slice step cannot be zero")
      if step > 0:
        start = np.int64(0) if i.start is None else np.int64(i.start)
        stop = np.int64(n) if i.stop is None else np.int64(i.stop)
        if start < 0:
          start += n
        if stop < 0:
          stop += n
        if start < 0:
          start = np.int64(0)
        elif start > n:
          start = np.int64(n)
        if stop < 0:
          stop = np.int64(0)
        elif stop > n:
          stop = np.int64(n)
        if step == 1:
          return BitPackedArray(
            words=self.words,
            n_items=max(stop - start, np.int64(0)),
            bit_width=self.bit_width,
            order=self.order,
            item_offset=self.item_offset + start,
          )
        count = (stop - start + step - 1) // step if stop > start else np.int64(0)
      else:
        start = np.int64(n - 1) if i.start is None else np.int64(i.start)
        stop = np.int64(-1) if i.stop is None else np.int64(i.stop)
        if start < 0:
          start += n
        if i.stop is not None and stop < 0:
          stop += n
        if start < -1:
          start = np.int64(-1)
        elif start >= n:
          start = np.int64(n - 1)
        if stop < -1:
          stop = np.int64(-1)
        elif stop >= n:
          stop = np.int64(n - 1)
        count = (start - stop - step - 1) // (-step) if start > stop else np.int64(0)
      out = np.empty(count, dtype=np.uint8)
      for k in range(count):
        out[k] = self._read(start + k * step + self.item_offset)
      return out
    if np.ndim(i) > 0:
      idx = np.asarray(i)
      if idx.dtype == np.bool_:
        if idx.ndim != 1 or idx.shape[0] != self.n_items:
          raise IndexError("boolean mask shape does not match BitPackedArray length")
        pos = np.nonzero(idx)[0]
        out = np.empty(pos.shape[0], dtype=np.uint8)
        for k in range(pos.shape[0]):
          out[k] = self._read(pos[k] + self.item_offset)
        return out
      if idx.dtype.kind not in "iu":
        raise TypeError("packed indices must be integers or a boolean mask")
      flat = idx.reshape(-1)
      out = np.empty(flat.shape[0], dtype=np.uint8)
      for k in range(flat.shape[0]):
        out[k] = self._get_scalar(flat[k])
      return out.reshape(idx.shape)
    return self._get_scalar(i)

  def _read(self, pos):
    width = self.bit_width
    per_word = self.words.dtype.itemsize * 8 // width
    if per_word == 2:
      shift = 1
    elif per_word == 4:
      shift = 2
    elif per_word == 8:
      shift = 3
    elif per_word == 16:
      shift = 4
    elif per_word == 32:
      shift = 5
    else:
      shift = 6
    pos_u = np.uint64(pos)
    slot = pos_u & np.uint64(per_word - 1)
    if self.order == "msb":
      slot = np.uint64(per_word - 1) - slot
    word_idx = np.int64(pos_u >> np.uint64(shift))
    word = np.uint64(self.words[word_idx])
    return np.uint8((word >> (slot * np.uint64(width))) & np.uint64((1 << width) - 1))

  @property
  def shape(self):
    return (self.n_items,)

  def __eq__(self, code):
    result = np.empty(self.n_items, dtype=np.bool_)
    for i in range(self.n_items):
      result[i] = self._read(self.item_offset + i) == code
    return result

  def unpack(self):
    out = np.empty(self.n_items, dtype=np.uint8)
    for i in range(self.n_items):
      out[i] = self._read(i + self.item_offset)
    return out

  def window(self, start, stop):
    """Construct a host-side subview with Python slice bounds and the same storage."""
    a, b, _ = slice(start, stop).indices(len(self))
    return BitPackedArray(self.words, max(b - a, 0), self.bit_width, order=self.order, item_offset=self.item_offset + a)


def _mismatch_count(word, width):
  # Collapse each nonzero lane to its low bit before the hardware popcount.
  if width == 4:
    word = word | (word >> np.uint64(2))
  if width >= 2:
    word = word | (word >> np.uint64(1))
  lane_mask = ~np.uint64(0) // np.uint64((1 << width) - 1)
  return (word & lane_mask).bit_count()


def packed_hamming(a, b):
  """Count differing logical codes. Aligned interiors use whole-word popcount."""
  if len(a) != len(b):
    raise ValueError("packed Hamming inputs must have equal length")
  n = len(a)
  width = a.bit_width
  per_word = a.words.dtype.itemsize * 8 // width
  same = a.order == b.order and width == b.bit_width and a.words.dtype == b.words.dtype
  prefix = min(n, (-a.item_offset) % per_word)
  count = 0
  if same and a.item_offset % per_word == b.item_offset % per_word:
    for i in range(prefix):
      count += int(a._read(a.item_offset + i) != b._read(b.item_offset + i))
    words = (n - prefix) // per_word
    ai = (a.item_offset + prefix) // per_word
    bi = (b.item_offset + prefix) // per_word
    for j in range(words):
      count += _mismatch_count(np.uint64(a.words[ai + j] ^ b.words[bi + j]), width)
    start = prefix + words * per_word
  else:
    start = 0
  for i in range(start, n):
    count += int(a._read(a.item_offset + i) != b._read(b.item_offset + i))
  return count


def rolling_codes(view, k):
  """Pack consecutive k-item windows into unsigned 64-bit integers, earliest item high."""
  width = view.bit_width
  if k < 1 or k > 64 // width:
    raise ValueError("the window must occupy between one and 64 bits")
  n = max(len(view) - k + 1, 0)
  result = np.empty(n, dtype=np.uint64)
  mask = (~np.uint64(0)) >> np.uint64(64 - k * width)
  value = np.uint64(0)
  for i in range(len(view)):
    value = ((value << np.uint64(width)) | np.uint64(view._read(i + view.item_offset))) & mask
    if i >= k - 1:
      result[i - k + 1] = value
  return result


@dataclass(frozen=True)
class PackedRows:
  """A packed item stream and row boundaries in logical items, including empty rows."""

  __parakeet_record__ = True
  items: BitPackedArray
  offsets: np.ndarray

  def __post_init__(self):
    offsets = np.asarray(self.offsets)
    if offsets.ndim != 1 or offsets.dtype.kind not in "iu" or offsets.size == 0:
      raise ValueError("packed row offsets must be a nonempty integer vector")
    if offsets[0] != 0 or offsets[-1] != len(self.items) or np.any(offsets[:-1] > offsets[1:]):
      raise ValueError("packed row offsets must partition the logical items")
    object.__setattr__(self, "offsets", offsets)

  def __len__(self):
    return len(self.offsets) - 1

  def get(self, row, column):
    if row < 0:
      row += len(self)
    if row < 0 or row >= len(self):
      raise IndexError("packed row index out of bounds")
    start, stop = self.offsets[row], self.offsets[row + 1]
    if column < 0:
      column += stop - start
    if column < 0 or column >= stop - start:
      raise IndexError("packed column index out of bounds")
    return self.items[start + column]


def packed_tanimoto(a, b):
  """Intersection over union of bitsets. Two empty sets have similarity one."""
  if a.bit_width != 1 or b.bit_width != 1 or len(a) != len(b):
    raise ValueError("Tanimoto requires equal-length 1-bit views")
  size = a.words.dtype.itemsize * 8
  start = 0
  both, either = 0, 0
  if a.order == b.order and a.words.dtype == b.words.dtype and a.item_offset % size == b.item_offset % size:
    prefix = min(len(a), (-a.item_offset) % size)
    for i in range(prefix):
      x, y = a._read(a.item_offset + i), b._read(b.item_offset + i)
      both += int(x & y)
      either += int(x | y)
    n = (len(a) - prefix) // size
    ai, bi = (a.item_offset + prefix) // size, (b.item_offset + prefix) // size
    for j in range(n):
      x, y = a.words[ai + j], b.words[bi + j]
      both += (x & y).bit_count()
      either += (x | y).bit_count()
    start = prefix + n * size
  for i in range(start, len(a)):
    x, y = a._read(a.item_offset + i), b._read(b.item_offset + i)
    both += int(x & y)
    either += int(x | y)
  return 1.0 if either == 0 else both / either


def _reverse_pairs(x):
  """Reverse the 32 two-bit lanes of one uint64."""
  for mask, distance in (
    (0x3333333333333333, 2),
    (0x0F0F0F0F0F0F0F0F, 4),
    (0x00FF00FF00FF00FF, 8),
    (0x0000FFFF0000FFFF, 16),
    (0x00000000FFFFFFFF, 32),
  ):
    m, d = np.uint64(mask), np.uint64(distance)
    x = ((x & m) << d) | ((x >> d) & m)
  return x


def reverse_complement_words(view, xor_mask):
  """Reverse 2-bit codes into LSB-first uint64 words with the specified complement XOR.

  For ordered symbols ACGT the XOR mask is 3. For TCAG the mask is 2.
  """
  if view.bit_width != 2 or xor_mask < 0 or xor_mask > 3:
    raise ValueError("reverse complement requires 2-bit data and a 2-bit XOR mask")
  out = np.empty((len(view) + 31) // 32, dtype=np.uint64)
  per_word = view.words.dtype.itemsize * 4
  repeated = np.uint64(0x5555555555555555) * np.uint64(xor_mask)
  for block in range(len(out)):
    count = min(32, len(view) - block * 32)
    end = view.item_offset + len(view) - block * 32
    bits = np.uint64(0)
    if count == 32 and end % per_word == 0:
      for j in range(32 // per_word):
        part = np.uint64(view.words[end // per_word - 1 - j])
        if view.order == "lsb":
          part = _reverse_pairs(part) >> np.uint64(64 - 2 * per_word)
        bits = bits | (part << np.uint64(j * per_word * 2))
      out[block] = bits ^ repeated
    else:
      for k in range(count):
        code = np.uint64(view._read(end - 1 - k)) ^ np.uint64(xor_mask)
        bits = bits | (code << np.uint64(k * 2))
      out[block] = bits
  return out
