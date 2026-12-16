"""Integer codes with an explicit domain and optional row validity."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .ragged import RaggedArray


def _ragged_matches(domain, label):
  if isinstance(label, str):
    label = label.encode("utf-8")
  result = np.zeros(len(domain.offsets) - 1, dtype=np.bool_)
  for i in range(len(result)):
    start, end = domain.offsets[i], domain.offsets[i + 1]
    if end - start == len(label):
      match = True
      for j in range(len(label)):
        if domain.values[start + j] != label[j]:
          match = False
      result[i] = match
  return result


def _static_matches(codes, domain, label):
  hits = np.zeros(codes.shape, dtype=np.bool_)
  for i, symbol in enumerate(domain):
    if symbol == label:
      hits = hits | (codes == i)
  return hits


def _ragged_in_ragged(lhs, rhs):
  n = len(lhs.offsets) - 1
  m = len(rhs.offsets) - 1
  result = np.zeros(n, dtype=np.bool_)
  for i in range(n):
    ls, le = lhs.offsets[i], lhs.offsets[i + 1]
    llen = le - ls
    found = False
    for k in range(m):
      rs, re = rhs.offsets[k], rhs.offsets[k + 1]
      if re - rs == llen:
        eq = True
        for j in range(llen):
          if lhs.values[ls + j] != rhs.values[rs + j]:
            eq = False
        if eq:
          found = True
    result[i] = found
  return result


def _encoded_in_ragged(col, rhs):
  if col.value_format in ("z", "Z"):
    return np.zeros(col.codes.shape, dtype=np.bool_)
  if isinstance(col.domain, tuple):
    hits = np.zeros(col.codes.shape, dtype=np.bool_)
    for i, symbol in enumerate(col.domain):
      if np.any(_ragged_matches(rhs, symbol)):
        hits = hits | (col.codes == i)
  elif isinstance(col.domain, RaggedArray):
    matches = _ragged_in_ragged(col.domain, rhs)
    if len(matches) == 0:
      return np.zeros(col.codes.shape, dtype=np.bool_)
    index = col.codes if col.valid is None else np.where(col.valid, col.codes, 0)
    hits = matches[index]
  else:
    return np.zeros(col.codes.shape, dtype=np.bool_)
  return hits if col.valid is None else hits & col.valid


@dataclass(frozen=True, eq=False)
class EncodedArray:
  """A dictionary column. String tuples are static, array dictionaries are runtime inputs."""

  __parakeet_record__ = True

  codes: Any
  domain: Any
  valid: Any = None
  value_format: str = ""
  ordered: bool = False

  def __len__(self):
    return len(self.codes)

  def __eq__(self, label):
    if self.value_format in ("z", "Z") and isinstance(label, str):
      return np.zeros(self.codes.shape, dtype=np.bool_)
    if isinstance(self.domain, tuple):
      hits = _static_matches(self.codes, self.domain, label)
    else:
      matches = _ragged_matches(self.domain, label) if isinstance(self.domain, RaggedArray) else self.domain == label
      if len(matches) == 0:
        return np.zeros(self.codes.shape, dtype=np.bool_)
      index = self.codes if self.valid is None else np.where(self.valid, self.codes, 0)
      hits = matches[index]
    return hits if self.valid is None else hits & self.valid

  def __ne__(self, label):
    return np.logical_not(self == label)

  def __getitem__(self, index):
    if isinstance(index, slice) or isinstance(index, np.ndarray):
      valid = None if self.valid is None else self.valid[index]
      return EncodedArray(self.codes[index], self.domain, valid, self.value_format, self.ordered)
    if self.valid is not None and not self.valid[index]:
      return None
    return self.domain[self.codes[index]]

  def __parakeet_slice_leading__(self, start: int, stop: int):
    return self[slice(start, stop)]

  def isna(self):
    return np.zeros(self.codes.shape, dtype=np.bool_) if self.valid is None else np.logical_not(self.valid)

  def with_category(self, label):
    """Extend a host dictionary before compilation. Existing codes keep their meaning."""
    domain = self.domain
    if isinstance(domain, tuple):
      if not isinstance(label, str):
        raise TypeError("static string categories require text")
      if label in domain:
        return self
      updated = (*domain, label)
    elif isinstance(domain, RaggedArray):
      text = self.value_format in ("u", "U")
      if not isinstance(label, str if text else bytes):
        raise TypeError("category type must match the string dictionary")
      if np.any(_ragged_matches(domain, label)):
        return self
      addition = np.frombuffer(label.encode("utf8") if text else label, dtype=np.uint8)
      vals = np.concatenate((domain.values, addition))
      updated = RaggedArray(vals, np.append(domain.offsets.astype(np.int64), np.int64(len(vals))))
    else:
      if np.any(domain == label):
        return self
      value = np.asarray([label], dtype=domain.dtype)
      if value[0].item() != label:
        raise ValueError("new category cannot be represented by the dictionary dtype")
      updated = np.concatenate((domain, value))
    codes = self.codes
    if len(domain) > np.iinfo(codes.dtype).max:
      codes = codes.astype(np.promote_types(codes.dtype, np.min_scalar_type(len(domain))))
    return EncodedArray(codes, updated, self.valid, self.value_format, self.ordered)

  def fillna(self, label):
    """Replace missing codes with the code of an existing dictionary label."""
    if self.value_format in ("z", "Z") and isinstance(label, str):
      raise TypeError("cannot fill a binary dictionary with a text category")
    if self.value_format in ("u", "U") and isinstance(label, bytes):
      raise TypeError("cannot fill a text dictionary with a binary category")
    if isinstance(self.domain, tuple):
      found = -1
      for i, symbol in enumerate(self.domain):
        if symbol == label:
          found = i
    else:
      matches = _ragged_matches(self.domain, label) if isinstance(self.domain, RaggedArray) else self.domain == label
      found = -1
      for i in range(len(matches)):
        if matches[i]:
          found = i
    if found < 0:
      raise TypeError("cannot fill a categorical column with a new category")
    if self.valid is None:
      return self
    filled = np.where(self.valid, self.codes, found).astype(self.codes.dtype)
    return EncodedArray(filled, self.domain, None, self.value_format, self.ordered)

  def static_strings(self):
    """Specialize on the UTF-8 dictionary and keep the original index buffers."""
    if self.value_format not in ("u", "U"):
      raise TypeError("static_strings requires a UTF-8 dictionary")
    domain = self.domain
    if not isinstance(domain, tuple):
      domain = tuple(bytes(domain[i]).decode("utf-8") for i in range(len(domain)))
    return EncodedArray(self.codes, domain, self.valid, self.value_format, self.ordered)

  def __arrow_c_array__(self, requested_schema=None):
    from .arrow import to_arrow

    return to_arrow(self, requested_schema=requested_schema)


@dataclass(frozen=True, eq=False)
class EncodedSymbol:
  """A scalar index into a static label domain."""

  __parakeet_record__ = True
  code: Any
  domain: tuple

  def __eq__(self, label):
    found = False
    for i, symbol in enumerate(self.domain):
      if symbol == label:
        found = found or self.code == i
    return found

  def __ne__(self, label):
    return not (self == label)

  def decode(self):
    return self.domain[int(self.code)]


@dataclass(frozen=True, eq=False)
class SymbolArray(EncodedArray):
  """Non-null integer codes whose ordered labels participate in specialization."""

  __parakeet_record__ = True

  def __getitem__(self, index):
    if isinstance(self.codes, RaggedArray):
      return SymbolArray(self.codes[index], self.domain, None, self.value_format, self.ordered)
    return EncodedSymbol(self.codes[index], self.domain)

  def __eq__(self, label):
    if isinstance(self.codes, RaggedArray):
      return RaggedArray(_static_matches(self.codes.values, self.domain, label), self.codes.offsets)
    return _static_matches(self.codes, self.domain, label)


def from_biotite_sequence(sequence):
  """View a Biotite letter sequence using its public code array and ordered alphabet."""
  symbols = tuple(sequence.get_alphabet().get_symbols())
  if not all(isinstance(s, str) for s in symbols):
    raise TypeError("only string labels can form a static symbol domain")
  return SymbolArray(sequence.code, symbols, None, "u")


@dataclass(frozen=True)
class TokenBatch:
  """Integer token IDs in dense or packed rows, with statically named special IDs."""

  __parakeet_record__ = True
  codes: Any
  special_tokens: dict
  domain: Any = None

  @classmethod
  def from_packed(cls, ids, cu_seqlens, *, special_tokens=None, domain=None):
    """View an integer token buffer and explicit cumulative row boundaries."""
    from .sequence_inputs import partition

    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.dtype.kind not in "iu":
      raise TypeError("packed token IDs must be a one-dimensional integer buffer")
    return cls.from_ids(RaggedArray(ids, partition(cu_seqlens, len(ids))), special_tokens=special_tokens, domain=domain)

  @classmethod
  def from_ids(cls, rows, *, special_tokens=None, domain=None):
    """Import dense integer IDs, a RaggedArray, or variable-length tokenizer lists."""
    from operator import index

    from .ndtypes import StaticInt

    def check(values):
      if not np.issubdtype(values.dtype, np.integer) or values.ndim not in (1, 2):
        raise TypeError("token IDs must be one- or two-dimensional integer arrays")
      return values

    if isinstance(rows, RaggedArray):
      check(rows.values)
      if rows.values.ndim != 1:
        raise ValueError("packed token values must be one-dimensional")
      codes = rows
    elif isinstance(rows, np.ndarray):
      codes = check(rows)
    else:
      arrays = []
      bounds = np.iinfo(np.int32)
      for row in rows:
        if type(row).__module__.partition(".")[0] == "tokenizers" and type(row).__name__ == "Encoding":
          row = row.ids
        arr = np.asarray(row)
        if arr.ndim != 1 or (arr.size and arr.dtype.kind not in "iu"):
          raise TypeError("each tokenizer row must be a sequence of integers")
        if arr.size and (arr.min() < bounds.min or arr.max() > bounds.max):
          raise ValueError("token ID outside int32 range")
        arrays.append(arr)
      codes = RaggedArray.from_sequences(arrays, dtype=np.int32)
    specials = {k: StaticInt(index(v)) for k, v in sorted((special_tokens or {}).items())}
    if not all(isinstance(name, str) for name in specials):
      raise TypeError("special-token names must be strings")
    return cls(codes, specials, domain)


def rolling_symbol_ids(sequence, k):
  """Encode each length-k window into a uint64 using the static symbol domain."""
  size = len(sequence.domain)
  if size == 0:
    raise ValueError("rolling windows require a nonempty static domain")
  width = 1
  while (1 << width) < size:
    width += 1
  if k < 1 or k > 64 // width:
    raise ValueError("window does not fit in uint64")
  mask = (~np.uint64(0)) >> np.uint64(64 - width * k)
  n = len(sequence.codes)
  result = np.empty(max(0, n - k + 1), dtype=np.uint64)
  acc = np.uint64(0)
  for i in range(n):
    code = sequence.codes[i]
    if code < 0 or code >= size:
      raise ValueError("symbol code outside its domain")
    acc = ((acc << np.uint64(width)) | np.uint64(code)) & mask
    if i >= k - 1:
      result[i - k + 1] = acc
  return result
