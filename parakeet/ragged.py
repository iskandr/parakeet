"""First-class CSR ragged arrays (``values`` + ``offsets``) for variable-length data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from .syntax.records import record_type

if TYPE_CHECKING:
  from .lib.ragged_lib import grouped_matmul, ragged_matmul


def _leading_len(v: Any) -> int:
  if isinstance(v, RaggedArray):
    return len(v)
  if isinstance(v, np.ndarray):
    return int(v.shape[0])
  if getattr(type(v), "__parakeet_device_array__", False):
    return int(v._host.shape[0])
  if rec := record_type(v):
    vals = rec.values(v)
    return _leading_len(vals[0]) if vals else 0
  return len(v)


def _slice_leading(v: Any, start: int, stop: int):
  stop = max(start, stop)
  if isinstance(v, RaggedArray):
    off = v.offsets.numpy() if getattr(type(v.offsets), "__parakeet_device_array__", False) else np.asarray(v.offsets)
    sub_off = np.asarray(off[start : stop + 1])
    base = int(sub_off[0])
    end = int(sub_off[-1])
    return RaggedArray(_slice_leading(v.values, base, end), sub_off - sub_off.dtype.type(base), v.arrow_format)
  if isinstance(v, np.ndarray):
    return v[start:stop]
  if getattr(type(v), "__parakeet_device_array__", False):
    return v.numpy()[start:stop]
  if hasattr(v, "__parakeet_slice_leading__"):
    return v.__parakeet_slice_leading__(start, stop)
  if rec := record_type(v):
    return rec.build(_slice_leading(x, start, stop) for x in rec.values(v))
  return v[start:stop]


def _empty_like_leading(v: Any):
  if isinstance(v, RaggedArray):
    return RaggedArray(_empty_like_leading(v.values), np.zeros(1, dtype=np.int64), v.arrow_format)
  if isinstance(v, np.ndarray):
    return np.empty((0, *v.shape[1:]), dtype=v.dtype)
  if getattr(type(v), "__parakeet_device_array__", False):
    arr = v.numpy()
    return np.empty((0, *arr.shape[1:]), dtype=arr.dtype)
  if hasattr(v, "__parakeet_slice_leading__"):
    return v.__parakeet_slice_leading__(0, 0)
  if rec := record_type(v):
    return rec.build(_empty_like_leading(x) for x in rec.values(v))
  arr = np.asarray(v)
  return np.empty((0, *arr.shape[1:]), dtype=arr.dtype)


def _take_leading(v: Any, indices: np.ndarray):
  """Gather elements along axis 0 of a dense, ragged, masked, encoded, or record container."""
  if isinstance(v, RaggedArray):
    return _select_rows(v, indices)
  if isinstance(v, np.ndarray):
    return v[indices]
  if getattr(type(v), "__parakeet_device_array__", False):
    return v.numpy()[indices]
  if hasattr(v, "__parakeet_take_leading__"):
    return v.__parakeet_take_leading__(indices)
  if rec := record_type(v):
    return rec.build(_take_leading(x, indices) for x in rec.values(v))
  return np.asarray(v)[indices]


def _concat_leading(parts: list[Any], template: Any):
  if not parts:
    return _empty_like_leading(template)
  if isinstance(template, RaggedArray):
    new_values = _concat_leading([p.values for p in parts], template.values)
    off_chunks = [np.zeros(1, dtype=np.int64)]
    total = 0
    for p in parts:
      poff = (
        p.offsets.numpy()
        if getattr(type(p.offsets), "__parakeet_device_array__", False)
        else np.asarray(p.offsets, dtype=np.int64)
      )
      base = int(poff[0])
      if len(poff) > 1:
        off_chunks.append((poff[1:] - base) + total)
        total += int(poff[-1]) - base
    return RaggedArray(new_values, np.concatenate(off_chunks, axis=0), template.arrow_format)
  if rec := record_type(template):
    n_fields = len(rec.values(template))
    per_field = [[rec.values(p)[k] for p in parts] for k in range(n_fields)]
    return rec.build(_concat_leading(col, tmpl) for col, tmpl in zip(per_field, rec.values(template), strict=True))
  arrays = [p.numpy() if getattr(type(p), "__parakeet_device_array__", False) else np.asarray(p) for p in parts]
  return np.concatenate(arrays, axis=0)


def _select_rows(ragged: RaggedArray, indices: list[int] | np.ndarray) -> RaggedArray:
  off = (
    ragged.offsets.numpy()
    if getattr(type(ragged.offsets), "__parakeet_device_array__", False)
    else np.asarray(ragged.offsets)
  )
  n = len(off) - 1
  idx_arr = np.asarray(indices, dtype=np.int64)
  if len(idx_arr) == 0:
    return RaggedArray(_empty_like_leading(ragged.values), np.zeros(1, dtype=np.int64), ragged.arrow_format)
  norm = np.where(idx_arr < 0, idx_arr + n, idx_arr)
  bad = (norm < 0) | (norm >= n)
  if np.any(bad):
    first_bad = int(idx_arr[int(np.nonzero(bad)[0][0])])
    raise IndexError(f"RaggedArray index {first_bad} out of range for {n} segments")
  starts = off[norm].astype(np.int64, copy=False)
  stops = off[norm + 1].astype(np.int64, copy=False)
  lens = stops - starts
  new_off = np.zeros(len(norm) + 1, dtype=np.int64)
  np.cumsum(lens, out=new_off[1:])
  total = int(new_off[-1])
  if total == 0:
    return RaggedArray(_empty_like_leading(ragged.values), new_off, ragged.arrow_format)
  seg_ids = np.repeat(np.arange(len(norm), dtype=np.int64), lens)
  inner_idx = np.arange(total, dtype=np.int64) + (starts - new_off[:-1])[seg_ids]
  return RaggedArray(_take_leading(ragged.values, inner_idx), new_off, ragged.arrow_format)


@dataclass(frozen=True)
class RaggedArray:
  """Immutable variable-length sequence container in CSR layout.

  ``values`` holds all elements concatenated along axis 0 (an ``np.ndarray``,
  :class:`~parakeet.DeviceArray`, nested :class:`RaggedArray`, or a frozen
  record/``NamedTuple`` of arrays sharing the same leading length).
  ``offsets`` is a 1D integer array of length ``num_segments + 1`` with
  ``offsets[0] == 0`` and ``offsets[i] <= offsets[i + 1]``.
  """

  values: Any
  offsets: Any
  arrow_format: str = field(default="", repr=False, compare=False)

  @classmethod
  def from_sequences(cls, sequences, dtype=None) -> RaggedArray:
    """Pack a Python iterable of variable-length sequences into a :class:`RaggedArray`."""
    seqs = list(sequences)
    offsets = np.zeros(len(seqs) + 1, dtype=np.int64)
    if not seqs:
      dt = np.float32 if dtype is None else np.dtype(dtype)
      return cls(np.empty((0,), dtype=dt), offsets)
    if all(isinstance(s, RaggedArray) for s in seqs):
      for i, s in enumerate(seqs):
        offsets[i + 1] = offsets[i] + len(s)
      return cls(_concat_leading(seqs, seqs[0]), offsets)
    arrays = [np.asarray(s, dtype=dtype) for s in seqs]
    non_empty = [a for a in arrays if a.shape[0] > 0]
    if non_empty:
      dt = np.result_type(*(a.dtype for a in non_empty)) if dtype is None else np.dtype(dtype)
      trailing = non_empty[0].shape[1:]
      norm = [a.astype(dt, copy=False) if a.shape[0] > 0 else np.empty((0, *trailing), dtype=dt) for a in arrays]
      values = np.concatenate(norm, axis=0)
    else:
      dt = arrays[0].dtype if dtype is None else np.dtype(dtype)
      trailing = arrays[0].shape[1:] if arrays[0].ndim > 1 else ()
      values = np.empty((0, *trailing), dtype=dt)
    for i, a in enumerate(arrays):
      offsets[i + 1] = offsets[i] + a.shape[0]
    return cls(values, offsets)

  @classmethod
  def from_lengths(cls, values, lengths) -> RaggedArray:
    """Build a :class:`RaggedArray` from flat ``values`` and per-segment ``lengths``."""
    lens = np.asarray(lengths, dtype=np.int64)
    if lens.ndim != 1:
      raise ValueError(f"lengths must be 1D, got shape {lens.shape}")
    if np.any(lens < 0):
      raise ValueError("lengths must be non-negative")
    offsets = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    if int(offsets[-1]) > _leading_len(values):
      raise ValueError(f"sum of lengths ({int(offsets[-1])}) exceeds len(values) ({_leading_len(values)})")
    return cls(values, offsets)

  @property
  def num_segments(self) -> int:
    off = self.offsets._host if getattr(type(self.offsets), "__parakeet_device_array__", False) else self.offsets
    return max(0, int(off.shape[0]) - 1)

  @property
  def lengths(self) -> np.ndarray:
    off = (
      self.offsets.numpy()
      if getattr(type(self.offsets), "__parakeet_device_array__", False)
      else np.asarray(self.offsets)
    )
    return off[1:] - off[:-1]

  def __len__(self) -> int:
    return self.num_segments

  def __getitem__(self, idx):
    if isinstance(idx, tuple):
      if not idx or not isinstance(idx[0], (int, np.integer)):
        raise IndexError("ragged multi-axis indexing requires a scalar row index")
      row = self[idx[0]]
      return row if len(idx) == 1 else row[idx[1] if len(idx) == 2 else idx[1:]]
    off = (
      self.offsets.numpy()
      if getattr(type(self.offsets), "__parakeet_device_array__", False)
      else np.asarray(self.offsets)
    )
    n = len(off) - 1
    if isinstance(idx, slice):
      start, stop, step = idx.indices(n)
      if step != 1:
        raise ValueError("RaggedArray slicing only supports step == 1")
      stop = max(start, stop)
      sub_off = np.asarray(off[start : stop + 1])
      base = int(sub_off[0])
      end = int(sub_off[-1])
      return RaggedArray(_slice_leading(self.values, base, end), sub_off - sub_off.dtype.type(base), self.arrow_format)
    if isinstance(idx, np.ndarray) and idx.dtype == np.bool_:
      if idx.ndim != 1 or len(idx) != n:
        raise IndexError(f"boolean mask shape {idx.shape} does not match RaggedArray length {n}")
      return _select_rows(self, [i for i in range(n) if idx[i]])
    if isinstance(idx, (np.ndarray, list, tuple)):
      if isinstance(idx, (list, tuple)) and len(idx) == 0:
        return _select_rows(self, [])
      arr_idx = np.asarray(idx)
      if arr_idx.ndim == 1 and arr_idx.dtype == np.bool_:
        if len(arr_idx) != n:
          raise IndexError(f"boolean mask shape {arr_idx.shape} does not match RaggedArray length {n}")
        return _select_rows(self, [i for i in range(n) if arr_idx[i]])
      if arr_idx.ndim == 1 and arr_idx.dtype.kind in "iu":
        return _select_rows(self, [int(k) for k in arr_idx])
    i = int(idx)
    if i < 0:
      i += n
    if not 0 <= i < n:
      raise IndexError(f"RaggedArray index {idx} out of range for {n} segments")
    return _slice_leading(self.values, int(off[i]), int(off[i + 1]))

  def __iter__(self):
    for i in range(len(self)):
      yield self[i]

  def to_padded(self, fill=0, *, return_mask: bool = False):
    """Materialize a dense padded array of shape ``(num_segments, max_len, *trailing)``."""
    vals = (
      self.values.numpy() if getattr(type(self.values), "__parakeet_device_array__", False) else np.asarray(self.values)
    )
    off = (
      self.offsets.numpy()
      if getattr(type(self.offsets), "__parakeet_device_array__", False)
      else np.asarray(self.offsets)
    )
    n = len(off) - 1
    lens = off[1:] - off[:-1] if n > 0 else np.zeros(0, dtype=np.int64)
    max_len = int(lens.max()) if n > 0 else 0
    out = np.full((n, max_len, *vals.shape[1:]), fill, dtype=vals.dtype)
    mask = np.zeros((n, max_len), dtype=bool)
    for i in range(n):
      s, e = int(off[i]), int(off[i + 1])
      L = e - s
      if L > 0:
        out[i, :L] = vals[s:e]
        mask[i, :L] = True
    return (out, mask) if return_mask else out

  def __arrow_c_array__(self, requested_schema=None):
    """Export this :class:`RaggedArray` zero-copy via the Arrow PyCapsule Interface.

    ``uint8`` payloads export as ``LargeBinary`` (``Z``) / ``Binary`` (``z``);
    numeric payloads export as ``LargeList`` (``+L``) / ``List`` (``+l``).
    """
    from .arrow import to_arrow

    return to_arrow(self, requested_schema=requested_schema)

  @classmethod
  def from_arrow(cls, obj) -> RaggedArray:
    """Import a non-null Arrow Binary/Utf8/List array zero-copy as a :class:`RaggedArray`."""
    from .arrow import MaskedArray, from_arrow

    res = from_arrow(obj)
    if isinstance(res, MaskedArray):
      raise ValueError(
        "Arrow array contains nulls; use parakeet.from_arrow() to import as MaskedArray(RaggedArray, valid)"
      )
    if isinstance(res, RaggedArray):
      return res
    raise TypeError(f"Arrow array did not produce a RaggedArray (got {type(res).__name__})")


__all__ = ["RaggedArray", "grouped_matmul", "ragged_matmul"]


def __getattr__(name: str):
  if name in ("grouped_matmul", "ragged_matmul"):
    from .lib import ragged_lib

    obj = getattr(ragged_lib, name)
    globals()[name] = obj
    return obj
  raise AttributeError(f"module 'parakeet.ragged' has no attribute {name!r}")
