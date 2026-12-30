"""Zero-dependency Apache Arrow C Data / PyCapsule Interface and columnar primitives.

Implements the official Apache Arrow C Data Interface (``ArrowSchema``,
``ArrowArray``, ``ArrowArrayStream``) and PyCapsule Interface
(``__arrow_c_array__``, ``__arrow_c_stream__``) using Python's standard
:mod:`ctypes` and :mod:`numpy`, with **zero** required dependency on ``pyarrow``
or ``pandas``.

Every Arrow column maps directly onto Parakeet's existing compile-time data
structures with zero copy whenever layouts match:

* Fixed-width primitives (``bool``, ``int8..64``, ``uint8..64``, ``float32``,
  ``float64``) -> :class:`numpy.ndarray` view (or :class:`MaskedArray` when
  nulls are present).
* Variable-length binary / UTF-8 / list arrays (``z``, ``Z``, ``u``, ``U``,
  ``+l``, ``+L``) -> :class:`~parakeet.RaggedArray` (or :class:`MaskedArray`
  wrapping a ``RaggedArray``).
* ``StructArray`` (``+s``) / ``RecordBatch`` / ``Table`` / ``ArrowArrayStream``
  -> :class:`Table`, a compile-time record of named columns that dissolves into
  flat array leaves during elaboration with no library-specific IR.
"""

from __future__ import annotations

import ctypes
import queue
import threading
import weakref
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .encoded import EncodedArray
from .ragged import RaggedArray

# ---------------------------------------------------------------------------
# Arrow C Data Interface ABI structs (arrow.apache.org/docs/format/CDataInterface.html)
# ---------------------------------------------------------------------------


class ArrowSchema(ctypes.Structure):
  pass


_SCHEMA_RELEASE = ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowSchema))
ArrowSchema._fields_ = [
  ("format", ctypes.c_char_p),
  ("name", ctypes.c_char_p),
  ("metadata", ctypes.c_char_p),
  ("flags", ctypes.c_int64),
  ("n_children", ctypes.c_int64),
  ("children", ctypes.POINTER(ctypes.POINTER(ArrowSchema))),
  ("dictionary", ctypes.POINTER(ArrowSchema)),
  ("release", _SCHEMA_RELEASE),
  ("private_data", ctypes.c_void_p),
]


class ArrowArray(ctypes.Structure):
  pass


_ARRAY_RELEASE = ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArray))
ArrowArray._fields_ = [
  ("length", ctypes.c_int64),
  ("null_count", ctypes.c_int64),
  ("offset", ctypes.c_int64),
  ("n_buffers", ctypes.c_int64),
  ("n_children", ctypes.c_int64),
  ("buffers", ctypes.POINTER(ctypes.c_void_p)),
  ("children", ctypes.POINTER(ctypes.POINTER(ArrowArray))),
  ("dictionary", ctypes.POINTER(ArrowArray)),
  ("release", _ARRAY_RELEASE),
  ("private_data", ctypes.c_void_p),
]


class ArrowArrayStream(ctypes.Structure):
  pass


_STREAM_GET_SCHEMA = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ArrowArrayStream), ctypes.POINTER(ArrowSchema))
_STREAM_GET_NEXT = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ArrowArrayStream), ctypes.POINTER(ArrowArray))
_STREAM_GET_LAST_ERROR = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.POINTER(ArrowArrayStream))
_STREAM_RELEASE = ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArrayStream))
ArrowArrayStream._fields_ = [
  ("get_schema", _STREAM_GET_SCHEMA),
  ("get_next", _STREAM_GET_NEXT),
  ("get_last_error", _STREAM_GET_LAST_ERROR),
  ("release", _STREAM_RELEASE),
  ("private_data", ctypes.c_void_p),
]

# ---------------------------------------------------------------------------
# CPython PyCapsule C API bindings via PYFUNCTYPE (keeps GIL held, never
# mutates global ctypes.pythonapi attributes process-wide)
# ---------------------------------------------------------------------------


def _pyapi_addr(name: str) -> int:
  return int(ctypes.cast(getattr(ctypes.pythonapi, name), ctypes.c_void_p).value or 0)


_CAPSULE_DESTRUCTOR = ctypes.PYFUNCTYPE(None, ctypes.c_void_p)

_PyCapsule_New = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p)(
  _pyapi_addr("PyCapsule_New")
)
_PyCapsule_GetPointer = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p)(
  _pyapi_addr("PyCapsule_GetPointer")
)
_PyCapsule_IsValid = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.py_object, ctypes.c_char_p)(
  _pyapi_addr("PyCapsule_IsValid")
)
# Raw-pointer variants safe inside capsule destructors when refcnt == 0 (GIL held via PYFUNCTYPE).
_PyCapsule_IsValid_raw = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_char_p)(
  _pyapi_addr("PyCapsule_IsValid")
)
_PyCapsule_GetPointer_raw = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(
  _pyapi_addr("PyCapsule_GetPointer")
)

_SCHEMA_NAME = b"arrow_schema"
_ARRAY_NAME = b"arrow_array"
_STREAM_NAME = b"arrow_array_stream"

# Two separate, lock-protected lifetime tables:
# 1. _EXPORT_REGISTRY[token]: backing buffers & child structs kept alive until release() runs.
#    Keyed by integer token stored in private_data so value-moves (memmove) work per Arrow spec.
# 2. _CAPSULE_STRUCTS[addr]: the top-level ctypes struct whose address is stored in a PyCapsule.
#    Freed ONLY when the PyCapsule destructor runs, so consumers calling release() in-place
#    before dropping the capsule never cause a use-after-free in _destroy_*_capsule.
_EXPORT_LOCK = threading.Lock()
_EXPORT_REGISTRY: dict[int, Any] = {}
_CAPSULE_STRUCTS: dict[int, Any] = {}
_NEXT_EXPORT_ID = 1


def _alloc_export_token(state: dict[str, Any]) -> int:
  global _NEXT_EXPORT_ID
  with _EXPORT_LOCK:
    tok = _NEXT_EXPORT_ID
    _NEXT_EXPORT_ID += 1
    _EXPORT_REGISTRY[tok] = state
    return tok


@_SCHEMA_RELEASE
def _release_exported_schema(ptr) -> None:
  tok = int(ptr.contents.private_data or 0)
  with _EXPORT_LOCK:
    state = _EXPORT_REGISTRY.pop(tok, None) if tok else None
  if state is not None:
    for child in state.get("children", ()):
      if child.release:
        child.release(ctypes.byref(child))
  ptr.contents.release = ctypes.cast(0, _SCHEMA_RELEASE)


@_ARRAY_RELEASE
def _release_exported_array(ptr) -> None:
  tok = int(ptr.contents.private_data or 0)
  with _EXPORT_LOCK:
    state = _EXPORT_REGISTRY.pop(tok, None) if tok else None
  if state is not None:
    for child in state.get("children", ()):
      if child.release:
        child.release(ctypes.byref(child))
  ptr.contents.release = ctypes.cast(0, _ARRAY_RELEASE)


@_STREAM_RELEASE
def _release_exported_stream(ptr) -> None:
  tok = int(ptr.contents.private_data or 0)
  if tok:
    with _EXPORT_LOCK:
      _EXPORT_REGISTRY.pop(tok, None)
  ptr.contents.release = ctypes.cast(0, _STREAM_RELEASE)


@_CAPSULE_DESTRUCTOR
def _destroy_schema_capsule(cap_ptr: int) -> None:
  if _PyCapsule_IsValid_raw(cap_ptr, _SCHEMA_NAME):
    raw = _PyCapsule_GetPointer_raw(cap_ptr, _SCHEMA_NAME)
    if raw:
      s = ctypes.cast(raw, ctypes.POINTER(ArrowSchema))
      if s.contents.release:
        s.contents.release(s)
      with _EXPORT_LOCK:
        _CAPSULE_STRUCTS.pop(int(raw), None)


@_CAPSULE_DESTRUCTOR
def _destroy_array_capsule(cap_ptr: int) -> None:
  if _PyCapsule_IsValid_raw(cap_ptr, _ARRAY_NAME):
    raw = _PyCapsule_GetPointer_raw(cap_ptr, _ARRAY_NAME)
    if raw:
      a = ctypes.cast(raw, ctypes.POINTER(ArrowArray))
      if a.contents.release:
        a.contents.release(a)
      with _EXPORT_LOCK:
        _CAPSULE_STRUCTS.pop(int(raw), None)


@_CAPSULE_DESTRUCTOR
def _destroy_stream_capsule(cap_ptr: int) -> None:
  if _PyCapsule_IsValid_raw(cap_ptr, _STREAM_NAME):
    raw = _PyCapsule_GetPointer_raw(cap_ptr, _STREAM_NAME)
    if raw:
      st = ctypes.cast(raw, ctypes.POINTER(ArrowArrayStream))
      if st.contents.release:
        st.contents.release(st)
      with _EXPORT_LOCK:
        _CAPSULE_STRUCTS.pop(int(raw), None)


# ---------------------------------------------------------------------------
# Arrow format string <-> NumPy dtype mapping
# ---------------------------------------------------------------------------

ARROW_TO_DTYPE: dict[bytes, np.dtype] = {
  b"b": np.dtype(np.bool_),
  b"c": np.dtype(np.int8),
  b"C": np.dtype(np.uint8),
  b"s": np.dtype(np.int16),
  b"S": np.dtype(np.uint16),
  b"i": np.dtype(np.int32),
  b"I": np.dtype(np.uint32),
  b"l": np.dtype(np.int64),
  b"L": np.dtype(np.uint64),
  b"e": np.dtype(np.float16),
  b"f": np.dtype(np.float32),
  b"g": np.dtype(np.float64),
}

DTYPE_TO_ARROW: dict[np.dtype, bytes] = {
  np.dtype(np.bool_): b"b",
  np.dtype(np.int8): b"c",
  np.dtype(np.uint8): b"C",
  np.dtype(np.int16): b"s",
  np.dtype(np.uint16): b"S",
  np.dtype(np.int32): b"i",
  np.dtype(np.uint32): b"I",
  np.dtype(np.int64): b"l",
  np.dtype(np.uint64): b"L",
  np.dtype(np.float32): b"f",
  np.dtype(np.float64): b"g",
}

# Timezone-naive Arrow temporal formats -> (storage dtype, scale factor to int64 nanoseconds).
# Timezone-aware timestamps (e.g. b"tsn:UTC" or b"tsn:America/New_York") are intentionally
# rejected so local timezone / DST semantics are never silently dropped.
ARROW_TEMPORAL_NS: dict[bytes, tuple[np.dtype, int]] = {
  b"tsn:": (np.dtype(np.int64), 1),
  b"tsu:": (np.dtype(np.int64), 1_000),
  b"tsm:": (np.dtype(np.int64), 1_000_000),
  b"tss:": (np.dtype(np.int64), 1_000_000_000),
  b"tdD": (np.dtype(np.int32), 86_400_000_000_000),
  b"tdm": (np.dtype(np.int64), 1_000_000),
}

SUPPORTED_ARROW_FORMATS: tuple[str, ...] = (
  "b (bool)",
  "c/C (int8/uint8)",
  "s/S (int16/uint16)",
  "i/I (int32/uint32)",
  "l/L (int64/uint64)",
  "e (float16)",
  "f (float32)",
  "g (float64)",
  "tsn:/tsu:/tsm:/tss:/tdD/tdm (naive Timestamp / Date -> int64 nanoseconds)",
  "z/Z (Binary / LargeBinary -> RaggedArray[uint8])",
  "u/U (Utf8 / LargeUtf8 -> RaggedArray[uint8])",
  "+l/+L (List / LargeList -> RaggedArray)",
  "+s (Struct / RecordBatch / Table -> Table)",
  "Integer dictionary indices with numeric, UTF-8 or binary values -> EncodedArray",
)

UNSUPPORTED_ARROW_FORMATS: tuple[str, ...] = (
  "d:p,s[,w] (Decimal128 / Decimal256)",
  "ts*:<tz>/tt*/ti* (Timezone-aware Timestamp / Time / Interval)",
  "vu/vz (Utf8View / BinaryView)",
  "+w:n (FixedSizeList)",
  "+m (Map)",
  "+ud:/+us: (Dense / Sparse Unions)",
  "+r (Run-End Encoded)",
  "nullable +s (Struct with top-level null bitmap)",
)


# ---------------------------------------------------------------------------
# Bit-packed Arrow LSB validity / boolean bitmap helpers
# ---------------------------------------------------------------------------


def pack_validity_bitmap(valid: np.ndarray) -> np.ndarray:
  """Pack a 1D boolean validity array (``True`` = valid) into an Arrow LSB bitmap."""
  v = np.ascontiguousarray(valid, dtype=np.bool_)
  if v.ndim != 1:
    raise ValueError(f"validity mask must be 1D, got shape {v.shape}")
  return np.ascontiguousarray(np.packbits(v, bitorder="little"))


def unpack_validity_bitmap(bitmap_bytes: np.ndarray, length: int, offset: int = 0) -> np.ndarray:
  """Unpack an Arrow LSB-packed ``uint8`` bitmap slice ``[offset : offset + length]`` to ``bool``."""
  if length == 0:
    return np.empty(0, dtype=np.bool_)
  byte_off = offset // 8
  bit_off = offset % 8
  nbytes = (bit_off + length + 7) // 8
  bits = np.unpackbits(bitmap_bytes[byte_off : byte_off + nbytes], bitorder="little")
  sliced = bits[bit_off : bit_off + length]
  # unpackbits produces contiguous 0/1 uint8 bytes, so viewing as bool is zero-copy when aligned.
  if sliced.flags.c_contiguous:
    return sliced.view(np.bool_)
  return np.ascontiguousarray(sliced, dtype=np.bool_)


# ---------------------------------------------------------------------------
# Compile-time columnar types: MaskedArray & Table (plain array leaves)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MaskedArray:
  """Immutable nullable array (``data`` + boolean ``valid`` mask, ``True`` = valid).

  Generalizes Arrow validity bitmaps, NumPy masked arrays, and pandas nullable
  columns into one 2-field compile-time record. Inside ``@par.jit``, every
  operation lowers directly onto Parakeet's core primitives:

  * Elementwise arithmetic & comparisons -> ``IndexMap`` (propagating ``valid``)
  * ``sum`` / ``mean`` / ``min`` / ``max`` / ``count`` -> ``IndexReduce(where=valid)``
  * ``dropna`` / boolean indexing -> ``IndexFilter``
  * ``fillna`` -> ``np.where(valid, data, fill)`` (``IndexMap``)
  """

  __parakeet_record__ = True
  __array_ufunc__ = None

  data: Any
  valid: Any

  @classmethod
  def from_array(cls, data, valid=None) -> MaskedArray:
    arr = data if isinstance(data, RaggedArray) else np.asarray(data)
    if valid is None:
      n = len(arr)
      mask = np.ones(n, dtype=np.bool_)
    else:
      mask = np.ascontiguousarray(valid, dtype=np.bool_)
      if mask.ndim != 1 or len(mask) != len(arr):
        raise ValueError(f"valid mask length {mask.shape} does not match data length {len(arr)}")
    return cls(arr, mask)

  def __len__(self):
    return len(self.valid)

  def __bool__(self):
    raise ValueError("The truth value of a MaskedArray is ambiguous; use .any() or .all()")

  def isna(self):
    return np.logical_not(self.valid)

  def notna(self):
    return self.valid

  def fillna(self, value):
    return np.where(self.valid, self.data, value)

  def dropna(self):
    return self.data[self.valid]

  def count(self):
    return np.sum(self.valid.astype(np.int64))

  def sum(self):
    return np.sum(self.data[self.valid])

  def mean(self):
    n = np.sum(self.valid.astype(np.float64))
    s = np.sum(self.data[self.valid].astype(np.float64))
    return s / n

  def min(self):
    return np.min(self.data[self.valid])

  def max(self):
    return np.max(self.data[self.valid])

  def __getitem__(self, idx):
    if isinstance(idx, MaskedArray):
      keep = idx.data & idx.valid
      return MaskedArray(self.data[keep], self.valid[keep])
    return MaskedArray(self.data[idx], self.valid[idx])

  def __neg__(self):
    return MaskedArray(-self.data, self.valid)

  def __pos__(self):
    return MaskedArray(+self.data, self.valid)

  def __abs__(self):
    return MaskedArray(abs(self.data), self.valid)

  def __invert__(self):
    return MaskedArray(~self.data, self.valid)

  def __add__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data + other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data + other, self.valid)

  def __radd__(self, other):
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(other + self.data, self.valid)

  def __sub__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data - other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data - other, self.valid)

  def __rsub__(self, other):
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(other - self.data, self.valid)

  def __mul__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data * other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data * other, self.valid)

  def __rmul__(self, other):
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(other * self.data, self.valid)

  def __truediv__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data / other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data / other, self.valid)

  def __rtruediv__(self, other):
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(other / self.data, self.valid)

  def __floordiv__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data // other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data // other, self.valid)

  def __rfloordiv__(self, other):
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(other // self.data, self.valid)

  def __mod__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data % other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data % other, self.valid)

  def __rmod__(self, other):
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(other % self.data, self.valid)

  def __pow__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data**other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data**other, self.valid)

  def __rpow__(self, other):
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(other**self.data, self.valid)

  def __and__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data & other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data & other, self.valid)

  def __rand__(self, other):
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(other & self.data, self.valid)

  def __or__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data | other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data | other, self.valid)

  def __ror__(self, other):
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(other | self.data, self.valid)

  def __lt__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data < other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data < other, self.valid)

  def __le__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data <= other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data <= other, self.valid)

  def __gt__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data > other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data > other, self.valid)

  def __ge__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data >= other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data >= other, self.valid)

  def __eq__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data == other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data == other, self.valid)

  def __ne__(self, other):
    if isinstance(other, MaskedArray):
      return MaskedArray(self.data != other.data, self.valid & other.valid)
    if getattr(other, "__parakeet_record__", False):
      return NotImplemented
    return MaskedArray(self.data != other, self.valid)

  def __arrow_c_array__(self, requested_schema=None):
    return to_arrow(self, requested_schema=requested_schema)

  def __parakeet_slice_leading__(self, start: int, stop: int):
    from .ragged import _slice_leading

    return MaskedArray(_slice_leading(self.data, start, stop), self.valid[start:stop])

  def __parakeet_take_leading__(self, indices):
    from .ragged import _take_leading

    return MaskedArray(_take_leading(self.data, indices), self.valid[indices])


@dataclass(frozen=True)
class Table:
  """Immutable columnar table represented as a compile-time record of named columns.

  Columns may be dense :class:`numpy.ndarray`s, :class:`MaskedArray`s, or
  :class:`~parakeet.RaggedArray`s sharing the same leading row count. Inside
  ``@par.jit``, ``Table`` dissolves completely into its column leaves with zero
  Python object overhead.
  """

  __parakeet_record__ = True

  columns: dict[str, Any]
  nullable_columns: tuple[str, ...] = ()
  _num_rows: int = 0

  @property
  def column_names(self) -> tuple[str, ...]:
    return tuple(self.columns.keys())

  @property
  def num_columns(self) -> int:
    return len(self.columns)

  def __len__(self):
    vals = tuple(self.columns.values())
    return len(vals[0]) if len(vals) > 0 else self._num_rows

  def __contains__(self, name):
    return name in self.columns

  def __iter__(self):
    return iter(self.columns.keys())

  def __getitem__(self, key):
    if isinstance(key, str):
      return self.columns[key]
    return self.filter(key)

  def filter(self, mask):
    m = mask.data & mask.valid if isinstance(mask, MaskedArray) else mask
    if not self.columns:
      return Table({}, self.nullable_columns, int(np.sum(m)))
    return Table({k: v[m] for k, v in self.columns.items()}, self.nullable_columns)

  def take(self, indices):
    if not self.columns:
      return Table({}, self.nullable_columns, len(indices))
    return Table({k: v[indices] for k, v in self.columns.items()}, self.nullable_columns)

  def __parakeet_take_leading__(self, indices):
    return self.take(indices)

  def select(self, *names: str):
    nc = tuple(k for k in names if k in self.nullable_columns)
    cols = {k: self.columns[k] for k in names}
    return Table(cols, nc, 0 if cols else len(self))

  def drop(self, *names: str):
    nc = tuple(k for k in self.nullable_columns if k not in names)
    cols = {k: v for k, v in self.columns.items() if k not in names}
    return Table(cols, nc, 0 if cols else len(self))

  def rename(self, mapping: dict[str, str]):
    nc = tuple(mapping.get(k, k) for k in self.nullable_columns)
    cols = {mapping.get(k, k): v for k, v in self.columns.items()}
    return Table(cols, nc, 0 if cols else len(self))

  def with_column(self, name: str, col):
    nc = self.nullable_columns
    if isinstance(col, MaskedArray) and name not in nc:
      nc = (*nc, name)
    return Table({**self.columns, name: col}, nc)

  def __arrow_c_array__(self, requested_schema=None):
    return to_arrow(self, requested_schema=requested_schema)

  def __arrow_c_stream__(self, requested_schema=None):
    return to_arrow_stream(self, requested_schema=requested_schema)


# ---------------------------------------------------------------------------
# Zero-copy Arrow C Data Interface importer
# ---------------------------------------------------------------------------


class _ArrowOwner:
  """Owns an imported ``ArrowArray`` (and ``ArrowSchema``) until all views die."""

  __slots__ = ("_array", "_schema")

  def __init__(self, array: ArrowArray, schema: ArrowSchema | None = None):
    self._array = array
    self._schema = schema

  def __del__(self) -> None:
    arr = getattr(self, "_array", None)
    if arr is not None and arr.release:
      arr.release(ctypes.byref(arr))
    sch = getattr(self, "_schema", None)
    if sch is not None and sch.release:
      sch.release(ctypes.byref(sch))


class _RawBufferView:
  """Zero-copy NumPy ``__array_interface__`` view backed by an Arrow buffer."""

  __slots__ = ("__array_interface__", "_owner")

  def __init__(self, ptr: int, shape: tuple[int, ...], typestr: str, owner: object):
    self.__array_interface__ = {
      "shape": shape,
      "typestr": typestr,
      "data": (ptr, True),
      "version": 3,
    }
    self._owner = owner


def _zero_copy_1d(ptr: int, length: int, dtype: np.dtype, owner: object, offset_elems: int = 0) -> np.ndarray:
  if length == 0:
    return np.empty(0, dtype=dtype)
  if not ptr:
    raise ValueError(f"Arrow buffer pointer is NULL for non-empty array of length {length}")
  byte_ptr = int(ptr) + offset_elems * dtype.itemsize
  return np.asarray(_RawBufferView(byte_ptr, (length,), dtype.str, owner))


def _move_capsule_schema(cap) -> ArrowSchema:
  if not _PyCapsule_IsValid(cap, _SCHEMA_NAME):
    raise TypeError("expected a valid 'arrow_schema' PyCapsule")
  raw = _PyCapsule_GetPointer(cap, _SCHEMA_NAME)
  src = ctypes.cast(raw, ctypes.POINTER(ArrowSchema)).contents
  if not src.release:
    raise ValueError("cannot import already-consumed 'arrow_schema' PyCapsule")
  dst = ArrowSchema()
  ctypes.memmove(ctypes.byref(dst), ctypes.byref(src), ctypes.sizeof(ArrowSchema))
  # Per Arrow PyCapsule spec: mark consumed by clearing release (do NOT rename capsule).
  src.release = ctypes.cast(0, _SCHEMA_RELEASE)
  return dst


def _move_capsule_array(cap) -> ArrowArray:
  if not _PyCapsule_IsValid(cap, _ARRAY_NAME):
    raise TypeError("expected a valid 'arrow_array' PyCapsule")
  raw = _PyCapsule_GetPointer(cap, _ARRAY_NAME)
  src = ctypes.cast(raw, ctypes.POINTER(ArrowArray)).contents
  if not src.release:
    raise ValueError("cannot import already-consumed 'arrow_array' PyCapsule")
  dst = ArrowArray()
  ctypes.memmove(ctypes.byref(dst), ctypes.byref(src), ctypes.sizeof(ArrowArray))
  src.release = ctypes.cast(0, _ARRAY_RELEASE)
  return dst


def _extract_validity(arr: ArrowArray, owner: object) -> np.ndarray | None:
  if arr.n_buffers < 1:
    return None
  vptr = arr.buffers[0]
  if not vptr or arr.null_count == 0 or arr.length == 0:
    return None
  byte_off = int(arr.offset) // 8
  bit_off = int(arr.offset) % 8
  nbytes = (bit_off + int(arr.length) + 7) // 8
  raw_bytes = _zero_copy_1d(vptr, nbytes, np.dtype(np.uint8), owner, offset_elems=byte_off)
  valid = unpack_validity_bitmap(raw_bytes, int(arr.length), bit_off)
  if arr.null_count == -1 and bool(np.all(valid)):
    return None
  return valid


def _dictionary_schema(sch):
  fmt = sch.dictionary.contents.format
  if sch.format not in (b"c", b"C", b"s", b"S", b"i", b"I", b"l", b"L"):
    raise TypeError("Arrow dictionary indices must be integers")
  if fmt not in (*DTYPE_TO_ARROW.values(), b"u", b"U", b"z", b"Z") or sch.dictionary.contents.dictionary:
    raise NotImplementedError(f"unsupported Arrow dictionary value format {fmt!r}")
  index_schema = ArrowSchema.from_buffer_copy(sch)
  index_schema.dictionary = ctypes.POINTER(ArrowSchema)()
  return index_schema, fmt.decode("ascii")


def _empty_from_schema(sch: ArrowSchema) -> Any:
  """Construct an empty Parakeet value matching an ``ArrowSchema`` (e.g. for 0-batch streams)."""
  fmt = sch.format or b""
  if sch.dictionary:
    index_schema, value_format = _dictionary_schema(sch)
    return EncodedArray(
      _empty_from_schema(index_schema),
      _empty_from_schema(sch.dictionary.contents),
      None,
      value_format,
      bool(sch.flags & 1),
    )
  if fmt in ARROW_TO_DTYPE:
    dt = ARROW_TO_DTYPE[fmt]
    return np.empty(0, dtype=dt)
  if fmt in ARROW_TEMPORAL_NS:
    return np.empty(0, dtype=np.int64)
  if fmt in (b"z", b"Z", b"u", b"U"):
    off_dt = np.int64 if fmt in (b"Z", b"U") else np.int32
    return RaggedArray(np.empty(0, dtype=np.uint8), np.zeros(1, dtype=off_dt), fmt.decode("ascii"))
  if fmt in (b"+l", b"+L"):
    if sch.n_children != 1:
      raise ValueError(f"Arrow list schema ({fmt.decode()}) requires 1 child")
    off_dt = np.int64 if fmt == b"+L" else np.int32
    csch0 = sch.children[0].contents
    c_null = bool(csch0.flags & 2)
    afmt = fmt.decode("ascii") + ("?" if c_null else "")
    child_empty = _empty_from_schema(csch0)
    return RaggedArray(child_empty, np.zeros(1, dtype=off_dt), afmt)
  if fmt == b"+s":
    cols: dict[str, Any] = {}
    nullable_cols: list[str] = []
    for idx in range(int(sch.n_children)):
      csch = sch.children[idx].contents
      cname = csch.name.decode("utf-8") if csch.name is not None else f"col_{idx}"
      if cname in cols:
        raise ValueError(f"Arrow struct/table contains duplicate column name {cname!r}")
      cols[cname] = _empty_from_schema(csch)
      if bool(csch.flags & 2):
        nullable_cols.append(cname)
    return Table(cols, tuple(nullable_cols))
  raise NotImplementedError(
    f"Arrow format {fmt.decode(errors='replace')!r} is not supported in Parakeet; "
    f"supported formats: {', '.join(SUPPORTED_ARROW_FORMATS)}"
  )


def _check_dictionary_bounds(codes: np.ndarray, valid: np.ndarray | None, domain_len: int) -> None:
  if codes.size == 0:
    return
  cmin = int(codes.min())
  cmax = int(codes.max())
  if cmin >= 0 and cmax < domain_len:
    return
  if valid is None:
    raise ValueError("Arrow dictionary index out of bounds")
  if cmin < 0:
    oob = codes < 0
    oob &= valid
    if bool(oob.any()):
      raise ValueError("Arrow dictionary index out of bounds")
  if cmax >= domain_len:
    oob = codes >= domain_len
    oob &= valid
    if bool(oob.any()):
      raise ValueError("Arrow dictionary index out of bounds")


def _materialize_encoded_valid(col: EncodedArray) -> np.ndarray | None:
  if col.valid is not None:
    return col.valid
  if col.null_mode == "negative":
    valid = col.codes >= 0
    return None if bool(valid.all()) else valid
  return None


def _import_array_node(sch: ArrowSchema, arr: ArrowArray, owner: object) -> Any:
  fmt = sch.format or b""
  if sch.dictionary:
    if not arr.dictionary:
      raise ValueError("Arrow dictionary schema has no corresponding dictionary array")
    index_schema, value_format = _dictionary_schema(sch)
    indices = _import_array_node(index_schema, arr, owner)
    domain = _import_array_node(sch.dictionary.contents, arr.dictionary.contents, owner)
    if isinstance(domain, MaskedArray):
      raise NotImplementedError("nullable dictionary values require explicit decoding")
    codes, valid = (indices.data, indices.valid) if isinstance(indices, MaskedArray) else (indices, None)
    _check_dictionary_bounds(codes, valid, len(domain))
    return EncodedArray(codes, domain, valid, value_format, bool(sch.flags & 1))
  length = int(arr.length)
  offset = int(arr.offset)

  # 1. Fixed-width primitives
  if fmt in ARROW_TO_DTYPE:
    dt = ARROW_TO_DTYPE[fmt]
    if fmt == b"b":
      if arr.n_buffers < 2:
        raise ValueError("Arrow boolean array requires 2 buffers")
      if length == 0:
        data = np.empty(0, dtype=np.bool_)
      else:
        byte_off = offset // 8
        bit_off = offset % 8
        nbytes = (bit_off + length + 7) // 8
        raw_bytes = _zero_copy_1d(arr.buffers[1], nbytes, np.dtype(np.uint8), owner, offset_elems=byte_off)
        data = unpack_validity_bitmap(raw_bytes, length, bit_off)
    else:
      if arr.n_buffers < 2:
        raise ValueError(f"Arrow primitive array ({fmt.decode()}) requires 2 buffers")
      data = _zero_copy_1d(arr.buffers[1], length, dt, owner, offset_elems=offset)
    valid = _extract_validity(arr, owner)
    return MaskedArray(data, valid) if valid is not None else data

  # 1b. Naive timestamps & dates -> int64 nanoseconds (zero-copy for tsn:)
  if fmt in ARROW_TEMPORAL_NS:
    if arr.n_buffers < 2:
      raise ValueError(f"Arrow temporal array ({fmt.decode()}) requires 2 buffers")
    storage_dt, scale = ARROW_TEMPORAL_NS[fmt]
    raw_t = _zero_copy_1d(arr.buffers[1], length, storage_dt, owner, offset_elems=offset)
    valid = _extract_validity(arr, owner)
    if scale != 1 or storage_dt != np.dtype(np.int64):
      safe = np.where(valid, raw_t.astype(np.int64), np.int64(0)) if valid is not None else raw_t.astype(np.int64)
      if scale > 1 and safe.size > 0:
        i64 = np.iinfo(np.int64)
        lo_lim = -((-int(i64.min)) // scale)
        hi_lim = int(i64.max) // scale
        if bool(np.any((safe < lo_lim) | (safe > hi_lim))):
          raise OverflowError(
            f"Arrow temporal values ({fmt.decode()}) exceed int64 nanosecond range [{lo_lim}, {hi_lim}]"
          )
      data = np.ascontiguousarray(safe * np.int64(scale))
    else:
      data = raw_t
    return MaskedArray(data, valid) if valid is not None else data

  # 2. Variable-length Binary / Utf8 (32-bit or 64-bit offsets) -> RaggedArray[uint8]
  if fmt in (b"z", b"Z", b"u", b"U"):
    if arr.n_buffers < 3:
      raise ValueError(f"Arrow variable-length array ({fmt.decode()}) requires 3 buffers")
    off_dt = np.dtype(np.int64) if fmt in (b"Z", b"U") else np.dtype(np.int32)
    afmt = fmt.decode("ascii")
    if length == 0:
      return RaggedArray(np.empty(0, dtype=np.uint8), np.zeros(1, dtype=off_dt), afmt)
    offs = _zero_copy_1d(arr.buffers[1], length + 1, off_dt, owner, offset_elems=offset)
    base = int(offs[0])
    end = int(offs[-1])
    vals = _zero_copy_1d(arr.buffers[2], end - base, np.dtype(np.uint8), owner, offset_elems=base)
    if base != 0:
      offs = np.ascontiguousarray(offs - off_dt.type(base))
    rag = RaggedArray(vals, offs, afmt)
    valid = _extract_validity(arr, owner)
    return MaskedArray(rag, valid) if valid is not None else rag

  # 3. Variable-length List / LargeList -> RaggedArray
  if fmt in (b"+l", b"+L"):
    if arr.n_buffers < 2 or arr.n_children != 1 or sch.n_children != 1:
      raise ValueError(f"Arrow list array ({fmt.decode()}) requires 2 buffers and 1 child")
    off_dt = np.dtype(np.int64) if fmt == b"+L" else np.dtype(np.int32)
    csch0 = sch.children[0].contents
    c_null = bool(csch0.flags & 2)
    afmt = fmt.decode("ascii") + ("?" if c_null else "")
    if length == 0:
      child_empty = _empty_from_schema(csch0)
      return RaggedArray(child_empty, np.zeros(1, dtype=off_dt), afmt)
    offs = _zero_copy_1d(arr.buffers[1], length + 1, off_dt, owner, offset_elems=offset)
    child_val = _import_array_node(csch0, arr.children[0].contents, owner)
    base = int(offs[0])
    end = int(offs[-1])
    if base != 0 or end != len(child_val):
      child_val = child_val[base:end]
      offs = np.ascontiguousarray(offs - off_dt.type(base))
    rag = RaggedArray(child_val, offs, afmt)
    valid = _extract_validity(arr, owner)
    return MaskedArray(rag, valid) if valid is not None else rag

  # 4. Struct / RecordBatch -> Table
  if fmt == b"+s":
    if sch.n_children != arr.n_children:
      raise ValueError("Arrow struct schema/array child count mismatch")
    if int(arr.null_count) > 0 or _extract_validity(arr, owner) is not None:
      raise NotImplementedError(
        "nullable Arrow Struct arrays (with top-level nulls) are not yet supported; "
        "flatten or fill struct-level nulls first"
      )
    cols: dict[str, Any] = {}
    nullable_cols: list[str] = []
    for idx in range(int(sch.n_children)):
      csch = sch.children[idx].contents
      carr = arr.children[idx].contents
      cname = csch.name.decode("utf-8") if csch.name is not None else f"col_{idx}"
      if cname in cols:
        raise ValueError(f"Arrow struct/table contains duplicate column name {cname!r}")
      col = _import_array_node(csch, carr, owner)
      if offset != 0 or len(col) != length:
        col = col[offset : offset + length]
      cols[cname] = col
      if bool(csch.flags & 2):
        nullable_cols.append(cname)
    return Table(cols, tuple(nullable_cols), 0 if cols else length)

  raise NotImplementedError(
    f"Arrow format {fmt.decode(errors='replace')!r} is not supported in Parakeet; "
    f"supported formats: {', '.join(SUPPORTED_ARROW_FORMATS)}"
  )


def _concat_encoded(cols):
  first = cols[0]

  def dictionary_keys(col):
    if isinstance(col.domain, RaggedArray):
      return [bytes(col.domain[i]) for i in range(len(col.domain))]
    return [v.tobytes() for v in col.domain]

  domains = [dictionary_keys(c) for c in cols]
  if any(c.value_format != first.value_format or c.ordered != first.ordered for c in cols):
    raise ValueError("incompatible dictionary column schemas")
  valids = [_materialize_encoded_valid(c) for c in cols]
  valid = (
    None
    if all(v is None for v in valids)
    else np.concatenate([np.ones(len(c), dtype=np.bool_) if v is None else v for c, v in zip(cols, valids)])
  )
  if all(d == domains[0] for d in domains[1:]):
    return EncodedArray(np.concatenate([c.codes for c in cols]), first.domain, valid, first.value_format, first.ordered)
  if first.ordered:
    raise ValueError("cannot concatenate ordered chunks with different dictionaries")
  positions = {}
  values = []
  chunks = []
  for col, domain, cvalid in zip(cols, domains, valids):
    remap = np.empty(len(domain), dtype=np.int64)
    for i, key in enumerate(domain):
      if key not in positions:
        positions[key] = len(values)
        values.append(col.domain[i])
      remap[i] = positions[key]
    indices = np.zeros(len(col), dtype=np.int64)
    if cvalid is None:
      indices[:] = remap[col.codes]
    else:
      indices[cvalid] = remap[col.codes[cvalid]]
    chunks.append(indices)
  combined = (
    RaggedArray.from_sequences(values, dtype=np.uint8)
    if isinstance(first.domain, RaggedArray)
    else np.asarray(values, dtype=first.domain.dtype)
  )
  dtype = first.codes.dtype if len(values) - 1 <= np.iinfo(first.codes.dtype).max else np.int64
  return EncodedArray(np.concatenate(chunks).astype(dtype, copy=False), combined, valid, first.value_format, False)


def _concat_columns(cols: list[Any]) -> Any:
  if len(cols) == 1:
    return cols[0]
  first = cols[0]
  if isinstance(first, EncodedArray):
    return _concat_encoded(cols)
  if isinstance(first, MaskedArray) or any(isinstance(c, MaskedArray) for c in cols):
    norm = [c if isinstance(c, MaskedArray) else MaskedArray.from_array(c) for c in cols]
    return MaskedArray(_concat_columns([c.data for c in norm]), np.concatenate([c.valid for c in norm], axis=0))
  if isinstance(first, RaggedArray):
    vals = _concat_columns([c.values for c in cols])
    all_i32 = all(np.asarray(c.offsets).dtype == np.dtype(np.int32) for c in cols)
    total_vals = sum(int(np.asarray(c.offsets)[-1]) for c in cols)
    off_dt = np.int32 if (all_i32 and total_vals <= 2_147_483_647) else np.int64
    off_parts = [np.zeros(1, dtype=off_dt)]
    acc = 0
    for c in cols:
      o = np.asarray(c.offsets, dtype=off_dt)
      off_parts.append(o[1:] + off_dt(acc))
      acc += int(o[-1])
    afmt = first.arrow_format
    if off_dt == np.int64 and afmt:
      if afmt.startswith("+l"):
        afmt = "+L" + afmt[2:]
      elif afmt in ("u", "z"):
        afmt = afmt.upper()
    return RaggedArray(vals, np.concatenate(off_parts, axis=0), afmt)
  if isinstance(first, Table):
    nc = tuple(k for k in first.columns if any(k in c.nullable_columns for c in cols))
    if not first.columns:
      return Table({}, nc, sum(len(c) for c in cols))
    return Table({k: _concat_columns([c.columns[k] for c in cols]) for k in first.columns}, nc)
  return np.concatenate(cols, axis=0)


def is_arrow_c_array(obj: Any) -> bool:
  """Return True if ``obj`` implements the Arrow PyCapsule array protocol."""
  return hasattr(obj, "__arrow_c_array__")


def is_arrow_c_stream(obj: Any) -> bool:
  """Return True if ``obj`` implements the Arrow PyCapsule stream protocol."""
  return hasattr(obj, "__arrow_c_stream__")


def _import_capsule_pair(sch_cap, arr_cap) -> Any:
  sch = _move_capsule_schema(sch_cap)
  try:
    arr = _move_capsule_array(arr_cap)
  except Exception:
    if sch.release:
      sch.release(ctypes.byref(sch))
    raise
  owner = _ArrowOwner(arr, sch)
  return _import_array_node(sch, arr, owner)


def _import_stream_capsule(stream_cap: Any) -> np.ndarray | RaggedArray | MaskedArray | Table:
  if not _PyCapsule_IsValid(stream_cap, _STREAM_NAME):
    raise TypeError("expected a valid 'arrow_array_stream' PyCapsule")
  raw = _PyCapsule_GetPointer(stream_cap, _STREAM_NAME)
  src = ctypes.cast(raw, ctypes.POINTER(ArrowArrayStream)).contents
  if not src.release:
    raise ValueError("cannot import already-consumed 'arrow_array_stream' PyCapsule")
  stream = ArrowArrayStream()
  ctypes.memmove(ctypes.byref(stream), ctypes.byref(src), ctypes.sizeof(ArrowArrayStream))
  src.release = ctypes.cast(0, _STREAM_RELEASE)
  sch = ArrowSchema()
  try:
    rc = stream.get_schema(ctypes.byref(stream), ctypes.byref(sch))
    if rc != 0:
      err_ptr = stream.get_last_error(ctypes.byref(stream)) if stream.get_last_error else 0
      err = ctypes.c_char_p(err_ptr).value if err_ptr else None
      raise RuntimeError(f"ArrowArrayStream.get_schema failed (code {rc}): {err}")
    batches: list[Any] = []
    while True:
      batch = ArrowArray()
      rc = stream.get_next(ctypes.byref(stream), ctypes.byref(batch))
      if rc != 0:
        err_ptr = stream.get_last_error(ctypes.byref(stream)) if stream.get_last_error else 0
        err = ctypes.c_char_p(err_ptr).value if err_ptr else None
        raise RuntimeError(f"ArrowArrayStream.get_next failed (code {rc}): {err}")
      if not batch.release:
        break
      owner = _ArrowOwner(batch, None)
      batches.append(_import_array_node(sch, batch, owner))
    if not batches:
      return _empty_from_schema(sch)
    return _concat_columns(batches)
  finally:
    if sch.release:
      sch.release(ctypes.byref(sch))
    if stream.release:
      stream.release(ctypes.byref(stream))


def from_arrow(obj: Any) -> np.ndarray | RaggedArray | MaskedArray | Table:
  """Import any Arrow C Data / PyCapsule object zero-copy into Parakeet.

  Accepts any object implementing ``__arrow_c_array__`` or
  ``__arrow_c_stream__`` (PyArrow ``Array``/``RecordBatch``/``Table``,
  pandas 3+ ``Series``/``DataFrame``, Polars, DuckDB, nanoarrow, a raw
  ``(schema_capsule, array_capsule)`` pair, or a raw ``arrow_array_stream``
  capsule).
  """
  if isinstance(obj, (np.ndarray, RaggedArray, MaskedArray, Table)):
    return obj

  if isinstance(obj, tuple) and len(obj) == 2 and _PyCapsule_IsValid(obj[0], _SCHEMA_NAME):
    return _import_capsule_pair(obj[0], obj[1])

  if _PyCapsule_IsValid(obj, _STREAM_NAME):
    return _import_stream_capsule(obj)

  if hasattr(obj, "__arrow_c_array__"):
    sch_cap, arr_cap = obj.__arrow_c_array__()
    return _import_capsule_pair(sch_cap, arr_cap)

  if hasattr(obj, "__arrow_c_stream__"):
    return _import_stream_capsule(obj.__arrow_c_stream__())

  raise TypeError(
    f"object of type {type(obj).__module__}.{type(obj).__name__} does not implement "
    "__arrow_c_array__ or __arrow_c_stream__"
  )


# ---------------------------------------------------------------------------
# Zero-copy Arrow C Data Interface exporter
# ---------------------------------------------------------------------------


def _validate_dictionary(col, *, check_bounds):
  codes = col.codes
  if not isinstance(codes, np.ndarray) or codes.ndim != 1 or codes.dtype.kind not in "iu":
    raise TypeError("Arrow dictionary indices must be a one-dimensional integer array")
  if col.valid is not None and (
    not isinstance(col.valid, np.ndarray) or col.valid.dtype != np.bool_ or col.valid.shape != codes.shape
  ):
    raise ValueError("dictionary validity must be a boolean array matching the indices")
  domain = col.domain
  if isinstance(domain, tuple):
    if col.value_format not in ("u", "U") or not all(isinstance(s, str) for s in domain):
      raise TypeError("static Arrow dictionaries require UTF-8 string labels")
  elif isinstance(domain, RaggedArray):
    if col.value_format not in ("u", "U", "z", "Z") or domain.values.dtype != np.uint8 or domain.values.ndim != 1:
      raise TypeError("binary and UTF-8 dictionary values require ragged bytes")
  elif not isinstance(domain, np.ndarray) or domain.ndim != 1 or domain.dtype not in DTYPE_TO_ARROW:
    raise TypeError("numeric dictionaries require a supported one-dimensional numeric array")
  elif col.value_format and col.value_format.encode("ascii") != DTYPE_TO_ARROW[domain.dtype]:
    raise ValueError("dictionary value format disagrees with the numeric dtype")
  if check_bounds:
    _check_dictionary_bounds(codes, _materialize_encoded_valid(col), len(domain))


def _dictionary_values(col):
  if not isinstance(col.domain, tuple):
    return col.domain
  if col.value_format not in ("u", "U"):
    raise TypeError("static dictionary export requires string labels")
  labels = [np.frombuffer(v.encode("utf-8"), dtype=np.uint8) for v in col.domain]
  domain = RaggedArray.from_sequences(labels, dtype=np.uint8)
  offsets = domain.offsets.astype(np.int32) if col.value_format == "u" else domain.offsets
  return RaggedArray(domain.values, offsets)


def _attach_dictionary(parent, child):
  parent.dictionary = ctypes.pointer(child)
  with _EXPORT_LOCK:
    state = _EXPORT_REGISTRY[int(parent.private_data)]
    state["children"] = (*state.get("children", ()), child)


def _dictionary_format(sch, obj):
  if obj.value_format in ("u", "U", "z", "Z"):
    # Slicing and concatenation may widen the offsets to 64 bits.
    fmt = obj.value_format.lower() if sch.format in (b"z", b"u") else obj.value_format.upper()
    sch.format = fmt.encode("ascii")


def _build_export_schema(obj: Any, *, name: bytes = b"", nullable: bool = False) -> ArrowSchema:
  """Populate an ``ArrowSchema`` alone (zero buffer work, e.g. for stream ``get_schema``)."""
  sch = ArrowSchema()

  if isinstance(obj, EncodedArray):
    _validate_dictionary(obj, check_bounds=False)
    sch = _build_export_schema(obj.codes, name=name, nullable=nullable or _materialize_encoded_valid(obj) is not None)
    domain = _build_export_schema(_dictionary_values(obj))
    _dictionary_format(domain, obj)
    _attach_dictionary(sch, domain)
    sch.flags |= int(obj.ordered)
    return sch

  if isinstance(obj, MaskedArray):
    return _build_export_schema(obj.data, name=name, nullable=True)

  if isinstance(obj, RaggedArray):
    vals = obj.values
    offs = np.asarray(obj.offsets)
    is_i32 = offs.dtype == np.dtype(np.int32)
    afmt = obj.arrow_format
    child_nullable = afmt.endswith("?")
    base_fmt = afmt[:-1] if child_nullable else afmt
    force_list = base_fmt in ("+l", "+L")
    if not force_list and isinstance(vals, np.ndarray) and vals.ndim == 1 and vals.dtype == np.dtype(np.uint8):
      if base_fmt in ("u", "U"):
        fmt = b"u" if is_i32 else b"U"
      else:
        fmt = b"z" if is_i32 else b"Z"
      sch.format = fmt
      sch.name = name
      sch.flags = 2 if nullable else 0
      sch.release = _release_exported_schema
      sch.private_data = _alloc_export_token({"keep": [fmt, name]})
      return sch
    csch = _build_export_schema(vals, name=b"item", nullable=child_nullable)
    fmt = b"+l" if is_i32 else b"+L"
    sch_children = (ctypes.POINTER(ArrowSchema) * 1)(ctypes.pointer(csch))
    sch.format = fmt
    sch.name = name
    sch.flags = 2 if nullable else 0
    sch.n_children = 1
    sch.children = sch_children
    sch.release = _release_exported_schema
    sch.private_data = _alloc_export_token({"keep": [fmt, name, sch_children], "children": (csch,)})
    return sch

  if isinstance(obj, Table):
    names = list(obj.columns.keys())
    n_cols = len(names)
    nc = obj.nullable_columns
    cschs = [
      _build_export_schema(obj.columns[cname], name=cname.encode("utf-8"), nullable=(cname in nc)) for cname in names
    ]
    sch_children = (ctypes.POINTER(ArrowSchema) * n_cols)(*(ctypes.pointer(c) for c in cschs))
    fmt = b"+s"
    sch.format = fmt
    sch.name = name
    sch.flags = 2 if nullable else 0
    sch.n_children = n_cols
    sch.children = sch_children
    sch.release = _release_exported_schema
    sch.private_data = _alloc_export_token({"keep": [fmt, name, sch_children], "children": tuple(cschs)})
    return sch

  np_arr = np.asarray(obj)
  if np_arr.ndim != 1:
    raise ValueError(f"Arrow primitive export expects a 1D array, got shape {np_arr.shape}")
  if np_arr.dtype not in DTYPE_TO_ARROW:
    raise TypeError(f"dtype {np_arr.dtype} cannot be exported to Arrow")
  fmt = DTYPE_TO_ARROW[np_arr.dtype]
  sch.format = fmt
  sch.name = name
  sch.flags = 2 if nullable else 0
  sch.release = _release_exported_schema
  sch.private_data = _alloc_export_token({"keep": [fmt, name]})
  return sch


def _build_export_pair(obj: Any, *, name: bytes = b"", nullable: bool = False) -> tuple[ArrowSchema, ArrowArray]:
  """Populate an ``(ArrowSchema, ArrowArray)`` pair with token-managed lifetime."""
  sch = ArrowSchema()
  arr = ArrowArray()

  if isinstance(obj, EncodedArray):
    _validate_dictionary(obj, check_bounds=True)
    valid = _materialize_encoded_valid(obj)
    codes = obj.codes if valid is None else MaskedArray(obj.codes, valid)
    parent_s, parent_a = _build_export_pair(codes, name=name, nullable=nullable)
    child_s, child_a = _build_export_pair(_dictionary_values(obj))
    _dictionary_format(child_s, obj)
    _attach_dictionary(parent_s, child_s)
    _attach_dictionary(parent_a, child_a)
    parent_s.flags |= int(obj.ordered)
    return parent_s, parent_a

  if isinstance(obj, MaskedArray):
    valid = np.ascontiguousarray(obj.valid, dtype=np.bool_)
    if valid.ndim != 1 or len(valid) != len(obj.data):
      raise ValueError(f"MaskedArray valid mask shape {valid.shape} does not match data length {len(obj.data)}")
    bitmap = pack_validity_bitmap(valid)
    null_count = int(len(valid) - int(np.sum(valid)))
    inner_sch, inner_arr = _build_export_pair(obj.data, name=name, nullable=True)
    inner_tok = int(inner_arr.private_data)
    with _EXPORT_LOCK:
      inner_state = _EXPORT_REGISTRY[inner_tok]
      bufs = inner_state["buffers"]
      bufs[0] = bitmap.ctypes.data if bitmap.nbytes > 0 else 0
      inner_state["keep"].append(bitmap)
    inner_arr.null_count = null_count
    inner_sch.flags |= 2  # ARROW_FLAG_NULLABLE
    return inner_sch, inner_arr

  if isinstance(obj, RaggedArray):
    vals = obj.values
    offs = np.ascontiguousarray(obj.offsets)
    if offs.dtype not in (np.dtype(np.int32), np.dtype(np.int64)):
      offs = offs.astype(np.int64)
    n_seg = max(0, len(offs) - 1)
    is_i32 = offs.dtype == np.dtype(np.int32)
    afmt = obj.arrow_format
    child_nullable = afmt.endswith("?")
    base_fmt = afmt[:-1] if child_nullable else afmt
    force_list = base_fmt in ("+l", "+L")
    if not force_list and isinstance(vals, np.ndarray) and vals.ndim == 1 and vals.dtype == np.dtype(np.uint8):
      vals = np.ascontiguousarray(vals)
      if base_fmt in ("u", "U"):
        fmt = b"u" if is_i32 else b"U"
      else:
        fmt = b"z" if is_i32 else b"Z"
      sch.format = fmt
      sch.name = name
      sch.flags = 2 if nullable else 0
      sch.release = _release_exported_schema
      sch.private_data = _alloc_export_token({"keep": [fmt, name]})

      bufs = (ctypes.c_void_p * 3)(
        0,
        offs.ctypes.data if offs.nbytes > 0 else 0,
        vals.ctypes.data if vals.nbytes > 0 else 0,
      )
      arr.length = n_seg
      arr.null_count = 0
      arr.offset = 0
      arr.n_buffers = 3
      arr.n_children = 0
      arr.buffers = bufs
      arr.release = _release_exported_array
      arr.private_data = _alloc_export_token({"buffers": bufs, "keep": [offs, vals, bufs]})
      return sch, arr

    # Generic List / LargeList
    csch, carr = _build_export_pair(vals, name=b"item", nullable=child_nullable)
    fmt = b"+l" if is_i32 else b"+L"
    sch_children = (ctypes.POINTER(ArrowSchema) * 1)(ctypes.pointer(csch))
    sch.format = fmt
    sch.name = name
    sch.flags = 2 if nullable else 0
    sch.n_children = 1
    sch.children = sch_children
    sch.release = _release_exported_schema
    sch.private_data = _alloc_export_token({"keep": [fmt, name, sch_children], "children": (csch,)})

    bufs = (ctypes.c_void_p * 2)(0, offs.ctypes.data if offs.nbytes > 0 else 0)
    arr_children = (ctypes.POINTER(ArrowArray) * 1)(ctypes.pointer(carr))
    arr.length = n_seg
    arr.null_count = 0
    arr.offset = 0
    arr.n_buffers = 2
    arr.n_children = 1
    arr.buffers = bufs
    arr.children = arr_children
    arr.release = _release_exported_array
    arr.private_data = _alloc_export_token({"buffers": bufs, "keep": [offs, bufs, arr_children], "children": (carr,)})
    return sch, arr

  if isinstance(obj, Table):
    names = list(obj.columns.keys())
    n_cols = len(names)
    nrows = len(obj)
    nc = obj.nullable_columns
    cschs = []
    carrs = []
    for cname in names:
      cs, ca = _build_export_pair(obj.columns[cname], name=cname.encode("utf-8"), nullable=(cname in nc))
      cschs.append(cs)
      carrs.append(ca)
    sch_children = (ctypes.POINTER(ArrowSchema) * n_cols)(*(ctypes.pointer(c) for c in cschs))
    arr_children = (ctypes.POINTER(ArrowArray) * n_cols)(*(ctypes.pointer(c) for c in carrs))
    fmt = b"+s"
    sch.format = fmt
    sch.name = name
    sch.flags = 2 if nullable else 0
    sch.n_children = n_cols
    sch.children = sch_children
    sch.release = _release_exported_schema
    sch.private_data = _alloc_export_token({"keep": [fmt, name, sch_children], "children": tuple(cschs)})

    bufs = (ctypes.c_void_p * 1)(0)
    arr.length = nrows
    arr.null_count = 0
    arr.offset = 0
    arr.n_buffers = 1
    arr.n_children = n_cols
    arr.buffers = bufs
    arr.children = arr_children
    arr.release = _release_exported_array
    arr.private_data = _alloc_export_token({"buffers": bufs, "keep": [bufs, arr_children], "children": tuple(carrs)})
    return sch, arr

  # Dense 1D NumPy array
  np_arr = np.ascontiguousarray(obj)
  if np_arr.ndim != 1:
    raise ValueError(f"Arrow primitive export expects a 1D array, got shape {np_arr.shape}")
  if np_arr.dtype not in DTYPE_TO_ARROW:
    raise TypeError(f"dtype {np_arr.dtype} cannot be exported to Arrow")
  fmt = DTYPE_TO_ARROW[np_arr.dtype]
  data_buf = pack_validity_bitmap(np_arr) if np_arr.dtype == np.dtype(np.bool_) else np_arr
  sch.format = fmt
  sch.name = name
  sch.flags = 2 if nullable else 0
  sch.release = _release_exported_schema
  sch.private_data = _alloc_export_token({"keep": [fmt, name]})

  bufs = (ctypes.c_void_p * 2)(0, data_buf.ctypes.data if data_buf.nbytes > 0 else 0)
  arr.length = int(np_arr.shape[0])
  arr.null_count = 0
  arr.offset = 0
  arr.n_buffers = 2
  arr.n_children = 0
  arr.buffers = bufs
  arr.release = _release_exported_array
  arr.private_data = _alloc_export_token({"buffers": bufs, "keep": [data_buf, bufs]})
  return sch, arr


def to_arrow(obj: Any, *, requested_schema=None) -> tuple[Any, Any]:
  """Export a NumPy array, :class:`RaggedArray`, :class:`MaskedArray`, or
  :class:`Table` as an ``(arrow_schema, arrow_array)`` PyCapsule pair."""
  if requested_schema is not None:
    raise NotImplementedError("requested_schema conversion is not yet supported")
  sch, arr = _build_export_pair(obj)
  sch_addr = ctypes.addressof(sch)
  arr_addr = ctypes.addressof(arr)
  with _EXPORT_LOCK:
    _CAPSULE_STRUCTS[sch_addr] = sch
    _CAPSULE_STRUCTS[arr_addr] = arr
  sch_cap = _PyCapsule_New(sch_addr, _SCHEMA_NAME, ctypes.cast(_destroy_schema_capsule, ctypes.c_void_p))
  arr_cap = _PyCapsule_New(arr_addr, _ARRAY_NAME, ctypes.cast(_destroy_array_capsule, ctypes.c_void_p))
  return sch_cap, arr_cap


def _assert_schema_matches(
  expected: ArrowSchema,
  actual: ArrowSchema,
  *,
  batch_idx: int,
  path: str = "",
) -> None:
  """Recursively verify that ``actual`` matches ``expected`` in names, order, formats, flags, children, and dicts."""
  exp_fmt = bytes(expected.format) if expected.format else b""
  act_fmt = bytes(actual.format) if actual.format else b""
  field_desc = path or "<root>"
  if exp_fmt != act_fmt:
    raise ValueError(
      f"Arrow stream schema mismatch at batch {batch_idx}, field {field_desc!r}: "
      f"expected format {exp_fmt!r}, got {act_fmt!r}"
    )

  exp_name = expected.name.decode("utf-8") if expected.name is not None else ""
  act_name = actual.name.decode("utf-8") if actual.name is not None else ""
  if exp_name != act_name:
    raise ValueError(
      f"Arrow stream schema mismatch at batch {batch_idx}, field {field_desc!r}: "
      f"expected name {exp_name!r}, got {act_name!r}"
    )

  if int(expected.flags) != int(actual.flags):
    raise ValueError(
      f"Arrow stream schema mismatch at batch {batch_idx}, field {field_desc!r}: "
      f"expected flags {int(expected.flags)} (nullable={bool(expected.flags & 2)}), "
      f"got {int(actual.flags)} (nullable={bool(actual.flags & 2)})"
    )

  exp_nc = int(expected.n_children)
  act_nc = int(actual.n_children)
  if exp_nc != act_nc:
    raise ValueError(
      f"Arrow stream schema mismatch at batch {batch_idx}, field {field_desc!r}: "
      f"expected {exp_nc} children, got {act_nc}"
    )

  for ci in range(exp_nc):
    ec = expected.children[ci].contents
    ac = actual.children[ci].contents
    cname = ec.name.decode("utf-8") if ec.name is not None else f"[{ci}]"
    cpath = f"{path}.{cname}" if path else cname
    _assert_schema_matches(ec, ac, batch_idx=batch_idx, path=cpath)

  exp_has_dict = bool(expected.dictionary)
  act_has_dict = bool(actual.dictionary)
  if exp_has_dict != act_has_dict:
    raise ValueError(
      f"Arrow stream schema mismatch at batch {batch_idx}, field {field_desc!r}: "
      f"dictionary presence mismatch (expected {exp_has_dict}, got {act_has_dict})"
    )
  if exp_has_dict:
    _assert_schema_matches(
      expected.dictionary.contents,
      actual.dictionary.contents,
      batch_idx=batch_idx,
      path=f"{field_desc}.<dictionary>",
    )


def _export_table_stream(tables: Sequence[Table]) -> Any:
  """Consolidated Arrow C stream exporter shared by :func:`to_arrow_stream` and :func:`to_arrow_stream_batches`."""
  if not tables:
    raise ValueError("Arrow table stream export requires at least one Table")
  table_list = list(tables)
  for idx, t in enumerate(table_list):
    if not isinstance(t, Table):
      raise TypeError(f"expected Table at batch {idx}, got {type(t).__name__}")

  # Validate every batch's full ArrowSchema against batch 0 before creating the stream capsule.
  base_sch = _build_export_schema(table_list[0])
  try:
    for batch_idx in range(1, len(table_list)):
      cur_sch = _build_export_schema(table_list[batch_idx])
      try:
        _assert_schema_matches(base_sch, cur_sch, batch_idx=batch_idx)
      finally:
        if cur_sch.release:
          cur_sch.release(ctypes.byref(cur_sch))
  finally:
    if base_sch.release:
      base_sch.release(ctypes.byref(base_sch))

  state: dict[str, Any] = {"tables": table_list, "idx": 0, "last_error": b""}

  @_STREAM_GET_SCHEMA
  def _get_schema(stream_ptr, out_ptr) -> int:
    try:
      sch = _build_export_schema(state["tables"][0])
      ctypes.memmove(out_ptr, ctypes.byref(sch), ctypes.sizeof(ArrowSchema))
      return 0
    except Exception as e:  # noqa: BLE001
      state["last_error"] = str(e).encode("utf-8")
      return 22  # EINVAL

  @_STREAM_GET_NEXT
  def _get_next(stream_ptr, out_ptr) -> int:
    i = state["idx"]
    if i >= len(state["tables"]):
      out_ptr.contents.release = ctypes.cast(0, _ARRAY_RELEASE)
      return 0
    try:
      state["idx"] = i + 1
      sch, arr = _build_export_pair(state["tables"][i])
      if sch.release:
        sch.release(ctypes.byref(sch))
      ctypes.memmove(out_ptr, ctypes.byref(arr), ctypes.sizeof(ArrowArray))
      return 0
    except Exception as e:  # noqa: BLE001
      state["last_error"] = str(e).encode("utf-8")
      return 22

  @_STREAM_GET_LAST_ERROR
  def _get_last_error(stream_ptr):
    if not state["last_error"]:
      return 0
    buf = ctypes.create_string_buffer(state["last_error"])
    state["last_error_buf"] = buf
    return ctypes.addressof(buf)

  stream = ArrowArrayStream()
  stream.get_schema = _get_schema
  stream.get_next = _get_next
  stream.get_last_error = _get_last_error
  stream.release = _release_exported_stream
  stream.private_data = _alloc_export_token({"keep": [state, _get_schema, _get_next, _get_last_error]})
  stream_addr = ctypes.addressof(stream)
  with _EXPORT_LOCK:
    _CAPSULE_STRUCTS[stream_addr] = stream
  return _PyCapsule_New(stream_addr, _STREAM_NAME, ctypes.cast(_destroy_stream_capsule, ctypes.c_void_p))


def to_arrow_stream(table: Table, *, requested_schema=None) -> Any:
  """Export a :class:`Table` as a single-batch ``arrow_array_stream`` PyCapsule."""
  if requested_schema is not None:
    raise NotImplementedError("requested_schema conversion is not yet supported")
  if not isinstance(table, Table):
    raise TypeError(f"to_arrow_stream() expects a Table, got {type(table).__name__}")
  return _export_table_stream([table])


# ---------------------------------------------------------------------------
# Lazy Streaming Arrow / Parquet Source, Packed Bitmaps & Dict Remapping (#765)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackedValidityColumn:
  """Zero-unpack 1-bit-per-row Arrow validity column (8x smaller than ``bool[N]`` over PCIe).

  Compatible with :class:`~parakeet.backends.kernel_ir.PackedNullUnpack` for
  on-the-fly register unpacking inside CUDA/PTX/Metal kernels.
  """

  data: np.ndarray
  bitmap: np.ndarray  # uint8 LSB-packed Arrow validity bitmap (1 = valid, 0 = null)
  bit_offset: int
  length: int

  def __len__(self) -> int:
    return self.length

  @property
  def validity_nbytes(self) -> int:
    return int(self.bitmap.nbytes)

  def unpack_valid(self) -> np.ndarray:
    """Unpack the 1-bit LSB validity bitmap into a ``bool[length]`` mask."""
    return unpack_validity_bitmap(self.bitmap, self.length, offset=self.bit_offset)

  def to_masked_array(self) -> MaskedArray:
    """Materialize as a standard :class:`MaskedArray`."""
    return MaskedArray(self.data, self.unpack_valid())


class DictionaryRemapper:
  """Incrementally reconciles Arrow dictionary codes across variable-length chunks."""

  def __init__(self) -> None:
    self._key_to_id: dict[bytes, int] = {}
    self._keys: list[bytes] = []
    self._values: list[Any] = []
    self._value_format: str = ""
    self._is_ragged: bool = False
    self._domain_dtype: np.dtype | None = None
    self._ordered: bool | None = None
    self._initialized: bool = False

  @property
  def num_entries(self) -> int:
    return len(self._values)

  @property
  def domain(self) -> np.ndarray | RaggedArray:
    if self._is_ragged:
      return RaggedArray.from_sequences(self._values, dtype=np.uint8)
    dt = self._domain_dtype if self._domain_dtype is not None else np.dtype(np.int64)
    return np.asarray(self._values, dtype=dt)

  def remap_chunk(self, col: EncodedArray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Remap ``col.codes`` into unified global dictionary IDs; returns ``(global_codes, valid, remap_table)``."""
    if isinstance(col.domain, RaggedArray):
      is_ragged = True
      dom_dtype = None
      keys = [bytes(col.domain[i]) for i in range(len(col.domain))]
      dom_vals = [col.domain[i] for i in range(len(col.domain))]
    elif isinstance(col.domain, tuple):
      is_ragged = True
      dom_dtype = None
      keys = [s.encode("utf-8") for s in col.domain]
      dom_vals = [np.frombuffer(k, dtype=np.uint8) for k in keys]
    else:
      is_ragged = False
      dom_dtype = col.domain.dtype
      keys = [v.tobytes() for v in col.domain]
      dom_vals = [col.domain[i] for i in range(len(col.domain))]

    valid = _materialize_encoded_valid(col)
    n_rows = len(col)

    # Empty batch with empty dictionary carries no codes; do not fail or lock in an empty domain.
    if n_rows == 0 and len(keys) == 0:
      return np.empty(0, dtype=np.int64), valid, np.empty(0, dtype=np.int64)

    if self._initialized:
      if bool(col.ordered) != bool(self._ordered):
        raise ValueError("cannot incrementally remap chunks with mixed ordered and unordered dictionaries")
      if col.value_format != self._value_format:
        raise ValueError("cannot incrementally remap dictionary chunks with differing value formats")
      if is_ragged != self._is_ragged or (
        not is_ragged and self._domain_dtype is not None and dom_dtype != self._domain_dtype
      ):
        raise ValueError("cannot incrementally remap dictionary chunks with differing domain types")
      if col.ordered:
        if keys != self._keys:
          raise ValueError("cannot incrementally remap ordered dictionary chunks with differing dictionaries")
        remap = np.arange(len(keys), dtype=np.int64)
        out = np.zeros(n_rows, dtype=np.int64)
        if n_rows > 0:
          if valid is None:
            out[:] = col.codes
          else:
            out[valid] = col.codes[valid]
        return out, valid, remap
    else:
      self._initialized = True
      self._ordered = bool(col.ordered)
      self._is_ragged = is_ragged
      self._domain_dtype = dom_dtype
      self._value_format = col.value_format

    remap = np.empty(len(keys), dtype=np.int64)
    for i, key in enumerate(keys):
      gid = self._key_to_id.get(key)
      if gid is None:
        gid = len(self._values)
        self._key_to_id[key] = gid
        self._keys.append(key)
        self._values.append(dom_vals[i])
      remap[i] = gid

    out = np.zeros(n_rows, dtype=np.int64)
    if n_rows > 0:
      if valid is None:
        out[:] = remap[col.codes]
      else:
        out[valid] = remap[col.codes[valid]]
    return out, valid, remap


@dataclass(frozen=True)
class RowGroupStats:
  """Per-column min/max statistics and NaN presence flags for one Parquet/Arrow row group."""

  column_minmax: dict[str, tuple[int | float | None, int | float | None]]
  column_has_nan: dict[str, bool] = field(default_factory=dict)


def _table_to_packed_nulls(tbl: Table) -> Table:
  """Convert any :class:`MaskedArray` columns in ``tbl`` to :class:`PackedValidityColumn`."""
  cols: dict[str, Any] = {}
  for name, col in tbl.columns.items():
    if isinstance(col, MaskedArray) and isinstance(col.data, np.ndarray):
      bmp = pack_validity_bitmap(col.valid)
      cols[name] = PackedValidityColumn(col.data, bmp, 0, len(col.data))
    else:
      cols[name] = col
  return Table(cols, tbl.nullable_columns, len(tbl))


def to_arrow_stream_batches(tables: Sequence[Table]) -> Any:
  """Export a sequence of :class:`Table` batches as a multi-batch ``arrow_array_stream`` PyCapsule."""
  if not tables:
    raise ValueError("to_arrow_stream_batches() requires at least one Table")
  return _export_table_stream(tables)


class ArrowStreamSource:
  """Schema-first, lazy, pull-based Arrow / Parquet streaming source (#765).

  Reads ``ArrowSchema`` once up front so Parakeet specializes streaming kernels
  before pulling any batch, prefetches chunks on a background CPU I/O thread
  (``prefetch=2..4``), tracks ``global_row_offset``, supports ``LiveFields``
  column pushdown, conservative row-group min/max pruning, packed 1-bit Arrow
  validity bitmaps, cross-chunk dictionary remapping, and optional ``rewind()``.
  """

  def __init__(
    self,
    *,
    column_names: Sequence[str],
    dtypes: dict[str, np.dtype | None],
    nullable_columns: Sequence[str] = (),
    batch_iter_factory: Callable[[tuple[str, ...] | None, Sequence[Any]], Iterator[Table]],
    rewindable: bool = True,
    prefetch: int = 2,
    packed_nulls: bool = False,
    columns: Sequence[str] | None = None,
    predicates: Sequence[Any] = (),
    close_cb: Callable[[], None] | None = None,
  ) -> None:
    self._all_columns = tuple(column_names)
    self._dtypes = dict(dtypes)
    self._nullable_columns = tuple(nullable_columns)
    self._batch_iter_factory = batch_iter_factory
    self.rewindable = bool(rewindable)
    self.prefetch = max(0, int(prefetch))
    self.packed_nulls = bool(packed_nulls)
    self._selected_columns: tuple[str, ...] | None = tuple(columns) if columns is not None else None
    self._predicates: tuple[Any, ...] = tuple(predicates)
    self._close_cb = close_cb
    self._closed = False
    self._started = False
    self._consumed = False
    self.batches_read = 0
    self.rows_read = 0
    self.global_row_offset = 0
    self.row_groups_skipped = 0
    self.columns_read: tuple[str, ...] = ()
    self.dict_remappers: dict[str, DictionaryRemapper] = {}

  def close(self) -> None:
    """Deterministically release any unconsumed native stream/schema handles owned by this source."""
    self._closed = True
    cb = self._close_cb
    self._close_cb = None
    if cb is not None:
      cb()

  def __enter__(self) -> ArrowStreamSource:
    return self

  def __exit__(self, _exc_type, _exc, _tb) -> None:
    self.close()

  @property
  def column_names(self) -> tuple[str, ...]:
    return self._selected_columns if self._selected_columns is not None else self._all_columns

  @property
  def all_column_names(self) -> tuple[str, ...]:
    return self._all_columns

  @property
  def dtypes(self) -> dict[str, np.dtype | None]:
    return {c: self._dtypes.get(c) for c in self.column_names}

  @property
  def nullable_columns(self) -> tuple[str, ...]:
    active = set(self.column_names)
    return tuple(c for c in self._nullable_columns if c in active)

  @property
  def schema(self) -> dict[str, np.dtype | None]:
    return self.dtypes

  def select_columns(self, columns: Sequence[str]) -> ArrowStreamSource:
    """Push ``LiveFields`` column projection down so dead columns are never read."""
    known = set(self._all_columns)
    filtered = tuple(c for c in columns if c in known)
    self._selected_columns = filtered if filtered else self._all_columns
    return self

  def set_row_group_predicates(self, predicates: Sequence[Any]) -> ArrowStreamSource:
    """Attach conservative min/max :class:`PredicateClause` filters for row-group skipping."""
    self._predicates = tuple(predicates)
    return self

  def rewind(self) -> None:
    """Reset the stream to batch 0 for explicit 2-pass streaming queries."""
    if not self.rewindable:
      from .transforms.streaming_plan import NonRewindableStreamError

      raise NonRewindableStreamError("ArrowStreamSource is non-rewindable (one-shot pipe cannot rewind)")
    self._started = False
    self._consumed = False
    self.global_row_offset = 0
    self.dict_remappers.clear()

  def _transform_chunk(self, chunk: Table) -> Table:
    cols = dict(chunk.columns)
    if self._selected_columns is not None:
      cols = {k: cols[k] for k in self._selected_columns if k in cols}
    # Reconcile cross-chunk Arrow dictionary codes incrementally
    for name, val in list(cols.items()):
      if isinstance(val, EncodedArray):
        rm = self.dict_remappers.setdefault(name, DictionaryRemapper())
        codes, valid, _ = rm.remap_chunk(val)
        cols[name] = MaskedArray(codes, valid) if valid is not None else codes
    tbl = Table(cols, tuple(c for c in chunk.nullable_columns if c in cols), len(chunk))
    if self.packed_nulls:
      tbl = _table_to_packed_nulls(tbl)
    return tbl

  def __iter__(self) -> Iterator[tuple[Table, int]]:
    if self._closed:
      raise ValueError("ArrowStreamSource has been closed")
    if (self._started or self._consumed) and not self.rewindable:
      from .transforms.streaming_plan import NonRewindableStreamError

      raise NonRewindableStreamError("non-rewindable ArrowStreamSource has already been started or consumed")

    def _iter_chunks() -> Iterator[tuple[Table, int]]:
      if self._closed:
        raise ValueError("ArrowStreamSource has been closed")
      if (self._started or self._consumed) and not self.rewindable:
        from .transforms.streaming_plan import NonRewindableStreamError

        raise NonRewindableStreamError("non-rewindable ArrowStreamSource has already been started or consumed")
      self._started = True
      self.global_row_offset = 0
      raw_iter = self._batch_iter_factory(self._selected_columns, self._predicates)

      if self.prefetch <= 0:
        try:
          for chunk in raw_iter:
            tbl = self._transform_chunk(chunk)
            goff = self.global_row_offset
            self.global_row_offset += len(tbl)
            self.batches_read += 1
            self.rows_read += len(tbl)
            self.columns_read = tuple(tbl.columns.keys())
            yield tbl, goff
          self._consumed = True
        finally:
          close_fn = getattr(raw_iter, "close", None)
          if callable(close_fn):
            close_fn()
        return

      # Background CPU I/O + decompression prefetch thread feeding a bounded queue
      q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=self.prefetch)
      stop_ev = threading.Event()

      def _put_cancellable(item: tuple[str, Any]) -> bool:
        while not stop_ev.is_set():
          try:
            q.put(item, timeout=0.02)
            return True
          except queue.Full:
            continue
        return False

      def _producer() -> None:
        try:
          for chunk in raw_iter:
            if stop_ev.is_set():
              break
            tbl = self._transform_chunk(chunk)
            if not _put_cancellable(("batch", tbl)):
              break
          else:
            _put_cancellable(("eof", None))
        except BaseException as exc:  # noqa: BLE001
          _put_cancellable(("err", exc))
        finally:
          close_fn = getattr(raw_iter, "close", None)
          if callable(close_fn):
            try:
              close_fn()
            except Exception:  # noqa: BLE001
              pass

      t = threading.Thread(target=_producer, daemon=True)
      t.start()
      try:
        while True:
          kind, payload = q.get()
          if kind == "eof":
            break
          if kind == "err":
            raise payload
          goff = self.global_row_offset
          self.global_row_offset += len(payload)
          self.batches_read += 1
          self.rows_read += len(payload)
          self.columns_read = tuple(payload.columns.keys())
          yield payload, goff
        self._consumed = True
      finally:
        stop_ev.set()
        while True:
          try:
            q.get_nowait()
          except queue.Empty:
            break
        t.join(timeout=2.0)
        while True:
          try:
            q.get_nowait()
          except queue.Empty:
            break

    return _iter_chunks()

  def materialize(self) -> Table:
    """Explicitly materialize all remaining batches into one contiguous :class:`Table`."""
    batches: list[Table] = []
    for tbl, _goff in self:
      # Unpack PackedValidityColumn back to MaskedArray if needed for eager Table parity
      cols = {k: (v.to_masked_array() if isinstance(v, PackedValidityColumn) else v) for k, v in tbl.columns.items()}
      batches.append(Table(cols, tbl.nullable_columns, len(tbl)))
    if not batches:
      empty_cols = {c: np.empty(0, dtype=self._dtypes.get(c) or np.float32) for c in self.column_names}
      return Table(empty_cols, self.nullable_columns, 0)
    return _concat_columns(batches)

  @classmethod
  def from_tables(
    cls,
    tables: Sequence[Table],
    *,
    rewindable: bool = True,
    prefetch: int = 2,
    packed_nulls: bool = False,
    row_group_stats: Sequence[RowGroupStats] | None = None,
    read_log: list[tuple[int, tuple[str, ...]]] | None = None,
  ) -> ArrowStreamSource:
    """Build a lazy :class:`ArrowStreamSource` over variable-size :class:`Table` row groups."""
    if not tables:
      raise ValueError("from_tables() requires at least one Table")
    first = tables[0]
    col_names = tuple(first.columns.keys())
    dtypes: dict[str, np.dtype | None] = {}
    for k, v in first.columns.items():
      if isinstance(v, MaskedArray) and isinstance(v.data, np.ndarray):
        dtypes[k] = v.data.dtype
      elif isinstance(v, np.ndarray):
        dtypes[k] = v.dtype
      elif isinstance(v, EncodedArray):
        dtypes[k] = np.dtype(np.int64)
      else:
        dtypes[k] = None

    # Compute exact row-group min/max stats (preserving exact Python int for integral dtypes and tracking NaNs)
    stats_list: list[RowGroupStats] = []
    if row_group_stats is not None:
      stats_list = list(row_group_stats)
    else:
      for t in tables:
        mm: dict[str, tuple[int | float | None, int | float | None]] = {}
        nan_flags: dict[str, bool] = {}
        for cname, cval in t.columns.items():
          arr = cval.data if isinstance(cval, MaskedArray) else cval
          if isinstance(arr, np.ndarray) and arr.size > 0 and arr.dtype.kind in "iuf":
            vals = arr[cval.valid] if isinstance(cval, MaskedArray) else arr
            if vals.size == 0:
              mm[cname] = (None, None)
              nan_flags[cname] = False
            elif arr.dtype.kind in "iu":
              mm[cname] = (int(np.min(vals)), int(np.max(vals)))
              nan_flags[cname] = False
            else:
              nan_mask = np.isnan(vals)
              has_nan = bool(np.any(nan_mask))
              nan_flags[cname] = has_nan
              non_nan = vals[~nan_mask] if has_nan else vals
              if non_nan.size == 0:
                mm[cname] = (None, None)
              else:
                mm[cname] = (float(np.min(non_nan)), float(np.max(non_nan)))
          else:
            mm[cname] = (None, None)
            nan_flags[cname] = False
        stats_list.append(RowGroupStats(mm, nan_flags))

    holder: dict[str, Any] = {"src": None}

    def _factory(selected: tuple[str, ...] | None, preds: Sequence[Any]) -> Iterator[Table]:
      src_obj = holder["src"]
      for rg_idx, tbl in enumerate(tables):
        st = stats_list[rg_idx]
        skip = False
        for pred in preds:
          c_mm = st.column_minmax.get(pred.column)
          c_nan = st.column_has_nan.get(pred.column)
          if c_mm is not None and not pred.may_match_stats(c_mm[0], c_mm[1], has_nan=c_nan):
            skip = True
            break
        if skip:
          if src_obj is not None:
            src_obj.row_groups_skipped += 1
          continue
        cols_to_read = selected if selected is not None else col_names
        if read_log is not None:
          read_log.append((rg_idx, tuple(cols_to_read)))
        sub_cols = {k: tbl.columns[k] for k in cols_to_read if k in tbl.columns}
        yield Table(sub_cols, tuple(c for c in tbl.nullable_columns if c in sub_cols), len(tbl))

    src = cls(
      column_names=col_names,
      dtypes=dtypes,
      nullable_columns=first.nullable_columns,
      batch_iter_factory=_factory,
      rewindable=rewindable,
      prefetch=prefetch,
      packed_nulls=packed_nulls,
    )
    holder["src"] = src
    return src


def _release_stream_and_schema(stream: ArrowArrayStream | None, sch: ArrowSchema | None) -> None:
  """Release an imported ``(ArrowArrayStream, ArrowSchema)`` pair idempotently."""
  if sch is not None and sch.release:
    sch.release(ctypes.byref(sch))
  if stream is not None and stream.release:
    stream.release(ctypes.byref(stream))


class _ArrowStreamOwner:
  """Owns an opened ``(ArrowArrayStream, ArrowSchema)`` pair with deterministic close and GC finalizer."""

  __slots__ = ("_lock", "_stream", "_schema", "_finalizer", "__weakref__")

  def __init__(self, stream: ArrowArrayStream, schema: ArrowSchema) -> None:
    self._lock = threading.Lock()
    self._stream: ArrowArrayStream | None = stream
    self._schema: ArrowSchema | None = schema
    self._finalizer = weakref.finalize(self, _release_stream_and_schema, stream, schema)

  def take(self) -> tuple[ArrowArrayStream, ArrowSchema] | None:
    """Transfer ownership of ``(stream, schema)`` exactly once; returns ``None`` if already taken/closed."""
    with self._lock:
      if self._stream is None and self._schema is None:
        return None
      stream, schema = self._stream, self._schema
      self._stream = None
      self._schema = None
      self._finalizer.detach()
      assert stream is not None and schema is not None
      return stream, schema

  def close(self) -> None:
    """Deterministically release the owned ``(stream, schema)`` if not yet taken or closed."""
    pair = self.take()
    if pair is not None:
      _release_stream_and_schema(pair[0], pair[1])


def _dtype_from_c_schema_node(sch: ArrowSchema) -> np.dtype | None:
  fmt = bytes(sch.format) if sch.format else b""
  if sch.dictionary:
    _dictionary_schema(sch)
    return np.dtype(np.int64)
  if fmt in ARROW_TO_DTYPE:
    return ARROW_TO_DTYPE[fmt]
  if fmt in ARROW_TEMPORAL_NS:
    return np.dtype(np.int64)
  return None


def _schema_info_from_c_schema(
  sch: ArrowSchema,
) -> tuple[tuple[str, ...], dict[str, np.dtype | None], tuple[str, ...], bool]:
  fmt = bytes(sch.format) if sch.format else b""
  if fmt == b"+s":
    col_names: list[str] = []
    dtypes: dict[str, np.dtype | None] = {}
    nullable: list[str] = []
    for idx in range(int(sch.n_children)):
      csch = sch.children[idx].contents
      cname = csch.name.decode("utf-8") if csch.name is not None else f"col_{idx}"
      col_names.append(cname)
      dtypes[cname] = _dtype_from_c_schema_node(csch)
      if bool(csch.flags & 2):
        nullable.append(cname)
    return tuple(col_names), dtypes, tuple(nullable), True

  # Non-struct stream (e.g. PyArrow ChunkedArray of primitives, strings, lists, or dicts)
  if not (
    sch.dictionary or fmt in ARROW_TO_DTYPE or fmt in ARROW_TEMPORAL_NS or fmt in (b"z", b"Z", b"u", b"U", b"+l", b"+L")
  ):
    raise NotImplementedError(
      f"Arrow stream format {fmt.decode(errors='replace')!r} is not supported in Parakeet; "
      f"supported formats: {', '.join(SUPPORTED_ARROW_FORMATS)}"
    )
  raw_name = sch.name.decode("utf-8") if sch.name is not None else ""
  col_name = raw_name if raw_name else "value"
  dt = _dtype_from_c_schema_node(sch)
  nullable_t = (col_name,) if bool(sch.flags & 2) else ()
  return (col_name,), {col_name: dt}, nullable_t, False


def from_arrow_stream(
  obj: Any,
  *,
  lazy: bool = True,
  prefetch: int = 2,
  packed_nulls: bool = False,
  rewind_factory: Callable[[], Any] | None = None,
) -> ArrowStreamSource | np.ndarray | RaggedArray | MaskedArray | Table:
  """Import an ``arrow_array_stream`` PyCapsule or stream-capable object lazily or eagerly (#765).

  When ``lazy=True`` (default), inspects ``ArrowSchema`` up front and returns a
  pull-based :class:`ArrowStreamSource` without calling ``_concat_columns``.
  Non-struct streams (e.g. ``pyarrow.ChunkedArray``) are exposed as explicit
  single-column :class:`Table` batches using the schema's name or ``"value"``.
  """
  if not lazy:
    return from_arrow(obj)
  if isinstance(obj, ArrowStreamSource):
    return obj

  def _open_capsule(target: Any) -> tuple[ArrowArrayStream, ArrowSchema]:
    cap = target.__arrow_c_stream__() if hasattr(target, "__arrow_c_stream__") else target
    if not _PyCapsule_IsValid(cap, _STREAM_NAME):
      raise TypeError("expected a valid 'arrow_array_stream' PyCapsule or __arrow_c_stream__ producer")
    raw = _PyCapsule_GetPointer(cap, _STREAM_NAME)
    src = ctypes.cast(raw, ctypes.POINTER(ArrowArrayStream)).contents
    if not src.release:
      raise ValueError("cannot import already-consumed 'arrow_array_stream' PyCapsule")
    stream = ArrowArrayStream()
    ctypes.memmove(ctypes.byref(stream), ctypes.byref(src), ctypes.sizeof(ArrowArrayStream))
    src.release = ctypes.cast(0, _STREAM_RELEASE)
    sch = ArrowSchema()
    rc = stream.get_schema(ctypes.byref(stream), ctypes.byref(sch))
    if rc != 0:
      _release_stream_and_schema(stream, sch)
      raise RuntimeError(f"ArrowArrayStream.get_schema failed (code {rc})")
    return stream, sch

  first_stream, first_sch = _open_capsule(obj)
  initial_owner = _ArrowStreamOwner(first_stream, first_sch)
  try:
    col_names, dtypes, nullable, is_struct = _schema_info_from_c_schema(first_sch)
  except BaseException:
    initial_owner.close()
    raise
  single_col_name = col_names[0] if col_names else "value"

  def _factory(selected: tuple[str, ...] | None, _preds: Sequence[Any]) -> Iterator[Table]:
    pair = initial_owner.take()
    if pair is not None:
      stream, sch = pair
    elif rewind_factory is not None:
      stream, sch = _open_capsule(rewind_factory())
    else:
      from .transforms.streaming_plan import NonRewindableStreamError

      raise NonRewindableStreamError("one-shot arrow_array_stream capsule cannot be rewound")
    try:
      while True:
        batch = ArrowArray()
        rc = stream.get_next(ctypes.byref(stream), ctypes.byref(batch))
        if rc != 0:
          err_ptr = stream.get_last_error(ctypes.byref(stream)) if stream.get_last_error else 0
          err = ctypes.c_char_p(err_ptr).value if err_ptr else None
          raise RuntimeError(
            f"ArrowArrayStream.get_next failed (code {rc}): {err}"
            if err
            else f"ArrowArrayStream.get_next failed (code {rc})"
          )
        if not batch.release:
          break
        owner = _ArrowOwner(batch, None)
        imported = _import_array_node(sch, batch, owner)
        if is_struct:
          if isinstance(imported, Table):
            yield imported
          else:
            raise TypeError(f"expected Table batch from struct Arrow stream, got {type(imported).__name__}")
        else:
          nc = (single_col_name,) if (single_col_name in nullable or isinstance(imported, MaskedArray)) else ()
          yield Table({single_col_name: imported}, nc, len(imported))
    finally:
      _release_stream_and_schema(stream, sch)

  return ArrowStreamSource(
    column_names=col_names,
    dtypes=dtypes,
    nullable_columns=nullable,
    batch_iter_factory=_factory,
    rewindable=rewind_factory is not None,
    prefetch=prefetch,
    packed_nulls=packed_nulls,
    close_cb=initial_owner.close,
  )


def scan_parquet(
  path: str | Path,
  *,
  columns: Sequence[str] | None = None,
  batch_size: int | None = None,
  prefetch: int = 2,
  packed_nulls: bool = False,
  predicates: Sequence[Any] = (),
) -> ArrowStreamSource:
  """Open a Parquet file lazily with schema-first specialization, column pushdown, and row-group pruning (#765)."""
  try:
    import pyarrow as pa  # type: ignore[import-not-found]
    import pyarrow.parquet as pq  # type: ignore[import-not-found]
  except ImportError as exc:
    raise ImportError("par.scan_parquet() requires optional dependency `pyarrow`") from exc

  p_str = str(path)
  pf = pq.ParquetFile(p_str)
  pa_schema = pf.schema_arrow
  all_cols = tuple(pa_schema.names)
  dtypes: dict[str, np.dtype | None] = {}
  float_cols: set[str] = set()
  nullable: list[str] = []
  for pa_field in pa_schema:
    if pa.types.is_floating(pa_field.type):
      float_cols.add(pa_field.name)
    try:
      dt = np.dtype(pa_field.type.to_pandas_dtype())
      dtypes[pa_field.name] = dt
      if dt.kind == "f":
        float_cols.add(pa_field.name)
    except Exception:
      dtypes[pa_field.name] = None
    if pa_field.nullable:
      nullable.append(pa_field.name)

  holder: dict[str, Any] = {"src": None}

  def _factory(selected: tuple[str, ...] | None, preds: Sequence[Any]) -> Iterator[Table]:
    src_obj = holder["src"]
    pf_local = pq.ParquetFile(p_str)
    cols_list = list(selected) if selected is not None else list(all_cols)
    meta = pf_local.metadata
    kept_rgs: list[int] = []
    for rg_i in range(meta.num_row_groups):
      rg = meta.row_group(rg_i)
      skip = False
      if preds:
        col_stats: dict[str, tuple[Any, Any, bool]] = {}
        for ci in range(rg.num_columns):
          cm = rg.column(ci)
          cname = cm.path_in_schema.split(".")[0]
          if cm.is_stats_set and cm.statistics is not None and cm.statistics.has_min_max:
            cmin = cm.statistics.min
            cmax = cm.statistics.max
            # Parquet min/max statistics exclude NaNs and do not prove zero NaNs for float columns.
            is_float = cname in float_cols or isinstance(cmin, float) or isinstance(cmax, float)
            col_stats[cname] = (cmin, cmax, True if is_float else False)
        for pred in preds:
          st_t = col_stats.get(pred.column)
          if st_t is not None and not pred.may_match_stats(st_t[0], st_t[1], has_nan=st_t[2]):
            skip = True
            break
      if skip:
        if src_obj is not None:
          src_obj.row_groups_skipped += 1
      else:
        kept_rgs.append(rg_i)
    if not kept_rgs:
      return
    bs = int(batch_size) if batch_size is not None else 65536
    for rb in pf_local.iter_batches(batch_size=bs, row_groups=kept_rgs, columns=cols_list):
      tbl = from_arrow(rb)
      if isinstance(tbl, Table):
        yield tbl

  src = ArrowStreamSource(
    column_names=all_cols,
    dtypes=dtypes,
    nullable_columns=nullable,
    batch_iter_factory=_factory,
    rewindable=True,
    prefetch=prefetch,
    packed_nulls=packed_nulls,
    columns=columns,
    predicates=predicates,
  )
  holder["src"] = src
  return src


API_BASELINE: dict[str, str] = {
  "library": "apache-arrow",
  "target_api": "Arrow C Data Interface 1.0 & Arrow PyCapsule Interface (__arrow_c_array__ / __arrow_c_stream__)",
  "version_strategy": "Protocol-first C ABI via ctypes + PYFUNCTYPE (independent of PyArrow / pandas / Polars release versions)",
}


SUPPORTED_OPERATIONS = SUPPORTED_ARROW_FORMATS
UNSUPPORTED_OPERATIONS = UNSUPPORTED_ARROW_FORMATS


def api_info() -> dict[str, str]:
  """Return the Apache Arrow C Data Interface baseline and compatibility contract."""
  return dict(API_BASELINE)


def supported() -> tuple[str, ...]:
  """Return the Arrow C Data Interface formats supported by Parakeet."""
  return SUPPORTED_ARROW_FORMATS


def unsupported() -> tuple[str, ...]:
  """Return Arrow formats not yet supported by Parakeet."""
  return UNSUPPORTED_ARROW_FORMATS


__all__ = [
  "API_BASELINE",
  "SUPPORTED_OPERATIONS",
  "UNSUPPORTED_OPERATIONS",
  "ARROW_TO_DTYPE",
  "DTYPE_TO_ARROW",
  "SUPPORTED_ARROW_FORMATS",
  "UNSUPPORTED_ARROW_FORMATS",
  "ArrowArray",
  "ArrowArrayStream",
  "ArrowSchema",
  "ArrowStreamSource",
  "DictionaryRemapper",
  "MaskedArray",
  "PackedValidityColumn",
  "RowGroupStats",
  "Table",
  "api_info",
  "from_arrow",
  "from_arrow_stream",
  "is_arrow_c_array",
  "is_arrow_c_stream",
  "pack_validity_bitmap",
  "scan_parquet",
  "supported",
  "to_arrow",
  "to_arrow_stream",
  "to_arrow_stream_batches",
  "unpack_validity_bitmap",
  "unsupported",
]
