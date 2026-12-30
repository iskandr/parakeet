"""Classify Python values into *type keys* plus a flat list of runtime leaves.

A type key captures everything the compiler specialises on (dtypes, ranks,
tuple structure, identities of functions, ...).  The leaves are the values that
are passed to compiled code at call time (scalars and arrays).  The same
routine is used for explicit arguments, default values, closure cells and the
globals a function reads.
"""

from __future__ import annotations

import functools
import mmap
import threading
import types as pytypes
import weakref
from contextlib import contextmanager
from typing import Any

import numpy as np

from ..ndtypes import (
  Bool,
  Float16,
  Float32,
  Float64,
  Int8,
  Int16,
  Int32,
  Int64,
  ScalarType,
  StaticInt,
  UInt8,
  UInt16,
  UInt32,
  UInt64,
  WeakBool,
  WeakFloat,
  WeakInt,
  from_dtype,
  is_supported_dtype,
)
from ..syntax.records import (
  ComplexArrayRecord,
  ComplexScalarRecord,
  ComplexTypeVal,
  RecordArrayRecord,
  StructuredRecord,
  record_type,
)

Key = tuple

_NONE_KEY: Key = ("n",)
_ELLIPSIS_KEY: Key = ("e",)
_WEAK_INT: Key = ("s", WeakInt)
_WEAK_FLOAT: Key = ("s", WeakFloat)
_WEAK_BOOL: Key = ("s", WeakBool)

_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1


_active = threading.local()


class Ref:
  """Hashable identity wrapper for static Python objects inside keys."""

  __slots__ = ("obj",)

  def __init__(self, obj: Any):
    self.obj = obj

  def __hash__(self) -> int:
    return id(self.obj)

  def __eq__(self, other: object) -> bool:
    return isinstance(other, Ref) and other.obj is self.obj

  def __repr__(self) -> str:
    return f"Ref({getattr(self.obj, '__name__', self.obj)!r})"


class Unsupported(TypeError):
  """Raised by :func:`classify` for values Parakeet cannot accept."""


#: Python functions that have a staged implementation (filled in by
#: :mod:`parakeet.lib`); these must never be compiled from their own source
STAGED: dict = {}

#: one representative function object per code object, so that a
#: ``("fn", code, ...)`` key can be turned back into source
CODE_FUNCTIONS: dict[pytypes.CodeType, pytypes.FunctionType] = {}


_ABSTRACT_NP_TYPES = (
  np.generic,
  np.number,
  np.inexact,
  np.floating,
  np.integer,
  np.signedinteger,
  np.unsignedinteger,
  np.complexfloating,
  np.flexible,
  np.character,
)


def type_value(obj: Any) -> ScalarType | ComplexTypeVal | type | None:
  """Normalise a dtype-like object; ``None`` if ``obj`` is not one."""
  if obj is bool or obj is int or obj is float:
    return obj
  if obj is complex:
    return ComplexTypeVal(Float64, weak=True)
  if isinstance(obj, type) and obj in _ABSTRACT_NP_TYPES:
    return None
  if isinstance(obj, np.dtype) or (isinstance(obj, type) and issubclass(obj, np.generic)):
    dt = np.dtype(obj)
    if dt.kind == "c":
      if dt.itemsize == 8:
        return ComplexTypeVal(Float32)
      if dt.itemsize == 16:
        return ComplexTypeVal(Float64)
      raise Unsupported(f"complex dtype {dt.name} is not supported; use np.complex64 or np.complex128")
    try:
      return from_dtype(obj)
    except TypeError as e:
      raise Unsupported(str(e)) from None
  return None


def _convert_array(arr: np.ndarray) -> np.ndarray:
  dt = arr.dtype
  if is_supported_dtype(dt.newbyteorder("=")):
    # right dtype but wrong byte order or alignment
    return np.require(arr, dtype=dt.newbyteorder("="), requirements=["A", "C"])
  if dt.kind == "f" and dt.itemsize > 8:
    raise Unsupported(
      f"arrays of dtype {dt.name} (extended precision) are not supported; convert with .astype(np.float64)"
    )
  if dt.kind == "c":
    raise Unsupported(
      f"complex arrays (dtype {dt.name}) are not supported; pass the real and imaginary parts separately"
    )
  if dt.kind == "O":
    raise Unsupported(
      "object arrays are not supported (this often means a ragged nested list or a list mixing arrays and scalars)"
    )
  raise Unsupported(f"arrays of dtype {dt.name} are not supported")


_C_ORDERS = tuple(tuple(range(r)) for r in range(16))
_F_ORDERS = tuple(tuple(range(r - 1, -1, -1)) for r in range(16))
_C_LAYOUTS = tuple(("P", o) for o in _C_ORDERS)
_F_LAYOUTS = tuple(("P", o) for o in _F_ORDERS)
_ALL_FALSE = tuple((False,) * r for r in range(16))

# Native NumPy dtype -> (ScalarType, itemsize). Only native, non-structured
# scalar dtypes are stored here (NumPy dtype equality/hash distinguishes
# byteorder, so non-native dtypes miss and fall back to conversion).
_DTYPE_TO_ELT: dict[np.dtype, tuple[ScalarType, int]] = {
  np.dtype(np.bool_): (Bool, 1),
  np.dtype(np.int8): (Int8, 1),
  np.dtype(np.int16): (Int16, 2),
  np.dtype(np.int32): (Int32, 4),
  np.dtype(np.int64): (Int64, 8),
  np.dtype(np.uint8): (UInt8, 1),
  np.dtype(np.uint16): (UInt16, 2),
  np.dtype(np.uint32): (UInt32, 4),
  np.dtype(np.uint64): (UInt64, 8),
  np.dtype(np.float16): (Float16, 2),
  np.dtype(np.float32): (Float32, 4),
  np.dtype(np.float64): (Float64, 8),
}


def _lookup_dtype_elt(dt: np.dtype) -> ScalarType | None:
  info = _DTYPE_TO_ELT.get(dt)
  if info is not None:
    return info[0]
  if is_supported_dtype(dt):
    elt = from_dtype(dt)
    _DTYPE_TO_ELT[dt] = (elt, dt.itemsize)
    return elt
  return None


_ADAPTER_CACHE: dict[int, tuple[weakref.ref, Any]] = {}


def _resolve_adapter(t: type):
  for base in t.__mro__:
    family = base.__module__.partition(".")[0]
    if (family == "ase" and base.__name__ == "Atoms") or (
      family == "biotite" and base.__name__ in ("AtomArray", "AtomArrayStack")
    ):
      from ..atomistic import from_atoms

      return from_atoms
    if family == "rdkit" and base.__name__ in ("Mol", "ExplicitBitVect"):
      from ..atomistic import from_fingerprint, from_molecules

      return from_molecules if base.__name__ == "Mol" else from_fingerprint
    if family == "awkward" and base.__name__ == "Array":
      from ..sequence_inputs import from_awkward

      return from_awkward
    if family == "biotite" and base.__name__ == "Alignment" and base.__module__.startswith("biotite.sequence.align"):
      from ..sequence_inputs import from_sequence_alignment

      return from_sequence_alignment
    if family == "torch_geometric" and base.__name__ == "Data":
      from ..atomistic import from_graph

      return from_graph
  # Biotite stores integer alphabet indices. Keep the original symbol order in
  # the key before generic record and NumPy protocols can erase the encoding.
  if any(
    base.__name__ == "Sequence" and base.__module__.split(".")[:2] == ["biotite", "sequence"] for base in t.__mro__
  ):
    from ..encoded import from_biotite_sequence

    return from_biotite_sequence
  if any(
    base.__module__.startswith("scipy.sparse.") and base.__name__ in ("spmatrix", "sparray") for base in t.__mro__
  ):
    from ..sparse import from_scipy

    return from_scipy
  if any(base.__module__.partition(".")[0] == "anndata" and base.__name__ == "AnnData" for base in t.__mro__):
    from ..sparse import from_anndata

    return from_anndata
  if any(base.__module__.startswith("xarray.") and base.__name__ in ("DataArray", "Dataset") for base in t.__mro__):
    from ..xarray import from_xarray

    return from_xarray
  if any(base.__name__ == "Module" and base.__module__ == "torch.nn.modules.module" for base in t.__mro__):
    from ..torch_modules import from_module

    return from_module
  if any(base.__name__ == "Tensor" and base.__module__ == "torch" for base in t.__mro__):
    from ..torch import from_torch

    return from_torch
  return None


def _adapter_for_type(t: type):
  cid = id(t)
  entry = _ADAPTER_CACHE.get(cid)
  if entry is not None and entry[0]() is t:
    return entry[1]
  adapter = _resolve_adapter(t)

  def _cleanup(ref, _cid=cid):
    cur = _ADAPTER_CACHE.get(_cid)
    if cur is not None and cur[0] is ref:
      _ADAPTER_CACHE.pop(_cid, None)

  try:
    _ADAPTER_CACHE[cid] = (weakref.ref(t, _cleanup), adapter)
  except TypeError:
    pass
  return adapter


def classify_layout(arr: np.ndarray) -> tuple:
  """Classify an array's memory layout into the 4-state LayoutKey lattice:

  - ``("P", order)``: packed (dense, zero gaps) with axes ordered outermost to
    innermost; ``C`` is ``("P", (0, 1, ..., r-1))`` and ``F`` / ``A.T`` is
    ``("P", (r-1, ..., 0))``. Zero runtime strides are passed.
  - ``("U", axis)``: general outer runtime strides, statically unit stride (1)
    on ``axis`` (e.g. pitched slices ``A[:, :k]`` or broadcast/reversed outer
    views with contiguous inner rows).
  - ``("S",)``: general discontiguous layout; all strides passed at runtime.
  """
  ndim = arr.ndim
  flags = arr.flags
  if flags.c_contiguous:
    return _C_LAYOUTS[ndim] if ndim < 16 else ("P", tuple(range(ndim)))
  if flags.f_contiguous:
    return _F_LAYOUTS[ndim] if ndim < 16 else ("P", tuple(range(ndim - 1, -1, -1)))

  shape = arr.shape
  strides = arr.strides
  itemsize = arr.itemsize

  # Check for dense permuted layouts (e.g. NHWC, (B, H, T, D) attention views) up to rank 4.
  if ndim <= 4 and arr.size > 0:
    non_unit = [k for k in range(ndim) if shape[k] > 1]
    if non_unit and all(strides[k] > 0 for k in non_unit):
      non_unit.sort(key=lambda k: (-strides[k], k))
      expected = itemsize
      packed = True
      for ax in reversed(non_unit):
        if strides[ax] != expected:
          packed = False
          break
        expected *= shape[ax]
      if packed:
        unit_axes = [k for k in range(ndim) if shape[k] == 1]
        return ("P", tuple(unit_axes + non_unit))

  # Pitched / strided array with a statically unit-stride non-unit axis (prefer innermost).
  for k in range(ndim - 1, -1, -1):
    if shape[k] > 1 and strides[k] == itemsize:
      return ("U", k)

  return ("S",)


def describe_layout(layout, rank: int) -> str:
  """Format a LayoutKey suffix for human-readable type descriptions."""
  if layout == "C":
    return ""
  if layout == "S":
    return ", strided"
  kind = layout[0]
  if kind == "P":
    order = layout[1]
    c_order = _C_ORDERS[rank] if rank < 16 else tuple(range(rank))
    if order == c_order:
      return ""
    f_order = _F_ORDERS[rank] if rank < 16 else tuple(range(rank - 1, -1, -1))
    if rank >= 2 and order == f_order:
      return ", F"
    return f", packed{order}"
  if kind == "U":
    return f", unit_axis={layout[1]}"
  return ", strided"


def _classify_function(value: pytypes.FunctionType, leaves: list, fixups: list | None) -> Key:
  if value in STAGED:
    return ("o", Ref(value))
  code = value.__code__
  cells = value.__closure__
  if not cells:
    return ("fn", code, id(value.__globals__), Ref(value))
  if code not in CODE_FUNCTIONS:
    CODE_FUNCTIONS[code] = value
  active = _active.__dict__.setdefault("functions", set())
  if id(value) in active:  # a closure that (indirectly) refers to itself
    return ("fn", code, id(value.__globals__), Ref(value))
  active.add(id(value))
  try:
    cell_keys = []
    for name, cell in zip(code.co_freevars, cells):
      try:
        contents = cell.cell_contents
      except ValueError:
        cell_keys.append((name, ("unbound",)))
        continue
      cell_keys.append((name, classify(contents, leaves, fixups)))
    def_keys = tuple(classify(d, leaves, fixups) for d in value.__defaults__) if value.__defaults__ else ()
    kwdef_keys = (
      tuple((k, classify(v, leaves, fixups)) for k, v in value.__kwdefaults__.items()) if value.__kwdefaults__ else ()
    )
  finally:
    active.discard(id(value))
  if def_keys or kwdef_keys:
    return ("fn", code, id(value.__globals__), tuple(cell_keys), def_keys, kwdef_keys)
  return ("fn", code, id(value.__globals__), tuple(cell_keys))


class _DeferredCopy:
  """Deferred contiguous/aligned copy of an interleaved or unaligned NumPy array leaf.

  Avoids eagerly deinterleaving/copying dead fields of external NumPy structured
  AoS arrays before ``Specialization.live_fields`` confirms the leaf is live.
  """

  __slots__ = ("original", "dtype", "shape", "ndim", "size", "itemsize", "nbytes", "strides", "_materialized")

  def __init__(self, original: np.ndarray, dtype: np.dtype) -> None:
    self.original = original
    self.dtype = np.dtype(dtype)
    self.shape = original.shape
    self.ndim = original.ndim
    self.size = original.size
    self.itemsize = self.dtype.itemsize
    self.nbytes = self.size * self.itemsize
    # Exact C-contiguous byte strides this leaf will have if materialized.
    st: list[int] = [0] * self.ndim
    acc = self.itemsize
    for k in range(self.ndim - 1, -1, -1):
      st[k] = acc
      acc *= self.shape[k]
    self.strides = tuple(st)
    self._materialized: np.ndarray | None = None

  @property
  def materialized(self) -> bool:
    return self._materialized is not None

  def materialize(self) -> np.ndarray:
    arr = self._materialized
    if arr is None:
      if self.original.dtype == self.dtype and self.original.flags.aligned:
        arr = np.ascontiguousarray(self.original)
      else:
        arr = np.require(self.original, dtype=self.dtype, requirements=["A", "C"])
      if not self.original.flags.writeable:
        arr.setflags(write=False)
      self._materialized = arr
    return arr


@contextmanager
def defer_copy_scope():
  """Defer contiguous/aligned copies of interleaved AoS fields until ``LiveFields`` pruning."""
  prev = getattr(_active, "defer_copies", None)
  if prev is not None:
    yield prev
    return
  dedup: dict[tuple, _DeferredCopy] = {}
  _active.defer_copies = dedup
  try:
    yield dedup
  finally:
    _active.defer_copies = None


def _make_deferred_copy(original: np.ndarray, target_dt: np.dtype) -> _DeferredCopy | None:
  dedup = getattr(_active, "defer_copies", None)
  if dedup is None:
    return None
  dt = np.dtype(target_dt)
  key = (original.ctypes.data, original.shape, original.strides, dt, bool(original.flags.writeable))
  dc = dedup.get(key)
  if dc is None:
    dc = _DeferredCopy(original, dt)
    dedup[key] = dc
  return dc


@contextmanager
def adapt_scope():
  """Scope per-call boundary adaptation so aliased one-shot streams are materialized once."""
  prev = getattr(_active, "adapted", None)
  if prev is not None:
    yield prev
    return
  cache: dict[int, tuple[Any, Any]] = {}
  _active.adapted = cache
  try:
    yield cache
  finally:
    _active.adapted = None


def classify(value: Any, leaves: list, fixups: list | None = None) -> Key:
  """Return the type key of ``value`` and append its runtime leaves to ``leaves``.

  ``fixups`` (if given) collects ``(original, converted)`` array pairs for
  inputs that had to be copied into a supported layout, so the caller can copy
  mutations back.
  """
  t = type(value)
  if t is np.ndarray:
    dt = value.dtype
    info = _DTYPE_TO_ELT.get(dt)
    if info is not None:
      elt, itemsize = info
      flags = value.flags
      if flags.aligned:
        if flags.c_contiguous:
          leaves.append(value)
          shape = value.shape
          ndim = len(shape)
          return (
            "a",
            elt,
            ndim,
            _C_LAYOUTS[ndim] if ndim < 16 else ("P", tuple(range(ndim))),
            _ALL_FALSE[ndim] if (ndim < 16 and 1 not in shape) else tuple(d == 1 for d in shape),
          )
        for s in value.strides:
          if s % itemsize:
            # e.g. a field of a structured array: defer copy until LiveFields confirms liveness
            dc = _make_deferred_copy(value, dt) if fixups is not None else None
            if dc is not None:
              fixups.append((value, dc))
              leaves.append(dc)
              shape = value.shape
              ndim = len(shape)
              return (
                "a",
                elt,
                ndim,
                _C_LAYOUTS[ndim] if ndim < 16 else ("P", tuple(range(ndim))),
                _ALL_FALSE[ndim] if (ndim < 16 and 1 not in shape) else tuple(d == 1 for d in shape),
              )
            converted = np.ascontiguousarray(value)
            if fixups is not None:
              fixups.append((value, converted))
            value = converted
            break
        leaves.append(value)
        shape = value.shape
        ndim = len(shape)
        return (
          "a",
          elt,
          ndim,
          classify_layout(value),
          _ALL_FALSE[ndim] if (ndim < 16 and 1 not in shape) else tuple(d == 1 for d in shape),
        )
    if dt.names is not None:
      rec = StructuredRecord(dt, dt.names, value.ndim)
      return ("rec", rec, classify(rec.values(value), leaves, fixups))
    if dt.kind == "c":
      if dt.name not in ("complex64", "complex128") or not dt.isnative or not value.flags.aligned:
        target_dt = np.dtype(np.complex64) if dt.itemsize <= 8 else np.dtype(np.complex128)
        converted = np.ascontiguousarray(value, dtype=target_dt)
        if fixups is not None:
          fixups.append((value, converted))
        value = converted
        dt = target_dt
      rec = ComplexArrayRecord(dt, value.ndim)
      return ("rec", rec, classify(rec.values(value), leaves, fixups))
    elt = _lookup_dtype_elt(dt)
    if elt is None or not value.flags.aligned or not dt.isnative:
      native_dt = dt.newbyteorder("=")
      if fixups is not None and is_supported_dtype(native_dt):
        dc = _make_deferred_copy(value, native_dt)
        if dc is not None:
          fixups.append((value, dc))
          leaves.append(dc)
          n_elt = _lookup_dtype_elt(native_dt)
          shape = value.shape
          ndim = len(shape)
          return (
            "a",
            n_elt,
            ndim,
            _C_LAYOUTS[ndim] if ndim < 16 else ("P", tuple(range(ndim))),
            _ALL_FALSE[ndim] if (ndim < 16 and 1 not in shape) else tuple(d == 1 for d in shape),
          )
      converted = _convert_array(value)
      if fixups is not None:
        fixups.append((value, converted))
      value = converted
      elt = _lookup_dtype_elt(value.dtype)
    if not value.flags.c_contiguous:
      itemsize = value.itemsize
      for s in value.strides:
        if s % itemsize:
          # e.g. a field of a structured array: defer copy until LiveFields confirms liveness
          dc = _make_deferred_copy(value, value.dtype) if fixups is not None else None
          if dc is not None:
            fixups.append((value, dc))
            leaves.append(dc)
            shape = value.shape
            ndim = len(shape)
            return (
              "a",
              elt,
              ndim,
              _C_LAYOUTS[ndim] if ndim < 16 else ("P", tuple(range(ndim))),
              _ALL_FALSE[ndim] if (ndim < 16 and 1 not in shape) else tuple(d == 1 for d in shape),
            )
          converted = np.ascontiguousarray(value)
          if fixups is not None:
            fixups.append((value, converted))
          value = converted
          break
    leaves.append(value)
    shape = value.shape
    ndim = len(shape)
    return (
      "a",
      elt,
      ndim,
      classify_layout(value),
      _ALL_FALSE[ndim] if (ndim < 16 and 1 not in shape) else tuple(d == 1 for d in shape),
    )
  if getattr(t, "__parakeet_record_array__", False):
    rec = RecordArrayRecord(value._cls, value._names, len(value._shape), value._dtype)
    return ("rec", rec, classify(tuple(value._fields[n] for n in value._names), leaves, fixups))
  if getattr(t, "__parakeet_device_array__", False):
    dt = value.dtype
    info = _DTYPE_TO_ELT.get(dt)
    elt = info[0] if info is not None else _lookup_dtype_elt(dt)
    if elt is None:
      return classify(value.numpy(), leaves, fixups)
    leaves.append(value)
    shape = value.shape
    ndim = len(shape)
    return (
      "a",
      elt,
      ndim,
      _C_LAYOUTS[ndim] if (ndim < 16 and value._c_contig) else classify_layout(value._host),
      _ALL_FALSE[ndim] if (ndim < 16 and 1 not in shape) else tuple(d == 1 for d in shape),
    )
  if t is float:
    leaves.append(value)
    return _WEAK_FLOAT
  if t is int:
    if not _INT64_MIN <= value <= _INT64_MAX:
      raise Unsupported(f"integer {value} does not fit in 64 bits")
    leaves.append(value)
    return _WEAK_INT
  if t is bool:
    leaves.append(value)
    return _WEAK_BOOL
  if value is None:
    return _NONE_KEY
  if t is tuple:
    return ("t", *[classify(v, leaves, fixups) for v in value])
  if t is str:
    return ("str", value)
  if t is pytypes.FunctionType:
    if hasattr(value, "__parakeet_fn__"):
      return classify(value.__parakeet_fn__, leaves, fixups)
    return _classify_function(value, leaves, fixups)
  if t is pytypes.ModuleType or t is pytypes.BuiltinFunctionType or t is np.ufunc:
    if hasattr(value, "__parakeet_fn__"):
      return classify(value.__parakeet_fn__, leaves, fixups)
    return ("o", Ref(value))
  if t is type:
    tv = type_value(value)
    if tv is not None:
      return ("ty", tv)
    if hasattr(value, "__parakeet_fn__"):
      return classify(value.__parakeet_fn__, leaves, fixups)
    return ("o", Ref(value))
  if t is complex:
    rec = ComplexScalarRecord(np.dtype(np.complex128), python_complex=True)
    return ("rec", rec, classify((float(value.real), float(value.imag)), leaves, fixups))
  if t is StaticInt:
    if not _INT64_MIN <= value <= _INT64_MAX:
      raise Unsupported(f"static integer {value} does not fit in 64 bits")
    return ("literal_int", int(value))
  if isinstance(value, int):  # covers IntEnum / IntFlag as well as int subclasses
    iv = int(value)
    if not _INT64_MIN <= iv <= _INT64_MAX:
      raise Unsupported(f"integer {iv} does not fit in 64 bits")
    leaves.append(iv)
    return _WEAK_INT
  if isinstance(value, (bytes, bytearray, memoryview, mmap.mmap)):
    mv = value if isinstance(value, memoryview) else memoryview(value)
    try:
      arr = np.asarray(mv)
    except Exception:  # noqa: BLE001 - unusual memoryview format
      arr = np.frombuffer(mv, dtype=np.uint8)
    if arr.dtype.kind not in "biuf" and arr.dtype.names is None:
      arr = np.frombuffer(mv, dtype=np.uint8)
    return classify(arr, leaves, fixups)
  if (t.__name__ == "Tensor" and t.__module__ == "torch") or (
    t.__name__ == "Parameter" and t.__module__ == "torch.nn.parameter"
  ):
    from ..torch import from_torch

    return classify(from_torch(value), leaves, fixups)
  if isinstance(value, np.datetime64):
    from ..labeled_time import timestamp

    return classify(timestamp(value), leaves, fixups)
  if isinstance(value, np.generic):
    dt = value.dtype
    info = _DTYPE_TO_ELT.get(dt)
    if info is not None:
      leaves.append(value)
      return ("s", info[0])
    if isinstance(value, np.complexfloating):
      cdt = np.dtype(np.complex64) if dt.itemsize <= 8 else np.dtype(np.complex128)
      rec = ComplexScalarRecord(cdt, python_complex=False)
      return ("rec", rec, classify(rec.values(value), leaves, fixups))
    elt = _lookup_dtype_elt(dt)
    if elt is None:
      raise Unsupported(f"scalars of type {type(value).__name__} are not supported")
    leaves.append(value)
    return ("s", elt)
  if isinstance(value, np.ndarray):
    if isinstance(value, np.ma.MaskedArray):
      raise Unsupported("masked arrays are not supported; pass .data and .mask separately")
    return classify(np.asarray(value), leaves, fixups)
  if t is list:
    if value and type(value[0]).__module__.startswith("biotite.sequence"):
      from ..sequence_inputs import from_sequence_rows

      if not all(
        any(c.__name__ == "Sequence" and c.__module__.startswith("biotite.sequence") for c in type(item).__mro__)
        for item in value
      ):
        raise Unsupported("a sequence batch must contain only Biotite sequences")
      return classify(from_sequence_rows(value), leaves, fixups)
    if value and type(value[0]) is str and all(type(s) is str and s.isascii() for s in value):
      # Check rows before joining so one non-ASCII row cannot widen a whole
      # batch. The general path below reports the position within that row.
      from ..ragged import RaggedArray

      offsets = np.empty(len(value) + 1, dtype=np.int64)
      offsets[0] = 0
      offsets[1:] = np.fromiter(map(len, value), dtype=np.int64, count=len(value))
      np.cumsum(offsets, out=offsets)
      # Release the joined string before making the writable copy.
      data = np.frombuffer("".join(value).encode("ascii"), dtype=np.uint8).copy()
      return classify(RaggedArray(data, offsets), leaves, fixups)
    if value and all(isinstance(s, (str, bytes)) for s in value):
      try:
        raw = [s.encode("ascii") if isinstance(s, str) else s for s in value]
      except UnicodeEncodeError as e:
        raise Unsupported(f"string sequence arguments must be ASCII: {e}") from None
      from ..ragged import RaggedArray

      offsets = np.empty(len(raw) + 1, dtype=np.int64)
      offsets[0] = 0
      np.cumsum([len(b) for b in raw], out=offsets[1:])
      rag = RaggedArray(np.frombuffer(b"".join(raw), dtype=np.uint8).copy(), offsets)
      return classify(rag, leaves, fixups)
    try:
      arr = np.asarray(value)
    except ValueError as e:
      raise Unsupported(f"cannot convert list argument to an array: {e}") from None
    if arr.size == 0 and arr.dtype == np.float64 and arr.ndim == 1:
      arr = np.empty(0, dtype=np.float64)
    return classify(arr, leaves, fixups)
  adapter = _adapter_for_type(t)
  if adapter is not None:
    return classify(adapter(value), leaves, fixups)
  if record := record_type(value):
    active_recs = _active.__dict__.setdefault("records", set())
    oid = id(value)
    if oid in active_recs:
      raise Unsupported(f"cyclic object reference in {type(value).__qualname__} cannot be passed to compiled code")
    active_recs.add(oid)
    try:
      return ("rec", record, classify(record.values(value), leaves, fixups))
    finally:
      active_recs.discard(oid)
  if isinstance(value, tuple):
    return ("t", *[classify(v, leaves, fixups) for v in value])
  if t in (set, frozenset):
    items = []
    for item in value:
      if isinstance(item, np.generic):
        item = item.item()
      if type(item) not in (bool, int, float, str) and item is not None:
        raise Unsupported(f"compile-time sets only support scalar/string constants, got {type(item).__name__}")
      items.append((type(item).__name__, item))
    return ("set", frozenset(items))
  if t is slice:
    return (
      "sl",
      classify(value.start, leaves, fixups),
      classify(value.stop, leaves, fixups),
      classify(value.step, leaves, fixups),
    )
  if value is Ellipsis:
    return _ELLIPSIS_KEY
  if t is range:
    leaves.extend((value.start, value.stop, value.step))
    return ("r",)
  tv = type_value(value)
  if tv is not None:
    return ("ty", tv)
  if hasattr(value, "__parakeet_fn__"):  # a @jit wrapper: use the wrapped function
    return classify(value.__parakeet_fn__, leaves, fixups)
  if isinstance(value, functools.partial):
    return (
      "partial",
      classify(value.func, leaves, fixups),
      classify(value.args, leaves, fixups),
      classify(dict(value.keywords), leaves, fixups),
    )
  if isinstance(value, pytypes.MethodType):
    if record_type(value.__self__) is not None:
      return (
        "bm",
        classify(value.__func__, leaves, fixups),
        classify(value.__self__, leaves, fixups),
      )
    raise Unsupported(
      f"bound methods ({value.__qualname__}) cannot be compiled; use a plain function, dataclass, or NamedTuple instead"
    )
  if callable(value) or isinstance(value, pytypes.ModuleType):
    return ("o", Ref(value))
  # Direct pandas DataFrame / Series ingestion (pandas 2.x and 3+, zero eager pandas import)
  mod = getattr(t, "__module__", "") or ""
  if (mod == "pandas" or mod.startswith("pandas.")) and t.__name__ in ("DataFrame", "Series", "Categorical"):
    from ..pandas import _import_pandas_column, from_pandas

    try:
      converted = _import_pandas_column(value) if t.__name__ == "Categorical" else from_pandas(value)
    except Exception as e:  # noqa: BLE001
      raise Unsupported(f"could not import pandas {t.__name__}: {e}") from None
    return classify(converted, leaves, fixups)
  # Apache Arrow C Data / PyCapsule Interface (PyArrow, Polars, DuckDB, nanoarrow)
  if hasattr(value, "__arrow_c_array__") or hasattr(value, "__arrow_c_stream__"):
    adapted = getattr(_active, "adapted", None)
    oid = id(value)
    if adapted is not None and oid in adapted and adapted[oid][0] is value:
      return classify(adapted[oid][1], leaves, fixups)
    from ..arrow import from_arrow

    try:
      converted = from_arrow(value)
    except Exception as e:  # noqa: BLE001 - foreign Arrow exporters can raise anything
      raise Unsupported(f"could not import Arrow object {type(value).__module__}.{type(value).__name__}: {e}") from None
    if adapted is not None:
      adapted[oid] = (value, converted)
    return classify(converted, leaves, fixups)
  # last resort: anything that can present itself as a numeric array
  if hasattr(value, "__array__") or hasattr(value, "__array_interface__"):
    try:
      arr = np.asarray(value)
    except Exception as e:  # noqa: BLE001 - foreign __array__ can raise anything
      raise Unsupported(
        f"could not convert {type(value).__module__}.{type(value).__name__} to a "
        f"NumPy array ({e}); move it to host memory first (e.g. tensor.cpu())"
      ) from None
    if arr.dtype.kind in "biuf":
      return classify(arr, leaves, fixups)
  raise Unsupported(
    f"values of type {type(value).__module__}.{type(value).__qualname__} cannot be passed to compiled code"
  )


def describe(key: Key) -> str:
  """Human-readable rendering of a type key (for messages and ``repr``)."""
  tag = key[0]
  if tag == "s":
    t = key[1]
    return {"b": "bool", "i": "int", "u": "int", "f": "float"}[t.kind] if t.weak else t.name
  if tag == "c":
    return f"{describe(('s', key[1]))}={key[2]!r}"
  if tag == "a":
    return f"array[{key[1].name}, {key[2]}d{describe_layout(key[3], key[2])}]"
  if tag == "rec":
    return key[1].cls.__name__ + describe(key[2])
  if tag == "t":
    return "(" + ", ".join(describe(k) for k in key[1:]) + ("," if len(key) == 2 else "") + ")"
  if tag == "n":
    return "None"
  if tag == "str":
    return repr(key[1])
  if tag == "set":
    return f"set({len(key[1])})"
  if tag == "fn":
    return f"<function {key[1].co_name}>"
  if tag == "bm":
    return f"<bound method {describe(key[1])} of {describe(key[2])}>"
  if tag == "partial":
    return f"partial({describe(key[1])})"
  if tag == "ty":
    return f"<type {getattr(key[1], 'name', None) or key[1].__name__}>"
  if tag == "o":
    return repr(key[1])
  if tag == "sl":
    return "slice"
  if tag == "r":
    return "range"
  if tag == "e":
    return "..."
  return str(key)


def count_leaves(key: Key) -> int:
  tag = key[0]
  if tag in ("s", "a"):
    return 1
  if tag == "r":
    return 3
  if tag == "rec":
    return count_leaves(key[2])
  if tag in ("t",):
    return sum(count_leaves(k) for k in key[1:])
  if tag == "bm":
    return count_leaves(key[1]) + count_leaves(key[2])
  if tag == "partial":
    return count_leaves(key[1]) + count_leaves(key[2]) + count_leaves(key[3])
  if tag == "sl":
    return sum(count_leaves(k) for k in key[1:])
  if tag == "fn" and isinstance(key[3], tuple):
    n = sum(count_leaves(k) for _, k in key[3])
    if len(key) > 4:
      n += sum(count_leaves(k) for k in key[4])
      n += sum(count_leaves(k) for _, k in key[5])
    return n
  return 0


def with_static_leaves(key: Key, leaves: list, static: frozenset[int], _pos: list | None = None) -> Key:
  """Rewrite ``key`` so that the scalar leaves whose indices are in ``static``
  become compile-time constants (``("c", type, value)``).  An entry
  ``(index, k)`` does the same for dimension ``k`` of the array leaf ``index``."""
  pos = _pos if _pos is not None else [0]
  tag = key[0]
  if tag == "s":
    i = pos[0]
    pos[0] += 1
    if i in static:
      v = leaves[i]
      return ("c", key[1], v.item() if isinstance(v, np.generic) else v)
    return key
  if tag == "a":
    i = pos[0]
    pos[0] += 1
    fixed = tuple(int(leaves[i].shape[k]) if (i, k) in static else None for k in range(key[2]))
    if any(d is not None for d in fixed):
      return (*key[:5], fixed)
    return key
  if tag == "r":
    i = pos[0]
    pos[0] += 3
    return key
  if tag == "rec":
    return (tag, key[1], with_static_leaves(key[2], leaves, static, pos))
  if tag in ("t", "sl"):
    return (tag, *[with_static_leaves(k, leaves, static, pos) for k in key[1:]])
  if tag == "bm":
    return (
      tag,
      with_static_leaves(key[1], leaves, static, pos),
      with_static_leaves(key[2], leaves, static, pos),
    )
  if tag == "partial":
    return (
      tag,
      with_static_leaves(key[1], leaves, static, pos),
      with_static_leaves(key[2], leaves, static, pos),
      with_static_leaves(key[3], leaves, static, pos),
    )
  if tag == "fn" and isinstance(key[3], tuple):
    cells = tuple((n, with_static_leaves(k, leaves, static, pos)) for n, k in key[3])
    if len(key) > 4:
      defs = tuple(with_static_leaves(k, leaves, static, pos) for k in key[4])
      kwdefs = tuple((n, with_static_leaves(k, leaves, static, pos)) for n, k in key[5])
      return (tag, key[1], key[2], cells, defs, kwdefs)
    return (tag, key[1], key[2], cells)
  return key
