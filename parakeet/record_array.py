"""Transparent structure-of-arrays (SoA) container :class:`RecordArray`.

Implements the recursive product-type isomorphism::

    Array[Record(f1: T1, ..., fk: Tk), D]  ≅  Record(f1: Array[T1, D], ..., fk: Array[T1, D])

for ``@par.record`` classes, ``@dataclass`` types, ``NamedTuple`` types,
``SimpleNamespace``, and ordinary user-defined Python record classes —
including arbitrarily nested records (e.g. ``Edge(src=Point(x, y), dst=Point(x, y), w=...)``).

Field buffers stay contiguous and device-resident (CPU ``np.ndarray`` or GPU
``DeviceArray``) across ``@par.jit`` boundaries with zero copies, zero AoS↔SoA
transposes, and zero host synchronizations. External non-Parakeet code calling
``np.asarray(arr)`` materializes a structured NumPy AoS array lazily on demand.
"""

from __future__ import annotations

import math
from collections import namedtuple
from dataclasses import dataclass, is_dataclass
from dataclasses import fields as dataclass_fields
from typing import Any

import numpy as np

from .syntax.records import Record, record_type

_SYNTH_TUPLE_CACHE: dict[tuple[str, ...], type] = {}


def _synthetic_record_cls(names: tuple[str, ...]) -> type:
  cls = _SYNTH_TUPLE_CACHE.get(names)
  if cls is None:
    safe_names = [n if n.isidentifier() else f"f_{i}" for i, n in enumerate(names)]
    cls = namedtuple("StructuredRecordRow", safe_names)
    _SYNTH_TUPLE_CACHE[names] = cls
  return cls


def _record_cls_field_names(cls: type) -> tuple[str, ...] | None:
  if issubclass(cls, tuple) and isinstance(getattr(cls, "_fields", None), tuple):
    return tuple(cls._fields)
  if is_dataclass(cls):
    return tuple(f.name for f in dataclass_fields(cls))
  return None


def _is_device_array(v: Any) -> bool:
  return bool(getattr(type(v), "__parakeet_device_array__", False))


def _is_record_array(v: Any) -> bool:
  return bool(getattr(type(v), "__parakeet_record_array__", False))


def _field_leading_shape(v: Any, rank: int) -> tuple[int, ...]:
  return tuple(int(d) for d in v.shape[:rank])


def _field_dtype_spec(v: Any, rank: int) -> tuple[np.dtype, tuple[int, ...]]:
  if _is_record_array(v):
    sub_shape = tuple(int(d) for d in v.shape[rank:])
    return v.dtype, sub_shape
  dt = np.dtype(v.dtype)
  sub_shape = tuple(int(d) for d in v.shape[rank:])
  return dt, sub_shape


def _normalize_field_buffer(v: Any) -> Any:
  if _is_record_array(v) or _is_device_array(v):
    return v
  if isinstance(v, np.ndarray):
    if v.dtype.names is not None:
      return RecordArray.from_structured(v)
    return v
  if isinstance(v, (list, tuple)) and v and record_type(v[0]) is not None:
    return RecordArray.from_records(v)
  return np.asarray(v)


@dataclass(frozen=True)
class _DomainIndexInfo:
  """Validated domain-index metadata kept separate from the raw NumPy index tokens."""

  items: tuple[Any, ...]
  explicit_axes: int
  has_ellipsis: bool
  is_scalar: bool
  result_rank: int
  is_trivial_full_slice: bool


def _classify_index_token(item: Any) -> tuple[int, str, int]:
  """Return ``(consumed_domain_axes, kind, adv_rank)`` for a single index token."""
  if item is None:
    return (0, "newaxis", 0)
  if item is Ellipsis:
    return (0, "ellipsis", 0)
  if isinstance(item, (bool, np.bool_)):
    return (0, "adv_bool", 1)
  if isinstance(item, slice):
    return (1, "slice", 0)
  if isinstance(item, (int, np.integer)):
    return (1, "scalar_int", 0)
  if isinstance(item, np.ndarray):
    if item.dtype == np.bool_:
      return (item.ndim, "adv_bool", 1)
    if item.ndim == 0 and np.issubdtype(item.dtype, np.integer):
      return (1, "scalar_int_arr", 0)
    return (1, "adv_int", item.ndim)
  if _is_device_array(item):
    dt = np.dtype(item.dtype)
    if dt == np.bool_:
      return (item.ndim, "adv_bool", 1)
    if item.ndim == 0 and np.issubdtype(dt, np.integer):
      return (1, "scalar_int_arr", 0)
    return (1, "adv_int", item.ndim)
  if isinstance(item, (list, tuple)) or hasattr(item, "__array__"):
    arr = np.asarray(item)
    if arr.dtype == np.bool_:
      return (arr.ndim, "adv_bool", 1)
    if arr.ndim == 0 and np.issubdtype(arr.dtype, np.integer):
      return (1, "scalar_int_arr", 0)
    return (1, "adv_int", arr.ndim)
  if hasattr(item, "__index__"):
    return (1, "scalar_int", 0)
  return (1, "other", 0)


def _analyze_domain_index(index: Any, ndim: int) -> _DomainIndexInfo:
  """Validate domain axis consumption and compute result rank while preserving raw tokens.

  Keeping the original tokens intact ensures an explicit ``Ellipsis`` remains a
  separator between advanced indices even when it spans zero domain axes.
  """
  items = index if isinstance(index, tuple) else (index,)
  n_ell = sum(1 for x in items if x is Ellipsis)
  if n_ell > 1:
    raise IndexError("an index can only have a single ellipsis ('...')")

  explicit = 0
  n_newaxis = 0
  n_slices = 0
  adv_rank = 0
  all_scalar_int = True
  all_trivial = True
  for x in items:
    consumed, kind, ar = _classify_index_token(x)
    explicit += consumed
    if kind == "newaxis":
      n_newaxis += 1
      all_scalar_int = False
      all_trivial = False
    elif kind == "ellipsis":
      all_scalar_int = False
    elif kind == "slice":
      n_slices += 1
      all_scalar_int = False
      if x != slice(None):
        all_trivial = False
    elif kind in ("scalar_int", "scalar_int_arr"):
      all_trivial = False
    elif kind in ("adv_bool", "adv_int"):
      if ar > adv_rank:
        adv_rank = ar
      all_scalar_int = False
      all_trivial = False
    else:
      all_scalar_int = False
      all_trivial = False

  if explicit > ndim:
    raise IndexError(f"too many indices for RecordArray: domain is {ndim}-dimensional, but {explicit} were indexed")

  fill = ndim - explicit
  result_rank = n_newaxis + n_slices + fill + adv_rank
  is_scalar = (n_ell == 0) and (explicit == ndim) and all_scalar_int
  is_trivial_full_slice = (not is_scalar) and all_trivial
  return _DomainIndexInfo(
    items=items,
    explicit_axes=explicit,
    has_ellipsis=n_ell == 1,
    is_scalar=is_scalar,
    result_rank=result_rank,
    is_trivial_full_slice=is_trivial_full_slice,
  )


def _field_index_tuple(items: tuple[Any, ...], sub_rank: int) -> tuple[Any, ...]:
  """Append full slices strictly for trailing subarray payload axes."""
  if sub_rank > 0:
    return (*items, *(slice(None) for _ in range(sub_rank)))
  return items


def _index_field(v: Any, info: _DomainIndexInfo, domain_ndim: int) -> Any:
  sub_rank = max(0, v.ndim - domain_ndim)
  if _is_record_array(v):
    if info.is_trivial_full_slice:
      return v
    return v[_field_index_tuple(info.items, sub_rank)]
  if _is_device_array(v):
    # Keep DeviceArray untouched for a trivial full slice `[:]`, `[...]`, or `[..., :]`
    if info.is_trivial_full_slice:
      return v
    arr = v.sync_host()
  else:
    arr = v
  # Preserve trailing subarray axes strictly from (arr.ndim - domain_ndim) while
  # keeping the original domain tokens (including zero-width Ellipsis) intact.
  res = arr[_field_index_tuple(info.items, sub_rank)]
  if info.is_scalar and sub_rank == 0 and isinstance(res, np.ndarray) and res.ndim == 0:
    return res[()]
  return res


class RecordArray:
  """Contiguous, device-resident structure-of-arrays (SoA) container for ``Array[Record, D]``.

  Stores each field of ``cls`` in a separate contiguous array (``np.ndarray``,
  :class:`~parakeet.DeviceArray`, or recursively nested :class:`RecordArray`)
  sharing a leading domain shape ``shape``.

  Examples:
      >>> from dataclasses import dataclass
      >>> import numpy as np
      >>> import parakeet as par
      >>> @dataclass(frozen=True)
      ... class Point:
      ...     x: float
      ...     y: float
      >>> pts = par.RecordArray.from_records([Point(1.0, 2.0), Point(3.0, 4.0)])
      >>> pts.x
      array([1., 3.])
      >>> pts[1]
      Point(x=np.float64(3.0), y=np.float64(4.0))
  """

  __parakeet_record_array__ = True
  __slots__ = ("_cls", "_names", "_fields", "_shape", "_dtype")

  def __init__(
    self,
    cls: type,
    fields: dict[str, Any] | None = None,
    *,
    shape: tuple[int, ...] | None = None,
    dtype: np.dtype | None = None,
    _validate: bool = True,
    **kw_fields: Any,
  ) -> None:
    if fields is not None and kw_fields:
      merged = dict(fields)
      merged.update(kw_fields)
    elif fields is not None:
      merged = dict(fields)
    else:
      merged = dict(kw_fields)

    if not merged:
      raise ValueError("RecordArray requires at least one field")

    if _validate:
      norm_fields = {k: _normalize_field_buffer(v) for k, v in merged.items()}
      # Canonicalize field ordering to match dataclass / NamedTuple declaration when possible.
      decl_names = _record_cls_field_names(cls)
      if decl_names is not None and set(decl_names) == set(norm_fields):
        names = decl_names
        norm_fields = {k: norm_fields[k] for k in names}
      else:
        names = tuple(norm_fields.keys())
      if shape is None:
        min_ndim = min(f.ndim for f in norm_fields.values())
        first_val = norm_fields[names[0]]
        inferred = tuple(int(d) for d in first_val.shape[:min_ndim])
        # Trim to longest common leading prefix across all fields.
        common_rank = min_ndim
        for val in norm_fields.values():
          sh = tuple(int(d) for d in val.shape[:common_rank])
          while common_rank > 0 and sh[:common_rank] != inferred[:common_rank]:
            common_rank -= 1
        shape_t = inferred[:common_rank]
      else:
        shape_t = tuple(int(d) for d in shape)
      rank = len(shape_t)
      for name, val in norm_fields.items():
        if val.ndim < rank:
          raise ValueError(f"RecordArray field {name!r} has ndim {val.ndim} < domain ndim {rank}")
        if _field_leading_shape(val, rank) != shape_t:
          raise ValueError(
            f"RecordArray field {name!r} leading shape {val.shape[:rank]} does not match domain shape {shape_t}"
          )
    else:
      norm_fields = merged
      names = tuple(norm_fields.keys())
      if shape is None:
        first_val = norm_fields[names[0]]
        shape_t = tuple(int(d) for d in first_val.shape)
      else:
        shape_t = tuple(int(d) for d in shape)

    object.__setattr__(self, "_cls", cls)
    object.__setattr__(self, "_names", names)
    object.__setattr__(self, "_fields", norm_fields)
    object.__setattr__(self, "_shape", shape_t)
    object.__setattr__(self, "_dtype", np.dtype(dtype) if dtype is not None else None)

  # ------------------------------------------------------------------
  # Constructors
  # ------------------------------------------------------------------

  @classmethod
  def from_soa(
    cls,
    record_cls: type,
    fields: dict[str, Any] | None = None,
    *,
    shape: tuple[int, ...] | None = None,
    dtype: np.dtype | None = None,
    **kw_fields: Any,
  ) -> RecordArray:
    """Construct a :class:`RecordArray` from already-separated SoA field buffers."""
    return cls(record_cls, fields, shape=shape, dtype=dtype, **kw_fields)

  @classmethod
  def from_records(cls, seq: Any, record_cls: type | None = None) -> RecordArray:
    """Pack a Python sequence of record instances recursively into contiguous SoA buffers."""
    items = list(seq)
    if not items:
      raise ValueError("RecordArray.from_records() requires a non-empty sequence of records")
    first = items[0]
    rec = record_type(first)
    if rec is None:
      raise TypeError(f"RecordArray.from_records() expected record instances, got {type(first).__name__}")
    target_cls = record_cls if record_cls is not None else rec.cls
    names = rec.names
    if not names:
      raise ValueError(f"record class {target_cls.__name__} has no fields")
    n = len(items)
    field_bufs: dict[str, Any] = {}
    for name in names:
      col = [item[name] if rec.cls is dict else getattr(item, name) for item in items]
      if record_type(col[0]) is not None:
        field_bufs[name] = cls.from_records(col)
      else:
        arr = np.asarray(col)
        if not arr.flags.c_contiguous:
          arr = np.ascontiguousarray(arr)
        field_bufs[name] = arr
    return cls(target_cls, field_bufs, shape=(n,), _validate=False)

  @classmethod
  def from_structured(cls, arr: np.ndarray, record_cls: type | None = None) -> RecordArray:
    """Deinterleave a NumPy structured AoS array recursively into contiguous SoA buffers."""
    arr = np.asarray(arr)
    dt = arr.dtype
    if dt.names is None:
      raise TypeError(f"RecordArray.from_structured() expected a structured NumPy dtype, got {dt}")
    names = tuple(dt.names)
    target_cls = record_cls if record_cls is not None else _synthetic_record_cls(names)
    field_bufs: dict[str, Any] = {}
    for name in names:
      col = arr[name]
      if col.dtype.names is not None:
        field_bufs[name] = cls.from_structured(col)
      elif col.ndim == 0:
        field_bufs[name] = np.array(col, copy=True)
      else:
        field_bufs[name] = np.ascontiguousarray(col)
    return cls(target_cls, field_bufs, shape=tuple(int(d) for d in arr.shape), dtype=dt, _validate=False)

  # ------------------------------------------------------------------
  # Properties & array protocol
  # ------------------------------------------------------------------

  @property
  def cls(self) -> type:
    return self._cls

  @property
  def names(self) -> tuple[str, ...]:
    return self._names

  @property
  def fields(self) -> dict[str, Any]:
    return dict(self._fields)

  @property
  def shape(self) -> tuple[int, ...]:
    return self._shape

  @property
  def ndim(self) -> int:
    return len(self._shape)

  @property
  def size(self) -> int:
    return math.prod(self._shape)

  @property
  def dtype(self) -> np.dtype:
    dt = self._dtype
    if dt is not None:
      return dt
    rank = len(self._shape)
    spec: list[tuple] = []
    for name in self._names:
      fdt, sub_shape = _field_dtype_spec(self._fields[name], rank)
      if sub_shape:
        spec.append((name, fdt, sub_shape))
      else:
        spec.append((name, fdt))
    dt = np.dtype(spec)
    object.__setattr__(self, "_dtype", dt)
    return dt

  @property
  def device(self) -> str:
    devs: set[str] = set()

    def _walk(v: Any) -> None:
      if _is_record_array(v):
        for fv in v._fields.values():
          _walk(fv)
      elif _is_device_array(v):
        devs.add(v.device)
      else:
        devs.add("cpu")

    _walk(self)
    return next(iter(devs)) if len(devs) == 1 else "mixed"

  @property
  def on_device(self) -> bool:
    def _walk(v: Any) -> bool:
      if _is_record_array(v):
        return all(_walk(fv) for fv in v._fields.values())
      return _is_device_array(v) and bool(v.on_device)

    return _walk(self)

  def to_device(self, backend: str | None = None) -> RecordArray:
    """Move all leaf field buffers onto a GPU device as :class:`~parakeet.DeviceArray`s."""
    from .api import to_device

    return to_device(self, backend=backend)

  def to_host(self) -> RecordArray:
    """Bring all leaf field buffers back to host NumPy arrays (staying in SoA layout)."""
    from .api import to_host

    return to_host(self)

  def to_structured(self) -> np.ndarray:
    """Materialize a NumPy structured AoS array on demand."""
    return self.__array__()

  def __array__(self, dtype=None, copy=None) -> np.ndarray:
    dt = self.dtype
    out = np.empty(self._shape, dtype=dt)
    for name in self._names:
      out[name] = np.asarray(self._fields[name])
    if dtype is not None and out.dtype != np.dtype(dtype):
      return out.astype(dtype)
    return out

  def __len__(self) -> int:
    if not self._shape:
      raise TypeError("len() of unsized RecordArray")
    return self._shape[0]

  def __iter__(self):
    for i in range(len(self)):
      yield self[i]

  def __getattr__(self, name: str) -> Any:
    fields = object.__getattribute__(self, "_fields")
    if name in fields:
      return fields[name]
    raise AttributeError(f"RecordArray({self._cls.__name__}) has no field or attribute {name!r}")

  def __getitem__(self, index: Any) -> Any:
    if isinstance(index, str):
      if index not in self._fields:
        raise KeyError(f"RecordArray({self._cls.__name__}) has no field {index!r}")
      return self._fields[index]
    ndim = len(self._shape)
    info = _analyze_domain_index(index, ndim)
    if info.is_scalar:
      vals = tuple(_index_field(self._fields[name], info, ndim) for name in self._names)
      return Record(self._cls, self._names).build(vals)
    sliced_fields = {name: _index_field(self._fields[name], info, ndim) for name in self._names}
    first_sliced = sliced_fields[self._names[0]]
    new_shape = tuple(int(d) for d in first_sliced.shape[: info.result_rank])
    return RecordArray(self._cls, sliced_fields, shape=new_shape, dtype=self._dtype, _validate=False)

  def __repr__(self) -> str:
    dev_s = f", device={self.device!r}" if self.device != "cpu" else ""
    return f"RecordArray({self._cls.__name__}, shape={self._shape}, fields={self._names}{dev_s})"


__all__ = ["RecordArray"]
