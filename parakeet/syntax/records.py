"""Fixed Python record structure carried alongside flattened numerical leaves."""

import enum
import inspect
import sys
import types as pytypes
import weakref
from dataclasses import dataclass, fields, is_dataclass

import numpy as np

_HEAPTYPE_FLAG = 1 << 9  # Py_TPFLAGS_HEAPTYPE: Python-defined class (not static C type)

_NON_RECORD_TOP_MODS = frozenset(
  {
    "builtins",
    "",
    "parakeet",
    "numpy",
    "pandas",
    "pyarrow",
    "torch",
    "jax",
    "scipy",
    "sklearn",
    "skimage",
    "numba",
    "unittest",
    "pytest",
    "_pytest",
  }
) | frozenset(sys.stdlib_module_names)

_DEFERRED_PROTOCOLS = (
  "__array__",
  "__array_interface__",
  "__cuda_array_interface__",
  "__arrow_c_array__",
  "__arrow_c_stream__",
  "__parakeet_fn__",
  "__parakeet_value__",
)


_PLAIN_RECORD_CACHE: dict[int, tuple[weakref.ref, bool]] = {}
_RECORD_INFO_CACHE: dict[int, tuple[weakref.ref, tuple]] = {}


def _cache_set(cache: dict, cls: type, value) -> None:
  cid = id(cls)

  def _cleanup(ref, _cid=cid, _cache=cache):
    cur = _cache.get(_cid)
    if cur is not None and cur[0] is ref:
      _cache.pop(_cid, None)

  try:
    ref = weakref.ref(cls, _cleanup)
  except TypeError:
    return
  cache[cid] = (ref, value)


def invalidate_record_cache(cls: type) -> None:
  """Drop cached record-classification metadata for ``cls``."""
  cid = id(cls)
  _PLAIN_RECORD_CACHE.pop(cid, None)
  _RECORD_INFO_CACHE.pop(cid, None)


def _compute_is_plain_record_class(cls: type) -> bool:
  if cls is pytypes.SimpleNamespace or getattr(cls, "__parakeet_record__", False):
    return True
  if issubclass(cls, (BaseException, enum.Enum, pytypes.ModuleType)):
    return False
  if cls.__getattribute__ is not object.__getattribute__ or cls.__setattr__ is not object.__setattr__:
    return False
  if inspect.getattr_static(cls, "__getattr__", None) is not None:
    return False
  for base in cls.__mro__:
    if base is object:
      continue
    if not (base.__flags__ & _HEAPTYPE_FLAG):
      return False
    if base.__new__ is not object.__new__ or base.__itemsize__ != 0:
      return False
    mod = getattr(base, "__module__", "") or ""
    top = mod.split(".", 1)[0]
    if top.startswith("_") or top in _NON_RECORD_TOP_MODS:
      return False
  for proto in _DEFERRED_PROTOCOLS:
    if inspect.getattr_static(cls, proto, None) is not None:
      return False
  return True


def is_plain_record_class(cls: type) -> bool:
  """True if ``cls`` is an ordinary user-defined Python class that can be
  lowered structurally as a compile-time value record without ``@par.record``.

  Explicitly decorated ``@par.record`` / ``par.nn.Module`` classes and
  ``types.SimpleNamespace`` always return ``True``. Built-in types, static C
  types, C-extension heap types, stdlib classes, classes with custom
  ``__new__`` / ``__getattr__`` / ``__getattribute__`` / ``__setattr__``,
  exceptions, enums, framework objects, and classes implementing array/Arrow
  staging protocols return ``False``.
  """
  if not isinstance(cls, type) or cls is object:
    return False
  entry = _PLAIN_RECORD_CACHE.get(id(cls))
  if entry is not None and entry[0]() is cls:
    return entry[1]
  res = _compute_is_plain_record_class(cls)
  _cache_set(_PLAIN_RECORD_CACHE, cls, res)
  return res


@dataclass(frozen=True)
class Record:
  cls: type
  names: tuple[str, ...]

  def values(self, obj):
    if self.cls is dict:
      return tuple(obj[name] for name in self.names)
    return tuple(getattr(obj, name) for name in self.names)

  def build(self, values):
    if self.cls is dict:
      return dict(zip(self.names, values, strict=True))
    if self.cls is pytypes.SimpleNamespace:
      return pytypes.SimpleNamespace(**dict(zip(self.names, values, strict=True)))
    if issubclass(self.cls, tuple):
      return tuple.__new__(self.cls, values)
    obj = object.__new__(self.cls)
    for name, value in zip(self.names, values, strict=True):
      object.__setattr__(obj, name, value)
    return obj


class RecordArrayView:
  """Compile-time SoA view of ``Array[Record, D]`` over shared domain rank ``rank``."""

  __slots__ = ("cls", "names", "_fields", "rank", "dtype")

  def __init__(
    self,
    cls: type,
    names: tuple[str, ...],
    field_vals: tuple,
    rank: int,
    dtype: np.dtype | None = None,
  ):
    self.cls = cls
    self.names = names
    self._fields = tuple(field_vals)
    self.rank = rank
    self.dtype = dtype

  def field(self, name: str):
    return self._fields[self.names.index(name)]

  @property
  def shape(self) -> tuple:
    return self._fields[0].shape[: self.rank] if self._fields else ()


def _is_runtime_soa_leaf(v) -> bool:
  return (
    isinstance(v, np.ndarray)
    or bool(getattr(type(v), "__parakeet_device_array__", False))
    or bool(getattr(type(v), "__parakeet_record_array__", False))
  )


@dataclass(frozen=True)
class RecordArrayRecord:
  cls: type
  names: tuple[str, ...]
  rank: int
  dtype: np.dtype | None = None

  def values(self, obj):
    if isinstance(obj, RecordArrayView):
      return obj._fields
    return tuple(obj._fields[name] for name in self.names)

  def build(self, values):
    vals = tuple(values)
    if vals and all(_is_runtime_soa_leaf(v) for v in vals):
      from ..record_array import RecordArray

      shape = tuple(int(d) for d in vals[0].shape[: self.rank])
      return RecordArray(
        self.cls, dict(zip(self.names, vals, strict=True)), shape=shape, dtype=self.dtype, _validate=False
      )
    return RecordArrayView(self.cls, self.names, vals, self.rank, dtype=self.dtype)


class StructuredView:
  """Compile-time view of a structured NumPy array as named field arrays."""

  __slots__ = ("dtype", "names", "_fields", "rank")

  def __init__(self, dtype: np.dtype, names: tuple[str, ...], field_vals: tuple, rank: int):
    self.dtype = dtype
    self.names = names
    self._fields = tuple(field_vals)
    self.rank = rank

  def field(self, name: str):
    return self._fields[self.names.index(name)]

  @property
  def shape(self) -> tuple:
    return self._fields[0].shape[: self.rank] if self._fields else ()


class StructuredRow:
  """Single element of a :class:`StructuredView`, supporting ``row['x']`` and ``row.x``."""

  __slots__ = ("dtype", "names", "_fields")

  def __init__(self, dtype: np.dtype, names: tuple[str, ...], field_vals: tuple):
    self.dtype = dtype
    self.names = names
    self._fields = tuple(field_vals)

  def field(self, name: str):
    return self._fields[self.names.index(name)]


@dataclass(frozen=True)
class StructuredRecord:
  dtype: np.dtype
  names: tuple[str, ...]
  rank: int

  @property
  def cls(self) -> type:
    return StructuredView

  def values(self, obj):
    if isinstance(obj, np.ndarray):
      return tuple(obj[name] for name in self.names)
    return obj._fields

  def build(self, values):
    vals = tuple(values)
    if vals and all(isinstance(v, np.ndarray) for v in vals):
      shape = vals[0].shape[: self.rank]
      out = np.empty(shape, dtype=self.dtype)
      for name, arr in zip(self.names, vals, strict=True):
        out[name] = arr
      return out
    return StructuredView(self.dtype, self.names, vals, self.rank)


@dataclass(frozen=True)
class StructuredRowRecord:
  dtype: np.dtype
  names: tuple[str, ...]

  @property
  def cls(self) -> type:
    return StructuredRow

  def values(self, obj):
    return obj._fields

  def build(self, values):
    vals = tuple(values)
    if vals and not any(hasattr(v, "type") or hasattr(v, "elt") for v in vals):
      out = np.empty((), dtype=self.dtype)
      for name, val in zip(self.names, vals, strict=True):
        out[name] = val
      return out[()]
    return StructuredRow(self.dtype, self.names, vals)


@dataclass(frozen=True)
class ComplexTypeVal:
  """Compile-time complex dtype (``np.complex64``, ``np.complex128``, or Python ``complex``)."""

  elt: object  # Float32 or Float64 (ScalarType)
  weak: bool = False

  @property
  def dtype(self) -> np.dtype:
    return np.dtype(np.complex64) if self.elt.name == "float32" else np.dtype(np.complex128)

  @property
  def name(self) -> str:
    return self.dtype.name

  @property
  def itemsize(self) -> int:
    return self.dtype.itemsize


class ComplexArray:
  """Unboxed compile-time complex array represented as ``(re, im)`` float arrays."""

  __slots__ = ("re", "im", "_dtype", "_rank")

  def __init__(self, re, im, dtype: np.dtype | None = None, rank: int | None = None):
    self.re = re
    self.im = im
    self._dtype = dtype
    self._rank = rank

  @property
  def elt(self):
    return self.re.elt

  @property
  def rank(self) -> int:
    if self._rank is not None:
      return self._rank
    return self.re.rank

  @property
  def shape(self) -> tuple:
    return self.re.shape

  @property
  def dtype(self) -> np.dtype:
    if self._dtype is not None:
      return self._dtype
    return np.dtype(np.complex64) if self.re.elt.name == "float32" else np.dtype(np.complex128)


class ComplexScalar:
  """Unboxed compile-time complex scalar represented as ``(re, im)`` float expressions."""

  __slots__ = ("re", "im", "python_complex", "_dtype")

  def __init__(self, re, im, python_complex: bool = False, dtype: np.dtype | None = None):
    self.re = re
    self.im = im
    self.python_complex = python_complex
    self._dtype = dtype

  @property
  def elt(self):
    return self.re.type

  @property
  def dtype(self) -> np.dtype:
    if self._dtype is not None:
      return self._dtype
    return np.dtype(np.complex64) if self.re.type.name == "float32" else np.dtype(np.complex128)


@dataclass(frozen=True)
class ComplexArrayRecord:
  dtype: np.dtype
  rank: int

  @property
  def cls(self) -> type:
    return ComplexArray

  @property
  def names(self) -> tuple[str, str]:
    return ("re", "im")

  def values(self, obj):
    if isinstance(obj, np.ndarray):
      return (obj.real, obj.imag)
    return (obj.re, obj.im)

  def build(self, values):
    re, im = values
    if isinstance(re, np.ndarray) and isinstance(im, np.ndarray):
      out = np.empty(re.shape, dtype=self.dtype)
      out.real = re
      out.imag = im
      return out
    return ComplexArray(re, im, dtype=self.dtype, rank=self.rank)


@dataclass(frozen=True)
class ComplexScalarRecord:
  dtype: np.dtype
  python_complex: bool = False

  @property
  def cls(self) -> type:
    return ComplexScalar

  @property
  def names(self) -> tuple[str, str]:
    return ("re", "im")

  def values(self, obj):
    if isinstance(obj, ComplexScalar):
      return (obj.re, obj.im)
    if self.dtype == np.complex64:
      return (np.float32(obj.real), np.float32(obj.imag))
    if self.python_complex:
      return (float(obj.real), float(obj.imag))
    return (np.float64(obj.real), np.float64(obj.imag))

  def build(self, values):
    re, im = values
    if isinstance(re, (int, float, np.number)) and isinstance(im, (int, float, np.number)):
      c = complex(float(re), float(im))
      return c if self.python_complex else self.dtype.type(c)
    return ComplexScalar(re, im, python_complex=self.python_complex, dtype=self.dtype)


def _class_slot_names(cls: type) -> tuple[str, ...]:
  seen: set[str] = set()
  out: list[str] = []
  for base in cls.__mro__:
    slots = base.__dict__.get("__slots__", ())
    if isinstance(slots, str):
      slots = (slots,)
    cls_prefix = base.__name__.lstrip("_")
    for s in slots:
      if s in ("__dict__", "__weakref__"):
        continue
      attr_name = f"_{cls_prefix}{s}" if (s.startswith("__") and not s.endswith("__") and cls_prefix) else s
      if attr_name not in seen:
        seen.add(attr_name)
        out.append(attr_name)
  return tuple(out)


def _compute_record_info(cls: type) -> tuple:
  if issubclass(cls, RecordArrayView):
    return ("record_array_view", None)
  if getattr(cls, "__parakeet_record_array__", False):
    return ("record_array", None)
  if issubclass(cls, ComplexArray):
    return ("complex_array", None)
  if issubclass(cls, ComplexScalar):
    return ("complex_scalar", None)
  if issubclass(cls, StructuredView):
    return ("structured_view", None)
  if issubclass(cls, StructuredRow):
    return ("structured_row", None)
  if issubclass(cls, type):
    return ("none", None)
  if issubclass(cls, tuple) and isinstance(names := getattr(cls, "_fields", None), tuple):
    return ("static", Record(cls, names))
  if is_dataclass(cls) and (
    not cls.__module__.startswith("parakeet.")
    or (cls.__module__ == "parakeet.ragged" and cls.__name__ == "RaggedArray")
    or (cls.__module__ == "parakeet.index" and cls.__name__ in ("SortedIndex", "FrozenHashTable"))
    or (cls.__module__ == "parakeet.spatial" and cls.__name__ == "BlockMask")
    or getattr(cls, "__parakeet_record__", False)
  ):
    return ("static", Record(cls, tuple(f.name for f in fields(cls))))
  if is_plain_record_class(cls):
    return ("plain", _class_slot_names(cls))
  return ("none", None)


def record_type(obj):
  cls = type(obj)
  if cls is dict:
    return Record(dict, tuple(obj)) if all(type(key) is str for key in obj) else None
  entry = _RECORD_INFO_CACHE.get(id(cls))
  if entry is not None and entry[0]() is cls:
    kind, data = entry[1]
  else:
    info = _compute_record_info(cls)
    _cache_set(_RECORD_INFO_CACHE, cls, info)
    kind, data = info
  if kind == "none":
    return None
  if kind == "static":
    return data
  if kind == "plain":
    try:
      inst_dict = object.__getattribute__(obj, "__dict__")
    except AttributeError:
      inst_dict = None
    if not data:
      return Record(cls, tuple(sorted(inst_dict))) if isinstance(inst_dict, dict) else Record(cls, ())
    names: list[str] = list(inst_dict.keys()) if isinstance(inst_dict, dict) else []
    for attr_name in data:
      if attr_name in names:
        continue
      try:
        object.__getattribute__(obj, attr_name)
      except AttributeError:
        continue
      names.append(attr_name)
    return Record(cls, tuple(sorted(names)))
  if kind == "record_array_view":
    return RecordArrayRecord(obj.cls, obj.names, obj.rank, obj.dtype)
  if kind == "record_array":
    return RecordArrayRecord(obj._cls, obj._names, len(obj._shape), obj._dtype)
  if kind == "complex_array":
    return ComplexArrayRecord(obj.dtype, obj.rank)
  if kind == "complex_scalar":
    return ComplexScalarRecord(obj.dtype, python_complex=obj.python_complex)
  if kind == "structured_view":
    return StructuredRecord(obj.dtype, obj.names, obj.rank)
  if kind == "structured_row":
    return StructuredRowRecord(obj.dtype, obj.names)
  return None
