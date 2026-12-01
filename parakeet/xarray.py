"""Native labeled arrays with static dimension names and runtime coordinate buffers."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .backends.device import DeviceArray
from .dlpack import from_dlpack
from .errors import UnsupportedError
from .frontend.decorators import macro
from .lib.adverbs import imap
from .syntax import ops
from .syntax.values import PyFunc


def _buffer(data):
  if isinstance(data, (np.ndarray, DeviceArray)):
    return data
  if hasattr(data, "__dlpack_device__"):
    return from_dlpack(data)
  raise UnsupportedError("labeled arrays require eager NumPy or CUDA buffers")


def _attrs(attrs):
  if not all(isinstance(k, str) and type(v) in (bool, int, float, str) for k, v in attrs.items()):
    raise UnsupportedError("labeled array attributes must be fixed-key scalar metadata")
  return dict(attrs)


def from_xarray(obj):
  import xarray as xr

  if xr.get_options()["keep_attrs"] is False or xr.get_options()["arithmetic_join"] not in ("inner", "exact"):
    raise UnsupportedError("compiled labeled operations require retained attributes and inner or exact alignment")
  if isinstance(obj, xr.Dataset):
    if any(name not in obj.dims for name in obj.coords) or any(not isinstance(k, str) for k in obj.data_vars):
      raise UnsupportedError("Dataset requires named variables and dimension coordinates")
    if set(obj.coords) - {key for var in obj.data_vars.values() for key in var.coords}:
      raise UnsupportedError("Dataset contains a coordinate independent of its variables")
    return Dataset({name: from_xarray(var) for name, var in obj.data_vars.items()}, _attrs(obj.attrs))
  dims = obj.dims
  if len(set(dims)) != len(dims) or any(not isinstance(d, str) for d in dims):
    raise UnsupportedError("dimension names must be unique strings")
  if obj.name is not None and not isinstance(obj.name, str):
    raise UnsupportedError("DataArray name must be a string or None")
  coords = {}
  for name, coord in obj.coords.items():
    if not isinstance(name, str) or coord.dims not in ((name,), ()):
      raise UnsupportedError("compiled coordinates must be numeric dimension or scalar coordinates")
    arr = _buffer(coord.data)
    if arr.dtype.kind not in "biuf":
      raise UnsupportedError("compiled coordinates require numeric labels")
    coords[name] = (coord.dims, arr, _attrs(coord.attrs))
  return DataArray(_buffer(obj.data), dims, coords, obj.name, _attrs(obj.attrs))


def _native_buffer(value):
  if isinstance(value, DeviceArray):
    import cupy as cp

    return cp.from_dlpack(value)
  return value


@dataclass(eq=False)
class Dataset:
  __parakeet_record__ = True
  __parakeet_ad_fields__ = ("variables",)
  variables: dict
  attrs: dict

  def __getitem__(self, name):
    return self.variables[name]

  def __parakeet_result__(self):
    import xarray as xr

    return xr.Dataset(self.variables, attrs=self.attrs)


@dataclass(eq=False)
class DataArray:
  __parakeet_record__ = True
  __parakeet_ad_fields__ = ("data",)
  data: Any
  dims: tuple
  coords: dict
  name: Any
  attrs: dict

  def __parakeet_result__(self):
    import xarray as xr

    coords = {
      k: (dims, v.sync_host() if isinstance(v, DeviceArray) else v, attrs)
      for k, (dims, v, attrs) in self.coords.items()
    }
    return xr.DataArray(_native_buffer(self.data), dims=self.dims, coords=coords, name=self.name, attrs=self.attrs)

  @property
  def shape(self):
    return self.data.shape

  def __parakeet_unary__(self, operation):
    return DataArray(operation(self.data), self.dims, self.coords, self.name, self.attrs)

  def __gt__(self, other):
    return _binary(self, other, "greater")

  def __lt__(self, other):
    return _binary(self, other, "less")

  def __add__(self, other):
    return _binary(self, other, "add")

  def __sub__(self, other):
    return _binary(self, other, "subtract")

  def __mul__(self, other):
    return _binary(self, other, "multiply")

  def __truediv__(self, other):
    return _binary(self, other, "divide")

  def sum(self, dim=None, skipna=None):
    return _reduce(self, "sum", dim, skipna)

  def mean(self, dim=None, skipna=None):
    return _reduce(self, "mean", dim, skipna)

  def min(self, dim=None, skipna=None):
    return _reduce(self, "min", dim, skipna)

  def max(self, dim=None, skipna=None):
    return _reduce(self, "max", dim, skipna)

  def std(self, dim=None, skipna=None):
    return _reduce(self, "std", dim, skipna)

  def transpose(self, *dims):
    return _transpose(self, dims)

  def isel(self, indexers=None, **kwargs):
    return _isel(self, indexers, kwargs)

  def diff(self, dim, n=1, label="upper"):
    return _diff(self, dim, n, label)

  def fillna(self, value):
    return DataArray(np.where(np.isnan(self.data), value, self.data), self.dims, self.coords, self.name, self.attrs)

  def clip(self, min=None, max=None):
    return DataArray(np.clip(self.data, min, max), self.dims, self.coords, self.name, self.attrs)

  def where(self, cond, other=np.nan):
    return _where(self, cond, other)

  def shift(self, shifts=None, fill_value=np.nan, **kwargs):
    return _shift(self, shifts, kwargs, fill_value)

  def sel(self, indexers=None, method=None, **kwargs):
    return _sel(self, indexers, kwargs, method)

  def rolling(self, dim=None, min_periods=None, center=False, **windows):
    return _window(self, dim, windows, min_periods, center, None)

  def coarsen(self, dim=None, boundary="exact", **windows):
    return _window(self, dim, windows, None, False, boundary)

  def isnull(self):
    return DataArray(np.isnan(self.data), self.dims, self.coords, self.name, self.attrs)


def _ordered(el, array, dims):
  axes = tuple(array.dims.index(d) for d in dims if d in array.dims)
  ordered = el.transpose(array.data, axes) if axes != tuple(range(len(axes))) else array.data
  return (
    el.subscript(ordered, tuple(slice(None) if d in array.dims else None for d in dims))
    if len(dims) != len(axes)
    else ordered
  )


def _align_names(el, left, right):
  dims = left.dims + tuple(d for d in right.dims if d not in left.dims)
  coords = dict(left.coords)
  for d in left.dims:
    if d in right.dims:
      el.check(
        ops.cmp("eq", left.data.shape[left.dims.index(d)], right.data.shape[right.dims.index(d)]),
        "ValueError",
        "shared dimensions need equal lengths for exact alignment",
      )
  for k, meta in right.coords.items():
    if k in coords:
      if coords[k][0] != meta[0]:
        raise UnsupportedError("coordinate dimensions differ between operands")
      el.check(
        el.call(np.array_equal, [coords[k][1], meta[1]]),
        "ValueError",
        "align unequal coordinates in xarray before calling jit",
      )
    else:
      coords[k] = meta
  return dims, coords


@macro
def _binary(el, left, right, operation):
  dims, coords, name = left.dims, left.coords, left.name
  if isinstance(right, DataArray):
    dims, coords = _align_names(el, left, right)
    rhs = _ordered(el, right, dims)
    name = name if name == right.name else None
  else:
    rhs = right
  result = el.call(getattr(np, operation), [_ordered(el, left, dims), rhs])
  return DataArray(result, dims, coords, name, left.attrs)


def _nan_reduce(data, axis, kind):
  valid = ~np.isnan(data)
  if kind == "sum":
    return np.sum(np.where(valid, data, 0), axis=axis)
  if kind == "std":
    count = np.asarray(np.sum(valid, axis=axis, keepdims=True)).astype(data.dtype)
    avg = np.sum(np.where(valid, data, 0), axis=axis, keepdims=True) / np.where(count == 0, 1, count)
    delta = np.where(valid, data - avg, 0)
    n = np.asarray(np.sum(valid, axis=axis)).astype(data.dtype)
    squared = np.sum(delta * delta, axis=axis)
    return np.where(n != 0, np.sqrt(squared / np.where(n == 0, 1, n)), np.nan).astype(data.dtype)
  if kind == "mean":
    total = np.sum(np.where(valid, data, 0), axis=axis)
    count = np.asarray(np.sum(valid, axis=axis)).astype(data.dtype)
    return np.where(count != 0, total / np.where(count == 0, 1, count), np.nan).astype(data.dtype)
  if kind == "min":
    result = np.min(np.where(valid, data, np.inf), axis=axis)
  else:
    result = np.max(np.where(valid, data, -np.inf), axis=axis)
  return np.where(np.any(valid, axis=axis), result, np.nan).astype(data.dtype)


@macro
def _reduce(el, x, kind, dim, skipna):
  selected = x.dims if dim is None else (dim,) if isinstance(dim, str) else dim
  if not isinstance(selected, tuple) or len(set(selected)) != len(selected) or any(d not in x.dims for d in selected):
    raise ValueError("unknown or repeated reduction dimension")
  axes = tuple(x.dims.index(d) for d in selected)
  if skipna is not None:
    skipna = el.require_static(skipna, "skipna")
    if not isinstance(skipna, bool):
      raise TypeError("skipna requires a boolean or None")
  if x.data.elt.kind == "f" and skipna is not False:
    reduced = el.call(PyFunc(_nan_reduce, {}), [x.data, axes, kind])
  else:
    reduced = el.call(getattr(np, kind), [x.data], {"axis": axes})
  dims = tuple(d for d in x.dims if d not in selected)
  coords = {k: meta for k, meta in x.coords.items() if not set(meta[0]).intersection(selected)}
  return DataArray(el.call(np.asarray, [reduced]), dims, coords, x.name, x.attrs)


@macro
def _transpose(el, x, dims):
  if not dims:
    dims = x.dims[::-1]
  if Ellipsis in dims:
    pos = dims.index(Ellipsis)
    dims = (*dims[:pos], *(d for d in x.dims if d not in dims), *dims[pos + 1 :])
  if len(dims) != len(x.dims) or set(dims) != set(x.dims):
    raise ValueError("transpose must name each dimension exactly once")
  return DataArray(_ordered(el, x, dims), dims, x.coords, x.name, x.attrs)


@macro
def _isel(el, x, indexers, kwargs):
  if indexers is not None and kwargs:
    raise ValueError("supply one indexer mapping or named indexers")
  indexes = kwargs if indexers is None else indexers
  if not isinstance(indexes, dict) or set(indexes) - set(x.dims):
    raise ValueError("unknown dimension in isel")
  if any(not isinstance(v, slice) and (not hasattr(v, "type") or v.type.kind not in "iu") for v in indexes.values()):
    raise UnsupportedError("isel supports integer and slice indexers")
  dims = tuple(d for d in x.dims if d not in indexes or isinstance(indexes[d], slice))
  coords = dict(x.coords)
  for d, index in indexes.items():
    if d in coords:
      _, coord, attrs = coords[d]
      coords[d] = ((d,) if d in dims else (), el.call(np.asarray, [el.subscript(coord, index)]), attrs)
  data = el.subscript(x.data, tuple(indexes.get(d, slice(None)) for d in x.dims))
  return DataArray(el.call(np.asarray, [data]), dims, coords, x.name, x.attrs)


@macro
def _diff(el, x, dim, n, label):
  order = el.static_int(n, "diff order")
  if dim not in x.dims or order < 0 or label not in ("lower", "upper"):
    raise ValueError("invalid diff dimension, order or coordinate label")
  data = el.call(np.diff, [x.data], {"axis": x.dims.index(dim), "n": order})
  coords = dict(x.coords)
  if dim in coords and order:
    dims, coord, attrs = coords[dim]
    index = slice(order, None) if label == "upper" else slice(None, -order)
    coords[dim] = (dims, el.subscript(coord, index), attrs)
  return DataArray(data, x.dims, coords, x.name, x.attrs)


@macro
def _where(el, x, cond, other):
  if not isinstance(cond, DataArray) or cond.data.elt.kind != "b":
    raise UnsupportedError("where requires a boolean labeled condition")
  if isinstance(other, DataArray):
    raise UnsupportedError("where requires a scalar replacement")
  # Reuse exact index validation and named broadcast order from arithmetic.
  dims, coords = _align_names(el, x, cond)
  result = el.call(np.where, [_ordered(el, cond, dims), _ordered(el, x, dims), other])
  return DataArray(result, dims, coords, x.name, x.attrs)


def _shift_first(a, delta, fill):
  out = np.empty_like(a)
  out[...] = fill
  if delta >= 0:
    count = min(delta, len(a))
    out[count:] = a[: len(a) - count]
  else:
    count = min(-delta, len(a))
    out[: len(a) - count] = a[count:]
  return out


@macro
def _shift(el, x, mapping, kwargs, fill):
  if mapping is not None and kwargs:
    raise ValueError("supply one shift mapping or named shifts")
  mapping = kwargs if mapping is None else mapping
  if not isinstance(mapping, dict) or set(mapping) - set(x.dims):
    raise ValueError("unknown shift dimension")
  data = x.data
  if data.elt.kind != "f":
    raise UnsupportedError("shift currently requires floating data")
  for dim, delta in mapping.items():
    axis = x.dims.index(dim)
    order = (axis, *(i for i in range(data.rank) if i != axis))
    first = el.transpose(data, order)
    moved = el.call(PyFunc(_shift_first, {}), [first, delta, fill])
    data = el.transpose(moved, tuple(order.index(i) for i in range(data.rank)))
  return DataArray(data, x.dims, x.coords, x.name, x.attrs)


def _ascending(coord):
  if not np.all(coord[1:] > coord[:-1]):
    raise ValueError("sel requires a strictly increasing numeric index")


def _position(coord, label, method):
  if len(coord) == 0:
    raise KeyError("empty coordinate index")
  at = np.searchsorted(coord, label)
  if method == "nearest":
    if at == 0:
      return 0
    if at == len(coord):
      return at - 1
    return at if label - coord[at - 1] >= coord[at] - label else at - 1
  if at == len(coord) or coord[at] != label:
    raise KeyError("coordinate label is absent")
  return at


@macro
def _sel(el, x, mapping, kwargs, method):
  if mapping is not None and kwargs:
    raise ValueError("supply one selection mapping or named labels")
  labels = kwargs if mapping is None else mapping
  if not isinstance(labels, dict) or method not in (None, "nearest"):
    raise UnsupportedError("sel supports exact and nearest numeric lookups")
  indices = {}
  for dim, label in labels.items():
    if dim not in x.dims or dim not in x.coords:
      raise ValueError("sel needs an indexed dimension")
    coord = x.coords[dim][1]
    el.call(PyFunc(_ascending, {}), [coord])
    if isinstance(label, slice):
      if label.step is not None or method is not None:
        raise UnsupportedError("label slices require exact lookup and unit stride")
      lo = None if label.start is None else el.call(np.searchsorted, [coord, label.start])
      hi = None if label.stop is None else el.call(np.searchsorted, [coord, label.stop], {"side": "right"})
      indices[dim] = slice(lo, hi)
    else:
      indices[dim] = el.call(PyFunc(_position, {}), [coord, label, method])
  return el.call(_isel, [x, indices, {}])


@dataclass(eq=False)
class Window:
  __parakeet_record__ = True
  array: DataArray
  dimension: str
  width: int
  minimum: int
  center: bool
  boundary: Any

  def mean(self):
    return _aggregate(self, "mean")

  def sum(self):
    return _aggregate(self, "sum")

  def std(self):
    return _aggregate(self, "std")


@macro
def _window(el, x, mapping, kwargs, minimum, center, boundary):
  if mapping is not None and kwargs:
    raise ValueError("supply one window mapping or named widths")
  widths = kwargs if mapping is None else mapping
  if not isinstance(widths, dict) or len(widths) != 1:
    raise UnsupportedError("window requires a single named axis")
  d, width = next(iter(widths.items()))
  width = el.static_int(width, "window width")
  threshold = width if minimum is None else el.static_int(minimum, "min_periods")
  if d not in x.dims or width < 1 or threshold < 1:
    raise ValueError("invalid window dimension, width or minimum")
  if boundary not in (None, "exact", "trim"):
    raise UnsupportedError("coarsen supports exact or trimmed boundaries")
  return Window(x, d, ops.const(width), ops.const(threshold), center, boundary)


def _window_rows(data, width, minimum, center, boundary, kind):
  length = data.shape[-1]
  rows = 1
  for size in data.shape[:-1]:
    rows *= size
  flat = data.reshape((rows, length))
  if boundary == "exact" and length % width:
    raise ValueError("coarsen dimension must be a multiple of the window width")
  count = length if boundary is None else length // width

  def one(index):
    row, pos = index
    start = pos - width + 1 + ((width - 1) // 2 if center else 0) if boundary is None else pos * width
    total = 0.0
    avg = 0.0
    m2 = 0.0
    valid = 0
    for j in range(max(start, 0), min(length, start + width)):
      val = flat[row, j]
      if not np.isnan(val):
        valid += 1
        if kind == "std":
          delta = val - avg
          avg += delta / valid
          m2 += delta * (val - avg)
        else:
          total += val
    if boundary is None and valid < minimum:
      return np.nan
    if kind == "sum":
      return total
    if valid == 0:
      return np.nan
    return np.sqrt(m2 / valid) if kind == "std" else total / valid

  return imap(one, (rows, count)).reshape(data.shape[:-1] + (count,))


@macro
def _aggregate(el, w, kind):
  x = w.array
  axis = x.dims.index(w.dimension)
  order = (*(i for i in range(x.data.rank) if i != axis), axis)
  ordered = el.transpose(x.data, order)

  def compute(a, method):
    y = el.call(PyFunc(_window_rows, {}), [a, w.width, w.minimum, w.center, w.boundary, method])
    return el.cast_array(y, a.elt) if a.elt.kind == "f" else y

  if x.data.elt.kind != "f":
    raise UnsupportedError("window data must be floating-point")
  data = el.transpose(compute(ordered, kind), tuple(order.index(i) for i in range(x.data.rank)))
  coords = dict(x.coords)
  if w.boundary is not None and w.dimension in coords:
    dims, coord, attrs = coords[w.dimension]
    coords[w.dimension] = (dims, compute(coord, "mean"), attrs)
  return DataArray(data, x.dims, coords, x.name, x.attrs)
