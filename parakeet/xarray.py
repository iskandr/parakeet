"""Native labeled arrays with static dimension names and runtime coordinate buffers."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .backends.device import DeviceArray
from .dlpack import from_dlpack
from .errors import UnsupportedError
from .frontend.decorators import macro
from .labeled_time import RESOLUTION, TICKS, calendar_label, tick_parts
from .lib.adverbs import imap
from .syntax import ops
from .syntax.values import PyFunc


def _buffer(data):
  if hasattr(data, "__dask_graph__") or hasattr(data, "units") and hasattr(data, "magnitude"):
    raise UnsupportedError("compute lazy chunks or strip physical units before passing data to jit")
  if isinstance(data, (np.ndarray, DeviceArray)):
    return data
  if hasattr(data, "__dlpack_device__"):
    return from_dlpack(data)
  raise UnsupportedError(
    "labeled arrays require eager NumPy or CUDA buffers; compute lazy chunks and strip units first"
  )


def _attrs(attrs):
  if not all(isinstance(k, str) and type(v) in (bool, int, float, str) for k, v in attrs.items()):
    raise UnsupportedError("labeled array attributes must be fixed-key scalar metadata")
  return dict(attrs)


def from_xarray(obj):
  """Adapt an eager ``xarray.DataArray`` or ``xarray.Dataset`` into a Parakeet labeled container for ``@par.jit``."""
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
    temporal = None
    if arr.dtype.kind == "M" and isinstance(arr, np.ndarray):
      unit, count = np.datetime_data(arr.dtype)
      if count != 1 or unit not in TICKS:
        raise UnsupportedError("datetime coordinates require fixed units through nanoseconds")
      index = obj.indexes.get(name)
      resolution = RESOLUTION.get(getattr(index, "resolution", None), unit)
      temporal = (unit, resolution)
      arr = arr.view(np.int64)
    elif arr.dtype.kind not in "biuf":
      raise UnsupportedError("compiled coordinates require numeric labels")
    coords[name] = (coord.dims, arr, _attrs(coord.attrs), temporal)
  return DataArray(_buffer(obj.data), dims, coords, obj.name, _attrs(obj.attrs))


def _native_buffer(value):
  if isinstance(value, DeviceArray):
    import cupy as cp

    return cp.from_dlpack(value)
  return value


@dataclass(eq=False)
class Dataset:
  """Compile-time labeled dataset mapping variable names to :class:`DataArray` entries plus scalar metadata."""

  __parakeet_record__ = True
  __parakeet_ad_fields__ = ("variables",)
  variables: dict
  attrs: dict

  def __getitem__(self, name):
    return self.variables[name]

  def isel(self, indexers=None, **kwargs):
    return _dataset_select(self, "isel", indexers, kwargs, None)

  def sel(self, indexers=None, method=None, **kwargs):
    return _dataset_select(self, "sel", indexers, kwargs, method)

  def sum(self, dim=None, skipna=None):
    return _dataset_reduce(self, "sum", dim, skipna)

  def mean(self, dim=None, skipna=None):
    return _dataset_reduce(self, "mean", dim, skipna)

  def __parakeet_result__(self):
    import xarray as xr

    return xr.Dataset(self.variables, attrs=self.attrs)


@dataclass(eq=False)
class DataArray:
  """Compile-time labeled array pairing a dense data buffer with static dimension names and runtime coordinate buffers."""

  __parakeet_record__ = True
  __parakeet_ad_fields__ = ("data",)
  data: Any
  dims: tuple
  coords: dict
  name: Any
  attrs: dict

  def __parakeet_result__(self):
    import xarray as xr

    coords = {}
    for k, entry in self.coords.items():
      if len(entry) == 5:
        dims, v, attrs, temporal, keep = entry
        if not bool(keep):
          continue
      else:
        dims, v, attrs, temporal = entry
      raw = v.sync_host() if isinstance(v, DeviceArray) else v
      if temporal is not None:
        raw = np.asarray(raw).view("datetime64[" + temporal[0] + "]")
      coords[k] = (dims, raw, attrs)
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

  def argmin(self, dim=None, skipna=None):
    return _extreme_index(self, "argmin", dim, skipna)

  def argmax(self, dim=None, skipna=None):
    return _extreme_index(self, "argmax", dim, skipna)

  def cumsum(self, dim=None, skipna=None):
    return _cumsum(self, dim, skipna)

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
    return _window(self, dim, windows, min_periods, center)

  def coarsen(self, dim=None, boundary="exact", **windows):
    return _block_window(self, dim, windows, boundary)

  def isnull(self):
    return DataArray(np.isnan(self.data), self.dims, self.coords, self.name, self.attrs)


@macro
def _dataset_select(el, ds, kind, indexers, kwargs, method):
  if indexers is not None and kwargs:
    raise ValueError("supply one selection mapping or named labels")
  mapping = kwargs if indexers is None else indexers
  dims = {d for v in ds.variables.values() for d in v.dims}
  if not isinstance(mapping, dict) or set(mapping) - dims:
    raise ValueError("unknown Dataset selection dimension")
  result = {}
  for name, v in ds.variables.items():
    local = {k: index for k, index in mapping.items() if k in v.dims}
    result[name] = el.call(_isel, [v, local, {}]) if kind == "isel" else el.call(_sel, [v, local, {}, method])
  return Dataset(result, ds.attrs)


@macro
def _dataset_reduce(el, ds, kind, dim, skipna):
  selected = (dim,) if isinstance(dim, str) else dim
  known = {d for v in ds.variables.values() for d in v.dims}
  if selected is not None and (not isinstance(selected, tuple) or set(selected) - known):
    raise ValueError("unknown Dataset reduction dimension")
  result = {}
  for name, v in ds.variables.items():
    local = v.dims if selected is None else tuple(d for d in v.dims if d in selected)
    result[name] = el.call(_reduce, [v, kind, local, skipna]) if local else v
  return Dataset(result, ds.attrs)


def _ordered(el, array, dims):
  axes = tuple(array.dims.index(d) for d in dims if d in array.dims)
  ordered = el.transpose(array.data, axes) if axes != tuple(range(len(axes))) else array.data
  return (
    el.subscript(ordered, tuple(slice(None) if d in array.dims else None for d in dims))
    if len(dims) != len(axes)
    else ordered
  )


def _same_time_index(coarse, fine, factor):
  missing = np.int64(-9223372036854775807) - 1
  both_missing = (coarse == missing) & (fine == missing)
  return np.all(both_missing | (((fine % factor) == 0) & ((fine // factor) == coarse)))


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
      lentry = coords[k]
      ldim, lval, lattrs, ltime = lentry[:4]
      rdim, rval, _rattrs, rtime = meta[:4]
      if ldim != rdim or (ltime is None) != (rtime is None):
        raise UnsupportedError("coordinate dimensions or label types differ between operands")
      if ltime is None or ltime[0] == rtime[0]:
        equal = el.call(np.array_equal, [lval, rval], {"equal_nan": el.lift(True)})
      else:
        lu, ru = TICKS[ltime[0]], TICKS[rtime[0]]
        coarse, fine = (lval, rval) if lu > ru else (rval, lval)
        equal = el.call(PyFunc(_same_time_index, {}), [coarse, fine, el.lift(max(lu, ru) // min(lu, ru))])
      if ldim == () and rdim == ():
        # Non-index scalar metadata: keep if equal at runtime, drop if conflicting (matching eager xarray).
        keep = equal
        if len(lentry) == 5:
          keep = el.call(np.logical_and, [keep, lentry[4]])
        if len(meta) == 5:
          keep = el.call(np.logical_and, [keep, meta[4]])
        coords[k] = (ldim, lval, lattrs, ltime, keep)
      else:
        el.check(
          equal,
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
  acc = data.astype(np.float32) if data.dtype == np.float16 else data
  if kind == "sum":
    return np.sum(np.where(valid, acc, 0), axis=axis).astype(data.dtype)
  if kind == "std":
    count = np.asarray(np.sum(valid, axis=axis, keepdims=True)).astype(acc.dtype)
    avg = np.sum(np.where(valid, acc, 0), axis=axis, keepdims=True) / np.where(count == 0, 1, count)
    delta = np.where(valid, acc - avg, 0)
    n = np.asarray(np.sum(valid, axis=axis)).astype(acc.dtype)
    squared = np.sum(delta * delta, axis=axis)
    return np.where(n != 0, np.sqrt(squared / np.where(n == 0, 1, n)), np.nan).astype(data.dtype)
  if kind == "mean":
    total = np.sum(np.where(valid, acc, 0), axis=axis)
    count = np.asarray(np.sum(valid, axis=axis)).astype(acc.dtype)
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
  elif x.data.elt.kind == "f" and x.data.elt.itemsize == 2 and kind in ("sum", "mean", "std"):
    from .ndtypes import Float32
    from .syntax.values import TypeVal

    acc = el.call(np.asarray, [x.data], {"dtype": TypeVal(Float32)})
    raw_red = el.call(getattr(np, kind), [acc], {"axis": axes})
    reduced = el.call(np.asarray, [raw_red], {"dtype": TypeVal(x.data.elt)})
  else:
    reduced = el.call(getattr(np, kind), [x.data], {"axis": axes})
  dims = tuple(d for d in x.dims if d not in selected)
  coords = {k: meta for k, meta in x.coords.items() if not set(meta[0]).intersection(selected)}
  return DataArray(el.call(np.asarray, [reduced]), dims, coords, x.name, x.attrs)


def _first_extreme(data, axis, kind):
  valid = ~np.isnan(data)
  if not np.all(np.any(valid, axis=axis)):
    raise ValueError("All-NaN slice encountered")
  if kind == "argmax":
    return np.argmax(np.where(valid, data, -np.inf), axis=axis)
  return np.argmin(np.where(valid, data, np.inf), axis=axis)


@macro
def _extreme_index(el, x, kind, dim, skipna):
  if dim is not None and dim not in x.dims:
    raise ValueError("expected one named dimension for argmin or argmax")
  axis = x.dims.index(dim) if dim is not None else None
  data = x.data if axis is not None else el.flat_view(x.data)
  axis = 0 if axis is None else axis
  if x.data.elt.kind == "f" and (skipna is None or el.require_static(skipna, "skipna")):
    reduced = el.call(PyFunc(_first_extreme, {}), [data, el.lift(axis), kind])
  else:
    reduced = el.call(getattr(np, kind), [data], {"axis": axis})
  dims = () if dim is None else tuple(d for d in x.dims if d != dim)
  coords = {k: m for k, m in x.coords.items() if all(d in dims for d in m[0])}
  return DataArray(el.call(np.asarray, [reduced]), dims, coords, x.name, x.attrs)


@macro
def _cumsum(el, x, dim, skipna):
  dims = x.dims if dim is None or dim is Ellipsis else (dim,) if isinstance(dim, str) else dim
  if not isinstance(dims, tuple) or len(set(dims)) != len(dims) or any(d not in x.dims for d in dims):
    raise ValueError("unknown or repeated cumulative dimension")
  data = x.data
  if data.elt.kind == "f" and (skipna is None or el.require_static(skipna, "skipna")):
    data = el.call(np.where, [el.call(np.isnan, [data]), ops.ZERO, data])
  for d in dims:
    data = el.call(np.cumsum, [data], {"axis": x.dims.index(d)})
  return DataArray(data, x.dims, x.coords, x.name, x.attrs)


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
      _, coord, attrs, temporal = coords[d]
      coords[d] = ((d,) if d in dims else (), el.call(np.asarray, [el.subscript(coord, index)]), attrs, temporal)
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
    dims, coord, attrs, temporal = coords[dim]
    index = slice(order, None) if label == "upper" else slice(None, -order)
    coords[dim] = (dims, el.subscript(coord, index), attrs, temporal)
  return DataArray(data, x.dims, coords, x.name, x.attrs)


@macro
def _where(el, x, cond, other):
  if not isinstance(cond, DataArray) or cond.data.elt.kind != "b":
    raise UnsupportedError("where requires a boolean labeled condition")
  if isinstance(other, DataArray):
    raise UnsupportedError("where requires a scalar replacement")
  # Reuse exact index validation and named broadcast order from arithmetic.
  dims, coords = _align_names(el, x, cond)
  x_ord = _ordered(el, x, dims)
  c_ord = _ordered(el, cond, dims)
  other_v = other
  if hasattr(other, "type") and other.type.kind == "f":
    if x_ord.elt.kind in ("b", "i", "u") and x_ord.elt.itemsize <= 2:
      from .ndtypes import Float32
      from .syntax.values import TypeVal

      x_ord = el.call(np.asarray, [x_ord], {"dtype": TypeVal(Float32)})
      other_v = ops.cast(other, Float32)
    elif x_ord.elt.kind == "f" and other.type != x_ord.elt:
      other_v = ops.cast(other, x_ord.elt)
  result = el.call(np.where, [c_ord, x_ord, other_v])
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


def _descending(coord):
  if len(coord) < 2 or np.all(coord[1:] > coord[:-1]):
    return False
  if np.all(coord[1:] < coord[:-1]):
    return True
  raise ValueError("sel requires a strictly monotonic coordinate index")


def _position(coord, label, method):
  if len(coord) == 0:
    raise KeyError("empty coordinate index")
  at = np.searchsorted(coord, label)
  if method == "nearest":
    if at == 0:
      return 0
    if at == len(coord):
      return at - 1
    if coord.dtype.kind in ("i", "u"):
      lo = np.uint64(label) - np.uint64(coord[at - 1])
      hi = np.uint64(coord[at]) - np.uint64(label)
      return at if lo >= hi else at - 1
    return at if label - coord[at - 1] >= coord[at] - label else at - 1
  if at == len(coord) or coord[at] != label:
    raise KeyError("coordinate label is absent")
  return at


def _time_position(coord, floor, rem, scale, nearest):
  at = np.searchsorted(coord, floor, side="right")
  if not nearest:
    if rem or at == 0 or coord[at - 1] != floor:
      raise KeyError("timestamp is absent")
    return at - 1
  if not len(coord):
    raise KeyError("empty coordinate index")
  if at == 0 or at == len(coord):
    return max(0, at - 1)
  low = np.uint64(floor) - np.uint64(coord[at - 1])
  high = np.uint64(coord[at]) - np.uint64(floor)
  take_upper = high <= low or (high - low == np.uint64(1) and 2 * rem >= scale)
  return at if take_upper else at - 1


@macro
def _sel(el, x, mapping, kwargs, method):
  if mapping is not None and kwargs:
    raise ValueError("supply one selection mapping or named labels")
  labels = kwargs if mapping is None else mapping
  if not isinstance(labels, dict) or method not in (None, "nearest"):
    raise UnsupportedError("sel supports exact and nearest coordinate lookups")
  indices = {}
  for dim, label in labels.items():
    if dim not in x.dims or dim not in x.coords:
      raise ValueError("sel needs an indexed dimension")
    _, coord, _, temporal = x.coords[dim]
    if temporal:
      missing = el.call(np.equal, [coord, el.lift(np.int64(-(2**63)))])
      el.check(ops.lnot(el.call(np.any, [missing])), "ValueError", "datetime index contains NaT")
    desc = el.call(PyFunc(_descending, {}), [coord])
    ordered = el.call(PyFunc(_ascending_view, {}), [coord, desc])
    size = coord.shape[0]
    if temporal and isinstance(label, str):
      value, unit = calendar_label(label)
      ranks = ("Y", "M", *TICKS)
      if method is None and ranks.index(unit) < ranks.index(temporal[1]):
        label = slice(label, label)
      else:
        label = value
    if isinstance(label, slice):
      if label.step is not None or method is not None:
        raise UnsupportedError("label slices require exact lookup and unit stride")

      def boundary(bound, start):
        if bound is None:
          return ops.ZERO if start else size
        if not temporal:
          parts = (bound, ops.ZERO, 1)
        else:
          text = isinstance(bound, str)
          if text:
            value, unit = calendar_label(bound)
            following = value + np.timedelta64(1, unit)
            lower = tick_parts(el, value, temporal[0])
            upper = tick_parts(el, following, temporal[0])
            # String endpoint includes its entire calendar period.
            first = el.call(PyFunc(_left_tick, {}), [ordered, *lower[:2]])
            after = el.call(PyFunc(_left_tick, {}), [ordered, *upper[:2]])
            return ops.select(desc, ops.isub(size, after if start else first), first if start else after)
          parts = tick_parts(el, bound, temporal[0])
        first = el.call(PyFunc(_left_tick, {}), [ordered, *parts[:2]])
        after = el.call(np.searchsorted, [ordered, parts[0]], {"side": "right"})
        return ops.select(desc, ops.isub(size, after if start else first), first if start else after)

      indices[dim] = slice(boundary(label.start, True), boundary(label.stop, False))
    else:
      if temporal:
        parts = tick_parts(el, label, temporal[0])
        idx = el.call(
          PyFunc(_time_position, {}), [ordered, parts[0], parts[1], el.lift(parts[2]), el.lift(method == "nearest")]
        )
      else:
        idx = el.call(PyFunc(_position, {}), [ordered, label, method])
      indices[dim] = ops.select(desc, ops.isub(ops.isub(size, ops.ONE), idx), idx)
  return el.call(_isel, [x, indices, {}])


def _left_tick(coord, floor, rem):
  if rem != 0:
    return np.searchsorted(coord, floor, side="right")
  return np.searchsorted(coord, floor)


def _ascending_view(coord, desc):
  if desc:
    return coord[::-1]
  return coord


@dataclass(eq=False)
class BlockWindow:
  __parakeet_record__ = True
  array: DataArray
  widths: dict
  boundary: str

  def mean(self):
    return _block_reduce(self, "mean")

  def sum(self):
    return _block_reduce(self, "sum")

  def std(self):
    return _block_reduce(self, "std")


@macro
def _block_window(el, x, mapping, kwargs, boundary):
  if mapping is not None and kwargs:
    raise ValueError("supply one window mapping or named widths")
  widths = kwargs if mapping is None else mapping
  if not isinstance(widths, dict) or set(widths) - set(x.dims) or boundary not in ("trim", "exact"):
    raise UnsupportedError("coarsen requires named axes and exact or trimmed boundaries")
  for w in widths.values():
    if el.static_int(w, "coarsen width") < 1:
      raise ValueError("coarsen widths must be positive")
  return BlockWindow(x, widths, boundary)


def _mean_ticks(coord, width, count):
  def block(i):
    row = coord[i * width : (i + 1) * width]
    n = 0
    first = np.int64(9223372036854775807)
    for t in row:
      if t != np.int64(-9223372036854775807) - 1:
        first = min(t, first)
        n += 1
    if n == 0:
      return np.int64(-9223372036854775807) - 1
    denom = np.uint64(n)
    whole = np.uint64(0)
    residual = np.uint64(0)
    for t in row:
      if t != np.int64(-9223372036854775807) - 1:
        delta = np.uint64(t) - np.uint64(first)
        whole += delta // denom
        residual += delta % denom
        if residual >= denom:
          whole += np.uint64(1)
          residual -= denom
    return np.int64(np.uint64(first) + whole)

  return imap(lambda index: block(index[0]), (count,))


@macro
def _block_reduce(el, w, kind):
  x = w.array
  if x.data.elt.kind != "f":
    raise UnsupportedError("coarsened reductions currently require floating data")
  shape = []
  indices = []
  axes = []
  coords = dict(x.coords)
  for axis, dim in enumerate(x.dims):
    size = x.data.shape[axis]
    if dim not in w.widths:
      shape.append(size)
      indices.append(slice(None))
      continue
    width = w.widths[dim]
    if w.boundary == "exact":
      el.check(
        ops.cmp("eq", ops.imod(size, width), ops.ZERO), "ValueError", "coarsen dimension is not divisible by its window"
      )
    count = ops.idiv(size, width)
    stop = ops.imul(count, width)
    indices.append(slice(None, stop))
    axes.append(len(shape) + 1)
    shape.extend((count, width))
    if dim in coords:
      ds, coord, attrs, temporal = coords[dim]
      if temporal is not None:
        mean = el.call(PyFunc(_mean_ticks, {}), [coord, width, count])
      else:
        rows = el.call(np.reshape, [el.subscript(coord, slice(None, stop)), (count, width)])
        mean = (
          el.call(PyFunc(_nan_reduce, {}), [rows, el.lift(1), "mean"])
          if rows.elt.kind == "f"
          else el.call(np.mean, [rows], {"axis": 1})
        )
      coords[dim] = (ds, mean, attrs, temporal)
  data = el.call(np.reshape, [el.subscript(x.data, tuple(indices)), tuple(shape)])
  value = el.call(PyFunc(_nan_reduce, {}), [data, tuple(el.lift(axis) for axis in axes), kind])
  return DataArray(value, x.dims, coords, x.name, x.attrs)


@dataclass(eq=False)
class Window:
  __parakeet_record__ = True
  array: DataArray
  dimension: str
  width: int
  minimum: int
  center: bool

  def mean(self):
    return _aggregate(self, "mean")

  def sum(self):
    return _aggregate(self, "sum")

  def std(self):
    return _aggregate(self, "std")


@macro
def _window(el, x, mapping, kwargs, minimum, center):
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
  return Window(x, d, ops.const(width), ops.const(threshold), center)


def _window_rows(data, width, minimum, center, kind):
  length = data.shape[-1]
  rows = 1
  for size in data.shape[:-1]:
    rows *= size
  flat = data.reshape((rows, length))

  def one(index):
    row, pos = index
    start = pos - width + 1 + ((width - 1) // 2 if center else 0)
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
    if valid < minimum:
      return np.nan
    if kind == "sum":
      return total
    if valid == 0:
      return np.nan
    return np.sqrt(m2 / valid) if kind == "std" else total / valid

  return imap(one, (rows, length)).reshape(data.shape)


@macro
def _aggregate(el, w, kind):
  x = w.array
  axis = x.dims.index(w.dimension)
  order = (*(i for i in range(x.data.rank) if i != axis), axis)
  ordered = el.transpose(x.data, order)

  def compute(a, method):
    y = el.call(PyFunc(_window_rows, {}), [a, w.width, w.minimum, w.center, method])
    return el.cast_array(y, a.elt) if a.elt.kind == "f" else y

  if x.data.elt.kind != "f":
    raise UnsupportedError("window data must be floating-point")
  data = el.transpose(compute(ordered, kind), tuple(order.index(i) for i in range(x.data.rank)))
  return DataArray(data, x.dims, x.coords, x.name, x.attrs)
