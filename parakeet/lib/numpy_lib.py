"""Staged implementations of the supported NumPy API."""

from __future__ import annotations

import numpy as np

from .. import prims
from ..errors import StaticValueError, TypeInferenceError, UnsupportedError
from ..ndtypes import Bool, Float32, Float64, Int64, ScalarType, UInt64, WeakBool, join, weak_of_kind
from ..syntax import ops
from ..syntax.ir import Assign, Const, Expr, ForRange, If, IndexScatter, ReleaseScope, ScatterUpdate, Scope, Store, Var
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, imul, iprod, isub
from ..syntax.values import (
  CHEAP_COST,
  ArrayVal,
  BatchedVal,
  ChainVal,
  FixedListVal,
  ListVal,
  ProductVal,
  RangeVal,
  TypeVal,
  VecVal,
  describe,
)
from .core import (
  along_axis,
  array_literal,
  build_map,
  convert,
  method,
  norm_axis,
  packing,
  prop,
  reduce_values,
  register,
  stack_arrays,
)

UF = prims.UFUNCS
# NumPy 2.x has shipped both Python int and np.intp for the no-axis fast path.
_COUNT_RETURNS_PYTHON_INT = type(np.count_nonzero(np.empty(0))) is int
_NO_VALUE = getattr(np, "_NoValue", object())


def _arr(el, v, what: str = "argument") -> ArrayVal:
  """Coerce to an array (scalars become 0-d arrays)."""
  return el.as_array(v, what)


def _dtype(el, dtype, default: ScalarType) -> ScalarType:
  return default if dtype is None else el.as_dtype(dtype)


def _float_type(elt: ScalarType) -> ScalarType:
  if elt.low_precision:
    return Float32
  return elt if elt.kind == "f" else Float64


def _use(el, a: ArrayVal) -> ArrayVal:
  if a.buf is None and a.cost > CHEAP_COST:
    a = el.as_concrete(a)
  el.consume(a)
  return a


def _axes(el, axis, rank: int) -> list[int] | None:
  if axis is None:
    return None
  if isinstance(axis, tuple):
    out = [norm_axis(el, a, rank) for a in axis]
    if len(set(out)) != len(out):
      raise el.error(StaticValueError, "duplicate value in 'axis'")
    return sorted(out)
  return [norm_axis(el, axis, rank)]


def _keepdims(el, result, arr: ArrayVal, axes, keepdims):
  if not el.static_bool(keepdims, "keepdims") if not isinstance(keepdims, bool) else not keepdims:
    return result
  res = el.as_array(result)
  positions = list(range(arr.rank)) if axes is None else axes
  return el.expand_dims(res, positions)


# ---------------------------------------------------------------------------
# properties
# ---------------------------------------------------------------------------


@prop("shape")
def _shape(el, x):
  return x.shape if isinstance(x, ArrayVal) else ()


@prop("ndim")
def _ndim(el, x):
  return Const(x.rank if isinstance(x, ArrayVal) else 0, I)


@prop("size")
def _size(el, x):
  return el.tmp(ops.iprod(x.shape), "size") if isinstance(x, ArrayVal) else ONE


@prop("dtype")
def _dtype_prop(el, x):
  return TypeVal(x.elt if isinstance(x, ArrayVal) else x.type.strong)


@prop("itemsize")
def _itemsize(el, x):
  return Const((x.elt if isinstance(x, ArrayVal) else x.type).itemsize, I)


@prop("nbytes")
def _nbytes(el, x):
  return el.tmp(imul(_size(el, x), _itemsize(el, x)), "nbytes")


@prop("T")
def _T(el, x):
  return el.transpose(x) if isinstance(x, ArrayVal) else x


@prop("real")
def _real(el, x):
  return x


@prop("imag")
def _imag(el, x):
  if isinstance(x, ArrayVal):
    return el.delayed(x.elt, x.shape, lambda idx: Const(0, x.elt), cost=0)
  return Const(0, x.type)


@prop("flat")
def _flat(el, x):
  return el.flat_view(_arr(el, x))


# ---------------------------------------------------------------------------
# constructors
# ---------------------------------------------------------------------------


def _check_order(el, order, name: str, *, allow: tuple[str, ...], support: tuple[str, ...]) -> str:
  if order is None:
    return "C"
  if isinstance(order, Const) and isinstance(order.value, str):
    order = order.value
  if not isinstance(order, str) or len(order) != 1:
    raise el.error(StaticValueError, f"{name}() order not understood: {order!r}")
  o = order.upper()
  if o not in allow:
    raise el.error(StaticValueError, f"{name}() order not understood: {order!r}")
  if o not in support:
    raise el.error(UnsupportedError, f"{name}(order={order!r}) is not supported")
  return o


def _full(el, shape, value: Expr | None, elt: ScalarType, zero: bool = False) -> ArrayVal:
  dims = el.shape_tuple(shape)
  out = el.alloc_array(elt, dims, zero=zero)
  if value is not None:
    el.fill(out, value)
  return out


@register(np.zeros, compat_defaults={"device": (None, "cpu"), "like": (None,)})
def zeros(el, shape, dtype=None, order="C"):
  from . import complex_lib

  _check_order(el, order, "zeros", allow=("C", "F"), support=("C",))
  if complex_lib.is_complex_dtype(dtype):
    return complex_lib.complex_zeros(el, shape, dtype)
  return _full(el, shape, None, _dtype(el, dtype, Float64), zero=True)


@register(np.ones, compat_defaults={"device": (None, "cpu"), "like": (None,)})
def ones(el, shape, dtype=None, order="C"):
  from . import complex_lib

  _check_order(el, order, "ones", allow=("C", "F"), support=("C",))
  if complex_lib.is_complex_dtype(dtype):
    return complex_lib.complex_ones(el, shape, dtype)
  elt = _dtype(el, dtype, Float64)
  return _full(el, shape, Const(1, elt), elt)


@register(np.empty, compat_defaults={"device": (None, "cpu"), "like": (None,)})
def empty(el, shape, dtype=None, order="C"):
  from . import complex_lib

  _check_order(el, order, "empty", allow=("C", "F"), support=("C",))
  if complex_lib.is_complex_dtype(dtype):
    return complex_lib.complex_empty(el, shape, dtype)
  return _full(el, shape, None, _dtype(el, dtype, Float64))


@register(np.full, compat_defaults={"device": (None, "cpu"), "like": (None,)})
def full(el, shape, fill_value, dtype=None, order="C"):
  from . import complex_lib

  _check_order(el, order, "full", allow=("C", "F"), support=("C",))
  if complex_lib.is_complex_dtype(dtype) or complex_lib.is_complex(fill_value):
    return complex_lib.complex_full(el, shape, fill_value, dtype)
  value = el.as_scalar(fill_value, "fill_value")
  elt = _dtype(el, dtype, value.type.strong)
  return _full(el, shape, cast(value, elt), elt)


def _like(el, a, dtype):
  a = _arr(el, a)
  return a, _dtype(el, dtype, a.elt)


@register(np.zeros_like)
def zeros_like(el, a, dtype=None):
  from ..syntax.records import ComplexArray, ComplexTypeVal
  from . import complex_lib

  if isinstance(a, ComplexArray) and dtype is None:
    return complex_lib.complex_zeros(el, a.shape, ComplexTypeVal(a.elt))
  if complex_lib.is_complex_dtype(dtype):
    shape = a.shape if isinstance(a, ComplexArray) else _arr(el, a).shape
    return complex_lib.complex_zeros(el, shape, dtype)
  if isinstance(a, ComplexArray):
    return _full(el, a.shape, None, _dtype(el, dtype, Float64), zero=True)
  a, elt = _like(el, a, dtype)
  return _full(el, a.shape, None, elt, zero=True)


@register(np.ones_like)
def ones_like(el, a, dtype=None):
  from ..syntax.records import ComplexArray, ComplexTypeVal
  from . import complex_lib

  if isinstance(a, ComplexArray) and dtype is None:
    return complex_lib.complex_ones(el, a.shape, ComplexTypeVal(a.elt))
  if complex_lib.is_complex_dtype(dtype):
    shape = a.shape if isinstance(a, ComplexArray) else _arr(el, a).shape
    return complex_lib.complex_ones(el, shape, dtype)
  if isinstance(a, ComplexArray):
    elt = _dtype(el, dtype, Float64)
    return _full(el, a.shape, Const(1, elt), elt)
  a, elt = _like(el, a, dtype)
  return _full(el, a.shape, Const(1, elt), elt)


@register(np.empty_like)
def empty_like(el, a, dtype=None):
  from ..syntax.records import ComplexArray, ComplexTypeVal
  from . import complex_lib

  if isinstance(a, ComplexArray) and dtype is None:
    return complex_lib.complex_empty(el, a.shape, ComplexTypeVal(a.elt))
  if complex_lib.is_complex_dtype(dtype):
    shape = a.shape if isinstance(a, ComplexArray) else _arr(el, a).shape
    return complex_lib.complex_empty(el, shape, dtype)
  if isinstance(a, ComplexArray):
    return _full(el, a.shape, None, _dtype(el, dtype, Float64))
  a, elt = _like(el, a, dtype)
  return _full(el, a.shape, None, elt)


@register(np.full_like)
def full_like(el, a, fill_value, dtype=None):
  from ..syntax.records import ComplexArray, ComplexTypeVal
  from . import complex_lib

  if (
    (isinstance(a, ComplexArray) and dtype is None)
    or complex_lib.is_complex_dtype(dtype)
    or complex_lib.is_complex(fill_value)
  ):
    shape = a.shape if isinstance(a, ComplexArray) else _arr(el, a).shape
    dt = dtype if dtype is not None else (ComplexTypeVal(a.elt) if isinstance(a, ComplexArray) else None)
    return complex_lib.complex_full(el, shape, fill_value, dt)
  a, elt = _like(el, a, dtype)
  return _full(el, a.shape, cast(el.as_scalar(fill_value, "fill_value"), elt), elt)


@register(np.arange, compat_defaults={"device": (None, "cpu"), "like": (None,)})
def arange(el, start, stop=None, step=None, dtype=None):
  if stop is None:
    start, stop = Const(0, I), start
  if step is None:
    step = Const(1, I)
  parts = [el.as_scalar(v, "arange argument") for v in (start, stop, step)]
  t = parts[0].type
  for p in parts[1:]:
    t = join(t, p.type)
  if t.kind == "f":
    ft = t.strong if dtype is None else el.as_dtype(dtype)
    start_f, stop_f, step_f = (el.tmp(cast(p, Float64)) for p in parts)
    el.check(ops.prim("ne", (step_f, Const(0.0, Float64)), Bool), "ZeroDivisionError", "arange step cannot be zero")
    span = ops.prim("div", (ops.prim("sub", (stop_f, start_f), Float64), step_f), Float64)
    n = el.tmp(ops.imax(cast(ops.prim("ceil", (span,), Float64), I), 0), "n")
    el.nonneg.add(n.uid) if isinstance(n, Var) else None

    def fn(idx):
      x = ops.prim("add", (start_f, ops.prim("mul", (cast(idx[0], Float64), step_f), Float64)), Float64)
      return cast(x, ft)

    return el.delayed(ft, (n,), fn, cost=2)
  rng = RangeVal(cast(parts[0], I), cast(parts[1], I), cast(parts[2], I))
  arr = el.range_array(rng)
  elt = Int64 if t.weak or t.kind == "b" else t.strong
  if dtype is not None:
    elt = el.as_dtype(dtype)
  return el.cast_array(arr, elt)


@register(np.eye)
def eye(el, N, M=None, k=0, dtype=None):
  n = el.as_index(N, "N")
  m = n if M is None else el.as_index(M, "M")
  kk = el.tmp(el.as_index(k, "k"))
  elt = _dtype(el, dtype, Float64)
  n, m = el.check_dims((n, m))
  return el.delayed(
        elt, (n, m),
        lambda idx: ops.select(cmp("eq", isub(idx[1], idx[0]), kk), Const(1, elt), Const(0, elt)),
        cost=1,
    )  # fmt: skip


@register(np.identity)
def identity(el, n, dtype=None):
  return eye(el, n, dtype=dtype)


def _apply_ndmin(el, arr, nd: int):
  from ..syntax.records import ComplexArray

  if nd <= arr.rank:
    return arr
  axes = list(range(nd - arr.rank))
  if isinstance(arr, ComplexArray):
    return ComplexArray(el.expand_dims(arr.re, axes), el.expand_dims(arr.im, axes))
  return el.expand_dims(arr, axes)


def _array_impl(el, obj, dtype=None, copy=None, order=None, ndmin=0, *, name: str, contiguous: bool = False):
  from ..frontend.local_sets import SortedRows
  from ..syntax.records import ComplexArray, ComplexScalar
  from . import complex_lib

  _check_order(el, order, name, allow=("C", "F", "A", "K"), support=("C", "A", "K"))
  copy_mode = copy if (copy is None or isinstance(copy, bool)) else el.static_bool(copy, "copy")
  nd = el.static_int(ndmin, "ndmin") if not isinstance(ndmin, int) else ndmin

  if isinstance(obj, SortedRows):
    obj = el.as_array(obj)

  if isinstance(obj, (ComplexArray, ComplexScalar)) or complex_lib.is_complex_dtype(dtype):
    if copy_mode is False:
      if not isinstance(obj, ComplexArray):
        raise el.error(StaticValueError, "Unable to avoid copy while creating an array as requested")
      if dtype is not None and complex_lib.complex_float_elt(el, dtype) is not obj.elt:
        raise el.error(StaticValueError, "Unable to avoid copy while creating an array as requested")
      return _apply_ndmin(el, obj, nd)
    if dtype is not None:
      res = (
        complex_lib.complex_astype(el, obj, dtype)
        if complex_lib.is_complex(obj)
        else complex_lib.make_complex(el, *complex_lib.to_parts(el, obj, complex_lib.complex_float_elt(el, dtype)))
      )
    elif isinstance(obj, ComplexScalar):
      res = ComplexArray(el.scalar_to_array(obj.re), el.scalar_to_array(obj.im))
    else:
      res = obj
    if copy_mode is True and isinstance(res, ComplexArray):
      if res.re.buf is not None or el.get_roots(res.re) or res.im.buf is not None or el.get_roots(res.im):
        res = ComplexArray(el.materialize(res.re), el.materialize(res.im))
    return _apply_ndmin(el, res, nd)

  if isinstance(obj, (tuple, ListVal)):
    seq = obj.items if isinstance(obj, ListVal) else obj
    if seq and any(complex_lib.is_complex(x) for x in seq):
      if copy_mode is False:
        raise el.error(StaticValueError, "Unable to avoid copy while creating an array as requested")
      return _apply_ndmin(el, complex_lib.complex_stack(el, seq, axis=0, dtype=dtype), nd)

  elt = None if dtype is None else el.as_dtype(dtype)
  if copy_mode is False:
    if not isinstance(obj, ArrayVal):
      raise el.error(StaticValueError, "Unable to avoid copy while creating an array as requested")
    if elt is not None and elt is not obj.elt:
      raise el.error(StaticValueError, "Unable to avoid copy while creating an array as requested")
    return _apply_ndmin(el, obj, nd)

  if isinstance(obj, ListVal):
    arr = array_literal(el, list(obj.items), elt)
  elif isinstance(obj, VecVal):
    arr = el.vec_to_array(obj)
  elif isinstance(obj, FixedListVal):
    arr = el.fixed_list_to_array(obj)
  elif isinstance(obj, (ChainVal, ProductVal, BatchedVal)):
    arr = el.as_array(obj)
  elif isinstance(obj, tuple):
    arr = array_literal(el, list(obj), elt)
  elif isinstance(obj, Expr):
    arr = el.scalar_to_array(obj if elt is None else cast(obj, elt))
  elif isinstance(obj, RangeVal):
    arr = el.range_array(obj)
  elif isinstance(obj, ArrayVal):
    arr = obj
  else:
    raise el.error(TypeInferenceError, f"cannot build an array from {describe(obj)}")
  if elt is not None:
    arr = el.cast_array(arr, elt)
  if copy_mode is True and (arr.buf is not None or el.get_roots(arr)):
    arr = el.materialize(arr)
  elif contiguous and arr.buf is not None and arr.rank == 1:
    s0, n0 = arr.strides[0], arr.shape[0]
    if isinstance(s0, Const) and s0.value != 1 and not (isinstance(n0, Const) and n0.value <= 1):
      arr = el.materialize(arr)
  return _apply_ndmin(el, arr, nd)


@register(
  np.array,
  compat_defaults={"device": (None, "cpu"), "like": (None,), "subok": (False,)},
)
def array(el, obj, dtype=None, copy=True, order="K", ndmin=0):
  return _array_impl(el, obj, dtype=dtype, copy=copy, order=order, ndmin=ndmin, name="array")


@register(
  np.asarray,
  np.asanyarray,
  compat_defaults={"device": (None, "cpu"), "like": (None,)},
)
def asarray(el, a, dtype=None, order=None, copy=None):
  return _array_impl(el, a, dtype=dtype, copy=copy, order=order, name="asarray")


@register(
  np.ascontiguousarray,
  compat_defaults={"like": (None,)},
)
def ascontiguousarray(el, a, dtype=None):
  arr = _array_impl(el, a, dtype=dtype, copy=None, order="C", name="ascontiguousarray", contiguous=True)
  if isinstance(arr, ArrayVal) and arr.rank >= 1 and not (arr.concrete and arr.contig):
    arr = el.materialize(arr)
  return arr


@register(np.copy)
@method("copy")
def copy(el, a, order="K"):
  from ..syntax.records import ComplexArray

  _check_order(el, order, "copy", allow=("C", "F", "A", "K"), support=("C", "A", "K"))
  if isinstance(a, ComplexArray):
    return ComplexArray(el.materialize(a.re), el.materialize(a.im))
  a = _arr(el, a)
  return el.materialize(a)


@method("astype")
def astype(el, a, dtype, copy=True):
  from ..syntax.records import ComplexArray
  from . import complex_lib

  do_copy = copy if isinstance(copy, bool) else el.static_bool(copy, "copy")
  if complex_lib.is_complex(a) or complex_lib.is_complex_dtype(dtype):
    if complex_lib.is_complex(a):
      elt = complex_lib.complex_float_elt(el, dtype)
      if isinstance(a, ComplexArray) and a.elt is elt:
        return ComplexArray(el.materialize(a.re), el.materialize(a.im)) if do_copy else a
      return complex_lib.complex_astype(el, a, dtype)
    elt = complex_lib.complex_float_elt(el, dtype)
    re, im = complex_lib.to_parts(el, a, elt)
    return complex_lib.make_complex(el, re, im)
  a = _arr(el, a)
  elt = el.as_dtype(dtype)
  if a.elt is elt:
    if not do_copy:
      return a
    if a.buf is not None or el.get_roots(a):
      return el.materialize(a)
    return a
  return el.cast_array(a, elt)


@method("fill")
def fill(el, a, value):
  if not isinstance(a, ArrayVal):
    raise el.error(TypeInferenceError, "fill() needs an array")
  el.force_inplace(a)
  el.store_array(a, el.as_scalar(value, "fill value"))
  return None


@method("item")
def item(el, a, *index):
  a = _arr(el, a)
  if len(index) == 1 and not isinstance(index[0], tuple):
    v = el.as_scalar(el.getitem(el.flat_view(a) if a.rank != 1 else a, index[0]))
  elif index:
    v = el.as_scalar(el.getitem(a, tuple(index) if len(index) > 1 else index[0]))
  else:
    v = el.as_scalar(a, "array passed to item()")
  return cast(v, weak_of_kind(v.type.kind))  # item() returns a Python scalar


@method("tolist")
def tolist(el, a):
  raise el.error(UnsupportedError, "tolist() is not supported: compiled code has no Python lists")


# ---------------------------------------------------------------------------
# shape manipulation
# ---------------------------------------------------------------------------


@register(np.reshape, aliases={"newshape": "shape"}, compat_defaults={"copy": (None, False)})
def reshape(el, a, shape, *more, order="C"):
  from ..syntax.records import ComplexArray

  o = _check_order(el, order, "reshape", allow=("C", "F", "A"), support=("C", "F"))
  if more:
    shape = (shape, *more)
  dims = el.shape_tuple(shape, "new shape")

  def _reshape_one(arr: ArrayVal) -> ArrayVal:
    if o == "F":
      t = el.transpose(arr) if arr.rank > 1 else arr
      r = el.reshape(t, dims[::-1])
      return el.transpose(r) if r.rank > 1 else r
    return el.reshape(arr, dims)

  if isinstance(a, ComplexArray):
    return ComplexArray(_reshape_one(a.re), _reshape_one(a.im))
  return _reshape_one(_arr(el, a))


@method("reshape", aliases={"newshape": "shape"}, compat_defaults={"copy": (None, False)})
def _reshape_method(el, a, *more, shape=None, order="C"):
  if shape is not None:
    if more:
      raise el.error(TypeInferenceError, "reshape() got multiple values for argument 'shape'")
    target = shape
  elif len(more) == 1:
    target = more[0]
  else:
    target = more
  return reshape(el, a, target, order=order)


@register(np.ravel)
@method("ravel")
def ravel(el, a, order="C"):
  from ..syntax.records import ComplexArray

  o = _check_order(el, order, "ravel", allow=("C", "F", "A", "K"), support=("C", "F"))

  def _ravel_one(arr: ArrayVal) -> ArrayVal:
    if o == "F" and arr.rank > 1:
      arr = el.transpose(arr)
    flat = el.flat_view(arr)
    if flat.buf is not None:
      s0 = flat.strides[0]
      n0 = flat.shape[0]
      is_contig_1d = (isinstance(s0, Const) and s0.value == 1) or (isinstance(n0, Const) and n0.value <= 1)
      if not is_contig_1d:
        # Non-contiguous concrete input (e.g. stepped slice x[::2]): NumPy
        # returns a C-contiguous copy rather than a strided alias.
        el.consume(flat)
        return el.delayed(
          flat.elt,
          flat.shape,
          lambda idx, _f=flat: el.elem(_f, idx),
          roots=el.get_roots(flat),
          cost=flat.cost,
        )
    return flat

  if isinstance(a, ComplexArray):
    return ComplexArray(_ravel_one(a.re), _ravel_one(a.im))
  return _ravel_one(_arr(el, a))


@method("flatten")
def flatten(el, a, order="C"):
  from ..syntax.records import ComplexArray

  o = _check_order(el, order, "flatten", allow=("C", "F", "A", "K"), support=("C", "F"))

  def _flatten_one(arr: ArrayVal) -> ArrayVal:
    if o == "F" and arr.rank > 1:
      arr = el.transpose(arr)
    return el.materialize(el.flat_view(arr))

  if isinstance(a, ComplexArray):
    return ComplexArray(_flatten_one(a.re), _flatten_one(a.im))
  return _flatten_one(_arr(el, a))


@register(np.transpose)
def transpose(el, a, axes=None):
  from ..syntax.records import ComplexArray

  if isinstance(a, ComplexArray):
    if axes is None:
      return ComplexArray(el.transpose(a.re), el.transpose(a.im))
    perm = [el.static_int(x, "axes") % max(a.rank, 1) for x in (axes if isinstance(axes, tuple) else (axes,))]
    return ComplexArray(el.transpose(a.re, perm), el.transpose(a.im, perm))
  a = _arr(el, a)
  if axes is None:
    return el.transpose(a)
  perm = [el.static_int(x, "axes") % max(a.rank, 1) for x in (axes if isinstance(axes, tuple) else (axes,))]
  return el.transpose(a, perm)


@method("transpose")
def _transpose_method(el, a, *axes):
  if not axes:
    return transpose(el, a)
  if len(axes) == 1:
    return transpose(el, a, axes[0])
  return transpose(el, a, tuple(axes))


@register(np.swapaxes)
@method("swapaxes")
def swapaxes(el, a, axis1, axis2):
  a = _arr(el, a)
  i, j = norm_axis(el, axis1, a.rank), norm_axis(el, axis2, a.rank)
  perm = list(range(a.rank))
  perm[i], perm[j] = perm[j], perm[i]
  return el.transpose(a, perm)


@register(getattr(np, "matrix_transpose", None))
def matrix_transpose(el, x):
  a = _arr(el, x)
  if a.rank < 2:
    raise el.error(TypeInferenceError, f"matrix_transpose() requires at least a 2-d array, got {a.rank}-d")
  return swapaxes(el, a, -1, -2)


@register(np.moveaxis)
def moveaxis(el, a, source, destination):
  a = _arr(el, a)
  s, d = norm_axis(el, source, a.rank), norm_axis(el, destination, a.rank)
  perm = [k for k in range(a.rank) if k != s]
  perm.insert(d, s)
  return el.transpose(a, perm)


@register(np.expand_dims)
def expand_dims(el, a, axis):
  a = _arr(el, a)
  axes = axis if isinstance(axis, tuple) else (axis,)
  rank = a.rank + len(axes)
  return el.expand_dims(a, [norm_axis(el, x, rank) for x in axes])


@register(np.squeeze)
@method("squeeze")
def squeeze(el, a, axis=None):
  a = _arr(el, a)
  if axis is None:
    drop = []
    for k, d in enumerate(a.shape):
      if isinstance(d, Const) and d.value == 1:
        drop.append(k)
      elif not el.is_not_one(d):
        raise el.error(
          StaticValueError,
          f"squeeze() cannot tell at compile time whether dimension {k} has length 1 "
          "(the number of dimensions of the result must be known)",
          hint="pass the axis explicitly, e.g. np.squeeze(x, axis=1)",
        )
  else:
    drop = _axes(el, axis, a.rank) or []
    for k in drop:
      d = a.shape[k]
      if isinstance(d, Const):
        if d.value != 1:
          raise el.error(StaticValueError, "cannot select an axis to squeeze out which has size not equal to one")
      else:
        el.check(
          cmp("eq", d, 1),
          "ValueError",
          "cannot select an axis to squeeze out which has size not equal to one",
        )
  if not drop:
    return a
  mapping = []
  shape = []
  for k in range(a.rank):
    if k in drop:
      mapping.append((None, ZERO, ZERO))
    else:
      mapping.append((len(shape), ZERO, ONE))
      shape.append(a.shape[k])
  return el.remap(a, shape, mapping)


@register(np.atleast_1d)
def atleast_1d(el, a):
  a = _arr(el, a)
  return el.expand_dims(a, [0]) if a.rank == 0 else a


@register(np.atleast_2d)
def atleast_2d(el, a):
  a = _arr(el, a)
  while a.rank < 2:
    a = el.expand_dims(a, [0])
  return a


@register(np.broadcast_to)
def broadcast_to(el, a, shape):
  a = _arr(el, a)
  out = el.broadcast_to(a, el.check_dims(el.shape_tuple(shape)), check=True)
  if out is a:
    if a.buf is not None:
      out = ArrayVal(a.elt, a.shape, buf=a.buf, offset=a.offset, strides=a.strides, roots=a.roots, contig=a.contig)
      out.inj = a.inj
      out.base = a if a.contig else a.base
      out.view_parent = a
      out.view_spec = ("remap", tuple((k, ZERO, ONE) for k in range(a.rank)))
    else:
      el.consume(a)
      out = el.delayed(
        a.elt, a.shape, lambda idx, _a=a: el.elem(_a, idx), roots=el.get_roots(a), cost=a.cost, origin=a.origin
      )
  out.readonly = True
  return out


@register(np.flip)
def flip(el, a, axis=None):
  a = _arr(el, a)
  axes = _axes(el, axis, a.rank)
  if axes is None:
    axes = list(range(a.rank))
  mapping = []
  for k in range(a.rank):
    if k in axes:
      mapping.append((k, isub(a.shape[k], 1), Const(-1, I)))
    else:
      mapping.append((k, ZERO, ONE))
  return el.remap(a, a.shape, mapping)


@register(np.flipud)
def flipud(el, a):
  return flip(el, a, 0)


@register(np.fliplr)
def fliplr(el, a):
  return flip(el, a, 1)


def _sequence(el, seq, what: str) -> list[ArrayVal]:
  if isinstance(seq, ListVal):
    return [_arr(el, x) for x in seq.items]
  if isinstance(seq, tuple):
    return [_arr(el, x) for x in seq]
  if isinstance(seq, ArrayVal) and seq.rank >= 1 and isinstance(seq.shape[0], Const):
    return [el.as_array(el.getitem(seq, Const(k, I))) for k in range(seq.shape[0].value)]
  raise el.error(
    TypeInferenceError,
    f"{what} expects a tuple or list of arrays whose length is known at compile time, got {describe(seq)}",
  )


@register(np.concatenate, getattr(np, "concat", None))
def concatenate(el, arrays, axis=0, dtype=None):
  from . import complex_lib

  raw = list(arrays.items) if isinstance(arrays, ListVal) else (list(arrays) if isinstance(arrays, tuple) else None)
  if raw is not None and (any(complex_lib.is_complex(x) for x in raw) or complex_lib.is_complex_dtype(dtype)):
    return complex_lib.complex_concatenate(el, raw, axis=axis, dtype=dtype)
  arrs = _sequence(el, arrays, "concatenate()")
  if not arrs:
    raise el.error(StaticValueError, "need at least one array to concatenate")
  if axis is None:
    arrs = [el.flat_view(a) for a in arrs]
    axis = 0
  rank = arrs[0].rank
  if rank == 0:
    raise el.error(TypeInferenceError, "zero-dimensional arrays cannot be concatenated")
  if any(a.rank != rank for a in arrs):
    raise el.error(TypeInferenceError, "all the input arrays must have the same number of dimensions")
  k = norm_axis(el, axis, rank)
  elt = arrs[0].elt
  for a in arrs[1:]:
    elt = join(elt, a.elt)
  if dtype is not None:
    elt = el.as_dtype(dtype)
  first = arrs[0]
  total: Expr = ZERO
  for a in arrs:
    total = iadd(total, a.shape[k])
    for d in range(rank):
      if d != k and not el.dim_equal(a.shape[d], first.shape[d]):
        el.check(
                    cmp("eq", a.shape[d], first.shape[d]), "ValueError",
                    f"all the input array dimensions except for the concatenation axis must match exactly "
                    f"(axis {d}: {{0}} vs {{1}})", first.shape[d], a.shape[d],
                )  # fmt: skip
  shape = first.shape[:k] + (el.tmp(total, "n"),) + first.shape[k + 1 :]
  out = el.alloc_array(elt, shape, label="cat")
  pos: Expr = ZERO
  with packing(el, out) as parts:
    for a in arrs:
      mapping = [(d, pos if d == k else ZERO, ONE) for d in range(rank)]
      view = el.remap(out, a.shape, mapping)
      el.store_array(view, a)
      parts.append((view, a))
      pos = el.tmp(iadd(pos, a.shape[k]), "pos")
  return out


@register(np.stack)
def stack(el, arrays, axis=0):
  from . import complex_lib

  raw = list(arrays.items) if isinstance(arrays, ListVal) else (list(arrays) if isinstance(arrays, tuple) else None)
  if raw is not None and any(complex_lib.is_complex(x) for x in raw):
    return complex_lib.complex_stack(el, raw, axis=axis)
  arrs = _sequence(el, arrays, "stack()")
  if not arrs:
    raise el.error(StaticValueError, "need at least one array to stack")
  if any(a.rank != arrs[0].rank for a in arrs):
    raise el.error(TypeInferenceError, "all input arrays must have the same shape")
  return stack_arrays(el, arrs, el.static_int(axis, "axis") if not isinstance(axis, int) else axis)


@register(np.vstack)
def vstack(el, arrays):
  arrs = [atleast_2d(el, a) for a in _sequence(el, arrays, "vstack()")]
  return concatenate(el, tuple(arrs), 0)


@register(np.hstack)
def hstack(el, arrays):
  arrs = [atleast_1d(el, a) for a in _sequence(el, arrays, "hstack()")]
  return concatenate(el, tuple(arrs), 0 if arrs and arrs[0].rank == 1 else 1)


@register(np.column_stack)
def column_stack(el, arrays):
  arrs = []
  for a in _sequence(el, arrays, "column_stack()"):
    arrs.append(el.expand_dims(a, [1]) if a.rank < 2 else a)
  return concatenate(el, tuple(arrs), 1)


@register(np.tile)
def tile(el, a, reps):
  a = _arr(el, a)
  reps_t = el.check_dims(el.shape_tuple(reps, "reps"))
  rank = max(a.rank, len(reps_t))
  while a.rank < rank:
    a = el.expand_dims(a, [0])
  reps_t = (ONE,) * (rank - len(reps_t)) + tuple(reps_t)
  a = _use(el, a)
  shape = tuple(el.tmp(imul(d, r), "n") for d, r in zip(a.shape, reps_t))
  src_shape = a.shape

  def fn(idx):
    return el.elem(a, tuple(ops.imod(i, ops.imax(d, 1)) for i, d in zip(idx, src_shape)))

  return el.delayed(a.elt, shape, fn, roots=el.get_roots(a), cost=a.cost + rank)


@register(np.repeat)
def repeat(el, a, repeats, axis=None):
  a = _arr(el, a)
  if axis is None:
    a = el.flat_view(a) if a.rank != 1 else a
    k = 0
  else:
    k = norm_axis(el, axis, a.rank)

  if isinstance(repeats, ArrayVal) and repeats.rank > 0:
    from ..ndtypes import BufType
    from ..syntax.ir import IndexExpand
    from ..syntax.values import Root

    rep = _arr(el, repeats)
    if rep.rank != 1 or rep.elt.kind not in "iu":
      raise el.error(TypeInferenceError, f"repeat() array repeats must be 1-d integers, got {describe(rep)}")
    n = a.shape[k]
    if isinstance(rep.shape[0], Const) and rep.shape[0].value == 1:
      r = el.tmp(cast(el.elem(rep, (ZERO,)), I), "rep")
      el.check(cmp("ge", r, ZERO), "ValueError", "repeats may not contain negative values")
      a = _use(el, a)
      shape = tuple(el.tmp(imul(d, r), "n") if j == k else d for j, d in enumerate(a.shape))

      def fn_s(idx):
        return el.elem(a, tuple(ops.idiv(i, ops.imax(r, 1)) if j == k else i for j, i in enumerate(idx)))

      return el.delayed(a.elt, shape, fn_s, roots=el.get_roots(a), cost=a.cost + 1)

    el.check(
      cmp("eq", rep.shape[0], n),
      "ValueError",
      "operands could not be broadcast together with shape ({0},) ({1},)",
      n,
      rep.shape[0],
    )
    rep_c = el.as_concrete(rep) if rep.buf is None and rep.cost > CHEAP_COST else rep
    el.consume(rep_c)
    idx = Var("i", I)
    el.nonneg.add(idx.uid)
    el.upper[idx.uid] = n
    can_par = el.can_parallel((n,))
    count_scope = el.new_scope("repeat_cnt")
    count_blk: list = []
    with el.in_block(count_blk, count_scope, loop=True, par=can_par, full_axes=((idx, n),)):
      c_val = cast(el.elem(rep_c, (idx,)), I)
      el.check(cmp("ge", c_val, ZERO), "ValueError", "repeats may not contain negative values")
      count_expr = el.tmp(c_val, "cnt")

    emit_k = Var("k", I)
    el.nonneg.add(emit_k.uid)
    emit_scope = el.new_scope("repeat_emit")
    emit_blk: list = []
    offsets_buf = Var("rep_off", BufType(Int64))
    total_var = Var("rep_tot", I)
    el.nonneg.add(total_var.uid)
    el.scope.owned.append(offsets_buf)

    if a.rank == 1:
      a_c = el.as_concrete(a) if a.buf is None and a.cost > CHEAP_COST else a
      el.consume(a_c)
      with el.in_block(emit_blk, emit_scope, loop=True, par=can_par, full_axes=((idx, n),)):
        ev = el.tmp(el.elem(a_c, (idx,)), "rv")
      out_buf = Var("rep_v", BufType(a_c.elt))
      el.scope.owned.append(out_buf)
      el.emit(
        IndexExpand(
          n,
          idx,
          count_blk,
          count_expr,
          emit_k,
          emit_blk,
          [(out_buf, cast(ev, a_c.elt))],
          offsets_buf,
          total_var,
          count_scope,
          emit_scope,
          can_par,
          el.loc(),
        )
      )
      out_arr = ArrayVal(
        a_c.elt,
        (total_var,),
        buf=out_buf,
        offset=ZERO,
        strides=(ONE,),
        roots=frozenset({Root(el.scope, out_buf.name)}),
        contig=True,
      )
      out_arr.inj = True
      return out_arr

    # Higher-rank `a` along axis `k`: expand axis indices once and index `a` lazily.
    with el.in_block(emit_blk, emit_scope, loop=True, par=can_par, full_axes=((idx, n),)):
      pass
    idx_buf = Var("rep_idx", BufType(Int64))
    el.scope.owned.append(idx_buf)
    el.emit(
      IndexExpand(
        n,
        idx,
        count_blk,
        count_expr,
        emit_k,
        emit_blk,
        [(idx_buf, idx)],
        offsets_buf,
        total_var,
        count_scope,
        emit_scope,
        can_par,
        el.loc(),
      )
    )
    idx_arr = ArrayVal(
      Int64,
      (total_var,),
      buf=idx_buf,
      offset=ZERO,
      strides=(ONE,),
      roots=frozenset({Root(el.scope, idx_buf.name)}),
      contig=True,
    )
    idx_arr.inj = True
    a = _use(el, a)
    shape = tuple(total_var if j == k else d for j, d in enumerate(a.shape))

    def fn_nd(coord):
      src_k = el.elem(idx_arr, (coord[k],))
      return el.elem(a, tuple(src_k if j == k else c for j, c in enumerate(coord)))

    return el.delayed(a.elt, shape, fn_nd, roots=el.get_roots(a) | el.get_roots(idx_arr), cost=a.cost + 2)

  r = el.tmp(el.as_index(repeats, "repeats"))
  el.check(cmp("ge", r, 0), "ValueError", "repeats may not contain negative values")
  a = _use(el, a)
  shape = tuple(el.tmp(imul(d, r), "n") if j == k else d for j, d in enumerate(a.shape))

  def fn(idx):
    return el.elem(a, tuple(ops.idiv(i, ops.imax(r, 1)) if j == k else i for j, i in enumerate(idx)))

  return el.delayed(a.elt, shape, fn, roots=el.get_roots(a), cost=a.cost + 1)


@register(np.diag)
def diag(el, v, k=0):
  v = _arr(el, v)
  kk = el.static_int(k, "k") if not isinstance(k, int) else k
  if v.rank == 1:
    v = _use(el, v)
    length = v.shape[0]
    n = el.tmp(iadd(length, abs(kk)), "n")
    zero = Const(0, v.elt)
    row_off = max(-kk, 0)

    def fn(idx):
      i, j = idx
      on_diag = cmp("eq", isub(j, i), kk)
      pos = ops.imin(ops.imax(isub(i, row_off), 0), ops.imax(isub(length, 1), 0))
      return ops.select(on_diag, el.elem(v, (pos,)), zero)

    return el.delayed(v.elt, (n, n), fn, roots=el.get_roots(v), cost=v.cost + 3)
  if v.rank == 2:
    rows, cols = v.shape
    row_off, col_off = max(-kk, 0), max(kk, 0)
    n = el.tmp(ops.imax(ops.imin(isub(rows, row_off), isub(cols, col_off)), 0), "n")
    el.nonneg.add(n.uid) if isinstance(n, Var) else None
    out = el.remap(v, (n,), [(0, Const(row_off, I), ONE), (0, Const(col_off, I), ONE)])
    out.readonly = True
    return out
  raise el.error(TypeInferenceError, "diag() input must be 1- or 2-d")


@register(np.diagonal)
@method("diagonal")
def diagonal(el, a, offset=0):
  a = _arr(el, a)
  if a.rank != 2:
    raise el.error(UnsupportedError, "diagonal() is only supported for 2-d arrays")
  return diag(el, a, offset)


@register(np.trace)
@method("trace")
def trace(el, a, offset=0):
  return sum_(el, diagonal(el, a, offset))


@register(np.tril)
def tril(el, m, k=0):
  return _tri(el, m, k, lower=True)


@register(np.triu)
def triu(el, m, k=0):
  return _tri(el, m, k, lower=False)


def _tri(el, m, k, lower: bool):
  m = _arr(el, m)
  if m.rank < 2:
    raise el.error(TypeInferenceError, "tril()/triu() need an array with at least two dimensions")
  kk = el.tmp(el.as_index(k, "k"))
  m = _use(el, m)
  zero = Const(0, m.elt)

  def fn(idx):
    d = isub(idx[-1], idx[-2])
    keep = cmp("le", d, kk) if lower else cmp("ge", d, kk)
    return ops.select(keep, el.elem(m, idx), zero)

  return el.delayed(m.elt, m.shape, fn, roots=el.get_roots(m), cost=m.cost + 2)


# ---------------------------------------------------------------------------
# reductions
# ---------------------------------------------------------------------------


def _sum_type(elt: ScalarType) -> ScalarType:
  if elt.low_precision:
    return Float32
  if elt.kind in "bi" and elt.bits < 64:
    return Int64
  if elt.kind == "u" and elt.bits < 64:
    return UInt64
  return elt


def _reduce_prim(el, op: str, a, axis=None, init: Expr | None = None, what: str = "", keepdims=False, elt=None):
  a = _arr(el, a)
  if elt is not None:
    a = el.cast_array(a, elt)
  return reduce_plain(el, op, a, axis, init, what, keepdims)


def reduce_plain(el, op: str, a: ArrayVal, axis, init, what: str, keepdims):
  """Reduce `a` with the primitive `op` over `axis` (None: everything)."""
  spec = UF[op]

  def combine(x, y):
    return el.apply_ufunc(spec, [x, y])

  axes = _axes(el, axis, a.rank)
  if a.rank == 0:
    val = el.as_scalar(a)
    if init is not None:
      val = combine(cast(init, a.elt), val)
    return val
  if axes is not None and len(axes) == 0:
    if init is not None:
      res = combine(cast(init, a.elt), a)
    else:
      a = _use(el, a)
      res = el.delayed(a.elt, a.shape, lambda idx: el.elem(a, idx), roots=el.get_roots(a), cost=a.cost)
    return _keepdims(el, res, a, axes, keepdims)

  def over(arr):
    arr = _use(el, arr)
    return reduce_values(
      el,
      arr.shape,
      lambda idx: el.tmp(el.elem(arr, idx), "x"),
      combine,
      init,
      what,
      known_ufunc=spec,
      elem_type=arr.elt if arr.buf is not None else None,
    )

  if init is None and axes is not None and len(axes) < a.rank:
    # NumPy validates the reduced domain even when no output lanes will run.
    for k in axes:
      el.check(cmp("gt", a.shape[k], 0), "ValueError", f"zero-size array to {what}, which has no identity")
  if axes is None or len(axes) == a.rank:
    target = getattr(el.options, "target", None)
    if target is not None and target.kind == "cuda" and el.par_depth == 0:
      retain_dims = keepdims if isinstance(keepdims, bool) else el.static_bool(keepdims, "keepdims")
      if retain_dims:
        # A full-axis reduction with retained dimensions returns a tensor. Produce
        # it directly on device, including when its only consumer is a pullback.
        return build_map(el, (Const(1, I),) * a.rank, lambda idx: over(a), what)
    res = over(a)
  elif len(axes) == 1:
    res = along_axis(el, a, axes[0], over, what)
  else:
    # several axes at once: move them to the end and reduce each trailing block in one pass
    from .core import sub_view

    kept = [k for k in range(a.rank) if k not in axes]
    arr = el.transpose(a, kept + axes)
    if arr.buf is None and arr.cost > CHEAP_COST:
      arr = el.as_concrete(arr)
    el.consume(arr)
    res = build_map(el, arr.shape[: len(kept)], lambda idx: over(sub_view(el, arr, idx)), what)
  return _keepdims(el, res, a, axes, keepdims)


def _check_no_out(el, out, name: str) -> None:
  if out is not None:
    raise el.error(UnsupportedError, f"the 'out' argument of {name} is not supported")


@register(np.sum)
@method("sum")
def sum_(el, a, axis=None, dtype=None, out=None, keepdims=False, initial=None):
  _check_no_out(el, out, "sum")
  from ..syntax.records import ComplexArray
  from . import complex_lib

  if isinstance(a, ComplexArray):
    return complex_lib.complex_sum(el, a, axis=axis, dtype=dtype, keepdims=keepdims, initial=initial)
  a = _arr(el, a)
  elt = el.as_dtype(dtype) if dtype is not None else _sum_type(a.elt)
  init = Const(0, elt) if initial is None else cast(el.as_scalar(initial, "initial"), elt)
  return _reduce_prim(el, "add", a, axis, init, "sum", keepdims, elt)


@register(np.prod)
@method("prod")
def prod(el, a, axis=None, dtype=None, out=None, keepdims=False, initial=None):
  _check_no_out(el, out, "prod")
  a = _arr(el, a)
  elt = el.as_dtype(dtype) if dtype is not None else _sum_type(a.elt)
  init = Const(1, elt) if initial is None else cast(el.as_scalar(initial, "initial"), elt)
  return _reduce_prim(el, "mul", a, axis, init, "prod", keepdims, elt)


@register(np.min, np.amin)
@method("min")
def amin(el, a, axis=None, out=None, keepdims=False, initial=None):
  _check_no_out(el, out, "min")
  init = None if initial is None else el.as_scalar(initial, "initial")
  return _reduce_prim(el, "min", a, axis, init, "minimum", keepdims)


@register(np.max, np.amax)
@method("max")
def amax(el, a, axis=None, out=None, keepdims=False, initial=None):
  _check_no_out(el, out, "max")
  init = None if initial is None else el.as_scalar(initial, "initial")
  return _reduce_prim(el, "max", a, axis, init, "maximum", keepdims)


@register(np.any)
@method("any")
def any_(el, a, axis=None, out=None, keepdims=False):
  _check_no_out(el, out, "any")
  a = el.cast_array(_arr(el, a), Bool)
  return _reduce_prim(el, "logical_or", a, axis, Const(False, Bool), "any", keepdims)


@register(np.all)
@method("all")
def all_(el, a, axis=None, out=None, keepdims=False):
  _check_no_out(el, out, "all")
  a = el.cast_array(_arr(el, a), Bool)
  return _reduce_prim(el, "logical_and", a, axis, Const(True, Bool), "all", keepdims)


@register(np.count_nonzero)
def count_nonzero(el, a, axis=None, keepdims=False):
  a = el.cast_array(el.cast_array(_arr(el, a), Bool), Int64)
  result = _reduce_prim(el, "add", a, axis, Const(0, Int64), "count_nonzero", keepdims)
  if _COUNT_RETURNS_PYTHON_INT and axis is None and isinstance(result, Expr):
    keep = keepdims if isinstance(keepdims, bool) else el.static_bool(keepdims, "keepdims")
    if not keep:
      return cast(result, I)
  return result


def _count(el, a: ArrayVal, axes) -> Expr:
  dims = a.shape if axes is None else [a.shape[k] for k in axes]
  return el.tmp(ops.iprod(dims), "count")


@register(np.mean)
@method("mean")
def mean(el, a, axis=None, dtype=None, out=None, keepdims=False):
  _check_no_out(el, out, "mean")
  from ..syntax.records import ComplexArray
  from . import complex_lib

  if isinstance(a, ComplexArray):
    return complex_lib.complex_mean(el, a, axis=axis, dtype=dtype, keepdims=keepdims)
  a = _arr(el, a)
  ft = el.as_dtype(dtype) if dtype is not None else _float_type(a.elt)
  if a.rank == 0:
    return cast(el.as_scalar(a), ft)
  axes = _axes(el, axis, a.rank)
  total = _reduce_prim(el, "add", a, axis, Const(0, ft), "mean", keepdims, ft)
  n = cast(_count(el, a, axes), ft)
  res = el.apply_ufunc(UF["div"], [total, n])
  if ft.kind != "f":
    res = convert(el, ft, res)
  return res


def _var(el, a, axis, ddof, keepdims, sqrt: bool, dtype=None):
  a = _arr(el, a)
  ft = el.as_dtype(dtype) if dtype is not None else _float_type(a.elt)
  axes = _axes(el, axis, a.rank)
  ddof_i = el.as_index(ddof, "ddof")
  if a.rank == 0:
    denom = cast(ops.prim("max", (isub(ONE, ddof_i), ZERO), I), ft)
    res = el.apply_ufunc(UF["div"], [Const(0, ft), denom])
    if ft.kind != "f":
      res = convert(el, ft, res)
    if sqrt:
      res = el.apply_ufunc(UF["sqrt"], [res])
      if ft.kind != "f":
        res = convert(el, ft, res)
    return res
  a = el.cast_array(a, ft)
  if a.buf is None and a.cost > 4:
    a = el.as_concrete(a)
  m = mean(el, a, axis=axis, dtype=TypeVal(ft), keepdims=True)
  if ft.kind != "f":
    m = convert(el, ft, m)
  m = el.as_concrete(m) if isinstance(m, ArrayVal) and m.buf is None else m
  dev = el.apply_ufunc(UF["sub"], [a, m])
  sq = el.apply_ufunc(UF["mul"], [dev, dev])
  total = _reduce_prim(el, "add", sq, axis, Const(0, ft), "var", keepdims)
  n = _count(el, a, axes)
  denom = cast(ops.prim("max", (isub(n, ddof_i), ZERO), I), ft)
  res = el.apply_ufunc(UF["div"], [total, denom])
  if ft.kind != "f":
    res = convert(el, ft, res)
  if sqrt:
    if ft.kind != "f" and isinstance(res, ArrayVal):
      raise el.error(
        TypeInferenceError,
        f"cannot cast std() sqrt output from float64 to {ft.name} with casting rule 'same_kind'",
      )
    res = el.apply_ufunc(UF["sqrt"], [res])
    if ft.kind != "f":
      res = convert(el, ft, res)
  return res


@register(np.var, aliases={"correction": "ddof"}, compat_defaults={"mean": (None,)})
@method("var")
def var(el, a, axis=None, dtype=None, out=None, ddof=0, keepdims=False):
  _check_no_out(el, out, "var")
  return _var(el, a, axis, ddof, keepdims, False, dtype)


@register(np.std, aliases={"correction": "ddof"}, compat_defaults={"mean": (None,)})
@method("std")
def std(el, a, axis=None, dtype=None, out=None, ddof=0, keepdims=False):
  _check_no_out(el, out, "std")
  return _var(el, a, axis, ddof, keepdims, True, dtype)


def _arg_extreme(el, a, axis, op: str, what: str, keepdims=False):
  a = _arr(el, a)
  if a.rank == 0:
    return Const(0, Int64)

  stream = el.options.tiling and el.options.fusion and "pairwise fold tiling" not in el.options.skip

  def lane(v: ArrayVal):
    from ..syntax.ir import Carry, ErrorInfo, Fold, IndexReduce

    if stream:
      el.consume(v)
    else:
      v = _use(el, v)
    n = el.tmp(v.shape[0], "n")
    index = Var("i", I)
    el.nonneg.add(index.uid)
    el.upper[index.uid] = n
    threads = el.can_parallel((n,))
    body: list = []
    scope = el.new_scope("loop")
    with el.in_block(body, scope, loop=True, par=threads, full_axes=((index, n),)):
      value = el.tmp(el.elem(v, (index,)), "x")

    best_a, cand_b = Var("best", v.elt), Var("x", v.elt)
    where_a, idx_b = Var("where", Int64), Var("idx", Int64)
    better = ops.prim(op, (cand_b, best_a), Bool)
    if v.elt.kind == "f":  # the first NaN wins, as in NumPy
      better = ops.land(
        ops.lor(better, ops.prim("isnan", (cand_b,), Bool)), ops.lnot(ops.prim("isnan", (best_a,), Bool))
      )
    take = Var("take", Bool)
    combine_blk = [Assign(take, better)]
    best_res, arg_res = Var("best", v.elt), Var("arg", Int64)
    empty = ErrorInfo("ValueError", f"attempt to get {what} of an empty sequence", el.loc())
    fold = Fold(
      best_res,
      value,
      best_a,
      cand_b,
      combine_blk,
      ops.select(take, cand_b, best_a),
      init=None,
      op=what,
      empty=empty,
      carries=[Carry(arg_res, cast(index, Int64), where_a, idx_b, ops.select(take, idx_b, where_a))],
    )
    el.emit(IndexReduce((n,), (index,), body, [fold], scope, el.scope, threads, el.loc()))
    return arg_res

  if axis is None:
    res = lane(el.flat_view(a) if a.rank != 1 else a)
    return _keepdims(el, res, a, None, keepdims)
  k = norm_axis(el, axis, a.rank)
  if a.rank > 1:
    el.check(cmp("gt", a.shape[k], 0), "ValueError", f"attempt to get {what} of an empty sequence")
  res = along_axis(el, a, k, lane, what, stream=stream)
  return _keepdims(el, res, a, [k], keepdims)


@register(np.argmin)
@method("argmin")
def argmin(el, a, axis=None, out=None, keepdims=False):
  _check_no_out(el, out, "argmin")
  return _arg_extreme(el, a, axis, "lt", "argmin", keepdims)


@register(np.argmax)
@method("argmax")
def argmax(el, a, axis=None, out=None, keepdims=False):
  _check_no_out(el, out, "argmax")
  return _arg_extreme(el, a, axis, "gt", "argmax", keepdims)


def _cumulative(el, a, axis, op: str, dtype):
  a = _arr(el, a)
  elt = el.as_dtype(dtype) if dtype is not None else _sum_type(a.elt)
  a = el.cast_array(a, elt)
  if (
    getattr(el, "_ssa_ad_ctx", None) is not None and op == "add" and elt.kind == "f" and a.rank > 1 and axis is not None
  ):
    from ..ssa import frontend_ad as _fad

    k = norm_axis(el, axis, a.rank)

    def _primal(ba):
      return cumulative_plain(el, ba, k, "add"), None

    def _vjp(el_, _res, g):
      g_arr = el_.as_array(g)
      rev = flip(el_, g_arr, k)
      rev_cs = cumulative_plain(el_, rev, k, "add")
      return (flip(el_, rev_cs, k),)

    def _jvp(el_, prims, tangs):
      ba = prims[0]
      da = tangs[0]
      return cumulative_plain(el_, ba, k, "add"), cumulative_plain(el_, da, k, "add")

    return _fad.trace_builtin_custom_ad(el, "cumsum_axis", [a], _primal, vjp_fn=_vjp, jvp_fn=_jvp)
  return cumulative_plain(el, a, axis, op)


def cumulative_plain(el, a: ArrayVal, axis, op: str):
  """Running fold of `a` with the primitive `op` along `axis` (None: flattened)."""
  from .adverbs import scan_axis
  from .core import scan_values

  spec = UF[op]

  def combine(x, y):
    return el.apply_ufunc(spec, [x, y])

  if a.rank == 0:
    a = el.expand_dims(a, [0])
  k = norm_axis(el, axis, a.rank) if axis is not None else None
  if k is None or a.rank == 1:
    if a.rank != 1:
      a = el.flat_view(a)
    a = _use(el, a)
    return scan_values(el, a.shape[0], lambda i: el.tmp(el.elem(a, (i,)), "x"), combine, None, "cumulative")
  return scan_axis(el, a, k, combine)


@register(np.cumsum)
@method("cumsum")
def cumsum(el, a, axis=None, dtype=None, out=None):
  _check_no_out(el, out, "cumsum")
  from ..syntax.records import ComplexArray
  from . import complex_lib

  if isinstance(a, ComplexArray):
    return complex_lib.complex_cumsum(el, a, axis=axis, dtype=dtype)
  return _cumulative(el, a, axis, "add", dtype)


@register(np.cumprod)
@method("cumprod")
def cumprod(el, a, axis=None, dtype=None, out=None):
  _check_no_out(el, out, "cumprod")
  return _cumulative(el, a, axis, "mul", dtype)


@register(getattr(np, "cumulative_sum", None), compat_defaults={"include_initial": (False,)})
def cumulative_sum(el, x, *, axis=None, dtype=None, out=None):
  arr = _arr(el, x)
  if axis is None and arr.rank > 1:
    raise el.error(TypeInferenceError, "cumulative_sum() requires explicit axis= for arrays with ndim > 1")
  return cumsum(el, arr, axis=axis, dtype=dtype, out=out)


@register(getattr(np, "cumulative_prod", None), compat_defaults={"include_initial": (False,)})
def cumulative_prod(el, x, *, axis=None, dtype=None, out=None):
  arr = _arr(el, x)
  if axis is None and arr.rank > 1:
    raise el.error(TypeInferenceError, "cumulative_prod() requires explicit axis= for arrays with ndim > 1")
  return cumprod(el, arr, axis=axis, dtype=dtype, out=out)


# ---------------------------------------------------------------------------
# element-wise helpers that are not ufuncs
# ---------------------------------------------------------------------------


def _sorted(el, a, axis, one_lane, what: str):
  """Apply a 1-d sorting routine along `axis` (every lane in parallel)."""
  a = _arr(el, a)
  if axis is None or a.rank <= 1:
    return one_lane(el, a)
  k = norm_axis(el, axis, a.rank)
  lanes = along_axis(el, a, k, lambda lane: one_lane(el, lane), what)
  # the sorted axis comes out last: put it back where it was
  perm = list(range(k)) + [a.rank - 1] + list(range(k, a.rank - 1))
  return el.transpose(el.as_concrete(lanes), perm)


_SORT_KINDS = frozenset(
  {"quicksort", "quick", "q", "mergesort", "merge", "m", "heapsort", "heap", "h", "stable", "s", "timsort", "t"}
)


def _check_sort_args(el, kind, order, stable, name: str) -> None:
  if order is not None:
    raise el.error(UnsupportedError, f"{name}() 'order' argument is not supported")
  if kind is not None and stable is not None:
    raise el.error(StaticValueError, f"{name}() cannot specify both 'kind' and 'stable'")
  if kind is not None:
    k = kind.value if isinstance(kind, Const) and isinstance(kind.value, str) else kind
    if not isinstance(k, str) or k.lower() not in _SORT_KINDS:
      raise el.error(
        StaticValueError,
        f"{name}() sort kind must be one of 'quicksort', 'mergesort', 'heapsort', 'stable', or 'timsort', got {k!r}",
      )
  if stable is not None and not isinstance(stable, bool):
    el.static_bool(stable, "stable")


@register(np.sort)
def sort(el, a, axis=-1, kind=None, order=None, stable=None):
  """Sorted copy of `a` along `axis` (stable parallel radix sort; NaNs last)."""
  _check_sort_args(el, kind, order, stable, "sort")
  from . import index_lib

  if getattr(el, "_ssa_ad_ctx", None) is not None:
    from ..ssa import frontend_ad as _fad

    a = _arr(el, a)
    if a.buf is None and a.cost > CHEAP_COST:
      a = el.as_concrete(a)
    if axis is None and a.rank > 1:
      a = el.flat_view(a)
    ord_arr = _fad.trace_non_diff_call(
      el, "argsort", [a], lambda ba: el.as_concrete(_sorted(el, ba, axis, index_lib._argsort_1d, "argsort"))
    )
    return take_along(el, a, ord_arr, -1 if axis is None else axis)
  return _sorted(el, a, axis, index_lib._sort_1d, "sort")


def take_along(el, a: ArrayVal, index: ArrayVal, axis) -> ArrayVal:
  """`a` with position `index[...]` picked along `axis` at every element."""
  k = norm_axis(el, axis, a.rank)
  el.consume(a)
  el.consume(index)

  def at(idx):
    j = cast(el.tmp(el.elem(index, idx), "j"), I)
    return el.elem(a, tuple(idx[:k]) + (j,) + tuple(idx[k + 1 :]))

  return el.delayed(a.elt, a.shape, at, roots=el.union_roots(el.get_roots(a), el.get_roots(index)), cost=a.cost + 2)


@register(np.argsort)
@method("argsort")
def argsort(el, a, axis=-1, kind=None, order=None, stable=None):
  """Indices that sort `a` along `axis` (stable parallel radix sort; NaNs last)."""
  _check_sort_args(el, kind, order, stable, "argsort")
  from . import index_lib

  if getattr(el, "_ssa_ad_ctx", None) is not None:
    from ..ssa import frontend_ad as _fad

    a = _arr(el, a)
    return _fad.trace_non_diff_call(
      el, "argsort", [a], lambda ba: el.as_concrete(_sorted(el, ba, axis, index_lib._argsort_1d, "argsort"))
    )
  return _sorted(el, a, axis, index_lib._argsort_1d, "argsort")


@register(np.where)
def where(el, condition, x=None, y=None):
  from . import complex_lib

  if x is None and y is None:
    return nonzero(el, condition)
  if x is None or y is None:
    raise el.error(TypeInferenceError, "either both or neither of x and y should be given")
  if complex_lib.is_complex(x) or complex_lib.is_complex(y):
    return complex_lib.complex_where(el, condition, x, y)
  c, a, b = (el.operand(v, "where") for v in (condition, x, y))
  ta = a.elt if isinstance(a, ArrayVal) else a.type
  tb = b.elt if isinstance(b, ArrayVal) else b.type
  out = join(ta, tb)
  if not any(isinstance(v, ArrayVal) for v in (c, a, b)):
    return ops.select(el.truth(c), cast(a, out), cast(b, out))

  def f(cv, av, bv):
    return ops.select(cast(cv, Bool), cast(av, out), cast(bv, out))

  return el.elementwise([c, a, b], f, out.strong, cost=1)


@register(np.nonzero)
@method("nonzero")
def nonzero(el, a):
  a = _arr(el, a)
  if a.rank == 0:
    raise el.error(
      StaticValueError,
      "Calling nonzero on 0d arrays is not allowed. Use np.atleast_1d(scalar).nonzero() instead.",
    )
  if a.rank == 1:
    return (el.nonzero1d(el.cast_array(a, Bool)),)
  flat_idx = el.nonzero1d(el.cast_array(el.flat_view(a), Bool))
  strides: list[Expr] = [ONE] * a.rank
  for d in range(a.rank - 2, -1, -1):
    strides[d] = el.tmp(imul(strides[d + 1], a.shape[d + 1]), "st")
  out = []
  for d in range(a.rank):
    sd = ops.imax(strides[d], ONE)
    dim_d = ops.imax(a.shape[d], ONE)

    def _coord(idx, _d=d, _sd=sd, _dim=dim_d, _rank=a.rank):
      f = el.elem(flat_idx, idx)
      q = f if _d == _rank - 1 else ops.idiv(f, _sd)
      return q if _d == 0 else ops.imod(q, _dim)

    out.append(el.materialize(el.delayed(Int64, flat_idx.shape, _coord, cost=2), f"nz{d}"))
  return tuple(out)


@register(np.argwhere)
def argwhere(el, a):
  a = _arr(el, a)
  if a.rank == 0:
    nz = el.truth(el.as_scalar(a))
    rows = el.tmp(ops.select(nz, ONE, ZERO), "n")
    return el.alloc_array(Int64, (rows, ZERO), label="argwhere")
  if a.rank == 1:
    flat_idx = el.nonzero1d(el.cast_array(a, Bool))
    return el.reshape(flat_idx, (flat_idx.shape[0], ONE), checked=True)
  flat_idx = el.nonzero1d(el.cast_array(el.flat_view(a), Bool))
  k = flat_idx.shape[0]
  r = a.rank
  out = el.alloc_array(Int64, (k, Const(r, I)), label="argwhere")
  strides: list[Expr] = [ONE] * r
  for d in range(r - 2, -1, -1):
    strides[d] = el.tmp(imul(strides[d + 1], a.shape[d + 1]), "st")
  safe_strides = [ops.imax(s, ONE) for s in strides]
  safe_dims = [ops.imax(dim, ONE) for dim in a.shape]

  def body(idx):
    i = idx[0]
    f = el.tmp(el.elem(flat_idx, (i,)), "fi")
    base = el.tmp(imul(i, Const(r, I)), "row")
    for d in range(r):
      q = f if d == r - 1 else ops.idiv(f, safe_strides[d])
      c = q if d == 0 else ops.imod(q, safe_dims[d])
      el.emit(Store(out.buf, iadd(base, Const(d, I)), c))

  el.index_map((k,), body)
  el.record_store(out)
  return out


@register(np.flatnonzero)
def flatnonzero(el, a):
  a = _arr(el, a)
  return el.nonzero1d(el.cast_array(el.flat_view(a) if a.rank != 1 else a, Bool))


def _scatter_unflatten_nd(el, idx: ArrayVal, values: ArrayVal | None, where: ArrayVal | None):
  """Recover a common N-D iteration shape when 1-d scatter inputs were produced by
  flattening N-D arrays (e.g. `offsets.reshape(-1)`, `vals.reshape(-1)`).

  Emitting `IndexScatter` over the original N-D shape removes per-element
  `floordiv`/`mod` index arithmetic, hoists outer-axis gathers and bounds
  checks out of the inner contiguous channel loop, and preserves direct loop-var
  matching for gather-check elision."""

  def _parent_nd(a: ArrayVal) -> ArrayVal | None:
    if a.rank != 1:
      return None
    p = (
      a.delayed_view_parent
      if a.buf is None
      else (a.view_parent if a.view_spec and a.view_spec[0] == "reshape" else None)
    )
    if p is None or p.rank < 2:
      return None
    if p.buf is not None and not p.contig:
      return None
    return p

  idx_p = _parent_nd(idx)
  if idx_p is None:
    return None
  nd_shape = idx_p.shape

  def _match_arg(a: ArrayVal | None) -> ArrayVal | None:
    if a is None:
      return None
    p = _parent_nd(a)
    if p is not None and p.rank == len(nd_shape):
      if all(el.dim_equal(x, y) for x, y in zip(p.shape, nd_shape)):
        return p
      # When all leading axes match and flattened 1-d sizes are already equal
      # (e.g. (E, 3) vs (E, pos_n1) with E * 3 == E * pos_n1), either the leading
      # product is 0 (0 iterations) or the trailing axes are equal at runtime.
      if all(el.dim_equal(x, y) for x, y in zip(p.shape[:-1], nd_shape[:-1])):
        el.check(
          ops.lor(cmp("eq", ops.iprod(nd_shape[:-1]), ZERO), cmp("eq", p.shape[-1], nd_shape[-1])),
          "ValueError",
          "scatter_reduce() reshaped operand dimensions differ",
        )
        return p
    if a.buf is not None and a.contig:
      return el.reshape(a, nd_shape, checked=True)
    return None

  val_p = _match_arg(values)
  if values is not None and val_p is None:
    return None
  where_p = _match_arg(where)
  if where is not None and where_p is None:
    return None
  return nd_shape, idx_p, val_p, where_p


def _scatter_reduce(
  el,
  n: Expr,
  idx: ArrayVal,
  values: ArrayVal | None,
  out_elt,
  *,
  op: str = "add",
  check_bounds: bool = True,
  where: ArrayVal | None = None,
  ignore_oob: bool = False,
  init: Expr | None = None,
  fold=None,
  associative: bool = True,
  commutative: bool = True,
) -> ArrayVal:
  """Allocate a 1-d array of length `n` seeded with `init` (or `identity(op, out_elt)`)
  and emit an `IndexScatter` folding `values` (or `1`) into `out[idx[i]]`
  via either a primitive `op` or a custom `Fold` combiner (`op="fold"`),
  optionally guarded by `where`."""
  from ..transforms.lowering import identity as _scatter_identity

  valid_ops = ("add", "mul", "min", "max", "bitand", "bitor", "bitxor", "and", "or", "xor", "fold", "assign")
  if op not in valid_ops:
    raise el.error(StaticValueError, f"scatter_reduce() unsupported op {op!r}")
  if op == "fold" and fold is None:
    raise el.error(StaticValueError, "scatter_reduce(op='fold') requires a Fold combiner")
  if op in ("add", "mul", "min", "max") and out_elt.kind == "b":
    raise el.error(
      TypeInferenceError,
      f"scatter_reduce({op!r}) does not support boolean values; cast to an integer dtype first",
    )
  unflat = _scatter_unflatten_nd(el, idx, values, where)
  if unflat is not None:
    nd_shape, idx_use, val_use, where_use = unflat
  else:
    nd_shape = (idx.shape[0],)
    idx_use, val_use, where_use = idx, values, where
  idx_use = el.as_concrete(idx_use) if idx_use.buf is None and idx_use.cost > CHEAP_COST else idx_use
  if val_use is not None and val_use.buf is None and val_use.cost > CHEAP_COST:
    val_use = el.as_concrete(val_use)
  if where_use is not None and where_use.buf is None and where_use.cost > CHEAP_COST:
    where_use = el.as_concrete(where_use)
  el.consume(idx_use)
  if val_use is not None:
    el.consume(val_use)
  if where_use is not None:
    el.consume(where_use)

  if init is not None:
    init_e = cast(init, out_elt)
  elif op in ("add", "assign"):
    init_e = Const(False if out_elt.kind == "b" else 0, out_elt)
  elif op == "fold":
    init_e = fold.init
    if init_e is None:
      raise el.error(StaticValueError, "scatter_reduce() custom combiner requires init= when no identity is known")
    init_e = cast(init_e, out_elt)
  else:
    init_e = _scatter_identity(op, out_elt)
    if init_e is None:
      raise el.error(TypeInferenceError, f"scatter_reduce({op!r}) has no identity for dtype {out_elt}")

  is_zero_init = isinstance(init_e, Const) and init_e.value == 0 and not isinstance(init_e.value, bool)
  out = el.alloc_array(out_elt, (n,), zero=is_zero_init, label="scatter")
  if not is_zero_init:
    el.store_array(out, init_e)
  ivs = tuple(Var("i" if len(nd_shape) == 1 else f"i{k}", I) for k in range(len(nd_shape)))
  sc = Scope("scatter")
  body: list = []
  updates: list[ScatterUpdate] = []
  where_expr: Expr | None = None
  for iv, dim in zip(ivs, nd_shape):
    el.nonneg.add(iv.uid)
    el.upper[iv.uid] = dim
  can_par = el.par_depth == 0 and associative and commutative and op != "assign"
  with el.in_block(body, sc, loop=True, par=can_par, full_axes=tuple(zip(ivs, nd_shape))):
    raw = cast(el.tmp(el.elem(idx_use, ivs), "idx"), I)
    cond: Expr | None = None
    if where_use is not None:
      cond = cast(el.tmp(el.elem(where_use, ivs), "cond"), Bool)
    if ignore_oob:
      in_bounds = el.tmp(ops.prim("and", (cmp("ge", raw, ZERO), cmp("lt", raw, n)), Bool), "inb")
      cond = in_bounds if cond is None else el.tmp(ops.prim("and", (cond, in_bounds), Bool), "keep")
      pos = el.tmp(ops.select(in_bounds, raw, ZERO), "pos")
      where_expr = cond
    elif check_bounds:
      pos_w = el.tmp(ops.select(cmp("lt", raw, ZERO), iadd(raw, n), raw), "pos")
      in_bounds = ops.prim("and", (cmp("ge", pos_w, ZERO), cmp("lt", pos_w, n)), Bool)
      if cond is None:
        if el.options.bounds_check:
          el.check(
            in_bounds,
            "IndexError",
            "index {0} is out of bounds for axis 0 with size {1}",
            raw,
            n,
          )
        pos = pos_w
      else:
        if el.options.bounds_check:
          el.check(
            ops.prim("or", (ops.lnot(cond), in_bounds), Bool),
            "IndexError",
            "index {0} is out of bounds for axis 0 with size {1}",
            raw,
            n,
          )
        pos = el.tmp(ops.select(cond, pos_w, ZERO), "pos")
        where_expr = cond
    else:
      pos = raw
      where_expr = cond
    val = cast(el.tmp(el.elem(val_use, ivs), "val"), out_elt) if val_use is not None else Const(1, out_elt)
    updates.append(
      ScatterUpdate(
        out.buf,
        val,
        op,
        fold=fold,
        associative=associative and op != "assign",
        commutative=commutative and op != "assign",
      )
    )
  el.emit(IndexScatter(nd_shape, ivs, body, n, pos, updates, sc, can_par, el.loc(), where=where_expr))
  el.record_store(out)
  return out


def _scatter_reduce_multi(
  el,
  n: Expr,
  idx: ArrayVal,
  values: list[ArrayVal],
  out_elts: list,
  inits: list[Expr],
  fold,
  *,
  check_bounds: bool = True,
  where: ArrayVal | None = None,
  ignore_oob: bool = False,
  associative: bool = False,
  commutative: bool = False,
) -> list[ArrayVal]:
  """Allocate coupled 1-d output arrays seeded with `inits` and emit a single
  coupled `IndexScatter` applying `fold` atomically across all fields
  at each destination bin."""
  if not values or len(values) != len(out_elts) or len(values) != len(inits):
    raise el.error(StaticValueError, "scatter_reduce() multi-field arity mismatch")
  if fold is None or len(fold.carries) != len(values) - 1:
    raise el.error(StaticValueError, "scatter_reduce() multi-field Fold carries must match field count")

  idx = el.as_concrete(idx) if idx.buf is None and idx.cost > CHEAP_COST else idx
  conc_vals: list[ArrayVal] = []
  for v in values:
    conc_vals.append(el.as_concrete(v) if v.buf is None and v.cost > CHEAP_COST else v)
  if where is not None and where.buf is None and where.cost > CHEAP_COST:
    where = el.as_concrete(where)
  el.consume(idx)
  for v in conc_vals:
    el.consume(v)
  if where is not None:
    el.consume(where)

  outs: list[ArrayVal] = []
  for elt, init_raw in zip(out_elts, inits, strict=True):
    init_e = cast(init_raw, elt)
    is_zero_init = isinstance(init_e, Const) and init_e.value == 0 and not isinstance(init_e.value, bool)
    out = el.alloc_array(elt, (n,), zero=is_zero_init, label="scatter")
    if not is_zero_init:
      el.store_array(out, init_e)
    outs.append(out)

  iv = Var("i", I)
  sc = Scope("scatter")
  body: list = []
  updates: list[ScatterUpdate] = []
  where_expr: Expr | None = None
  el.nonneg.add(iv.uid)
  el.upper[iv.uid] = idx.shape[0]
  can_par = el.par_depth == 0 and associative and commutative
  with el.in_block(body, sc, loop=True, par=can_par, full_axes=((iv, idx.shape[0]),)):
    raw = cast(el.tmp(el.elem(idx, (iv,)), "idx"), I)
    cond: Expr | None = None
    if where is not None:
      cond = cast(el.tmp(el.elem(where, (iv,)), "cond"), Bool)
    if ignore_oob:
      in_bounds = el.tmp(ops.prim("and", (cmp("ge", raw, ZERO), cmp("lt", raw, n)), Bool), "inb")
      cond = in_bounds if cond is None else el.tmp(ops.prim("and", (cond, in_bounds), Bool), "keep")
      pos = el.tmp(ops.select(in_bounds, raw, ZERO), "pos")
      where_expr = cond
    elif check_bounds:
      pos_w = el.tmp(ops.select(cmp("lt", raw, ZERO), iadd(raw, n), raw), "pos")
      in_bounds = ops.prim("and", (cmp("ge", pos_w, ZERO), cmp("lt", pos_w, n)), Bool)
      if cond is None:
        if el.options.bounds_check:
          el.check(
            in_bounds,
            "IndexError",
            "index {0} is out of bounds for axis 0 with size {1}",
            raw,
            n,
          )
        pos = pos_w
      else:
        if el.options.bounds_check:
          el.check(
            ops.prim("or", (ops.lnot(cond), in_bounds), Bool),
            "IndexError",
            "index {0} is out of bounds for axis 0 with size {1}",
            raw,
            n,
          )
        pos = el.tmp(ops.select(cond, pos_w, ZERO), "pos")
        where_expr = cond
    else:
      pos = raw
      where_expr = cond

    for k, (out_k, val_arr, elt) in enumerate(zip(outs, conc_vals, out_elts, strict=True)):
      val_e = cast(el.tmp(el.elem(val_arr, (iv,)), f"val_{k}"), elt)
      updates.append(
        ScatterUpdate(
          out_k.buf,
          val_e,
          "fold" if k == 0 else "fold_carry",
          fold=fold if k == 0 else None,
          associative=associative,
          commutative=commutative,
        )
      )

  el.emit(IndexScatter((idx.shape[0],), (iv,), body, n, pos, updates, sc, can_par, el.loc(), where=where_expr))
  for out in outs:
    el.record_store(out)
  return outs


def _emit_scatter_add(
  el,
  n: Expr,
  idx: ArrayVal,
  values: ArrayVal | None,
  out_elt,
  check_bounds: bool,
  *,
  where: ArrayVal | None = None,
  ignore_oob: bool = False,
) -> ArrayVal:
  """Allocate a zeroed 1-d array of length `n` and emit an `IndexScatter`
  summing `values` (or `1`) into `out[idx[i]]`, optionally guarded by
  `where` and/or ignoring out-of-range indices (`ignore_oob=True`)."""
  return _scatter_reduce(
    el,
    n,
    idx,
    values,
    out_elt,
    op="add",
    check_bounds=check_bounds,
    where=where,
    ignore_oob=ignore_oob,
  )


_NATIVE_UFUNC_AT_OPS = {
  "add": "add",
  "multiply": "mul",
  "mul": "mul",
  "minimum": "min",
  "min": "min",
  "maximum": "max",
  "max": "max",
  "bitwise_and": "bitand",
  "bitand": "bitand",
  "bitwise_or": "bitor",
  "bitor": "bitor",
  "bitwise_xor": "bitxor",
  "bitxor": "bitxor",
  "logical_and": "and",
  "and": "and",
  "logical_or": "or",
  "or": "or",
  "logical_xor": "xor",
  "xor": "xor",
}


def ufunc_at(el, op: str, a, indices, b=None, *, ufunc=None):
  """In-place unbuffered scatter (`np.<ufunc>.at(a, idx, b)`) lowered to `IndexScatter`.

  Supports concrete destination arrays of any rank (`>= 1`), single or tuple
  integer indices (optionally combined with full `:` slices), NumPy broadcasting
  for both indices and values, native hardware-accelerated combiners, and
  arbitrary binary ufuncs analyzed via `analyze_combiner_ir`.
  """
  from ..syntax import ir
  from ..transforms.algebraic_properties import analyze_combiner_ir

  out = _arr(el, a)
  if out.buf is None:
    raise el.error(UnsupportedError, f"np.{op}.at() requires a concrete destination array")
  if out.rank < 1:
    raise el.error(TypeInferenceError, f"np.{op}.at() requires an array of rank >= 1, got {describe(out)}")
  if out.readonly:
    raise el.error(TypeInferenceError, f"np.{op}.at() destination array is read-only")
  if b is None:
    raise el.error(TypeInferenceError, f"{op}.at() requires a third argument 'b'")

  scatter_op = _NATIVE_UFUNC_AT_OPS.get(op)
  fold_obj = None
  associative = True
  commutative = True

  if scatter_op is not None:
    if scatter_op in ("add", "mul", "min", "max") and out.elt.kind == "b":
      raise el.error(TypeInferenceError, f"np.{op}.at() does not support boolean destination arrays")
    if scatter_op in ("bitand", "bitor", "bitxor") and out.elt.kind not in "iu":
      raise el.error(TypeInferenceError, f"np.{op}.at() requires an integer destination array, got {out.elt}")
    if scatter_op in ("and", "or", "xor") and out.elt.kind != "b":
      raise el.error(TypeInferenceError, f"np.{op}.at() requires a boolean destination array, got {out.elt}")
  else:
    if ufunc is None:
      raise el.error(UnsupportedError, f"np.{op}.at() is not supported without a binary ufunc combiner")
    # General binary ufunc path: elaborate `(acc, val) -> cast(ufunc(acc, val), out.elt)`
    # and infer algebraic properties via `analyze_combiner_ir`.
    from .adverbs import _const_from_inferred_identity

    acc_var = Var("acc", out.elt)
    val_var = Var("val", out.elt)
    c_body: list = []
    with el.in_block(c_body, loop=True):
      res = el.call(ufunc, [acc_var, val_var])
      if not isinstance(res, Expr):
        raise el.error(
          TypeInferenceError,
          f"np.{op}.at() combiner must return a scalar, got {describe(res)}",
        )
      res_c = cast(res, out.elt)
    laws = analyze_combiner_ir(c_body, [acc_var], [val_var], [res_c])
    law = laws[0] if len(laws) == 1 else None
    assoc = bool(law is not None and law.associative)
    comm = bool(law is not None and law.commutative)
    canon_op = law.canonical_op if (law is not None and assoc and comm) else None
    pure_combine = all(isinstance(st, (ir.Assign, ir.If, ir.Comment)) for st in ir.walk_stmts(c_body))
    if (
      canon_op in ("add", "mul", "min", "max", "bitand", "bitor", "bitxor", "and", "or", "xor")
      and pure_combine
      and (canon_op not in ("add", "mul", "min", "max") or out.elt.kind != "b")
    ):
      scatter_op = canon_op
      fold_obj = None
      associative = True
      commutative = True
    else:
      proven_id_raw = (
        law.identity[0] if (law is not None and assoc and comm and law.identity and len(law.identity) == 1) else None
      )
      proven_id = _const_from_inferred_identity(proven_id_raw, out.elt)
      fold_obj = ir.Fold(
        result=Var("uf_res", out.elt),
        value=Const(False if out.elt.kind == "b" else 0, out.elt),
        a=acc_var,
        b=val_var,
        combine=c_body,
        combined=res_c,
        init=proven_id,
        op="structured" if assoc else None,
      )
      scatter_op = "fold"
      associative = assoc
      commutative = comm

  # Normalize indices: scalar, array, or tuple of scalars/arrays/full slices (`:`).
  raw_items = indices if isinstance(indices, tuple) else (indices,)
  if len(raw_items) == 0 or len(raw_items) > out.rank:
    raise el.error(
      TypeInferenceError,
      f"np.{op}.at() received {len(raw_items)} indices for a {out.rank}-d destination array",
    )

  # Classify each index entry as "slice" (full axis `:`), "array" (integer ArrayVal), or "scalar" (int Expr).
  entries: list[tuple[str, object]] = []
  fancy_axes: list[int] = []
  for ax, item in enumerate(raw_items):
    if isinstance(item, slice):
      if item.start is not None or item.stop is not None or item.step is not None:
        raise el.error(UnsupportedError, f"np.{op}.at() only supports full slices ':' in index tuples")
      entries.append(("slice", None))
    elif isinstance(item, ArrayVal):
      if item.elt.kind not in "iu":
        raise el.error(TypeInferenceError, f"np.{op}.at() expects integer indices, got {describe(item)}")
      entries.append(("array", item))
      fancy_axes.append(ax)
    else:
      sc_idx = el.as_scalar(item, "indices")
      if sc_idx.type.kind not in "iu":
        raise el.error(TypeInferenceError, f"np.{op}.at() expects integer indices, got {describe(sc_idx)}")
      entries.append(("scalar", cast(sc_idx, I)))
      fancy_axes.append(ax)

  # Check whether fancy indices are contiguous (NumPy moves separated fancy axes to the front).
  if fancy_axes and (fancy_axes[-1] - fancy_axes[0] + 1 != len(fancy_axes)):
    raise el.error(
      UnsupportedError,
      f"np.{op}.at() does not support non-contiguous integer indices separated by slices",
    )

  arr_indices = [val for kind, val in entries if kind == "array"]
  idx_shape: tuple[Expr, ...] = (
    el.broadcast_shapes([ai.shape for ai in arr_indices], what=f"np.{op}.at() indices") if arr_indices else ()
  )

  bcast_entries: list[tuple[str, object]] = []
  for kind, val in entries:
    if kind == "array":
      bcast = el.broadcast_to(val, idx_shape, check=True, what=f"np.{op}.at() indices")
      if bcast.buf is None and bcast.cost > CHEAP_COST:
        bcast = el.as_concrete(bcast)
      el.consume(bcast)
      bcast_entries.append(("array", bcast))
    else:
      bcast_entries.append((kind, val))

  # Build the NumPy result/iteration shape:
  # - before first fancy axis: full slices `:`
  # - at fancy axes block: `idx_shape`
  # - after last fancy axis: remaining full slices `:` + trailing axes `out.shape[len(raw_items):]`
  first_fancy = fancy_axes[0] if fancy_axes else len(raw_items)
  last_fancy = fancy_axes[-1] if fancy_axes else len(raw_items) - 1
  pre_slice_axes = [ax for ax in range(first_fancy) if entries[ax][0] == "slice"]
  post_slice_axes = [ax for ax in range(last_fancy + 1, len(raw_items)) if entries[ax][0] == "slice"]
  tail_axes = list(range(len(raw_items), out.rank))

  val_shape = (
    tuple(out.shape[ax] for ax in pre_slice_axes)
    + idx_shape
    + tuple(out.shape[ax] for ax in post_slice_axes)
    + tuple(out.shape[ax] for ax in tail_axes)
  )
  scalar_slot = len(val_shape) == 0
  iter_shape = (ONE,) if scalar_slot else val_shape

  if isinstance(b, ArrayVal) and b.rank > 0:
    val_arr = _arr(el, b)
    if scalar_slot:
      raise el.error(
        TypeInferenceError,
        f"np.{op}.at() cannot broadcast {val_arr.rank}-d values to a scalar destination element",
      )
    val_arr = el.broadcast_to(val_arr, val_shape, check=True, what=f"np.{op}.at() values")
  else:
    val_s = el.as_scalar(b, "b")
    val_arr = el.delayed(val_s.type.strong, iter_shape, lambda _: val_s, cost=0)

  val_c = el.as_concrete(val_arr) if val_arr.buf is None and val_arr.cost > CHEAP_COST else val_arr
  el.consume(val_c)

  ivs = tuple(Var("i" if len(iter_shape) == 1 else f"i{k}", I) for k in range(len(iter_shape)))
  for iv, dim in zip(ivs, iter_shape):
    el.nonneg.add(iv.uid)
    el.upper[iv.uid] = dim

  n_pre = len(pre_slice_axes)
  n_idx = len(idx_shape)
  n_post = len(post_slice_axes)
  pre_ivs = ivs[:n_pre]
  idx_ivs = ivs[n_pre : n_pre + n_idx]
  post_ivs = ivs[n_pre + n_idx : n_pre + n_idx + n_post]
  tail_ivs = () if scalar_slot else ivs[n_pre + n_idx + n_post :]
  slice_iv_by_ax = {ax: iv for ax, iv in zip(pre_slice_axes, pre_ivs)}
  slice_iv_by_ax.update({ax: iv for ax, iv in zip(post_slice_axes, post_ivs)})

  can_par = el.par_depth == 0 and associative and commutative
  sc = Scope("scatter")
  body: list = []
  updates: list[ScatterUpdate] = []
  with el.in_block(body, sc, loop=True, par=can_par, full_axes=tuple(zip(ivs, iter_shape))):
    dest_coords_list: list[Expr] = []
    for ax, (kind, entry_val) in enumerate(bcast_entries):
      if kind == "slice":
        dest_coords_list.append(slice_iv_by_ax[ax])
      else:
        n_ax = out.shape[ax]
        if kind == "array":
          raw = cast(el.tmp(el.elem(entry_val, idx_ivs), f"idx_{ax}" if len(bcast_entries) > 1 else "idx"), I)
        else:
          raw = entry_val
        pos_ax = el.tmp(
          ops.select(cmp("lt", raw, ZERO), iadd(raw, n_ax), raw), f"pos_{ax}" if len(bcast_entries) > 1 else "pos"
        )
        if el.options.bounds_check:
          el.check(
            ops.prim("and", (cmp("ge", pos_ax, ZERO), cmp("lt", pos_ax, n_ax)), Bool),
            "IndexError",
            f"index {{0}} is out of bounds for axis {ax} with size {{1}}",
            raw,
            n_ax,
          )
        dest_coords_list.append(pos_ax)
    dest_coords_list.extend(tail_ivs)
    dest_coords = tuple(dest_coords_list)
    dest_pos = el.tmp(el.index_expr(out, dest_coords), "dpos")
    val = cast(el.tmp(el.elem(val_c, ivs), "val"), out.elt)
    updates.append(
      ScatterUpdate(
        out.buf,
        val,
        scatter_op,
        fold=fold_obj,
        associative=associative,
        commutative=commutative,
      )
    )

  root_arr = out
  while getattr(root_arr, "view_parent", None) is not None:
    root_arr = root_arr.view_parent
  dest_size = iprod(root_arr.shape)
  sc_stmt = IndexScatter(iter_shape, ivs, body, dest_size, dest_pos, updates, sc, can_par, el.loc())
  el.ssa_emitter.record_scatter(sc_stmt, (out,), dest_coords)
  el.emit(sc_stmt)
  el.record_store(out)
  return None


@register(np.bincount)
def bincount(el, x, weights=None, minlength=0):
  """Count occurrences of each non-negative integer in 1-d `x` (optionally weighted),
  lowered through `IndexScatter`."""
  x = _arr(el, x)
  if x.rank != 1:
    raise el.error(TypeInferenceError, "bincount() expects a 1-d array")
  if x.elt.kind not in "iu":
    raise el.error(TypeInferenceError, f"bincount() expects an integer array, got {x.elt}")
  ml = cast(el.as_scalar(minlength, "minlength"), I)
  el.check(cmp("ge", ml, ZERO), "ValueError", "'minlength' must not be negative")

  w = None
  if weights is not None:
    w = _arr(el, weights)
    if w.rank != 1:
      raise el.error(TypeInferenceError, "bincount() weights must be 1-d")
    el.check(cmp("eq", w.shape[0], x.shape[0]), "ValueError", "The weights and list don't have the same length.")
    out_elt = Float64
  else:
    out_elt = Int64

  x = el.as_concrete(x) if x.buf is None and x.cost > 0 else x
  n = x.shape[0]
  out_len = Var("bins_n", I)
  el.emit(Assign(out_len, ml))
  nonempty: list = []
  with el.in_block(nonempty):
    x_min = _reduce_prim(el, "min", x, None, None, "bincount")
    x_max = _reduce_prim(el, "max", x, None, None, "bincount")
    el.check(cmp("ge", cast(x_min, I), ZERO), "ValueError", "'list' argument must have no negative elements")
    need = iadd(cast(x_max, I), ONE)
    el.emit(Assign(out_len, ops.imax(ml, need)))
  el.emit(If(cmp("gt", n, ZERO), nonempty, []))
  return _emit_scatter_add(el, out_len, x, w, out_elt, check_bounds=False)


@register(np.clip, aliases={"min": "a_min", "max": "a_max"})
@method("clip")
def clip(el, a, a_min=None, a_max=None, out=None):
  _check_no_out(el, out, "clip")
  res = el.operand(a, "clip")
  if a_min is not None:
    res = el.apply_ufunc(UF["max"], [res, a_min])
  if a_max is not None:
    res = el.apply_ufunc(UF["min"], [res, a_max])
  return res


@register(np.round, np.around)
@method("round")
def round_(el, a, decimals=0, out=None):
  _check_no_out(el, out, "round")
  a = el.operand(a, "round")
  d = el.static_int(decimals, "decimals") if not isinstance(decimals, int) else decimals
  t = a.elt if isinstance(a, ArrayVal) else a.type
  if t.kind != "f":
    if d >= 0:
      if isinstance(a, ArrayVal):
        # NumPy returns a new array copy rather than a writable alias of `a`.
        el.consume(a)
        return el.delayed(a.elt, a.shape, lambda idx, _a=a: el.elem(_a, idx), roots=el.get_roots(a), cost=a.cost)
      return a
    # Negative decimals on integers: exact round-half-to-even to multiples of 10**(-d).
    step_val = 10 ** (-d)
    max_abs = (1 << t.bits) if t.kind == "u" else (1 << (t.bits - 1))
    if step_val > 2 * max_abs:
      zero = Const(0, t)
      if isinstance(a, ArrayVal):
        return el.delayed(t.strong, a.shape, lambda _idx, _z=zero: _z, cost=0)
      return zero
    work_t = UInt64 if t.kind == "u" else Int64
    step = Const(step_val, work_t)
    half = Const(step_val // 2, work_t)
    one_w = Const(1, work_t)

    def _round_int_scalar(v: Expr) -> Expr:
      w = el.tmp(cast(v, work_t), "rw")
      q = el.tmp(ops.prim("floordiv", (w, step), work_t), "rq")
      r = el.tmp(ops.prim("mod", (w, step), work_t), "rr")
      gt_half = ops.prim("gt", (r, half), Bool)
      eq_half = ops.prim("eq", (r, half), Bool)
      q_odd = ops.prim("ne", (ops.prim("bitand", (q, one_w), work_t), Const(0, work_t)), Bool)
      round_up = ops.lor(gt_half, ops.land(eq_half, q_odd))
      q_final = ops.select(round_up, ops.prim("add", (q, one_w), work_t), q)
      return cast(ops.prim("mul", (q_final, step), work_t), t)

    if isinstance(a, ArrayVal):
      return el.elementwise([a], _round_int_scalar, t.strong, cost=a.cost + 6)
    return _round_int_scalar(a)
  if d == 0:
    return el.apply_ufunc(UF["rint"], [a])
  scale = Const(10.0**d, Float64 if t.weak else t)
  return el.apply_ufunc(UF["div"], [el.apply_ufunc(UF["rint"], [el.apply_ufunc(UF["mul"], [a, scale])]), scale])


@register(np.isclose)
def isclose(el, a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
  a, b = el.operand(a, "isclose"), el.operand(b, "isclose")
  if isinstance(a, ArrayVal) and a.buf is None and a.cost > 4:
    a = el.as_concrete(a)
  if isinstance(b, ArrayVal) and b.buf is None and b.cost > 4:
    b = el.as_concrete(b)
  a64 = convert(el, Float64, a)
  b64 = convert(el, Float64, b)
  diff = el.apply_ufunc(UF["abs"], [el.apply_ufunc(UF["sub"], [a64, b64])])
  tol = el.apply_ufunc(UF["add"], [atol, el.apply_ufunc(UF["mul"], [rtol, el.apply_ufunc(UF["abs"], [b64])])])
  fin_b = el.apply_ufunc(UF["isfinite"], [b64])
  close = el.apply_ufunc(UF["logical_and"], [fin_b, el.apply_ufunc(UF["le"], [diff, tol])])
  same = el.apply_ufunc(UF["eq"], [a, b])  # also true for equal infinities
  res = el.apply_ufunc(UF["logical_or"], [close, same])
  if el.static_bool(equal_nan, "equal_nan") if not isinstance(equal_nan, bool) else equal_nan:
    both = el.apply_ufunc(UF["logical_and"], [el.apply_ufunc(UF["isnan"], [a]), el.apply_ufunc(UF["isnan"], [b])])
    res = el.apply_ufunc(UF["logical_or"], [res, both])
  return res


@register(np.allclose)
def allclose(el, a, b, rtol=1e-05, atol=1e-08, equal_nan=False):
  res = isclose(el, a, b, rtol, atol, equal_nan)
  res = all_(el, res) if isinstance(res, ArrayVal) else res
  return cast(el.as_scalar(res), WeakBool)  # NumPy returns a Python bool here


@register(np.array_equal)
def array_equal(el, a1, a2, equal_nan=False):
  a, b = _arr(el, a1), _arr(el, a2)
  eq_nan = el.static_bool(equal_nan, "equal_nan") if not isinstance(equal_nan, bool) else equal_nan
  if a.rank != b.rank:
    return ops.FALSE

  def _elem_eq(x, y):
    eq = el.apply_ufunc(UF["eq"], [x, y])
    if eq_nan and (x.elt.is_float or y.elt.is_float):
      both_nan = el.apply_ufunc(UF["logical_and"], [el.apply_ufunc(UF["isnan"], [x]), el.apply_ufunc(UF["isnan"], [y])])
      eq = el.apply_ufunc(UF["logical_or"], [eq, both_nan])
    return eq

  if a.rank == 0:
    return cast(el.as_scalar(_elem_eq(a, b)), WeakBool)
  same_shape: Expr = ops.TRUE
  for x, y in zip(a.shape, b.shape):
    if not el.dim_equal(x, y):
      same_shape = ops.land(same_shape, cmp("eq", x, y))
  if isinstance(same_shape, Const):
    if not same_shape.value:
      return ops.FALSE
    return cast(el.as_scalar(all_(el, _elem_eq(a, b))), WeakBool)
  same_shape = el.tmp(same_shape, "same")
  result = Var("equal", WeakBool)
  el.mutables.add(result.uid)
  el.emit(Assign(result, Const(False, WeakBool)))
  blk: list = []
  with el.in_block(blk):
    for x, y in zip(a.shape, b.shape):
      el.assume_equal(x, y) if isinstance(x, Var) and isinstance(y, Var) else None
    flat_a = el.broadcast_to(a, a.shape)
    mapping = [(k, ZERO, ONE) for k in range(b.rank)]
    b_as_a = el.remap(b, a.shape, mapping) if b.rank else b
    el.emit(Assign(result, cast(el.as_scalar(all_(el, _elem_eq(flat_a, b_as_a))), WeakBool)))
  el.emit(If(same_shape, blk, []))
  return result


@register(np.diff)
def diff(el, a, n=1, axis=-1, prepend=_NO_VALUE, append=_NO_VALUE):
  a = _arr(el, a)
  if a.rank == 0:
    raise el.error(TypeInferenceError, "diff requires input that is at least one dimensional")
  k = norm_axis(el, axis, a.rank)
  count = el.static_int(n, "n") if not isinstance(n, int) else n
  if count < 0:
    raise el.error(StaticValueError, f"order must be non-negative but got {count}")
  if count == 0:
    return a

  def _edge_arr(val, label: str) -> ArrayVal | None:
    if val is _NO_VALUE or val is None:
      return None
    v = _arr(el, val, label)
    if v.rank == 0:
      edge_shape = a.shape[:k] + (ONE,) + a.shape[k + 1 :]
      return el.broadcast_to(v, edge_shape)
    if v.rank != a.rank:
      raise el.error(
        StaticValueError,
        f"diff() {label} must be a scalar or have the same ndim as input ({a.rank}, got {v.rank})",
      )
    return v

  parts: list[ArrayVal] = []
  pre_arr = _edge_arr(prepend, "prepend")
  if pre_arr is not None:
    parts.append(pre_arr)
  parts.append(a)
  app_arr = _edge_arr(append, "append")
  if app_arr is not None:
    parts.append(app_arr)
  if len(parts) > 1:
    a = concatenate(el, tuple(parts), axis=k)

  for _ in range(count):
    if a.buf is None and a.cost > 4:
      a = el.as_concrete(a)
    hi = el.getitem(a, tuple(slice(ONE, None) if d == k else slice(None) for d in range(a.rank)))
    lo = el.getitem(a, tuple(slice(None, Const(-1, I)) if d == k else slice(None) for d in range(a.rank)))
    a = el.apply_ufunc(UF["ne" if a.elt.kind == "b" else "sub"], [hi, lo])
  return a


@register(np.shape)
def shape_fn(el, a):
  return _arr(el, a).shape


@register(np.ndim)
def ndim_fn(el, a):
  return Const(_arr(el, a).rank, I)


@register(np.size)
def size_fn(el, a, axis=None):
  a = _arr(el, a)
  if axis is None:
    return _size(el, a)
  return a.shape[norm_axis(el, axis, a.rank)]


@register(np.real, np.conjugate, np.conj)
@method("conj", "conjugate")
def real(el, a):
  return a


@register(np.isscalar)
def isscalar(el, a):
  return Const(isinstance(a, Expr), Bool)


@register(np.dtype)
def dtype_fn(el, t):
  return TypeVal(el.as_dtype(t))


@register(np.result_type, np.promote_types)
def result_type(el, *args):
  t = None
  for a in args:
    if isinstance(a, TypeVal):
      cur = a.type
    elif isinstance(a, ArrayVal):
      cur = a.elt
    elif isinstance(a, Expr):
      cur = a.type
    elif isinstance(a, str):
      cur = el.as_dtype(a)
    else:
      raise el.error(TypeInferenceError, f"result_type() got {describe(a)}")
    t = cur if t is None else join(t, cur)
  if t is None:
    raise el.error(TypeInferenceError, "result_type() needs at least one argument")
  return TypeVal(t.strong)


# ---------------------------------------------------------------------------
# linear algebra
# ---------------------------------------------------------------------------


def _dot1(el, a: ArrayVal, b: ArrayVal):
  """Inner product of two 1-d arrays."""
  prod_ = el.apply_ufunc(UF["mul"], [a, b])
  elt = prod_.elt
  return _reduce_prim(el, "add", prod_, None, Const(0, elt), "dot")


def matmul(el, a, b, what: str = "matmul"):
  from . import complex_lib

  if complex_lib.is_complex(a) or complex_lib.is_complex(b):
    return complex_lib.complex_matmul(el, a, b, what)
  a, b = el.operand(a, "@"), el.operand(b, "@")
  if not isinstance(a, ArrayVal) or not isinstance(b, ArrayVal) or a.rank == 0 or b.rank == 0:
    if what == "dot":
      return el.apply_ufunc(UF["mul"], [a, b])
    raise el.error(TypeInferenceError, "matmul: input operands must be arrays, not scalars (use * instead)")
  if a.elt.low_precision or b.elt.low_precision:
    result_type = join(a.elt, b.elt)
    acc_type = Float32 if result_type.low_precision else result_type
    a_w = el.cast_array(a, acc_type)
    b_w = el.cast_array(b, acc_type)
    # On pure-compiled CPU (blas=False), widen 2D+ low-precision operands once (O(MK + KN))
    # instead of unpacking float16/bfloat16 O(MNK) times inside the inner contraction loop.
    # GPU keeps delayed Cast(Load(f16/bf16), Float32) for Tensor Cores, and CPU blas=True
    # widens inside _emit_cpu_blas_gemm.
    target = getattr(el.options, "target", None)
    is_gpu = target is not None and target.is_gpu
    if not is_gpu and not el.options.blas and a.rank >= 2 and b.rank >= 2:
      if a.elt.low_precision:
        a_w = el.as_concrete(a_w)
      if b.elt.low_precision:
        b_w = el.as_concrete(b_w)
    result = matmul(el, a_w, b_w, what)
    if isinstance(result, ArrayVal):
      return el.cast_array(result, result_type)
    return cast(result, result_type)
  if a.rank > 2 or b.rank > 2:
    return _stacked_matmul(el, a, b, what)
  a = el.as_concrete(a) if a.buf is None and a.cost > 2 else a
  inner_a, inner_b = a.shape[-1], b.shape[0]
  if not el.dim_equal(inner_a, inner_b):
    if isinstance(inner_a, Const) and isinstance(inner_b, Const):
      raise el.error(TypeInferenceError, f"{what}: shapes are not aligned ({inner_a.value} vs {inner_b.value})")
    el.check(
      cmp("eq", inner_a, inner_b), "ValueError", what + ": shapes are not aligned ({0} vs {1})", inner_a, inner_b
    )
    el.assume_equal(inner_a, inner_b)
  return matmul_plain(el, a, b, what)


def _rows(el, a: ArrayVal, label: str = "rows") -> ArrayVal:
  """`a` with rows that are contiguous in memory (copied if they are not):
  the inner loop of a product should walk both operands with stride one."""
  if a.buf is None:
    return a
  if isinstance(a.strides[-1], Const) and a.strides[-1].value == 1:
    return a
  return el.materialize(a, label)


def _is_blas_strided(el, x: ArrayVal) -> bool:
  """True when concrete 2D `x` has unit-stride rows or columns suitable for
  direct BLAS dispatch in backend lowering without an eager transpose copy."""
  if x.buf is None or x.rank != 2 or not (x.contig or x.inj):
    return False
  s0, s1 = x.strides
  if isinstance(s1, Const) and s1.value == 1 and el.is_nonneg(s0):
    return True
  if isinstance(s0, Const) and s0.value == 1 and el.is_nonneg(s1):
    return True
  return False


def matmul_plain(el, a: ArrayVal, b: ArrayVal, what: str = "matmul"):
  """The product of two arrays of rank 1 or 2 whose inner dimensions agree.

  Always lowers to pure `IndexMap(IndexReduce)` so middle-end passes
  (fusion, reassociation, algebraic pushdown/GVE, shared factors, monoidal
  tiling) see every contraction uniformly; CPU BLAS dispatch happens at
  backend lowering in `parakeet.transforms.lowering`.
  """
  if a.rank == 1 and b.rank == 1:
    return _dot1(el, a, b)
  if a.rank == 1:
    # a @ b is b.T @ a: the rows of b.T are what gets multiplied with a
    a, b = el.transpose(b), a
  target = getattr(el.options, "target", None)
  gpu_native = target is not None and target.is_gpu and (target.supports_float64 or a.elt.name != "float64")
  cpu_blas = bool(
    el.options.blas
    and el.par_depth == 0
    and not (target is not None and target.is_gpu)
    and a.elt is b.elt
    and a.elt.name in ("float32", "float64")
  )
  if not gpu_native and not (cpu_blas and _is_blas_strided(el, a)):
    a = _rows(el, a)
  el.consume(a)
  if b.rank == 1:
    b = el.as_concrete(b) if b.buf is None and b.cost > 2 else b
    el.consume(b)
    return build_map(el, (a.shape[0],), lambda idx: _dot1(el, el.axis_view(a, 0, idx[0], True), b), what)
  # On CPU without BLAS, make columns of b contiguous as rows (bt) so the inner SIMD dot product
  # walks both operands with stride 1.  On GPU (SharedTilePlan) and CPU BLAS (backend GEMM lowering),
  # direct row/column-major operands are consumed without an eager transpose copy kernel.
  bt_view = el.transpose(b)
  if gpu_native and b.buf is not None:
    bt = bt_view
  elif cpu_blas and b.buf is not None and _is_blas_strided(el, b):
    bt = bt_view
  elif cpu_blas and b.buf is None and b.cost > 2:
    bt = el.transpose(el.as_concrete(b))
  else:
    bt = el.materialize(bt_view, "bt") if b.buf is None and b.cost > 2 else _rows(el, bt_view, "bt")
  el.consume(bt)
  return build_map(
        el, (a.shape[0], bt.shape[0]),
        lambda idx: _dot1(el, el.axis_view(a, 0, idx[0], True), el.axis_view(bt, 0, idx[1], True)), what,
    )  # fmt: skip


def _stacked_matmul(el, a: ArrayVal, b: ArrayVal, what: str):
  """Products of stacks of matrices: the last two dimensions multiply, the
  ones before them broadcast (for `dot`, they combine like an outer product)."""
  if what == "dot" and a.rank > 1 and b.rank > 2:
    raise el.error(UnsupportedError, "dot of two arrays with more than 2 dimensions is not supported; use @ or einsum")
  if b.rank <= 2:
    # every row of every matrix in the stack times b: one big matrix product
    lead = a.shape[:-1]
    flat = el.as_array(matmul(el, el.reshape(a, (Const(-1, I), a.shape[-1])), b, what))
    # Keep the 2D matmul intact so tiling/Tensor Core codegen recognizes it cleanly
    # (reshape-transparent vertical fusion then folds any 3D epilogue directly into the GEMM).
    if flat.buf is None and b.rank == 2:
      flat = el.as_concrete(flat)
    return el.reshape(flat, lead + (() if b.rank == 1 else (b.shape[1],)), checked=True)
  if a.rank == 1:
    a = el.expand_dims(a, [0])
    out = _stacked_matmul(el, a, b, what)
    return el.getitem(out, (Ellipsis, Const(0, I), slice(None)))
  # labels: batch dimensions right-aligned and shared, then i,k and k,j
  batch = max(a.rank, b.rank) - 2
  i, k, j = batch, batch + 1, batch + 2
  la = list(range(batch - (a.rank - 2), batch)) + [i, k]
  lb = list(range(batch - (b.rank - 2), batch)) + [k, j]
  return contract(el, [a, b], [la, lb], list(range(batch)) + [i, j], what, broadcast=True)


def _fold_repeated_labels(el, arr: ArrayVal, ls: list[int], what: str) -> tuple[ArrayVal, list[int]]:
  """Collapse repeated intra-operand subscripts (diagonals/traces) via a zero-copy strided remap."""
  if len(set(ls)) == len(ls):
    return arr, ls
  unique_ls: list[int] = []
  label_to_pos: dict[int, int] = {}
  label_dim: dict[int, Expr] = {}
  for x, d in zip(ls, arr.shape):
    if x not in label_to_pos:
      label_to_pos[x] = len(unique_ls)
      unique_ls.append(x)
      label_dim[x] = d
    else:
      known = label_dim[x]
      if not el.dim_equal(known, d):
        if isinstance(known, Const) and isinstance(d, Const):
          raise el.error(
            TypeInferenceError,
            f"{what}: dimensions in single operand for collapsing index do not match ({known.value} vs {d.value})",
          )
        el.check(
          cmp("eq", known, d),
          "ValueError",
          what + ": dimensions in single operand for collapsing index do not match ({0} vs {1})",
          known,
          d,
        )
        el.assume_equal(known, d)
  mapping = [(label_to_pos[x], ZERO, ONE) for x in ls]
  new_shape = tuple(label_dim[x] for x in unique_ls)
  return el.remap(arr, new_shape, mapping), unique_ls


def contract(el, operands: list[ArrayVal], labels: list[list[int]], out: list[int], what: str, broadcast=False):
  """Einstein summation.  Each operand's dimensions carry labels; the result
  has the dimensions `out`, and every label not in it is summed over.

  Repeated labels within a single operand (diagonals and traces) are folded
  into zero-copy strided/index-mapped views via `el.remap`.  The operands are
  then viewed in one index space (result labels, then summed ones), multiplied
  element by element, and the trailing block is reduced: a map of reductions,
  fused, parallel, tiled when it is two-dimensional."""
  summed = sorted({x for ls in labels for x in ls} - set(out))
  space = list(out) + summed
  sizes: dict[int, Expr] = {}
  views = []
  for arr, ls in zip(operands, labels):
    arr, ls = _fold_repeated_labels(el, arr, ls, what)
    for x, d in zip(ls, arr.shape):
      known = sizes.get(x)
      if known is None:
        sizes[x] = d
      elif broadcast:
        sizes[x] = el.broadcast_dim(known, d, what)
      elif not el.dim_equal(known, d):
        if isinstance(known, Const) and isinstance(d, Const):
          raise el.error(TypeInferenceError, f"{what}: dimensions do not match ({known.value} vs {d.value})")
        el.check(cmp("eq", known, d), "ValueError", what + ": dimensions do not match ({0} vs {1})", known, d)
        el.assume_equal(known, d)
    if arr.buf is None and arr.cost > 2:
      arr = el.as_concrete(arr)
    order = sorted(range(len(ls)), key=lambda n: space.index(ls[n]))
    view = el.transpose(arr, order)
    missing = [n for n, x in enumerate(space) if x not in ls]
    views.append(el.expand_dims(view, missing) if missing else view)
  prod_ = views[0]
  for v in views[1:]:
    prod_ = el.apply_ufunc(UF["mul"], [prod_, v])
  if not summed:
    return prod_
  axes = tuple(Const(n, I) for n in range(len(out), len(space)))
  return _reduce_prim(el, "add", prod_, axes, Const(0, prod_.elt), what)


def _parse_einsum_term(el, term: str) -> tuple[str, str | None]:
  """Parse one subscript group, returning `(prefix, suffix)` where `suffix` is
  `None` when no ellipsis `'...'` is present."""
  if "." not in term:
    if not all(c.isascii() and c.isalpha() for c in term):
      raise el.error(StaticValueError, f"einsum: invalid subscripts {term!r}")
    return term, None
  prefix, sep, suffix = term.partition("...")
  if not sep or "." in prefix or "." in suffix:
    raise el.error(StaticValueError, f"einsum: invalid subscripts {term!r}")
  if not (all(c.isascii() and c.isalpha() for c in prefix) and all(c.isascii() and c.isalpha() for c in suffix)):
    raise el.error(StaticValueError, f"einsum: invalid subscripts {term!r}")
  return prefix, suffix


def _unwrap_static_nested(el, value, what: str):
  """Unwrap `Const`, `ListVal`, 1-D constant `ArrayVal`, `list`, and `tuple`
  recursively into static Python objects."""
  if isinstance(value, ListVal):
    return [_unwrap_static_nested(el, item, what) for item in value.items]
  if isinstance(value, ArrayVal) and value.rank == 1 and isinstance(value.shape[0], Const) and value.buf is None:
    return [el.require_static(el.elem(value, (Const(k, I),)), what) for k in range(value.shape[0].value)]
  if isinstance(value, tuple):
    return tuple(_unwrap_static_nested(el, item, what) for item in value)
  if isinstance(value, list):
    return [_unwrap_static_nested(el, item, what) for item in value]
  if value is Ellipsis:
    return Ellipsis
  return el.require_static(value, what)


def _parse_einsum_sublist(el, sublist) -> tuple[list[int], list[int] | None]:
  """Parse an interleaved sublist of integer axis labels and at most one `Ellipsis`."""
  unwrapped = _unwrap_static_nested(el, sublist, "a subscript list of einsum")
  if not isinstance(unwrapped, (list, tuple)):
    raise el.error(TypeInferenceError, f"einsum: expected a sequence of subscript labels, got {describe(sublist)}")
  prefix: list[int] = []
  suffix: list[int] | None = None
  for item in unwrapped:
    if item is Ellipsis:
      if suffix is not None:
        raise el.error(StaticValueError, "einsum: multiple ellipses in one subscript list")
      suffix = []
    elif isinstance(item, int) and not isinstance(item, bool) and 0 <= item < 52:
      if suffix is None:
        prefix.append(item)
      else:
        suffix.append(item)
    else:
      raise el.error(StaticValueError, f"einsum: invalid subscript label {item!r}")
  return prefix, suffix


_EINSUM_CASTING_MODES = ("no", "equiv", "safe", "same_kind", "unsafe")


_NUMPY_EINSUM_UNARY_CASTS = (
  np.einsum("ji->ij", np.zeros((1, 1), dtype=np.float32), dtype=np.float64).dtype == np.float64
)


@register(
  np.einsum,
  compat_defaults={
    "order": ("K", "C", "A"),
    "subok": (True,),
    "out": (None,),
  },
)
def einsum(el, subscripts, *operands, optimize=False, dtype=None, casting="safe"):
  """`np.einsum` supporting explicit/implicit subscripts, ellipses (`'...'`),
  broadcasting, diagonals/traces (repeated subscripts), and interleaved sublists."""
  _ = optimize  # Parakeet's index_network GVE pass optimizes contraction order automatically.
  casting_mode = el.require_static(casting, "the casting parameter of einsum")
  if not isinstance(casting_mode, str) or casting_mode not in _EINSUM_CASTING_MODES:
    raise el.error(
      StaticValueError,
      f"einsum: casting must be one of 'no', 'equiv', 'safe', 'same_kind', 'unsafe' (got {casting_mode!r})",
    )
  is_str = isinstance(subscripts, str) or (isinstance(subscripts, Const) and isinstance(subscripts.value, str))
  if is_str:
    spec = el.require_static(subscripts, "the subscripts of einsum")
    spec = "".join(spec.split())
    lhs, arrow, rhs = spec.partition("->")
    if "->" in rhs:
      raise el.error(StaticValueError, f"einsum: multiple '->' in subscripts {spec!r}")
    terms = lhs.split(",")
    arrs = [_arr(el, x, "an operand of einsum") for x in operands]
    if len(terms) != len(arrs):
      raise el.error(TypeInferenceError, f"einsum: {len(terms)} subscript groups for {len(arrs)} operands")
    parsed_terms: list[tuple[list[int], list[int] | None]] = []
    for t in terms:
      pre, suf = _parse_einsum_term(el, t)
      parsed_terms.append(([ord(c) for c in pre], None if suf is None else [ord(c) for c in suf]))
    explicit_out = bool(arrow)
    parsed_out: tuple[list[int], list[int] | None] | None = None
    if explicit_out:
      r_pre, r_suf = _parse_einsum_term(el, rhs)
      parsed_out = ([ord(c) for c in r_pre], None if r_suf is None else [ord(c) for c in r_suf])
  else:
    all_args = (subscripts, *operands)
    if len(all_args) < 2:
      raise el.error(
        TypeInferenceError, "einsum expects a subscript string such as 'ij,jk->ik' or interleaved (operand, sublist)"
      )
    explicit_out = len(all_args) % 2 == 1
    out_raw = all_args[-1] if explicit_out else None
    pairs = all_args[:-1] if explicit_out else all_args
    arrs = [_arr(el, pairs[2 * k], "an operand of einsum") for k in range(len(pairs) // 2)]
    parsed_terms = [_parse_einsum_sublist(el, pairs[2 * k + 1]) for k in range(len(pairs) // 2)]
    parsed_out = _parse_einsum_sublist(el, out_raw) if explicit_out else None

  if not arrs:
    raise el.error(TypeInferenceError, "einsum requires at least one operand")

  ell_ranks: list[int] = []
  named_counts: dict[int, int] = {}
  for (pre, suf), arr in zip(parsed_terms, arrs):
    if suf is None:
      if len(pre) != arr.rank:
        raise el.error(
          TypeInferenceError,
          f"einsum: subscripts do not match an operand with {arr.rank} dimensions (got {len(pre)})",
        )
      ell_ranks.append(0)
      for lbl in pre:
        named_counts[lbl] = named_counts.get(lbl, 0) + 1
    else:
      named_rank = len(pre) + len(suf)
      if named_rank > arr.rank:
        raise el.error(
          TypeInferenceError,
          f"einsum: subscripts require at least {named_rank} dimensions, operand has {arr.rank}",
        )
      ell_ranks.append(arr.rank - named_rank)
      for lbl in pre:
        named_counts[lbl] = named_counts.get(lbl, 0) + 1
      for lbl in suf:
        named_counts[lbl] = named_counts.get(lbl, 0) + 1

  ell_ndim = max(ell_ranks, default=0)
  ell_labels = list(range(-ell_ndim, 0))
  labels: list[list[int]] = []
  for (pre, suf), erank in zip(parsed_terms, ell_ranks):
    if suf is None:
      labels.append(list(pre))
    else:
      op_ell = ell_labels[ell_ndim - erank :] if erank > 0 else []
      labels.append(pre + op_ell + suf)

  if not explicit_out:
    singletons = sorted(lbl for lbl, cnt in named_counts.items() if cnt == 1)
    out_labels = ell_labels + singletons
  else:
    assert parsed_out is not None
    r_pre, r_suf = parsed_out
    r_named = r_pre + ([] if r_suf is None else r_suf)
    if len(set(r_named)) != len(r_named):
      raise el.error(StaticValueError, "einsum: output subscripts include a repeated label")
    if not set(r_named) <= set(named_counts):
      raise el.error(StaticValueError, "einsum: output subscripts contain a label not present in inputs")
    if r_suf is None:
      if ell_ndim > 0:
        raise el.error(
          StaticValueError,
          "einsum: output has broadcast dimensions from '...', so output subscripts must also include '...'",
        )
      out_labels = list(r_pre)
    else:
      out_labels = r_pre + ell_labels + r_suf

  # NumPy returns an independent scalar for rank-zero unary einsum ("->") and a direct
  # writable view for positive-rank unary non-contracting subscripts (e.g. "ii->i", "ji->ij").
  # Starting in NumPy 2.6, passing a different `dtype` that satisfies `casting` casts the
  # unary result (returning a new array rather than a view), whereas disallowed casts still
  # fall back to the operand's dtype (with a DeprecationWarning in NumPy 2.6).
  if len(arrs) == 1 and set(labels[0]) == set(out_labels):
    a0 = arrs[0]
    unary_cast_elt = None
    if _NUMPY_EINSUM_UNARY_CASTS and dtype is not None:
      cand_elt = el.as_dtype(dtype)
      if cand_elt.dtype != a0.elt.dtype and np.can_cast(a0.elt.dtype, cand_elt.dtype, casting=casting_mode):
        unary_cast_elt = cand_elt
    if not out_labels:
      val = el.elem(a0, ())
      if unary_cast_elt is not None:
        val = cast(val, unary_cast_elt)
      return el.tmp(val, "x")
    if unary_cast_elt is None:
      el.force_inplace(a0)
    in_lbls = labels[0]
    out_pos = {lbl: j for j, lbl in enumerate(out_labels)}
    out_shape: list[Expr] = [ZERO] * len(out_labels)
    seen_axis: dict[object, int] = {}
    for k, lbl in enumerate(in_lbls):
      if lbl in seen_axis:
        prev_k = seen_axis[lbl]
        el.check(
          cmp("eq", a0.shape[prev_k], a0.shape[k]),
          "ValueError",
          "einsum: dimensions in single operand for collapsing index do not match",
        )
      else:
        seen_axis[lbl] = k
        out_shape[out_pos[lbl]] = a0.shape[k]
    mapping = [(out_pos[lbl], ZERO, ONE) for lbl in in_lbls]
    view = el.remap(a0, tuple(out_shape), mapping)
    return el.cast_array(view, unary_cast_elt) if unary_cast_elt is not None else view

  if dtype is not None:
    target_elt = el.as_dtype(dtype)
    target_dtype = target_elt.dtype
  else:
    target_elt = None
    target_dtype = np.result_type(*(a.elt.dtype for a in arrs))

  for a in arrs:
    op_dtype = a.elt.dtype
    if not np.can_cast(op_dtype, target_dtype, casting=casting_mode):
      raise el.error(
        TypeInferenceError,
        f"Cannot cast array data from dtype('{op_dtype}') to dtype('{target_dtype}') according to the rule '{casting_mode}'",
      )

  if target_elt is not None:
    arrs = [el.cast_array(a, target_elt) for a in arrs]

  if len(arrs) == 2 and len(labels[0]) == 2 and len(labels[1]) == 2 and len(out_labels) == 2:
    (i, k), (k2, j) = labels
    if (
      k == k2
      and out_labels == [i, j]
      and len({i, j, k}) == 3
      and not (
        isinstance(arrs[0].shape[1], Const)
        and arrs[0].shape[1].value == 1
        and not el.dim_equal(arrs[0].shape[1], arrs[1].shape[0])
      )
      and not (
        isinstance(arrs[1].shape[0], Const)
        and arrs[1].shape[0].value == 1
        and not el.dim_equal(arrs[0].shape[1], arrs[1].shape[0])
      )
    ):
      return matmul(el, arrs[0], arrs[1], "einsum")  # exactly a matrix product
  return contract(el, arrs, labels, out_labels, "einsum", broadcast=True)


def _normalize_tensordot_axes(el, axes, rank_a: int, rank_b: int) -> tuple[list[int], list[int]]:
  ax = _unwrap_static_nested(el, axes, "axes of tensordot")
  if isinstance(ax, int) and not isinstance(ax, bool):
    if ax < 0:
      raise el.error(StaticValueError, f"tensordot: integer axes must be non-negative, got {ax}")
    if ax > rank_a or ax > rank_b:
      raise el.error(
        TypeInferenceError,
        f"tensordot: cannot contract {ax} axes from arrays of ranks {rank_a} and {rank_b}",
      )
    return list(range(rank_a - ax, rank_a)), list(range(0, ax))
  if not isinstance(ax, (tuple, list)) or len(ax) != 2:
    raise el.error(StaticValueError, f"tensordot: axes must be an int or a pair of axis sequences, got {ax!r}")

  def _norm_side(side, rank: int, which: str) -> list[int]:
    if isinstance(side, int) and not isinstance(side, bool):
      items = [side]
    elif isinstance(side, (tuple, list)):
      items = list(side)
    else:
      raise el.error(StaticValueError, f"tensordot: invalid {which} axes {side!r}")
    out: list[int] = []
    for v in items:
      if not isinstance(v, int) or isinstance(v, bool):
        raise el.error(StaticValueError, f"tensordot: axis must be an integer, got {v!r}")
      nv = v + rank if v < 0 else v
      if nv < 0 or nv >= rank:
        raise el.error(TypeInferenceError, f"tensordot: axis {v} is out of bounds for array of rank {rank}")
      if nv in out:
        raise el.error(StaticValueError, f"tensordot: duplicate axis {v} in {which} axes")
      out.append(nv)
    return out

  axes_a = _norm_side(ax[0], rank_a, "first")
  axes_b = _norm_side(ax[1], rank_b, "second")
  if len(axes_a) != len(axes_b):
    raise el.error(
      TypeInferenceError,
      f"tensordot: axes sequences must have the same length ({len(axes_a)} vs {len(axes_b)})",
    )
  return axes_a, axes_b


@register(np.tensordot)
def tensordot(el, a, b, axes=2):
  """`np.tensordot` lowered cleanly onto `matmul` / `contract`."""
  a = _arr(el, a, "tensordot")
  b = _arr(el, b, "tensordot")
  axes_a, axes_b = _normalize_tensordot_axes(el, axes, a.rank, b.rank)
  if a.rank == 2 and b.rank == 2 and axes_a == [1] and axes_b == [0]:
    return matmul(el, a, b, "tensordot")
  free_a = [i for i in range(a.rank) if i not in axes_a]
  free_b = [i for i in range(b.rank) if i not in axes_b]
  labels_a = [-1] * a.rank
  labels_b = [-1] * b.rank
  next_lbl = 0
  for i in free_a:
    labels_a[i] = next_lbl
    next_lbl += 1
  for i in free_b:
    labels_b[i] = next_lbl
    next_lbl += 1
  out_labels = list(range(next_lbl))
  for ax_a, ax_b in zip(axes_a, axes_b):
    labels_a[ax_a] = next_lbl
    labels_b[ax_b] = next_lbl
    next_lbl += 1
  return contract(el, [a, b], [labels_a, labels_b], out_labels, "tensordot", broadcast=False)


@register(np.matmul)
def _matmul(el, a, b):
  return matmul(el, a, b)


@register(np.dot)
@method("dot")
def dot(el, a, b):
  return matmul(el, a, b, "dot")


@register(np.vdot)
def vdot(el, a, b):
  from . import complex_lib

  if complex_lib.is_complex(a) or complex_lib.is_complex(b):
    return complex_lib.complex_vdot(el, a, b)
  a, b = _arr(el, a), _arr(el, b)
  return matmul(el, el.flat_view(a) if a.rank != 1 else a, el.flat_view(b) if b.rank != 1 else b, "vdot")


@register(np.inner)
def inner(el, a, b):
  a, b = el.operand(a, "inner"), el.operand(b, "inner")
  if isinstance(a, ArrayVal) and isinstance(b, ArrayVal) and a.rank == 1 and b.rank == 1:
    return matmul(el, a, b, "inner")
  if not isinstance(a, ArrayVal) or not isinstance(b, ArrayVal):
    return el.apply_ufunc(UF["mul"], [a, b])
  raise el.error(UnsupportedError, "inner() is only supported for 1-d arrays and scalars")


@register(np.outer)
def outer(el, a, b):
  a, b = _arr(el, a), _arr(el, b)
  a = el.flat_view(a) if a.rank != 1 else a
  b = el.flat_view(b) if b.rank != 1 else b
  return el.apply_ufunc(UF["mul"], [el.expand_dims(a, [1]), el.expand_dims(b, [0])])


@register(np.linalg.norm)
def norm(el, x, ord=None, axis=None, keepdims=False):  # noqa: A002
  x = _arr(el, x)
  ft = _float_type(x.elt)
  if x.rank == 0:
    return el.apply_ufunc(UF["abs"], [cast(el.as_scalar(x), ft)])
  o = None if ord is None else el.require_static(ord, "ord")
  if axis is None and x.rank > 2:
    raise el.error(UnsupportedError, "norm() of arrays with more than 2 dimensions needs an explicit axis")
  if axis is None and x.rank == 2 and o not in (None, "fro"):
    raise el.error(UnsupportedError, "only the Frobenius norm is supported for matrices; pass axis= for vector norms")
  xf = el.cast_array(x, ft)
  mag = el.apply_ufunc(UF["abs"], [xf])
  if o is None or o == 2 or o == "fro":
    total = _reduce_prim(el, "add", el.apply_ufunc(UF["mul"], [xf, xf]), axis, Const(0, ft), "norm", keepdims)
    return el.apply_ufunc(UF["sqrt"], [total])
  if o == 1:
    return _reduce_prim(el, "add", mag, axis, Const(0, ft), "norm", keepdims)
  if o == np.inf:
    return _reduce_prim(el, "max", mag, axis, None, "norm", keepdims)
  if o == -np.inf:
    return _reduce_prim(el, "min", mag, axis, None, "norm", keepdims)
  if o == 0:
    nz = el.cast_array(el.apply_ufunc(UF["ne"], [xf, Const(0, ft)]), ft)
    return _reduce_prim(el, "add", nz, axis, Const(0, ft), "norm", keepdims)
  if isinstance(o, (int, float)):
    p = Const(float(o), ft)
    total = _reduce_prim(el, "add", el.apply_ufunc(UF["pow"], [mag, p]), axis, Const(0, ft), "norm", keepdims)
    return el.apply_ufunc(UF["pow"], [total, Const(1.0 / o, ft)])
  raise el.error(StaticValueError, f"invalid norm order {o!r}")


# ---------------------------------------------------------------------------
# Array manipulation & indexing: roll, pad, take, split, meshgrid, select
# ---------------------------------------------------------------------------


def _seq_items(v) -> list | None:
  if isinstance(v, ListVal):
    return list(v.items)
  if isinstance(v, (tuple, list)):
    return list(v)
  return None


@register(np.roll)
def roll(el, a, shift, axis=None):
  """Roll array elements along a given axis (or flattened when `axis=None`)."""
  a = _arr(el, a, "roll")
  if axis is None:
    sh_seq = _seq_items(shift)
    if sh_seq is not None:
      if len(sh_seq) != 1:
        raise el.error(StaticValueError, "roll() with axis=None expects a scalar shift")
      sh_e = el.as_index(sh_seq[0], "shift")
    else:
      sh_e = el.as_index(shift, "shift")
    if a.rank == 0:
      return a
    flat = _use(el, el.flat_view(a))
    n = flat.shape[0]
    sh_t = el.tmp(sh_e, "sh")
    safe_n = el.tmp(ops.imax(n, ONE), "sn")
    rolled = el.delayed(
      flat.elt,
      (n,),
      lambda idx: el.elem(flat, (ops.prim("mod", (isub(idx[0], sh_t), safe_n), I),)),
      roots=el.get_roots(flat),
      cost=flat.cost + 2,
    )
    return el.reshape(rolled, a.shape)

  ax_seq = _seq_items(axis)
  raw_axes = [norm_axis(el, ax, a.rank) for ax in ax_seq] if ax_seq is not None else [norm_axis(el, axis, a.rank)]
  sh_seq = _seq_items(shift)
  if sh_seq is not None:
    raw_shifts = [el.as_index(s, "shift") for s in sh_seq]
  else:
    raw_shifts = [el.as_index(shift, "shift")]
  if len(raw_shifts) == 1 and len(raw_axes) > 1:
    raw_shifts = raw_shifts * len(raw_axes)
  elif len(raw_axes) == 1 and len(raw_shifts) > 1:
    raw_axes = raw_axes * len(raw_shifts)
  elif len(raw_axes) != len(raw_shifts):
    raise el.error(StaticValueError, "roll() shift and axis must have the same length")

  # Accumulate repeated axes into one net shift per axis
  net_shifts: dict[int, Expr] = {}
  for ax, sh in zip(raw_axes, raw_shifts):
    net_shifts[ax] = el.tmp(iadd(net_shifts[ax], sh), "sh") if ax in net_shifts else el.tmp(sh, "sh")
  a = _use(el, a)
  safe_dims = {ax: el.tmp(ops.imax(a.shape[ax], ONE), "sd") for ax in net_shifts}

  def _at(idx):
    src = []
    for k, i in enumerate(idx):
      if k in net_shifts:
        src.append(ops.prim("mod", (isub(i, net_shifts[k]), safe_dims[k]), I))
      else:
        src.append(i)
    return el.elem(a, tuple(src))

  return el.delayed(a.elt, a.shape, _at, roots=el.get_roots(a), cost=a.cost + 2)


def _normalize_pad_pairs(el, spec, rank: int, what: str, *, as_index: bool, elt: ScalarType | None = None):
  """Normalize `pad_width` or `constant_values` to a `rank`-length list of `(before, after)` pairs."""

  def _coerce(v):
    if as_index:
      return el.tmp(el.as_index(v, what), "pw")
    sv = el.as_scalar(v, what)
    assert elt is not None
    return el.tmp(cast(sv, elt), "cv")

  seq = _seq_items(spec)
  if seq is None and isinstance(spec, ArrayVal) and spec.rank == 1 and isinstance(spec.shape[0], Const):
    seq = [el.getitem(spec, Const(k, I)) for k in range(spec.shape[0].value)]
  if seq is None:
    val = _coerce(spec)
    return [(val, val)] * rank
  if len(seq) == 1:
    sub = _seq_items(seq[0])
    if sub is None:
      val = _coerce(seq[0])
      return [(val, val)] * rank
    if len(sub) == 1:
      val = _coerce(sub[0])
      return [(val, val)] * rank
    if len(sub) == 2:
      p = (_coerce(sub[0]), _coerce(sub[1]))
      return [p] * rank
  # Check if flat 2-tuple of scalars: (before, after) broadcast to every axis
  if len(seq) == 2 and all(_seq_items(x) is None and not (isinstance(x, ArrayVal) and x.rank >= 1) for x in seq):
    p = (_coerce(seq[0]), _coerce(seq[1]))
    return [p] * rank
  if len(seq) != rank:
    raise el.error(StaticValueError, f"pad() {what} length {len(seq)} does not match array rank {rank}")
  pairs = []
  for item in seq:
    sub = _seq_items(item)
    if sub is None and isinstance(item, ArrayVal) and item.rank == 1 and isinstance(item.shape[0], Const):
      sub = [el.getitem(item, Const(k, I)) for k in range(item.shape[0].value)]
    if sub is None:
      val = _coerce(item)
      pairs.append((val, val))
    elif len(sub) == 1:
      val = _coerce(sub[0])
      pairs.append((val, val))
    elif len(sub) == 2:
      pairs.append((_coerce(sub[0]), _coerce(sub[1])))
    else:
      raise el.error(StaticValueError, f"pad() {what} entries must be scalars or (before, after) pairs")
  return pairs


@register(np.pad)
def pad(el, array, pad_width, mode="constant", *, constant_values=0, reflect_type="even"):
  """Pad an array (`mode` in `'constant'`, `'edge'`, `'reflect'`, `'symmetric'`, `'wrap'`)."""
  a = _use(el, _arr(el, array, "pad"))
  mode_s = el.require_static(mode, "pad() mode")
  if mode_s not in ("constant", "edge", "reflect", "symmetric", "wrap"):
    raise el.error(
      UnsupportedError,
      f"pad(mode={mode_s!r}) is not supported; supported modes: 'constant', 'edge', 'reflect', 'symmetric', 'wrap'",
    )
  if mode_s in ("reflect", "symmetric"):
    rt = el.require_static(reflect_type, "pad() reflect_type")
    if rt != "even":
      raise el.error(UnsupportedError, f"pad(reflect_type={rt!r}) is not supported; only 'even' is supported")
  if a.rank == 0:
    return a
  pairs = _normalize_pad_pairs(el, pad_width, a.rank, "pad_width", as_index=True)
  for lo, hi in pairs:
    el.check(ops.land(cmp("ge", lo, ZERO), cmp("ge", hi, ZERO)), "ValueError", "pad_width cannot be negative")
  out_shape = tuple(el.tmp(iadd(iadd(lo, a.shape[k]), hi), "pdim") for k, (lo, hi) in enumerate(pairs))
  if mode_s != "constant":
    for k, (lo, hi) in enumerate(pairs):
      has_pad = ops.lor(cmp("gt", lo, ZERO), cmp("gt", hi, ZERO))
      el.check(
        ops.lor(ops.lnot(has_pad), cmp("gt", a.shape[k], ZERO)),
        "ValueError",
        f"can't extend empty axis {k} using mode '{mode_s}'",
      )
  if mode_s == "constant":
    cvals = _normalize_pad_pairs(el, constant_values, a.rank, "constant_values", as_index=False, elt=a.elt)
    nonempty_all = ops.TRUE
    for d in a.shape:
      nonempty_all = ops.land(nonempty_all, cmp("gt", d, ZERO))
    nonempty_all = el.tmp(nonempty_all, "pne")

    def _at_const(idx):
      src = []
      in_b: Expr = nonempty_all
      for k in range(a.rank):
        rel = isub(idx[k], pairs[k][0])
        in_b = ops.land(in_b, ops.land(cmp("ge", rel, ZERO), cmp("lt", rel, a.shape[k])))
        src.append(rel)
      val_v = Var("pval", a.elt)
      el.mutables.add(val_v.uid)
      el.emit(Assign(val_v, Const(0, a.elt)))
      iblk: list = []
      with el.in_block(iblk):
        el.emit(Assign(val_v, el.elem(a, tuple(src))))
      el.emit(If(in_b, iblk, []))
      val: Expr = val_v
      # Apply axis-by-axis so later axes override earlier axes in corners (matching NumPy).
      for k in range(a.rank):
        lo_p = pairs[k][0]
        rel = isub(idx[k], lo_p)
        val = ops.select(cmp("lt", rel, ZERO), cvals[k][0], val)
        val = ops.select(cmp("ge", rel, a.shape[k]), cvals[k][1], val)
      return val

    return el.delayed(a.elt, out_shape, _at_const, roots=el.get_roots(a), cost=a.cost + 3 * a.rank)

  def _map_coord(rel: Expr, n: Expr) -> Expr:
    if mode_s == "edge":
      return ops.imin(ops.imax(rel, ZERO), ops.imax(isub(n, ONE), ZERO))
    if mode_s == "wrap":
      return ops.prim("mod", (rel, ops.imax(n, ONE)), I)
    if mode_s == "reflect":
      period = ops.imax(imul(Const(2, I), isub(n, ONE)), ONE)
      r = ops.prim("mod", (rel, period), I)
      mapped = ops.select(cmp("lt", r, n), r, isub(period, r))
      return ops.select(cmp("le", n, ONE), ZERO, mapped)
    # symmetric
    period = ops.imax(imul(Const(2, I), n), ONE)
    r = ops.prim("mod", (rel, period), I)
    return ops.select(cmp("lt", r, n), r, isub(isub(period, ONE), r))

  def _at_mode(idx):
    src = tuple(_map_coord(isub(idx[k], pairs[k][0]), a.shape[k]) for k in range(a.rank))
    return el.elem(a, src)

  return el.delayed(a.elt, out_shape, _at_mode, roots=el.get_roots(a), cost=a.cost + 4 * a.rank)


@register(np.take)
@method("take")
def take(el, a, indices, axis=None, out=None, mode="raise"):
  """Take elements from `a` along an axis (or flattened when `axis=None`)."""
  _check_no_out(el, out, "take")
  a = _arr(el, a, "take")
  mode_s = el.require_static(mode, "take() mode")
  if mode_s not in ("raise", "wrap", "clip"):
    raise el.error(StaticValueError, f"take() mode must be 'raise', 'wrap', or 'clip', got {mode_s!r}")

  if axis is None:
    a = el.flat_view(a) if a.rank != 1 else a
    ax = 0
  else:
    ax = norm_axis(el, axis, a.rank)
  a = _use(el, a)
  dim = a.shape[ax]

  def _norm_idx(raw_i: Expr) -> Expr:
    i = cast(raw_i, I)
    if mode_s == "raise":
      return el.normalize_index(i, dim)
    if mode_s == "wrap":
      el.check(cmp("gt", dim, ZERO), "ValueError", "cannot do a non-empty take from an empty axes")
      return ops.prim("mod", (i, dim), I)
    # clip
    el.check(cmp("gt", dim, ZERO), "ValueError", "cannot do a non-empty take from an empty axes")
    return ops.imin(ops.imax(i, ZERO), isub(dim, ONE))

  if isinstance(indices, Expr) or (isinstance(indices, ArrayVal) and indices.rank == 0):
    pos = el.tmp(_norm_idx(el.as_index(indices, "indices")), "tpos")
    if a.rank == 1:
      return el.tmp(el.elem(a, (pos,)), "tval")
    out_shape = a.shape[:ax] + a.shape[ax + 1 :]
    return el.delayed(
      a.elt,
      out_shape,
      lambda idx: el.elem(a, idx[:ax] + (pos,) + idx[ax:]),
      roots=el.get_roots(a),
      cost=a.cost + 1,
    )

  idx_arr = _use(el, _arr(el, indices, "indices"))
  if idx_arr.elt.kind not in "iu":
    raise el.error(TypeInferenceError, f"take() indices must be integers, got {idx_arr.elt.name}")
  irank = idx_arr.rank
  out_shape = a.shape[:ax] + idx_arr.shape + a.shape[ax + 1 :]
  if mode_s != "raise":
    # Only fail on empty dim if indices is non-empty
    idx_size = ops.iprod(idx_arr.shape)
    el.check(
      ops.lor(cmp("eq", idx_size, ZERO), cmp("gt", dim, ZERO)),
      "ValueError",
      "cannot do a non-empty take from an empty axes",
    )

  def _at(idx):
    raw_i = cast(el.elem(idx_arr, idx[ax : ax + irank]), I)
    if mode_s == "raise":
      pos = el.normalize_index(raw_i, dim)
    elif mode_s == "wrap":
      pos = ops.prim("mod", (raw_i, ops.imax(dim, ONE)), I)
    else:
      pos = ops.imin(ops.imax(raw_i, ZERO), ops.imax(isub(dim, ONE), ZERO))
    return el.elem(a, idx[:ax] + (pos,) + idx[ax + irank :])

  return el.delayed(
    a.elt, out_shape, _at, roots=el.union_roots(el.get_roots(a), el.get_roots(idx_arr)), cost=a.cost + 2
  )


@register(np.digitize)
def digitize(el, x, bins, right=False):
  """Return the indices of the bins to which each value in `x` belongs."""
  from . import index_lib

  b = _use(el, _arr(el, bins, "bins"))
  if b.rank != 1:
    raise el.error(TypeInferenceError, f"digitize() bins must be 1-dimensional, got {b.rank}-D")
  r_flag = right if isinstance(right, bool) else el.static_bool(right, "right")
  nb = b.shape[0]
  el.check(cmp("gt", nb, ZERO), "ValueError", "bins must be non-empty")
  # Detect increasing vs decreasing bins at runtime (matching NumPy)
  b_first = el.tmp(el.elem(b, (ZERO,)), "bf")
  b_last = el.tmp(el.elem(b, (isub(nb, ONE),)), "bl")
  is_inc = el.tmp(ops.lor(cmp("le", nb, ONE), ops.prim("le", (b_first, b_last), Bool)), "binc")
  rev_b = flip(el, b, 0)

  def _one(val: Expr) -> Expr:
    inc_idx = index_lib._searchsorted_scalar(el, b, val, right=not r_flag)
    dec_idx = isub(cast(nb, Int64), index_lib._searchsorted_scalar(el, rev_b, val, right=not r_flag))
    return ops.select(is_inc, inc_idx, dec_idx)

  if isinstance(x, Expr) or (isinstance(x, ArrayVal) and x.rank == 0):
    return el.tmp(_one(el.as_scalar(x, "x")), "dig")
  x_arr = _use(el, _arr(el, x, "x"))
  return el.delayed(
    Int64,
    x_arr.shape,
    lambda idx: _one(el.elem(x_arr, idx)),
    roots=el.union_roots(el.get_roots(b), el.get_roots(x_arr)),
    cost=CHEAP_COST + 1,
  )


_QUANTILE_METHODS = frozenset({"linear", "lower", "higher", "midpoint", "nearest"})


def _quantile_1d_sorted(el, s: ArrayVal, q_expr: Expr, out_elt: ScalarType, method_s: str) -> Expr:
  n = s.shape[0]
  el.check(cmp("gt", n, ZERO), "ValueError", "cannot compute quantile of an empty array")
  qf = el.tmp(cast(q_expr, Float64), "qf")
  el.check(
    ops.land(ops.prim("ge", (qf, Const(0.0, Float64)), Bool), ops.prim("le", (qf, Const(1.0, Float64)), Bool)),
    "ValueError",
    "Quantiles must be in the range [0, 1]",
  )
  nm1 = cast(isub(n, ONE), Float64)
  v = el.tmp(ops.prim("mul", (qf, nm1), Float64), "qv")
  lo_f = el.tmp(ops.prim("floor", (v,), Float64), "qlo_f")
  hi_f = el.tmp(ops.prim("ceil", (v,), Float64), "qhi_f")
  lo_i = el.tmp(ops.imin(ops.imax(cast(lo_f, I), ZERO), isub(n, ONE)), "qlo")
  hi_i = el.tmp(ops.imin(ops.imax(cast(hi_f, I), ZERO), isub(n, ONE)), "qhi")
  s_lo = el.tmp(cast(el.elem(s, (lo_i,)), out_elt), "slo")
  s_hi = el.tmp(cast(el.elem(s, (hi_i,)), out_elt), "shi")
  if method_s == "lower":
    res = s_lo
  elif method_s == "higher":
    res = s_hi
  elif method_s == "midpoint":
    res = ops.prim("mul", (Const(0.5, out_elt), ops.prim("add", (s_lo, s_hi), out_elt)), out_elt)
  elif method_s == "nearest":
    near_i = el.tmp(ops.imin(ops.imax(cast(ops.prim("rint", (v,), Float64), I), ZERO), isub(n, ONE)), "qnear")
    res = cast(el.elem(s, (near_i,)), out_elt)
  else:
    # linear
    frac = cast(ops.prim("sub", (v, lo_f), Float64), out_elt)
    interp = ops.prim("add", (s_lo, ops.prim("mul", (frac, ops.prim("sub", (s_hi, s_lo), out_elt)), out_elt)), out_elt)
    res = ops.select(cmp("eq", lo_i, hi_i), s_lo, interp)
  if s.elt.kind == "f":
    # NaNs sort to the end of sorted array `s`
    last_v = el.elem(s, (isub(n, ONE),))
    has_nan = ops.prim("isnan", (last_v,), Bool)
    res = ops.select(has_nan, Const(float("nan"), out_elt), res)
  return res


def _quantile_impl(el, a, q, axis, keepdims, method, scale: float, name: str):
  method_s = el.require_static(method, f"{name}() method")
  if method_s not in _QUANTILE_METHODS:
    raise el.error(
      UnsupportedError,
      f"{name}(method={method_s!r}) is not supported; supported methods: {sorted(_QUANTILE_METHODS)}",
    )
  a = _arr(el, a, name)
  out_elt = a.elt if a.elt.kind == "f" else Float64
  q_scalar = isinstance(q, Expr) or (isinstance(q, ArrayVal) and q.rank == 0)
  if q_scalar:
    q_expr = el.as_scalar(q, "q")
    if scale != 1.0:
      q_expr = ops.prim("div", (cast(q_expr, Float64), Const(scale, Float64)), Float64)
    q_arr = None
  else:
    q_raw = _arr(el, q, "q")
    q_arr = (
      el.apply_ufunc(UF["div"], [el.cast_array(q_raw, Float64), Const(scale, Float64)])
      if scale != 1.0
      else el.cast_array(q_raw, Float64)
    )
    q_arr = _use(el, q_arr)
    q_expr = None

  axes = _axes(el, axis, a.rank)
  keep = keepdims if isinstance(keepdims, bool) else el.static_bool(keepdims, "keepdims")

  if axes is None or len(axes) == a.rank:
    s = el.as_concrete(sort(el, el.flat_view(a) if a.rank != 1 else a, axis=0))
    if q_scalar:
      assert q_expr is not None
      val = _quantile_1d_sorted(el, s, q_expr, out_elt, method_s)
      return _keepdims(el, val, a, None, keep)
    assert q_arr is not None
    res = el.delayed(
      out_elt,
      q_arr.shape,
      lambda idx: _quantile_1d_sorted(el, s, el.elem(q_arr, idx), out_elt, method_s),
      roots=el.union_roots(el.get_roots(s), el.get_roots(q_arr)),
      cost=8,
    )
    if keep:
      res = el.expand_dims(res, list(range(q_arr.rank, q_arr.rank + a.rank)))
    return res

  # Move reduced axes to the end and flatten them into one trailing axis
  kept = [k for k in range(a.rank) if k not in axes]
  perm = kept + axes
  arr_t = el.transpose(a, perm)
  if arr_t.buf is None and arr_t.cost > CHEAP_COST:
    arr_t = el.as_concrete(arr_t)
  kept_shape = tuple(a.shape[k] for k in kept)
  red_len = el.tmp(ops.iprod([a.shape[k] for k in axes]), "qred")
  flat_2d = el.reshape(arr_t, kept_shape + (red_len,))
  sorted_nd = el.as_concrete(sort(el, flat_2d, axis=-1))
  from .core import sub_view

  if q_scalar:
    assert q_expr is not None
    res = build_map(
      el,
      kept_shape,
      lambda idx: _quantile_1d_sorted(el, sub_view(el, sorted_nd, idx), q_expr, out_elt, method_s),
      name,
    )
    return _keepdims(el, res, a, axes, keep)

  assert q_arr is not None
  qrank = q_arr.rank
  out_shape = q_arr.shape + kept_shape
  res = build_map(
    el,
    out_shape,
    lambda idx: _quantile_1d_sorted(
      el, sub_view(el, sorted_nd, idx[qrank:]), el.elem(q_arr, idx[:qrank]), out_elt, method_s
    ),
    name,
  )
  if keep:
    res = el.expand_dims(res, [qrank + ax for ax in axes])
  return res


@register(np.quantile, compat_defaults={"overwrite_input": (False,), "weights": (None,)})
def quantile(el, a, q, axis=None, out=None, keepdims=False, method="linear"):
  """Compute the `q`-th quantile(s) of `a` along `axis`."""
  _check_no_out(el, out, "quantile")
  return _quantile_impl(el, a, q, axis, keepdims, method, 1.0, "quantile")


@register(np.percentile, compat_defaults={"overwrite_input": (False,), "weights": (None,)})
def percentile(el, a, q, axis=None, out=None, keepdims=False, method="linear"):
  """Compute the `q`-th percentile(s) (0–100) of `a` along `axis`."""
  _check_no_out(el, out, "percentile")
  return _quantile_impl(el, a, q, axis, keepdims, method, 100.0, "percentile")


def _median_1d_sorted(el, s: ArrayVal, out_elt: ScalarType, ignore_nan: bool) -> Expr:
  n = s.shape[0]
  nan_c = Const(float("nan"), out_elt)
  half_c = Const(0.5, out_elt)
  if ignore_nan and s.elt.kind == "f":
    # NaNs sort to the tail of `s`; count non-NaN elements in `[0, n)`
    cnt_v = Var("nm_cnt", I)
    el.mutables.add(cnt_v.uid)
    el.emit(Assign(cnt_v, ZERO))
    ci = Var("ci", I)
    el.nonneg.add(ci.uid)
    el.upper[ci.uid] = n
    c_scope = el.new_scope("loop")
    c_body: list = []
    with el.in_block(c_body, c_scope, loop=True):
      not_nan = ops.lnot(ops.prim("isnan", (el.elem(s, (ci,)),), Bool))
      c_body.append(Assign(cnt_v, ops.select(not_nan, iadd(cnt_v, ONE), cnt_v)))
      c_body.append(ReleaseScope(c_scope))
    el.emit(ForRange(ci, ZERO, n, ONE, c_body, c_scope))
    cnt = cnt_v
  else:
    cnt = n

  out_v = Var("med", out_elt)
  el.mutables.add(out_v.uid)
  el.emit(Assign(out_v, nan_c))
  nz_blk: list = []
  with el.in_block(nz_blk):
    lo_i = el.tmp(ops.idiv(isub(cnt, ONE), Const(2, I)), "mlo")
    hi_i = el.tmp(ops.idiv(cnt, Const(2, I)), "mhi")
    s_lo = el.tmp(cast(el.elem(s, (lo_i,)), out_elt), "mslo")
    s_hi = el.tmp(cast(el.elem(s, (hi_i,)), out_elt), "mshi")
    avg = ops.prim("add", (ops.prim("mul", (s_lo, half_c), out_elt), ops.prim("mul", (s_hi, half_c), out_elt)), out_elt)
    val = ops.select(cmp("eq", lo_i, hi_i), s_lo, avg)
    if not ignore_nan and s.elt.kind == "f":
      has_nan = ops.prim("isnan", (el.elem(s, (isub(n, ONE),)),), Bool)
      val = ops.select(has_nan, nan_c, val)
    el.emit(Assign(out_v, val))
  el.emit(If(cmp("gt", cnt, ZERO), nz_blk, []))
  return out_v


def _median_impl(el, a, axis, out, keepdims, ignore_nan: bool, name: str):
  _check_no_out(el, out, name)
  a = _arr(el, a, name)
  out_elt = a.elt if a.elt.kind == "f" else Float64
  axes = _axes(el, axis, a.rank)
  keep = keepdims if isinstance(keepdims, bool) else el.static_bool(keepdims, "keepdims")
  if a.rank == 0:
    return _keepdims(el, cast(el.as_scalar(a), out_elt), a, None, keep)
  if axes is None or len(axes) == a.rank:
    s = el.as_concrete(sort(el, el.flat_view(a) if a.rank != 1 else a, axis=0))
    val = _median_1d_sorted(el, s, out_elt, ignore_nan)
    return _keepdims(el, val, a, None, keep)
  kept = [k for k in range(a.rank) if k not in axes]
  perm = kept + axes
  arr_t = el.transpose(a, perm)
  if arr_t.buf is None and arr_t.cost > CHEAP_COST:
    arr_t = el.as_concrete(arr_t)
  kept_shape = tuple(a.shape[k] for k in kept)
  red_len = el.tmp(ops.iprod([a.shape[k] for k in axes]), "mred")
  flat_2d = el.reshape(arr_t, kept_shape + (red_len,))
  sorted_nd = el.as_concrete(sort(el, flat_2d, axis=-1))
  from .core import sub_view

  res = build_map(
    el,
    kept_shape,
    lambda idx: _median_1d_sorted(el, sub_view(el, sorted_nd, idx), out_elt, ignore_nan),
    name,
  )
  return _keepdims(el, res, a, axes, keep)


@register(np.median, compat_defaults={"overwrite_input": (False,)})
def median(el, a, axis=None, out=None, overwrite_input=False, keepdims=False):
  """Compute the median along the specified axis."""
  _ = overwrite_input
  return _median_impl(el, a, axis, out, keepdims, False, "median")


@register(np.nanmedian, compat_defaults={"overwrite_input": (False,)})
def nanmedian(el, a, axis=None, out=None, overwrite_input=False, keepdims=False):
  """Compute the median along the specified axis, while ignoring NaNs."""
  _ = overwrite_input
  return _median_impl(el, a, axis, out, keepdims, True, "nanmedian")


@register(np.nanprod)
def nanprod(el, a, axis=None, dtype=None, out=None, keepdims=False, initial=None):
  """Return the product of array elements over a given axis treating NaNs as ones."""
  _check_no_out(el, out, "nanprod")
  a = _arr(el, a, "nanprod")
  if a.elt.kind != "f":
    return prod(el, a, axis=axis, dtype=dtype, keepdims=keepdims, initial=initial)
  a = _use(el, a)
  one_v = Const(1.0, a.elt)
  clean = el.delayed(
    a.elt,
    a.shape,
    lambda idx: (lambda v: ops.select(ops.prim("isnan", (v,), Bool), one_v, v))(el.tmp(el.elem(a, idx), "nv")),
    roots=el.get_roots(a),
    cost=a.cost + 2,
  )
  return prod(el, clean, axis=axis, dtype=dtype, keepdims=keepdims, initial=initial)


# ---------------------------------------------------------------------------
# NaN-aware reductions: nansum, nanmean, nanmin, nanmax, nanvar, nanstd
# ---------------------------------------------------------------------------


@register(np.nansum)
def nansum(el, a, axis=None, dtype=None, out=None, keepdims=False, initial=None):
  _check_no_out(el, out, "nansum")
  a = _arr(el, a, "nansum")
  if a.elt.kind != "f":
    return sum_(el, a, axis=axis, dtype=dtype, keepdims=keepdims, initial=initial)
  a = _use(el, a)
  zero_v = Const(0.0, a.elt)
  clean = el.delayed(
    a.elt,
    a.shape,
    lambda idx: (lambda v: ops.select(ops.prim("isnan", (v,), Bool), zero_v, v))(el.tmp(el.elem(a, idx), "nv")),
    roots=el.get_roots(a),
    cost=a.cost + 2,
  )
  return sum_(el, clean, axis=axis, dtype=dtype, keepdims=keepdims, initial=initial)


def _nan_extreme(el, a, axis, out, keepdims, initial, op: str, name: str):
  _check_no_out(el, out, name)
  a = _arr(el, a, name)
  if a.elt.kind != "f":
    return (
      amin(el, a, axis=axis, keepdims=keepdims, initial=initial)
      if op == "min"
      else amax(el, a, axis=axis, keepdims=keepdims, initial=initial)
    )
  a = _use(el, a)
  sentinel = Const(float("inf") if op == "min" else float("-inf"), a.elt)
  clean = el.delayed(
    a.elt,
    a.shape,
    lambda idx: (lambda v: ops.select(ops.prim("isnan", (v,), Bool), sentinel, v))(el.tmp(el.elem(a, idx), "nv")),
    roots=el.get_roots(a),
    cost=a.cost + 2,
  )
  init_e = sentinel if initial is None else cast(el.as_scalar(initial, "initial"), a.elt)
  reduced = _reduce_prim(el, op, clean, axis, init_e, name, keepdims)
  if initial is not None:
    return reduced
  valid = el.delayed(
    Int64,
    a.shape,
    lambda idx: cast(ops.lnot(ops.prim("isnan", (el.elem(a, idx),), Bool)), Int64),
    roots=el.get_roots(a),
    cost=a.cost + 1,
  )
  cnt = _reduce_prim(el, "add", valid, axis, Const(0, Int64), f"{name}_cnt", keepdims)
  nan_c = Const(float("nan"), a.elt)
  has_valid = el.apply_ufunc(UF["gt"], [cnt, Const(0, Int64)])
  return where(el, has_valid, reduced, nan_c)


@register(np.nanmin)
def nanmin(el, a, axis=None, out=None, keepdims=False, initial=None):
  return _nan_extreme(el, a, axis, out, keepdims, initial, "min", "nanmin")


@register(np.nanmax)
def nanmax(el, a, axis=None, out=None, keepdims=False, initial=None):
  return _nan_extreme(el, a, axis, out, keepdims, initial, "max", "nanmax")


@register(np.nanmean)
def nanmean(el, a, axis=None, dtype=None, out=None, keepdims=False):
  _check_no_out(el, out, "nanmean")
  a = _arr(el, a, "nanmean")
  if a.elt.kind != "f":
    return mean(el, a, axis=axis, dtype=dtype, keepdims=keepdims)
  ft = el.as_dtype(dtype) if dtype is not None else _float_type(a.elt)
  if a.rank == 0:
    return cast(el.as_scalar(a), ft)
  a = _use(el, a)
  total = nansum(el, a, axis=axis, dtype=TypeVal(ft), keepdims=keepdims)
  valid = el.delayed(
    ft,
    a.shape,
    lambda idx: cast(ops.lnot(ops.prim("isnan", (el.elem(a, idx),), Bool)), ft),
    roots=el.get_roots(a),
    cost=a.cost + 1,
  )
  cnt = _reduce_prim(el, "add", valid, axis, Const(0, ft), "nanmean_cnt", keepdims)
  return el.apply_ufunc(UF["div"], [total, cnt])


def _nanvar(el, a, axis, dtype, out, ddof, keepdims, sqrt: bool, name: str):
  _check_no_out(el, out, name)
  a = _arr(el, a, name)
  if a.elt.kind != "f":
    return _var(el, a, axis, ddof, keepdims, sqrt, dtype)
  ft = el.as_dtype(dtype) if dtype is not None else _float_type(a.elt)
  ddof_i = el.as_index(ddof, "ddof")
  if a.rank == 0:
    v = cast(el.as_scalar(a), ft)
    is_bad = ops.lor(ops.prim("isnan", (v,), Bool), cmp("ge", ddof_i, ONE))
    return ops.select(is_bad, Const(float("nan"), ft), Const(0.0, ft))
  af = _use(el, el.cast_array(a, ft))
  mu = nanmean(el, af, axis=axis, dtype=TypeVal(ft), keepdims=True)
  mu = el.as_concrete(mu) if isinstance(mu, ArrayVal) and mu.buf is None else mu
  dev = el.apply_ufunc(UF["sub"], [af, mu])
  sq = el.apply_ufunc(UF["mul"], [dev, dev])
  ss = nansum(el, sq, axis=axis, dtype=TypeVal(ft), keepdims=keepdims)
  valid = el.delayed(
    Int64,
    af.shape,
    lambda idx: cast(ops.lnot(ops.prim("isnan", (el.elem(af, idx),), Bool)), Int64),
    roots=el.get_roots(af),
    cost=af.cost + 1,
  )
  cnt = _reduce_prim(el, "add", valid, axis, Const(0, Int64), f"{name}_cnt", keepdims)
  rem = el.apply_ufunc(UF["sub"], [cnt, ddof_i])
  denom = el.apply_ufunc(UF["max"], [rem, Const(0, Int64)])
  denom_f = el.cast_array(denom, ft) if isinstance(denom, ArrayVal) else cast(denom, ft)
  raw_var = el.apply_ufunc(UF["div"], [ss, denom_f])
  ok = el.apply_ufunc(UF["gt"], [cnt, ddof_i])
  res = where(el, ok, raw_var, Const(float("nan"), ft))
  if sqrt:
    return el.apply_ufunc(UF["sqrt"], [res])
  return res


@register(np.nanvar, aliases={"correction": "ddof"})
def nanvar(el, a, axis=None, dtype=None, out=None, ddof=0, keepdims=False):
  return _nanvar(el, a, axis, dtype, out, ddof, keepdims, False, "nanvar")


@register(np.nanstd, aliases={"correction": "ddof"})
def nanstd(el, a, axis=None, dtype=None, out=None, ddof=0, keepdims=False):
  return _nanvar(el, a, axis, dtype, out, ddof, keepdims, True, "nanstd")


# ---------------------------------------------------------------------------
# Splitting: split, array_split, hsplit, vsplit
# ---------------------------------------------------------------------------


def _slice_axis(el, a: ArrayVal, ax: int, start: Expr | None, stop: Expr | None) -> ArrayVal:
  idx = tuple(slice(start, stop, None) if k == ax else slice(None) for k in range(a.rank))
  return el.getitem(a, idx[0] if a.rank == 1 else idx)


def _split_impl(el, ary, indices_or_sections, axis: int, equal: bool, name: str):
  a = _arr(el, ary, name)
  ax = norm_axis(el, axis, a.rank)
  dim = a.shape[ax]
  seq = _seq_items(indices_or_sections)
  if seq is None and isinstance(indices_or_sections, ArrayVal) and indices_or_sections.rank == 1:
    if isinstance(indices_or_sections.shape[0], Const):
      seq = [el.getitem(indices_or_sections, Const(k, I)) for k in range(indices_or_sections.shape[0].value)]
    else:
      raise el.error(StaticValueError, f"{name}() requires a compile-time-known number of split points")
  if seq is not None:
    pts = [el.tmp(el.as_index(p, "split index"), "sp") for p in seq]
    out = []
    prev: Expr | None = None
    for p in pts:
      out.append(_slice_axis(el, a, ax, prev, p))
      prev = p
    out.append(_slice_axis(el, a, ax, prev, None))
    return tuple(out)

  k = el.static_int(indices_or_sections, f"{name}() sections")
  if k <= 0:
    raise el.error(StaticValueError, "number sections must be larger than 0.")
  k_c = Const(k, I)
  if equal:
    el.check(
      cmp("eq", ops.prim("mod", (dim, k_c), I), ZERO),
      "ValueError",
      "array split does not result in an equal division",
    )
    step = el.tmp(ops.prim("floordiv", (dim, k_c), I), "sstep")
    return tuple(_slice_axis(el, a, ax, imul(Const(j, I), step), imul(Const(j + 1, I), step)) for j in range(k))
  q = el.tmp(ops.prim("floordiv", (dim, k_c), I), "sq")
  rem = el.tmp(ops.prim("mod", (dim, k_c), I), "srem")
  out = []
  for j in range(k):
    j_c = Const(j, I)
    j1_c = Const(j + 1, I)
    s0 = el.tmp(iadd(imul(j_c, q), ops.imin(j_c, rem)), "sp0")
    s1 = el.tmp(iadd(imul(j1_c, q), ops.imin(j1_c, rem)), "sp1")
    out.append(_slice_axis(el, a, ax, s0, s1))
  return tuple(out)


@register(np.split)
def split(el, ary, indices_or_sections, axis=0):
  return _split_impl(el, ary, indices_or_sections, axis, equal=True, name="split")


@register(np.array_split)
def array_split(el, ary, indices_or_sections, axis=0):
  return _split_impl(el, ary, indices_or_sections, axis, equal=False, name="array_split")


@register(np.hsplit)
def hsplit(el, ary, indices_or_sections):
  a = _arr(el, ary, "hsplit")
  if a.rank == 0:
    raise el.error(StaticValueError, "hsplit only works on arrays of 1 or more dimensions")
  return _split_impl(el, a, indices_or_sections, 0 if a.rank == 1 else 1, equal=True, name="hsplit")


@register(np.vsplit)
def vsplit(el, ary, indices_or_sections):
  a = _arr(el, ary, "vsplit")
  if a.rank < 2:
    raise el.error(StaticValueError, "vsplit only works on arrays of 2 or more dimensions")
  return _split_impl(el, a, indices_or_sections, 0, equal=True, name="vsplit")


# ---------------------------------------------------------------------------
# Lookup, interpolation, multi-way select, grids, logspace
# ---------------------------------------------------------------------------


@register(np.histogram)
def histogram(el, a, bins=10, range=None, density=None, weights=None):  # noqa: A002
  """Compute the histogram of a dataset (integer bin count or 1-D edge array, optional weights and density)."""
  from . import index_lib

  a_arr = _arr(el, a, "histogram")
  x_flat = _use(el, el.flat_view(a_arr) if a_arr.rank != 1 else a_arr)
  n_x = x_flat.shape[0]

  dens = False if density is None else (density if isinstance(density, bool) else el.static_bool(density, "density"))
  w_flat: ArrayVal | None = None
  if weights is not None:
    w_arr = _arr(el, weights, "weights")
    if w_arr.rank != a_arr.rank:
      raise el.error(StaticValueError, "weights should have the same shape as a.")
    for da, dw in zip(a_arr.shape, w_arr.shape, strict=True):
      if not el.dim_equal(da, dw):
        el.check(cmp("eq", da, dw), "ValueError", "weights should have the same shape as a.")
    w_flat = _use(el, el.flat_view(w_arr) if w_arr.rank != 1 else w_arr)

  bins_is_arr = isinstance(bins, ArrayVal) and bins.rank >= 1
  if isinstance(bins, (list, tuple)):
    bins = array(el, bins)
    bins_is_arr = isinstance(bins, ArrayVal) and bins.rank >= 1

  count_elt = Float64 if dens else (w_flat.elt if w_flat is not None else Int64)

  if bins_is_arr:
    assert isinstance(bins, ArrayVal)
    if bins.rank != 1:
      raise el.error(StaticValueError, "`bins` must be 1d, when an array")
    edges = _use(el, bins)
    n_edges = edges.shape[0]
    el.check(cmp("ge", n_edges, ONE), "ValueError", "`bins` must contain at least one edge")
    nbins = el.tmp(isub(n_edges, ONE), "nbins")
    # Validate monotonic non-decreasing bin edges
    mi = Var("mi", I)
    el.nonneg.add(mi.uid)
    el.upper[mi.uid] = nbins
    m_scope = el.new_scope("loop")
    m_body: list = []
    with el.in_block(m_body, m_scope, loop=True):
      el.check(
        el.apply_ufunc(UF["le"], [el.elem(edges, (mi,)), el.elem(edges, (iadd(mi, ONE),))]),
        "ValueError",
        "`bins` must increase monotonically, when an array",
      )
      m_body.append(ReleaseScope(m_scope))
    el.emit(ForRange(mi, ZERO, nbins, ONE, m_body, m_scope))

    counts = el.alloc_array(count_elt, (nbins,), zero=True, label="hist")
    edges_f = _use(el, el.cast_array(edges, Float64)) if edges.elt is not Float64 else edges
    loop_blk: list = []
    with el.in_block(loop_blk):
      e_lo = el.tmp(el.elem(edges_f, (ZERO,)), "elo")
      e_hi = el.tmp(el.elem(edges_f, (nbins,)), "ehi")
      hi = Var("hi", I)
      el.nonneg.add(hi.uid)
      el.upper[hi.uid] = n_x
      h_scope = el.new_scope("loop")
      h_body: list = []
      with el.in_block(h_body, h_scope, loop=True):
        xv = el.tmp(cast(el.elem(x_flat, (hi,)), Float64), "hx")
        in_rng = ops.land(ops.prim("ge", (xv, e_lo), Bool), ops.prim("le", (xv, e_hi), Bool))
        hit_blk: list = []
        with el.in_block(hit_blk):
          pos = cast(index_lib._searchsorted_scalar(el, edges_f, xv, right=True), I)
          bi = el.tmp(ops.imin(ops.imax(isub(pos, ONE), ZERO), isub(nbins, ONE)), "bi")
          inc = cast(el.elem(w_flat, (hi,)), count_elt) if w_flat is not None else Const(1, count_elt)
          old_c = el.elem(counts, (bi,))
          el.emit(Store(counts.buf, bi, ops.prim("add", (old_c, inc), count_elt)))
        h_body.append(If(in_rng, hit_blk, []))
        h_body.append(ReleaseScope(h_scope))
      el.emit(ForRange(hi, ZERO, n_x, ONE, h_body, h_scope))
    el.emit(If(cmp("gt", nbins, ZERO), loop_blk, []))
    el.record_store(counts)
  else:
    nbins = el.tmp(el.as_index(bins, "bins"), "nbins")
    el.check(cmp("gt", nbins, ZERO), "ValueError", "`bins` must be positive, when an integer")
    if range is None:
      lo_v = Var("hlo", Float64)
      hi_v = Var("hhi", Float64)
      el.mutables.add(lo_v.uid)
      el.mutables.add(hi_v.uid)
      el.emit(Assign(lo_v, Const(0.0, Float64)))
      el.emit(Assign(hi_v, Const(1.0, Float64)))
      ne_blk: list = []
      with el.in_block(ne_blk):
        el.emit(Assign(lo_v, cast(el.as_scalar(amin(el, x_flat)), Float64)))
        el.emit(Assign(hi_v, cast(el.as_scalar(amax(el, x_flat)), Float64)))
      el.emit(If(cmp("gt", n_x, ZERO), ne_blk, []))
      lo_e: Expr = lo_v
      hi_e: Expr = hi_v
    else:
      r0 = el.getitem(range, ZERO) if isinstance(range, ArrayVal) else range[0]
      r1 = el.getitem(range, ONE) if isinstance(range, ArrayVal) else range[1]
      lo_e = el.tmp(cast(el.as_scalar(r0, "range[0]"), Float64), "hlo")
      hi_e = el.tmp(cast(el.as_scalar(r1, "range[1]"), Float64), "hhi")
      el.check(ops.prim("le", (lo_e, hi_e), Bool), "ValueError", "max must be larger than min in range parameter.")

    same_lh = ops.prim("eq", (lo_e, hi_e), Bool)
    lo_adj = el.tmp(ops.select(same_lh, ops.prim("sub", (lo_e, Const(0.5, Float64)), Float64), lo_e), "hloa")
    hi_adj = el.tmp(ops.select(same_lh, ops.prim("add", (hi_e, Const(0.5, Float64)), Float64), hi_e), "hhia")
    scale = el.tmp(
      ops.prim("div", (cast(nbins, Float64), ops.prim("sub", (hi_adj, lo_adj), Float64)), Float64), "hscale"
    )
    counts = el.alloc_array(count_elt, (nbins,), zero=True, label="hist")
    hi_idx = Var("hi", I)
    el.nonneg.add(hi_idx.uid)
    el.upper[hi_idx.uid] = n_x
    h_scope = el.new_scope("loop")
    h_body = []
    with el.in_block(h_body, h_scope, loop=True):
      xv = el.tmp(cast(el.elem(x_flat, (hi_idx,)), Float64), "hx")
      in_rng = ops.land(ops.prim("ge", (xv, lo_adj), Bool), ops.prim("le", (xv, hi_adj), Bool))
      hit_blk = []
      with el.in_block(hit_blk):
        raw_k = cast(ops.prim("mul", (ops.prim("sub", (xv, lo_adj), Float64), scale), Float64), I)
        bi = el.tmp(ops.imin(ops.imax(raw_k, ZERO), isub(nbins, ONE)), "bi")
        inc = cast(el.elem(w_flat, (hi_idx,)), count_elt) if w_flat is not None else Const(1, count_elt)
        old_c = el.elem(counts, (bi,))
        el.emit(Store(counts.buf, bi, ops.prim("add", (old_c, inc), count_elt)))
      h_body.append(If(in_rng, hit_blk, []))
      h_body.append(ReleaseScope(h_scope))
    el.emit(ForRange(hi_idx, ZERO, n_x, ONE, h_body, h_scope))
    el.record_store(counts)
    step = el.tmp(ops.prim("div", (ops.prim("sub", (hi_adj, lo_adj), Float64), cast(nbins, Float64)), Float64), "hstep")
    edges = el.as_concrete(
      el.delayed(
        Float64,
        (iadd(nbins, ONE),),
        lambda idx, _lo=lo_adj, _hi=hi_adj, _st=step, _nb=nbins: ops.select(
          cmp("eq", idx[0], _nb),
          _hi,
          ops.prim("add", (_lo, ops.prim("mul", (cast(idx[0], Float64), _st), Float64)), Float64),
        ),
        cost=3,
      )
    )

  if dens:
    db = el.cast_array(diff(el, edges, n=1, axis=0), Float64)
    total_c = el.as_scalar(sum_(el, counts))
    counts = el.apply_ufunc(UF["div"], [counts, el.apply_ufunc(UF["mul"], [db, total_c])])
  return counts, edges


@register(np.interp)
def interp(el, x, xp, fp, left=None, right=None, period=None):
  """One-dimensional piecewise linear interpolation (including optional cyclic `period`)."""
  from . import index_lib

  xp_arr = _use(el, el.cast_array(_arr(el, xp, "xp"), Float64))
  fp_arr = _use(el, el.cast_array(_arr(el, fp, "fp"), Float64))
  if xp_arr.rank != 1 or fp_arr.rank != 1:
    raise el.error(TypeInferenceError, "interp() xp and fp must be 1-D sequences")
  n = xp_arr.shape[0]
  el.check(cmp("gt", n, ZERO), "ValueError", "array of sample points is empty")
  el.check(cmp("eq", n, fp_arr.shape[0]), "ValueError", "fp and xp are not of the same length")

  period_v: Expr | None = None
  if period is not None:
    p_raw = el.tmp(cast(el.as_scalar(period, "period"), Float64), "iper_raw")
    el.check(ops.prim("ne", (p_raw, Const(0.0, Float64)), Bool), "ValueError", "period must be a non-zero value")
    period_v = el.tmp(ops.prim("abs", (p_raw,), Float64), "iper")

    def _wrap_mod(val: Expr, _p=period_v) -> Expr:
      q = ops.prim("floor", (ops.prim("div", (val, _p), Float64),), Float64)
      w = ops.prim("sub", (val, ops.prim("mul", (q, _p), Float64)), Float64)
      w = ops.select(ops.prim("ge", (w, _p), Bool), Const(0.0, Float64), w)
      return ops.select(ops.prim("lt", (w, Const(0.0, Float64)), Bool), ops.prim("add", (w, _p), Float64), w)

    xp_wrapped = el.as_concrete(el.delayed(Float64, (n,), lambda idx: _wrap_mod(el.elem(xp_arr, idx)), cost=6))
    order = index_lib._argsort_1d(el, xp_wrapped)
    xp_sorted = el.as_concrete(el.getitem(xp_wrapped, order))
    fp_sorted = el.as_concrete(el.getitem(fp_arr, order))
    last_i = isub(n, ONE)
    x_pre = el.as_concrete(
      el.delayed(Float64, (ONE,), lambda _: ops.prim("sub", (el.elem(xp_sorted, (last_i,)), period_v), Float64), cost=2)
    )
    x_post = el.as_concrete(
      el.delayed(Float64, (ONE,), lambda _: ops.prim("add", (el.elem(xp_sorted, (ZERO,)), period_v), Float64), cost=2)
    )
    f_pre = el.as_concrete(el.delayed(Float64, (ONE,), lambda _: el.elem(fp_sorted, (last_i,)), cost=1))
    f_post = el.as_concrete(el.delayed(Float64, (ONE,), lambda _: el.elem(fp_sorted, (ZERO,)), cost=1))
    xp_arr = _use(el, concatenate(el, (x_pre, xp_sorted, x_post), axis=0))
    fp_arr = _use(el, concatenate(el, (f_pre, fp_sorted, f_post), axis=0))
    n = xp_arr.shape[0]
    left = None
    right = None

  x_first = el.tmp(el.elem(xp_arr, (ZERO,)), "xp0")
  x_last = el.tmp(el.elem(xp_arr, (isub(n, ONE),)), "xpn")
  f_first = el.tmp(el.elem(fp_arr, (ZERO,)), "fp0")
  f_last = el.tmp(el.elem(fp_arr, (isub(n, ONE),)), "fpn")
  left_v = f_first if left is None else el.tmp(cast(el.as_scalar(left, "left"), Float64), "ileft")
  right_v = f_last if right is None else el.tmp(cast(el.as_scalar(right, "right"), Float64), "iright")

  def _one(val: Expr) -> Expr:
    xv_raw = el.tmp(cast(val, Float64), "ix")
    if period_v is not None:
      q = ops.prim("floor", (ops.prim("div", (xv_raw, period_v), Float64),), Float64)
      w = ops.prim("sub", (xv_raw, ops.prim("mul", (q, period_v), Float64)), Float64)
      w = ops.select(ops.prim("ge", (w, period_v), Bool), Const(0.0, Float64), w)
      w = ops.select(ops.prim("lt", (w, Const(0.0, Float64)), Bool), ops.prim("add", (w, period_v), Float64), w)
      xv = el.tmp(ops.select(ops.prim("isnan", (xv_raw,), Bool), xv_raw, w), "ixw")
    else:
      xv = xv_raw
    pos = cast(index_lib._searchsorted_scalar(el, xp_arr, xv, right=True), I)
    i1 = el.tmp(ops.imin(ops.imax(pos, ONE), ops.imax(isub(n, ONE), ZERO)), "ii1")
    i0 = el.tmp(ops.imax(isub(i1, ONE), ZERO), "ii0")
    x0 = el.tmp(el.elem(xp_arr, (i0,)), "ix0")
    x1 = el.tmp(el.elem(xp_arr, (i1,)), "ix1")
    y0 = el.tmp(el.elem(fp_arr, (i0,)), "iy0")
    y1 = el.tmp(el.elem(fp_arr, (i1,)), "iy1")
    dx = el.tmp(ops.prim("sub", (x1, x0), Float64), "idx")
    safe_dx = ops.select(ops.prim("eq", (dx, Const(0.0, Float64)), Bool), Const(1.0, Float64), dx)
    t = ops.prim("div", (ops.prim("sub", (xv, x0), Float64), safe_dx), Float64)
    lin = ops.prim("add", (y0, ops.prim("mul", (t, ops.prim("sub", (y1, y0), Float64)), Float64)), Float64)
    mid = ops.select(
      ops.prim("eq", (xv, x0), Bool), y0, ops.select(ops.prim("eq", (dx, Const(0.0, Float64)), Bool), y1, lin)
    )
    res = ops.select(ops.prim("lt", (xv, x_first), Bool), left_v, mid)
    res = ops.select(ops.prim("gt", (xv, x_last), Bool), right_v, res)
    res = ops.select(ops.prim("eq", (xv, x_last), Bool), f_last, res)
    return ops.select(ops.prim("isnan", (xv,), Bool), xv, res)

  if isinstance(x, Expr) or (isinstance(x, ArrayVal) and x.rank == 0):
    return el.tmp(_one(el.as_scalar(x, "x")), "interp")
  x_arr = _use(el, _arr(el, x, "x"))
  roots = el.union_roots(el.union_roots(el.get_roots(xp_arr), el.get_roots(fp_arr)), el.get_roots(x_arr))
  return el.delayed(Float64, x_arr.shape, lambda idx: _one(el.elem(x_arr, idx)), roots=roots, cost=CHEAP_COST + 1)


@register(np.isin)
def isin(el, element, test_elements, assume_unique=False, invert=False, kind=None):
  """Test whether each element of `element` is also present in `test_elements`."""
  _ = assume_unique
  if kind is not None:
    k = el.require_static(kind, "isin() kind")
    if k not in ("sort", "table"):
      raise el.error(StaticValueError, f"isin() kind must be None, 'sort', or 'table', got {k!r}")
  inv = invert if isinstance(invert, bool) else el.static_bool(invert, "invert")
  from . import index_lib

  el_arr = _use(el, _arr(el, element, "element"))
  test_arr = _arr(el, test_elements, "test_elements")
  test_sorted = index_lib._sort_1d(el, el.flat_view(test_arr) if test_arr.rank != 1 else test_arr)
  m = test_sorted.shape[0]
  el.consume(test_sorted)

  def _hit(idx):
    v = el.tmp(el.elem(el_arr, idx), "iv")
    pos = el.tmp(cast(index_lib._searchsorted_scalar(el, test_sorted, v, right=False), I), "ipos")
    in_b = cmp("lt", pos, m)
    hit_v = Var("ihit", Bool)
    el.mutables.add(hit_v.uid)
    el.emit(Assign(hit_v, Const(False, Bool)))
    tblk: list = []
    with el.in_block(tblk):
      eq = el.apply_ufunc(UF["eq"], [el.elem(test_sorted, (pos,)), v])
      el.emit(Assign(hit_v, eq))
    el.emit(If(in_b, tblk, []))
    return ops.lnot(hit_v) if inv else hit_v

  return el.delayed(
    Bool,
    el_arr.shape,
    _hit,
    roots=el.union_roots(el.get_roots(el_arr), el.get_roots(test_sorted)),
    cost=CHEAP_COST + 1,
  )


def _select_seq(el, v, what: str) -> list | None:
  seq = _seq_items(v)
  if seq is not None:
    return seq
  if isinstance(v, ArrayVal) and v.rank >= 1 and isinstance(v.shape[0], Const):
    return [el.getitem(v, Const(k, I)) for k in range(v.shape[0].value)]
  return None


@register(np.select)
def select_(el, condlist, choicelist, default=0):
  """Return an array drawn from elements in `choicelist` depending on conditions."""
  conds = _select_seq(el, condlist, "condlist")
  choices = _select_seq(el, choicelist, "choicelist")
  if conds is None or choices is None:
    # Support dynamic leading-axis arrays for condlist and choicelist
    if (
      isinstance(condlist, ArrayVal)
      and isinstance(choicelist, ArrayVal)
      and condlist.rank >= 1
      and choicelist.rank >= 1
    ):
      from ..syntax.ir import ForRange, ReleaseScope

      c_arr = _use(el, el.cast_array(condlist, Bool))
      v_arr = _arr(el, choicelist, "choicelist")
      def_arr = _arr(el, default, "default")
      out_elt = join(v_arr.elt, def_arr.elt).strong
      v_arr = _use(el, el.cast_array(v_arr, out_elt))
      def_arr = _use(el, el.cast_array(def_arr, out_elt))
      m = c_arr.shape[0]
      el.check(cmp("eq", m, v_arr.shape[0]), "ValueError", "list of cases must be same length as list of conditions")
      el.check(cmp("gt", m, ZERO), "ValueError", "select with an empty condition list is not possible")
      out_shape = el.broadcast_shapes([c_arr.shape[1:], v_arr.shape[1:], def_arr.shape], "select")
      bc = _use(el, el.broadcast_to(c_arr, (m,) + out_shape))
      bv = _use(el, el.broadcast_to(v_arr, (m,) + out_shape))
      bd = _use(el, el.broadcast_to(def_arr, out_shape))

      def _at_dyn(idx):
        acc = Var("sacc", out_elt)
        el.mutables.add(acc.uid)
        el.emit(Assign(acc, el.elem(bd, idx)))
        j = Var("sj", I)
        sc = Scope("loop")
        blk: list = []
        with el.in_block(blk, sc, loop=True):
          k = isub(isub(m, ONE), j)
          el.emit(Assign(acc, ops.select(el.elem(bc, (k,) + idx), el.elem(bv, (k,) + idx), acc)))
          el.emit(ReleaseScope(sc))
        el.emit(ForRange(j, ZERO, m, ONE, blk, sc))
        return acc

      return el.delayed(
        out_elt,
        out_shape,
        _at_dyn,
        roots=el.union_roots(el.union_roots(el.get_roots(bc), el.get_roots(bv)), el.get_roots(bd)),
        cost=CHEAP_COST + 1,
      )
    raise el.error(TypeInferenceError, "select() expects tuple, list, or array sequences for condlist and choicelist")
  if len(conds) != len(choices):
    raise el.error(StaticValueError, "list of cases must be same length as list of conditions")
  if not conds:
    raise el.error(StaticValueError, "select with an empty condition list is not possible")

  cond_arrs = [el.cast_array(_arr(el, c, "condition"), Bool) for c in conds]
  choice_arrs = [_arr(el, v, "choice") for v in choices]
  def_arr = _arr(el, default, "default")
  out_elt = def_arr.elt
  for v in choice_arrs:
    out_elt = join(out_elt, v.elt).strong
  raw_all = cond_arrs + [el.cast_array(v, out_elt) for v in choice_arrs] + [el.cast_array(def_arr, out_elt)]
  out_shape = el.broadcast_shapes([a.shape for a in raw_all], "select")
  all_arrs = [el.broadcast_to(a, out_shape) for a in raw_all]
  k = len(conds)
  b_conds = [_use(el, a) for a in all_arrs[:k]]
  b_choices = [_use(el, a) for a in all_arrs[k : 2 * k]]
  b_def = _use(el, all_arrs[2 * k])
  roots = el.get_roots(b_def)
  for a in b_conds + b_choices:
    roots = el.union_roots(roots, el.get_roots(a))

  def _at(idx):
    acc = el.elem(b_def, idx)
    for c_a, v_a in zip(reversed(b_conds), reversed(b_choices)):
      acc = ops.select(el.elem(c_a, idx), el.elem(v_a, idx), acc)
    return acc

  return el.delayed(out_elt, b_def.shape, _at, roots=roots, cost=2 * k + 1)


@register(np.meshgrid)
def meshgrid(el, *xi, copy=True, sparse=False, indexing="xy"):
  """Return coordinate matrices from coordinate vectors."""
  idx_mode = el.require_static(indexing, "meshgrid() indexing")
  if idx_mode not in ("xy", "ij"):
    raise el.error(StaticValueError, f"Valid values for `indexing` are 'xy' and 'ij', got {idx_mode!r}")
  do_copy = copy if isinstance(copy, bool) else el.static_bool(copy, "copy")
  do_sparse = sparse if isinstance(sparse, bool) else el.static_bool(sparse, "sparse")
  n = len(xi)
  if n == 0:
    return ()
  arrs = [el.flat_view(_arr(el, x, "meshgrid")) for x in xi]
  axes = list(range(n))
  if idx_mode == "xy" and n >= 2:
    axes[0], axes[1] = 1, 0
  full_shape: list[Expr] = [ONE] * n
  for k, a in enumerate(arrs):
    full_shape[axes[k]] = a.shape[0]
  target_shape = tuple(full_shape)
  outs = []
  for k, a in enumerate(arrs):
    ax = axes[k]
    missing = [j for j in range(n) if j != ax]
    view = el.expand_dims(a, missing) if missing else a
    if not do_sparse:
      view = el.broadcast_to(view, target_shape)
    if do_copy:
      view = el.materialize(view, "mg")
    outs.append(view)
  return tuple(outs)


@register(np.logspace)
def logspace(el, start, stop, num=50, endpoint=True, base=10.0, dtype=None, axis=0):
  """Return numbers spaced evenly on a log scale."""
  ax = el.static_int(axis, "logspace() axis")
  if ax != 0:
    raise el.error(UnsupportedError, "logspace() with axis != 0 is not supported")
  from . import pure

  y = pure.linspace.__parakeet_impl__(el, start, stop, num, endpoint)
  b = el.as_scalar(base, "base") if not isinstance(base, ArrayVal) else base
  res = el.apply_ufunc(UF["pow"], [b, y])
  if dtype is not None:
    res = el.cast_array(res, el.as_dtype(dtype))
  return res


_TRAP_TARGETS = tuple(fn for fn in (getattr(np, "trapezoid", None), getattr(np, "trapz", None)) if fn is not None)


@register(*_TRAP_TARGETS)
def trapezoid(el, y, x=None, dx=1.0, axis=-1):
  """Integrate along the given axis using the composite trapezoidal rule."""
  y = _arr(el, y, "trapezoid")
  if y.rank == 0:
    raise el.error(TypeInferenceError, "trapezoid() requires an array of at least 1 dimension")
  k = norm_axis(el, axis, y.rank)
  out_elt = _float_type(y.elt)
  if x is not None:
    x_arr = _arr(el, x, "x")
    out_elt = join(out_elt, _float_type(x_arr.elt)).strong
  elif isinstance(dx, ArrayVal):
    out_elt = join(out_elt, _float_type(dx.elt)).strong
  elif isinstance(dx, Expr) and not dx.type.weak:
    out_elt = join(out_elt, _float_type(dx.type)).strong

  y_f = el.cast_array(y, out_elt)
  hi = el.getitem(y_f, tuple(slice(ONE, None) if d == k else slice(None) for d in range(y_f.rank)))
  lo = el.getitem(y_f, tuple(slice(None, Const(-1, I)) if d == k else slice(None) for d in range(y_f.rank)))
  half = Const(0.5, out_elt)
  if x is None:
    dx_s = el.as_scalar(dx, "dx")
    scale = el.tmp(ops.prim("mul", (cast(dx_s, out_elt), half), out_elt), "hdx")
    terms = el.apply_ufunc(UF["mul"], [el.apply_ufunc(UF["add"], [hi, lo]), scale])
  else:
    x_f = el.cast_array(_arr(el, x, "x"), out_elt)
    if x_f.rank == 1:
      if not el.dim_equal(x_f.shape[0], y_f.shape[k]):
        el.check(
          cmp("eq", x_f.shape[0], y_f.shape[k]),
          "ValueError",
          "trapezoid() x length ({0}) must match y axis length ({1})",
          x_f.shape[0],
          y_f.shape[k],
        )
      d_1d = diff(el, x_f, n=1, axis=0)
      missing = [d for d in range(y_f.rank) if d != k]
      d_arr = el.expand_dims(d_1d, missing) if missing else d_1d
    elif x_f.rank == y_f.rank:
      d_arr = diff(el, x_f, n=1, axis=k)
    else:
      raise el.error(
        StaticValueError,
        f"trapezoid() x must be 1-d or match y ndim ({y_f.rank}), got {x_f.rank}-d",
      )
    terms = el.apply_ufunc(UF["mul"], [el.apply_ufunc(UF["mul"], [el.apply_ufunc(UF["add"], [hi, lo]), d_arr]), half])
  return sum_(el, terms, axis=k)


@register(np.gradient)
def gradient(el, f, *varargs, axis=None, edge_order=1):
  """Return the numerical gradient of an N-dimensional array."""
  f = _arr(el, f, "gradient")
  if f.rank == 0:
    raise el.error(TypeInferenceError, "gradient() requires an array of at least 1 dimension")
  eo = el.static_int(edge_order, "edge_order") if not isinstance(edge_order, int) else edge_order
  if eo not in (1, 2):
    raise el.error(StaticValueError, f"edge_order must be 1 or 2, got {eo}")

  if axis is None:
    axes = tuple(range(f.rank))
  elif isinstance(axis, (tuple, list)):
    axes = tuple(norm_axis(el, a, f.rank) for a in axis)
    if len(set(axes)) != len(axes):
      raise el.error(StaticValueError, "duplicate value in 'gradient' axis")
  else:
    axes = (norm_axis(el, axis, f.rank),)

  if len(varargs) == 0:
    spacings: list = [Const(1.0, Float64)] * len(axes)
  elif len(varargs) == 1:
    spacings = [varargs[0]] * len(axes)
  elif len(varargs) == len(axes):
    spacings = list(varargs)
  else:
    raise el.error(
      TypeInferenceError,
      f"Invalid number of arguments for gradient(): expected 0, 1, or {len(axes)}, got {len(varargs)}",
    )

  f_concrete = _use(el, f)
  base_elt = _float_type(f_concrete.elt)
  results: list[ArrayVal] = []

  for ax, sp in zip(axes, spacings, strict=True):
    n = f_concrete.shape[ax]
    el.check(
      cmp("ge", n, Const(eo + 1, I)),
      "ValueError",
      f"Shape of array too small to calculate a numerical gradient, at least {eo + 1} elements are required (got {{0}})",
      n,
    )
    sp_arr = sp if isinstance(sp, ArrayVal) else None
    if sp_arr is not None and sp_arr.rank == 0:
      sp = el.as_scalar(sp_arr)
      sp_arr = None

    if sp_arr is not None:
      if sp_arr.rank != 1:
        raise el.error(StaticValueError, f"gradient() coordinate array must be 1-d, got {sp_arr.rank}-d")
      if not el.dim_equal(sp_arr.shape[0], n):
        el.check(
          cmp("eq", sp_arr.shape[0], n),
          "ValueError",
          "Shape of coordinate array ({0}) must match gradient axis length ({1})",
          sp_arr.shape[0],
          n,
        )
      calc_elt = join(base_elt, _float_type(sp_arr.elt)).strong
      x_c = _use(el, el.cast_array(sp_arr, calc_elt))
      f_c = el.cast_array(f_concrete, calc_elt)
      last = el.tmp(isub(n, ONE), "last")

      def _at_nonuniform(idx, _ax=ax, _f=f_c, _x=x_c, _last=last, _eo=eo, _elt=calc_elt, _out_elt=base_elt):
        i = idx[_ax]
        im1 = ops.imax(isub(i, ONE), ZERO)
        ip1 = ops.imin(iadd(i, ONE), _last)
        idx_m1 = idx[:_ax] + (im1,) + idx[_ax + 1 :]
        idx_p1 = idx[:_ax] + (ip1,) + idx[_ax + 1 :]
        f_cur = el.elem(_f, idx)
        f_m1 = el.elem(_f, idx_m1)
        f_p1 = el.elem(_f, idx_p1)
        x_cur = el.elem(_x, (i,))
        x_m1 = el.elem(_x, (im1,))
        x_p1 = el.elem(_x, (ip1,))
        hs = ops.prim("sub", (x_cur, x_m1), _elt)
        hd = ops.prim("sub", (x_p1, x_cur), _elt)
        hs2 = ops.prim("mul", (hs, hs), _elt)
        hd2 = ops.prim("mul", (hd, hd), _elt)
        h_sum = ops.prim("add", (hs, hd), _elt)
        # Guard denominator at boundaries (where hs or hd is 0) so select never divides by 0
        denom_int = ops.select(
          ops.land(cmp("gt", i, ZERO), cmp("lt", i, _last)),
          ops.prim("mul", (ops.prim("mul", (hs, hd), _elt), h_sum), _elt),
          Const(1.0, _elt),
        )
        num_int = ops.prim(
          "sub",
          (
            ops.prim(
              "add",
              (
                ops.prim("mul", (hs2, f_p1), _elt),
                ops.prim("mul", (ops.prim("sub", (hd2, hs2), _elt), f_cur), _elt),
              ),
              _elt,
            ),
            ops.prim("mul", (hd2, f_m1), _elt),
          ),
          _elt,
        )
        mid_val = ops.prim("div", (num_int, denom_int), _elt)

        if _eo == 1:
          lo_val = ops.prim(
            "div",
            (
              ops.prim(
                "sub",
                (el.elem(_f, idx[:_ax] + (ONE,) + idx[_ax + 1 :]), el.elem(_f, idx[:_ax] + (ZERO,) + idx[_ax + 1 :])),
                _elt,
              ),
              ops.prim("sub", (el.elem(_x, (ONE,)), el.elem(_x, (ZERO,))), _elt),
            ),
            _elt,
          )
          lm1 = ops.imax(isub(_last, ONE), ZERO)
          hi_val = ops.prim(
            "div",
            (
              ops.prim(
                "sub",
                (el.elem(_f, idx[:_ax] + (_last,) + idx[_ax + 1 :]), el.elem(_f, idx[:_ax] + (lm1,) + idx[_ax + 1 :])),
                _elt,
              ),
              ops.prim("sub", (el.elem(_x, (_last,)), el.elem(_x, (lm1,))), _elt),
            ),
            _elt,
          )
        else:
          two = Const(2.0, _elt)
          i2 = ops.imin(Const(2, I), _last)
          dx1_lo = ops.prim("sub", (el.elem(_x, (ONE,)), el.elem(_x, (ZERO,))), _elt)
          dx2_lo = ops.prim("sub", (el.elem(_x, (i2,)), el.elem(_x, (ONE,))), _elt)
          s_lo = ops.prim("add", (dx1_lo, dx2_lo), _elt)
          a_lo = ops.prim(
            "div",
            (
              ops.prim("neg", (ops.prim("add", (ops.prim("mul", (two, dx1_lo), _elt), dx2_lo), _elt),), _elt),
              ops.prim("mul", (dx1_lo, s_lo), _elt),
            ),
            _elt,
          )
          b_lo = ops.prim("div", (s_lo, ops.prim("mul", (dx1_lo, dx2_lo), _elt)), _elt)
          c_lo = ops.prim("div", (ops.prim("neg", (dx1_lo,), _elt), ops.prim("mul", (dx2_lo, s_lo), _elt)), _elt)
          lo_val = ops.prim(
            "add",
            (
              ops.prim(
                "add",
                (
                  ops.prim("mul", (a_lo, el.elem(_f, idx[:_ax] + (ZERO,) + idx[_ax + 1 :])), _elt),
                  ops.prim("mul", (b_lo, el.elem(_f, idx[:_ax] + (ONE,) + idx[_ax + 1 :])), _elt),
                ),
                _elt,
              ),
              ops.prim("mul", (c_lo, el.elem(_f, idx[:_ax] + (i2,) + idx[_ax + 1 :])), _elt),
            ),
            _elt,
          )

          lm1 = ops.imax(isub(_last, ONE), ZERO)
          lm2 = ops.imax(isub(_last, Const(2, I)), ZERO)
          dx1_hi = ops.prim("sub", (el.elem(_x, (lm1,)), el.elem(_x, (lm2,))), _elt)
          dx2_hi = ops.prim("sub", (el.elem(_x, (_last,)), el.elem(_x, (lm1,))), _elt)
          s_hi = ops.prim("add", (dx1_hi, dx2_hi), _elt)
          a_hi = ops.prim("div", (dx2_hi, ops.prim("mul", (dx1_hi, s_hi), _elt)), _elt)
          b_hi = ops.prim("div", (ops.prim("neg", (s_hi,), _elt), ops.prim("mul", (dx1_hi, dx2_hi), _elt)), _elt)
          c_hi = ops.prim(
            "div",
            (
              ops.prim("add", (dx1_hi, ops.prim("mul", (two, dx2_hi), _elt)), _elt),
              ops.prim("mul", (dx2_hi, s_hi), _elt),
            ),
            _elt,
          )
          hi_val = ops.prim(
            "add",
            (
              ops.prim(
                "add",
                (
                  ops.prim("mul", (a_hi, el.elem(_f, idx[:_ax] + (lm2,) + idx[_ax + 1 :])), _elt),
                  ops.prim("mul", (b_hi, el.elem(_f, idx[:_ax] + (lm1,) + idx[_ax + 1 :])), _elt),
                ),
                _elt,
              ),
              ops.prim("mul", (c_hi, el.elem(_f, idx[:_ax] + (_last,) + idx[_ax + 1 :])), _elt),
            ),
            _elt,
          )
        res = ops.select(cmp("eq", i, ZERO), lo_val, ops.select(cmp("eq", i, _last), hi_val, mid_val))
        return cast(res, _out_elt)

      results.append(el.materialize(el.delayed(base_elt, f_concrete.shape, _at_nonuniform, cost=12), "grad"))
    else:
      sp_s = el.as_scalar(sp, "dx")
      calc_elt = base_elt if sp_s.type.weak else join(base_elt, _float_type(sp_s.type)).strong
      dx_v = el.tmp(cast(sp_s, calc_elt), "dx")
      inv_dx = el.tmp(ops.prim("div", (Const(1.0, calc_elt), dx_v), calc_elt), "idx")
      inv_2dx = el.tmp(ops.prim("mul", (Const(0.5, calc_elt), inv_dx), calc_elt), "i2dx")
      f_c = el.cast_array(f_concrete, calc_elt)
      last = el.tmp(isub(n, ONE), "last")

      def _at_uniform(
        idx, _ax=ax, _f=f_c, _last=last, _inv=inv_dx, _inv2=inv_2dx, _eo=eo, _elt=calc_elt, _out_elt=base_elt
      ):
        i = idx[_ax]
        im1 = ops.imax(isub(i, ONE), ZERO)
        ip1 = ops.imin(iadd(i, ONE), _last)
        f_m1 = el.elem(_f, idx[:_ax] + (im1,) + idx[_ax + 1 :])
        f_p1 = el.elem(_f, idx[:_ax] + (ip1,) + idx[_ax + 1 :])
        mid_val = ops.prim("mul", (ops.prim("sub", (f_p1, f_m1), _elt), _inv2), _elt)
        if _eo == 1:
          f_cur = el.elem(_f, idx)
          lo_val = ops.prim("mul", (ops.prim("sub", (f_p1, f_cur), _elt), _inv), _elt)
          hi_val = ops.prim("mul", (ops.prim("sub", (f_cur, f_m1), _elt), _inv), _elt)
        else:
          f_cur = el.elem(_f, idx)
          ip2 = ops.imin(iadd(i, Const(2, I)), _last)
          im2 = ops.imax(isub(i, Const(2, I)), ZERO)
          f_p2 = el.elem(_f, idx[:_ax] + (ip2,) + idx[_ax + 1 :])
          f_m2 = el.elem(_f, idx[:_ax] + (im2,) + idx[_ax + 1 :])
          lo_num = ops.prim(
            "sub",
            (
              ops.prim(
                "add",
                (ops.prim("mul", (Const(-1.5, _elt), f_cur), _elt), ops.prim("mul", (Const(2.0, _elt), f_p1), _elt)),
                _elt,
              ),
              ops.prim("mul", (Const(0.5, _elt), f_p2), _elt),
            ),
            _elt,
          )
          hi_num = ops.prim(
            "add",
            (
              ops.prim(
                "sub",
                (ops.prim("mul", (Const(0.5, _elt), f_m2), _elt), ops.prim("mul", (Const(2.0, _elt), f_m1), _elt)),
                _elt,
              ),
              ops.prim("mul", (Const(1.5, _elt), f_cur), _elt),
            ),
            _elt,
          )
          lo_val = ops.prim("mul", (lo_num, _inv), _elt)
          hi_val = ops.prim("mul", (hi_num, _inv), _elt)
        res = ops.select(cmp("eq", i, ZERO), lo_val, ops.select(cmp("eq", i, _last), hi_val, mid_val))
        return cast(res, _out_elt)

      results.append(el.materialize(el.delayed(base_elt, f_concrete.shape, _at_uniform, cost=6), "grad"))

  return results[0] if len(results) == 1 else tuple(results)


@register(np.cov)
def cov(el, m, y=None, rowvar=True, bias=False, ddof=None, fweights=None, aweights=None, dtype=None):
  """Estimate a covariance matrix, given data and optional frequency/analytic weights."""
  rowvar_b = rowvar if isinstance(rowvar, bool) else el.static_bool(rowvar, "rowvar")
  bias_b = bias if isinstance(bias, bool) else el.static_bool(bias, "bias")
  if ddof is not None:
    ddof_e = el.as_index(ddof, "ddof")
  else:
    ddof_e = ZERO if bias_b else ONE

  out_elt = Float64 if dtype is None else _float_type(el.as_dtype(dtype))
  X = el.cast_array(_arr(el, m, "m"), out_elt)
  if X.rank > 2:
    raise el.error(StaticValueError, f"m has more than 2 dimensions ({X.rank})")
  single_1d = X.rank <= 1 and y is None
  if X.rank == 0:
    X = el.reshape(X, (ONE, ONE), checked=True)
  elif X.rank == 1:
    X = el.reshape(X, (ONE, X.shape[0]), checked=True)
  elif not rowvar_b:
    X = el.transpose(X)

  if y is not None:
    Y = el.cast_array(_arr(el, y, "y"), out_elt)
    if Y.rank > 2:
      raise el.error(StaticValueError, f"y has more than 2 dimensions ({Y.rank})")
    if Y.rank == 0:
      Y = el.reshape(Y, (ONE, ONE), checked=True)
    elif Y.rank == 1:
      Y = el.reshape(Y, (ONE, Y.shape[0]), checked=True)
    elif not rowvar_b:
      Y = el.transpose(Y)
    X = concatenate(el, (X, Y), axis=0)

  n_obs = X.shape[1]
  w: ArrayVal | None = None
  w_sum: Expr | None = None
  if fweights is not None:
    fw = el.cast_array(_arr(el, fweights, "fweights"), out_elt)
    if fw.rank != 1:
      raise el.error(StaticValueError, "cannot handle multidimensional fweights")
    if not el.dim_equal(fw.shape[0], n_obs):
      el.check(cmp("eq", fw.shape[0], n_obs), "ValueError", "incompatible numbers of samples and fweights")
    w = fw
  if aweights is not None:
    aw = el.cast_array(_arr(el, aweights, "aweights"), out_elt)
    if aw.rank != 1:
      raise el.error(StaticValueError, "cannot handle multidimensional aweights")
    if not el.dim_equal(aw.shape[0], n_obs):
      el.check(cmp("eq", aw.shape[0], n_obs), "ValueError", "incompatible numbers of samples and aweights")
    w = aw if w is None else el.apply_ufunc(UF["mul"], [w, aw])

  if w is None:
    avg = mean(el, X, axis=1, keepdims=True)
    Xc = el.as_concrete(el.apply_ufunc(UF["sub"], [X, avg]))
    fact = ops.prim("sub", (cast(n_obs, out_elt), cast(ddof_e, out_elt)), out_elt)
    c = matmul(el, Xc, el.transpose(Xc))
  else:
    w = el.as_concrete(w)
    w_sum = el.as_scalar(sum_(el, w))
    w_row = el.expand_dims(w, [0])
    avg = el.apply_ufunc(UF["div"], [sum_(el, el.apply_ufunc(UF["mul"], [X, w_row]), axis=1, keepdims=True), w_sum])
    Xc = el.as_concrete(el.apply_ufunc(UF["sub"], [X, avg]))
    if aweights is None:
      fact = ops.prim("sub", (w_sum, cast(ddof_e, out_elt)), out_elt)
    else:
      aw_f = el.cast_array(_arr(el, aweights, "aweights"), out_elt)
      w_sq_sum = el.as_scalar(sum_(el, el.apply_ufunc(UF["mul"], [w, aw_f])))
      ddof_f = cast(ddof_e, out_elt)
      fact = ops.prim(
        "sub", (w_sum, ops.prim("div", (ops.prim("mul", (ddof_f, w_sq_sum), out_elt), w_sum), out_elt)), out_elt
      )
    Xw = el.as_concrete(el.apply_ufunc(UF["mul"], [Xc, w_row]))
    c = matmul(el, Xw, el.transpose(Xc))

  c_out = el.apply_ufunc(UF["div"], [c, fact])
  if single_1d:
    return el.reshape(el.as_concrete(c_out), (), checked=True)
  return c_out


@register(np.corrcoef)
def corrcoef(el, x, y=None, rowvar=True, dtype=None):
  """Return Pearson product-moment correlation coefficients."""
  c = cov(el, x, y=y, rowvar=rowvar, dtype=dtype)
  if c.rank == 0:
    return el.apply_ufunc(UF["div"], [c, c])
  c = el.as_concrete(c)
  d = el.apply_ufunc(UF["sqrt"], [diag(el, c)])
  r = el.apply_ufunc(UF["div"], [c, el.expand_dims(d, [1])])
  r = el.apply_ufunc(UF["div"], [r, el.expand_dims(d, [0])])
  return clip(el, r, Const(-1.0, c.elt), Const(1.0, c.elt))


_ = (Float32, Store, build_map)
