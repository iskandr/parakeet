"""Source-independent, statically shaped array programs with native and StableHLO lowering."""

from __future__ import annotations

import math
import operator
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import api
from .lib.adverbs import LibFunction
from .ndtypes import Bool, from_dtype
from .syntax import ir, ops
from .syntax.values import ArrayVal

_DTYPES = {np.dtype(t) for t in (np.bool_, np.int32, np.int64, np.float16, np.float32, np.float64)}
try:
  import ml_dtypes as _ml_dtypes
except ImportError:
  _ml_dtypes = None
else:
  _DTYPES.add(np.dtype(_ml_dtypes.bfloat16))


def _is_bfloat16(dtype: np.dtype) -> bool:
  return dtype.name == "bfloat16"


def _is_float(dtype: np.dtype) -> bool:
  return dtype.kind == "f" or _is_bfloat16(dtype)


def _is_bool(dtype: np.dtype) -> bool:
  return dtype.kind == "b"


def _is_int(dtype: np.dtype) -> bool:
  return dtype.kind in "iu"


def _shape(dims):
  shape = tuple(operator.index(x) for x in dims)
  if any(n < 0 for n in shape):
    raise ValueError("tensor extents must be nonnegative")
  return shape


def _norm_axis(axis, rank: int) -> int:
  ax = operator.index(axis)
  if ax < 0:
    ax += rank
  if ax < 0 or ax >= rank:
    raise ValueError(f"axis {axis} out of bounds for tensor of rank {rank}")
  return ax


@dataclass(frozen=True)
class TensorSpec:
  """Shape and element type of an input or result."""

  shape: tuple
  dtype: np.dtype = np.dtype(np.float32)

  def __post_init__(self):
    object.__setattr__(self, "shape", _shape(self.shape))
    object.__setattr__(self, "dtype", np.dtype(self.dtype))
    if self.dtype not in _DTYPES:
      raise TypeError(f"unsupported array-program dtype {self.dtype}")


@dataclass(frozen=True, eq=False)
class TensorExpr:
  spec: TensorSpec
  op: str
  inputs: tuple = ()
  params: tuple = ()

  @property
  def shape(self):
    return self.spec.shape

  @property
  def dtype(self):
    return self.spec.dtype

  def __bool__(self):
    raise TypeError("a staged tensor predicate requires select or cond")

  def __array__(self, dtype=None, copy=None):
    raise TypeError("use array-program operations on a staged tensor")

  def _coerce(self, other):
    if isinstance(other, TensorExpr):
      if other.dtype != self.dtype:
        raise TypeError("binary array-program operands require the same dtype")
      return other
    if np.ndim(other) != 0:
      raise TypeError("expected a scalar compatible with the tensor dtype")
    if _is_bfloat16(self.dtype):
      if isinstance(other, bool) or not (
        isinstance(other, (int, float)) or (isinstance(other, np.generic) and _is_bfloat16(other.dtype))
      ):
        raise TypeError("expected a scalar compatible with the tensor dtype")
    elif not np.can_cast(np.result_type(self.dtype, other), self.dtype, casting="safe"):
      raise TypeError("expected a scalar compatible with the tensor dtype")
    scalar = self.dtype.type(other)
    return TensorExpr(TensorSpec((), self.dtype), "constant", params=(scalar,))

  def _binary(self, name, other, reverse=False):
    rhs = self._coerce(other)
    compare = name in ("less", "greater", "equal", "not_equal", "less_equal", "greater_equal")
    if not compare and (_is_bool(self.dtype) or (name == "divide" and not _is_float(self.dtype))):
      raise TypeError(f"{name} does not support {self.dtype}")
    spec = TensorSpec(np.broadcast_shapes(self.shape, rhs.shape), np.bool_ if compare else self.dtype)
    args = (rhs, self) if reverse else (self, rhs)
    return TensorExpr(spec, name, args)

  def __add__(self, other):
    return self._binary("add", other)

  __radd__ = __add__

  def __sub__(self, other):
    return self._binary("subtract", other)

  def __rsub__(self, other):
    return self._binary("subtract", other, reverse=True)

  def __mul__(self, other):
    return self._binary("multiply", other)

  __rmul__ = __mul__

  def __truediv__(self, other):
    return self._binary("divide", other)

  def __rtruediv__(self, other):
    return self._binary("divide", other, reverse=True)

  def __neg__(self):
    if _is_bool(self.dtype):
      raise TypeError(f"negative does not support {self.dtype}")
    return TensorExpr(self.spec, "negative", (self,))

  def __lt__(self, other):
    return self._binary("less", other)

  def __gt__(self, other):
    return self._binary("greater", other)

  __hash__ = object.__hash__

  def __eq__(self, other):
    return self._binary("equal", other)

  def __ne__(self, other):
    return self._binary("not_equal", other)

  def __le__(self, other):
    return self._binary("less_equal", other)

  def __ge__(self, other):
    return self._binary("greater_equal", other)

  def __matmul__(self, other):
    rhs = self._coerce(other)
    a, b = self.shape, rhs.shape
    if not a or not b or a[-1] != b[-2 if len(b) > 1 else -1]:
      raise ValueError("incompatible contraction dimensions")
    if not _is_float(self.dtype):
      raise TypeError("array-program matmul requires floating-point operands")
    dims = np.broadcast_shapes(a[:-2], b[:-2]) + a[-2:-1] + (b[-1:] if len(b) > 1 else ())
    return TensorExpr(TensorSpec(dims, self.dtype), "matmul", (self, rhs))

  def _unary(self, name):
    if not _is_float(self.dtype):
      raise TypeError(f"{name} requires floating-point operands")
    return TensorExpr(self.spec, name, (self,))

  def astype(self, dtype):
    target = np.dtype(dtype)
    if target not in _DTYPES:
      raise TypeError(f"unsupported array-program dtype {target}")
    if target == self.dtype:
      return self
    return TensorExpr(TensorSpec(self.shape, target), "astype", (self,), (target,))

  def exp(self):
    return self._unary("exp")

  def log(self):
    return self._unary("log")

  def tanh(self):
    return self._unary("tanh")

  def sqrt(self):
    return self._unary("sqrt")

  def rsqrt(self):
    return self._unary("rsqrt")

  def sigmoid(self):
    if not _is_float(self.dtype):
      raise TypeError("sigmoid requires floating-point operands")
    return 1 / (1 + (-self).exp())

  def silu(self):
    if not _is_float(self.dtype):
      raise TypeError("silu requires floating-point operands")
    return self * self.sigmoid()

  def abs(self):
    if _is_bool(self.dtype):
      raise TypeError(f"abs does not support {self.dtype}")
    return TensorExpr(self.spec, "abs", (self,))

  __abs__ = abs

  def maximum(self, other):
    return self._binary("maximum", other)

  def minimum(self, other):
    return self._binary("minimum", other)

  def clip(self, lo=None, hi=None):
    if _is_bool(self.dtype):
      raise TypeError(f"clip does not support {self.dtype}")
    if lo is None and hi is None:
      return self
    if lo is None:
      return self.minimum(hi)
    if hi is None:
      return self.maximum(lo)
    lo_expr = self._coerce(lo)
    hi_expr = self._coerce(hi)
    dims = np.broadcast_shapes(self.shape, lo_expr.shape, hi_expr.shape)
    return TensorExpr(TensorSpec(dims, self.dtype), "clip", (self, lo_expr, hi_expr))

  def reshape(self, shape):
    shape = _shape(shape)
    if math.prod(shape) != math.prod(self.shape):
      raise ValueError("reshape must preserve the number of elements")
    return TensorExpr(TensorSpec(shape, self.dtype), "reshape", (self,), (shape,))

  def transpose(self, axes=None):
    rank = len(self.shape)
    axes = tuple(reversed(range(rank))) if axes is None else tuple(operator.index(i) for i in axes)
    if sorted(axes) != list(range(rank)):
      raise ValueError("transpose requires a permutation of the input axes")
    return TensorExpr(TensorSpec(tuple(self.shape[i] for i in axes), self.dtype), "transpose", (self,), (axes,))

  def broadcast_to(self, shape):
    shape = _shape(shape)
    if np.broadcast_shapes(self.shape, shape) != shape:
      raise ValueError("cannot broadcast to the requested shape")
    return TensorExpr(TensorSpec(shape, self.dtype), "broadcast_to", (self,), (shape,))

  def _reduce_axes(self, axis):
    rank = len(self.shape)
    axes = tuple(range(rank)) if axis is None else axis if isinstance(axis, tuple) else (axis,)
    indices = tuple(operator.index(i) for i in axes)
    axes = tuple(i + rank if i < 0 else i for i in indices)
    if len(set(axes)) != len(axes) or any(i < 0 or i >= rank for i in axes):
      raise ValueError("invalid reduction axes")
    return axes

  def sum(self, axis=None, keepdims=False):
    if _is_bool(self.dtype):
      raise TypeError("array-program sum requires numeric operands")
    axes = self._reduce_axes(axis)
    if not axes:
      return self
    dims = tuple(1 if i in axes else n for i, n in enumerate(self.shape) if keepdims or i not in axes)
    return TensorExpr(TensorSpec(dims, self.dtype), "sum", (self,), (axes, bool(keepdims)))

  def max(self, axis=None, keepdims=False):
    if _is_bool(self.dtype):
      raise TypeError("array-program max requires numeric operands")
    axes = self._reduce_axes(axis)
    if not axes:
      return self
    if any(self.shape[i] == 0 for i in axes):
      raise ValueError("cannot reduce max over an empty axis")
    dims = tuple(1 if i in axes else n for i, n in enumerate(self.shape) if keepdims or i not in axes)
    return TensorExpr(TensorSpec(dims, self.dtype), "max", (self,), (axes, bool(keepdims)))

  def min(self, axis=None, keepdims=False):
    if _is_bool(self.dtype):
      raise TypeError("array-program min requires numeric operands")
    axes = self._reduce_axes(axis)
    if not axes:
      return self
    if any(self.shape[i] == 0 for i in axes):
      raise ValueError("cannot reduce min over an empty axis")
    dims = tuple(1 if i in axes else n for i, n in enumerate(self.shape) if keepdims or i not in axes)
    return TensorExpr(TensorSpec(dims, self.dtype), "min", (self,), (axes, bool(keepdims)))

  def mean(self, axis=None, keepdims=False):
    if not _is_float(self.dtype):
      raise TypeError("array-program mean requires floating-point operands")
    axes = self._reduce_axes(axis)
    if not axes:
      return self
    if any(self.shape[i] == 0 for i in axes):
      raise ValueError("cannot reduce mean over an empty axis")
    dims = tuple(1 if i in axes else n for i, n in enumerate(self.shape) if keepdims or i not in axes)
    return TensorExpr(TensorSpec(dims, self.dtype), "mean", (self,), (axes, bool(keepdims)))

  def logsumexp(self, axis=None, keepdims=False):
    if not _is_float(self.dtype):
      raise TypeError("logsumexp requires floating-point operands")
    axes = self._reduce_axes(axis)
    if not axes:
      return self
    if any(self.shape[i] == 0 for i in axes):
      raise ValueError("cannot compute logsumexp over an empty axis")
    dims = tuple(1 if i in axes else n for i, n in enumerate(self.shape) if keepdims or i not in axes)
    if not dims:
      m = self.max(axis=axes, keepdims=False)
      return m + (self - m).exp().sum(axis=axes, keepdims=False).log()
    m = self.max(axis=axes, keepdims=True)
    shifted = (self - m).exp().sum(axis=axes, keepdims=keepdims).log()
    m_out = m if keepdims else m.reshape(dims)
    return m_out + shifted

  def softmax(self, axis=-1):
    if not _is_float(self.dtype):
      raise TypeError("softmax requires floating-point operands")
    axes = self._reduce_axes(axis)
    if not axes:
      raise ValueError("softmax requires at least one reduction axis")
    if any(self.shape[i] == 0 for i in axes):
      raise ValueError("cannot compute softmax over an empty axis")
    m = self.max(axis=axes, keepdims=True)
    e = (self - m).exp()
    return e / e.sum(axis=axes, keepdims=True)

  def select(self, yes, no):
    if not _is_bool(self.dtype) or not isinstance(yes, TensorExpr):
      raise TypeError("select requires a boolean condition and a tensor branch")
    no = yes._coerce(no)
    dims = np.broadcast_shapes(self.shape, yes.shape, no.shape)
    return TensorExpr(TensorSpec(dims, yes.dtype), "where", (self, yes, no))


def einsum(subscripts: str, *operands):
  """Einstein summation contraction over staged tensors with explicit or implicit subscripts."""
  if not isinstance(subscripts, str):
    raise TypeError("einsum expects a subscript string as its first argument")
  if not operands or not all(isinstance(x, TensorExpr) for x in operands):
    raise TypeError("einsum requires one or more staged tensor operands")
  dtype = operands[0].dtype
  if _is_bool(dtype):
    raise TypeError("einsum requires numeric operands")
  if any(x.dtype != dtype for x in operands[1:]):
    raise TypeError("einsum operands must share the same dtype")
  spec = subscripts.replace(" ", "")
  if "." in spec:
    raise ValueError("einsum ellipsis ('...') is not supported; name every dimension")
  lhs, arrow, rhs = spec.partition("->")
  terms = lhs.split(",")
  if len(terms) != len(operands):
    raise ValueError(f"einsum: {len(terms)} subscript groups for {len(operands)} operands")
  sizes: dict[str, int] = {}
  for term, op in zip(terms, operands, strict=True):
    if term and (not term.isascii() or not term.isalpha()):
      raise ValueError(f"einsum: invalid subscripts {term!r}")
    if len(set(term)) != len(term):
      raise ValueError(f"einsum: repeated subscript within one operand ({term!r}) is not supported")
    if len(term) != len(op.shape):
      raise ValueError(f"einsum: subscripts {term!r} do not match operand rank {len(op.shape)}")
    for ch, dim in zip(term, op.shape, strict=True):
      prev = sizes.get(ch)
      if prev is not None and prev != dim:
        raise ValueError(f"einsum: dimension mismatch for axis {ch!r}: {prev} vs {dim}")
      sizes[ch] = dim
  letters = "".join(terms)
  if not arrow:
    counts = Counter(letters)
    rhs = "".join(sorted(ch for ch, c in counts.items() if c == 1))
  if rhs and (not rhs.isascii() or not rhs.isalpha()):
    raise ValueError(f"einsum: invalid output subscripts {rhs!r}")
  if len(set(rhs)) != len(rhs) or not set(rhs) <= set(sizes):
    raise ValueError(f"einsum: invalid output subscripts {rhs!r}")
  out_shape = tuple(sizes[ch] for ch in rhs)
  normalized = f"{lhs}->{rhs}"
  return TensorExpr(TensorSpec(out_shape, dtype), "einsum", tuple(operands), (normalized,))


def gather(params, indices, axis=0):
  """Gather slices from ``params`` along ``axis`` using integer ``indices``."""
  if not isinstance(params, TensorExpr) or not isinstance(indices, TensorExpr):
    raise TypeError("gather expects staged tensor params and indices")
  if not params.shape:
    raise ValueError("gather requires params with rank >= 1")
  if not _is_int(indices.dtype):
    raise TypeError(f"gather indices must be integer, got {indices.dtype}")
  ax = _norm_axis(axis, len(params.shape))
  out_shape = params.shape[:ax] + indices.shape + params.shape[ax + 1 :]
  return TensorExpr(TensorSpec(out_shape, params.dtype), "gather", (params, indices), (ax,))


def scatter_add(shape, indices, updates, axis=0):
  """Deterministic scatter-add into a zero-initialized tensor of ``shape`` along ``axis``."""
  out_shape = _shape(shape)
  if not out_shape:
    raise ValueError("scatter_add requires target shape with rank >= 1")
  if not isinstance(indices, TensorExpr) or not isinstance(updates, TensorExpr):
    raise TypeError("scatter_add expects staged tensor indices and updates")
  if not _is_int(indices.dtype):
    raise TypeError(f"scatter_add indices must be integer, got {indices.dtype}")
  if _is_bool(updates.dtype):
    raise TypeError("scatter_add requires numeric updates")
  ax = _norm_axis(axis, len(out_shape))
  expected_updates = out_shape[:ax] + indices.shape + out_shape[ax + 1 :]
  if updates.shape != expected_updates:
    raise ValueError(f"scatter_add updates shape {updates.shape} does not match expected {expected_updates}")
  return TensorExpr(TensorSpec(out_shape, updates.dtype), "scatter_add", (indices, updates), (out_shape, ax))


def _iterate(count, carry, body, invariant):
  for i in range(count):
    carry = body(np.int32(i), carry, *invariant)
  return carry


def for_loop(count, body, initial, *invariants):
  """Apply a shape-preserving state transition; the body receives (index, state, *invariants)."""
  if not isinstance(initial, TensorExpr) or not all(isinstance(x, TensorExpr) for x in invariants):
    raise TypeError("loop state and invariants must be staged tensors")
  if not isinstance(count, TensorExpr):
    n = operator.index(count)
    if n < 0 or n > np.iinfo(np.int32).max:
      raise ValueError("static loop bound is outside the nonnegative int32 range")
    count = TensorExpr(TensorSpec((), np.int32), "constant", params=(np.int32(n),))
  if count.spec != TensorSpec((), np.int32):
    raise TypeError("dynamic loop bound must be a scalar int32 tensor")
  transition = ArrayProgram(body, (count.spec, initial.spec, *(x.spec for x in invariants)))
  if not isinstance(transition.output, TensorExpr) or transition.output.spec != initial.spec:
    raise TypeError("loop body must preserve the state shape and dtype")
  return TensorExpr(initial.spec, "for_loop", (count, initial, *invariants), (transition,))


def cond(pred, true_fn, false_fn, operand):
  """Statically typed conditional: evaluates ``true_fn(operand)`` or ``false_fn(operand)``."""
  if isinstance(pred, (bool, np.bool_)):
    pred = TensorExpr(TensorSpec((), np.bool_), "constant", params=(np.bool_(pred),))
  if not isinstance(pred, TensorExpr) or pred.spec != TensorSpec((), np.bool_):
    raise TypeError("cond predicate must be a scalar boolean tensor")
  op_is_tuple = isinstance(operand, tuple)
  op_leaves = operand if op_is_tuple else (operand,)
  if not op_leaves or not all(isinstance(x, TensorExpr) for x in op_leaves):
    raise TypeError("cond operand must be a staged tensor or non-empty flat tuple of staged tensors")
  op_specs = tuple(x.spec for x in op_leaves)
  if op_is_tuple:
    true_prog = ArrayProgram(lambda *xs: true_fn(xs), op_specs)
    false_prog = ArrayProgram(lambda *xs: false_fn(xs), op_specs)
  else:
    true_prog = ArrayProgram(true_fn, op_specs)
    false_prog = ArrayProgram(false_fn, op_specs)
  t_is_tuple = isinstance(true_prog.output, tuple)
  f_is_tuple = isinstance(false_prog.output, tuple)
  if t_is_tuple != f_is_tuple:
    raise TypeError("cond branches must return the same output structure")
  t_outs = true_prog.output if t_is_tuple else (true_prog.output,)
  f_outs = false_prog.output if f_is_tuple else (false_prog.output,)
  if len(t_outs) != len(f_outs) or not t_outs:
    raise TypeError("cond branches must return matching non-empty outputs")
  if any(a.spec != b.spec for a, b in zip(t_outs, f_outs, strict=True)):
    raise TypeError("cond branches must return matching shapes and dtypes")
  out_specs = tuple(a.spec for a in t_outs)
  node = TensorExpr(out_specs[0], "cond", (pred, *op_leaves), (true_prog, false_prog, out_specs, t_is_tuple))
  if not t_is_tuple:
    return node
  return tuple(TensorExpr(spec, "tuple_getitem", (node,), (i,)) for i, spec in enumerate(out_specs))


def scan(step_fn, init, xs):
  """Carry-passing sequential scan over leading axis of ``xs``: returns ``(final_carry, ys)``."""
  carry_is_tuple = isinstance(init, tuple)
  init_leaves = init if carry_is_tuple else (init,)
  if not init_leaves or not all(isinstance(x, TensorExpr) for x in init_leaves):
    raise TypeError("scan init must be a staged tensor or non-empty flat tuple of staged tensors")
  xs_is_tuple = isinstance(xs, tuple)
  xs_leaves = xs if xs_is_tuple else (xs,)
  if not xs_leaves or not all(isinstance(x, TensorExpr) for x in xs_leaves):
    raise TypeError("scan xs must be a staged tensor or non-empty flat tuple of staged tensors")
  if any(not x.shape for x in xs_leaves):
    raise ValueError("scan xs tensors must have rank >= 1")
  length = xs_leaves[0].shape[0]
  if any(x.shape[0] != length for x in xs_leaves[1:]):
    raise ValueError("all scan xs tensors must share the same leading dimension")
  carry_specs = tuple(c.spec for c in init_leaves)
  x_elem_specs = tuple(TensorSpec(x.shape[1:], x.dtype) for x in xs_leaves)
  n_carry = len(carry_specs)
  n_xs = len(x_elem_specs)
  y_meta: list = [False]

  def flat_step(*args):
    c_in = args[:n_carry] if carry_is_tuple else args[0]
    x_in = args[n_carry:] if xs_is_tuple else args[n_carry]
    res = step_fn(c_in, x_in)
    if not isinstance(res, tuple) or len(res) != 2:
      raise TypeError("scan step_fn must return a (carry, y) pair")
    new_c, y = res
    if carry_is_tuple:
      if not isinstance(new_c, tuple) or len(new_c) != n_carry:
        raise TypeError("scan step_fn must preserve the carry tuple structure")
      new_c_leaves = new_c
    else:
      if not isinstance(new_c, TensorExpr):
        raise TypeError("scan step_fn must return a staged tensor carry")
      new_c_leaves = (new_c,)
    if any(not isinstance(a, TensorExpr) or a.spec != s for a, s in zip(new_c_leaves, carry_specs, strict=True)):
      raise TypeError("scan step_fn must preserve carry shapes and dtypes")
    y_is_tuple = isinstance(y, tuple)
    y_leaves = y if y_is_tuple else (y,)
    if not y_leaves or not all(isinstance(a, TensorExpr) for a in y_leaves):
      raise TypeError("scan step_fn y output must be a staged tensor or non-empty flat tuple of staged tensors")
    y_meta[0] = y_is_tuple
    return (*new_c_leaves, *y_leaves)

  step_prog = ArrayProgram(flat_step, carry_specs + x_elem_specs)
  y_elem_specs = tuple(expr.spec for expr in step_prog.output[n_carry:])
  y_is_tuple = y_meta[0]
  node = TensorExpr(
    carry_specs[0],
    "scan",
    (*init_leaves, *xs_leaves),
    (step_prog, length, n_carry, n_xs, carry_specs, y_elem_specs),
  )
  carry_out = tuple(TensorExpr(spec, "tuple_getitem", (node,), (i,)) for i, spec in enumerate(carry_specs))
  ys_out = tuple(
    TensorExpr(TensorSpec((length, *spec.shape), spec.dtype), "tuple_getitem", (node,), (n_carry + i,))
    for i, spec in enumerate(y_elem_specs)
  )
  return (carry_out if carry_is_tuple else carry_out[0], ys_out if y_is_tuple else ys_out[0])


def _native_gather(el, params_v, idx_v, axis: int, out_spec: TensorSpec):
  params_v = el.as_concrete(el.as_array(params_v))
  idx_rank = 0 if isinstance(idx_v, ir.Expr) else idx_v.rank
  if isinstance(idx_v, ArrayVal) and idx_v.buf is None and idx_v.cost > 1:
    idx_v = el.as_concrete(idx_v)
  dim = params_v.shape[axis]
  elt = from_dtype(out_spec.dtype)

  def read_pos(mid_idx):
    raw_val = idx_v if isinstance(idx_v, ir.Expr) else el.elem(idx_v, mid_idx)
    raw = ops.cast(el.tmp(raw_val, "gidx"), ops.I)
    pos = el.tmp(ops.select(ops.cmp("lt", raw, ops.ZERO), ops.iadd(raw, dim), raw), "gpos")
    if el.options.bounds_check:
      el.check(
        ops.prim("and", (ops.cmp("ge", pos, ops.ZERO), ops.cmp("lt", pos, dim)), Bool),
        "IndexError",
        "gather index {0} is out of bounds for axis with size {1}",
        raw,
        dim,
      )
    return pos

  if not out_spec.shape:
    pos = read_pos(())
    return el.tmp(el.elem(params_v, (pos,)), "gather")

  out_shape = tuple(ir.Const(d, ops.I) for d in out_spec.shape)
  out = el.alloc_array(elt, out_shape, label="gather")

  def body(out_idx):
    prefix = out_idx[:axis]
    mid = out_idx[axis : axis + idx_rank]
    suffix = out_idx[axis + idx_rank :]
    pos = read_pos(mid)
    val = el.elem(params_v, (*prefix, pos, *suffix))
    el.emit(ir.Store(out.buf, el.index_expr(out, out_idx), ops.cast(val, elt)))

  el.loop_nest(out_shape, body)
  el.record_store(out)
  return out


def _native_scatter_add(el, idx_v, upd_v, out_shape_ints: tuple[int, ...], axis: int, out_spec: TensorSpec):
  idx_rank = 0 if isinstance(idx_v, ir.Expr) else idx_v.rank
  if isinstance(idx_v, ArrayVal) and idx_v.buf is None and idx_v.cost > 1:
    idx_v = el.as_concrete(idx_v)
  if isinstance(upd_v, ArrayVal) and upd_v.buf is None and upd_v.cost > 1:
    upd_v = el.as_concrete(upd_v)
  elt = from_dtype(out_spec.dtype)
  out_shape = tuple(ir.Const(d, ops.I) for d in out_shape_ints)
  out = el.alloc_array(elt, out_shape, zero=True, label="scatter")
  dim = out_shape[axis]
  pre_shape = out_shape[:axis]
  post_shape = out_shape[axis + 1 :]
  idx_shape = () if isinstance(idx_v, ir.Expr) else idx_v.shape
  n_pre = len(pre_shape)

  def accumulate(pre_idx, post_idx, i_idx):
    raw_val = idx_v if isinstance(idx_v, ir.Expr) else el.elem(idx_v, i_idx)
    raw = ops.cast(el.tmp(raw_val, "sidx"), ops.I)
    pos = el.tmp(ops.select(ops.cmp("lt", raw, ops.ZERO), ops.iadd(raw, dim), raw), "spos")
    if el.options.bounds_check:
      el.check(
        ops.prim("and", (ops.cmp("ge", pos, ops.ZERO), ops.cmp("lt", pos, dim)), Bool),
        "IndexError",
        "scatter_add index {0} is out of bounds for axis with size {1}",
        raw,
        dim,
      )
    addr = el.tmp(el.index_expr(out, (*pre_idx, pos, *post_idx)), "saddr")
    cur = el.tmp(ir.Load(out.buf, addr), "scur")
    if isinstance(upd_v, ir.Expr):
      upd_val = upd_v
    else:
      upd_val = el.elem(upd_v, (*pre_idx, *i_idx, *post_idx))
    new_val = ops.prim("add", (cur, ops.cast(upd_val, elt)), elt)
    el.emit(ir.Store(out.buf, addr, new_val))

  def walk_indices(pre_idx, post_idx, depth: int, acc_idx: tuple):
    if depth == idx_rank:
      accumulate(pre_idx, post_idx, acc_idx)
      return
    el.for_range(
      ops.ZERO,
      idx_shape[depth],
      lambda iv: walk_indices(pre_idx, post_idx, depth + 1, (*acc_idx, iv)),
      name="si",
    )

  fiber_shape = pre_shape + post_shape
  if fiber_shape:
    el.loop_nest(fiber_shape, lambda fidx: walk_indices(fidx[:n_pre], fidx[n_pre:], 0, ()))
  else:
    walk_indices((), (), 0, ())
  el.record_store(out)
  return out


def _native_cond(el, node: TensorExpr, pred_v, *op_args):
  true_prog, false_prog, out_specs, multi_out = node.params
  pred_expr = el.tmp(ops.cast(el.as_scalar(pred_v, "cond predicate"), Bool), "cond_p")
  concrete_args = tuple(el.as_concrete(v) if isinstance(v, ArrayVal) else v for v in op_args)

  targets = []
  for spec in out_specs:
    elt = from_dtype(spec.dtype)
    if not spec.shape:
      var = ir.Var("cond_out", elt)
      el.emit(ir.Assign(var, ir.Const(False if elt.is_bool else 0, elt)))
      targets.append(var)
    else:
      arr = el.alloc_array(elt, tuple(ir.Const(d, ops.I) for d in spec.shape), label="cond_out")
      targets.append(arr)

  def emit_branch(prog):
    blk: list = []
    scope = el.new_scope("if")
    with el.in_block(blk, scope):
      res = prog._native_value(el, concrete_args)
      res_leaves = res if multi_out else (res,)
      for target, spec, val in zip(targets, out_specs, res_leaves, strict=True):
        elt = from_dtype(spec.dtype)
        if not spec.shape:
          el.emit(ir.Assign(target, ops.cast(el.as_scalar(val, "cond result"), elt)))
        else:
          el.fill(target, val)
      el.emit(ir.ReleaseScope(scope))
    return blk

  then_blk = emit_branch(true_prog)
  else_blk = emit_branch(false_prog)
  el.emit(ir.If(pred_expr, then_blk, else_blk))
  for target in targets:
    if isinstance(target, ArrayVal):
      el.record_store(target)
  return tuple(targets) if multi_out else targets[0]


def _native_scan(el, node: TensorExpr, *args):
  step_prog, length, n_carry, _n_xs, carry_specs, y_elem_specs = node.params
  init_vals = tuple(el.as_concrete(v) if isinstance(v, ArrayVal) else v for v in args[:n_carry])
  xs_vals = tuple(el.as_concrete(el.as_array(v)) for v in args[n_carry:])

  carry_state = []
  for init_v, c_spec in zip(init_vals, carry_specs, strict=True):
    elt = from_dtype(c_spec.dtype)
    if not c_spec.shape:
      var = ir.Var("scan_c", elt)
      el.emit(ir.Assign(var, ops.cast(el.as_scalar(init_v, "scan init"), elt)))
      carry_state.append(var)
    else:
      buf = el.alloc_array(elt, tuple(ir.Const(d, ops.I) for d in c_spec.shape), label="scan_c")
      el.fill(buf, init_v)
      el.record_store(buf)
      carry_state.append(buf)

  ys_arrays = []
  for y_spec in y_elem_specs:
    elt = from_dtype(y_spec.dtype)
    ys_shape = (ir.Const(length, ops.I), *(ir.Const(d, ops.I) for d in y_spec.shape))
    ys_arrays.append(el.alloc_array(elt, ys_shape, label="scan_y"))

  def step_body(t):
    x_t = tuple(el.axis_view(x_arr, 0, t) for x_arr in xs_vals)
    step_res = step_prog._native_value(el, (*carry_state, *x_t))
    new_carries = step_res[:n_carry]
    y_vals = step_res[n_carry:]

    # Materialize new carries before writing so carry updates never alias old carry reads.
    next_carries = []
    for new_c, c_spec in zip(new_carries, carry_specs, strict=True):
      elt = from_dtype(c_spec.dtype)
      if not c_spec.shape:
        next_carries.append(el.tmp(ops.cast(el.as_scalar(new_c, "scan carry"), elt), "scan_nc"))
      else:
        arr_c = el.as_array(new_c)
        if arr_c.elt is not elt:
          arr_c = el.cast_array(arr_c, elt)
        next_carries.append(el.materialize(arr_c, label="scan_nc"))

    for ys_arr, y_spec, y_val in zip(ys_arrays, y_elem_specs, y_vals, strict=True):
      elt = from_dtype(y_spec.dtype)
      if not y_spec.shape:
        el.emit(ir.Store(ys_arr.buf, el.index_expr(ys_arr, (t,)), ops.cast(el.as_scalar(y_val, "scan y"), elt)))
      else:
        y_slice = el.axis_view(ys_arr, 0, t)
        el.fill(y_slice, y_val)

    for state, c_spec, nxt in zip(carry_state, carry_specs, next_carries, strict=True):
      if not c_spec.shape:
        el.emit(ir.Assign(state, nxt))
      else:
        el.fill(state, nxt)

  el.for_range(ops.ZERO, ir.Const(length, ops.I), step_body, name="t")
  for state in carry_state:
    if isinstance(state, ArrayVal):
      el.record_store(state)
  for ys_arr in ys_arrays:
    el.record_store(ys_arr)
  return (*carry_state, *ys_arrays)


class ArrayProgram:
  """A closed expression graph. Python builds the graph once when the program is defined."""

  def __init__(self, fn, specs):
    self.inputs = tuple(TensorExpr(spec, "input", params=(i,)) for i, spec in enumerate(specs))
    self.output = fn(*self.inputs)
    self.name = getattr(fn, "__name__", "array_program")
    order = {}

    def visit(expr):
      if not isinstance(expr, TensorExpr):
        raise TypeError("an array program must return a tensor or flat tuple of tensors")
      if expr.op == "input" and not any(expr is item for item in self.inputs):
        raise ValueError("array programs cannot capture another program's inputs")
      if expr not in order:
        for arg in expr.inputs:
          visit(arg)
        order[expr] = None

    for expr in self.output if isinstance(self.output, tuple) else (self.output,):
      visit(expr)
    self.nodes = tuple(order)
    self._native_op = None
    self._pjrt = None

  def _uses_x64(self) -> bool:
    for node in self.nodes:
      if node.dtype.itemsize == 8:
        return True
      if node.op == "for_loop" and node.params[0]._uses_x64():
        return True
      if node.op == "cond" and (node.params[0]._uses_x64() or node.params[1]._uses_x64()):
        return True
      if node.op == "scan" and node.params[0]._uses_x64():
        return True
    return False

  @property
  def __parakeet_fn__(self):
    if self._native_op is None:
      self._native_op = LibFunction(self.name, self._lower_native)
    return self._native_op

  def _evaluate(self, inputs, handlers):
    values = dict(zip(self.inputs, inputs, strict=True))
    for node in self.nodes:
      op = node.op
      if op == "input":
        continue
      if op == "constant":
        values[node] = handlers["constant"](node.params[0])
        continue
      if op == "tuple_getitem":
        values[node] = values[node.inputs[0]][node.params[0]]
        continue
      args = [values[x] for x in node.inputs]
      special = handlers.get(op)
      if special is not None:
        values[node] = special(node, args)
        continue
      values[node] = handlers["call"](node, args)
    if isinstance(self.output, tuple):
      return tuple(values[x] for x in self.output)
    return values[self.output]

  def _lower_native(self, el, *inputs):
    for arg, expr in zip(inputs, self.inputs, strict=True):
      if isinstance(arg, ir.Expr):
        if expr.shape or arg.type.dtype != expr.dtype:
          raise TypeError(f"{self.name} expects input signature {expr.spec}")
        continue
      if arg.rank != len(expr.shape) or arg.elt.dtype != expr.dtype:
        raise TypeError(f"{self.name} expects input signature {expr.spec}")
      for got, expected in zip(arg.shape, expr.shape, strict=True):
        el.check(ops.cmp("eq", got, ir.Const(expected, ops.I)), "ValueError", "array-program input shape mismatch")
    return self._native_value(el, inputs)

  def _native_value(self, el, inputs):
    def handle_astype(node, args):
      elt = from_dtype(node.params[0])
      arg = args[0]
      if isinstance(arg, ir.Expr):
        return ops.cast(arg, elt)
      return el.cast_array(arg, elt)

    def handle_rsqrt(node, args):
      elt = from_dtype(node.dtype)
      sq = el.call(el.lift(np.sqrt), [args[0]], {})
      return el.call(el.lift(np.divide), [ir.Const(1.0, elt), sq], {})

    def handle_reshape(node, args):
      shape = node.params[0]
      if not shape:
        return el.as_scalar(args[0], "reshape")
      return el.call(el.lift(np.reshape), [args[0], el.lift(shape)], {})

    def handle_einsum(node, args):
      return el.call(el.lift(np.einsum), [el.lift(node.params[0]), *args], {})

    def handle_for_loop(node, args):
      count, carry, *invariant = args
      return el.call(el.lift(_iterate), [count, carry, node.params[0].__parakeet_fn__, tuple(invariant)])

    def handle_call(node, args):
      op = node.op
      kwargs = {}
      if op in ("sum", "mean"):
        axes, keep = node.params
        kwargs = {"axis": el.lift(axes), "keepdims": el.lift(keep), "dtype": el.lift(node.dtype)}
      elif op in ("max", "min"):
        axes, keep = node.params
        kwargs = {"axis": el.lift(axes), "keepdims": el.lift(keep)}
      else:
        args = [*args, *(el.lift(x) for x in node.params)]
      return el.call(el.lift(getattr(np, op)), args, kwargs)

    handlers = {
      "constant": el.lift,
      "astype": handle_astype,
      "rsqrt": handle_rsqrt,
      "reshape": handle_reshape,
      "einsum": handle_einsum,
      "gather": lambda node, args: _native_gather(el, args[0], args[1], node.params[0], node.spec),
      "scatter_add": lambda node, args: _native_scatter_add(
        el, args[0], args[1], node.params[0], node.params[1], node.spec
      ),
      "for_loop": handle_for_loop,
      "cond": lambda node, args: _native_cond(el, node, *args),
      "scan": lambda node, args: _native_scan(el, node, *args),
      "call": handle_call,
    }
    return self._evaluate(inputs, handlers)

  def _check(self, inputs):
    if len(inputs) != len(self.inputs):
      raise TypeError(f"{self.name} expects {len(self.inputs)} inputs")
    for arg, expr in zip(inputs, self.inputs, strict=True):
      if getattr(arg, "shape", None) != expr.shape or np.dtype(arg.dtype) != expr.dtype:
        raise TypeError(f"{self.name} expects input signature {expr.spec}")

  def __call__(self, *inputs, backend=None):
    self._check(inputs)
    if backend == "stablehlo":
      return self._jax_function()(*inputs)
    return api.call_staged(self.__parakeet_fn__, inputs, {}, backend)

  def _jax_function(self):
    import jax
    import jax.numpy as jnp

    if not jax.config.x64_enabled and self._uses_x64():
      raise ValueError("enable jax_enable_x64 for 64-bit StableHLO programs")
    if self._pjrt is None:

      def lower(program, args):
        def handle_for_loop(node, operands):
          body = node.params[0]
          n, initial, *invariants = operands
          return jax.lax.fori_loop(0, n, lambda i, state: lower(body, (i, state, *invariants)), initial)

        def handle_cond(node, operands):
          true_prog, false_prog, _out_specs, _multi_out = node.params
          pred, *op_args = operands
          return jax.lax.cond(
            pred,
            lambda op: lower(true_prog, op),
            lambda op: lower(false_prog, op),
            tuple(op_args),
          )

        def handle_scan(node, operands):
          step_prog, _length, n_carry, _n_xs, _carry_specs, _y_specs = node.params
          init_vals = tuple(operands[:n_carry])
          xs_vals = tuple(operands[n_carry:])

          def jax_step(carry_tuple, x_tuple):
            flat_res = lower(step_prog, (*carry_tuple, *x_tuple))
            return flat_res[:n_carry], flat_res[n_carry:]

          final_carry, ys = jax.lax.scan(jax_step, init_vals, xs_vals)
          return (*final_carry, *ys)

        def handle_scatter_add(node, operands):
          out_shape, axis = node.params
          indices, updates = operands
          idx = (slice(None),) * axis + (indices,)
          return jnp.zeros(out_shape, dtype=updates.dtype).at[idx].add(updates)

        def handle_call(node, operands):
          op = node.op
          if op == "matmul":
            return jnp.matmul(*operands, precision=jax.lax.Precision.HIGHEST)
          if op in ("sum", "mean"):
            axes, keep = node.params
            return getattr(jnp, op)(*operands, axis=axes, keepdims=keep, dtype=node.dtype)
          if op in ("max", "min"):
            axes, keep = node.params
            return getattr(jnp, op)(*operands, axis=axes, keepdims=keep)
          return getattr(jnp, op)(*operands, *node.params)

        handlers = {
          "constant": jnp.asarray,
          "astype": lambda node, operands: jnp.asarray(operands[0]).astype(node.params[0]),
          "rsqrt": lambda node, operands: jax.lax.rsqrt(operands[0]),
          "einsum": lambda node, operands: jnp.einsum(node.params[0], *operands, precision=jax.lax.Precision.HIGHEST),
          "gather": lambda node, operands: jnp.take(operands[0], operands[1], axis=node.params[0]),
          "scatter_add": handle_scatter_add,
          "for_loop": handle_for_loop,
          "cond": handle_cond,
          "scan": handle_scan,
          "call": handle_call,
        }
        return program._evaluate(args, handlers)

      self._pjrt = jax.jit(lambda *args: lower(self, args))
    return self._pjrt

  def stablehlo(self):
    """Export the shape-specialized portable text without executing the program."""
    import jax

    abstract = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in self.inputs]
    return str(self._jax_function().lower(*abstract).compiler_ir(dialect="stablehlo"))


def program(*specs):
  """Build a typed program without reading or parsing the Python builder's source."""
  if not all(isinstance(spec, TensorSpec) for spec in specs):
    raise TypeError("program expects TensorSpec arguments")
  return lambda fn: ArrayProgram(fn, specs)
