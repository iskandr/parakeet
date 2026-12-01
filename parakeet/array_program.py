"""Source-independent, statically shaped array programs with native and StableHLO lowering."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass

import numpy as np

from . import api
from .lib.adverbs import LibFunction
from .syntax import ir, ops

_DTYPES = {np.dtype(t) for t in (np.bool_, np.int32, np.int64, np.float32, np.float64)}


def _shape(dims):
  shape = tuple(operator.index(x) for x in dims)
  if any(n < 0 for n in shape):
    raise ValueError("tensor extents must be nonnegative")
  return shape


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
    raise TypeError("a staged tensor predicate requires select")

  def __array__(self, dtype=None, copy=None):
    raise TypeError("use array-program operations on a staged tensor")

  def _coerce(self, other):
    if isinstance(other, TensorExpr):
      if other.dtype != self.dtype:
        raise TypeError("binary array-program operands require the same dtype")
      return other
    if np.ndim(other) != 0 or not np.can_cast(np.result_type(self.dtype, other), self.dtype, casting="safe"):
      raise TypeError("expected a scalar compatible with the tensor dtype")
    scalar = self.dtype.type(other)
    return TensorExpr(TensorSpec((), self.dtype), "constant", params=(scalar,))

  def _binary(self, name, other, reverse=False):
    rhs = self._coerce(other)
    compare = name in ("less", "greater", "equal", "not_equal", "less_equal", "greater_equal")
    if not compare and (self.dtype.kind == "b" or (name == "divide" and self.dtype.kind != "f")):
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
    if self.dtype.kind != "f":
      raise TypeError("array-program matmul requires floating-point operands")
    dims = np.broadcast_shapes(a[:-2], b[:-2]) + a[-2:-1] + (b[-1:] if len(b) > 1 else ())
    return TensorExpr(TensorSpec(dims, self.dtype), "matmul", (self, rhs))

  def _unary(self, name):
    if self.dtype.kind != "f":
      raise TypeError(f"{name} requires floating-point operands")
    return TensorExpr(self.spec, name, (self,))

  def exp(self):
    return self._unary("exp")

  def tanh(self):
    return self._unary("tanh")

  def sqrt(self):
    return self._unary("sqrt")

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

  def sum(self, axis=None, keepdims=False):
    if self.dtype.kind == "b":
      raise TypeError("array-program sum requires numeric operands")
    rank = len(self.shape)
    axes = tuple(range(rank)) if axis is None else axis if isinstance(axis, tuple) else (axis,)
    indices = tuple(operator.index(i) for i in axes)
    axes = tuple(i + rank if i < 0 else i for i in indices)
    if len(set(axes)) != len(axes) or any(i < 0 or i >= rank for i in axes):
      raise ValueError("invalid reduction axes")
    dims = tuple(1 if i in axes else n for i, n in enumerate(self.shape) if keepdims or i not in axes)
    return TensorExpr(TensorSpec(dims, self.dtype), "sum", (self,), (axes, bool(keepdims)))

  def select(self, yes, no):
    if self.dtype.kind != "b" or not isinstance(yes, TensorExpr):
      raise TypeError("select requires a boolean condition and a tensor branch")
    no = yes._coerce(no)
    dims = np.broadcast_shapes(self.shape, yes.shape, no.shape)
    return TensorExpr(TensorSpec(dims, yes.dtype), "where", (self, yes, no))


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

  @property
  def __parakeet_fn__(self):
    if self._native_op is None:
      self._native_op = LibFunction(self.name, self._lower_native)
    return self._native_op

  def _evaluate(self, inputs, call, literal, loop):
    values = dict(zip(self.inputs, inputs, strict=True))
    for node in self.nodes:
      if node.op == "input":
        continue
      if node.op == "constant":
        values[node] = literal(node.params[0])
        continue
      args = [values[x] for x in node.inputs]
      if node.op == "for_loop":
        values[node] = loop(node.params[0], *args)
        continue
      kwargs = {}
      if node.op == "sum":
        axes, keep = node.params
        kwargs = {"axis": literal(axes), "keepdims": literal(keep), "dtype": literal(node.dtype.type)}
      else:
        args.extend(literal(x) for x in node.params)
      values[node] = call(node.op, args, kwargs)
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
    def loop(body, count, carry, *invariant):
      return el.call(el.lift(_iterate), [count, carry, body.__parakeet_fn__, invariant])

    return self._evaluate(inputs, lambda op, args, kw: el.call(el.lift(getattr(np, op)), args, kw), el.lift, loop)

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

    if not jax.config.x64_enabled and any(node.dtype.itemsize == 8 for node in self.nodes):
      raise ValueError("enable jax_enable_x64 for 64-bit StableHLO programs")
    if self._pjrt is None:

      def lower(program, args):
        def loop(body, n, initial, *invariants):
          return jax.lax.fori_loop(0, n, lambda i, state: lower(body, (i, state, *invariants)), initial)

        def call(op, operands, kwargs):
          if op == "matmul":
            return jnp.matmul(*operands, precision=jax.lax.Precision.HIGHEST)
          return getattr(jnp, op)(*operands, **kwargs)

        return program._evaluate(args, call, lambda x: x, loop)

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
