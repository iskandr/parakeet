"""Optional PyTorch tensor adapter. Arguments, dimensions and operation names follow PyTorch."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .backends.device import DeviceArray
from .dlpack import CudaDLPackBuffer
from .errors import UnsupportedError

API_BASELINE = {"library": "PyTorch 2", "semantics": "dense CPU and CUDA tensors, explicit functional operations"}


class TorchCudaBuffer(CudaDLPackBuffer):
  __slots__ = ()
  __parakeet_torch_cuda__ = True


def from_torch(value):
  """Borrow a dense tensor. A retained NumPy or DLPack exporter owns its storage."""
  import torch

  if value.layout != torch.strided or value.is_quantized or value.is_conj() or value.is_neg():
    raise UnsupportedError("Parakeet requires a strided tensor with resolved conjugate and negative bits")
  if value.requires_grad and torch.is_grad_enabled():
    raise UnsupportedError("direct jit calls require detached parameters or torch.no_grad()")
  if value.dtype not in (
    torch.float32,
    torch.float64,
    torch.int64,
    torch.int32,
    torch.int16,
    torch.int8,
    torch.uint8,
    torch.bool,
  ):
    raise UnsupportedError(f"unsupported native tensor dtype {value.dtype}")
  value = value.detach()
  if value.device.type == "cpu":
    return Tensor(value.numpy())
  if value.device.type != "cuda":
    raise UnsupportedError(f"unsupported tensor device {value.device.type!r}")
  import cupy as cp

  from .backends.cuda import CudaDevice

  return Tensor(TorchCudaBuffer.borrow(cp.from_dlpack(value), CudaDevice.get()))


def to_torch(value):
  import torch

  if isinstance(value, Tensor):
    value = value.values
  if isinstance(value, DeviceArray):
    return torch.utils.dlpack.from_dlpack(value)
  arr = np.asarray(value)
  if not arr.flags.writeable or any(s < 0 for s in arr.strides):
    raise UnsupportedError("PyTorch output requires writable storage and non-negative strides")
  return torch.from_numpy(arr)


def torch_stream():
  """Run the compiled driver and export its outputs on the caller's active stream."""
  import cupy as cp
  import torch

  return cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)


def _other(x, other):
  if isinstance(other, Tensor):
    if x.dtype != other.values.dtype:
      raise TypeError("mixed tensor dtypes require an explicit cast")
    return other.values
  return other


@dataclass(eq=False)
class Tensor:
  __parakeet_record__ = True
  values: Any

  def __parakeet_result__(self):
    return to_torch(self.values)

  @property
  def shape(self):
    return self.values.shape

  @property
  def ndim(self):
    return self.values.ndim

  @property
  def T(self):
    return Tensor(self.values.T)

  def __len__(self):
    return len(self.values)

  def __getitem__(self, key):
    return Tensor(np.asarray(self.values[key]))

  def __add__(self, other):
    return Tensor(self.values + _other(self.values, other))

  def __radd__(self, other):
    return Tensor(_other(self.values, other) + self.values)

  def __sub__(self, other):
    return Tensor(self.values - _other(self.values, other))

  def __rsub__(self, other):
    return Tensor(_other(self.values, other) - self.values)

  def __mul__(self, other):
    return Tensor(self.values * _other(self.values, other))

  def __rmul__(self, other):
    return Tensor(_other(self.values, other) * self.values)

  def __neg__(self):
    return Tensor(-self.values)

  def __matmul__(self, other):
    return Tensor(self.values @ _other(self.values, other))

  def __truediv__(self, other):
    if self.values.dtype.kind != "f":
      raise TypeError("true division requires a floating-point tensor")
    return Tensor(self.values / _other(self.values, other))

  def __gt__(self, other):
    return Tensor(self.values > _other(self.values, other))

  def __lt__(self, other):
    return Tensor(self.values < _other(self.values, other))

  def __ge__(self, other):
    return Tensor(self.values >= _other(self.values, other))

  def __le__(self, other):
    return Tensor(self.values <= _other(self.values, other))

  def __eq__(self, other):
    return Tensor(self.values == _other(self.values, other))

  def unsqueeze(self, dim):
    return Tensor(np.expand_dims(self.values, axis=dim))

  def detach(self):
    return self

  def size(self, dim=None):
    return self.shape if dim is None else self.shape[dim]

  def numel(self):
    return self.values.size

  def reshape(self, *shape):
    dims = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
    return Tensor(self.values.reshape(dims))

  def permute(self, *dims):
    axes = dims[0] if len(dims) == 1 and isinstance(dims[0], tuple) else dims
    return Tensor(self.values.transpose(axes))

  def transpose(self, dim0, dim1):
    return Tensor(np.swapaxes(self.values, dim0, dim1))

  def sum(self, dim=None, keepdim=False):
    if isinstance(dim, tuple) and len(dim) == 0:
      dim = None
    values = self.values
    if values.dtype.kind in ("b", "i", "u") and values.dtype != np.int64:
      return Tensor(np.asarray(np.sum(values, axis=dim, dtype=np.int64, keepdims=keepdim)))
    return Tensor(np.asarray(np.sum(values, axis=dim, keepdims=keepdim)))

  def mean(self, dim=None, keepdim=False):
    if isinstance(dim, tuple) and len(dim) == 0:
      dim = None
    if self.values.dtype.kind != "f":
      raise TypeError("mean requires floating-point tensor data")
    return Tensor(np.asarray(np.mean(self.values, axis=dim, keepdims=keepdim)))

  def relu(self):
    return Tensor(np.maximum(self.values, 0))

  def tanh(self):
    if self.values.dtype.kind != "f":
      raise TypeError("tanh requires a floating-point tensor")
    return Tensor(np.tanh(self.values))

  def exp(self):
    if self.values.dtype.kind != "f":
      raise TypeError("exp requires a floating-point tensor")
    return Tensor(np.exp(self.values))

  def clone(self):
    return Tensor(self.values.copy())

  def contiguous(self):
    return Tensor(np.ascontiguousarray(self.values))


def linear(input, weight, bias=None):
  x = input @ weight.T
  return x if bias is None else x + bias


def relu(input, inplace=False):
  if inplace:
    raise ValueError("inplace=True is unsupported")
  return input.relu()


def softmax(input, dim):
  a = input.values
  e = np.exp(a - np.max(a, axis=dim, keepdims=True))
  return Tensor(e / np.sum(e, axis=dim, keepdims=True))


def add(input, other, *, alpha=1):
  return input + other * alpha


def sub(input, other, *, alpha=1):
  return input - other * alpha


def mul(input, other):
  return input * other


def matmul(input, other):
  return input @ other


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
  a = input.values
  shape = (normalized_shape,) if isinstance(normalized_shape, int) else normalized_shape
  if len(shape) == 0 or len(shape) > a.ndim:
    raise ValueError("invalid normalized shape")
  size = 1
  for i, width in enumerate(shape):
    if a.shape[a.ndim - len(shape) + i] != width:
      raise ValueError("normalized shape does not match input")
    size *= width
  rows = a.reshape(a.shape[: -len(shape)] + (size,))
  delta = rows - np.mean(rows, axis=-1, keepdims=True)
  normalized = delta / np.sqrt(np.mean(delta * delta, axis=-1, keepdims=True) + eps)
  result = Tensor(normalized.reshape(a.shape))
  if weight is not None:
    if weight.shape != shape:
      raise ValueError("layer normalization weight has the wrong shape")
    result = result * weight
  if bias is not None:
    if bias.shape != shape:
      raise ValueError("layer normalization bias has the wrong shape")
    result = result + bias
  return result


def embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False):
  if padding_idx is not None or max_norm is not None or scale_grad_by_freq or sparse:
    raise ValueError("embedding supports dense gradients and unmodified weights")
  ids = input.values
  if ids.dtype != np.int32 and ids.dtype != np.int64:
    raise TypeError("embedding indices must be int32 or int64")
  if np.any(ids < 0):
    raise IndexError("negative embedding index")
  return Tensor(weight.values[ids])


def where(condition, input, other):
  if condition.values.dtype != np.bool_:
    raise TypeError("where requires a boolean condition")
  return Tensor(np.where(condition.values, input.values, _other(input.values, other)))


def amax(input, dim=None, keepdim=False):
  return Tensor(np.asarray(np.max(input.values, axis=dim, keepdims=keepdim)))


def amin(input, dim=None, keepdim=False):
  return Tensor(np.asarray(np.min(input.values, axis=dim, keepdims=keepdim)))


def stack(tensors, dim=0):
  return Tensor(np.stack(tuple(t.values for t in tensors), axis=dim))


def cat(tensors, dim=0):
  return Tensor(np.concatenate(tuple(t.values for t in tensors), axis=dim))


def reshape(input, shape):
  return input.reshape(shape)


def permute(input, dims):
  return input.permute(dims)


def _register_optional_torch():
  import torch

  from .lib.core import register, source
  from .syntax.values import PyFunc

  def register_method(target, method, name):
    def lower(el, input, *args, **kwargs):
      return el.call_user(PyFunc(method, {}), [input, *args], kwargs, None)

    register(target, name="torch." + name)(lower)

  for name, fn in (
    ("add", add),
    ("sub", sub),
    ("mul", mul),
    ("matmul", matmul),
    ("sum", Tensor.sum),
    ("mean", Tensor.mean),
    ("transpose", Tensor.transpose),
    ("permute", permute),
    ("reshape", reshape),
    ("tanh", Tensor.tanh),
    ("relu", Tensor.relu),
    ("exp", Tensor.exp),
    ("clone", Tensor.clone),
    ("softmax", softmax),
    ("where", where),
    ("amax", amax),
    ("amin", amin),
    ("stack", stack),
    ("cat", cat),
    ("unsqueeze", Tensor.unsqueeze),
  ):
    target = getattr(torch, name)
    if fn.__qualname__.startswith("Tensor."):
      register_method(target, fn, name)
    else:
      source(target, name="torch." + name)(fn)

  def unary(name):
    ufunc = getattr(np, name)

    def lower(el, input):
      if input.values.elt.kind != "f":
        raise el.error(UnsupportedError, f"torch.{name} expects a floating-point tensor in this adapter")
      return Tensor(el.call(ufunc, [input.values]))

    return lower

  for name in ("sin", "cos", "log", "log1p", "expm1", "sqrt", "floor", "ceil", "abs", "isnan", "isfinite"):
    register(getattr(torch, name), name="torch." + name)(unary(name))
  for fn in (linear, relu, softmax, layer_norm, embedding):
    source(getattr(torch.nn.functional, fn.__name__), name="torch.nn.functional." + fn.__name__)(fn)


def torch_op(fn):
  """Use a pure Parakeet array function as a first-order PyTorch autograd operation.

  Accepts positional tensor inputs on one device and returns a tensor or a flat
  tuple of tensors. During autocast, half and bfloat16 inputs compute in float32.
  """
  from contextlib import nullcontext
  from functools import wraps

  import torch
  from torch.autograd.function import once_differentiable

  from .api import jit
  from .lib.adverbs import _vjp_apply_staged

  primal = fn.fn if isinstance(fn, jit) else fn
  forward = jit(primal)

  @jit
  def pullback(inputs, cotangent):
    _, grads = _vjp_apply_staged(primal, inputs, cotangent)
    return grads

  class Operation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
      device = inputs[0].device
      amp = torch.is_autocast_enabled(device.type)
      primals = tuple(x.float() if amp and x.dtype in (torch.float16, torch.bfloat16) else x for x in inputs)
      ctx.save_for_backward(*primals)
      ctx.backend = "cuda" if device.type == "cuda" else "multicore"
      with torch_stream() if device.type == "cuda" else nullcontext():
        arrays = tuple(from_torch(x).values for x in primals)
        spec, leaves, _ = forward._prepare(arrays, {}, ctx.backend)
        if any(entry[-1].writes for entry in spec.plan if entry[0] != "s"):
          raise UnsupportedError("torch_op requires a function with read-only inputs")
        result = spec.run(leaves)
        ctx.multiple = isinstance(result, tuple)
        outputs = tuple(to_torch(y) for y in result) if ctx.multiple else (to_torch(result),)
        ctx.mark_non_differentiable(*(y for y in outputs if not y.is_floating_point()))
        return outputs if ctx.multiple else outputs[0]

    @staticmethod
    @once_differentiable
    def backward(ctx, *cotangents):
      with torch_stream() if ctx.backend == "cuda" else nullcontext():
        arrays = tuple(from_torch(x.detach()).values for x in ctx.saved_tensors)
        cts = tuple(from_torch(x.detach()).values for x in cotangents)
        grads = pullback(arrays, cts if ctx.multiple else cts[0], _backend=ctx.backend)
        return tuple(to_torch(g) if need else None for g, need in zip(grads, ctx.needs_input_grad))

  @wraps(primal)
  def apply(*inputs):
    if not inputs or any(not isinstance(x, torch.Tensor) for x in inputs):
      raise TypeError("torch_op expects positional tensor inputs")
    if any(x.device != inputs[0].device for x in inputs):
      raise ValueError("torch_op inputs must be on the same device")
    return Operation.apply(*inputs)

  return apply
