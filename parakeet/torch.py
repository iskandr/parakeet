"""Optional PyTorch tensor adapter. Arguments, dimensions and operation names follow PyTorch."""

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import nn as _nn
from .backends.device import DeviceArray
from .dlpack import CudaDLPackBuffer
from .errors import StaticValueError, UnsupportedError
from .lib.adverbs import custom_vjp as _custom_vjp
from .lib.adverbs import map as _map
from .lib.adverbs import scatter_add as _scatter_add
from .lib.adverbs import stop_gradient
from .lib.core import register as _register
from .scipy import erf as _erf

API_BASELINE = {"library": "PyTorch 2", "semantics": "dense CPU and CUDA tensors, explicit functional operations"}


class TorchCudaBuffer(CudaDLPackBuffer):
  __slots__ = ()
  __parakeet_torch_cuda__ = True


_TORCH = None
_TORCH_STRIDED = None
_TORCH_BFLOAT16 = None
_TORCH_UINT16 = None
_TORCH_IS_GRAD_ENABLED = None
_TORCH_FROM_DLPACK = None
_TORCH_FROM_NUMPY = None
_TORCH_DTYPE_TO_NP = None
_BF16_NP_DTYPE = None
_CUDA_DEVICE_CLS = None


def _ensure_torch():
  global _TORCH, _TORCH_STRIDED, _TORCH_BFLOAT16, _TORCH_UINT16
  global _TORCH_IS_GRAD_ENABLED, _TORCH_FROM_DLPACK, _TORCH_FROM_NUMPY, _TORCH_DTYPE_TO_NP
  if _TORCH is None:
    import torch

    _TORCH = torch
    _TORCH_STRIDED = torch.strided
    _TORCH_BFLOAT16 = torch.bfloat16
    _TORCH_UINT16 = torch.uint16
    _TORCH_IS_GRAD_ENABLED = torch.is_grad_enabled
    _TORCH_FROM_DLPACK = torch.utils.dlpack.from_dlpack
    _TORCH_FROM_NUMPY = torch.from_numpy
    _TORCH_DTYPE_TO_NP = {
      torch.float16: np.dtype(np.float16),
      torch.float32: np.dtype(np.float32),
      torch.float64: np.dtype(np.float64),
      torch.int64: np.dtype(np.int64),
      torch.int32: np.dtype(np.int32),
      torch.int16: np.dtype(np.int16),
      torch.int8: np.dtype(np.int8),
      torch.uint8: np.dtype(np.uint8),
      torch.bool: np.dtype(np.bool_),
    }
  return _TORCH


def _torch_to_np_dtype(dtype):
  if _TORCH_DTYPE_TO_NP is None:
    _ensure_torch()
  return _TORCH_DTYPE_TO_NP.get(dtype)


def _current_cuda_device_id() -> int:
  global _CUDA_DEVICE_CLS
  cuda_cls = _CUDA_DEVICE_CLS
  if cuda_cls is None:
    from .backends.cuda import CudaDevice

    cuda_cls = _CUDA_DEVICE_CLS = CudaDevice
  dev = cuda_cls.get()
  cp = getattr(getattr(dev, "driver", None), "cp", None)
  if cp is None:
    import cupy as cp
  return int(cp.cuda.runtime.getDevice())


def from_torch(value, *, _cuda_device_id: int | None = None):
  """Borrow a dense tensor directly via NumPy (CPU) or ``data_ptr()`` (CUDA)."""
  global _BF16_NP_DTYPE, _CUDA_DEVICE_CLS
  if _TORCH is None:
    _ensure_torch()

  if value.layout != _TORCH_STRIDED or value.is_quantized or value.is_conj() or value.is_neg():
    raise UnsupportedError("Parakeet requires a strided tensor with resolved conjugate and negative bits")
  req_grad = value.requires_grad
  if req_grad and _TORCH_IS_GRAD_ENABLED():
    raise UnsupportedError("direct jit calls require detached parameters or torch.no_grad()")
  dt = value.dtype
  np_dtype = _TORCH_DTYPE_TO_NP.get(dt)
  if np_dtype is None:
    if dt == _TORCH_BFLOAT16:
      if _BF16_NP_DTYPE is None:
        import ml_dtypes

        _BF16_NP_DTYPE = np.dtype(ml_dtypes.bfloat16)
      np_dtype = _BF16_NP_DTYPE
    else:
      raise UnsupportedError(f"unsupported native tensor dtype {dt}")
  if req_grad:
    value = value.detach()
  dev = value.device
  dev_type = dev.type
  if dev_type == "cpu":
    if dt == _TORCH_BFLOAT16:
      array = value.view(_TORCH_UINT16).numpy().view(np_dtype)
    else:
      array = value.numpy()
    return Tensor(array)
  if dev_type != "cuda":
    raise UnsupportedError(f"unsupported tensor device {dev_type!r}")
  if _cuda_device_id is not None and dev.index != _cuda_device_id:
    raise UnsupportedError("CUDA tensor must belong to the current device")
  cuda_cls = _CUDA_DEVICE_CLS
  if cuda_cls is None:
    from .backends.cuda import CudaDevice

    cuda_cls = _CUDA_DEVICE_CLS = CudaDevice

  itemsize = np_dtype.itemsize
  strides = tuple(s * itemsize for s in value.stride())
  return Tensor(
    TorchCudaBuffer.borrow_ptr(
      int(value.data_ptr()),
      tuple(value.shape),
      strides,
      np_dtype,
      cuda_cls.get(),
      owner=value,
      device_id=dev.index,
      check_device=_cuda_device_id is None,
    )
  )


def to_torch(value):
  if _TORCH is None:
    _ensure_torch()

  if isinstance(value, Tensor):
    value = value.values
  if isinstance(value, DeviceArray):
    dt = value.dtype
    if dt.kind == "V" and dt.name == "bfloat16":
      if hasattr(value._dev_buf, "to_dlpack"):
        return _TORCH_FROM_DLPACK(value)
      import cupy as cp

      bits = cp.ndarray(value.shape, dtype=cp.uint16, memptr=value.ensure_device().data, strides=value.strides)
      return _TORCH_FROM_DLPACK(bits).view(_TORCH_BFLOAT16)
    return _TORCH_FROM_DLPACK(value)
  arr = value if type(value) is np.ndarray else np.asarray(value)
  if not arr.flags.writeable or any(s < 0 for s in arr.strides):
    raise UnsupportedError("PyTorch output requires writable storage and non-negative strides")
  dt = arr.dtype
  if dt.kind == "V" and dt.name == "bfloat16":
    return _TORCH_FROM_NUMPY(arr.view(np.uint16)).view(_TORCH_BFLOAT16)
  return _TORCH_FROM_NUMPY(arr)


_STREAM_CACHE: dict[int, Any] = {}
_STREAM_STATE = threading.local()
_TORCH_CURRENT_STREAM = None


def torch_stream_active() -> bool:
  """Return True if this thread is already inside a :func:`torch_stream` context."""
  return getattr(_STREAM_STATE, "depth", 0) > 0


class _TorchStreamGuard:
  """Re-entrant context manager binding CuPy to PyTorch's active CUDA stream."""

  __slots__ = ("_active", "_prev_ptr", "_prev_stream", "_stream")

  def __enter__(self):
    global _TORCH_CURRENT_STREAM
    get_stream = _TORCH_CURRENT_STREAM
    if get_stream is None:
      import torch

      get_stream = _TORCH_CURRENT_STREAM = torch.cuda.current_stream
    ptr = int(get_stream().cuda_stream)
    st = _STREAM_STATE
    depth = getattr(st, "depth", 0)
    if depth > 0 and st.ptr == ptr:
      st.depth = depth + 1
      self._active = False
      return st.stream
    stream = _STREAM_CACHE.get(ptr)
    if stream is None:
      if len(_STREAM_CACHE) > 64:
        _STREAM_CACHE.clear()
      import cupy as cp

      stream = cp.cuda.ExternalStream(ptr)
      _STREAM_CACHE[ptr] = stream
    stream.__enter__()
    self._prev_ptr = getattr(st, "ptr", 0)
    self._prev_stream = getattr(st, "stream", None)
    st.depth = depth + 1
    st.ptr = ptr
    st.stream = stream
    self._stream = stream
    self._active = True
    return stream

  def __exit__(self, exc_type, exc_val, exc_tb):
    st = _STREAM_STATE
    st.depth -= 1
    if self._active:
      st.ptr = self._prev_ptr
      st.stream = self._prev_stream
      return self._stream.__exit__(exc_type, exc_val, exc_tb)
    return False


def torch_stream():
  """Run the compiled driver and export its outputs on the caller's active stream."""
  return _TorchStreamGuard()


def _other(x, other):
  if isinstance(other, Tensor):
    if x.dtype != other.values.dtype:
      raise TypeError("mixed tensor dtypes require an explicit cast")
    return other.values
  return other


def _is_half_float(dt):
  return (dt.kind == "f" and dt.itemsize == 2) or (dt.kind == "V" and dt.name == "bfloat16")


def _acc_array(a):
  return a.astype(np.float32) if _is_half_float(a.dtype) else a


def _to_float(a):
  return a if (a.dtype.kind == "f" or _is_half_float(a.dtype)) else a.astype(np.float32)


def _normalize_reduce_dim(dim):
  if isinstance(dim, tuple) and len(dim) == 0:
    return None
  return dim


def _unbroadcast_to(arr, target):
  out = arr
  extra = out.ndim - target.ndim
  if extra > 0:
    for _ in arr.shape[:extra]:
      out = np.sum(out, axis=0)
  for k, d in enumerate(target.shape):
    if d == 1:
      out = np.sum(out, axis=k, keepdims=True)
  return out


@_custom_vjp
def _torch_relu_arr(x):
  return np.maximum(x, 0)


def _torch_relu_fwd(x):
  return np.maximum(x, 0), x


def _torch_relu_bwd(x, g):
  return (np.where(x > 0, g, 0),)


_torch_relu_arr.defvjp(_torch_relu_fwd, _torch_relu_bwd)


@_custom_vjp
def _torch_sigmoid_arr(x):
  return 1.0 / (1.0 + np.exp(-x))


def _torch_sigmoid_fwd(x):
  y = 1.0 / (1.0 + np.exp(-x))
  return y, y


def _torch_sigmoid_bwd(y, g):
  return (g * y * (1.0 - y),)


_torch_sigmoid_arr.defvjp(_torch_sigmoid_fwd, _torch_sigmoid_bwd)


@_custom_vjp
def _torch_silu_arr(x):
  return x / (1.0 + np.exp(-x))


def _torch_silu_fwd(x):
  s = 1.0 / (1.0 + np.exp(-x))
  return x * s, (x, s)


def _torch_silu_bwd(res, g):
  x, s = res
  return (g * s * (1.0 + x * (1.0 - s)),)


_torch_silu_arr.defvjp(_torch_silu_fwd, _torch_silu_bwd)


@_custom_vjp
def _torch_clamp_min_arr(x, lo):
  return np.maximum(x, lo)


def _torch_clamp_min_fwd(x, lo):
  return np.maximum(x, lo), (x, lo)


def _torch_clamp_min_bwd(res, g):
  x, lo = res
  return (np.where(x > lo, g, 0), np.sum(np.where(x < lo, g, 0)))


_torch_clamp_min_arr.defvjp(_torch_clamp_min_fwd, _torch_clamp_min_bwd)


@_custom_vjp
def _torch_clamp_max_arr(x, hi):
  return np.minimum(x, hi)


def _torch_clamp_max_fwd(x, hi):
  return np.minimum(x, hi), (x, hi)


def _torch_clamp_max_bwd(res, g):
  x, hi = res
  return (np.where(x < hi, g, 0), np.sum(np.where(x > hi, g, 0)))


_torch_clamp_max_arr.defvjp(_torch_clamp_max_fwd, _torch_clamp_max_bwd)


@_custom_vjp
def _torch_clamp_both_arr(x, lo, hi):
  return np.minimum(np.maximum(x, lo), hi)


def _torch_clamp_both_fwd(x, lo, hi):
  return np.minimum(np.maximum(x, lo), hi), (x, lo, hi)


def _torch_clamp_both_bwd(res, g):
  x, lo, hi = res
  return (
    np.where((x > lo) & (x < hi), g, 0),
    np.sum(np.where(x < lo, g, 0)),
    np.sum(np.where(x > hi, g, 0)),
  )


_torch_clamp_both_arr.defvjp(_torch_clamp_both_fwd, _torch_clamp_both_bwd)


@_custom_vjp
def _torch_maximum_arr(a, b):
  return np.maximum(a, b)


def _torch_maximum_fwd(a, b):
  return np.maximum(a, b), (a, b)


def _torch_maximum_bwd(res, g):
  a, b = res
  half = g * 0.5
  nan_any = np.isnan(a) | np.isnan(b)
  eq = a == b
  da = np.where(a > b, g, np.where(eq, half, np.where(nan_any, g, 0)))
  db = np.where(b > a, g, np.where(eq, half, np.where(nan_any, g, 0)))
  return (_unbroadcast_to(da, a), _unbroadcast_to(db, b))


_torch_maximum_arr.defvjp(_torch_maximum_fwd, _torch_maximum_bwd)


@_custom_vjp
def _torch_minimum_arr(a, b):
  return np.minimum(a, b)


def _torch_minimum_fwd(a, b):
  return np.minimum(a, b), (a, b)


def _torch_minimum_bwd(res, g):
  a, b = res
  half = g * 0.5
  nan_any = np.isnan(a) | np.isnan(b)
  eq = a == b
  da = np.where(a < b, g, np.where(eq, half, np.where(nan_any, g, 0)))
  db = np.where(b < a, g, np.where(eq, half, np.where(nan_any, g, 0)))
  return (_unbroadcast_to(da, a), _unbroadcast_to(db, b))


_torch_minimum_arr.defvjp(_torch_minimum_fwd, _torch_minimum_bwd)


def _torch_view(arr, shape):
  a = np.asarray(arr)
  target = tuple(shape) if isinstance(shape, (tuple, list)) else (shape,)
  if a.shape == target:
    return a
  v = a.view()
  try:
    v.shape = target
  except AttributeError as err:
    raise RuntimeError(
      "view size is not compatible with input tensor's size and stride "
      "(at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead."
    ) from err
  return v


@_register(_torch_view, name="torch.Tensor.view")
def _torch_view_staged(el, arr, shape):
  from .lib import numpy_lib

  a = numpy_lib._arr(el, arr, "view")
  dims = el.shape_tuple(shape, "new shape")
  return el.reshape(a, dims, require_view=True)


def _torch_squeeze(arr, dim=None):
  a = np.asarray(arr)
  if dim is None:
    return np.squeeze(a)
  dims = (dim,) if isinstance(dim, (int, np.integer)) else tuple(dim)
  if a.ndim == 0:
    for d in dims:
      if int(d) not in (0, -1):
        raise IndexError(f"Dimension out of range (expected to be in range of [-1, 0], but got {d})")
    return a
  drop = []
  seen = set()
  for d in dims:
    k = int(d)
    if k < 0:
      k += a.ndim
    if not 0 <= k < a.ndim:
      raise IndexError(f"Dimension out of range (expected to be in range of [{-a.ndim}, {a.ndim - 1}], but got {d})")
    if k in seen:
      raise RuntimeError(f"dim {k} appears multiple times in the list of dims")
    seen.add(k)
    if a.shape[k] == 1:
      drop.append(k)
  return np.squeeze(a, axis=tuple(drop)) if drop else a


@_register(_torch_squeeze, name="torch.Tensor.squeeze")
def _torch_squeeze_staged(el, arr, dim=None):
  from .lib import numpy_lib
  from .syntax import ops
  from .syntax.ir import Const
  from .syntax.ops import I

  a = numpy_lib._arr(el, arr, "squeeze")
  if dim is None or (isinstance(dim, Const) and dim.value is None):
    return numpy_lib.squeeze(el, a, None)
  if a.rank == 0:
    raw = dim if isinstance(dim, tuple) else (dim,)
    for d in raw:
      val = el.static_int(d, "dim")
      if val not in (0, -1):
        el.check(
          ops.FALSE,
          "IndexError",
          f"Dimension out of range (expected to be in range of [-1, 0], but got {val})",
        )
    return a
  axes = numpy_lib._axes(el, dim, a.rank) or []
  drop: list[int] = []
  for k in axes:
    d = a.shape[k]
    if isinstance(d, Const):
      if d.value == 1:
        drop.append(k)
    elif not el.is_not_one(d):
      raise el.error(
        StaticValueError,
        f"squeeze() cannot tell at compile time whether dimension {k} has length 1 "
        "(the number of dimensions of the result must be known)",
      )
  if not drop:
    return a
  return numpy_lib.squeeze(el, a, tuple(Const(k, I) for k in drop))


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
    if isinstance(key, Tensor):
      return Tensor(np.asarray(self.values[key.values]))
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

  def __pow__(self, other):
    return Tensor(self.values ** _other(self.values, other))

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
    return Tensor(stop_gradient(self.values))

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
    result = np.asarray(np.sum(values, axis=dim, keepdims=keepdim))
    if values.dtype.itemsize == 2 and values.dtype.kind == "f":
      result = result.astype(values.dtype)
    return Tensor(result)

  def mean(self, dim=None, keepdim=False):
    if isinstance(dim, tuple) and len(dim) == 0:
      dim = None
    if self.values.dtype.kind != "f":
      raise TypeError("mean requires floating-point tensor data")
    return Tensor(np.asarray(np.mean(self.values, axis=dim, keepdims=keepdim)).astype(self.values.dtype))

  def relu(self):
    a = self.values
    if a.dtype.kind == "f" or _is_half_float(a.dtype):
      return Tensor(_torch_relu_arr(a))
    return Tensor(np.maximum(a, 0))

  def tanh(self):
    return Tensor(np.tanh(_to_float(self.values)))

  def exp(self):
    return Tensor(np.exp(_to_float(self.values)))

  def clone(self):
    return Tensor(self.values.copy())

  def contiguous(self):
    return Tensor(np.ascontiguousarray(self.values))

  def view(self, *shape):
    dims = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    return Tensor(_torch_view(self.values, dims))

  def squeeze(self, dim=None):
    return Tensor(_torch_squeeze(self.values, dim))

  def flatten(self, start_dim=0, end_dim=-1):
    a = self.values
    nd = a.ndim
    if nd == 0:
      if start_dim not in (0, -1) or end_dim not in (0, -1):
        raise IndexError("Dimension out of range")
      return Tensor(a.reshape((1,)))
    s = start_dim if start_dim >= 0 else nd + start_dim
    e = end_dim if end_dim >= 0 else nd + end_dim
    if s < 0 or s >= nd or e < 0 or e >= nd:
      raise IndexError("Dimension out of range")
    if s > e:
      raise RuntimeError("flatten() has invalid args: start_dim cannot come after end_dim")
    mid = 1
    for i in range(s, e + 1):
      mid = mid * a.shape[i]
    return Tensor(a.reshape(a.shape[:s] + (mid,) + a.shape[e + 1 :]))

  def expand(self, *sizes):
    dims = sizes[0] if len(sizes) == 1 and isinstance(sizes[0], (tuple, list)) else sizes
    a = self.values
    pad = len(dims) - a.ndim
    if pad < 0:
      raise ValueError("expand: number of sizes must be >= tensor ndim")
    target = ()
    for i, d in enumerate(dims):
      if i < pad:
        if d == -1:
          raise ValueError("expand: cannot use -1 for a newly prepended dimension")
        target = target + (d,)
      else:
        src_dim = a.shape[i - pad]
        if d == -1:
          target = target + (src_dim,)
        else:
          if src_dim != 1 and src_dim != d:
            raise ValueError("expand: target size must match existing size or expand from size 1")
          target = target + (d,)
    return Tensor(np.broadcast_to(a, target))

  def masked_fill(self, mask, value):
    return Tensor(np.where(mask.values, value, self.values))

  def clamp(self, min=None, max=None):
    a = self.values
    is_f = a.dtype.kind == "f" or _is_half_float(a.dtype)
    if min is not None and max is not None:
      lo = _other(a, min)
      hi = _other(a, max)
      if is_f and not isinstance(min, Tensor) and not isinstance(max, Tensor):
        return Tensor(_torch_clamp_both_arr(a, np.asarray(lo, dtype=a.dtype), np.asarray(hi, dtype=a.dtype)))
      return Tensor(np.minimum(np.maximum(a, lo), hi))
    if min is not None:
      lo = _other(a, min)
      if is_f and not isinstance(min, Tensor):
        return Tensor(_torch_clamp_min_arr(a, np.asarray(lo, dtype=a.dtype)))
      return Tensor(np.maximum(a, lo))
    if max is not None:
      hi = _other(a, max)
      if is_f and not isinstance(max, Tensor):
        return Tensor(_torch_clamp_max_arr(a, np.asarray(hi, dtype=a.dtype)))
      return Tensor(np.minimum(a, hi))
    return Tensor(a)

  def rsqrt(self):
    return Tensor(1.0 / np.sqrt(_to_float(self.values)))

  def sigmoid(self):
    a = _to_float(self.values)
    out_dt = a.dtype
    acc = _acc_array(a)
    y = _torch_sigmoid_arr(acc)
    return Tensor(y.astype(out_dt) if y.dtype != out_dt else y)

  def silu(self):
    return silu(self)

  def gelu(self, approximate="none"):
    return gelu(self, approximate=approximate)

  def abs(self):
    return Tensor(np.abs(self.values))

  def sqrt(self):
    return Tensor(np.sqrt(_to_float(self.values)))

  def log(self):
    return Tensor(np.log(_to_float(self.values)))

  def tril(self, diagonal=0):
    return tril(self, diagonal=diagonal)

  def triu(self, diagonal=0):
    return triu(self, diagonal=diagonal)

  def var(self, dim=None, unbiased=True, keepdim=False, *, correction=None):
    dim = _normalize_reduce_dim(dim)
    ddof = (1 if unbiased else 0) if correction is None else correction
    a = self.values
    m = np.mean(a, axis=dim, keepdims=True)
    d = a - m
    if dim is None:
      n = a.size
    elif isinstance(dim, tuple):
      n = 1
      for ax in dim:
        n = n * a.shape[ax]
    else:
      n = a.shape[dim]
    denom = max(n - ddof, 0)
    v = np.sum(d * d, axis=dim, keepdims=keepdim) / denom
    return Tensor(np.asarray(v).astype(a.dtype))

  def std(self, dim=None, unbiased=True, keepdim=False, *, correction=None):
    return Tensor(np.sqrt(self.var(dim=dim, unbiased=unbiased, keepdim=keepdim, correction=correction).values))

  def prod(self, dim=None, keepdim=False):
    dim = _normalize_reduce_dim(dim)
    return Tensor(np.asarray(np.prod(self.values, axis=dim, keepdims=keepdim)))

  def argmax(self, dim=None, keepdim=False):
    return Tensor(np.asarray(np.argmax(self.values, axis=dim, keepdims=keepdim)))

  def argmin(self, dim=None, keepdim=False):
    return Tensor(np.asarray(np.argmin(self.values, axis=dim, keepdims=keepdim)))

  def any(self, dim=None, keepdim=False):
    dim = _normalize_reduce_dim(dim)
    return Tensor(np.asarray(np.any(self.values, axis=dim, keepdims=keepdim)))

  def all(self, dim=None, keepdim=False):
    dim = _normalize_reduce_dim(dim)
    return Tensor(np.asarray(np.all(self.values, axis=dim, keepdims=keepdim)))

  def float(self):
    return Tensor(self.values.astype(np.float32))

  def double(self):
    return Tensor(self.values.astype(np.float64))

  def half(self):
    return Tensor(self.values.astype(np.float16))

  def bfloat16(self):
    import ml_dtypes

    return Tensor(self.values.astype(np.dtype(ml_dtypes.bfloat16)))

  def int(self):
    return Tensor(self.values.astype(np.int32))

  def long(self):
    return Tensor(self.values.astype(np.int64))

  def bool(self):
    return Tensor(self.values.astype(np.bool_))

  def to(self, *args, **kwargs):
    dtype = kwargs.get("dtype")
    if dtype is None and args:
      first = args[0]
      if isinstance(first, Tensor):
        return Tensor(self.values.astype(first.values.dtype))
      np_dt = _torch_to_np_dtype(first)
      if np_dt is not None:
        dtype = np_dt
      else:
        import torch

        if first == torch.bfloat16:
          return self.bfloat16()
    if dtype is not None:
      import torch

      if dtype == torch.bfloat16:
        return self.bfloat16()
      np_dt = _torch_to_np_dtype(dtype)
      if np_dt is None:
        np_dt = np.dtype(dtype)
      return Tensor(self.values.astype(np_dt))
    return Tensor(self.values.copy()) if kwargs.get("copy") else self

  def div(self, other, *, rounding_mode=None):
    return div(self, other, rounding_mode=rounding_mode)

  def pow(self, exponent):
    return pow(self, exponent)

  def maximum(self, other):
    return maximum(self, other)

  def minimum(self, other):
    return minimum(self, other)

  def cumsum(self, dim, dtype=None):
    return cumsum(self, dim, dtype=dtype)

  def mm(self, mat2):
    return mm(self, mat2)

  def bmm(self, mat2):
    return bmm(self, mat2)

  def mv(self, vec):
    return mv(self, vec)

  def dot(self, tensor):
    return dot(self, tensor)

  def gather(self, dim, index):
    return gather(self, dim, index)

  def index_select(self, dim, index):
    return index_select(self, dim, index)

  def scatter_add(self, dim, index, src):
    return scatter_add(self, dim, index, src)

  def index_add(self, dim, index, source, *, alpha=1):
    return index_add(self, dim, index, source, alpha=alpha)

  def chunk(self, chunks, dim=0):
    return chunk(self, chunks, dim=dim)

  def split(self, split_size_or_sections, dim=0):
    return split(self, split_size_or_sections, dim=dim)


def linear(input, weight, bias=None):
  x = input @ weight.T
  return x if bias is None else x + bias


def relu(input, inplace=False):
  if inplace:
    raise ValueError("inplace=True is unsupported")
  return input.relu()


def _softmax_core(input, dim, *, log: bool, dtype=None):
  a = input.values
  if dtype is not None:
    np_dt = _torch_to_np_dtype(dtype)
    if np_dt is None:
      import torch

      if dtype == torch.bfloat16:
        import ml_dtypes

        np_dt = np.dtype(ml_dtypes.bfloat16)
      else:
        np_dt = np.dtype(dtype)
    out_dt = np_dt
  else:
    out_dt = a.dtype

  if a.ndim == 0:
    if dim != 0 and dim != -1:
      raise IndexError("Dimension out of range")
    val = np.zeros((), dtype=out_dt) if log else np.ones((), dtype=out_dt)
    return Tensor(val)

  d = dim if dim >= 0 else a.ndim + dim
  if d < 0 or d >= a.ndim:
    raise IndexError("Dimension out of range")
  if a.shape[d] == 0:
    return Tensor(np.empty(a.shape, dtype=out_dt))

  acc = _acc_array(a)
  shifted = acc - np.max(acc, axis=d, keepdims=True)
  if log:
    result = shifted - np.log(np.sum(np.exp(shifted), axis=d, keepdims=True))
  else:
    e = np.exp(shifted)
    result = e / np.sum(e, axis=d, keepdims=True)
  return Tensor(result.astype(out_dt) if result.dtype != out_dt else result)


def softmax(input, dim, _stacklevel=3, dtype=None):
  return _softmax_core(input, dim, log=False, dtype=dtype)


def add(input, other, *, alpha=1):
  return input + other * alpha


def sub(input, other, *, alpha=1):
  return input - other * alpha


def mul(input, other):
  return input * other


def matmul(input, other):
  return input @ other


def div(input, other, *, rounding_mode=None):
  a = input.values
  b = _other(a, other)
  if rounding_mode is None:
    if a.dtype.kind == "f":
      return Tensor(a / b)
    af = a.astype(np.float32)
    bf = b.astype(np.float32) if isinstance(other, Tensor) else np.float32(b)
    return Tensor(af / bf)
  if rounding_mode == "floor":
    return Tensor(np.floor_divide(a, b).astype(a.dtype))
  if rounding_mode == "trunc":
    if a.dtype.kind == "f":
      return Tensor(np.trunc(a / b).astype(a.dtype))
    q = np.floor_divide(a, b)
    if a.dtype.kind == "u":
      return Tensor(q.astype(a.dtype))
    rem = np.remainder(a, b)
    diff_sign = (a < 0) != (b < 0)
    adj = np.where((rem != 0) & diff_sign, 1, 0)
    return Tensor((q + adj).astype(a.dtype))
  raise ValueError(f"unsupported rounding_mode {rounding_mode!r}")


def pow(input, exponent):  # noqa: A001
  if isinstance(input, Tensor):
    return Tensor(input.values ** _other(input.values, exponent))
  return Tensor(input**exponent.values)


def maximum(input, other):
  a = input.values
  b = _other(a, other)
  if isinstance(other, Tensor) and (a.dtype.kind == "f" or _is_half_float(a.dtype)):
    return Tensor(_torch_maximum_arr(a, b))
  return Tensor(np.maximum(a, b))


def minimum(input, other):
  a = input.values
  b = _other(a, other)
  if isinstance(other, Tensor) and (a.dtype.kind == "f" or _is_half_float(a.dtype)):
    return Tensor(_torch_minimum_arr(a, b))
  return Tensor(np.minimum(a, b))


def cumsum(input, dim, *, dtype=None):
  a = input.values
  if dtype is None:
    if a.dtype.kind in ("b", "i", "u") and a.dtype != np.int64:
      return Tensor(np.cumsum(a.astype(np.int64), axis=dim))
    return Tensor(np.cumsum(a, axis=dim))
  return Tensor(np.cumsum(a.astype(dtype), axis=dim))


def mm(input, mat2):
  if input.ndim != 2 or mat2.ndim != 2:
    raise ValueError("mm expects 2D matrices")
  return input @ mat2


def bmm(input, mat2):
  if input.ndim != 3 or mat2.ndim != 3:
    raise ValueError("bmm expects 3D tensors")
  return input @ mat2


def mv(input, vec):
  if input.ndim != 2 or vec.ndim != 1:
    raise ValueError("mv expects a 2D matrix and 1D vector")
  return input @ vec


def dot(input, tensor):
  if input.ndim != 1 or tensor.ndim != 1:
    raise ValueError("dot expects 1D tensors")
  return Tensor(np.asarray(np.dot(input.values, _other(input.values, tensor))))


def mse_loss(input, target, size_average=None, reduce=None, reduction="mean"):
  if size_average is not None or reduce is not None:
    raise ValueError("legacy size_average and reduce arguments are unsupported")
  diff = input.values - _other(input.values, target)
  sq = diff * diff
  if reduction == "none":
    return Tensor(sq)
  if reduction == "sum":
    return Tensor(np.asarray(np.sum(sq)).astype(input.values.dtype))
  if reduction == "mean":
    return Tensor(np.asarray(np.mean(sq)).astype(input.values.dtype))
  raise ValueError(f"unknown mse_loss reduction {reduction!r}")


def pad(input, pad, mode="constant", value=None):
  if mode != "constant":
    raise ValueError(f"F.pad currently supports mode='constant', got {mode!r}")
  a = input.values
  nd = a.ndim
  if len(pad) % 2 != 0 or len(pad) // 2 > nd:
    raise ValueError("pad length must be even and at most 2 * input.ndim")
  k = len(pad) // 2
  out_shape = ()
  src_slices = ()
  dst_slices = ()
  for ax in range(nd):
    n = a.shape[ax]
    rev = nd - 1 - ax
    if rev < k:
      pl = pad[2 * rev]
      pr = pad[2 * rev + 1]
      out_n = n + pl + pr
      if out_n < 0:
        raise ValueError("padded dimension cannot be negative")
      src_lo = -pl if pl < 0 else 0
      src_hi = n + pr if pr < 0 else n
      dst_lo = pl if pl > 0 else 0
      dst_hi = dst_lo + (src_hi - src_lo)
      out_shape = out_shape + (out_n,)
      src_slices = src_slices + (slice(src_lo, src_hi),)
      dst_slices = dst_slices + (slice(dst_lo, dst_hi),)
    else:
      out_shape = out_shape + (n,)
      src_slices = src_slices + (slice(None),)
      dst_slices = dst_slices + (slice(None),)
  fill_val = 0 if value is None else value
  if fill_val == 0:
    out = np.zeros(out_shape, dtype=a.dtype)
  else:
    out = np.full(out_shape, fill_val, dtype=a.dtype)
  out[dst_slices] = a[src_slices]
  return Tensor(out)


def gather(input, dim, index):
  a = input.values
  idx = index.values
  if a.ndim != idx.ndim:
    raise ValueError("gather requires input and index to have the same number of dimensions")
  d = dim if dim >= 0 else a.ndim + dim
  coords = ()
  for k in range(a.ndim):
    if k == d:
      coords = coords + (idx,)
    else:
      sh = ()
      for m in range(a.ndim):
        sh = sh + (idx.shape[k] if m == k else 1,)
      coords = coords + (np.arange(idx.shape[k]).reshape(sh),)
  return Tensor(a[coords])


def index_select(input, dim, index):
  a = input.values
  idx = index.values
  if idx.ndim > 1:
    raise ValueError("index_select expects a 1D index tensor")
  if idx.ndim == 0:
    idx = idx.reshape((1,))
  d = dim if dim >= 0 else a.ndim + dim
  sl = ()
  for k in range(a.ndim):
    sl = sl + (idx if k == d else slice(None),)
  return Tensor(a[sl])


def scatter_add(input, dim, index, src):
  a = input.values
  idx = index.values
  s = _other(a, src)
  if a.ndim != idx.ndim or a.ndim != s.ndim:
    raise ValueError("scatter_add requires input, index, and src to have the same rank")
  d = dim if dim >= 0 else a.ndim + dim
  s_sl = ()
  for k in range(a.ndim):
    s_sl = s_sl + (slice(0, idx.shape[k]),)
  s_sub = s[s_sl]
  strides = ()
  for k in range(a.ndim):
    st = 1
    for m in range(k + 1, a.ndim):
      st = st * a.shape[m]
    strides = strides + (st,)
  flat_idx = idx * strides[d]
  for k in range(a.ndim):
    if k != d:
      sh = ()
      for m in range(a.ndim):
        sh = sh + (idx.shape[k] if m == k else 1,)
      flat_idx = flat_idx + np.arange(idx.shape[k]).reshape(sh) * strides[k]
  delta = _scatter_add(a.size, flat_idx.reshape((-1,)), s_sub.reshape((-1,))).reshape(a.shape)
  return Tensor(a + delta)


def index_add(input, dim, index, source, *, alpha=1):
  a = input.values
  idx = index.values
  s = _other(a, source)
  if idx.ndim != 1:
    raise ValueError("index_add expects a 1D index tensor")
  if a.ndim != s.ndim:
    raise ValueError("index_add requires input and source to have the same rank")
  d = dim if dim >= 0 else a.ndim + dim
  if alpha != 1:
    s = s * alpha
  idx_sh = ()
  for m in range(a.ndim):
    idx_sh = idx_sh + (idx.shape[0] if m == d else 1,)
  idx_b = np.broadcast_to(idx.reshape(idx_sh), s.shape)
  strides = ()
  for k in range(a.ndim):
    st = 1
    for m in range(k + 1, a.ndim):
      st = st * a.shape[m]
    strides = strides + (st,)
  flat_idx = idx_b * strides[d]
  for k in range(a.ndim):
    if k != d:
      sh = ()
      for m in range(a.ndim):
        sh = sh + (s.shape[k] if m == k else 1,)
      flat_idx = flat_idx + np.arange(s.shape[k]).reshape(sh) * strides[k]
  delta = _scatter_add(a.size, flat_idx.reshape((-1,)), s.reshape((-1,))).reshape(a.shape)
  return Tensor(a + delta)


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
  acc = _acc_array(a)
  rows = acc.reshape(a.shape[: -len(shape)] + (size,))
  delta = rows - np.mean(rows, axis=-1, keepdims=True)
  normalized = (delta / np.sqrt(np.mean(delta * delta, axis=-1, keepdims=True) + eps)).reshape(a.shape)
  if weight is not None:
    if weight.shape != shape:
      raise ValueError("layer normalization weight has the wrong shape")
    normalized = normalized * _acc_array(weight.values)
  if bias is not None:
    if bias.shape != shape:
      raise ValueError("layer normalization bias has the wrong shape")
    normalized = normalized + _acc_array(bias.values)
  return Tensor(normalized.astype(a.dtype) if normalized.dtype != a.dtype else normalized)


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
  cond = condition.values
  in_t = isinstance(input, Tensor)
  ot_t = isinstance(other, Tensor)
  if in_t and ot_t:
    a = input.values
    b = _other(a, other)
    return Tensor(np.where(cond, a, b))
  if in_t:
    a = input.values
    return Tensor(np.where(cond, a, np.asarray(other, dtype=a.dtype)))
  if ot_t:
    b = other.values
    return Tensor(np.where(cond, np.asarray(input, dtype=b.dtype), b))
  dt = np.float32 if isinstance(input, float) or isinstance(other, float) else np.int64
  return Tensor(np.where(cond, np.asarray(input, dtype=dt), np.asarray(other, dtype=dt)))


def amax(input, dim=None, keepdim=False):
  dim = _normalize_reduce_dim(dim)
  return Tensor(np.asarray(np.max(input.values, axis=dim, keepdims=keepdim)))


def amin(input, dim=None, keepdim=False):
  dim = _normalize_reduce_dim(dim)
  return Tensor(np.asarray(np.min(input.values, axis=dim, keepdims=keepdim)))


def stack(tensors, dim=0):
  return Tensor(np.stack(tuple(t.values for t in tensors), axis=dim))


def cat(tensors, dim=0):
  return Tensor(np.concatenate(tuple(t.values for t in tensors), axis=dim))


def reshape(input, shape):
  return input.reshape(shape)


def permute(input, dims):
  return input.permute(dims)


def rms_norm(input, normalized_shape, weight=None, eps=None):
  a = input.values
  shape = (normalized_shape,) if isinstance(normalized_shape, int) else normalized_shape
  size = 1
  for i, width in enumerate(shape):
    if a.shape[a.ndim - len(shape) + i] != width:
      raise ValueError("normalized shape does not match input")
    size *= width
  acc = _acc_array(a)
  if eps is None:
    eps_v = 2.220446049250313e-16 if acc.dtype == np.float64 else 1.1920928955078125e-7
  else:
    eps_v = eps
  rows = acc.reshape(a.shape[: -len(shape)] + (size,))
  inv_rms = 1.0 / np.sqrt(np.mean(rows * rows, axis=-1, keepdims=True) + eps_v)
  normed = (rows * inv_rms).reshape(a.shape)
  if weight is not None:
    normed = normed * _acc_array(weight.values)
  return Tensor(normed.astype(a.dtype) if normed.dtype != a.dtype else normed)


def group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):
  a = input.values
  n, c = a.shape[0], a.shape[1]
  rest = a.shape[2:]
  g_size = c // num_groups
  tail = 1
  for d in rest:
    tail *= d
  acc = _acc_array(a)
  grouped = acc.reshape((n, num_groups, g_size * tail))
  delta = grouped - np.mean(grouped, axis=-1, keepdims=True)
  normed = (delta / np.sqrt(np.mean(delta * delta, axis=-1, keepdims=True) + eps)).reshape(a.shape)
  if weight is not None:
    w_shape = (1, c) + (1,) * len(rest)
    normed = normed * _acc_array(weight.values).reshape(w_shape)
  if bias is not None:
    b_shape = (1, c) + (1,) * len(rest)
    normed = normed + _acc_array(bias.values).reshape(b_shape)
  return Tensor(normed.astype(a.dtype) if normed.dtype != a.dtype else normed)


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
  if groups != 1:
    raise ValueError("conv1d currently supports groups=1")
  st = stride[0] if isinstance(stride, tuple) else stride
  pad = padding[0] if isinstance(padding, tuple) else padding
  dil = dilation[0] if isinstance(dilation, tuple) else dilation
  x = input.values
  w = weight.values
  n, cin, l_in = x.shape
  cout, _wc, k = w.shape
  l_out = (l_in + 2 * pad - dil * (k - 1) - 1) // st + 1
  if pad > 0:
    x_pad = np.zeros((n, cin, l_in + 2 * pad), dtype=x.dtype)
    x_pad[:, :, pad : pad + l_in] = x
  else:
    x_pad = x
  # Gather (n, cin, k, l_out) then contract (cin, k) with w (cout, cin, k) -> (n, cout, l_out)
  t_idx = np.arange(l_out)[None, :] * st + np.arange(k)[:, None] * dil
  cols = x_pad[:, :, t_idx]  # (n, cin, k, l_out)
  cols_2d = cols.transpose((0, 3, 1, 2)).reshape((n * l_out, cin * k))
  w_2d = w.reshape((cout, cin * k))
  out = (cols_2d @ w_2d.T).reshape((n, l_out, cout)).transpose((0, 2, 1))
  if bias is not None:
    out = out + bias.values[None, :, None]
  return Tensor(out)


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
  if groups != 1:
    raise ValueError("conv2d currently supports groups=1")
  sh, sw = stride if isinstance(stride, tuple) else (stride, stride)
  ph, pw = padding if isinstance(padding, tuple) else (padding, padding)
  dh, dw = dilation if isinstance(dilation, tuple) else (dilation, dilation)
  x = input.values
  w = weight.values
  n, cin, h_in, w_in = x.shape
  cout, _wc, kh, kw = w.shape
  h_out = (h_in + 2 * ph - dh * (kh - 1) - 1) // sh + 1
  w_out = (w_in + 2 * pw - dw * (kw - 1) - 1) // sw + 1
  if ph > 0 or pw > 0:
    x_pad = np.zeros((n, cin, h_in + 2 * ph, w_in + 2 * pw), dtype=x.dtype)
    x_pad[:, :, ph : ph + h_in, pw : pw + w_in] = x
  else:
    x_pad = x
  hi = np.arange(h_out)[:, None, None, None] * sh + np.arange(kh)[None, None, :, None] * dh
  wi = np.arange(w_out)[None, :, None, None] * sw + np.arange(kw)[None, None, None, :] * dw
  cols = x_pad[:, :, hi, wi]  # (n, cin, h_out, w_out, kh, kw)
  cols_2d = cols.transpose((0, 2, 3, 1, 4, 5)).reshape((n * h_out * w_out, cin * kh * kw))
  w_2d = w.reshape((cout, cin * kh * kw))
  out = (cols_2d @ w_2d.T).reshape((n, h_out, w_out, cout)).transpose((0, 3, 1, 2))
  if bias is not None:
    out = out + bias.values[None, :, None, None]
  return Tensor(out)


def sigmoid(input):
  return input.sigmoid()


def clamp(input, min=None, max=None):
  return input.clamp(min=min, max=max)


def rsqrt(input):
  return input.rsqrt()


def tril(input, diagonal=0):
  a = input.values
  h, w = a.shape[-2], a.shape[-1]
  mask = np.arange(w)[None, :] <= np.arange(h)[:, None] + diagonal
  return Tensor(np.where(mask, a, 0))


def triu(input, diagonal=0):
  a = input.values
  h, w = a.shape[-2], a.shape[-1]
  mask = np.arange(w)[None, :] >= np.arange(h)[:, None] + diagonal
  return Tensor(np.where(mask, a, 0))


def chunk(input, chunks, dim=0):
  a = input.values
  d = dim if dim >= 0 else a.ndim + dim
  n = a.shape[d]
  step = (n + chunks - 1) // chunks
  out = []
  pos = 0
  while pos < n:
    end = pos + step if pos + step < n else n
    sl = [slice(None)] * a.ndim
    sl[d] = slice(pos, end)
    out.append(Tensor(a[tuple(sl)]))
    pos = end
  return tuple(out)


def split(input, split_size_or_sections, dim=0):
  a = input.values
  d = dim if dim >= 0 else a.ndim + dim
  n = a.shape[d]
  out = []
  pos = 0
  if isinstance(split_size_or_sections, int):
    step = split_size_or_sections
    while pos < n:
      end = pos + step if pos + step < n else n
      sl = [slice(None)] * a.ndim
      sl[d] = slice(pos, end)
      out.append(Tensor(a[tuple(sl)]))
      pos = end
  else:
    for sec in split_size_or_sections:
      end = pos + sec
      sl = [slice(None)] * a.ndim
      sl[d] = slice(pos, end)
      out.append(Tensor(a[tuple(sl)]))
      pos = end
  return tuple(out)


def einsum(equation, *operands):
  if len(operands) == 1 and isinstance(operands[0], (list, tuple)):
    operands = tuple(operands[0])
  return Tensor(np.einsum(equation, *(op.values for op in operands)))


def tensordot(a, b, dims=2):
  return Tensor(np.tensordot(a.values, b.values, axes=dims))


def log_softmax(input, dim, _stacklevel=3, dtype=None):
  return _softmax_core(input, dim, log=True, dtype=dtype)


def silu(input, inplace=False):
  if inplace:
    raise ValueError("inplace SiLU is unsupported")
  x = _to_float(input.values)
  out_dt = x.dtype
  acc = _acc_array(x)
  y = _torch_silu_arr(acc)
  return Tensor(y.astype(out_dt) if y.dtype != out_dt else y)


def gelu(input, approximate="none"):
  x = input.values
  if approximate == "tanh":
    return Tensor(_nn.gelu(x))
  if approximate != "none":
    raise ValueError("unknown GELU approximation")
  return Tensor(0.5 * x * (1 + _erf(x * 0.7071067811865476)))


def dropout(input, p=0.5, training=True, inplace=False):
  if p < 0 or p > 1:
    raise ValueError("dropout probability must be in [0, 1]")
  if inplace or (training and 0 < p < 1):
    raise ValueError("compiled dropout requires inference or a deterministic probability")
  if training and p == 1:
    return Tensor(np.zeros_like(input.values))
  return input


def scaled_dot_product_attention(
  query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False
):
  if dropout_p != 0 or enable_gqa:
    raise ValueError("stochastic or grouped-query attention is unsupported")
  if is_causal and attn_mask is not None:
    raise ValueError("causal attention takes no additional mask")
  q, k, v = query.values, key.values, value.values
  out_dt = q.dtype
  if k.shape[-2] == 0:
    return Tensor(np.zeros(q.shape[:-1] + (v.shape[-1],), dtype=out_dt))
  q_acc = _acc_array(q)
  k_acc = _acc_array(k)
  v_acc = _acc_array(v)
  if scale is None:
    sc = np.float32(q.shape[-1] ** -0.5) if q_acc.dtype == np.float32 else (q.shape[-1] ** -0.5)
  else:
    sc = scale
  scaled = np.matmul(q_acc, np.swapaxes(k_acc, -1, -2)) * sc
  if is_causal:
    allowed = np.arange(k.shape[-2])[None, :] <= np.arange(q.shape[-2])[:, None]
    scaled = np.where(allowed, scaled, -np.inf)
    peak = np.max(scaled, axis=-1, keepdims=True)
    e = np.exp(scaled - peak)
    out = np.matmul(e / np.sum(e, axis=-1, keepdims=True), v_acc)
    return Tensor(out.astype(out_dt) if out.dtype != out_dt else out)
  if attn_mask is None:
    peak = np.max(scaled, axis=-1, keepdims=True)
    e = np.exp(scaled - peak)
    out = np.matmul(e / np.sum(e, axis=-1, keepdims=True), v_acc)
    return Tensor(out.astype(out_dt) if out.dtype != out_dt else out)
  m = attn_mask.values
  if m.dtype == np.bool_:
    scaled = np.where(m, scaled, -np.inf)
    peak = np.max(scaled, axis=-1, keepdims=True)
    e = np.exp(scaled - np.where(peak == -np.inf, 0, peak))
    total = np.sum(e, axis=-1, keepdims=True)
    out = np.matmul(e / np.where(total == 0, 1, total), v_acc)
    return Tensor(out.astype(out_dt) if out.dtype != out_dt else out)
  scaled = scaled + _acc_array(m)
  peak = np.max(scaled, axis=-1, keepdims=True)
  e = np.exp(scaled - np.where(peak == -np.inf, 0, peak))
  total = np.sum(e, axis=-1, keepdims=True)
  out = np.matmul(e / np.where(total == 0, 1, total), v_acc)
  return Tensor(out.astype(out_dt) if out.dtype != out_dt else out)


def _class_index(label, classes, ignored):
  if label == ignored:
    return 0
  if label < 0 or label >= classes:
    raise ValueError("cross_entropy target out of range")
  return label


def cross_entropy(
  input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean", label_smoothing=0.0
):
  if weight is not None or size_average is not None or reduce is not None or label_smoothing != 0:
    raise ValueError("weighted, smoothed and legacy cross-entropy options are unsupported")
  x, labels = input.values, target.values
  if x.ndim != 2 or labels.ndim != 1 or labels.dtype != np.int64 or len(labels) != len(x):
    raise ValueError("cross_entropy expects (N,C) logits and (N,) int64 class indices")
  keep = labels != ignore_index
  indices = _map(_class_index, labels, x.shape[1], ignore_index)
  shifted = x - np.max(x, axis=1, keepdims=True)
  log_denom = np.log(np.sum(np.exp(shifted), axis=1))
  picked = shifted[np.arange(x.shape[0]), indices]
  neg_losses = picked - log_denom
  losses = np.where(keep, -neg_losses, 0)
  if reduction == "none":
    return Tensor(losses)
  if reduction == "sum":
    return Tensor(np.asarray(np.sum(losses)))
  if reduction != "mean":
    raise ValueError("unknown cross_entropy reduction")
  # Preserve both reductions as tensors through the quotient and its pullback.
  total = np.sum(losses, axis=0, keepdims=True)
  count = np.sum(keep, axis=0, keepdims=True).astype(x.dtype)
  return Tensor((total / count).reshape(()))


def _register_optional_torch():
  import torch

  from . import prims as _prims
  from .lib.core import register, source
  from .ndtypes import BFloat16, Bool, Float16, Float32, Float64, Int8, Int16, Int32, Int64, UInt8
  from .syntax import ops as _ops
  from .syntax.ir import Const
  from .syntax.values import FixedListVal, ListVal, PyFunc, TypeVal

  _UF = _prims.UFUNCS

  torch_elt_map = {
    torch.float16: Float16,
    torch.bfloat16: BFloat16,
    torch.float32: Float32,
    torch.float64: Float64,
    torch.int8: Int8,
    torch.int16: Int16,
    torch.int32: Int32,
    torch.int64: Int64,
    torch.uint8: UInt8,
    torch.bool: Bool,
  }

  def resolve_elt(el, dtype, default):
    if dtype is None:
      return default
    if isinstance(dtype, TypeVal):
      return dtype.type.strong
    if dtype in torch_elt_map:
      return torch_elt_map[dtype]
    raise el.error(UnsupportedError, f"unsupported torch dtype {dtype!r}")

  def check_creation_kwargs(el, name, out=None, requires_grad=False):
    if out is not None:
      raise el.error(UnsupportedError, f"torch.{name}(out=...) is unsupported")
    if requires_grad is not False and el.static_bool(requires_grad, "requires_grad"):
      raise el.error(UnsupportedError, f"torch.{name}(requires_grad=True) is unsupported inside compiled code")

  def parse_size(el, args, size_kw, name):
    if size_kw is not None:
      if args:
        raise el.error(TypeError, f"torch.{name}() received both positional size and size= keyword")
      raw = size_kw
    elif len(args) == 1 and isinstance(args[0], (tuple, list, ListVal, FixedListVal)):
      raw = args[0]
    else:
      raw = tuple(args)
    return el.check_dims(el.shape_tuple(raw, f"size for torch.{name}"))

  def make_factory(name, np_fn):
    def lower(el, *args, size=None, out=None, dtype=None, layout=None, device=None, requires_grad=False):
      _ = (layout, device)
      check_creation_kwargs(el, name, out=out, requires_grad=requires_grad)
      dims = parse_size(el, args, size, name)
      elt = resolve_elt(el, dtype, Float32)
      return Tensor(el.call(np_fn, [dims, el.type_val(elt)]))

    return lower

  for name, np_fn in (("zeros", np.zeros), ("ones", np.ones), ("empty", np.empty)):
    register(getattr(torch, name), name="torch." + name)(make_factory(name, np_fn))

  @register(torch.full, name="torch.full")
  def _full(el, size, fill_value, *, out=None, dtype=None, layout=None, device=None, requires_grad=False):
    _ = (layout, device)
    check_creation_kwargs(el, "full", out=out, requires_grad=requires_grad)
    dims = el.check_dims(el.shape_tuple(size, "size for torch.full"))
    fv = el.as_scalar(fill_value, "fill_value")
    if dtype is None:
      default_elt = Bool if fv.type.kind == "b" else (Float32 if fv.type.kind == "f" else Int64)
    else:
      default_elt = Float32
    elt = resolve_elt(el, dtype, default_elt)
    return Tensor(el.call(np.full, [dims, fv, el.type_val(elt)]))

  @register(torch.arange, name="torch.arange")
  def _arange(
    el, *args, start=None, end=None, step=None, out=None, dtype=None, layout=None, device=None, requires_grad=False
  ):
    _ = (layout, device)
    check_creation_kwargs(el, "arange", out=out, requires_grad=requires_grad)
    if len(args) == 1:
      if end is None and start is None:
        start_v, end_v, step_v = Const(0, Int64), args[0], Const(1, Int64) if step is None else step
      elif end is not None and start is None:
        start_v, end_v, step_v = args[0], end, Const(1, Int64) if step is None else step
      else:
        raise el.error(TypeError, "torch.arange() got conflicting positional and keyword bounds")
    elif len(args) == 2:
      start_v, end_v, step_v = args[0], args[1], Const(1, Int64) if step is None else step
    elif len(args) == 3:
      start_v, end_v, step_v = args[0], args[1], args[2]
    elif len(args) == 0 and end is not None:
      start_v = Const(0, Int64) if start is None else start
      end_v = end
      step_v = Const(1, Int64) if step is None else step
    else:
      raise el.error(TypeError, "torch.arange() expects (end), (start, end), or (start, end, step)")
    parts = [el.as_scalar(v, "arange argument") for v in (start_v, end_v, step_v)]
    default_elt = Float32 if any(p.type.kind == "f" for p in parts) else Int64
    elt = resolve_elt(el, dtype, default_elt)
    return Tensor(el.call(np.arange, [parts[0], parts[1], parts[2], el.type_val(elt)]))

  @register(torch.linspace, name="torch.linspace")
  def _linspace(el, start, end, steps, *, out=None, dtype=None, layout=None, device=None, requires_grad=False):
    _ = (layout, device)
    check_creation_kwargs(el, "linspace", out=out, requires_grad=requires_grad)
    elt = resolve_elt(el, dtype, Float32)
    arr = el.call(np.linspace, [start, end, steps])
    return Tensor(el.cast_array(arr, elt))

  def make_like(name, np_fn):
    def lower(el, input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None):
      _ = (layout, device, memory_format)
      check_creation_kwargs(el, name, requires_grad=requires_grad)
      elt = resolve_elt(el, dtype, input.values.elt)
      return Tensor(el.call(np_fn, [input.values, el.type_val(elt)]))

    return lower

  for name, np_fn in (("zeros_like", np.zeros_like), ("ones_like", np.ones_like), ("empty_like", np.empty_like)):
    register(getattr(torch, name), name="torch." + name)(make_like(name, np_fn))

  def _cumsum_lower(el, input, dim, *, dtype=None, out=None):
    if out is not None:
      raise el.error(UnsupportedError, "torch.cumsum(out=...) is unsupported")
    a = input.values
    if dtype is None:
      target_elt = Int64 if (a.elt.kind in ("b", "i", "u") and a.elt is not Int64) else a.elt
    else:
      target_elt = resolve_elt(el, dtype, a.elt)
    src = el.cast_array(a, target_elt) if a.elt is not target_elt else a
    return Tensor(el.call(np.cumsum, [src, dim]))

  register(torch.cumsum, name="torch.cumsum")(_cumsum_lower)
  register(Tensor.cumsum, name="Tensor.cumsum")(_cumsum_lower)

  @register(Tensor.bfloat16, name="Tensor.bfloat16")
  def _tensor_bfloat16(el, self):
    return Tensor(el.cast_array(self.values, BFloat16))

  @register(Tensor.to, name="Tensor.to")
  def _tensor_to(el, self, *args, dtype=None, device=None, non_blocking=False, copy=False, memory_format=None):
    _ = (device, non_blocking, memory_format)
    target_elt = None
    if dtype is not None:
      target_elt = resolve_elt(el, dtype, None)
    elif args:
      first = args[0]
      if isinstance(first, Tensor):
        target_elt = first.values.elt
      elif isinstance(first, TypeVal) or first in torch_elt_map:
        target_elt = resolve_elt(el, first, None)
      elif isinstance(first, torch.dtype):
        raise el.error(UnsupportedError, f"unsupported torch dtype {first!r}")
    want_copy = copy is not False and el.static_bool(copy, "copy")
    if target_elt is None or target_elt is self.values.elt:
      return Tensor(el.call(np.copy, [self.values])) if want_copy else self
    return Tensor(el.cast_array(self.values, target_elt))

  @register(torch.nn.functional.pad, name="torch.nn.functional.pad")
  def _pad_lower(el, input, pad, mode="constant", value=None):
    if mode != "constant":
      raise el.error(ValueError, f"F.pad currently supports mode='constant', got {mode!r}")
    a = input.values
    nd = a.rank
    pad_vals = tuple(el.as_index(v, "pad") for v in (pad if isinstance(pad, tuple) else el.shape_tuple(pad, "pad")))
    if len(pad_vals) % 2 != 0 or len(pad_vals) // 2 > nd:
      raise el.error(ValueError, "pad length must be even and at most 2 * input.ndim")
    k = len(pad_vals) // 2
    out_shape = []
    src_slices = []
    dst_slices = []
    for ax in range(nd):
      n = a.shape[ax]
      rev = nd - 1 - ax
      if rev < k:
        pl = pad_vals[2 * rev]
        pr = pad_vals[2 * rev + 1]
        out_n = el.tmp(_ops.iadd(_ops.iadd(n, pl), pr), "pad_n")
        el.check(_ops.cmp("ge", out_n, _ops.ZERO), "ValueError", "padded dimension cannot be negative")
        src_lo = el.tmp(_ops.select(_ops.cmp("lt", pl, _ops.ZERO), _ops.isub(_ops.ZERO, pl), _ops.ZERO), "src_lo")
        src_hi = el.tmp(_ops.select(_ops.cmp("lt", pr, _ops.ZERO), _ops.iadd(n, pr), n), "src_hi")
        dst_lo = el.tmp(_ops.select(_ops.cmp("gt", pl, _ops.ZERO), pl, _ops.ZERO), "dst_lo")
        dst_hi = el.tmp(_ops.iadd(dst_lo, _ops.isub(src_hi, src_lo)), "dst_hi")
        out_shape.append(out_n)
        src_slices.append(slice(src_lo, src_hi, None))
        dst_slices.append(slice(dst_lo, dst_hi, None))
      else:
        out_shape.append(n)
        src_slices.append(slice(None, None, None))
        dst_slices.append(slice(None, None, None))
    if value is None or value == 0 or (isinstance(value, Const) and value.value == 0):
      out = el.call(np.zeros, [tuple(out_shape), el.type_val(a.elt)])
    else:
      out = el.call(np.full, [tuple(out_shape), value, el.type_val(a.elt)])
    el.setitem(out, tuple(dst_slices), el.getitem(a, tuple(src_slices)))
    return Tensor(out)

  def _gather_lower(el, input, dim, index):
    a = input.values
    idx = index.values
    if a.rank != idx.rank:
      raise el.error(ValueError, "gather requires input and index to have the same number of dimensions")
    d = el.static_int(dim, "dim")
    if d < 0:
      d += a.rank
    if not (0 <= d < a.rank):
      raise el.error(IndexError, f"gather dim {dim} out of range for rank {a.rank}")
    coords = []
    for k in range(a.rank):
      if k == d:
        coords.append(idx)
      else:
        ar = el.call(np.arange, [idx.shape[k]])
        sh = tuple(idx.shape[k] if m == k else _ops.ONE for m in range(a.rank))
        coords.append(el.reshape(ar, sh))
    return Tensor(el.getitem(a, tuple(coords)))

  register(torch.gather, name="torch.gather")(_gather_lower)
  register(Tensor.gather, name="Tensor.gather")(_gather_lower)

  def _index_select_lower(el, input, dim, index):
    a = input.values
    idx = index.values
    if idx.rank > 1:
      raise el.error(ValueError, "index_select expects a 1D index tensor")
    if idx.rank == 0:
      idx = el.reshape(idx, (_ops.ONE,))
    d = el.static_int(dim, "dim")
    if d < 0:
      d += a.rank
    if not (0 <= d < a.rank):
      raise el.error(IndexError, f"index_select dim {dim} out of range for rank {a.rank}")
    sl = tuple(idx if k == d else slice(None, None, None) for k in range(a.rank))
    return Tensor(el.getitem(a, sl))

  register(torch.index_select, name="torch.index_select")(_index_select_lower)
  register(Tensor.index_select, name="Tensor.index_select")(_index_select_lower)

  def _scatter_add_core(el, a, d, idx, s_sub):
    strides = [_ops.ONE] * a.rank
    for k in range(a.rank - 2, -1, -1):
      strides[k] = el.tmp(_ops.imul(strides[k + 1], a.shape[k + 1]), "st")
    flat_idx = el.apply_ufunc(_UF["mul"], [idx, strides[d]])
    for k in range(a.rank):
      if k != d:
        ar = el.call(np.arange, [idx.shape[k]])
        sh = tuple(idx.shape[k] if m == k else _ops.ONE for m in range(a.rank))
        term = el.apply_ufunc(_UF["mul"], [el.reshape(ar, sh), strides[k]])
        flat_idx = el.apply_ufunc(_UF["add"], [flat_idx, term])
    n_total = el.tmp(_ops.iprod(a.shape), "n")
    n_idx = el.tmp(_ops.iprod(idx.shape), "ni")
    delta = _scatter_add.impl(el, n_total, el.reshape(flat_idx, (n_idx,)), el.reshape(s_sub, (n_idx,)))
    delta = el.reshape(delta, a.shape)
    return Tensor(el.apply_ufunc(_UF["add"], [a, delta]))

  def _scatter_add_lower(el, input, dim, index, src):
    a = input.values
    idx = index.values
    s = src.values
    if a.elt is not s.elt:
      raise el.error(TypeError, "mixed tensor dtypes require an explicit cast")
    if a.rank != idx.rank or a.rank != s.rank:
      raise el.error(ValueError, "scatter_add requires input, index, and src to have the same rank")
    d = el.static_int(dim, "dim")
    if d < 0:
      d += a.rank
    if not (0 <= d < a.rank):
      raise el.error(IndexError, f"scatter_add dim {dim} out of range for rank {a.rank}")
    s_sl = tuple(slice(_ops.ZERO, idx.shape[k], None) for k in range(a.rank))
    s_sub = el.getitem(s, s_sl)
    return _scatter_add_core(el, a, d, idx, s_sub)

  register(torch.scatter_add, name="torch.scatter_add")(_scatter_add_lower)
  register(Tensor.scatter_add, name="Tensor.scatter_add")(_scatter_add_lower)

  def _index_add_lower(el, input, dim, index, source, *, alpha=1):
    a = input.values
    idx = index.values
    s = source.values
    if a.elt is not s.elt:
      raise el.error(TypeError, "mixed tensor dtypes require an explicit cast")
    if idx.rank != 1:
      raise el.error(ValueError, "index_add expects a 1D index tensor")
    if a.rank != s.rank:
      raise el.error(ValueError, "index_add requires input and source to have the same rank")
    d = el.static_int(dim, "dim")
    if d < 0:
      d += a.rank
    if not (0 <= d < a.rank):
      raise el.error(IndexError, f"index_add dim {dim} out of range for rank {a.rank}")
    el.check(
      _ops.cmp("eq", s.shape[d], idx.shape[0]), "ValueError", "index_add source length along dim must match index"
    )
    for k in range(a.rank):
      if k != d:
        el.check(
          _ops.cmp("eq", s.shape[k], a.shape[k]),
          "ValueError",
          "index_add source shape must match input shape outside dim",
        )
    if alpha != 1 and not (isinstance(alpha, Const) and alpha.value == 1):
      s = el.apply_ufunc(_UF["mul"], [s, el.as_scalar(alpha, "alpha")])
    idx_sh = tuple(idx.shape[0] if m == d else _ops.ONE for m in range(a.rank))
    idx_b = el.call(np.broadcast_to, [el.reshape(idx, idx_sh), s.shape])
    return _scatter_add_core(el, a, d, idx_b, s)

  register(torch.index_add, name="torch.index_add")(_index_add_lower)
  register(Tensor.index_add, name="Tensor.index_add")(_index_add_lower)

  def register_method(target, method, name):
    def lower(el, input, *args, **kwargs):
      return el.call_user(PyFunc(method, {}), [input, *args], kwargs, None)

    register(target, name="torch." + name)(lower)

  for name, fn in (
    ("add", add),
    ("sub", sub),
    ("mul", mul),
    ("div", div),
    ("pow", pow),
    ("maximum", maximum),
    ("minimum", minimum),
    ("matmul", matmul),
    ("mm", mm),
    ("bmm", bmm),
    ("mv", mv),
    ("dot", dot),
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
    ("squeeze", Tensor.squeeze),
    ("flatten", Tensor.flatten),
    ("sigmoid", sigmoid),
    ("clamp", clamp),
    ("rsqrt", rsqrt),
    ("tril", tril),
    ("triu", triu),
    ("chunk", chunk),
    ("split", split),
    ("einsum", einsum),
    ("tensordot", tensordot),
    ("var", Tensor.var),
    ("std", Tensor.std),
    ("prod", Tensor.prod),
    ("argmax", Tensor.argmax),
    ("argmin", Tensor.argmin),
    ("log_softmax", log_softmax),
  ):
    target = getattr(torch, name)
    if fn.__qualname__.startswith("Tensor."):
      register_method(target, fn, name)
    else:
      source(target, name="torch." + name)(fn)

  def unary(name, *, promote_float: bool):
    ufunc = getattr(np, name)

    def lower(el, input):
      arr = input.values
      if promote_float and arr.elt.kind != "f":
        arr = el.call(np.asarray, [arr], {"dtype": TypeVal(Float32)})
      return Tensor(el.call(ufunc, [arr]))

    return lower

  for name in ("sin", "cos", "log", "log1p", "expm1", "sqrt"):
    register(getattr(torch, name), name="torch." + name)(unary(name, promote_float=True))
  for name in ("floor", "ceil", "abs", "isnan", "isfinite"):
    register(getattr(torch, name), name="torch." + name)(unary(name, promote_float=False))
  for fn in (
    linear,
    relu,
    softmax,
    layer_norm,
    rms_norm,
    group_norm,
    conv1d,
    conv2d,
    embedding,
    gelu,
    silu,
    sigmoid,
    log_softmax,
    dropout,
    cross_entropy,
    mse_loss,
    scaled_dot_product_attention,
  ):
    if hasattr(torch.nn.functional, fn.__name__):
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
  from .config import config
  from .frontend import signature as _sig
  from .lib.adverbs import _vjp_apply_staged
  from .transforms.vjp_split import compile_split_vjp

  primal = fn.fn if isinstance(fn, jit) else fn
  forward = fn if isinstance(fn, jit) else jit(primal)
  split_cache: dict[tuple, list] = {}
  split_failed: set[tuple] = set()
  split_mru: list[Any] = [None]

  @jit
  def pullback(inputs, cotangent):
    _, grads = _vjp_apply_staged(primal, inputs, cotangent)
    return grads

  def _array_sig(a):
    if isinstance(a, DeviceArray):
      return (type(a), a.dtype, a.shape, a.strides, a._device, bool(a.on_device))
    return (type(a), a.dtype, a.shape, a.strides, bool(a.flags.aligned), bool(a.flags.c_contiguous))

  def _lookup_split(arrays, backend):
    cfg_gen = config.__dict__.get("_gen", 0)
    mru = split_mru[0]
    if mru is not None:
      m_gen, m_be, m_sigs, m_split = mru
      if cfg_gen == m_gen and backend == m_be and len(arrays) == len(m_sigs):
        if all(_array_sig(a) == s for a, s in zip(arrays, m_sigs)):
          return m_split, list(arrays)
    leaves: list = []
    fixups: list = []
    try:
      arg_keys = tuple(_sig.classify(v, leaves, fixups) for v in arrays)
    except _sig.Unsupported:
      return None, None
    if fixups:
      return None, None
    key = (cfg_gen, backend, arg_keys)
    if key in split_failed:
      return None, None
    candidates = split_cache.get(key)
    if candidates:
      for split in candidates:
        passed = forward._match(split.fwd_spec, leaves, [])
        if passed is not None:
          bwd_guards = split.bwd_spec.dim_guards
          if bwd_guards:
            ok = True
            for leaf_idx, axis, req in bwd_guards:
              if leaf_idx < len(leaves):
                lv = leaves[leaf_idx]
                sh = lv._host.shape if isinstance(lv, DeviceArray) else lv.shape
                if not req.matches(int(sh[axis])):
                  ok = False
                  break
            if not ok:
              continue
          if (
            len(passed) == len(arrays)
            and all(p is a for p, a in zip(passed, arrays))
            and not split.fwd_spec.alias_sensitive
            and not split.fwd_spec.function.order_guards
          ):
            split_mru[0] = (cfg_gen, backend, tuple(_array_sig(a) for a in arrays), split)
          return split, passed
    built = compile_split_vjp(forward, arrays, backend)
    if built is None:
      split_failed.add(key)
      return None, None
    split, passed = built
    split_cache.setdefault(key, []).insert(0, split)
    if (
      len(passed) == len(arrays)
      and all(p is a for p, a in zip(passed, arrays))
      and not split.fwd_spec.alias_sensitive
      and not split.fwd_spec.function.order_guards
    ):
      split_mru[0] = (cfg_gen, backend, tuple(_array_sig(a) for a in arrays), split)
    return split, passed

  def _run_nograd(inputs):
    dev_type = inputs[0].device.type
    amp = torch.is_autocast_enabled(dev_type)
    primals = tuple(x.float() if x.dtype in (torch.float16, torch.bfloat16) else x for x in inputs) if amp else inputs
    backend = "cuda" if dev_type == "cuda" else "multicore"
    with torch_stream() if dev_type == "cuda" else nullcontext():
      cu_id = _current_cuda_device_id() if dev_type == "cuda" else None
      arrays = tuple(from_torch(x, _cuda_device_id=cu_id).values for x in primals)
      spec, leaves, _ = forward._prepare(arrays, {}, backend)
      if spec._has_writes:
        raise UnsupportedError("torch_op requires a function with read-only inputs")
      result = spec.run(leaves)
      if isinstance(result, tuple):
        return tuple(to_torch(y) for y in result)
      return to_torch(result)

  class Operation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *inputs):
      dev_type = inputs[0].device.type
      amp = torch.is_autocast_enabled(dev_type)
      primals = tuple(x.float() if x.dtype in (torch.float16, torch.bfloat16) else x for x in inputs) if amp else inputs
      ctx.backend = "cuda" if dev_type == "cuda" else "multicore"
      with torch_stream() if dev_type == "cuda" else nullcontext():
        cu_id = _current_cuda_device_id() if dev_type == "cuda" else None
        arrays = tuple(from_torch(x.detach() if x.requires_grad else x, _cuda_device_id=cu_id).values for x in primals)
        split, passed = _lookup_split(arrays, ctx.backend)
        if split is not None:
          raw_out, saved_bufs, saved_scalars = split.fwd_spec.run(passed)
          ctx.split = split
          ctx.n_primals = len(primals)
          ctx.saved_scalars = saved_scalars
          ctx.multiple = split.multiple
          outputs = tuple(to_torch(y) for y in raw_out) if split.multiple else (to_torch(raw_out),)
          ctx._saved_res = saved_bufs
          out_saved = [outputs[idx] for kind, idx in split.res_sources if kind == "out"]
          ctx.out_save_map = tuple((kind, idx) for kind, idx in split.res_sources)
          ctx.out_meta = tuple((tuple(y.shape), y.dtype, y.device) for y in outputs)
          ctx.save_for_backward(*primals, *out_saved)
          deps = split.out_input_deps
          non_diff = tuple(
            y
            for o, y in enumerate(outputs)
            if not y.is_floating_point() or (o < len(deps) and not any(inputs[i].requires_grad for i in deps[o]))
          )
          if non_diff:
            ctx.mark_non_differentiable(*non_diff)
          return outputs if split.multiple else outputs[0]

        ctx.split = None
        ctx.save_for_backward(*primals)
        spec, leaves, _ = forward._prepare(arrays, {}, ctx.backend)
        if spec._has_writes:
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
        cu_id = _current_cuda_device_id() if ctx.backend == "cuda" else None
        split = ctx.split
        if split is not None:
          saved = ctx.saved_tensors
          n_p = ctx.n_primals
          primal_tensors = saved[:n_p]
          out_tensors = saved[n_p:]
          saved_res = ctx._saved_res
          ctx._saved_res = None
          bwd_leaves = [from_torch(x.detach(), _cuda_device_id=cu_id).values for x in primal_tensors]
          out_pos = 0
          for kind, idx in split.res_sources:
            if kind == "res":
              bwd_leaves.append(saved_res[idx])
            else:
              bwd_leaves.append(from_torch(out_tensors[out_pos].detach(), _cuda_device_id=cu_id).values)
              out_pos += 1
          bwd_leaves.extend(ctx.saved_scalars)
          for out_i in split.ct_out_indices:
            ct = cotangents[out_i]
            if ct is None:
              sh, dt, dev = ctx.out_meta[out_i]
              ct = torch.zeros(sh, dtype=dt, device=dev)
            elif not ct.is_contiguous():
              ct = ct.contiguous()
            bwd_leaves.append(from_torch(ct.detach(), _cuda_device_id=cu_id).values)
          grads = split.bwd_spec.run(bwd_leaves)
          return tuple(to_torch(g) if need else None for g, need in zip(grads, ctx.needs_input_grad))

        arrays = tuple(from_torch(x.detach(), _cuda_device_id=cu_id).values for x in ctx.saved_tensors)
        cts = tuple(from_torch(x.detach(), _cuda_device_id=cu_id).values for x in cotangents)
        grads = pullback(arrays, cts if ctx.multiple else cts[0], _backend=ctx.backend)
        return tuple(to_torch(g) if need else None for g, need in zip(grads, ctx.needs_input_grad))

  tensor_cls = torch.Tensor
  is_grad = torch.is_grad_enabled

  @wraps(primal)
  def apply(*inputs):
    if not inputs:
      raise TypeError("torch_op expects positional tensor inputs")
    first = inputs[0]
    if not isinstance(first, tensor_cls):
      raise TypeError("torch_op expects positional tensor inputs")
    dev0 = first.device
    needs_grad = first.requires_grad
    for x in inputs[1:]:
      if not isinstance(x, tensor_cls):
        raise TypeError("torch_op expects positional tensor inputs")
      if x.device != dev0:
        raise ValueError("torch_op inputs must be on the same device")
      if x.requires_grad:
        needs_grad = True
    if not needs_grad or not is_grad():
      return _run_nograd(inputs)
    return Operation.apply(*inputs)

  return apply
