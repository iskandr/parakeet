"""Optional PyTorch tensor adapter. Arguments, dimensions and operation names follow PyTorch."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from . import nn as _nn
from .backends.device import DeviceArray
from .dlpack import CudaDLPackBuffer
from .errors import UnsupportedError
from .lib.adverbs import map as _map
from .lib.adverbs import stop_gradient
from .scipy import erf as _erf

API_BASELINE = {"library": "PyTorch 2", "semantics": "dense CPU and CUDA tensors, explicit functional operations"}


class TorchCudaBuffer(CudaDLPackBuffer):
  __slots__ = ()
  __parakeet_torch_cuda__ = True


_TORCH_DTYPE_TO_NP = None


def _torch_to_np_dtype(dtype):
  global _TORCH_DTYPE_TO_NP
  if _TORCH_DTYPE_TO_NP is None:
    import torch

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
  return _TORCH_DTYPE_TO_NP.get(dtype)


def from_torch(value):
  """Borrow a dense tensor directly via NumPy (CPU) or ``data_ptr()`` (CUDA)."""
  import torch

  if value.layout != torch.strided or value.is_quantized or value.is_conj() or value.is_neg():
    raise UnsupportedError("Parakeet requires a strided tensor with resolved conjugate and negative bits")
  if value.requires_grad and torch.is_grad_enabled():
    raise UnsupportedError("direct jit calls require detached parameters or torch.no_grad()")
  if value.dtype == torch.bfloat16:
    import ml_dtypes

    np_dtype = np.dtype(ml_dtypes.bfloat16)
  else:
    np_dtype = _torch_to_np_dtype(value.dtype)
    if np_dtype is None:
      raise UnsupportedError(f"unsupported native tensor dtype {value.dtype}")
  value = value.detach()
  if value.device.type == "cpu":
    if value.dtype == torch.bfloat16:
      array = value.view(torch.uint16).numpy().view(np_dtype)
    else:
      array = value.numpy()
    return Tensor(array)
  if value.device.type != "cuda":
    raise UnsupportedError(f"unsupported tensor device {value.device.type!r}")
  from .backends.cuda import CudaDevice

  itemsize = np_dtype.itemsize
  strides = tuple(int(s) * itemsize for s in value.stride())
  return Tensor(
    TorchCudaBuffer.borrow_ptr(
      int(value.data_ptr()),
      tuple(int(d) for d in value.shape),
      strides,
      np_dtype,
      CudaDevice.get(),
      owner=value,
      device_id=value.device.index,
    )
  )


def to_torch(value):
  import torch

  if isinstance(value, Tensor):
    value = value.values
  if isinstance(value, DeviceArray):
    if value.dtype.name == "bfloat16":
      import cupy as cp

      bits = cp.ndarray(value.shape, dtype=cp.uint16, memptr=value.ensure_device().data, strides=value.strides)
      return torch.utils.dlpack.from_dlpack(bits).view(torch.bfloat16)
    return torch.utils.dlpack.from_dlpack(value)
  arr = np.asarray(value)
  if not arr.flags.writeable or any(s < 0 for s in arr.strides):
    raise UnsupportedError("PyTorch output requires writable storage and non-negative strides")
  if arr.dtype.name == "bfloat16":
    return torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16)
  return torch.from_numpy(arr)


_STREAM_CACHE: dict[int, Any] = {}


def torch_stream():
  """Run the compiled driver and export its outputs on the caller's active stream."""
  import cupy as cp
  import torch

  ptr = int(torch.cuda.current_stream().cuda_stream)
  stream = _STREAM_CACHE.get(ptr)
  if stream is None:
    if len(_STREAM_CACHE) > 64:
      _STREAM_CACHE.clear()
    stream = cp.cuda.ExternalStream(ptr)
    _STREAM_CACHE[ptr] = stream
  return stream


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

  def view(self, *shape):
    return self.reshape(*shape)

  def squeeze(self, dim=None):
    return Tensor(np.squeeze(self.values, axis=dim))

  def flatten(self, start_dim=0, end_dim=-1):
    a = self.values
    nd = a.ndim
    s = start_dim if start_dim >= 0 else nd + start_dim
    e = end_dim if end_dim >= 0 else nd + end_dim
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
    if min is not None:
      a = np.maximum(a, min)
    if max is not None:
      a = np.minimum(a, max)
    return Tensor(a)

  def rsqrt(self):
    return Tensor(1.0 / np.sqrt(self.values))

  def sigmoid(self):
    return Tensor(1.0 / (1.0 + np.exp(-self.values)))

  def silu(self):
    return silu(self)

  def gelu(self, approximate="none"):
    return gelu(self, approximate=approximate)

  def abs(self):
    return Tensor(np.abs(self.values))

  def sqrt(self):
    return Tensor(np.sqrt(self.values))

  def log(self):
    return Tensor(np.log(self.values))

  def tril(self, diagonal=0):
    return tril(self, diagonal=diagonal)

  def triu(self, diagonal=0):
    return triu(self, diagonal=diagonal)

  def var(self, dim=None, unbiased=True, keepdim=False, *, correction=None):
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
    v = np.sum(d * d, axis=dim, keepdims=keepdim) / (n - ddof)
    return Tensor(np.asarray(v).astype(a.dtype))

  def std(self, dim=None, unbiased=True, keepdim=False, *, correction=None):
    return Tensor(np.sqrt(self.var(dim=dim, unbiased=unbiased, keepdim=keepdim, correction=correction).values))

  def prod(self, dim=None, keepdim=False):
    return Tensor(np.asarray(np.prod(self.values, axis=dim, keepdims=keepdim)))

  def argmax(self, dim=None, keepdim=False):
    return Tensor(np.asarray(np.argmax(self.values, axis=dim, keepdims=keepdim)))

  def argmin(self, dim=None, keepdim=False):
    return Tensor(np.asarray(np.argmin(self.values, axis=dim, keepdims=keepdim)))

  def any(self, dim=None, keepdim=False):
    return Tensor(np.asarray(np.any(self.values, axis=dim, keepdims=keepdim)))

  def all(self, dim=None, keepdim=False):
    return Tensor(np.asarray(np.all(self.values, axis=dim, keepdims=keepdim)))

  def float(self):
    return Tensor(self.values.astype(np.float32))

  def double(self):
    return Tensor(self.values.astype(np.float64))

  def half(self):
    return Tensor(self.values.astype(np.float16))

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


def softmax(input, dim):
  a = input.values
  acc = a.astype(np.float32) if a.dtype.kind == "f" and a.dtype.itemsize == 2 else a
  e = np.exp(acc - np.max(acc, axis=dim, keepdims=True))
  result = e / np.sum(e, axis=dim, keepdims=True)
  return Tensor(result.astype(a.dtype))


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


def rms_norm(input, normalized_shape, weight=None, eps=None):
  a = input.values
  shape = (normalized_shape,) if isinstance(normalized_shape, int) else normalized_shape
  size = 1
  for i, width in enumerate(shape):
    if a.shape[a.ndim - len(shape) + i] != width:
      raise ValueError("normalized shape does not match input")
    size *= width
  eps_v = 1e-6 if eps is None else eps
  rows = a.reshape(a.shape[: -len(shape)] + (size,))
  inv_rms = 1.0 / np.sqrt(np.mean(rows * rows, axis=-1, keepdims=True) + eps_v)
  result = Tensor((rows * inv_rms).reshape(a.shape))
  if weight is not None:
    result = result * weight
  return result


def group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):
  a = input.values
  n, c = a.shape[0], a.shape[1]
  rest = a.shape[2:]
  g_size = c // num_groups
  tail = 1
  for d in rest:
    tail *= d
  grouped = a.reshape((n, num_groups, g_size * tail))
  delta = grouped - np.mean(grouped, axis=-1, keepdims=True)
  normed = (delta / np.sqrt(np.mean(delta * delta, axis=-1, keepdims=True) + eps)).reshape(a.shape)
  res = Tensor(normed)
  if weight is not None:
    w_shape = (1, c) + (1,) * len(rest)
    res = res * Tensor(weight.values.reshape(w_shape))
  if bias is not None:
    b_shape = (1, c) + (1,) * len(rest)
    res = res + Tensor(bias.values.reshape(b_shape))
  return res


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
  return Tensor(np.einsum(equation, *(op.values for op in operands)))


def log_softmax(input, dim, _stacklevel=3, dtype=None):
  if dtype is not None:
    raise ValueError("log_softmax dtype override is unsupported")
  x = input.values
  shifted = x - np.max(x, axis=dim, keepdims=True)
  return Tensor(shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True)))


def silu(input, inplace=False):
  if inplace:
    raise ValueError("inplace SiLU is unsupported")
  x = input.values
  return Tensor(x / (1 + np.exp(-x)))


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
  scaled = np.matmul(q, np.swapaxes(k, -1, -2)) * (q.shape[-1] ** -0.5 if scale is None else scale)
  if is_causal:
    allowed = np.arange(k.shape[-2])[None, :] <= np.arange(q.shape[-2])[:, None]
    scaled = np.where(allowed, scaled, -np.inf)
  elif attn_mask is not None:
    m = attn_mask.values
    if m.dtype == np.bool_:
      scaled = np.where(m, scaled, -np.inf)
    else:
      scaled = scaled + m
  peak = np.max(scaled, axis=-1, keepdims=True)
  e = np.exp(scaled - np.where(peak == -np.inf, 0, peak))
  total = np.sum(e, axis=-1, keepdims=True)
  return Tensor(np.matmul(e / np.where(total == 0, 1, total), v))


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
  picked = shifted[np.arange(x.shape[0]), indices]
  losses = np.where(keep, np.log(np.sum(np.exp(shifted), axis=1)) - picked, 0)
  if reduction == "none":
    return Tensor(losses)
  if reduction == "sum":
    return Tensor(np.asarray(np.sum(losses)))
  if reduction != "mean":
    raise ValueError("unknown cross_entropy reduction")
  # Preserve both reductions as tensors through the quotient and its pullback.
  total = np.sum(losses.reshape((1, -1)), axis=1)
  count = np.sum(keep.reshape((1, -1)), axis=1).astype(x.dtype)
  return Tensor((total / count).reshape(()))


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
    ("var", Tensor.var),
    ("std", Tensor.std),
    ("prod", Tensor.prod),
    ("argmax", Tensor.argmax),
    ("argmin", Tensor.argmin),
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
  from .lib.adverbs import _vjp_apply_staged

  primal = fn.fn if isinstance(fn, jit) else fn
  forward = fn if isinstance(fn, jit) else jit(primal)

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
