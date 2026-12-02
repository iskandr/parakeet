"""Borrowed dense arrays exchanged via DLPack or direct CUDA device pointers."""

from __future__ import annotations

import itertools
from math import prod

import numpy as np

from .backends.device import SYNTHETIC_BASE, DeviceArray
from .errors import UnsupportedError

# Separate synthetic key range for borrowed GPU tensors so they never collide with
# host virtual addresses or DeviceBase's internal scratch allocation keys.
_BORROW_KEY_BASE = SYNTHETIC_BASE + 0x04000000
_BORROW_KEY_STEP = 1 << 32  # 4 GiB spacing so view offsets stay strictly non-overlapping
_borrow_keys = itertools.count(1)


class _LazyFlags:
  __slots__ = ("writeable", "c_contiguous")

  def __init__(self, writeable: bool, c_contiguous: bool) -> None:
    self.writeable = writeable
    self.c_contiguous = c_contiguous


class _LazyCtypes:
  __slots__ = ("data",)

  def __init__(self, data: int) -> None:
    self.data = data


class _LazyHostView:
  """Zero-byte metadata proxy for a borrowed GPU tensor.

  Eliminates allocating a multi-megabyte host shadow ``np.empty(span)`` on every
  CUDA interop call. A real NumPy shadow buffer is allocated lazily only if
  :meth:`CudaDLPackBuffer.sync_host` is explicitly invoked.
  """

  __slots__ = ("shape", "strides", "dtype", "itemsize", "size", "nbytes", "ndim", "flags", "ctypes")

  def __init__(
    self,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    dtype: np.dtype,
    nbytes: int,
    addr: int,
    writeable: bool = True,
  ) -> None:
    self.shape = shape
    self.strides = strides
    self.dtype = dtype
    self.itemsize = dtype.itemsize
    self.size = prod(shape) if shape else 1
    self.nbytes = nbytes
    self.ndim = len(shape)
    c_contig = _is_c_contiguous(shape, strides, dtype.itemsize)
    self.flags = _LazyFlags(writeable, c_contig)
    self.ctypes = _LazyCtypes(addr)


def _is_c_contiguous(shape: tuple[int, ...], strides: tuple[int, ...], itemsize: int) -> bool:
  if not shape or prod(shape) == 0:
    return True
  expected = itemsize
  for dim, st in zip(reversed(shape), reversed(strides), strict=True):
    if dim > 1 and st != expected:
      return False
    expected *= dim
  return True


class CudaDLPackBuffer(DeviceArray):
  """A borrowed CUDA allocation with a lazy host shadow and synthetic device key."""

  __slots__ = ("_span", "_materialized_host")
  __parakeet_cuda_buffer__ = True

  @classmethod
  def borrow(cls, data, device, *, logical_dtype=None):
    import cupy as cp

    if data.device.id != cp.cuda.runtime.getDevice():
      raise UnsupportedError("CUDA tensor must belong to the current device")
    if any(stride < 0 for stride in data.strides):
      raise UnsupportedError("negative-stride tensor views are not supported by this boundary")
    span = int(data.itemsize + sum((n - 1) * stride for n, stride in zip(data.shape, data.strides))) if data.size else 0
    dtype = data.dtype if logical_dtype is None else np.dtype(logical_dtype)
    if dtype.itemsize != data.itemsize:
      raise ValueError("logical tensor dtype must match the storage width")
    bytes_buf = cp.ndarray(span, dtype=cp.uint8, memptr=data.data)
    return cls._lazy_view(tuple(data.shape), tuple(data.strides), dtype, span, device, bytes_buf)

  @classmethod
  def borrow_ptr(
    cls,
    ptr: int,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    dtype: np.dtype,
    device,
    *,
    owner,
    device_id: int | None = None,
  ):
    """Borrow a CUDA tensor directly from ``data_ptr()`` without DLPack capsule overhead."""
    import cupy as cp

    if device_id is not None and device_id != cp.cuda.runtime.getDevice():
      raise UnsupportedError("CUDA tensor must belong to the current device")
    if any(stride < 0 for stride in strides):
      raise UnsupportedError("negative-stride tensor views are not supported by this boundary")
    size = prod(shape) if shape else 1
    span = int(dtype.itemsize + sum((n - 1) * stride for n, stride in zip(shape, strides))) if size else 0
    if span > 0:
      umem = cp.cuda.UnownedMemory(ptr, span, owner=owner)
      memptr = cp.cuda.MemoryPointer(umem, 0)
      bytes_buf = cp.ndarray(span, dtype=cp.uint8, memptr=memptr)
    else:
      bytes_buf = cp.empty(0, dtype=cp.uint8)
    return cls._lazy_view(shape, strides, dtype, span, device, bytes_buf)

  @classmethod
  def _lazy_view(
    cls,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    dtype: np.dtype,
    span: int,
    device,
    bytes_,
    *,
    addr: int | None = None,
  ):
    key = (_BORROW_KEY_BASE + next(_borrow_keys) * _BORROW_KEY_STEP) if addr is None else addr
    proxy = _LazyHostView(shape, strides, dtype, span, key)
    obj = object.__new__(cls)
    obj._host = proxy
    obj._device = device
    obj._dev_buf = bytes_
    obj._addr = key
    obj._nbytes = span
    obj._span = span
    obj._dirty = True
    obj._materialized_host = None
    return obj

  def view_meta(self, addr: int, shape: tuple[int, ...], strides: tuple[int, ...], dtype: np.dtype):
    """Create a zero-allocation borrowed GPU view from decoded output metadata."""
    import cupy as cp

    off = addr - self._addr
    if any(stride < 0 for stride in strides):
      raise UnsupportedError("negative-stride tensor views are not supported by this boundary")
    size = prod(shape) if shape else 1
    span = int(dtype.itemsize + sum((n - 1) * s for n, s in zip(shape, strides))) if size else 0
    if span and not (0 <= off <= self._nbytes - span):
      raise ValueError("tensor view exceeds its imported storage")
    data = (
      cp.ndarray(span, dtype=cp.uint8, memptr=self.ensure_device().data + (off if span else 0))
      if span
      else cp.empty(0, dtype=cp.uint8)
    )
    return type(self)._lazy_view(shape, strides, dtype, span, self._device, data, addr=addr)

  def view(self, host: np.ndarray):
    return self.view_meta(host.ctypes.data, tuple(host.shape), tuple(host.strides), host.dtype)

  def sync_host(self) -> np.ndarray:
    if self._materialized_host is None:
      shadow = np.empty(self._nbytes, dtype=np.uint8)
      self._materialized_host = np.ndarray(
        self._host.shape, dtype=self._host.dtype, buffer=shadow, strides=self._host.strides
      )
    if self._nbytes:
      self._device.download(self.ensure_device(), self._materialized_host.ctypes.data, self._nbytes)
      self._device.downloads += 1
    return self._materialized_host


def from_dlpack(value):
  """Borrow a CPU or current-device CUDA array and retain the exporting allocation."""
  kind, _ = value.__dlpack_device__()
  if kind == 1:
    return np.from_dlpack(value)
  if kind == 2:
    import cupy as cp

    from .backends.cuda import CudaDevice

    return CudaDLPackBuffer.borrow(cp.from_dlpack(value), CudaDevice.get())
  raise UnsupportedError(f"unsupported DLPack device type {kind}")
