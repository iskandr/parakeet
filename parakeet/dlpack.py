"""Borrowed dense arrays exchanged via DLPack or direct CUDA device pointers."""

from __future__ import annotations

from math import prod

import numpy as np

from .backends.device import DeviceArray
from .errors import UnsupportedError


class CudaDLPackBuffer(DeviceArray):
  """A borrowed CUDA allocation paired with a demand-paged virtual host shadow.

  Using a real virtual ``np.empty(span)`` buffer guarantees a valid positive
  48-bit host address (safe if a small loop below ``device_threshold`` syncs
  back to CPU, and round-tripping cleanly through signed ``int64_t`` return
  descriptors) without faulting physical RAM unless host sync actually runs.
  """

  __slots__ = ("_shadow",)
  __parakeet_cuda_buffer__ = True

  @classmethod
  def _make_view(
    cls,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    dtype: np.dtype,
    span: int,
    device,
    bytes_,
    shadow: np.ndarray | None = None,
    offset: int = 0,
  ):
    if shadow is None:
      shadow = np.empty(span, dtype=np.uint8)
    host = np.ndarray(shape, dtype=dtype, buffer=shadow, offset=offset, strides=strides)
    obj = object.__new__(cls)
    obj._host = host
    obj._device = device
    obj._dev_buf = bytes_
    obj._addr = host.ctypes.data
    obj._nbytes = span
    obj._shadow = shadow
    obj._dirty = True
    return obj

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
    return cls._make_view(tuple(data.shape), tuple(data.strides), dtype, span, device, bytes_buf)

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
    return cls._make_view(shape, strides, dtype, span, device, bytes_buf)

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
    base_off = self._addr - self._shadow.ctypes.data
    return type(self)._make_view(
      shape, strides, dtype, span, self._device, data, shadow=self._shadow, offset=base_off + (off if span else 0)
    )

  def view(self, host: np.ndarray):
    return self.view_meta(host.ctypes.data, tuple(host.shape), tuple(host.strides), host.dtype)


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
