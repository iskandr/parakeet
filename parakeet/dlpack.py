"""Borrowed dense arrays exchanged via the DLPack protocol."""

import numpy as np

from .backends.device import DeviceArray
from .errors import UnsupportedError


class CudaDLPackBuffer(DeviceArray):
  """A CUDA allocation borrowed through DLPack with a host address for the native ABI."""

  __slots__ = ()
  __parakeet_cuda_buffer__ = True

  @classmethod
  def borrow(cls, data, device, *, logical_dtype=None):
    import cupy as cp

    if data.device.id != cp.cuda.runtime.getDevice():
      raise UnsupportedError("CUDA tensor must belong to the current device")
    if any(stride < 0 for stride in data.strides):
      raise UnsupportedError("negative-stride tensor views are not supported by this boundary")
    span = int(data.itemsize + sum((n - 1) * stride for n, stride in zip(data.shape, data.strides))) if data.size else 0
    shadow = np.empty(span, dtype=np.uint8)
    dtype = data.dtype if logical_dtype is None else np.dtype(logical_dtype)
    if dtype.itemsize != data.itemsize:
      raise ValueError("logical tensor dtype must match the storage width")
    host = np.ndarray(data.shape, dtype=dtype, buffer=shadow, strides=data.strides)
    return cls._view(host, device, cp.ndarray(span, dtype=cp.uint8, memptr=data.data))

  @classmethod
  def _view(cls, host, device, bytes_):
    obj = object.__new__(cls)
    obj._host, obj._device, obj._dev_buf = host, device, bytes_
    obj._addr, obj._nbytes, obj._dirty = host.ctypes.data, bytes_.nbytes, True
    return obj

  def view(self, host):
    import cupy as cp

    off = host.ctypes.data - self._addr
    if any(stride < 0 for stride in host.strides):
      raise UnsupportedError("negative-stride tensor views are not supported by this boundary")
    span = int(host.itemsize + sum((n - 1) * s for n, s in zip(host.shape, host.strides))) if host.size else 0
    if span and not (0 <= off <= self._nbytes - span):
      raise ValueError("tensor view exceeds its imported storage")
    data = cp.ndarray(span, dtype=cp.uint8, memptr=self.ensure_device().data + (off if span else 0))
    return type(self)._view(host, self._device, data)

  def sync_host(self):
    if self._nbytes:
      self._device.download(self.ensure_device(), self._addr, self._nbytes)
      self._device.downloads += 1
    return self._host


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
