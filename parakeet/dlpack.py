"""Borrowed dense arrays exchanged via DLPack or direct CUDA device pointers."""

from __future__ import annotations

import sys
from collections import deque
from math import prod

import numpy as np

from .backends.device import DeviceArray, NativeDeviceBuffer
from .errors import UnsupportedError

_POOL_MAX_BYTES = 64 * 1024 * 1024
_POOL_MIN_BUCKET = 64
_POOL_MAX_PER_BUCKET = 64
_EMPTY_SHADOW = np.empty(0, dtype=np.uint8)
_SHADOW_POOL: dict[int, deque[np.ndarray]] = {}
_getrefcount = sys.getrefcount


def _acquire_shadow(span: int) -> tuple[np.ndarray, _PooledShadow | None]:
  if span <= 0:
    return _EMPTY_SHADOW, None
  if span > _POOL_MAX_BYTES:
    return np.empty(span, dtype=np.uint8), None
  bucket = _POOL_MIN_BUCKET if span <= _POOL_MIN_BUCKET else (1 << (span - 1).bit_length())
  q = _SHADOW_POOL.get(bucket)
  if q is not None:
    try:
      buf = q.pop()
    except IndexError:
      buf = np.empty(bucket, dtype=np.uint8)
  else:
    buf = np.empty(bucket, dtype=np.uint8)
  return buf, _PooledShadow(buf, bucket)


class _PooledShadow:
  """Reference-counted owner that recycles a virtual host shadow buffer to the pool."""

  __slots__ = ("buf", "bucket")

  def __init__(self, buf: np.ndarray, bucket: int) -> None:
    self.buf = buf
    self.bucket = bucket

  def __del__(self) -> None:
    pool = _SHADOW_POOL
    if pool is None:
      return
    buf = self.buf
    # Return to pool only if no external NumPy view (e.g. np.asarray(da)) still references buf.
    # Inside __del__, refcount == 2 means only `self.buf` and the local `buf` hold references.
    try:
      if _getrefcount(buf) <= 3:
        # Check exact count without holding extra local ref: self.buf + getrefcount arg = 2.
        del buf
        if _getrefcount(self.buf) == 2:
          q = pool.get(self.bucket)
          if q is None:
            q = pool.setdefault(self.bucket, deque(maxlen=_POOL_MAX_PER_BUCKET))
          q.append(self.buf)
    except Exception:  # noqa: BLE001 - interpreter shutdown
      pass


class _BorrowedCudaBuffer(NativeDeviceBuffer):
  """Zero-CuPy borrowed CUDA device pointer that materializes a CuPy view lazily."""

  __slots__ = ("_device_id", "_nbytes", "_owner", "_ptr")

  def __init__(self, ptr: int, nbytes: int, owner, device_id: int | None = None) -> None:
    self._ptr = ptr
    self._nbytes = nbytes
    self._owner = owner
    self._device_id = device_id

  @property
  def ptr(self) -> int:
    return self._ptr

  def materialize(self, device, nbytes: int):
    cp = getattr(getattr(device, "driver", None), "cp", None)
    if cp is None:
      import cupy as cp

    size = nbytes if nbytes > 0 else self._nbytes
    if size > 0:
      umem = cp.cuda.UnownedMemory(self._ptr, size, owner=self._owner)
      return cp.ndarray(size, dtype=cp.uint8, memptr=cp.cuda.MemoryPointer(umem, 0))
    return cp.empty(0, dtype=cp.uint8)


class CudaDLPackBuffer(DeviceArray):
  """A borrowed CUDA allocation paired with a pooled virtual host shadow.

  Pooling power-of-2 virtual ``np.empty(bucket)`` shadow buffers avoids
  per-call Linux ``mmap``/``munmap`` syscalls and TLB shootdowns while
  guaranteeing a valid positive 48-bit host address (safe if a small loop
  below ``device_threshold`` syncs back to CPU, and round-tripping cleanly
  through signed ``int64_t`` return descriptors).
  """

  __slots__ = ("_shadow", "_shadow_owner")
  __parakeet_cuda_buffer__ = True

  def __del__(self) -> None:
    owner = getattr(self, "_shadow_owner", None)
    if owner is not None:
      # Release host/shadow views before dropping the owner so refcount drops cleanly for pooling.
      self._host = None
      self._shadow = None
      self._shadow_owner = None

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
    shadow_owner: _PooledShadow | None = None,
  ):
    if shadow is None:
      shadow, shadow_owner = _acquire_shadow(span)
    host = np.ndarray(shape, dtype=dtype, buffer=shadow, offset=offset, strides=strides)
    obj = object.__new__(cls)
    obj._host = host
    obj._device = device
    obj._dev_buf = bytes_
    obj._addr = host.ctypes.data
    obj._nbytes = span
    obj._shadow = shadow
    obj._shadow_owner = shadow_owner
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
    check_device: bool = True,
  ):
    """Borrow a CUDA tensor directly from ``data_ptr()`` without DLPack or CuPy overhead."""
    if device_id is not None and check_device:
      cp = getattr(getattr(device, "driver", None), "cp", None)
      if cp is None:
        import cupy as cp
      if device_id != cp.cuda.runtime.getDevice():
        raise UnsupportedError("CUDA tensor must belong to the current device")
    if any(stride < 0 for stride in strides):
      raise UnsupportedError("negative-stride tensor views are not supported by this boundary")
    size = prod(shape) if shape else 1
    span = int(dtype.itemsize + sum((n - 1) * stride for n, stride in zip(shape, strides))) if size else 0
    dev_buf = _BorrowedCudaBuffer(ptr if span > 0 else 0, span, owner, device_id=device_id)
    return cls._make_view(shape, strides, dtype, span, device, dev_buf)

  def view_meta(self, addr: int, shape: tuple[int, ...], strides: tuple[int, ...], dtype: np.dtype):
    """Create a zero-allocation borrowed GPU view from decoded output metadata."""
    off = addr - self._addr
    if any(stride < 0 for stride in strides):
      raise UnsupportedError("negative-stride tensor views are not supported by this boundary")
    size = prod(shape) if shape else 1
    span = int(dtype.itemsize + sum((n - 1) * s for n, s in zip(shape, strides))) if size else 0
    if span and not (0 <= off <= self._nbytes - span):
      raise ValueError("tensor view exceeds its imported storage")
    buf = self._dev_buf
    if isinstance(buf, _BorrowedCudaBuffer):
      data = _BorrowedCudaBuffer(buf._ptr + (off if span else 0) if span else 0, span, buf._owner, buf._device_id)
    else:
      import cupy as cp

      data = (
        cp.ndarray(span, dtype=cp.uint8, memptr=self.ensure_device().data + (off if span else 0))
        if span
        else cp.empty(0, dtype=cp.uint8)
      )
    base_off = self._addr - self._shadow.ctypes.data
    return type(self)._make_view(
      shape,
      strides,
      dtype,
      span,
      self._device,
      data,
      shadow=self._shadow,
      offset=base_off + (off if span else 0),
      shadow_owner=self._shadow_owner,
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
