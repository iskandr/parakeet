"""Two-stream CUDA H2D / Compute / D2H overlap runtime and double-buffered chunk pipeline.

Provides:
- :class:`PinnedHostPool`: bounded pool of page-locked host staging buffers
  allocated via ``cuMemHostAlloc(..., CU_MEMHOSTALLOC_PORTABLE)`` and exposed
  as writable NumPy ``ndarray`` views through ``ctypes``.
- :class:`OverlapStats`: lightweight counters for overlapped chunks, serial
  fallbacks, async H2D/D2H transfers, event waits, and peak staging bytes.
- :class:`StagingDeviceBuffer`: borrowed :class:`NativeDeviceBuffer` view over
  a pipeline-owned CUDA staging pointer for zero-copy ``DeviceArray`` binding.
- :class:`TwoStreamChunkPipeline`: reusable 2-stream, double-buffered chunk
  execution engine with explicit CUDA event dependencies, exact chunk-ordered
  output delivery, live-VRAM pressure fallback to 1-stream sequential execution,
  and leak-free cleanup on exceptions.
"""

from __future__ import annotations

import contextlib
import ctypes
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .cuda_rt import (
  CU_EVENT_DISABLE_TIMING,
  CU_MEMHOSTALLOC_PORTABLE,
  CU_STREAM_NON_BLOCKING,
  NativeCudaRuntime,
)
from .device import DeviceArray, NativeDeviceBuffer

DEFAULT_PINNED_POOL_BYTES = 256 * 1024 * 1024


class _PinnedBlock:
  __slots__ = ("array", "capacity", "ptr")

  def __init__(self, ptr: int, capacity: int, array: np.ndarray) -> None:
    self.ptr = ptr
    self.capacity = capacity
    self.array = array


class PinnedHostPool:
  """Bounded pool of page-locked host staging buffers backed by ``cuMemHostAlloc``.

  Buffers are allocated with ``CU_MEMHOSTALLOC_PORTABLE`` and returned as
  writable 1-D ``uint8`` NumPy views via ``ctypes``.  Total live pinned memory
  (in-use plus cached) is capped at ``max_bytes``.
  """

  def __init__(self, rt: NativeCudaRuntime, *, max_bytes: int = DEFAULT_PINNED_POOL_BYTES) -> None:
    if max_bytes < 0:
      raise ValueError(f"max_bytes must be non-negative, got {max_bytes}")
    self._rt = rt
    self._max_bytes = int(max_bytes)
    self._in_use: dict[int, _PinnedBlock] = {}
    self._free: list[_PinnedBlock] = []
    self._in_use_bytes = 0
    self._cached_bytes = 0
    self._peak_bytes = 0

  @property
  def max_bytes(self) -> int:
    return self._max_bytes

  @property
  def in_use_bytes(self) -> int:
    return self._in_use_bytes

  @property
  def cached_bytes(self) -> int:
    return self._cached_bytes

  @property
  def live_bytes(self) -> int:
    return self._in_use_bytes + self._cached_bytes

  @property
  def peak_bytes(self) -> int:
    return self._peak_bytes

  @property
  def live_count(self) -> int:
    return len(self._in_use) + len(self._free)

  def _evict_for(self, needed: int) -> None:
    """Evict cached idle blocks until ``live_bytes + needed <= max_bytes``."""
    while self._free and self._in_use_bytes + self._cached_bytes + needed > self._max_bytes:
      blk = self._free.pop()
      self._cached_bytes -= blk.capacity
      blk.array = None  # type: ignore[assignment]
      self._rt.host_free(blk.ptr)

  def _evict_all_free(self) -> int:
    freed = 0
    while self._free:
      blk = self._free.pop()
      self._cached_bytes -= blk.capacity
      freed += blk.capacity
      blk.array = None  # type: ignore[assignment]
      self._rt.host_free(blk.ptr)
    return freed

  def acquire(self, nbytes: int) -> np.ndarray:
    """Acquire a writable ``uint8`` NumPy view of at least ``nbytes`` pinned bytes."""
    n = int(nbytes)
    if n < 0:
      raise ValueError(f"nbytes must be non-negative, got {nbytes}")
    if n == 0:
      return np.empty(0, dtype=np.uint8)

    # Best-fit search in free list (smallest cached block >= n)
    best_idx = -1
    best_cap = 0
    for idx, blk in enumerate(self._free):
      if blk.capacity >= n and (best_idx < 0 or blk.capacity < best_cap):
        best_idx = idx
        best_cap = blk.capacity
    if best_idx >= 0:
      blk = self._free.pop(best_idx)
      self._cached_bytes -= blk.capacity
      self._in_use[blk.ptr] = blk
      self._in_use_bytes += blk.capacity
      if self.live_bytes > self._peak_bytes:
        self._peak_bytes = self.live_bytes
      return blk.array[:n]

    alloc_bytes = max(n, 16)
    if self._in_use_bytes + alloc_bytes > self._max_bytes:
      raise MemoryError(
        f"PinnedHostPool cap exceeded: requested {alloc_bytes} bytes with "
        f"{self._in_use_bytes} bytes already in use (max_bytes={self._max_bytes})"
      )
    self._evict_for(alloc_bytes)

    try:
      ptr = self._rt.host_alloc(alloc_bytes, CU_MEMHOSTALLOC_PORTABLE)
    except (MemoryError, RuntimeError):
      if self._free:
        self._evict_all_free()
        ptr = self._rt.host_alloc(alloc_bytes, CU_MEMHOSTALLOC_PORTABLE)
      else:
        raise

    raw_buf = (ctypes.c_uint8 * alloc_bytes).from_address(ptr)
    arr = np.frombuffer(raw_buf, dtype=np.uint8)
    arr.setflags(write=True)
    blk = _PinnedBlock(ptr, alloc_bytes, arr)
    self._in_use[ptr] = blk
    self._in_use_bytes += alloc_bytes
    if self.live_bytes > self._peak_bytes:
      self._peak_bytes = self.live_bytes
    return arr[:n]

  def release(self, buf: np.ndarray | int | None) -> None:
    """Return a pinned staging buffer to the pool (or free it if above cap)."""
    if buf is None:
      return
    if isinstance(buf, np.ndarray):
      if buf.size == 0:
        return
      ptr = int(buf.ctypes.data)
    else:
      ptr = int(buf)
      if ptr == 0:
        return

    blk = self._in_use.pop(ptr, None)
    if blk is None:
      return
    self._in_use_bytes -= blk.capacity
    if self._in_use_bytes + self._cached_bytes + blk.capacity <= self._max_bytes:
      self._free.append(blk)
      self._cached_bytes += blk.capacity
    else:
      blk.array = None  # type: ignore[assignment]
      self._rt.host_free(blk.ptr)

  def clear(self, *, force: bool = False) -> int:
    """Free cached pinned buffers (and checked-out buffers if ``force=True``)."""
    freed = self._evict_all_free()
    if force and self._in_use:
      for blk in list(self._in_use.values()):
        self._in_use_bytes -= blk.capacity
        freed += blk.capacity
        blk.array = None  # type: ignore[assignment]
        self._rt.host_free(blk.ptr)
      self._in_use.clear()
    return freed

  def close(self) -> None:
    self.clear(force=True)

  def __enter__(self) -> PinnedHostPool:
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    self.close()


@dataclass
class OverlapStats:
  """Execution counters collected by :class:`TwoStreamChunkPipeline`."""

  chunks_overlapped: int = 0
  chunks_serial_fallback: int = 0
  h2d_async_count: int = 0
  dtoh_async_count: int = 0
  event_waits: int = 0
  pinned_bytes_peak: int = 0
  device_staging_bytes_peak: int = 0


class StagingDeviceBuffer(NativeDeviceBuffer):
  """Borrowed :class:`NativeDeviceBuffer` over a pipeline-owned CUDA allocation.

  Passing ``DeviceArray(host_view, cuda_dev, StagingDeviceBuffer(dptr, cap))``
  into Parakeet's native CUDA dispatcher binds ``dptr`` directly without
  re-uploading and without freeing the pipeline's reusable staging buffer on GC.
  """

  __slots__ = ("_cap", "_dptr")

  def __init__(self, dptr: int, capacity: int) -> None:
    self._dptr = int(dptr)
    self._cap = int(capacity)

  @property
  def ptr(self) -> int:
    return self._dptr

  def materialize(self, device, nbytes: int):
    cp = device.driver.cp
    mem = cp.cuda.UnownedMemory(self._dptr, max(self._cap, int(nbytes)), self)
    return cp.ndarray((int(nbytes),), dtype=cp.uint8, memptr=cp.cuda.MemoryPointer(mem, 0))


@dataclass
class ChunkSlot:
  """Active slot staging handles passed to ``compute_fn(chunk_idx, slot)``."""

  slot_idx: int
  chunk_idx: int
  compute_stream: int
  input_dptrs: tuple[int, ...]
  input_nbytes: tuple[int, ...]
  input_pinned: tuple[np.ndarray, ...]
  output_dptrs: tuple[int, ...]
  output_nbytes: tuple[int, ...]
  output_pinned: tuple[np.ndarray, ...]
  input_device_arrays: tuple[DeviceArray, ...] = ()
  output_device_arrays: tuple[DeviceArray, ...] = ()

  @property
  def in_dptr(self) -> int:
    return self.input_dptrs[0]

  @property
  def out_dptr(self) -> int:
    return self.output_dptrs[0]

  @property
  def in_nbytes(self) -> int:
    return self.input_nbytes[0]

  @property
  def out_nbytes(self) -> int:
    return self.output_nbytes[0]

  @property
  def in_pinned(self) -> np.ndarray:
    return self.input_pinned[0]

  @property
  def out_pinned(self) -> np.ndarray:
    return self.output_pinned[0]

  @property
  def in_device_array(self) -> DeviceArray:
    return self.input_device_arrays[0]

  @property
  def out_device_array(self) -> DeviceArray:
    return self.output_device_arrays[0]


class _SlotState:
  __slots__ = (
    "chunk_idx",
    "compute_done",
    "d2h_done",
    "dev_in",
    "dev_in_caps",
    "dev_out",
    "dev_out_caps",
    "h2d_done",
    "in_dtypes",
    "in_nbytes",
    "in_shapes",
    "out_dtypes",
    "out_nbytes",
    "out_shapes",
    "pending_d2h",
    "pinned_in",
    "pinned_out",
    "slot_idx",
  )

  def __init__(self, slot_idx: int, h2d_done: int, compute_done: int, d2h_done: int) -> None:
    self.slot_idx = slot_idx
    self.h2d_done = h2d_done
    self.compute_done = compute_done
    self.d2h_done = d2h_done
    self.dev_in: list[int] = []
    self.dev_in_caps: list[int] = []
    self.pinned_in: list[np.ndarray] = []
    self.dev_out: list[int] = []
    self.dev_out_caps: list[int] = []
    self.pinned_out: list[np.ndarray] = []
    self.chunk_idx: int = -1
    self.in_shapes: list[tuple[int, ...]] = []
    self.in_dtypes: list[np.dtype] = []
    self.in_nbytes: list[int] = []
    self.out_shapes: list[tuple[int, ...]] = []
    self.out_dtypes: list[np.dtype] = []
    self.out_nbytes: list[int] = []
    self.pending_d2h: bool = False


def _normalize_inputs(raw: Any) -> tuple[tuple[np.ndarray, ...], bool]:
  if isinstance(raw, np.ndarray):
    return (raw,), True
  arrs = tuple(np.asarray(x) for x in raw)
  return arrs, False


def _is_single_output_spec(obj: Any) -> bool:
  if isinstance(obj, int) and not isinstance(obj, bool):
    return True
  if isinstance(obj, tuple) and len(obj) == 2:
    shape, dt = obj
    if isinstance(shape, (tuple, list)) and all(isinstance(d, (int, np.integer)) for d in shape):
      try:
        np.dtype(dt)
        return True
      except TypeError:
        return False
  return False


def _parse_one_output_spec(spec: Any) -> tuple[tuple[int, ...], np.dtype, int]:
  if isinstance(spec, int) and not isinstance(spec, bool):
    n = int(spec)
    return (n,), np.dtype(np.uint8), n
  shape, dt = spec
  shape_t = tuple(int(d) for d in shape)
  dtype = np.dtype(dt)
  numel = 1
  for d in shape_t:
    numel *= d
  return shape_t, dtype, numel * dtype.itemsize


def _normalize_output_specs(raw: Any) -> tuple[tuple[tuple[tuple[int, ...], np.dtype, int], ...], bool]:
  if _is_single_output_spec(raw):
    return (_parse_one_output_spec(raw),), True
  return tuple(_parse_one_output_spec(item) for item in raw), False


@contextlib.contextmanager
def _cupy_external_stream(device: Any, stream_ptr: int):
  cp = getattr(getattr(device, "driver", None), "cp", None) if device is not None else None
  if cp is None or not stream_ptr:
    yield
    return
  with cp.cuda.ExternalStream(int(stream_ptr)):
    yield


def _typed_view(raw_u8: np.ndarray, shape: tuple[int, ...], dtype: np.dtype, nbytes: int) -> np.ndarray:
  if nbytes == 0:
    return np.empty(shape, dtype=dtype)
  return raw_u8[:nbytes].view(dtype).reshape(shape)


class TwoStreamChunkPipeline:
  """Double-buffered 2-stream CUDA pipeline overlapping H2D / Compute / D2H.

  Manages two non-blocking CUDA streams (``copy_stream`` and ``compute_stream``)
  and a 2-slot ring (``slot = chunk_idx & 1``) with per-slot ``h2d_done``,
  ``compute_done``, and ``d2h_done`` events plus reusable pinned host and device
  staging buffers.

  Always use as a context manager or call :meth:`close` when finished so all
  CUDA streams, events, and pinned buffers are deterministically destroyed.
  """

  def __init__(
    self,
    rt: NativeCudaRuntime,
    *,
    pinned_pool: PinnedHostPool | None = None,
    max_pinned_bytes: int = DEFAULT_PINNED_POOL_BYTES,
    device: Any = None,
  ) -> None:
    if not rt.overlap_available():
      raise RuntimeError("Native CUDA two-stream overlap primitives are unavailable")
    self._rt = rt
    self._device = device
    self._owns_pinned_pool = pinned_pool is None
    self._pinned_pool = pinned_pool if pinned_pool is not None else PinnedHostPool(rt, max_bytes=max_pinned_bytes)
    self._copy_stream = 0
    self._compute_stream = 0
    self._slots: list[_SlotState] = []
    self._closed = False

    created_streams: list[int] = []
    created_events: list[int] = []
    try:
      self._copy_stream = rt.stream_create(CU_STREAM_NON_BLOCKING)
      created_streams.append(self._copy_stream)
      self._compute_stream = rt.stream_create(CU_STREAM_NON_BLOCKING)
      created_streams.append(self._compute_stream)
      for s_idx in range(2):
        ev_h2d = rt.event_create(CU_EVENT_DISABLE_TIMING)
        created_events.append(ev_h2d)
        ev_comp = rt.event_create(CU_EVENT_DISABLE_TIMING)
        created_events.append(ev_comp)
        ev_d2h = rt.event_create(CU_EVENT_DISABLE_TIMING)
        created_events.append(ev_d2h)
        self._slots.append(_SlotState(s_idx, ev_h2d, ev_comp, ev_d2h))
    except BaseException:
      for ev in reversed(created_events):
        with contextlib.suppress(Exception):
          rt.event_destroy(ev)
      for st in reversed(created_streams):
        with contextlib.suppress(Exception):
          rt.stream_destroy(st)
      self._copy_stream = 0
      self._compute_stream = 0
      self._slots.clear()
      self._closed = True
      raise

  @property
  def copy_stream(self) -> int:
    return self._copy_stream

  @property
  def compute_stream(self) -> int:
    return self._compute_stream

  @property
  def pinned_pool(self) -> PinnedHostPool:
    return self._pinned_pool

  @property
  def closed(self) -> bool:
    return self._closed

  @property
  def slot_events(self) -> tuple[tuple[int, int, int], ...]:
    """Return ``((h2d_done, compute_done, d2h_done), ...)`` for each ring slot."""
    return tuple((s.h2d_done, s.compute_done, s.d2h_done) for s in self._slots)

  def make_device_array(self, host_view: np.ndarray, dptr: int, capacity: int, *, dirty: bool = False) -> DeviceArray:
    """Wrap a pipeline-owned staging buffer as a zero-copy ``DeviceArray``."""
    if self._device is None:
      raise RuntimeError("TwoStreamChunkPipeline has no CudaDevice attached for DeviceArray wrapping")
    return DeviceArray(host_view, self._device, StagingDeviceBuffer(dptr, capacity), dirty=dirty)

  def _wait_d2h_event(self, event: int) -> None:
    """Block host until ``event`` (at the tail of ``copy_stream``) completes."""
    if not self._rt.event_sync(event):
      self._rt.stream_sync(self._copy_stream)

  def _allocate_slot_buffers(
    self,
    slot: _SlotState,
    in_caps: Sequence[int],
    out_caps: Sequence[int],
  ) -> int:
    """Allocate device and pinned staging buffers for one slot; returns device bytes."""
    dev_bytes = 0
    try:
      for cap in in_caps:
        req = max(int(cap), 0)
        if req > 0:
          dptr = self._rt.mem_alloc(req)
          slot.dev_in.append(dptr)
          slot.dev_in_caps.append(req)
          dev_bytes += req
          slot.pinned_in.append(self._pinned_pool.acquire(req))
        else:
          slot.dev_in.append(0)
          slot.dev_in_caps.append(0)
          slot.pinned_in.append(np.empty(0, dtype=np.uint8))
      for cap in out_caps:
        req = max(int(cap), 0)
        if req > 0:
          dptr = self._rt.mem_alloc(req)
          slot.dev_out.append(dptr)
          slot.dev_out_caps.append(req)
          dev_bytes += req
          slot.pinned_out.append(self._pinned_pool.acquire(req))
        else:
          slot.dev_out.append(0)
          slot.dev_out_caps.append(0)
          slot.pinned_out.append(np.empty(0, dtype=np.uint8))
      return dev_bytes
    except BaseException:
      self._release_slot_buffers(slot)
      raise

  def _release_slot_buffers(self, slot: _SlotState) -> None:
    for dptr in slot.dev_in:
      if dptr:
        with contextlib.suppress(Exception):
          self._rt.mem_free(dptr)
    for dptr in slot.dev_out:
      if dptr:
        with contextlib.suppress(Exception):
          self._rt.mem_free(dptr)
    for buf in slot.pinned_in:
      with contextlib.suppress(Exception):
        self._pinned_pool.release(buf)
    for buf in slot.pinned_out:
      with contextlib.suppress(Exception):
        self._pinned_pool.release(buf)
    slot.dev_in.clear()
    slot.dev_in_caps.clear()
    slot.pinned_in.clear()
    slot.dev_out.clear()
    slot.dev_out_caps.clear()
    slot.pinned_out.clear()
    slot.pending_d2h = False
    slot.chunk_idx = -1

  def _ensure_input_capacity(self, slot: _SlotState, k: int, need_bytes: int, stats: OverlapStats) -> None:
    if need_bytes <= slot.dev_in_caps[k]:
      return
    old_dptr = slot.dev_in[k]
    old_cap = slot.dev_in_caps[k]
    old_pin = slot.pinned_in[k]
    new_dptr = self._rt.mem_alloc(need_bytes)
    try:
      new_pin = self._pinned_pool.acquire(need_bytes)
    except BaseException:
      with contextlib.suppress(Exception):
        self._rt.mem_free(new_dptr)
      raise
    if old_dptr:
      self._rt.mem_free(old_dptr)
    self._pinned_pool.release(old_pin)
    slot.dev_in[k] = new_dptr
    slot.dev_in_caps[k] = need_bytes
    slot.pinned_in[k] = new_pin
    delta = need_bytes - old_cap
    if delta > 0:
      stats.device_staging_bytes_peak += delta
    stats.pinned_bytes_peak = max(stats.pinned_bytes_peak, self._pinned_pool.live_bytes)

  def _stage_and_h2d(
    self,
    slot: _SlotState,
    chunk_idx: int,
    in_arrs: tuple[np.ndarray, ...],
    out_specs: tuple[tuple[tuple[int, ...], np.dtype, int], ...],
    stream: int,
    stats: OverlapStats,
  ) -> None:
    if len(in_arrs) != len(slot.dev_in):
      raise ValueError(f"chunk {chunk_idx}: expected {len(slot.dev_in)} inputs, got {len(in_arrs)}")
    if len(out_specs) != len(slot.dev_out):
      raise ValueError(f"chunk {chunk_idx}: expected {len(slot.dev_out)} outputs, got {len(out_specs)}")
    slot.chunk_idx = chunk_idx
    slot.in_shapes = []
    slot.in_dtypes = []
    slot.in_nbytes = []
    for k, arr in enumerate(in_arrs):
      nbytes = int(arr.size * arr.dtype.itemsize)
      slot.in_shapes.append(arr.shape)
      slot.in_dtypes.append(arr.dtype)
      slot.in_nbytes.append(nbytes)
      if nbytes > 0:
        self._ensure_input_capacity(slot, k, nbytes, stats)
        dst_view = _typed_view(slot.pinned_in[k], arr.shape, arr.dtype, nbytes)
        np.copyto(dst_view, arr)
        self._rt.htod_async(slot.dev_in[k], int(slot.pinned_in[k].ctypes.data), nbytes, stream)
        stats.h2d_async_count += 1
        if self._device is not None:
          if hasattr(self._device, "uploads"):
            self._device.uploads += 1
          if hasattr(self._device, "upload_bytes"):
            self._device.upload_bytes += nbytes
    slot.out_shapes = [s for s, _, _ in out_specs]
    slot.out_dtypes = [dt for _, dt, _ in out_specs]
    slot.out_nbytes = [nb for _, _, nb in out_specs]

  def _make_chunk_slot(self, slot: _SlotState, stream: int) -> ChunkSlot:
    in_views = tuple(
      _typed_view(slot.pinned_in[k], slot.in_shapes[k], slot.in_dtypes[k], slot.in_nbytes[k])
      for k in range(len(slot.dev_in))
    )
    out_views = tuple(
      _typed_view(slot.pinned_out[k], slot.out_shapes[k], slot.out_dtypes[k], slot.out_nbytes[k])
      for k in range(len(slot.dev_out))
    )
    in_das: tuple[DeviceArray, ...] = ()
    out_das: tuple[DeviceArray, ...] = ()
    if self._device is not None:
      in_das = tuple(
        DeviceArray(in_views[k], self._device, StagingDeviceBuffer(slot.dev_in[k], slot.dev_in_caps[k]), dirty=False)
        for k in range(len(slot.dev_in))
      )
      out_das = tuple(
        DeviceArray(out_views[k], self._device, StagingDeviceBuffer(slot.dev_out[k], slot.dev_out_caps[k]), dirty=True)
        for k in range(len(slot.dev_out))
      )
    return ChunkSlot(
      slot_idx=slot.slot_idx,
      chunk_idx=slot.chunk_idx,
      compute_stream=stream,
      input_dptrs=tuple(slot.dev_in),
      input_nbytes=tuple(slot.in_nbytes),
      input_pinned=in_views,
      output_dptrs=tuple(slot.dev_out),
      output_nbytes=tuple(slot.out_nbytes),
      output_pinned=out_views,
      input_device_arrays=in_das,
      output_device_arrays=out_das,
    )

  def _build_host_output(self, slot: _SlotState, single_output: bool) -> Any:
    views = tuple(
      _typed_view(slot.pinned_out[k], slot.out_shapes[k], slot.out_dtypes[k], slot.out_nbytes[k])
      for k in range(len(slot.dev_out))
    )
    return views[0] if single_output else views

  def _invoke_compute(self, compute_fn: Callable[[int, ChunkSlot], None], chunk_slot: ChunkSlot, stream: int) -> None:
    prev_stream = self._rt.get_compute_stream()
    self._rt.set_compute_stream(stream)
    try:
      with _cupy_external_stream(self._device, stream):
        compute_fn(chunk_slot.chunk_idx, chunk_slot)
    finally:
      self._rt.set_compute_stream(prev_stream)

  def _issue_dtoh(self, slot: _SlotState, stream: int, stats: OverlapStats) -> None:
    for k, nbytes in enumerate(slot.out_nbytes):
      if nbytes > 0:
        self._rt.dtoh_async(int(slot.pinned_out[k].ctypes.data), slot.dev_out[k], nbytes, stream)
        stats.dtoh_async_count += 1
        if self._device is not None:
          if hasattr(self._device, "downloads"):
            self._device.downloads += 1
          if hasattr(self._device, "download_bytes"):
            self._device.download_bytes += nbytes

  def run(
    self,
    n_chunks: int,
    *,
    get_inputs: Callable[[int], np.ndarray | Sequence[np.ndarray]],
    get_output_specs: Callable[[int], Any],
    compute_fn: Callable[[int, ChunkSlot], None],
    on_output_ready: Callable[[int, Any], None],
    live_budget_fn: Callable[[], int | None] | None = None,
    extra_working_bytes: int = 0,
    force_serial: bool = False,
  ) -> OverlapStats:
    """Execute ``n_chunks`` chunks with 2-stream H2D / Compute / D2H overlap.

    Automatically falls back to 1-stream sequential execution if ``n_chunks <= 1``,
    ``force_serial=True``, ``live_budget_fn()`` reports insufficient VRAM for
    two concurrent staging slots (``2 * slot_bytes + extra_working_bytes > budget``),
    or pinned/device staging allocation for the second slot runs out of memory.
    """
    if self._closed:
      raise RuntimeError("TwoStreamChunkPipeline is closed")
    if n_chunks < 0:
      raise ValueError(f"n_chunks must be non-negative, got {n_chunks}")
    stats = OverlapStats()
    if n_chunks == 0:
      return stats

    # Inspect chunk 0 inputs and all chunk output specs to size reusable staging slots
    in0, _ = _normalize_inputs(get_inputs(0))
    all_out_specs: list[tuple[tuple[tuple[int, ...], np.dtype, int], ...]] = []
    single_output = True
    for i in range(n_chunks):
      parsed, is_single = _normalize_output_specs(get_output_specs(i))
      if i == 0:
        single_output = is_single
      all_out_specs.append(parsed)

    in_caps = [int(a.size * a.dtype.itemsize) for a in in0]
    n_outs = len(all_out_specs[0])
    out_caps = [max((specs[k][2] for specs in all_out_specs), default=0) for k in range(n_outs)]
    slot_bytes = sum(in_caps) + sum(out_caps)
    extra_bytes = max(int(extra_working_bytes), 0)

    use_overlap = (not force_serial) and (n_chunks >= 2)
    if use_overlap and live_budget_fn is not None:
      budget = live_budget_fn()
      if budget is not None and (2 * slot_bytes + extra_bytes) > int(budget):
        use_overlap = False
    if use_overlap and (2 * slot_bytes) > self._pinned_pool.max_bytes:
      use_overlap = False

    active_slots: list[_SlotState] = []
    try:
      # Always allocate slot 0 first
      dev0 = self._allocate_slot_buffers(self._slots[0], in_caps, out_caps)
      active_slots.append(self._slots[0])
      total_dev_bytes = dev0

      # Allocate slot 1 if overlapping; gracefully degrade to 1-stream on OOM
      if use_overlap:
        try:
          dev1 = self._allocate_slot_buffers(self._slots[1], in_caps, out_caps)
          active_slots.append(self._slots[1])
          total_dev_bytes += dev1
        except MemoryError:
          use_overlap = False

      stats.device_staging_bytes_peak = total_dev_bytes
      stats.pinned_bytes_peak = self._pinned_pool.live_bytes

      if not use_overlap:
        self._run_serial(
          n_chunks=n_chunks,
          in0=in0,
          all_out_specs=all_out_specs,
          single_output=single_output,
          get_inputs=get_inputs,
          compute_fn=compute_fn,
          on_output_ready=on_output_ready,
          stats=stats,
        )
      else:
        self._run_two_stream(
          n_chunks=n_chunks,
          in0=in0,
          all_out_specs=all_out_specs,
          single_output=single_output,
          get_inputs=get_inputs,
          compute_fn=compute_fn,
          on_output_ready=on_output_ready,
          stats=stats,
        )
      return stats
    finally:
      # Synchronize both streams before freeing any staging buffers so in-flight
      # device operations never touch released device or pinned host memory.
      with contextlib.suppress(Exception):
        self._rt.stream_sync(self._compute_stream)
      with contextlib.suppress(Exception):
        self._rt.stream_sync(self._copy_stream)
      for slot in active_slots:
        self._release_slot_buffers(slot)

  def _run_serial(
    self,
    *,
    n_chunks: int,
    in0: tuple[np.ndarray, ...],
    all_out_specs: list[tuple[tuple[tuple[int, ...], np.dtype, int], ...]],
    single_output: bool,
    get_inputs: Callable[[int], np.ndarray | Sequence[np.ndarray]],
    compute_fn: Callable[[int, ChunkSlot], None],
    on_output_ready: Callable[[int, Any], None],
    stats: OverlapStats,
  ) -> None:
    slot = self._slots[0]
    stream = self._compute_stream
    for i in range(n_chunks):
      in_arrs = in0 if i == 0 else _normalize_inputs(get_inputs(i))[0]
      self._stage_and_h2d(slot, i, in_arrs, all_out_specs[i], stream, stats)
      chunk_slot = self._make_chunk_slot(slot, stream)
      self._invoke_compute(compute_fn, chunk_slot, stream)
      self._issue_dtoh(slot, stream, stats)
      self._rt.stream_sync(stream)
      on_output_ready(i, self._build_host_output(slot, single_output))
      stats.chunks_serial_fallback += 1

  def _run_two_stream(
    self,
    *,
    n_chunks: int,
    in0: tuple[np.ndarray, ...],
    all_out_specs: list[tuple[tuple[tuple[int, ...], np.dtype, int], ...]],
    single_output: bool,
    get_inputs: Callable[[int], np.ndarray | Sequence[np.ndarray]],
    compute_fn: Callable[[int, ChunkSlot], None],
    on_output_ready: Callable[[int, Any], None],
    stats: OverlapStats,
  ) -> None:
    copy_s = self._copy_stream
    comp_s = self._compute_stream
    slots = self._slots

    # 1. Prime chunk 0 on copy_stream -> record h2d_done[0]
    self._stage_and_h2d(slots[0], 0, in0, all_out_specs[0], copy_s, stats)
    self._rt.event_record(slots[0].h2d_done, copy_s)

    # 2. Steady-state double-buffered overlap loop
    for i in range(n_chunks):
      slot_idx = i & 1
      other_idx = 1 - slot_idx
      cur = slots[slot_idx]
      other = slots[other_idx]

      # Compute(i) waits on h2d_done[slot], executes on compute_stream, records compute_done[slot]
      self._rt.stream_wait_event(comp_s, cur.h2d_done)
      stats.event_waits += 1
      chunk_slot = self._make_chunk_slot(cur, comp_s)
      self._invoke_compute(compute_fn, chunk_slot, comp_s)
      self._rt.event_record(cur.compute_done, comp_s)

      # BEFORE synchronizing compute_stream for chunk i:
      # (a) If the alternate slot holds an in-flight D2H(i-1), sync its d2h_done and deliver output i-1
      #     in exact order while Compute(i) runs concurrently on compute_stream.
      if other.pending_d2h:
        self._wait_d2h_event(other.d2h_done)
        on_output_ready(other.chunk_idx, self._build_host_output(other, single_output))
        other.pending_d2h = False

      # (b) Prefetch chunk i+1 into the now-idle alternate slot on copy_stream
      if i + 1 < n_chunks:
        next_in, _ = _normalize_inputs(get_inputs(i + 1))
        self._stage_and_h2d(other, i + 1, next_in, all_out_specs[i + 1], copy_s, stats)
        self._rt.event_record(other.h2d_done, copy_s)

      # Enqueue D2H(i) on copy_stream waiting on compute_done[slot], record d2h_done[slot]
      self._rt.stream_wait_event(copy_s, cur.compute_done)
      stats.event_waits += 1
      self._issue_dtoh(cur, copy_s, stats)
      self._rt.event_record(cur.d2h_done, copy_s)
      cur.pending_d2h = True
      stats.chunks_overlapped += 1

    # 3. Drain final slot in exact order and sync both streams
    last = slots[(n_chunks - 1) & 1]
    if last.pending_d2h:
      self._wait_d2h_event(last.d2h_done)
      on_output_ready(last.chunk_idx, self._build_host_output(last, single_output))
      last.pending_d2h = False
    self._rt.stream_sync(comp_s)
    self._rt.stream_sync(copy_s)

  def close(self) -> None:
    """Destroy CUDA streams, events, and any owned pinned staging pool."""
    if self._closed:
      return
    self._closed = True
    for slot in self._slots:
      self._release_slot_buffers(slot)
      for ev in (slot.h2d_done, slot.compute_done, slot.d2h_done):
        if ev:
          with contextlib.suppress(Exception):
            self._rt.event_destroy(ev)
      slot.h2d_done = 0
      slot.compute_done = 0
      slot.d2h_done = 0
    self._slots.clear()
    if self._compute_stream:
      with contextlib.suppress(Exception):
        self._rt.stream_destroy(self._compute_stream)
      self._compute_stream = 0
    if self._copy_stream:
      with contextlib.suppress(Exception):
        self._rt.stream_destroy(self._copy_stream)
      self._copy_stream = 0
    if self._owns_pinned_pool:
      with contextlib.suppress(Exception):
        self._pinned_pool.clear(force=True)

  def __enter__(self) -> TwoStreamChunkPipeline:
    return self

  def __exit__(self, exc_type, exc, tb) -> None:
    self.close()

  def __del__(self) -> None:
    with contextlib.suppress(Exception):
      self.close()
