"""Deterministic tests for the native CUDA 2-stream H2D / Compute / D2H overlap runtime
and reusable double-buffered chunk pipeline.

Exercises the real compiled C library in ``parakeet/backends/cuda_rt.py`` via
``parakeet_cu_init_overlap_custom`` with memory-backed mock C callbacks that record an
exact global operation trace ``[(op, stream_id, arg), ...]``, verifying:
1. Thread-local ``compute_stream`` routing for ``parakeet_cu_dispatch``, ``cuGraphLaunch``,
   ``cuMemsetD8Async``, and ``cuMemcpyHtoDAsync``, plus safe reset on ``parakeet_cu_end_call``.
2. ``PinnedHostPool`` bounded capacity, best-fit reuse, eviction, and leak-free cleanup.
3. True 2-stream overlap proved mathematically from the recorded trace:
   - ``H2D(i+1)`` on ``copy_stream`` is enqueued BEFORE ``Compute(i)`` synchronizes/completes.
   - Every ``Compute(i)`` has ``cuStreamWaitEvent(compute_stream, h2d_done[i%2])`` AFTER
     ``cuEventRecord(h2d_done[i%2], copy_stream)``.
   - Every ``D2H(i)`` has ``cuStreamWaitEvent(copy_stream, compute_done[i%2])`` AFTER
     ``cuEventRecord(compute_done[i%2], compute_stream)``.
4. Exact numerical correctness across uneven final chunks, multi-input/multi-output
   reductions and non-commutative scans, mid-stream exceptions (zero leaked streams,
   events, device pointers, or pinned allocations), live-VRAM pressure fallback to
   1-stream sequential execution, and ``DeviceArray`` zero-copy staging integration.
"""

from __future__ import annotations

import ctypes
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.cuda import create_two_stream_pipeline, cuda_overlap_available
from parakeet.backends.cuda_overlap import (
  OverlapStats,
  PinnedHostPool,
  StagingDeviceBuffer,
  TwoStreamChunkPipeline,
)
from parakeet.backends.cuda_rt import (
  CU_EVENT_DISABLE_TIMING,
  CU_MEMHOSTALLOC_PORTABLE,
  CU_STREAM_NON_BLOCKING,
  NativeCudaRuntime,
  ParakeetCuKDesc,
)
from parakeet.backends.device import DeviceArray, NativeDeviceBuffer


@pytest.fixture(autouse=True, scope="module")
def _restore_native_cuda_driver_after_mocks():
  """Restore ``libcuda.so`` driver hooks after mock-driver tests so subsequent
  real-GPU CUDA tests in the same pytest process never jump into GC'd mock
  ``CFUNCTYPE`` callbacks."""
  yield
  if sys.platform != "win32":
    try:
      NativeCudaRuntime(init_driver=False).lib.parakeet_cu_init()
    except Exception:  # noqa: BLE001
      pass
  from parakeet.backends.cuda import CudaDevice

  CudaDevice._instance = None
  par.api._backends.pop("cuda", None)


class _MockCudaOverlapDriver:
  """Real-memory mock CUDA driver recording a global ``[(op, stream_id, arg), ...]`` trace."""

  def __init__(self, rt: NativeCudaRuntime) -> None:
    self.rt = rt
    self.lib = rt.lib
    self.trace: list[tuple[str, int, object]] = []
    self.live_streams: set[int] = set()
    self.live_events: set[int] = set()
    self.live_dptrs: dict[int, ctypes.Array] = {}
    self.live_host_ptrs: dict[int, ctypes.Array] = {}
    self.stream_flags: list[int] = []
    self.event_flags: list[int] = []
    self.host_alloc_flags: list[int] = []
    self.host_alloc_count = 0
    self.fail_mem_alloc_after: int | None = None
    self._mem_alloc_calls = 0

    self._next_stream = 0x1001
    self._next_event = 0x2001
    self._next_graph_handle = 0x3001

    class KernelNodeParams(ctypes.Structure):
      _fields_ = [
        ("func", ctypes.c_void_p),
        ("gridDimX", ctypes.c_uint32),
        ("gridDimY", ctypes.c_uint32),
        ("gridDimZ", ctypes.c_uint32),
        ("blockDimX", ctypes.c_uint32),
        ("blockDimY", ctypes.c_uint32),
        ("blockDimZ", ctypes.c_uint32),
        ("sharedMemBytes", ctypes.c_uint32),
        ("kernelParams", ctypes.POINTER(ctypes.c_void_p)),
        ("extra", ctypes.c_void_p),
        ("kern", ctypes.c_void_p),
        ("ctx", ctypes.c_void_p),
      ]

    class MemsetNodeParams(ctypes.Structure):
      _fields_ = [
        ("dst", ctypes.c_uint64),
        ("pitch", ctypes.c_size_t),
        ("value", ctypes.c_uint32),
        ("elementSize", ctypes.c_uint32),
        ("width", ctypes.c_size_t),
        ("height", ctypes.c_size_t),
      ]

    LAUNCH_T = ctypes.CFUNCTYPE(
      ctypes.c_int32,
      ctypes.c_void_p,
      ctypes.c_uint32,
      ctypes.c_uint32,
      ctypes.c_uint32,
      ctypes.c_uint32,
      ctypes.c_uint32,
      ctypes.c_uint32,
      ctypes.c_uint32,
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_void_p,
    )
    ALLOC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
    FREE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64)
    MEMSET_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_size_t, ctypes.c_void_p)
    HTOD_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    DTOH_SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
    DTOH_ASYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
    SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
    STREAM_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
    STREAM_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
    EVENT_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
    EVENT_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
    EVENT_RECORD_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
    STREAM_WAIT_EVENT_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)
    HOST_ALLOC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint32)
    HOST_FREE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)

    G_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
    G_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
    G_ADD_K_T = ctypes.CFUNCTYPE(
      ctypes.c_int32,
      ctypes.POINTER(ctypes.c_void_p),
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_size_t,
      ctypes.POINTER(KernelNodeParams),
    )
    G_ADD_M_T = ctypes.CFUNCTYPE(
      ctypes.c_int32,
      ctypes.POINTER(ctypes.c_void_p),
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_size_t,
      ctypes.POINTER(MemsetNodeParams),
      ctypes.c_void_p,
    )
    G_INST_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64)
    G_EXEC_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
    G_LAUNCH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
    G_SET_K_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(KernelNodeParams))
    G_SET_M_T = ctypes.CFUNCTYPE(
      ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(MemsetNodeParams), ctypes.c_void_p
    )

    @LAUNCH_T
    def cb_launch(fn, gx, gy, gz, bx, by, bz, smem, stream, kparams, extra):
      self.trace.append(("launch", int(stream or 0), int(fn or 0)))
      return 0

    @ALLOC_T
    def cb_mem_alloc(out_p, nbytes):
      self._mem_alloc_calls += 1
      if self.fail_mem_alloc_after is not None and self._mem_alloc_calls > self.fail_mem_alloc_after:
        return 2  # CUDA_ERROR_OUT_OF_MEMORY
      buf = (ctypes.c_uint8 * max(int(nbytes), 16))()
      addr = ctypes.addressof(buf)
      self.live_dptrs[addr] = buf
      out_p[0] = addr
      return 0

    @FREE_T
    def cb_mem_free(dptr):
      d = int(dptr)
      assert d in self.live_dptrs, f"double-free or unknown dptr {d:#x}"
      del self.live_dptrs[d]
      return 0

    @MEMSET_T
    def cb_memset(dst, val, nbytes, stream):
      ctypes.memset(int(dst), int(val), int(nbytes))
      self.trace.append(("memset", int(stream or 0), (int(dst), int(nbytes))))
      return 0

    @HTOD_T
    def cb_htod(dst_dptr, src_host, nbytes, stream):
      ctypes.memmove(int(dst_dptr), int(src_host), int(nbytes))
      self.trace.append(("htod_async", int(stream or 0), (int(dst_dptr), int(nbytes))))
      return 0

    @DTOH_SYNC_T
    def cb_dtoh_sync(dst_host, src_dptr, nbytes):
      ctypes.memmove(int(dst_host), int(src_dptr), int(nbytes))
      self.trace.append(("dtoh_sync", 0, (int(src_dptr), int(nbytes))))
      return 0

    @DTOH_ASYNC_T
    def cb_dtoh_async(dst_host, src_dptr, nbytes, stream):
      ctypes.memmove(int(dst_host), int(src_dptr), int(nbytes))
      self.trace.append(("dtoh_async", int(stream or 0), (int(src_dptr), int(nbytes))))
      return 0

    @SYNC_T
    def cb_stream_sync(stream):
      self.trace.append(("stream_sync", int(stream or 0), 0))
      return 0

    @STREAM_CREATE_T
    def cb_stream_create(out_s, flags):
      s = self._next_stream
      self._next_stream += 1
      self.live_streams.add(s)
      self.stream_flags.append(int(flags))
      out_s[0] = s
      self.trace.append(("stream_create", s, int(flags)))
      return 0

    @STREAM_DESTROY_T
    def cb_stream_destroy(stream):
      s = int(stream)
      assert s in self.live_streams, f"double-destroy or unknown stream {s:#x}"
      self.live_streams.remove(s)
      self.trace.append(("stream_destroy", s, 0))
      return 0

    @EVENT_CREATE_T
    def cb_event_create(out_ev, flags):
      ev = self._next_event
      self._next_event += 1
      self.live_events.add(ev)
      self.event_flags.append(int(flags))
      out_ev[0] = ev
      self.trace.append(("event_create", 0, ev))
      return 0

    @EVENT_DESTROY_T
    def cb_event_destroy(event):
      ev = int(event)
      assert ev in self.live_events, f"double-destroy or unknown event {ev:#x}"
      self.live_events.remove(ev)
      self.trace.append(("event_destroy", 0, ev))
      return 0

    @EVENT_RECORD_T
    def cb_event_record(event, stream):
      ev = int(event)
      assert ev in self.live_events, f"event_record on unknown event {ev:#x}"
      self.trace.append(("event_record", int(stream or 0), ev))
      return 0

    @STREAM_WAIT_EVENT_T
    def cb_stream_wait_event(stream, event, flags):
      ev = int(event)
      assert flags == 0, f"cuStreamWaitEvent flags must be 0, got {flags}"
      assert ev in self.live_events, f"stream_wait_event on unknown event {ev:#x}"
      self.trace.append(("stream_wait_event", int(stream or 0), ev))
      return 0

    @HOST_ALLOC_T
    def cb_host_alloc(out_p, nbytes, flags):
      buf = (ctypes.c_uint8 * max(int(nbytes), 16))()
      addr = ctypes.addressof(buf)
      self.live_host_ptrs[addr] = buf
      self.host_alloc_flags.append(int(flags))
      self.host_alloc_count += 1
      out_p[0] = addr
      return 0

    @HOST_FREE_T
    def cb_host_free(ptr):
      p = int(ptr)
      assert p in self.live_host_ptrs, f"double-free or unknown pinned host ptr {p:#x}"
      del self.live_host_ptrs[p]
      return 0

    @G_CREATE_T
    def cb_g_create(out_g, _fl):
      h = self._next_graph_handle
      self._next_graph_handle += 1
      out_g[0] = h
      return 0

    @G_DESTROY_T
    def cb_g_destroy(_g):
      return 0

    @G_ADD_K_T
    def cb_g_add_k(out_n, *_a):
      h = self._next_graph_handle
      self._next_graph_handle += 1
      out_n[0] = h
      return 0

    @G_ADD_M_T
    def cb_g_add_m(out_n, *_a):
      h = self._next_graph_handle
      self._next_graph_handle += 1
      out_n[0] = h
      return 0

    @G_INST_T
    def cb_g_inst(out_e, *_a):
      h = self._next_graph_handle
      self._next_graph_handle += 1
      out_e[0] = h
      return 0

    @G_EXEC_DESTROY_T
    def cb_g_exec_destroy(_e):
      return 0

    @G_LAUNCH_T
    def cb_g_launch(exec_h, stream):
      self.trace.append(("graph_launch", int(stream or 0), int(exec_h or 0)))
      return 0

    @G_SET_K_T
    def cb_g_set_k(*_a):
      return 0

    @G_SET_M_T
    def cb_g_set_m(*_a):
      return 0

    # Keep strong references to every ctypes callback so GC cannot collect them
    self._cbs = (
      cb_launch,
      cb_mem_alloc,
      cb_mem_free,
      cb_memset,
      cb_htod,
      cb_dtoh_sync,
      cb_dtoh_async,
      cb_stream_sync,
      cb_stream_create,
      cb_stream_destroy,
      cb_event_create,
      cb_event_destroy,
      cb_event_record,
      cb_stream_wait_event,
      cb_host_alloc,
      cb_host_free,
      cb_g_create,
      cb_g_destroy,
      cb_g_add_k,
      cb_g_add_m,
      cb_g_inst,
      cb_g_exec_destroy,
      cb_g_launch,
      cb_g_set_k,
      cb_g_set_m,
    )

    self.lib.parakeet_cu_init_custom(
      ctypes.cast(cb_launch, ctypes.c_void_p),
      ctypes.cast(cb_mem_alloc, ctypes.c_void_p),
      ctypes.cast(cb_mem_free, ctypes.c_void_p),
      ctypes.cast(cb_memset, ctypes.c_void_p),
      ctypes.cast(cb_htod, ctypes.c_void_p),
      ctypes.cast(cb_dtoh_sync, ctypes.c_void_p),
      ctypes.cast(cb_stream_sync, ctypes.c_void_p),
    )
    self.lib.parakeet_cu_init_graph_custom(
      ctypes.cast(cb_g_create, ctypes.c_void_p),
      ctypes.cast(cb_g_destroy, ctypes.c_void_p),
      ctypes.cast(cb_g_add_k, ctypes.c_void_p),
      ctypes.cast(cb_g_add_m, ctypes.c_void_p),
      ctypes.cast(cb_g_inst, ctypes.c_void_p),
      ctypes.cast(cb_g_exec_destroy, ctypes.c_void_p),
      ctypes.cast(cb_g_launch, ctypes.c_void_p),
      ctypes.cast(cb_g_set_k, ctypes.c_void_p),
      ctypes.cast(cb_g_set_m, ctypes.c_void_p),
    )
    self.lib.parakeet_cu_init_overlap_custom(
      ctypes.cast(cb_stream_create, ctypes.c_void_p),
      ctypes.cast(cb_stream_destroy, ctypes.c_void_p),
      ctypes.cast(cb_stream_sync, ctypes.c_void_p),
      ctypes.cast(cb_event_create, ctypes.c_void_p),
      ctypes.cast(cb_event_destroy, ctypes.c_void_p),
      ctypes.cast(cb_event_record, ctypes.c_void_p),
      ctypes.cast(cb_stream_wait_event, ctypes.c_void_p),
      ctypes.cast(cb_htod, ctypes.c_void_p),
      ctypes.cast(cb_dtoh_async, ctypes.c_void_p),
      ctypes.cast(cb_host_alloc, ctypes.c_void_p),
      ctypes.cast(cb_host_free, ctypes.c_void_p),
    )

  def device_view(self, dptr: int, shape: tuple[int, ...], dtype) -> np.ndarray:
    dt = np.dtype(dtype)
    nbytes = int(np.prod(shape)) * dt.itemsize if shape else dt.itemsize
    raw = (ctypes.c_uint8 * nbytes).from_address(int(dptr))
    return np.frombuffer(raw, dtype=dt).reshape(shape)

  def assert_zero_leaks(self) -> None:
    assert self.live_streams == set(), f"leaked CUDA streams: {self.live_streams}"
    assert self.live_events == set(), f"leaked CUDA events: {self.live_events}"
    assert self.live_dptrs == {}, f"leaked device pointers: {list(self.live_dptrs)}"
    assert self.live_host_ptrs == {}, f"leaked pinned host buffers: {list(self.live_host_ptrs)}"


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_compute_stream_routing_in_native_cuda_rt():
  """Verify parakeet_cu_set_compute_stream routes kernel launch, memset, H2D, and graph launch
  to the active thread-local compute stream and resets safely on parakeet_cu_end_call."""
  rt = NativeCudaRuntime(init_driver=False)
  drv = _MockCudaOverlapDriver(rt)
  assert rt.overlap_available() is True

  class Buf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_void_p),
      ("nbytes", ctypes.c_int64),
      ("refcount", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class Ctx(ctypes.Structure):
    _fields_ = [("b0", ctypes.c_void_p), ("b1", ctypes.c_void_p)]

  FB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)

  @FB_T
  def mock_fb(k, *_a):
    raise AssertionError(f"unexpected fallback kernel={k}")

  dispatch = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(
    rt.dispatch_address
  )

  descs = (ParakeetCuKDesc * 1)()
  descs[0].cu_fn = 0x5000
  descs[0].is_map = 1
  descs[0].block_threads = 256
  descs[0].n_bufs = 2
  descs[0].buf_offsets[0] = Ctx.b0.offset
  descs[0].buf_offsets[1] = Ctx.b1.offset
  descs[0].buf_written[0] = 0
  descs[0].buf_written[1] = 1

  custom_stream = rt.stream_create(CU_STREAM_NON_BLOCKING)
  host_a = (ctypes.c_uint8 * 256)()
  host_b = (ctypes.c_uint8 * 256)()
  out_d, out_i = (ctypes.c_int32 * 2)(), (ctypes.c_int32 * 2)()
  out_s = (ctypes.c_int64 * 7)()
  out_en, out_ek = ctypes.c_int32(0), (ctypes.c_int32 * 16)()

  try:
    # 1. Eager dispatch with H2D (flags=0) and memset (flags=4) on custom compute_stream
    drv.trace.clear()
    rt.set_compute_stream(custom_stream)
    assert rt.get_compute_stream() == custom_stream

    rt.lib.parakeet_cu_begin_call(
      0, 40, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 1, 0x100, 0x200, 0x300, 0x400, 16
    )
    b0 = Buf(ctypes.addressof(host_a), 256, 1, 0)  # triggers H2D
    b1 = Buf(ctypes.addressof(host_b), 256, 1, 4)  # triggers memset
    ctx = Ctx(ctypes.addressof(b0), ctypes.addressof(b1))
    assert dispatch(0, ctypes.addressof(ctx), 64, 1) == 0
    rt.lib.parakeet_cu_end_call(out_d, out_i, 0, out_s, ctypes.byref(out_en), out_ek)

    # Caller-scoped compute_stream MUST persist across consecutive calls until explicitly reset
    assert rt.get_compute_stream() == custom_stream
    assert out_s[4] == 0

    # Second consecutive call in the same compute_stream scope must ALSO route to custom_stream
    rt.lib.parakeet_cu_begin_call(
      0, 40, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 1, 0x100, 0x200, 0x300, 0x400, 16
    )
    b0_2 = Buf(ctypes.addressof(host_a), 256, 1, 0)
    b1_2 = Buf(ctypes.addressof(host_b), 256, 1, 4)
    ctx_2 = Ctx(ctypes.addressof(b0_2), ctypes.addressof(b1_2))
    assert dispatch(0, ctypes.addressof(ctx_2), 64, 1) == 0
    rt.lib.parakeet_cu_end_call(out_d, out_i, 0, out_s, ctypes.byref(out_en), out_ek)
    assert rt.get_compute_stream() == custom_stream
    assert out_s[4] == 0

    htod_streams = [s for op, s, _ in drv.trace if op == "htod_async"]
    memset_streams = [s for op, s, _ in drv.trace if op == "memset"]
    launch_streams = [s for op, s, _ in drv.trace if op == "launch"]
    assert htod_streams == [custom_stream, custom_stream]
    assert memset_streams == [custom_stream, custom_stream]
    assert launch_streams == [custom_stream, custom_stream]

    # Pool reclamation while compute_stream is active MUST sync custom_stream before mem_free
    drv.trace.clear()
    rt.release_cached_arenas()
    sync_streams = [s for op, s, _ in drv.trace if op == "stream_sync"]
    assert custom_stream in sync_streams

    # 2. CUDA Graph launch routed to custom compute_stream (Step 1 warms arena, Step 2 records+launches graph)
    SYNTH_BASE = 0xD000000000000000
    call_key = 0x99887766
    pin_in = rt.mem_alloc(256)
    pin_out = rt.mem_alloc(256)
    try:
      for step in range(2):
        drv.trace.clear()
        rt.set_compute_stream(custom_stream)
        rt.lib.parakeet_cu_begin_call(
          0, 40, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 1, 0x100, 0x200, 0x300, 0x400, 16
        )
        rt.lib.parakeet_cu_begin_call_ex(call_key, 1, 0)
        rt.lib.parakeet_cu_add_pinned(ctypes.addressof(host_a), pin_in, 256, 0, 0)
        rt.lib.parakeet_cu_add_pinned(ctypes.addressof(host_b), pin_out, 256, 1, 0)
        b_in = Buf(ctypes.addressof(host_a), 256, 1, 0)
        b_dev = Buf(SYNTH_BASE | (0 << 24) | 1, 256, 1, 16 | 2)
        c_g = Ctx(ctypes.addressof(b_in), ctypes.addressof(b_dev))
        assert dispatch(0, ctypes.addressof(c_g), 64, 1) == 0
        assert dispatch(-2, b_dev.data, 0, 0) == 0
        rt.lib.parakeet_cu_end_call(out_d, out_i, 2, out_s, ctypes.byref(out_en), out_ek)
        assert rt.get_compute_stream() == custom_stream
        if step == 1:
          g_streams = [s for op, s, _ in drv.trace if op == "graph_launch"]
          assert g_streams == [custom_stream]
    finally:
      rt.set_compute_stream(0)
      rt.mem_free(pin_in)
      rt.mem_free(pin_out)
      rt.release_cached_arenas()

    # 3. Default call (after explicit reset) runs on default stream 0
    drv.trace.clear()
    rt.lib.parakeet_cu_begin_call(
      0, 40, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 1, 0x100, 0x200, 0x300, 0x400, 16
    )
    b0 = Buf(ctypes.addressof(host_a), 256, 1, 0)
    b1 = Buf(ctypes.addressof(host_b), 256, 1, 4)
    ctx = Ctx(ctypes.addressof(b0), ctypes.addressof(b1))
    assert dispatch(0, ctypes.addressof(ctx), 64, 1) == 0
    rt.lib.parakeet_cu_end_call(out_d, out_i, 0, out_s, ctypes.byref(out_en), out_ek)
    assert [s for op, s, _ in drv.trace if op == "launch"] == [0]

    # 4. Binding pool to custom_stream and destroying custom_stream must unbind pool->stream cleanly
    # so subsequent release_cached_arenas() NEVER calls stream_sync on the destroyed handle!
    temp_stream = rt.stream_create(CU_STREAM_NON_BLOCKING)
    rt.lib.parakeet_cu_begin_call(
      temp_stream, 40, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 1, 0x100, 0x200, 0x300, 0x400, 16
    )
    b0_t = Buf(ctypes.addressof(host_a), 256, 1, 0)
    b1_t = Buf(ctypes.addressof(host_b), 256, 1, 4)
    ctx_t = Ctx(ctypes.addressof(b0_t), ctypes.addressof(b1_t))
    assert dispatch(0, ctypes.addressof(ctx_t), 64, 1) == 0
    rt.lib.parakeet_cu_end_call(out_d, out_i, 0, out_s, ctypes.byref(out_en), out_ek)
    rt.stream_destroy(temp_stream)
    drv.trace.clear()
    rt.release_cached_arenas()
    assert temp_stream not in [s for op, s, _ in drv.trace if op == "stream_sync"]
  finally:
    rt.set_compute_stream(0)
    rt.release_cached_arenas()
    rt.stream_destroy(custom_stream)

  drv.assert_zero_leaks()


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_pinned_host_pool_bounds_reuse_and_cleanup():
  """Verify PinnedHostPool portability flag, writable NumPy views, reuse, eviction, and cap."""
  rt = NativeCudaRuntime(init_driver=False)
  drv = _MockCudaOverlapDriver(rt)

  with PinnedHostPool(rt, max_bytes=4096) as pool:
    b0 = pool.acquire(1024)
    assert isinstance(b0, np.ndarray)
    assert b0.dtype == np.uint8 and b0.shape == (1024,) and b0.flags.writeable
    b0[:4] = np.array([10, 20, 30, 40], dtype=np.uint8)
    ptr0 = b0.ctypes.data
    assert drv.host_alloc_flags == [CU_MEMHOSTALLOC_PORTABLE]

    # Release and re-acquire: best-fit reuse should return exact same pinned pointer
    pool.release(b0)
    assert pool.in_use_bytes == 0 and pool.cached_bytes == 1024
    b1 = pool.acquire(512)
    assert b1.ctypes.data == ptr0
    assert drv.host_alloc_count == 1
    pool.release(b1)

    # Acquire a 4096-byte buffer: must evict the 1024-byte cached block to stay within max_bytes
    b_big = pool.acquire(4096)
    assert pool.live_bytes == 4096
    assert pool.cached_bytes == 0

    # Exceeding max_bytes while in use must raise MemoryError
    with pytest.raises(MemoryError, match="PinnedHostPool cap exceeded"):
      pool.acquire(16)

    pool.release(b_big)
    freed = pool.clear()
    assert freed == 4096
    assert pool.live_bytes == 0

  drv.assert_zero_leaks()


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_two_stream_overlap_trace_and_event_dependencies():
  """Prove mathematically from the native C trace that TwoStreamChunkPipeline overlaps
  H2D(i+1) before Compute(i) completes and enforces exact CUDA event dependencies."""
  rt = NativeCudaRuntime(init_driver=False)
  drv = _MockCudaOverlapDriver(rt)

  n_total = 1000
  chunk_size = 224  # 5 chunks: [224, 224, 224, 224, 104] (uneven final chunk!)
  starts = list(range(0, n_total, chunk_size))
  stops = [min(s + chunk_size, n_total) for s in starts]
  n_chunks = len(starts)
  assert n_chunks == 5 and (stops[-1] - starts[-1]) == 104

  rng = np.random.default_rng(2026)
  x = rng.standard_normal(n_total).astype(np.float32)
  out_host = np.empty(n_total, dtype=np.float32)
  delivered_order: list[int] = []

  with TwoStreamChunkPipeline(rt) as pipe:
    copy_s = pipe.copy_stream
    comp_s = pipe.compute_stream
    assert copy_s != comp_s and copy_s != 0 and comp_s != 0
    assert drv.stream_flags == [CU_STREAM_NON_BLOCKING, CU_STREAM_NON_BLOCKING]
    assert drv.event_flags == [CU_EVENT_DISABLE_TIMING] * 6
    slot_events = pipe.slot_events  # ((h2d_0, comp_0, d2h_0), (h2d_1, comp_1, d2h_1))

    drv.trace.clear()

    def compute_fn(chunk_idx: int, slot) -> None:
      assert rt.get_compute_stream() == comp_s
      assert slot.compute_stream == comp_s
      assert slot.slot_idx == (chunk_idx & 1)
      drv.trace.append(("compute", comp_s, chunk_idx))
      n_el = stops[chunk_idx] - starts[chunk_idx]
      dev_in = drv.device_view(slot.in_dptr, (n_el,), np.float32)
      dev_out = drv.device_view(slot.out_dptr, (n_el,), np.float32)
      np.copyto(dev_out, dev_in * np.float32(3.0) + np.float32(1.5))

    def on_output_ready(chunk_idx: int, host_out: np.ndarray) -> None:
      delivered_order.append(chunk_idx)
      out_host[starts[chunk_idx] : stops[chunk_idx]] = host_out

    stats = pipe.run(
      n_chunks,
      get_inputs=lambda i: x[starts[i] : stops[i]],
      get_output_specs=lambda i: ((stops[i] - starts[i],), np.float32),
      compute_fn=compute_fn,
      on_output_ready=on_output_ready,
    )

    trace = list(drv.trace)

  # --- Numerical & stats verification ---
  expected = x * np.float32(3.0) + np.float32(1.5)
  np.testing.assert_allclose(out_host, expected, rtol=0, atol=0)
  assert delivered_order == list(range(n_chunks))
  assert isinstance(stats, OverlapStats)
  assert stats.chunks_overlapped == n_chunks
  assert stats.chunks_serial_fallback == 0
  assert stats.h2d_async_count == n_chunks
  assert stats.dtoh_async_count == n_chunks
  assert stats.event_waits == 2 * n_chunks
  assert stats.device_staging_bytes_peak == 2 * (chunk_size * 4 * 2)
  assert stats.pinned_bytes_peak >= 2 * (chunk_size * 4 * 2)

  # --- Mathematical trace verification ---
  h2d_indices = [idx for idx, (op, s, _) in enumerate(trace) if op == "htod_async" and s == copy_s]
  comp_indices = [idx for idx, (op, s, _) in enumerate(trace) if op == "compute" and s == comp_s]
  dtoh_indices = [idx for idx, (op, s, _) in enumerate(trace) if op == "dtoh_async" and s == copy_s]
  comp_sync_indices = [idx for idx, (op, s, _) in enumerate(trace) if op == "stream_sync" and s == comp_s]

  assert len(h2d_indices) == n_chunks
  assert len(comp_indices) == n_chunks
  assert len(dtoh_indices) == n_chunks

  # Assertion 1: H2D(chunk i+1) on copy_stream is enqueued BEFORE Compute(chunk i) synchronizes/completes
  for i in range(n_chunks - 1):
    assert comp_indices[i] < h2d_indices[i + 1] < dtoh_indices[i], (
      f"chunk {i}: expected Compute({i}) < H2D({i + 1}) < D2H({i}), got "
      f"{comp_indices[i]}, {h2d_indices[i + 1]}, {dtoh_indices[i]}"
    )
    # compute_stream must NOT have been synchronized before H2D(i+1) was enqueued
    assert all(cs > h2d_indices[i + 1] for cs in comp_sync_indices)

  # Assertion 2: Every Compute(i) has cuStreamWaitEvent(compute_stream, h2d_done[i%2])
  # AFTER cuEventRecord(h2d_done[i%2], copy_stream) (and after H2D(i))
  for i in range(n_chunks):
    h2d_ev = slot_events[i & 1][0]
    rec_positions = [
      idx for idx in range(h2d_indices[i] + 1, comp_indices[i]) if trace[idx] == ("event_record", copy_s, h2d_ev)
    ]
    wait_positions = [
      idx for idx in range(h2d_indices[i] + 1, comp_indices[i]) if trace[idx] == ("stream_wait_event", comp_s, h2d_ev)
    ]
    assert rec_positions, f"missing cuEventRecord(h2d_done[{i & 1}], copy_stream) for chunk {i}"
    assert wait_positions, f"missing cuStreamWaitEvent(compute_stream, h2d_done[{i & 1}]) for chunk {i}"
    assert rec_positions[-1] < wait_positions[-1] < comp_indices[i]

  # Assertion 3: Every D2H(i) has cuStreamWaitEvent(copy_stream, compute_done[i%2])
  # AFTER cuEventRecord(compute_done[i%2], compute_stream) (and after Compute(i))
  for i in range(n_chunks):
    comp_ev = slot_events[i & 1][1]
    rec_positions = [
      idx for idx in range(comp_indices[i] + 1, dtoh_indices[i]) if trace[idx] == ("event_record", comp_s, comp_ev)
    ]
    wait_positions = [
      idx for idx in range(comp_indices[i] + 1, dtoh_indices[i]) if trace[idx] == ("stream_wait_event", copy_s, comp_ev)
    ]
    assert rec_positions, f"missing cuEventRecord(compute_done[{i & 1}], compute_stream) for chunk {i}"
    assert wait_positions, f"missing cuStreamWaitEvent(copy_stream, compute_done[{i & 1}]) for chunk {i}"
    assert rec_positions[-1] < wait_positions[-1] < dtoh_indices[i]

  # Zero leaked CUDA resources
  drv.assert_zero_leaks()


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_two_stream_multi_buffer_reduction_and_noncommutative_scan():
  """Verify multi-input/multi-output chunked reduction (X.T @ Y) and exact-order
  non-commutative affine scan across uneven chunks."""
  rt = NativeCudaRuntime(init_driver=False)
  drv = _MockCudaOverlapDriver(rt)

  # 1. Multi-input / multi-output reduction: (X.T @ Y, sum(X, axis=0)) over 6 uneven chunks
  n_rows, d_x, d_y = 333, 8, 5
  chunk_rows = 64  # 6 chunks: 5x64 + 13
  starts = list(range(0, n_rows, chunk_rows))
  stops = [min(s + chunk_rows, n_rows) for s in starts]
  rng = np.random.default_rng(7)
  x = rng.standard_normal((n_rows, d_x)).astype(np.float32)
  y = rng.standard_normal((n_rows, d_y)).astype(np.float32)

  acc_xty = np.zeros((d_x, d_y), dtype=np.float32)
  acc_sum = np.zeros((d_x,), dtype=np.float32)

  with TwoStreamChunkPipeline(rt) as pipe:

    def compute_red(i: int, slot) -> None:
      rows = stops[i] - starts[i]
      dx = drv.device_view(slot.input_dptrs[0], (rows, d_x), np.float32)
      dy = drv.device_view(slot.input_dptrs[1], (rows, d_y), np.float32)
      out0 = drv.device_view(slot.output_dptrs[0], (d_x, d_y), np.float32)
      out1 = drv.device_view(slot.output_dptrs[1], (d_x,), np.float32)
      np.copyto(out0, dx.T @ dy)
      np.copyto(out1, np.sum(dx, axis=0))

    def on_red_ready(i: int, outs: tuple[np.ndarray, np.ndarray]) -> None:
      nonlocal acc_xty, acc_sum
      acc_xty = acc_xty + outs[0]
      acc_sum = acc_sum + outs[1]

    stats = pipe.run(
      len(starts),
      get_inputs=lambda i: (x[starts[i] : stops[i]], y[starts[i] : stops[i]]),
      get_output_specs=lambda _i: (((d_x, d_y), np.float32), ((d_x,), np.float32)),
      compute_fn=compute_red,
      on_output_ready=on_red_ready,
    )
    assert stats.chunks_overlapped == len(starts)
    assert stats.h2d_async_count == 2 * len(starts)
    assert stats.dtoh_async_count == 2 * len(starts)

  np.testing.assert_allclose(acc_xty, x.T @ y, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(acc_sum, np.sum(x, axis=0), rtol=1e-5, atol=1e-5)

  # 2. Non-commutative affine scan: state = (state * a + b) % MOD (order-sensitive!)
  mod = 1_000_000_007
  n_scan = 250
  c_scan = 48  # 6 chunks: 5x48 + 10
  s_starts = list(range(0, n_scan, c_scan))
  s_stops = [min(s + c_scan, n_scan) for s in s_starts]
  a_vals = rng.integers(2, 1000, size=n_scan, dtype=np.int64)
  b_vals = rng.integers(1, 1000, size=n_scan, dtype=np.int64)

  # Reference serial scan
  ref_state = 1
  for av, bv in zip(a_vals, b_vals):
    ref_state = (ref_state * int(av) + int(bv)) % mod

  scan_state = 1
  with TwoStreamChunkPipeline(rt) as pipe:

    def compute_scan_chunk(i: int, slot) -> None:
      m = s_stops[i] - s_starts[i]
      da = drv.device_view(slot.input_dptrs[0], (m,), np.int64)
      db = drv.device_view(slot.input_dptrs[1], (m,), np.int64)
      # Reduce chunk into composed affine map (A_chunk, B_chunk): x -> A_chunk * x + B_chunk
      ac, bc = 1, 0
      for av, bv in zip(da, db):
        ac = (ac * int(av)) % mod
        bc = (bc * int(av) + int(bv)) % mod
      dout = drv.device_view(slot.output_dptrs[0], (2,), np.int64)
      dout[0] = ac
      dout[1] = bc

    def on_scan_ready(_i: int, pair: np.ndarray) -> None:
      nonlocal scan_state
      scan_state = (scan_state * int(pair[0]) + int(pair[1])) % mod

    pipe.run(
      len(s_starts),
      get_inputs=lambda i: (a_vals[s_starts[i] : s_stops[i]], b_vals[s_starts[i] : s_stops[i]]),
      get_output_specs=lambda _i: ((2,), np.int64),
      compute_fn=compute_scan_chunk,
      on_output_ready=on_scan_ready,
    )

  assert scan_state == ref_state
  drv.assert_zero_leaks()


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
@pytest.mark.parametrize("fail_stage", ["compute", "on_output_ready", "get_inputs"])
def test_two_stream_exception_mid_stream_zero_leaks(fail_stage: str):
  """Exceptions raised mid-stream MUST leave zero leaked streams, events, device ptrs,
  pinned buffers, or dangling compute_stream state."""
  rt = NativeCudaRuntime(init_driver=False)
  drv = _MockCudaOverlapDriver(rt)
  chunks = [np.full(64, float(i), dtype=np.float32) for i in range(5)]

  with pytest.raises(RuntimeError, match=f"injected {fail_stage} failure"):
    with TwoStreamChunkPipeline(rt) as pipe:

      def get_inputs(i: int) -> np.ndarray:
        if fail_stage == "get_inputs" and i == 2:
          raise RuntimeError("injected get_inputs failure")
        return chunks[i]

      def compute_fn(i: int, slot) -> None:
        if fail_stage == "compute" and i == 2:
          raise RuntimeError("injected compute failure")
        din = drv.device_view(slot.in_dptr, (64,), np.float32)
        dout = drv.device_view(slot.out_dptr, (64,), np.float32)
        np.copyto(dout, din + np.float32(1.0))

      def on_output_ready(i: int, _out: np.ndarray) -> None:
        if fail_stage == "on_output_ready" and i == 1:
          raise RuntimeError("injected on_output_ready failure")

      pipe.run(
        len(chunks),
        get_inputs=get_inputs,
        get_output_specs=lambda _i: ((64,), np.float32),
        compute_fn=compute_fn,
        on_output_ready=on_output_ready,
      )

  assert rt.get_compute_stream() == 0
  drv.assert_zero_leaks()


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_two_stream_live_vram_pressure_fallback_to_serial():
  """When live_budget_fn() reports 2 * slot_bytes > budget (or slot-1 alloc OOMs),
  TwoStreamChunkPipeline must fall back cleanly to 1-stream sequential execution
  with exact results and zero leaked resources."""
  rt = NativeCudaRuntime(init_driver=False)
  drv = _MockCudaOverlapDriver(rt)

  n_total = 300
  chunk_sz = 128  # 3 chunks: 128, 128, 44
  starts = list(range(0, n_total, chunk_sz))
  stops = [min(s + chunk_sz, n_total) for s in starts]
  slot_bytes = chunk_sz * 4 * 2  # 1024 bytes (512 in + 512 out)
  x = np.arange(n_total, dtype=np.float32)

  # 1. Explicit live_budget_fn() pressure: fits 1 slot (1024) but not 2 slots (2048)
  out1 = np.empty(n_total, dtype=np.float32)
  with TwoStreamChunkPipeline(rt) as pipe:
    stats = pipe.run(
      len(starts),
      get_inputs=lambda i: x[starts[i] : stops[i]],
      get_output_specs=lambda i: ((stops[i] - starts[i],), np.float32),
      compute_fn=lambda i, slot: np.copyto(
        drv.device_view(slot.out_dptr, (stops[i] - starts[i],), np.float32),
        drv.device_view(slot.in_dptr, (stops[i] - starts[i],), np.float32) * np.float32(2.0),
      ),
      on_output_ready=lambda i, arr: out1.__setitem__(slice(starts[i], stops[i]), arr),
      live_budget_fn=lambda: slot_bytes + 256,  # < 2 * slot_bytes
    )
    assert stats.chunks_overlapped == 0
    assert stats.chunks_serial_fallback == len(starts)
    assert stats.event_waits == 0
    assert stats.device_staging_bytes_peak == slot_bytes
  np.testing.assert_array_equal(out1, x * np.float32(2.0))
  drv.assert_zero_leaks()

  # 2. Dynamic cuMemAlloc OOM when allocating slot 1 (slot 0 takes 2 allocs; fail 3rd alloc)
  drv._mem_alloc_calls = 0
  drv.fail_mem_alloc_after = 2
  out2 = np.empty(n_total, dtype=np.float32)
  with TwoStreamChunkPipeline(rt) as pipe:
    stats2 = pipe.run(
      len(starts),
      get_inputs=lambda i: x[starts[i] : stops[i]],
      get_output_specs=lambda i: ((stops[i] - starts[i],), np.float32),
      compute_fn=lambda i, slot: np.copyto(
        drv.device_view(slot.out_dptr, (stops[i] - starts[i],), np.float32),
        drv.device_view(slot.in_dptr, (stops[i] - starts[i],), np.float32) + np.float32(5.0),
      ),
      on_output_ready=lambda i, arr: out2.__setitem__(slice(starts[i], stops[i]), arr),
    )
    assert stats2.chunks_overlapped == 0
    assert stats2.chunks_serial_fallback == len(starts)
    assert stats2.device_staging_bytes_peak == slot_bytes
  np.testing.assert_array_equal(out2, x + np.float32(5.0))
  drv.assert_zero_leaks()


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_device_array_zero_copy_staging_and_config_helpers():
  """Verify DeviceArray zero-copy StagingDeviceBuffer integration, config.cuda_overlap,
  cuda_overlap_available(), and create_two_stream_pipeline()."""
  rt = NativeCudaRuntime(init_driver=False)
  drv = _MockCudaOverlapDriver(rt)

  class _DummyDevice:
    name = "cuda"

  dummy_dev = _DummyDevice()
  assert par.config.cuda_overlap is True

  with par.options(cuda_overlap=False):
    assert cuda_overlap_available() is False
    assert create_two_stream_pipeline(native_rt=rt) is None

  pipe = create_two_stream_pipeline(native_rt=rt, device=dummy_dev)  # type: ignore[arg-type]
  assert isinstance(pipe, TwoStreamChunkPipeline)
  seen_das: list[tuple[int, int]] = []
  x = np.arange(128, dtype=np.float32)
  out = np.empty(128, dtype=np.float32)

  with pipe:
    stats = pipe.run(
      2,
      get_inputs=lambda i: x[i * 64 : (i + 1) * 64],
      get_output_specs=lambda _i: ((64,), np.float32),
      compute_fn=lambda i, slot: (
        assert_da_valid(slot.in_device_array, slot.in_dptr, slot.out_device_array, slot.out_dptr, seen_das),
        np.copyto(
          drv.device_view(slot.out_dptr, (64,), np.float32),
          drv.device_view(slot.in_dptr, (64,), np.float32) * np.float32(4.0),
        ),
      ),
      on_output_ready=lambda i, arr: out.__setitem__(slice(i * 64, (i + 1) * 64), arr),
    )
    assert stats.chunks_overlapped == 2

  assert len(seen_das) == 2
  np.testing.assert_array_equal(out, x * np.float32(4.0))
  drv.assert_zero_leaks()


def assert_da_valid(
  in_da: DeviceArray, in_dptr: int, out_da: DeviceArray, out_dptr: int, sink: list[tuple[int, int]]
) -> None:
  assert isinstance(in_da, DeviceArray) and isinstance(out_da, DeviceArray)
  assert isinstance(in_da._dev_buf, NativeDeviceBuffer)
  assert isinstance(in_da._dev_buf, StagingDeviceBuffer)
  assert isinstance(out_da._dev_buf, StagingDeviceBuffer)
  assert in_da._dev_buf.ptr == in_dptr
  assert out_da._dev_buf.ptr == out_dptr
  assert in_da.on_device and out_da.on_device
  sink.append((in_dptr, out_dptr))
