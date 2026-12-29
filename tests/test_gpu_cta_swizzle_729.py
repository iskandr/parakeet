"""Tests for Issue #729: parametric 2D CTA/L2 tile swizzling (snake strip and Gilbert Hamiltonian path)."""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import subprocess
import sys
import threading

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import cuda_rt
from parakeet.backends.gpu_schedule import (
  GilbertLutCache,
  choose_l2_swizzle_group,
  emit_c_gilbert_tile_coords,
  emit_c_snake_tile_coords,
  emit_ptx_snake_tile_coords,
  make_gilbert_tile_order,
  pack_gilbert_lut,
  snake_swizzle_py,
  unpack_gilbert_entry,
)
from parakeet.backends.ptx import (
  PtxEmitter,
  PtxEntry,
  bundle_ptx_module,
  emit_ptx_kernel,
  format_ptx_entry,
  ptx_tidy,
  verify_ptx,
)
from parakeet.target import MatrixUnit, TargetProfile

_KEEP_CALLBACKS: list = []


# ---------------------------------------------------------------------------
# 1. Analytical L2 swizzle group sizing
# ---------------------------------------------------------------------------


def test_choose_l2_swizzle_group_profiles_and_working_set():
  a100 = TargetProfile(kind="cuda", name="A100", num_compute_units=108, l2_bytes=40 * 1024 * 1024)
  h100 = TargetProfile(kind="cuda", name="H100", num_compute_units=132, l2_bytes=50 * 1024 * 1024)
  b200 = TargetProfile(kind="cuda", name="B200", num_compute_units=148, l2_bytes=96 * 1024 * 1024)
  v100 = TargetProfile(kind="cuda", name="V100", num_compute_units=80, l2_bytes=6 * 1024 * 1024)
  t4 = TargetProfile(kind="cuda", name="T4", num_compute_units=40, l2_bytes=4 * 1024 * 1024)
  metal = TargetProfile(
    kind="metal",
    name="Apple M3",
    num_compute_units=0,
    l2_bytes=0,
    matrix_unit=MatrixUnit("simdgroup_matrix", 8, 8, 8),
  )
  tiny = TargetProfile(kind="cuda", name="Tiny", num_compute_units=4, l2_bytes=128 * 1024)
  single_sm = TargetProfile(kind="cuda", name="OneSM", num_compute_units=1, l2_bytes=40 * 1024 * 1024)
  cpu = TargetProfile(kind="cpu", name="CPU", num_compute_units=32, l2_bytes=32 * 1024 * 1024)

  assert choose_l2_swizzle_group(a100, 128, 128, 4) == 8
  assert choose_l2_swizzle_group(h100, 128, 128, 2, k_hint=4096) == 8
  assert choose_l2_swizzle_group(b200, 128, 128, 4, k_hint=2048) == 8
  assert choose_l2_swizzle_group(v100, 128, 128, 4) == 4
  assert choose_l2_swizzle_group(t4, 64, 64, 4) == 4
  assert choose_l2_swizzle_group(metal, 64, 64, 4) == 4
  assert choose_l2_swizzle_group(None, 64, 64, 4) == 4
  assert choose_l2_swizzle_group(tiny, 64, 64, 4) == 1
  assert choose_l2_swizzle_group(single_sm, 64, 64, 4) == 1
  assert choose_l2_swizzle_group(cpu, 64, 64, 4) == 1
  assert choose_l2_swizzle_group(a100, 0, 64, 4) == 1

  # Large per-CTA working set monotonically shrinks G to stay within L2 capacity.
  g_small_k = choose_l2_swizzle_group(a100, 128, 128, 4, k_hint=512)
  g_big_k = choose_l2_swizzle_group(a100, 128, 128, 4, k_hint=16384)
  g_huge_k = choose_l2_swizzle_group(a100, 128, 128, 4, k_hint=65536)
  assert g_small_k == 8
  assert g_big_k == 2
  assert g_huge_k == 1
  assert g_small_k >= g_big_k >= g_huge_k


# ---------------------------------------------------------------------------
# 2. Exhaustive bijectivity & cluster-contiguity tests for snake_swizzle_py
# ---------------------------------------------------------------------------

_SNAKE_GRIDS = [
  (1, 1),
  (1, 7),
  (7, 1),
  (2, 2),
  (2, 5),
  (5, 2),
  (3, 5),
  (5, 3),
  (4, 4),
  (7, 9),
  (8, 8),
  (9, 4),
  (10, 6),
  (13, 19),
  (17, 11),
  (16, 16),
]


@pytest.mark.parametrize("grid_m,grid_n", _SNAKE_GRIDS)
@pytest.mark.parametrize("group_m", [1, 2, 4, 8])
@pytest.mark.parametrize("cluster_m,cluster_n", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_snake_swizzle_exhaustive_bijectivity_and_clusters(
  grid_m: int,
  grid_n: int,
  group_m: int,
  cluster_m: int,
  cluster_n: int,
):
  total = grid_m * grid_n
  coords = [
    snake_swizzle_py(idx, grid_m, grid_n, group_m, cluster_m=cluster_m, cluster_n=cluster_n) for idx in range(total)
  ]
  assert len(coords) == total
  assert len(set(coords)) == total
  expected = {(m, n) for m in range(grid_m) for n in range(grid_n)}
  assert set(coords) == expected

  if cluster_m == 1 and cluster_n == 1:
    if group_m == 1:
      assert coords == [(idx // grid_n, idx % grid_n) for idx in range(total)]
    elif grid_m > group_m and grid_n > 1:
      # Check boustrophedon reversal on group 1 (odd group sweeps right-to-left).
      first_odd = group_m * grid_n
      assert coords[first_odd] == (group_m, grid_n - 1)
  else:
    # Every cluster cell must be visited contiguously, and cluster order must match
    # snake_swizzle_py on the coarsened cluster grid.
    cgrid_m = (grid_m + cluster_m - 1) // cluster_m
    cgrid_n = (grid_n + cluster_n - 1) // cluster_n
    seen_clusters: list[tuple[int, int]] = []
    for m, n in coords:
      cid = (m // cluster_m, n // cluster_n)
      if not seen_clusters or seen_clusters[-1] != cid:
        seen_clusters.append(cid)
    assert len(seen_clusters) == cgrid_m * cgrid_n
    expected_cluster_order = [snake_swizzle_py(cidx, cgrid_m, cgrid_n, group_m) for cidx in range(cgrid_m * cgrid_n)]
    assert seen_clusters == expected_cluster_order


def test_snake_swizzle_invalid_inputs():
  with pytest.raises(ValueError):
    snake_swizzle_py(0, 0, 4, 4)
  with pytest.raises(ValueError):
    snake_swizzle_py(0, 4, 4, 4, cluster_m=0)
  with pytest.raises(ValueError):
    snake_swizzle_py(-1, 4, 4, 4)
  with pytest.raises(ValueError):
    snake_swizzle_py(16, 4, 4, 4)


# ---------------------------------------------------------------------------
# 3. Exhaustive bijectivity & Manhattan-adjacency tests for Gilbert path + LUT
# ---------------------------------------------------------------------------

_GILBERT_GRIDS = [
  # Squares (power-of-2, odd, prime, composite)
  (1, 1),
  (2, 2),
  (3, 3),
  (4, 4),
  (5, 5),
  (7, 7),
  (8, 8),
  (9, 9),
  (11, 11),
  (16, 16),
  (17, 17),
  # Prime / odd / rectangular
  (3, 5),
  (5, 3),
  (4, 5),
  (5, 4),
  (6, 7),
  (7, 6),
  (13, 19),
  (19, 13),
  (17, 11),
  (11, 17),
  (23, 29),
  # Tall-skinny and short-wide
  (1, 13),
  (13, 1),
  (2, 15),
  (15, 2),
  (3, 22),
  (22, 3),
  (4, 31),
  (31, 4),
  (5, 34),
  (34, 5),
]


@pytest.mark.parametrize("grid_m,grid_n", _GILBERT_GRIDS)
@pytest.mark.parametrize("cluster_m,cluster_n", [(1, 1), (2, 1), (1, 2), (2, 2), (4, 2)])
def test_gilbert_tile_order_and_packed_lut(
  grid_m: int,
  grid_n: int,
  cluster_m: int,
  cluster_n: int,
):
  dim_m = (grid_m + cluster_m - 1) // cluster_m
  dim_n = (grid_n + cluster_n - 1) // cluster_n
  expected_len = dim_m * dim_n

  order = make_gilbert_tile_order(grid_m, grid_n, cluster_m=cluster_m, cluster_n=cluster_n)
  assert len(order) == expected_len
  assert len(set(order)) == expected_len
  assert set(order) == {(cm, cn) for cm in range(dim_m) for cn in range(dim_n)}

  # Every consecutive pair must be Manhattan-adjacent (|dm| + |dn| == 1).
  for (m0, n0), (m1, n1) in zip(order, order[1:], strict=False):
    assert abs(m1 - m0) + abs(n1 - n0) == 1

  lut = pack_gilbert_lut(grid_m, grid_n, cluster_m=cluster_m, cluster_n=cluster_n)
  assert lut.dtype == np.int32
  assert lut.shape == (expected_len,)
  unpacked = [unpack_gilbert_entry(int(w)) for w in lut]
  assert unpacked == order


def test_gilbert_lut_c_codegen_helper():
  lines: list[str] = []
  emit_c_gilbert_tile_coords("parakeet_cidx", "parakeet_gl_lut", "long long", lines)
  src = "\n".join(lines)
  assert "parakeet_gl_lut" in src
  assert ">> 16" in src
  assert "0xFFFF" in src


# ---------------------------------------------------------------------------
# 4. GilbertLutCache + NativeCudaRuntime & CudaDevice caching hooks
# ---------------------------------------------------------------------------


def test_gilbert_lut_cache_warm_reuse_eviction_and_threads():
  uploaded: list[tuple[int, int, int, int]] = []
  freed: list[int] = []
  next_handle = [100]

  def fake_upload(arr: np.ndarray) -> int:
    assert arr.dtype == np.int32
    handle = next_handle[0]
    next_handle[0] += 1
    uploaded.append((handle, int(arr.size), int(arr[0]), int(arr[-1])))
    return handle

  def fake_free(handle: object) -> None:
    assert isinstance(handle, int)
    freed.append(handle)

  cache = GilbertLutCache(upload_fn=fake_upload, free_fn=fake_free, max_entries=2)

  e1 = cache.get_or_upload(13, 19, cluster_m=2, cluster_n=2)
  e1_warm = cache.get_or_upload(13, 19, cluster_m=2, cluster_n=2)
  assert e1 is e1_warm
  assert cache.uploads == 1
  assert cache.hits == 1
  assert cache.misses == 1

  e2 = cache.get_or_upload(8, 8)
  # Touch e1 again so e2 becomes LRU before inserting e3.
  assert cache.get_device(13, 19, cluster_m=2, cluster_n=2) == e1.device
  e3 = cache.get_or_upload(5, 7)
  assert cache.evictions == 1
  assert freed == [e2.device]
  assert (0, 13, 19, 2, 2) in cache
  assert (13, 19, 2, 2) in cache
  assert (0, 5, 7, 1, 1) in cache
  assert (5, 7, 1, 1) in cache
  assert (0, 8, 8, 1, 1) not in cache
  assert (8, 8, 1, 1) not in cache
  assert e3.device != e1.device
  assert e1.device_id == 0

  # Concurrent warm lookups must not trigger extra uploads.
  results: list[object] = []

  def worker() -> None:
    results.append(cache.get_device(5, 7))

  threads = [threading.Thread(target=worker) for _ in range(8)]
  for t in threads:
    t.start()
  for t in threads:
    t.join()
  assert all(r == e3.device for r in results)
  assert cache.uploads == 3

  freed_bytes = cache.clear()
  assert freed_bytes == e1.nbytes + e3.nbytes
  assert len(cache) == 0
  assert set(freed) == {e1.device, e2.device, e3.device}


def test_gilbert_lut_cache_multi_gpu_sync_graph_capture_and_allow_active():
  events: list[tuple[str, object]] = []
  cur_dev = [0]
  capturing = [False]
  active = [False]
  sync_fail = [False]
  next_handle = [1000]

  def fake_upload(arr: np.ndarray) -> tuple[int, int]:
    h = (cur_dev[0], next_handle[0])
    next_handle[0] += 1
    events.append(("upload", h))
    return h

  def fake_sync(dev_id: int) -> None:
    events.append(("sync", dev_id))
    if sync_fail[0]:
      raise RuntimeError("stream capture active")

  def fake_invalidate() -> None:
    events.append(("invalidate_graphs", None))

  def fake_free(handle: object) -> None:
    events.append(("free", handle))

  cache = GilbertLutCache(
    upload_fn=fake_upload,
    free_fn=fake_free,
    max_entries=2,
    device_id_fn=lambda: cur_dev[0],
    sync_device_fn=fake_sync,
    invalidate_graphs_fn=fake_invalidate,
    is_capturing_fn=lambda: capturing[0],
    is_active_fn=lambda: active[0],
  )

  # Same grid shape on device 0 vs device 1 must produce distinct device buffers.
  cur_dev[0] = 0
  e_dev0 = cache.get_or_upload(7, 9, cluster_m=2, cluster_n=1)
  cur_dev[0] = 1
  e_dev1 = cache.get_or_upload(7, 9, cluster_m=2, cluster_n=1)
  assert e_dev0.device_id == 0
  assert e_dev1.device_id == 1
  assert e_dev0.device != e_dev1.device
  assert (0, 7, 9, 2, 1) in cache
  assert (1, 7, 9, 2, 1) in cache
  assert cache.uploads == 2

  # Eviction outside capture must strictly sync -> invalidate_graphs -> free.
  events.clear()
  cur_dev[0] = 0
  e_dev0_b = cache.get_or_upload(5, 5)
  assert e_dev0_b.device_id == 0
  assert events == [
    ("upload", e_dev0_b.device),
    ("sync", 0),
    ("invalidate_graphs", None),
    ("free", e_dev0.device),
  ]

  # During active CUDA graph capture, eviction must defer freeing without syncing,
  # and clear(allow_active=True) must refuse to free until capture ends.
  events.clear()
  capturing[0] = True
  cur_dev[0] = 1
  e_cap = cache.get_or_upload(4, 6)
  assert cache.pending_deferred_count == 1
  assert cache.stats()["deferred_evictions"] == 1
  assert all(kind not in ("sync", "invalidate_graphs", "free") for kind, _ in events)
  assert cache.clear(allow_active=True) == 0
  assert len(cache) == 2

  # Once capture ends, drain_deferred() safely syncs -> invalidates -> frees the deferred entry.
  events.clear()
  capturing[0] = False
  drained = cache.drain_deferred()
  assert drained == e_dev1.nbytes
  assert cache.pending_deferred_count == 0
  assert events == [
    ("sync", 1),
    ("invalidate_graphs", None),
    ("free", e_dev1.device),
  ]

  # clear(allow_active=False), eviction, and drain_deferred must all respect active execution state.
  active[0] = True
  assert cache.clear(allow_active=False) == 0
  assert len(cache) == 2

  # Eviction while active must defer freeing until the active call ends (no mid-call UAF).
  events.clear()
  cur_dev[0] = 0
  e_active_evict = cache.get_or_upload(3, 7)
  assert e_active_evict.device_id == 0
  assert cache.pending_deferred_count == 1
  assert all(kind not in ("sync", "invalidate_graphs", "free") for kind, _ in events)
  assert cache.drain_deferred() == 0
  assert cache.pending_deferred_count == 1

  # Once the active call finishes, drain_deferred() frees the deferred evicted table cleanly.
  active[0] = False
  events.clear()
  assert cache.drain_deferred() == e_dev0_b.nbytes
  assert cache.pending_deferred_count == 0
  assert events == [
    ("sync", 0),
    ("invalidate_graphs", None),
    ("free", e_dev0_b.device),
  ]

  # If sync fails, clear must keep entries deferred rather than risking UAF.
  events.clear()
  sync_fail[0] = True
  assert cache.clear(allow_active=True, device_id=0) == 0
  assert cache.pending_deferred_count == 1
  assert all(kind != "free" for kind, _ in events)

  # Once sync succeeds again, deferred entry drains cleanly, and remaining device 1 entry clears with allow_active=True.
  sync_fail[0] = False
  events.clear()
  assert cache.drain_deferred() == e_active_evict.nbytes
  assert events == [
    ("sync", 0),
    ("invalidate_graphs", None),
    ("free", e_active_evict.device),
  ]
  assert (1, 4, 6, 1, 1) in cache
  events.clear()
  assert cache.clear(allow_active=True) == e_cap.nbytes
  assert events == [
    ("sync", 1),
    ("invalidate_graphs", None),
    ("free", e_cap.device),
  ]
  assert len(cache) == 0


def test_pack_gilbert_lut_validates_bounds_before_building_traversal(monkeypatch):
  """Oversized or non-positive grids must fail fast before materializing Gilbert coordinates."""
  import parakeet.backends.gpu_schedule as gs

  called = [False]

  def _boom(*args, **kwargs):
    called[0] = True
    raise AssertionError("make_gilbert_tile_order must not be called for out-of-range dimensions")

  monkeypatch.setattr(gs, "make_gilbert_tile_order", _boom)
  with pytest.raises(ValueError, match="exceeds int32 packed"):
    pack_gilbert_lut(40_000, 10_000)
  with pytest.raises(ValueError, match="exceeds int32 packed"):
    pack_gilbert_lut(10, 70_000)
  with pytest.raises(ValueError, match="positive"):
    pack_gilbert_lut(0, 8)
  with pytest.raises(ValueError, match="positive"):
    pack_gilbert_lut(8, 8, cluster_m=0)
  assert called[0] is False


def test_native_cuda_rt_gilbert_lut_hook():
  try:
    rt = cuda_rt.NativeCudaRuntime(init_driver=False)
  except Exception as exc:  # noqa: BLE001
    pytest.skip(f"native cuda_rt unavailable: {exc}")

  allocs: list[int] = []
  frees: list[int] = []
  events: list[tuple[str, int]] = []
  uploads: list[tuple[int, bytes]] = []
  next_ptr = [0x3000_0000]

  LAUNCH_CB = ctypes.CFUNCTYPE(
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
  ALLOC_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
  FREE_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64)
  MEMSET_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t, ctypes.c_void_p)
  HTOD_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
  DTOH_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_CB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)

  def _alloc(out_p, nb):
    ptr = next_ptr[0]
    next_ptr[0] += ((int(nb) + 255) & ~255) or 256
    out_p[0] = ptr
    allocs.append(ptr)
    return 0

  def _free(p):
    frees.append(int(p))
    events.append(("free", int(p)))
    return 0

  def _htod(dst, src, nb, stream):
    uploads.append((int(dst), ctypes.string_at(src, int(nb))))
    return 0

  def _sync(s):
    events.append(("sync", int(s or 0)))
    return 0

  cbs = (
    LAUNCH_CB(lambda *a: 0),
    ALLOC_CB(_alloc),
    FREE_CB(_free),
    MEMSET_CB(lambda p, v, n, s: 0),
    HTOD_CB(_htod),
    DTOH_CB(lambda h, d, n: 0),
    SYNC_CB(_sync),
  )
  _KEEP_CALLBACKS.append(cbs)
  assert rt.lib.parakeet_cu_init_custom(*[ctypes.cast(cb, ctypes.c_void_p).value for cb in cbs]) == 0

  dptr1 = rt.get_gilbert_lut(7, 5, cluster_m=2, cluster_n=1)
  dptr2 = rt.get_gilbert_lut(7, 5, cluster_m=2, cluster_n=1)
  # Requesting a device_id that does not match the active native CUDA context must fail cleanly
  # instead of tagging a device-0 allocation under a device-1 cache key.
  with pytest.raises(ValueError, match="active native CUDA context"):
    rt.get_gilbert_lut(7, 5, cluster_m=2, cluster_n=1, device_id=1)

  # When the active device switches to device 1, uploading produces a distinct cached allocation,
  # and each upload synchronizes the stream before publishing the pointer.
  cur_dev = [0]
  rt._gilbert_luts._device_id_fn = lambda: cur_dev[0]
  rt.current_device = lambda: cur_dev[0]
  cur_dev[0] = 1
  events.clear()
  dptr_dev1 = rt.get_gilbert_lut(7, 5, cluster_m=2, cluster_n=1, device_id=1)
  assert any(ev[0] == "sync" for ev in events)
  assert dptr1 == dptr2 == allocs[0]
  assert dptr_dev1 == allocs[1] != dptr1
  assert len(uploads) == 2
  expected_bytes = pack_gilbert_lut(7, 5, cluster_m=2, cluster_n=1).tobytes()
  assert uploads[0][1] == expected_bytes
  assert uploads[1][1] == expected_bytes
  stats = rt.gilbert_lut_stats()
  assert stats["entries"] == 2 and stats["hits"] == 1 and stats["uploads"] == 2

  events.clear()
  freed_bytes = rt.clear_gilbert_luts()
  assert freed_bytes == 2 * len(expected_bytes)
  assert frees == [dptr1, dptr_dev1]
  # Stream synchronization must happen strictly before any device buffer free.
  assert events[0][0] == "sync"
  assert [ev for ev in events if ev[0] == "free"] == [("free", dptr1), ("free", dptr_dev1)]

  # Capture-miss guard: uploading a new LUT while capturing must raise instead of allocating/syncing.
  orig_is_cap = rt.is_capturing
  rt.is_capturing = lambda: True
  try:
    with pytest.raises(RuntimeError, match="graph capture"):
      rt.get_gilbert_lut(9, 9)
  finally:
    rt.is_capturing = orig_is_cap

  # Failed free_fn must re-queue entries into _deferred_frees instead of dropping them or leaking ctx entries.
  fail_once = [True]
  deferred_freed: list[object] = []

  def _flaky_free(h: object) -> None:
    if fail_once[0]:
      fail_once[0] = False
      raise RuntimeError("transient cuMemFree failure")
    deferred_freed.append(h)

  flaky_cache = GilbertLutCache(upload_fn=lambda arr: int(arr.size), free_fn=_flaky_free)
  e_flaky = flaky_cache.get_or_upload(3, 5)
  assert flaky_cache.clear() == 0
  assert flaky_cache.pending_deferred_count == 1
  assert flaky_cache.drain_deferred() == e_flaky.nbytes
  assert flaky_cache.pending_deferred_count == 0
  assert deferred_freed == [e_flaky.device]

  # When a native call is active, clear_gilbert_luts(allow_active=False) and
  # release_cached_arenas(allow_active=False) must leave cached LUTs intact.
  dptr3 = rt.get_gilbert_lut(5, 3)
  rt.lib.parakeet_cu_begin_call(0, 1, 0, 0, 0, 0, 0, 0, 0, 0)
  try:
    assert rt.is_active() is True
    assert rt.clear_gilbert_luts(allow_active=False) == 0
    assert rt.release_cached_arenas(allow_active=False) == 0
    assert rt.gilbert_lut_stats()["entries"] == 1
    assert rt.clear_gilbert_luts(allow_active=True) > 0
    assert rt.gilbert_lut_stats()["entries"] == 0
    assert frees[-1] == dptr3
  finally:
    stats_out = (ctypes.c_int64 * 7)()
    err_k = (ctypes.c_int32 * 4)()
    err_n = ctypes.c_int32(0)
    rt.lib.parakeet_cu_end_call(None, None, 0, stats_out, ctypes.byref(err_n), err_k)
    assert rt.is_active() is False


# ---------------------------------------------------------------------------
# 5. Exact PTX & C++ snake swizzle emitter verification
# ---------------------------------------------------------------------------


def _eval_ptx_snake_insts(insts, init_regs: dict[str, int]) -> dict[str, int]:
  """Exact interpreter for the integer/predicate PTX subset emitted by emit_ptx_snake_tile_coords."""
  regs: dict[str, int] = dict(init_regs)

  def _val(tok: str) -> int:
    t = tok.strip()
    return regs[t] if t.startswith("%") else int(t)

  for ins in insts:
    text = ins.text.strip().rstrip(";")
    op, rest = text.split(None, 1)
    args = [a.strip() for a in rest.split(",")]
    dst = args[0]
    if op == "div.s64":
      a, b = _val(args[1]), _val(args[2])
      regs[dst] = int(a / b) if (a < 0) ^ (b < 0) else a // b
    elif op == "rem.s64":
      a, b = _val(args[1]), _val(args[2])
      q = int(a / b) if (a < 0) ^ (b < 0) else a // b
      regs[dst] = a - q * b
    elif op == "mul.lo.s64":
      regs[dst] = _val(args[1]) * _val(args[2])
    elif op == "add.s64":
      regs[dst] = _val(args[1]) + _val(args[2])
    elif op == "sub.s64":
      regs[dst] = _val(args[1]) - _val(args[2])
    elif op == "shl.b64":
      regs[dst] = _val(args[1]) << _val(args[2])
    elif op == "min.s64":
      regs[dst] = min(_val(args[1]), _val(args[2]))
    elif op == "and.b64":
      regs[dst] = _val(args[1]) & _val(args[2])
    elif op == "setp.ne.u64":
      regs[dst] = 1 if (_val(args[1]) != _val(args[2])) else 0
    elif op == "selp.s64":
      regs[dst] = _val(args[1]) if _val(args[3]) else _val(args[2])
    else:
      raise AssertionError(f"unexpected PTX op in snake swizzle: {op!r} ({ins.text})")
  return regs


@pytest.mark.parametrize("group_m", [1, 2, 3, 4, 8])
def test_emit_ptx_snake_tile_coords_exact_match_and_verify_ptx(group_m: int):
  em = PtxEmitter(arch="sm_80")
  blk_r = em.new_b64()
  nb_m_r = em.new_b64()
  nb_n_r = em.new_b64()
  # Mark inputs live by loading from dummy params so verify_ptx validates the whole entry.
  em.emit(f"ld.param.s64 {blk_r}, [p_blk];", defs=(blk_r,))
  em.emit(f"ld.param.s64 {nb_m_r}, [p_nbm];", defs=(nb_m_r,))
  em.emit(f"ld.param.s64 {nb_n_r}, [p_nbn];", defs=(nb_n_r,))
  inst_start = len(em.insts)
  out_m_r, out_n_r = emit_ptx_snake_tile_coords(em, blk_r, nb_m_r, nb_n_r, group_m)
  swiz_insts = list(em.insts[inst_start:])
  out_ptr = em.new_b64()
  em.emit(f"ld.param.u64 {out_ptr}, [p_out];", defs=(out_ptr,))
  em.emit(f"st.global.s64 [{out_ptr}], {out_m_r};", uses=(out_ptr, out_m_r), side_effect=True)
  em.emit(f"st.global.s64 [{out_ptr}+8], {out_n_r};", uses=(out_ptr, out_n_r), side_effect=True)
  em.emit("ret;", side_effect=True)

  entry = PtxEntry(
    "test_snake",
    [(".s64", "p_blk"), (".s64", "p_nbm"), (".s64", "p_nbn"), (".u64", "p_out")],
    em.reg_types,
    em.insts,
  )
  ptx_src = bundle_ptx_module([format_ptx_entry(ptx_tidy(entry))], arch="sm_80")
  verify_ptx(ptx_src)

  # Execute the emitted PTX instructions against snake_swizzle_py across rectangular grids.
  for grid_m, grid_n in [(1, 1), (1, 7), (7, 1), (3, 5), (5, 3), (8, 8), (13, 19), (17, 11)]:
    for flat in range(grid_m * grid_n):
      regs = _eval_ptx_snake_insts(swiz_insts, {blk_r: flat, nb_m_r: grid_m, nb_n_r: grid_n})
      got = (regs[out_m_r], regs[out_n_r])
      ref = snake_swizzle_py(flat, grid_m, grid_n, group_m)
      assert got == ref, f"PTX mismatch for ({grid_m}, {grid_n}, G={group_m}, flat={flat}): {got} != {ref}"


def test_emit_c_snake_tile_coords_shape_and_row_major_fallback():
  lines_g1: list[str] = []
  emit_c_snake_tile_coords("blk", "nb_m", "nb_n", "long long", 1, lines_g1)
  src_g1 = "\n".join(lines_g1)
  assert "parakeet_blk_m" in src_g1 and "parakeet_blk_n" in src_g1
  assert "parakeet_sw_gid" not in src_g1
  assert "{" in src_g1 and "}" in src_g1

  lines_g8: list[str] = []
  emit_c_snake_tile_coords("blk", "nb_m", "nb_n", "long", 8, lines_g8)
  src_g8 = "\n".join(lines_g8)
  assert "parakeet_sw_gid" in src_g8
  assert "(parakeet_sw_gid & 1)" in src_g8
  assert "parakeet_blk_m" in src_g8 and "parakeet_blk_n" in src_g8
  assert "{" in src_g8 and "}" in src_g8


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX C++ compiler check")
def test_emit_c_tile_coords_scoped_repeated_emission_compiles_and_matches(tmp_path):
  """Emitting snake and Gilbert coordinate decoders repeatedly in the same C++ scope
  alongside user locals must compile cleanly with zero shadowing/redefinition."""
  cxx = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
  if cxx is None:
    pytest.skip("no C++ compiler on PATH")

  body: list[str] = [
    "  long long gid = 777;",
    "  long long fm = 888;",
    "  long long nr = 999;",
  ]
  emit_c_snake_tile_coords("blk", "nb_m", "nb_n", "long long", 1, body, out_m="m1", out_n="n1")
  emit_c_snake_tile_coords("blk", "nb_m", "nb_n", "long long", 4, body, out_m="m4", out_n="n4")
  emit_c_snake_tile_coords("blk", "nb_m", "nb_n", "long long", 8, body, out_m="m8", out_n="n8")
  emit_c_gilbert_tile_coords("blk", "lut", "long long", body, out_m="gm1", out_n="gn1")
  emit_c_gilbert_tile_coords("blk", "lut", "long long", body, out_m="gm2", out_n="gn2")
  body.append("  out[0] = m1; out[1] = n1; out[2] = m4; out[3] = n4; out[4] = m8; out[5] = n8;")
  body.append("  out[6] = gm1; out[7] = gn1; out[8] = gm2; out[9] = gn2; out[10] = gid + fm + nr;")

  cpp_src = (
    "#include <cstdint>\n"
    'extern "C" void decode_all(long long blk, long long nb_m, long long nb_n, '
    "const int32_t* lut, long long* out) {\n" + "\n".join(body) + "\n}\n"
  )
  src_file = tmp_path / "scoped_swizzle.cpp"
  so_file = tmp_path / "scoped_swizzle.so"
  src_file.write_text(cpp_src)
  cmd = [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(src_file), "-o", str(so_file)]
  proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
  assert proc.returncode == 0, f"C++ compile failed:\n{proc.stderr}\n{cpp_src}"

  lib = ctypes.CDLL(str(so_file))
  lib.decode_all.argtypes = [
    ctypes.c_longlong,
    ctypes.c_longlong,
    ctypes.c_longlong,
    ctypes.POINTER(ctypes.c_int32),
    ctypes.POINTER(ctypes.c_longlong),
  ]
  grid_m, grid_n = 7, 5
  lut = pack_gilbert_lut(grid_m, grid_n)
  lut_ptr = lut.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
  out = (ctypes.c_longlong * 11)()
  for blk in range(grid_m * grid_n):
    lib.decode_all(blk, grid_m, grid_n, lut_ptr, out)
    assert (out[0], out[1]) == snake_swizzle_py(blk, grid_m, grid_n, 1)
    assert (out[2], out[3]) == snake_swizzle_py(blk, grid_m, grid_n, 4)
    assert (out[4], out[5]) == snake_swizzle_py(blk, grid_m, grid_n, 8)
    expected_g = unpack_gilbert_entry(int(lut[blk]))
    assert (out[6], out[7]) == expected_g
    assert (out[8], out[9]) == expected_g
    assert out[10] == 777 + 888 + 999


# ---------------------------------------------------------------------------
# 6. Direct PTX _emit_shared_tile_entry verification (2D, batched, semiring, epilogue)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
def test_ptx_shared_tile_entry_snake_swizzle_verify_ptx(monkeypatch):
  """Verify _emit_shared_tile_entry emits verified PTX with snake swizzling across 2D, batched, and custom semirings."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def gemm_2d(a, b):
    return a @ b

  @par.jit
  def gemm_batched(a, b):
    return a @ b

  @par.jit
  def fused_epilogue(a, b, bias):
    return np.tanh(a @ b + bias)

  @par.jit
  def sqdist_pairwise(x, y):
    diff = x[:, None, :] - y[None, :, :]
    return np.sum(diff * diff, axis=-1)

  rng = np.random.default_rng(729)
  cases = [
    (
      "gemm_2d",
      gemm_2d,
      (rng.standard_normal((195, 45)).astype(np.float32), rng.standard_normal((45, 211)).astype(np.float32)),
    ),
    (
      "gemm_batched",
      gemm_batched,
      (rng.standard_normal((3, 131, 37)).astype(np.float32), rng.standard_normal((3, 37, 149)).astype(np.float32)),
    ),
    (
      "fused_epilogue",
      fused_epilogue,
      (
        rng.standard_normal((133, 41)).astype(np.float32),
        rng.standard_normal((41, 147)).astype(np.float32),
        rng.standard_normal((1, 147)).astype(np.float32),
      ),
    ),
    (
      "sqdist_pairwise",
      sqdist_pairwise,
      (rng.standard_normal((137, 33)).astype(np.float32), rng.standard_normal((143, 33)).astype(np.float32)),
    ),
  ]

  with par.options(backend="cuda", tensor_cores=False, blas=False, device_threshold=1, device_fallback="error"):
    for name, fn, args in cases:
      spec = fn.specialize(*args)
      tiled_kernels = [k for k in spec.module.kernels if k.loop.shared_tile is not None]
      assert tiled_kernels, f"{name}: expected SharedTilePlan kernel"
      for k in tiled_kernels:
        dev_plan = k.device
        assert dev_plan is not None
        tmeta = dev_plan.extra.get("tiled", {})
        assert tmeta.get("swizzle_group", 1) > 1, f"{name}: expected swizzle_group > 1"
        assert "parakeet_sw_gid" in dev_plan.source

        # Verify direct PTX emission with snake swizzle (strip simt_split_k if present since PTX is unsplit).
        ptx_plan = dev_plan
        if tmeta.get("split_k") is not None:
          continue
        ptx_src = emit_ptx_kernel(ptx_plan, arch="sm_80")
        assert ptx_src is not None, f"{name}: expected _emit_shared_tile_entry to emit PTX"
        verify_ptx(ptx_src)
        assert "selp.s64" in ptx_src, f"{name}: expected snake swizzle selp.s64 in PTX"
        assert "min.s64" in ptx_src, f"{name}: expected partial-strip clamp min.s64 in PTX"
        assert re.search(r"setp\.ne\.u64\s+%p\d+,\s*%rd\d+,\s*0;", ptx_src)

        # Also verify explicit swizzle_group=1 emits clean row-major PTX without snake reversal.
        orig_g = tmeta["swizzle_group"]
        try:
          tmeta["swizzle_group"] = 1
          ptx_rm = emit_ptx_kernel(ptx_plan, arch="sm_80")
          assert ptx_rm is not None
          verify_ptx(ptx_rm)
        finally:
          tmeta["swizzle_group"] = orig_g

      # Reference numerical parity on CUDA simulator
      got = np.asarray(fn(*args))
      ref = fn.fn(*args)
      np.testing.assert_allclose(got, ref, rtol=1e-4, atol=2e-4, err_msg=f"{name} parity mismatch")


# ---------------------------------------------------------------------------
# 7. Metal codegen check (simdgroup_matrix + SIMT both emit snake swizzle)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
def test_metal_tiled_kernel_emits_snake_swizzle(monkeypatch):
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  from parakeet.backends.metal import PRELUDE as METAL_PRELUDE, MetalEmitter
  from parakeet.backends.kernel_lower_tiled import generate_tiled_gpu_kernel

  @par.jit
  def mm(a, b):
    return a @ b

  rng = np.random.default_rng(11)
  a = rng.standard_normal((195, 45)).astype(np.float32)
  b = rng.standard_normal((45, 211)).astype(np.float32)

  # Grab a SharedTilePlan from CUDA lowering and emit Metal kernels for both matrix-unit & SIMT paths.
  with par.options(backend="cuda", tensor_cores=False, blas=False, device_threshold=1):
    spec = mm.specialize(a, b)
  tiled_k = next(k for k in spec.module.kernels if k.loop.shared_tile is not None)

  metal_mu_profile = TargetProfile(
    kind="metal",
    name="Apple M3",
    num_compute_units=0,
    l2_bytes=0,
    shared_mem_bytes=32 * 1024,
    supports_float64=False,
    matrix_unit=MatrixUnit("simdgroup_matrix", 8, 8, 8, ("float32",), ("float32",)),
  )
  metal_simt_profile = TargetProfile(
    kind="metal",
    name="Apple M1 SIMT",
    num_compute_units=0,
    l2_bytes=0,
    shared_mem_bytes=32 * 1024,
    supports_float64=False,
    matrix_unit=None,
  )

  kp_mu = generate_tiled_gpu_kernel(
    tiled_k.loop, tiled_k.free, "metal", MetalEmitter(), METAL_PRELUDE, max_buffers=28, profile=metal_mu_profile
  )
  assert kp_mu is not None
  assert kp_mu.extra["tiled"]["swizzle_group"] == 4
  assert "parakeet_sw_gid" in kp_mu.source

  kp_simt = generate_tiled_gpu_kernel(
    tiled_k.loop, tiled_k.free, "metal", MetalEmitter(), METAL_PRELUDE, max_buffers=28, profile=metal_simt_profile
  )
  assert kp_simt is not None
  assert kp_simt.extra["tiled"]["swizzle_group"] == 4
  assert "parakeet_sw_gid" in kp_simt.source


# ---------------------------------------------------------------------------
# 8. End-to-end PARAKEET_CUDA_SIMULATE=1 parity across all contraction families
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
def test_cuda_sim_end_to_end_cta_swizzle_parity(tmp_path):
  """End-to-end CUDA simulator parity: non-square/odd, batched, Split-K, tropical min_plus,
  pairwise sqdist, fused epilogue, WMMA/SIMT, CCE backward (2D monoidal), and CudaDevice Gilbert cache."""
  script = tmp_path / "sim_swizzle_729.py"
  script.write_text(
    """
import numpy as np
import parakeet as par
from parakeet.backends.cuda import CudaDevice

@par.jit
def mm_2d(a, b):
  return a @ b

@par.jit
def mm_batched_3d(a, b):
  return a @ b

@par.jit
def mm_batched_4d(a, b):
  return a @ b

@par.jit
def mm_fused_epilogue(a, b, bias):
  return np.maximum(np.float32(0.0), np.tanh(a @ b + bias))

@par.jit
def tropical_min_plus(a, b):
  return np.min(a[:, :, None] + b[None, :, :], axis=1)

@par.jit
def pairwise_sqdist(x, y):
  diff = x[:, None, :] - y[None, :, :]
  return np.sum(diff * diff, axis=-1)

def cce_loss(h, w, tgt):
  logits = h @ w
  m = np.max(logits, axis=-1, keepdims=True)
  lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=-1))
  picked = logits[np.arange(h.shape[0]), tgt]
  return np.mean(lse - picked)

@par.jit
def cce_vg(h, w, tgt):
  return par.value_and_grad(cce_loss, wrt=(0, 1))(h, w, tgt)

rng = np.random.default_rng(7290)

# 1. Pure-compiled SIMT path (tensor_cores=False, blas=False): non-square, odd, batched 3D/4D,
#    custom semirings (tropical min_plus & pairwise sqdist), and fused epilogue.
with par.options(backend="cuda", tensor_cores=False, blas=False, device_threshold=1, device_fallback="error"):
  dev = CudaDevice.get()
  # Verify CudaDevice Gilbert LUT caching hook in simulator mode
  g1 = dev.get_gilbert_lut(13, 19, cluster_m=2, cluster_n=2)
  g2 = dev.get_gilbert_lut(13, 19, cluster_m=2, cluster_n=2)
  assert g1 is g2
  assert dev.gilbert_lut_stats()["hits"] >= 1 and dev.gilbert_lut_stats()["uploads"] == 1

  # Non-square & odd shapes that produce multiple snake strips + partial edge strips
  for M, N, K in [(195, 137, 43), (33, 211, 29), (263, 71, 35)]:
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    got = np.asarray(mm_2d(A, B))
    np.testing.assert_allclose(got, A @ B, rtol=1e-4, atol=2e-4)

  # Batched 3D & 4D contractions (verify batch unraveling stays strictly within each slice)
  A3 = rng.standard_normal((3, 131, 37)).astype(np.float32)
  B3 = rng.standard_normal((3, 37, 149)).astype(np.float32)
  np.testing.assert_allclose(np.asarray(mm_batched_3d(A3, B3)), A3 @ B3, rtol=1e-4, atol=2e-4)

  A4 = rng.standard_normal((2, 3, 67, 29)).astype(np.float32)
  B4 = rng.standard_normal((2, 3, 29, 73)).astype(np.float32)
  np.testing.assert_allclose(np.asarray(mm_batched_4d(A4, B4)), A4 @ B4, rtol=1e-4, atol=2e-4)

  # Fused epilogue
  Ae = rng.standard_normal((139, 41)).astype(np.float32)
  Be = rng.standard_normal((41, 151)).astype(np.float32)
  bias = rng.standard_normal((1, 151)).astype(np.float32)
  ref_ep = np.maximum(np.float32(0.0), np.tanh(Ae @ Be + bias))
  np.testing.assert_allclose(np.asarray(mm_fused_epilogue(Ae, Be, bias)), ref_ep, rtol=1e-4, atol=2e-4)

  # Custom semirings: tropical min_plus & pairwise sqdist
  At = rng.standard_normal((133, 23)).astype(np.float32)
  Bt = rng.standard_normal((23, 141)).astype(np.float32)
  ref_mp = np.min(At[:, :, None] + Bt[None, :, :], axis=1)
  np.testing.assert_allclose(np.asarray(tropical_min_plus(At, Bt)), ref_mp, rtol=1e-5, atol=1e-5)

  Xs = rng.standard_normal((137, 31)).astype(np.float32)
  Ys = rng.standard_normal((143, 31)).astype(np.float32)
  ref_sq = np.sum((Xs[:, None, :] - Ys[None, :, :]) ** 2, axis=-1)
  np.testing.assert_allclose(np.asarray(pairwise_sqdist(Xs, Ys)), ref_sq, rtol=1e-4, atol=2e-4)

  # Verify snake swizzle codegen is present on SIMT kernels
  spec_mp = tropical_min_plus.specialize(At, Bt)
  assert any("parakeet_sw_gid" in k.device.source for k in spec_mp.module.kernels if k.loop.shared_tile is not None)

  # 2D monoidal CCE backward (SIMT path) with M=300 (nb_m=3 > 1) and V=160 (nb_n=5 > 1)
  M_c, K_c, V_c = 300, 64, 160
  h = (rng.standard_normal((M_c, K_c)) * 0.25).astype(np.float32)
  w = (rng.standard_normal((K_c, V_c)) * 0.25).astype(np.float32)
  tgt = rng.integers(0, V_c, size=(M_c,), dtype=np.int64)
  spec_cce_simt = cce_vg.specialize(h, w, tgt)
  cce_bwd_simt = [
    k for k in spec_cce_simt.module.kernels
    if k.loop.monoidal_tile is not None and k.loop.monoidal_tile.kind == "cce_bwd"
  ]
  assert cce_bwd_simt, "expected SIMT cce_bwd monoidal kernel"
  assert any("parakeet_sw_gid" in k.device.source for k in cce_bwd_simt)
  ce_gs, (dh_gs, dw_gs) = cce_vg(h, w, tgt)
  with par.options(backend="c"):
    ce_cs, (dh_cs, dw_cs) = cce_vg(h, w, tgt)
  np.testing.assert_allclose(float(ce_gs), float(ce_cs), atol=1e-4, rtol=1e-4)
  np.testing.assert_allclose(np.asarray(dh_gs), np.asarray(dh_cs), atol=1e-4, rtol=1e-4)
  np.testing.assert_allclose(np.asarray(dw_gs), np.asarray(dw_cs), atol=1e-4, rtol=1e-4)

# 2. Matrix-unit (TF32 WMMA) + Split-K + 2D monoidal CCE backward (nb_m > 1 and nb_n > 1)
with par.options(backend="cuda", tensor_cores=True, blas=False, device_threshold=1, device_fallback="error"):
  dev = CudaDevice.get()

  # Non-square WMMA with partial snake strips
  Aw = rng.standard_normal((197, 67)).astype(np.float32)
  Bw = rng.standard_normal((67, 163)).astype(np.float32)
  np.testing.assert_allclose(np.asarray(mm_2d(Aw, Bw)), Aw @ Bw, rtol=1e-2, atol=5e-2)
  spec_w = mm_2d.specialize(Aw, Bw)
  assert any("parakeet_sw_gid" in k.device.source for k in spec_w.module.kernels if k.loop.shared_tile is not None)

  # Batched WMMA
  Ab = rng.standard_normal((2, 133, 64)).astype(np.float32)
  Bb = rng.standard_normal((2, 64, 141)).astype(np.float32)
  np.testing.assert_allclose(np.asarray(mm_batched_3d(Ab, Bb)), Ab @ Bb, rtol=1e-2, atol=5e-2)

  # Split-K WMMA (large K relative to M*N triggers lock-free Split-K)
  Ask = rng.standard_normal((128, 512)).astype(np.float32)
  Bsk = rng.standard_normal((512, 64)).astype(np.float32)
  before_lf = dev.splitk_lockfree_launches
  got_sk = np.asarray(mm_2d(Ask, Bsk))
  assert dev.splitk_lockfree_launches > before_lf, "expected lock-free Split-K launch"
  np.testing.assert_allclose(got_sk, Ask @ Bsk, rtol=1e-2, atol=5e-2)

  # 2D monoidal CCE backward with M=300 (nb_m=3 > 1) and V=160 (nb_n=5 > 1)
  M_c, K_c, V_c = 300, 64, 160
  h = (rng.standard_normal((M_c, K_c)) * 0.25).astype(np.float32)
  w = (rng.standard_normal((K_c, V_c)) * 0.25).astype(np.float32)
  tgt = rng.integers(0, V_c, size=(M_c,), dtype=np.int64)
  spec_cce = cce_vg.specialize(h, w, tgt)
  cce_bwd_kernels = [
    k for k in spec_cce.module.kernels
    if k.loop.monoidal_tile is not None and k.loop.monoidal_tile.kind == "cce_bwd"
  ]
  assert cce_bwd_kernels, "expected cce_bwd monoidal kernel"
  assert any("parakeet_sw_gid" in k.device.source for k in cce_bwd_kernels)

  ce_g, (dh_g, dw_g) = cce_vg(h, w, tgt)
  with par.options(backend="c"):
    ce_c, (dh_c, dw_c) = cce_vg(h, w, tgt)
  np.testing.assert_allclose(float(ce_g), float(ce_c), atol=1e-2, rtol=1e-2)
  np.testing.assert_allclose(np.asarray(dh_g), np.asarray(dh_c), atol=1e-2, rtol=1e-2)
  np.testing.assert_allclose(np.asarray(dw_g), np.asarray(dw_c), atol=1e-2, rtol=1e-2)

print("OK_SWIZZLE_729")
"""
  )
  env = dict(os.environ)
  env["PARAKEET_CUDA_SIMULATE"] = "1"
  proc = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=False)
  assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
  assert "OK_SWIZZLE_729" in proc.stdout
