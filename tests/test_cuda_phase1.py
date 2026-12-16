"""Tests for CUDA Phase 1 runtime optimizations (v1.21.0):
- Multi-tile WMMA variant selection & lock-free Split-K reduction
- Device-only stack-header temporaries (PARAKEET_DEV_ONLY | PARAKEET_STACK_HDR) & GPU scratch arena
- Segment-based CUDA Graph recording, replay, and incremental parameter updates
- Dynamic-axis parallel unbroadcast eliminating mid-step CPU syncs
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_native_cuda_rt_arena_and_segmented_graphs():
  """Verify learned GPU scratch arena packing and 2-segment CUDA Graph replay across -3 host syncs."""
  from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc

  class Buf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_void_p),
      ("nbytes", ctypes.c_int64),
      ("refcount", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class Ctx(ctypes.Structure):
    _fields_ = [
      ("step", ctypes.c_int64),
      ("b0", ctypes.c_void_p),
      ("b1", ctypes.c_void_p),
    ]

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

  rt = NativeCudaRuntime(init_driver=False)
  lib = rt.lib
  dispatch = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(
    rt.dispatch_address
  )

  # Mock driver state
  next_dptr = [0x10000000]
  next_handle = [100]
  stats = {
    "allocs": [],
    "launches": [],
    "memsets": [],
    "g_create": 0,
    "g_add_kernel": [],
    "g_add_memset": [],
    "g_inst": 0,
    "g_launch": [],
    "g_set_kparams": [],
    "g_set_mparams": [],
    "dtoh": 0,
  }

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
  DTOH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)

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
  FB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)

  @LAUNCH_T
  def mock_launch(fn, gx, gy, gz, bx, by, bz, smem, stream, kparams, extra):
    stats["launches"].append((fn, gx, bx))
    return 0

  @ALLOC_T
  def mock_alloc(out_p, nbytes):
    dptr = next_dptr[0]
    next_dptr[0] += ((nbytes + 0xFFFF) // 0x10000) * 0x10000 + 0x10000
    out_p[0] = dptr
    stats["allocs"].append(nbytes)
    return 0

  @FREE_T
  def mock_free(dptr):
    return 0

  @MEMSET_T
  def mock_memset(dst, val, nbytes, stream):
    stats["memsets"].append((dst, nbytes))
    return 0

  @HTOD_T
  def mock_htod(dst, src, nbytes, stream):
    return 0

  @DTOH_T
  def mock_dtoh(dst, src, nbytes):
    stats["dtoh"] += 1
    return 0

  @SYNC_T
  def mock_sync(stream):
    return 0

  @G_CREATE_T
  def mock_g_create(out_g, flags):
    h = next_handle[0]
    next_handle[0] += 1
    out_g[0] = h
    stats["g_create"] += 1
    return 0

  @G_DESTROY_T
  def mock_g_destroy(g):
    return 0

  @G_ADD_K_T
  def mock_g_add_k(out_n, g, deps, ndeps, params):
    h = next_handle[0]
    next_handle[0] += 1
    out_n[0] = h
    p = params.contents
    step_val = ctypes.c_int64.from_address(p.kernelParams[2]).value
    d0 = ctypes.c_uint64.from_address(p.kernelParams[5]).value
    d1 = ctypes.c_uint64.from_address(p.kernelParams[6]).value
    stats["g_add_kernel"].append((g, h, p.func, step_val, d0, d1))
    return 0

  @G_ADD_M_T
  def mock_g_add_m(out_n, g, deps, ndeps, params, ctx):
    h = next_handle[0]
    next_handle[0] += 1
    out_n[0] = h
    p = params.contents
    stats["g_add_memset"].append((g, h, p.dst, p.width))
    return 0

  @G_INST_T
  def mock_g_inst(out_e, g, flags):
    h = next_handle[0]
    next_handle[0] += 1
    out_e[0] = h
    stats["g_inst"] += 1
    return 0

  @G_EXEC_DESTROY_T
  def mock_g_exec_destroy(e):
    return 0

  @G_LAUNCH_T
  def mock_g_launch(e, stream):
    stats["g_launch"].append(e)
    return 0

  @G_SET_K_T
  def mock_g_set_k(e, node, params):
    p = params.contents
    step_val = ctypes.c_int64.from_address(p.kernelParams[2]).value
    d0 = ctypes.c_uint64.from_address(p.kernelParams[5]).value
    d1 = ctypes.c_uint64.from_address(p.kernelParams[6]).value
    stats["g_set_kparams"].append((e, node, step_val, d0, d1))
    return 0

  @G_SET_M_T
  def mock_g_set_m(e, node, params, ctx):
    stats["g_set_mparams"].append((e, node, params.contents.dst))
    return 0

  @FB_T
  def mock_fb(k, ctx, total, nchunks):
    raise AssertionError(f"unexpected python fallback for kernel={k}")

  lib.parakeet_cu_init_custom(
    ctypes.cast(mock_launch, ctypes.c_void_p),
    ctypes.cast(mock_alloc, ctypes.c_void_p),
    ctypes.cast(mock_free, ctypes.c_void_p),
    ctypes.cast(mock_memset, ctypes.c_void_p),
    ctypes.cast(mock_htod, ctypes.c_void_p),
    ctypes.cast(mock_dtoh, ctypes.c_void_p),
    ctypes.cast(mock_sync, ctypes.c_void_p),
  )
  lib.parakeet_cu_init_graph_custom(
    ctypes.cast(mock_g_create, ctypes.c_void_p),
    ctypes.cast(mock_g_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_add_k, ctypes.c_void_p),
    ctypes.cast(mock_g_add_m, ctypes.c_void_p),
    ctypes.cast(mock_g_inst, ctypes.c_void_p),
    ctypes.cast(mock_g_exec_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_launch, ctypes.c_void_p),
    ctypes.cast(mock_g_set_k, ctypes.c_void_p),
    ctypes.cast(mock_g_set_m, ctypes.c_void_p),
  )

  # 4 kernels: k0(in->t0), k1(t0->loss_host), [-3 sync loss_host], k2(t1->t1_zeroed), k3(t1->out)
  # Notice t0 (slot 0) is forgotten before t1 (slot 1) is used => interval coloring aliases both at offset 0!
  descs = (ParakeetCuKDesc * 4)()
  for idx in range(4):
    d = descs[idx]
    d.cu_fn = 0x5000 + idx * 0x10
    d.is_map = 1
    d.block_threads = 256
    d.n_scalars = 1
    d.scalar_offsets[0] = Ctx.step.offset
    d.scalar_sizes[0] = 8
    d.n_bufs = 2
    d.buf_offsets[0] = Ctx.b0.offset
    d.buf_offsets[1] = Ctx.b1.offset
    d.buf_written[0] = 0
    d.buf_written[1] = 1

  SYNTH_BASE = 0xD000000000000000
  host_in = (ctypes.c_uint8 * 4096)()
  host_out = (ctypes.c_uint8 * 4096)()
  host_loss = (ctypes.c_uint8 * 64)()

  def run_step(step_val: int, in_dptr: int, out_dptr: int):
    stats["launches"].clear()
    stats["memsets"].clear()
    stats["g_launch"].clear()
    stats["g_set_kparams"].clear()
    stats["g_set_mparams"].clear()
    allocs_before = len(stats["allocs"])

    lib.parakeet_cu_begin_call(
      0xCAFE, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 4, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(0xABCD123456789001, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_in), in_dptr, 4096, 0, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_out), out_dptr, 4096, 1, 0)

    b_in = Buf(ctypes.addressof(host_in), 4096, 1, 0)
    b_out = Buf(ctypes.addressof(host_out), 4096, 1, 0)
    b_loss = Buf(ctypes.addressof(host_loss), 64, 1, 2)  # regular untouched temp
    b_t0 = Buf(
      SYNTH_BASE | (0 << 24) | step_val, 8192, 1, 16 | 32 | 2
    )  # PARAKEET_DEV_ONLY | PARAKEET_STACK_HDR | UNTOUCHED
    b_t1 = Buf(SYNTH_BASE | (1 << 24) | step_val, 8192, 1, 16 | 32 | 4)  # PARAKEET_DEV_ONLY | PARAKEET_STACK_HDR | ZERO

    c0 = Ctx(step_val, ctypes.addressof(b_in), ctypes.addressof(b_t0))
    assert dispatch(0, ctypes.addressof(c0), 1024, 4) == 0

    c1 = Ctx(step_val, ctypes.addressof(b_t0), ctypes.addressof(b_loss))
    assert dispatch(1, ctypes.addressof(c1), 16, 1) == 0

    # Forget slot 0 before slot 1 starts
    assert dispatch(-2, b_t0.data, 0, 0) == 0
    # Mid-call host sync of loss scalar (segment boundary!)
    assert dispatch(-3, ctypes.addressof(host_loss), 64, 0) == 0

    c2 = Ctx(step_val, ctypes.addressof(b_in), ctypes.addressof(b_t1))
    assert dispatch(2, ctypes.addressof(c2), 1024, 4) == 0

    c3 = Ctx(step_val, ctypes.addressof(b_t1), ctypes.addressof(b_out))
    assert dispatch(3, ctypes.addressof(c3), 1024, 4) == 0

    assert dispatch(-2, b_t1.data, 0, 0) == 0

    out_dirty = (ctypes.c_int32 * 2)()
    out_inval = (ctypes.c_int32 * 2)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, 2, out_stats, ctypes.byref(out_err_n), out_err_k)
    p1 = (ctypes.c_int64 * 4)()
    lib.parakeet_cu_get_phase1_stats(p1)
    return tuple(p1), len(stats["allocs"]) - allocs_before, tuple(out_stats)

  # Step 1: records arena plan (slots 0 & 1 have disjoint lifetimes -> packed at same offset 0!), runs eagerly
  p1_s1, new_allocs_s1, st_s1 = run_step(1, 0x20000000, 0x30000000)
  assert p1_s1 == (0, 0, 0, 0)
  assert len(stats["launches"]) == 4
  assert st_s1[4] == 0  # no fallback

  # Step 2: uses packed arena (2 hits!) AND records + launches 2 graph segments (0 direct launches!)
  p1_s2, new_allocs_s2, st_s2 = run_step(1, 0x20000000, 0x30000000)
  assert p1_s2[0] == 2  # arena_hits for slot 0 and slot 1
  assert p1_s2[1] == 2  # 2 graph segment launches!
  assert len(stats["launches"]) == 0
  assert len(stats["g_launch"]) == 2
  assert stats["g_create"] == 2
  assert stats["g_inst"] == 2
  assert new_allocs_s2 == 0  # zero new cuMemAllocs!
  # Verify slot 0 (k0 dst) and slot 1 (k2 dst) aliased the EXACT SAME arena offset!
  t0_dptr = stats["g_add_kernel"][0][5]
  t1_dptr = stats["g_add_kernel"][2][5]
  assert t0_dptr == t1_dptr

  # Step 3: identical dptrs & step -> 2 graph launches, ZERO param updates, ZERO allocs, ZERO direct launches!
  p1_s3, new_allocs_s3, _ = run_step(1, 0x20000000, 0x30000000)
  assert p1_s3 == (2, 2, 0, 0)
  assert len(stats["launches"]) == 0
  assert len(stats["g_launch"]) == 2
  assert len(stats["g_set_kparams"]) == 0
  assert new_allocs_s3 == 0

  # Step 4: rotated pinned dptrs & incremented step -> 2 graph launches, incremental SetParams!
  p1_s4, new_allocs_s4, _ = run_step(2, 0x40000000, 0x50000000)
  assert p1_s4[0] == 2
  assert p1_s4[1] == 2
  assert p1_s4[2] == 4  # all 4 kernels saw step change (1 -> 2), memset node had 0 updates (fixed arena dptr!)
  assert len(stats["g_set_mparams"]) == 0
  assert len(stats["launches"]) == 0
  assert len(stats["g_launch"]) == 2
  assert new_allocs_s4 == 0


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_native_cuda_rt_multi_tile_and_lockfree_splitk():
  """Verify runtime multi-tile WMMA variant selection and lock-free Split-K + reduction dispatch."""
  from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc

  class Buf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_void_p),
      ("nbytes", ctypes.c_int64),
      ("refcount", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class TiledCtx(ctypes.Structure):
    _fields_ = [
      ("M", ctypes.c_int64),
      ("N", ctypes.c_int64),
      ("K", ctypes.c_int64),
      ("a", ctypes.c_void_p),
      ("b", ctypes.c_void_p),
      ("c", ctypes.c_void_p),
    ]

  rt = NativeCudaRuntime(init_driver=False)
  lib = rt.lib
  dispatch = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(
    rt.dispatch_address
  )

  launches = []
  memsets = []
  next_dptr = [0x60000000]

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
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
  )
  ALLOC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
  FREE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64)
  MEMSET_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_size_t, ctypes.c_void_p)
  HTOD_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
  DTOH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  FB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)

  REDUCE_FN = 0x99990000

  @LAUNCH_T
  def mock_launch(fn, gx, gy, gz, bx, by, bz, smem, stream, kparams, extra):
    if fn == REDUCE_FN:
      numel = ctypes.c_int64.from_address(kparams[2]).value
      sk = ctypes.c_int64.from_address(kparams[3]).value
      launches.append(("reduce", fn, gx, bx, numel, sk))
    else:
      csize = ctypes.c_int64.from_address(kparams[1]).value
      launches.append(("gemm", fn, gx, bx, csize))
    return 0

  @ALLOC_T
  def mock_alloc(out_p, nbytes):
    out_p[0] = next_dptr[0]
    next_dptr[0] += ((nbytes + 0xFFFF) // 0x10000) * 0x10000 + 0x10000
    return 0

  @FREE_T
  def mock_free(dptr):
    return 0

  @MEMSET_T
  def mock_memset(dst, val, nbytes, stream):
    memsets.append((dst, nbytes))
    return 0

  @HTOD_T
  def mock_htod(dst, src, nbytes, stream):
    return 0

  @DTOH_T
  def mock_dtoh(dst, src, nbytes):
    return 0

  @SYNC_T
  def mock_sync(stream):
    return 0

  @FB_T
  def mock_fb(k, ctx, total, nchunks):
    raise AssertionError(f"unexpected fallback kernel={k}")

  lib.parakeet_cu_init_custom(
    ctypes.cast(mock_launch, ctypes.c_void_p),
    ctypes.cast(mock_alloc, ctypes.c_void_p),
    ctypes.cast(mock_free, ctypes.c_void_p),
    ctypes.cast(mock_memset, ctypes.c_void_p),
    ctypes.cast(mock_htod, ctypes.c_void_p),
    ctypes.cast(mock_dtoh, ctypes.c_void_p),
    ctypes.cast(mock_sync, ctypes.c_void_p),
  )

  descs = (ParakeetCuKDesc * 1)()
  d = descs[0]
  d.cu_fn = 0x7000
  d.is_map = 1
  d.is_tiled = 1
  d.block_threads = 256
  d.bm = 128
  d.bn = 128
  d.n_dims = 2
  d.dim_is_var[0] = 1
  d.dim_val[0] = TiledCtx.M.offset
  d.dim_is_var[1] = 1
  d.dim_val[1] = TiledCtx.N.offset
  d.split_k_enabled = 1
  d.split_k_dim_is_var = 1
  d.split_k_dim_val = TiledCtx.K.offset
  d.split_k_out_buf = 2
  d.n_scalars = 3
  d.scalar_offsets[0] = TiledCtx.M.offset
  d.scalar_offsets[1] = TiledCtx.N.offset
  d.scalar_offsets[2] = TiledCtx.K.offset
  d.scalar_sizes[0] = 8
  d.scalar_sizes[1] = 8
  d.scalar_sizes[2] = 8
  d.n_bufs = 3
  d.buf_offsets[0] = TiledCtx.a.offset
  d.buf_offsets[1] = TiledCtx.b.offset
  d.buf_offsets[2] = TiledCtx.c.offset
  d.buf_written[2] = 1

  variants = [
    (0x7000, 128, 128, 16, 256),
    (0x7010, 128, 64, 16, 256),
    (0x7020, 64, 128, 16, 256),
    (0x7030, 64, 64, 32, 128),
    (0x7040, 32, 64, 32, 128),
  ]
  d.n_variants = len(variants)
  for i, (fn, bm, bn, bk, thr) in enumerate(variants):
    d.var_fn[i] = fn
    d.var_bm[i] = bm
    d.var_bn[i] = bn
    d.var_bk[i] = bk
    d.var_threads[i] = thr

  def invoke(M: int, N: int, K: int):
    launches.clear()
    memsets.clear()
    lib.parakeet_cu_begin_call(
      0xBEEF, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 1, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(0x9999 + M * 7 + N * 13 + K * 17, 0, REDUCE_FN)
    ba = Buf(0xD000000000000001, M * K * 4, 1, 16 | 32 | 2)
    bb = Buf(0xD000000001000002, K * N * 4, 1, 16 | 32 | 2)
    bc = Buf(0xD000000002000003, M * N * 4, 1, 16 | 32 | 2)
    ctx = TiledCtx(M, N, K, ctypes.addressof(ba), ctypes.addressof(bb), ctypes.addressof(bc))
    assert dispatch(0, ctypes.addressof(ctx), M * N, 1) == 0
    out_dirty = (ctypes.c_int32 * 1)()
    out_inval = (ctypes.c_int32 * 1)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, 0, out_stats, ctypes.byref(out_err_n), out_err_k)
    p1 = (ctypes.c_int64 * 4)()
    lib.parakeet_cu_get_phase1_stats(p1)
    return list(launches), list(memsets), tuple(p1)

  # 1. Tall-skinny N=64: must NOT pick 128x128 (0x7000) which wastes half the N tile!
  ls1, ms1, _ = invoke(1024, 64, 128)
  assert ls1[0][0] == "gemm"
  assert ls1[0][1] != 0x7000  # chose an N=64 variant (128x64, 64x64x32, or 32x64x32)
  assert len(ms1) == 0

  # 2. Weight-grad shape (512 x 512, K=8192): triggers lock-free Split-K + parakeet_splitk_reduce_f32 with ZERO memset!
  ls2, ms2, p1_2 = invoke(512, 512, 8192)
  assert len(ls2) == 2
  assert ls2[0][0] == "gemm"
  assert ls2[0][4] < -1  # negative csize = -sk signals lock-free workspace mode
  sk = -ls2[0][4]
  assert ls2[1] == ("reduce", REDUCE_FN, (512 * 512 + 255) // 256, 256, 512 * 512, sk)
  assert len(ms2) == 0  # zero memset needed!
  assert p1_2[3] == 1  # splitk_lockfree_launches == 1


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires POSIX C++ toolchain")
def test_cuda_sim_lockfree_splitk_and_dev_only_parity(tmp_path):
  """End-to-end CUDA simulator test: lock-free Split-K WMMA parity + PARAKEET_DEV_ONLY graph_safe MLP step."""
  code = """
import numpy as np
import parakeet as par
from parakeet.backends.cuda import CudaDevice

@par.jit(backend="cuda")
def wgrad_matmul(a, b):
  return a @ b

par.config.device_fallback = "error"
par.config.device_threshold = 1
par.config.tensor_cores = True
rng = np.random.default_rng(7)
a = rng.standard_normal((128, 512)).astype(np.float32)
b = rng.standard_normal((512, 64)).astype(np.float32)
dev = CudaDevice.get()
before_lf = dev.splitk_lockfree_launches
got = np.asarray(wgrad_matmul(a, b))
expected = a @ b
assert dev.splitk_lockfree_launches > before_lf, f"expected lock-free split-K launch, got {dev.splitk_lockfree_launches - before_lf}"
np.testing.assert_allclose(got, expected, rtol=1e-2, atol=5e-2)

# Verify PARAKEET_DEV_ONLY + graph_safe on a 2-layer MLP value_and_grad + update step
def loss_fn(params, x, y):
  w1, b1, w2, b2 = params
  h = np.maximum(x @ w1 + b1, np.float32(0.0))
  pred = h @ w2 + b2
  diff = pred - y
  return np.mean(diff * diff)

@par.jit(backend="cuda")
def train_step(w1, b1, w2, b2, x, y, lr):
  loss, grads = par.value_and_grad(loss_fn)((w1, b1, w2, b2), x, y)
  gw1, gb1, gw2, gb2 = grads
  return loss, w1 - lr * gw1, b1 - lr * gb1, w2 - lr * gw2, b2 - lr * gb2

@par.jit(backend="c")
def train_step_cpu(w1, b1, w2, b2, x, y, lr):
  loss, grads = par.value_and_grad(loss_fn)((w1, b1, w2, b2), x, y)
  gw1, gb1, gw2, gb2 = grads
  return loss, w1 - lr * gw1, b1 - lr * gb1, w2 - lr * gw2, b2 - lr * gb2

w1 = (rng.standard_normal((32, 64)) * 0.1).astype(np.float32)
b1 = np.zeros(64, dtype=np.float32)
w2 = (rng.standard_normal((64, 16)) * 0.1).astype(np.float32)
b2 = np.zeros(16, dtype=np.float32)
x = rng.standard_normal((32, 32)).astype(np.float32)
y = rng.standard_normal((32, 16)).astype(np.float32)
lr = np.float32(0.01)

res_gpu = train_step(w1, b1, w2, b2, x, y, lr)
res_cpu = train_step_cpu(w1, b1, w2, b2, x, y, lr)
spec = train_step.specializations[0]
assert spec.module.graph_safe is True, "expected straight-line MLP train_step to be graph_safe"
assert spec.module.n_dev_slots > 0, f"expected PARAKEET_DEV_ONLY temporaries, got {spec.module.n_dev_slots}"
for g, c in zip(res_gpu, res_cpu):
  np.testing.assert_allclose(np.asarray(g), np.asarray(c), rtol=1e-2, atol=1e-2)
print("OK")
"""
  script = tmp_path / "sim_phase1.py"
  script.write_text(code)
  env = os.environ.copy()
  env.setdefault("PARAKEET_CUDA_SIMULATE", "1")
  proc = subprocess.run(
    [sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=300, check=False
  )
  assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
  assert "OK" in proc.stdout


@pytest.mark.skipif(sys.platform == "win32", reason="dlopen-based mock CUDA driver requires POSIX")
def test_cuda_graph_dag_concurrent_fork_join_and_saturation():
  """Verify exact RAW/WAR/WAW CUDA Graph DAG construction (#215):
  - Two independent branches reading shared X and writing disjoint Y1, Y2 run concurrently (0 deps each).
  - A diamond join kernel reading Y1 and Y2 and writing Z depends on BOTH branch nodes.
  - A subsequent write to Y1 (WAR) depends on the join kernel.
  - An SM-saturated kernel (grid_x >= sm_count * 8) serializes against the full frontier.
  """
  from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc

  class Buf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_uint64),
      ("nbytes", ctypes.c_int64),
      ("refcnt", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class Ctx3(ctypes.Structure):
    _fields_ = [("b0", ctypes.c_void_p), ("b1", ctypes.c_void_p), ("b2", ctypes.c_void_p)]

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

  rt = NativeCudaRuntime(init_driver=False)
  lib = rt.lib
  dispatch = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(
    rt.dispatch_address
  )

  next_h = [100]
  next_dptr = [0x90000000]
  dag_nodes: list[tuple[int, int, tuple[int, ...]]] = []  # (handle, func, dep_handles)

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
  DTOH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
  G_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_ADD_K_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t,
    ctypes.POINTER(KernelNodeParams),
  )
  G_ADD_M_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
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
  FB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)

  @LAUNCH_T
  def mock_launch(*_a):
    return 0

  @ALLOC_T
  def mock_alloc(out_p, nbytes):
    dptr = next_dptr[0]
    next_dptr[0] += ((nbytes + 0xFFFF) // 0x10000) * 0x10000 + 0x10000
    out_p[0] = dptr
    return 0

  @FREE_T
  def mock_free(_d):
    return 0

  @MEMSET_T
  def mock_memset(*_a):
    return 0

  @HTOD_T
  def mock_htod(*_a):
    return 0

  @DTOH_T
  def mock_dtoh(*_a):
    return 0

  @SYNC_T
  def mock_sync(_s):
    return 0

  @G_CREATE_T
  def mock_g_create(out_g, _fl):
    h = next_h[0]
    next_h[0] += 1
    out_g[0] = h
    return 0

  @G_DESTROY_T
  def mock_g_destroy(_g):
    return 0

  @G_ADD_K_T
  def mock_g_add_k(out_n, _g, deps, ndeps, params):
    h = next_h[0]
    next_h[0] += 1
    out_n[0] = h
    dep_list = tuple(int(deps[i]) for i in range(ndeps)) if deps and ndeps > 0 else ()
    dag_nodes.append((h, int(params.contents.func), dep_list))
    return 0

  @G_ADD_M_T
  def mock_g_add_m(out_n, _g, deps, ndeps, _params, _ctx):
    h = next_h[0]
    next_h[0] += 1
    out_n[0] = h
    return 0

  @G_INST_T
  def mock_g_inst(out_e, _g, _fl):
    h = next_h[0]
    next_h[0] += 1
    out_e[0] = h
    return 0

  @G_EXEC_DESTROY_T
  def mock_g_exec_destroy(_e):
    return 0

  @G_LAUNCH_T
  def mock_g_launch(_e, _s):
    return 0

  @G_SET_K_T
  def mock_g_set_k(*_a):
    return 0

  @G_SET_M_T
  def mock_g_set_m(*_a):
    return 0

  @FB_T
  def mock_fb(*_a):
    raise AssertionError("unexpected Python fallback in DAG test")

  lib.parakeet_cu_init_custom(
    ctypes.cast(mock_launch, ctypes.c_void_p),
    ctypes.cast(mock_alloc, ctypes.c_void_p),
    ctypes.cast(mock_free, ctypes.c_void_p),
    ctypes.cast(mock_memset, ctypes.c_void_p),
    ctypes.cast(mock_htod, ctypes.c_void_p),
    ctypes.cast(mock_dtoh, ctypes.c_void_p),
    ctypes.cast(mock_sync, ctypes.c_void_p),
  )
  lib.parakeet_cu_init_graph_custom(
    ctypes.cast(mock_g_create, ctypes.c_void_p),
    ctypes.cast(mock_g_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_add_k, ctypes.c_void_p),
    ctypes.cast(mock_g_add_m, ctypes.c_void_p),
    ctypes.cast(mock_g_inst, ctypes.c_void_p),
    ctypes.cast(mock_g_exec_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_launch, ctypes.c_void_p),
    ctypes.cast(mock_g_set_k, ctypes.c_void_p),
    ctypes.cast(mock_g_set_m, ctypes.c_void_p),
  )

  # 5 descriptors:
  # 0: branch A reads X -> writes Y1
  # 1: branch B reads X -> writes Y2 (disjoint output, shared read-only X -> CONCURRENT with 0!)
  # 2: join C reads Y1, Y2 -> writes Z (depends on BOTH 0 and 1!)
  # 3: overwrite Y1 (WAR on join C!)
  # 4: saturated kernel reads Z -> writes W (grid_x >= sm_count * 4 -> barrier!)
  descs = (ParakeetCuKDesc * 5)()
  for idx in range(5):
    d = descs[idx]
    d.cu_fn = 0x8000 + idx * 0x10
    d.is_map = 1
    d.block_threads = 256
    d.n_scalars = 0
    if idx == 2:
      d.n_bufs = 3
      d.buf_offsets[0] = Ctx3.b0.offset
      d.buf_offsets[1] = Ctx3.b1.offset
      d.buf_offsets[2] = Ctx3.b2.offset
      d.buf_written[0] = 0
      d.buf_written[1] = 0
      d.buf_written[2] = 1
    else:
      d.n_bufs = 2
      d.buf_offsets[0] = Ctx3.b0.offset
      d.buf_offsets[1] = Ctx3.b1.offset
      d.buf_written[0] = 0
      d.buf_written[1] = 1

  host_x = (ctypes.c_uint8 * 4096)()
  host_y1 = (ctypes.c_uint8 * 4096)()
  host_y2 = (ctypes.c_uint8 * 4096)()
  host_z = (ctypes.c_uint8 * 4096)()
  host_w = (ctypes.c_uint8 * 4096)()

  def run_once():
    dag_nodes.clear()
    lib.parakeet_cu_begin_call(
      0xBEEF, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 5, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(0xDA60000000000215, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_x), 0x10000000, 4096, 0, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_y1), 0x20000000, 4096, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_y2), 0x30000000, 4096, 2, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_z), 0x40000000, 4096, 3, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_w), 0x50000000, 4096, 4, 0)

    bx = Buf(ctypes.addressof(host_x), 4096, 1, 0)
    by1 = Buf(ctypes.addressof(host_y1), 4096, 1, 0)
    by2 = Buf(ctypes.addressof(host_y2), 4096, 1, 0)
    bz = Buf(ctypes.addressof(host_z), 4096, 1, 0)
    bw = Buf(ctypes.addressof(host_w), 4096, 1, 0)

    # Small grids (4 blocks << 108*8 = 864) for branches + join + WAR
    c0 = Ctx3(ctypes.addressof(bx), ctypes.addressof(by1), 0)
    assert dispatch(0, ctypes.addressof(c0), 1024, 4) == 0
    c1 = Ctx3(ctypes.addressof(bx), ctypes.addressof(by2), 0)
    assert dispatch(1, ctypes.addressof(c1), 1024, 4) == 0
    c2 = Ctx3(ctypes.addressof(by1), ctypes.addressof(by2), ctypes.addressof(bz))
    assert dispatch(2, ctypes.addressof(c2), 1024, 4) == 0
    c3 = Ctx3(ctypes.addressof(bx), ctypes.addressof(by1), 0)
    assert dispatch(3, ctypes.addressof(c3), 1024, 4) == 0
    # Saturated grid (250000 / 256 = 977 blocks >= 864) -> serializes against frontier!
    c4 = Ctx3(ctypes.addressof(bz), ctypes.addressof(bw), 0)
    assert dispatch(4, ctypes.addressof(c4), 250000, 977) == 0

    out_dirty = (ctypes.c_int32 * 5)()
    out_inval = (ctypes.c_int32 * 5)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, 5, out_stats, ctypes.byref(out_err_n), out_err_k)
    return int(lib.parakeet_cu_dag_parallel_nodes())

  # Step 1: warms arena; Step 2: records DAG graph; Step 3: replays DAG graph!
  run_once()
  par_nodes = run_once()
  assert len(dag_nodes) == 5
  (h0, _, d0), (h1, _, d1), (h2, _, d2), (h3, _, d3), (h4, _, d4) = dag_nodes
  assert d0 == ()  # Root branch A
  assert d1 == ()  # Independent branch B runs CONCURRENTLY with A (shared read-only X)!
  assert set(d2) == {h0, h1}  # Diamond join C waits on BOTH A and B!
  assert h2 in d3  # WAR on Y1 waits on join C (which read Y1)!
  assert h3 in d4  # Saturated kernel waits on frontier!
  assert par_nodes >= 1
  # Step 3 replay must preserve exact dag_parallel_nodes telemetry!
  par_nodes_replay = run_once()
  assert par_nodes_replay == par_nodes


@pytest.mark.skipif(sys.platform == "win32", reason="dlopen-based mock CUDA driver requires POSIX")
def test_cuda_graph_dag_65_way_join_and_aliased_replay_invalidation():
  """Verify two critical CUDA Graph DAG safety properties (#220 review fixes):
  1. A 65-way join (exceeding the 64-entry stack fast-path) preserves ALL 65 producer edges.
  2. Capturing two independent branches on disjoint buffers then replaying with aliased
     buffers invalidates the stale concurrent graph and falls back to ordered eager launches.
  """
  from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc

  class Buf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_uint64),
      ("nbytes", ctypes.c_int64),
      ("refcnt", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class Ctx2(ctypes.Structure):
    _fields_ = [("b0", ctypes.c_void_p), ("b1", ctypes.c_void_p)]

  class Ctx66(ctypes.Structure):
    _fields_ = [(f"b{i}", ctypes.c_void_p) for i in range(66)]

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

  rt = NativeCudaRuntime(init_driver=False)
  lib = rt.lib
  dispatch = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(
    rt.dispatch_address
  )

  next_h = [1000]
  next_dptr = [0xA0000000]
  dag_nodes: list[tuple[int, int, tuple[int, ...]]] = []
  eager_launches: list[int] = []
  graph_launches: list[int] = []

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
  DTOH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
  G_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_ADD_K_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t,
    ctypes.POINTER(KernelNodeParams),
  )
  G_ADD_M_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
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
  FB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)

  @LAUNCH_T
  def mock_launch(fn, *_a):
    eager_launches.append(int(fn))
    return 0

  @ALLOC_T
  def mock_alloc(out_p, nbytes):
    dptr = next_dptr[0]
    next_dptr[0] += ((nbytes + 0xFFFF) // 0x10000) * 0x10000 + 0x10000
    out_p[0] = dptr
    return 0

  @FREE_T
  def mock_free(_d):
    return 0

  @MEMSET_T
  def mock_memset(*_a):
    return 0

  @HTOD_T
  def mock_htod(*_a):
    return 0

  @DTOH_T
  def mock_dtoh(*_a):
    return 0

  @SYNC_T
  def mock_sync(_s):
    return 0

  @G_CREATE_T
  def mock_g_create(out_g, _fl):
    h = next_h[0]
    next_h[0] += 1
    out_g[0] = h
    return 0

  @G_DESTROY_T
  def mock_g_destroy(_g):
    return 0

  @G_ADD_K_T
  def mock_g_add_k(out_n, _g, deps, ndeps, params):
    h = next_h[0]
    next_h[0] += 1
    out_n[0] = h
    dep_list = tuple(int(deps[i]) for i in range(ndeps)) if deps and ndeps > 0 else ()
    dag_nodes.append((h, int(params.contents.func), dep_list))
    return 0

  @G_ADD_M_T
  def mock_g_add_m(out_n, _g, deps, ndeps, _params, _ctx):
    h = next_h[0]
    next_h[0] += 1
    out_n[0] = h
    return 0

  @G_INST_T
  def mock_g_inst(out_e, _g, _fl):
    h = next_h[0]
    next_h[0] += 1
    out_e[0] = h
    return 0

  @G_EXEC_DESTROY_T
  def mock_g_exec_destroy(_e):
    return 0

  @G_LAUNCH_T
  def mock_g_launch(e, _s):
    graph_launches.append(int(e))
    return 0

  @G_SET_K_T
  def mock_g_set_k(*_a):
    return 0

  @G_SET_M_T
  def mock_g_set_m(*_a):
    return 0

  @FB_T
  def mock_fb(*_a):
    raise AssertionError("unexpected Python fallback in wide-join / aliased-replay test")

  lib.parakeet_cu_init_custom(
    ctypes.cast(mock_launch, ctypes.c_void_p),
    ctypes.cast(mock_alloc, ctypes.c_void_p),
    ctypes.cast(mock_free, ctypes.c_void_p),
    ctypes.cast(mock_memset, ctypes.c_void_p),
    ctypes.cast(mock_htod, ctypes.c_void_p),
    ctypes.cast(mock_dtoh, ctypes.c_void_p),
    ctypes.cast(mock_sync, ctypes.c_void_p),
  )
  lib.parakeet_cu_init_graph_custom(
    ctypes.cast(mock_g_create, ctypes.c_void_p),
    ctypes.cast(mock_g_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_add_k, ctypes.c_void_p),
    ctypes.cast(mock_g_add_m, ctypes.c_void_p),
    ctypes.cast(mock_g_inst, ctypes.c_void_p),
    ctypes.cast(mock_g_exec_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_launch, ctypes.c_void_p),
    ctypes.cast(mock_g_set_k, ctypes.c_void_p),
    ctypes.cast(mock_g_set_m, ctypes.c_void_p),
  )

  # --- Part 1: 65-way join ---
  # desc 0: writer reading X -> writing Y_i; desc 1: 65-way join reading Y_0..Y_64 -> writing Z
  descs = (ParakeetCuKDesc * 2)()
  descs[0].cu_fn = 0x9000
  descs[0].is_map = 1
  descs[0].block_threads = 256
  descs[0].n_bufs = 2
  descs[0].buf_offsets[0] = Ctx2.b0.offset
  descs[0].buf_offsets[1] = Ctx2.b1.offset
  descs[0].buf_written[0] = 0
  descs[0].buf_written[1] = 1

  descs[1].cu_fn = 0x9100
  descs[1].is_map = 1
  descs[1].block_threads = 256
  descs[1].n_bufs = 66
  for i in range(66):
    descs[1].buf_offsets[i] = getattr(Ctx66, f"b{i}").offset
    descs[1].buf_written[i] = 1 if i == 65 else 0

  host_x = (ctypes.c_uint8 * 256)()
  host_ys = [(ctypes.c_uint8 * 256)() for _ in range(65)]
  host_z = (ctypes.c_uint8 * 256)()

  def run_65_way():
    dag_nodes.clear()
    lib.parakeet_cu_begin_call(
      0x6565, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 2, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(0x6500000000000065, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_x), 0x10000000, 256, 0, 0)
    for i, hy in enumerate(host_ys):
      lib.parakeet_cu_add_pinned(ctypes.addressof(hy), 0x20000000 + i * 0x10000, 256, i + 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_z), 0x30000000, 256, 66, 0)

    bx = Buf(ctypes.addressof(host_x), 256, 1, 0)
    bys = [Buf(ctypes.addressof(hy), 256, 1, 0) for hy in host_ys]
    bz = Buf(ctypes.addressof(host_z), 256, 1, 0)

    for by in bys:
      c = Ctx2(ctypes.addressof(bx), ctypes.addressof(by))
      assert dispatch(0, ctypes.addressof(c), 256, 1) == 0
    cj = Ctx66(*[ctypes.addressof(by) for by in bys], ctypes.addressof(bz))
    assert dispatch(1, ctypes.addressof(cj), 256, 1) == 0

    out_dirty = (ctypes.c_int32 * 67)()
    out_inval = (ctypes.c_int32 * 67)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, 67, out_stats, ctypes.byref(out_err_n), out_err_k)

  run_65_way()  # Step 1: arena warm
  run_65_way()  # Step 2: graph capture
  assert len(dag_nodes) == 66
  writer_handles = {h for h, _, _ in dag_nodes[:65]}
  _, _, join_deps = dag_nodes[65]
  assert len(join_deps) == 65
  assert set(join_deps) == writer_handles

  # --- Part 2: Disjoint capture followed by aliased replay ---
  host_a = (ctypes.c_uint8 * 256)()
  host_b1 = (ctypes.c_uint8 * 256)()
  host_b2 = (ctypes.c_uint8 * 256)()

  def run_two_branch(b1_dptr: int, b2_dptr: int):
    dag_nodes.clear()
    eager_launches.clear()
    graph_launches.clear()
    lib.parakeet_cu_begin_call(
      0xA11A, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 2, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(0xA11A000000000002, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_a), 0x40000000, 256, 0, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_b1), b1_dptr, 256, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_b2), b2_dptr, 256, 2, 0)

    ba = Buf(ctypes.addressof(host_a), 256, 1, 0)
    bb1 = Buf(ctypes.addressof(host_b1), 256, 1, 0)
    bb2 = Buf(ctypes.addressof(host_b2), 256, 1, 0)

    c0 = Ctx2(ctypes.addressof(ba), ctypes.addressof(bb1))
    assert dispatch(0, ctypes.addressof(c0), 256, 1) == 0
    c1 = Ctx2(ctypes.addressof(ba), ctypes.addressof(bb2))
    assert dispatch(0, ctypes.addressof(c1), 256, 1) == 0

    out_dirty = (ctypes.c_int32 * 3)()
    out_inval = (ctypes.c_int32 * 3)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, 3, out_stats, ctypes.byref(out_err_n), out_err_k)

  run_two_branch(0x50000000, 0x60000000)  # Step 1: warm
  run_two_branch(0x50000000, 0x60000000)  # Step 2: capture concurrent DAG (0 deps each)
  assert len(dag_nodes) == 2 and dag_nodes[0][2] == () and dag_nodes[1][2] == ()
  assert len(graph_launches) == 1

  # Step 3: replay with rotating DISJOINT pointers -> fast graph replay succeeds!
  run_two_branch(0x51000000, 0x61000000)
  assert len(graph_launches) == 1 and len(eager_launches) == 0

  # Step 4: replay with OVERLAPPING pointers (b2 aliases b1!) -> MUST abort stale concurrent graph and run eagerly!
  run_two_branch(0x51000000, 0x51000000)
  assert len(graph_launches) == 0
  assert len(eager_launches) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_cuda_graph_over_512_nodes_and_arena_live_overlap_guard():
  """Verify >512-node CUDA Graph replay does not falsely set has_dag_parallel or abort,
  and verify the runtime arena live-overlap guard falls back to pool allocation instead of aliasing."""
  from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc

  class Buf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_void_p),
      ("nbytes", ctypes.c_int64),
      ("refcount", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class Ctx2(ctypes.Structure):
    _fields_ = [("b0", ctypes.c_void_p), ("b1", ctypes.c_void_p)]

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

  rt = NativeCudaRuntime(init_driver=False)
  lib = rt.lib
  dispatch = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(
    rt.dispatch_address
  )

  next_dptr = [0x10000000]
  next_h = [1000]
  dag_nodes: list[tuple[int, tuple[int, ...]]] = []
  eager_launches: list[tuple[int, int]] = []
  graph_launches: list[int] = []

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
  DTOH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
  G_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_ADD_K_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t,
    ctypes.POINTER(KernelNodeParams),
  )
  G_ADD_M_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
  )
  G_INST_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64)
  G_EXEC_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_LAUNCH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
  G_SET_K_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(KernelNodeParams))
  G_SET_M_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
  FB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)

  @LAUNCH_T
  def mock_launch(_fn, _gx, _gy, _gz, _bx, _by, _bz, _smem, _stream, kparams, _extra):
    kp = ctypes.cast(kparams, ctypes.POINTER(ctypes.c_void_p))
    d0 = ctypes.c_uint64.from_address(kp[4]).value
    d1 = ctypes.c_uint64.from_address(kp[5]).value
    eager_launches.append((d0, d1))
    return 0

  @ALLOC_T
  def mock_alloc(out_p, nbytes):
    dptr = next_dptr[0]
    next_dptr[0] += ((nbytes + 0xFFFF) // 0x10000) * 0x10000 + 0x10000
    out_p[0] = dptr
    return 0

  @FREE_T
  def mock_free(_d):
    return 0

  @MEMSET_T
  def mock_memset(*_a):
    return 0

  @HTOD_T
  def mock_htod(*_a):
    return 0

  @DTOH_T
  def mock_dtoh(*_a):
    return 0

  @SYNC_T
  def mock_sync(_s):
    return 0

  @G_CREATE_T
  def mock_g_create(out_g, _fl):
    h = next_h[0]
    next_h[0] += 1
    out_g[0] = h
    return 0

  @G_DESTROY_T
  def mock_g_destroy(_g):
    return 0

  @G_ADD_K_T
  def mock_g_add_k(out_n, _g, deps, ndeps, _params):
    h = next_h[0]
    next_h[0] += 1
    out_n[0] = h
    dep_list = tuple(int(deps[i]) for i in range(ndeps)) if deps and ndeps > 0 else ()
    dag_nodes.append((h, dep_list))
    return 0

  @G_ADD_M_T
  def mock_g_add_m(out_n, _g, _deps, _ndeps, _params, _ctx):
    h = next_h[0]
    next_h[0] += 1
    out_n[0] = h
    return 0

  @G_INST_T
  def mock_g_inst(out_e, _g, _fl):
    h = next_h[0]
    next_h[0] += 1
    out_e[0] = h
    return 0

  @G_EXEC_DESTROY_T
  def mock_g_exec_destroy(_e):
    return 0

  @G_LAUNCH_T
  def mock_g_launch(e, _s):
    graph_launches.append(int(e))
    return 0

  @G_SET_K_T
  def mock_g_set_k(*_a):
    return 0

  @G_SET_M_T
  def mock_g_set_m(*_a):
    return 0

  @FB_T
  def mock_fb(*_a):
    raise AssertionError("unexpected Python fallback")

  lib.parakeet_cu_init_custom(
    ctypes.cast(mock_launch, ctypes.c_void_p),
    ctypes.cast(mock_alloc, ctypes.c_void_p),
    ctypes.cast(mock_free, ctypes.c_void_p),
    ctypes.cast(mock_memset, ctypes.c_void_p),
    ctypes.cast(mock_htod, ctypes.c_void_p),
    ctypes.cast(mock_dtoh, ctypes.c_void_p),
    ctypes.cast(mock_sync, ctypes.c_void_p),
  )
  lib.parakeet_cu_init_graph_custom(
    ctypes.cast(mock_g_create, ctypes.c_void_p),
    ctypes.cast(mock_g_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_add_k, ctypes.c_void_p),
    ctypes.cast(mock_g_add_m, ctypes.c_void_p),
    ctypes.cast(mock_g_inst, ctypes.c_void_p),
    ctypes.cast(mock_g_exec_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_launch, ctypes.c_void_p),
    ctypes.cast(mock_g_set_k, ctypes.c_void_p),
    ctypes.cast(mock_g_set_m, ctypes.c_void_p),
  )

  descs = (ParakeetCuKDesc * 1)()
  descs[0].cu_fn = 0x7700
  descs[0].is_map = 1
  descs[0].block_threads = 256
  descs[0].n_bufs = 2
  descs[0].buf_offsets[0] = Ctx2.b0.offset
  descs[0].buf_offsets[1] = Ctx2.b1.offset
  descs[0].buf_written[0] = 0
  descs[0].buf_written[1] = 1

  # --- Part 1: 520 sequential kernels in one CUDA Graph segment ---
  host_a = (ctypes.c_uint8 * 256)()
  host_b = (ctypes.c_uint8 * 256)()

  def run_520_seq(dptr_a: int, dptr_b: int, *, parallel_prefix: bool = False):
    dag_nodes.clear()
    eager_launches.clear()
    graph_launches.clear()
    key = 0x5200000000000002 if parallel_prefix else 0x5200000000000001
    lib.parakeet_cu_begin_call(
      0x520, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 1, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(key, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_a), dptr_a, 256, 0, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_b), dptr_b, 256, 1, 0)
    ba = Buf(ctypes.addressof(host_a), 256, 1, 0)
    bb = Buf(ctypes.addressof(host_b), 256, 1, 0)

    if parallel_prefix:
      # Two independent writes to distinct pinned buffers so has_dag_parallel == 1
      host_c = (ctypes.c_uint8 * 256)()
      lib.parakeet_cu_add_pinned(ctypes.addressof(host_c), dptr_b + 0x10000, 256, 2, 0)
      bc = Buf(ctypes.addressof(host_c), 256, 1, 0)
      c0 = Ctx2(ctypes.addressof(ba), ctypes.addressof(bb))
      c1 = Ctx2(ctypes.addressof(ba), ctypes.addressof(bc))
      assert dispatch(0, ctypes.addressof(c0), 256, 1) == 0
      assert dispatch(0, ctypes.addressof(c1), 256, 1) == 0
      start = 2
    else:
      start = 0

    for step in range(start, 520):
      src, dst = (ba, bb) if (step % 2 == 0) else (bb, ba)
      ctx = Ctx2(ctypes.addressof(src), ctypes.addressof(dst))
      assert dispatch(0, ctypes.addressof(ctx), 256, 1) == 0

    n_pin = 3 if parallel_prefix else 2
    out_dirty = (ctypes.c_int32 * n_pin)()
    out_inval = (ctypes.c_int32 * n_pin)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, n_pin, out_stats, ctypes.byref(out_err_n), out_err_k)
    return list(out_stats)

  # Pure 520 sequential kernels:
  run_520_seq(0x40000000, 0x41000000)  # Step 1: warm
  run_520_seq(0x40000000, 0x41000000)  # Step 2: capture
  assert len(dag_nodes) == 520
  assert len(graph_launches) == 1 and len(eager_launches) == 0
  # Step 3: replay with rotated device pointers — MUST NOT abort!
  run_520_seq(0x42000000, 0x43000000)
  assert len(graph_launches) == 1 and len(eager_launches) == 0

  # 520 kernels with a 2-way parallel prefix (has_dag_parallel == 1) + barrier >= 512:
  run_520_seq(0x50000000, 0x51000000, parallel_prefix=True)  # Step 1: warm
  run_520_seq(0x50000000, 0x51000000, parallel_prefix=True)  # Step 2: capture
  assert len(dag_nodes) == 520 and len(graph_launches) == 1
  run_520_seq(0x52000000, 0x53000000, parallel_prefix=True)  # Step 3: replay succeeds!
  assert len(graph_launches) == 1 and len(eager_launches) == 0

  # --- Part 2: Runtime live-overlap guard on arena-packed PARAKEET_DEV_ONLY slots ---
  PARAKEET_SYNTH_BASE = 0xD000000000000000
  PARAKEET_DEV_ONLY = 16
  host_mid = (ctypes.c_uint8 * 256)()

  def run_arena_overlap(keep_slot0_live: bool):
    eager_launches.clear()
    lib.parakeet_cu_begin_call(
      0xA8E, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 1, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(0xA8E0000000000001, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_a), 0x60000000, 256, 0, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_mid), 0x61000000, 256, 1, 0)
    ba = Buf(ctypes.addressof(host_a), 256, 1, 0)
    bmid = Buf(ctypes.addressof(host_mid), 256, 1, 0)
    s0_addr = PARAKEET_SYNTH_BASE | (0 << 24) | 1
    s1_addr = PARAKEET_SYNTH_BASE | (1 << 24) | 2
    b0 = Buf(s0_addr, 256, 1, PARAKEET_DEV_ONLY | 2)
    b1 = Buf(s1_addr, 256, 1, PARAKEET_DEV_ONLY | 2)

    c0 = Ctx2(ctypes.addressof(ba), ctypes.addressof(b0))
    assert dispatch(0, ctypes.addressof(c0), 256, 1) == 0
    cmid = Ctx2(ctypes.addressof(b0), ctypes.addressof(bmid))
    assert dispatch(0, ctypes.addressof(cmid), 256, 1) == 0
    if not keep_slot0_live:
      # Dependent chain (ba -> b0 -> bmid -> b1) with slot 0 forgotten -> Step 1 packs both at offset 0
      assert dispatch(-2, s0_addr, 0, 0) == 0
    c1 = Ctx2(ctypes.addressof(b0) if keep_slot0_live else ctypes.addressof(bmid), ctypes.addressof(b1))
    assert dispatch(0, ctypes.addressof(c1), 256, 1) == 0
    if keep_slot0_live:
      assert dispatch(-2, s0_addr, 0, 0) == 0
    assert dispatch(-2, s1_addr, 0, 0) == 0

    out_dirty = (ctypes.c_int32 * 2)()
    out_inval = (ctypes.c_int32 * 2)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, 2, out_stats, ctypes.byref(out_err_n), out_err_k)

  # Step 1: dependent slot 0 -> bmid -> slot 1 with disjoint lifetimes -> packed at same arena offset 0
  run_arena_overlap(keep_slot0_live=False)
  # Step 2: slot 0 stays live while slot 1 is allocated -> live-overlap guard MUST prevent aliasing!
  run_arena_overlap(keep_slot0_live=True)
  # Because graph aborted on live overlap, eager_launches ran kernel 0, kernel 1, and kernel 2:
  assert len(eager_launches) == 3
  d_slot0 = eager_launches[0][1]
  d_read_slot0, d_slot1 = eager_launches[2]
  assert d_read_slot0 == d_slot0
  assert d_slot1 != d_slot0, f"slot 1 aliased live slot 0 at {hex(d_slot0)}!"


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator test requires POSIX")
def test_cuda_graph_safe_control_scalar_keys_and_mem_dep_rejection(tmp_path):
  """Verify Issue #239 control-scalar graph cache keys and memory-dependent rejection:
  1. Runtime scalar If-branch (flag) & ForRange bound (n_steps) stay graph_safe=True,
     record ONLY the control-affecting scalar slots (not arithmetic-only scalars like scale),
     produce distinct call_keys when control scalars change, and share the same call_key
     when non-control scalars change (both regular @jit and .bind() BoundPins).
  2. Truly memory-dependent control flow (if x[0] > 0:) and While loops remain graph_safe=False.
  3. nanoGPT functional loss & value_and_grad have graph_safe=True.
  """
  code = """
import numpy as np
import parakeet as par
from parakeet.backends.cuda import CudaDevice
import examples.nanogpt_functional as ngf

@par.jit(backend="cuda")
def branched(x, flag):
  if flag:
    t = x * np.float32(2.0) + np.float32(1.0)
    y = t * t
  else:
    t = x - np.float32(3.0)
    y = t + np.float32(5.0)
  return y + x

@par.jit(backend="c")
def branched_cpu(x, flag):
  if flag:
    t = x * np.float32(2.0) + np.float32(1.0)
    y = t * t
  else:
    t = x - np.float32(3.0)
    y = t + np.float32(5.0)
  return y + x

@par.jit(backend="cuda")
def stepped(x, n_steps, scale):
  y = x
  for _ in range(n_steps):
    y = y * scale + np.float32(0.25)
  return y

@par.jit(backend="c")
def stepped_cpu(x, n_steps, scale):
  y = x
  for _ in range(n_steps):
    y = y * scale + np.float32(0.25)
  return y

@par.jit(backend="cuda")
def mem_branched(x):
  if x[0] > np.float32(0.0):
    t = x * np.float32(2.0) + np.float32(1.0)
    y = t * t
  else:
    t = x - np.float32(3.0)
    y = t + np.float32(5.0)
  return y + x

@par.jit(backend="c")
def mem_branched_cpu(x):
  if x[0] > np.float32(0.0):
    t = x * np.float32(2.0) + np.float32(1.0)
    y = t * t
  else:
    t = x - np.float32(3.0)
    y = t + np.float32(5.0)
  return y + x

@par.jit(backend="cuda")
def while_looped(x, limit):
  y = x
  i = 0
  while i < limit:
    y = y + np.float32(1.0)
    i = i + 1
  return y

rng = np.random.default_rng(42)
x = rng.standard_normal(4096).astype(np.float32)
dev = CudaDevice.get()

# 1. Runtime scalar If-branch: graph_safe=True with flag keyed in ctrl_ia_slots
r_true_g = branched(x, True)
k_true1 = dev._last_call_key
r_false_g = branched(x, False)
k_false = dev._last_call_key
r_true2_g = branched(x, True)
k_true2 = dev._last_call_key

spec_b = branched.specializations[0]
assert spec_b.module.graph_safe is True, "scalar-flag if-branch should stay graph_safe with ctrl_ia_slots"
assert len(spec_b.module.ctrl_ia_slots) == 1 and spec_b.module.ctrl_fa_slots == ()
assert k_true1 != k_false, "different flag values must map to distinct graph call_keys"
assert k_true1 == k_true2, "identical flag values must hit the same graph call_key"
np.testing.assert_allclose(np.asarray(r_true_g), np.asarray(branched_cpu(x, True)), rtol=1e-5, atol=1e-5)
np.testing.assert_allclose(np.asarray(r_false_g), np.asarray(branched_cpu(x, False)), rtol=1e-5, atol=1e-5)
np.testing.assert_allclose(np.asarray(r_true2_g), np.asarray(branched_cpu(x, True)), rtol=1e-5, atol=1e-5)

# 2. Runtime scalar ForRange bound + non-control float scalar
s2a = stepped(x, 2, np.float32(1.5))
k_s2a = dev._last_call_key
s2b = stepped(x, 2, np.float32(0.75))
k_s2b = dev._last_call_key
s4 = stepped(x, 4, np.float32(1.5))
k_s4 = dev._last_call_key

spec_s = stepped.specializations[0]
assert spec_s.module.graph_safe is True
assert len(spec_s.module.ctrl_ia_slots) == 1 and spec_s.module.ctrl_fa_slots == ()
assert k_s2a == k_s2b, "changing non-control scalar (scale) must reuse the exact same call_key"
assert k_s2a != k_s4, "changing ForRange bound (n_steps) must produce a distinct call_key"
np.testing.assert_allclose(np.asarray(s2a), np.asarray(stepped_cpu(x, 2, np.float32(1.5))), rtol=1e-5, atol=1e-5)
np.testing.assert_allclose(np.asarray(s2b), np.asarray(stepped_cpu(x, 2, np.float32(0.75))), rtol=1e-5, atol=1e-5)
np.testing.assert_allclose(np.asarray(s4), np.asarray(stepped_cpu(x, 4, np.float32(1.5))), rtol=1e-5, atol=1e-5)

# 3. BoundPins (jit.bind): varying control scalar vs varying non-control scalar
bound_flag = branched.bind(x, True, varying=("flag",))
bf_t1 = bound_flag(True)
kb_t1 = dev._last_call_key
bf_f = bound_flag(False)
kb_f = dev._last_call_key
bf_t2 = bound_flag(True)
kb_t2 = dev._last_call_key
assert kb_t1 != kb_f and kb_t1 == kb_t2
np.testing.assert_allclose(np.asarray(bf_t1), np.asarray(branched_cpu(x, True)), rtol=1e-5, atol=1e-5)
np.testing.assert_allclose(np.asarray(bf_f), np.asarray(branched_cpu(x, False)), rtol=1e-5, atol=1e-5)
np.testing.assert_allclose(np.asarray(bf_t2), np.asarray(branched_cpu(x, True)), rtol=1e-5, atol=1e-5)

bound_scale = stepped.bind(x, 2, np.float32(1.5), varying=("scale",))
bound_scale(np.float32(1.5))
kbs_1 = dev._last_call_key
bound_scale(np.float32(0.5))
kbs_2 = dev._last_call_key
assert kbs_1 == kbs_2, "BoundPins with varying non-control scalar must keep identical call_key"

# 4. Truly memory-dependent If-branch and While loop MUST stay graph_safe=False
x_pos = x.copy()
x_pos[0] = np.float32(1.0)
x_neg = x.copy()
x_neg[0] = np.float32(-1.0)
np.testing.assert_allclose(np.asarray(mem_branched(x_pos)), np.asarray(mem_branched_cpu(x_pos)), rtol=1e-5, atol=1e-5)
np.testing.assert_allclose(np.asarray(mem_branched(x_neg)), np.asarray(mem_branched_cpu(x_neg)), rtol=1e-5, atol=1e-5)
assert mem_branched.specializations[0].module.graph_safe is False, "memory-dependent if-branch must NOT be graph_safe"
assert while_looped.specialize(x, 3).module.graph_safe is False, "while loop with dev effects must NOT be graph_safe"

# 5. nanoGPT functional loss & value_and_grad must have graph_safe=True
params = ngf.init_params(32, 32, 32, 2, rng)
tokens = rng.integers(0, 32, size=(4, 32), dtype=np.int64)
targets = rng.integers(0, 32, size=(4, 32), dtype=np.int64)
idx = np.arange(32)
mask = idx[:, None] >= idx[None, :]
with par.options(backend="cuda", tensor_cores=True, device_threshold=1):
  assert par.jit(ngf.loss, backend="cuda").specialize(params, tokens, targets, mask).module.graph_safe is True
  @par.jit(backend="cuda")
  def ngf_vg(p, tok, tgt, msk):
    return ngf.loss_and_grad(p, tok, tgt, msk)
  assert ngf_vg.specialize(params, tokens, targets, mask).module.graph_safe is True

print("BRANCH_OK")
"""
  script = tmp_path / "sim_branch.py"
  script.write_text(code)
  env = os.environ.copy()
  env.setdefault("PARAKEET_CUDA_SIMULATE", "1")
  proc = subprocess.run(
    [sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=180, check=False
  )
  assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
  assert "BRANCH_OK" in proc.stdout


@pytest.mark.skipif(os.name != "posix", reason="the CUDA simulator requires a POSIX C++ toolchain")
def test_dense_gemm_bias_epilogue_plans(tmp_path):
  """Verify attach_low_precision_gemm matches x @ w.T + b for fp16/bf16/fp32 and rejects row/nonlinear epilogues."""
  script = tmp_path / "check_gemm_bias_plans.py"
  script.write_text(
    """
import numpy as np
import parakeet as par
from parakeet.backends.dense_layout import attach_low_precision_gemm
from parakeet.backends.device import KernelPlan
from parakeet.ndtypes import BFloat16, BufType, Float32
from parakeet.syntax import ir
from parakeet.syntax.ops import I

@par.jit(backend="cuda")
def linear_bias(x, w, b):
  return x @ w.T + b

@par.jit(backend="cuda")
def linear_bias_rev(x, w, b):
  return b + x @ w.T

@par.jit(backend="cuda")
def linear_f32_acc_bias(x, w, b):
  return (x.astype(np.float32) @ w.T.astype(np.float32) + b.astype(np.float32)).astype(np.float16)

@par.jit(backend="cuda")
def linear_batched_bias(x, w, b):
  return x @ w + b

@par.jit(backend="cuda")
def linear_nonlinear(x, w, b):
  return np.tanh(x @ w.T + b)

def get_tiled_meta(spec):
  metas = [k.device.extra["tiled"] for k in spec.module.kernels if k.device and k.device.extra.get("tiled")]
  assert len(metas) == 1, metas
  return metas[0]

with par.options(device_threshold=1, blas=True, tensor_cores=True):
  for dt_name, dt in (("float16", np.float16), ("float32", np.float32)):
    x = np.ones((32, 64), dtype=dt)
    w = np.ones((48, 64), dtype=dt)
    b = np.ones((48,), dtype=dt)

    m1 = get_tiled_meta(linear_bias.specialize(x, w, b))
    assert m1.get("dense_gemm") is not None and m1.get("gemm_storage") == dt_name
    assert m1.get("gemm_bias") is not None
    bias_buf, (bias_off, bias_stride) = m1["gemm_bias"]
    assert bias_buf >= 0 and bias_stride == ("c", 1)

    m2 = get_tiled_meta(linear_bias_rev.specialize(x, w, b))
    assert m2.get("dense_gemm") is not None and m2.get("gemm_bias") is not None and m2.get("gemm_storage") == dt_name

    # Row-broadcast (M, 1) bias MUST be rejected (not column-broadcast N)
    m_row = get_tiled_meta(linear_bias.specialize(x, w, np.ones((32, 1), dtype=dt)))
    assert "dense_gemm" not in m_row and "gemm_bias" not in m_row

    # Nonlinear epilogue MUST be rejected
    m_nl = get_tiled_meta(linear_nonlinear.specialize(x, w, b))
    assert "dense_gemm" not in m_nl and "gemm_bias" not in m_nl

  # Float32-accumulated bias cast to float16
  xh = np.ones((32, 64), dtype=np.float16)
  wh = np.ones((48, 64), dtype=np.float16)
  bh = np.ones((48,), dtype=np.float16)
  m_acc = get_tiled_meta(linear_f32_acc_bias.specialize(xh, wh, bh))
  assert m_acc.get("dense_gemm") is not None and m_acc.get("gemm_bias") is not None and m_acc.get("gemm_storage") == "float16"

  # 3D batched fp16 GEMM + 1D column bias
  m_bat = get_tiled_meta(
    linear_batched_bias.specialize(np.ones((4, 32, 64), np.float16), np.ones((4, 64, 48), np.float16), bh)
  )
  assert m_bat.get("dense_gemm") is not None and m_bat.get("gemm_bias") is not None and m_bat.get("gemm_storage") == "float16"

  # Optional full ml_dtypes.bfloat16 specialization when available
  try:
    import ml_dtypes
    bf = ml_dtypes.bfloat16
    m_bf = get_tiled_meta(
      linear_bias.specialize(np.ones((32, 64), bf), np.ones((48, 64), bf), np.ones((48,), bf))
    )
    assert m_bf.get("dense_gemm") is not None and m_bf.get("gemm_bias") is not None and m_bf.get("gemm_storage") == "bfloat16"
  except ImportError:
    pass

# Always verify BFloat16 attach_low_precision_gemm directly on a BFloat16 SharedTilePlan IR
m_v, n_v, k_v = ir.Var("m", I), ir.Var("n", I), ir.Var("k", I)
a_buf = ir.Var("a", BufType(BFloat16))
b_buf = ir.Var("b", BufType(BFloat16))
bias_buf = ir.Var("bias", BufType(BFloat16))
out_buf = ir.Var("out", BufType(BFloat16))
i_v, j_v = ir.Var("i", I), ir.Var("j", I)
si, sk1, sj, sk2 = ir.Var("si", I), ir.Var("sk1", I), ir.Var("sj", I), ir.Var("sk2", I)
sh_a, sh_b = ir.Var("sh_a", BufType(Float32)), ir.Var("sh_b", BufType(Float32))
sv_a, sv_b = ir.Var("sv_a", Float32), ir.Var("sv_b", Float32)
r_v = ir.Var("r", I)
acc_a, acc_b, acc_res = ir.Var("acc", Float32), ir.Var("val", Float32), ir.Var("res", Float32)
scope = ir.Scope("bf16")
fold = ir.Fold(
  result=acc_res,
  value=ir.Prim("mul", (sv_a, sv_b), Float32),
  a=acc_a,
  b=acc_b,
  combine=[],
  combined=ir.Prim("add", (acc_a, acc_b), Float32),
  init=ir.Const(0.0, Float32),
  op="add",
)
red = ir.IndexReduce(shape=(k_v,), index=(r_v,), body=[], folds=[fold], scope=scope, home=scope)
st_row = ir.TileStage(
  buf=sh_a,
  shape=(m_v, k_v),
  index=(si, sk1),
  body=[],
  value=ir.Cast(ir.Load(a_buf, ir.Prim("add", (ir.Prim("mul", (si, k_v), I), sk1), I)), Float32),
  scope=scope,
)
st_col = ir.TileStage(
  buf=sh_b,
  shape=(n_v, k_v),
  index=(sj, sk2),
  body=[],
  value=ir.Cast(ir.Load(b_buf, ir.Prim("add", (ir.Prim("mul", (sj, k_v), I), sk2), I)), Float32),
  scope=scope,
)
store_bf16 = ir.Store(
  out_buf,
  ir.Prim("add", (ir.Prim("mul", (i_v, n_v), I), j_v), I),
  ir.Prim("add", (ir.Cast(acc_res, BFloat16), ir.Load(bias_buf, j_v)), BFloat16),
)
plan = ir.SharedTilePlan(
  shape=(m_v, n_v),
  index=(i_v, j_v),
  before=[],
  reduce=red,
  after=[store_bf16],
  stages=[st_row, st_col],
  stage_sides=("row", "col"),
  stage_vars=(sv_a, sv_b),
  mixed_body=[],
  mixed_folds=[fold],
  has_mixed_loads=False,
)
loop = ir.ParLoop(
  total=ir.Const(1, I),
  nchunks=ir.Const(1, I),
  chunk=ir.Var("c", I),
  start=ir.Var("s", I),
  stop=ir.Var("e", I),
  body=[],
  scope=scope,
  shared_tile=plan,
)
kp = KernelPlan(loop=loop, source="", scalars=[m_v, n_v, k_v], bufs=[a_buf, b_buf, bias_buf, out_buf], errors=[], written={out_buf.uid}, extra={"tiled": {}})
attach_low_precision_gemm(kp)
tm = kp.extra["tiled"]
assert tm["gemm_storage"] == "bfloat16"
assert tm["dense_gemm"][0] == [0, 1, 3]
assert tm["gemm_bias"] == (2, (("c", 0), ("c", 1)))
print("gemm-bias-plans-ok")
"""
  )
  env = dict(os.environ, PARAKEET_CUDA_SIMULATE="1")
  proc = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=False)
  assert proc.returncode == 0 and "gemm-bias-plans-ok" in proc.stdout, proc.stdout + proc.stderr


@pytest.mark.skipif(os.name != "posix", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_native_cuda_rt_lt_bias_dispatch(tmp_path):
  """Verify parakeet_dense_gemm passes the validated 16-byte-aligned bias pointer into parakeet_lt_gemm_cb."""
  script = tmp_path / "check_native_lt_bias.py"
  script.write_text(
    """
import ctypes
from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc

class Buf(ctypes.Structure):
  _fields_ = [("data", ctypes.c_void_p), ("nbytes", ctypes.c_int64), ("refcount", ctypes.c_int64), ("flags", ctypes.c_int64)]

class Ctx(ctypes.Structure):
  _fields_ = [
    ("b0", ctypes.c_void_p),
    ("b1", ctypes.c_void_p),
    ("b2", ctypes.c_void_p),
    ("b3", ctypes.c_void_p),
    ("boff", ctypes.c_int64),
    ("bstride", ctypes.c_int64),
  ]

rt = NativeCudaRuntime(init_driver=False)
lib = rt.lib
if rt.lt is not None:
  # Real cuBLASLt already registered in this process; skip mock hook
  print("lt-bias-dispatch-ok")
  raise SystemExit(0)

MEM_ALLOC = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
MEM_FREE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64)
H2D = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
D2H = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
MEMSET = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p)
LAUNCH = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p)
SYNC = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p)
FB = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)
LT_CREATE = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_size_t)
LT_DESTROY = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
LT_GEMM = ctypes.CFUNCTYPE(
  ctypes.c_int,
  ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
  ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
  ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
  ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
)

next_ptr = [0x80000000]
launches = []
lt_calls = []

def _alloc(out, sz):
  out[0] = next_ptr[0]
  next_ptr[0] += ((sz + 4095) // 4096) * 4096
  return 0

def _launch(fn, gx, gy, gz, bx, by, bz, sm, stream, params, extra):
  launches.append(fn)
  return 0

def _lt_gemm(state, stream, ws, ws_bytes, m, n, k, ta, tb, a, lda, b, ldb, c, ldc, storage, batch, sa, sb, sc, bias, res):
  lt_calls.append((m, n, k, ta, tb, storage, batch, bias, res))
  return 1

cb_alloc = MEM_ALLOC(_alloc)
cb_free = MEM_FREE(lambda p: 0)
cb_h2d = H2D(lambda d, h, n, s: 0)
cb_d2h = D2H(lambda h, d, n, s: 0)
cb_ms = MEMSET(lambda d, v, n, s: 0)
cb_launch = LAUNCH(_launch)
cb_sync = SYNC(lambda s: 0)
cb_fb = FB(lambda k, c, t, nc: 0)
cb_lt_create = LT_CREATE(lambda ws: 0xDEADBEEF)
cb_lt_destroy = LT_DESTROY(lambda st: None)
cb_lt_gemm = LT_GEMM(_lt_gemm)

assert lib.parakeet_cu_init_custom(
  ctypes.cast(cb_launch, ctypes.c_void_p),
  ctypes.cast(cb_alloc, ctypes.c_void_p),
  ctypes.cast(cb_free, ctypes.c_void_p),
  ctypes.cast(cb_ms, ctypes.c_void_p),
  ctypes.cast(cb_h2d, ctypes.c_void_p),
  ctypes.cast(cb_d2h, ctypes.c_void_p),
  ctypes.cast(cb_sync, ctypes.c_void_p),
) == 0
lib.parakeet_cu_set_lt.argtypes = [ctypes.c_void_p] * 3
lib.parakeet_cu_set_lt.restype = None
lib.parakeet_cu_set_lt(
  ctypes.cast(cb_lt_create, ctypes.c_void_p),
  ctypes.cast(cb_lt_destroy, ctypes.c_void_p),
  ctypes.cast(cb_lt_gemm, ctypes.c_void_p),
)
dispatch = lib.parakeet_cu_dispatch
dispatch.argtypes = [ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
dispatch.restype = ctypes.c_int32

M, N, K = 32, 48, 64
descs = (ParakeetCuKDesc * 1)()
kd = descs[0]
kd.cu_fn = 0x1234
kd.is_tiled = 1
kd.block_threads = 128
kd.bm = 64
kd.bn = 64
kd.n_dims = 2
kd.dim_is_var[0], kd.dim_val[0] = 0, M
kd.dim_is_var[1], kd.dim_val[1] = 0, N
kd.split_k_dim_is_var, kd.split_k_dim_val = 0, K
kd.n_bufs = 4
kd.buf_offsets[0] = Ctx.b0.offset
kd.buf_offsets[1] = Ctx.b1.offset
kd.buf_offsets[2] = Ctx.b2.offset
kd.buf_offsets[3] = Ctx.b3.offset
kd.buf_written[3] = 1
kd.dense_gemm = 3  # bfloat16 (2 bytes)
kd.gemm_bufs[0], kd.gemm_bufs[1], kd.gemm_bufs[2] = 0, 1, 3
# Layouts: A[M, K] row-major (off=0, rs=K, cs=1), B[K, N] col-major (off=0, rs=1, cs=K), C[M, N] row-major (off=0, rs=N, cs=1)
stride_slots = 9  # PARAKEET_MAX_DIMS + 1
kd.gemm_layout[0 * stride_slots + 1], kd.gemm_layout[0 * stride_slots + 2] = K, 1
kd.gemm_layout[1 * stride_slots + 1], kd.gemm_layout[1 * stride_slots + 2] = 1, K
kd.gemm_layout[2 * stride_slots + 1], kd.gemm_layout[2 * stride_slots + 2] = N, 1
kd.gemm_has_bias = 1
kd.gemm_bias_buf = 2
kd.gemm_bias_dynamic[0] = 1
kd.gemm_bias_layout[0] = 1
kd.gemm_bias_factors[0][0] = Ctx.boff.offset
kd.gemm_bias_dynamic[1] = 1
kd.gemm_bias_layout[1] = 1
kd.gemm_bias_factors[1][0] = Ctx.bstride.offset

host_a = (ctypes.c_uint8 * (M * K * 2))()
host_b = (ctypes.c_uint8 * (N * K * 2))()
host_bias = (ctypes.c_uint8 * ((N + 16) * 2))()
host_c = (ctypes.c_uint8 * (M * N * 2))()
ba = Buf(ctypes.addressof(host_a), len(host_a), 1, 0)
bb = Buf(ctypes.addressof(host_b), len(host_b), 1, 0)
bbias = Buf(ctypes.addressof(host_bias), len(host_bias), 1, 0)
bc = Buf(ctypes.addressof(host_c), len(host_c), 1, 0)

def run_once(boff, bstride):
  launches.clear()
  lt_calls.clear()
  lib.parakeet_cu_begin_call(0x5000, 80, ctypes.cast(cb_fb, ctypes.c_void_p), ctypes.addressof(descs), 1, 0x100, 0x200, 0x300, 0x400, 16)
  lib.parakeet_cu_add_pinned(ctypes.addressof(host_a), 0x10000000, len(host_a), 0, 0)
  lib.parakeet_cu_add_pinned(ctypes.addressof(host_b), 0x20000000, len(host_b), 1, 0)
  lib.parakeet_cu_add_pinned(ctypes.addressof(host_bias), 0x30000000, len(host_bias), 2, 0)
  lib.parakeet_cu_add_pinned(ctypes.addressof(host_c), 0x40000000, len(host_c), 3, 0)
  ctx = Ctx(ctypes.addressof(ba), ctypes.addressof(bb), ctypes.addressof(bbias), ctypes.addressof(bc), boff, bstride)
  assert dispatch(0, ctypes.addressof(ctx), M * N, 1) == 0
  out_dirty = (ctypes.c_int32 * 4)()
  out_inval = (ctypes.c_int32 * 4)()
  out_stats = (ctypes.c_int64 * 7)()
  out_err_n = ctypes.c_int32(0)
  out_err_k = (ctypes.c_int32 * 16)()
  lib.parakeet_cu_end_call(out_dirty, out_inval, 4, out_stats, ctypes.byref(out_err_n), out_err_k)

# 1. Valid 16-byte aligned bias (boff=8 elements * 2 bytes = +16 bytes) -> hits parakeet_lt_gemm_cb with exact bias ptr!
run_once(8, 1)
assert len(lt_calls) == 1 and len(launches) == 0
assert lt_calls[0] == (N, M, K, 1, 0, 3, 1, 0x30000000 + 16, None)

# 2. Unaligned bias (boff=1 element * 2 bytes = +2 bytes) -> falls back to kernel launch!
run_once(1, 1)
assert len(lt_calls) == 0 and len(launches) == 1

# 3. Strided bias (bstride=2 != 1) -> falls back to kernel launch!
run_once(0, 2)
assert len(lt_calls) == 0 and len(launches) == 1

# 4. float32_exact (dense_gemm = 4): itemsize MUST be 4 bytes and storage=4 passed to parakeet_lt_gemm_cb!
kd.dense_gemm = 4
host_a4 = (ctypes.c_uint8 * (M * K * 4))()
host_b4 = (ctypes.c_uint8 * (N * K * 4))()
host_bias4 = (ctypes.c_uint8 * ((N + 16) * 4))()
host_c4 = (ctypes.c_uint8 * (M * N * 4))()
ba4 = Buf(ctypes.addressof(host_a4), len(host_a4), 1, 0)
bb4 = Buf(ctypes.addressof(host_b4), len(host_b4), 1, 0)
bbias4 = Buf(ctypes.addressof(host_bias4), len(host_bias4), 1, 0)
bc4 = Buf(ctypes.addressof(host_c4), len(host_c4), 1, 0)

def run_once_f32_exact(boff, bstride):
  launches.clear()
  lt_calls.clear()
  lib.parakeet_cu_begin_call(0x5000, 80, ctypes.cast(cb_fb, ctypes.c_void_p), ctypes.addressof(descs), 1, 0x100, 0x200, 0x300, 0x400, 16)
  lib.parakeet_cu_add_pinned(ctypes.addressof(host_a4), 0x10000000, len(host_a4), 0, 0)
  lib.parakeet_cu_add_pinned(ctypes.addressof(host_b4), 0x20000000, len(host_b4), 1, 0)
  lib.parakeet_cu_add_pinned(ctypes.addressof(host_bias4), 0x30000000, len(host_bias4), 2, 0)
  lib.parakeet_cu_add_pinned(ctypes.addressof(host_c4), 0x40000000, len(host_c4), 3, 0)
  ctx = Ctx(ctypes.addressof(ba4), ctypes.addressof(bb4), ctypes.addressof(bbias4), ctypes.addressof(bc4), boff, bstride)
  assert dispatch(0, ctypes.addressof(ctx), M * N, 1) == 0
  out_dirty = (ctypes.c_int32 * 4)()
  out_inval = (ctypes.c_int32 * 4)()
  out_stats = (ctypes.c_int64 * 7)()
  out_err_n = ctypes.c_int32(0)
  out_err_k = (ctypes.c_int32 * 16)()
  lib.parakeet_cu_end_call(out_dirty, out_inval, 4, out_stats, ctypes.byref(out_err_n), out_err_k)

# boff=4 elements * 4 bytes = +16 bytes (16-byte aligned!) -> hits parakeet_lt_gemm_cb with storage=4!
run_once_f32_exact(4, 1)
assert len(lt_calls) == 1 and len(launches) == 0
assert lt_calls[0] == (N, M, K, 1, 0, 4, 1, 0x30000000 + 16, None)

# 5. Residual add (gemm_has_res=1): passes res_ptr into parakeet_lt_gemm_cb alongside bias!
kd.gemm_has_res = 1
kd.gemm_res_buf = 3  # alias C=D or separate residual buffer
kd.gemm_res_dynamic = 0
kd.gemm_res_off = 0
run_once_f32_exact(4, 1)
assert len(lt_calls) == 1 and len(launches) == 0
assert lt_calls[0] == (N, M, K, 1, 0, 4, 1, 0x30000000 + 16, 0x40000000)
kd.gemm_has_res = 0

# boff=1 element * 4 bytes = +4 bytes (unaligned!) -> falls back to exact CUDA kernel launch!
run_once_f32_exact(1, 1)
assert len(lt_calls) == 0 and len(launches) == 1

print("lt-bias-dispatch-ok")
"""
  )
  proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
  assert proc.returncode == 0 and "lt-bias-dispatch-ok" in proc.stdout, proc.stdout + proc.stderr


@pytest.mark.skipif(os.name != "posix", reason="the CUDA simulator requires a POSIX C++ toolchain")
def test_dense_gemm_fp32_exact_vs_tf32(tmp_path):
  """Verify Float32 GEMM+bias selects float32_exact (dense_gemm=4, CUBLAS_COMPUTE_32F) when tensor_cores=False
  and float32 (dense_gemm=1, CUBLAS_COMPUTE_32F_FAST_TF32) when tensor_cores=True."""
  from pathlib import Path

  # 1. Verify cublas_lt.c handles storage=4 with 4-byte itemsize, CUDA_R_32F, and exact CUBLAS_COMPUTE_32F
  lt_src = (Path(__file__).resolve().parents[1] / "parakeet" / "backends" / "cublas_lt.c").read_text()
  assert "(p->shape.storage == 1 || p->shape.storage == 4) ? sizeof(float) : sizeof(uint16_t)" in lt_src
  assert "(shape.storage == 1 || shape.storage == 4) ? CUDA_R_32F" in lt_src
  assert "shape.storage == 1 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F" in lt_src
  assert "CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK" in lt_src
  assert "CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE" in lt_src
  assert "pool->pref_f32" in lt_src
  assert "pool->pref_lowp" in lt_src
  assert "(shape.storage == 1 || shape.storage == 4) ? pool->pref_f32 : pool->pref_lowp" in lt_src
  assert "#define PARAKEET_LT_CANDIDATES 16" in lt_src

  # 2. Verify end-to-end CUDA planner + _build_native_descs for tensor_cores=False vs tensor_cores=True
  script = tmp_path / "check_fp32_exact_vs_tf32.py"
  script.write_text(
    """
import numpy as np
import parakeet as par
from parakeet.backends.cuda import _build_native_descs

@par.jit(backend="cuda")
def linear_bias(x, w, b):
  return x @ w.T + b

def get_meta_and_desc(spec):
  metas = [k.device.extra["tiled"] for k in spec.module.kernels if k.device and k.device.extra.get("tiled")]
  assert len(metas) == 1, metas
  # Populate dummy compiled handles so _build_native_descs populates the descriptor table.
  class _FakeFn:
    ptr = 0x1000
  for k in spec.module.kernels:
    if k.device is not None and k.device.compiled is None:
      k.device.compiled = _FakeFn()
      for v in k.device.extra.get("tiled", {}).get("variants", ()):
        if v.get("compiled") is None:
          v["compiled"] = _FakeFn()
  descs, n = _build_native_descs(spec)
  assert n == 1
  return metas[0], descs[0]

x = np.ones((32, 64), dtype=np.float32)
w = np.ones((48, 64), dtype=np.float32)
b = np.ones((48,), dtype=np.float32)

with par.options(device_threshold=1, blas=True, tensor_cores=False):
  m_exact, d_exact = get_meta_and_desc(linear_bias.specialize(x, w, b))
  assert m_exact.get("gemm_storage") == "float32_exact", m_exact
  assert d_exact.dense_gemm == 4, d_exact.dense_gemm
  assert d_exact.gemm_has_bias == 1

with par.options(device_threshold=1, blas=True, tensor_cores=True):
  m_tf32, d_tf32 = get_meta_and_desc(linear_bias.specialize(x, w, b))
  assert m_tf32.get("gemm_storage") == "float32", m_tf32
  assert d_tf32.dense_gemm == 1, d_tf32.dense_gemm
  assert d_tf32.gemm_has_bias == 1

xh = np.ones((32, 64), dtype=np.float16)
wh = np.ones((48, 64), dtype=np.float16)
bh = np.ones((48,), dtype=np.float16)
with par.options(device_threshold=1, blas=True, tensor_cores=False):
  m_f16, d_f16 = get_meta_and_desc(linear_bias.specialize(xh, wh, bh))
  assert m_f16.get("gemm_storage") == "float16", m_f16
  assert d_f16.dense_gemm == 2, d_f16.dense_gemm

print("fp32-exact-vs-tf32-ok")
"""
  )
  env = dict(os.environ, PARAKEET_CUDA_SIMULATE="1")
  proc = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=False)
  assert proc.returncode == 0 and "fp32-exact-vs-tf32-ok" in proc.stdout, proc.stdout + proc.stderr


@pytest.mark.skipif(os.name != "posix", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_cuda_graph_dag_arena_packing_and_persistent_telemetry():
  """Verify Issue #225 CUDA Graph DAG fixes end-to-end in NativeCudaRuntime:
  1. 8 independent branches allocating PARAKEET_DEV_ONLY temporaries get DISJOINT arena offsets
     (no false aliasing on arena + 0), record dag_parallel_nodes >= 7 on Step 2, AND
     persist dag_parallel_nodes >= 7 on Step 3+ replays.
  2. A sequential chain of 4 dependent ops (t0 -> t1 -> t2 -> t3) STILL reuses arena
     memory (arena_bytes < sum(slot_bytes)) with zero extra VRAM.
  3. Medium kernels (< sm_count * 8) stay concurrent, saturated kernels (>= sm_count * 8)
     serialize, and a small independent kernel AFTER a saturated kernel is NOT falsely
     serialized by the previous node's saturation flag.
  """
  from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc

  class Buf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_uint64),
      ("nbytes", ctypes.c_int64),
      ("refcount", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class Ctx2(ctypes.Structure):
    _fields_ = [("b0", ctypes.c_void_p), ("b1", ctypes.c_void_p)]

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

  rt = NativeCudaRuntime(init_driver=False)
  lib = rt.lib
  dispatch = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(
    rt.dispatch_address
  )

  next_dptr = [0x10000000]
  next_h = [2000]
  dag_nodes: list[tuple[int, tuple[int, ...], int, int]] = []  # (handle, deps, d0, d1)
  eager_launches: list[tuple[int, int]] = []
  graph_launches: list[int] = []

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
  DTOH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
  G_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_ADD_K_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t,
    ctypes.POINTER(KernelNodeParams),
  )
  G_ADD_M_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
  )
  G_INST_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64)
  G_EXEC_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_LAUNCH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
  G_SET_K_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(KernelNodeParams))
  G_SET_M_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
  FB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)

  @LAUNCH_T
  def mock_launch(_fn, _gx, _gy, _gz, _bx, _by, _bz, _smem, _stream, kparams, _extra):
    kp = ctypes.cast(kparams, ctypes.POINTER(ctypes.c_void_p))
    d0 = ctypes.c_uint64.from_address(kp[4]).value
    d1 = ctypes.c_uint64.from_address(kp[5]).value
    eager_launches.append((d0, d1))
    return 0

  @ALLOC_T
  def mock_alloc(out_p, nbytes):
    dptr = next_dptr[0]
    next_dptr[0] += ((nbytes + 0xFFFF) // 0x10000) * 0x10000 + 0x10000
    out_p[0] = dptr
    return 0

  @FREE_T
  def mock_free(_d):
    return 0

  @MEMSET_T
  def mock_memset(*_a):
    return 0

  @HTOD_T
  def mock_htod(*_a):
    return 0

  @DTOH_T
  def mock_dtoh(*_a):
    return 0

  @SYNC_T
  def mock_sync(_s):
    return 0

  @G_CREATE_T
  def mock_g_create(out_g, _fl):
    h = next_h[0]
    next_h[0] += 1
    out_g[0] = h
    return 0

  @G_DESTROY_T
  def mock_g_destroy(_g):
    return 0

  @G_ADD_K_T
  def mock_g_add_k(out_n, _g, deps, ndeps, params):
    h = next_h[0]
    next_h[0] += 1
    out_n[0] = h
    dep_list = tuple(int(deps[i]) for i in range(ndeps)) if deps and ndeps > 0 else ()
    kp = params.contents.kernelParams
    d0 = ctypes.c_uint64.from_address(kp[4]).value
    d1 = ctypes.c_uint64.from_address(kp[5]).value
    dag_nodes.append((h, dep_list, d0, d1))
    return 0

  @G_ADD_M_T
  def mock_g_add_m(out_n, _g, _deps, _ndeps, _params, _ctx):
    h = next_h[0]
    next_h[0] += 1
    out_n[0] = h
    return 0

  @G_INST_T
  def mock_g_inst(out_e, _g, _fl):
    h = next_h[0]
    next_h[0] += 1
    out_e[0] = h
    return 0

  @G_EXEC_DESTROY_T
  def mock_g_exec_destroy(_e):
    return 0

  @G_LAUNCH_T
  def mock_g_launch(e, _s):
    graph_launches.append(int(e))
    return 0

  @G_SET_K_T
  def mock_g_set_k(*_a):
    return 0

  @G_SET_M_T
  def mock_g_set_m(*_a):
    return 0

  @FB_T
  def mock_fb(*_a):
    raise AssertionError("unexpected Python fallback in #225 DAG arena test")

  lib.parakeet_cu_init_custom(
    ctypes.cast(mock_launch, ctypes.c_void_p),
    ctypes.cast(mock_alloc, ctypes.c_void_p),
    ctypes.cast(mock_free, ctypes.c_void_p),
    ctypes.cast(mock_memset, ctypes.c_void_p),
    ctypes.cast(mock_htod, ctypes.c_void_p),
    ctypes.cast(mock_dtoh, ctypes.c_void_p),
    ctypes.cast(mock_sync, ctypes.c_void_p),
  )
  lib.parakeet_cu_init_graph_custom(
    ctypes.cast(mock_g_create, ctypes.c_void_p),
    ctypes.cast(mock_g_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_add_k, ctypes.c_void_p),
    ctypes.cast(mock_g_add_m, ctypes.c_void_p),
    ctypes.cast(mock_g_inst, ctypes.c_void_p),
    ctypes.cast(mock_g_exec_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_launch, ctypes.c_void_p),
    ctypes.cast(mock_g_set_k, ctypes.c_void_p),
    ctypes.cast(mock_g_set_m, ctypes.c_void_p),
  )

  descs = (ParakeetCuKDesc * 2)()
  for idx in range(2):
    d = descs[idx]
    d.cu_fn = 0xB000 + idx * 0x10
    d.is_map = 1
    d.block_threads = 256
    d.n_scalars = 0
    d.n_bufs = 2
    d.buf_offsets[0] = Ctx2.b0.offset
    d.buf_offsets[1] = Ctx2.b1.offset
    d.buf_written[0] = 0
    d.buf_written[1] = 1

  PARAKEET_SYNTH_BASE = 0xD000000000000000
  PARAKEET_DEV_ONLY = 16
  SLOT_BYTES = 8192

  # --- Part 1: 8 independent branches allocating PARAKEET_DEV_ONLY temporaries ---
  host_in = (ctypes.c_uint8 * SLOT_BYTES)()
  host_outs = [(ctypes.c_uint8 * SLOT_BYTES)() for _ in range(8)]

  def run_8_branches(step_val: int, out_base: int):
    dag_nodes.clear()
    eager_launches.clear()
    graph_launches.clear()
    lib.parakeet_cu_begin_call(
      0x2251, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 2, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(0x2250000000000001, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_in), 0x40000000, SLOT_BYTES, 0, 0)
    for b in range(8):
      lib.parakeet_cu_add_pinned(ctypes.addressof(host_outs[b]), out_base + b * 0x10000, SLOT_BYTES, b + 1, 0)

    b_in = Buf(ctypes.addressof(host_in), SLOT_BYTES, 1, 0)
    b_outs = [Buf(ctypes.addressof(host_outs[b]), SLOT_BYTES, 1, 0) for b in range(8)]

    for b in range(8):
      t_addr = PARAKEET_SYNTH_BASE | (b << 24) | step_val
      b_t = Buf(t_addr, SLOT_BYTES, 1, PARAKEET_DEV_ONLY | 32 | 2)
      c0 = Ctx2(ctypes.addressof(b_in), ctypes.addressof(b_t))
      assert dispatch(0, ctypes.addressof(c0), 2048, 8) == 0
      c1 = Ctx2(ctypes.addressof(b_t), ctypes.addressof(b_outs[b]))
      assert dispatch(1, ctypes.addressof(c1), 2048, 8) == 0
      # Forget temp immediately after each branch (sequential host liveness is disjoint!)
      assert dispatch(-2, t_addr, 0, 0) == 0

    out_dirty = (ctypes.c_int32 * 9)()
    out_inval = (ctypes.c_int32 * 9)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, 9, out_stats, ctypes.byref(out_err_n), out_err_k)
    return int(lib.parakeet_cu_dag_parallel_nodes()), int(lib.parakeet_cu_arena_plan_bytes())

  # Step 1: warms & packs DAG-aware arena (8 independent slots -> disjoint offsets!)
  par_s1, arena_bytes_8 = run_8_branches(1, 0x50000000)
  assert par_s1 == 0
  assert arena_bytes_8 == 8 * SLOT_BYTES

  # Step 2: captures parallel DAG graph with 8 disjoint arena slots!
  par_s2, _ = run_8_branches(2, 0x50000000)
  assert len(dag_nodes) == 16
  assert len(graph_launches) == 1 and len(eager_launches) == 0
  temp_dptrs = [dag_nodes[2 * b][3] for b in range(8)]
  assert len(set(temp_dptrs)) == 8, f"expected 8 disjoint arena offsets, got {[hex(p) for p in temp_dptrs]}"
  for b in range(8):
    h0, d0, _, t_ptr_w = dag_nodes[2 * b]
    _, d1, t_ptr_r, _ = dag_nodes[2 * b + 1]
    assert d0 == (), f"branch {b} root op unexpectedly serialized on {d0}"
    assert d1 == (h0,), f"branch {b} consumer op had unexpected deps {d1}"
    assert t_ptr_w == t_ptr_r
  assert par_s2 >= 7

  # Step 3 & Step 4: graph replays MUST persist dag_parallel_nodes >= 7!
  par_s3, _ = run_8_branches(3, 0x50000000)
  assert len(graph_launches) == 1 and len(eager_launches) == 0
  assert par_s3 == par_s2 and par_s3 >= 7

  par_s4, _ = run_8_branches(4, 0x60000000)  # rotated pinned output pointers
  assert len(graph_launches) == 1 and len(eager_launches) == 0
  assert par_s4 == par_s2 and par_s4 >= 7

  # --- Part 2: Sequential chain of 4 dependent ops (t0 -> t1 -> t2 -> t3) reuses arena ---
  host_seq_out = (ctypes.c_uint8 * SLOT_BYTES)()

  def run_4_seq(step_val: int):
    dag_nodes.clear()
    eager_launches.clear()
    graph_launches.clear()
    lib.parakeet_cu_begin_call(
      0x2252, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 2, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(0x2250000000000002, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_in), 0x40000000, SLOT_BYTES, 0, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_seq_out), 0x70000000, SLOT_BYTES, 1, 0)

    b_in = Buf(ctypes.addressof(host_in), SLOT_BYTES, 1, 0)
    b_out = Buf(ctypes.addressof(host_seq_out), SLOT_BYTES, 1, 0)
    temps = [
      Buf(PARAKEET_SYNTH_BASE | (s << 24) | step_val, SLOT_BYTES, 1, PARAKEET_DEV_ONLY | 32 | 2) for s in range(4)
    ]

    # in -> t0 -> t1 -> t2 -> t3 -> out (each temp forgotten right after its consumer)
    c0 = Ctx2(ctypes.addressof(b_in), ctypes.addressof(temps[0]))
    assert dispatch(0, ctypes.addressof(c0), 2048, 8) == 0
    for s in range(3):
      c = Ctx2(ctypes.addressof(temps[s]), ctypes.addressof(temps[s + 1]))
      assert dispatch(0, ctypes.addressof(c), 2048, 8) == 0
      assert dispatch(-2, temps[s].data, 0, 0) == 0
    clast = Ctx2(ctypes.addressof(temps[3]), ctypes.addressof(b_out))
    assert dispatch(1, ctypes.addressof(clast), 2048, 8) == 0
    assert dispatch(-2, temps[3].data, 0, 0) == 0

    out_dirty = (ctypes.c_int32 * 2)()
    out_inval = (ctypes.c_int32 * 2)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, 2, out_stats, ctypes.byref(out_err_n), out_err_k)
    return int(lib.parakeet_cu_dag_parallel_nodes()), int(lib.parakeet_cu_arena_plan_bytes())

  _, arena_bytes_seq = run_4_seq(1)
  assert arena_bytes_seq < 4 * SLOT_BYTES, f"expected arena reuse (< {4 * SLOT_BYTES}), got {arena_bytes_seq}"
  assert arena_bytes_seq == 2 * SLOT_BYTES  # exact ping-pong reuse!

  par_seq_s2, _ = run_4_seq(2)
  assert len(dag_nodes) == 5
  assert par_seq_s2 == 0
  # Verify t2 reused t0's exact address and t3 reused t1's exact address
  assert dag_nodes[2][3] == dag_nodes[0][3]
  assert dag_nodes[3][3] == dag_nodes[1][3]
  par_seq_s3, _ = run_4_seq(3)
  assert par_seq_s3 == 0 and len(graph_launches) == 1

  # --- Part 3: sm_count * 8 saturation threshold & non-blocking post-saturation node ---
  def run_sat_check():
    dag_nodes.clear()
    eager_launches.clear()
    graph_launches.clear()
    lib.parakeet_cu_begin_call(
      0x2253, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 2, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(0x2250000000000003, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_in), 0x40000000, SLOT_BYTES, 0, 0)
    for b in range(4):
      lib.parakeet_cu_add_pinned(ctypes.addressof(host_outs[b]), 0x80000000 + b * 0x10000, SLOT_BYTES, b + 1, 0)

    b_in = Buf(ctypes.addressof(host_in), SLOT_BYTES, 1, 0)
    b_outs = [Buf(ctypes.addressof(host_outs[b]), SLOT_BYTES, 1, 0) for b in range(4)]

    # 0 & 1: medium 540-block kernels (108 * 5 < 108 * 8 = 864) -> MUST stay concurrent!
    c0 = Ctx2(ctypes.addressof(b_in), ctypes.addressof(b_outs[0]))
    assert dispatch(0, ctypes.addressof(c0), 540 * 256, 540) == 0
    c1 = Ctx2(ctypes.addressof(b_in), ctypes.addressof(b_outs[1]))
    assert dispatch(0, ctypes.addressof(c1), 540 * 256, 540) == 0
    # 2: truly saturated 977-block kernel (>= 864) -> full frontier barrier on {0, 1}
    c2 = Ctx2(ctypes.addressof(b_in), ctypes.addressof(b_outs[2]))
    assert dispatch(0, ctypes.addressof(c2), 977 * 256, 977) == 0
    # 3: small independent kernel AFTER saturated node 2 -> MUST NOT depend on node 2!
    c3 = Ctx2(ctypes.addressof(b_in), ctypes.addressof(b_outs[3]))
    assert dispatch(0, ctypes.addressof(c3), 1024, 4) == 0

    out_dirty = (ctypes.c_int32 * 5)()
    out_inval = (ctypes.c_int32 * 5)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, 5, out_stats, ctypes.byref(out_err_n), out_err_k)
    return int(lib.parakeet_cu_dag_parallel_nodes())

  run_sat_check()  # Step 1: warm
  par_sat_s2 = run_sat_check()  # Step 2: capture
  assert len(dag_nodes) == 4
  (h0, d0, _, _), (h1, d1, _, _), (h2, d2, _, _), (_, d3, _, _) = dag_nodes
  assert d0 == ()
  assert d1 == ()  # 540 blocks < 864 -> runs concurrently with node 0!
  assert set(d2) == {h0, h1}  # 977 blocks >= 864 -> full frontier barrier!
  assert d3 == ()  # small independent node after saturated node 2 is NOT blocked by h2!
  assert par_sat_s2 == 2
  par_sat_s3 = run_sat_check()  # Step 3: replay preserves count
  assert par_sat_s3 == 2 and len(graph_launches) == 1


@pytest.mark.skipif(os.name != "posix", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_cuda_graph_dag_transitive_reduction():
  """Verify Issue #239 transitive reduction in parakeet_cu_compute_graph_deps:
  1. A 190-node sequential wavefront chain on the same buffer emits 189 total edges
     (1 direct dep per node) instead of 190 * 189 / 2 = 17,955 redundant edges.
  2. A parallel 8-branch + join + 5-step sequential tail emits exact minimal edges:
     0 deps for each parallel branch, 8 deps for the join, and 1 dep per tail step.
  """
  from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc

  class Buf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_uint64),
      ("nbytes", ctypes.c_int64),
      ("refcount", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class Ctx1(ctypes.Structure):
    _fields_ = [("b0", ctypes.c_void_p)]

  class Ctx2(ctypes.Structure):
    _fields_ = [("b0", ctypes.c_void_p), ("b1", ctypes.c_void_p)]

  class Ctx9(ctypes.Structure):
    _fields_ = [(f"b{i}", ctypes.c_void_p) for i in range(9)]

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

  rt = NativeCudaRuntime(init_driver=False)
  lib = rt.lib
  dispatch = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(
    rt.dispatch_address
  )

  next_dptr = [0x10000000]
  next_h = [3000]
  dag_nodes: list[tuple[int, tuple[int, ...]]] = []
  eager_launches: list[int] = []
  graph_launches: list[int] = []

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
  DTOH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
  G_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_ADD_K_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t,
    ctypes.POINTER(KernelNodeParams),
  )
  G_ADD_M_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
  )
  G_INST_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64)
  G_EXEC_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_LAUNCH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
  G_SET_K_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(KernelNodeParams))
  G_SET_M_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
  FB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)

  @LAUNCH_T
  def mock_launch(fn, *_a):
    eager_launches.append(int(fn))
    return 0

  @ALLOC_T
  def mock_alloc(out_p, nbytes):
    dptr = next_dptr[0]
    next_dptr[0] += ((nbytes + 0xFFFF) // 0x10000) * 0x10000 + 0x10000
    out_p[0] = dptr
    return 0

  @FREE_T
  def mock_free(_d):
    return 0

  @MEMSET_T
  def mock_memset(*_a):
    return 0

  @HTOD_T
  def mock_htod(*_a):
    return 0

  @DTOH_T
  def mock_dtoh(*_a):
    return 0

  @SYNC_T
  def mock_sync(_s):
    return 0

  @G_CREATE_T
  def mock_g_create(out_g, _fl):
    h = next_h[0]
    next_h[0] += 1
    out_g[0] = h
    return 0

  @G_DESTROY_T
  def mock_g_destroy(_g):
    return 0

  @G_ADD_K_T
  def mock_g_add_k(out_n, _g, deps, ndeps, _params):
    h = next_h[0]
    next_h[0] += 1
    out_n[0] = h
    dep_list = tuple(int(deps[i]) for i in range(ndeps)) if deps and ndeps > 0 else ()
    dag_nodes.append((h, dep_list))
    return 0

  @G_ADD_M_T
  def mock_g_add_m(out_n, _g, _deps, _ndeps, _params, _ctx):
    h = next_h[0]
    next_h[0] += 1
    out_n[0] = h
    return 0

  @G_INST_T
  def mock_g_inst(out_e, _g, _fl):
    h = next_h[0]
    next_h[0] += 1
    out_e[0] = h
    return 0

  @G_EXEC_DESTROY_T
  def mock_g_exec_destroy(_e):
    return 0

  @G_LAUNCH_T
  def mock_g_launch(e, _s):
    graph_launches.append(int(e))
    return 0

  @G_SET_K_T
  def mock_g_set_k(*_a):
    return 0

  @G_SET_M_T
  def mock_g_set_m(*_a):
    return 0

  @FB_T
  def mock_fb(*_a):
    raise AssertionError("unexpected Python fallback in transitive reduction test")

  lib.parakeet_cu_init_custom(
    ctypes.cast(mock_launch, ctypes.c_void_p),
    ctypes.cast(mock_alloc, ctypes.c_void_p),
    ctypes.cast(mock_free, ctypes.c_void_p),
    ctypes.cast(mock_memset, ctypes.c_void_p),
    ctypes.cast(mock_htod, ctypes.c_void_p),
    ctypes.cast(mock_dtoh, ctypes.c_void_p),
    ctypes.cast(mock_sync, ctypes.c_void_p),
  )
  lib.parakeet_cu_init_graph_custom(
    ctypes.cast(mock_g_create, ctypes.c_void_p),
    ctypes.cast(mock_g_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_add_k, ctypes.c_void_p),
    ctypes.cast(mock_g_add_m, ctypes.c_void_p),
    ctypes.cast(mock_g_inst, ctypes.c_void_p),
    ctypes.cast(mock_g_exec_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_launch, ctypes.c_void_p),
    ctypes.cast(mock_g_set_k, ctypes.c_void_p),
    ctypes.cast(mock_g_set_m, ctypes.c_void_p),
  )

  # desc 0: in-place read/write single buffer (wavefront stencil step)
  # desc 1: branch (read X -> write Y_i)
  # desc 2: 8-way join (read Y_0..Y_7 -> write Z)
  descs = (ParakeetCuKDesc * 3)()
  descs[0].cu_fn = 0xC000
  descs[0].is_map = 1
  descs[0].block_threads = 256
  descs[0].n_bufs = 1
  descs[0].buf_offsets[0] = Ctx1.b0.offset
  descs[0].buf_written[0] = 1

  descs[1].cu_fn = 0xC010
  descs[1].is_map = 1
  descs[1].block_threads = 256
  descs[1].n_bufs = 2
  descs[1].buf_offsets[0] = Ctx2.b0.offset
  descs[1].buf_offsets[1] = Ctx2.b1.offset
  descs[1].buf_written[0] = 0
  descs[1].buf_written[1] = 1

  descs[2].cu_fn = 0xC020
  descs[2].is_map = 1
  descs[2].block_threads = 256
  descs[2].n_bufs = 9
  for i in range(9):
    descs[2].buf_offsets[i] = getattr(Ctx9, f"b{i}").offset
    descs[2].buf_written[i] = 1 if i == 8 else 0

  # --- Part 1: 190-step wavefront chain on one buffer -> 189 edges (1 dep per node) ---
  host_wf = (ctypes.c_uint8 * 4096)()

  def run_wavefront_190():
    dag_nodes.clear()
    eager_launches.clear()
    graph_launches.clear()
    lib.parakeet_cu_begin_call(
      0x2391, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 3, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(0x2390000000000001, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_wf), 0x40000000, 4096, 0, 0)
    bwf = Buf(ctypes.addressof(host_wf), 4096, 1, 0)
    c = Ctx1(ctypes.addressof(bwf))
    for _ in range(190):
      assert dispatch(0, ctypes.addressof(c), 1024, 4) == 0
    out_dirty = (ctypes.c_int32 * 1)()
    out_inval = (ctypes.c_int32 * 1)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, 1, out_stats, ctypes.byref(out_err_n), out_err_k)

  run_wavefront_190()  # Step 1: warm
  run_wavefront_190()  # Step 2: capture
  assert len(dag_nodes) == 190
  assert dag_nodes[0][1] == ()
  for i in range(1, 190):
    assert dag_nodes[i][1] == (dag_nodes[i - 1][0],), f"node {i} had redundant deps {dag_nodes[i][1]}"
  total_edges = sum(len(deps) for _, deps in dag_nodes)
  assert total_edges == 189, f"expected 189 minimal chain edges, got {total_edges}"
  assert len(graph_launches) == 1 and len(eager_launches) == 0

  run_wavefront_190()  # Step 3: replay
  assert len(graph_launches) == 1 and len(eager_launches) == 0

  # --- Part 2: Parallel 8-branch + join + 5-step sequential tail ---
  host_x = (ctypes.c_uint8 * 4096)()
  host_ys = [(ctypes.c_uint8 * 4096)() for _ in range(8)]
  host_z = (ctypes.c_uint8 * 4096)()

  def run_diamond_8():
    dag_nodes.clear()
    eager_launches.clear()
    graph_launches.clear()
    lib.parakeet_cu_begin_call(
      0x2392, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 3, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(0x2390000000000002, 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_x), 0x50000000, 4096, 0, 0)
    for b in range(8):
      lib.parakeet_cu_add_pinned(ctypes.addressof(host_ys[b]), 0x51000000 + b * 0x10000, 4096, b + 1, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(host_z), 0x52000000, 4096, 9, 0)

    bx = Buf(ctypes.addressof(host_x), 4096, 1, 0)
    bys = [Buf(ctypes.addressof(hy), 4096, 1, 0) for hy in host_ys]
    bz = Buf(ctypes.addressof(host_z), 4096, 1, 0)

    for by in bys:
      cb = Ctx2(ctypes.addressof(bx), ctypes.addressof(by))
      assert dispatch(1, ctypes.addressof(cb), 1024, 4) == 0
    cj = Ctx9(*[ctypes.addressof(by) for by in bys], ctypes.addressof(bz))
    assert dispatch(2, ctypes.addressof(cj), 1024, 4) == 0
    cz = Ctx1(ctypes.addressof(bz))
    for _ in range(5):
      assert dispatch(0, ctypes.addressof(cz), 1024, 4) == 0

    out_dirty = (ctypes.c_int32 * 10)()
    out_inval = (ctypes.c_int32 * 10)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, 10, out_stats, ctypes.byref(out_err_n), out_err_k)

  run_diamond_8()  # Step 1: warm
  run_diamond_8()  # Step 2: capture
  assert len(dag_nodes) == 14
  for b in range(8):
    assert dag_nodes[b][1] == (), f"branch {b} should have 0 deps, got {dag_nodes[b][1]}"
  branch_handles = {dag_nodes[b][0] for b in range(8)}
  join_h, join_deps = dag_nodes[8]
  assert len(join_deps) == 8 and set(join_deps) == branch_handles
  for t in range(9, 14):
    assert dag_nodes[t][1] == (dag_nodes[t - 1][0],), f"tail node {t} had redundant deps {dag_nodes[t][1]}"
  assert sum(len(deps) for _, deps in dag_nodes) == 8 + 5
  assert len(graph_launches) == 1 and len(eager_launches) == 0


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulation and NativeCudaRuntime require POSIX")
def test_phase1_dense_and_multi_gemm_coverage_and_simt_split_k(monkeypatch):
  """Verify Phase 1 cuBLASLt coverage (pure FP32 exact, 3D divmod residual+bias, SSA AD backward,
  split-N QKV, split-K summed dX) AND lock-free Split-K on compiled FP32 SIMT kernels."""
  import parakeet as par

  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(7)
  x = rng.normal(0, 0.1, (4, 16, 32)).astype(np.float32)
  w = rng.normal(0, 0.1, (32, 32)).astype(np.float32)
  wq = rng.normal(0, 0.1, (32, 32)).astype(np.float32)
  wk = rng.normal(0, 0.1, (32, 32)).astype(np.float32)
  wv = rng.normal(0, 0.1, (32, 32)).astype(np.float32)
  b = rng.normal(0, 0.1, (32,)).astype(np.float32)
  a2 = rng.normal(0, 0.1, (64, 32)).astype(np.float32)

  @par.jit(backend="cuda")
  def pure_mm(a, m):
    return a @ m

  @par.jit(backend="cuda")
  def res_bias_3d(h, m, bias):
    return h + (h @ m + bias)

  @par.jit(backend="cuda")
  def qkv_proj(a, m1, m2, m3):
    return a @ m1, a @ m2, a @ m3

  @par.jit(backend="cuda")
  def bwd_loss(a, m1, m2, g):
    return np.sum(((a @ m1) @ m2) * g)

  vg = par.value_and_grad(bwd_loss, argnum=(0, 1, 2))

  @par.jit(backend="cuda")
  def run_vg(a, m1, m2, g):
    return vg(a, m1, m2, g)

  with par.options(backend="cuda", device_threshold=1, verify=False, tensor_cores=False):
    # 1. Pure FP32 attaches dense_gemm (float32_exact) AND SIMT Split-K!
    spec_p = pure_mm.specialize(a2, w)
    metas_p = [k.device.extra.get("tiled", {}) for k in spec_p.module.kernels if k.device]
    assert any(
      m.get("dense_gemm") is not None and m.get("gemm_storage") == "float32_exact" and m.get("simt_split_k") is not None
      for m in metas_p
    ), metas_p

    # 2. 3D residual + bias attaches dense_gemm + gemm_res + gemm_bias!
    spec_rb = res_bias_3d.specialize(x, w, b)
    metas_rb = [k.device.extra.get("tiled", {}) for k in spec_rb.module.kernels if k.device]
    assert any(
      m.get("dense_gemm") is not None and m.get("gemm_res") is not None and m.get("gemm_bias") is not None
      for m in metas_rb
    ), metas_rb

    # 3. Split-N QKV attaches multi_gemm ('split_n', 3 branches)!
    spec_qkv = qkv_proj.specialize(a2, wq, wk, wv)
    metas_qkv = [k.device.extra.get("tiled", {}) for k in spec_qkv.module.kernels if k.device]
    assert any(
      m.get("multi_gemm") is not None and m["multi_gemm"][0] == "split_n" and len(m["multi_gemm"][1]) == 3
      for m in metas_qkv
    ), metas_qkv

    # 4. SSA AD backward dX and dW attach dense_gemm in FP32 exact!
    spec_vg = run_vg.specialize(a2, w, wq, a2)
    metas_vg = [k.device.extra.get("tiled", {}) for k in spec_vg.module.kernels if k.device]
    dg_cnt = sum(1 for m in metas_vg if m.get("dense_gemm") is not None and m.get("gemm_storage") == "float32_exact")
    assert dg_cnt >= 2, f"expected fwd + bwd dense_gemm, got {dg_cnt}: {metas_vg}"
    val_o, (ga, gm1, gm2) = run_vg(a2, w, wq, a2)
    np.testing.assert_allclose(val_o, np.sum(((a2 @ w) @ wq) * a2), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gm2, (a2 @ w).T @ a2, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gm1, a2.T @ (a2 @ wq.T), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(ga, (a2 @ wq.T) @ w.T, rtol=1e-4, atol=1e-4)

    # Verify numerical parity on simulated CUDA (runs compiled SIMT Split-K fallback path!)
    np.testing.assert_allclose(pure_mm(a2, w), a2 @ w, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(res_bias_3d(x, w, b), x + (x @ w + b), rtol=1e-4, atol=1e-4)
    q_o, k_o, v_o = qkv_proj(a2, wq, wk, wv)
    np.testing.assert_allclose(q_o, a2 @ wq, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(k_o, a2 @ wk, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(v_o, a2 @ wv, rtol=1e-4, atol=1e-4)


_PHASE2_MOCK_REFS: list = []


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_phase2_monolithic_cuda_graph_cublaslt_child_nodes_and_ping_pong():
  """Verify Phase 2 monolithic CUDA Graph capture of cuBLASLt calls via
  cuStreamBeginCapture -> cuGraphAddChildGraphNode:
  1. Two cuBLASLt GEMMs + 1 disjoint custom kernel capture into ONE monolithic
     graph (graph_launches == 1, zero segment splits).
  2. Shared lt_workspace automatically orders the two cuBLASLt child nodes
     (WAW) while the disjoint custom kernel executes concurrently (0 deps).
  3. Ping-pong rotating pointers (P_A <-> P_B, e.g. Adam training) promote to
     a 2-slot graph cache achieving ZERO child re-captures and ZERO param
     updates on steady-state alternating steps."""
  from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc

  rt = NativeCudaRuntime(init_driver=False)
  lib = rt.lib

  next_h = [5000]
  next_dptr = [0xC0000000]
  node_log: list[tuple[str, int, tuple[int, ...]]] = []
  capture_begins = [0]
  capture_ends = [0]
  child_set_params = [0]
  graph_launches: list[int] = []
  lt_gemm_streams: list[int] = []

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
  DTOH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)

  G_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
  G_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_ADD_K_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t,
    ctypes.c_void_p,
  )
  G_ADD_M_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
  )
  G_INST_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64)
  G_EXEC_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_LAUNCH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
  G_SET_K_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
  G_SET_M_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)

  S_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
  S_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  S_BEGIN_CAP_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32)
  S_END_CAP_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p))
  G_ADD_CHILD_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t,
    ctypes.c_void_p,
  )
  G_SET_CHILD_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)

  LT_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_size_t)
  LT_DESTROY_T = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
  LT_GEMM_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_void_p,
    ctypes.c_void_p,
  )
  FB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)

  @LAUNCH_T
  def mock_launch(*_a):
    return 0

  @ALLOC_T
  def mock_alloc(out_p, sz):
    out_p[0] = next_dptr[0]
    next_dptr[0] += max(int(sz), 4096) + 4096
    return 0

  @FREE_T
  def mock_free(_p):
    return 0

  @MEMSET_T
  def mock_memset(*_a):
    return 0

  @HTOD_T
  def mock_htod(*_a):
    return 0

  @DTOH_T
  def mock_dtoh(*_a):
    return 0

  @SYNC_T
  def mock_sync(_s):
    return 0

  @G_CREATE_T
  def mock_g_create(out_g, _f):
    next_h[0] += 1
    out_g[0] = next_h[0]
    return 0

  @G_DESTROY_T
  def mock_g_destroy(_g):
    return 0

  @G_ADD_K_T
  def mock_g_add_k(out_n, _g, deps_p, n_deps, _kp):
    next_h[0] += 1
    h = next_h[0]
    out_n[0] = h
    deps = tuple(int(deps_p[i]) for i in range(int(n_deps))) if n_deps else ()
    node_log.append(("kernel", h, deps))
    return 0

  @G_ADD_M_T
  def mock_g_add_m(out_n, _g, deps_p, n_deps, _mp, _ctx):
    next_h[0] += 1
    h = next_h[0]
    out_n[0] = h
    deps = tuple(int(deps_p[i]) for i in range(int(n_deps))) if n_deps else ()
    node_log.append(("memset", h, deps))
    return 0

  @G_INST_T
  def mock_g_inst(out_e, _g, _f):
    next_h[0] += 1
    out_e[0] = next_h[0]
    return 0

  @G_EXEC_DESTROY_T
  def mock_g_exec_destroy(_e):
    return 0

  @G_LAUNCH_T
  def mock_g_launch(e, _s):
    graph_launches.append(int(e))
    return 0

  @G_SET_K_T
  def mock_g_set_k(*_a):
    return 0

  @G_SET_M_T
  def mock_g_set_m(*_a):
    return 0

  @S_CREATE_T
  def mock_s_create(out_s, _flags):
    next_h[0] += 1
    out_s[0] = next_h[0]
    return 0

  @S_DESTROY_T
  def mock_s_destroy(_s):
    return 0

  @S_BEGIN_CAP_T
  def mock_s_begin_cap(_s, _mode):
    capture_begins[0] += 1
    return 0

  @S_END_CAP_T
  def mock_s_end_cap(_s, out_g):
    capture_ends[0] += 1
    next_h[0] += 1
    out_g[0] = next_h[0]
    return 0

  @G_ADD_CHILD_T
  def mock_g_add_child(out_n, _g, deps_p, n_deps, _cg):
    next_h[0] += 1
    h = next_h[0]
    out_n[0] = h
    deps = tuple(int(deps_p[i]) for i in range(int(n_deps))) if n_deps else ()
    node_log.append(("child", h, deps))
    return 0

  @G_SET_CHILD_T
  def mock_g_set_child(_e, _n, _cg):
    child_set_params[0] += 1
    return 0

  @LT_CREATE_T
  def mock_lt_create(_ws):
    return 0x7777

  @LT_DESTROY_T
  def mock_lt_destroy(_h):
    return None

  @LT_GEMM_T
  def mock_lt_gemm(_h, stream, *_rest):
    lt_gemm_streams.append(int(stream or 0))
    return 1

  @FB_T
  def mock_fb(*_a):
    return 0

  lib.parakeet_cu_init_custom(
    ctypes.cast(mock_launch, ctypes.c_void_p),
    ctypes.cast(mock_alloc, ctypes.c_void_p),
    ctypes.cast(mock_free, ctypes.c_void_p),
    ctypes.cast(mock_memset, ctypes.c_void_p),
    ctypes.cast(mock_htod, ctypes.c_void_p),
    ctypes.cast(mock_dtoh, ctypes.c_void_p),
    ctypes.cast(mock_sync, ctypes.c_void_p),
  )
  lib.parakeet_cu_init_graph_custom(
    ctypes.cast(mock_g_create, ctypes.c_void_p),
    ctypes.cast(mock_g_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_add_k, ctypes.c_void_p),
    ctypes.cast(mock_g_add_m, ctypes.c_void_p),
    ctypes.cast(mock_g_inst, ctypes.c_void_p),
    ctypes.cast(mock_g_exec_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_launch, ctypes.c_void_p),
    ctypes.cast(mock_g_set_k, ctypes.c_void_p),
    ctypes.cast(mock_g_set_m, ctypes.c_void_p),
  )
  _PHASE2_MOCK_REFS.extend(
    [
      mock_launch,
      mock_alloc,
      mock_free,
      mock_memset,
      mock_htod,
      mock_dtoh,
      mock_sync,
      mock_g_create,
      mock_g_destroy,
      mock_g_add_k,
      mock_g_add_m,
      mock_g_inst,
      mock_g_exec_destroy,
      mock_g_launch,
      mock_g_set_k,
      mock_g_set_m,
      mock_s_create,
      mock_s_destroy,
      mock_s_begin_cap,
      mock_s_end_cap,
      mock_g_add_child,
      mock_g_set_child,
      mock_lt_create,
      mock_lt_destroy,
      mock_lt_gemm,
      mock_fb,
    ]
  )
  lib.parakeet_cu_init_child_graph_custom(
    ctypes.cast(mock_s_create, ctypes.c_void_p),
    ctypes.cast(mock_s_destroy, ctypes.c_void_p),
    ctypes.cast(mock_s_begin_cap, ctypes.c_void_p),
    ctypes.cast(mock_s_end_cap, ctypes.c_void_p),
    ctypes.cast(mock_g_add_child, ctypes.c_void_p),
    ctypes.cast(mock_g_set_child, ctypes.c_void_p),
  )
  lib.parakeet_cu_set_lt_custom(
    ctypes.cast(mock_lt_create, ctypes.c_void_p),
    ctypes.cast(mock_lt_destroy, ctypes.c_void_p),
    ctypes.cast(mock_lt_gemm, ctypes.c_void_p),
  )

  class Buf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_void_p),
      ("nbytes", ctypes.c_int64),
      ("refcount", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class GemmCtx(ctypes.Structure):
    _fields_ = [("a", ctypes.POINTER(Buf)), ("b", ctypes.POINTER(Buf)), ("c", ctypes.POINTER(Buf))]

  class MapCtx(ctypes.Structure):
    _fields_ = [("x", ctypes.POINTER(Buf)), ("y", ctypes.POINTER(Buf))]

  # Kernel 0: dense FP32 GEMM (16x16x16), Kernel 1: disjoint elementwise map
  descs = (ParakeetCuKDesc * 2)()
  d0 = descs[0]
  d0.cu_fn = 0xCAFE01
  d0.is_tiled = 1
  d0.block_threads = 128
  d0.bm = 16
  d0.bn = 16
  d0.n_dims = 2
  d0.dim_val[0] = 16
  d0.dim_val[1] = 16
  d0.split_k_dim_val = 16
  d0.n_bufs = 3
  d0.buf_offsets[0] = GemmCtx.a.offset
  d0.buf_offsets[1] = GemmCtx.b.offset
  d0.buf_offsets[2] = GemmCtx.c.offset
  d0.buf_written[0] = 0
  d0.buf_written[1] = 0
  d0.buf_written[2] = 1
  d0.dense_gemm = 4  # float32_exact
  d0.gemm_bufs[0] = 0
  d0.gemm_bufs[1] = 1
  d0.gemm_bufs[2] = 2
  # Layout slots (rank=2 -> 3 slots per operand: offset, row_stride, col_stride)
  # Note slot index in C is (PARAKEET_MAX_DIMS + 1) * i + j where PARAKEET_MAX_DIMS = 8 -> stride 9
  for op_i in range(3):
    base = 9 * op_i
    d0.gemm_layout[base + 0] = 0
    d0.gemm_layout[base + 1] = 16
    d0.gemm_layout[base + 2] = 1

  d1 = descs[1]
  d1.cu_fn = 0xCAFE02
  d1.is_map = 1
  d1.block_threads = 128
  d1.n_bufs = 2
  d1.buf_offsets[0] = MapCtx.x.offset
  d1.buf_offsets[1] = MapCtx.y.offset
  d1.buf_written[0] = 0
  d1.buf_written[1] = 1

  # 5 pinned buffers (16*16*4 = 1024 bytes each, 16-byte aligned dptrs)
  hosts = [(ctypes.c_uint8 * 1024)() for _ in range(5)]

  def run_step(base_dptr: int):
    node_log.clear()
    graph_launches.clear()
    lt_gemm_streams.clear()
    capture_begins[0] = 0
    capture_ends[0] = 0
    child_set_params[0] = 0
    lib.parakeet_cu_begin_call(
      0xB200, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 2, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(0xB200000000000001, 1, 0)
    for i in range(5):
      lib.parakeet_cu_add_pinned(ctypes.addressof(hosts[i]), base_dptr + i * 0x10000, 1024, i, 0)
    bufs = [Buf(ctypes.addressof(hosts[i]), 1024, 1, 0) for i in range(5)]
    # Op 0: GEMM1 (buf0 @ buf1 -> buf2)
    c_g1 = GemmCtx(ctypes.pointer(bufs[0]), ctypes.pointer(bufs[1]), ctypes.pointer(bufs[2]))
    assert lib.parakeet_cu_dispatch(0, ctypes.byref(c_g1), 16 * 16, 1) == 0
    # Op 1: Disjoint Map (buf3 -> buf4) -- independent of GEMM1 & lt_workspace!
    c_m = MapCtx(ctypes.pointer(bufs[3]), ctypes.pointer(bufs[4]))
    assert lib.parakeet_cu_dispatch(1, ctypes.byref(c_m), 256, 1) == 0
    # Op 2: GEMM2 (buf0 @ buf1 -> buf2) -- shares lt_workspace & buf2 with GEMM1
    c_g2 = GemmCtx(ctypes.pointer(bufs[0]), ctypes.pointer(bufs[1]), ctypes.pointer(bufs[2]))
    assert lib.parakeet_cu_dispatch(0, ctypes.byref(c_g2), 16 * 16, 1) == 0

    out_dirty = (ctypes.c_int32 * 5)()
    out_inval = (ctypes.c_int32 * 5)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    p1 = (ctypes.c_int64 * 4)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, 5, out_stats, ctypes.byref(out_err_n), out_err_k)
    lib.parakeet_cu_get_phase1_stats(p1)
    return int(p1[1]), int(p1[2])  # (graph_launches, graph_param_updates)

  try:
    # Step 1: Arena recording (eager)
    gl1, pu1 = run_step(0x40000000)
    assert gl1 == 0 and len(lt_gemm_streams) == 2

    # Step 2 (P_A): Record monolithic CUDA graph (2 cuBLASLt child nodes + 1 concurrent kernel node -> 1 launch!)
    gl2, pu2 = run_step(0x40000000)
    assert gl2 == 1 and len(graph_launches) == 1
    assert capture_begins[0] == 2 and capture_ends[0] == 2
    assert [n[0] for n in node_log] == ["child", "kernel", "child"]
    h_g1, h_map, h_g2 = node_log[0][1], node_log[1][1], node_log[2][1]
    assert node_log[0][2] == ()
    assert node_log[1][2] == ()  # Disjoint kernel runs concurrently with GEMM1!
    assert node_log[2][2] == (h_g1,)  # GEMM2 depends on GEMM1 (WAW on buf2 & lt_workspace), NOT h_map!

    # Step 3 (P_B): First miss on P_B -> replays Graph A with in-place child param updates
    gl3, pu3 = run_step(0x50000000)
    assert gl3 == 1 and child_set_params[0] == 2 and pu3 == 3

    # Step 4 (P_A): Restores Graph A back to P_A via SetParams
    gl4, pu4 = run_step(0x40000000)
    assert gl4 == 1 and child_set_params[0] == 2 and pu4 == 3

    # Step 5 (P_B): Second sight of P_B -> promotes ping-pong Graph B!
    gl5, pu5 = run_step(0x50000000)
    assert gl5 == 1 and capture_begins[0] == 2 and child_set_params[0] == 0

    # Step 6 (P_A) & Step 7 (P_B): Steady-state ping-pong -> ZERO captures, ZERO updates, 1 launch!
    gl6, pu6 = run_step(0x40000000)
    assert gl6 == 1 and capture_begins[0] == 0 and child_set_params[0] == 0 and pu6 == 0
    gl7, pu7 = run_step(0x50000000)
    assert gl7 == 1 and capture_begins[0] == 0 and child_set_params[0] == 0 and pu7 == 0

    # Verify allocation-site-tagged FIFO bucket reuse locks escaped equal-sized outputs
    # into exact period-2 ping-pong even when freed in a riffle-shuffled order!
    def run_escaped_outputs_step(in_dptrs: list[int], call_k: int) -> tuple[list[int], list[tuple[int, int, int, int]]]:
      n_out = 4
      in_bufs = [Buf(0x200000 + i * 0x1000, 1024, 1, 0) for i in range(n_out)]
      out_bufs = [Buf(0x300000 + i * 0x1000, 1024, 1, 2) for i in range(n_out)]
      lib.parakeet_cu_begin_call(
        0x1111, 80, ctypes.cast(mock_fb, ctypes.c_void_p), descs, 2, 0x9001, 0x9002, 0x9003, 0x9004, 16
      )
      lib.parakeet_cu_begin_call_ex(call_k, 1, None)
      for i in range(n_out):
        lib.parakeet_cu_add_pinned(in_bufs[i].data, in_dptrs[i], 1024, i, 0)
      for i in range(n_out):
        mc = MapCtx(ctypes.pointer(in_bufs[i]), ctypes.pointer(out_bufs[i]))
        assert lib.parakeet_cu_dispatch(1, ctypes.byref(mc), 256, 1) == 0
      taken: list[int] = []
      free_recs: list[tuple[int, int, int, int]] = []
      for i in range(n_out):
        od = ctypes.c_uint64(0)
        oc = ctypes.c_int64(0)
        ody = ctypes.c_int32(0)
        octx = ctypes.c_void_p(0)
        ogen = ctypes.c_uint64(0)
        ok = lib.parakeet_cu_take_output(
          out_bufs[i].data,
          1024,
          ctypes.byref(od),
          ctypes.byref(oc),
          ctypes.byref(ody),
          ctypes.byref(octx),
          ctypes.byref(ogen),
        )
        assert ok == 1 and od.value != 0
        taken.append(int(od.value))
        free_recs.append((int(od.value), int(oc.value), int(octx.value or 0), int(ogen.value)))
      odirty = (ctypes.c_int32 * n_out)()
      oinval = (ctypes.c_int32 * n_out)()
      ostats = (ctypes.c_int64 * 7)()
      oerr_n = ctypes.c_int32(0)
      oerr_k = (ctypes.c_int32 * 16)()
      lib.parakeet_cu_end_call(odirty, oinval, n_out, ostats, ctypes.byref(oerr_n), oerr_k)
      return taken, free_recs

    seed_in = [0x60000000 + i * 0x10000 for i in range(4)]
    out1, rec1 = run_escaped_outputs_step(seed_in, 0xCAFE5678)
    out2, rec2 = run_escaped_outputs_step(out1, 0xCAFE5678)
    # Riffle-shuffle free order of step 1's outputs (2, 0, 3, 1)
    for idx in (2, 0, 3, 1):
      lib.parakeet_cu_pool_free_block(rec1[idx][0], rec1[idx][1], ctypes.c_void_p(rec1[idx][2]), rec1[idx][3])
    out3, _rec3 = run_escaped_outputs_step(out2, 0xCAFE5678)
    assert out3 == out1  # Exact slot-wise period-2 match despite riffle-shuffled frees!
    # Riffle-shuffle free order of step 2's outputs (3, 1, 2, 0)
    for idx in (3, 1, 2, 0):
      lib.parakeet_cu_pool_free_block(rec2[idx][0], rec2[idx][1], ctypes.c_void_p(rec2[idx][2]), rec2[idx][3])
    out4, _rec4 = run_escaped_outputs_step(out3, 0xCAFE5678)
    assert out4 == out2  # Exact period-2 ping-pong locked in!
  finally:
    lib.parakeet_cu_set_lt_custom(None, None, None)
    lib.parakeet_cu_init_child_graph_custom(None, None, None, None, None, None)


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_cuda_graph_adaptive_bypass_preserves_arena(monkeypatch):
  """Empirical A/B probe switches dynamic-update graphs to direct stream mode when faster,
  retains the pre-packed GPU scratch arena, keeps CUDA Graphs when graphs win, and honors
  PARAKEET_CUDA_GRAPHS=force / PARAKEET_CUDA_GRAPHS_AUTO=0."""
  import time

  from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc

  rt = NativeCudaRuntime(init_driver=False)
  lib = rt.lib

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
  MEMSET_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t, ctypes.c_void_p)
  HTOD_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
  DTOH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
  G_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_ADD_K_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t,
    ctypes.c_void_p,
  )
  G_ADD_M_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_void_p,
  )
  G_INST_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint64)
  G_EXEC_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_LAUNCH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
  G_SET_K_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
  G_SET_M_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
  FB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)

  delays = {"launch": 0.0, "g_launch": 0.0, "g_set_k": 0.0}
  next_dptr = [0x60000000]
  next_h = [0x9000]
  stream_launches = [0]
  graph_launches = [0]

  @LAUNCH_T
  def mock_launch(*_a):
    stream_launches[0] += 1
    if delays["launch"] > 0:
      time.sleep(delays["launch"])
    return 0

  @ALLOC_T
  def mock_alloc(out_p, sz):
    out_p[0] = next_dptr[0]
    next_dptr[0] += max(int(sz), 4096) + 4096
    return 0

  @FREE_T
  def mock_free(_p):
    return 0

  @MEMSET_T
  def mock_memset(*_a):
    return 0

  @HTOD_T
  def mock_htod(*_a):
    return 0

  @DTOH_T
  def mock_dtoh(*_a):
    return 0

  @SYNC_T
  def mock_sync(_s):
    return 0

  @G_CREATE_T
  def mock_g_create(out_g, _f):
    next_h[0] += 1
    out_g[0] = next_h[0]
    return 0

  @G_DESTROY_T
  def mock_g_destroy(_g):
    return 0

  @G_ADD_K_T
  def mock_g_add_k(out_n, *_a):
    next_h[0] += 1
    out_n[0] = next_h[0]
    return 0

  @G_ADD_M_T
  def mock_g_add_m(out_n, *_a):
    next_h[0] += 1
    out_n[0] = next_h[0]
    return 0

  @G_INST_T
  def mock_g_inst(out_e, *_a):
    next_h[0] += 1
    out_e[0] = next_h[0]
    return 0

  @G_EXEC_DESTROY_T
  def mock_g_exec_destroy(_e):
    return 0

  @G_LAUNCH_T
  def mock_g_launch(*_a):
    graph_launches[0] += 1
    if delays["g_launch"] > 0:
      time.sleep(delays["g_launch"])
    return 0

  @G_SET_K_T
  def mock_g_set_k(*_a):
    if delays["g_set_k"] > 0:
      time.sleep(delays["g_set_k"])
    return 0

  @G_SET_M_T
  def mock_g_set_m(*_a):
    return 0

  @FB_T
  def mock_fb(*_a):
    return 0

  lib.parakeet_cu_init_custom(
    ctypes.cast(mock_launch, ctypes.c_void_p),
    ctypes.cast(mock_alloc, ctypes.c_void_p),
    ctypes.cast(mock_free, ctypes.c_void_p),
    ctypes.cast(mock_memset, ctypes.c_void_p),
    ctypes.cast(mock_htod, ctypes.c_void_p),
    ctypes.cast(mock_dtoh, ctypes.c_void_p),
    ctypes.cast(mock_sync, ctypes.c_void_p),
  )
  lib.parakeet_cu_init_graph_custom(
    ctypes.cast(mock_g_create, ctypes.c_void_p),
    ctypes.cast(mock_g_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_add_k, ctypes.c_void_p),
    ctypes.cast(mock_g_add_m, ctypes.c_void_p),
    ctypes.cast(mock_g_inst, ctypes.c_void_p),
    ctypes.cast(mock_g_exec_destroy, ctypes.c_void_p),
    ctypes.cast(mock_g_launch, ctypes.c_void_p),
    ctypes.cast(mock_g_set_k, ctypes.c_void_p),
    ctypes.cast(mock_g_set_m, ctypes.c_void_p),
  )
  _PHASE2_MOCK_REFS.extend(
    [
      mock_launch,
      mock_alloc,
      mock_free,
      mock_memset,
      mock_htod,
      mock_dtoh,
      mock_sync,
      mock_g_create,
      mock_g_destroy,
      mock_g_add_k,
      mock_g_add_m,
      mock_g_inst,
      mock_g_exec_destroy,
      mock_g_launch,
      mock_g_set_k,
      mock_g_set_m,
      mock_fb,
    ]
  )

  class Buf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_void_p),
      ("nbytes", ctypes.c_int64),
      ("refcount", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class StepCtx(ctypes.Structure):
    _fields_ = [
      ("x", ctypes.POINTER(Buf)),
      ("tmp", ctypes.POINTER(Buf)),
      ("step", ctypes.c_int64),
    ]

  descs = (ParakeetCuKDesc * 1)()
  d0 = descs[0]
  d0.cu_fn = 0xCAFE11
  d0.is_map = 1
  d0.block_threads = 128
  d0.n_bufs = 2
  d0.buf_offsets[0] = StepCtx.x.offset
  d0.buf_offsets[1] = StepCtx.tmp.offset
  d0.buf_written[0] = 0
  d0.buf_written[1] = 1
  d0.n_scalars = 1
  d0.scalar_offsets[0] = StepCtx.step.offset
  d0.scalar_sizes[0] = 8

  host_x = (ctypes.c_uint8 * 1024)()
  synth_tmp = 0xD000000000000000 | (1 << 24)  # PARAKEET_DEV_ONLY slot 1

  def run_steps(call_key: int, n_steps: int) -> list[tuple[int, int, int]]:
    out = []
    for step in range(1, n_steps + 1):
      lib.parakeet_cu_begin_call(
        0xC100, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 1, 0x100, 0x200, 0x300, 0x400, 16
      )
      lib.parakeet_cu_begin_call_ex(call_key, 1, 0)
      lib.parakeet_cu_add_pinned(ctypes.addressof(host_x), 0x70000000, 1024, 0, 0)
      bx = Buf(ctypes.addressof(host_x), 1024, 1, 0)
      btmp = Buf(synth_tmp, 1024, 1, 16)  # PARAKEET_DEV_ONLY_FLAG
      ctx = StepCtx(ctypes.pointer(bx), ctypes.pointer(btmp), step)
      assert lib.parakeet_cu_dispatch(0, ctypes.byref(ctx), 256, 1) == 0
      # Release dev-only scratch before end_call
      assert lib.parakeet_cu_dispatch(-2, ctypes.c_void_p(synth_tmp), 0, 0) == 0
      out_dirty = (ctypes.c_int32 * 1)()
      out_inval = (ctypes.c_int32 * 1)()
      out_stats = (ctypes.c_int64 * 7)()
      out_err_n = ctypes.c_int32(0)
      out_err_k = (ctypes.c_int32 * 16)()
      p1 = (ctypes.c_int64 * 4)()
      lib.parakeet_cu_end_call(out_dirty, out_inval, 1, out_stats, ctypes.byref(out_err_n), out_err_k)
      lib.parakeet_cu_get_phase1_stats(p1)
      out.append((int(p1[0]), int(p1[1]), int(p1[2])))  # (arena_hits, graph_launches, graph_param_updates)
    return out

  try:
    # 1. Dynamic graph SetParams slower than stream -> switches to stream mode while keeping arena_hits >= 1!
    monkeypatch.delenv("PARAKEET_CUDA_GRAPHS", raising=False)
    monkeypatch.delenv("PARAKEET_CUDA_GRAPHS_AUTO", raising=False)
    delays.update({"launch": 0.0, "g_launch": 0.0, "g_set_k": 0.002})
    res_stream = run_steps(0xAD00000000000001, 12)
    assert res_stream[1][1] == 1  # Step 2 records graph
    assert res_stream[4][1] == 1 and res_stream[4][2] == 1  # Step 5 replays with param update
    for ah, gl, _pu in res_stream[9:]:
      assert ah >= 1 and gl == 0  # Locked in stream mode, scratch arena still active!

    # 2. CUDA Graph faster than direct stream -> locks in CUDA Graphs!
    delays.update({"launch": 0.003, "g_launch": 0.0006, "g_set_k": 0.0001})
    res_graph = run_steps(0xAD00000000000002, 12)
    for ah, gl, _pu in res_graph[9:]:
      assert ah >= 1 and gl == 1  # Locked in CUDA Graph mode!

    # 3. PARAKEET_CUDA_GRAPHS=force disables auto-bypass even when SetParams is slow
    monkeypatch.setenv("PARAKEET_CUDA_GRAPHS", "force")
    delays.update({"launch": 0.0, "g_launch": 0.0, "g_set_k": 0.002})
    res_force = run_steps(0xAD00000000000003, 12)
    for ah, gl, _pu in res_force[9:]:
      assert ah >= 1 and gl == 1

    # 4. PARAKEET_CUDA_GRAPHS_AUTO=0 disables auto-bypass even when SetParams is slow
    monkeypatch.delenv("PARAKEET_CUDA_GRAPHS", raising=False)
    monkeypatch.setenv("PARAKEET_CUDA_GRAPHS_AUTO", "0")
    res_noauto = run_steps(0xAD00000000000004, 12)
    for ah, gl, _pu in res_noauto[9:]:
      assert ah >= 1 and gl == 1
  finally:
    lib.parakeet_cu_release_cached(1)
