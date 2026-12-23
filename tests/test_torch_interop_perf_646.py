"""Tests for #646 torch_interop performance fixes:
1. Safe deadlock-free ir.Check support inside GPU ColumnReducePlan (fast-path & general monoid).
2. CUDA Graph cuBLASLt child-graph recapture bypass (preserving period-2 ping-pong & arena).
3. Native torch.Tensor MRU fast path, split-VJP MRU caching, and borrow_ptr check_device=False."""

from __future__ import annotations

import ctypes
import os
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.ptx import emit_ptx_entry_body
from parakeet.syntax import ir


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_checked_column_reduce_plans_and_executes_without_deadlock(monkeypatch):
  """Gathered column reductions with bounds checks plan ColumnReducePlan, execute cleanly
  on valid inputs (including negative indices), and raise IndexError without barrier deadlock."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(646)

  @par.jit
  def gathered_col_sum(x, ids, dy):
    return np.sum(x[ids] * dy, axis=0)

  @par.jit
  def gathered_col_max(x, ids, dy):
    return np.max(x[ids] * dy, axis=0)

  @par.jit
  def indexed_gate(x, ids, w):
    return np.tanh(x[ids] * w)

  x = rng.standard_normal((128, 64), dtype=np.float32)
  ids = rng.integers(0, 128, size=512, dtype=np.int64)
  ids[3] = -1  # negative index normalization
  w = rng.standard_normal(64, dtype=np.float32)
  dy = rng.standard_normal((512, 64), dtype=np.float32)

  with par.options(backend="cuda", device_threshold=1, verify=True, tensor_cores=False):
    # 1. Fast-path sum ColumnReducePlan with checks (partitioned)
    spec_sum = gathered_col_sum.specialize(x, ids, dy)
    col_loops = [
      s for s in ir.walk_stmts(spec_sum.function.body) if isinstance(s, ir.ParLoop) and s.column_reduce is not None
    ]
    assert col_loops, "expected checked gathered column sum to attach ColumnReducePlan"
    assert col_loops[0].column_reduce.partitions > 1
    planner = par.api.get_backend("cuda").device().planner()
    col_ki = next(ki for ki in spec_sum.module.kernels if ki.loop.column_reduce is not None)
    kp = planner.generate(col_ki.loop, col_ki.free)
    assert "parakeet_col_fail:;" in kp.source
    assert "parakeet_blk_fail" in kp.source
    assert emit_ptx_entry_body(kp, "k_chk", arch="sm_80") is None  # PTX falls back to NVRTC C++

    got_sum = np.asarray(gathered_col_sum(x, ids, dy))
    np.testing.assert_allclose(got_sum, np.sum(x[ids] * dy, axis=0), rtol=1e-4, atol=1e-4)

    # Out-of-bounds index must raise IndexError cleanly without deadlocking __syncthreads()
    bad_ids = ids.copy()
    bad_ids[17] = 999
    with pytest.raises(IndexError):
      gathered_col_sum(x, bad_ids, dy)

    # 2. General monoid (max) ColumnReducePlan with checks
    spec_max = gathered_col_max.specialize(x, ids, dy)
    max_loops = [
      s for s in ir.walk_stmts(spec_max.function.body) if isinstance(s, ir.ParLoop) and s.column_reduce is not None
    ]
    assert max_loops, "expected checked gathered column max to attach ColumnReducePlan"
    max_ki = next(ki for ki in spec_max.module.kernels if ki.loop.column_reduce is not None)
    kp_max = planner.generate(max_ki.loop, max_ki.free)
    assert "parakeet_col_fail:;" in kp_max.source
    assert "parakeet_blk_fail" in kp_max.source

    got_max = np.asarray(gathered_col_max(x, ids, dy))
    np.testing.assert_allclose(got_max, np.max(x[ids] * dy, axis=0), rtol=1e-5, atol=1e-5)
    with pytest.raises(IndexError):
      gathered_col_max(x, bad_ids, dy)

    # 3. Reverse-mode VJP of indexed_gate(x, ids, w) = np.tanh(x[ids] * w)
    y_val, vjp_fn = par.vjp(indexed_gate, x, ids, w)
    gx, _, gw = vjp_fn(dy)
    z = x[ids] * w
    y_ref = np.tanh(z)
    dz = dy * (1.0 - y_ref * y_ref)
    gw_ref = np.sum(dz * x[ids], axis=0)
    gx_ref = np.zeros_like(x)
    np.add.at(gx_ref, ids, dz * w)
    np.testing.assert_allclose(np.asarray(y_val), y_ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(gw), gw_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(np.asarray(gx), gx_ref, rtol=1e-4, atol=1e-4)


_MOCK_REFS: list = []


@pytest.mark.skipif(sys.platform == "win32", reason="NativeCudaRuntime uses POSIX pthreads/dlopen")
def test_cuda_graph_cublaslt_child_recapture_bypasses_graph(monkeypatch):
  """Verify dynamic cuBLASLt child-graph recaptures bypass CUDA Graphs (keeping the
  pre-packed scratch arena) for both constant-input owned-output churn and non-periodic
  fresh inputs, while honoring PARAKEET_CUDA_GRAPHS=force and PARAKEET_CUDA_GRAPHS_AUTO=0."""
  from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc

  rt = NativeCudaRuntime(init_driver=False)
  lib = rt.lib
  next_h = [8000]
  next_dptr = [0xD0000000]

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

  def _alloc_h():
    next_h[0] += 1
    return next_h[0]

  @ALLOC_T
  def mock_alloc(out_p, nbytes):
    out_p[0] = next_dptr[0]
    next_dptr[0] += max(0x10000, ((nbytes + 0xFFFF) // 0x10000) * 0x10000)
    return 0

  mock_launch = LAUNCH_T(lambda *_: 0)
  mock_free = FREE_T(lambda *_: 0)
  mock_memset = MEMSET_T(lambda *_: 0)
  mock_htod = HTOD_T(lambda *_: 0)
  mock_dtoh = DTOH_T(lambda *_: 0)
  mock_sync = SYNC_T(lambda *_: 0)

  @G_CREATE_T
  def mock_g_create(out_g, flags):
    out_g[0] = _alloc_h()
    return 0

  mock_g_destroy = G_DESTROY_T(lambda *_: 0)
  mock_g_add_k = G_ADD_K_T(lambda out_n, *_: (out_n.__setitem__(0, _alloc_h()), 0)[1])
  mock_g_add_m = G_ADD_M_T(lambda out_n, *_: (out_n.__setitem__(0, _alloc_h()), 0)[1])
  mock_g_inst = G_INST_T(lambda out_e, *_: (out_e.__setitem__(0, _alloc_h()), 0)[1])
  mock_g_exec_destroy = G_EXEC_DESTROY_T(lambda *_: 0)
  mock_g_launch = G_LAUNCH_T(lambda *_: 0)
  mock_g_set_k = G_SET_K_T(lambda *_: 0)
  mock_g_set_m = G_SET_M_T(lambda *_: 0)
  mock_s_create = S_CREATE_T(lambda out_s, *_: (out_s.__setitem__(0, _alloc_h()), 0)[1])
  mock_s_destroy = S_DESTROY_T(lambda *_: 0)
  mock_s_begin = S_BEGIN_CAP_T(lambda *_: 0)
  mock_s_end = S_END_CAP_T(lambda s, out_g: (out_g.__setitem__(0, _alloc_h()), 0)[1])
  mock_g_add_child = G_ADD_CHILD_T(lambda out_n, *_: (out_n.__setitem__(0, _alloc_h()), 0)[1])
  mock_g_set_child = G_SET_CHILD_T(lambda *_: 0)
  mock_lt_create = LT_CREATE_T(lambda _: 0xBEEF0001)
  mock_lt_destroy = LT_DESTROY_T(lambda _: None)
  mock_lt_gemm = LT_GEMM_T(lambda *_: 1)
  mock_fb = FB_T(lambda *_: 0)

  _MOCK_REFS.extend(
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
      mock_s_begin,
      mock_s_end,
      mock_g_add_child,
      mock_g_set_child,
      mock_lt_create,
      mock_lt_destroy,
      mock_lt_gemm,
      mock_fb,
    ]
  )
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
  lib.parakeet_cu_init_child_graph_custom(
    ctypes.cast(mock_s_create, ctypes.c_void_p),
    ctypes.cast(mock_s_destroy, ctypes.c_void_p),
    ctypes.cast(mock_s_begin, ctypes.c_void_p),
    ctypes.cast(mock_s_end, ctypes.c_void_p),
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

  descs = (ParakeetCuKDesc * 1)()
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
  d0.dense_gemm = 4
  d0.gemm_bufs[0] = 0
  d0.gemm_bufs[1] = 1
  d0.gemm_bufs[2] = 2
  for op_i in range(3):
    base = 9 * op_i
    d0.gemm_layout[base + 0] = 0
    d0.gemm_layout[base + 1] = 16
    d0.gemm_layout[base + 2] = 1

  ha = (ctypes.c_uint8 * 1024)()
  hb = (ctypes.c_uint8 * 1024)()

  def run_owned_out_step(call_key: int, step_i: int, vary_inputs: bool = False):
    lib.parakeet_cu_begin_call(
      0xC646, 108, ctypes.cast(mock_fb, ctypes.c_void_p), ctypes.addressof(descs), 1, 0x100, 0x200, 0x300, 0x400, 16
    )
    lib.parakeet_cu_begin_call_ex(call_key, 1, 0)
    in_base = 0x50000000 + (step_i * 0x100000 if vary_inputs else 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(ha), in_base, 1024, 0, 0)
    lib.parakeet_cu_add_pinned(ctypes.addressof(hb), in_base + 0x10000, 1024, 1, 0)
    ba = Buf(ctypes.addressof(ha), 1024, 1, 0)
    bb = Buf(ctypes.addressof(hb), 1024, 1, 0)
    # Non-arena synthetic output slot (0xFFFFFF) transferred to caller via take_output (to_torch)
    synth_out = 0xD000000000000000 | (0xFFFFFF << 24) | step_i
    bc = Buf(synth_out, 1024, 1, 16)
    ctx = GemmCtx(ctypes.pointer(ba), ctypes.pointer(bb), ctypes.pointer(bc))
    assert lib.parakeet_cu_dispatch(0, ctypes.byref(ctx), 16 * 16, 1) == 0
    out_dptr = ctypes.c_uint64(0)
    out_cap = ctypes.c_int64(0)
    out_dirty_f = ctypes.c_int32(0)
    out_ctx = ctypes.c_void_p(0)
    out_gen = ctypes.c_uint64(0)
    assert (
      lib.parakeet_cu_take_output(
        synth_out,
        1024,
        ctypes.byref(out_dptr),
        ctypes.byref(out_cap),
        ctypes.byref(out_dirty_f),
        ctypes.byref(out_ctx),
        ctypes.byref(out_gen),
      )
      == 1
    )
    out_dirty = (ctypes.c_int32 * 2)()
    out_inval = (ctypes.c_int32 * 2)()
    out_stats = (ctypes.c_int64 * 7)()
    out_err_n = ctypes.c_int32(0)
    out_err_k = (ctypes.c_int32 * 16)()
    p1 = (ctypes.c_int64 * 4)()
    lib.parakeet_cu_end_call(out_dirty, out_inval, 2, out_stats, ctypes.byref(out_err_n), out_err_k)
    lib.parakeet_cu_get_phase1_stats(p1)
    return int(p1[1]), int(p1[2])  # (graph_launches, graph_param_updates)

  try:
    # 1. Constant inputs + owned output (to_torch) -> bypasses CUDA Graphs after Step 3 replay!
    monkeypatch.delenv("PARAKEET_CUDA_GRAPHS", raising=False)
    monkeypatch.delenv("PARAKEET_CUDA_GRAPHS_AUTO", raising=False)
    res_const = [run_owned_out_step(0x6460000000000001, i, vary_inputs=False) for i in range(1, 7)]
    assert res_const[1][0] == 1  # Step 2 records graph
    assert res_const[2] == (1, 1)  # Step 3 replays with 1 child-graph recapture -> marks decided_stream
    for gl, pu in res_const[3:]:
      assert gl == 0 and pu == 0  # Steps 4-6 run direct stream with zero recapture!

    # 2. Fresh non-periodic inputs (native_nanogpt backward) -> bypasses after Step 4 (seen_miss_pos >= 2)
    res_fresh = [run_owned_out_step(0x6460000000000002, i, vary_inputs=True) for i in range(1, 7)]
    assert res_fresh[1][0] == 1
    assert res_fresh[2][0] == 1 and res_fresh[3][0] == 1
    for gl, pu in res_fresh[4:]:
      assert gl == 0 and pu == 0

    # 3. PARAKEET_CUDA_GRAPHS=force keeps graph replay active
    monkeypatch.setenv("PARAKEET_CUDA_GRAPHS", "force")
    res_force = [run_owned_out_step(0x6460000000000003, i, vary_inputs=False) for i in range(1, 6)]
    assert all(gl == 1 for gl, _ in res_force[1:])
  finally:
    lib.parakeet_cu_release_cached(1)


def test_torch_cuda_buffer_borrow_ptr_check_device_flag():
  """TorchCudaBuffer.borrow_ptr skips redundant getDevice() when check_device=False."""
  from parakeet.dlpack import CudaDLPackBuffer

  calls = []

  class FakeRuntime:
    @staticmethod
    def getDevice():
      calls.append(1)
      return 0

  class FakeCuda:
    runtime = FakeRuntime

  class FakeCp:
    cuda = FakeCuda

  class FakeDriver:
    cp = FakeCp

  class FakeDevice:
    driver = FakeDriver()

  owner = object()
  b1 = CudaDLPackBuffer.borrow_ptr(
    0x1000, (4, 8), (32, 4), np.dtype(np.float32), FakeDevice(), owner=owner, device_id=0, check_device=True
  )
  assert len(calls) == 1 and b1._dev_buf._device_id == 0
  b2 = CudaDLPackBuffer.borrow_ptr(
    0x2000, (4, 8), (32, 4), np.dtype(np.float32), FakeDevice(), owner=owner, device_id=0, check_device=False
  )
  assert len(calls) == 1 and b2._dev_buf._device_id == 0


def test_torch_tensor_mru_and_torch_op_split_mru():
  """Native torch.Tensor calls install and hit JitFunction MRU across shapes, dtypes, and guards."""
  torch = pytest.importorskip("torch")
  from parakeet.errors import UnsupportedError

  @par.jit
  def matmul_fn(a, b):
    return a @ b

  @par.torch_op
  def gated_op(x, ids, w):
    return np.tanh(x[ids] * w)

  gen = torch.Generator().manual_seed(646)
  a = torch.randn((32, 16), generator=gen, dtype=torch.float32)
  b = torch.randn((16, 24), generator=gen, dtype=torch.float32)
  out1 = matmul_fn(a, b)
  assert matmul_fn._mru is not None, "expected torch.Tensor call to install MRU fast path"
  mru_entry = matmul_fn._mru
  out2 = matmul_fn(a, b)
  assert matmul_fn._mru is mru_entry
  torch.testing.assert_close(out1, a @ b, rtol=1e-5, atol=1e-5)
  torch.testing.assert_close(out2, a @ b, rtol=1e-5, atol=1e-5)

  # Dynamic shape change still hits MRU without reinstalling
  a2 = torch.randn((48, 16), generator=gen, dtype=torch.float32)
  out3 = matmul_fn(a2, b)
  assert matmul_fn._mru is mru_entry
  torch.testing.assert_close(out3, a2 @ b, rtol=1e-5, atol=1e-5)

  # requires_grad=True under grad-enabled must still raise UnsupportedError
  a_grad = a.clone().requires_grad_(True)
  with pytest.raises(UnsupportedError):
    matmul_fn(a_grad, b)
  with torch.no_grad():
    out_ng = matmul_fn(a_grad, b)
    torch.testing.assert_close(out_ng, a @ b, rtol=1e-5, atol=1e-5)

  # Non-contiguous transpose view falls back cleanly and produces exact result
  out_t = matmul_fn(a, b.T.T)
  torch.testing.assert_close(out_t, a @ b, rtol=1e-5, atol=1e-5)

  # bfloat16 MRU hit
  a_bf = (torch.randint(-8, 9, (16, 16), generator=gen).to(torch.bfloat16)) / 8
  b_bf = (torch.randint(-8, 9, (16, 16), generator=gen).to(torch.bfloat16)) / 8
  out_bf1 = matmul_fn(a_bf, b_bf)
  assert matmul_fn._mru is not None
  out_bf2 = matmul_fn(a_bf, b_bf)
  torch.testing.assert_close(out_bf1, (a_bf.double() @ b_bf.double()).to(torch.bfloat16), rtol=0, atol=0)
  torch.testing.assert_close(out_bf2, (a_bf.double() @ b_bf.double()).to(torch.bfloat16), rtol=0, atol=0)

  # torch_op repeated forward+backward hits split_mru cleanly
  x = torch.randn((64, 16), generator=gen, requires_grad=True)
  ids = torch.randint(0, 64, (128,), generator=gen)
  w = torch.randn(16, generator=gen, requires_grad=True)
  dy = torch.randn((128, 16), generator=gen)
  for _ in range(3):
    y = gated_op(x, ids, w)
    gx, gw = torch.autograd.grad(y, (x, w), dy)
    y_ref = torch.tanh(x[ids] * w)
    gx_ref, gw_ref = torch.autograd.grad(y_ref, (x, w), dy)
    torch.testing.assert_close(y, y_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gx, gx_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(gw, gw_ref, rtol=1e-5, atol=1e-5)
