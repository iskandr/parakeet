"""Tests for Issue #751: fast warp-specialized TMA, multi-slab 128B MN-major
swizzle, asynchronous multi-stage wgmma/tcgen05 pipelining, Lock-Free Split-K,
hardware RTNE TF32, and vectorized epilogues on SM90a / SM100a.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.cuda import PRELUDE, CudaDevice, CudaEmitter, SimulatorDriver, _SimTmaDesc
from parakeet.backends.gpu_layout import SwizzleSpec
from parakeet.backends.kernel_lower_tiled import (
  SMEM_DESC_SWIZZLE_128B,
  SMEM_DESC_SWIZZLE_128B_32B,
  WgmmaSmemDesc,
  _modern_mma_smem_layout,
  choose_tcgen05_config,
  choose_wgmma_config,
  emit_tcgen05_cuda_kernel,
  emit_wgmma_cuda_kernel,
  encode_smem_matrix_desc,
  generate_tiled_gpu_kernel,
  select_cuda_matrix_unit_backend,
)
from parakeet.backends.gpu_schedule import select_tiled_variant_py
from parakeet.backends.gpu_tma import (
  CU_TENSOR_MAP_DATA_TYPE_TFLOAT32,
  CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B,
  validate_tma_descriptor_args,
)
from parakeet.ndtypes import BFloat16, Float16, Float32
from parakeet.target import TargetProfile
from parakeet.transforms.contraction_layout import match_matrix_unit_plan

from tests.test_gpu_wgmma_tcgen05_733 import _build_gemm_loop, _reset_cuda_backend

_SKIP_NON_POSIX = pytest.mark.skipif(os.name != "posix", reason="POSIX C++ toolchain required")


def test_modern_mma_multi_slab_128b_layout_math():
  # Single-slab 128B (BN=64 FP16 -> 128B)
  swiz, sf, ns, se, lbo, sbo, desc_sw = _modern_mma_smem_layout(64, 64, 2)
  assert (swiz, sf, ns, se, lbo, sbo, desc_sw) == (64, 64, 1, 4096, 16, 1024, SMEM_DESC_SWIZZLE_128B)

  # Multi-slab 128B (BN=128 FP16 -> 2 slabs of 64, LBO = BK * 128 = 8192)
  swiz, sf, ns, se, lbo, sbo, desc_sw = _modern_mma_smem_layout(64, 128, 2)
  assert (swiz, sf, ns, se, lbo, sbo, desc_sw) == (64, 64, 2, 4096, 8192, 1024, SMEM_DESC_SWIZZLE_128B)

  # Multi-slab 128B (BN=256 FP16 -> 4 slabs of 64, LBO = BK * 128 = 8192)
  swiz, sf, ns, se, lbo, sbo, desc_sw = _modern_mma_smem_layout(64, 256, 2)
  assert (swiz, sf, ns, se, lbo, sbo, desc_sw) == (64, 64, 4, 4096, 8192, 1024, SMEM_DESC_SWIZZLE_128B)

  # Multi-slab 128B (BN=128 TF32 -> 4 slabs of 32, LBO = BK * 128 = 4096)
  swiz, sf, ns, se, lbo, sbo, desc_sw = _modern_mma_smem_layout(32, 128, 4)
  assert (swiz, sf, ns, se, lbo, sbo, desc_sw) == (128, 32, 4, 1024, 4096, 1024, SMEM_DESC_SWIZZLE_128B)

  # Blackwell SM100a 32B-atomic 128B swizzle (SWIZZLE_128B_BASE32B, Layout_MN_SW128_32B_Atom_Bits):
  # 4-row period -> SBO = 4 * 128 = 512, LBO = slow_dim * 128, Swizzle<2, 5, 2> = col ^ ((row & 3) << 3).
  swiz, sf, ns, se, lbo, sbo, desc_sw = _modern_mma_smem_layout(32, 128, 4, atom_32b=True)
  assert (swiz, sf, ns, se, lbo, sbo, desc_sw) == (12832, 32, 4, 1024, 4096, 512, SMEM_DESC_SWIZZLE_128B_32B)
  swiz1, sf1, ns1, se1, lbo1, sbo1, desc_sw1 = _modern_mma_smem_layout(32, 32, 4, atom_32b=True)
  assert (swiz1, sf1, ns1, se1, lbo1, sbo1, desc_sw1) == (12832, 32, 1, 1024, 4096, 512, SMEM_DESC_SWIZZLE_128B_32B)

  # Verify SM100a 3-bit layout_type_ encoding (bits [61..63] = 1 -> 1 << 61) round-trips cleanly
  raw_desc = encode_smem_matrix_desc(0x4000, 4096, 512, SMEM_DESC_SWIZZLE_128B_32B, version=1)
  assert ((raw_desc >> 61) & 0x7) == 1
  dec = WgmmaSmemDesc.decode(raw_desc)
  assert (dec.base_addr, dec.lbo_bytes, dec.sbo_bytes, dec.swizzle_mode, dec.version) == (
    0x4000,
    4096,
    512,
    SMEM_DESC_SWIZZLE_128B_32B,
    1,
  )

  # Verify SwizzleSpec 12832 bijectivity & TMA descriptor validation for CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B
  sp32 = SwizzleSpec.from_legacy_mode(12832)
  for r in range(8):
    mapped = [sp32.apply_py(r, c) for c in range(32)]
    assert sorted(mapped) == list(range(32))
    assert mapped[0] == ((r & 3) << 3)
  tma_spec = validate_tma_descriptor_args(0x1000, (128, 32), (128 * 4,), "tfloat32", (32, 32), "128B_32B")
  assert tma_spec is not None and tma_spec.swizzle_enum == CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B

  # Occupancy-aware Split-K threshold: ctas_per_sm == 1 never splits when base >= sm_count (e.g. 2048^3 = 256 >= 148)
  tc_var = [{"bm": 128, "bn": 128, "bk": 32, "threads": 256, "dynamic_smem_bytes": 229376, "regs_per_thread": 96}]
  _, grid_2k, sk_2k, _, ctas_2k, _ = select_tiled_variant_py(
    tc_var,
    sm_count=148,
    batch=1,
    m_dim=2048,
    n_dim=2048,
    k_dim=2048,
    sk_buf_ok=True,
    lf_buf_ok=True,
    smem_per_sm=232448,
  )
  assert ctas_2k == 1 and sk_2k == 1 and grid_2k == 256
  _, grid_dw, sk_dw, lf_dw, _, _ = select_tiled_variant_py(
    tc_var, sm_count=148, batch=1, m_dim=384, n_dim=384, k_dim=8192, sk_buf_ok=True, lf_buf_ok=True, smem_per_sm=232448
  )
  assert sk_dw == 17 and lf_dw is True and grid_dw == 9 * 17

  # Auto policy promotes verified Hopper SM90a wgmma & Blackwell SM100a tcgen05 for GEMM
  # (m>=64, n>=64, k>=32; gated on uses_tma in tiled_gpu) while keeping FlashAttention & tiny shapes on wmma.
  sm100 = TargetProfile.for_cuda_arch((10, 0), sm_count=148, tensor_cores=True)
  sm90 = TargetProfile.for_cuda_arch((9, 0), sm_count=132, tensor_cores=True)
  assert select_cuda_matrix_unit_backend(sm100, "float16", workload="gemm") == "tcgen05"
  assert select_cuda_matrix_unit_backend(sm100, "float32", workload="gemm") == "tcgen05"
  assert select_cuda_matrix_unit_backend(sm100, "float32", m_hi=32, n_hi=128, k_hi=128, workload="gemm") is None
  assert select_cuda_matrix_unit_backend(sm100, "float32", workload="flash") is None
  assert select_cuda_matrix_unit_backend(sm90, "float16", workload="gemm") == "wgmma"
  assert select_cuda_matrix_unit_backend(sm90, "float32", workload="gemm") == "wgmma"
  assert select_cuda_matrix_unit_backend(sm90, "float32", m_hi=32, n_hi=128, k_hi=128, workload="gemm") is None
  assert select_cuda_matrix_unit_backend(sm90, "float32", workload="flash") is None


def test_codegen_ws_tma_multi_slab_overlapped_wgmma_and_tcgen05_tfloat32():
  sm90 = TargetProfile.for_cuda_arch((9, 0), sm_count=132, tensor_cores=True)
  sm100 = TargetProfile.for_cuda_arch((10, 0), sm_count=148, tensor_cores=True)

  # 1. Row-major 2048^3 FP16 GEMM (BN=128 = 2x 128B slabs on B!) -> WS TMA MUST activate!
  loop_f16, free_f16 = _build_gemm_loop(Float16, m_const=2048, n_const=2048, k_const=2048)
  mm_f16 = match_matrix_unit_plan(loop_f16.shared_tile)
  assert mm_f16 is not None

  kp_wg = emit_wgmma_cuda_kernel(
    loop_f16,
    loop_f16.shared_tile,
    free_f16,
    CudaEmitter(),
    PRELUDE,
    *mm_f16,
    profile=sm90,
    mma_dtype="float16",
    allow_blas=False,
    warp_specialized=True,
  )
  tm_wg = kp_wg.extra["tiled"]
  assert tm_wg["uses_tma"] is True
  assert tm_wg["bn"] == 128
  assert tm_wg["tma_operands"][1]["box0"] == 64
  assert tm_wg["tma_operands"][1]["swizzle"] == "128B"
  # Overlapped wgmma wait_group 1 inside loop + drain wait_group 0 after loop + packed 32-bit half2 store
  assert "wgmma.wait_group.sync.aligned 1;" in kp_wg.source
  assert "wgmma.wait_group.sync.aligned 0;" in kp_wg.source
  assert "8192u, 1024u, 1u, 0u" in kp_wg.source
  assert "*(unsigned int*)parakeet_dp" in kp_wg.source

  kp_tc = emit_tcgen05_cuda_kernel(
    loop_f16,
    loop_f16.shared_tile,
    free_f16,
    CudaEmitter(),
    PRELUDE,
    *mm_f16,
    profile=sm100,
    mma_dtype="float16",
    allow_blas=False,
    warp_specialized=True,
  )
  tm_tc = kp_tc.extra["tiled"]
  assert tm_tc["uses_tma"] is True
  assert tm_tc["bn"] in (128, 256)
  assert tm_tc["tma_operands"][1]["box0"] == 64
  assert tm_tc["tma_operands"][1]["swizzle"] == "128B"
  assert "8192u, 1024u, 1u, 1u" in kp_tc.source
  assert "*(unsigned int*)parakeet_dp" in kp_tc.source
  # Non-TMA fallback uses async per-stage parakeet_tc_done_mbar (no synchronous per-step stall)
  fb_src = tm_tc["non_cluster_fallback"]["source"]
  assert "parakeet_tc_done_mbar[" in fb_src
  assert "parakeet_tc_step_mbar" not in fb_src

  # 2. Row-major 2048^3 TF32 GEMM on SM100 -> TMA uses CU_TENSOR_MAP_DATA_TYPE_TFLOAT32 (hardware RTNE!)
  #    and Split-K + vectorized float2 epilogue are wired.
  loop_f32, free_f32 = _build_gemm_loop(Float32, m_const=2048, n_const=2048, k_const=2048)
  mm_f32 = match_matrix_unit_plan(loop_f32.shared_tile)
  assert mm_f32 is not None
  kp_tc32 = emit_tcgen05_cuda_kernel(
    loop_f32,
    loop_f32.shared_tile,
    free_f32,
    CudaEmitter(),
    PRELUDE,
    *mm_f32,
    profile=sm100,
    mma_dtype="float32",
    allow_blas=False,
    warp_specialized=True,
  )
  tm_tc32 = kp_tc32.extra["tiled"]
  assert tm_tc32["uses_tma"] is True
  assert "split_k" in tm_tc32
  assert tm_tc32["tma_operands"][0]["dtype_enum"] == CU_TENSOR_MAP_DATA_TYPE_TFLOAT32
  assert tm_tc32["tma_operands"][1]["dtype_enum"] == CU_TENSOR_MAP_DATA_TYPE_TFLOAT32
  assert tm_tc32["tma_operands"][1]["swizzle_enum"] == CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B
  assert "4096u, 512u, 4u, 1u" in kp_tc32.source
  assert "*(float2*)parakeet_dp = make_float2(" in kp_tc32.source
  # Non-TMA fallback applies parakeet_round_tf32_f32 for strict round-to-nearest parity
  assert "parakeet_round_tf32_f32(" in tm_tc32["non_cluster_fallback"]["source"]

  # 3. Small-(M, N) / large-K Split-K shape (256x256x4096) disables clustering so 1-CTA WS-TMA
  #    runs directly with Lock-Free Split-K and hardware RTNE TF32!
  loop_dw, free_dw = _build_gemm_loop(Float32, m_const=256, n_const=256, k_const=4096)
  mm_dw = match_matrix_unit_plan(loop_dw.shared_tile)
  assert mm_dw is not None
  kp_dw = emit_tcgen05_cuda_kernel(
    loop_dw,
    loop_dw.shared_tile,
    free_dw,
    CudaEmitter(),
    PRELUDE,
    *mm_dw,
    profile=sm100,
    mma_dtype="float32",
    allow_blas=False,
    warp_specialized=True,
  )
  tm_dw = kp_dw.extra["tiled"]
  assert tm_dw["uses_tma"] is True
  assert "split_k" in tm_dw
  assert tm_dw.get("launch_cluster") is None
  assert tm_dw["cluster_shape"] == (1, 1)


@_SKIP_NON_POSIX
@pytest.mark.parametrize("cc,want_mu", [((9, 0), "wgmma"), ((10, 0), "tcgen05")])
def test_cuda_sim_modern_mma_multislab_ws_tma_and_splitk_parity(monkeypatch, cc: tuple[int, int], want_mu: str):
  """End-to-end simulator verification of:
  1. Multi-slab 128B MN-major row-major FP16 GEMM (128x128x192, BN=128 = 2x64 slabs) via WS TMA.
  2. Small-(M, N) / large-K TF32 GEMM (128x128x512) hitting Lock-Free Split-K + vectorized float2 epilogue.
  3. Fused FP16 GEMM+GELU (128x128x128) hitting packed 32-bit half2 epilogue + WS TMA.
  """
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  monkeypatch.setenv("PARAKEET_CUDA_MODERN_MMA", "1")
  _reset_cuda_backend()
  dev = CudaDevice.get()
  orig_profile = dev.profile
  # Use sm_count=32 so 128x128 (1 tile) x K=512 triggers Lock-Free Split-K cleanly!
  dev.profile = TargetProfile.for_cuda_arch(cc, sm_count=32, tensor_cores=True)
  try:
    rng = np.random.default_rng(7510 + cc[0])
    opts = dict(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=True)

    @par.jit
    def gemm_f16(a, b):
      return a @ b

    @par.jit
    def gemm_f32_splitk(a, b):
      return a @ b

    @par.jit
    def gemm_f16_gelu(a, b):
      x = (a @ b).astype(np.float32)
      g = 0.5 * x * (1.0 + np.tanh(0.79788456 * (x + 0.044715 * x * x * x)))
      return g.astype(np.float16)

    # 1. Multi-slab 128x128x192 FP16 row-major GEMM (BN=128 = 2 slabs of 64)
    a16 = (rng.standard_normal((128, 192)) * 0.1).astype(np.float16)
    b16 = (rng.standard_normal((192, 128)) * 0.1).astype(np.float16)
    with par.options(**opts):
      spec16 = gemm_f16.specialize(a16, b16)
      kp16 = spec16.module.kernels[0].device
      assert kp16.extra["tiled"]["matrix_unit"] == want_mu
      assert kp16.extra["tiled"]["uses_tma"] is True
      got16 = np.asarray(gemm_f16(a16, b16))
    ref16 = (a16.astype(np.float32) @ b16.astype(np.float32)).astype(np.float16)
    np.testing.assert_allclose(got16.astype(np.float32), ref16.astype(np.float32), rtol=2e-2, atol=2e-2)

    # 2. Small-(M, N) / large-K TF32 GEMM triggering Lock-Free Split-K
    a32 = (rng.standard_normal((128, 512)) * 0.1).astype(np.float32)
    b32 = (rng.standard_normal((512, 128)) * 0.1).astype(np.float32)
    before_lf = dev.splitk_lockfree_launches
    with par.options(**opts):
      spec32 = gemm_f32_splitk.specialize(a32, b32)
      kp32 = spec32.module.kernels[0].device
      assert kp32.extra["tiled"]["matrix_unit"] == want_mu
      assert "split_k" in kp32.extra["tiled"]
      got32 = np.asarray(gemm_f32_splitk(a32, b32))
    assert dev.splitk_lockfree_launches > before_lf, f"expected Lock-Free Split-K launch on {want_mu}"
    np.testing.assert_allclose(got32, a32 @ b32, rtol=1e-3, atol=1e-3)

    # 3. Fused FP16 GEMM + GELU (multi-slab WS TMA + packed half2 epilogue)
    a16g = (rng.standard_normal((128, 128)) * 0.1).astype(np.float16)
    b16g = (rng.standard_normal((128, 128)) * 0.1).astype(np.float16)
    with par.options(**opts):
      specg = gemm_f16_gelu.specialize(a16g, b16g)
      kpg = specg.module.kernels[0].device
      assert kpg.extra["tiled"]["matrix_unit"] == want_mu
      assert kpg.extra["tiled"]["uses_tma"] is True
      gotg = np.asarray(gemm_f16_gelu(a16g, b16g))
    xg = a16g.astype(np.float32) @ b16g.astype(np.float32)
    refg = (0.5 * xg * (1.0 + np.tanh(0.79788456 * (xg + 0.044715 * xg * xg * xg)))).astype(np.float16)
    np.testing.assert_allclose(gotg.astype(np.float32), refg.astype(np.float32), rtol=2e-2, atol=2e-2)
  finally:
    dev.profile = orig_profile
    _reset_cuda_backend()


def test_cuda_rt_eager_graph_replay_packs_tma_dptrs_and_large_tma_cache():
  """Regression test: eager replay after a graph abort must pack gn->last_tma_dptrs,
  and TMA cache capacity must stay large enough to avoid thrashing multi-layer graphs."""
  from parakeet.backends import cuda_rt

  src = cuda_rt.CUDA_RT_SOURCE
  assert "#define PARAKEET_TMA_CACHE_CAP 1024" in src
  replay_start = src.index("static void parakeet_cu_replay_nodes_eager(")
  replay_end = src.index("static void parakeet_cu_abort_graph_at(", replay_start)
  replay_fn = src[replay_start:replay_end]
  assert "PARAKEET_MAX_TMA_OPS" in replay_fn
  assert "gn->last_tma_dptrs" in replay_fn
  assert "gn->n_tma" in replay_fn
  # Verify sk_ws growth resets ready = 0 so graph capture retries on the next call.
  sk_start = src.index("ws_need > rt->pool->sk_ws_cap")
  sk_snip = src[sk_start : sk_start + 300]
  assert "gp->ready = 0" in sk_snip


@_SKIP_NON_POSIX
def test_hopper_auto_promotes_ws_tma_wgmma_and_keeps_tf32_nn_on_wmma(monkeypatch):
  """On Hopper SM90a in default auto mode: FP16 NN and TF32 NT (uses_tma=True) promote to
  WS-TMA wgmma, while TF32 NN (no hardware MN-major SMEM in wgmma.tf32 -> uses_tma=False)
  falls through cleanly to TargetProfile-adapted mma.sync (wmma)."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  monkeypatch.delenv("PARAKEET_CUDA_MODERN_MMA", raising=False)
  _reset_cuda_backend()
  dev = CudaDevice.get()
  orig_profile = dev.profile
  dev.profile = TargetProfile.for_cuda_arch((9, 0), sm_count=132, tensor_cores=True)
  try:

    @par.jit
    def mm(a, b):
      return a @ b

    @par.jit
    def mm_nt(a, b):
      return a @ b.T

    a16 = np.zeros((256, 256), dtype=np.float16)
    b16 = np.zeros((256, 256), dtype=np.float16)
    a32 = np.zeros((256, 256), dtype=np.float32)
    b32 = np.zeros((256, 256), dtype=np.float32)

    with par.options(backend="cuda", blas=False, tensor_cores=False, device_threshold=1, device_fallback="error"):
      kp_f16 = mm.specialize(a16, b16).module.kernels[0].device
      assert kp_f16.extra["tiled"]["matrix_unit"] == "wgmma"
      assert kp_f16.extra["tiled"]["uses_tma"] is True

    with par.options(backend="cuda", blas=False, tensor_cores=True, device_threshold=1, device_fallback="error"):
      kp_f32_nn = mm.specialize(a32, b32).module.kernels[0].device
      assert kp_f32_nn.extra["tiled"]["matrix_unit"] == "wmma"

      kp_f32_nt = mm_nt.specialize(a32, b32).module.kernels[0].device
      assert kp_f32_nt.extra["tiled"]["matrix_unit"] == "wgmma"
      assert kp_f32_nt.extra["tiled"]["uses_tma"] is True
  finally:
    dev.profile = orig_profile
    _reset_cuda_backend()


_KEEP_MOCK_CBS: list = []


def test_native_cuda_rt_splitk_atomic_fallback_propagates_capped_grid():
  """Regression test: when Lock-Free Split-K workspace allocation fails (falling back
  to atomic Split-K capped at 16 splits) AND TMA falls back to non_cluster_fn,
  the fallback launch grid must use the capped split count (16), never stale 64."""
  import ctypes

  from parakeet.backends import cuda_rt

  try:
    rt = cuda_rt.NativeCudaRuntime(init_driver=False)
  except Exception as exc:  # noqa: BLE001
    pytest.skip(f"native cuda_rt unavailable: {exc}")

  recorded: list[tuple[int, int, int]] = []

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

  next_ptr = [0x3000_0000]
  ws_fails = [0]

  def _launch(fn, gx, gy, gz, bx, by, bz, smem, stream, params, extra):
    arr_p = ctypes.cast(params, ctypes.POINTER(ctypes.c_void_p))
    csize_val = ctypes.cast(arr_p[1], ctypes.POINTER(ctypes.c_int64))[0]
    recorded.append((int(fn or 0), int(gx), int(csize_val)))
    return 0

  def _alloc(out_p, nb):
    # Fail 4 MiB Lock-Free Split-K workspace allocations (64 * 128 * 128 * 4 == 4 MiB)
    if int(nb) >= 4 * 1024 * 1024:
      ws_fails[0] += 1
      return 2  # CUDA_ERROR_OUT_OF_MEMORY
    out_p[0] = next_ptr[0]
    next_ptr[0] += ((int(nb) + 255) & ~255) or 256
    return 0

  cbs = (
    LAUNCH_CB(_launch),
    ALLOC_CB(_alloc),
    FREE_CB(lambda p: 0),
    MEMSET_CB(lambda p, v, n, s: 0),
    HTOD_CB(lambda d, h, n, s: 0),
    DTOH_CB(lambda h, d, n: 0),
    SYNC_CB(lambda s: 0),
  )
  _KEEP_MOCK_CBS.append(cbs)
  assert rt.lib.parakeet_cu_init_custom(*[ctypes.cast(cb, ctypes.c_void_p).value for cb in cbs]) == 0

  class ParakeetBuf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_void_p),
      ("nbytes", ctypes.c_int64),
      ("refcount", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class Ctx(ctypes.Structure):
    _fields_ = [
      ("m", ctypes.c_int64),
      ("n", ctypes.c_int64),
      ("k", ctypes.c_int64),
      ("out", ctypes.POINTER(ParakeetBuf)),
    ]

  out_mem = (ctypes.c_float * (128 * 128))()
  parakeet_out = ParakeetBuf(ctypes.addressof(out_mem), ctypes.sizeof(out_mem), 1, 2)
  ctx = Ctx(128, 128, 8192, ctypes.pointer(parakeet_out))

  descs = (cuda_rt.ParakeetCuKDesc * 1)()
  d = descs[0]
  d.cu_fn = 0x2001
  d.is_tiled = 1
  d.block_threads = 256
  d.bm = 128
  d.bn = 128
  d.n_dims = 2
  d.dim_is_var[0] = 1
  d.dim_val[0] = Ctx.m.offset
  d.dim_is_var[1] = 1
  d.dim_val[1] = Ctx.n.offset
  d.n_bufs = 1
  d.buf_offsets[0] = Ctx.out.offset
  d.buf_written[0] = 1
  d.split_k_enabled = 1
  d.split_k_dim_is_var = 1
  d.split_k_dim_val = Ctx.k.offset
  d.split_k_out_buf = 0
  d.n_variants = 1
  d.var_fn[0] = 0x2001
  d.var_bm[0] = 128
  d.var_bn[0] = 128
  d.var_bk[0] = 32
  d.var_threads[0] = 256
  d.var_smem[0] = 65536
  d.var_regs_per_thread[0] = 64
  d.n_tma_ops = 2
  d.non_cluster_fn = 0x2002
  d.non_cluster_threads = 128
  d.non_cluster_smem = 32768
  d.non_cluster_bm = 128
  d.non_cluster_bn = 128

  rt.lib.parakeet_cu_begin_call(1, 148, 0, ctypes.addressof(descs), 1, 0x9000, 0x9100, 0x9200, 0x9300, 16)
  # Pass non-null splitk_reduce_fn so lock-free Split-K is selected (want_sk=64), while
  # leaving tensor_map_encode_tiled unavailable (NULL) so TMA falls back to non_cluster_fn.
  rt.lib.parakeet_cu_begin_call_ex(0xCAFE, 0, 0x9999)
  assert rt.lib.parakeet_cu_dispatch(0, ctypes.byref(ctx), 1, 1) == 0
  assert ws_fails[0] >= 1, "expected lock-free Split-K workspace allocation to fail"
  assert recorded == [(0x2002, 16, 16)], f"expected non_cluster_fn with grid.x=16 & k_csize=16, got {recorded}"

  n_err = ctypes.c_int32(0)
  err_k = (ctypes.c_int32 * 4)()
  stats = (ctypes.c_int64 * 7)()
  rt.lib.parakeet_cu_end_call(None, None, 0, stats, ctypes.byref(n_err), err_k)


def test_tcgen05_2stage_tmem_pingpong_codegen_and_kernel_ir_verify():
  """#751 Phase 2 + #761 Step 1C: Blackwell persistent WS-TMA tcgen05 emits verified
  2-stage TMEM accumulator ping-pong (acc_stages=2) with KernelIR TmemAlloc/Dealloc parity."""
  from parakeet.backends.kernel_ir import (
    KernelFn,
    TileContract,
    TmemAlloc,
    TmemDealloc,
    WarpSpecialize,
    walk_kernel_stmts,
  )
  from parakeet.backends.kernel_verify import verify_kernel_ir

  sm100 = TargetProfile.for_cuda_arch((10, 0), sm_count=2, tensor_cores=True)
  loop, free = _build_gemm_loop(Float16, m_const=512, n_const=256, k_const=128)
  mm = match_matrix_unit_plan(loop.shared_tile)
  assert mm is not None

  kp = emit_tcgen05_cuda_kernel(
    loop,
    loop.shared_tile,
    free,
    CudaEmitter(),
    PRELUDE,
    *mm,
    profile=sm100,
    mma_dtype="float16",
    allow_blas=False,
    warp_specialized=True,
    persistent_tiles=True,
  )
  tm = kp.extra["tiled"]
  assert tm["matrix_unit"] == "tcgen05"
  assert tm["uses_tma"] is True
  assert tm["acc_stages"] == 2
  assert tm["tmem_columns_used"] == 2 * tm["acc_stage_stride_cols"]
  assert tm["persistent_mode"] == 1
  assert tm["scheduler"] == "static_persistent"
  assert tm["cluster_shape"] == (1, 1)
  for tok in (
    "PARAKEET_ACC_STAGES = 2",
    "parakeet_tmem_sim[2]",
    "parakeet_acc_full_mbar[2]",
    "parakeet_acc_empty_mbar[2]",
    "parakeet_acc_full_mbar[parakeet_acc_stage]",
    "parakeet_acc_empty_mbar[parakeet_acc_stage]",
    "parakeet_tmem_base + (unsigned int)parakeet_acc_stage * PARAKEET_ACC_STAGE_STRIDE_COLS",
  ):
    assert tok in kp.source, f"missing 2-stage TMEM ping-pong token: {tok}"

  kfn = kp.extra.get("kernel_fn")
  assert isinstance(kfn, KernelFn)
  verify_kernel_ir(kfn)
  stmts = list(walk_kernel_stmts(kfn.body))
  tmem_allocs = [s for s in stmts if isinstance(s, TmemAlloc)]
  tmem_deallocs = [s for s in stmts if isinstance(s, TmemDealloc)]
  assert len(tmem_allocs) == 1 and tmem_allocs[0].acc_stages == 2
  assert len(tmem_deallocs) == 1
  assert any(isinstance(s, TileContract) and s.atom_kind == "tcgen05" for s in stmts)
  assert any(isinstance(s, WarpSpecialize) for s in stmts)


@_SKIP_NON_POSIX
def test_cuda_sim_tcgen05_2stage_tmem_pingpong_parity(monkeypatch):
  """End-to-end C++17 SimulatorDriver verification of 2-stage TMEM accumulator ping-pong
  across multi-wave persistent grids (wrapping acc_stage 0 -> 1 -> 0 -> 1 with phase flips)
  and fused GELU epilogues."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  monkeypatch.setenv("PARAKEET_CUDA_MODERN_MMA", "1")
  monkeypatch.setenv("PARAKEET_CUDA_TCGEN05_PINGPONG", "1")
  _reset_cuda_backend()
  dev = CudaDevice.get()
  orig_profile = dev.profile
  # sm_count=2 with 512x256 (4x2 = 8 tiles) -> 4 tiles/CTA, wrapping acc_stages=2 twice!
  dev.profile = TargetProfile.for_cuda_arch((10, 0), sm_count=2, tensor_cores=True)
  try:
    rng = np.random.default_rng(7512)
    opts = dict(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=True)

    @par.jit
    def gemm_f16_pp(a, b):
      return a @ b

    @par.jit
    def gemm_f16_gelu_pp(a, b):
      x = (a @ b).astype(np.float32)
      g = 0.5 * x * (1.0 + np.tanh(0.79788456 * (x + 0.044715 * x * x * x)))
      return g.astype(np.float16)

    # 1. 384x256 (3x2 = 6 tiles, odd M-tile count -> non-clustered -> auto 2-stage TMEM ping-pong!)
    a16 = (rng.standard_normal((384, 192)) * 0.1).astype(np.float16)
    b16 = (rng.standard_normal((192, 256)) * 0.1).astype(np.float16)
    with par.options(**opts):
      spec = gemm_f16_pp.specialize(a16, b16)
      kp = spec.module.kernels[0].device
      assert kp.extra["tiled"]["matrix_unit"] == "tcgen05"
      assert kp.extra["tiled"]["acc_stages"] == 2
      assert kp.extra["tiled"]["persistent_mode"] == 1
      got = np.asarray(gemm_f16_pp(a16, b16))
    ref = (a16.astype(np.float32) @ b16.astype(np.float32)).astype(np.float16)
    np.testing.assert_allclose(got.astype(np.float32), ref.astype(np.float32), rtol=2e-2, atol=2e-2)

    # 2. Fused FP16 GEMM + GELU with 384x256 (3 tiles/CTA wrapping acc_stages=2)
    a16g = (rng.standard_normal((384, 128)) * 0.1).astype(np.float16)
    b16g = (rng.standard_normal((128, 256)) * 0.1).astype(np.float16)
    with par.options(**opts):
      specg = gemm_f16_gelu_pp.specialize(a16g, b16g)
      kpg = specg.module.kernels[0].device
      assert kpg.extra["tiled"]["matrix_unit"] == "tcgen05"
      assert kpg.extra["tiled"]["acc_stages"] == 2
      assert kpg.extra["tiled"]["persistent_mode"] == 1
      gotg = np.asarray(gemm_f16_gelu_pp(a16g, b16g))
    xg = a16g.astype(np.float32) @ b16g.astype(np.float32)
    refg = (0.5 * xg * (1.0 + np.tanh(0.79788456 * (xg + 0.044715 * xg * xg * xg)))).astype(np.float16)
    np.testing.assert_allclose(gotg.astype(np.float32), refg.astype(np.float32), rtol=2e-2, atol=2e-2)
  finally:
    dev.profile = orig_profile
    _reset_cuda_backend()


def test_tiled_kernel_ir_verification_attached_across_all_paths():
  """Verify every tiled lowering path (SIMT, Metal, WMMA, WGMMA, tcgen05 1-CTA/2-CTA)
  attaches a statically verified KernelFn (plus recursively verified fallback_variant)."""
  from dataclasses import replace

  from parakeet.backends.kernel_ir import KernelFn, TileContract, walk_kernel_stmts
  from parakeet.backends.kernel_verify import verify_kernel_ir
  from parakeet.backends.metal import PRELUDE as METAL_PRELUDE
  from parakeet.backends.metal import MetalEmitter
  from parakeet.target import MatrixUnit

  sm80 = TargetProfile.for_cuda_arch((8, 0), sm_count=80, tensor_cores=True)
  sm90 = TargetProfile.for_cuda_arch((9, 0), sm_count=132, tensor_cores=True)
  sm100 = TargetProfile.for_cuda_arch((10, 0), sm_count=148, tensor_cores=True)
  metal = replace(
    TargetProfile.for_device("metal", 256 * 1024),
    matrix_unit=MatrixUnit("simdgroup_matrix", 8, 8, 8, ("float32",), ("float32",), scope="simdgroup"),
  )

  loop_f16, free_f16 = _build_gemm_loop(Float16, m_const=256, n_const=128, k_const=128)
  loop_f32, free_f32 = _build_gemm_loop(Float32, m_const=128, n_const=128, k_const=64)
  loop_mp, free_mp = _build_gemm_loop(Float32, min_plus_semiring=True)

  cases = [
    generate_tiled_gpu_kernel(loop_mp, free_mp, "cuda", CudaEmitter(), PRELUDE, profile=sm80, allow_blas=False),
    generate_tiled_gpu_kernel(
      loop_f32, free_f32, "metal", MetalEmitter(), METAL_PRELUDE, profile=metal, allow_blas=False
    ),
    generate_tiled_gpu_kernel(loop_f16, free_f16, "cuda", CudaEmitter(), PRELUDE, profile=sm80, allow_blas=False),
    generate_tiled_gpu_kernel(
      loop_f16,
      free_f16,
      "cuda",
      CudaEmitter(),
      PRELUDE,
      profile=sm90,
      allow_blas=False,
      warp_specialized=True,
      allow_modern_mma=True,
    ),
    generate_tiled_gpu_kernel(
      loop_f16,
      free_f16,
      "cuda",
      CudaEmitter(),
      PRELUDE,
      profile=sm100,
      allow_blas=False,
      warp_specialized=True,
      allow_modern_mma=True,
      allow_2sm=True,
    ),
  ]
  for kp in cases:
    assert kp is not None
    kfn = kp.extra.get("kernel_fn")
    assert isinstance(kfn, KernelFn)
    verify_kernel_ir(kfn)

  def _tc(fn: KernelFn) -> TileContract:
    tcs = [s for s in walk_kernel_stmts(fn.body) if isinstance(s, TileContract)]
    assert len(tcs) == 1
    return tcs[0]

  assert _tc(cases[0].extra["kernel_fn"]).atom_kind == "simt"
  assert _tc(cases[0].extra["kernel_fn"]).mma_atom is None
  tc_metal = _tc(cases[1].extra["kernel_fn"])
  assert (
    tc_metal.atom_kind == "simdgroup_mma"
    and tc_metal.mma_atom.kind == "simdgroup_8x8x8"
    and tc_metal.mma_atom.threads == 32
  )
  tc_sm80 = _tc(cases[2].extra["kernel_fn"])
  assert (
    tc_sm80.atom_kind == "mma_sync"
    and tc_sm80.mma_atom.kind == "mma_sync_m16n8k16_f16"
    and tc_sm80.mma_atom.threads == 32
  )
  kfn_sm90 = cases[3].extra["kernel_fn"]
  tc_sm90 = _tc(kfn_sm90)
  assert tc_sm90.atom_kind == "wgmma" and tc_sm90.mma_atom.kind == "wgmma_m64nNk16"
  assert tc_sm90.mma_atom.threads == 128 and tc_sm90.mma_atom.uses_tmem is False
  if kfn_sm90.fallback_variant is not None:
    tc_sm90_fb = _tc(kfn_sm90.fallback_variant)
    assert (
      tc_sm90_fb.atom_kind == "wgmma"
      and tc_sm90_fb.mma_atom.kind == "wgmma_m64nNk16"
      and tc_sm90_fb.mma_atom.threads == 128
    )

  # 2-SM Blackwell kernel must carry a recursively verified non-cluster cta_group=1 fallback_variant
  kfn_2sm = cases[-1].extra["kernel_fn"]
  assert kfn_2sm.launch_contract.cta_group == 2
  tc_2sm = _tc(kfn_2sm)
  assert tc_2sm.atom_kind == "tcgen05" and tc_2sm.mma_atom.kind == "tcgen05_2cta"
  assert tc_2sm.mma_atom.threads == 256 and tc_2sm.mma_atom.cta_group == 2 and tc_2sm.mma_atom.uses_tmem is True
  assert kfn_2sm.fallback_variant is not None
  assert kfn_2sm.fallback_variant.launch_contract.cta_group == 1
  assert kfn_2sm.fallback_variant.launch_contract.cluster_shape == (1, 1, 1)
  tc_1sm_fb = _tc(kfn_2sm.fallback_variant)
  assert tc_1sm_fb.atom_kind == "tcgen05" and tc_1sm_fb.mma_atom.kind == "tcgen05_1cta"
  assert (
    tc_1sm_fb.mma_atom.threads == 128 and tc_1sm_fb.mma_atom.cta_group == 1 and tc_1sm_fb.mma_atom.uses_tmem is True
  )


@_SKIP_NON_POSIX
@pytest.mark.parametrize("cc,want_mu", [((9, 0), "wgmma"), ((10, 0), "tcgen05")])
@pytest.mark.parametrize("head_dim,d_val", [(48, 48), (64, 64), (96, 64), (64, 96)])
def test_cuda_sim_flash_attn4_direct_swiz128_zero_scratch_parity(
  monkeypatch, cc: tuple[int, int], want_mu: str, head_dim: int, d_val: int
):
  """Verify FlashAttention-4 direct 128B-swizzled SMEM staging on Hopper wgmma and Blackwell tcgen05:
  - Zero cm_q/cm_k/cm_p/cm_vt scratch SMEM copies and zero per-step step_mbar
  - Verified KernelIR (with TmemAlloc acc_stages=2 on tcgen05)
  - Exact numeric parity in C++17 SimulatorDriver across hoisted K<=64, chunked K>64, odd tails,
    D<=64 direct PV, D>64 fallback, and causal masking."""
  from parakeet.backends.kernel_ir import KernelFn, TileContract, TmemAlloc, walk_kernel_stmts
  from parakeet.backends.kernel_verify import verify_kernel_ir

  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  monkeypatch.setenv("PARAKEET_CUDA_MODERN_MMA", "1")
  _reset_cuda_backend()
  dev = CudaDevice.get()
  orig_profile = dev.profile
  dev.profile = TargetProfile.for_cuda_arch(cc, sm_count=4, tensor_cores=True)
  try:
    rng = np.random.default_rng(7514 + cc[0] * 100 + head_dim * 3 + d_val)
    scale = np.float32(1.0 / np.sqrt(head_dim))

    @par.jit
    def causal_flash(q, k, v):
      scores = (q @ k.T) * scale
      qi = np.arange(q.shape[0])[:, None]
      kj = np.arange(k.shape[0])[None, :]
      masked = np.where(kj <= qi, scores, np.float32(-np.inf))
      mx = np.max(masked, axis=-1, keepdims=True)
      ex = np.exp(masked - mx)
      return (ex / np.sum(ex, axis=-1, keepdims=True)) @ v

    seq = 72
    q = (rng.standard_normal((seq, head_dim)) * 0.25).astype(np.float32)
    k = (rng.standard_normal((seq, head_dim)) * 0.25).astype(np.float32)
    v = (rng.standard_normal((seq, d_val)) * 0.25).astype(np.float32)

    with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=True):
      spec = causal_flash.specialize(q, k, v)
      mon_kps = [kn.device for kn in spec.module.kernels if kn.device is not None and kn.device.loop.monoidal_tile]
      assert mon_kps
      kp = mon_kps[0]
      assert kp.extra["tiled"]["matrix_unit"] == want_mu
      assert "PARAKEET_EXTERN_SMEM_ALIGNED(parakeet_dyn_smem, 1024);" in kp.source
      assert "parakeet_flash_store_p_swiz128(" in kp.source
      assert "cm_q" not in kp.source and "cm_k" not in kp.source
      assert "cm_p" not in kp.source and "cm_vt" not in kp.source
      assert "step_mbar" not in kp.source
      kfn = kp.extra.get("kernel_fn")
      assert isinstance(kfn, KernelFn)
      verify_kernel_ir(kfn)
      tcs = [s for s in walk_kernel_stmts(kfn.body) if isinstance(s, TileContract)]
      assert len(tcs) == 1
      tc = tcs[0]
      assert tc.atom_kind == want_mu and tc.mma_atom is not None
      assert (tc.mma_atom.m, tc.mma_atom.n, tc.mma_atom.k) == (64, 64, 8)
      assert tc.mma_atom.a_dtype == "float32"
      if want_mu == "wgmma":
        assert tc.mma_atom.kind == "wgmma_m64nNk8"
        assert tc.mma_atom.threads == 128
        assert tc.mma_atom.uses_tmem is False
      elif want_mu == "tcgen05":
        assert tc.mma_atom.kind == "tcgen05_1cta"
        assert tc.mma_atom.threads == 128
        assert tc.mma_atom.cta_group == 1
        assert tc.mma_atom.uses_tmem is True
        tmem_allocs = [s for s in kfn.body if isinstance(s, TmemAlloc)]
        assert len(tmem_allocs) == 1 and tmem_allocs[0].cols == 64 and tmem_allocs[0].acc_stages == 2
      if kfn.fallback_variant is not None:
        verify_kernel_ir(kfn.fallback_variant)
      got = np.asarray(causal_flash(q, k, v))

    scores_ref = (q @ k.T) * scale
    mask_ref = np.arange(seq)[None, :] <= np.arange(seq)[:, None]
    masked_ref = np.where(mask_ref, scores_ref, np.float32(-np.inf))
    mx_ref = np.max(masked_ref, axis=-1, keepdims=True)
    ex_ref = np.exp(masked_ref - mx_ref)
    ref = (ex_ref / np.sum(ex_ref, axis=-1, keepdims=True)) @ v
    np.testing.assert_allclose(got, ref, rtol=5e-3, atol=5e-3)
  finally:
    dev.profile = orig_profile
    _reset_cuda_backend()


@_SKIP_NON_POSIX
@pytest.mark.parametrize(
  "cc,modern_env,want_atom_kind,want_mma_kind,want_threads,want_tmem",
  [
    ((8, 0), "1", "mma_sync", "mma_sync_m16n8k8_tf32", 32, False),
    ((9, 0), "1", "wgmma", "wgmma_m64nNk8", 128, False),
    ((9, 0), "0", "mma_sync", "mma_sync_m16n8k8_tf32", 32, False),
    ((10, 0), "1", "tcgen05", "tcgen05_1cta", 128, True),
    ((10, 0), "0", "mma_sync", "mma_sync_m16n8k8_tf32", 32, False),
  ],
)
def test_flash_attention_kernel_ir_primary_and_fallback_mma_atoms(
  monkeypatch,
  cc: tuple[int, int],
  modern_env: str,
  want_atom_kind: str,
  want_mma_kind: str,
  want_threads: int,
  want_tmem: bool,
):
  """#811: Verify FlashAttention KernelIR TileContract.mma_atom across primary modern-MMA and fallback Ampere paths."""
  from parakeet.backends.kernel_ir import KernelFn, TileContract, walk_kernel_stmts
  from parakeet.backends.kernel_verify import verify_kernel_ir

  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  monkeypatch.setenv("PARAKEET_CUDA_MODERN_MMA", modern_env)
  _reset_cuda_backend()
  dev = CudaDevice.get()
  orig_profile = dev.profile
  dev.profile = TargetProfile.for_cuda_arch(cc, sm_count=4, tensor_cores=True)
  try:
    scale = np.float32(1.0 / np.sqrt(64))

    @par.jit
    def flash_fn(q, k, v):
      scores = (q @ k.T) * scale
      mx = np.max(scores, axis=-1, keepdims=True)
      ex = np.exp(scores - mx)
      return (ex / np.sum(ex, axis=-1, keepdims=True)) @ v

    rng = np.random.default_rng(811 + cc[0])
    q = (rng.standard_normal((64, 64)) * 0.25).astype(np.float32)
    k = (rng.standard_normal((64, 64)) * 0.25).astype(np.float32)
    v = (rng.standard_normal((64, 64)) * 0.25).astype(np.float32)

    with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=True):
      spec = flash_fn.specialize(q, k, v)
      mon_kps = [kn.device for kn in spec.module.kernels if kn.device is not None and kn.device.loop.monoidal_tile]
      assert mon_kps
      kfn = mon_kps[0].extra["kernel_fn"]
      assert isinstance(kfn, KernelFn)
      verify_kernel_ir(kfn)
      tcs = [s for s in walk_kernel_stmts(kfn.body) if isinstance(s, TileContract)]
      assert len(tcs) == 1
      tc = tcs[0]
      assert tc.atom_kind == want_atom_kind
      assert tc.mma_atom is not None
      assert tc.mma_atom.kind == want_mma_kind
      assert tc.mma_atom.threads == want_threads
      assert tc.mma_atom.uses_tmem is want_tmem
      if kfn.fallback_variant is not None:
        verify_kernel_ir(kfn.fallback_variant)
        fb_tcs = [s for s in walk_kernel_stmts(kfn.fallback_variant.body) if isinstance(s, TileContract)]
        assert len(fb_tcs) == 1 and fb_tcs[0].mma_atom is not None
  finally:
    dev.profile = orig_profile
    _reset_cuda_backend()
