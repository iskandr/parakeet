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
from parakeet.backends.gpu_modern_mma import (
  SMEM_DESC_SWIZZLE_128B,
  SMEM_DESC_SWIZZLE_128B_32B,
  WgmmaSmemDesc,
  _modern_mma_smem_layout,
  choose_tcgen05_config,
  choose_wgmma_config,
  emit_tcgen05_cuda_kernel,
  emit_wgmma_cuda_kernel,
  encode_smem_matrix_desc,
  select_cuda_matrix_unit_backend,
)
from parakeet.backends.gpu_schedule import select_tiled_variant_py
from parakeet.backends.gpu_tma import (
  CU_TENSOR_MAP_DATA_TYPE_TFLOAT32,
  CU_TENSOR_MAP_SWIZZLE_128B_ATOM_32B,
  validate_tma_descriptor_args,
)
from parakeet.backends.tiled_gpu import generate_tiled_gpu_kernel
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
