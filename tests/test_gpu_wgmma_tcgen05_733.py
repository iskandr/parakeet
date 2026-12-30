"""Tests for Issue #733: Hopper SM90a ``wgmma`` and Blackwell SM100a ``tcgen05``
+ multi-stage TMEM accumulator-ring matrix-unit lowering.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import types

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.cuda import (
  PRELUDE,
  SIM_SHIM_TILED,
  CudaDevice,
  CudaEmitter,
  CuPyDriver,
  SimulatorDriver,
  _trim_cuda_prelude,
)
from parakeet.backends.kernel_lower_monoidal import (
  emit_tcgen05_monoidal_qk_pv_helpers,
  emit_wgmma_monoidal_qk_pv_helpers,
  generate_monoidal_gpu_kernel,
)
from parakeet.backends.kernel_lower_tiled import (
  SMEM_DESC_SWIZZLE_32B,
  SMEM_DESC_SWIZZLE_64B,
  SMEM_DESC_SWIZZLE_128B,
  SMEM_DESC_SWIZZLE_128B_32B,
  SMEM_DESC_SWIZZLE_NONE,
  TCGEN05_ACC_F32,
  TCGEN05_DTYPE_BF16,
  TCGEN05_DTYPE_F16,
  TCGEN05_DTYPE_TF32,
  Tcgen05Config,
  WgmmaConfig,
  WgmmaSmemDesc,
  choose_tcgen05_config,
  choose_wgmma_config,
  emit_tcgen05_cuda_kernel,
  emit_wgmma_cuda_kernel,
  emit_wgmma_smem_desc_helper,
  encode_smem_matrix_desc,
  encode_tcgen05_inst_desc,
  generate_tiled_gpu_kernel,
  select_modern_mma_kind,
)
from parakeet.ndtypes import BFloat16, BufType, Float16, Float32
from parakeet.syntax import ir
from parakeet.syntax.ops import I
from parakeet.target import TargetProfile
from parakeet.transforms.contraction_layout import match_matrix_unit_plan

_SKIP_NON_POSIX = pytest.mark.skipif(os.name != "posix", reason="POSIX C++ toolchain required")


def _reset_cuda_backend() -> None:
  CudaDevice._instance = None
  par.api._backends.pop("cuda", None)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
  u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
  lsb = (u32 >> 16) & np.uint32(1)
  rounded = u32 + np.uint32(0x7FFF) + lsb
  return (rounded >> 16).astype(np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
  return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _build_gemm_loop(
  elt_type,
  *,
  m_const: int | None = None,
  n_const: int | None = None,
  k_const: int | None = None,
  fused_prologue_sin: bool = False,
  fused_prologue_cos_b: bool = False,
  fused_epilogue_tanh: bool = False,
  min_plus_semiring: bool = False,
  out_elt=None,
):
  """Construct a SharedTilePlan ParLoop for unit/codegen/simulator tests."""
  out_elt = elt_type if out_elt is None else out_elt
  m_v = ir.Const(m_const, I) if m_const is not None else ir.Var("M", I)
  n_v = ir.Const(n_const, I) if n_const is not None else ir.Var("N", I)
  k_v = ir.Const(k_const, I) if k_const is not None else ir.Var("K", I)
  i_v, j_v, kk_v = ir.Var("i", I), ir.Var("j", I), ir.Var("k", I)
  ri_v, rk_v = ir.Var("ri", I), ir.Var("rk", I)
  cj_v, ck_v = ir.Var("cj", I), ir.Var("ck", I)
  a_buf = ir.Var("a", BufType(elt_type))
  b_buf = ir.Var("b", BufType(elt_type))
  c_buf = ir.Var("c", BufType(out_elt))
  sh_a = ir.Var("sh_a", BufType(Float32))
  sh_b = ir.Var("sh_b", BufType(Float32))
  sv_a, sv_b = ir.Var("sv_a", Float32), ir.Var("sv_b", Float32)
  acc_a, acc_b, res_v = ir.Var("acc_a", Float32), ir.Var("acc_b", Float32), ir.Var("res", Float32)
  prod_v = ir.Var("prod", Float32)

  a_idx = ir.Prim("add", (ir.Prim("mul", (ri_v, k_v), I), rk_v), I)
  b_idx = ir.Prim("add", (ir.Prim("mul", (ck_v, n_v), I), cj_v), I)
  c_idx = ir.Prim("add", (ir.Prim("mul", (i_v, n_v), I), j_v), I)

  a_raw: ir.Expr = ir.Cast(ir.Load(a_buf, a_idx), Float32) if elt_type != Float32 else ir.Load(a_buf, a_idx)
  a_val: ir.Expr = ir.Prim("sin", (a_raw,), Float32) if fused_prologue_sin else a_raw
  b_raw: ir.Expr = ir.Cast(ir.Load(b_buf, b_idx), Float32) if elt_type != Float32 else ir.Load(b_buf, b_idx)
  b_val: ir.Expr = ir.Prim("cos", (b_raw,), Float32) if fused_prologue_cos_b else b_raw

  st_a = ir.TileStage(buf=sh_a, shape=(m_v, k_v), index=(ri_v, rk_v), body=[], value=a_val, scope=ir.Scope("sa"))
  st_b = ir.TileStage(buf=sh_b, shape=(n_v, k_v), index=(cj_v, ck_v), body=[], value=b_val, scope=ir.Scope("sb"))

  if min_plus_semiring:
    mixed_body = [ir.Assign(prod_v, ir.Prim("add", (sv_a, sv_b), Float32))]
    fold = ir.Fold(
      result=res_v,
      value=prod_v,
      a=acc_a,
      b=acc_b,
      combine=[],
      combined=ir.Prim("min", (acc_a, acc_b), Float32),
      init=ir.Const(float("inf"), Float32),
      op="min",
    )
  else:
    mixed_body = [ir.Assign(prod_v, ir.Prim("mul", (sv_a, sv_b), Float32))]
    fold = ir.Fold(
      result=res_v,
      value=prod_v,
      a=acc_a,
      b=acc_b,
      combine=[],
      combined=ir.Prim("add", (acc_a, acc_b), Float32),
      init=ir.Const(0.0, Float32),
      op="add",
    )

  par_scope = ir.Scope("par")
  red = ir.IndexReduce(shape=(k_v,), index=(kk_v,), body=[], folds=[fold], scope=ir.Scope("red"), home=par_scope)
  out_val: ir.Expr = ir.Prim("tanh", (res_v,), Float32) if fused_epilogue_tanh else res_v
  if out_elt != Float32:
    out_val = ir.Cast(out_val, out_elt)
  stplan = ir.SharedTilePlan(
    shape=(m_v, n_v),
    index=(i_v, j_v),
    before=[],
    reduce=red,
    after=[ir.Store(c_buf, c_idx, out_val)],
    stages=[st_a, st_b],
    stage_sides=("row", "col"),
    stage_vars=(sv_a, sv_b),
    mixed_body=mixed_body,
    mixed_folds=[fold],
  )
  loop = ir.ParLoop(
    total=ir.Prim("mul", (m_v, n_v), I),
    nchunks=ir.Const(1, I),
    chunk=ir.Var("c", I),
    start=ir.Var("s", I),
    stop=ir.Var("e", I),
    body=[],
    scope=par_scope,
    shared_tile=stplan,
  )
  free = [v for v in (m_v, n_v, k_v) if isinstance(v, ir.Var)] + [a_buf, b_buf, c_buf]
  return loop, free


# ---------------------------------------------------------------------------
# 1. SMEM Matrix Descriptor & Instruction Descriptor Unit Tests
# ---------------------------------------------------------------------------


def test_encode_smem_matrix_desc_bit_layout_and_roundtrip():
  # Swizzle encoding: 0=none / 1=128B / 2=64B / 3=32B at bits [62..63]
  assert SMEM_DESC_SWIZZLE_NONE == 0
  assert SMEM_DESC_SWIZZLE_128B == 1
  assert SMEM_DESC_SWIZZLE_64B == 2
  assert SMEM_DESC_SWIZZLE_32B == 3

  for swiz_in, exp_bits in (
    (0, 0),
    ("none", 0),
    (1, 1),
    ("128B", 1),
    (2, 2),
    ("64B", 2),
    (3, 3),
    ("32B", 3),
  ):
    d = encode_smem_matrix_desc(0x1200, 128, 1024, swiz_in, base_offset=3, version=1)
    assert (d & 0x3FFF) == (0x1200 >> 4)
    assert ((d >> 16) & 0x3FFF) == (128 >> 4)
    assert ((d >> 32) & 0x3FFF) == (1024 >> 4)
    assert ((d >> 46) & 0x7) == 1
    assert ((d >> 49) & 0x7) == 3
    assert ((d >> 62) & 0x3) == exp_bits

    spec = WgmmaSmemDesc(0x1200, 128, 1024, exp_bits, base_offset=3, version=1)
    assert spec.encode() == d
    assert WgmmaSmemDesc.decode(d) == spec

  # Misaligned addresses/strides and unknown swizzle modes rejected cleanly
  with pytest.raises(ValueError):
    encode_smem_matrix_desc(0x1004, 128, 1024, "128B")
  with pytest.raises(ValueError):
    encode_smem_matrix_desc(0x1000, 12, 1024, "128B")
  with pytest.raises(ValueError):
    encode_smem_matrix_desc(0x1000, 128, 24, "128B")
  with pytest.raises(ValueError):
    encode_smem_matrix_desc(0x1000, 128, 1024, "256B")

  # Blackwell tcgen05 32-bit instruction descriptor fields
  id_bf16 = encode_tcgen05_inst_desc(128, 128, "bfloat16", a_major=0, b_major=1)
  assert ((id_bf16 >> 4) & 0x3) == TCGEN05_ACC_F32
  assert ((id_bf16 >> 7) & 0x7) == TCGEN05_DTYPE_BF16
  assert ((id_bf16 >> 10) & 0x7) == TCGEN05_DTYPE_BF16
  assert ((id_bf16 >> 15) & 0x1) == 0
  assert ((id_bf16 >> 16) & 0x1) == 1
  assert ((id_bf16 >> 17) & 0x3F) == (128 >> 3)
  assert ((id_bf16 >> 24) & 0x1F) == (128 >> 4)

  id_f16_2sm = encode_tcgen05_inst_desc(256, 128, "float16", a_major=1, b_major=0)
  assert ((id_f16_2sm >> 7) & 0x7) == TCGEN05_DTYPE_F16
  assert ((id_f16_2sm >> 24) & 0x1F) == (256 >> 4)

  id_tf32 = encode_tcgen05_inst_desc(128, 64, "float32")
  assert ((id_tf32 >> 7) & 0x7) == TCGEN05_DTYPE_TF32
  assert ((id_tf32 >> 17) & 0x3F) == (64 >> 3)


@_SKIP_NON_POSIX
def test_cpp_parakeet_make_smem_desc_matches_python_reference(tmp_path):
  """#808: Compile the exact production _CUDA_PRELUDE_MODERN_MMA and simulator shim bodies
  as C++ and verify exact 64-bit parity against the independent Python reference encoder."""
  from parakeet.backends import cuda as cuda_mod

  # Single shared body powers device prelude, simulator shim, and emit_wgmma_smem_desc_helper().
  dev_helper = emit_wgmma_smem_desc_helper(qualifier="__device__ __forceinline__", include_device_asm=True)
  sim_helper = emit_wgmma_smem_desc_helper(qualifier="static inline", include_device_asm=False)
  assert dev_helper in cuda_mod._CUDA_PRELUDE_MODERN_MMA
  assert sim_helper in cuda_mod.SIM_SHIM_TILED

  # Prelude trimming must retain _CUDA_PRELUDE_MODERN_MMA when referenced and drop it otherwise.
  used_src = (
    cuda_mod.PRELUDE + '\nextern "C" __global__ void k() { (void)parakeet_make_smem_desc(0u, 16u, 1024u, 1u); }\n'
  )
  unused_src = cuda_mod.PRELUDE + '\nextern "C" __global__ void k() {}\n'
  assert "parakeet_make_smem_desc(" in _trim_cuda_prelude(used_src)
  assert "parakeet_make_smem_desc(" not in _trim_cuda_prelude(unused_src)

  cxx = os.environ.get("CXX", "c++")
  cpp = tmp_path / "desc_test.cpp"
  so = tmp_path / "desc_test.so"
  # Compile the exact production _CUDA_PRELUDE_MODERN_MMA section (without PARAKEET_CUDA_SIMULATE,
  # so #ifndef PARAKEET_CUDA_SIMULATE is active and tests the exact production bit-packing body).
  cpp.write_text(
    "#define __device__ static\n"
    "#define __forceinline__ inline\n"
    + cuda_mod._CUDA_PRELUDE_MODERN_MMA
    + '\nextern "C" unsigned long long test_make_desc('
    "unsigned int addr, unsigned int lbo, unsigned int sbo, unsigned int swiz, unsigned int ver, unsigned int boff) {\n"
    "  return parakeet_make_smem_desc(addr, lbo, sbo, swiz, ver, boff);\n"
    "}\n"
  )
  proc = subprocess.run(
    [cxx, "-std=c++14", "-O1", "-shared", "-fPIC", str(cpp), "-o", str(so)],
    capture_output=True,
    text=True,
    check=False,
  )
  assert proc.returncode == 0, proc.stderr
  lib = ctypes.CDLL(str(so))
  lib.test_make_desc.restype = ctypes.c_uint64
  lib.test_make_desc.argtypes = [ctypes.c_uint32] * 6

  cases = [
    (0x0000, 16, 1024, 1, 0, 0),
    (0x4080, 128, 512, 2, 0, 2),
    (0x18F00, 16, 256, 3, 1, 5),
    (0x3FFF0, 16, 2048, 0, 1, 7),
    (0x2000, 16, 1024, SMEM_DESC_SWIZZLE_128B_32B, 1, 3),
  ]
  for addr, lbo, sbo, swiz, ver, boff in cases:
    got = int(lib.test_make_desc(addr, lbo, sbo, swiz, ver, boff))
    ref = encode_smem_matrix_desc(addr, lbo, sbo, swiz, base_offset=boff, version=ver)
    assert got == ref


# ---------------------------------------------------------------------------
# 2. Config Solvers: choose_wgmma_config & choose_tcgen05_config
# ---------------------------------------------------------------------------


def test_choose_wgmma_config_across_dtypes_and_shapes():
  sm80 = TargetProfile.for_cuda_arch((8, 0), tensor_cores=True)
  sm90 = TargetProfile.for_cuda_arch((9, 0), tensor_cores=True)
  sm100 = TargetProfile.for_cuda_arch((10, 0), tensor_cores=True)
  metal = TargetProfile.for_device("metal", 256 * 1024)

  assert choose_wgmma_config(None, "bfloat16") is None
  assert choose_wgmma_config(sm80, "bfloat16") is None
  assert choose_wgmma_config(sm100, "bfloat16") is None
  assert choose_wgmma_config(metal, "float32") is None
  assert select_modern_mma_kind(sm80, "bfloat16") is None
  assert select_modern_mma_kind(sm90, "bfloat16") == "wgmma"
  assert select_modern_mma_kind(sm100, "bfloat16") == "tcgen05"

  # BF16 / FP16 shapes: m64n64k16, m64n128k16, m64n256k16
  for dt in ("float16", "bfloat16"):
    c_small = choose_wgmma_config(sm90, dt, m_hi=64, n_hi=64, k_hi=128)
    assert isinstance(c_small, WgmmaConfig)
    assert c_small.wgmma_shape == (64, 64, 16)
    assert c_small.threads == 128
    assert c_small.acc_regs_per_thread == 32

    c_std = choose_wgmma_config(sm90, dt)
    assert c_std is not None
    assert c_std.wgmma_shape == (64, 128, 16)
    assert (c_std.bm, c_std.bn, c_std.bk) == (128, 128, 64)
    assert c_std.threads == 256
    assert c_std.acc_regs_per_thread == 64
    assert c_std.pipeline.in_stages == 7
    assert c_std.pipeline.barrier_kind == "mbarrier"

    c_wide = choose_wgmma_config(sm90, dt, m_hi=64, n_hi=256, k_hi=256)
    assert c_wide is not None
    assert c_wide.wgmma_shape == (64, 256, 16)
    assert c_wide.acc_regs_per_thread == 128
    assert c_wide.threads == 128

  # TF32 shapes: m64n64k8 and m64n128k8
  c_tf32_64 = choose_wgmma_config(sm90, "float32", m_hi=64, n_hi=64)
  assert c_tf32_64 is not None
  assert c_tf32_64.wgmma_shape == (64, 64, 8)
  assert c_tf32_64.acc_regs_per_thread == 32

  c_tf32_128 = choose_wgmma_config(sm90, "float32", m_hi=256, n_hi=256)
  assert c_tf32_128 is not None
  assert c_tf32_128.wgmma_shape == (64, 128, 8)
  assert c_tf32_128.bk == 32
  assert c_tf32_128.acc_regs_per_thread == 64


def test_choose_tcgen05_config_1sm_2sm_and_tmem_ring():
  sm80 = TargetProfile.for_cuda_arch((8, 0), tensor_cores=True)
  sm90 = TargetProfile.for_cuda_arch((9, 0), tensor_cores=True)
  sm100 = TargetProfile.for_cuda_arch((10, 0), tensor_cores=True)

  assert choose_tcgen05_config(None, "bfloat16") is None
  assert choose_tcgen05_config(sm80, "bfloat16") is None
  assert choose_tcgen05_config(sm90, "bfloat16") is None

  # Dynamic shape -> single-CTA 128x128 with single-stage TMEM (128 cols) for single-tile CTA,
  # and ACC_STAGES=4 (512 cols) only when persistent_tiles=True!
  c_dyn = choose_tcgen05_config(sm100, "bfloat16")
  assert isinstance(c_dyn, Tcgen05Config)
  assert c_dyn.cta_group == 1
  assert (c_dyn.bm, c_dyn.bn, c_dyn.bk) == (128, 128, 64)
  assert c_dyn.tcgen05_shape == (128, 128, 16)
  assert c_dyn.acc_stages == 1
  assert c_dyn.tmem_columns_used == 128
  assert c_dyn.acc_stage_stride_cols == 128
  assert c_dyn.cluster_shape == (1, 1)

  c_dyn_p = choose_tcgen05_config(sm100, "bfloat16", persistent_tiles=True)
  assert c_dyn_p is not None and c_dyn_p.acc_stages == 4 and c_dyn_p.tmem_columns_used == 512

  # Small M=64, N=128 -> single-CTA 64x128, single-stage 128 cols (persistent_tiles=True -> 4 stages)
  c_64 = choose_tcgen05_config(sm100, "float16", m_hi=64, n_hi=128, k_hi=128)
  assert c_64 is not None
  assert c_64.cta_group == 1
  assert c_64.tcgen05_shape == (64, 128, 16)
  assert c_64.acc_stages == 1
  assert c_64.tmem_columns_used == 128
  assert choose_tcgen05_config(sm100, "float16", m_hi=64, n_hi=128, k_hi=128, persistent_tiles=True).acc_stages == 4

  # Two-SM cooperative MMA (M=256, N=128) is opt-in (allow_2sm=True or force_cta_group=2)
  assert choose_tcgen05_config(sm100, "bfloat16", m_hi=256, n_hi=128, k_hi=256).cta_group == 1
  c_2sm = choose_tcgen05_config(sm100, "bfloat16", m_hi=256, n_hi=128, k_hi=256, allow_2sm=True)
  assert c_2sm is not None
  assert c_2sm.cta_group == 2
  assert c_2sm.bm == 128
  assert c_2sm.bn == 128
  assert c_2sm.tcgen05_shape == (256, 128, 16)
  assert c_2sm.cluster_shape == (2, 1)
  assert c_2sm.acc_stages == 1
  assert c_2sm.tmem_columns_used == 128

  # Wide N=256 with large K=1024 -> 256 cols single-stage (persistent_tiles=True -> ACC_STAGES=2, 512 cols)
  c_wide = choose_tcgen05_config(sm100, "bfloat16", m_hi=256, n_hi=256, k_hi=1024, allow_2sm=True)
  assert c_wide is not None
  assert c_wide.cta_group == 2
  assert c_wide.bn == 256
  assert c_wide.acc_stages == 1
  assert c_wide.tmem_columns_used == 256
  assert c_wide.acc_stage_stride_cols == 256
  c_wide_p = choose_tcgen05_config(
    sm100, "bfloat16", m_hi=256, n_hi=256, k_hi=1024, allow_2sm=True, persistent_tiles=True
  )
  assert c_wide_p is not None and c_wide_p.acc_stages == 2 and c_wide_p.tmem_columns_used == 512

  # TF32 on SM100 -> tcgen05_k == 8, cta_group == 1 (only cta scope in matrix_units for f32)
  c_tf32 = choose_tcgen05_config(sm100, "float32", m_hi=256, n_hi=128, k_hi=128)
  assert c_tf32 is not None
  assert c_tf32.cta_group == 1
  assert c_tf32.tcgen05_shape == (128, 128, 8)
  assert c_tf32.acc_stages == 1
  assert c_tf32.tmem_columns_used == 128


# ---------------------------------------------------------------------------
# 3. Codegen Inspection & Arch-Accelerated Compilation Tests
# ---------------------------------------------------------------------------


def test_codegen_sm90a_wgmma_sm100a_tcgen05_sm80_unchanged_and_semirings():
  sm80 = TargetProfile.for_cuda_arch((8, 0), tensor_cores=True)
  sm90 = TargetProfile.for_cuda_arch((9, 0), tensor_cores=True)
  sm100 = TargetProfile.for_cuda_arch((10, 0), tensor_cores=True)

  # A. BF16 GEMM + fused tanh epilogue
  loop_bf, free_bf = _build_gemm_loop(BFloat16, fused_epilogue_tanh=True)

  # SM80: strictly mma.sync (wmma), arch_accelerated=False, modern prelude trimmed
  kp80 = generate_tiled_gpu_kernel(loop_bf, free_bf, "cuda", CudaEmitter(), PRELUDE, profile=sm80, allow_blas=False)
  assert kp80 is not None
  assert kp80.extra["tiled"]["matrix_unit"] == "wmma"
  assert not kp80.extra.get("arch_accelerated", False)
  assert not kp80.extra["tiled"].get("arch_accelerated", False)
  trimmed80 = _trim_cuda_prelude(kp80.source)
  assert "mma.sync.aligned.m16n8k16" in trimmed80
  assert "wgmma." not in trimmed80
  assert "tcgen05." not in trimmed80
  assert "parakeet_make_smem_desc" not in trimmed80

  # Default (allow_modern_mma=None, env unset): both SM90a (wgmma) and SM100a (tcgen05)
  # auto-promote verified WS-TMA paths (warp_specialized=None/True) while keeping non-TMA
  # (warp_specialized=False) on TargetProfile-adapted WMMA.
  kp90_nonws = generate_tiled_gpu_kernel(
    loop_bf, free_bf, "cuda", CudaEmitter(), PRELUDE, profile=sm90, allow_blas=False, warp_specialized=False
  )
  assert kp90_nonws is not None and kp90_nonws.extra["tiled"]["matrix_unit"] == "wmma"
  kp90_def = generate_tiled_gpu_kernel(
    loop_bf, free_bf, "cuda", CudaEmitter(), PRELUDE, profile=sm90, allow_blas=False, warp_specialized=None
  )
  assert kp90_def is not None and kp90_def.extra["tiled"]["matrix_unit"] == "wgmma"
  assert kp90_def.extra["tiled"]["uses_tma"] is True
  kp100_nonws = generate_tiled_gpu_kernel(
    loop_bf, free_bf, "cuda", CudaEmitter(), PRELUDE, profile=sm100, allow_blas=False, warp_specialized=False
  )
  assert kp100_nonws is not None and kp100_nonws.extra["tiled"]["matrix_unit"] == "wmma"
  kp100_def = generate_tiled_gpu_kernel(
    loop_bf, free_bf, "cuda", CudaEmitter(), PRELUDE, profile=sm100, allow_blas=False, warp_specialized=None
  )
  assert kp100_def is not None and kp100_def.extra["tiled"]["matrix_unit"] == "tcgen05"
  assert kp100_def.extra["tiled"]["uses_tma"] is True

  # SM90a: Hopper wgmma (opt-in allow_modern_mma=True)
  kp90 = generate_tiled_gpu_kernel(
    loop_bf, free_bf, "cuda", CudaEmitter(), PRELUDE, profile=sm90, allow_blas=False, allow_modern_mma=True
  )
  assert kp90 is not None
  tm90 = kp90.extra["tiled"]
  assert tm90["matrix_unit"] == "wgmma"
  assert tm90["wgmma_shape"] == (64, 128, 16)
  assert tm90["arch_accelerated"] is True
  assert kp90.extra["arch_accelerated"] is True
  trimmed90 = _trim_cuda_prelude(kp90.source)
  for tok in (
    "fence.proxy.async.shared::cta;",
    "wgmma.fence.sync.aligned;",
    "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16",
    "wgmma.commit_group.sync.aligned;",
    "wgmma.wait_group.sync.aligned 0;",
    "parakeet_make_smem_desc(",
    "tanh",
  ):
    assert tok in trimmed90

  # SM100a: Blackwell tcgen05 (1-CTA dynamic, single-stage 128-col TMEM for single-tile CTA)
  kp100 = generate_tiled_gpu_kernel(
    loop_bf, free_bf, "cuda", CudaEmitter(), PRELUDE, profile=sm100, allow_blas=False, allow_modern_mma=True
  )
  assert kp100 is not None
  tm100 = kp100.extra["tiled"]
  assert tm100["matrix_unit"] == "tcgen05"
  assert tm100["cta_group"] == 1
  assert tm100["acc_stages"] == 1
  assert tm100["tmem_columns_used"] == 128
  assert tm100["tcgen05_shape"] == (128, 128, 16)
  assert tm100["arch_accelerated"] is True
  assert kp100.extra["arch_accelerated"] is True
  trimmed100 = _trim_cuda_prelude(kp100.source)
  for tok in (
    "fence.proxy.async.shared::cta;",
    "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32",
    '"r"(128u)',
    "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned",
    "tcgen05.mma.cta_group::1.kind::f16",
    "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64",
    "tcgen05.fence::after_thread_sync;",
    "tcgen05.ld.sync.aligned.16x256b.x8.b32",
    "(parakeet_ep_warp * 32 + parakeet_mp * 16)",
    "tcgen05.wait::ld.sync.aligned;",
    "tcgen05.dealloc.cta_group::1.sync.aligned.b32",
    "parakeet_acc_full_mbar[1]",
    "parakeet_acc_empty_mbar[1]",
    "PARAKEET_ACC_STAGES = 1",
    "tanh",
  ):
    assert tok in trimmed100
  assert "++parakeet_acc_stage" not in trimmed100

  # SM100a: Blackwell 2-SM cooperative tcgen05 (M=256, N=128 -> explicit force_cta_group=2 + leader-only MMA + cluster init fence!)
  loop_2sm, free_2sm = _build_gemm_loop(BFloat16, m_const=256, n_const=128, k_const=128)
  mm_2sm = match_matrix_unit_plan(loop_2sm.shared_tile)
  assert mm_2sm is not None
  cfg_2sm = choose_tcgen05_config(sm100, "bfloat16", m_hi=256, n_hi=128, k_hi=128, force_cta_group=2)
  kp_2sm = emit_tcgen05_cuda_kernel(
    loop_2sm,
    loop_2sm.shared_tile,
    free_2sm,
    CudaEmitter(),
    PRELUDE,
    *mm_2sm,
    profile=sm100,
    mma_dtype="bfloat16",
    allow_blas=False,
    config=cfg_2sm,
  )
  assert kp_2sm is not None
  tm_2sm = kp_2sm.extra["tiled"]
  assert tm_2sm["matrix_unit"] == "tcgen05"
  assert tm_2sm["cta_group"] == 2
  assert tm_2sm["tcgen05_shape"] == (256, 128, 16)
  assert tm_2sm["cluster_shape"] == (2, 1)
  assert tm_2sm["acc_stages"] == 1
  assert tm_2sm["tmem_columns_used"] == 128
  for tok in (
    "parakeet_fence_mbarrier_init_cluster();",
    "(parakeet_tmem_cta_rank & 1u) == 0u",
    "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32",
    "tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned",
    "tcgen05.mma.cta_group::2.kind::f16",
    "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64",
    "parakeet_tmem_dealloc_mbar",
    "parakeet_mbarrier_arrive_cluster(&parakeet_tmem_dealloc_mbar",
    "tcgen05.dealloc.cta_group::2.sync.aligned.b32",
  ):
    assert tok in kp_2sm.source

  # allow_modern_mma=False cleanly falls back to wmma on SM90/SM100
  kp90_fb = generate_tiled_gpu_kernel(
    loop_bf, free_bf, "cuda", CudaEmitter(), PRELUDE, profile=sm90, allow_blas=False, allow_modern_mma=False
  )
  assert kp90_fb is not None
  assert kp90_fb.extra["tiled"]["matrix_unit"] == "wmma"

  # B. Non-MMA custom semiring (min_plus) stays cleanly on general SIMT path on SM90a and SM100a
  loop_mp, free_mp = _build_gemm_loop(Float32, min_plus_semiring=True)
  for prof in (sm90, sm100):
    kp_mp = generate_tiled_gpu_kernel(loop_mp, free_mp, "cuda", CudaEmitter(), PRELUDE, profile=prof, allow_blas=False)
    assert kp_mp is not None
    assert "matrix_unit" not in kp_mp.extra["tiled"]
    assert "wgmma." not in kp_mp.source
    assert "tcgen05." not in kp_mp.source

  # C. Monoidal QK/PV helper builders emit valid SM90a wgmma & SM100a tcgen05 PTX
  wgmma_helpers = emit_wgmma_monoidal_qk_pv_helpers("float32")
  assert "wgmma.mma_async.sync.aligned.m64n64k8.f32.tf32.tf32" in wgmma_helpers
  assert "parakeet_wgmma_flash_qk_64x64" in wgmma_helpers
  assert "parakeet_wgmma_flash_pv_64x64" in wgmma_helpers

  tc_helpers = emit_tcgen05_monoidal_qk_pv_helpers("float32")
  assert "tcgen05.mma.cta_group::1.kind::tf32" in tc_helpers
  assert "tcgen05.ld.sync.aligned.16x256b.x8.b32" in tc_helpers
  assert "parakeet_tcgen05_flash_qk_64x64" in tc_helpers
  assert "parakeet_tcgen05_flash_pv_64x64" in tc_helpers


def test_cupy_driver_targets_sm90a_and_sm100a_for_arch_accelerated_plans():
  """Verify CuPyDriver routes arch_accelerated=True kernels to sm_90a / sm_100a."""
  for cc, want_arch in (((9, 0), "sm_90a"), ((10, 0), "sm_100a")):
    prof = TargetProfile.for_cuda_arch(cc, tensor_cores=True)
    assert prof.nvrtc_arch(accelerated=True) == want_arch
    assert prof.nvrtc_arch(accelerated=False) == want_arch[:-1]

    drv = object.__new__(CuPyDriver)
    drv.profile = prof
    assert drv._target_arch(accelerated=True) == want_arch
    assert drv._target_arch(accelerated=False) == want_arch[:-1]

    # Verify compile() passes arch_accelerated=True when tiled["arch_accelerated"] is set
    seen_aa: list[bool] = []
    fake_mod = types.SimpleNamespace(get_function=lambda name: f"fn:{name}")
    drv._compiled_cache = {}
    drv._cache_lock = __import__("threading").Lock()
    drv.nvrtc_compiled_count = 0
    drv._effective_compiler = lambda: "nvrtc"
    drv._load_binary_module = lambda _b: fake_mod

    def _fake_nvrtc(_code, *, approx_math=False, arch_accelerated=False):
      seen_aa.append(bool(arch_accelerated))
      return b"FAKE_CUBIN"

    drv._compile_nvrtc_binary = _fake_nvrtc
    loop, free = _build_gemm_loop(BFloat16)
    kp = generate_tiled_gpu_kernel(
      loop, free, "cuda", CudaEmitter(), PRELUDE, profile=prof, allow_blas=False, allow_modern_mma=True
    )
    assert kp is not None
    drv.compile(kp)
    assert seen_aa == [True]


# ---------------------------------------------------------------------------
# 4. End-to-End PARAKEET_CUDA_SIMULATE=1 Numerical Parity Tests (SM90a & SM100a)
# ---------------------------------------------------------------------------


@_SKIP_NON_POSIX
@pytest.mark.parametrize("cc,want_mu", [((9, 0), "wgmma"), ((10, 0), "tcgen05")])
@pytest.mark.parametrize("shape", [(128, 128, 64), (73, 67, 53)])
def test_cuda_sim_modern_mma_bf16_parity(cc: tuple[int, int], want_mu: str, shape: tuple[int, int, int]):
  """Execute emitted SM90a wgmma and SM100a tcgen05 BF16 kernels end-to-end in SimulatorDriver."""
  m_dim, n_dim, k_dim = shape
  drv = SimulatorDriver()
  prof = TargetProfile.for_cuda_arch(cc, sm_count=4, tensor_cores=True)
  rng = np.random.default_rng(7330 + cc[0] * 100 + m_dim)

  loop, free = _build_gemm_loop(BFloat16)
  kp = generate_tiled_gpu_kernel(
    loop, free, "cuda", CudaEmitter(), PRELUDE, profile=prof, allow_blas=False, allow_modern_mma=True
  )
  assert kp is not None
  assert kp.extra["tiled"]["matrix_unit"] == want_mu
  assert kp.extra["arch_accelerated"] is True
  lib = drv.compile(kp)

  a_u16 = _f32_to_bf16_u16((rng.standard_normal((m_dim, k_dim)) * 0.2).astype(np.float32))
  b_u16 = _f32_to_bf16_u16((rng.standard_normal((k_dim, n_dim)) * 0.2).astype(np.float32))
  c_u16 = np.zeros((m_dim, n_dim), dtype=np.uint16)
  flag = np.zeros(1, dtype=np.int32)
  info = np.zeros(4, dtype=np.int64)

  bm, bn = kp.extra["tiled"]["bm"], kp.extra["tiled"]["bn"]
  nblocks = ((m_dim + bm - 1) // bm) * ((n_dim + bn - 1) // bn)
  drv.launch(lib, kp, nblocks, [m_dim * n_dim, 1, m_dim, n_dim, k_dim, flag, info, a_u16, b_u16, c_u16])
  assert int(flag[0]) == 0

  ref = _bf16_u16_to_f32(_f32_to_bf16_u16(_bf16_u16_to_f32(a_u16) @ _bf16_u16_to_f32(b_u16)))
  np.testing.assert_allclose(_bf16_u16_to_f32(c_u16), ref, atol=2e-2, rtol=2e-2)


@_SKIP_NON_POSIX
def test_cuda_sim_tcgen05_cta_group_2_end_to_end_parity():
  """Execute SM100a Blackwell 2-SM cooperative tcgen05 (cta_group=2, 256x128) in SimulatorDriver."""
  drv = SimulatorDriver()
  prof = TargetProfile.for_cuda_arch((10, 0), sm_count=4, tensor_cores=True)
  rng = np.random.default_rng(7332)
  m_dim, n_dim, k_dim = 256, 128, 96

  loop, free = _build_gemm_loop(BFloat16, m_const=m_dim, n_const=n_dim, k_const=k_dim)
  mm_2sm = match_matrix_unit_plan(loop.shared_tile)
  assert mm_2sm is not None
  cfg_2sm = choose_tcgen05_config(prof, "bfloat16", m_hi=m_dim, n_hi=n_dim, k_hi=k_dim, force_cta_group=2)
  kp = emit_tcgen05_cuda_kernel(
    loop,
    loop.shared_tile,
    free,
    CudaEmitter(),
    PRELUDE,
    *mm_2sm,
    profile=prof,
    mma_dtype="bfloat16",
    allow_blas=False,
    config=cfg_2sm,
  )
  assert kp is not None
  tm = kp.extra["tiled"]
  assert tm["matrix_unit"] == "tcgen05"
  assert tm["cta_group"] == 2
  assert tm["tcgen05_shape"] == (256, 128, 16)
  assert tm["acc_stages"] == 1
  assert tm["tmem_columns_used"] == 128

  lib = drv.compile(kp)
  a_u16 = _f32_to_bf16_u16((rng.standard_normal((m_dim, k_dim)) * 0.15).astype(np.float32))
  b_u16 = _f32_to_bf16_u16((rng.standard_normal((k_dim, n_dim)) * 0.15).astype(np.float32))
  c_u16 = np.zeros((m_dim, n_dim), dtype=np.uint16)
  flag = np.zeros(1, dtype=np.int32)
  info = np.zeros(4, dtype=np.int64)

  nblocks = ((m_dim + tm["bm"] - 1) // tm["bm"]) * ((n_dim + tm["bn"] - 1) // tm["bn"])
  assert nblocks == 2
  drv.launch(lib, kp, nblocks, [m_dim * n_dim, 1, flag, info, a_u16, b_u16, c_u16])
  assert int(flag[0]) == 0

  ref = _bf16_u16_to_f32(_f32_to_bf16_u16(_bf16_u16_to_f32(a_u16) @ _bf16_u16_to_f32(b_u16)))
  np.testing.assert_allclose(_bf16_u16_to_f32(c_u16), ref, atol=2e-2, rtol=2e-2)


@_SKIP_NON_POSIX
@pytest.mark.parametrize("cc,want_mu", [((9, 0), "wgmma"), ((10, 0), "tcgen05")])
def test_cuda_sim_modern_mma_fp16_tf32_prologues_epilogues_and_batched(monkeypatch, cc: tuple[int, int], want_mu: str):
  """Run @par.jit FP16, TF32, odd-shape, fused prologue, fused tanh/gelu+residual epilogue,
  and 3D batched contractions end-to-end through CudaPlanner + SimulatorDriver."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  monkeypatch.setenv("PARAKEET_CUDA_MODERN_MMA", "1")
  _reset_cuda_backend()
  dev = CudaDevice.get()
  orig_profile = dev.profile
  dev.profile = TargetProfile.for_cuda_arch(cc, sm_count=4, tensor_cores=True)
  try:
    rng = np.random.default_rng(7340 + cc[0])

    @par.jit
    def gemm_f16(a, b):
      return a @ b

    @par.jit
    def gemm_tf32(a, b):
      return a @ b

    @par.jit
    def gemm_nt(a, b):
      return a @ b.T

    @par.jit
    def gemm_fused_prologue(a, b):
      return np.sin(a) @ np.cos(b)

    @par.jit
    def gemm_fused_tanh_bias(a, b, bias):
      return np.tanh(a @ b + bias)

    @par.jit
    def gemm_fused_gelu_res(a, b, res):
      x = a @ b
      g = 0.5 * x * (1.0 + np.tanh(0.79788456 * (x + 0.044715 * x * x * x)))
      return g + res

    @par.jit
    def batched_gemm(a, b):
      return a @ b

    opts = dict(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=True)

    # 1. FP16 odd shape (73 x 53) @ (53 x 67) + aligned (64 x 64) @ (64 x 64)
    for m, n, k in ((64, 64, 64), (73, 67, 53)):
      a16 = (rng.standard_normal((m, k)) * 0.2).astype(np.float16)
      b16 = (rng.standard_normal((k, n)) * 0.2).astype(np.float16)
      with par.options(**opts):
        spec16 = gemm_f16.specialize(a16, b16)
        kp16 = spec16.module.kernels[0].device
        assert kp16.extra["tiled"]["matrix_unit"] == want_mu
        assert kp16.extra["arch_accelerated"] is True
        got16 = np.asarray(gemm_f16(a16, b16))
      ref16 = (a16.astype(np.float32) @ b16.astype(np.float32)).astype(np.float16)
      np.testing.assert_allclose(got16.astype(np.float32), ref16.astype(np.float32), rtol=2e-2, atol=2e-2)

    # 2. TF32 odd shape (73 x 53) @ (53 x 67) & NT layout (73 x 53) @ (67 x 53).T
    a32 = (rng.standard_normal((73, 53)) * 0.2).astype(np.float32)
    b32 = (rng.standard_normal((53, 67)) * 0.2).astype(np.float32)
    b32_nt = (rng.standard_normal((67, 53)) * 0.2).astype(np.float32)
    bias = (rng.standard_normal((1, 67)) * 0.1).astype(np.float32)
    res = (rng.standard_normal((73, 67)) * 0.1).astype(np.float32)

    with par.options(**opts):
      kp32 = gemm_tf32.specialize(a32, b32).module.kernels[0].device
      assert kp32.extra["tiled"]["matrix_unit"] == want_mu
      got32 = np.asarray(gemm_tf32(a32, b32))

      got_nt = np.asarray(gemm_nt(a32, b32_nt))

      # 3. Fused prologue: sin(a) @ cos(b)
      pro_kps = [
        k.device
        for k in gemm_fused_prologue.specialize(a32, b32).module.kernels
        if k.device is not None and "tiled" in k.device.extra
      ]
      assert pro_kps and pro_kps[0].extra["tiled"]["matrix_unit"] == want_mu
      got_pro = np.asarray(gemm_fused_prologue(a32, b32))

      # 4. Fused epilogues: tanh(a @ b + bias) and gelu(a @ b) + residual
      ep1_kps = [
        k.device
        for k in gemm_fused_tanh_bias.specialize(a32, b32, bias).module.kernels
        if k.device is not None and "tiled" in k.device.extra
      ]
      assert ep1_kps and ep1_kps[0].extra["tiled"]["matrix_unit"] == want_mu
      assert "tanh" in _trim_cuda_prelude(ep1_kps[0].source)
      got_ep1 = np.asarray(gemm_fused_tanh_bias(a32, b32, bias))

      ep2_kps = [
        k.device
        for k in gemm_fused_gelu_res.specialize(a32, b32, res).module.kernels
        if k.device is not None and "tiled" in k.device.extra
      ]
      assert ep2_kps and ep2_kps[0].extra["tiled"]["matrix_unit"] == want_mu
      assert "tanh" in _trim_cuda_prelude(ep2_kps[0].source)
      got_ep2 = np.asarray(gemm_fused_gelu_res(a32, b32, res))

      # 5. Batched 3D contraction (3, 73, 53) @ (3, 53, 67)
      ab = (rng.standard_normal((3, 73, 53)) * 0.2).astype(np.float32)
      bb = (rng.standard_normal((3, 53, 67)) * 0.2).astype(np.float32)
      bat_kps = [
        k.device
        for k in batched_gemm.specialize(ab, bb).module.kernels
        if k.device is not None and "tiled" in k.device.extra
      ]
      assert bat_kps and bat_kps[0].extra["tiled"]["matrix_unit"] == want_mu
      got_bat = np.asarray(batched_gemm(ab, bb))

    np.testing.assert_allclose(got32, a32 @ b32, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(got_nt, a32 @ b32_nt.T, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(got_pro, np.sin(a32) @ np.cos(b32), rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(got_ep1, np.tanh(a32 @ b32 + bias), rtol=1e-3, atol=1e-3)
    x_ref = a32 @ b32
    gelu_ref = 0.5 * x_ref * (1.0 + np.tanh(0.79788456 * (x_ref + 0.044715 * x_ref * x_ref * x_ref))) + res
    np.testing.assert_allclose(got_ep2, gelu_ref, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(got_bat, ab @ bb, rtol=1e-3, atol=1e-3)
  finally:
    dev.profile = orig_profile
    _reset_cuda_backend()


@_SKIP_NON_POSIX
@pytest.mark.parametrize("cc,want_mu", [((9, 0), "wgmma"), ((10, 0), "tcgen05")])
def test_cuda_sim_modern_mma_fused_stage_prologue_sin_cos_parity(cc: tuple[int, int], want_mu: str):
  """Execute fused TileStage prologues (sin(a) @ cos(b) + tanh epilogue) directly inside
  emitted SM90a wgmma and SM100a tcgen05 kernels on odd non-multiple-of-tile shape 73x67x53."""
  drv = SimulatorDriver()
  prof = TargetProfile.for_cuda_arch(cc, sm_count=4, tensor_cores=True)
  rng = np.random.default_rng(7355 + cc[0])
  m_dim, n_dim, k_dim = 73, 67, 53

  loop, free = _build_gemm_loop(Float32, fused_prologue_sin=True, fused_prologue_cos_b=True, fused_epilogue_tanh=True)
  kp = generate_tiled_gpu_kernel(
    loop, free, "cuda", CudaEmitter(), PRELUDE, profile=prof, allow_blas=False, allow_modern_mma=True
  )
  assert kp is not None
  tm = kp.extra["tiled"]
  assert tm["matrix_unit"] == want_mu
  assert tm["arch_accelerated"] is True
  trimmed = _trim_cuda_prelude(kp.source)
  assert "sinf(" in trimmed
  assert "cosf(" in trimmed
  assert "tanhf(" in trimmed or "parakeet_tanhf(" in trimmed

  lib = drv.compile(kp)
  a = (rng.standard_normal((m_dim, k_dim)) * 0.2).astype(np.float32)
  b = (rng.standard_normal((k_dim, n_dim)) * 0.2).astype(np.float32)
  out = np.zeros((m_dim, n_dim), dtype=np.float32)
  flag = np.zeros(1, dtype=np.int32)
  info = np.zeros(4, dtype=np.int64)
  nblocks = ((m_dim + tm["bm"] - 1) // tm["bm"]) * ((n_dim + tm["bn"] - 1) // tm["bn"])
  drv.launch(lib, kp, nblocks, [m_dim * n_dim, 1, m_dim, n_dim, k_dim, flag, info, a, b, out])
  assert int(flag[0]) == 0
  ref = np.tanh(np.sin(a) @ np.cos(b))
  np.testing.assert_allclose(out, ref, rtol=1e-3, atol=1e-3)


@_SKIP_NON_POSIX
@pytest.mark.parametrize("cc,want_mu", [((9, 0), "wgmma"), ((10, 0), "tcgen05")])
@pytest.mark.parametrize("head_dim", [32, 64])
def test_cuda_sim_modern_mma_flash_attention_parity(monkeypatch, cc: tuple[int, int], want_mu: str, head_dim: int):
  """Verify MonoidalTilePlan FlashAttention emits SM90a wgmma / SM100a tcgen05 QK+PV
  helpers and achieves exact numerical parity in SimulatorDriver."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  monkeypatch.setenv("PARAKEET_CUDA_MODERN_MMA", "1")
  _reset_cuda_backend()
  dev = CudaDevice.get()
  orig_profile = dev.profile
  dev.profile = TargetProfile.for_cuda_arch(cc, sm_count=4, tensor_cores=True)
  try:
    rng = np.random.default_rng(7360 + cc[0] * 10 + head_dim)
    scale = np.float32(1.0 / np.sqrt(head_dim))

    @par.jit
    def flash_attn(q, k, v):
      scores = (q @ k.T) * scale
      mx = np.max(scores, axis=-1, keepdims=True)
      ex = np.exp(scores - mx)
      return (ex / np.sum(ex, axis=-1, keepdims=True)) @ v

    seq_q, seq_k = 70, 96
    q = (rng.standard_normal((seq_q, head_dim)) * 0.25).astype(np.float32)
    k = (rng.standard_normal((seq_k, head_dim)) * 0.25).astype(np.float32)
    v = (rng.standard_normal((seq_k, head_dim)) * 0.25).astype(np.float32)

    with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=True):
      spec = flash_attn.specialize(q, k, v)
      mon_kps = [kn.device for kn in spec.module.kernels if kn.device is not None and kn.device.loop.monoidal_tile]
      assert mon_kps, "expected FlashAttention MonoidalTilePlan kernel"
      kp = mon_kps[0]
      assert kp.extra["tiled"]["matrix_unit"] == want_mu
      assert kp.extra["arch_accelerated"] is True
      if want_mu == "wgmma":
        assert "parakeet_wgmma_flash_qk_64x64" in kp.source
        assert "parakeet_wgmma_flash_pv_64x64" in kp.source
        assert "wgmma.mma_async.sync.aligned.m64n64k8.f32.tf32.tf32" in kp.source
      else:
        assert "parakeet_tcgen05_flash_qk_64x64" in kp.source
        assert "parakeet_tcgen05_flash_pv_64x64" in kp.source
        assert "tcgen05.alloc.cta_group::1" in kp.source
        assert "tcgen05.mma.cta_group::1.kind::tf32" in kp.source
        assert "tcgen05.ld.sync.aligned.16x256b.x8.b32" in kp.source
        assert "tcgen05.dealloc.cta_group::1" in kp.source
        assert kp.extra["tiled"]["tmem_columns_used"] == 128
        assert kp.extra["tiled"]["acc_stages"] == 2
      got = np.asarray(flash_attn(q, k, v))

    scores_ref = (q @ k.T) * scale
    mx_ref = np.max(scores_ref, axis=-1, keepdims=True)
    ex_ref = np.exp(scores_ref - mx_ref)
    ref = (ex_ref / np.sum(ex_ref, axis=-1, keepdims=True)) @ v
    np.testing.assert_allclose(got, ref, rtol=5e-3, atol=5e-3)
  finally:
    dev.profile = orig_profile
    _reset_cuda_backend()


def test_direct_emit_wgmma_and_tcgen05_entry_points():
  """Verify direct emit_wgmma_cuda_kernel and emit_tcgen05_cuda_kernel entry points."""
  sm90 = TargetProfile.for_cuda_arch((9, 0), tensor_cores=True)
  sm100 = TargetProfile.for_cuda_arch((10, 0), tensor_cores=True)
  loop, free = _build_gemm_loop(Float16, m_const=64, n_const=256, k_const=64)
  mm = match_matrix_unit_plan(loop.shared_tile)
  assert mm is not None
  row_idx, col_idx, fold, init_val = mm

  kp_wg = emit_wgmma_cuda_kernel(
    loop,
    loop.shared_tile,
    free,
    CudaEmitter(),
    PRELUDE,
    row_idx,
    col_idx,
    fold,
    init_val,
    profile=sm90,
    mma_dtype="float16",
    allow_blas=False,
  )
  assert kp_wg.extra["tiled"]["wgmma_shape"] == (64, 256, 16)
  assert "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16" in kp_wg.source

  loop_tc, free_tc = _build_gemm_loop(Float16, m_const=128, n_const=128, k_const=64)
  mm_tc = match_matrix_unit_plan(loop_tc.shared_tile)
  assert mm_tc is not None
  kp_tc = emit_tcgen05_cuda_kernel(
    loop_tc,
    loop_tc.shared_tile,
    free_tc,
    CudaEmitter(),
    PRELUDE,
    *mm_tc,
    profile=sm100,
    mma_dtype="float16",
    allow_blas=False,
  )
  assert kp_tc.extra["tiled"]["tcgen05_shape"] == (128, 128, 16)
  assert kp_tc.extra["tiled"]["acc_stages"] == 1
  assert kp_tc.extra["tiled"]["tmem_columns_used"] == 128
  assert "tcgen05.mma.cta_group::1.kind::f16" in kp_tc.source

  # Warp-specialized TMA wgmma & tcgen05 attach canonical tma_operands + non_cluster_fallback
  # (Use bn=64 -> 128B exact Swizzle<3,4,3> slab matching row-major N-fast B[K, N])
  loop_ws, free_ws = _build_gemm_loop(Float16, m_const=256, n_const=64, k_const=64)
  mm_ws = match_matrix_unit_plan(loop_ws.shared_tile)
  assert mm_ws is not None
  kp_wg_ws = emit_wgmma_cuda_kernel(
    loop_ws,
    loop_ws.shared_tile,
    free_ws,
    CudaEmitter(),
    PRELUDE,
    *mm_ws,
    profile=sm90,
    mma_dtype="float16",
    allow_blas=False,
    warp_specialized=True,
  )
  tm_wg = kp_wg_ws.extra["tiled"]
  assert tm_wg["uses_tma"] is True
  assert len(tm_wg["tma_operands"]) == 2
  assert "non_cluster_fallback" in tm_wg
  assert "parakeet_tmap_a" not in tm_wg["non_cluster_fallback"]["source"]

  kp_tc_ws = emit_tcgen05_cuda_kernel(
    loop_ws,
    loop_ws.shared_tile,
    free_ws,
    CudaEmitter(),
    PRELUDE,
    *mm_ws,
    profile=sm100,
    mma_dtype="float16",
    allow_blas=False,
    warp_specialized=True,
  )
  tm_tc = kp_tc_ws.extra["tiled"]
  assert tm_tc["uses_tma"] is True
  assert tm_tc["warp_roles"].uses_tmem is True
  assert len(tm_tc["tma_operands"]) == 2
  assert "non_cluster_fallback" in tm_tc
  assert "parakeet_tmap_a" not in tm_tc["non_cluster_fallback"]["source"]

  # 2-SM tcgen05 (cta_group::2) attaches a 1-SM (cta_group::1) non_cluster_fallback
  loop_2sm, free_2sm = _build_gemm_loop(Float16)
  mm_2sm_ep = match_matrix_unit_plan(loop_2sm.shared_tile)
  assert mm_2sm_ep is not None
  cfg_2sm = choose_tcgen05_config(sm100, mma_dtype="float16", m_hi=512, n_hi=512, k_hi=256, allow_2sm=True)
  assert cfg_2sm is not None and cfg_2sm.cta_group == 2
  kp_2sm = emit_tcgen05_cuda_kernel(
    loop_2sm,
    loop_2sm.shared_tile,
    free_2sm,
    CudaEmitter(),
    PRELUDE,
    *mm_2sm_ep,
    profile=sm100,
    mma_dtype="float16",
    allow_blas=False,
    warp_specialized=False,
    config=cfg_2sm,
  )
  tm_2sm = kp_2sm.extra["tiled"]
  assert tm_2sm["launch_cluster"] == (2, 1, 1)
  assert "non_cluster_fallback" in tm_2sm
  fb_2sm = tm_2sm["non_cluster_fallback"]
  assert fb_2sm["arch_accelerated"] is True
  assert "tcgen05.mma.cta_group::1" in fb_2sm["source"]
  assert "tcgen05.mma.cta_group::2" not in fb_2sm["source"]
  # Fallback cta_group::1 must encode M=128 (NOT 256!) in its tcgen05 instruction descriptor
  # (and uses multi-slab MN-major b_major=1 for row-major B[K, N] on 1-SM cta_group::1).
  idesc_256 = encode_tcgen05_inst_desc(256, cfg_2sm.bn, "float16", a_major=0, b_major=0)
  idesc_128 = encode_tcgen05_inst_desc(128, cfg_2sm.bn, "float16", a_major=0, b_major=1)
  assert f"{idesc_256}u" in kp_2sm.source
  assert f"{idesc_128}u" in fb_2sm["source"]
  assert f"{idesc_256}u" not in fb_2sm["source"]
  # Primary 2-SM kernel must shard B across the pair (bn // 2) and cluster-sync SMEM before MMA.
  assert f"(parakeet_tmem_cta_rank & 1u) * {cfg_2sm.bn // 2}" in kp_2sm.source
  assert "parakeet_cluster_sync();" in kp_2sm.source
  assert tm_wg["non_cluster_fallback"]["arch_accelerated"] is True
  assert tm_tc["non_cluster_fallback"]["arch_accelerated"] is True

  # WS TMA tcgen05 must release both ab_empty_mbar and parakeet_acc_full_mbar asynchronously via tcgen05.commit
  # (never double-arriving on parakeet_acc_full_mbar or releasing ab_empty_mbar synchronously on SM100a).
  assert "parakeet_smem_ptr_to_u32(&ab_empty_mbar[" in kp_tc_ws.source
  assert "parakeet_smem_ptr_to_u32(&parakeet_acc_full_mbar[0])" in kp_tc_ws.source
  assert (
    "PARAKEET_EXTERN_SMEM_ALIGNED(parakeet_dyn_smem, 1024);" in kp_tc_ws.source or "__align__(1024)" in kp_tc_ws.source
  )
  assert (
    "PARAKEET_EXTERN_SMEM_ALIGNED(parakeet_dyn_smem, 1024);" in kp_wg_ws.source or "__align__(1024)" in kp_wg_ws.source
  )

  # FlashAttention-4 direct-staged monoidal QK/PV helpers enforce TF32 + 64x64 + direct 128B-swizzled
  # SMEM descriptors (zero cm_q/cm_k/cm_p/cm_vt scratch copies, zero per-step step_mbar) + k_len<=0 mbarrier sync.
  w_hlp = emit_wgmma_monoidal_qk_pv_helpers("float32")
  t_hlp = emit_tcgen05_monoidal_qk_pv_helpers("float32")
  assert "parakeet_flash_store_p_swiz128" in w_hlp
  assert "parakeet_flash_store_p_swiz128" in t_hlp
  assert "cm_q" not in w_hlp and "cm_vt" not in w_hlp
  assert "cm_q" not in t_hlp and "cm_vt" not in t_hlp
  assert "step_mbar" not in t_hlp
  assert "parakeet_round_tf32_f32(" in w_hlp
  assert "parakeet_round_tf32_f32(" in t_hlp
  assert "parakeet_mbarrier_arrive(acc_mbar);" in t_hlp
  with pytest.raises(ValueError, match="float32"):
    emit_wgmma_monoidal_qk_pv_helpers("float16")
  with pytest.raises(ValueError, match="float32"):
    emit_tcgen05_monoidal_qk_pv_helpers("bfloat16")
  with pytest.raises(ValueError, match="64"):
    emit_wgmma_monoidal_qk_pv_helpers("float32", qk_n=128)
  with pytest.raises(ValueError, match="64"):
    emit_tcgen05_monoidal_qk_pv_helpers("float32", pv_n=32)


@_SKIP_NON_POSIX
@pytest.mark.parametrize("cc,want_mu", [((9, 0), "wgmma"), ((10, 0), "tcgen05")])
def test_cuda_sim_modern_mma_ws_tma_and_zero_k_parity(monkeypatch, cc: tuple[int, int], want_mu: str):
  """Run warp-specialized TMA wgmma/tcgen05 directly in SimulatorDriver (multi-wrap K > n_stages*bk
  and K == 0) AND verify @par.jit clustered WS TMA -> non_cluster_fallback parity via CudaDevice."""
  from parakeet.backends.cuda import _SimTmaDesc

  drv = SimulatorDriver()
  prof = TargetProfile.for_cuda_arch(cc, sm_count=4, tensor_cores=True)
  rng = np.random.default_rng(7399 + cc[0])

  # 1. Non-clustered 64x64 WS TMA kernel with dynamic K: exercises SimulatorDriver TMA copies,
  #    ab_empty_mbar ring wraparound (K=320 > n_stages*bk), and K == 0 without deadlocking.
  loop, free = _build_gemm_loop(Float16, m_const=64, n_const=64, k_const=None)
  kp = generate_tiled_gpu_kernel(
    loop,
    free,
    "cuda",
    CudaEmitter(),
    PRELUDE,
    profile=prof,
    allow_blas=False,
    warp_specialized=True,
    allow_modern_mma=True,
  )
  assert kp is not None
  tm = kp.extra["tiled"]
  assert tm["matrix_unit"] == want_mu
  assert tm["uses_tma"] is True
  assert tm.get("launch_cluster") is None
  tma_ops = tm["tma_operands"]
  assert len(tma_ops) == 2

  lib = drv.compile(kp, tma_params=tm["tma_descriptor_params"])
  for k_dim in (320, 0):
    a16 = (rng.standard_normal((64, k_dim)) * 0.1).astype(np.float16) if k_dim else np.zeros((64, 0), dtype=np.float16)
    b16 = (rng.standard_normal((k_dim, 64)) * 0.1).astype(np.float16) if k_dim else np.zeros((0, 64), dtype=np.float16)
    c16 = np.full((64, 64), 7.0, dtype=np.float16)
    flag = np.zeros(1, dtype=np.int32)
    info = np.zeros(4, dtype=np.int64)
    # Build _SimTmaDesc for A and B (when k_dim == 0, TMA loop never executes; pass valid placeholder desc)
    tmap_a = _SimTmaDesc(
      base=int(a16.ctypes.data),
      dim0=max(1, k_dim),
      dim1=64,
      stride1_bytes=max(16, k_dim * 2),
      elem_bytes=2,
      box0=int(tma_ops[0]["box0"]),
      box1=int(tma_ops[0]["box1"]),
      swizzle_enum=int(tma_ops[0]["swizzle_enum"]),
      elem_stride0=1,
      elem_stride1=1,
    )
    tmap_b = _SimTmaDesc(
      base=int(b16.ctypes.data),
      dim0=64,
      dim1=max(1, k_dim),
      stride1_bytes=64 * 2,
      elem_bytes=2,
      box0=int(tma_ops[1]["box0"]),
      box1=int(tma_ops[1]["box1"]),
      swizzle_enum=int(tma_ops[1]["swizzle_enum"]),
      elem_stride0=1,
      elem_stride1=1,
    )
    drv.launch(
      lib,
      kp,
      1,
      [64 * 64, 1, k_dim, flag, info, a16, b16, c16, tmap_a, tmap_b],
      block_threads=int(tm["threads"]),
      shared_mem=int(tm.get("dynamic_smem_bytes", 0)),
    )
    assert int(flag[0]) == 0
    ref = (
      (a16.astype(np.float32) @ b16.astype(np.float32)).astype(np.float16)
      if k_dim
      else np.zeros((64, 64), dtype=np.float16)
    )
    np.testing.assert_allclose(c16.astype(np.float32), ref.astype(np.float32), rtol=2e-2, atol=2e-2)

  # 2. Clustered WS TMA kernel (256x64 -> launch_cluster=(2,1,1)) via CudaDevice.run:
  #    verifies using_primary_tiled=True routes through non_cluster_fallback in simulation
  #    and propagates arch_accelerated=True for real Hopper/Blackwell compilation.
  loop_cl, free_cl = _build_gemm_loop(Float16, m_const=256, n_const=64, k_const=64)
  kp_cl = generate_tiled_gpu_kernel(
    loop_cl,
    free_cl,
    "cuda",
    CudaEmitter(),
    PRELUDE,
    profile=prof,
    allow_blas=False,
    warp_specialized=True,
    allow_modern_mma=True,
  )
  assert kp_cl is not None
  tm_cl = kp_cl.extra["tiled"]
  assert tm_cl["matrix_unit"] == want_mu
  assert tm_cl["uses_tma"] is True
  assert tm_cl["launch_cluster"] == (2, 1, 1)
  assert tm_cl["non_cluster_fallback"]["arch_accelerated"] is True
  fb_lib = drv.compile(kp_cl, source=tm_cl["non_cluster_fallback"]["source"], tma_params=())
  a_cl = (rng.standard_normal((256, 64)) * 0.15).astype(np.float16)
  b_cl = (rng.standard_normal((64, 64)) * 0.15).astype(np.float16)
  c_cl = np.zeros((256, 64), dtype=np.float16)
  flag_cl = np.zeros(1, dtype=np.int32)
  info_cl = np.zeros(4, dtype=np.int64)
  fb_meta = tm_cl["non_cluster_fallback"]
  nb_cl = ((256 + fb_meta["bm"] - 1) // fb_meta["bm"]) * ((64 + fb_meta["bn"] - 1) // fb_meta["bn"])
  drv.launch(
    fb_lib,
    kp_cl,
    nb_cl,
    [256 * 64, 1, flag_cl, info_cl, a_cl, b_cl, c_cl],
    block_threads=int(fb_meta["threads"]),
    shared_mem=int(fb_meta["dynamic_smem_bytes"]),
  )
  assert int(flag_cl[0]) == 0
  ref_cl = (a_cl.astype(np.float32) @ b_cl.astype(np.float32)).astype(np.float16)
  np.testing.assert_allclose(c_cl.astype(np.float32), ref_cl.astype(np.float32), rtol=2e-2, atol=2e-2)


def test_tcgen05_fence_after_thread_sync_ordering_and_single_stage_tmem():
  """Verify PTX ISA §9.7.18.6.4.2 Example 2 ordering (mbarrier_wait -> tcgen05.fence::after_thread_sync
  -> tcgen05.ld -> tcgen05.wait::ld) in non-WS GEMM, warp-specialized GEMM, and both FlashAttention
  QK/PV helpers, and verify single-tile CTAs allocate exactly one TMEM accumulator stage."""
  from parakeet.backends.kernel_lower_monoidal import emit_tcgen05_monoidal_qk_pv_helpers

  sm100 = TargetProfile.for_cuda_arch((10, 0), tensor_cores=True)

  def _assert_wait_fence_ld_order(src: str, wait_tok: str, label: str) -> None:
    p_wait = src.find(wait_tok)
    p_fence = src.find("tcgen05.fence::after_thread_sync;", p_wait)
    p_ld = src.find("tcgen05.ld.sync.aligned.16x256b.x8.b32", p_fence)
    p_wld = src.find("tcgen05.wait::ld.sync.aligned;", p_ld)
    assert p_wait != -1, f"{label}: missing {wait_tok}"
    assert p_fence > p_wait, f"{label}: missing tcgen05.fence::after_thread_sync after mbarrier wait"
    assert p_ld > p_fence, f"{label}: tcgen05.ld must follow tcgen05.fence::after_thread_sync"
    assert p_wld > p_ld, f"{label}: tcgen05.wait::ld must follow tcgen05.ld"

  # 1. Non-WS tcgen05 GEMM (even if passed a multi-stage persistent config, single-tile CTA caps to 1 stage)
  loop_bf, free_bf = _build_gemm_loop(BFloat16, m_const=128, n_const=128, k_const=64)
  mm_bf = match_matrix_unit_plan(loop_bf.shared_tile)
  assert mm_bf is not None
  cfg_pers = choose_tcgen05_config(sm100, "bfloat16", m_hi=128, n_hi=128, k_hi=64, persistent_tiles=True)
  assert cfg_pers is not None and cfg_pers.acc_stages == 4
  kp_nonws = emit_tcgen05_cuda_kernel(
    loop_bf,
    loop_bf.shared_tile,
    free_bf,
    CudaEmitter(),
    PRELUDE,
    *mm_bf,
    profile=sm100,
    mma_dtype="bfloat16",
    allow_blas=False,
    warp_specialized=False,
    config=cfg_pers,
  )
  assert kp_nonws.extra["tiled"]["acc_stages"] == 1
  assert kp_nonws.extra["tiled"]["tmem_columns_used"] == 128
  assert '"r"(128u)' in kp_nonws.source and '"r"(512u)' not in kp_nonws.source
  _assert_wait_fence_ld_order(kp_nonws.source, "parakeet_mbarrier_wait(&parakeet_acc_full_mbar[0], 0u);", "non-WS")

  # 2. Warp-specialized TMA tcgen05 GEMM
  loop_ws, free_ws = _build_gemm_loop(Float16, m_const=256, n_const=64, k_const=64)
  mm_ws = match_matrix_unit_plan(loop_ws.shared_tile)
  assert mm_ws is not None
  kp_ws = emit_tcgen05_cuda_kernel(
    loop_ws,
    loop_ws.shared_tile,
    free_ws,
    CudaEmitter(),
    PRELUDE,
    *mm_ws,
    profile=sm100,
    mma_dtype="float16",
    allow_blas=False,
    warp_specialized=True,
  )
  assert kp_ws.extra["tiled"]["uses_tma"] is True
  assert kp_ws.extra["tiled"]["acc_stages"] == 1
  assert kp_ws.extra["tiled"]["tmem_columns_used"] == 64
  assert '"r"(64u)' in kp_ws.source
  _assert_wait_fence_ld_order(kp_ws.source, "parakeet_mbarrier_wait(&parakeet_acc_full_mbar[0], 0u);", "WS TMA")

  # 3. Both FlashAttention tcgen05 QK and PV helpers
  helpers = emit_tcgen05_monoidal_qk_pv_helpers("float32")
  qk_pos = helpers.find("parakeet_tcgen05_flash_qk_64x64")
  pv_pos = helpers.find("parakeet_tcgen05_flash_pv_64x64")
  assert qk_pos != -1 and pv_pos > qk_pos
  _assert_wait_fence_ld_order(helpers[qk_pos:pv_pos], "parakeet_mbarrier_wait(acc_mbar, acc_phase);", "Flash QK")
  _assert_wait_fence_ld_order(helpers[pv_pos:], "parakeet_mbarrier_wait(acc_mbar, acc_phase);", "Flash PV")
