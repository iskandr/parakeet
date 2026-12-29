"""Tests for Issue #731: Warp-specialized producer/consumer/epilogue execution,
CTA cluster multicast codegen, and driver runtime support for TMA tensor maps
and ``cuLaunchKernelEx`` (SM90 Hopper / SM100 Blackwell).
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.cuda import (
  PRELUDE,
  SIM_SHIM_TILED,
  CudaDevice,
  CudaEmitter,
  _trim_cuda_prelude,
)
from parakeet.backends.cuda_rt import NativeCudaRuntime, ParakeetCuKDesc
from parakeet.backends.gpu_pipeline import RingBufferPlan, mbarrier_smem_bytes
from parakeet.backends.gpu_tma import (
  CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
  CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
  CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
  CU_TENSOR_MAP_DATA_TYPE_FLOAT32,
  CU_TENSOR_MAP_DATA_TYPE_FLOAT64,
  CU_TENSOR_MAP_DATA_TYPE_INT32,
  CU_TENSOR_MAP_DATA_TYPE_INT64,
  CU_TENSOR_MAP_DATA_TYPE_TFLOAT32,
  CU_TENSOR_MAP_DATA_TYPE_UINT8,
  CU_TENSOR_MAP_DATA_TYPE_UINT16,
  CU_TENSOR_MAP_DATA_TYPE_UINT32,
  CU_TENSOR_MAP_DATA_TYPE_UINT64,
  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
  CU_TENSOR_MAP_INTERLEAVE_NONE,
  CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
  CU_TENSOR_MAP_SWIZZLE_32B,
  CU_TENSOR_MAP_SWIZZLE_64B,
  CU_TENSOR_MAP_SWIZZLE_128B,
  CU_TENSOR_MAP_SWIZZLE_NONE,
  TMA_DATA_TYPE_MAP,
  TMA_DESCRIPTOR_ALIGN,
  TMA_DESCRIPTOR_BYTES,
  ClusterPlan,
  TensorMapCache,
  TmaStageOperand,
  WarpRolePlan,
  choose_cluster_plan,
  choose_warp_role_plan,
  emit_warp_specialized_tma_pipeline,
  stage_supports_tma,
  tma_swizzle_for_bytes,
  validate_tma_descriptor_args,
)
from parakeet.backends.kernel_lower_monoidal import generate_monoidal_gpu_kernel
from parakeet.backends.kernel_lower_tiled import generate_tiled_gpu_kernel
from parakeet.ndtypes import BFloat16, BufType, Float16, Float32
from parakeet.syntax import ir
from parakeet.syntax.ops import I
from parakeet.target import TargetProfile

_SKIP_NON_POSIX = pytest.mark.skipif(os.name != "posix", reason="POSIX C/C++ toolchain required")


def _reset_cuda_backend() -> None:
  CudaDevice._instance = None
  par.api._backends.pop("cuda", None)


def _build_shared_tile_loop(
  elt_type,
  *,
  m_const: int | None = None,
  n_const: int | None = None,
  k_const: int | None = None,
  fused_prologue_sin: bool = False,
  fused_epilogue_tanh: bool = False,
  min_plus_semiring: bool = False,
  out_elt=None,
):
  """Construct a SharedTilePlan ParLoop (plain GEMM, fused prologue, fused epilogue, or custom semiring)."""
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
  b_val: ir.Expr = ir.Cast(ir.Load(b_buf, b_idx), Float32) if elt_type != Float32 else ir.Load(b_buf, b_idx)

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


def _build_flash_monoidal_loop(*, fused_k_sin: bool = False):
  """Construct a minimal MonoidalTilePlan (flash_monoid) ParLoop for KV streaming tests."""
  m_v, n_v, k_v, d_v = ir.Var("M", I), ir.Var("N", I), ir.Var("K", I), ir.Var("D", I)
  qi, qk = ir.Var("qi", I), ir.Var("qk", I)
  kj, kk = ir.Var("kj", I), ir.Var("kk", I)
  vj, vd = ir.Var("vj", I), ir.Var("vd", I)
  q_buf = ir.Var("q", BufType(Float32))
  k_buf = ir.Var("k", BufType(Float32))
  v_buf = ir.Var("v", BufType(Float32))
  o_buf = ir.Var("o", BufType(Float32))
  sh_q = ir.Var("sh_q", BufType(Float32))
  sh_k = ir.Var("sh_k", BufType(Float32))
  sh_v = ir.Var("sh_v", BufType(Float32))

  k_load: ir.Expr = ir.Load(k_buf, ir.Prim("add", (ir.Prim("mul", (kj, k_v), I), kk), I))
  if fused_k_sin:
    k_load = ir.Prim("sin", (k_load,), Float32)

  st_q = ir.TileStage(
    buf=sh_q,
    shape=(m_v, k_v),
    index=(qi, qk),
    body=[],
    value=ir.Load(q_buf, ir.Prim("add", (ir.Prim("mul", (qi, k_v), I), qk), I)),
    scope=ir.Scope("sq"),
  )
  st_k = ir.TileStage(buf=sh_k, shape=(n_v, k_v), index=(kj, kk), body=[], value=k_load, scope=ir.Scope("sk"))
  st_v = ir.TileStage(
    buf=sh_v,
    shape=(n_v, d_v),
    index=(vj, vd),
    body=[],
    value=ir.Load(v_buf, ir.Prim("add", (ir.Prim("mul", (vj, d_v), I), vd), I)),
    scope=ir.Scope("sv"),
  )
  mplan = ir.MonoidalTilePlan(
    kind="flash_monoid",
    batch_shape=(),
    batch_index=(),
    m_dim=m_v,
    n_dim=n_v,
    k_dim=k_v,
    d_dim=d_v,
    elt=Float32,
    score_op="dot",
    stages={"q": st_q, "k": st_k, "v": st_v},
    out_bufs={"o": o_buf},
    aux_exprs={},
  )
  loop = ir.ParLoop(
    total=m_v,
    nchunks=ir.Const(1, I),
    chunk=ir.Var("c", I),
    start=ir.Var("s", I),
    stop=ir.Var("e", I),
    body=[],
    scope=ir.Scope("par"),
    monoidal_tile=mplan,
  )
  free = [m_v, n_v, k_v, d_v, q_buf, k_buf, v_buf, o_buf]
  return loop, free


# ---------------------------------------------------------------------------
# 1. WarpRolePlan & ClusterPlan across SM80, SM90, SM100, and Metal
# ---------------------------------------------------------------------------


def test_warp_role_plan_across_architectures():
  sm70 = TargetProfile.for_cuda_arch((7, 0))
  sm80 = TargetProfile.for_cuda_arch((8, 0))
  sm89 = TargetProfile.for_cuda_arch((8, 9))
  sm90 = TargetProfile.for_cuda_arch((9, 0))
  sm100 = TargetProfile.for_cuda_arch((10, 0))
  metal = TargetProfile.for_device("metal", 256 * 1024)
  cpu = TargetProfile.for_device("cpu", 256 * 1024)

  # Pre-Hopper CUDA, Metal, CPU, and None fall back to uniform cooperative warps
  for prof in (None, cpu, metal, sm70, sm80, sm89):
    wr = choose_warp_role_plan(prof, default_threads=256)
    assert isinstance(wr, WarpRolePlan)
    assert wr.is_specialized is False
    assert wr.uses_setmaxnreg is False
    assert wr.uses_tmem is False
    assert wr.epilogue_warps == 0
    assert wr.producer_warps == 0
    assert wr.compute_warps == 8
    assert wr.scheduler_warps == 0
    assert wr.producer_regs == 0
    assert wr.consumer_regs == 0
    assert wr.total_threads == 256

  # SM90 Hopper: 1 producer warpgroup (4 warps) + 2 compute warpgroups (8 warps) = 384 threads
  wr90 = choose_warp_role_plan(sm90, compute_warpgroups=2)
  assert wr90.is_specialized is True
  assert wr90.uses_setmaxnreg is True
  assert wr90.uses_tmem is False
  assert wr90.epilogue_warps == 0
  assert wr90.producer_warps == 4
  assert wr90.compute_warps == 8
  assert wr90.scheduler_warps == 0
  assert wr90.producer_regs == 40
  assert wr90.consumer_regs == 232
  assert wr90.total_threads == 384
  assert wr90.producer_warp_range == (0, 4)
  assert wr90.compute_warp_range == (4, 12)
  assert wr90.low_reg_warp_range == (0, 4)
  assert wr90.high_reg_warp_range == (4, 12)
  # Register file constraint: 128*40 + 256*232 = 64,512 <= 65,536
  assert wr90.producer_warps * 32 * wr90.producer_regs + wr90.compute_warps * 32 * wr90.consumer_regs <= 65536
  assert wr90.producer_regs % 8 == 0 and wr90.consumer_regs % 8 == 0

  # SM90 1-compute-warpgroup mode (e.g. FlashAttention or 64x64 tile)
  wr90_1 = choose_warp_role_plan(sm90, compute_warpgroups=1)
  assert wr90_1.producer_warps == 4
  assert wr90_1.compute_warps == 4
  assert wr90_1.total_threads == 256

  # SM100 Blackwell: TMEM epilogue WG (4 warps) + service WG (2 producer + 1 MMA + 1 CLC scheduler)
  wr100 = choose_warp_role_plan(sm100)
  assert wr100.is_specialized is True
  assert wr100.uses_setmaxnreg is True
  assert wr100.uses_tmem is True
  assert wr100.epilogue_warps == 4
  assert wr100.producer_warps == 2
  assert wr100.compute_warps == 1
  assert wr100.scheduler_warps == 1
  assert wr100.total_threads == 256
  assert (wr100.epilogue_warps + wr100.producer_warps + wr100.compute_warps + wr100.scheduler_warps) * 32 == 256
  assert wr100.epilogue_warp_range == (0, 4)
  assert wr100.producer_warp_range == (4, 6)
  assert wr100.compute_warp_range == (6, 7)
  assert wr100.scheduler_warp_range == (7, 8)
  # Exact 128-thread warpgroup alignment for setmaxnreg on SM100
  assert wr100.high_reg_warp_range == (0, 4)
  assert wr100.low_reg_warp_range == (4, 8)
  assert wr100.producer_regs == 40
  assert wr100.consumer_regs == 232

  # Pipeline barrier SMEM accounting helper
  assert mbarrier_smem_bytes(4, warp_specialized=False) == 32
  assert mbarrier_smem_bytes(4, warp_specialized=True, uses_tmem=False) == 64
  assert mbarrier_smem_bytes(4, warp_specialized=True, acc_stages=2, uses_tmem=True) == 96
  rb_ws = RingBufferPlan(in_stages=4, bk=64, barrier_kind="mbarrier", warp_specialized=True)
  assert rb_ws.is_warp_specialized is True


def test_cluster_plan_and_multicast_masks():
  sm80 = TargetProfile.for_cuda_arch((8, 0))
  sm90 = TargetProfile.for_cuda_arch((9, 0))
  sm100 = TargetProfile.for_cuda_arch((10, 0))
  metal = TargetProfile.for_device("metal", 256 * 1024)

  # SM80 & Metal fall back to (1, 1)
  for prof in (None, sm80, metal):
    cp = choose_cluster_plan(prof, tiles_m=8, tiles_n=8)
    assert cp == ClusterPlan(1, 1, 1, uses_dsmem=False, uses_2sm_mma=False)
    assert cp.is_clustered is False
    assert cp.multicast_mask_a(0) == 0x1
    assert cp.multicast_mask_b(0) == 0x1

  # SM90: (2, 2) when grid allows, (2, 1) when N is odd/1, (1, 2) when M is odd/1, (1, 1) when both odd
  cp90_22 = choose_cluster_plan(sm90, tiles_m=4, tiles_n=4)
  assert cp90_22.cluster_shape == (2, 2)
  assert cp90_22.cluster_size == 4
  assert cp90_22.uses_dsmem is True
  assert cp90_22.uses_2sm_mma is False
  assert cp90_22.uses_multicast_a is True
  assert cp90_22.uses_multicast_b is True
  # Exact 2x2 multicast masks: rank = cta_m + cta_n * 2
  # A shared across same cta_m (ranks {0,2} and {1,3}); B shared across same cta_n ({0,1} and {2,3})
  assert cp90_22.multicast_mask_a(0) == 0b0101
  assert cp90_22.multicast_mask_a(2) == 0b0101
  assert cp90_22.multicast_mask_a(1) == 0b1010
  assert cp90_22.multicast_mask_a(3) == 0b1010
  assert cp90_22.multicast_mask_b(0) == 0b0011
  assert cp90_22.multicast_mask_b(1) == 0b0011
  assert cp90_22.multicast_mask_b(2) == 0b1100
  assert cp90_22.multicast_mask_b(3) == 0b1100
  for r in range(4):
    assert (cp90_22.multicast_mask_a(r) & cp90_22.multicast_mask_b(r)) == (1 << r)
  assert cp90_22.multicast_mask_for_side("k", 0) == 0b1111
  assert cp90_22.tma_expected_tx_bytes(16384, 16384) == 32768
  with pytest.raises(ValueError):
    cp90_22.cta_coords(4)

  cp90_21 = choose_cluster_plan(sm90, tiles_m=4, tiles_n=3)
  assert cp90_21.cluster_shape == (2, 1)
  assert cp90_21.uses_multicast_a is False
  assert cp90_21.uses_multicast_b is True
  assert cp90_21.multicast_mask_a(0) == 0b01
  assert cp90_21.multicast_mask_a(1) == 0b10
  assert cp90_21.multicast_mask_b(0) == 0b11
  assert cp90_21.multicast_mask_b(1) == 0b11

  assert choose_cluster_plan(sm90, tiles_m=3, tiles_n=4).cluster_shape == (1, 2)
  assert choose_cluster_plan(sm90, tiles_m=1, tiles_n=1).cluster_shape == (1, 1)

  # SM100 Blackwell: 2-SM clusters set uses_2sm_mma=True
  cp100_21 = choose_cluster_plan(sm100, tiles_m=4, tiles_n=1, allow_2d=False)
  assert cp100_21.cluster_shape == (2, 1)
  assert cp100_21.uses_dsmem is True
  assert cp100_21.uses_2sm_mma is True

  cp100_22 = choose_cluster_plan(sm100, tiles_m=4, tiles_n=4)
  assert cp100_22.cluster_shape == (2, 2)
  assert cp100_22.uses_2sm_mma is True


# ---------------------------------------------------------------------------
# 2. TensorMapCache validation, enum mapping, alignment, LRU & invalidation
# ---------------------------------------------------------------------------


def test_tensor_map_cache_enums_alignment_lru_and_invalidation():
  # Exact CUDA Driver API enum values
  assert CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION == 4
  assert CU_TENSOR_MAP_DATA_TYPE_UINT8 == 0
  assert CU_TENSOR_MAP_DATA_TYPE_UINT16 == 1
  assert CU_TENSOR_MAP_DATA_TYPE_UINT32 == 2
  assert CU_TENSOR_MAP_DATA_TYPE_INT32 == 3
  assert CU_TENSOR_MAP_DATA_TYPE_UINT64 == 4
  assert CU_TENSOR_MAP_DATA_TYPE_INT64 == 5
  assert CU_TENSOR_MAP_DATA_TYPE_FLOAT16 == 6
  assert CU_TENSOR_MAP_DATA_TYPE_FLOAT32 == 7
  assert CU_TENSOR_MAP_DATA_TYPE_FLOAT64 == 8
  assert CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 == 9
  assert CU_TENSOR_MAP_DATA_TYPE_TFLOAT32 == 11
  assert CU_TENSOR_MAP_INTERLEAVE_NONE == 0
  assert CU_TENSOR_MAP_SWIZZLE_NONE == 0
  assert CU_TENSOR_MAP_SWIZZLE_32B == 1
  assert CU_TENSOR_MAP_SWIZZLE_64B == 2
  assert CU_TENSOR_MAP_SWIZZLE_128B == 3
  assert CU_TENSOR_MAP_L2_PROMOTION_L2_128B == 2
  assert CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE == 0
  assert TMA_DATA_TYPE_MAP["bfloat16"] == (CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2)
  assert TMA_DATA_TYPE_MAP["float16"] == (CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 2)
  assert TMA_DATA_TYPE_MAP["float32"] == (CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4)

  assert tma_swizzle_for_bytes(128) == "128B"
  assert tma_swizzle_for_bytes(64) == "64B"
  assert tma_swizzle_for_bytes(32) == "32B"
  assert tma_swizzle_for_bytes(16) == "none"
  assert tma_swizzle_for_bytes(256) == "none"
  assert tma_swizzle_for_bytes(12) is None

  calls: list[tuple] = []

  def mock_encoder(
    out_addr,
    data_type,
    rank,
    global_addr,
    global_dim,
    global_strides,
    box_dim,
    elem_strides,
    interleave,
    swizzle,
    l2_promotion,
    oob_fill,
  ):
    assert out_addr % TMA_DESCRIPTOR_ALIGN == 0
    calls.append(
      (
        data_type,
        rank,
        global_addr,
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        interleave,
        swizzle,
        l2_promotion,
        oob_fill,
      )
    )
    # Write a recognizable 128-byte payload into the aligned descriptor
    ctypes.memset(out_addr, (len(calls) & 0xFF) or 1, TMA_DESCRIPTOR_BYTES)
    return 0

  cache = TensorMapCache(encoder=mock_encoder, max_entries=3)

  # Alignment & constraint rejections return None cleanly without invoking encoder
  assert cache.get_or_encode(0, (64, 128), (128,), "bfloat16", (64, 64), "128B") is None  # null ptr
  assert cache.get_or_encode(0x1008, (64, 128), (128,), "bfloat16", (64, 64), "128B") is None  # unaligned ptr
  assert cache.get_or_encode(0x1000, (64, 128), (120,), "bfloat16", (64, 64), "128B") is None  # unaligned stride
  assert cache.get_or_encode(0x1000, (512, 128), (1024,), "bfloat16", (320, 64), "none") is None  # box > 256
  assert cache.get_or_encode(0x1000, (128, 128), (512,), "float32", (64, 64), "128B") is None  # 256B > 128B swizzle
  assert cache.get_or_encode(0x1000, (64, 128), (256,), "float32", (32, 32), "64B") is None  # 128B > 64B swizzle
  assert cache.get_or_encode(0x1000, (64, 128), (256,), "float32", (16, 16), "32B") is None  # 64B > 32B swizzle
  assert cache.get_or_encode(0x1000, (64, 128), (256,), "float32", (3, 16), "none") is None  # 12B not 16B aligned
  assert cache.get_or_encode(0x1000, (64, 128), (256,), "complex128", (32, 32), "128B") is None  # unsupported dtype
  assert cache.get_or_encode(0x1000, (64, 128), (256,), "float32", (32, 32), "256B") is None  # unsupported swizzle
  assert cache.get_or_encode(0x1000, (64, 128), (8, 256), "float32", (32, 32), "128B") is None  # non-contiguous inner
  assert len(calls) == 0

  # Valid encode (also verifies accepting full rank strides (elem_bytes, row_stride))
  d1 = cache.get_or_encode(0x10000, (64, 128), (2, 128), BFloat16, (64, 64), "128B")
  assert d1 is not None
  assert d1.address % 128 == 0
  assert d1.size == 128
  assert len(d1.to_bytes()) == 128
  assert len(calls) == 1
  assert calls[0] == (
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    2,
    0x10000,
    (64, 128),
    (128,),
    (64, 64),
    (1, 1),
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
  )

  # Exact cache hit (normalized dtype string & outer-only strides hit same key!)
  d1_hit = cache.get_or_encode(0x10000, (64, 128), (128,), "bfloat16", (64, 64), CU_TENSOR_MAP_SWIZZLE_128B)
  assert d1_hit is d1
  assert len(calls) == 1
  assert cache.stats["hits"] == 1

  # Same pointer/shape/global_strides/box/swizzle with different element_strides MUST NOT alias!
  es_cache = TensorMapCache(encoder=mock_encoder, max_entries=8)
  n_before = len(calls)
  d_es11 = es_cache.get_or_encode(0x10000, (64, 128), (128,), "bfloat16", (64, 64), "128B", element_strides=(1, 1))
  d_es21 = es_cache.get_or_encode(0x10000, (64, 128), (128,), "bfloat16", (64, 64), "128B", element_strides=(2, 1))
  d_es12 = es_cache.get_or_encode(0x10000, (64, 128), (128,), "bfloat16", (64, 64), "128B", element_strides=(1, 2))
  assert d_es11 is not None and d_es21 is not None and d_es12 is not None
  assert len({d_es11.key, d_es21.key, d_es12.key}) == 3
  assert d_es11 is not d_es21 and d_es11 is not d_es12 and d_es21 is not d_es12
  assert len(calls) == n_before + 3
  assert calls[n_before][6] == (1, 1)
  assert calls[n_before + 1][6] == (2, 1)
  assert calls[n_before + 2][6] == (1, 2)
  # Subsequent lookups hit each view's own descriptor independently
  assert (
    es_cache.get_or_encode(0x10000, (64, 128), (128,), "bfloat16", (64, 64), "128B", element_strides=(1, 1)) is d_es11
  )
  assert (
    es_cache.get_or_encode(0x10000, (64, 128), (128,), "bfloat16", (64, 64), "128B", element_strides=(2, 1)) is d_es21
  )
  assert len(calls) == n_before + 3

  # Bounded LRU eviction (max_entries=3)
  d2 = cache.get_or_encode(0x20000, (64, 128), (128,), "float16", (32, 64), "64B")
  d3 = cache.get_or_encode(0x30000, (32, 64), (128,), "float32", (32, 32), "128B")
  assert d2 is not None and d3 is not None
  # Touch d1 so d2 becomes least-recently-used
  assert cache.get_or_encode(0x10000, (64, 128), (128,), "bfloat16", (64, 64), "128B") is d1
  d4 = cache.get_or_encode(0x40000, (16, 64), (32,), "float16", (16, 32), "32B")
  assert d4 is not None
  assert len(cache) == 3
  assert cache.stats["evictions"] == 1
  assert d1.key in cache
  assert d2.key not in cache
  assert d3.key in cache
  assert d4.key in cache

  # Shape change misses cleanly; pointer invalidation drops matching ptr entries
  d1_new_shape = cache.get_or_encode(0x10000, (64, 256), (128,), "bfloat16", (64, 64), "128B")
  assert d1_new_shape is not None and d1_new_shape is not d1
  removed_ptr = cache.invalidate_ptr(0x10000)
  assert removed_ptr == 2
  assert d1.key not in cache
  assert d1_new_shape.key not in cache

  # Range invalidation & full clear
  assert cache.invalidate_range(0x3F000, 0x2000) == 1
  assert len(cache) == 0

  # Validate spec helper rejects encoder error rc cleanly
  err_cache = TensorMapCache(encoder=lambda *args: 1)
  assert err_cache.get_or_encode(0x10000, (64, 64), (256,), "float32", (32, 32), "128B") is None
  assert validate_tma_descriptor_args(0x10000, (64,), (), "float32", (32,), "128B") is not None


# ---------------------------------------------------------------------------
# 3. Native C runtime build + mock cuLaunchKernelEx & cuTensorMapEncodeTiled
# ---------------------------------------------------------------------------


@_SKIP_NON_POSIX
def test_native_cuda_rt_cluster_launch_ex_and_tma_binding():
  """Build NativeCudaRuntime and exercise cuLaunchKernelEx, non-clustered fast path,
  cuTensorMapEncodeTiled, and release_cached_arenas TMA cache reset via mock C callbacks."""

  class Buf(ctypes.Structure):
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
      ("b0", ctypes.c_void_p),
    ]

  class ClusterDim(ctypes.Structure):
    _fields_ = [("x", ctypes.c_uint32), ("y", ctypes.c_uint32), ("z", ctypes.c_uint32)]

  class LaunchAttrVal(ctypes.Union):
    _fields_ = [
      ("pad", ctypes.c_uint8 * 64),
      ("align8", ctypes.c_uint64),
      ("clusterDim", ClusterDim),
    ]

  class LaunchAttr(ctypes.Structure):
    _fields_ = [
      ("id", ctypes.c_int32),
      ("pad", ctypes.c_uint8 * 4),
      ("value", LaunchAttrVal),
    ]

  class LaunchConfig(ctypes.Structure):
    _fields_ = [
      ("gridDimX", ctypes.c_uint32),
      ("gridDimY", ctypes.c_uint32),
      ("gridDimZ", ctypes.c_uint32),
      ("blockDimX", ctypes.c_uint32),
      ("blockDimY", ctypes.c_uint32),
      ("blockDimZ", ctypes.c_uint32),
      ("sharedMemBytes", ctypes.c_uint32),
      ("hStream", ctypes.c_void_p),
      ("attrs", ctypes.POINTER(LaunchAttr)),
      ("numAttrs", ctypes.c_uint32),
    ]

  # Verify exact NVIDIA Driver API ABI sizes/offsets
  assert ctypes.sizeof(LaunchAttrVal) == 64
  assert LaunchAttr.value.offset == 8
  assert ctypes.sizeof(LaunchAttr) == 72

  rt = NativeCudaRuntime(init_driver=False)
  lib = rt.lib
  dispatch = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(
    rt.dispatch_address
  )

  next_dptr = [0x20000000]
  rec = {"launch": [], "launch_ex": [], "tmap_encode": [], "htod": [], "fallback": []}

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
  LAUNCH_EX_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.POINTER(LaunchConfig),
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
  )
  TMAP_ENCODE_T = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_int32,
    ctypes.c_uint32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
  )
  ALLOC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t)
  FREE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64)
  MEMSET_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint8, ctypes.c_size_t, ctypes.c_void_p)
  HTOD_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
  DTOH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  FALLBACK_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)

  def _read_u64_kparam(kparams_addr: int, idx: int) -> int:
    ptr_arr = ctypes.cast(kparams_addr, ctypes.POINTER(ctypes.c_void_p))
    arg_p = ptr_arr[idx]
    return int(ctypes.c_uint64.from_address(arg_p).value) if arg_p else 0

  @LAUNCH_T
  def mock_launch(fn, gx, gy, gz, bx, by, bz, smem, stream, kparams, extra):
    rec["launch"].append((int(fn or 0), int(gx), int(gy), int(gz), int(bx), int(smem)))
    return 0

  @LAUNCH_EX_T
  def mock_launch_ex(cfg_p, fn, kparams, extra):
    cfg = cfg_p.contents
    attrs = []
    for i in range(int(cfg.numAttrs)):
      a = cfg.attrs[i]
      attrs.append((int(a.id), (int(a.value.clusterDim.x), int(a.value.clusterDim.y), int(a.value.clusterDim.z))))
    fn_id = int(fn or 0)
    tmap_ptrs = ()
    if fn_id == 0x3333 and kparams:
      # Kernel 2 has 0 scalars + 1 buf => kargs = [total, csize, flag, info, b0, tmap0, tmap1]
      tmap_ptrs = (_read_u64_kparam(int(kparams), 5), _read_u64_kparam(int(kparams), 6))
    rec["launch_ex"].append(
      (
        fn_id,
        (int(cfg.gridDimX), int(cfg.gridDimY), int(cfg.gridDimZ)),
        (int(cfg.blockDimX), int(cfg.blockDimY), int(cfg.blockDimZ)),
        int(cfg.sharedMemBytes),
        attrs,
        tmap_ptrs,
      )
    )
    return 0

  @TMAP_ENCODE_T
  def mock_tmap_encode(out_p, dt, rank, gaddr, gdim, gstr, bdim, estr, interleave, swiz, l2, oob):
    r = int(rank)
    assert int(out_p) % 128 == 0
    rec["tmap_encode"].append(
      (
        int(dt),
        r,
        int(gaddr),
        tuple(int(gdim[i]) for i in range(r)),
        tuple(int(gstr[i]) for i in range(r - 1)) if r > 1 else (),
        tuple(int(bdim[i]) for i in range(r)),
        tuple(int(estr[i]) for i in range(r)),
        int(interleave),
        int(swiz),
        int(l2),
        int(oob),
      )
    )
    ctypes.memset(int(out_p), 0xAB, TMA_DESCRIPTOR_BYTES)
    return 0

  @ALLOC_T
  def mock_alloc(out_p, nbytes):
    out_p[0] = next_dptr[0]
    next_dptr[0] += ((int(nbytes) + 255) & ~255) + 256
    return 0

  @FREE_T
  def mock_free(dptr):
    return 0

  @MEMSET_T
  def mock_memset(dptr, val, nbytes, stream):
    return 0

  @HTOD_T
  def mock_htod(dst, src, nbytes, stream):
    rec["htod"].append((int(dst), int(nbytes)))
    return 0

  @DTOH_T
  def mock_dtoh(dst, src, nbytes):
    return 0

  @SYNC_T
  def mock_sync(stream):
    return 0

  @FALLBACK_T
  def mock_fallback(k, ctx, total, nchunks):
    rec["fallback"].append((int(k), int(total)))
    return 0

  lib.parakeet_cu_init_custom(mock_launch, mock_alloc, mock_free, mock_memset, mock_htod, mock_dtoh, mock_sync)
  # Pre-Hopper state: cluster launch and TMA gracefully absent
  assert rt.has_cluster_launch is False
  assert rt.has_tma is False

  # Install Hopper+ callbacks
  lib.parakeet_cu_init_hopper_custom(mock_launch_ex, mock_tmap_encode)
  assert rt.has_cluster_launch is True
  assert rt.has_tma is True

  # Prepare 4 kernel descriptors:
  # 0: non-clustered (default cluster=0,0,0) -> MUST use cuLaunchKernel fast path
  # 1: 1D cluster (2, 1, 1) tiled kernel + non_cluster_fn=0x5111
  # 2: 2D cluster (2, 2, 1) + 2 TMA tensor maps + non_cluster_fn=0x5555 (threads=128, smem=32768)
  # 3: 2D cluster (2, 2, 1) with NO non_cluster_fn -> MUST refuse cuLaunchKernel and hit py_fallback
  descs = (ParakeetCuKDesc * 4)()
  for i, fn_id in enumerate((0x1111, 0x2222, 0x3333, 0x4444)):
    d = descs[i]
    d.cu_fn = fn_id
    d.is_tiled = 1
    d.block_threads = 256
    d.dynamic_smem_bytes = 65536
    d.bm = 128
    d.bn = 128
    d.n_dims = 2
    d.dim_is_var[0] = 1
    d.dim_val[0] = Ctx.m.offset
    d.dim_is_var[1] = 1
    d.dim_val[1] = Ctx.n.offset
    d.n_bufs = 1
    d.buf_offsets[0] = Ctx.b0.offset
    d.buf_written[0] = 1
  # Kernel 0 keeps default cluster_x = cluster_y = cluster_z = 0
  assert (descs[0].cluster_x, descs[0].cluster_y, descs[0].cluster_z) == (0, 0, 0)
  descs[1].cluster_x, descs[1].cluster_y, descs[1].cluster_z = 2, 1, 1
  descs[1].non_cluster_fn = 0x5111
  descs[1].non_cluster_threads = 128
  descs[1].non_cluster_smem = 16384
  descs[1].non_cluster_bm = 128
  descs[1].non_cluster_bn = 128

  descs[2].cluster_x, descs[2].cluster_y, descs[2].cluster_z = 2, 2, 1
  descs[2].non_cluster_fn = 0x5555
  descs[2].non_cluster_threads = 128
  descs[2].non_cluster_smem = 32768
  descs[2].non_cluster_bm = 128
  descs[2].non_cluster_bn = 128
  descs[2].n_tma_ops = 2
  for ti, swz in enumerate((CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_SWIZZLE_64B)):
    td = descs[2].tma_ops[ti]
    td.buf_idx = 0
    td.dtype_enum = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
    td.elem_bytes = 2
    td.swizzle_enum = swz
    td.box0 = 64 if swz == CU_TENSOR_MAP_SWIZZLE_128B else 32
    td.box1 = 64
    td.dim0_is_var = 1
    td.dim0_val = Ctx.n.offset
    td.dim1_is_var = 1
    td.dim1_val = Ctx.m.offset
    td.stride_is_var = 1
    td.stride_val = Ctx.n.offset
    td.offset_is_var = 0
    td.offset_val = 0
    td.elem_stride0 = 1
    td.elem_stride1 = 1

  descs[3].cluster_x, descs[3].cluster_y, descs[3].cluster_z = 2, 2, 1
  descs[3].non_cluster_fn = 0

  host_arr = (ctypes.c_float * 64)()
  buf0 = Buf(ctypes.addressof(host_arr), 256, 1, 2)
  ctx = Ctx(512, 512, ctypes.addressof(buf0))  # 4x4 tiles (both divisible by 2)
  ctx_odd = Ctx(384, 384, ctypes.addressof(buf0))  # 3x3 odd tiles

  out_stats = (ctypes.c_int64 * 8)()
  out_err_cnt = ctypes.c_int32(0)
  out_err_k = (ctypes.c_int32 * 4)()

  lib.parakeet_cu_begin_call(None, 132, mock_fallback, ctypes.byref(descs), 4, 0x9000, 0x9100, 0x9200, 0x9300, 4)
  assert dispatch(0, ctypes.byref(ctx), 1, 1) == 0
  assert dispatch(1, ctypes.byref(ctx), 1, 1) == 0
  # Kernel 2 on even grid encodes both TMA descriptors & passes their device pointers via cuLaunchKernelEx
  assert dispatch(2, ctypes.byref(ctx), 1, 1) == 0
  tmap_enc_after_first = len(rec["tmap_encode"])
  assert tmap_enc_after_first == 2
  # Second launch of Kernel 2 hits the native TMA device cache (zero extra encodes!)
  assert dispatch(2, ctypes.byref(ctx), 1, 1) == 0
  assert len(rec["tmap_encode"]) == 2
  # Dynamic odd grid (3x3 tiles) selects non_cluster_fn (0x5555), NEVER clustered 0x3333!
  assert dispatch(2, ctypes.byref(ctx_odd), 1, 1) == 0
  # Missing cuLaunchKernelEx selects non_cluster_fn (0x5555) even on even 4x4 grid!
  lib.parakeet_cu_init_hopper_custom(None, mock_tmap_encode)
  assert dispatch(2, ctypes.byref(ctx), 1, 1) == 0
  # Missing cuTensorMapEncodeTiled also selects non_cluster_fn (0x5555)!
  lib.parakeet_cu_init_hopper_custom(mock_launch_ex, None)
  assert dispatch(2, ctypes.byref(ctx), 1, 1) == 0
  # Kernel 3 (no non_cluster_fn) on odd grid NEVER calls cuLaunchKernel on 0x4444 -> routes to fallback!
  assert dispatch(3, ctypes.byref(ctx_odd), 1, 1) == 0
  lib.parakeet_cu_end_call(None, None, 0, out_stats, ctypes.byref(out_err_cnt), out_err_k)

  # Restore mock_tmap_encode for the TensorMapCache binding check below
  lib.parakeet_cu_init_hopper_custom(mock_launch_ex, mock_tmap_encode)

  # Verify Kernel 0 + all 3 Kernel 2 fallbacks used non_cluster_fn (0x5555), NEVER clustered 0x3333 or 0x4444!
  assert rec["launch"] == [
    (0x1111, 16, 1, 1, 256, 65536),
    (0x5555, 9, 1, 1, 128, 32768),
    (0x5555, 16, 1, 1, 128, 32768),
    (0x5555, 16, 1, 1, 128, 32768),
  ]
  assert all(fn_id not in (0x3333, 0x4444) for fn_id, *_ in rec["launch"])
  # Kernel 3 with no non_cluster_fn triggered lazy-compile probe (-10, -2) then fallback (3)
  assert (-10, -2) in rec["fallback"]
  assert any(k == 3 for k, _ in rec["fallback"])

  # Verify cuLaunchKernelEx launches & packed 128B-aligned TMA descriptor device pointers
  assert len(rec["launch_ex"]) == 3
  assert rec["launch_ex"][0] == (
    0x2222,
    (4, 4, 1),
    (256, 1, 1),
    65536,
    [(CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, (2, 1, 1))],
    (),
  )
  k2_launch_1 = rec["launch_ex"][1]
  k2_launch_2 = rec["launch_ex"][2]
  assert k2_launch_1[:5] == (
    0x3333,
    (4, 4, 1),
    (256, 1, 1),
    65536,
    [(CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION, (2, 2, 1))],
  )
  tmap0_dptr, tmap1_dptr = k2_launch_1[5]
  assert tmap0_dptr > 0 and tmap1_dptr > 0 and tmap0_dptr != tmap1_dptr
  assert tmap0_dptr % 128 == 0 and tmap1_dptr % 128 == 0
  # Cache hit launch passes the exact same device descriptor pointers
  assert k2_launch_2[5] == (tmap0_dptr, tmap1_dptr)
  # Both 128B descriptors were uploaded to those exact slab addresses via cuMemcpyHtoDAsync
  htod_128 = [(dst, nb) for dst, nb in rec["htod"] if nb == 128]
  assert (tmap0_dptr, 128) in htod_128 and (tmap1_dptr, 128) in htod_128

  # End-to-end C cuTensorMapEncodeTiled binding through NativeCudaRuntime.tensor_map_cache
  tmap_cnt_before = len(rec["tmap_encode"])
  desc = rt.tensor_map_cache.get_or_encode(0x20000000, (64, 512), (128,), "bfloat16", (64, 64), "128B")
  assert desc is not None
  assert desc.address % 128 == 0
  assert desc.to_bytes() == bytes([0xAB] * 128)
  assert len(rec["tmap_encode"]) == tmap_cnt_before + 1
  assert rec["tmap_encode"][-1][0] == CU_TENSOR_MAP_DATA_TYPE_BFLOAT16
  assert rec["tmap_encode"][-1][8] == CU_TENSOR_MAP_SWIZZLE_128B
  assert len(rt.tensor_map_cache) == 1

  # Arena cleanup hook clears cached TMA descriptors cleanly
  rt.release_cached_arenas(allow_active=True)
  assert len(rt.tensor_map_cache) == 0

  # Reset Hopper callbacks cleanly
  lib.parakeet_cu_init_hopper_custom(None, None)
  assert rt.has_cluster_launch is False
  assert rt.has_tma is False


# ---------------------------------------------------------------------------
# 4. Synthetic SM90a / SM100a Codegen, Semiring, FlashAttention & Fallback Tests
# ---------------------------------------------------------------------------


def test_prelude_sm90_ptx_helpers_and_trimming():
  # SM80 kernel trims _CUDA_PRELUDE_TMA_CLUSTER away completely
  k_sm80 = PRELUDE + '\nextern "C" __global__ void parakeet_kernel() { parakeet_cp_async_wait(); }\n'
  trimmed_80 = _trim_cuda_prelude(k_sm80)
  assert "cp.async.wait_group 0;" in trimmed_80
  assert "prefetch.tensormap" not in trimmed_80
  assert "setmaxnreg" not in trimmed_80

  # SM90+ TMA + cluster kernel retains every required PTX instruction
  k_sm90 = (
    PRELUDE
    + '\nextern "C" __global__ void parakeet_kernel(const void* tmap) {\n'
    + "  __shared__ unsigned long long mbar[2];\n"
    + "  __shared__ float smem[256];\n"
    + "  parakeet_tma_prefetch_desc(tmap);\n"
    + "  parakeet_mbarrier_init(&mbar[0], 1u);\n"
    + "  parakeet_mbarrier_expect_tx(&mbar[0], 1024u);\n"
    + "  parakeet_tma_load_2d(smem, tmap, 0, 0, &mbar[0]);\n"
    + "  parakeet_tma_load_2d_mcast(smem, tmap, 0, 0, &mbar[0], 0x3u);\n"
    + "  parakeet_setmaxnreg_dec<40>();\n"
    + "  parakeet_setmaxnreg_inc<232>();\n"
    + "  unsigned int r = parakeet_cluster_rank();\n"
    + "  if (parakeet_elect_one_sync()) parakeet_mbarrier_arrive(&mbar[0]);\n"
    + "  parakeet_mbarrier_arrive_cluster(&mbar[0], r);\n"
    + "  parakeet_cluster_sync();\n"
    + "}\n"
  )
  trimmed_90 = _trim_cuda_prelude(k_sm90)
  for ptx_tok in (
    "prefetch.tensormap",
    "mbarrier.arrive.expect_tx.shared::cta.b64",
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes",
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster",
    "setmaxnreg.dec.sync.aligned.u32",
    "setmaxnreg.inc.sync.aligned.u32",
    "mov.u32 %0, %%cluster_ctarank;",
    "barrier.cluster.arrive;",
    "barrier.cluster.wait;",
    "elect.sync",
    "mbarrier.arrive.shared::cta.b64",
    "mapa.shared::cluster.u32",
  ):
    assert ptx_tok in trimmed_90


def test_codegen_sm90a_and_sm100a_warp_spec_tma_semiring_flash_and_prologue_fallback():
  sm80 = TargetProfile.for_cuda_arch((8, 0), tensor_cores=True)
  sm90 = TargetProfile.for_cuda_arch((9, 0), tensor_cores=True)
  sm100 = TargetProfile.for_cuda_arch((10, 0), tensor_cores=True)

  # A. BF16 GEMM + fused tanh epilogue across SM80, SM90a, and SM100a
  loop_bf, free_bf = _build_shared_tile_loop(BFloat16, fused_epilogue_tanh=True)

  # SM80: zero TMA/cluster metadata, untouched behavior
  kp80 = generate_tiled_gpu_kernel(loop_bf, free_bf, "cuda", CudaEmitter(), PRELUDE, profile=sm80, allow_blas=False)
  assert kp80 is not None
  assert "uses_tma" not in kp80.extra["tiled"]
  assert "cluster_shape" not in kp80.extra["tiled"]
  assert "arch_accelerated" not in kp80.extra

  # SM90a register-resident WMMA warp-specialized TMA + (2, 2) cluster multicast + fused tanh epilogue
  kp90 = generate_tiled_gpu_kernel(
    loop_bf,
    free_bf,
    "cuda",
    CudaEmitter(),
    PRELUDE,
    profile=sm90,
    allow_blas=False,
    allow_modern_mma=False,
    warp_specialized=True,
  )
  assert kp90 is not None
  tm90 = kp90.extra["tiled"]
  assert kp90.extra.get("arch_accelerated") is True
  assert tm90["uses_tma"] is True
  assert tm90["warp_specialized"] is True
  assert tm90["cluster_shape"] == (2, 2)
  assert tm90["launch_cluster"] == (2, 2, 1)
  assert tm90["threads"] == 384
  assert tm90["warp_roles"].producer_warps == 4
  assert tm90["warp_roles"].compute_warps == 8
  trimmed90 = _trim_cuda_prelude(kp90.source)
  for tok in (
    "ab_full_mbar[",
    "ab_empty_mbar[",
    "parakeet_tma_prefetch_desc(",
    "prefetch.tensormap",
    "parakeet_mbarrier_expect_tx(",
    "mbarrier.arrive.expect_tx.shared::cta.b64",
    "parakeet_tma_load_2d_mcast(",
    "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes",
    ".multicast::cluster",
    "parakeet_setmaxnreg_dec<40>();",
    "parakeet_setmaxnreg_inc<232>();",
    "setmaxnreg.dec.sync.aligned.u32",
    "setmaxnreg.inc.sync.aligned.u32",
    "parakeet_cluster_sync();",
    "parakeet_fence_mbarrier_init_cluster();",
    "fence.mbarrier_init.release.cluster;",
    "parakeet_mbarrier_arrive(",
    "parakeet_mbarrier_arrive_cluster(",
    "mbarrier.arrive.release.cluster.shared::cluster.b64",
    "const void* parakeet_tmap_a",
    "const void* parakeet_tmap_b",
    "tanh",
  ):
    assert tok in trimmed90

  # SM100a Blackwell register-resident WMMA uses warp-specialized TMA + (2, 2) cluster
  # with register-resident compute+epilogue WGs (uses_tmem=False; TMEM split is reserved for tcgen05)
  kp100 = generate_tiled_gpu_kernel(
    loop_bf,
    free_bf,
    "cuda",
    CudaEmitter(),
    PRELUDE,
    profile=sm100,
    allow_blas=False,
    allow_modern_mma=False,
    warp_specialized=True,
  )
  assert kp100 is not None
  tm100 = kp100.extra["tiled"]
  assert kp100.extra.get("arch_accelerated") is True
  assert tm100["uses_tma"] is True
  assert tm100["warp_specialized"] is True
  assert tm100["cluster_shape"] == (2, 2)
  assert tm100["threads"] == 384
  assert tm100["warp_roles"].uses_tmem is False
  assert tm100["warp_roles"].producer_warps == 4
  assert tm100["warp_roles"].compute_warps == 8
  assert len(tm100["tma_operands"]) == 2
  assert "non_cluster_fallback" in tm100
  assert "parakeet_setmaxnreg_inc<232>();" in kp100.source
  assert "parakeet_setmaxnreg_dec<40>();" in kp100.source
  assert "parakeet_tma_load_2d_mcast(" in kp100.source

  # B. Arbitrary user-defined custom semiring (min_plus) works with SM90a warp-specialized TMA!
  loop_mp, free_mp = _build_shared_tile_loop(Float32, min_plus_semiring=True)
  kp_mp = generate_tiled_gpu_kernel(
    loop_mp,
    free_mp,
    "cuda",
    CudaEmitter(),
    PRELUDE,
    profile=TargetProfile.for_cuda_arch((9, 0), tensor_cores=False),
    allow_blas=False,
    warp_specialized=True,
  )
  assert kp_mp is not None
  assert kp_mp.extra["tiled"]["uses_tma"] is True
  assert kp_mp.extra["tiled"]["warp_specialized"] is True
  assert kp_mp.extra["tiled"]["cluster_shape"] == (2, 2)
  assert "parakeet_tma_load_2d_mcast(" in kp_mp.source
  assert "parakeet_setmaxnreg_dec<40>();" in kp_mp.source
  assert "parakeet_setmaxnreg_inc<232>();" in kp_mp.source

  # C. Fused prologue (sin(a) @ b) cleanly falls back to uniform cooperative staging (NO TMA, NO setmaxnreg)!
  loop_sin, free_sin = _build_shared_tile_loop(Float32, fused_prologue_sin=True)
  assert stage_supports_tma(loop_sin.shared_tile.stages[0], None, "128B") is False
  for prof in (sm90, sm100, TargetProfile.for_cuda_arch((9, 0), tensor_cores=False)):
    kp_sin = generate_tiled_gpu_kernel(
      loop_sin, free_sin, "cuda", CudaEmitter(), PRELUDE, profile=prof, allow_blas=False, warp_specialized=True
    )
    assert kp_sin is not None
    tm_sin = kp_sin.extra["tiled"]
    assert tm_sin["uses_tma"] is False
    assert tm_sin.get("warp_specialized", False) is False
    assert tm_sin["cluster_shape"] == (1, 1)
    assert tm_sin["warp_roles"].is_specialized is False
    trimmed_sin = _trim_cuda_prelude(kp_sin.source)
    assert "parakeet_tma_load_2d" not in trimmed_sin
    assert "parakeet_setmaxnreg" not in trimmed_sin
    assert "sin" in trimmed_sin

  # D. MonoidalTilePlan (FlashAttention KV streaming) with SM90a warp-specialized TMA + (2, 1) cluster KV multicast!
  flash_loop, flash_free = _build_flash_monoidal_loop(fused_k_sin=False)
  kp_flash90 = generate_monoidal_gpu_kernel(
    flash_loop, flash_free, "cuda", CudaEmitter(), PRELUDE, profile=sm90, warp_specialized=True
  )
  assert kp_flash90 is not None
  assert kp_flash90.extra.get("arch_accelerated") is True
  assert kp_flash90.extra["tiled"]["uses_tma"] is True
  assert kp_flash90.extra["tiled"]["warp_specialized"] is True
  assert kp_flash90.extra["tiled"]["cluster_shape"] == (2, 1)
  assert "parakeet_tma_prefetch_desc(parakeet_tmap_k);" in kp_flash90.source
  assert "parakeet_tma_prefetch_desc(parakeet_tmap_v);" in kp_flash90.source
  assert "parakeet_tma_load_2d_mcast(" in kp_flash90.source
  assert "parakeet_setmaxnreg_dec<40>();" in kp_flash90.source
  assert "parakeet_setmaxnreg_inc<232>();" in kp_flash90.source

  # FlashAttention with fused prologue on K (sin(K)) falls back cleanly to uniform cooperative staging!
  flash_sin_loop, flash_sin_free = _build_flash_monoidal_loop(fused_k_sin=True)
  kp_flash_sin = generate_monoidal_gpu_kernel(
    flash_sin_loop, flash_sin_free, "cuda", CudaEmitter(), PRELUDE, profile=sm90, warp_specialized=True
  )
  assert kp_flash_sin is not None
  assert kp_flash_sin.extra["tiled"]["uses_tma"] is False
  assert kp_flash_sin.extra["tiled"]["cluster_shape"] == (1, 1)
  assert "parakeet_tma_load_2d" not in _trim_cuda_prelude(kp_flash_sin.source)


@_SKIP_NON_POSIX
def test_emitted_warp_specialized_tma_kernels_compile_cleanly_as_cpp(tmp_path):
  """Verify emitted SM90a and SM100a warp-specialized TMA kernels (MMA, custom semiring,
  and FlashAttention KV streaming) are syntactically and type-valid C++ under SIM_SHIM_TILED."""
  cxx = os.environ.get("CXX", "c++")
  sm90 = TargetProfile.for_cuda_arch((9, 0), tensor_cores=True)
  sm100 = TargetProfile.for_cuda_arch((10, 0), tensor_cores=True)

  cases = [
    (
      "sm90_bf16_gemm",
      generate_tiled_gpu_kernel(
        *_build_shared_tile_loop(BFloat16, fused_epilogue_tanh=True),
        "cuda",
        CudaEmitter(),
        PRELUDE,
        profile=sm90,
        allow_blas=False,
        warp_specialized=True,
      ),
    ),
    (
      "sm100_bf16_gemm",
      generate_tiled_gpu_kernel(
        *_build_shared_tile_loop(BFloat16, fused_epilogue_tanh=True),
        "cuda",
        CudaEmitter(),
        PRELUDE,
        profile=sm100,
        allow_blas=False,
        warp_specialized=True,
      ),
    ),
    (
      "sm90_min_plus_semiring",
      generate_tiled_gpu_kernel(
        *_build_shared_tile_loop(Float32, min_plus_semiring=True),
        "cuda",
        CudaEmitter(),
        PRELUDE,
        profile=TargetProfile.for_cuda_arch((9, 0), tensor_cores=False),
        allow_blas=False,
        warp_specialized=True,
      ),
    ),
    (
      "sm90_flash_kv",
      generate_monoidal_gpu_kernel(
        *_build_flash_monoidal_loop(),
        "cuda",
        CudaEmitter(),
        PRELUDE,
        profile=sm90,
        warp_specialized=True,
      ),
    ),
  ]

  for tag, kp in cases:
    assert kp is not None
    cpp_path = tmp_path / f"{tag}.cpp"
    obj_path = tmp_path / f"{tag}.o"
    cpp_path.write_text(SIM_SHIM_TILED + kp.source)
    res = subprocess.run(
      [cxx, "-std=c++17", "-O1", "-c", str(cpp_path), "-o", str(obj_path)],
      capture_output=True,
      text=True,
    )
    assert res.returncode == 0, f"{tag} failed to compile:\n{res.stderr}"


def test_emit_warp_specialized_tma_pipeline_direct_unit_unicast_and_multicast():
  sm90 = TargetProfile.for_cuda_arch((9, 0))
  wr90 = choose_warp_role_plan(sm90, compute_warpgroups=1)
  cp_uni = ClusterPlan(1, 1, uses_dsmem=False)
  ops = (
    TmaStageOperand("a", "tmap_a", lambda s: f"sh_a[{s}]", lambda k: k, lambda _k: "i0", 8192, side="row"),
    TmaStageOperand("b", "tmap_b", lambda s: f"sh_b[{s}]", lambda _k: "j0", lambda k: k, 8192, side="col"),
  )
  lines_uni: list[str] = []
  emit_warp_specialized_tma_pipeline(
    3,
    64,
    wr90,
    cp_uni,
    ops,
    lambda stg, kv, pad: lines_uni.append(f"{pad}USER_COMPUTE({stg}, {kv});"),
    lines_uni,
  )
  code_uni = "\n".join(lines_uni)
  assert "parakeet_tma_load_2d(sh_a[parakeet_prod_stage], tmap_a," in code_uni
  assert "parakeet_tma_load_2d_mcast" not in code_uni
  assert "parakeet_mbarrier_expect_tx(&ab_full_mbar[parakeet_prod_stage], 16384u);" in code_uni
  assert "USER_COMPUTE(parakeet_cons_stage, parakeet_k0);" in code_uni
  assert "parakeet_cluster_sync" not in code_uni

  # Non-specialized WarpRolePlan raises cleanly
  wr_uniform = choose_warp_role_plan(TargetProfile.for_cuda_arch((8, 0)))
  with pytest.raises(ValueError):
    emit_warp_specialized_tma_pipeline(2, 32, wr_uniform, cp_uni, ops, lambda *_: None, [])


@_SKIP_NON_POSIX
def test_cuda_sim_sm80_zero_regression_parity(monkeypatch):
  """Confirm SM80 fused prologue, custom semiring, and GEMM parity remain intact."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  rng = np.random.default_rng(7310)
  a = (rng.standard_normal((64, 48)) * 0.2).astype(np.float32)
  b = (rng.standard_normal((48, 64)) * 0.2).astype(np.float32)

  @par.jit
  def sin_mm(x, y):
    return np.sin(x) @ y

  @par.jit
  def min_plus(x, y):
    return np.min(x[:, None, :] + y.T[None, :, :], axis=2)

  with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=False):
    got_sin = np.asarray(sin_mm(a, b))
    got_mp = np.asarray(min_plus(a, b))
  np.testing.assert_allclose(got_sin, np.sin(a) @ b, atol=1e-4, rtol=1e-4)
  np.testing.assert_allclose(got_mp, np.min(a[:, None, :] + b.T[None, :, :], axis=2), atol=1e-4, rtol=1e-4)


@_SKIP_NON_POSIX
def test_enabled_tma_kernel_end_to_end_and_cluster_fallback(monkeypatch):
  """Run enabled SM90a warp-specialized TMA kernels (unicast TMA + real mbarrier handoffs)
  end-to-end numerically AND verify dynamic odd shapes / missing cluster launch select
  ``non_cluster_fallback`` instead of launching a clustered kernel without a cluster."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  dev = CudaDevice.get()
  sm90_simt = TargetProfile.for_cuda_arch((9, 0), tensor_cores=False)
  rng = np.random.default_rng(7319)

  def _run_plan_end_to_end(plan, a_arr, b_arr, c_arr, m_val, n_val, k_val):
    from parakeet.backends.cuda import _PkBuf
    from parakeet.backends.device import ctype_of

    fields = []
    for v in plan.scalars:
      fields.append((v.name, ctype_of(v.type)))
    for v in plan.bufs:
      fields.append((v.name, ctypes.c_void_p))
    ctx_cls = type("SimTmaCtx", (ctypes.Structure,), {"_fields_": fields})
    plan.host_struct = ctx_cls

    b_a = _PkBuf(a_arr.ctypes.data, a_arr.nbytes, 1, 0)
    b_b = _PkBuf(b_arr.ctypes.data, b_arr.nbytes, 1, 0)
    b_c = _PkBuf(c_arr.ctypes.data, c_arr.nbytes, 1, 2)
    ctx_vals = {}
    dim_map = {"M": m_val, "N": n_val, "K": k_val}
    for v in plan.scalars:
      ctx_vals[v.name] = dim_map[v.name.split("_", 1)[0]]
    buf_map = {"a": ctypes.addressof(b_a), "b": ctypes.addressof(b_b), "c": ctypes.addressof(b_c)}
    for v in plan.bufs:
      ctx_vals[v.name] = buf_map[v.name.split("_", 1)[0]]
    ctx = ctx_cls(**ctx_vals)

    dev._state.cache.clear()
    dev._state.pinned.clear()
    dev.run(plan, ctypes.addressof(ctx), m_val * n_val, 1)
    # Download dirty output buffer back to c_arr
    hit = dev._state.cache.get(c_arr.ctypes.data)
    assert hit is not None
    dev.download(hit.dev, c_arr.ctypes.data, c_arr.nbytes)
    dev._state.cache.clear()

  # 1. Enabled unicast TMA (1x1 tile -> cluster_shape=(1,1), uses_tma=True) SIMT GEMM + fused tanh epilogue!
  loop_u, free_u = _build_shared_tile_loop(Float32, m_const=64, n_const=64, k_const=48, fused_epilogue_tanh=True)
  kp_u = generate_tiled_gpu_kernel(
    loop_u, free_u, "cuda", CudaEmitter(), PRELUDE, profile=sm90_simt, allow_blas=False, warp_specialized=True
  )
  assert kp_u is not None
  tm_u = kp_u.extra["tiled"]
  assert tm_u["uses_tma"] is True
  assert tm_u["cluster_shape"] == (1, 1)
  assert "launch_cluster" not in tm_u
  assert len(tm_u["tma_operands"]) == 2
  assert "non_cluster_fallback" in tm_u

  a1 = (rng.standard_normal((64, 48)) * 0.2).astype(np.float32)
  b1 = (rng.standard_normal((48, 64)) * 0.2).astype(np.float32)
  c1 = np.zeros((64, 64), dtype=np.float32)
  _run_plan_end_to_end(kp_u, a1, b1, c1, 64, 64, 48)
  # Unicast TMA ran the primary TMA kernel itself (non_cluster_fallback was NOT compiled!)
  assert tm_u["non_cluster_fallback"]["compiled"] is None
  np.testing.assert_allclose(c1, np.tanh(a1 @ b1), atol=1e-4, rtol=1e-4)

  # 2. Enabled unicast TMA custom semiring (min_plus) end-to-end numerical parity!
  loop_mp, free_mp = _build_shared_tile_loop(Float32, m_const=64, n_const=64, k_const=48, min_plus_semiring=True)
  kp_mp = generate_tiled_gpu_kernel(
    loop_mp, free_mp, "cuda", CudaEmitter(), PRELUDE, profile=sm90_simt, allow_blas=False, warp_specialized=True
  )
  assert kp_mp is not None and kp_mp.extra["tiled"]["uses_tma"] is True
  assert kp_mp.extra["tiled"]["cluster_shape"] == (1, 1)
  c_mp = np.zeros((64, 64), dtype=np.float32)
  _run_plan_end_to_end(kp_mp, a1, b1, c_mp, 64, 64, 48)
  assert kp_mp.extra["tiled"]["non_cluster_fallback"]["compiled"] is None
  np.testing.assert_allclose(c_mp, np.min(a1[:, None, :] + b1.T[None, :, :], axis=2), atol=1e-4, rtol=1e-4)

  # 3. Dynamic-shape clustered (2, 2) TMA kernel on odd shape (192x192 -> 3x3 tiles) & missing cluster launch:
  # MUST select non_cluster_fallback (NEVER launch the clustered kernel without a cluster!) and match reference!
  loop_cl, free_cl = _build_shared_tile_loop(Float32, fused_epilogue_tanh=True)
  kp_cl = generate_tiled_gpu_kernel(
    loop_cl, free_cl, "cuda", CudaEmitter(), PRELUDE, profile=sm90_simt, allow_blas=False, warp_specialized=True
  )
  assert kp_cl is not None
  tm_cl = kp_cl.extra["tiled"]
  assert tm_cl["uses_tma"] is True
  assert tm_cl["launch_cluster"] == (2, 2, 1)
  assert "non_cluster_fallback" in tm_cl

  a_odd = (rng.standard_normal((192, 48)) * 0.15).astype(np.float32)
  b_odd = (rng.standard_normal((48, 192)) * 0.15).astype(np.float32)
  c_odd = np.zeros((192, 192), dtype=np.float32)
  _run_plan_end_to_end(kp_cl, a_odd, b_odd, c_odd, 192, 192, 48)
  # Fallback was compiled & executed instead of the clustered kernel!
  assert tm_cl["non_cluster_fallback"]["compiled"] is not None
  np.testing.assert_allclose(c_odd, np.tanh(a_odd @ b_odd), atol=1e-4, rtol=1e-4)

  # 4. Clustered kernel with non_cluster_fallback removed refuses to launch without cluster support!
  tm_cl["non_cluster_fallback"] = None
  with pytest.raises(RuntimeError, match="non_cluster_fallback"):
    _run_plan_end_to_end(kp_cl, a_odd, b_odd, c_odd, 192, 192, 48)


@_SKIP_NON_POSIX
def test_wmma_lse_and_flash_ws_tma_end_to_end_pass2_regressions(monkeypatch):
  """End-to-end simulator regression tests for Pass-2 correctness fixes on PR #742:
  1. Enabled WMMA TMA kernel (variants=[primary_var]) runs TMA path cleanly via CudaDevice.run.
  2. Enabled monoid_lse WS TMA kernel with multi-tile N=256>128 + target gather matches NumPy.
  3. Enabled FlashAttention WS TMA KV kernel with K=80>bk and D=72>d_box matches NumPy
     (no K truncation and no dropped D columns).
  4. int32 scalars rejected by extract_tma_2d_operand_meta; Split-K disabled on WS TMA;
     inf float scalar in CudaDevice.run does not crash TMA metadata resolution.
  """
  from parakeet.backends.cuda import _PkBuf
  from parakeet.backends.device import ctype_of
  from parakeet.backends.gpu_tma import extract_tma_2d_operand_meta
  from parakeet.ndtypes import Int32

  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  dev = CudaDevice.get()
  sm90_tc = TargetProfile.for_cuda_arch((9, 0), tensor_cores=True)
  rng = np.random.default_rng(7321)

  def _run_generic(plan, scalar_vals: dict, buf_arrays: dict[str, np.ndarray], total_n: int, out_keys: tuple[str, ...]):
    fields = [(v.name, ctype_of(v.type)) for v in plan.scalars] + [(v.name, ctypes.c_void_p) for v in plan.bufs]
    ctx_cls = type("SimCtx", (ctypes.Structure,), {"_fields_": fields})
    plan.host_struct = ctx_cls
    pk_bufs = {}
    ctx_vals = {}
    for v in plan.scalars:
      ctx_vals[v.name] = scalar_vals[v.name.split("_", 1)[0]]
    for v in plan.bufs:
      arr = buf_arrays[v.name.split("_", 1)[0]]
      pk = _PkBuf(arr.ctypes.data, arr.nbytes, 1, 0)
      pk_bufs[v.name] = pk
      ctx_vals[v.name] = ctypes.addressof(pk)
    ctx = ctx_cls(**ctx_vals)
    dev._state.cache.clear()
    dev._state.pinned.clear()
    dev.run(plan, ctypes.addressof(ctx), total_n, 1)
    for k in out_keys:
      arr = buf_arrays[k]
      hit = dev._state.cache.get(arr.ctypes.data)
      assert hit is not None
      dev.download(hit.dev, arr.ctypes.data, arr.nbytes)
    dev._state.cache.clear()

  # 1. Enabled WMMA TMA kernel (64x64x64 Float32 -> unicast TMA, single primary variant, no Split-K)
  loop_wm, free_wm = _build_shared_tile_loop(Float32, m_const=64, n_const=64, k_const=64, fused_epilogue_tanh=True)
  kp_wm = generate_tiled_gpu_kernel(
    loop_wm, free_wm, "cuda", CudaEmitter(), PRELUDE, profile=sm90_tc, allow_blas=False, warp_specialized=True
  )
  assert kp_wm is not None
  tm_wm = kp_wm.extra["tiled"]
  assert tm_wm["uses_tma"] is True
  assert len(tm_wm["variants"]) == 1
  assert "split_k" not in tm_wm
  a_wm = (rng.standard_normal((64, 64)) * 0.2).astype(np.float32)
  b_wm = (rng.standard_normal((64, 64)) * 0.2).astype(np.float32)
  c_wm = np.zeros((64, 64), dtype=np.float32)
  _run_generic(kp_wm, {}, {"a": a_wm, "b": b_wm, "c": c_wm}, 64 * 64, ("c",))
  assert tm_wm["non_cluster_fallback"]["compiled"] is None
  np.testing.assert_allclose(c_wm, np.tanh(a_wm @ b_wm), atol=2e-3, rtol=2e-3)

  # 2. Enabled monoid_lse WS TMA kernel with N=256 (> bn=128) and target gather
  m_c, n_c, k_c = ir.Const(64, I), ir.Const(256, I), ir.Const(64, I)
  hi, hk, wj, wk = ir.Var("hi", I), ir.Var("hk", I), ir.Var("wj", I), ir.Var("wk", I)
  lo_i = ir.Var("lo_i", I)
  h_buf = ir.Var("h", BufType(Float32))
  w_buf = ir.Var("w", BufType(Float32))
  tgt_buf = ir.Var("tgt", BufType(I))
  lse_buf = ir.Var("lse", BufType(Float32))
  out_buf = ir.Var("out", BufType(Float32))
  sh_h = ir.Var("sh_h", BufType(Float32))
  sh_w = ir.Var("sh_w", BufType(Float32))
  st_h = ir.TileStage(
    buf=sh_h,
    shape=(m_c, k_c),
    index=(hi, hk),
    body=[],
    value=ir.Load(h_buf, ir.Prim("add", (ir.Prim("mul", (hi, k_c), I), hk), I)),
    scope=ir.Scope("sh"),
  )
  st_w = ir.TileStage(
    buf=sh_w,
    shape=(n_c, k_c),
    index=(wj, wk),
    body=[],
    value=ir.Load(w_buf, ir.Prim("add", (ir.Prim("mul", (wj, k_c), I), wk), I)),
    scope=ir.Scope("sw"),
  )
  lse_plan = ir.MonoidalTilePlan(
    kind="monoid_lse",
    elt=Float32,
    batch_shape=(),
    batch_index=(),
    m_dim=m_c,
    n_dim=n_c,
    k_dim=k_c,
    stages={"h": st_h, "w": st_w},
    out_bufs={"lse": lse_buf, "out": out_buf},
    aux_exprs={"target_buf": tgt_buf, "target_index": lo_i},
  )
  lse_loop = ir.ParLoop(
    total=m_c,
    nchunks=ir.Const(1, I),
    chunk=ir.Var("c", I),
    start=ir.Var("s", I),
    stop=ir.Var("e", I),
    body=[],
    scope=ir.Scope("par_lse"),
    monoidal_tile=lse_plan,
  )
  kp_lse = generate_monoidal_gpu_kernel(
    lse_loop,
    [h_buf, w_buf, tgt_buf, lse_buf, out_buf],
    "cuda",
    CudaEmitter(),
    PRELUDE,
    profile=sm90_tc,
    warp_specialized=True,
  )
  assert kp_lse is not None
  tm_lse = kp_lse.extra["tiled"]
  assert tm_lse["uses_tma"] is True
  assert tm_lse["cluster_shape"] == (1, 1)
  assert "parakeet_bar_sync(1, 256);" in kp_lse.source
  h_arr = (rng.standard_normal((64, 64)) * 0.2).astype(np.float32)
  w_arr = (rng.standard_normal((256, 64)) * 0.2).astype(np.float32)
  tgt_arr = rng.integers(0, 256, size=(64,), dtype=np.int64)
  lse_out = np.zeros((64,), dtype=np.float32)
  ce_out = np.zeros((64,), dtype=np.float32)
  _run_generic(
    kp_lse,
    {},
    {"h": h_arr, "w": w_arr, "tgt": tgt_arr, "lse": lse_out, "out": ce_out},
    64,
    ("lse", "out"),
  )
  assert tm_lse["non_cluster_fallback"]["compiled"] is None
  logits_ref = h_arr @ w_arr.T
  mx_ref = np.max(logits_ref, axis=1)
  lse_ref = mx_ref + np.log(np.sum(np.exp(logits_ref - mx_ref[:, None]), axis=1))
  picked_ref = logits_ref[np.arange(64), tgt_arr]
  np.testing.assert_allclose(lse_out, lse_ref, atol=3e-3, rtol=3e-3)
  np.testing.assert_allclose(ce_out, picked_ref - lse_ref, atol=3e-3, rtol=3e-3)

  # 3. Enabled FlashAttention WS TMA KV kernel with K=80 (> bk=64) and D=72 (> d_box=64)
  # Use constant M=32 so cluster=(1, 1) unicast TMA executes directly in SimulatorDriver!
  m_f = ir.Const(32, I)
  n_f, k_f, d_f = ir.Var("N", I), ir.Var("K", I), ir.Var("D", I)
  qi, qk, kj, kk, vj, vd = (
    ir.Var("qi", I),
    ir.Var("qk", I),
    ir.Var("kj", I),
    ir.Var("kk", I),
    ir.Var("vj", I),
    ir.Var("vd", I),
  )
  q_buf = ir.Var("q", BufType(Float32))
  k_buf = ir.Var("k", BufType(Float32))
  v_buf = ir.Var("v", BufType(Float32))
  o_buf = ir.Var("o", BufType(Float32))
  st_q = ir.TileStage(
    ir.Var("sh_q", BufType(Float32)),
    (m_f, k_f),
    (qi, qk),
    [],
    ir.Load(q_buf, ir.Prim("add", (ir.Prim("mul", (qi, k_f), I), qk), I)),
    ir.Scope("sq"),
  )
  st_k = ir.TileStage(
    ir.Var("sh_k", BufType(Float32)),
    (n_f, k_f),
    (kj, kk),
    [],
    ir.Load(k_buf, ir.Prim("add", (ir.Prim("mul", (kj, k_f), I), kk), I)),
    ir.Scope("sk"),
  )
  st_v = ir.TileStage(
    ir.Var("sh_v", BufType(Float32)),
    (n_f, d_f),
    (vj, vd),
    [],
    ir.Load(v_buf, ir.Prim("add", (ir.Prim("mul", (vj, d_f), I), vd), I)),
    ir.Scope("sv"),
  )
  fl_plan = ir.MonoidalTilePlan(
    kind="flash_monoid",
    elt=Float32,
    batch_shape=(),
    batch_index=(),
    m_dim=m_f,
    n_dim=n_f,
    k_dim=k_f,
    d_dim=d_f,
    stages={"q": st_q, "k": st_k, "v": st_v},
    out_bufs={"o": o_buf},
    score_scale=ir.Const(0.125, Float32),
  )
  fl_loop = ir.ParLoop(
    total=m_f,
    nchunks=ir.Const(1, I),
    chunk=ir.Var("c", I),
    start=ir.Var("s", I),
    stop=ir.Var("e", I),
    body=[],
    scope=ir.Scope("par_fl"),
    monoidal_tile=fl_plan,
  )
  sm90_simt = TargetProfile.for_cuda_arch((9, 0), tensor_cores=False)
  kp_fl = generate_monoidal_gpu_kernel(
    fl_loop,
    [n_f, k_f, d_f, q_buf, k_buf, v_buf, o_buf],
    "cuda",
    CudaEmitter(),
    PRELUDE,
    profile=sm90_simt,
    warp_specialized=True,
  )
  assert kp_fl is not None and kp_fl.extra["tiled"]["uses_tma"] is True
  assert kp_fl.extra["tiled"]["cluster_shape"] == (1, 1)
  q_arr = (rng.standard_normal((32, 80)) * 0.2).astype(np.float32)
  k_arr = (rng.standard_normal((96, 80)) * 0.2).astype(np.float32)
  v_arr = (rng.standard_normal((96, 72)) * 0.2).astype(np.float32)
  o_arr = np.zeros((32, 72), dtype=np.float32)
  _run_generic(
    kp_fl,
    {"N": 96, "K": 80, "D": 72},
    {"q": q_arr, "k": k_arr, "v": v_arr, "o": o_arr},
    32,
    ("o",),
  )
  assert kp_fl.extra["tiled"]["non_cluster_fallback"]["compiled"] is None
  scores_ref = (q_arr @ k_arr.T) * 0.125
  scores_ref = scores_ref - np.max(scores_ref, axis=1, keepdims=True)
  probs_ref = np.exp(scores_ref) / np.sum(np.exp(scores_ref), axis=1, keepdims=True)
  np.testing.assert_allclose(o_arr, probs_ref @ v_arr, atol=1e-4, rtol=1e-4)

  # 4. int32 scalar must be rejected by extract_tma_2d_operand_meta (cuda_rt reads 64-bit scalars)
  k_i32 = ir.Var("K32", Int32)
  ri, rk = ir.Var("ri", I), ir.Var("rk", I)
  a_b = ir.Var("a", BufType(Float32))
  idx_i32 = ir.Prim("add", (ir.Prim("mul", (ri, ir.Cast(k_i32, I)), I), rk), I)
  st_i32 = ir.TileStage(
    ir.Var("sha", BufType(Float32)), (m_f, k_i32), (ri, rk), [], ir.Load(a_b, idx_i32), ir.Scope("s32")
  )
  assert (
    extract_tma_2d_operand_meta(
      st_i32,
      (a_b, [], idx_i32),
      [a_b],
      [k_i32],
      param_name="parakeet_tmap_a",
      box_fast=16,
      box_slow=32,
      elem_dtype=Float32,
      swizzle_mode="none",
      d0_fast=False,
    )
    is None
  )


def test_five_operand_plan_routes_to_non_tma_and_matches_native_launch_args():
  """Plans with > MAX_TMA_OPS (4) inputs (e.g. 4 unit-stride row inputs + 1 col input)
  must route cleanly to the non-TMA path before emitting parakeet_tmap_* parameters so
  the kernel signature parameter count always matches the native launch argument count."""
  import re
  from types import SimpleNamespace

  from parakeet.backends.cuda import _build_native_descs
  from parakeet.backends.cuda_rt import MAX_TMA_OPS
  from parakeet.backends.device import ctype_of

  def _build_multi_row_plan(n_rows: int):
    m_v, n_v, k_v = ir.Var("M", I), ir.Var("N", I), ir.Var("K", I)
    i_v, j_v, kk_v = ir.Var("i", I), ir.Var("j", I), ir.Var("k", I)
    c_buf = ir.Var("c", BufType(Float32))

    stages: list[ir.TileStage] = []
    sides: list[str] = []
    svars: list[ir.Var] = []
    in_bufs: list[ir.Var] = []
    for idx in range(n_rows):
      ri, rk = ir.Var(f"ri{idx}", I), ir.Var(f"rk{idx}", I)
      a_b = ir.Var(f"a{idx}", BufType(Float32))
      sh = ir.Var(f"sh_a{idx}", BufType(Float32))
      sv = ir.Var(f"sv_a{idx}", Float32)
      a_idx = ir.Prim("add", (ir.Prim("mul", (ri, k_v), I), rk), I)
      stages.append(
        ir.TileStage(
          buf=sh, shape=(m_v, k_v), index=(ri, rk), body=[], value=ir.Load(a_b, a_idx), scope=ir.Scope(f"sa{idx}")
        )
      )
      sides.append("row")
      svars.append(sv)
      in_bufs.append(a_b)

    cj, ck = ir.Var("cj", I), ir.Var("ck", I)
    b_buf = ir.Var("b", BufType(Float32))
    sh_b = ir.Var("sh_b", BufType(Float32))
    sv_b = ir.Var("sv_b", Float32)
    b_idx = ir.Prim("add", (ir.Prim("mul", (ck, n_v), I), cj), I)
    stages.append(
      ir.TileStage(
        buf=sh_b, shape=(n_v, k_v), index=(cj, ck), body=[], value=ir.Load(b_buf, b_idx), scope=ir.Scope("sb")
      )
    )
    sides.append("col")
    svars.append(sv_b)
    in_bufs.append(b_buf)

    mixed_body: list[ir.Stmt] = []
    row_sum: ir.Expr = svars[0]
    for idx in range(1, n_rows):
      tmp = ir.Var(f"rsum_{idx}", Float32)
      mixed_body.append(ir.Assign(tmp, ir.Prim("add", (row_sum, svars[idx]), Float32)))
      row_sum = tmp
    prod_v = ir.Var("prod", Float32)
    mixed_body.append(ir.Assign(prod_v, ir.Prim("mul", (row_sum, sv_b), Float32)))

    acc_a, acc_b, res_v = ir.Var("acc_a", Float32), ir.Var("acc_b", Float32), ir.Var("res", Float32)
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
    c_idx = ir.Prim("add", (ir.Prim("mul", (i_v, n_v), I), j_v), I)
    stplan = ir.SharedTilePlan(
      shape=(m_v, n_v),
      index=(i_v, j_v),
      before=[],
      reduce=red,
      after=[ir.Store(c_buf, c_idx, res_v)],
      stages=stages,
      stage_sides=tuple(sides),
      stage_vars=tuple(svars),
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
    return loop, [m_v, n_v, k_v, *in_bufs, c_buf]

  def _count_emitted_kernel_params(source: str) -> tuple[int, int]:
    m = re.search(r'extern "C" __global__ void parakeet_kernel\((.*?)\)\s*\{', source, re.S)
    assert m is not None
    raw_params = [p.strip() for p in m.group(1).split(",") if p.strip()]
    tmap_params = [p for p in raw_params if "parakeet_tmap_" in p]
    return len(raw_params), len(tmap_params)

  def _attach_dummy_compiled(kp):
    fields = [(v.name, ctype_of(v.type)) for v in kp.scalars] + [(v.name, ctypes.c_void_p) for v in kp.bufs]
    kp.host_struct = type("DummyCtx", (ctypes.Structure,), {"_fields_": fields})
    kp.compiled = SimpleNamespace(ptr=0x123456)
    return SimpleNamespace(module=SimpleNamespace(kernels=[SimpleNamespace(device=kp)]))

  sm90_simt = TargetProfile.for_cuda_arch((9, 0), tensor_cores=False)

  # 5 operands (4 row + 1 col > MAX_TMA_OPS=4): MUST route cleanly to non-TMA path!
  loop5, free5 = _build_multi_row_plan(4)
  kp5 = generate_tiled_gpu_kernel(
    loop5, free5, "cuda", CudaEmitter(), PRELUDE, profile=sm90_simt, allow_blas=False, warp_specialized=True
  )
  assert kp5 is not None
  tm5 = kp5.extra["tiled"]
  assert tm5["uses_tma"] is False
  assert tm5["tma_eligible"] is False
  assert tm5.get("warp_specialized", False) is False
  assert tm5.get("tma_operands", ()) == ()
  assert tm5.get("tma_descriptor_params", ()) == ()
  n_params5, n_tmap5 = _count_emitted_kernel_params(kp5.source)
  assert n_tmap5 == 0
  descs5, n5 = _build_native_descs(_attach_dummy_compiled(kp5))
  assert n5 == 1 and descs5[0].cu_fn == 0x123456 and descs5[0].n_tma_ops == 0
  # Native launch packs: total, csize, n_scalars, flag, info, n_bufs, n_tma_ops
  assert (2 + descs5[0].n_scalars + 2 + descs5[0].n_bufs + descs5[0].n_tma_ops) == n_params5

  # 4 operands (3 row + 1 col == MAX_TMA_OPS=4): eligible for TMA, exact 4-param match!
  loop4, free4 = _build_multi_row_plan(3)
  kp4 = generate_tiled_gpu_kernel(
    loop4, free4, "cuda", CudaEmitter(), PRELUDE, profile=sm90_simt, allow_blas=False, warp_specialized=True
  )
  assert kp4 is not None
  tm4 = kp4.extra["tiled"]
  assert tm4["uses_tma"] is True
  assert len(tm4["tma_operands"]) == MAX_TMA_OPS == 4
  n_params4, n_tmap4 = _count_emitted_kernel_params(kp4.source)
  assert n_tmap4 == 4
  descs4, n4 = _build_native_descs(_attach_dummy_compiled(kp4))
  assert n4 == 1 and descs4[0].cu_fn == 0x123456 and descs4[0].n_tma_ops == 4
  assert (2 + descs4[0].n_scalars + 2 + descs4[0].n_bufs + descs4[0].n_tma_ops) == n_params4

  # Defense-in-depth: _build_native_descs must NEVER silently truncate > MAX_TMA_OPS operands!
  tm4["tma_operands"] = (*tm4["tma_operands"], tm4["tma_operands"][0])
  descs_over, _ = _build_native_descs(_attach_dummy_compiled(kp4))
  assert not descs_over[0].cu_fn and descs_over[0].n_tma_ops == 0
