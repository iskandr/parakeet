"""Tests for Issue #727: Coalesced SMEM-staged and double-buffered GPU epilogue
writeout (stmatrix.x4, 128-bit uint4 vector stores, paired 32-bit fallback, and
SM90/SM100 TMA bulk-store pipelining)."""

from __future__ import annotations

import inspect
import os

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.cuda import PRELUDE, CudaEmitter, SimulatorDriver, _trim_cuda_prelude
from parakeet.backends.device import KernelPlan
from parakeet.backends.gpu_layout import SwizzleSpec
from parakeet.backends.kernel_lower_tiled import (
  EpilogueStrategy,
  _emit_cuda_ldmatrix_x4,
  _emit_cuda_stmatrix_x4,
  _expr_has_unit_stride_in,
  _generate_matrix_unit_kernel,
  _match_lowp_unit_stride_epilogue,
  choose_epilogue_strategy,
  generate_tiled_gpu_kernel,
)
from parakeet.ndtypes import BFloat16, Bool, BufType, Float16, Float32, Int8, Int16, Int32, Int64, UInt32
from parakeet.syntax import ir
from parakeet.target import MatrixUnit, TargetProfile

_SKIP_SIM = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")


# ---------------------------------------------------------------------------
# Module-scoped @par.jit kernels (reused across shapes to keep CI fast)
# ---------------------------------------------------------------------------


@par.jit
def _gemm_f16(x, y):
  return (x.astype(np.float32) @ y.astype(np.float32)).astype(np.float16)


@par.jit
def _gemm_f16_tiny(x, y):
  return (x.astype(np.float32) @ y.astype(np.float32)).astype(np.float16)


@par.jit
def _fused_tanh_bias_f16(x, y, bi):
  return np.tanh(x.astype(np.float32) @ y.astype(np.float32) + bi.astype(np.float32)).astype(np.float16)


@par.jit
def _fused_relu_res_f16(x, y, r):
  acc = x.astype(np.float32) @ y.astype(np.float32)
  return (np.maximum(acc, np.float32(0.0)) + r.astype(np.float32)).astype(np.float16)


@par.jit
def _fused_gelu_f16(x, y):
  z = x.astype(np.float32) @ y.astype(np.float32)
  c = np.float32(0.7978845608028654)
  g = np.float32(0.5) * z * (np.float32(1.0) + np.tanh(c * (z + np.float32(0.044715) * z * z * z)))
  return g.astype(np.float16)


@par.jit
def _batched_f16(x, y):
  return (x.astype(np.float32) @ y.astype(np.float32)).astype(np.float16)


@par.jit
def _mm_f32_to_f16(x, y):
  return (x @ y).astype(np.float16)


def _cuda_profile(
  cc: tuple[int, int] = (8, 0),
  *,
  shared_mem_bytes: int = 163 * 1024,
  tensor_cores: bool = True,
) -> TargetProfile:
  return TargetProfile(
    kind="cuda",
    name=f"sm_{cc[0]}{cc[1]}",
    num_compute_units=108,
    vector_width=32,
    l1_bytes=48 * 1024,
    l2_bytes=40 * 1024 * 1024,
    shared_mem_bytes=shared_mem_bytes,
    max_threads_per_block=1024,
    unified_memory=False,
    supports_float64=True,
    compute_capability=cc,
    matrix_unit=MatrixUnit("wmma", 16, 16, 8, ("float32", "float16", "bfloat16"), ("float32",)),
    prefer_interchange=False,
    tensor_cores=tensor_cores,
  )


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
  """IEEE round-to-nearest-even float32 -> bfloat16 stored as uint16."""
  u = np.asarray(arr, dtype=np.float32).view(np.uint32)
  nan_mask = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
  rb = ((u >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
  out = ((u + rb) >> np.uint32(16)).astype(np.uint16)
  return np.where(nan_mask, ((u >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), out)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
  return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _make_lowp_shared_tile_loop(
  elt_type,
  *,
  epilogue_kind: str = "pure",
  batched: bool = False,
  col_major_out: bool = False,
  const_mn: tuple[int, int] | None = None,
):
  """Build a ``SharedTilePlan`` ``ParLoop`` for ``float16`` or ``bfloat16`` GEMM
  with pure, fused (``tanh+bias``, ``relu+residual``, ``gelu``), batched, or
  column-major epilogue IR."""
  sc = ir.Scope("ep727")
  b_v = ir.Var("B", Int64) if batched else None
  m_v = ir.Const(const_mn[0], Int64) if const_mn is not None else ir.Var("M", Int64)
  n_v = ir.Const(const_mn[1], Int64) if const_mn is not None else ir.Var("N", Int64)
  k_v = ir.Var("K", Int64)

  bi_v = ir.Var("b_i", Int64) if batched else None
  i_v, j_v, kk_v = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("k", Int64)
  ri_v, rk_v = ir.Var("ri", Int64), ir.Var("rk", Int64)
  cj_v, ck_v = ir.Var("cj", Int64), ir.Var("ck", Int64)

  a_buf = ir.Var("a", BufType(elt_type))
  b_buf = ir.Var("b", BufType(elt_type))
  c_buf = ir.Var("c", BufType(elt_type))
  sh_a = ir.Var("sh_a", BufType(Float32))
  sh_b = ir.Var("sh_b", BufType(Float32))
  sv_a, sv_b = ir.Var("sv_a", Float32), ir.Var("sv_b", Float32)
  acc_a, acc_b, res_v = ir.Var("acc_a", Float32), ir.Var("acc_b", Float32), ir.Var("res", Float32)

  a_off = ir.Prim("add", (ir.Prim("mul", (ri_v, k_v), Int64), rk_v), Int64)
  b_off = ir.Prim("add", (ir.Prim("mul", (ck_v, n_v), Int64), cj_v), Int64)
  if col_major_out:
    c_off = ir.Prim("add", (ir.Prim("mul", (j_v, m_v), Int64), i_v), Int64)
  else:
    c_off = ir.Prim("add", (ir.Prim("mul", (i_v, n_v), Int64), j_v), Int64)

  if batched:
    assert bi_v is not None and b_v is not None
    a_off = ir.Prim("add", (ir.Prim("mul", (bi_v, ir.Prim("mul", (m_v, k_v), Int64)), Int64), a_off), Int64)
    b_off = ir.Prim("add", (ir.Prim("mul", (bi_v, ir.Prim("mul", (k_v, n_v), Int64)), Int64), b_off), Int64)
    c_off = ir.Prim("add", (ir.Prim("mul", (bi_v, ir.Prim("mul", (m_v, n_v), Int64)), Int64), c_off), Int64)

  st_a = ir.TileStage(
    buf=sh_a,
    shape=(m_v, k_v),
    index=(ri_v, rk_v),
    body=[],
    value=ir.Cast(ir.Load(a_buf, a_off), Float32),
    scope=sc,
  )
  st_b = ir.TileStage(
    buf=sh_b,
    shape=(n_v, k_v),
    index=(cj_v, ck_v),
    body=[],
    value=ir.Cast(ir.Load(b_buf, b_off), Float32),
    scope=sc,
  )
  fold = ir.Fold(
    result=res_v,
    value=ir.Prim("mul", (sv_a, sv_b), Float32),
    a=acc_a,
    b=acc_b,
    combine=[],
    combined=ir.Prim("add", (acc_a, acc_b), Float32),
    init=ir.Const(0.0, Float32),
    op="add",
  )
  red = ir.IndexReduce(shape=(k_v,), index=(kk_v,), body=[], folds=[fold], scope=sc, home=sc)

  scalars: list[ir.Var] = []
  if b_v is not None:
    scalars.append(b_v)
  if isinstance(m_v, ir.Var):
    scalars.append(m_v)
  if isinstance(n_v, ir.Var):
    scalars.append(n_v)
  scalars.append(k_v)

  extra_bufs: list[ir.Var] = []
  if epilogue_kind == "pure":
    after: list[ir.Stmt] = [ir.Store(c_buf, c_off, ir.Cast(res_v, elt_type))]
  elif epilogue_kind == "tanh_bias":
    bias_buf = ir.Var("bias", BufType(elt_type))
    extra_bufs.append(bias_buf)
    t0 = ir.Var("t0", Float32)
    t1 = ir.Var("t1", Float32)
    idx_v = ir.Var("out_idx", Int64)
    after = [
      ir.Assign(idx_v, c_off),
      ir.Assign(t0, ir.Prim("add", (res_v, ir.Cast(ir.Load(bias_buf, j_v), Float32)), Float32)),
      ir.Assign(t1, ir.Prim("tanh", (t0,), Float32)),
      ir.Store(c_buf, idx_v, ir.Cast(t1, elt_type)),
    ]
  elif epilogue_kind == "relu_residual":
    res_buf = ir.Var("residual", BufType(elt_type))
    extra_bufs.append(res_buf)
    t0 = ir.Var("t0", Float32)
    t1 = ir.Var("t1", Float32)
    after = [
      ir.Assign(t0, ir.Prim("max", (res_v, ir.Const(0.0, Float32)), Float32)),
      ir.Assign(t1, ir.Prim("add", (t0, ir.Cast(ir.Load(res_buf, c_off), Float32)), Float32)),
      ir.Store(c_buf, c_off, ir.Cast(t1, elt_type)),
    ]
  elif epilogue_kind == "gelu":
    x2 = ir.Var("x2", Float32)
    x3 = ir.Var("x3", Float32)
    inner = ir.Var("inner", Float32)
    th = ir.Var("th", Float32)
    out_f = ir.Var("out_f", Float32)
    after = [
      ir.Assign(x2, ir.Prim("mul", (res_v, res_v), Float32)),
      ir.Assign(x3, ir.Prim("mul", (x2, res_v), Float32)),
      ir.Assign(
        inner,
        ir.Prim(
          "mul",
          (
            ir.Const(0.7978845608028654, Float32),
            ir.Prim("add", (res_v, ir.Prim("mul", (ir.Const(0.044715, Float32), x3), Float32)), Float32),
          ),
          Float32,
        ),
      ),
      ir.Assign(th, ir.Prim("tanh", (inner,), Float32)),
      ir.Assign(
        out_f,
        ir.Prim(
          "mul",
          (
            ir.Prim("mul", (ir.Const(0.5, Float32), res_v), Float32),
            ir.Prim("add", (ir.Const(1.0, Float32), th), Float32),
          ),
          Float32,
        ),
      ),
      ir.Store(c_buf, c_off, ir.Cast(out_f, elt_type)),
    ]
  else:
    raise ValueError(f"unknown epilogue_kind: {epilogue_kind}")

  shape = (b_v, m_v, n_v) if (batched and b_v is not None) else (m_v, n_v)
  index = (bi_v, i_v, j_v) if (batched and bi_v is not None) else (i_v, j_v)
  plan = ir.SharedTilePlan(
    shape=shape,
    index=index,
    before=[],
    reduce=red,
    after=after,
    stages=[st_a, st_b],
    stage_sides=("row", "col"),
    stage_vars=(sv_a, sv_b),
    mixed_body=[],
    mixed_folds=[fold],
  )
  loop = ir.ParLoop(
    total=ir.Const(1, Int64),
    nchunks=ir.Const(1, Int64),
    chunk=ir.Var("c", Int64),
    start=ir.Var("s", Int64),
    stop=ir.Var("e", Int64),
    body=[],
    scope=sc,
    shared_tile=plan,
  )
  free = [*scalars, a_buf, b_buf, *extra_bufs, c_buf]
  return loop, free, fold


def _make_f32_epilogue_loop(build_after, *, const_mn: tuple[int, int] = (128, 128)):
  """Build a full-tile float32 ``SharedTilePlan`` with custom epilogue IR."""
  sc = ir.Scope("f32ep")
  m_v = ir.Const(const_mn[0], Int64)
  n_v = ir.Const(const_mn[1], Int64)
  k_v = ir.Var("K", Int64)
  i_v, j_v, kk_v = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("k", Int64)
  ri_v, rk_v, cj_v, ck_v = ir.Var("ri", Int64), ir.Var("rk", Int64), ir.Var("cj", Int64), ir.Var("ck", Int64)
  a_buf, b_buf, c_buf = ir.Var("a", BufType(Float32)), ir.Var("b", BufType(Float32)), ir.Var("c", BufType(Float32))
  lut_buf = ir.Var("lut", BufType(Int64))
  sh_a, sh_b = ir.Var("sh_a", BufType(Float32)), ir.Var("sh_b", BufType(Float32))
  sv_a, sv_b = ir.Var("sv_a", Float32), ir.Var("sv_b", Float32)
  acc_a, acc_b, res_v = ir.Var("acc_a", Float32), ir.Var("acc_b", Float32), ir.Var("res", Float32)

  st_a = ir.TileStage(
    buf=sh_a,
    shape=(m_v, k_v),
    index=(ri_v, rk_v),
    body=[],
    value=ir.Load(a_buf, ir.Prim("add", (ir.Prim("mul", (ri_v, k_v), Int64), rk_v), Int64)),
    scope=sc,
  )
  st_b = ir.TileStage(
    buf=sh_b,
    shape=(n_v, k_v),
    index=(cj_v, ck_v),
    body=[],
    value=ir.Load(b_buf, ir.Prim("add", (ir.Prim("mul", (ck_v, n_v), Int64), cj_v), Int64)),
    scope=sc,
  )
  fold = ir.Fold(
    result=res_v,
    value=ir.Prim("mul", (sv_a, sv_b), Float32),
    a=acc_a,
    b=acc_b,
    combine=[],
    combined=ir.Prim("add", (acc_a, acc_b), Float32),
    init=ir.Const(0.0, Float32),
    op="add",
  )
  red = ir.IndexReduce(shape=(k_v,), index=(kk_v,), body=[], folds=[fold], scope=sc, home=sc)
  after, extra_free = build_after(i_v, j_v, n_v, res_v, c_buf, lut_buf)
  plan = ir.SharedTilePlan(
    shape=(m_v, n_v),
    index=(i_v, j_v),
    before=[],
    reduce=red,
    after=after,
    stages=[st_a, st_b],
    stage_sides=("row", "col"),
    stage_vars=(sv_a, sv_b),
    mixed_body=[],
    mixed_folds=[fold],
  )
  loop = ir.ParLoop(
    total=ir.Const(1, Int64),
    nchunks=ir.Const(1, Int64),
    chunk=ir.Var("c", Int64),
    start=ir.Var("s", Int64),
    stop=ir.Var("e", Int64),
    body=[],
    scope=sc,
    shared_tile=plan,
  )
  return loop, [k_v, a_buf, b_buf, c_buf, *extra_free], fold


# ---------------------------------------------------------------------------
# 1. Unit tests for choose_epilogue_strategy & fused_vec2_f32 soundness
# ---------------------------------------------------------------------------


def test_choose_epilogue_strategy_float32():
  sm80 = _cuda_profile((8, 0))
  sm90 = _cuda_profile((9, 0))

  s_full = choose_epilogue_strategy("float32", 128, 128, 98304, profile=sm80, ep_full=True, pure_f32_store=True)
  assert isinstance(s_full, EpilogueStrategy)
  assert s_full.mode == "vec2_f32"
  assert s_full.store_atom is not None and s_full.store_atom.bytes_per_inst == 8

  s_sk_pure = choose_epilogue_strategy(
    "float32", 128, 128, 98304, profile=sm80, ep_full=True, pure_f32_store=True, split_k_enabled=True
  )
  assert s_sk_pure.mode == "vec2_f32"

  assert (
    choose_epilogue_strategy(
      "float32", 128, 128, 98304, profile=sm80, ep_full=True, pure_f32_store=False, split_k_enabled=True
    ).mode
    == "scalar"
  )
  assert choose_epilogue_strategy("float32", 128, 128, 98304, profile=sm90, ep_full=False).mode == "scalar"
  assert (
    choose_epilogue_strategy("float32", 128, 128, 98304, profile=sm80, ep_full=True, unit_stride_n=False).mode
    == "scalar"
  )


@pytest.mark.parametrize("out_dtype", ["float16", "bfloat16", Float16, BFloat16])
def test_choose_epilogue_strategy_half_and_bf16_sm80_vs_sm90_sm100(out_dtype):
  sm75 = _cuda_profile((7, 5))
  sm80 = _cuda_profile((8, 0))
  sm90 = _cuda_profile((9, 0))
  sm100 = _cuda_profile((10, 0))

  s80_64 = choose_epilogue_strategy(out_dtype, 64, 64, 24 * 1024, profile=sm80)
  assert s80_64.mode == "smem_vec128"
  assert s80_64.epi_n == 64
  assert s80_64.epi_stages == 1
  assert s80_64.use_stmatrix is False
  assert s80_64.use_tma_store is False
  assert s80_64.swizzle is not None and s80_64.swizzle.mode_tag == "K_SW128"
  assert s80_64.smem_bytes == 64 * 64 * 2 <= 24 * 1024
  assert s80_64.swizzle.check_bank_conflicts(32, s80_64.epi_n, access_pattern="row_vector") == 0
  assert s80_64.store_atom is not None and s80_64.store_atom.bytes_per_inst == 16

  s80_128 = choose_epilogue_strategy(out_dtype, 128, 128, 96 * 1024, profile=sm80)
  assert s80_128.mode == "smem_vec128"
  assert s80_128.epi_n == 128
  assert s80_128.smem_bytes <= 96 * 1024

  s80_sub = choose_epilogue_strategy(out_dtype, 128, 128, 8 * 1024, profile=sm80)
  assert s80_sub.mode == "smem_vec128"
  assert s80_sub.epi_n == 32
  assert s80_sub.swizzle is not None and s80_sub.swizzle.mode_tag == "K_SW64"
  assert s80_sub.smem_bytes == 8 * 1024

  s80_nosmem = choose_epilogue_strategy(out_dtype, 128, 128, 2 * 1024, profile=sm80)
  assert s80_nosmem.mode == "paired_vec32"
  assert s80_nosmem.store_atom is not None and s80_nosmem.store_atom.bytes_per_inst == 4

  assert (
    choose_epilogue_strategy(out_dtype, 64, 64, 24 * 1024, profile=sm80, m_hint=19, n_hint=23).mode == "paired_vec32"
  )
  assert (
    choose_epilogue_strategy(out_dtype, 64, 64, 24 * 1024, profile=sm80, m_hint=16, n_hint=64).mode == "paired_vec32"
  )
  assert choose_epilogue_strategy(out_dtype, 16, 16, 24 * 1024, profile=sm80).mode == "paired_vec32"
  assert choose_epilogue_strategy(out_dtype, 64, 64, 24 * 1024, profile=sm75).mode == "paired_vec32"
  assert choose_epilogue_strategy(out_dtype, 64, 64, 24 * 1024, profile=sm80, split_k_enabled=True).mode == "scalar"
  assert choose_epilogue_strategy(out_dtype, 64, 64, 24 * 1024, profile=sm80, unit_stride_n=False).mode == "scalar"
  assert (
    choose_epilogue_strategy(out_dtype, 64, 64, 24 * 1024, profile=sm80, has_straight_line_store=False).mode == "scalar"
  )

  for prof in (sm90, sm100):
    s_tma = choose_epilogue_strategy(out_dtype, 128, 128, 96 * 1024, profile=prof)
    assert s_tma.mode == "smem_tma_pipelined"
    assert s_tma.epi_stages == 2
    assert s_tma.epi_n == 64
    assert s_tma.smem_stride == 72
    assert s_tma.use_stmatrix is True
    assert s_tma.use_tma_store is True
    assert s_tma.smem_bytes == 2 * 128 * 72 * 2 <= 96 * 1024
    assert s_tma.swizzle is not None
    assert s_tma.swizzle.check_bank_conflicts(32, s_tma.epi_n, access_pattern="ldmatrix", stride=s_tma.smem_stride) == 0

    s_tma64 = choose_epilogue_strategy(out_dtype, 64, 64, 24 * 1024, profile=prof)
    assert s_tma64.mode == "smem_tma_pipelined"
    assert s_tma64.epi_stages == 2
    assert s_tma64.epi_n == 32
    assert s_tma64.smem_stride == 40
    assert s_tma64.smem_bytes <= 24 * 1024

    s_tma_fb = choose_epilogue_strategy(out_dtype, 64, 64, 4 * 1024, profile=prof)
    assert s_tma_fb.mode == "smem_vec128"
    assert s_tma_fb.use_stmatrix is True
    assert s_tma_fb.epi_n == 32
    assert s_tma_fb.smem_bytes <= 4 * 1024


def test_match_lowp_return_annotation_matches_4tuple():
  sig = inspect.signature(_match_lowp_unit_stride_epilogue)
  ann = str(sig.return_annotation)
  assert "tuple[list[ir.Stmt], list[ir.Stmt], list[ir.Stmt], ir.Store]" in ann
  loop, _, fold = _make_lowp_shared_tile_loop(Float16, epilogue_kind="tanh_bias")
  plan = loop.shared_tile
  assert plan is not None
  matched = _match_lowp_unit_stride_epilogue(plan.after, fold, plan.index[-2], plan.index[-1])
  assert matched is not None
  assert len(matched) == 4


def test_expr_has_unit_stride_in_safety_invariants():
  i_v, j_v, n_v = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("N", Int64)
  res_v = ir.Var("res", Float32)
  lut_buf = ir.Var("lut", BufType(Int64))
  base_affine = ir.Prim("add", (ir.Prim("mul", (i_v, n_v), Int64), j_v), Int64)

  # Safe affine and lossless integer widening casts succeed
  assert _expr_has_unit_stride_in(base_affine, j_v, forbidden_uids={res_v.uid})
  j32 = ir.Var("j32", Int32)
  assert _expr_has_unit_stride_in(ir.Prim("add", (i_v, ir.Cast(j32, Int64)), Int64), j32)
  ju32 = ir.Var("ju32", UInt32)
  assert _expr_has_unit_stride_in(ir.Prim("add", (i_v, ir.Cast(ju32, Int64)), Int64), ju32)

  # Narrowing and sign-changing lossy casts are rejected
  assert not _expr_has_unit_stride_in(ir.Cast(base_affine, Int32), j_v)
  assert not _expr_has_unit_stride_in(ir.Prim("add", (i_v, ir.Cast(j_v, Int16)), Int64), j_v)
  assert not _expr_has_unit_stride_in(ir.Prim("add", (i_v, ir.Cast(j_v, Int8)), Int64), j_v)
  assert not _expr_has_unit_stride_in(ir.Cast(j32, UInt32), j32)
  assert not _expr_has_unit_stride_in(ir.Cast(ju32, Int32), ju32)

  # Load, RtCall, and forbidden fold.result are rejected (directly and through local_defs)
  assert not _expr_has_unit_stride_in(ir.Prim("add", (ir.Load(lut_buf, i_v), j_v), Int64), j_v)
  assert not _expr_has_unit_stride_in(ir.Prim("add", (ir.RtCall("parakeet_dummy", (i_v,), Int64), j_v), Int64), j_v)
  res_i64 = ir.Var("res_i64", Int64)
  assert not _expr_has_unit_stride_in(
    ir.Prim("add", (res_i64, j_v), Int64),
    j_v,
    {res_i64.uid: ir.Cast(res_v, Int64)},
    forbidden_uids={res_v.uid},
  )

  # Reassigned local variables in prefix_stmts are rejected
  t_v = ir.Var("t", Int64)
  idx_v = ir.Var("idx", Int64)
  assert not _expr_has_unit_stride_in(
    idx_v,
    j_v,
    prefix_stmts=[
      ir.Assign(t_v, j_v),
      ir.Assign(idx_v, ir.Prim("add", (ir.Prim("mul", (i_v, n_v), Int64), t_v), Int64)),
      ir.Assign(t_v, ir.Const(0, Int64)),
    ],
  )
  # Cyclic local_defs are rejected without infinite recursion
  assert not _expr_has_unit_stride_in(idx_v, j_v, {idx_v.uid: ir.Prim("add", (idx_v, j_v), Int64)})


def test_fused_vec2_f32_rejects_unsafe_index_expressions():
  """Regression test: unsafe/narrowing/load-dependent/fold-dependent/reassigned
  index expressions MUST NOT trigger fused_vec2_f32 vectorization."""
  prof = _cuda_profile((8, 0))

  def _gen_mode(build_after) -> tuple[str, str]:
    loop, free, _ = _make_f32_epilogue_loop(build_after)
    kp = generate_tiled_gpu_kernel(
      loop, free, "cuda", CudaEmitter(), PRELUDE, profile=prof, allow_blas=False, allow_modern_mma=False
    )
    assert kp is not None
    return kp.extra["tiled"]["epilogue_mode"], kp.source

  # 1. Control: safe single-assigned affine index + fused tanh DOES vectorize to vec2_f32
  def _safe_fused(i_v, j_v, n_v, res_v, c_buf, _lut):
    idx_v = ir.Var("idx", Int64)
    val_v = ir.Var("val", Float32)
    return [
      ir.Assign(idx_v, ir.Prim("add", (ir.Prim("mul", (i_v, n_v), Int64), j_v), Int64)),
      ir.Assign(val_v, ir.Prim("tanh", (res_v,), Float32)),
      ir.Store(c_buf, idx_v, val_v),
    ], []

  mode_ok, src_ok = _gen_mode(_safe_fused)
  assert mode_ok == "vec2_f32"
  assert "make_float2(" in src_ok

  # 2. Index depends on fold.result -> must fall back to scalar
  def _fold_dep_idx(i_v, j_v, _n_v, res_v, c_buf, _lut):
    off_v = ir.Var("off", Int64)
    val_v = ir.Var("val", Float32)
    return [
      ir.Assign(off_v, ir.Prim("add", (ir.Cast(res_v, Int64), j_v), Int64)),
      ir.Assign(val_v, ir.Prim("tanh", (res_v,), Float32)),
      ir.Store(c_buf, off_v, val_v),
    ], []

  mode_fd, src_fd = _gen_mode(_fold_dep_idx)
  assert mode_fd == "scalar"
  assert "make_float2(" not in src_fd

  # 3. Index depends on ir.Load -> must fall back to scalar
  def _load_dep_idx(i_v, j_v, _n_v, res_v, c_buf, lut_buf):
    row_base = ir.Var("row_base", Int64)
    off_v = ir.Var("off", Int64)
    val_v = ir.Var("val", Float32)
    return [
      ir.Assign(row_base, ir.Load(lut_buf, i_v)),
      ir.Assign(off_v, ir.Prim("add", (row_base, j_v), Int64)),
      ir.Assign(val_v, ir.Prim("tanh", (res_v,), Float32)),
      ir.Store(c_buf, off_v, val_v),
    ], [lut_buf]

  mode_ld, src_ld = _gen_mode(_load_dep_idx)
  assert mode_ld == "scalar"
  assert "make_float2(" not in src_ld

  # 4. Index depends on ir.RtCall (even pure=True) -> must fall back to scalar
  def _rtcall_dep_idx(i_v, j_v, _n_v, res_v, c_buf, _lut):
    off_v = ir.Var("off", Int64)
    val_v = ir.Var("val", Float32)
    return [
      ir.Assign(off_v, ir.Prim("add", (ir.RtCall("parakeet_row_off", (i_v,), Int64, pure=True), j_v), Int64)),
      ir.Assign(val_v, ir.Prim("tanh", (res_v,), Float32)),
      ir.Store(c_buf, off_v, val_v),
    ], []

  mode_rt, src_rt = _gen_mode(_rtcall_dep_idx)
  assert mode_rt == "scalar"
  assert "make_float2(" not in src_rt

  # 5. Narrowing ir.Cast in index (Int64 -> Int32) -> must fall back to scalar
  def _narrowing_cast_idx(i_v, j_v, n_v, res_v, c_buf, _lut):
    j_narrow = ir.Var("j_narrow", Int32)
    off_v = ir.Var("off", Int64)
    val_v = ir.Var("val", Float32)
    return [
      ir.Assign(j_narrow, ir.Cast(j_v, Int32)),
      ir.Assign(off_v, ir.Prim("add", (ir.Prim("mul", (i_v, n_v), Int64), ir.Cast(j_narrow, Int64)), Int64)),
      ir.Assign(val_v, ir.Prim("tanh", (res_v,), Float32)),
      ir.Store(c_buf, off_v, val_v),
    ], []

  mode_nc, src_nc = _gen_mode(_narrowing_cast_idx)
  assert mode_nc == "scalar"
  assert "make_float2(" not in src_nc

  # 6. Locally reassigned variable in index definition -> must fall back to scalar
  def _reassigned_idx(i_v, j_v, n_v, res_v, c_buf, _lut):
    t_v = ir.Var("t", Int64)
    off_v = ir.Var("off", Int64)
    val_v = ir.Var("val", Float32)
    return [
      ir.Assign(t_v, j_v),
      ir.Assign(off_v, ir.Prim("add", (ir.Prim("mul", (i_v, n_v), Int64), t_v), Int64)),
      ir.Assign(t_v, ir.Const(0, Int64)),
      ir.Assign(val_v, ir.Prim("tanh", (res_v,), Float32)),
      ir.Store(c_buf, off_v, val_v),
    ], []

  mode_ra, src_ra = _gen_mode(_reassigned_idx)
  assert mode_ra == "scalar"
  assert "make_float2(" not in src_ra


# ---------------------------------------------------------------------------
# 2. Codegen inspection tests (SM80 uint4, tiny paired_vec32, SM90/SM100 TMA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("elt_type", [Float16, BFloat16])
@pytest.mark.parametrize("epilogue_kind", ["pure", "tanh_bias", "relu_residual", "gelu"])
def test_codegen_sm80_smem_vec128_pure_and_fused(elt_type, epilogue_kind: str):
  prof = _cuda_profile((8, 0))
  loop, free, _ = _make_lowp_shared_tile_loop(elt_type, epilogue_kind=epilogue_kind)
  kp = generate_tiled_gpu_kernel(
    loop, free, "cuda", CudaEmitter(), PRELUDE, profile=prof, allow_blas=False, allow_modern_mma=False
  )
  assert kp is not None
  assert kp.extra["tiled"]["epilogue_mode"] == "smem_vec128"
  src = kp.source
  body = src[len(PRELUDE) :]
  assert "parakeet_copy_16b(parakeet_dp, parakeet_sp);" in body
  assert "parakeet_sh_epi" in body
  assert "& 15ULL" in body
  assert "parakeet_stm_sim" not in body
  assert "parakeet_stmatrix_m8n8_x4" not in body
  assert "float parakeet_sh_pool[" not in body
  trimmed = _trim_cuda_prelude(src)
  assert "*(uint4*)dst = *(const uint4*)src;" in trimmed
  conv_fn = "parakeet_f32_to_f16" if elt_type == Float16 else "parakeet_f32_to_bf16"
  assert conv_fn in trimmed


@pytest.mark.parametrize("elt_type", [Float16, BFloat16])
def test_codegen_tiny_tile_paired_vec32_fallback(elt_type):
  prof = _cuda_profile((8, 0))
  loop, free, _ = _make_lowp_shared_tile_loop(elt_type, epilogue_kind="tanh_bias", const_mn=(19, 23))
  kp = generate_tiled_gpu_kernel(
    loop, free, "cuda", CudaEmitter(), PRELUDE, profile=prof, allow_blas=False, allow_modern_mma=False
  )
  assert kp is not None
  assert kp.extra["tiled"]["epilogue_mode"] == "paired_vec32"
  src = kp.source
  body = src[len(PRELUDE) :]
  assert (
    "parakeet_store_u32_to_u16(parakeet_dp, (unsigned int)parakeet_v0 | ((unsigned int)parakeet_v1 << 16));" in body
  )
  assert "& 3ULL" in body
  assert "parakeet_copy_16b(" not in body
  assert "parakeet_sh_epi" not in body
  assert "*(unsigned int*)dst = packed;" in _trim_cuda_prelude(src)


def test_codegen_non_unit_stride_col_major_falls_back_to_scalar():
  prof = _cuda_profile((8, 0))
  loop, free, _ = _make_lowp_shared_tile_loop(BFloat16, epilogue_kind="pure", col_major_out=True)
  kp = generate_tiled_gpu_kernel(
    loop, free, "cuda", CudaEmitter(), PRELUDE, profile=prof, allow_blas=False, allow_modern_mma=False
  )
  assert kp is not None
  assert kp.extra["tiled"]["epilogue_mode"] == "scalar"
  body = kp.source[len(PRELUDE) :]
  assert "parakeet_copy_16b(" not in body
  assert "parakeet_store_u32_to_u16(" not in body

  # Batched 3D bfloat16 uses smem_vec128 cleanly
  loop_b, free_b, _ = _make_lowp_shared_tile_loop(BFloat16, epilogue_kind="pure", batched=True)
  kp_b = generate_tiled_gpu_kernel(loop_b, free_b, "cuda", CudaEmitter(), PRELUDE, profile=prof, allow_blas=False)
  assert kp_b is not None
  assert kp_b.extra["tiled"]["epilogue_mode"] == "smem_vec128"
  assert "parakeet_copy_16b(parakeet_dp, parakeet_sp);" in kp_b.source


@pytest.mark.parametrize("cc", [(9, 0), (10, 0)])
@pytest.mark.parametrize("elt_type", [Float16, BFloat16])
def test_codegen_sm90_sm100_stmatrix_and_double_buffered_tma_barrier_order(cc: tuple[int, int], elt_type):
  prof = _cuda_profile(cc)
  loop, free, _ = _make_lowp_shared_tile_loop(elt_type, epilogue_kind="tanh_bias")
  kp = generate_tiled_gpu_kernel(
    loop, free, "cuda", CudaEmitter(), PRELUDE, profile=prof, allow_blas=False, allow_modern_mma=False
  )
  assert kp is not None
  assert kp.extra["tiled"]["epilogue_mode"] == "smem_tma_pipelined"

  src = kp.source
  # Verify prelude trimming retains all SM90+ TMA & stmatrix (.shared::cta.b16) helpers
  trimmed = _trim_cuda_prelude(src)
  assert "stmatrix.sync.aligned.m8n8.x4.shared::cta.b16" in trimmed
  assert "stmatrix.sync.aligned.m8n8.x2.shared::cta.b16" in trimmed
  assert "stmatrix.sync.aligned.m8n8.x4.shared.b16" not in src
  assert "stmatrix.sync.aligned.m8n8.x2.shared.b16" not in src
  assert "fence.proxy.async.shared::cta;" in trimmed
  assert "cp.async.bulk.global.shared::cta.bulk_group" in trimmed
  assert "cp.async.bulk.commit_group;" in trimmed
  assert "cp.async.bulk.wait_group.read %0;" in trimmed

  # Inspect kernel body (after PRELUDE) for strict pipeline + barrier ordering
  body = src[len(PRELUDE) :]
  assert "constexpr int PARAKEET_EPI_STAGES = 2;" in body
  assert "__shared__ unsigned short parakeet_stm_sim[8][32][8];" in body
  i_stm = body.index("parakeet_stmatrix_m8n8_x4(parakeet_ssa,")
  i_fence = body.index("parakeet_fence_proxy_async_shared();")
  i_bar1 = body.index("parakeet_bar_sync(1,")
  i_tma = body.index("parakeet_cp_async_bulk_s2g(")
  i_commit = body.index("parakeet_cp_async_bulk_commit_group();")
  i_wait_pipe = body.index("parakeet_cp_async_bulk_wait_group_read<PARAKEET_EPI_STAGES - 1>();")
  i_bar2 = body.index("parakeet_bar_sync(2,")
  i_wait_drain = body.index("parakeet_cp_async_bulk_wait_group_read<0>();")
  assert i_stm < i_fence < i_bar1 < i_tma < i_commit < i_wait_pipe < i_bar2 < i_wait_drain


# ---------------------------------------------------------------------------
# 3. CUDA Simulator exact numerical parity & stmatrix.x4 round-trip tests
# ---------------------------------------------------------------------------


@_SKIP_SIM
def test_cuda_sim_fp16_pure_gemm_aligned_odd_and_tiny(monkeypatch):
  """Reuse one compiled smem_vec128 kernel across aligned & odd shapes plus one tiny paired_vec32 kernel."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(7270)

  with par.options(backend="cuda", blas=False, tensor_cores=True, device_threshold=1, device_fallback="error"):
    for idx, (m, n, k) in enumerate([(64, 64, 64), (53, 59, 45)]):
      a = (rng.standard_normal((m, k)) * 0.2).astype(np.float16)
      b = (rng.standard_normal((k, n)) * 0.2).astype(np.float16)
      if idx == 0:
        spec = _gemm_f16.specialize(a, b)
        kp = next(
          k.device for k in spec.module.kernels if k.device is not None and k.device.loop.shared_tile is not None
        )
        assert kp.extra["tiled"]["epilogue_mode"] == "smem_vec128"
      out = par.to_host(_gemm_f16(a, b))
      ref = (a.astype(np.float32) @ b.astype(np.float32)).astype(np.float16)
      assert out.dtype == np.float16 and out.shape == (m, n)
      np.testing.assert_allclose(out.astype(np.float32), ref.astype(np.float32), rtol=5e-3, atol=5e-3)

    # Tiny tile -> paired_vec32
    at = (rng.standard_normal((19, 32)) * 0.2).astype(np.float16)
    bt = (rng.standard_normal((32, 23)) * 0.2).astype(np.float16)
    spec_t = _gemm_f16_tiny.specialize(at, bt)
    kp_t = next(
      k.device for k in spec_t.module.kernels if k.device is not None and k.device.loop.shared_tile is not None
    )
    assert kp_t.extra["tiled"]["epilogue_mode"] == "paired_vec32"
    out_t = par.to_host(_gemm_f16_tiny(at, bt))
    ref_t = (at.astype(np.float32) @ bt.astype(np.float32)).astype(np.float16)
    np.testing.assert_allclose(out_t.astype(np.float32), ref_t.astype(np.float32), rtol=5e-3, atol=5e-3)


@_SKIP_SIM
def test_cuda_sim_fp16_fused_epilogues_and_batched(monkeypatch):
  """Test fused tanh+bias, relu+residual, gelu, and 3D batched fp16 kernels on odd tail shapes."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(8727)

  m, n, k = 67, 73, 45
  a = (rng.standard_normal((m, k)) * 0.2).astype(np.float16)
  b = (rng.standard_normal((k, n)) * 0.2).astype(np.float16)
  bias = (rng.standard_normal((n,)) * 0.15).astype(np.float16)
  residual = (rng.standard_normal((m, n)) * 0.15).astype(np.float16)
  ab = (rng.standard_normal((2, m, k)) * 0.2).astype(np.float16)
  bb = (rng.standard_normal((2, k, n)) * 0.2).astype(np.float16)

  with par.options(backend="cuda", blas=False, tensor_cores=True, device_threshold=1, device_fallback="error"):
    out_tanh = par.to_host(_fused_tanh_bias_f16(a, b, bias))
    out_relu = par.to_host(_fused_relu_res_f16(a, b, residual))
    out_gelu = par.to_host(_fused_gelu_f16(a, b))
    out_bat = par.to_host(_batched_f16(ab, bb))

  acc_ref = a.astype(np.float32) @ b.astype(np.float32)
  ref_tanh = np.tanh(acc_ref + bias.astype(np.float32)).astype(np.float16)
  ref_relu = (np.maximum(acc_ref, 0.0) + residual.astype(np.float32)).astype(np.float16)
  ref_gelu = (0.5 * acc_ref * (1.0 + np.tanh(0.7978845608028654 * (acc_ref + 0.044715 * acc_ref**3)))).astype(
    np.float16
  )
  ref_bat = (ab.astype(np.float32) @ bb.astype(np.float32)).astype(np.float16)

  np.testing.assert_allclose(out_tanh.astype(np.float32), ref_tanh.astype(np.float32), rtol=5e-3, atol=5e-3)
  np.testing.assert_allclose(out_relu.astype(np.float32), ref_relu.astype(np.float32), rtol=5e-3, atol=5e-3)
  np.testing.assert_allclose(out_gelu.astype(np.float32), ref_gelu.astype(np.float32), rtol=5e-3, atol=5e-3)
  np.testing.assert_allclose(out_bat.astype(np.float32), ref_bat.astype(np.float32), rtol=5e-3, atol=5e-3)


def _run_bf16_sim_kernel(
  kp: KernelPlan,
  sim: SimulatorDriver,
  a_u16: np.ndarray,
  b_u16: np.ndarray,
  *,
  extra_arrs: tuple[np.ndarray, ...] = (),
  const_mn: bool = False,
  compiled_lib=None,
) -> np.ndarray:
  batched = a_u16.ndim == 3
  if batched:
    batch, m, k = a_u16.shape
    n = b_u16.shape[2]
    out_shape = (batch, m, n)
  else:
    batch = 1
    m, k = a_u16.shape
    n = b_u16.shape[1]
    out_shape = (m, n)

  canary = np.uint16(0xBEEF)
  total_el = int(np.prod(out_shape))
  padded = np.full(total_el + 32, canary, dtype=np.uint16)
  c_view = padded[:total_el].reshape(out_shape)

  flag = np.zeros(1, dtype=np.int32)
  info = np.zeros(4, dtype=np.int64)
  bm = int(kp.extra["tiled"]["bm"])
  bn = int(kp.extra["tiled"]["bn"])
  nblk = batch * ((m + bm - 1) // bm) * ((n + bn - 1) // bn)

  scalars: list[np.int64] = []
  if batched:
    scalars.append(np.int64(batch))
  if not const_mn:
    scalars.extend([np.int64(m), np.int64(n)])
  scalars.append(np.int64(k))

  args = [np.int64(total_el), np.int64(1), *scalars, flag, info, a_u16, b_u16, *extra_arrs, c_view]
  lib = compiled_lib if compiled_lib is not None else sim.compile(kp)
  sim.launch(lib, kp, nblk, args)
  assert int(flag[0]) == 0
  assert np.all(padded[total_el:] == canary), "out-of-bounds write detected past output buffer!"
  return c_view.copy()


@_SKIP_SIM
def test_cuda_sim_bf16_sm80_sm90_tma_subtiled_tiny_and_batched():
  """Verify bf16 SM80 smem_vec128, SM90/SM100 smem_tma_pipelined, tiny paired_vec32,
  multi-subtile fused tanh+bias, fused gelu, and 3D batched writeout with OOB canaries."""
  sim = SimulatorDriver()
  rng = np.random.default_rng(9727)

  # 1. SM80 smem_vec128 + SM90 smem_tma_pipelined (also confirm SM100 emits identical source)
  loop_p, free_p, _ = _make_lowp_shared_tile_loop(BFloat16, epilogue_kind="pure")
  kp80 = generate_tiled_gpu_kernel(
    loop_p, free_p, "cuda", CudaEmitter(), PRELUDE, profile=_cuda_profile((8, 0)), allow_blas=False
  )
  kp90 = generate_tiled_gpu_kernel(
    loop_p, free_p, "cuda", CudaEmitter(), PRELUDE, profile=_cuda_profile((9, 0)), allow_blas=False
  )
  kp100 = generate_tiled_gpu_kernel(
    loop_p,
    free_p,
    "cuda",
    CudaEmitter(),
    PRELUDE,
    profile=_cuda_profile((10, 0)),
    allow_blas=False,
    allow_modern_mma=False,
  )
  assert kp80 is not None and kp90 is not None and kp100 is not None
  assert kp80.extra["tiled"]["epilogue_mode"] == "smem_vec128"
  assert kp90.extra["tiled"]["epilogue_mode"] == "smem_tma_pipelined"
  assert kp100.source == kp90.source

  lib80 = sim.compile(kp80)
  for m, n, k in [(64, 64, 64), (67, 73, 45)]:
    a_u16 = _f32_to_bf16_u16(rng.standard_normal((m, k)) * 0.25)
    b_u16 = _f32_to_bf16_u16(rng.standard_normal((k, n)) * 0.25)
    got_u16 = _run_bf16_sim_kernel(kp80, sim, a_u16, b_u16, compiled_lib=lib80)
    ref_u16 = _f32_to_bf16_u16(_bf16_u16_to_f32(a_u16) @ _bf16_u16_to_f32(b_u16))
    np.testing.assert_allclose(_bf16_u16_to_f32(got_u16), _bf16_u16_to_f32(ref_u16), rtol=2e-2, atol=2e-2)

  lib90 = sim.compile(kp90)
  for m, n, k in [(64, 64, 64), (67, 73, 45)]:
    a_u16 = _f32_to_bf16_u16(rng.standard_normal((m, k)) * 0.25)
    b_u16 = _f32_to_bf16_u16(rng.standard_normal((k, n)) * 0.25)
    got_u16 = _run_bf16_sim_kernel(kp90, sim, a_u16, b_u16, compiled_lib=lib90)
    ref_u16 = _f32_to_bf16_u16(_bf16_u16_to_f32(a_u16) @ _bf16_u16_to_f32(b_u16))
    np.testing.assert_allclose(_bf16_u16_to_f32(got_u16), _bf16_u16_to_f32(ref_u16), rtol=2e-2, atol=2e-2)

  # 2. Tiny 19x23 bfloat16 GEMM -> paired_vec32
  prof80 = _cuda_profile((8, 0))
  loop_tiny, free_tiny, _ = _make_lowp_shared_tile_loop(BFloat16, epilogue_kind="pure", const_mn=(19, 23))
  kp_tiny = generate_tiled_gpu_kernel(
    loop_tiny, free_tiny, "cuda", CudaEmitter(), PRELUDE, profile=prof80, allow_blas=False
  )
  assert kp_tiny is not None and kp_tiny.extra["tiled"]["epilogue_mode"] == "paired_vec32"
  a_t = _f32_to_bf16_u16(rng.standard_normal((19, 32)) * 0.25)
  b_t = _f32_to_bf16_u16(rng.standard_normal((32, 23)) * 0.25)
  got_t = _run_bf16_sim_kernel(kp_tiny, sim, a_t, b_t, const_mn=True)
  ref_t = _f32_to_bf16_u16(_bf16_u16_to_f32(a_t) @ _bf16_u16_to_f32(b_t))
  np.testing.assert_allclose(_bf16_u16_to_f32(got_t), _bf16_u16_to_f32(ref_t), rtol=2e-2, atol=2e-2)

  # 3. Multi-subtile smem_vec128 (2 subtiles, fused tanh+bias on odd 131x137)
  loop_sub, free_sub, fold_sub = _make_lowp_shared_tile_loop(BFloat16, epilogue_kind="tanh_bias")
  kp_sub = _generate_matrix_unit_kernel(
    loop_sub,
    loop_sub.shared_tile,
    free_sub,
    "cuda",
    CudaEmitter(),
    PRELUDE,
    0,
    1,
    fold_sub,
    0.0,
    wmma_cfg=(128, 128, 16, 4, 2, 2, 4, 256),
    max_shared_mem_bytes=20 * 1024,
    mma_dtype="bfloat16",
    allow_blas=False,
    profile=prof80,
  )
  assert kp_sub.extra["tiled"]["epilogue_mode"] == "smem_vec128"
  assert "for (int parakeet_sub = 0; parakeet_sub < 2; ++parakeet_sub)" in kp_sub.source
  assert "parakeet_copy_16b(parakeet_dp, parakeet_sp);" in kp_sub.source
  assert "unsigned char parakeet_sh_pool[" in kp_sub.source
  a_s = _f32_to_bf16_u16(rng.standard_normal((131, 45)) * 0.2)
  b_s = _f32_to_bf16_u16(rng.standard_normal((45, 137)) * 0.2)
  bi_s = _f32_to_bf16_u16(rng.standard_normal((137,)) * 0.15)
  got_s = _run_bf16_sim_kernel(kp_sub, sim, a_s, b_s, extra_arrs=(bi_s,))
  ref_s = _f32_to_bf16_u16(np.tanh(_bf16_u16_to_f32(a_s) @ _bf16_u16_to_f32(b_s) + _bf16_u16_to_f32(bi_s)[None, :]))
  np.testing.assert_allclose(_bf16_u16_to_f32(got_s), _bf16_u16_to_f32(ref_s), rtol=2e-2, atol=2e-2)

  # 4. Multi-subtile smem_tma_pipelined on SM90 (4+ subtiles reusing 2 stages, partial last tile, 131x137)
  prof90 = _cuda_profile((9, 0))
  kp_sub90 = _generate_matrix_unit_kernel(
    loop_sub,
    loop_sub.shared_tile,
    free_sub,
    "cuda",
    CudaEmitter(),
    PRELUDE,
    0,
    1,
    fold_sub,
    0.0,
    wmma_cfg=(128, 128, 16, 4, 2, 2, 4, 256),
    max_shared_mem_bytes=21 * 1024,
    mma_dtype="bfloat16",
    allow_blas=False,
    profile=prof90,
  )
  tm90 = kp_sub90.extra["tiled"]
  assert tm90["epilogue_mode"] == "smem_tma_pipelined"
  assert tm90["epilogue_subtiles"] > tm90["epilogue_stages"] >= 2
  assert tm90["epilogue_subtiles"] >= 4
  assert f"for (int parakeet_sub = 0; parakeet_sub < {tm90['epilogue_subtiles']}; ++parakeet_sub)" in kp_sub90.source
  got_s90 = _run_bf16_sim_kernel(kp_sub90, sim, a_s, b_s, extra_arrs=(bi_s,))
  np.testing.assert_allclose(_bf16_u16_to_f32(got_s90), _bf16_u16_to_f32(ref_s), rtol=2e-2, atol=2e-2)


@_SKIP_SIM
def test_cuda_sim_stmatrix_x4_roundtrip_all_transpose_modes():
  """Exact lane-for-lane simulator shim round-trip for _emit_cuda_stmatrix_x4
  across all 4 (ld_trans, st_trans) combinations and 4 warps (128 threads)
  including swizzled SMEM — consolidated into a single compiled kernel."""
  sim = SimulatorDriver()
  swiz = SwizzleSpec.for_tile(2, 64)
  in_buf = ir.Var("inp", BufType(Float16))
  out_buf = ir.Var("out", BufType(Float16))

  lines: list[str] = [
    PRELUDE,
    'extern "C" __global__ void parakeet_kernel('
    "long long parakeet_total, long long parakeet_csize, "
    "int* parakeet_flag, long long* parakeet_info, "
    "unsigned short* inp_d, unsigned short* out_d) {",
    "  (void)parakeet_total; (void)parakeet_csize; (void)parakeet_flag; (void)parakeet_info;",
    "  const long long parakeet_tid = (long long)threadIdx.x;",
    "  const long long parakeet_sgid = parakeet_tid >> 5;",
    "  const long long parakeet_lane = parakeet_tid & 31;",
    "  const int parakeet_grp = (int)(parakeet_lane >> 2);",
    "  const int parakeet_tid4 = (int)(parakeet_lane & 3);",
    "  __align__(16) __shared__ unsigned short sh_src[4][32][8];",
    "  __align__(16) __shared__ unsigned short sh_dst[4][16 * 64];",
    "  __shared__ unsigned short parakeet_ldm_sim[8][32][8];",
    "  __shared__ unsigned short parakeet_stm_sim[8][32][8];",
    "  const long long base_in = parakeet_sgid * 256 + parakeet_lane * 8;",
    "  for (int v = 0; v < 8; ++v) sh_src[parakeet_sgid][parakeet_lane][v] = inp_d[base_in + v];",
    "  __syncwarp();",
    "  const long long sr = parakeet_lane & 15;",
    "  const long long sc = (parakeet_lane >> 4) << 3;",
  ]
  sw_c = swiz.c_col_expr("sr", "sc")
  modes = [(False, False, False), (True, True, False), (False, True, True), (True, False, True)]
  for m_idx, (ld_trans, st_trans, _exp_t) in enumerate(modes):
    lines.append("  {")
    lines.append("    unsigned int r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;")
    _emit_cuda_ldmatrix_x4(
      lines,
      "&sh_src[parakeet_sgid][parakeet_lane][0]",
      "r0",
      "r1",
      "r2",
      "r3",
      trans=ld_trans,
      pad="    ",
    )
    _emit_cuda_stmatrix_x4(
      lines,
      f"&sh_dst[parakeet_sgid][sr * 64 + {sw_c}]",
      "r0",
      "r1",
      "r2",
      "r3",
      trans=st_trans,
      pad="    ",
    )
    lines.append("    __syncwarp();")
    lines.append(f"    const long long base_out = {m_idx * 1024} + parakeet_sgid * 256 + parakeet_lane * 8;")
    lines.append(f"    for (int v = 0; v < 8; ++v) out_d[base_out + v] = sh_dst[parakeet_sgid][sr * 64 + {sw_c} + v];")
    lines.append("    __syncwarp();")
    lines.append("  }")
  lines.append("}")

  sc = ir.Scope("stm_rt")
  dummy_loop = ir.ParLoop(
    total=ir.Const(1, Int64),
    nchunks=ir.Const(1, Int64),
    chunk=ir.Var("c", Int64),
    start=ir.Var("s", Int64),
    stop=ir.Var("e", Int64),
    body=[],
    scope=sc,
  )
  kp = KernelPlan(
    loop=dummy_loop,
    source="\n".join(lines),
    scalars=[],
    bufs=[in_buf, out_buf],
    errors=[],
    written={out_buf.uid},
    extra={"tiled": {"threads": 128}},
  )
  lib = sim.compile(kp)
  inp = np.arange(1024, dtype=np.uint16).reshape(4, 4, 8, 8)
  out = np.zeros((4, 4, 4, 8, 8), dtype=np.uint16)
  flag = np.zeros(1, dtype=np.int32)
  info = np.zeros(4, dtype=np.int64)
  sim.launch(lib, kp, 1, [np.int64(4096), np.int64(1), flag, info, inp, out])

  for m_idx, (_ld_t, _st_t, expect_transpose) in enumerate(modes):
    expected = inp.swapaxes(-1, -2) if expect_transpose else inp
    np.testing.assert_array_equal(out[m_idx], expected)


@_SKIP_SIM
def test_cuda_sim_f32_to_f16_cast_and_piecewise_if_epilogue(monkeypatch):
  """Verify mixed-precision float32->float16 cast uses smem_vec128 with strict-aliasing-safe
  unsigned char parakeet_sh_pool, and piecewise If-output epilogues fall back cleanly to scalar."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(12727)

  a32 = (rng.standard_normal((67, 45)) * 0.2).astype(np.float32)
  b32 = (rng.standard_normal((45, 73)) * 0.2).astype(np.float32)

  with par.options(backend="cuda", blas=False, tensor_cores=True, device_threshold=1, device_fallback="error"):
    spec = _mm_f32_to_f16.specialize(a32, b32)
    kp = next(k.device for k in spec.module.kernels if k.device is not None and k.device.loop.shared_tile is not None)
    assert kp.extra["tiled"]["epilogue_mode"] == "smem_vec128"
    assert "float parakeet_sh_pool[" not in kp.source
    out = par.to_host(_mm_f32_to_f16(a32, b32))
  ref = (a32 @ b32).astype(np.float16)
  np.testing.assert_allclose(out.astype(np.float32), ref.astype(np.float32), rtol=1e-2, atol=1e-2)

  # Piecewise If-output epilogue splitting into two bfloat16 buffers -> scalar fallback
  sc = ir.Scope("pw727")
  m_v, n_v, k_v = ir.Var("M", Int64), ir.Var("N", Int64), ir.Var("K", Int64)
  i_v, j_v, kk_v = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("k", Int64)
  ri_v, rk_v, cj_v, ck_v = ir.Var("ri", Int64), ir.Var("rk", Int64), ir.Var("cj", Int64), ir.Var("ck", Int64)
  a_buf, b_buf = ir.Var("a", BufType(BFloat16)), ir.Var("b", BufType(BFloat16))
  c0_buf, c1_buf = ir.Var("c0", BufType(BFloat16)), ir.Var("c1", BufType(BFloat16))
  sh_a, sh_b = ir.Var("sh_a", BufType(Float32)), ir.Var("sh_b", BufType(Float32))
  sv_a, sv_b = ir.Var("sv_a", Float32), ir.Var("sv_b", Float32)
  acc_a, acc_b, res_v = ir.Var("acc_a", Float32), ir.Var("acc_b", Float32), ir.Var("res", Float32)
  half_n = ir.Const(32, Int64)
  st_a = ir.TileStage(
    buf=sh_a,
    shape=(m_v, k_v),
    index=(ri_v, rk_v),
    body=[],
    value=ir.Cast(ir.Load(a_buf, ir.Prim("add", (ir.Prim("mul", (ri_v, k_v), Int64), rk_v), Int64)), Float32),
    scope=sc,
  )
  st_b = ir.TileStage(
    buf=sh_b,
    shape=(n_v, k_v),
    index=(cj_v, ck_v),
    body=[],
    value=ir.Cast(ir.Load(b_buf, ir.Prim("add", (ir.Prim("mul", (ck_v, n_v), Int64), cj_v), Int64)), Float32),
    scope=sc,
  )
  fold = ir.Fold(
    result=res_v,
    value=ir.Prim("mul", (sv_a, sv_b), Float32),
    a=acc_a,
    b=acc_b,
    combine=[],
    combined=ir.Prim("add", (acc_a, acc_b), Float32),
    init=ir.Const(0.0, Float32),
    op="add",
  )
  red = ir.IndexReduce(shape=(k_v,), index=(kk_v,), body=[], folds=[fold], scope=sc, home=sc)
  pw_if = ir.If(
    cond=ir.Prim("lt", (j_v, half_n), Bool),
    then=[
      ir.Store(c0_buf, ir.Prim("add", (ir.Prim("mul", (i_v, half_n), Int64), j_v), Int64), ir.Cast(res_v, BFloat16))
    ],
    orelse=[
      ir.Store(
        c1_buf,
        ir.Prim("add", (ir.Prim("mul", (i_v, half_n), Int64), ir.Prim("sub", (j_v, half_n), Int64)), Int64),
        ir.Cast(res_v, BFloat16),
      )
    ],
  )
  plan = ir.SharedTilePlan(
    shape=(m_v, n_v),
    index=(i_v, j_v),
    before=[],
    reduce=red,
    after=[pw_if],
    stages=[st_a, st_b],
    stage_sides=("row", "col"),
    stage_vars=(sv_a, sv_b),
    mixed_body=[],
    mixed_folds=[fold],
  )
  loop = ir.ParLoop(
    total=ir.Const(1, Int64),
    nchunks=ir.Const(1, Int64),
    chunk=ir.Var("c", Int64),
    start=ir.Var("s", Int64),
    stop=ir.Var("e", Int64),
    body=[],
    scope=sc,
    shared_tile=plan,
  )
  sim = SimulatorDriver()
  kp_pw = generate_tiled_gpu_kernel(
    loop,
    [m_v, n_v, k_v, a_buf, b_buf, c0_buf, c1_buf],
    "cuda",
    CudaEmitter(),
    PRELUDE,
    profile=_cuda_profile((8, 0)),
    allow_blas=False,
  )
  assert kp_pw is not None
  assert kp_pw.extra["tiled"]["epilogue_mode"] == "scalar"
  a_u16 = _f32_to_bf16_u16(rng.standard_normal((64, 32)) * 0.25)
  b_u16 = _f32_to_bf16_u16(rng.standard_normal((32, 64)) * 0.25)
  c0_u16 = np.zeros((64, 32), dtype=np.uint16)
  c1_u16 = np.zeros((64, 32), dtype=np.uint16)
  flag = np.zeros(1, dtype=np.int32)
  info = np.zeros(4, dtype=np.int64)
  lib = sim.compile(kp_pw)
  sim.launch(
    lib,
    kp_pw,
    1,
    [np.int64(4096), np.int64(1), np.int64(64), np.int64(64), np.int64(32), flag, info, a_u16, b_u16, c0_u16, c1_u16],
  )
  ref_pw = _f32_to_bf16_u16(_bf16_u16_to_f32(a_u16) @ _bf16_u16_to_f32(b_u16))
  np.testing.assert_allclose(_bf16_u16_to_f32(c0_u16), _bf16_u16_to_f32(ref_pw[:, :32]), rtol=2e-2, atol=2e-2)
  np.testing.assert_allclose(_bf16_u16_to_f32(c1_u16), _bf16_u16_to_f32(ref_pw[:, 32:]), rtol=2e-2, atol=2e-2)


def test_fused_vec2_f32_unpacks_lowp_value_and_tma_epilogue_post_barrier():
  """Regression tests for PR #740 audit findings:
  1. fused_vec2_f32 storing a Float16 value into a Float32 buffer must unpack via
     parakeet_f16_to_f32 instead of casting raw uint16_t bits to float.
  2. smem_tma_pipelined must emit __syncthreads() after wait_group_read<0>().
  3. parakeet_bar_sync must be enabled for __CUDA_ARCH__ >= 700 (not >= 900 only).
  """
  from parakeet.ndtypes import Float16

  assert "__CUDA_ARCH__ >= 700" in PRELUDE and "bar.sync %0, %1;" in PRELUDE

  # 1. Build a full-tile Float32 output epilogue whose stored value is Float16
  m_c, n_c, k_c = ir.Const(128, Int64), ir.Const(128, Int64), ir.Const(32, Int64)
  i_v, j_v, kk_v = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("k", Int64)
  ri, rk, cj, ck = ir.Var("ri", Int64), ir.Var("rk", Int64), ir.Var("cj", Int64), ir.Var("ck", Int64)
  a_buf = ir.Var("a", BufType(Float16))
  b_buf = ir.Var("b", BufType(Float16))
  c_buf = ir.Var("c", BufType(Float32))
  sh_a, sh_b = ir.Var("sh_a", BufType(Float32)), ir.Var("sh_b", BufType(Float32))
  sv_a, sv_b = ir.Var("sv_a", Float32), ir.Var("sv_b", Float32)
  acc_a, acc_b, res_v = ir.Var("acc_a", Float32), ir.Var("acc_b", Float32), ir.Var("res", Float32)
  h_v = ir.Var("h", Float16)
  sc = ir.Scope("par")
  st_a = ir.TileStage(
    buf=sh_a,
    shape=(m_c, k_c),
    index=(ri, rk),
    body=[],
    value=ir.Cast(ir.Load(a_buf, ir.Prim("add", (ir.Prim("mul", (ri, k_c), Int64), rk), Int64)), Float32),
    scope=ir.Scope("sa"),
  )
  st_b = ir.TileStage(
    buf=sh_b,
    shape=(n_c, k_c),
    index=(cj, ck),
    body=[],
    value=ir.Cast(ir.Load(b_buf, ir.Prim("add", (ir.Prim("mul", (ck, n_c), Int64), cj), Int64)), Float32),
    scope=ir.Scope("sb"),
  )
  fold = ir.Fold(
    result=res_v,
    value=ir.Prim("mul", (sv_a, sv_b), Float32),
    a=acc_a,
    b=acc_b,
    combine=[],
    combined=ir.Prim("add", (acc_a, acc_b), Float32),
    init=ir.Const(0.0, Float32),
    op="add",
  )
  red = ir.IndexReduce(shape=(k_c,), index=(kk_v,), body=[], folds=[fold], scope=ir.Scope("red"), home=sc)
  plan = ir.SharedTilePlan(
    shape=(m_c, n_c),
    index=(i_v, j_v),
    before=[],
    reduce=red,
    after=[
      ir.Assign(h_v, ir.Cast(res_v, Float16)),
      ir.Store(c_buf, ir.Prim("add", (ir.Prim("mul", (i_v, n_c), Int64), j_v), Int64), h_v),
    ],
    stages=[st_a, st_b],
    stage_sides=("row", "col"),
    stage_vars=(sv_a, sv_b),
    mixed_body=[],
    mixed_folds=[fold],
  )
  loop = ir.ParLoop(
    total=ir.Const(4096, Int64),
    nchunks=ir.Const(1, Int64),
    chunk=ir.Var("c", Int64),
    start=ir.Var("s", Int64),
    stop=ir.Var("e", Int64),
    body=[],
    scope=sc,
    shared_tile=plan,
  )
  kp = generate_tiled_gpu_kernel(
    loop,
    [a_buf, b_buf, c_buf],
    "cuda",
    CudaEmitter(),
    PRELUDE,
    profile=_cuda_profile((8, 0)),
    allow_blas=False,
  )
  assert kp is not None
  assert "parakeet_f16_to_f32(" in kp.source
  assert "parakeet_v0 = (float)(((float)(parakeet_f16_to_f32(" in kp.source

  # 2. Verify smem_tma_pipelined emits __syncthreads() after wait_group_read<0>()
  loop_tma, free_tma, *_ = _make_lowp_shared_tile_loop(Float16, const_mn=(64, 64))
  kp_tma = generate_tiled_gpu_kernel(
    loop_tma,
    free_tma,
    "cuda",
    CudaEmitter(),
    PRELUDE,
    profile=_cuda_profile((9, 0)),
    allow_blas=False,
  )
  assert kp_tma is not None
  assert kp_tma.extra["tiled"]["epilogue_mode"] == "smem_tma_pipelined"
  assert "parakeet_cp_async_bulk_wait_group_read<0>();\n    __syncthreads();" in kp_tma.source
