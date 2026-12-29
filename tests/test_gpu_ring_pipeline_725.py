"""Tests for Issue #725: analytic multi-stage circular-buffer SMEM budgeting,
asymmetric load/epilogue stage sizing, unified RingBuffer codegen, and
dynamic-SMEM multi-stage pipelining across MMA, general SIMT SharedTilePlan,
and online-LSE MonoidalTilePlan kernels.
"""

from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.cuda import (
  PRELUDE,
  CudaDevice,
  CudaEmitter,
  SimulatorDriver,
  _canonicalize_cuda_kernel,
  _trim_cuda_prelude,
)
from parakeet.backends.gpu_pipeline import (
  RingBufferPlan,
  emit_cp_async_wait_call,
  emit_ring_buffer_decls,
  emit_ring_buffer_loop,
  emit_ring_buffer_prefetch,
  emit_ring_buffer_prologue,
  emit_ring_buffer_wait_advance,
)
from parakeet.backends.kernel_lower_monoidal import generate_monoidal_gpu_kernel
from parakeet.backends.kernel_lower_tiled import generate_tiled_gpu_kernel
from parakeet.ndtypes import BFloat16, BufType, Float16, Float32
from parakeet.syntax import ir
from parakeet.syntax.ops import I
from parakeet.target import (
  PipelineBudget,
  TargetProfile,
  TmemTileChoice,
  choose_pipeline_budget,
  choose_tmem_tile_tradeoff,
)

_SKIP_NON_POSIX = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")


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


def _build_gemm_shared_tile_loop(
  elt_type,
  *,
  m_const: int | None = None,
  n_const: int | None = None,
  k_const: int | None = None,
  fused_tanh: bool = False,
  out_elt=None,
):
  """Build a SharedTilePlan ParLoop for GEMM with optional constant shapes."""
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

  a_val = ir.Cast(ir.Load(a_buf, a_idx), Float32) if elt_type != Float32 else ir.Load(a_buf, a_idx)
  b_val = ir.Cast(ir.Load(b_buf, b_idx), Float32) if elt_type != Float32 else ir.Load(b_buf, b_idx)

  st_a = ir.TileStage(buf=sh_a, shape=(m_v, k_v), index=(ri_v, rk_v), body=[], value=a_val, scope=ir.Scope("sa"))
  st_b = ir.TileStage(buf=sh_b, shape=(n_v, k_v), index=(cj_v, ck_v), body=[], value=b_val, scope=ir.Scope("sb"))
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
  out_val: ir.Expr = ir.Prim("tanh", (res_v,), Float32) if fused_tanh else res_v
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
    mixed_body=[ir.Assign(prod_v, ir.Prim("mul", (sv_a, sv_b), Float32))],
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


def _build_lse_monoidal_loop():
  """Construct a minimal MonoidalTilePlan (monoid_lse) ParLoop for codegen tests."""
  m_v, n_v, k_v = ir.Var("M", I), ir.Var("N", I), ir.Var("K", I)
  hi_v, hk_v = ir.Var("hi", I), ir.Var("hk", I)
  wj_v, wk_v = ir.Var("wj", I), ir.Var("wk", I)
  h_buf = ir.Var("h", BufType(Float32))
  w_buf = ir.Var("w", BufType(Float32))
  lse_buf = ir.Var("lse", BufType(Float32))
  sh_h = ir.Var("sh_h", BufType(Float32))
  sh_w = ir.Var("sh_w", BufType(Float32))
  st_h = ir.TileStage(
    buf=sh_h,
    shape=(m_v, k_v),
    index=(hi_v, hk_v),
    body=[],
    value=ir.Load(h_buf, ir.Prim("add", (ir.Prim("mul", (hi_v, k_v), I), hk_v), I)),
    scope=ir.Scope("sh"),
  )
  st_w = ir.TileStage(
    buf=sh_w,
    shape=(n_v, k_v),
    index=(wj_v, wk_v),
    body=[],
    value=ir.Load(w_buf, ir.Prim("add", (ir.Prim("mul", (wj_v, k_v), I), wk_v), I)),
    scope=ir.Scope("sw"),
  )
  mplan = ir.MonoidalTilePlan(
    kind="monoid_lse",
    batch_shape=(),
    batch_index=(),
    m_dim=m_v,
    n_dim=n_v,
    k_dim=k_v,
    d_dim=None,
    elt=Float32,
    score_op="dot",
    stages={"h": st_h, "w": st_w},
    out_bufs={"lse": lse_buf},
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
  free = [m_v, n_v, k_v, h_buf, w_buf, lse_buf]
  return loop, free


# ---------------------------------------------------------------------------
# 1. Analytic SRAM & Stage-Budget Solver unit tests
# ---------------------------------------------------------------------------


def test_choose_pipeline_budget_across_architectures():
  sm70 = TargetProfile.for_cuda_arch((7, 0))
  sm80 = TargetProfile.for_cuda_arch((8, 0))
  sm86 = TargetProfile.for_cuda_arch((8, 6))
  sm89 = TargetProfile.for_cuda_arch((8, 9))
  sm90 = TargetProfile.for_cuda_arch((9, 0))
  sm100 = TargetProfile.for_cuda_arch((10, 0))
  metal = TargetProfile.for_device("metal", 256 * 1024)

  # SM70: sync / bar_sync -> always 1 stage, bar_sync
  b70 = choose_pipeline_budget(sm70, 16 * 1024)
  assert isinstance(b70, PipelineBudget)
  assert b70.in_stages == 1
  assert b70.epi_stages == 0
  assert b70.acc_stages == 1
  assert b70.smem_bytes == 16 * 1024
  assert b70.use_dynamic_smem is False
  assert b70.barrier_kind == "bar_sync"

  # Metal: 32 KiB, sync -> 1 stage, static
  bm = choose_pipeline_budget(metal, 12 * 1024)
  assert bm.in_stages == 1
  assert bm.use_dynamic_smem is False
  assert bm.barrier_kind == "bar_sync"
  assert bm.ctas_per_sm == 2  # 32 KiB // 12 KiB = 2

  # SM80 (163 KiB): 32 KiB/stage -> 4 stages (capped by cp_async s_cap=4), 128 KiB dynamic SMEM
  b80 = choose_pipeline_budget(sm80, 32 * 1024)
  assert b80.in_stages == 4
  assert b80.smem_bytes == 128 * 1024
  assert b80.use_dynamic_smem is True
  assert b80.barrier_kind == "cp_async_group"
  assert b80.acc_stages == 1
  assert b80.ctas_per_sm == 1

  # SM80 (163 KiB): 8 KiB/stage (e.g. 64x64x32 BF16) -> 4 stages, 32 KiB static SMEM
  b80_small = choose_pipeline_budget(sm80, 8 * 1024, target_ctas_per_sm=3)
  assert b80_small.in_stages == 4
  assert b80_small.smem_bytes == 32 * 1024
  assert b80_small.use_dynamic_smem is False
  assert b80_small.ctas_per_sm >= 3

  # SM86 / SM89 (99 KiB): 32 KiB/stage -> 3 stages (96 KiB dynamic SMEM)
  for prof in (sm86, sm89):
    b = choose_pipeline_budget(prof, 32 * 1024)
    assert b.in_stages == 3
    assert b.smem_bytes == 96 * 1024
    assert b.use_dynamic_smem is True
    assert b.barrier_kind == "cp_async_group"

  # SM90 (227 KiB): 32 KiB/stage -> 7 stages (224 KiB dynamic SMEM, mbarrier, acc_stages=1)
  b90 = choose_pipeline_budget(sm90, 32 * 1024, meta_bytes=64)
  assert b90.in_stages == 7
  assert b90.smem_bytes == 7 * 32 * 1024 + 64
  assert b90.use_dynamic_smem is True
  assert b90.barrier_kind == "mbarrier"
  assert b90.acc_stages == 1

  # SM90 (227 KiB): 24 KiB/stage -> capped at 8 stages (TMA/mbarrier cap=8)
  b90_cap = choose_pipeline_budget(sm90, 24 * 1024, meta_bytes=64)
  assert b90_cap.in_stages == 8
  assert b90_cap.smem_bytes == 8 * 24 * 1024 + 64

  # SM100 (227 KiB + 512 TMEM cols): acc_stages scales with TMEM column budget
  b100_256 = choose_pipeline_budget(sm100, 32 * 1024, acc_cols=256)
  assert b100_256.in_stages == 7
  assert b100_256.acc_stages == 2
  assert b100_256.barrier_kind == "mbarrier"

  b100_128 = choose_pipeline_budget(sm100, 32 * 1024, acc_cols=128)
  assert b100_128.acc_stages == 4

  b100_512 = choose_pipeline_budget(sm100, 32 * 1024, acc_cols=512)
  assert b100_512.acc_stages == 1

  # allow_dynamic_smem=False caps SMEM at 48 KiB
  b80_static = choose_pipeline_budget(sm80, 16 * 1024, allow_dynamic_smem=False)
  assert b80_static.in_stages == 3
  assert b80_static.smem_bytes == 48 * 1024
  assert b80_static.use_dynamic_smem is False


def test_choose_pipeline_budget_asymmetric_epilogue_occupancy_and_short_k():
  sm80 = TargetProfile.for_cuda_arch((8, 0))
  sm89 = TargetProfile.for_cuda_arch((8, 9))
  sm90 = TargetProfile.for_cuda_arch((9, 0))

  # Asymmetric S_in vs S_epi on SM90 (227 KiB): 6 load stages vs 2 epilogue stages
  b_asym = choose_pipeline_budget(
    sm90,
    32 * 1024,
    epi_stage_bytes=16 * 1024,
    meta_bytes=1024,
    k_tiles_hint=16,
    epi_subtiles_hint=4,
  )
  assert b_asym.epi_stages == 2
  assert b_asym.in_stages == 6
  assert b_asym.smem_bytes == 1024 + 6 * 32 * 1024 + 2 * 16 * 1024
  assert b_asym.smem_bytes <= sm90.effective_shared_mem_bytes(optin=True)

  # Single epilogue subtile -> never wastes SMEM on 2nd epilogue buffer
  b_epi1 = choose_pipeline_budget(
    sm90,
    32 * 1024,
    epi_stage_bytes=16 * 1024,
    meta_bytes=1024,
    k_tiles_hint=16,
    epi_subtiles_hint=1,
  )
  assert b_epi1.epi_stages == 1
  assert b_epi1.in_stages == 6

  # Heavily K-dominated trip ratio on SM89 (99 KiB): prioritize S_in=3 over S_epi=2
  b_kdom = choose_pipeline_budget(
    sm89,
    24 * 1024,
    epi_stage_bytes=24 * 1024,
    k_tiles_hint=32,
    epi_subtiles_hint=2,
  )
  assert b_kdom.epi_stages == 1
  assert b_kdom.in_stages == 3

  # Balanced trip ratio on SM89 (99 KiB): allows S_epi=2, S_in=2
  b_bal = choose_pipeline_budget(
    sm89,
    24 * 1024,
    epi_stage_bytes=24 * 1024,
    k_tiles_hint=4,
    epi_subtiles_hint=2,
  )
  assert b_bal.epi_stages == 2
  assert b_bal.in_stages == 2

  # Short-K clamping: k_tiles_hint=1 or 2 clamps to 2; k_tiles_hint=3 clamps to 3
  assert choose_pipeline_budget(sm90, 16 * 1024, k_tiles_hint=1).in_stages == 2
  assert choose_pipeline_budget(sm90, 16 * 1024, k_tiles_hint=2).in_stages == 2
  assert choose_pipeline_budget(sm90, 16 * 1024, k_tiles_hint=3).in_stages == 3
  assert choose_pipeline_budget(sm90, 16 * 1024, k_tiles_hint=5).in_stages == 5

  # Occupancy target_ctas_per_sm divides SMEM and falls back to 1 when 2 stages don't fit
  b_occ2 = choose_pipeline_budget(sm80, 24 * 1024, target_ctas_per_sm=2)
  assert b_occ2.ctas_per_sm == 2
  assert b_occ2.in_stages == 3  # 163 KiB // 2 = 81.5 KiB -> 3 * 24 KiB = 72 KiB

  b_fallback = choose_pipeline_budget(sm80, 48 * 1024, target_ctas_per_sm=2)
  assert b_fallback.ctas_per_sm == 1  # 2 * 48 = 96 > 81.5 -> falls back to 1 CTA/SM
  assert b_fallback.in_stages == 3  # 3 * 48 = 144 <= 163 KiB


def test_choose_tmem_tile_tradeoff_blackwell_and_regfile():
  sm100 = TargetProfile.for_cuda_arch((10, 0))
  sm90 = TargetProfile.for_cuda_arch((9, 0))

  # On SM100 (512 TMEM cols): (128, 384, 64) has S_acc=1 vs (128, 256, 64) has S_acc=2
  cands = [(128, 384, 64), (128, 256, 64), (128, 128, 64)]

  # Epilogue-sensitive short K (k_tiles_hint=8): medium BN with S_acc >= 2 wins!
  short_choice = choose_tmem_tile_tradeoff(sm100, cands, k_tiles_hint=8)
  assert isinstance(short_choice, TmemTileChoice)
  assert short_choice.bn == 256
  assert short_choice.acc_stages == 2

  # Very long K (k_tiles_hint=128): large BN reuse dominates epilogue stall -> S_acc=1 wins!
  long_choice = choose_tmem_tile_tradeoff(sm100, cands, k_tiles_hint=128)
  assert long_choice is not None
  assert long_choice.bn == 384
  assert long_choice.acc_stages == 1

  # Candidate exceeding 512 TMEM cols is rejected on SM100
  oversized = choose_tmem_tile_tradeoff(sm100, [(128, 640, 64)])
  assert oversized is None

  # Non-TMEM GPU (SM90): acc_stages == 1 for all candidates
  reg_choice = choose_tmem_tile_tradeoff(sm90, [(128, 256, 64), (128, 128, 64)], k_tiles_hint=16)
  assert reg_choice is not None
  assert reg_choice.acc_stages == 1


# ---------------------------------------------------------------------------
# 2. RingBuffer codegen & prelude verification tests
# ---------------------------------------------------------------------------


def test_ring_buffer_codegen_helpers_and_prelude_trimming():
  assert emit_cp_async_wait_call(0) == "parakeet_cp_async_wait();"
  assert emit_cp_async_wait_call(1) == "parakeet_cp_async_wait_1();"
  assert emit_cp_async_wait_call(2) == "parakeet_cp_async_wait_n<2>();"
  assert emit_cp_async_wait_call(5) == "parakeet_cp_async_wait_n<5>();"

  # 4-stage cp_async_group emits wait_group 2 via parakeet_cp_async_wait_n<2>()
  # and guards short-K / tail iterations with wait_group 0 (no empty commits).
  rb4 = RingBufferPlan(in_stages=4, bk=32, barrier_kind="cp_async_group", threads=128)
  lines4: list[str] = []
  emit_ring_buffer_decls(rb4, lines4)
  emit_ring_buffer_loop(
    rb4,
    lambda stg, k_e, pad: lines4.append(f"{pad}LOAD({stg}, {k_e});"),
    lambda stg, pad: lines4.append(f"{pad}COMPUTE({stg});"),
    lines4,
  )
  code4 = "\n".join(lines4)
  assert "parakeet_cp_async_wait_n<2>();" in code4
  assert "parakeet_cp_async_wait();" in code4
  assert "if (0LL + 96 <= parakeet_K)" in code4
  assert "if (parakeet_k0 + 128 <= parakeet_K)" in code4
  # Every optional cp.async commit must stay inside its bounds guard (never empty-commit)
  assert "}\n      parakeet_cp_async_commit();" not in code4
  assert "}\n        parakeet_cp_async_commit();" not in code4
  assert "LOAD(0, 0LL);" in code4
  assert "LOAD(1, parakeet_k1);" in code4
  assert "LOAD(2, parakeet_k2);" in code4
  assert "const int parakeet_pref_stage = (parakeet_stage == 0) ? 3 : (parakeet_stage - 1);" in code4
  assert "parakeet_stage = (parakeet_stage == 3) ? 0 : (parakeet_stage + 1);" in code4

  # Standalone prologue/prefetch/wait_advance helpers match mbarrier scaffolding
  rb_mbar = RingBufferPlan(in_stages=5, bk=64, barrier_kind="mbarrier", threads=256)
  lines_m: list[str] = []
  emit_ring_buffer_decls(rb_mbar, lines_m)
  emit_ring_buffer_prologue(rb_mbar, lambda stg, k_e, pad: lines_m.append(f"{pad}LOAD({stg}, {k_e});"), lines_m)
  emit_ring_buffer_prefetch(rb_mbar, lambda stg, k_e, pad: lines_m.append(f"{pad}LOAD({stg}, {k_e});"), lines_m)
  emit_ring_buffer_wait_advance(rb_mbar, lines_m)
  code_m = "\n".join(lines_m)
  assert "__shared__ unsigned long long parakeet_mbar[5];" in code_m
  assert "parakeet_mbarrier_init(&parakeet_mbar[parakeet_ms], 256u);" in code_m
  assert "parakeet_mbarrier_arrive_cp_async(&parakeet_mbar[" in code_m
  assert "parakeet_mbarrier_wait(&parakeet_mbar[parakeet_next_stage], parakeet_mbar_phase);" in code_m
  assert "if (parakeet_next_stage == 0) parakeet_mbar_phase ^= 1u;" in code_m

  # Synchronous bar_sync fallback emits 1-stage loop with zero cp.async wait_n or mbarrier
  rb_sync = RingBufferPlan(in_stages=1, bk=16, barrier_kind="bar_sync", threads=256)
  lines_s: list[str] = []
  emit_ring_buffer_loop(
    rb_sync,
    lambda stg, k_e, pad: lines_s.append(f"{pad}LOAD({stg}, {k_e});"),
    lambda stg, pad: lines_s.append(f"{pad}COMPUTE({stg});"),
    lines_s,
  )
  code_s = "\n".join(lines_s)
  assert "parakeet_cp_async" not in code_s
  assert "parakeet_mbar" not in code_s
  assert "__syncthreads();" in code_s

  # Prelude trimming preserves parakeet_cp_async_wait_n and parakeet_mbarrier_* definitions
  k_wait2 = PRELUDE + '\nextern "C" __global__ void parakeet_kernel() { parakeet_cp_async_wait_n<2>(); }\n'
  trimmed_w2 = _trim_cuda_prelude(k_wait2)
  assert "cp.async.wait_group 2;" in trimmed_w2
  assert "parakeet_cp_async_wait_n" in trimmed_w2

  k_mbar = (
    PRELUDE
    + '\nextern "C" __global__ void parakeet_kernel() { __shared__ unsigned long long b[2]; parakeet_mbarrier_init(&b[0], 128u); parakeet_mbarrier_arrive_cp_async(&b[0]); parakeet_mbarrier_wait(&b[0], 0u); }\n'
  )
  trimmed_mb = _trim_cuda_prelude(k_mbar)
  assert "mbarrier.init.shared::cta.b64" in trimmed_mb
  assert "cp.async.mbarrier.arrive.noinc.shared::cta.b64" in trimmed_mb
  assert "mbarrier.try_wait.parity.shared::cta.b64" in trimmed_mb


def test_mma_codegen_4stage_mbarrier_and_48kib_fallback():
  sm80 = TargetProfile.for_cuda_arch((8, 0))
  sm90 = TargetProfile.for_cuda_arch((9, 0))
  sm100 = TargetProfile.for_cuda_arch((10, 0))
  sm80_48k = replace(sm80, shared_mem_bytes=48 * 1024, optin_shared_mem_bytes=48 * 1024)

  # 64x64x32 BF16 on A100 (163 KiB): 8 KiB/stage -> 4 stages static SMEM, cp.async.wait_group 2!
  loop64, free64 = _build_gemm_shared_tile_loop(BFloat16, m_const=64, n_const=64)
  kp64 = generate_tiled_gpu_kernel(loop64, free64, "cuda", CudaEmitter(), PRELUDE, profile=sm80, allow_blas=False)
  assert kp64 is not None
  tm64 = kp64.extra["tiled"]
  assert (tm64["bm"], tm64["bn"], tm64["bk"]) == (64, 64, 32)
  assert tm64["in_stages"] == 4
  assert tm64["dynamic_smem_bytes"] == 0
  assert "parakeet_cp_async_wait_n<2>();" in kp64.source
  assert "parakeet_cp_async_wait_n<2>();" in _canonicalize_cuda_kernel(kp64.source)

  # 128x128x64 BF16 on A100 (163 KiB): 32 KiB/stage -> 4 stages (128 KiB dynamic SMEM)
  loop_dyn, free_dyn = _build_gemm_shared_tile_loop(BFloat16)
  kp80 = generate_tiled_gpu_kernel(loop_dyn, free_dyn, "cuda", CudaEmitter(), PRELUDE, profile=sm80, allow_blas=False)
  assert kp80 is not None
  tm80 = kp80.extra["tiled"]
  assert (tm80["bm"], tm80["bn"], tm80["bk"]) == (128, 128, 64)
  assert tm80["in_stages"] == 4
  assert tm80["dynamic_smem_bytes"] == 4 * (128 * 64 + 128 * 64) * 2
  assert "PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);" in kp80.source
  assert "parakeet_cp_async_wait_n<2>();" in kp80.source

  # SM90 & SM100 synthetic profiles: emit mbarrier circular-buffer scaffolding with 7 stages (224 KiB)!
  for prof, exp_acc in ((sm90, 1), (sm100, 4)):
    kp_hi = generate_tiled_gpu_kernel(
      loop_dyn, free_dyn, "cuda", CudaEmitter(), PRELUDE, profile=prof, allow_blas=False, allow_modern_mma=False
    )
    assert kp_hi is not None
    tm_hi = kp_hi.extra["tiled"]
    assert tm_hi["in_stages"] == 7
    assert tm_hi["barrier_kind"] == "mbarrier"
    assert tm_hi["acc_stages"] == exp_acc
    assert "__shared__ unsigned long long parakeet_mbar[7];" in kp_hi.source
    assert "parakeet_mbarrier_init(" in kp_hi.source
    assert "parakeet_mbarrier_arrive_cp_async(" in kp_hi.source
    assert "parakeet_mbarrier_wait(" in kp_hi.source

  # 48 KiB GPU fallback drops BK 64 -> 32 with static SMEM (dynamic_smem_bytes == 0)
  kp_48k = generate_tiled_gpu_kernel(
    loop_dyn, free_dyn, "cuda", CudaEmitter(), PRELUDE, profile=sm80_48k, allow_blas=False
  )
  assert kp_48k is not None
  assert kp_48k.extra["tiled"]["bk"] == 32
  assert kp_48k.extra["tiled"]["dynamic_smem_bytes"] == 0
  assert kp_48k.extra["tiled"]["in_stages"] <= 3


def test_simt_shared_tile_dynamic_smem_and_monoidal_lse_codegen():
  sm80 = TargetProfile.for_cuda_arch((8, 0), tensor_cores=False)
  sm89 = TargetProfile.for_cuda_arch((8, 9), tensor_cores=False)
  sm90 = TargetProfile.for_cuda_arch((9, 0), tensor_cores=False)
  sm80_48k = replace(sm80, shared_mem_bytes=48 * 1024, optin_shared_mem_bytes=48 * 1024)

  # General SIMT SharedTilePlan (FP32, tensor_cores=False): lifts 48 KiB ceiling on SM80 163 KiB!
  loop_simt, free_simt = _build_gemm_shared_tile_loop(Float32)
  kp_simt80 = generate_tiled_gpu_kernel(
    loop_simt, free_simt, "cuda", CudaEmitter(), PRELUDE, profile=sm80, allow_blas=False
  )
  assert kp_simt80 is not None
  tm80 = kp_simt80.extra["tiled"]
  assert (tm80["bm"], tm80["bn"], tm80["bk"]) == (128, 128, 16)
  assert tm80["in_stages"] == 4
  assert tm80["dynamic_smem_bytes"] > 48 * 1024
  assert "PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);" in kp_simt80.source
  assert "parakeet_cp_async_wait_n<2>();" in kp_simt80.source

  # On 48 KiB GPU, general SIMT cleanly falls back to 2-stage static SMEM (dynamic_smem_bytes == 0)
  kp_simt48 = generate_tiled_gpu_kernel(
    loop_simt, free_simt, "cuda", CudaEmitter(), PRELUDE, profile=sm80_48k, allow_blas=False
  )
  assert kp_simt48 is not None
  assert kp_simt48.extra["tiled"]["in_stages"] == 2
  assert kp_simt48.extra["tiled"]["dynamic_smem_bytes"] == 0
  assert "PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);" not in kp_simt48.source

  # On SM90, general SIMT emits mbarrier scaffolding with >= 4 stages
  kp_simt90 = generate_tiled_gpu_kernel(
    loop_simt, free_simt, "cuda", CudaEmitter(), PRELUDE, profile=sm90, allow_blas=False
  )
  assert kp_simt90 is not None
  assert kp_simt90.extra["tiled"]["in_stages"] >= 4
  assert kp_simt90.extra["tiled"]["barrier_kind"] == "mbarrier"
  assert "parakeet_mbarrier_wait(" in kp_simt90.source

  # Online-LSE (MonoidalTilePlan) derives stage depth from TargetProfile instead of hardcoded 2 stages
  lse_loop, lse_free = _build_lse_monoidal_loop()
  for prof, exp_stages, exp_barrier, exp_ctas in (
    (TargetProfile.for_cuda_arch((8, 0), tensor_cores=True), 3, "cp_async_group", 2),
    (replace(sm89, tensor_cores=True), 4, "cp_async_group", 1),
    (TargetProfile.for_cuda_arch((9, 0), tensor_cores=True), 4, "mbarrier", 2),
    (TargetProfile.for_cuda_arch((10, 0), tensor_cores=True), 4, "mbarrier", 2),
  ):
    kp_lse = generate_monoidal_gpu_kernel(lse_loop, lse_free, "cuda", CudaEmitter(), PRELUDE, profile=prof)
    assert kp_lse is not None
    tm_lse = kp_lse.extra["tiled"]
    assert tm_lse["in_stages"] == exp_stages
    assert tm_lse["barrier_kind"] == exp_barrier
    assert tm_lse["ctas_per_sm"] == exp_ctas
    assert tm_lse["dynamic_smem_bytes"] >= 48 * 1024
    assert "PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);" in kp_lse.source

  # 48 KiB GPU drops online-LSE BK 32 -> 16 with static SMEM
  kp_lse48 = generate_monoidal_gpu_kernel(
    lse_loop, lse_free, "cuda", CudaEmitter(), PRELUDE, profile=replace(sm80_48k, tensor_cores=True)
  )
  assert kp_lse48 is not None
  assert kp_lse48.extra["tiled"]["bk"] == 16
  assert kp_lse48.extra["tiled"]["dynamic_smem_bytes"] == 0


# ---------------------------------------------------------------------------
# 3. CUDA simulator numerical parity tests (short-K, non-multiple BK, multi-stage)
# ---------------------------------------------------------------------------


@_SKIP_NON_POSIX
@pytest.mark.parametrize("k_dim", [8, 16, 32, 37, 48, 64, 100, 150, 256, 384])
def test_cuda_sim_mma_short_k_tail_and_multistage_parity(monkeypatch, k_dim: int):
  """Verify FP16 and TF32 MMA contractions across short-K (K < S_in * BK),
  non-multiple-of-BK tails, and deep multi-stage K in CUDA simulator."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  rng = np.random.default_rng(7250 + k_dim)
  m_dim, n_dim = 64, 64

  @par.jit
  def mm_f16(a, b):
    return a @ b

  @par.jit
  def mm_tf32_tanh(a, b, c):
    return np.tanh(a @ b + c)

  a_f32 = (rng.standard_normal((m_dim, k_dim)) * 0.15).astype(np.float32)
  b_f32 = (rng.standard_normal((k_dim, n_dim)) * 0.15).astype(np.float32)
  bias = (rng.standard_normal((1, n_dim)) * 0.1).astype(np.float32)
  a_f16 = a_f32.astype(np.float16)
  b_f16 = b_f32.astype(np.float16)

  with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=False):
    got_f16 = np.asarray(mm_f16(a_f16, b_f16))
    if k_dim == 100:
      kp_f16 = mm_f16.specialize(a_f16, b_f16).module.kernels[0].device
      assert kp_f16.extra["tiled"]["mma_dtype"] == "float16"
      assert kp_f16.extra["tiled"]["in_stages"] == 4
      assert "parakeet_cp_async_wait_n<2>();" in kp_f16.source
  ref_f16 = (a_f16.astype(np.float32) @ b_f16.astype(np.float32)).astype(np.float16)
  np.testing.assert_allclose(got_f16.astype(np.float32), ref_f16.astype(np.float32), rtol=1e-2, atol=1e-2)

  with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=True):
    got_tf32 = np.asarray(mm_tf32_tanh(a_f32, b_f32, bias))
  np.testing.assert_allclose(got_tf32, np.tanh(a_f32 @ b_f32 + bias), rtol=2e-2, atol=2e-2)


@_SKIP_NON_POSIX
def test_cuda_sim_bf16_4stage_mma_short_k_and_multistage_parity():
  """Execute native 4-stage BF16 m16n8k16 MMA (128x128x64 dynamic SMEM AND 64x64x32
  static SMEM) across short-K, non-multiple BK, and deep multi-stage K."""
  drv = SimulatorDriver()
  rng = np.random.default_rng(7290)

  # 128x128x64 4-stage dynamic-SMEM BF16 MMA (BK=64, S_in=4 -> S_in*BK = 256!)
  loop_big, free_big = _build_gemm_shared_tile_loop(BFloat16)
  kp_big = generate_tiled_gpu_kernel(
    loop_big, free_big, "cuda", CudaEmitter(), PRELUDE, profile=drv.profile, allow_blas=False
  )
  assert kp_big is not None
  assert kp_big.extra["tiled"]["bk"] == 64
  assert kp_big.extra["tiled"]["in_stages"] == 4
  assert kp_big.extra["tiled"]["dynamic_smem_bytes"] > 48 * 1024
  assert "parakeet_cp_async_wait_n<2>();" in kp_big.source
  lib_big = drv.compile(kp_big)

  # 64x64x32 4-stage static-SMEM BF16 MMA (BK=32, S_in=4 -> S_in*BK = 128!)
  loop_med, free_med = _build_gemm_shared_tile_loop(BFloat16, m_const=64, n_const=64)
  kp_med = generate_tiled_gpu_kernel(
    loop_med, free_med, "cuda", CudaEmitter(), PRELUDE, profile=drv.profile, allow_blas=False
  )
  assert kp_med is not None
  assert kp_med.extra["tiled"]["bk"] == 32
  assert kp_med.extra["tiled"]["in_stages"] == 4
  assert kp_med.extra["tiled"]["dynamic_smem_bytes"] == 0
  assert "parakeet_cp_async_wait_n<2>();" in kp_med.source
  lib_med = drv.compile(kp_med)

  for k_dim in (8, 16, 32, 37, 48, 64, 100, 150, 256, 384):
    m_dim, n_dim = 64, 64
    a_u16 = _f32_to_bf16_u16(rng.standard_normal((m_dim, k_dim)).astype(np.float32) * 0.15)
    b_u16 = _f32_to_bf16_u16(rng.standard_normal((k_dim, n_dim)).astype(np.float32) * 0.15)
    ref_bf = _bf16_u16_to_f32(_f32_to_bf16_u16(_bf16_u16_to_f32(a_u16) @ _bf16_u16_to_f32(b_u16)))

    c_big = np.zeros((m_dim, n_dim), dtype=np.uint16)
    flag = np.zeros(1, dtype=np.int32)
    info = np.zeros(4, dtype=np.int64)
    drv.launch(lib_big, kp_big, 1, [m_dim * n_dim, 1, m_dim, n_dim, k_dim, flag, info, a_u16, b_u16, c_big])
    assert int(flag[0]) == 0
    np.testing.assert_allclose(_bf16_u16_to_f32(c_big), ref_bf, atol=2e-2, rtol=2e-2)

    c_med = np.zeros((m_dim, n_dim), dtype=np.uint16)
    drv.launch(lib_med, kp_med, 1, [m_dim * n_dim, 1, k_dim, flag, info, a_u16, b_u16, c_med])
    assert int(flag[0]) == 0
    np.testing.assert_allclose(_bf16_u16_to_f32(c_med), ref_bf, atol=2e-2, rtol=2e-2)


@_SKIP_NON_POSIX
@pytest.mark.parametrize("k_dim", [8, 16, 32, 37, 64, 100, 150])
def test_cuda_sim_general_simt_semirings_sqdist_and_fused_epilogue(monkeypatch, k_dim: int):
  """Verify general SIMT SharedTilePlan (4-stage dynamic SMEM on SM80) across
  custom min_plus semiring, sqdist, multi-carry fold, and fused tanh epilogue."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  rng = np.random.default_rng(7300 + k_dim)
  m_dim, n_dim = 128, 128

  @par.jit
  def simt_min_plus(a, b):
    return np.min(a[:, None, :] + b.T[None, :, :], axis=2)

  @par.jit
  def simt_argmin_plus(a, b):
    return np.argmin(a[:, None, :] + b.T[None, :, :], axis=2)

  @par.jit
  def simt_sqdist(x, y):
    d = x[:, None, :] - y[None, :, :]
    return np.sum(d * d, axis=2)

  @par.jit
  def simt_fused_epilogue(a, b, c):
    return np.tanh(a @ b + c)

  a = (rng.standard_normal((m_dim, k_dim)) * 0.2).astype(np.float32)
  b = (rng.standard_normal((k_dim, n_dim)) * 0.2).astype(np.float32)
  y = (rng.standard_normal((n_dim, k_dim)) * 0.2).astype(np.float32)
  c = (rng.standard_normal((1, n_dim)) * 0.1).astype(np.float32)

  with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=False):
    got_mp = np.asarray(simt_min_plus(a, b))
    got_am = np.asarray(simt_argmin_plus(a, b))
    got_sq = np.asarray(simt_sqdist(a, y))
    got_ep = np.asarray(simt_fused_epilogue(a, b, c))

    if k_dim == 100:
      for fn, args in ((simt_min_plus, (a, b)), (simt_sqdist, (a, y)), (simt_fused_epilogue, (a, b, c))):
        kp = fn.specialize(*args).module.kernels[0].device
        tm = kp.extra["tiled"]
        assert tm["in_stages"] == 4
        assert tm["dynamic_smem_bytes"] > 48 * 1024
        assert "PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);" in kp.source
        assert "parakeet_cp_async_wait_n<2>();" in kp.source
      kp_am = simt_argmin_plus.specialize(a, b).module.kernels[0].device
      assert kp_am.extra["tiled"]["in_stages"] >= 3

  np.testing.assert_allclose(got_mp, np.min(a[:, None, :] + b.T[None, :, :], axis=2), atol=1e-4, rtol=1e-4)
  np.testing.assert_array_equal(got_am, np.argmin(a[:, None, :] + b.T[None, :, :], axis=2))
  np.testing.assert_allclose(got_sq, np.sum((a[:, None, :] - y[None, :, :]) ** 2, axis=2), atol=1e-4, rtol=1e-4)
  np.testing.assert_allclose(got_ep, np.tanh(a @ b + c), atol=1e-4, rtol=1e-4)


@_SKIP_NON_POSIX
@pytest.mark.parametrize("k_dim", [16, 32, 50, 128])
def test_cuda_sim_online_lse_cut_cross_entropy_multistage_parity(monkeypatch, k_dim: int):
  """Verify online-LSE / Cut Cross-Entropy multi-stage circular-buffer CUDA kernel
  across short-K, non-multiple BK, and multi-stage K."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  rng = np.random.default_rng(7400 + k_dim)
  m_dim, v_dim = 64, 160

  @par.jit
  def linear_ce_fwd(h, w, tgt):
    logits = h @ w.T
    mx = np.max(logits, axis=-1, keepdims=True)
    lse = mx[:, 0] + np.log(np.sum(np.exp(logits - mx), axis=-1))
    picked = logits[np.arange(h.shape[0]), tgt]
    return np.mean(lse - picked)

  h = (rng.standard_normal((m_dim, k_dim)) * 0.2).astype(np.float32)
  w = (rng.standard_normal((v_dim, k_dim)) * 0.2).astype(np.float32)
  tgt = rng.integers(0, v_dim, size=(m_dim,), dtype=np.int64)

  logits_ref = h @ w.T
  mx_ref = np.max(logits_ref, axis=-1, keepdims=True)
  lse_ref = mx_ref[:, 0] + np.log(np.sum(np.exp(logits_ref - mx_ref), axis=-1))
  ce_ref = float(np.mean(lse_ref - logits_ref[np.arange(m_dim), tgt]))

  with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=True):
    ce_got = float(linear_ce_fwd(h, w, tgt))
    if k_dim == 128:
      spec = linear_ce_fwd.specialize(h, w, tgt)
      lse_kps = [k.device for k in spec.module.kernels if k.device is not None and k.device.loop.monoidal_tile]
      assert lse_kps
      assert lse_kps[0].extra["tiled"]["in_stages"] == 3
      assert "parakeet_cp_async_wait_1();" in lse_kps[0].source

  np.testing.assert_allclose(ce_got, ce_ref, atol=5e-3, rtol=5e-3)


@_SKIP_NON_POSIX
def test_cuda_sim_mbarrier_ring_buffer_executes_with_parity(monkeypatch):
  """Simulate an SM90 TargetProfile (mbarrier ring buffer) end-to-end in CUDA simulator."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  dev = CudaDevice.get()
  orig_profile = dev.profile
  dev.profile = TargetProfile.for_cuda_arch((9, 0), sm_count=4)
  try:
    rng = np.random.default_rng(7500)

    @par.jit
    def simt_sm90_mm(a, b):
      return a @ b

    a = (rng.standard_normal((128, 100)) * 0.2).astype(np.float32)
    b = (rng.standard_normal((100, 128)) * 0.2).astype(np.float32)
    with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=False):
      spec = simt_sm90_mm.specialize(a, b)
      kp = spec.module.kernels[0].device
      assert kp.extra["tiled"]["barrier_kind"] == "mbarrier"
      assert kp.extra["tiled"]["in_stages"] >= 4
      assert "parakeet_mbarrier_wait(" in kp.source
      got = np.asarray(simt_sm90_mm(a, b))
    np.testing.assert_allclose(got, a @ b, atol=1e-4, rtol=1e-4)
  finally:
    dev.profile = orig_profile
    _reset_cuda_backend()


def test_mbarrier_noinc_and_drain_inval_and_infeasible_budget():
  from parakeet.backends import cuda as cuda_mod
  from parakeet.backends.gpu_pipeline import RingBufferPlan, emit_ring_buffer_loop

  # SM90/SM100 cp.async mbarrier arrive MUST use .noinc to avoid pending-count deadlock
  assert "cp.async.mbarrier.arrive.noinc.shared::cta.b64" in cuda_mod.PRELUDE
  assert "mbarrier.inval.shared::cta.b64" in cuda_mod.PRELUDE
  assert "__align__(16)" in cuda_mod._CUDA_PRELUDE_FAIL_AND_MACROS

  # drain_after_loop on mbarrier emits exact S_in - 1 drain + parakeet_mbarrier_inval
  lines: list[str] = []
  rb = RingBufferPlan(in_stages=4, bk=16, barrier_kind="mbarrier", threads=256, drain_after_loop=True)
  emit_ring_buffer_loop(
    rb,
    lambda stg, k_ex, pad: lines.append(f"{pad}/* load {stg} {k_ex} */"),
    lambda stg, pad: lines.append(f"{pad}/* compute {stg} */"),
    lines,
  )
  body = "\n".join(lines)
  assert "parakeet_ds < 3" in body
  assert "parakeet_mbarrier_inval(&parakeet_mbar[parakeet_ms]);" in body

  # Infeasible SMEM stage must report ctas_per_sm == 0 (never clamped up to 1)
  sm80 = TargetProfile.for_cuda_arch((8, 0))
  huge = choose_pipeline_budget(sm80, 300 * 1024, allow_dynamic_smem=True)
  assert huge.ctas_per_sm == 0

  # Epilogue budget must drop epi_stages to 0 rather than pushing smem_bytes > total_smem
  sm75 = TargetProfile.for_cuda_arch((7, 5), shared_mem_bytes=48 * 1024)
  tight = choose_pipeline_budget(sm75, 32 * 1024, epi_stage_bytes=20 * 1024, meta_bytes=2048, allow_dynamic_smem=False)
  assert tight.epi_stages == 0
  assert tight.smem_bytes <= 48 * 1024
  assert tight.ctas_per_sm >= 1

  # profile=None fallback must respect max_shared_mem_bytes (not leak 163 KiB optin)
  from parakeet.backends.kernel_lower_tiled import _effective_cuda_pipeline_profile

  p48 = _effective_cuda_pipeline_profile(None, 48 * 1024)
  assert p48.effective_shared_mem_bytes(optin=True) == 48 * 1024

  # drain_after_loop on cp_async_group must always emit a CTA barrier to prevent SMEM WAR races
  for stgs in (2, 3):
    cp_lines: list[str] = []
    rb_cp = RingBufferPlan(in_stages=stgs, bk=16, barrier_kind="cp_async_group", threads=256, drain_after_loop=True)
    emit_ring_buffer_loop(
      rb_cp,
      lambda stg, k_ex, pad: cp_lines.append(f"{pad}/* load {stg} {k_ex} */"),
      lambda stg, pad: cp_lines.append(f"{pad}/* compute {stg} */"),
      cp_lines,
    )
    cp_body = "\n".join(cp_lines)
    assert cp_body.rstrip().endswith("__syncthreads();\n  }")

  # CPU CUDA simulator prelude must define parakeet_mbarrier_inval for SM90+ monoid_lse simulation
  assert "void parakeet_mbarrier_inval(" in cuda_mod.SIM_SHIM_TILED


def test_simt_tile_config_retries_smaller_bk_when_aligned_stages_exceed_smem():
  """11 unit-stride FP32 row stages + 1 naturally transposed FP32 column stage on SM89
  (101,376 B opt-in SMEM): naive BK+1 estimate fits 64x64x32 exactly, but actual aligned
  layouts need 11*64*36*4 + 32*64*4 = 109,568 B. _choose_cuda_simt_tile_config must reject
  64x64x32, retry BK=16 so dynamic_smem_bytes fits and ctas_per_sm >= 1, and return None
  when even the smallest tile cannot fit."""
  m_v, n_v, k_v = ir.Var("M", I), ir.Var("N", I), ir.Var("K", I)
  i_v, j_v, kk_v = ir.Var("i", I), ir.Var("j", I), ir.Var("k", I)
  c_buf = ir.Var("c", BufType(Float32))

  stages: list[ir.TileStage] = []
  sides: list[str] = []
  svars: list[ir.Var] = []
  in_bufs: list[ir.Var] = []
  for idx in range(11):
    ri = ir.Var(f"ri{idx}", I)
    rk = ir.Var(f"rk{idx}", I)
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

  # Naturally transposed column stage: index (cj, ck), fast dimension cj (ck * N + cj)
  cj, ck = ir.Var("cj", I), ir.Var("ck", I)
  b_buf = ir.Var("b", BufType(Float32))
  sh_b = ir.Var("sh_b", BufType(Float32))
  sv_b = ir.Var("sv_b", Float32)
  b_idx = ir.Prim("add", (ir.Prim("mul", (ck, n_v), I), cj), I)
  stages.append(
    ir.TileStage(buf=sh_b, shape=(n_v, k_v), index=(cj, ck), body=[], value=ir.Load(b_buf, b_idx), scope=ir.Scope("sb"))
  )
  sides.append("col")
  svars.append(sv_b)
  in_bufs.append(b_buf)

  # Sum all 11 row stage values and multiply by the column stage value
  mixed_body: list[ir.Stmt] = []
  row_sum: ir.Expr = svars[0]
  for idx in range(1, 11):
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
  free = [m_v, n_v, k_v, *in_bufs, c_buf]

  sm89 = TargetProfile.for_cuda_arch((8, 9))
  smem_limit = sm89.effective_shared_mem_bytes(optin=True)
  assert smem_limit == 101376

  kp = generate_tiled_gpu_kernel(loop, free, "cuda", CudaEmitter(), PRELUDE, profile=sm89, allow_blas=False)
  assert kp is not None
  tm = kp.extra["tiled"]
  assert (tm["bm"], tm["bn"], tm["bk"]) == (64, 64, 16)
  assert tm["dynamic_smem_bytes"] <= smem_limit
  assert tm["ctas_per_sm"] >= 1

  # When even the smallest 16x16x16 aligned footprint cannot fit, fall back cleanly (return None).
  tiny_smem = replace(sm89, shared_mem_bytes=8 * 1024, optin_shared_mem_bytes=8 * 1024)
  assert (
    generate_tiled_gpu_kernel(loop, free, "cuda", CudaEmitter(), PRELUDE, profile=tiny_smem, allow_blas=False) is None
  )
