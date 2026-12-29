"""Tests for Wave 5E (#152):
1. ``par.options(blas=False)`` gating of ``cublasLt`` / ``dense_gemm`` on CUDA.
2. Native Ampere+ ``fp16``/``bf16`` Tensor Core ``mma.sync.aligned.m16n8k16`` +
   ``ldmatrix.sync.aligned.m8n8.x4`` + XOR-swizzled SMEM + ``cp.async.cg`` pipelining.
3. Generic multi-stage ``cp.async`` pipelined ``8x8`` SIMT ``SharedTilePlan`` for
   all contractions (FP32 GEMM, pairwise ``sqdist``, tropical ``min_plus``, custom semirings).
"""

from __future__ import annotations

import os
import struct

import numpy as np
import pytest

import parakeet as par
from parakeet.backends.cuda import CudaDevice, CudaEmitter, PRELUDE, SimulatorDriver, _canonicalize_cuda_kernel
from parakeet.backends.dense_layout import attach_low_precision_gemm
from parakeet.backends.device import KernelPlan
from parakeet.backends.ptx import emit_ptx_kernel, verify_ptx
from parakeet.backends.kernel_lower_tiled import _swizzle_col_expr, generate_tiled_gpu_kernel
from parakeet.ndtypes import BFloat16, BufType, Float16, Float32
from parakeet.syntax import ir
from parakeet.syntax.ops import I
from parakeet.target import MatrixUnit, TargetProfile
from parakeet.transforms.contraction_layout import match_low_precision_stage, match_matrix_unit_precision

_SKIP_NON_POSIX = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")


def _reset_cuda_backend() -> None:
  CudaDevice._instance = None
  par.api._backends.pop("cuda", None)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
  u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
  # Round-to-nearest-even to bfloat16
  lsb = (u32 >> 16) & np.uint32(1)
  rounded = u32 + np.uint32(0x7FFF) + lsb
  return (rounded >> 16).astype(np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
  return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _make_sm80_profile(*, shared_mem_bytes: int = 163 * 1024, tensor_cores: bool = False) -> TargetProfile:
  return TargetProfile(
    kind="cuda",
    name="A100-sim",
    num_compute_units=108,
    vector_width=32,
    shared_mem_bytes=shared_mem_bytes,
    max_threads_per_block=1024,
    unified_memory=False,
    supports_float64=True,
    compute_capability=(8, 0),
    matrix_unit=MatrixUnit("wmma", 16, 16, 8, ("float32",), ("float32",)),
    prefer_interchange=False,
    tensor_cores=tensor_cores,
  )


def _build_low_precision_gemm_loop(
  elt_type,
  *,
  a_trans: bool = False,
  b_trans: bool = False,
  fused_tanh: bool = False,
  fused_relu_prologue: bool = False,
  out_elt=None,
):
  """Construct a SharedTilePlan ParLoop for low-precision (float16/bfloat16) GEMM."""
  out_elt = elt_type if out_elt is None else out_elt
  m_v, n_v, k_v = ir.Var("M", I), ir.Var("N", I), ir.Var("K", I)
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

  # A: (M, K) if not a_trans else (K, M)
  a_idx = (
    ir.Prim("add", (ir.Prim("mul", (rk_v, m_v), I), ri_v), I)
    if a_trans
    else ir.Prim("add", (ir.Prim("mul", (ri_v, k_v), I), rk_v), I)
  )
  # B: (K, N) if not b_trans else (N, K)
  b_idx = (
    ir.Prim("add", (ir.Prim("mul", (cj_v, k_v), I), ck_v), I)
    if b_trans
    else ir.Prim("add", (ir.Prim("mul", (ck_v, n_v), I), cj_v), I)
  )
  c_idx = ir.Prim("add", (ir.Prim("mul", (i_v, n_v), I), j_v), I)

  a_val_low: ir.Expr = ir.Load(a_buf, a_idx)
  if fused_relu_prologue:
    zero_low = ir.Cast(ir.Const(0.0, Float32), elt_type)
    a_val_low = ir.Prim("max", (a_val_low, zero_low), elt_type)

  st_a = ir.TileStage(
    buf=sh_a,
    shape=(m_v, k_v),
    index=(ri_v, rk_v),
    body=[],
    value=ir.Cast(a_val_low, Float32),
    scope=ir.Scope("sa"),
  )
  st_b = ir.TileStage(
    buf=sh_b,
    shape=(n_v, k_v),
    index=(cj_v, ck_v),
    body=[],
    value=ir.Cast(ir.Load(b_buf, b_idx), Float32),
    scope=ir.Scope("sb"),
  )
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
  return loop, [m_v, n_v, k_v, a_buf, b_buf, c_buf]


# ---------------------------------------------------------------------------
# 1. Exact Python mathematical verification of swizzle, ldmatrix, m16n8k16
# ---------------------------------------------------------------------------


def test_half_swizzle_bijection_and_zero_bank_conflicts():
  """Verify 16-bit XOR swizzle is a 16-byte-preserving bijection with 0-way bank conflicts."""

  def swiz16(row: int, col: int, fast_dim: int) -> int:
    if fast_dim >= 64 and fast_dim % 64 == 0:
      return col ^ ((row & 7) << 3)
    if fast_dim == 32:
      return col ^ (((row >> 1) & 3) << 3)
    return col

  assert "^ ((((" in _swizzle_col_expr("r", "c", 32)
  assert "& 7) << 3" in _swizzle_col_expr("r", "c", 64)

  for fast_dim in (32, 64, 128):
    for row in range(64):
      mapped = [swiz16(row, c, fast_dim) for c in range(fast_dim)]
      assert sorted(mapped) == list(range(fast_dim))
      for c in range(0, fast_dim, 8):
        base = swiz16(row, c, fast_dim)
        assert base % 8 == 0
        for k in range(8):
          assert swiz16(row, c + k, fast_dim) == base + k
    for r0 in range(0, 32, 8):
      for c0 in range(0, fast_dim, 8):
        banks = set()
        for r in range(r0, r0 + 8):
          phys_col = swiz16(r, c0, fast_dim)
          byte_off = (r * fast_dim + phys_col) * 2
          bank0 = (byte_off // 4) % 32
          for b in range(4):
            banks.add((bank0 + b) % 32)
        assert len(banks) == 32, f"bank conflict for fast_dim={fast_dim}, r0={r0}, c0={c0}"


@pytest.mark.parametrize("mma_dtype", ["float16", "bfloat16"])
def test_ptx_isa_ldmatrix_and_m16n8k16_lane_math_all_orientations(mma_dtype):
  """Simulate exact PTX ISA ldmatrix.m8n8.x4{.trans} + mma.sync.m16n8k16 lane
  mappings across all four NN/NT/TN/TT SMEM orientations for both fp16 and bf16."""

  def swiz16(row: int, col: int, fast_dim: int) -> int:
    return col ^ ((row & 7) << 3) if fast_dim >= 64 else col ^ (((row >> 1) & 3) << 3)

  def pack_arr(x_f32: np.ndarray) -> np.ndarray:
    if mma_dtype == "float16":
      return x_f32.astype(np.float16).view(np.uint16)
    return _f32_to_bf16_u16(x_f32)

  def unpack_u16(u16: int) -> float:
    if mma_dtype == "float16":
      return float(np.uint16(u16).view(np.float16))
    return struct.unpack("<f", struct.pack("<I", (u16 & 0xFFFF) << 16))[0]

  rng = np.random.default_rng(2026 if mma_dtype == "float16" else 2027)
  M, N, K = 32, 32, 64
  A_u16 = pack_arr(rng.standard_normal((M, K)).astype(np.float32) * 0.5)
  B_u16 = pack_arr(rng.standard_normal((K, N)).astype(np.float32) * 0.5)
  A_f32 = A_u16.view(np.float16).astype(np.float32) if mma_dtype == "float16" else _bf16_u16_to_f32(A_u16)
  B_f32 = B_u16.view(np.float16).astype(np.float32) if mma_dtype == "float16" else _bf16_u16_to_f32(B_u16)
  ref = A_f32 @ B_f32

  def sim_ldmatrix_x4(sh: np.ndarray, ptr_fn, trans: bool) -> np.ndarray:
    mats = [np.zeros((8, 8), dtype=np.uint16) for _ in range(4)]
    for lane in range(32):
      row, col = ptr_fn(lane)
      assert col % 8 == 0
      mats[lane >> 3][lane & 7, :] = sh[row, col : col + 8]
    out = np.zeros((32, 4), dtype=np.uint32)
    for lane in range(32):
      grp, t = lane >> 2, lane & 3
      for m_id in range(4):
        lo = int(mats[m_id][2 * t, grp] if trans else mats[m_id][grp, 2 * t])
        hi = int(mats[m_id][2 * t + 1, grp] if trans else mats[m_id][grp, 2 * t + 1])
        out[lane, m_id] = lo | (hi << 16)
    return out

  def sim_mma(fa: np.ndarray, fb: np.ndarray, c: np.ndarray) -> np.ndarray:
    ma = np.zeros((16, 16), dtype=np.float32)
    mb = np.zeros((16, 8), dtype=np.float32)
    for lane in range(32):
      grp, t = lane >> 2, lane & 3
      a0, a1, a2, a3 = (int(x) for x in fa[lane])
      ma[grp, 2 * t] = unpack_u16(a0 & 0xFFFF)
      ma[grp, 2 * t + 1] = unpack_u16(a0 >> 16)
      ma[grp + 8, 2 * t] = unpack_u16(a1 & 0xFFFF)
      ma[grp + 8, 2 * t + 1] = unpack_u16(a1 >> 16)
      ma[grp, 2 * t + 8] = unpack_u16(a2 & 0xFFFF)
      ma[grp, 2 * t + 9] = unpack_u16(a2 >> 16)
      ma[grp + 8, 2 * t + 8] = unpack_u16(a3 & 0xFFFF)
      ma[grp + 8, 2 * t + 9] = unpack_u16(a3 >> 16)
      b0, b1 = (int(x) for x in fb[lane])
      mb[2 * t, grp] = unpack_u16(b0 & 0xFFFF)
      mb[2 * t + 1, grp] = unpack_u16(b0 >> 16)
      mb[2 * t + 8, grp] = unpack_u16(b1 & 0xFFFF)
      mb[2 * t + 9, grp] = unpack_u16(b1 >> 16)
    prod = ma @ mb
    d = c.copy()
    for lane in range(32):
      grp, t = lane >> 2, lane & 3
      d[lane, 0] += prod[grp, 2 * t]
      d[lane, 1] += prod[grp, 2 * t + 1]
      d[lane, 2] += prod[grp + 8, 2 * t]
      d[lane, 3] += prod[grp + 8, 2 * t + 1]
    return d

  for a_col_major in (False, True):
    for b_col_major in (False, True):
      if a_col_major:
        a_fast = M
        sh_a = np.zeros((K, M), dtype=np.uint16)
        for k in range(K):
          for m in range(M):
            sh_a[k, swiz16(k, m, a_fast)] = A_u16[m, k]
      else:
        a_fast = K
        sh_a = np.zeros((M, K), dtype=np.uint16)
        for m in range(M):
          for k in range(K):
            sh_a[m, swiz16(m, k, a_fast)] = A_u16[m, k]
      if b_col_major:
        b_fast = K
        sh_b = np.zeros((N, K), dtype=np.uint16)
        for n in range(N):
          for k in range(K):
            sh_b[n, swiz16(n, k, b_fast)] = B_u16[k, n]
      else:
        b_fast = N
        sh_b = np.zeros((K, N), dtype=np.uint16)
        for k in range(K):
          for n in range(N):
            sh_b[k, swiz16(k, n, b_fast)] = B_u16[k, n]

      acc = [[np.zeros((32, 4), dtype=np.float32) for _ in range(4)] for _ in range(2)]
      for tk in range(0, K, 16):
        fas = []
        for rm in range(2):
          am = rm * 16
          if a_col_major:

            def ptr_a(l, am=am, tk=tk):
              r = tk + ((l >> 4) << 3) + (l & 7)
              return r, swiz16(r, am + (((l >> 3) & 1) << 3), a_fast)
          else:

            def ptr_a(l, am=am, tk=tk):
              r = am + (l & 15)
              return r, swiz16(r, tk + ((l >> 4) << 3), a_fast)

          fas.append(sim_ldmatrix_x4(sh_a, ptr_a, trans=a_col_major))
        fbs: list[np.ndarray] = [np.zeros((32, 2), dtype=np.uint32) for _ in range(4)]
        for rp in range(2):
          bn_off = rp * 16
          if b_col_major:

            def ptr_b(l, bn_off=bn_off, tk=tk):
              r = bn_off + ((l >> 4) << 3) + (l & 7)
              return r, swiz16(r, tk + (((l >> 3) & 1) << 3), b_fast)
          else:

            def ptr_b(l, bn_off=bn_off, tk=tk):
              r = tk + (l & 15)
              return r, swiz16(r, bn_off + ((l >> 4) << 3), b_fast)

          fb_pair = sim_ldmatrix_x4(sh_b, ptr_b, trans=(not b_col_major))
          fbs[2 * rp] = fb_pair[:, 0:2]
          fbs[2 * rp + 1] = fb_pair[:, 2:4]
        for rm in range(2):
          for rn in range(4):
            acc[rm][rn] = sim_mma(fas[rm], fbs[rn], acc[rm][rn])

      out = np.zeros((M, N), dtype=np.float32)
      for rm in range(2):
        for rn in range(4):
          for lane in range(32):
            grp, t = lane >> 2, lane & 3
            out[rm * 16 + grp, rn * 8 + 2 * t] = acc[rm][rn][lane, 0]
            out[rm * 16 + grp, rn * 8 + 2 * t + 1] = acc[rm][rn][lane, 1]
            out[rm * 16 + grp + 8, rn * 8 + 2 * t] = acc[rm][rn][lane, 2]
            out[rm * 16 + grp + 8, rn * 8 + 2 * t + 1] = acc[rm][rn][lane, 3]
      np.testing.assert_allclose(out, ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. Codegen verification for fp16 / bf16 MMA, blas=False gate, and 48KiB fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("elt_type,ptx_ty", [(Float16, "f16"), (BFloat16, "bf16")])
def test_low_precision_mma_codegen_and_canonicalization(elt_type, ptx_ty):
  """Verify native mma.sync.aligned.m16n8k16 + ldmatrix + cp.async.cg emission
  for both fp16 and bf16 even when tensor_cores=False, plus 48 KiB SMEM fallback."""
  for a_trans, b_trans in ((False, False), (False, True), (True, False), (True, True)):
    loop, free = _build_low_precision_gemm_loop(elt_type, a_trans=a_trans, b_trans=b_trans, fused_tanh=True)
    plan = loop.shared_tile
    assert match_low_precision_stage(plan.stages[0])[0] == elt_type
    assert match_matrix_unit_precision(plan, 0, 1) == elt_type.name

    # Automatically enabled on sm_80+ even when tensor_cores=False!
    prof = _make_sm80_profile(tensor_cores=False)
    kp = generate_tiled_gpu_kernel(loop, free, "cuda", CudaEmitter(), PRELUDE, profile=prof, allow_blas=False)
    assert kp is not None
    tm = kp.extra["tiled"]
    assert tm["matrix_unit"] == "wmma"
    assert tm["mma_dtype"] == elt_type.name
    assert "dense_gemm" not in tm
    assert f"mma.sync.aligned.m16n8k16.row.col.f32.{ptx_ty}.{ptx_ty}.f32" in kp.source
    assert "parakeet_cp_async_16(" in kp.source
    assert tm.get("in_stages", 0) >= 3
    assert "parakeet_cp_async_wait_1();" in kp.source or "parakeet_cp_async_wait_n<" in kp.source
    # Orientation-specific ldmatrix (.trans when transposed in SMEM)
    if a_trans:
      assert "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16" in kp.source
    else:
      assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in kp.source
    # Alpha-canonicalization must preserve every PTX opcode verbatim!
    canon = _canonicalize_cuda_kernel(kp.source)
    assert f"mma.sync.aligned.m16n8k16.row.col.f32.{ptx_ty}.{ptx_ty}.f32" in canon
    assert "ldmatrix.sync.aligned.m8n8.x4." in canon
    # Direct PTX declines matrix_unit kernels cleanly
    assert emit_ptx_kernel(kp) is None

  # Fused prologue (relu(A) @ B) still uses m16n8k16 with elementwise SMEM fill on A and cp.async on B
  loop_pro, free_pro = _build_low_precision_gemm_loop(elt_type, fused_relu_prologue=True)
  kp_pro = generate_tiled_gpu_kernel(
    loop_pro, free_pro, "cuda", CudaEmitter(), PRELUDE, profile=_make_sm80_profile(tensor_cores=False)
  )
  assert kp_pro is not None
  assert f"mma.sync.aligned.m16n8k16.row.col.f32.{ptx_ty}.{ptx_ty}.f32" in kp_pro.source
  assert "parakeet_cp_async_16(" in kp_pro.source

  # 48 KiB SMEM GPU fallback drops BK from 64 -> 32 with static SMEM (dynamic_smem_bytes == 0)
  loop_fb, free_fb = _build_low_precision_gemm_loop(elt_type)
  kp_fb = generate_tiled_gpu_kernel(
    loop_fb, free_fb, "cuda", CudaEmitter(), PRELUDE, profile=_make_sm80_profile(shared_mem_bytes=48 * 1024)
  )
  assert kp_fb is not None
  assert kp_fb.extra["tiled"]["bk"] == 32
  assert kp_fb.extra["tiled"]["dynamic_smem_bytes"] == 0

  # Mixed f16/bf16 -> float32 output MUST NOT attach float32 dense_gemm!
  loop_f32o, free_f32o = _build_low_precision_gemm_loop(elt_type, out_elt=Float32)
  kp_f32o = generate_tiled_gpu_kernel(
    loop_f32o, free_f32o, "cuda", CudaEmitter(), PRELUDE, profile=_make_sm80_profile(), allow_blas=True
  )
  assert kp_f32o is not None
  assert "dense_gemm" not in kp_f32o.extra["tiled"]
  assert kp_f32o.extra["tiled"]["mma_dtype"] == elt_type.name


def test_attach_low_precision_gemm_respects_blas_flag():
  """Direct unit test for attach_low_precision_gemm(..., blas=False) vs blas=True."""
  loop, free = _build_low_precision_gemm_loop(BFloat16)
  scalars = free[:3]
  bufs = free[3:]
  kp_off = KernelPlan(
    loop=loop, source="", scalars=scalars, bufs=bufs, errors=[], written={bufs[2].uid}, extra={"tiled": {}}
  )
  attach_low_precision_gemm(kp_off, blas=False)
  assert "dense_gemm" not in kp_off.extra["tiled"]

  kp_on = KernelPlan(
    loop=loop, source="", scalars=scalars, bufs=bufs, errors=[], written={bufs[2].uid}, extra={"tiled": {}}
  )
  attach_low_precision_gemm(kp_on, blas=True)
  assert kp_on.extra["tiled"]["dense_gemm"][0] == [0, 1, 2]
  assert kp_on.extra["tiled"]["gemm_storage"] == "bfloat16"


# ---------------------------------------------------------------------------
# 3. End-to-end CUDA simulator tests: blas=False, fp16 MMA, bf16 MMA
# ---------------------------------------------------------------------------


@_SKIP_NON_POSIX
def test_cuda_options_blas_false_disables_dense_gemm(monkeypatch):
  """Verify par.options(blas=False) skips cublasLt dense_gemm attachment on CUDA."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  try:
    rng = np.random.default_rng(152)
    a16 = (rng.standard_normal((64, 64)) * 0.2).astype(np.float16)
    b16 = (rng.standard_normal((64, 64)) * 0.2).astype(np.float16)
    bias16 = (rng.standard_normal((64,)) * 0.1).astype(np.float16)
    a32 = (rng.standard_normal((64, 64)) * 0.2).astype(np.float32)
    b32 = (rng.standard_normal((64, 64)) * 0.2).astype(np.float32)
    bias32 = (rng.standard_normal((64,)) * 0.1).astype(np.float32)

    @par.jit(backend="cuda")
    def f16_blas_on(a, b, bias):
      return a @ b + bias

    @par.jit(backend="cuda")
    def f16_blas_off(a, b, bias):
      return a @ b + bias

    @par.jit(backend="cuda")
    def f32_tc_blas_on(a, b):
      return a @ b

    @par.jit(backend="cuda")
    def f32_tc_blas_off(a, b):
      return a @ b

    @par.jit(backend="cuda")
    def f32_exact_blas_on(a, b, bias):
      return a @ b + bias

    @par.jit(backend="cuda")
    def f32_exact_blas_off(a, b, bias):
      return a @ b + bias

    with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=True, tensor_cores=False):
      m_f16_on = f16_blas_on.specialize(a16, b16, bias16).module.kernels[0].device.extra["tiled"]
      assert m_f16_on.get("dense_gemm") is not None and m_f16_on.get("gemm_storage") == "float16"
      m_f32_ex_on = f32_exact_blas_on.specialize(a32, b32, bias32).module.kernels[0].device.extra["tiled"]
      assert m_f32_ex_on.get("dense_gemm") is not None and m_f32_ex_on.get("gemm_storage") == "float32_exact"

    with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=True, tensor_cores=True):
      m_tf32_on = f32_tc_blas_on.specialize(a32, b32).module.kernels[0].device.extra["tiled"]
      assert m_tf32_on.get("dense_gemm") is not None

    with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=False):
      k_f16_off = f16_blas_off.specialize(a16, b16, bias16).module.kernels[0].device
      assert "dense_gemm" not in k_f16_off.extra["tiled"]
      assert k_f16_off.extra["tiled"]["matrix_unit"] == "wmma"
      assert k_f16_off.extra["tiled"]["mma_dtype"] == "float16"
      got_f16 = np.asarray(f16_blas_off(a16, b16, bias16)).astype(np.float32)
      ref_f16 = ((a16.astype(np.float32) @ b16.astype(np.float32)).astype(np.float16) + bias16).astype(np.float32)
      np.testing.assert_allclose(got_f16, ref_f16, atol=1e-2, rtol=1e-2)

      k_f32_ex_off = f32_exact_blas_off.specialize(a32, b32, bias32).module.kernels[0].device
      assert "dense_gemm" not in k_f32_ex_off.extra["tiled"]
      assert "matrix_unit" not in k_f32_ex_off.extra["tiled"]
      np.testing.assert_allclose(
        np.asarray(f32_exact_blas_off(a32, b32, bias32)), a32 @ b32 + bias32, atol=1e-4, rtol=1e-4
      )

    with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=False, tensor_cores=True):
      k_tf32_off = f32_tc_blas_off.specialize(a32, b32).module.kernels[0].device
      assert "dense_gemm" not in k_tf32_off.extra["tiled"]
      assert k_tf32_off.extra["tiled"]["matrix_unit"] == "wmma"
      assert k_tf32_off.extra["tiled"]["mma_dtype"] == "float32"
      np.testing.assert_allclose(np.asarray(f32_tc_blas_off(a32, b32)), a32 @ b32, atol=2e-2, rtol=1e-2)
  finally:
    _reset_cuda_backend()


@_SKIP_NON_POSIX
def test_cuda_sim_fp16_mma_orientations_fusions_and_tails(monkeypatch):
  """Run native fp16 m16n8k16 MMA in CUDA simulator across NN/NT/TN/TT, fused
  epilogues (tanh+bias, gelu, f32 cast), fused prologues (relu), batched 3D,
  non-multiple-of-16 tails, and K=0 with tensor_cores=False."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  try:

    @par.jit(backend="cuda")
    def mm_nn(a, b):
      return a @ b

    @par.jit(backend="cuda")
    def mm_nt(a, b):
      return a @ b.T

    @par.jit(backend="cuda")
    def mm_tn(a, b):
      return a.T @ b

    @par.jit(backend="cuda")
    def mm_tt(a, b):
      return a.T @ b.T

    @par.jit(backend="cuda")
    def mm_tanh_bias(a, b, bias):
      return np.tanh(a @ b + bias)

    @par.jit(backend="cuda")
    def mm_gelu(a, b):
      return par.nn.gelu(a @ b)

    @par.jit(backend="cuda")
    def mm_relu_pro(a, b):
      return np.maximum(a, np.float16(0.0)) @ b

    @par.jit(backend="cuda")
    def mm_f32_out(a, b):
      return (a @ b).astype(np.float32)

    rng = np.random.default_rng(1520)
    with par.options(backend="cuda", device_threshold=1, device_fallback="error", tensor_cores=False, blas=False):
      for M, N, K in [(1, 1, 1), (19, 23, 17), (37, 53, 71), (64, 64, 96)]:
        A = (rng.standard_normal((M, K)) * 0.25).astype(np.float16)
        B = (rng.standard_normal((K, N)) * 0.25).astype(np.float16)
        bias = (rng.standard_normal((1, N)) * 0.1).astype(np.float16)
        ref_f32 = A.astype(np.float32) @ B.astype(np.float32)
        ref_f16 = ref_f32.astype(np.float16).astype(np.float32)

        np.testing.assert_allclose(np.asarray(mm_nn(A, B)).astype(np.float32), ref_f16, atol=1e-2, rtol=1e-2)
        np.testing.assert_allclose(
          np.asarray(mm_nt(A, np.ascontiguousarray(B.T))).astype(np.float32), ref_f16, atol=1e-2, rtol=1e-2
        )
        np.testing.assert_allclose(
          np.asarray(mm_tn(np.ascontiguousarray(A.T), B)).astype(np.float32), ref_f16, atol=1e-2, rtol=1e-2
        )
        np.testing.assert_allclose(
          np.asarray(mm_tt(np.ascontiguousarray(A.T), np.ascontiguousarray(B.T))).astype(np.float32),
          ref_f16,
          atol=1e-2,
          rtol=1e-2,
        )
        ref_tb = np.tanh((ref_f32.astype(np.float16) + bias).astype(np.float32)).astype(np.float16).astype(np.float32)
        np.testing.assert_allclose(
          np.asarray(mm_tanh_bias(A, B, bias)).astype(np.float32), ref_tb, atol=1e-2, rtol=1e-2
        )
        ref_g = par.nn.gelu(ref_f32.astype(np.float16).astype(np.float32)).astype(np.float16).astype(np.float32)
        np.testing.assert_allclose(np.asarray(mm_gelu(A, B)).astype(np.float32), ref_g, atol=1e-2, rtol=1e-2)
        ref_rp = (
          (np.maximum(A, np.float16(0.0)).astype(np.float32) @ B.astype(np.float32))
          .astype(np.float16)
          .astype(np.float32)
        )
        np.testing.assert_allclose(np.asarray(mm_relu_pro(A, B)).astype(np.float32), ref_rp, atol=1e-2, rtol=1e-2)
        np.testing.assert_allclose(np.asarray(mm_f32_out(A, B)), ref_f32, atol=1e-2, rtol=1e-2)

      # Batched 3D fp16 with non-multiple-of-16 dimensions
      Ab = (rng.standard_normal((3, 33, 41)) * 0.2).astype(np.float16)
      Bb = (rng.standard_normal((3, 41, 29)) * 0.2).astype(np.float16)
      ref_b = (Ab.astype(np.float32) @ Bb.astype(np.float32)).astype(np.float16).astype(np.float32)
      np.testing.assert_allclose(np.asarray(mm_nn(Ab, Bb)).astype(np.float32), ref_b, atol=1e-2, rtol=1e-2)

      # K=0 empty contraction produces exact zeros
      z = np.asarray(mm_nn(np.zeros((19, 0), dtype=np.float16), np.zeros((0, 23), dtype=np.float16)))
      np.testing.assert_array_equal(z, np.zeros((19, 23), dtype=np.float16))

      # Confirm fused tanh+bias and gelu stayed on native fp16 MMA (no SIMT drop-off!)
      for fn, args in ((mm_tanh_bias, (A, B, bias)), (mm_gelu, (A, B)), (mm_relu_pro, (A, B))):
        kp = fn.specialize(*args).module.kernels[0].device
        assert kp.extra["tiled"]["matrix_unit"] == "wmma"
        assert kp.extra["tiled"]["mma_dtype"] == "float16"
        assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in kp.source
  finally:
    _reset_cuda_backend()


@_SKIP_NON_POSIX
def test_cuda_sim_bfloat16_mma_direct_execution():
  """Compile and execute native bfloat16 m16n8k16 MMA kernels (NN/NT/TN/TT +
  fused tanh epilogue + non-multiple-of-16 tails) directly in SimulatorDriver."""
  drv = SimulatorDriver()
  rng = np.random.default_rng(1521)
  M, N, K = 37, 43, 51
  A_u16 = _f32_to_bf16_u16(rng.standard_normal((M, K)).astype(np.float32) * 0.25)
  B_u16 = _f32_to_bf16_u16(rng.standard_normal((K, N)).astype(np.float32) * 0.25)
  ref_f32 = _bf16_u16_to_f32(A_u16) @ _bf16_u16_to_f32(B_u16)

  for a_trans, b_trans, fused_tanh in (
    (False, False, False),
    (False, True, False),
    (True, False, False),
    (True, True, False),
    (False, False, True),
  ):
    loop, free = _build_low_precision_gemm_loop(BFloat16, a_trans=a_trans, b_trans=b_trans, fused_tanh=fused_tanh)
    kp = generate_tiled_gpu_kernel(loop, free, "cuda", CudaEmitter(), PRELUDE, profile=drv.profile, allow_blas=False)
    assert kp is not None
    assert kp.extra["tiled"]["mma_dtype"] == "bfloat16"
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in kp.source

    lib = drv.compile(kp)
    a_in = np.ascontiguousarray(A_u16.T) if a_trans else np.ascontiguousarray(A_u16)
    b_in = np.ascontiguousarray(B_u16.T) if b_trans else np.ascontiguousarray(B_u16)
    c_out = np.zeros((M, N), dtype=np.uint16)
    flag = np.zeros(1, dtype=np.int32)
    info = np.zeros(4, dtype=np.int64)
    bm, bn = kp.extra["tiled"]["bm"], kp.extra["tiled"]["bn"]
    n_blocks = ((M + bm - 1) // bm) * ((N + bn - 1) // bn)
    drv.launch(lib, kp, n_blocks, [M * N, 1, M, N, K, flag, info, a_in, b_in, c_out])
    assert int(flag[0]) == 0
    want = np.tanh(ref_f32) if fused_tanh else ref_f32
    want_bf = _bf16_u16_to_f32(_f32_to_bf16_u16(want))
    np.testing.assert_allclose(_bf16_u16_to_f32(c_out), want_bf, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# 4. Generic cp.async pipelined 8x8 SIMT SharedTilePlan tests
# ---------------------------------------------------------------------------


@_SKIP_NON_POSIX
def test_cuda_sim_generic_cp_async_8x8_simt_contractions(monkeypatch):
  """Verify generic multi-stage cp.async + 8x8 SIMT SharedTilePlan accelerates
  and computes exact results for FP32 GEMM (NN/NT/TN/TT), pairwise sqdist,
  tropical min_plus, custom semirings, fused prologues, and small/tail shapes,
  while staying backward-compatible with Direct PTX."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  try:

    @par.jit(backend="cuda")
    def simt_mm_nn(a, b):
      return a @ b

    @par.jit(backend="cuda")
    def simt_mm_nt(a, b):
      return a @ b.T

    @par.jit(backend="cuda")
    def simt_mm_tn(a, b):
      return a.T @ b

    @par.jit(backend="cuda")
    def simt_mm_tt(a, b):
      return a.T @ b.T

    @par.jit(backend="cuda")
    def simt_sqdist(x, y):
      return np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=2)

    @par.jit(backend="cuda")
    def simt_min_plus(a, b):
      return np.min(a[:, None, :] + b.T[None, :, :], axis=2)

    @par.jit(backend="cuda")
    def simt_max_plus(a, b):
      return np.max(a[:, None, :] + b.T[None, :, :], axis=2)

    @par.jit(backend="cuda")
    def simt_fused_prologue(a, b):
      return np.sin(a) @ np.cos(b)

    rng = np.random.default_rng(1522)
    with par.options(backend="cuda", device_threshold=1, device_fallback="error", tensor_cores=False, blas=False):
      # Large shape (>= 128) -> selects 8x8 (128x128x16) + 2-stage cp.async pipelining!
      A128 = (rng.standard_normal((131, 35)) * 0.2).astype(np.float32)
      B128 = (rng.standard_normal((35, 129)) * 0.2).astype(np.float32)
      Y128 = (rng.standard_normal((129, 35)) * 0.2).astype(np.float32)

      for fn, args, ref in (
        (simt_mm_nn, (A128, B128), A128 @ B128),
        (simt_mm_nt, (A128, np.ascontiguousarray(B128.T)), A128 @ B128),
        (simt_mm_tn, (np.ascontiguousarray(A128.T), B128), A128 @ B128),
        (simt_mm_tt, (np.ascontiguousarray(A128.T), np.ascontiguousarray(B128.T)), A128 @ B128),
        (simt_sqdist, (A128, Y128), np.sum((A128[:, None, :] - Y128[None, :, :]) ** 2, axis=2)),
        (simt_min_plus, (A128, B128), np.min(A128[:, None, :] + B128.T[None, :, :], axis=2)),
        (simt_max_plus, (A128, B128), np.max(A128[:, None, :] + B128.T[None, :, :], axis=2)),
        (simt_fused_prologue, (A128, B128), np.sin(A128) @ np.cos(B128)),
      ):
        got = np.asarray(fn(*args))
        np.testing.assert_allclose(got, ref, atol=1e-4, rtol=1e-4)

      # Verify 8x8 tile + multi-stage cp.async metadata & PTX compatibility on all 3 core contractions
      for fn, args in (
        (simt_mm_nn, (A128, B128)),
        (simt_sqdist, (A128, Y128)),
        (simt_min_plus, (A128, B128)),
      ):
        kp = fn.specialize(*args).module.kernels[0].device
        tm = kp.extra["tiled"]
        assert (tm["bm"], tm["bn"], tm["bk"], tm["tm"], tm["tn"]) == (128, 128, 16, 8, 8), tm
        assert tm["threads"] == 256
        assert tm.get("cp_async_stages", 0) >= 2
        assert "parakeet_cp_async_commit();" in kp.source
        assert "parakeet_cp_async_16(" in kp.source or "cp.async.ca.shared.global" in kp.source
        # Direct PTX emitter accepts both static-SMEM and dynamic-SMEM 8x8 tiles
        ptx = emit_ptx_kernel(kp)
        assert ptx is not None
        verify_ptx(ptx)
        if tm.get("dynamic_smem_bytes", 0) > 0:
          assert ".extern .shared .align 16 .b8 parakeet_dyn_smem[];" in ptx
          kp_static = KernelPlan(
            loop=kp.loop,
            source=kp.source,
            scalars=kp.scalars,
            bufs=kp.bufs,
            errors=kp.errors,
            written=kp.written,
            extra={**kp.extra, "tiled": {**tm, "dynamic_smem_bytes": 0}},
          )
          ptx_static = emit_ptx_kernel(kp_static)
          assert ptx_static is not None
          verify_ptx(ptx_static)

      # Verify sqdist uses BOTH 16B cp.async.cg (row) and 4B cp.async.ca (col, 0 bank conflicts)
      src_sq = simt_sqdist.specialize(A128, Y128).module.kernels[0].device.source
      assert "parakeet_cp_async_16(" in src_sq
      assert "cp.async.ca.shared.global" in src_sq

      # Verify min_plus hoists unseeded first-element check outside the 8x8 compute core
      src_mp = simt_min_plus.specialize(A128, B128).module.kernels[0].device.source
      assert src_mp.count("if (parakeet_k0 == 0 && parakeet_tk == 0)") == 1

      # Verify small shapes (< 128) cleanly fall back to <= 64x64 tiles with exact results
      A37 = (rng.standard_normal((37, 41)) * 0.2).astype(np.float32)
      B37 = (rng.standard_normal((41, 53)) * 0.2).astype(np.float32)
      Y37 = (rng.standard_normal((53, 41)) * 0.2).astype(np.float32)
      np.testing.assert_allclose(np.asarray(simt_mm_nn(A37, B37)), A37 @ B37, atol=1e-4, rtol=1e-4)
      np.testing.assert_allclose(
        np.asarray(simt_sqdist(A37, Y37)),
        np.sum((A37[:, None, :] - Y37[None, :, :]) ** 2, axis=2),
        atol=1e-4,
        rtol=1e-4,
      )
      np.testing.assert_allclose(
        np.asarray(simt_min_plus(A37, B37)), np.min(A37[:, None, :] + B37.T[None, :, :], axis=2), atol=1e-4, rtol=1e-4
      )
      tm_small = simt_mm_nn.specialize(A37, B37).module.kernels[0].device.extra["tiled"]
      assert tm_small["bm"] <= 64 and tm_small["bn"] <= 64

      # Verify K=0 empty contraction on SIMT
      z = np.asarray(simt_mm_nn(np.zeros((128, 0), np.float32), np.zeros((0, 128), np.float32)))
      np.testing.assert_array_equal(z, np.zeros((128, 128), np.float32))
  finally:
    _reset_cuda_backend()


# ---------------------------------------------------------------------------
# 5. Physical sm_80+ CUDA GPU tests (skipped cleanly when no physical sm_80+ GPU)
# ---------------------------------------------------------------------------


def _has_real_cuda_sm80() -> bool:
  if os.environ.get("PARAKEET_CUDA_SIMULATE", "").strip().lower() not in ("", "0", "false", "no"):
    return False
  try:
    import cupy

    if cupy.cuda.runtime.getDeviceCount() < 1:
      return False
    props = cupy.cuda.runtime.getDeviceProperties(0)
    return (int(props.get("major", 0)), int(props.get("minor", 0))) >= (8, 0)
  except Exception:  # noqa: BLE001
    return False


_SKIP_NO_SM80 = pytest.mark.skipif(not _has_real_cuda_sm80(), reason="requires physical CUDA sm_80+ GPU")


def _get_physical_sm80_device() -> CudaDevice:
  _reset_cuda_backend()
  dev = CudaDevice.get()
  assert not dev.simulated, "physical GPU test must not run on CUDA simulator"
  assert not isinstance(dev.driver, SimulatorDriver), "physical GPU test must use CuPyDriver"
  assert dev.profile.compute_capability >= (8, 0), f"expected sm_80+, got {dev.profile.compute_capability}"
  return dev


@_SKIP_NO_SM80
def test_physical_sm80_native_fp16_and_bf16_mma_execution():
  """Execute native fp16 and bf16 mma.sync.aligned.m16n8k16 on a physical sm_80+ GPU
  with blas=False across aligned & odd-tail shapes, NN/NT/TN/TT, fused epilogues,
  and fused prologues."""
  _reset_cuda_backend()
  try:
    dev = _get_physical_sm80_device()

    @par.jit(backend="cuda")
    def gpu_mm_nn(a, b):
      return a @ b

    @par.jit(backend="cuda")
    def gpu_mm_nt(a, b):
      return a @ b.T

    @par.jit(backend="cuda")
    def gpu_mm_tn(a, b):
      return a.T @ b

    @par.jit(backend="cuda")
    def gpu_mm_tt(a, b):
      return a.T @ b.T

    @par.jit(backend="cuda")
    def gpu_tanh_bias(a, b, bias):
      return np.tanh(a @ b + bias)

    @par.jit(backend="cuda")
    def gpu_gelu(a, b):
      return par.nn.gelu(a @ b)

    @par.jit(backend="cuda")
    def gpu_relu_pro(a, b):
      return np.maximum(a, np.float16(0.0)) @ b

    rng = np.random.default_rng(5152)
    with par.options(backend="cuda", device_threshold=1, device_fallback="error", tensor_cores=False, blas=False):
      vendor0 = dev.vendor_calls
      lt0 = dev.lt_calls

      # 1. Native FP16 on aligned (128x128x64, 256x256x128) and odd-tail (131x137x67) shapes
      for M, N, K in ((128, 128, 64), (131, 137, 67), (256, 256, 128)):
        A = (rng.standard_normal((M, K)) * 0.2).astype(np.float16)
        B = (rng.standard_normal((K, N)) * 0.2).astype(np.float16)
        bias = (rng.standard_normal((1, N)) * 0.1).astype(np.float16)
        ref_f32 = A.astype(np.float32) @ B.astype(np.float32)
        ref_f16 = ref_f32.astype(np.float16).astype(np.float32)

        np.testing.assert_allclose(np.asarray(gpu_mm_nn(A, B)).astype(np.float32), ref_f16, atol=1e-2, rtol=1e-2)
        np.testing.assert_allclose(
          np.asarray(gpu_mm_nt(A, np.ascontiguousarray(B.T))).astype(np.float32), ref_f16, atol=1e-2, rtol=1e-2
        )
        np.testing.assert_allclose(
          np.asarray(gpu_mm_tn(np.ascontiguousarray(A.T), B)).astype(np.float32), ref_f16, atol=1e-2, rtol=1e-2
        )
        np.testing.assert_allclose(
          np.asarray(gpu_mm_tt(np.ascontiguousarray(A.T), np.ascontiguousarray(B.T))).astype(np.float32),
          ref_f16,
          atol=1e-2,
          rtol=1e-2,
        )

        ref_tb = np.tanh((ref_f32.astype(np.float16) + bias).astype(np.float32)).astype(np.float16).astype(np.float32)
        np.testing.assert_allclose(
          np.asarray(gpu_tanh_bias(A, B, bias)).astype(np.float32), ref_tb, atol=1e-2, rtol=1e-2
        )
        ref_g = par.nn.gelu(ref_f32.astype(np.float16).astype(np.float32)).astype(np.float16).astype(np.float32)
        np.testing.assert_allclose(np.asarray(gpu_gelu(A, B)).astype(np.float32), ref_g, atol=1e-2, rtol=1e-2)
        ref_rp = (
          (np.maximum(A, np.float16(0.0)).astype(np.float32) @ B.astype(np.float32))
          .astype(np.float16)
          .astype(np.float32)
        )
        np.testing.assert_allclose(np.asarray(gpu_relu_pro(A, B)).astype(np.float32), ref_rp, atol=1e-2, rtol=1e-2)

      # Verify every FP16 kernel used native m16n8k16 MMA (and zero cublasLt / cuBLAS calls!)
      assert dev.vendor_calls == vendor0 and dev.lt_calls == lt0
      A_chk = np.ones((128, 64), dtype=np.float16)
      B_chk = np.ones((64, 128), dtype=np.float16)
      bias_chk = np.ones((1, 128), dtype=np.float16)
      for fn, args in (
        (gpu_mm_nn, (A_chk, B_chk)),
        (gpu_tanh_bias, (A_chk, B_chk, bias_chk)),
        (gpu_gelu, (A_chk, B_chk)),
        (gpu_relu_pro, (A_chk, B_chk)),
      ):
        kp = fn.specialize(*args).module.kernels[0].device
        tm = kp.extra["tiled"]
        assert "dense_gemm" not in tm
        assert tm["matrix_unit"] == "wmma"
        assert tm["mma_dtype"] == "float16"
        assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in kp.source

      # 2. Native BF16 via direct CuPyDriver NVRTC execution (always runs even without ml_dtypes/torch)
      cp = dev.driver.cp
      for M, N, K in ((128, 128, 64), (131, 137, 67)):
        A_u16 = _f32_to_bf16_u16(rng.standard_normal((M, K)).astype(np.float32) * 0.2)
        B_u16 = _f32_to_bf16_u16(rng.standard_normal((K, N)).astype(np.float32) * 0.2)
        ref_f32 = _bf16_u16_to_f32(A_u16) @ _bf16_u16_to_f32(B_u16)
        for a_trans, b_trans, fused_tanh in (
          (False, False, False),
          (False, True, False),
          (True, False, False),
          (True, True, False),
          (False, False, True),
        ):
          loop, free = _build_low_precision_gemm_loop(BFloat16, a_trans=a_trans, b_trans=b_trans, fused_tanh=fused_tanh)
          kp = generate_tiled_gpu_kernel(
            loop, free, "cuda", CudaEmitter(), PRELUDE, profile=dev.profile, allow_blas=False
          )
          assert kp is not None
          assert "dense_gemm" not in kp.extra["tiled"]
          assert kp.extra["tiled"]["mma_dtype"] == "bfloat16"
          assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in kp.source

          cu_fn = dev.driver.compile(kp, allow_ptx=False)
          a_dev = cp.asarray(np.ascontiguousarray(A_u16.T) if a_trans else np.ascontiguousarray(A_u16))
          b_dev = cp.asarray(np.ascontiguousarray(B_u16.T) if b_trans else np.ascontiguousarray(B_u16))
          c_dev = cp.zeros((M, N), dtype=np.uint16)
          flag_dev = cp.zeros(1, dtype=np.int32)
          info_dev = cp.zeros(4, dtype=np.int64)
          bm, bn = kp.extra["tiled"]["bm"], kp.extra["tiled"]["bn"]
          n_blocks = ((M + bm - 1) // bm) * ((N + bn - 1) // bn)
          dev.driver.launch(
            cu_fn,
            kp,
            n_blocks,
            [
              np.int64(M * N),
              np.int64(1),
              np.int64(M),
              np.int64(N),
              np.int64(K),
              flag_dev,
              info_dev,
              a_dev,
              b_dev,
              c_dev,
            ],
          )
          cp.cuda.runtime.deviceSynchronize()
          assert int(flag_dev.get()[0]) == 0
          want = np.tanh(ref_f32) if fused_tanh else ref_f32
          want_bf = _bf16_u16_to_f32(_f32_to_bf16_u16(want))
          np.testing.assert_allclose(_bf16_u16_to_f32(c_dev.get()), want_bf, atol=2e-2, rtol=2e-2)

      # 3. Full @par.jit BF16 execution when ml_dtypes or torch is available
      bf16_dtype = None
      try:
        import ml_dtypes

        bf16_dtype = ml_dtypes.bfloat16
      except ImportError:
        pass
      if bf16_dtype is not None:
        for M, N, K in ((128, 128, 64), (131, 137, 67)):
          A_bf = (rng.standard_normal((M, K)) * 0.2).astype(bf16_dtype)
          B_bf = (rng.standard_normal((K, N)) * 0.2).astype(bf16_dtype)
          ref_bf_f32 = A_bf.astype(np.float32) @ B_bf.astype(np.float32)
          np.testing.assert_allclose(
            np.asarray(gpu_mm_nn(A_bf, B_bf)).astype(np.float32),
            ref_bf_f32.astype(bf16_dtype).astype(np.float32),
            atol=2e-2,
            rtol=2e-2,
          )
          np.testing.assert_allclose(
            np.asarray(gpu_mm_nt(A_bf, np.ascontiguousarray(B_bf.T))).astype(np.float32),
            ref_bf_f32.astype(bf16_dtype).astype(np.float32),
            atol=2e-2,
            rtol=2e-2,
          )
          np.testing.assert_allclose(
            np.asarray(gpu_mm_tn(np.ascontiguousarray(A_bf.T), B_bf)).astype(np.float32),
            ref_bf_f32.astype(bf16_dtype).astype(np.float32),
            atol=2e-2,
            rtol=2e-2,
          )
          np.testing.assert_allclose(
            np.asarray(gpu_mm_tt(np.ascontiguousarray(A_bf.T), np.ascontiguousarray(B_bf.T))).astype(np.float32),
            ref_bf_f32.astype(bf16_dtype).astype(np.float32),
            atol=2e-2,
            rtol=2e-2,
          )
          ref_g_bf = par.nn.gelu(ref_bf_f32.astype(bf16_dtype).astype(np.float32)).astype(bf16_dtype).astype(np.float32)
          np.testing.assert_allclose(
            np.asarray(gpu_gelu(A_bf, B_bf)).astype(np.float32), ref_g_bf, atol=2e-2, rtol=2e-2
          )
        kp_bf = gpu_gelu.specialize(A_bf, B_bf).module.kernels[0].device
        assert kp_bf.extra["tiled"]["mma_dtype"] == "bfloat16"
        assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in kp_bf.source
        assert "dense_gemm" not in kp_bf.extra["tiled"]
      else:
        try:
          import torch

          A_t = torch.randn((128, 64), device="cuda", dtype=torch.bfloat16) * 0.2
          B_t = torch.randn((64, 128), device="cuda", dtype=torch.bfloat16) * 0.2
          got_t = gpu_gelu(A_t, B_t)
          ref_t = torch.nn.functional.gelu(A_t.float() @ B_t.float(), approximate="tanh").to(torch.bfloat16).float()
          np.testing.assert_allclose(
            got_t.float().cpu().numpy() if hasattr(got_t, "cpu") else np.asarray(got_t).astype(np.float32),
            ref_t.cpu().numpy(),
            atol=2e-2,
            rtol=2e-2,
          )
        except ImportError:
          pass
  finally:
    _reset_cuda_backend()


@_SKIP_NO_SM80
def test_physical_sm80_cp_async_simt_and_blas_control():
  """Execute generic cp.async 8x8 SIMT SharedTilePlan (FP32 GEMM, sqdist, min_plus)
  and verify blas=True vs blas=False control on a physical sm_80+ GPU."""
  _reset_cuda_backend()
  try:
    dev = _get_physical_sm80_device()

    @par.jit(backend="cuda")
    def gpu_simt_mm_nn(a, b):
      return a @ b

    @par.jit(backend="cuda")
    def gpu_simt_mm_nt(a, b):
      return a @ b.T

    @par.jit(backend="cuda")
    def gpu_simt_mm_tn(a, b):
      return a.T @ b

    @par.jit(backend="cuda")
    def gpu_simt_mm_tt(a, b):
      return a.T @ b.T

    @par.jit(backend="cuda")
    def gpu_simt_sqdist(x, y):
      return np.sum((x[:, None, :] - y[None, :, :]) ** 2, axis=2)

    @par.jit(backend="cuda")
    def gpu_simt_min_plus(a, b):
      return np.min(a[:, None, :] + b.T[None, :, :], axis=2)

    rng = np.random.default_rng(5153)
    with par.options(backend="cuda", device_threshold=1, device_fallback="error", tensor_cores=False, blas=False):
      for M, N, K in ((256, 256, 64), (131, 137, 67)):
        A = (rng.standard_normal((M, K)) * 0.2).astype(np.float32)
        B = (rng.standard_normal((K, N)) * 0.2).astype(np.float32)
        Y = (rng.standard_normal((N, K)) * 0.2).astype(np.float32)

        np.testing.assert_allclose(np.asarray(gpu_simt_mm_nn(A, B)), A @ B, atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(
          np.asarray(gpu_simt_mm_nt(A, np.ascontiguousarray(B.T))), A @ B, atol=1e-4, rtol=1e-4
        )
        np.testing.assert_allclose(
          np.asarray(gpu_simt_mm_tn(np.ascontiguousarray(A.T), B)), A @ B, atol=1e-4, rtol=1e-4
        )
        np.testing.assert_allclose(
          np.asarray(gpu_simt_mm_tt(np.ascontiguousarray(A.T), np.ascontiguousarray(B.T))), A @ B, atol=1e-4, rtol=1e-4
        )
        np.testing.assert_allclose(
          np.asarray(gpu_simt_sqdist(A, Y)), np.sum((A[:, None, :] - Y[None, :, :]) ** 2, axis=2), atol=1e-4, rtol=1e-4
        )
        np.testing.assert_allclose(
          np.asarray(gpu_simt_min_plus(A, B)), np.min(A[:, None, :] + B.T[None, :, :], axis=2), atol=1e-4, rtol=1e-4
        )

      # Verify 8x8 + cp.async kernel selection on real A100
      A_c = np.ones((256, 64), dtype=np.float32)
      B_c = np.ones((64, 256), dtype=np.float32)
      Y_c = np.ones((256, 64), dtype=np.float32)
      for fn, args in ((gpu_simt_mm_nn, (A_c, B_c)), (gpu_simt_sqdist, (A_c, Y_c)), (gpu_simt_min_plus, (A_c, B_c))):
        kp = fn.specialize(*args).module.kernels[0].device
        tm = kp.extra["tiled"]
        assert "dense_gemm" not in tm
        assert (tm["bm"], tm["bn"], tm["bk"], tm["tm"], tm["tn"]) == (128, 128, 16, 8, 8)
        assert tm.get("cp_async_stages", 0) >= 2
        assert "parakeet_cp_async_16(" in kp.source or "cp.async.ca.shared.global" in kp.source

    # blas=True vs blas=False control on physical A100
    @par.jit(backend="cuda")
    def gpu_blas_on_f16(a, b):
      return a @ b

    @par.jit(backend="cuda")
    def gpu_blas_off_f16(a, b):
      return a @ b

    @par.jit(backend="cuda")
    def gpu_blas_on_f32(a, b):
      return a @ b

    @par.jit(backend="cuda")
    def gpu_blas_off_f32(a, b):
      return a @ b

    A16 = (rng.standard_normal((128, 64)) * 0.2).astype(np.float16)
    B16 = (rng.standard_normal((64, 128)) * 0.2).astype(np.float16)
    A32 = (rng.standard_normal((128, 64)) * 0.2).astype(np.float32)
    B32 = (rng.standard_normal((64, 128)) * 0.2).astype(np.float32)
    ref16 = (A16.astype(np.float32) @ B16.astype(np.float32)).astype(np.float16).astype(np.float32)
    ref32 = A32 @ B32

    with par.options(backend="cuda", device_threshold=1, device_fallback="error", tensor_cores=True, blas=True):
      m16_on = gpu_blas_on_f16.specialize(A16, B16).module.kernels[0].device.extra["tiled"]
      m32_on = gpu_blas_on_f32.specialize(A32, B32).module.kernels[0].device.extra["tiled"]
      assert m16_on.get("dense_gemm") is not None and m16_on.get("gemm_storage") == "float16"
      assert m32_on.get("dense_gemm") is not None
      np.testing.assert_allclose(np.asarray(gpu_blas_on_f16(A16, B16)).astype(np.float32), ref16, atol=1e-2, rtol=1e-2)
      np.testing.assert_allclose(np.asarray(gpu_blas_on_f32(A32, B32)), ref32, atol=2e-2, rtol=1e-2)

    with par.options(backend="cuda", device_threshold=1, device_fallback="error", tensor_cores=False, blas=False):
      m16_off = gpu_blas_off_f16.specialize(A16, B16).module.kernels[0].device.extra["tiled"]
      m32_off = gpu_blas_off_f32.specialize(A32, B32).module.kernels[0].device.extra["tiled"]
      assert "dense_gemm" not in m16_off and m16_off["mma_dtype"] == "float16"
      assert "dense_gemm" not in m32_off and "matrix_unit" not in m32_off
      v0, l0 = dev.vendor_calls, dev.lt_calls
      np.testing.assert_allclose(np.asarray(gpu_blas_off_f16(A16, B16)).astype(np.float32), ref16, atol=1e-2, rtol=1e-2)
      np.testing.assert_allclose(np.asarray(gpu_blas_off_f32(A32, B32)), ref32, atol=1e-4, rtol=1e-4)
      assert dev.vendor_calls == v0 and dev.lt_calls == l0
  finally:
    _reset_cuda_backend()


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX toolchain")
def test_cuda_blas_toggle_same_jitted_function_and_compile_phases(monkeypatch):
  """Toggling par.options(blas=...) on the same @par.jit function compiles distinct CUDA specs,
  and every specialization exposes per-phase compile timings."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  _reset_cuda_backend()
  try:

    @par.jit(backend="cuda")
    def same_mm(a, b):
      return a @ b

    rng = np.random.default_rng(99)
    a16 = (rng.standard_normal((128, 64)) * 0.2).astype(np.float16)
    b16 = (rng.standard_normal((64, 128)) * 0.2).astype(np.float16)
    with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=True):
      s_on = same_mm.specialize(a16, b16)
      m_on = s_on.module.kernels[0].device.extra["tiled"]
      assert m_on.get("dense_gemm") is not None
    with par.options(backend="cuda", device_threshold=1, device_fallback="error", blas=False):
      s_off = same_mm.specialize(a16, b16)
      m_off = s_off.module.kernels[0].device.extra["tiled"]
      assert "dense_gemm" not in m_off and m_off["matrix_unit"] == "wmma"
    assert s_on is not s_off
    for spec in (s_on, s_off):
      phases = spec.compile_phases_ms
      for k in ("elaborate_ms", "middle_end_ms", "lower_ms", "build_ms", "total_compile_ms"):
        assert k in phases and phases[k] >= 0.0
      assert phases["ir_stmts_before"] > 0 and phases["ir_stmts_after"] > 0
  finally:
    _reset_cuda_backend()
