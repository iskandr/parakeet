"""Tests for Issue #728: Unified GPU SMEM layout, parametric XOR swizzle algebra, and hardware atom contracts."""

from __future__ import annotations

import dataclasses
import os
import re

import numpy as np
import pytest

import parakeet as par
from examples.algebraic_gallery import causal_flash_attention, cut_cross_entropy
from parakeet.backends.c import HostEmitter
from parakeet.backends.cuda import CudaDevice
from parakeet.backends.gpu_layout import (
  SIMDGROUP_8X8X8,
  LoadAtom,
  MmaAtom,
  StageLayout,
  StoreAtom,
  SwizzleSpec,
  select_load_atom,
  select_mma_atom,
  select_store_atom,
)
from parakeet.backends.kernel_lower_monoidal import _FLASH_V_SWIZZLE
from parakeet.backends.ptx import (
  PtxCheckError,
  PtxEmitter,
  PtxEntry,
  bundle_ptx_module,
  format_ptx_entry,
  ptx_tidy,
  verify_ptx,
)
from parakeet.backends.kernel_lower_tiled import _swizzle_col_expr

# ---------------------------------------------------------------------------
# Module-scoped @par.jit kernels (reused across shapes/tests to avoid recompiles)
# ---------------------------------------------------------------------------


@par.jit
def _mm_nn_f32(x, y):
  return x @ y


@par.jit
def _mm_nt_f32(x, y):
  return x @ y.T


@par.jit
def _mm_tn_f32(x, y):
  return x.T @ y


@par.jit
def _mm_tt_f32(x, y):
  return x.T @ y.T


@par.jit
def _mm_nn_f16(x, y):
  return x.astype(np.float32) @ y.astype(np.float32)


@par.jit
def _mm_nt_f16(x, y):
  return x.astype(np.float32) @ y.T.astype(np.float32)


@par.jit
def _mm_tn_f16(x, y):
  return x.T.astype(np.float32) @ y.astype(np.float32)


@par.jit
def _mm_tt_f16(x, y):
  return x.T.astype(np.float32) @ y.T.astype(np.float32)


@par.jit
def _fused_pro_epi_f32(x, y, bias):
  return np.tanh(np.sin(x) @ np.cos(y) + bias)


_CCE_JIT = par.jit(cut_cross_entropy)


def _emit_cuda_kernel_sources(fn, *args) -> list[str]:
  """Generate CUDA kernel sources purely in Python (no C++/NVRTC compile)."""
  with par.options(backend="cuda", blas=False, tensor_cores=True, device_threshold=1, device_fallback="error"):
    ir_fn = fn.trace_passes(*args)
    dev = CudaDevice.get()
    prof = dataclasses.replace(dev.driver.profile, tensor_cores=True)
    em = HostEmitter(ir_fn, dev.planner(prof))
    em.module()
  return [kp.device.source for kp in em.kernels if kp.device is not None]


# ---------------------------------------------------------------------------
# 1. SwizzleSpec algebra: bijectivity, involution, vector contiguity, 0-way banks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("elem_bytes", [1, 2, 4, 8])
@pytest.mark.parametrize("fast_dim", [16, 32, 64, 128])
def test_swizzle_spec_bijection_involution_and_zero_bank_conflicts(elem_bytes: int, fast_dim: int):
  swiz = SwizzleSpec.for_tile(elem_bytes, fast_dim)

  # Zero-padding stride across all power-of-two tiles (including 1B x 16 = 16B).
  assert swiz.smem_stride(fast_dim) == fast_dim

  vec_elts = min(swiz.vec_elts, fast_dim)
  for r in range(32):
    mapped = [swiz.apply_py(r, c) for c in range(fast_dim)]
    # 1-to-1 bijection on every row
    assert len(set(mapped)) == fast_dim
    assert set(mapped) == set(range(fast_dim))
    # Involution: applying the swizzle twice returns the original column
    for c in range(fast_dim):
      assert swiz.apply_py(r, mapped[c]) == c
    # 16-byte vector chunks remain contiguous after swizzling
    for c0 in range(0, fast_dim, vec_elts):
      base_mapped = mapped[c0]
      for v in range(vec_elts):
        assert mapped[c0 + v] == base_mapped + v

  # 0-way bank conflicts for column vector loads, row vector stores, and ldmatrix
  assert swiz.check_bank_conflicts(32, fast_dim, access_pattern="col_vector") == 0
  assert swiz.check_bank_conflicts(32, fast_dim, access_pattern="row_vector") == 0
  assert swiz.check_bank_conflicts(32, fast_dim, access_pattern="ldmatrix") == 0
  if elem_bytes == 4:
    assert swiz.check_bank_conflicts(32, fast_dim, access_pattern="mma_tf32_row") == 0
    assert swiz.check_bank_conflicts(32, fast_dim, access_pattern="mma_tf32_col") == 0

  # Verify C expression evaluates bit-identically to apply_py
  c_expr = swiz.c_col_expr("r", "c")
  for r in range(16):
    for c in range(0, fast_dim, max(1, fast_dim // 8)):
      assert eval(c_expr, {"__builtins__": {}}, {"r": r, "c": c}) == swiz.apply_py(r, c)


def test_swizzle_spec_legacy_compatibility_and_tf32_modes():
  # 32-bit TF32 mode-1 swizzle (fast_dim multiple of 32)
  for fast_dim in (32, 64, 128):
    sw = SwizzleSpec.for_tile(4, fast_dim)
    assert sw.mode_tag == "K_SW128_TF32"
    assert sw.c_col_expr("r", "c") == "((c) ^ ((((r) & 3) << 3) | ((r) & 4)))"
    assert _swizzle_col_expr("r", "c", 1) == sw.c_col_expr("r", "c")
    assert _swizzle_col_expr("r", "c", sw) == sw.c_col_expr("r", "c")
    assert sw.check_bank_conflicts(32, fast_dim, access_pattern="mma_tf32_row") == 0
    assert sw.check_bank_conflicts(32, fast_dim, access_pattern="mma_tf32_col") == 0

  # 32-bit TF32 64B swizzle (fast_dim == 16, 48, 80): conflict-free for BOTH row & col MMA
  for fast_dim in (16, 48, 80):
    sw16 = SwizzleSpec.for_tile(4, fast_dim)
    assert sw16.mode_tag == "K_SW64_TF32"
    assert sw16.c_col_expr("r", "c") == "((c) ^ ((((r) & 2) << 2) | ((r) & 4)))"
    assert sw16.check_bank_conflicts(32, fast_dim, access_pattern="col_vector") == 0
    assert sw16.check_bank_conflicts(32, fast_dim, access_pattern="row_vector") == 0
    assert sw16.check_bank_conflicts(32, fast_dim, access_pattern="ldmatrix") == 0
    assert sw16.check_bank_conflicts(32, fast_dim, access_pattern="mma_tf32_row") == 0
    assert sw16.check_bank_conflicts(32, fast_dim, access_pattern="mma_tf32_col") == 0

  # 16-bit fp16/bf16 modes 64 and 32
  sw64 = SwizzleSpec.for_tile(2, 64)
  assert sw64.mode_tag == "K_SW128"
  assert sw64.c_col_expr("r", "c") == "((c) ^ (((r) & 7) << 3))"
  assert _swizzle_col_expr("r", "c", 64) == sw64.c_col_expr("r", "c")

  sw32 = SwizzleSpec.for_tile(2, 32)
  assert sw32.mode_tag == "K_SW64"
  assert sw32.c_col_expr("r", "c") == "((c) ^ ((((r) >> 1) & 3) << 3))"
  assert _swizzle_col_expr("r", "c", 32) == sw32.c_col_expr("r", "c")

  # 32B swizzle (1B x 32 and 2B x 16)
  assert SwizzleSpec.for_tile(1, 32).mode_tag == "K_SW32"
  assert SwizzleSpec.for_tile(2, 16).mode_tag == "K_SW32"

  # 64B swizzle (1B x 64)
  assert SwizzleSpec.for_tile(1, 64).mode_tag == "K_SW64"

  # Identity compatibility
  ident = SwizzleSpec.from_legacy_mode(0)
  assert not ident.is_swizzled
  assert _swizzle_col_expr("r", "c", 0) == "(c)"

  # Unswizzled unpadded 4B x 32 has 8-way col_vector conflicts; padded stride 36 eliminates them
  unswiz = SwizzleSpec.identity(elem_bytes=4, fast_dim=32)
  assert unswiz.check_bank_conflicts(32, 32, access_pattern="col_vector") == 8
  padded_stride = unswiz.smem_stride(32)
  assert padded_stride == 36
  assert unswiz.check_bank_conflicts(32, 32, access_pattern="col_vector", stride=padded_stride) == 0

  # FlashAttention V swizzle (2-bit, base=3, row_stride=64)
  for r in range(32):
    perm = [_FLASH_V_SWIZZLE.apply_py(r, c) for c in range(64)]
    assert set(perm) == set(range(64))
    for c in range(64):
      assert _FLASH_V_SWIZZLE.apply_py(r, perm[c]) == c
  assert _FLASH_V_SWIZZLE.check_bank_conflicts(32, 64, access_pattern="mma_tf32_col") == 0


@pytest.mark.parametrize("elem_bytes", [1, 2, 4, 8])
@pytest.mark.parametrize("fast_dim", [1, 3, 5, 10, 12, 17, 24, 30, 33])
def test_smem_stride_enforces_16b_alignment_for_non_multiple_fast_dim(elem_bytes: int, fast_dim: int):
  swiz = SwizzleSpec.for_tile(elem_bytes, fast_dim)
  stride = swiz.smem_stride(fast_dim)
  assert stride >= fast_dim
  assert (stride * elem_bytes) % 16 == 0
  # Full 16B-vectorized column access across the aligned row width is 0-way conflict-free.
  assert swiz.check_bank_conflicts(32, stride, access_pattern="col_vector", stride=stride) == 0

  # Also verify explicit identity swizzle aligns up to 16B and eliminates 16B-vector conflicts.
  ident = SwizzleSpec.identity(elem_bytes=elem_bytes, fast_dim=fast_dim)
  ident_stride = ident.smem_stride(fast_dim)
  assert ident_stride >= fast_dim
  assert (ident_stride * elem_bytes) % 16 == 0
  assert ident.check_bank_conflicts(32, ident_stride, access_pattern="col_vector", stride=ident_stride) == 0


# ---------------------------------------------------------------------------
# 2. PTX emission verification (verify_ptx + symbolic bit-exact evaluation)
# ---------------------------------------------------------------------------


def _eval_ptx_bitwise(insts, env: dict[str, int], width: int) -> dict[str, int]:
  mask = (1 << width) - 1
  regs = dict(env)
  for ins in insts:
    txt = ins.text.rstrip(";").strip()
    m = re.match(r"^(\S+)\s+([^,]+),\s*([^,]+)(?:,\s*(.+))?$", txt)
    if not m:
      continue
    op, dst, src1, src2 = m.groups()
    v1 = regs[src1] if src1.startswith("%") else int(src1)
    if op.startswith(("cvt.", "mov.")):
      regs[dst] = v1 & mask
      continue
    if src2 is None:
      continue
    v2 = regs[src2] if src2.startswith("%") else int(src2)
    if op.startswith("and."):
      regs[dst] = (v1 & v2) & mask
    elif op.startswith("or."):
      regs[dst] = (v1 | v2) & mask
    elif op.startswith("xor."):
      regs[dst] = (v1 ^ v2) & mask
    elif op.startswith("shl."):
      regs[dst] = (v1 << v2) & mask
    elif op.startswith("shr."):
      regs[dst] = (v1 & mask) >> v2
  return regs


@pytest.mark.parametrize(
  "swiz,fast_dim",
  [
    (SwizzleSpec.identity(elem_bytes=4, fast_dim=16), 16),
    (SwizzleSpec.for_tile(1, 32), 32),
    (SwizzleSpec.for_tile(2, 16), 16),
    (SwizzleSpec.for_tile(2, 32), 32),
    (SwizzleSpec.for_tile(2, 64), 64),
    (SwizzleSpec.for_tile(4, 16), 16),
    (SwizzleSpec.for_tile(4, 32), 32),
    (SwizzleSpec.for_tile(8, 16), 16),
    (_FLASH_V_SWIZZLE, 64),
  ],
)
@pytest.mark.parametrize("reg_bits", [32, 64])
def test_ptx_emit_col_valid_and_bit_exact(swiz: SwizzleSpec, fast_dim: int, reg_bits: int):
  em = PtxEmitter(arch="sm_80")
  if reg_bits == 32:
    row_r = em.new_b32()
    col_r = em.new_b32()
    out_ptr = em.new_b64()
    em.emit(f"ld.param.u32 {row_r}, [p_row];", defs=(row_r,))
    em.emit(f"ld.param.u32 {col_r}, [p_col];", defs=(col_r,))
    em.emit(f"ld.param.u64 {out_ptr}, [p_out];", defs=(out_ptr,))
    sw_start = len(em.insts)
    sw_r = swiz.ptx_emit_col(em, row_r, col_r)
    sw_insts = list(em.insts[sw_start:])
    em.emit(f"st.global.u32 [{out_ptr}], {sw_r};", uses=(out_ptr, sw_r), side_effect=True)
    params = [(".u32", "p_row"), (".u32", "p_col"), (".u64", "p_out")]
  else:
    row_r = em.new_b64()
    col_r = em.new_b64()
    out_ptr = em.new_b64()
    em.emit(f"ld.param.u64 {row_r}, [p_row];", defs=(row_r,))
    em.emit(f"ld.param.u64 {col_r}, [p_col];", defs=(col_r,))
    em.emit(f"ld.param.u64 {out_ptr}, [p_out];", defs=(out_ptr,))
    sw_start = len(em.insts)
    sw_r = swiz.ptx_emit_col(em, row_r, col_r)
    sw_insts = list(em.insts[sw_start:])
    em.emit(f"st.global.u64 [{out_ptr}], {sw_r};", uses=(out_ptr, sw_r), side_effect=True)
    params = [(".u64", "p_row"), (".u64", "p_col"), (".u64", "p_out")]

  em.emit("ret;", side_effect=True)
  entry = ptx_tidy(PtxEntry("test_swiz_kernel", params, em.reg_types, em.insts))
  ptx_src = bundle_ptx_module([format_ptx_entry(entry)], arch="sm_80")
  verify_ptx(ptx_src)

  # Verify bit-exact equivalence between emitted PTX instructions and apply_py
  for r in range(16):
    for c in range(fast_dim):
      env = _eval_ptx_bitwise(sw_insts, {row_r: r, col_r: c}, reg_bits)
      assert env[sw_r] == swiz.apply_py(r, c)


@pytest.mark.parametrize(
  "row_ty,col_ty,expect_cvt",
  [
    (".u32", ".u32", False),
    (".s32", ".s32", False),
    (".u32", ".b32", False),
    (".s32", ".b32", False),
    (".b32", ".u32", False),
    (".u64", ".u64", False),
    (".s64", ".b64", False),
    (".u32", ".b64", True),
    (".s32", ".u64", True),
    (".u64", ".u32", True),
    (".s64", ".s32", True),
  ],
)
def test_ptx_emit_col_handles_u32_s32_b32_and_mixed_widths(row_ty: str, col_ty: str, expect_cvt: bool):
  em = PtxEmitter(arch="sm_80")
  row_w = 32 if row_ty.endswith("32") else 64
  col_w = 32 if col_ty.endswith("32") else 64
  row_r = "%r_row" if row_w == 32 else "%rd_row"
  col_r = "%r_col" if col_w == 32 else "%rd_col"
  em.reg_types[row_r] = row_ty
  em.reg_types[col_r] = col_ty
  out_ptr = em.new_b64()
  em.emit(f"ld.param.{row_ty[1:]} {row_r}, [p_row];", defs=(row_r,))
  em.emit(f"ld.param.{col_ty[1:]} {col_r}, [p_col];", defs=(col_r,))
  em.emit(f"ld.param.u64 {out_ptr}, [p_out];", defs=(out_ptr,))

  # Test a swizzle with row_shift > 0 (K_SW64 on 2B x 32) to exercise shr as well.
  sw = SwizzleSpec.for_tile(2, 32)
  sw_start = len(em.insts)
  sw_r = sw.ptx_emit_col(em, row_r, col_r)
  sw_insts = list(em.insts[sw_start:])

  has_cvt = any(ins.text.startswith("cvt.") for ins in sw_insts)
  assert has_cvt is expect_cvt
  if col_w == 32:
    assert all(".b64" not in ins.text for ins in sw_insts if not ins.text.startswith(("mov.", "cvt.")))
  em.emit(f"st.global.u{col_w} [{out_ptr}], {sw_r};", uses=(out_ptr, sw_r), side_effect=True)
  em.emit("ret;", side_effect=True)

  p_row = ".u32" if row_w == 32 else ".u64"
  p_col = ".u32" if col_w == 32 else ".u64"
  entry = ptx_tidy(
    PtxEntry("test_typed_swiz", [(p_row, "p_row"), (p_col, "p_col"), (".u64", "p_out")], em.reg_types, em.insts)
  )
  verify_ptx(bundle_ptx_module([format_ptx_entry(entry)], arch="sm_80"))

  for r in range(8):
    for c in range(0, 32, 4):
      env = _eval_ptx_bitwise(sw_insts, {row_r: r, col_r: c}, col_w)
      assert env[sw_r] == sw.apply_py(r, c)


def test_verify_ptx_enforces_stmatrix_isa_and_state_space():
  def _build_stmatrix_ptx(op: str, *, arch: str = "sm_90", version: str = "8.0") -> str:
    em = PtxEmitter(arch=arch)
    addr = em.new_b32()
    n_regs = 1 if ".x1." in op else (2 if ".x2." in op else 4)
    regs = [em.new_b32() for _ in range(n_regs)]
    em.emit(f"ld.param.u32 {addr}, [p_addr];", defs=(addr,))
    for r in regs:
      em.emit(f"mov.b32 {r}, 0;", defs=(r,))
    reg_list = ", ".join(regs)
    em.emit(f"{op} [{addr}], {{{reg_list}}};", uses=(addr, *regs), side_effect=True)
    em.emit("ret;", side_effect=True)
    entry = ptx_tidy(PtxEntry("test_stmatrix", [(".u32", "p_addr")], em.reg_types, em.insts))
    return bundle_ptx_module([format_ptx_entry(entry)], arch=arch, version=version)

  # Both .shared::cta and the short .shared spelling are valid under PTX 8.0+ and sm_90+.
  verify_ptx(_build_stmatrix_ptx("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16", arch="sm_90", version="8.0"))
  verify_ptx(_build_stmatrix_ptx("stmatrix.sync.aligned.m8n8.x4.shared.b16", arch="sm_90", version="8.0"))
  verify_ptx(_build_stmatrix_ptx("stmatrix.sync.aligned.m8n8.x1.shared.b16", arch="sm_90", version="8.0"))

  # Reject pre-8.0 PTX version, pre-sm_90 target, and missing .shared state space.
  with pytest.raises(PtxCheckError, match="requires .version 8.0"):
    verify_ptx(_build_stmatrix_ptx("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16", arch="sm_90", version="7.8"))
  with pytest.raises(PtxCheckError, match="requires .target sm_90"):
    verify_ptx(_build_stmatrix_ptx("stmatrix.sync.aligned.m8n8.x4.shared.b16", arch="sm_80", version="8.0"))
  with pytest.raises(PtxCheckError, match="shared"):
    verify_ptx(_build_stmatrix_ptx("stmatrix.sync.aligned.m8n8.x4.global.b16", arch="sm_90", version="8.0"))


# ---------------------------------------------------------------------------
# 3. StageLayout & Hardware Atom Contracts (MmaAtom, LoadAtom, StoreAtom)
# ---------------------------------------------------------------------------


def test_stage_layout_decouples_smem_and_copy_kind():
  dma_stage = StageLayout.for_operand(128, 32, 4, col_major=False, copy_kind="cp_async_16")
  fused_stage = StageLayout.for_operand(128, 32, 4, col_major=False, copy_kind="elementwise")

  assert dma_stage.swizzle == fused_stage.swizzle
  assert dma_stage.stride == 32
  assert dma_stage.stage_elts == 128 * 32
  assert dma_stage.stage_bytes == 128 * 32 * 4
  assert dma_stage.copy_kind == "cp_async_16"
  assert fused_stage.copy_kind == "elementwise"

  expr_2d = dma_stage.smem_offset_expr("sh_a", "stg", "r", "c")
  expr_flat = dma_stage.smem_offset_expr("sh_a", "stg", "r", "c", flat_tile_size=dma_stage.stage_elts)
  expr_single = dma_stage.smem_offset_expr("sh_a", None, "r", "c")
  assert expr_2d == "sh_a[stg][(r) * 32 + ((c) ^ ((((r) & 3) << 3) | ((r) & 4)))]"
  assert expr_flat == "sh_a[(stg) * 4096 + (r) * 32 + ((c) ^ ((((r) & 3) << 3) | ((r) & 4)))]"
  assert expr_single == "sh_a[(r) * 32 + ((c) ^ ((((r) & 3) << 3) | ((r) & 4)))]"


@pytest.mark.parametrize(
  "kind,dtype,expected_kind,expected_shape,expected_threads,expected_tmem,expected_op_substr",
  [
    ("mma_sync_m16n8k8_tf32", "float32", "mma_sync_m16n8k8_tf32", (16, 8, 8), 32, False, "m16n8k8.row.col.f32.tf32"),
    ("mma_sync_m16n8k16_f16", "float16", "mma_sync_m16n8k16_f16", (16, 8, 16), 32, False, "m16n8k16.row.col.f32.f16"),
    (
      "mma_sync_m16n8k16_bf16",
      "bfloat16",
      "mma_sync_m16n8k16_bf16",
      (16, 8, 16),
      32,
      False,
      "m16n8k16.row.col.f32.bf16",
    ),
    ("wgmma", "float32", "wgmma_m64nNk8", (64, 64, 8), 128, False, "m64n64k8.f32.tf32.tf32"),
    ("wgmma_m64nNk16", "float16", "wgmma_m64nNk16", (64, 64, 16), 128, False, "m64n64k16.f32.f16.f16"),
    ("wgmma", "float8", "wgmma_m64nNk32", (64, 64, 32), 128, False, "m64n64k32.f32.e4m3.e4m3"),
    ("wgmma", "e5m2", "wgmma_m64nNk32", (64, 64, 32), 128, False, "m64n64k32.f32.e5m2.e5m2"),
    ("tcgen05_1cta", "float32", "tcgen05_1cta", (128, 128, 8), 128, True, "cta_group::1.kind::tf32"),
    ("tcgen05_1cta", "float16", "tcgen05_1cta", (128, 128, 16), 128, True, "cta_group::1.kind::f16"),
    ("tcgen05_1cta", "float8", "tcgen05_1cta", (128, 128, 32), 128, True, "cta_group::1.kind::f8f6f4"),
    ("tcgen05_2cta", "float32", "tcgen05_2cta", (256, 128, 8), 256, True, "cta_group::2.kind::tf32"),
    ("tcgen05_2cta", "bfloat16", "tcgen05_2cta", (256, 128, 16), 256, True, "cta_group::2.kind::f16"),
    ("tcgen05_2cta", "float8", "tcgen05_2cta", (256, 128, 32), 256, True, "cta_group::2.kind::f8f6f4"),
  ],
)
def test_mma_atom_contracts_and_bijective_c_ownership(
  kind: str,
  dtype: str,
  expected_kind: str,
  expected_shape: tuple[int, int, int],
  expected_threads: int,
  expected_tmem: bool,
  expected_op_substr: str,
):
  atom = select_mma_atom(kind, dtype)
  assert isinstance(atom, MmaAtom)
  assert atom.kind == expected_kind
  assert (atom.m, atom.n, atom.k) == expected_shape
  assert atom.threads == expected_threads
  assert atom.uses_tmem is expected_tmem
  assert atom.opaque_lane_layout is False
  assert expected_op_substr in atom.ptx_op
  assert atom.acc_elems_per_thread == (atom.m * atom.n) // atom.threads

  # FP8 must never emit kind::f16
  if "float8" in atom.a_dtype:
    assert "kind::f16" not in atom.ptx_op

  # Verify bijective coverage of every (row, col) in [0..M) x [0..N)
  coords = set()
  for lane in range(atom.threads):
    for e in range(atom.acc_elems_per_thread):
      rc = atom.c_coord_py(lane, e)
      assert rc is not None
      assert 0 <= rc[0] < atom.m
      assert 0 <= rc[1] < atom.n
      coords.add(rc)
  assert len(coords) == atom.m * atom.n

  # Verify c_coord_exprs matches c_coord_py for symbolic elem_idx
  exprs = atom.c_coord_exprs("mb", "nb", "rm", "rn", "e")
  assert exprs is not None
  row_expr, col_expr = exprs
  sample_lanes = list(range(min(atom.threads, 32))) + ([atom.threads - 1] if atom.threads > 32 else [])
  sample_elems = list(range(min(atom.acc_elems_per_thread, 8))) + (
    [atom.acc_elems_per_thread - 1] if atom.acc_elems_per_thread > 8 else []
  )
  for lane in sample_lanes:
    cta_rank = (lane >> 7) & 1 if atom.cta_group == 2 else 0
    local_tid = lane & 127 if atom.cta_group == 2 else lane
    sub_lane = local_tid & 31
    env = {
      "mb": 16,
      "nb": 32,
      "rm": 2,
      "rn": 3,
      "parakeet_grp": sub_lane >> 2,
      "parakeet_tid4": sub_lane & 3,
      "parakeet_lane": sub_lane,
      "parakeet_tid": local_tid,
      "parakeet_cta_rank": cta_rank,
    }
    for e in sample_elems:
      env["e"] = e
      r_got = eval(row_expr, {"__builtins__": {}}, env)
      c_got = eval(col_expr, {"__builtins__": {}}, env)
      rc_exp = atom.c_coord_py(lane, e)
      assert rc_exp is not None
      assert r_got == 16 + 2 * atom.m + rc_exp[0]
      assert c_got == 32 + 3 * atom.n + rc_exp[1]


def test_mma_atom_hardware_edge_contracts():
  # Invalid TF32 wgmma k=16 request and unsupported tcgen05 float64 are rejected
  with pytest.raises(ValueError, match="k=8"):
    select_mma_atom("wgmma_m64nNk16", "float32")
  with pytest.raises(ValueError, match="unsupported dtype"):
    select_mma_atom("tcgen05_1cta", "float64")
  with pytest.raises(ValueError, match="unsupported dtype"):
    select_mma_atom("tcgen05_2cta", "float64")

  # Multi-warpgroup CTA: wgmma.c_coord_exprs masks (warp_id & 3) so warpgroup 1/2 stays in [0, 64)
  for dt in ("float32", "float16", "float8"):
    wg = select_mma_atom("wgmma", dt)
    exprs = wg.c_coord_exprs("mb", "nb", 0, 0, "e")
    assert exprs is not None
    row_expr, col_expr = exprs
    assert "& 3" in row_expr
    for wg_idx in (0, 1, 2):
      for local_tid in (0, 31, 32, 95, 127):
        tid = wg_idx * 128 + local_tid
        sub_lane = tid & 31
        env = {
          "mb": 0,
          "nb": 0,
          "parakeet_grp": sub_lane >> 2,
          "parakeet_tid4": sub_lane & 3,
          "parakeet_lane": sub_lane,
          "parakeet_tid": tid,
          "e": 3,
        }
        r = eval(row_expr, {"__builtins__": {}}, env)
        c = eval(col_expr, {"__builtins__": {}}, env)
        assert (r, c) == wg.c_coord_py(local_tid, 3)
        assert 0 <= r < 64

  # tcgen05_2cta CTA-pair + per-CTA TMEM datapath ownership (warp * 32 + lane)
  tc2 = select_mma_atom("tcgen05_2cta", "float16")
  assert tc2.cta_group == 2
  assert tc2.threads == 256
  assert tc2.threads_per_cta == 128
  exprs2 = tc2.c_coord_exprs("mb", "nb", 0, 0, "e")
  assert exprs2 is not None
  row_expr2, col_expr2 = exprs2
  for cta_rank in (0, 1):
    # Even inside a 256-thread warp-specialized CTA (warpgroup 1: tid=128..255),
    # TMEM datapath lane wraps via ((tid >> 5) & 3) * 32 + lane in [0, 128).
    for wg_offset in (0, 128):
      for local_tid in (0, 17, 63, 127):
        tid = wg_offset + local_tid
        env = {
          "mb": 0,
          "nb": 0,
          "parakeet_lane": tid & 31,
          "parakeet_tid": tid,
          "parakeet_cta_rank": cta_rank,
          "e": 5,
        }
        r = eval(row_expr2, {"__builtins__": {}}, env)
        c = eval(col_expr2, {"__builtins__": {}}, env)
        assert (r, c) == tc2.c_coord_py(local_tid, 5, cta_rank=cta_rank)
        assert cta_rank * 128 <= r < (cta_rank + 1) * 128

  # Metal simdgroup_8x8x8: explicitly opaque hardware lane layout (no fabricated CUDA lane map)
  for dt in ("float32", "float16"):
    sg = select_mma_atom("simdgroup_8x8x8", dt)
    assert sg.opaque_lane_layout is True
    assert sg.vec2_epilogue_contiguous is False
    assert sg.c_coord_py(0, 0) is None
    assert sg.c_coord_exprs("mb", "nb", 0, 0, 0) is None
  assert SIMDGROUP_8X8X8.opaque_lane_layout is True


def test_mma_sync_epilogue_matches_tiled_gpu_mapping():
  for dt in ("float32", "float16", "bfloat16"):
    atom = select_mma_atom("wmma", dt)
    assert (atom.m, atom.n) == (16, 8)
    assert atom.acc_elems_per_thread == 4
    # Exact match with tiled_gpu.py's register-direct epilogue ownership:
    # row = grp + ((e >> 1) << 3), col = (tid4 << 1) + (e & 1)
    for lane in range(32):
      grp = lane >> 2
      tid4 = lane & 3
      for e in range(4):
        assert atom.c_coord_py(lane, e) == (grp + ((e >> 1) << 3), (tid4 << 1) + (e & 1))

    exprs = atom.c_coord_exprs(
      "parakeet_i0 + parakeet_sg_m * 32",
      "parakeet_j0 + parakeet_sg_n * 64",
      "parakeet_rm",
      "parakeet_rn",
      "parakeet_e",
    )
    assert exprs is not None
    row_e, col_e = exprs
    assert row_e == "parakeet_i0 + parakeet_sg_m * 32 + parakeet_rm * 16 + parakeet_grp + ((parakeet_e >> 1) << 3)"
    assert col_e == "parakeet_j0 + parakeet_sg_n * 64 + parakeet_rn * 8 + (parakeet_tid4 << 1) + (parakeet_e & 1)"


def test_load_and_store_atoms():
  for kind, elem_b, exp_elems, exp_align in [
    ("cp_async_16", 4, 4, 16),
    ("cp_async_16", 2, 8, 16),
    ("cp_async_16", 1, 16, 16),
    ("ldmatrix_x4", 2, 256, 16),
    ("ldmatrix_x4", 4, 128, 16),
    ("tma_load", 2, 64, 16),
  ]:
    atom = select_load_atom(kind, elem_bytes=elem_b)
    assert isinstance(atom, LoadAtom)
    assert atom.elems_per_inst == exp_elems
    assert atom.align_bytes == exp_align

  for kind, elem_b, exp_elems, exp_align in [
    ("st_global_v2", 4, 2, 8),
    ("st_global_v4", 4, 4, 16),
    ("stmatrix_x2", 2, 128, 16),
    ("stmatrix_x4", 2, 256, 16),
    ("tma_store", 2, 64, 16),
  ]:
    atom = select_store_atom(kind, elem_bytes=elem_b)
    assert isinstance(atom, StoreAtom)
    assert atom.elems_per_inst == exp_elems
    assert atom.align_bytes == exp_align

  # PTX ISA 8.0+ requires .shared::cta.b16 on stmatrix, never .shared.b16
  for st_kind in ("stmatrix_x2", "stmatrix_x4"):
    st = select_store_atom(st_kind, elem_bytes=2)
    assert ".shared::cta.b16" in st.ptx_op
    assert ".shared.b16" not in st.ptx_op


# ---------------------------------------------------------------------------
# 4. Fast pure-Python CUDA codegen checks + compact CUDA-sim parity suite
# ---------------------------------------------------------------------------

_SKIP_SIM = pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires a POSIX C++ toolchain")


@_SKIP_SIM
def test_cuda_codegen_orientations_and_monoidal_swizzles(monkeypatch):
  """Verify emitted CUDA kernel swizzles across all 8 GEMM orientations and monoidal kernels (no C++ compiles)."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  a32 = np.ones((64, 64), dtype=np.float32)
  b32 = np.ones((64, 64), dtype=np.float32)
  for fn in (_mm_nn_f32, _mm_nt_f32, _mm_tn_f32, _mm_tt_f32):
    srcs = _emit_cuda_kernel_sources(fn, a32, b32)
    assert any("mma.sync.aligned.m16n8k8" in s for s in srcs)
    assert any("& 3) << 3) |" in s for s in srcs)

  a16 = np.ones((64, 64), dtype=np.float16)
  b16 = np.ones((64, 64), dtype=np.float16)
  for fn in (_mm_nn_f16, _mm_nt_f16, _mm_tn_f16, _mm_tt_f16):
    srcs = _emit_cuda_kernel_sources(fn, a16, b16)
    assert any("mma.sync.aligned.m16n8k16" in s for s in srcs)
    assert any("ldmatrix.sync.aligned.m8n8.x4" in s for s in srcs)

  # FlashAttention (_FLASH_V_SWIZZLE) and Cut Cross-Entropy (StageLayout + SwizzleSpec)
  q = np.ones((1, 2, 64, 64), dtype=np.float32)
  fa_srcs = _emit_cuda_kernel_sources(causal_flash_attention, q, q, q)
  assert any("^ (((parakeet_lr) & 3) << 3)" in s for s in fa_srcs)

  h = np.ones((64, 32), dtype=np.float32)
  w = np.ones((32, 140), dtype=np.float32)
  tgt = np.zeros(64, dtype=np.int64)
  cce_srcs = _emit_cuda_kernel_sources(_CCE_JIT, h, w, tgt)
  assert any("mma.sync.aligned.m16n8k8" in s and "& 3) << 3) |" in s for s in cce_srcs)


@_SKIP_SIM
def test_cuda_sim_numerical_parity_compact(monkeypatch):
  """Compact end-to-end CUDA-sim numerical parity across 4 compiled kernels and full + tail shapes."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(728)

  with par.options(backend="cuda", blas=False, tensor_cores=True, device_threshold=1, device_fallback="error"):
    # 1. TF32 NN reused across full-tile (64,64,64) and non-multiple tail (53,71,45)
    for m, n, k in ((64, 64, 64), (53, 71, 45)):
      a = (rng.standard_normal((m, k)) * 0.25).astype(np.float32)
      b = (rng.standard_normal((k, n)) * 0.25).astype(np.float32)
      np.testing.assert_allclose(par.to_host(_mm_nn_f32(a, b)), a @ b, rtol=2e-3, atol=2e-3)

    # 2. TF32 TT on tail shape (exercises col-major A and col-major B staging + swizzle)
    a_t = (rng.standard_normal((45, 53)) * 0.25).astype(np.float32)
    b_t = (rng.standard_normal((71, 45)) * 0.25).astype(np.float32)
    np.testing.assert_allclose(par.to_host(_mm_tt_f32(a_t, b_t)), a_t.T @ b_t.T, rtol=2e-3, atol=2e-3)

    # 3. F16 NT (exercises mma.sync.aligned.m16n8k16 + ldmatrix + 16-bit XOR swizzle)
    a16 = (rng.standard_normal((64, 64)) * 0.2).astype(np.float16)
    b16 = (rng.standard_normal((64, 64)) * 0.2).astype(np.float16)
    spec = _mm_nt_f16.specialize(a16, b16)
    assert any("mma.sync.aligned.m16n8k16" in src for src in spec.kernels)
    np.testing.assert_allclose(
      par.to_host(_mm_nt_f16(a16, b16)),
      a16.astype(np.float32) @ b16.T.astype(np.float32),
      rtol=3e-3,
      atol=3e-3,
    )

    # 4. Combined fused prologue + fused epilogue reused across full and tail shapes
    for m, n, k in ((64, 64, 64), (50, 68, 37)):
      af = (rng.standard_normal((m, k)) * 0.3).astype(np.float32)
      bf = (rng.standard_normal((k, n)) * 0.3).astype(np.float32)
      bias = (rng.standard_normal((m, n)) * 0.2).astype(np.float32)
      np.testing.assert_allclose(
        par.to_host(_fused_pro_epi_f32(af, bf, bias)),
        np.tanh(np.sin(af) @ np.cos(bf) + bias),
        rtol=3e-3,
        atol=3e-3,
      )


def test_mma_atom_c_coord_exprs_parenthesizes_compound_rm_rn():
  atom = select_mma_atom("wmma", "float16")
  exprs = atom.c_coord_exprs("mb", "nb", "a + b", "c + d", 0)
  assert exprs is not None
  row_e, col_e = exprs
  assert "(a + b) * 16" in row_e
  assert "(c + d) * 8" in col_e
  env = {"mb": 0, "nb": 0, "a": 1, "b": 2, "c": 3, "d": 4, "parakeet_grp": 0, "parakeet_tid4": 0}
  assert eval(row_e, {"__builtins__": {}}, env) == 3 * 16
  assert eval(col_e, {"__builtins__": {}}, env) == 7 * 8
