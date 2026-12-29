"""Tests for Issue #730: persistent CTA scheduling, dynamic atomic / SM100 CLC work-stealing,
and occupancy/L2-aware tiled variant selection."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys

import numpy as np
import pytest

from parakeet.backends import cuda_rt
from parakeet.backends.cuda import SIM_SHIM_TILED, CuPyDriver, SimulatorDriver
from parakeet.backends.gpu_schedule import (
  VALID_SCHEDULER_KINDS,
  TileSchedulerSpec,
  choose_tile_scheduler,
  compute_ctas_per_sm_py,
  cuda_sm_occupancy_limits,
  dynamic_atomic_counter_fits_u32,
  emit_c_clc_persistent_scaffold,
  emit_c_dynamic_atomic_loop_begin,
  emit_c_dynamic_atomic_loop_end,
  emit_c_static_persistent_loop_begin,
  emit_c_static_persistent_loop_end,
  select_tiled_variant_py,
)
from parakeet.target import MatrixUnit, TargetProfile

_KEEP_CALLBACKS: list = []


# ---------------------------------------------------------------------------
# 1. TileSchedulerSpec & choose_tile_scheduler unit tests
# ---------------------------------------------------------------------------


def test_tile_scheduler_spec_validation_and_modes():
  for kind, expected_mode in (
    ("direct_grid", 0),
    ("static_persistent", 1),
    ("dynamic_atomic_persistent", 2),
  ):
    assert kind in VALID_SCHEDULER_KINDS
    spec = TileSchedulerSpec(kind=kind, ctas_per_sm=2, swizzle_group=4, clc_stages=3)
    assert spec.persistent_mode == expected_mode
    assert spec.clc_scaffold is False

  # clc_scaffold is an explicit orthogonal flag valid only on persistent schedulers.
  assert TileSchedulerSpec(kind="static_persistent", clc_scaffold=True).persistent_mode == 1
  assert TileSchedulerSpec(kind="dynamic_atomic_persistent", clc_scaffold=True).persistent_mode == 2
  assert "clc_persistent" not in VALID_SCHEDULER_KINDS

  with pytest.raises(ValueError):
    TileSchedulerSpec(kind="clc_persistent")
  with pytest.raises(ValueError):
    TileSchedulerSpec(kind="direct_grid", clc_scaffold=True)
  with pytest.raises(ValueError):
    TileSchedulerSpec(kind="invalid_mode")
  with pytest.raises(ValueError):
    TileSchedulerSpec(kind="static_persistent", ctas_per_sm=0)
  with pytest.raises(ValueError):
    TileSchedulerSpec(kind="static_persistent", swizzle_group=0)
  with pytest.raises(ValueError):
    TileSchedulerSpec(kind="static_persistent", clc_stages=0)


def test_choose_tile_scheduler_selection_matrix():
  a100 = TargetProfile(
    kind="cuda",
    name="A100",
    num_compute_units=108,
    l2_bytes=40 * 1024 * 1024,
    shared_mem_bytes=163 * 1024,
    compute_capability=(8, 0),
  )
  h100 = TargetProfile(
    kind="cuda",
    name="H100",
    num_compute_units=132,
    l2_bytes=50 * 1024 * 1024,
    shared_mem_bytes=227 * 1024,
    compute_capability=(9, 0),
  )
  b200 = TargetProfile(
    kind="cuda",
    name="B200",
    num_compute_units=148,
    l2_bytes=96 * 1024 * 1024,
    shared_mem_bytes=227 * 1024,
    compute_capability=(10, 0),
  )
  a100_clc_override = TargetProfile(
    kind="cuda",
    name="A100-CLC",
    num_compute_units=108,
    compute_capability=(8, 0),
    scheduler_override="clc",
  )
  b200_zero_sm = TargetProfile(
    kind="cuda",
    name="B200-ZeroSM",
    num_compute_units=0,
    compute_capability=(10, 0),
  )
  cuda_unknown = TargetProfile(kind="cuda", name="UnknownCUDA", num_compute_units=0, compute_capability=(8, 0))
  metal = TargetProfile(
    kind="metal",
    name="Apple M3",
    num_compute_units=16,
    matrix_unit=MatrixUnit("simdgroup_matrix", 8, 8, 8),
  )
  cpu = TargetProfile(kind="cpu", name="CPU", num_compute_units=32)

  # TargetProfile.scheduler_kind defaults to "grid"; scheduler_override overrides selection.
  assert a100.scheduler_kind == "grid"
  assert a100.scheduler_override is None
  assert a100_clc_override.scheduler_override == "clc"

  # Dense multi-wave contractions on SM80/SM90/SM100 (CLC gated OFF by default) -> static_persistent
  assert choose_tile_scheduler(a100, has_irregular_work=False, allow_persistent=True).kind == "static_persistent"
  assert choose_tile_scheduler(h100, has_irregular_work=False, allow_persistent=True).kind == "static_persistent"
  assert choose_tile_scheduler(b200, has_irregular_work=False, allow_persistent=True).kind == "static_persistent"

  # Irregular / mask-pruned workloads on SM80/SM90/SM100 (CLC gated OFF by default) -> dynamic_atomic_persistent
  assert choose_tile_scheduler(a100, has_irregular_work=True, allow_persistent=True).kind == "dynamic_atomic_persistent"
  assert choose_tile_scheduler(h100, has_irregular_work=True, allow_persistent=True).kind == "dynamic_atomic_persistent"
  assert choose_tile_scheduler(b200, has_irregular_work=True, allow_persistent=True).kind == "dynamic_atomic_persistent"

  # Blackwell CC >= (10, 0) with explicit allow_clc=True or scheduler_override == "clc" / "clc_scaffold":
  # keeps kind equal to the actual active loop ("static_persistent" or "dynamic_atomic_persistent")
  # and sets clc_scaffold=True (explicitly separating SM100 CLC helper scaffolding from active work stealing).
  s_reg = choose_tile_scheduler(b200, has_irregular_work=False, allow_clc=True)
  assert s_reg.kind == "static_persistent" and s_reg.clc_scaffold is True and s_reg.persistent_mode == 1
  s_irr = choose_tile_scheduler(b200, has_irregular_work=True, allow_clc=True)
  assert s_irr.kind == "dynamic_atomic_persistent" and s_irr.clc_scaffold is True and s_irr.persistent_mode == 2
  s_ovr = choose_tile_scheduler(a100_clc_override)
  assert s_ovr.kind == "static_persistent" and s_ovr.clc_scaffold is True
  s_ovr2 = choose_tile_scheduler(a100, scheduler_override="clc_scaffold", has_irregular_work=True)
  assert s_ovr2.kind == "dynamic_atomic_persistent" and s_ovr2.clc_scaffold is True and s_ovr2.persistent_mode == 2
  assert choose_tile_scheduler(b200, has_irregular_work=False).clc_scaffold is False

  # Guard ordering: sm_count == 0, num_tiles == 0, single-wave num_tiles, allow_persistent=False,
  # and allow_split_k=True must all run BEFORE CC >= (10, 0) CLC scaffold selection.
  assert choose_tile_scheduler(b200_zero_sm, allow_clc=True).kind == "direct_grid"
  assert choose_tile_scheduler(b200_zero_sm, scheduler_override="clc").kind == "direct_grid"
  assert choose_tile_scheduler(b200, allow_clc=True, num_tiles=0).kind == "direct_grid"
  assert choose_tile_scheduler(b200, allow_clc=True, num_tiles=64, ctas_per_sm=1).kind == "direct_grid"
  s_mw = choose_tile_scheduler(b200, allow_clc=True, num_tiles=512, ctas_per_sm=2)
  assert s_mw.kind == "static_persistent" and s_mw.clc_scaffold is True
  assert choose_tile_scheduler(b200, allow_clc=True, allow_persistent=False).kind == "direct_grid"
  assert choose_tile_scheduler(b200, allow_clc=True, allow_split_k=True).kind == "direct_grid"
  assert choose_tile_scheduler(b200, scheduler_override="direct_grid", allow_clc=True).kind == "direct_grid"

  with pytest.raises(ValueError, match="scheduler_override"):
    choose_tile_scheduler(a100, scheduler_override="bogus_mode")
  with pytest.raises(ValueError, match="scheduler_override"):
    choose_tile_scheduler(a100, scheduler_override="clc_persistent")

  # Metal, CPU, None, unknown SMs, small single-wave grid, allow_persistent=False, allow_split_k=True -> direct_grid
  assert choose_tile_scheduler(metal).kind == "direct_grid"
  assert choose_tile_scheduler(metal, has_irregular_work=True).kind == "direct_grid"
  assert choose_tile_scheduler(cpu).kind == "direct_grid"
  assert choose_tile_scheduler(None).kind == "direct_grid"
  assert choose_tile_scheduler(cuda_unknown).kind == "direct_grid"
  assert choose_tile_scheduler(a100, allow_persistent=False).kind == "direct_grid"
  assert choose_tile_scheduler(a100, allow_split_k=True).kind == "direct_grid"
  assert choose_tile_scheduler(a100, num_tiles=64, ctas_per_sm=1).kind == "direct_grid"
  assert choose_tile_scheduler(a100, num_tiles=512, ctas_per_sm=2).kind == "static_persistent"


# ---------------------------------------------------------------------------
# 2. Codegen emitters & SM100 CLC scaffold compilation test
# ---------------------------------------------------------------------------


def test_persistent_loop_emitters_and_clc_scaffold_compile(tmp_path):
  s_lines: list[str] = []
  emit_c_static_persistent_loop_begin("parakeet_nb_m * parakeet_nb_n", "long long", s_lines)
  emit_c_static_persistent_loop_end(s_lines, drain_cp_async=True)
  s_src = "\n".join(s_lines)
  assert "for (long long parakeet_blk = (long long)blockIdx.x; parakeet_blk < parakeet_num_tiles;" in s_src
  assert "parakeet_blk += (long long)gridDim.x" in s_src
  assert "parakeet_cp_async_wait();" in s_src
  assert "__syncthreads();" in s_src

  d_lines: list[str] = []
  emit_c_dynamic_atomic_loop_begin(
    "parakeet_nb_r",
    "parakeet_total",
    "long long",
    d_lines,
    active_cond_expr="parakeet_csize == 0 && parakeet_total != 0",
  )
  emit_c_dynamic_atomic_loop_end(d_lines)
  d_src = "\n".join(d_lines)
  assert "__shared__ long long parakeet_dyn_tile;" in d_src
  assert "parakeet_work_ctr_safe" in d_src
  assert "0x100000000ULL" in d_src
  assert "atomicAdd(parakeet_work_ctr, 1u)" in d_src
  assert "if (parakeet_blk >= parakeet_num_tiles) break;" in d_src

  clc_src = emit_c_clc_persistent_scaffold(clc_stages=3)
  assert "#define PARAKEET_CLC_STAGES 3" in clc_src
  assert "__CUDA_ARCH__ >= 1000" in clc_src
  assert "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128" in clc_src
  assert "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128" in clc_src
  assert "clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128" in clc_src
  # Output %1 must be initialized unconditionally before the predicated write so p == false never reads UB.
  mov_pos = clc_src.find("mov.u32 %1, 0;")
  pred_pos = clc_src.find("@p clusterlaunchcontrol.query_cancel.get_first_ctaid::x.b32.b128 %1, r128;")
  assert mov_pos != -1 and pred_pos != -1 and mov_pos < pred_pos

  if sys.platform == "win32":
    pytest.skip("C++ compilation check requires POSIX")
  drv = SimulatorDriver()
  cpp_path = tmp_path / "clc_scaffold_check.cpp"
  obj_path = tmp_path / "clc_scaffold_check.o"
  cpp_path.write_text(
    SIM_SHIM_TILED
    + clc_src
    + """
extern "C" int test_clc_fallback_helpers() {
  unsigned long long mbar = 0ULL;
  uint4 resp = {42u, 0u, 0u, 1u};
  parakeet_clc_mbarrier_init(&mbar, 1u);
  parakeet_clc_wait(&mbar, 0u);
  long long cta_x = -1;
  int ok = parakeet_clc_query_cancel(resp, cta_x);
  uint4 empty_resp = {0u, 0u, 0u, 0u};
  parakeet_clc_try_cancel(&empty_resp, &mbar);
  int st = parakeet_clc_throttle_next_stage(2, PARAKEET_CLC_STAGES);
  unsigned int ph = parakeet_clc_throttle_next_phase(0u, 2, PARAKEET_CLC_STAGES);
  return (ok == 1 && cta_x == 42LL && st == 0 && ph == 1u) ? 0 : 1;
}
""",
    encoding="utf-8",
  )
  proc = subprocess.run(
    [drv.cxx, "-O1", "-std=c++14", "-c", str(cpp_path), "-o", str(obj_path)], capture_output=True, text=True
  )
  assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# 3. Occupancy & L2-aware parakeet_select_tiled_variant (C ctypes + Python mirror)
# ---------------------------------------------------------------------------


def _eval_c_selector(
  rt: cuda_rt.NativeCudaRuntime,
  variants: list[dict],
  *,
  sm_count: int,
  l2_bytes: int,
  smem_per_sm: int,
  regs_per_sm: int = 65536,
  max_threads_per_sm: int = 2048,
  batch: int,
  m_dim: int,
  n_dim: int,
  k_dim: int = 0,
  split_k_enabled: bool = False,
  has_lockfree_reduce: bool = False,
  elem_bytes: int = 4,
  persistent_mode: int = 0,
):
  kd = cuda_rt.ParakeetCuKDesc()
  kd.cu_fn = 0x1000
  kd.is_tiled = 1
  kd.block_threads = int(variants[0]["threads"])
  kd.bm = int(variants[0]["bm"])
  kd.bn = int(variants[0]["bn"])
  kd.dynamic_smem_bytes = int(variants[0].get("dynamic_smem_bytes", 0))
  kd.static_smem_bytes = int(variants[0].get("static_smem_bytes", 0))
  kd.regs_per_thread = int(variants[0].get("regs_per_thread", 0))
  kd.elem_bytes = elem_bytes
  kd.persistent_mode = persistent_mode
  kd.split_k_enabled = 1 if split_k_enabled else 0
  kd.split_k_out_buf = 0 if split_k_enabled else -1
  kd.n_variants = len(variants)
  for i, v in enumerate(variants):
    kd.var_fn[i] = 0x1000 + i * 0x10
    kd.var_bm[i] = int(v["bm"])
    kd.var_bn[i] = int(v["bn"])
    kd.var_bk[i] = int(v.get("bk", 16))
    kd.var_threads[i] = int(v["threads"])
    kd.var_smem[i] = int(v.get("dynamic_smem_bytes", 0))
    kd.var_static_smem[i] = int(v.get("static_smem_bytes", 0))
    kd.var_regs_per_thread[i] = int(v.get("regs_per_thread", 0))

  out_fn = ctypes.c_void_p(0)
  out_blk = ctypes.c_int32(0)
  out_smem = ctypes.c_int32(0)
  out_grid = ctypes.c_int64(0)
  out_sk = ctypes.c_int64(0)
  out_lf = ctypes.c_int32(0)
  out_vi = ctypes.c_int32(-1)
  out_ctas = ctypes.c_int32(0)
  out_uwc = ctypes.c_int32(0)

  exact_bytes = batch * m_dim * n_dim * 4
  rt.lib.parakeet_cu_select_tiled_variant_eval(
    ctypes.byref(kd),
    sm_count,
    l2_bytes,
    smem_per_sm,
    regs_per_sm,
    max_threads_per_sm,
    batch,
    m_dim,
    n_dim,
    k_dim,
    exact_bytes,
    2,
    1 if has_lockfree_reduce else 0,
    ctypes.byref(out_fn),
    ctypes.byref(out_blk),
    ctypes.byref(out_smem),
    ctypes.byref(out_grid),
    ctypes.byref(out_sk),
    ctypes.byref(out_lf),
    ctypes.byref(out_vi),
    ctypes.byref(out_ctas),
    ctypes.byref(out_uwc),
  )
  return (
    int(out_vi.value),
    int(out_grid.value),
    int(out_sk.value),
    bool(out_lf.value),
    int(out_ctas.value),
    bool(out_uwc.value),
  )


def test_occupancy_l2_and_persistent_grid_in_c_and_python_parity():
  # 1. Pure occupancy calculation checks (SMEM-limited, register-limited, thread-limited, CC-derived limits)
  assert compute_ctas_per_sm_py(256, 98304, 120, smem_per_sm=166912) == 1  # SMEM limits 163K / 96K = 1
  assert compute_ctas_per_sm_py(128, 49152, 80, smem_per_sm=166912) == 3  # SMEM limits 163K / 48K = 3
  assert compute_ctas_per_sm_py(256, 16384, 240, smem_per_sm=166912) == 1  # Regs limit 65536 / (240*256) = 1
  assert compute_ctas_per_sm_py(512, 8192, 32, smem_per_sm=166912, max_threads_per_sm=1536) == 3  # Threads 1536 / 512

  sm75 = TargetProfile(kind="cuda", name="T4", num_compute_units=40, shared_mem_bytes=65536, compute_capability=(7, 5))
  sm86 = TargetProfile(
    kind="cuda", name="RTX3090", num_compute_units=82, shared_mem_bytes=102400, compute_capability=(8, 6)
  )
  sm89 = TargetProfile(
    kind="cuda", name="L40S", num_compute_units=142, shared_mem_bytes=102400, compute_capability=(8, 9)
  )
  sm80 = TargetProfile(
    kind="cuda", name="A100", num_compute_units=108, shared_mem_bytes=166912, compute_capability=(8, 0)
  )
  sm90 = TargetProfile(
    kind="cuda", name="H100", num_compute_units=132, shared_mem_bytes=232448, compute_capability=(9, 0)
  )
  sm100 = TargetProfile(
    kind="cuda", name="B200", num_compute_units=148, shared_mem_bytes=232448, compute_capability=(10, 0)
  )
  assert cuda_sm_occupancy_limits(sm75) == (65536, 1024)
  assert cuda_sm_occupancy_limits(sm86) == (65536, 1536)
  assert cuda_sm_occupancy_limits(sm89) == (65536, 1536)
  assert cuda_sm_occupancy_limits(sm80) == (65536, 2048)
  assert cuda_sm_occupancy_limits(sm90) == (65536, 2048)
  assert cuda_sm_occupancy_limits(sm100) == (65536, 2048)
  # 256-thread low-SMEM low-reg kernel: SM75 caps at 1024/256=4, SM86 caps at 1536/256=6, SM80 caps at 2048/256=8.
  assert compute_ctas_per_sm_py(256, 4096, 32, profile=sm75) == 4
  assert compute_ctas_per_sm_py(256, 4096, 32, profile=sm86) == 6
  assert compute_ctas_per_sm_py(256, 4096, 32, profile=sm80) == 8

  try:
    rt = cuda_rt.NativeCudaRuntime(init_driver=False)
  except Exception as exc:  # noqa: BLE001
    pytest.skip(f"native cuda_rt unavailable: {exc}")

  # Verify C parakeet_cu_kdesc and Python ParakeetCuKDesc match 1-to-1 in ABI layout size.
  assert ctypes.sizeof(cuda_rt.ParakeetCuKDesc) == int(rt.lib.parakeet_cu_kdesc_sizeof())

  wmma_variants = [
    {"bm": 128, "bn": 128, "bk": 32, "threads": 256, "dynamic_smem_bytes": 98304, "regs_per_thread": 112},
    {"bm": 128, "bn": 64, "bk": 32, "threads": 128, "dynamic_smem_bytes": 73728, "regs_per_thread": 112},
    {"bm": 64, "bn": 128, "bk": 32, "threads": 128, "dynamic_smem_bytes": 73728, "regs_per_thread": 112},
    {"bm": 64, "bn": 64, "bk": 32, "threads": 128, "dynamic_smem_bytes": 49152, "regs_per_thread": 80},
    {"bm": 32, "bn": 64, "bk": 32, "threads": 128, "dynamic_smem_bytes": 36864, "regs_per_thread": 64},
  ]

  # 2. Bit-for-bit parity between C parakeet_select_tiled_variant and Python select_tiled_variant_py
  cases = [
    # (sm_count, l2_bytes, smem_per_sm, batch, M, N, K, sk_en, lf_en, pmode)
    (108, 40 << 20, 166912, 1, 2048, 2048, 2048, True, True, 0),
    (108, 40 << 20, 166912, 1, 2048, 2048, 2048, True, True, 1),
    (108, 40 << 20, 166912, 1, 128, 128, 64, True, True, 1),
    (108, 40 << 20, 166912, 1, 512, 512, 8192, True, True, 1),
    (108, 40 << 20, 166912, 4, 512, 512, 128, False, False, 1),
    (40, 4 << 20, 65536, 1, 1024, 1024, 512, True, True, 1),
    (4, 4 << 20, 166912, 1, 512, 512, 64, True, True, 1),
    (4, 4 << 20, 166912, 1, 128, 64, 512, True, True, 1),
    (132, 50 << 20, 232448, 1, 4096, 4096, 1024, False, False, 2),
  ]
  for sm, l2, smem, b, m, n, k, sk_en, lf_en, pmode in cases:
    c_res = _eval_c_selector(
      rt,
      wmma_variants,
      sm_count=sm,
      l2_bytes=l2,
      smem_per_sm=smem,
      batch=b,
      m_dim=m,
      n_dim=n,
      k_dim=k,
      split_k_enabled=sk_en,
      has_lockfree_reduce=lf_en,
      persistent_mode=pmode,
    )
    py_res = select_tiled_variant_py(
      wmma_variants,
      sm_count=sm,
      batch=b,
      m_dim=m,
      n_dim=n,
      k_dim=k,
      sk_buf_ok=sk_en,
      lf_buf_ok=lf_en,
      l2_bytes=l2,
      smem_per_sm=smem,
      persistent_mode=pmode,
    )
    assert c_res == py_res, f"C vs Python mismatch for case {(sm, l2, smem, b, m, n, k, pmode)}: {c_res} != {py_res}"

  # 3. Verify persistent grid sizing: min(base, sm_count * ctas_per_sm) when sk == 1
  vi_lg, grid_lg, sk_lg, _, ctas_lg, uwc_lg = _eval_c_selector(
    rt,
    wmma_variants,
    sm_count=108,
    l2_bytes=40 << 20,
    smem_per_sm=166912,
    batch=1,
    m_dim=4096,
    n_dim=4096,
    k_dim=1024,
    split_k_enabled=True,
    has_lockfree_reduce=True,
    persistent_mode=1,
  )
  assert sk_lg == 1 and uwc_lg is False
  assert grid_lg == 108 * ctas_lg  # capped to resident persistent CTA count

  # Small shape: base < sm_count * ctas_per_sm -> grid == base (no wasted empty CTAs)
  vi_sm, grid_sm, sk_sm, _, ctas_sm, _ = _eval_c_selector(
    rt,
    wmma_variants,
    sm_count=108,
    l2_bytes=40 << 20,
    smem_per_sm=166912,
    batch=1,
    m_dim=128,
    n_dim=128,
    k_dim=64,
    split_k_enabled=True,
    has_lockfree_reduce=True,
    persistent_mode=1,
  )
  v_sm = wmma_variants[vi_sm]
  expected_base_sm = ((128 + v_sm["bm"] - 1) // v_sm["bm"]) * ((128 + v_sm["bn"] - 1) // v_sm["bn"])
  assert sk_sm == 1
  assert grid_sm == expected_base_sm < 108 * ctas_sm

  # Split-K shape: base < sm_count * 2, K >= 256 -> Split-K remains active even when persistent_mode == 1
  vi_sk, grid_sk, sk_sk, lf_sk, _, _ = _eval_c_selector(
    rt,
    wmma_variants,
    sm_count=108,
    l2_bytes=40 << 20,
    smem_per_sm=166912,
    batch=1,
    m_dim=512,
    n_dim=512,
    k_dim=8192,
    split_k_enabled=True,
    has_lockfree_reduce=True,
    persistent_mode=1,
  )
  assert sk_sk > 1 and lf_sk is True
  v_sk = wmma_variants[vi_sk]
  base_sk = ((512 + v_sk["bm"] - 1) // v_sk["bm"]) * ((512 + v_sk["bn"] - 1) // v_sk["bn"])
  assert grid_sk == base_sk * sk_sk

  # 4. Verify L2 working-set fit factor distinguishes large L2 vs tiny L2
  l2_variants = [
    {"bm": 128, "bn": 128, "bk": 64, "threads": 256, "dynamic_smem_bytes": 98304, "regs_per_thread": 112},
    {"bm": 64, "bn": 64, "bk": 16, "threads": 128, "dynamic_smem_bytes": 98304, "regs_per_thread": 112},
  ]
  # Huge 40 MiB L2: both fit comfortably -> 128x128x64 wins on higher reuse + BK>=32 bonus
  vi_big_l2, *_ = _eval_c_selector(
    rt, l2_variants, sm_count=64, l2_bytes=40 << 20, smem_per_sm=166912, batch=1, m_dim=1024, n_dim=1024, k_dim=1024
  )
  assert vi_big_l2 == 0
  # Tiny 512 KiB L2: 128x128x64 concurrent wave is 64 * 256 * 64 * 4 = 4 MiB (8x L2 spill!),
  # while 64x64x16 is 64 * 128 * 16 * 4 = 512 KiB (fits L2!) -> 64x64x16 wins!
  vi_small_l2, *_ = _eval_c_selector(
    rt, l2_variants, sm_count=64, l2_bytes=512 * 1024, smem_per_sm=166912, batch=1, m_dim=1024, n_dim=1024, k_dim=1024
  )
  assert vi_small_l2 == 1


# ---------------------------------------------------------------------------
# 4. Native cuda_rt CUDA Graph capture/replay with DynamicAtomicPersistent memset
# ---------------------------------------------------------------------------


def test_native_cuda_rt_dynamic_atomic_graph_capture_and_replay():
  """Verify persistent_mode == 2 resets work_counter via graph-captured memset before
  every kernel launch, enforces RAW/WAR/WAW DAG edges, and replays with zero param updates."""
  try:
    rt = cuda_rt.NativeCudaRuntime(init_driver=False)
  except Exception as exc:  # noqa: BLE001
    pytest.skip(f"native cuda_rt unavailable: {exc}")

  lib = rt.lib
  dispatch = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(
    rt.dispatch_address
  )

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
      ("inp", ctypes.c_void_p),
      ("out", ctypes.c_void_p),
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

  events: list[tuple] = []
  graph_nodes: list[tuple] = []
  graph_launches = [0]
  next_dptr = [0x4000_0000]
  next_node = [100]
  freed_ptrs: list[int] = []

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
  G_EXEC_DEST_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_LAUNCH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
  G_SET_K_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(KernelNodeParams))
  G_SET_M_T = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(MemsetNodeParams), ctypes.c_void_p
  )

  def _launch(fn, gx, gy, gz, bx, by, bz, smem, stream, kparams, extra):
    ktotal = ctypes.c_int64.from_address(kparams[0]).value
    kcsize = ctypes.c_int64.from_address(kparams[1]).value
    work_ctr = ctypes.c_uint64.from_address(kparams[7]).value
    events.append(("launch", int(fn or 0), int(gx), int(bx), int(ktotal), int(kcsize), int(work_ctr)))
    return 0

  def _alloc(out_p, nb):
    ptr = next_dptr[0]
    next_dptr[0] += ((int(nb) + 0xFFFF) // 0x10000) * 0x10000 + 0x10000
    out_p[0] = ptr
    return 0

  def _free(p):
    freed_ptrs.append(int(p))
    return 0

  def _memset(dst, val, nb, stream):
    events.append(("memset", int(dst), int(nb)))
    return 0

  def _g_create(out_g, flags):
    out_g[0] = 0x9001
    return 0

  def _g_add_k(out_n, g, deps, ndep, kp):
    nid = next_node[0]
    next_node[0] += 1
    out_n[0] = nid
    dep_ids = [int(deps[i] or 0) for i in range(int(ndep))] if deps and ndep > 0 else []
    p = kp.contents
    ktotal = ctypes.c_int64.from_address(p.kernelParams[0]).value
    kcsize = ctypes.c_int64.from_address(p.kernelParams[1]).value
    work_ctr = ctypes.c_uint64.from_address(p.kernelParams[7]).value
    graph_nodes.append(("kernel", nid, dep_ids, int(p.gridDimX), int(ktotal), int(kcsize), int(work_ctr)))
    return 0

  def _g_add_m(out_n, g, deps, ndep, mp, ctx):
    nid = next_node[0]
    next_node[0] += 1
    out_n[0] = nid
    dep_ids = [int(deps[i] or 0) for i in range(int(ndep))] if deps and ndep > 0 else []
    p = mp.contents
    graph_nodes.append(("memset", nid, dep_ids, int(p.dst), int(p.width)))
    return 0

  def _g_inst(out_e, g, flags):
    out_e[0] = 0x9002
    return 0

  def _g_launch(ex, stream):
    graph_launches[0] += 1
    return 0

  drv_cbs = (
    LAUNCH_T(_launch),
    ALLOC_T(_alloc),
    FREE_T(_free),
    MEMSET_T(_memset),
    HTOD_T(lambda d, h, n, s: 0),
    DTOH_T(lambda h, d, n: 0),
    SYNC_T(lambda s: 0),
  )
  g_cbs = (
    G_CREATE_T(_g_create),
    G_DESTROY_T(lambda g: 0),
    G_ADD_K_T(_g_add_k),
    G_ADD_M_T(_g_add_m),
    G_INST_T(_g_inst),
    G_EXEC_DEST_T(lambda e: 0),
    G_LAUNCH_T(_g_launch),
    G_SET_K_T(lambda e, n, kp: 0),
    G_SET_M_T(lambda e, n, mp, ctx: 0),
  )
  fb_cb = FB_T(lambda k, c, t, nc: 0)
  _KEEP_CALLBACKS.append((drv_cbs, g_cbs, fb_cb))

  assert lib.parakeet_cu_init_custom(*[ctypes.cast(c, ctypes.c_void_p) for c in drv_cbs]) == 0
  assert lib.parakeet_cu_init_graph_custom(*[ctypes.cast(c, ctypes.c_void_p) for c in g_cbs]) == 0

  descs = (cuda_rt.ParakeetCuKDesc * 1)()
  d = descs[0]
  d.cu_fn = 0xFA00
  d.is_tiled = 1
  d.block_threads = 128
  d.bm = 64
  d.bn = 1
  d.dynamic_smem_bytes = 36864
  d.regs_per_thread = 128
  d.elem_bytes = 4
  d.persistent_mode = 2  # dynamic_atomic_persistent
  d.has_work_counter = 1
  d.n_dims = 2
  d.dim_is_var[0] = 1
  d.dim_val[0] = Ctx.m.offset
  d.dim_is_var[1] = 0
  d.dim_val[1] = 1
  d.n_scalars = 1
  d.scalar_offsets[0] = Ctx.m.offset
  d.scalar_sizes[0] = 8
  d.n_bufs = 2
  d.buf_offsets[0] = Ctx.inp.offset
  d.buf_offsets[1] = Ctx.out.offset
  d.buf_written[1] = 1

  # 4096 rows / 64 = 64 tiles; on 4 SMs with 4 CTAs/SM -> persistent grid = 16 CTAs!
  in_ptr1, out_ptr1 = 0x5000_0000, 0x5100_0000
  in_ptr2, out_ptr2 = 0x5200_0000, 0x5300_0000
  b_in1 = Buf(0x1111_0000, 4096 * 4, 1, 0)
  b_out1 = Buf(0x1112_0000, 4096 * 4, 1, 2)
  b_in2 = Buf(0x1113_0000, 4096 * 4, 1, 0)
  b_out2 = Buf(0x1114_0000, 4096 * 4, 1, 2)
  ctx1 = Ctx(4096, ctypes.addressof(b_in1), ctypes.addressof(b_out1))
  ctx2 = Ctx(4096, ctypes.addressof(b_in2), ctypes.addressof(b_out2))

  call_key = 0x7300_0000_0000_0001
  pin_fields = (ctypes.c_uint64 * 12)(
    0x1111_0000,
    in_ptr1,
    4096 * 4,
    0x1112_0000,
    out_ptr1,
    4096 * 4,
    0x1113_0000,
    in_ptr2,
    4096 * 4,
    0x1114_0000,
    out_ptr2,
    4096 * 4,
  )
  pin_dirty = b"\x00\x00\x00\x00"

  def run_step():
    lib.parakeet_cu_begin_call_fast(
      0x1,
      4,
      ctypes.cast(fb_cb, ctypes.c_void_p),
      ctypes.addressof(descs),
      1,
      0x100,
      0x200,
      0x300,
      0x400,
      16,
      call_key,
      1,
      0,
      0,
      pin_fields,
      pin_dirty,
      4,
    )
    lib.parakeet_cu_set_hw_profile(4 << 20, 166912, 65536, 2048)
    assert dispatch(0, ctypes.byref(ctx1), 4096, 1) == 0
    assert dispatch(0, ctypes.byref(ctx2), 4096, 1) == 0
    out_d = (ctypes.c_int32 * 4)()
    out_i = (ctypes.c_int32 * 4)()
    stats = (ctypes.c_int64 * 16)()
    n_err = ctypes.c_int32(0)
    err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call_fast(out_d, out_i, 4, stats, ctypes.byref(n_err), err_k)
    return tuple(int(stats[i]) for i in range(16))

  # Step 1: eager recording of arena plan -> memset(4B) + launch(grid=16) twice,
  # passing work_counter_dptr cleanly in dedicated trailing slot kparams[7] without overloading total/csize.
  events.clear()
  st1 = run_step()
  assert st1[0] == 2  # 2 kernel launches
  assert len(events) == 4
  assert events[0][0] == "memset" and events[0][2] == 4
  work_ctr_ptr = events[0][1]
  assert work_ctr_ptr != 0
  assert events[1] == ("launch", 0xFA00, 16, 128, 4096, 1, work_ctr_ptr)
  assert events[2] == ("memset", work_ctr_ptr, 4)
  assert events[3] == ("launch", 0xFA00, 16, 128, 4096, 1, work_ctr_ptr)

  # Step 2: CUDA Graph capture -> 4 graph nodes with exact Memset1 -> Kernel1 -> Memset2 -> Kernel2 edges!
  graph_nodes.clear()
  st2 = run_step()
  assert st2[8] == 1  # graph_launches == 1
  assert len(graph_nodes) == 4
  m1, k1, m2, k2 = graph_nodes
  assert m1[0] == "memset" and m1[3] == work_ctr_ptr and m1[4] == 4
  assert k1[0] == "kernel" and k1[3] == 16 and k1[4] == 4096 and k1[5] == 1 and k1[6] == work_ctr_ptr
  assert m1[1] in k1[2], "Kernel 1 must depend on Memset 1 of work_counter_dptr"
  assert m2[0] == "memset" and m2[3] == work_ctr_ptr and m2[4] == 4
  assert k1[1] in m2[2], "Memset 2 must depend on Kernel 1 via aux_rw_dptr WAR/WAW edge"
  assert k2[0] == "kernel" and k2[3] == 16 and k2[4] == 4096 and k2[5] == 1 and k2[6] == work_ctr_ptr
  assert m2[1] in k2[2], "Kernel 2 must depend on Memset 2 of work_counter_dptr"

  # Step 3: CUDA Graph steady-state replay -> 0 param updates, 1 graph launch!
  st3 = run_step()
  assert st3[8] == 1  # graph_launches == 1
  assert st3[9] == 0  # graph_param_updates == 0
  assert graph_launches[0] == 2

  # Release cached pool state -> frees work_counter_dptr cleanly
  freed = lib.parakeet_cu_release_cached(0)
  assert freed >= 256
  assert work_ctr_ptr in freed_ptrs


def test_native_cuda_rt_work_counter_multistream_and_graph_abort_before_alloc():
  """Verify work_counter_dptr is isolated per-stream on parakeet_cu_rt (zero multi-stream race),
  aborts active CUDA graph capture before any lazy cuMemAlloc, and frees on stream destroy."""
  try:
    rt = cuda_rt.NativeCudaRuntime(init_driver=False)
  except Exception as exc:  # noqa: BLE001
    pytest.skip(f"native cuda_rt unavailable: {exc}")

  lib = rt.lib
  dispatch = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)(
    rt.dispatch_address
  )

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
      ("inp", ctypes.c_void_p),
      ("out", ctypes.c_void_p),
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

  trace: list[tuple] = []
  next_dptr = [0x6000_0000]
  next_node = [500]
  next_stream = [0x8800]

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
  G_EXEC_DEST_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  G_LAUNCH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
  G_SET_K_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(KernelNodeParams))
  G_SET_M_T = ctypes.CFUNCTYPE(
    ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(MemsetNodeParams), ctypes.c_void_p
  )

  S_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
  S_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  EV_CREATE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32)
  EV_DESTROY_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  EV_REC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p)
  S_WAIT_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32)
  DTOH_A_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
  HALLOC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint32)
  HFREE_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)

  def _launch(fn, gx, gy, gz, bx, by, bz, smem, stream, kparams, extra):
    fn_i = int(fn or 0)
    wctr = ctypes.c_uint64.from_address(kparams[7]).value if fn_i == 0xFB10 else 0
    trace.append(("launch", int(stream or 0), wctr))
    return 0

  def _alloc(out_p, nb):
    ptr = next_dptr[0]
    next_dptr[0] += 0x10000
    out_p[0] = ptr
    trace.append(("alloc", ptr, int(nb)))
    return 0

  def _free(p):
    trace.append(("free", int(p)))
    return 0

  def _g_create(out_g, flags):
    out_g[0] = 0xA001
    trace.append(("g_create",))
    return 0

  def _g_destroy(g):
    trace.append(("g_destroy",))
    return 0

  def _g_add_k(out_n, g, deps, ndep, kp):
    nid = next_node[0]
    next_node[0] += 1
    out_n[0] = nid
    fn_i = int(kp.contents.func or 0)
    wctr = ctypes.c_uint64.from_address(kp.contents.kernelParams[7]).value if fn_i == 0xFB10 else 0
    trace.append(("g_add_k", nid, wctr))
    return 0

  def _g_add_m(out_n, g, deps, ndep, mp, ctx):
    nid = next_node[0]
    next_node[0] += 1
    out_n[0] = nid
    trace.append(("g_add_m", nid, int(mp.contents.dst)))
    return 0

  def _g_inst(out_e, g, flags):
    out_e[0] = 0xA002
    return 0

  def _g_exec_destroy(e):
    trace.append(("g_exec_destroy",))
    return 0

  def _g_launch(ex, stream):
    trace.append(("g_launch", int(stream or 0)))
    return 0

  def _s_create(out_s, flags):
    s = next_stream[0]
    next_stream[0] += 0x10
    out_s[0] = s
    return 0

  def _s_destroy(s):
    trace.append(("s_destroy", int(s or 0)))
    return 0

  drv_cbs = (
    LAUNCH_T(_launch),
    ALLOC_T(_alloc),
    FREE_T(_free),
    MEMSET_T(lambda d, v, n, s: (trace.append(("memset", int(s or 0), int(d))), 0)[1]),
    HTOD_T(lambda d, h, n, s: 0),
    DTOH_T(lambda h, d, n: 0),
    SYNC_T(lambda s: (trace.append(("sync", int(s or 0))), 0)[1]),
  )
  g_cbs = (
    G_CREATE_T(_g_create),
    G_DESTROY_T(_g_destroy),
    G_ADD_K_T(_g_add_k),
    G_ADD_M_T(_g_add_m),
    G_INST_T(_g_inst),
    G_EXEC_DEST_T(_g_exec_destroy),
    G_LAUNCH_T(_g_launch),
    G_SET_K_T(lambda e, n, kp: 0),
    G_SET_M_T(lambda e, n, mp, ctx: 0),
  )
  ov_cbs = (
    S_CREATE_T(_s_create),
    S_DESTROY_T(_s_destroy),
    SYNC_T(lambda s: (trace.append(("sync", int(s or 0))), 0)[1]),
    EV_CREATE_T(lambda out_e, fl: 0),
    EV_DESTROY_T(lambda e: 0),
    EV_REC_T(lambda e, s: 0),
    S_WAIT_T(lambda s, e, fl: 0),
    HTOD_T(lambda d, h, n, s: 0),
    DTOH_A_T(lambda h, d, n, s: 0),
    HALLOC_T(lambda out_p, n, fl: 0),
    HFREE_T(lambda p: 0),
  )
  fb_cb = FB_T(lambda k, c, t, nc: 0)
  _KEEP_CALLBACKS.append((drv_cbs, g_cbs, ov_cbs, fb_cb))

  assert lib.parakeet_cu_init_custom(*[ctypes.cast(c, ctypes.c_void_p) for c in drv_cbs]) == 0
  assert lib.parakeet_cu_init_graph_custom(*[ctypes.cast(c, ctypes.c_void_p) for c in g_cbs]) == 0
  assert lib.parakeet_cu_init_overlap_custom(*[ctypes.cast(c, ctypes.c_void_p) for c in ov_cbs]) == 0

  descs = (cuda_rt.ParakeetCuKDesc * 2)()
  # Kernel 0: normal static kernel (starts graph recording on Step 2)
  d0 = descs[0]
  d0.cu_fn = 0xFB00
  d0.is_tiled = 1
  d0.block_threads = 128
  d0.bm = 64
  d0.bn = 1
  d0.elem_bytes = 4
  d0.persistent_mode = 0
  d0.n_dims = 2
  d0.dim_is_var[0] = 1
  d0.dim_val[0] = Ctx.m.offset
  d0.dim_is_var[1] = 0
  d0.dim_val[1] = 1
  d0.n_scalars = 1
  d0.scalar_offsets[0] = Ctx.m.offset
  d0.scalar_sizes[0] = 8
  d0.n_bufs = 2
  d0.buf_offsets[0] = Ctx.inp.offset
  d0.buf_offsets[1] = Ctx.out.offset
  d0.buf_written[1] = 1

  # Kernel 1: dynamic atomic persistent kernel
  d1 = descs[1]
  d1.cu_fn = 0xFB10
  d1.is_tiled = 1
  d1.block_threads = 128
  d1.bm = 64
  d1.bn = 1
  d1.dynamic_smem_bytes = 36864
  d1.regs_per_thread = 128
  d1.elem_bytes = 4
  d1.persistent_mode = 2
  d1.has_work_counter = 1
  d1.n_dims = 2
  d1.dim_is_var[0] = 1
  d1.dim_val[0] = Ctx.m.offset
  d1.dim_is_var[1] = 0
  d1.dim_val[1] = 1
  d1.n_scalars = 1
  d1.scalar_offsets[0] = Ctx.m.offset
  d1.scalar_sizes[0] = 8
  d1.n_bufs = 2
  d1.buf_offsets[0] = Ctx.inp.offset
  d1.buf_offsets[1] = Ctx.out.offset
  d1.buf_written[1] = 1

  b_in = Buf(0x2111_0000, 4096 * 4, 1, 0)
  b_out = Buf(0x2112_0000, 4096 * 4, 1, 2)
  ctx = Ctx(4096, ctypes.addressof(b_in), ctypes.addressof(b_out))
  pin_fields = (ctypes.c_uint64 * 6)(0x2111_0000, 0x7000_0000, 4096 * 4, 0x2112_0000, 0x7100_0000, 4096 * 4)
  pin_dirty = b"\x00\x00"

  s1 = rt.stream_create()
  s2 = rt.stream_create()

  def run_one(stream_h: int, call_key: int, run_k1: bool = True):
    rt.set_compute_stream(stream_h)
    lib.parakeet_cu_begin_call_fast(
      s1,
      4,
      ctypes.cast(fb_cb, ctypes.c_void_p),
      ctypes.addressof(descs),
      2,
      0x100,
      0x200,
      0x300,
      0x400,
      16,
      call_key,
      1,
      0,
      0,
      pin_fields,
      pin_dirty,
      2,
    )
    lib.parakeet_cu_set_hw_profile(4 << 20, 166912, 65536, 2048)
    assert dispatch(0, ctypes.byref(ctx), 4096, 1) == 0
    if run_k1:
      assert dispatch(1, ctypes.byref(ctx), 4096, 1) == 0
    out_d = (ctypes.c_int32 * 2)()
    out_i = (ctypes.c_int32 * 2)()
    stats = (ctypes.c_int64 * 16)()
    n_err = ctypes.c_int32(0)
    err_k = (ctypes.c_int32 * 16)()
    lib.parakeet_cu_end_call_fast(out_d, out_i, 2, stats, ctypes.byref(n_err), err_k)
    return tuple(int(stats[i]) for i in range(16))

  # 1. Multi-stream isolation: stream s1 and stream s2 receive DISTINCT work_counter_dptrs!
  trace.clear()
  run_one(s1, 0x7300_1001)
  wctr_s1 = next(ev[2] for ev in trace if ev[0] == "launch" and ev[1] == s1 and ev[2] != 0)
  trace.clear()
  run_one(s2, 0x7300_1002)
  wctr_s2 = next(ev[2] for ev in trace if ev[0] == "launch" and ev[1] == s2 and ev[2] != 0)
  assert wctr_s1 != wctr_s2

  # Destroying s2 must free s2's work counter while keeping s1's counter intact.
  trace.clear()
  rt.stream_destroy(s2)
  assert ("free", wctr_s2) in trace
  assert ("free", wctr_s1) not in trace

  # 2. Cold lazy work_counter alloc during active CUDA graph recording (gmode == 1) must
  #    abort graph capture BEFORE calling cuMemAlloc, and retry capture cleanly on the next call.
  s3 = rt.stream_create()
  ck_abort = 0x7300_2001
  # Step 1 runs only kernel 0 so s3 has no work counter yet, while arena_plan learns -> gplan becomes ready=1.
  run_one(s3, ck_abort, run_k1=False)
  trace.clear()
  # Step 2 starts graph recording on kernel 0 (g_create), then hits cold work_counter miss on kernel 1 ->
  # MUST abort graph (g_destroy) BEFORE alloc!
  st_abort = run_one(s3, ck_abort, run_k1=True)
  assert st_abort[8] == 0  # graph aborted, did not submit half-recorded graph
  destroy_idx = next(i for i, ev in enumerate(trace) if ev[0] == "g_destroy")
  alloc_idx = next(i for i, ev in enumerate(trace) if ev[0] == "alloc")
  assert destroy_idx < alloc_idx, f"expected g_destroy before lazy cuMemAlloc, got {trace}"

  # Step 3 on s3 now has work counter pre-allocated -> captures cleanly with zero cuMemAlloc!
  trace.clear()
  st_cap = run_one(s3, ck_abort, run_k1=True)
  assert st_cap[8] == 1  # graph_launches == 1
  assert not any(ev[0] == "alloc" for ev in trace)

  rt.set_compute_stream(0)
  rt.stream_destroy(s3)
  lib.parakeet_cu_release_cached(0)


def test_cupy_driver_bare_stub_compile_module_without_profile():
  """Regression test for CI failure: CuPyDriver.compile_module must work on a bare
  object.__new__(CuPyDriver) stub with no .profile attribute, and honor explicit profile=."""
  import threading
  import types

  from parakeet.backends import cuda as cuda_mod
  from parakeet.backends.device import KernelPlan

  def _src(tag: int) -> str:
    return (
      cuda_mod.PRELUDE + f'\nextern "C" __global__ void parakeet_kernel(long long n) {{ int v = {tag}; (void)v; }}\n'
    )

  def _make_plan():
    variants = [
      {"bm": 128, "bn": 128, "bk": 16, "threads": 256, "dynamic_smem_bytes": 0, "source": _src(1), "compiled": None},
      {"bm": 64, "bn": 64, "bk": 32, "threads": 256, "dynamic_smem_bytes": 0, "source": _src(2), "compiled": None},
    ]
    return KernelPlan(
      loop=types.SimpleNamespace(kind="map"),
      source=variants[0]["source"],
      scalars=(),
      bufs=(),
      errors=(),
      written=set(),
      extra={"tiled": {"bm": 128, "bn": 128, "bk": 16, "shape": [("v", "m"), ("v", "n")], "variants": variants}},
    )

  class _FakeMod:
    def get_function(self, name: str):
      return ("fn", name)

  drv = object.__new__(CuPyDriver)
  drv._compiled_cache = {}
  drv._cache_lock = threading.Lock()
  drv.ptx_compiled_count = 0
  drv.nvcc_compiled_count = 0
  drv.nvrtc_compiled_count = 0
  drv._ptx_arch = "sm_80"
  drv._effective_compiler = lambda: "nvrtc"
  drv._compile_nvrtc_binary = lambda code, approx_math=False: code.encode()
  drv._load_binary_module = lambda b: _FakeMod()
  drv.cp = types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(getDevice=lambda: 0)))

  # 1. No self.profile and no profile= kwarg -> must succeed cleanly.
  p1 = _make_plan()
  drv.compile_module([p1], defer_variants=True, shape_hints={"m": 64, "n": 64}, sm_count=108)
  assert p1.extra["tiled"]["variants"][1]["compiled"] is not None

  # 2. Explicit profile= kwarg overrides missing self.profile.
  p2 = _make_plan()
  sm75 = TargetProfile(
    kind="cuda", name="T4", num_compute_units=40, l2_bytes=4 << 20, shared_mem_bytes=65536, compute_capability=(7, 5)
  )
  drv.compile_module([p2], defer_variants=True, shape_hints={"m": 64, "n": 64}, sm_count=40, profile=sm75)
  assert p2.extra["tiled"]["variants"][1]["compiled"] is not None


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
def test_monoid_lse_and_cce_bwd_report_realistic_occupancy_metadata(monkeypatch):
  """Verify monoid_lse and cce_bwd (both SIMT and WMMA) populate non-zero static_smem_bytes
  and regs_per_thread so occupancy calculation never overestimates 16 CTAs/SM."""
  import parakeet as par

  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  def cce_loss(h, w, tgt):
    logits = h @ w
    m = np.max(logits, axis=-1, keepdims=True)
    lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=-1))
    picked = logits[np.arange(h.shape[0]), tgt]
    return np.mean(lse - picked)

  @par.jit
  def cce_vg(h, w, tgt):
    return par.value_and_grad(cce_loss, wrt=(0, 1))(h, w, tgt)

  rng = np.random.default_rng(7301)
  h = (rng.standard_normal((192, 64)) * 0.25).astype(np.float32)
  w = (rng.standard_normal((64, 160)) * 0.25).astype(np.float32)
  tgt = rng.integers(0, 160, size=(192,), dtype=np.int64)

  a100 = TargetProfile(
    kind="cuda",
    name="A100",
    num_compute_units=108,
    l2_bytes=40 << 20,
    shared_mem_bytes=166912,
    compute_capability=(8, 0),
  )

  for tc in (False, True):
    with par.options(backend="cuda", tensor_cores=tc, blas=False, device_threshold=1, device_fallback="error"):
      spec = cce_vg.specialize(h, w, tgt)
    kinds_seen: set[str] = set()
    for k in spec.module.kernels:
      mt = k.loop.monoidal_tile
      if mt is None or mt.kind not in ("monoid_lse", "cce_bwd"):
        continue
      kinds_seen.add(mt.kind)
      tmeta = k.device.extra["tiled"]
      smem = int(tmeta.get("dynamic_smem_bytes", 0)) + int(tmeta.get("static_smem_bytes", 0))
      regs = int(tmeta.get("regs_per_thread", 0))
      thr = int(tmeta["threads"])
      assert int(tmeta.get("static_smem_bytes", 0)) > 0, f"{mt.kind} (tc={tc}) missing static_smem_bytes"
      assert regs > 0, f"{mt.kind} (tc={tc}) missing regs_per_thread"
      ctas = compute_ctas_per_sm_py(thr, smem, regs, profile=a100)
      assert 1 <= ctas < 16, f"{mt.kind} (tc={tc}) overestimated occupancy: {ctas} CTAs/SM"
    assert kinds_seen == {"monoid_lse", "cce_bwd"}, f"expected monoid_lse & cce_bwd for tc={tc}, got {kinds_seen}"


# ---------------------------------------------------------------------------
# 5. PARAKEET_CUDA_SIMULATE=1 end-to-end parity tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulation requires POSIX")
def test_cuda_sim_static_persistent_and_dynamic_atomic_parity(tmp_path):
  """End-to-end CUDA simulator parity for StaticPersistent SharedTilePlan
  (GEMM, custom semirings, batched, odd, small, multi-wave, Split-K) and
  DynamicAtomicPersistent MonoidalTilePlan (causal & band-masked FlashAttention
  across multiple consecutive calls)."""
  script = tmp_path / "sim_persistent_730.py"
  script.write_text(
    """
import numpy as np
import parakeet as par
from parakeet.backends.cuda import CudaDevice

@par.jit
def mm_2d(a, b):
  return a @ b

@par.jit
def mm_batched(a, b):
  return a @ b

@par.jit
def mm_fused_epilogue(a, b, bias):
  return np.tanh(a @ b + bias)

@par.jit
def tropical_min_plus(a, b):
  return np.min(a[:, :, None] + b[None, :, :], axis=1)

@par.jit
def causal_attn_fwd(q, k, v):
  t = q.shape[2]
  d = q.shape[3]
  scale = np.float32(d ** -0.5)
  scores = np.einsum("bhtd,bhsd->bhts", q, k) * scale
  i_idx = np.arange(t)[:, None]
  j_idx = np.arange(t)[None, :]
  masked = np.where(j_idx <= i_idx, scores, np.float32(-1e9))
  m = np.max(masked, axis=-1, keepdims=True)
  e = np.exp(masked - m)
  w = e / np.sum(e, axis=-1, keepdims=True)
  return np.einsum("bhts,bhsd->bhtd", w, v)

def _causal_loss(q, k, v):
  return np.sum(causal_attn_fwd(q, k, v) ** 2)

@par.jit
def causal_attn_vg(q, k, v):
  return par.value_and_grad(_causal_loss, wrt=(0, 1, 2))(q, k, v)

@par.jit
def band_masked_attn_fwd(q, k, v, mask):
  d = q.shape[3]
  scale = np.float32(d ** -0.5)
  scores = np.einsum("bhtd,bhsd->bhts", q, k) * scale
  masked = np.where(mask[None, None, :, :], scores, np.float32(-1e9))
  m = np.max(masked, axis=-1, keepdims=True)
  e = np.exp(masked - m)
  w = e / np.sum(e, axis=-1, keepdims=True)
  return np.einsum("bhts,bhsd->bhtd", w, v)

def ref_attn(q, k, v, mask):
  d = q.shape[-1]
  s = np.einsum("bhtd,bhsd->bhts", q, k) * np.float32(d ** -0.5)
  s = np.where(mask[None, None, :, :], s, np.float32(-1e9))
  m = np.max(s, axis=-1, keepdims=True)
  e = np.exp(s - m)
  return np.einsum("bhts,bhsd->bhtd", e / np.sum(e, axis=-1, keepdims=True), v)

rng = np.random.default_rng(7300)

# ---- A. StaticPersistent SIMT contractions (tensor_cores=False, blas=False) ----
with par.options(backend="cuda", tensor_cores=False, blas=False, device_threshold=1, device_fallback="error"):
  dev = CudaDevice.get()
  sp0 = dev.static_persistent_launches

  # Small shape (num_tiles < sm_count), odd shape, and large multi-wave shape (num_tiles > sm_count * ctas_per_sm)
  for M, N, K in [(48, 48, 32), (197, 163, 35), (320, 320, 48)]:
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((K, N)).astype(np.float32)
    got = np.asarray(mm_2d(A, B))
    np.testing.assert_allclose(got, A @ B, rtol=1e-4, atol=2e-4, err_msg=f"SIMT persistent GEMM ({M},{N},{K})")

  # Batched 3D multi-wave contraction
  A3 = rng.standard_normal((3, 131, 37)).astype(np.float32)
  B3 = rng.standard_normal((3, 37, 149)).astype(np.float32)
  np.testing.assert_allclose(np.asarray(mm_batched(A3, B3)), A3 @ B3, rtol=1e-4, atol=2e-4)

  # Fused epilogue multi-wave
  Ae = rng.standard_normal((195, 41)).astype(np.float32)
  Be = rng.standard_normal((41, 203)).astype(np.float32)
  bias = rng.standard_normal((1, 203)).astype(np.float32)
  np.testing.assert_allclose(np.asarray(mm_fused_epilogue(Ae, Be, bias)), np.tanh(Ae @ Be + bias), rtol=1e-4, atol=2e-4)

  # Custom semiring (tropical min_plus) multi-wave — proves zero operator hard-wiring!
  At = rng.standard_normal((197, 29)).astype(np.float32)
  Bt = rng.standard_normal((29, 211)).astype(np.float32)
  ref_mp = np.min(At[:, :, None] + Bt[None, :, :], axis=1)
  np.testing.assert_allclose(np.asarray(tropical_min_plus(At, Bt)), ref_mp, rtol=1e-5, atol=1e-5)

  assert dev.static_persistent_launches > sp0, "expected StaticPersistent SIMT launches"
  spec_mp = tropical_min_plus.specialize(At, Bt)
  assert any(
    k.device is not None
    and k.device.extra.get("tiled", {}).get("persistent_mode") == 1
    and "parakeet_num_tiles" in k.device.source
    for k in spec_mp.module.kernels
    if k.loop.shared_tile is not None
  )

  # DynamicAtomicPersistent SIMT causal FlashAttention (multiple consecutive calls -> verifies counter reset!)
  da_simt0 = dev.dynamic_atomic_launches
  B_a, H_a, T_a, D_a = 2, 2, 128, 32
  cmask_s = np.arange(T_a)[None, :] <= np.arange(T_a)[:, None]
  for call_i in range(3):
    q = (rng.standard_normal((B_a, H_a, T_a, D_a)) * 0.25).astype(np.float32)
    k = (rng.standard_normal((B_a, H_a, T_a, D_a)) * 0.25).astype(np.float32)
    v = (rng.standard_normal((B_a, H_a, T_a, D_a)) * 0.25).astype(np.float32)
    got_a = np.asarray(causal_attn_fwd(q, k, v))
    np.testing.assert_allclose(got_a, ref_attn(q, k, v, cmask_s), rtol=1e-4, atol=2e-4, err_msg=f"SIMT causal call {call_i}")
  assert dev.dynamic_atomic_launches >= da_simt0 + 3
  spec_fa_simt = causal_attn_fwd.specialize(q, k, v)
  assert any(
    k_.device is not None
    and k_.device.extra.get("tiled", {}).get("persistent_mode") == 2
    and "parakeet_dyn_tile" in k_.device.source
    and "atomicAdd(parakeet_work_ctr, 1u)" in k_.device.source
    for k_ in spec_fa_simt.module.kernels
    if k_.loop.monoidal_tile is not None
  )

# ---- B. StaticPersistent WMMA + Split-K + DynamicAtomicPersistent FlashAttention (tensor_cores=True) ----
with par.options(backend="cuda", tensor_cores=True, blas=False, device_threshold=1, device_fallback="error"):
  dev = CudaDevice.get()
  sp_w0 = dev.static_persistent_launches

  # Multi-wave WMMA GEMM (512x512 -> 64 tiles of 64x64 or 16 tiles of 128x128 > 4 SMs)
  for M, N, K in [(64, 64, 32), (320, 320, 64), (197, 163, 67)]:
    Aw = rng.standard_normal((M, K)).astype(np.float32)
    Bw = rng.standard_normal((K, N)).astype(np.float32)
    np.testing.assert_allclose(np.asarray(mm_2d(Aw, Bw)), Aw @ Bw, rtol=1e-2, atol=5e-2, err_msg=f"WMMA persistent ({M},{N},{K})")
  assert dev.static_persistent_launches > sp_w0

  # Lock-free Split-K remains unaffected on high-K low-tile shapes
  Ask = rng.standard_normal((128, 512)).astype(np.float32)
  Bsk = rng.standard_normal((512, 64)).astype(np.float32)
  lf0 = dev.splitk_lockfree_launches
  np.testing.assert_allclose(np.asarray(mm_2d(Ask, Bsk)), Ask @ Bsk, rtol=1e-2, atol=5e-2)
  assert dev.splitk_lockfree_launches > lf0

  # DynamicAtomicPersistent matrix-unit causal FlashAttention (multi-wave: 2*4*256/64 = 32 tiles > 16 resident CTAs!)
  # Run 3 consecutive calls with fresh random inputs to verify atomic work counter resets every call.
  da0 = dev.dynamic_atomic_launches
  B_m, H_m, T_m, D_m = 2, 4, 256, 64
  cmask = np.arange(T_m)[None, :] <= np.arange(T_m)[:, None]
  for call_i in range(3):
    q = (rng.standard_normal((B_m, H_m, T_m, D_m)) * 0.25).astype(np.float32)
    k = (rng.standard_normal((B_m, H_m, T_m, D_m)) * 0.25).astype(np.float32)
    v = (rng.standard_normal((B_m, H_m, T_m, D_m)) * 0.25).astype(np.float32)
    got_f = np.asarray(causal_attn_fwd(q, k, v))
    np.testing.assert_allclose(got_f, ref_attn(q, k, v, cmask), rtol=5e-3, atol=5e-3, err_msg=f"WMMA causal call {call_i}")
  assert dev.dynamic_atomic_launches >= da0 + 3

  # DynamicAtomicPersistent causal FlashAttention backward parity against CPU
  qb = (rng.standard_normal((1, 2, 128, 64)) * 0.25).astype(np.float32)
  kb = (rng.standard_normal((1, 2, 128, 64)) * 0.25).astype(np.float32)
  vb = (rng.standard_normal((1, 2, 128, 64)) * 0.25).astype(np.float32)
  da_b0 = dev.dynamic_atomic_launches
  loss_g, (dq_g, dk_g, dv_g) = causal_attn_vg(qb, kb, vb)
  assert dev.dynamic_atomic_launches >= da_b0 + 2  # both fwd & bwd used dynamic_atomic_persistent!
  with par.options(backend="c"):
    loss_c, (dq_c, dk_c, dv_c) = causal_attn_vg(qb, kb, vb)
  np.testing.assert_allclose(float(loss_g), float(loss_c), atol=1e-2, rtol=1e-2)
  np.testing.assert_allclose(np.asarray(dq_g), np.asarray(dq_c), atol=1e-2, rtol=1e-2)
  np.testing.assert_allclose(np.asarray(dk_g), np.asarray(dk_c), atol=1e-2, rtol=1e-2)
  np.testing.assert_allclose(np.asarray(dv_g), np.asarray(dv_c), atol=1e-2, rtol=1e-2)

  # DynamicAtomicPersistent band-masked sparse FlashAttention across 2 consecutive calls
  T_b = 192
  bmask = (np.arange(T_b)[None, :] <= np.arange(T_b)[:, None]) & (np.arange(T_b)[None, :] >= np.arange(T_b)[:, None] - 48)
  for call_i in range(2):
    q = (rng.standard_normal((2, 2, T_b, 64)) * 0.25).astype(np.float32)
    k = (rng.standard_normal((2, 2, T_b, 64)) * 0.25).astype(np.float32)
    v = (rng.standard_normal((2, 2, T_b, 64)) * 0.25).astype(np.float32)
    got_b = np.asarray(band_masked_attn_fwd(q, k, v, bmask))
    np.testing.assert_allclose(got_b, ref_attn(q, k, v, bmask), rtol=5e-3, atol=5e-3, err_msg=f"band-mask call {call_i}")

print("OK_PERSISTENT_730")
"""
  )
  env = dict(os.environ)
  env["PARAKEET_CUDA_SIMULATE"] = "1"
  proc = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, check=False)
  assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
  assert "OK_PERSISTENT_730" in proc.stdout


def test_pass2_kdesc_bk_abi_null_memset_sync_and_scheduler_metadata():
  """Regression tests for:
  1. parakeet_cu_kdesc.bk ABI parity and n_variants == 0 selector parity with Python;
  2. parakeet_cu_emit_memset NULL guard (no segfault when memset_async is NULL);
  3. tiled_gpu / monoidal_gpu scheduler metadata accuracy under scheduler_override='clc';
  4. CudaDevice.release_cached_arenas synchronizes before clearing work_counter_bufs.
  """
  # 1. C vs Python selector parity when n_variants == 0 and bk != 16
  try:
    rt = cuda_rt.NativeCudaRuntime(init_driver=False)
  except Exception as exc:  # noqa: BLE001
    pytest.skip(f"native cuda_rt unavailable: {exc}")

  lib = rt.lib
  assert lib.parakeet_cu_kdesc_sizeof() == ctypes.sizeof(cuda_rt.ParakeetCuKDesc)

  kd = cuda_rt.ParakeetCuKDesc()
  kd.cu_fn = 0x5555
  kd.is_tiled = 1
  kd.bm = 128
  kd.bn = 128
  kd.bk = 64
  kd.block_threads = 256
  kd.dynamic_smem_bytes = 65536
  kd.regs_per_thread = 112
  kd.elem_bytes = 4
  kd.split_k_enabled = 1
  kd.split_k_out_buf = 2
  kd.persistent_mode = 1
  kd.n_variants = 0

  out_fn = ctypes.c_void_p(0)
  out_blk = ctypes.c_int32(0)
  out_smem = ctypes.c_int32(0)
  out_grid = ctypes.c_int64(0)
  out_sk = ctypes.c_int64(0)
  out_lf = ctypes.c_int32(0)
  out_vi = ctypes.c_int32(0)
  out_ctas = ctypes.c_int32(0)
  out_uwc = ctypes.c_int32(0)
  lib.parakeet_cu_select_tiled_variant_eval(
    ctypes.byref(kd),
    108,
    40 << 20,
    166912,
    65536,
    2048,
    1,
    256,
    256,
    1024,
    256 * 256 * 4,
    2,
    1,
    ctypes.byref(out_fn),
    ctypes.byref(out_blk),
    ctypes.byref(out_smem),
    ctypes.byref(out_grid),
    ctypes.byref(out_sk),
    ctypes.byref(out_lf),
    ctypes.byref(out_vi),
    ctypes.byref(out_ctas),
    ctypes.byref(out_uwc),
  )
  py_sel = select_tiled_variant_py(
    [
      {
        "bm": 128,
        "bn": 128,
        "bk": 64,
        "threads": 256,
        "dynamic_smem_bytes": 65536,
        "static_smem_bytes": 0,
        "regs_per_thread": 112,
        "elem_bytes": 4,
      }
    ],
    sm_count=108,
    batch=1,
    m_dim=256,
    n_dim=256,
    k_dim=1024,
    sk_buf_ok=True,
    lf_buf_ok=True,
    l2_bytes=40 << 20,
    smem_per_sm=166912,
    persistent_mode=1,
  )
  # With bk=64, min_k_per_split = 256 -> max_k = 1024 // 256 = 4 (vs 16 if bk were hardcoded 16!)
  assert int(out_sk.value) == py_sel[2] == 4
  assert int(out_grid.value) == py_sel[1]

  # 2. parakeet_cu_emit_memset NULL guard: init_custom with memset_async=NULL must not crash
  class Buf(ctypes.Structure):
    _fields_ = [
      ("data", ctypes.c_uint64),
      ("nbytes", ctypes.c_int64),
      ("refcnt", ctypes.c_int64),
      ("flags", ctypes.c_int64),
    ]

  class Ctx(ctypes.Structure):
    _fields_ = [("m", ctypes.c_int64), ("inp", ctypes.c_uint64), ("out", ctypes.c_uint64)]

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
  HTOD_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
  DTOH_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
  SYNC_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
  FB_T = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)
  next_p = [0x8800_0000]
  fb_hits: list[int] = []

  def _alloc_null(out_p, nb):
    out_p[0] = next_p[0]
    next_p[0] += 0x10000
    return 0

  drv_null = (
    LAUNCH_T(lambda *a: 0),
    ALLOC_T(_alloc_null),
    FREE_T(lambda p: 0),
    HTOD_T(lambda d, h, n, s: 0),
    DTOH_T(lambda h, d, n: 0),
    SYNC_T(lambda s: 0),
  )
  fb_null = FB_T(lambda k, c, t, nc: (fb_hits.append(int(k)), 0)[1])
  _KEEP_CALLBACKS.append((drv_null, fb_null))
  assert (
    lib.parakeet_cu_init_custom(
      ctypes.cast(drv_null[0], ctypes.c_void_p),
      ctypes.cast(drv_null[1], ctypes.c_void_p),
      ctypes.cast(drv_null[2], ctypes.c_void_p),
      ctypes.c_void_p(0),  # NULL memset_async
      ctypes.cast(drv_null[3], ctypes.c_void_p),
      ctypes.cast(drv_null[4], ctypes.c_void_p),
      ctypes.cast(drv_null[5], ctypes.c_void_p),
    )
    == 0
  )
  d_arr = (cuda_rt.ParakeetCuKDesc * 1)()
  d_arr[0].cu_fn = 0xFACE
  d_arr[0].is_tiled = 1
  d_arr[0].block_threads = 128
  d_arr[0].bm = 64
  d_arr[0].bn = 1
  d_arr[0].bk = 32
  d_arr[0].elem_bytes = 4
  d_arr[0].persistent_mode = 2
  d_arr[0].has_work_counter = 1
  d_arr[0].n_dims = 2
  d_arr[0].dim_is_var[0] = 1
  d_arr[0].dim_val[0] = Ctx.m.offset
  d_arr[0].dim_is_var[1] = 0
  d_arr[0].dim_val[1] = 1
  d_arr[0].n_scalars = 1
  d_arr[0].scalar_offsets[0] = Ctx.m.offset
  d_arr[0].scalar_sizes[0] = 8
  d_arr[0].n_bufs = 2
  d_arr[0].buf_offsets[0] = Ctx.inp.offset
  d_arr[0].buf_offsets[1] = Ctx.out.offset
  d_arr[0].buf_written[1] = 1
  b_i = Buf(0x9100_0000, 4096 * 4, 1, 0)
  b_o = Buf(0x9200_0000, 4096 * 4, 1, 2)
  ctx_n = Ctx(4096, ctypes.addressof(b_i), ctypes.addressof(b_o))
  pin_f = (ctypes.c_uint64 * 6)(0x9100_0000, 0x9300_0000, 4096 * 4, 0x9200_0000, 0x9400_0000, 4096 * 4)
  lib.parakeet_cu_begin_call_fast(
    0,
    4,
    ctypes.cast(fb_null, ctypes.c_void_p),
    ctypes.addressof(d_arr),
    1,
    0x100,
    0x200,
    0x300,
    0x400,
    16,
    0x7300_9999,
    0,
    0,
    0,
    pin_f,
    b"\x00\x00",
    2,
  )
  dispatch_t = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64)
  dispatch_fn = dispatch_t(rt.dispatch_address)
  assert dispatch_fn(0, ctypes.byref(ctx_n), 4096, 1) == 0
  out_d = (ctypes.c_int32 * 2)()
  out_i = (ctypes.c_int32 * 2)()
  stats = (ctypes.c_int64 * 16)()
  n_err = ctypes.c_int32(0)
  err_k = (ctypes.c_int32 * 16)()
  lib.parakeet_cu_end_call_fast(out_d, out_i, 2, stats, ctypes.byref(n_err), err_k)
  lib.parakeet_cu_release_cached(0)

  # 3. CudaDevice.release_cached_arenas must synchronize before clearing work_counter_bufs
  import threading
  import types

  from parakeet.backends.cuda import CudaDevice

  sync_calls: list[str] = []
  dev = object.__new__(CudaDevice)
  dev.simulated = True
  dev._native = types.SimpleNamespace(
    release_cached_arenas=lambda allow_active=False: 0,
    lib=types.SimpleNamespace(parakeet_cu_sync_streams=lambda: (sync_calls.append("native_sync"), 0)[1]),
    is_capturing=lambda: False,
    is_active=lambda: False,
  )

  class _EmptyLuts:
    pending_deferred_count = 0

    def __len__(self) -> int:
      return 0

  dev._gilbert_luts = _EmptyLuts()
  dev._state = threading.local()
  dev._state.stack = []
  dev._state.work_counter_bufs = {(0, 0x10): object()}
  dev.release_cached_arenas()
  assert sync_calls == ["native_sync"]
  assert dev._state.work_counter_bufs == {}

  # 4. scheduler metadata under scheduler_override='clc' reports actual emitted loop + clc_scaffold=True
  from parakeet.backends.cuda import PRELUDE, CudaEmitter
  from parakeet.backends.kernel_lower_tiled import generate_tiled_gpu_kernel
  from parakeet.ndtypes import BufType, Float32
  from parakeet.syntax import ir
  from parakeet.syntax.ops import I

  m_v, n_v, k_v = ir.Var("M", I), ir.Var("N", I), ir.Var("K", I)
  i_v, j_v, kk_v = ir.Var("i", I), ir.Var("j", I), ir.Var("k", I)
  ri_v, rk_v, cj_v, ck_v = ir.Var("ri", I), ir.Var("rk", I), ir.Var("cj", I), ir.Var("ck", I)
  a_b, b_b, c_b = ir.Var("a", BufType(Float32)), ir.Var("b", BufType(Float32)), ir.Var("c", BufType(Float32))
  sa_b, sb_b = ir.Var("sa", BufType(Float32)), ir.Var("sb", BufType(Float32))
  sva, svb, pv, aa, ab, rv = (
    ir.Var("sva", Float32),
    ir.Var("svb", Float32),
    ir.Var("p", Float32),
    ir.Var("aa", Float32),
    ir.Var("ab", Float32),
    ir.Var("r", Float32),
  )
  st_a = ir.TileStage(
    buf=sa_b,
    shape=(m_v, k_v),
    index=(ri_v, rk_v),
    body=[],
    value=ir.Load(a_b, ir.Prim("add", (ir.Prim("mul", (ri_v, k_v), I), rk_v), I)),
    scope=ir.Scope("sa"),
  )
  st_b = ir.TileStage(
    buf=sb_b,
    shape=(n_v, k_v),
    index=(cj_v, ck_v),
    body=[],
    value=ir.Load(b_b, ir.Prim("add", (ir.Prim("mul", (ck_v, n_v), I), cj_v), I)),
    scope=ir.Scope("sb"),
  )
  fld = ir.Fold(
    result=rv,
    value=pv,
    a=aa,
    b=ab,
    combine=[],
    combined=ir.Prim("add", (aa, ab), Float32),
    init=ir.Const(0.0, Float32),
    op="add",
  )
  ps = ir.Scope("p")
  red = ir.IndexReduce(shape=(k_v,), index=(kk_v,), body=[], folds=[fld], scope=ir.Scope("r"), home=ps)
  stp = ir.SharedTilePlan(
    shape=(m_v, n_v),
    index=(i_v, j_v),
    before=[],
    reduce=red,
    after=[ir.Store(c_b, ir.Prim("add", (ir.Prim("mul", (i_v, n_v), I), j_v), I), rv)],
    stages=[st_a, st_b],
    stage_sides=("row", "col"),
    stage_vars=(sva, svb),
    mixed_body=[ir.Assign(pv, ir.Prim("mul", (sva, svb), Float32))],
    mixed_folds=[fld],
  )
  lp = ir.ParLoop(
    total=ir.Prim("mul", (m_v, n_v), I),
    nchunks=ir.Const(1, I),
    chunk=ir.Var("c", I),
    start=ir.Var("s", I),
    stop=ir.Var("e", I),
    body=[],
    scope=ps,
    shared_tile=stp,
  )
  b200_clc = TargetProfile(
    kind="cuda",
    name="B200",
    num_compute_units=148,
    l2_bytes=96 << 20,
    shared_mem_bytes=227 * 1024,
    compute_capability=(10, 0),
    scheduler_override="clc",
  )
  kp_clc = generate_tiled_gpu_kernel(
    lp, [m_v, n_v, k_v, a_b, b_b, c_b], "cuda", CudaEmitter(), PRELUDE, profile=b200_clc, allow_blas=False
  )
  assert kp_clc is not None
  assert kp_clc.extra["tiled"]["scheduler"] == "static_persistent"
  assert kp_clc.extra["tiled"]["clc_scaffold"] is True
  assert "parakeet_clc_try_cancel" in kp_clc.source


def test_dynamic_atomic_u32_wraparound_boundary_selector_and_emitter(tmp_path):
  """Verify 32-bit work-counter wraparound protection at exact 2**32 boundaries in:
  1. dynamic_atomic_counter_fits_u32 + Python/C parakeet_select_tiled_variant parity;
  2. emitted dynamic atomic CUDA loop (compiled and executed without large allocations)."""
  u32_limit = 1 << 32
  single_var = [{"bm": 32, "bn": 1, "bk": 16, "threads": 128, "dynamic_smem_bytes": 0, "regs_per_thread": 32}]

  # Exact boundary math: 108 SMs * 16 CTAs/SM = 1728 resident CTAs.
  assert dynamic_atomic_counter_fits_u32(u32_limit - 1729, 1728) is True
  assert dynamic_atomic_counter_fits_u32(u32_limit - 1728, 1728) is False
  assert dynamic_atomic_counter_fits_u32(u32_limit, 1728) is False
  assert dynamic_atomic_counter_fits_u32(0, 1728) is False

  boundary_cases = [
    # (batch, expected_use_work_ctr)
    (u32_limit, False),  # 2**32 tiles + 1728 terminating claims wraps u32 -> static strided fallback
    (u32_limit - 1728, False),  # exact wrap on final CTA terminating claim -> static strided fallback
    (u32_limit - 1729, True),  # 2**32 - 1 total increments -> strictly safe for u32 atomicAdd
    (10_000, True),
  ]

  rt = None
  try:
    rt = cuda_rt.NativeCudaRuntime(init_driver=False)
  except Exception:  # noqa: BLE001
    rt = None

  for batch, expected_uwc in boundary_cases:
    py_res = select_tiled_variant_py(
      single_var,
      sm_count=108,
      batch=batch,
      m_dim=1,
      n_dim=1,
      k_dim=64,
      l2_bytes=40 << 20,
      smem_per_sm=166912,
      regs_per_sm=65536,
      max_threads_per_sm=2048,
      persistent_mode=2,
    )
    assert py_res[1] == 1728  # resident persistent grid (fits 31-bit CUDA gridDim.x)
    assert py_res[5] is expected_uwc, f"batch={batch}: expected use_work_ctr={expected_uwc}, got {py_res}"
    if rt is not None:
      c_res = _eval_c_selector(
        rt,
        single_var,
        sm_count=108,
        l2_bytes=40 << 20,
        smem_per_sm=166912,
        regs_per_sm=65536,
        max_threads_per_sm=2048,
        batch=batch,
        m_dim=1,
        n_dim=1,
        k_dim=64,
        persistent_mode=2,
      )
      assert c_res == py_res, f"C vs Python wraparound boundary mismatch for batch={batch}: {c_res} != {py_res}"

  # Verify emitted dynamic atomic loop disables atomicAdd when num_tiles + gridDim.x >= 2**32
  # (compiled into a tiny shared lib and executed with zero large-tensor allocations).
  if sys.platform == "win32":
    return
  loop_lines: list[str] = []
  emit_c_dynamic_atomic_loop_begin(
    "num_tiles_in",
    "ctr_ptr_in",
    "long long",
    loop_lines,
    tid_expr="0",
    barrier="",
  )
  loop_lines.append("    seen_first = parakeet_blk;")
  loop_lines.append("    break;")
  emit_c_dynamic_atomic_loop_end(loop_lines, barrier="")
  emitted_body = "\n".join(loop_lines)

  drv = SimulatorDriver()
  cpp_path = tmp_path / "u32_wrap_guard.cpp"
  so_path = tmp_path / "u32_wrap_guard.so"
  cpp_path.write_text(
    """
#include <cstdint>
struct Dim3 { unsigned int x; };
static int g_atomic_calls = 0;
static unsigned int atomicAdd(unsigned int* p, unsigned int v) {
  ++g_atomic_calls;
  unsigned int old = *p;
  *p = old + v;
  return old;
}
#define __shared__ static
extern "C" int run_guard_case(long long num_tiles_in, unsigned int grid_x, unsigned int blk_x, long long* out_first) {
  Dim3 gridDim{grid_x};
  Dim3 blockIdx{blk_x};
  unsigned int ctr = 77u;
  unsigned int* ctr_ptr_in = &ctr;
  g_atomic_calls = 0;
  long long seen_first = -1;
"""
    + emitted_body
    + """
  *out_first = seen_first;
  return g_atomic_calls;
}
""",
    encoding="utf-8",
  )
  proc = subprocess.run(
    [drv.cxx, "-O1", "-std=c++14", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)],
    capture_output=True,
    text=True,
  )
  assert proc.returncode == 0, proc.stderr
  lib = ctypes.CDLL(str(so_path))
  lib.run_guard_case.restype = ctypes.c_int
  lib.run_guard_case.argtypes = [ctypes.c_int64, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int64)]

  first = ctypes.c_int64(-1)
  # Unsafe: 2**32 tiles + 1728 CTAs -> must NOT touch atomicAdd; takes static strided blockIdx.x=5
  calls = lib.run_guard_case(u32_limit, 1728, 5, ctypes.byref(first))
  assert calls == 0 and first.value == 5
  # Unsafe: exact wrap boundary (2**32 - 1728) + 1728 == 2**32 -> must NOT touch atomicAdd
  calls = lib.run_guard_case(u32_limit - 1728, 1728, 9, ctypes.byref(first))
  assert calls == 0 and first.value == 9
  # Safe: (2**32 - 1729) + 1728 == 2**32 - 1 < 2**32 -> uses dynamic atomicAdd (returns initial ctr=77)
  calls = lib.run_guard_case(u32_limit - 1729, 1728, 9, ctypes.byref(first))
  assert calls == 1 and first.value == 77
