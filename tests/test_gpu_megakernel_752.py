"""Tests for TargetProfile-parameterized GPU Megakernel Planner, Barrier Emitter, and Static Audit (#752)."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess

import numpy as np
import pytest

from parakeet.backends.gpu_megakernel import (
  MAX_MEGAKERNEL_NODES,
  MegakernelEdge,
  MegakernelNode,
  cuda_megakernel_mode,
  emit_persistent_epoch_barrier_helpers,
  emit_persistent_iterative_megakernel,
  evaluate_megakernel_fold,
  partition_megakernel_dag,
)
from parakeet.backends.gpu_static_audit import audit_gpu_backends, audit_megakernel_barriers
from parakeet.target import TargetProfile

_SKIP_NON_POSIX = pytest.mark.skipif(os.name != "posix", reason="POSIX C++ compiler required")


def test_megakernel_hard_safety_guards_always_cut():
  b200 = TargetProfile.for_cuda_arch((10, 0), sm_count=148)
  base = MegakernelNode(0, "stage_a", est_ctas=64, est_duration_us=12.0, smem_bytes=4096, regs_per_thread=32)

  # 1. External library call (cuBLASLt / cuSOLVER)
  d_ext = evaluate_megakernel_fold(
    [base],
    MegakernelNode(1, "cublaslt", est_ctas=64, is_external_library=True),
    [MegakernelEdge(0, 1, 1024 * 1024, "epoch")],
    b200,
    allow_megakernel=True,
  )
  assert not d_ext.should_fold and d_ext.hard_guard_triggered == "external_library_call"

  # 2. Host sync / dynamic host-visible alloc
  d_sync = evaluate_megakernel_fold(
    [base],
    MegakernelNode(1, "host_alloc", est_ctas=64, requires_host_sync=True),
    [MegakernelEdge(0, 1, 1024 * 1024, "epoch")],
    b200,
    allow_megakernel=True,
  )
  assert not d_sync.should_fold and d_sync.hard_guard_triggered == "host_sync_or_dynamic_alloc"

  # 3. Persistent residency deadlock (SMEM exceeds per-SM capacity -> 0 CTAs/SM)
  d_deadlock = evaluate_megakernel_fold(
    [base],
    MegakernelNode(1, "oversized_smem", est_ctas=64, smem_bytes=512 * 1024),
    [MegakernelEdge(0, 1, 1024 * 1024, "epoch")],
    b200,
    allow_megakernel=True,
  )
  assert not d_deadlock.should_fold and d_deadlock.hard_guard_triggered == "residency_deadlock_risk"

  # 4. Incompatible cluster geometry
  d_cl = evaluate_megakernel_fold(
    [base],
    MegakernelNode(1, "clustered", est_ctas=64, cluster_dim=(2, 2, 1)),
    [MegakernelEdge(0, 1, 1024 * 1024, "epoch")],
    b200,
    allow_megakernel=True,
  )
  assert not d_cl.should_fold and d_cl.hard_guard_triggered == "incompatible_cluster_geometry"

  # 5. Unproven memory ordering / aliasing
  d_alias = evaluate_megakernel_fold(
    [base],
    MegakernelNode(1, "aliased", est_ctas=64, has_unproven_alias=True),
    [MegakernelEdge(0, 1, 1024 * 1024, "epoch")],
    b200,
    allow_megakernel=True,
  )
  assert not d_alias.should_fold and d_alias.hard_guard_triggered == "unproven_memory_ordering"


@pytest.mark.parametrize("cc,sm", [((8, 0), 108), ((9, 0), 132), ((10, 0), 148), ((12, 0), 170)])
def test_megakernel_heuristics_across_gpu_architectures(cc, sm):
  prof = TargetProfile.for_cuda_arch(cc, sm_count=sm)

  # A. Iterative Sinkhorn / PageRank chain (short 15us stages, 25 iterations, 2 MiB in L2) -> FOLDS!
  n0 = MegakernelNode(
    0, "row_norm", est_ctas=sm, est_duration_us=15.0, smem_bytes=4096, regs_per_thread=36, loop_trip_count=25
  )
  n1 = MegakernelNode(
    1, "col_norm", est_ctas=sm, est_duration_us=15.0, smem_bytes=4096, regs_per_thread=36, loop_trip_count=25
  )
  plan_iter = partition_megakernel_dag([n0, n1], [MegakernelEdge(0, 1, 2 * 1024 * 1024, "epoch")], prof)
  assert len(plan_iter.regions) == 1
  assert plan_iter.regions[0].is_megakernel is True
  assert plan_iter.total_launches_before == 50
  assert plan_iter.total_launches_after == 1
  assert plan_iter.regions[0].resident_ctas <= sm * 8
  assert plan_iter.total_est_saved_us > 50.0

  # B. Large compute-bound 4096^3 GEMMs (1.2 ms each, many waves, 64 MiB intermediate) -> LAUNCH BOUNDARY!
  g0 = MegakernelNode(0, "gemm_a", est_ctas=1024, est_duration_us=1200.0, smem_bytes=160 * 1024, regs_per_thread=128)
  g1 = MegakernelNode(1, "gemm_b", est_ctas=1024, est_duration_us=1200.0, smem_bytes=160 * 1024, regs_per_thread=128)
  plan_big = partition_megakernel_dag([g0, g1], [MegakernelEdge(0, 1, 64 * 1024 * 1024, "all_to_all")], prof)
  assert len(plan_big.regions) == 2
  assert plan_big.cut_edges == ((0, 1),)
  assert plan_big.total_launches_after == 2


def test_megakernel_watermark_and_setmaxnreg_and_dag_convexity():
  a100 = TargetProfile.for_cuda_arch((8, 0), sm_count=108)
  h100 = TargetProfile.for_cuda_arch((9, 0), sm_count=132)

  # High-occupancy lightweight memory op (32 regs, 0 SMEM, 120us) vs register-heavy op (168 regs, 16 KiB SMEM):
  # On A100 (no setmaxnreg), register watermark cuts lightweight op occupancy dramatically -> keeps launch boundary.
  # On H100 (supports_setmaxnreg=True), register mismatch is rebalanced -> folds when L2 savings pay off.
  light = MegakernelNode(
    0, "mem_bw_op", est_ctas=256, threads_per_block=256, smem_bytes=0, regs_per_thread=32, est_duration_us=120.0
  )
  heavy = MegakernelNode(
    1,
    "reg_heavy_op",
    est_ctas=108,
    threads_per_block=256,
    smem_bytes=16 * 1024,
    regs_per_thread=168,
    est_duration_us=60.0,
  )
  edge = MegakernelEdge(0, 1, 8 * 1024 * 1024, "tile_local")
  dec_a100 = evaluate_megakernel_fold([light], heavy, [edge], a100)
  dec_h100 = evaluate_megakernel_fold([light], heavy, [edge], h100)
  assert dec_a100.breakdown["occ_penalty_us"] > dec_h100.breakdown["occ_penalty_us"]
  assert not dec_a100.should_fold

  # DAG convexity: A -> B (cuBLASLt cut) -> C and A -> C must NEVER fold A and C into one region (would cycle!)
  a = MegakernelNode(0, "a", est_ctas=64, est_duration_us=10.0)
  b = MegakernelNode(1, "b_blas", est_ctas=64, est_duration_us=10.0, is_external_library=True)
  c = MegakernelNode(2, "c", est_ctas=64, est_duration_us=10.0)
  plan_dag = partition_megakernel_dag(
    [a, b, c],
    [
      MegakernelEdge(0, 1, 65536, "epoch"),
      MegakernelEdge(1, 2, 65536, "epoch"),
      MegakernelEdge(0, 2, 65536, "tile_local"),
    ],
    h100,
  )
  assert len(plan_dag.regions) == 3
  assert any(d.hard_guard_triggered == "dag_convexity" for d in plan_dag.decisions)

  # Compile-time node budget cap
  chain = [
    MegakernelNode(i, f"s{i}", est_ctas=64, est_duration_us=8.0, op_count=2) for i in range(MAX_MEGAKERNEL_NODES + 2)
  ]
  chain_edges = [MegakernelEdge(i, i + 1, 65536, "tile_local") for i in range(len(chain) - 1)]
  plan_cap = partition_megakernel_dag(chain, chain_edges, h100)
  assert all(len(r.node_ids) <= MAX_MEGAKERNEL_NODES for r in plan_cap.regions)


def test_megakernel_cache_key_and_static_audit(monkeypatch):
  from parakeet.api import Backend

  bk = Backend("cuda", parallel=False, threads=None, device_kind="cuda")
  monkeypatch.delenv("PARAKEET_CUDA_MEGAKERNEL", raising=False)
  assert cuda_megakernel_mode() == "auto"
  k_auto = bk.cache_key()
  monkeypatch.setenv("PARAKEET_CUDA_MEGAKERNEL", "1")
  k_on = bk.cache_key()
  monkeypatch.setenv("PARAKEET_CUDA_MEGAKERNEL", "0")
  k_off = bk.cache_key()
  assert len({k_auto, k_on, k_off}) == 3
  assert audit_megakernel_barriers() == []
  assert audit_gpu_backends() == []


@_SKIP_NON_POSIX
def test_persistent_epoch_barrier_host_multithread_stencil_execution(tmp_path):
  """Compile and run the ACTUAL emitted persistent megakernel directly under c++ -std=c++17
  (PARAKEET_CUDA_SIMULATE=1) across concurrent persistent CTA threads for 20 iterations of a
  2-stage 1D Jacobi stencil (1 launch, 40 barrier epochs) and verify bit-exact parity."""
  cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
  if cxx is None:
    pytest.skip("No C++ compiler available")

  mk_src = emit_persistent_iterative_megakernel(
    "jacobi_1d_mk",
    [
      "for (long long i = (long long)parakeet_cta + 1; i < n - 1; i += (long long)parakeet_n_ctas) {"
      "  dst[i] = 0.25 * src[i - 1] + 0.5 * src[i] + 0.25 * src[i + 1];"
      "}",
      "for (long long i = (long long)parakeet_cta + 1; i < n - 1; i += (long long)parakeet_n_ctas) {"
      "  src[i] = 0.25 * dst[i - 1] + 0.5 * dst[i] + 0.25 * dst[i + 1];"
      "}",
    ],
    extra_params=("long long n", "double* src", "double* dst"),
    threads_per_block=1,
    max_resident_ctas=8,
  )
  assert "fence.acq_rel.gpu;" in mk_src
  assert "gridDim.x <= 8u" in mk_src

  harness = (
    "#define PARAKEET_CUDA_SIMULATE 1\n"
    "#define __global__\n"
    "#define __launch_bounds__(x)\n"
    "struct _Dim3 { unsigned int x, y, z; };\n"
    "static thread_local _Dim3 gridDim{1u, 1u, 1u}, blockIdx{0u, 0u, 0u}, blockDim{1u, 1u, 1u}, threadIdx{0u, 0u, 0u};\n"
    "#include <thread>\n"
    "#include <vector>\n"
    + mk_src
    + r"""
extern "C" void run_jacobi_mk(long long iters, long long n, double* src, double* dst, unsigned int n_ctas) {
  unsigned int arrive = 0u;
  unsigned int gen = 0u;
  std::vector<std::thread> threads;
  for (unsigned int cta = 0; cta < n_ctas; ++cta) {
    threads.emplace_back([&, cta]() {
      gridDim = {n_ctas, 1u, 1u};
      blockIdx = {cta, 0u, 0u};
      blockDim = {1u, 1u, 1u};
      threadIdx = {0u, 0u, 0u};
      jacobi_1d_mk(iters, &arrive, &gen, n, src, dst);
    });
  }
  for (auto& t : threads) t.join();
}
"""
  )
  src_file = tmp_path / "mk_barrier_test.cpp"
  so_file = tmp_path / "mk_barrier_test.so"
  src_file.write_text(harness, encoding="utf-8")
  subprocess.run(
    [cxx, "-O2", "-std=c++17", "-shared", "-fPIC", "-pthread", str(src_file), "-o", str(so_file)], check=True
  )

  lib = ctypes.CDLL(str(so_file))
  lib.run_jacobi_mk.argtypes = [
    ctypes.c_longlong,
    ctypes.c_longlong,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.c_uint,
  ]

  rng = np.random.default_rng(752)
  n = 257
  iters = 20
  src = rng.standard_normal(n).astype(np.float64)
  dst = src.copy()
  ref_s = src.copy()
  ref_d = dst.copy()
  for _ in range(iters):
    ref_d[1:-1] = 0.25 * ref_s[:-2] + 0.5 * ref_s[1:-1] + 0.25 * ref_s[2:]
    ref_s[1:-1] = 0.25 * ref_d[:-2] + 0.5 * ref_d[1:-1] + 0.25 * ref_d[2:]

  lib.run_jacobi_mk(
    iters,
    n,
    src.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    dst.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    4,
  )
  np.testing.assert_array_equal(src, ref_s)
  np.testing.assert_array_equal(dst, ref_d)


@pytest.mark.parametrize("cc", [(8, 9), (12, 0)])
def test_residency_guard_respects_1536_threads_per_sm_and_rejects_impossible_singleton(cc):
  """SM 8.9 / 12.0 cap occupancy at 1,536 threads/SM (6 CTAs/SM for 256 threads),
  and singleton iterative loops with impossible SMEM must never clamp occupancy to 1."""
  prof = TargetProfile.for_cuda_arch(cc, sm_count=16, tensor_cores=True)
  n0 = MegakernelNode(0, "a", est_ctas=300, threads_per_block=256, regs_per_thread=32, est_duration_us=10.0)
  n1 = MegakernelNode(1, "b", est_ctas=300, threads_per_block=256, regs_per_thread=32, est_duration_us=10.0)
  dec = evaluate_megakernel_fold([n0], n1, [MegakernelEdge(0, 1, 65536, "epoch")], prof)
  assert dec.combined_ctas_per_sm == 6
  assert dec.resident_ctas == 96  # 16 SMs * 6 CTAs/SM, NEVER 128

  # Singleton iterative loop requesting 1 MiB SMEM must be rejected in both auto and forced on modes.
  huge = MegakernelNode(
    0, "huge_smem", est_ctas=16, threads_per_block=256, smem_bytes=1024 * 1024, est_duration_us=10.0, loop_trip_count=20
  )
  for allow in (None, True):
    plan = partition_megakernel_dag([huge], [], prof, allow_megakernel=allow)
    assert len(plan.regions) == 1
    assert plan.regions[0].is_megakernel is False
    assert plan.regions[0].resident_ctas == 0
    assert plan.total_launches_after == 20


def test_mismatched_loop_trip_count_rejected_even_when_forced():
  """Stages with unequal loop_trip_count (e.g. 10 vs 1) must never fold into a single loop."""
  h100 = TargetProfile.for_cuda_arch((9, 0), sm_count=132, tensor_cores=True)
  n0 = MegakernelNode(0, "loop_stage", est_ctas=100, est_duration_us=12.0, loop_trip_count=10)
  n1 = MegakernelNode(1, "post_stage", est_ctas=100, est_duration_us=12.0, loop_trip_count=1)
  edges = [MegakernelEdge(0, 1, 65536, "epoch")]
  for allow in (None, True):
    dec = evaluate_megakernel_fold([n0], n1, edges, h100, allow_megakernel=allow)
    assert dec.should_fold is False
    assert dec.hard_guard_triggered == "mismatched_loop_trip_count"
    plan = partition_megakernel_dag([n0, n1], edges, h100, allow_megakernel=allow)
    assert len(plan.regions) == 2
    assert plan.total_launches_before == 11
    assert plan.total_launches_after == 2  # n0 folds its own 10 iters -> 1, n1 stays 1 (never drops 9 iters!)


@_SKIP_NON_POSIX
def test_kernel_ir_phase2_iterative_dual_bank_megakernel_sim_parity(tmp_path):
  """Phase 2 (#752 / #761 Step 1E): lower a 2-stage 1D Jacobi iterative ForRange loop directly
  through verified KernelIR (EpochBarrierArg(dual_bank=True) + MegakernelStage + EpochBarrier +
  has_runtime_separate_fallback=True) and execute concurrently across 4 CTAs x 16 threads = 64 threads."""
  from parakeet.backends.cuda import PRELUDE, CudaEmitter
  from parakeet.backends.kernel_ir import EpochBarrier, EpochBarrierArg, MegakernelStage
  from parakeet.backends.kernel_lower_megakernel import execute_megakernel_ir_sim, lower_iterative_megakernel_ir
  from parakeet.backends.kernel_verify import verify_kernel_ir
  from parakeet.ndtypes import BufType, Float64
  from parakeet.syntax import ir
  from parakeet.syntax.ops import I

  n_v = ir.Var("n", I)
  it_v = ir.Var("it", I)
  iters_v = ir.Var("iters", I)
  src_b = ir.Var("src", BufType(Float64))
  dst_b = ir.Var("dst", BufType(Float64))

  def _jacobi_stage(in_b: ir.Var, out_b: ir.Var, tag: str) -> ir.ParLoop:
    c_v, s_v, e_v, i_v = ir.Var(f"c_{tag}", I), ir.Var(f"s_{tag}", I), ir.Var(f"e_{tag}", I), ir.Var(f"i_{tag}", I)
    interior = ir.Prim(
      "and",
      (
        ir.Prim("gt", (i_v, ir.Const(0, I)), ir.Bool),
        ir.Prim("lt", (i_v, ir.Prim("sub", (n_v, ir.Const(1, I)), I)), ir.Bool),
      ),
      ir.Bool,
    )
    im1 = ir.Prim("sub", (i_v, ir.Const(1, I)), I)
    ip1 = ir.Prim("add", (i_v, ir.Const(1, I)), I)
    val = ir.Prim(
      "add",
      (
        ir.Prim("mul", (ir.Const(0.25, Float64), ir.Load(in_b, im1)), Float64),
        ir.Prim(
          "add",
          (
            ir.Prim("mul", (ir.Const(0.5, Float64), ir.Load(in_b, i_v)), Float64),
            ir.Prim("mul", (ir.Const(0.25, Float64), ir.Load(in_b, ip1)), Float64),
          ),
          Float64,
        ),
      ),
      Float64,
    )
    body = [
      ir.ForRange(
        i_v,
        s_v,
        e_v,
        ir.Const(1, I),
        [ir.If(interior, [ir.Store(out_b, i_v, val)], [])],
        ir.Scope(f"fl_{tag}"),
      )
    ]
    return ir.ParLoop(n_v, ir.Const(1, I), c_v, s_v, e_v, body, ir.Scope(f"pl_{tag}"))

  for_loop = ir.ForRange(
    it_v,
    ir.Const(0, I),
    iters_v,
    ir.Const(1, I),
    [_jacobi_stage(src_b, dst_b, "a"), _jacobi_stage(dst_b, src_b, "b")],
    ir.Scope("jacobi_for"),
  )
  prof = TargetProfile.for_cuda_arch((9, 0), sm_count=8, tensor_cores=True)
  mk_plan = lower_iterative_megakernel_ir(
    for_loop, [n_v, iters_v, src_b, dst_b], CudaEmitter(), PRELUDE, profile=prof, allow_megakernel=True
  )
  assert mk_plan is not None
  assert mk_plan.kind == "iterative_epoch"
  assert mk_plan.has_runtime_separate_fallback is True
  assert mk_plan.kernel_fn.launch_contract.has_runtime_separate_fallback is True
  assert mk_plan.kernel_fn.launch_contract.persistent_grid_ctas == mk_plan.resident_ctas
  assert any(isinstance(p, EpochBarrierArg) and p.dual_bank for p in mk_plan.kernel_fn.params)
  assert "parakeet_grid_epoch_barrier_dual(" in mk_plan.source
  assert "fence.acq_rel.gpu;" in mk_plan.source
  verify_kernel_ir(mk_plan.kernel_fn)
  stages = [s for s in mk_plan.kernel_fn.body[-1].body if isinstance(s, MegakernelStage)]
  assert len(stages) == 2 and all(isinstance(s.barrier_after, EpochBarrier) for s in stages)

  rng = np.random.default_rng(7522)
  n = 257
  iters = 20
  src = rng.standard_normal(n).astype(np.float64)
  dst = src.copy()
  ref_s, ref_d = src.copy(), dst.copy()
  for _ in range(iters):
    ref_d[1:-1] = 0.25 * ref_s[:-2] + 0.5 * ref_s[1:-1] + 0.25 * ref_s[2:]
    ref_s[1:-1] = 0.25 * ref_d[:-2] + 0.5 * ref_d[1:-1] + 0.25 * ref_d[2:]

  bufs = {"src": src, "dst": dst}
  flag = execute_megakernel_ir_sim(
    mk_plan, {"n": n, "iters": iters}, bufs, n_ctas=4, threads_per_cta=16, tmp_dir=tmp_path
  )
  assert flag == 0
  np.testing.assert_allclose(bufs["src"], ref_s, rtol=1e-12, atol=1e-12)
  np.testing.assert_allclose(bufs["dst"], ref_d, rtol=1e-12, atol=1e-12)


@_SKIP_NON_POSIX
def test_kernel_ir_phase3_task_tape_page_counter_megakernel_sim_parity(tmp_path):
  """Phase 3 (#752 / #761 Step 1E): lower a 3-stage producer-consumer DAG directly through
  verified KernelIR (PageCounterArg + MegakernelTaskTape + PageCounterBarrier + ResidentScratch +
  L2PinHint + has_runtime_separate_fallback=True) and run across 4 concurrent CTAs x 16 threads."""
  from parakeet.backends.cuda import PRELUDE, CudaEmitter
  from parakeet.backends.kernel_ir import MegakernelTaskTape, PageCounterArg
  from parakeet.backends.kernel_lower_megakernel import execute_megakernel_ir_sim, lower_task_tape_megakernel_ir
  from parakeet.backends.kernel_verify import verify_kernel_ir
  from parakeet.ndtypes import BufType, Float32
  from parakeet.syntax import ir
  from parakeet.syntax.ops import I

  n_v = ir.Var("n", I)
  x_b = ir.Var("x", BufType(Float32))
  t0_b = ir.Var("t0", BufType(Float32))
  t1_b = ir.Var("t1", BufType(Float32))
  out_b = ir.Var("out", BufType(Float32))

  def _mk_stage(tag: str, store_fn) -> ir.ParLoop:
    c_v, s_v, e_v, i_v = ir.Var(f"c_{tag}", I), ir.Var(f"s_{tag}", I), ir.Var(f"e_{tag}", I), ir.Var(f"i_{tag}", I)
    body = [ir.ForRange(i_v, s_v, e_v, ir.Const(1, I), [store_fn(i_v)], ir.Scope(f"fl_{tag}"))]
    return ir.ParLoop(n_v, ir.Const(1, I), c_v, s_v, e_v, body, ir.Scope(f"pl_{tag}"))

  # Stage 0: t0[i] = x[i] * 2.0 + 1.0
  st0 = _mk_stage(
    "s0",
    lambda i: ir.Store(
      t0_b,
      i,
      ir.Prim(
        "add", (ir.Prim("mul", (ir.Load(x_b, i), ir.Const(2.0, Float32)), Float32), ir.Const(1.0, Float32)), Float32
      ),
    ),
  )
  # Stage 1: t1[i] = t0[(i + 7) % n] + 0.5  (cross-CTA neighbor read requiring PageCounterBarrier!)
  st1 = _mk_stage(
    "s1",
    lambda i: ir.Store(
      t1_b,
      i,
      ir.Prim(
        "add",
        (ir.Load(t0_b, ir.Prim("mod", (ir.Prim("add", (i, ir.Const(7, I)), I), n_v), I)), ir.Const(0.5, Float32)),
        Float32,
      ),
    ),
  )
  # Stage 2: out[i] = t0[i] + t1[(i + 13) % n] (depends on BOTH stage 0 and stage 1!)
  st2 = _mk_stage(
    "s2",
    lambda i: ir.Store(
      out_b,
      i,
      ir.Prim(
        "add",
        (ir.Load(t0_b, i), ir.Load(t1_b, ir.Prim("mod", (ir.Prim("add", (i, ir.Const(13, I)), I), n_v), I))),
        Float32,
      ),
    ),
  )

  prof = TargetProfile.for_cuda_arch((10, 0), sm_count=8, tensor_cores=True)
  mk_tape = lower_task_tape_megakernel_ir(
    [st0, st1, st2],
    [n_v, x_b, t0_b, t1_b, out_b],
    CudaEmitter(),
    PRELUDE,
    profile=prof,
    allow_megakernel=True,
    resident_scratch_bytes=1024,
  )
  assert mk_tape is not None
  assert mk_tape.kind == "task_tape"
  assert mk_tape.has_runtime_separate_fallback is True
  assert any(isinstance(p, PageCounterArg) for p in mk_tape.kernel_fn.params)
  assert "parakeet_page_signal(" in mk_tape.source
  assert "parakeet_page_wait(" in mk_tape.source
  assert "parakeet_l2_prefetch_hint(" in mk_tape.source
  assert "parakeet_scratch_stage_tmp" in mk_tape.source
  verify_kernel_ir(mk_tape.kernel_fn)
  tapes = [s for s in mk_tape.kernel_fn.body if isinstance(s, MegakernelTaskTape)]
  assert len(tapes) == 1 and len(tapes[0].tasks) == 3

  rng = np.random.default_rng(7523)
  n = 311
  x = rng.standard_normal(n).astype(np.float32)
  t0 = np.zeros(n, dtype=np.float32)
  t1 = np.zeros(n, dtype=np.float32)
  out = np.zeros(n, dtype=np.float32)
  bufs = {"x": x, "t0": t0, "t1": t1, "out": out}
  flag = execute_megakernel_ir_sim(mk_tape, {"n": n}, bufs, n_ctas=4, threads_per_cta=16, tmp_dir=tmp_path)
  assert flag == 0

  ref_t0 = x * np.float32(2.0) + np.float32(1.0)
  ref_t1 = np.roll(ref_t0, -7) + np.float32(0.5)
  ref_out = ref_t0 + np.roll(ref_t1, -13)
  np.testing.assert_allclose(bufs["out"], ref_out, rtol=1e-5, atol=1e-5)


@_SKIP_NON_POSIX
def test_generic_cuda_parloop_and_grid_stride_verify_via_kernel_ir(monkeypatch):
  """Step 1E: verify even generic CUDA ParLoop / GridStrideLoop kernels pass through verified
  KernelIR and attach extra['kernel_fn']."""
  import parakeet as par
  from parakeet.backends.kernel_ir import KernelFn
  from parakeet.backends.kernel_verify import verify_kernel_ir

  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")

  @par.jit
  def vec_axpy(a, x, y):
    return a * x + y

  x = np.arange(128, dtype=np.float32)
  y = np.ones(128, dtype=np.float32)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error"):
    spec = vec_axpy.specialize(np.float32(2.5), x, y)
    dev_plans = [kn.device for kn in spec.module.kernels if kn.device is not None]
    assert dev_plans
    for kp in dev_plans:
      kfn = kp.extra.get("kernel_fn")
      assert isinstance(kfn, KernelFn)
      verify_kernel_ir(kfn)
    got = np.asarray(vec_axpy(np.float32(2.5), x, y))
  np.testing.assert_allclose(got, np.float32(2.5) * x + y, rtol=1e-6)
