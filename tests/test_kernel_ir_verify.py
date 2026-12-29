"""Comprehensive positive and negative static verification tests for GPU KernelIR (#761)."""

from __future__ import annotations

import pytest

from parakeet.backends.gpu_layout import select_mma_atom
from parakeet.backends.kernel_ir import (
  BufferArg,
  ClcQueryCancel,
  ClcTryCancel,
  ClusterPeerOp,
  CpAsyncCommit,
  CpAsyncCopy,
  EpochBarrier,
  EpochBarrierArg,
  ErrorFlagArg,
  IfBranch,
  IssueScope,
  KernelFn,
  LaunchContract,
  MbarrierArrive,
  MbarrierChannel,
  MbarrierWait,
  MegakernelStage,
  MegakernelTask,
  MegakernelTaskTape,
  PageCounterArg,
  PageCounterBarrier,
  ResidentScratch,
  ReturnGuard,
  RingPipeline,
  ScalarArg,
  ScopeGuard,
  SharedStage,
  TensorMapArg,
  TileContract,
  TmaLoad,
  TmemAlloc,
  TmemDealloc,
  TmemLoad,
  TmemSlice,
  WarpRole,
  WarpSpecialize,
  WorkQueueArg,
)
from parakeet.backends.kernel_verify import KernelVerificationError, check_kernel_ir, verify_kernel_ir
from parakeet.ndtypes import Float16, Float32, Int64, UInt8
from parakeet.target import TargetProfile


def _codes(fn: KernelFn) -> set[str]:
  return {e.code for e in check_kernel_ir(fn)}


def _base_params():
  return (
    ScalarArg("n", Int64, is_runtime_extent=True),
    ErrorFlagArg("err", flag_name="parakeet_flag", info_name="parakeet_info"),
    BufferArg("out", Float32, written=True),
  )


def test_valid_kernels_across_sm80_sm90a_sm100a_and_metal():
  params = _base_params()
  for cc in ((8, 0), (8, 9), (9, 0), (10, 0), (12, 0)):
    prof = TargetProfile.for_cuda_arch(cc, tensor_cores=True)
    lc = LaunchContract.from_params(params, threads_per_block=128)
    fn = KernelFn("ok_kernel", params, (), lc, target=prof)
    assert verify_kernel_ir(fn) == []

  metal = TargetProfile(
    kind="metal",
    name="Apple Metal",
    num_compute_units=32,
    vector_width=32,
    shared_mem_bytes=32768,
    max_threads_per_block=1024,
  )
  lc_m = LaunchContract.from_params(params, threads_per_block=256, dynamic_smem_bytes=16384)
  assert verify_kernel_ir(KernelFn("ok_metal", params, (), lc_m, target=metal)) == []


def test_launch_contract_param_and_tma_mismatch():
  params = _base_params()
  bad_lc = LaunchContract(threads_per_block=128, param_names=("n", "err"))
  fn = KernelFn("bad_abi", params, (), bad_lc, target=TargetProfile.for_cuda_arch((9, 0)))
  assert "launch_contract_param_mismatch" in _codes(fn)

  # Duplicate param names
  dup_params = (ScalarArg("x", Int64), ScalarArg("x", Int64))
  dup_lc = LaunchContract.from_params(dup_params, threads_per_block=64)
  assert "duplicate_param_name" in _codes(KernelFn("dup", dup_params, (), dup_lc))

  # Missing TensorMapArg when TmaLoad is used
  p90 = TargetProfile.for_cuda_arch((9, 0))
  lc_no_tma = LaunchContract.from_params(params, threads_per_block=128)
  fn_no_tma = KernelFn(
    "missing_tma",
    params,
    (TmaLoad("tmap_a", "sh_a", "0", ("0", "0"), "mb_a", tx_bytes=4096),),
    lc_no_tma,
    target=p90,
    mbarrier_channels=(MbarrierChannel("mb_a", expected_tx_bytes=4096),),
  )
  assert "missing_tma_param" in _codes(fn_no_tma)

  # LaunchContract.tma_param_names mismatch
  tma_params = (*params, TensorMapArg("tmap_a", "a", Float16, box_shape=(64, 64)))
  stale_lc = LaunchContract(threads_per_block=128, param_names=tuple(p.name for p in tma_params), tma_param_names=())
  assert "launch_contract_tma_mismatch" in _codes(KernelFn("stale_tma", tma_params, (), stale_lc, target=p90))


def test_cluster_cta_group_and_mandatory_non_cluster_fallback():
  p100 = TargetProfile.for_cuda_arch((10, 0))
  p90 = TargetProfile.for_cuda_arch((9, 0))
  p120 = TargetProfile.for_cuda_arch((12, 0))
  params = _base_params()

  # cluster_size not divisible by cta_group=2
  lc_indiv = LaunchContract.from_params(params, threads_per_block=128, cluster_shape=(3, 1, 1), cta_group=2)
  fb_ok = KernelFn("fb", params, (), LaunchContract.from_params(params, threads_per_block=128), target=p100)
  codes = _codes(KernelFn("indiv", params, (), lc_indiv, target=p100, fallback_variant=fb_ok))
  assert "cluster_cta_group_indivisible" in codes

  # cluster_shape > 1 without fallback_variant
  lc_cl = LaunchContract.from_params(params, threads_per_block=128, cluster_shape=(2, 1, 1), cta_group=2)
  assert "missing_non_cluster_fallback" in _codes(KernelFn("no_fb", params, (), lc_cl, target=p100))

  # fallback_variant that still requires a cluster!
  bad_fb = KernelFn("bad_fb", params, (), lc_cl, target=p100, fallback_variant=fb_ok)
  assert "invalid_non_cluster_fallback" in _codes(
    KernelFn("cl_bad_fb", params, (), lc_cl, target=p100, fallback_variant=bad_fb)
  )

  # Valid cluster + valid fallback passes!
  assert verify_kernel_ir(KernelFn("cl_ok", params, (), lc_cl, target=p100, fallback_variant=fb_ok)) == []

  # cta_group=2 disallowed on Hopper sm_90 and consumer Blackwell sm_120
  assert "cta_group_2_unsupported" in _codes(KernelFn("cg2_90", params, (), lc_cl, target=p90, fallback_variant=fb_ok))
  codes_120 = _codes(KernelFn("cg2_120", params, (), lc_cl, target=p120, fallback_variant=fb_ok))
  assert "cta_group_2_unsupported" in codes_120
  assert "cluster_exceeds_target" in codes_120


def test_smem_budget_optin_and_alignment():
  p80 = TargetProfile.for_cuda_arch((8, 0))  # 163 KiB opt-in
  p90 = TargetProfile.for_cuda_arch((9, 0))
  params = _base_params()

  # Exceeds opt-in SMEM
  lc_over = LaunchContract.from_params(params, threads_per_block=128, dynamic_smem_bytes=200 * 1024)
  assert "smem_budget_overflow" in _codes(KernelFn("smem_over", params, (), lc_over, target=p80))

  # > 48 KiB dynamic SMEM without optin_smem_required / max_dynamic_smem_bytes
  lc_no_optin = LaunchContract(
    threads_per_block=128,
    dynamic_smem_bytes=64 * 1024,
    max_dynamic_smem_bytes=0,
    optin_smem_required=False,
    param_names=tuple(p.name for p in params),
  )
  assert "missing_smem_optin_attribute" in _codes(KernelFn("no_optin", params, (), lc_no_optin, target=p80))

  # Proper opt-in passes
  lc_optin = LaunchContract.from_params(params, threads_per_block=128, dynamic_smem_bytes=64 * 1024)
  assert lc_optin.optin_smem_required and lc_optin.max_dynamic_smem_bytes == 64 * 1024
  assert verify_kernel_ir(KernelFn("optin_ok", params, (), lc_optin, target=p80)) == []

  # Unaligned SharedStage (< 16B) used by TmaLoad or CpAsyncCopy
  tma_params = (*params, TensorMapArg("tmap_a", "a", Float16, box_shape=(64, 64)))
  lc_tma = LaunchContract.from_params(tma_params, threads_per_block=128)
  bad_align = KernelFn(
    "bad_align",
    tma_params,
    (TmaLoad("tmap_a", "sh_a", "0", ("0", "0"), "mb_a", tx_bytes=8192),),
    lc_tma,
    target=p90,
    shared_stages=(SharedStage("sh_a", align_bytes=4, byte_budget=8192),),
    mbarrier_channels=(MbarrierChannel("mb_a", expected_tx_bytes=8192),),
  )
  assert "smem_alignment_violation" in _codes(bad_align)


def test_tmem_lifecycle_capacity_granularity_and_leak_detection():
  p100 = TargetProfile.for_cuda_arch((10, 0))
  p120 = TargetProfile.for_cuda_arch((12, 0))
  params = _base_params()
  lc = LaunchContract.from_params(params, threads_per_block=128, tmem_columns=256)

  # Valid 2-stage ping-pong TMEM alloc -> slice -> load -> dealloc
  ok_tmem = KernelFn(
    "tmem_ok",
    params,
    (
      TmemAlloc("acc", cols=128, acc_stages=2, cta_group=1),
      TmemLoad("r0", TmemSlice("acc", col_off=0, width=128, stage_expr=0)),
      TmemLoad("r1", TmemSlice("acc", col_off=128, width=128, stage_expr=1)),
      TmemDealloc("acc", cta_group=1),
    ),
    lc,
    target=p100,
  )
  assert verify_kernel_ir(ok_tmem) == []

  # Leak at kernel exit
  leak_exit = KernelFn("tmem_leak", params, (TmemAlloc("acc", cols=128),), lc, target=p100)
  assert "tmem_leak_at_exit" in _codes(leak_exit)

  # Leak across early ReturnGuard
  leak_ret = KernelFn(
    "tmem_leak_ret",
    params,
    (TmemAlloc("acc", cols=128), ReturnGuard("n == 0"), TmemDealloc("acc")),
    lc,
    target=p100,
  )
  assert "tmem_leak_early_return" in _codes(leak_ret)

  # Leak across divergent IfBranch
  leak_branch = KernelFn(
    "tmem_leak_branch",
    params,
    (TmemAlloc("acc", cols=128), IfBranch("n > 0", (TmemDealloc("acc"),), ())),
    lc,
    target=p100,
  )
  assert "tmem_branch_leak" in _codes(leak_branch)

  # Capacity overflow (> 512 cols)
  over_tmem = KernelFn(
    "tmem_over",
    params,
    (TmemAlloc("acc", cols=256, acc_stages=2, scale_factor_cols=64), TmemDealloc("acc")),
    lc,
    target=p100,
  )
  assert "tmem_capacity_overflow" in _codes(over_tmem)

  # Granularity / non-power-of-two + OOB slice + cta_group mismatch + consumer SM120 rejection
  bad_gran = KernelFn(
    "tmem_gran",
    params,
    (
      TmemAlloc("acc", cols=48),
      TmemLoad("r", TmemSlice("acc", col_off=32, width=32)),
      TmemDealloc("acc", cta_group=2),
    ),
    lc,
    target=p100,
  )
  codes = _codes(bad_gran)
  assert {"tmem_alloc_granularity", "tmem_alloc_pow2", "tmem_slice_oob", "tmem_dealloc_cta_group_mismatch"} <= codes

  assert "tmem_unsupported_target" in _codes(
    KernelFn("tmem_120", params, (TmemAlloc("a", cols=64), TmemDealloc("a")), lc, target=p120)
  )


def test_multi_role_warp_specialization_register_overflow_and_channels():
  p100 = TargetProfile.for_cuda_arch((10, 0))
  p80 = TargetProfile.for_cuda_arch((8, 0))
  params = _base_params()
  lc = LaunchContract.from_params(params, threads_per_block=384)  # 12 warps

  # Valid 3-role Blackwell register budget: 4*32*24 + 4*32*232 + 4*32*232 = 62464 <= 65536
  ws_ok = WarpSpecialize(
    roles=(
      WarpRole("tma_sched", (0, 4), reg_budget=24),
      WarpRole("mma_wg0", (4, 8), reg_budget=232),
      WarpRole("epilogue", (8, 12), reg_budget=232),
    ),
    channels=(MbarrierChannel("full", "tma_sched", "mma_wg0", stages=3),),
  )
  assert verify_kernel_ir(KernelFn("ws_ok", params, (ws_ok,), lc, target=p100)) == []

  # Overflow: 12 warps * 32 * 200 regs = 76800 > 65536!
  ws_over = WarpSpecialize(
    roles=(
      WarpRole("r0", (0, 4), reg_budget=200),
      WarpRole("r1", (4, 8), reg_budget=200),
      WarpRole("r2", (8, 12), reg_budget=200),
    ),
  )
  assert "multi_role_register_overflow" in _codes(KernelFn("ws_over", params, (ws_over,), lc, target=p100))

  # Overlapping warp ranges + unknown channel role + missing uniform_fallback on SM80
  ws_bad = WarpSpecialize(
    roles=(WarpRole("a", (0, 4), reg_budget=64), WarpRole("b", (3, 8), reg_budget=64)),
    channels=(MbarrierChannel("c", "a", "ghost", stages=2),),
  )
  codes_80 = _codes(KernelFn("ws_bad", params, (ws_bad,), lc, target=p80))
  assert {"warp_role_overlap", "mbarrier_channel_unknown_role", "warp_spec_missing_uniform_fallback"} <= codes_80


def test_async_pipeline_cp_async_commit_ring_mbarrier_and_clc():
  p80 = TargetProfile.for_cuda_arch((8, 0))
  p100 = TargetProfile.for_cuda_arch((10, 0))
  params = _base_params()
  lc = LaunchContract.from_params(params, threads_per_block=128)

  # Empty CpAsyncCommit
  assert "empty_cp_async_commit" in _codes(KernelFn("empty_commit", params, (CpAsyncCommit(),), lc, target=p80))

  # Conditional copy followed by unconditional commit (not dominated on else path!)
  cond_commit = KernelFn(
    "cond_commit",
    params,
    (IfBranch("k < K", (CpAsyncCopy("sh", "g"),), ()), CpAsyncCommit()),
    lc,
    target=p80,
  )
  assert "empty_cp_async_commit" in _codes(cond_commit)

  # Properly dominated copy + commit passes
  ok_commit = KernelFn("ok_commit", params, (CpAsyncCopy("sh", "g"), CpAsyncCommit()), lc, target=p80)
  assert verify_kernel_ir(ok_commit) == []

  # RingPipeline missing tail drain / short-K / Split-K guards
  lc_sk = LaunchContract.from_params(params, threads_per_block=128, split_k_mode="workspace", tiled_sk=4, atom_sk=1)
  bad_ring = KernelFn(
    "bad_ring",
    params,
    (RingPipeline(3, "cp_async", 32, "0", "K", drain_tail=False, short_k_guarded=False, split_k_guarded=False),),
    lc_sk,
    target=p80,
  )
  assert {
    "ring_pipeline_missing_tail_drain",
    "ring_pipeline_missing_short_k_guard",
    "ring_pipeline_missing_split_k_guard",
  } <= _codes(bad_ring)

  # MbarrierExpectTx byte mismatch & cp.async missing noinc & cluster peer missing scope & CLC checks
  tma_params = (*params, TensorMapArg("tmap_a", "a", Float16, box_shape=(64, 64)))
  lc_tma = LaunchContract.from_params(tma_params, threads_per_block=128)
  bad_mbar = KernelFn(
    "bad_mbar",
    tma_params,
    (
      TmaLoad("tmap_a", "sh_a", "0", ("0", "0"), "mb", tx_bytes=4096),
      MbarrierArrive("mb_cp", is_cp_async=True, noinc=False),
      MbarrierArrive("mb_peer", peer_rank_expr="1", scope="cta"),
      ClusterPeerOp("mbarrier_arrive_peer", peer_rank_expr="1", mbar_name="mb", scope="cta"),
      ClcTryCancel("s0", "mb_clc", clc_stages=1),
      MbarrierWait("mb", expected_tx_bytes=2048),
    ),
    lc_tma,
    target=p100,
    mbarrier_channels=(MbarrierChannel("mb", expected_tx_bytes=8192),),
  )
  assert {
    "mbarrier_expect_tx_mismatch",
    "cp_async_mbarrier_missing_noinc",
    "peer_mbarrier_missing_cluster_scope",
    "cluster_mbar_missing_scope",
    "clc_unpipelined_stages",
    "clc_unpaired_try_query",
  } <= _codes(bad_mbar)

  # Valid CLC try + query passes
  ok_clc = KernelFn(
    "ok_clc",
    params,
    (ClcTryCancel("s0", "mb_clc", clc_stages=2), MbarrierWait("mb_clc"), ClcQueryCancel("s0", "v", "cm", "cn")),
    lc,
    target=p100,
  )
  assert verify_kernel_ir(ok_clc) == []


def test_splitk_tf32_odd_tail_zero_trip_and_work_queue_wraparound():
  p90 = TargetProfile.for_cuda_arch((9, 0))
  p100 = TargetProfile.for_cuda_arch((10, 0))
  params = (*_base_params(), WorkQueueArg("wq", counter_bits=32, wraparound_guarded=False))

  # Stale tiled_sk != atom_sk on atomic Split-K fallback
  lc_stale_sk = LaunchContract.from_params(params, threads_per_block=128, split_k_mode="atomic", tiled_sk=8, atom_sk=1)
  tc_bad = TileContract(
    atom_kind="wgmma",
    mma_atom=select_mma_atom("wgmma", "float32"),
    tf32_rounding="rtz",
    vec_width=4,
    odd_tail_guarded=False,
    zero_trip_guarded=False,
    packed_null_buf="missing_bitmap",
  )
  fn_bad = KernelFn("bad_misc", params, (tc_bad,), lc_stale_sk, target=p90, zero_trip_guarded=False)
  assert {
    "work_queue_wraparound_unguarded",
    "split_k_stale_tiled_sk",
    "missing_zero_trip_guard",
    "tile_contract_missing_zero_trip_guard",
    "vectorized_odd_tail_unguarded",
    "tf32_rtz_rounding_disallowed",
    "undeclared_packed_null_buf",
  } <= _codes(fn_bad)

  # Hopper wgmma rejected on SM100, Blackwell tcgen05 rejected on SM90
  params_ok = (*_base_params(), BufferArg("null_bits", UInt8, is_packed_bitmap=True))
  lc_ok = LaunchContract.from_params(params_ok, threads_per_block=128)
  tc_wg = TileContract(atom_kind="wgmma", mma_atom=select_mma_atom("wgmma", "float16"), packed_null_buf="null_bits")
  assert "wgmma_unsupported_target" in _codes(KernelFn("wg_on_100", params_ok, (tc_wg,), lc_ok, target=p100))
  tc_tc = TileContract(atom_kind="tcgen05", mma_atom=select_mma_atom("tcgen05", "float16"))
  assert "tcgen05_unsupported_target" in _codes(KernelFn("tc_on_90", params_ok, (tc_tc,), lc_ok, target=p90))


def test_megakernel_acyclicity_scope_uniformity_and_residency_bounds():
  p100 = TargetProfile.for_cuda_arch((10, 0), sm_count=148)
  params = (
    *_base_params(),
    EpochBarrierArg("ep_bar"),
    PageCounterArg("pages", num_pages=4, scope="gpu"),
  )

  # 1. Cyclic Signal -> Wait task graph + illegal CTA scope + wrong memory order + residency overflow + missing fallback
  cyclic_tape = MegakernelTaskTape(
    tasks=(
      MegakernelTask(
        "t0",
        wait_deps=(PageCounterBarrier("wait", "pages", page_id=1, scope="cta", order="relaxed"),),
        signal_deps=(PageCounterBarrier("signal", "pages", page_id=0, scope="gpu", order="relaxed"),),
      ),
      MegakernelTask(
        "t1",
        wait_deps=(PageCounterBarrier("wait", "pages", page_id=0, scope="gpu", order="acquire"),),
        signal_deps=(PageCounterBarrier("signal", "pages", page_id=1, scope="gpu", order="release"),),
      ),
    ),
    resident_ctas=5000,
    scratch=(ResidentScratch("sc", Float32, count=1024, space="smem"),),
  )
  lc_over_res = LaunchContract.from_params(
    params,
    threads_per_block=256,
    max_regs_per_thread=128,
    persistent_grid_ctas=5000,  # exceeds 148 SMs * 2 CTAs/SM = 296!
    has_runtime_separate_fallback=False,
  )
  codes = _codes(KernelFn("mk_bad", params, (cyclic_tape,), lc_over_res, target=p100))
  assert {
    "cyclic_signal_wait",
    "page_counter_invalid_scope",
    "page_counter_wait_order",
    "page_counter_signal_order",
    "megakernel_residency_violation",
    "megakernel_missing_runtime_fallback",
  } <= codes

  # 2. Non-uniform EpochBarrier inside lane ScopeGuard & non-dual-bank barrier
  bad_ep = KernelFn(
    "mk_bad_ep",
    params,
    (ScopeGuard(IssueScope.LANE, (EpochBarrier("ep_bar", "n_ctas", dual_bank=False, scope="cta"),)),),
    LaunchContract.from_params(
      params, threads_per_block=128, persistent_grid_ctas=64, has_runtime_separate_fallback=True
    ),
    target=p100,
  )
  assert {"non_uniform_epoch_barrier", "epoch_barrier_invalid_scope", "epoch_barrier_not_dual_bank"} <= _codes(bad_ep)

  # 3. Valid acyclic MegakernelTaskTape + MegakernelStage within residency bound passes!
  valid_tape = MegakernelTaskTape(
    tasks=(
      MegakernelTask(
        "produce",
        signal_deps=(PageCounterBarrier("signal", "pages", page_id=0, scope="gpu", order="release"),),
      ),
      MegakernelTask(
        "consume",
        wait_deps=(PageCounterBarrier("wait", "pages", page_id=0, scope="gpu", order="acquire"),),
        signal_deps=(PageCounterBarrier("signal", "pages", page_id=1, scope="gpu", order="release"),),
      ),
    ),
    resident_ctas=148,
  )
  valid_stage = MegakernelStage(0, "s0", (), barrier_after=EpochBarrier("ep_bar", "n_ctas"))
  lc_ok_mk = LaunchContract.from_params(
    params,
    threads_per_block=256,
    max_regs_per_thread=64,
    persistent_grid_ctas=148,
    has_runtime_separate_fallback=True,
  )
  assert verify_kernel_ir(KernelFn("mk_ok", params, (valid_stage, valid_tape), lc_ok_mk, target=p100)) == []

  # verify_kernel_ir raises KernelVerificationError on bad input
  with pytest.raises(KernelVerificationError):
    verify_kernel_ir(bad_ep)
