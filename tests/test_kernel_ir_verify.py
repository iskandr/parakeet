"""Comprehensive positive and negative static verification tests for GPU KernelIR (#761)."""

from __future__ import annotations

import pytest

from parakeet.backends.gpu_layout import MmaAtom, select_mma_atom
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
  ForLoop,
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
  walk_kernel_stmts,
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


def test_megakernel_stage_barrier_after_direct_vs_wrapped_equivalence():
  """#790: MegakernelStage.barrier_after must be visited in execution order with enclosing divergence context."""
  p80 = TargetProfile.for_cuda_arch((8, 0), sm_count=108)
  args = (EpochBarrierArg("ep"),)
  lc = LaunchContract.from_params(
    args,
    threads_per_block=128,
    persistent_grid_ctas=4,
    has_runtime_separate_fallback=True,
  )
  bad = EpochBarrier("missing", "n_ctas", dual_bank=False, scope="cta")
  wrapped = MegakernelStage(0, "stage", (), barrier_after=bad)

  # Direct vs wrapped under lane ScopeGuard must produce identical diagnostics.
  direct_codes = [
    e.code for e in check_kernel_ir(KernelFn("k_direct", args, (ScopeGuard(IssueScope.LANE, (bad,)),), lc, target=p80))
  ]
  wrapped_codes = [
    e.code
    for e in check_kernel_ir(KernelFn("k_wrapped", args, (ScopeGuard(IssueScope.LANE, (wrapped,)),), lc, target=p80))
  ]
  assert direct_codes == wrapped_codes
  assert set(direct_codes) == {
    "undeclared_epoch_barrier_param",
    "non_uniform_epoch_barrier",
    "epoch_barrier_invalid_scope",
    "epoch_barrier_not_dual_bank",
  }

  # Also check non-uniform IfBranch and execution order in walk_kernel_stmts.
  good_in_body = ReturnGuard("0")
  stage_with_body = MegakernelStage(1, "s1", (good_in_body,), barrier_after=bad)
  walked = list(walk_kernel_stmts((stage_with_body,)))
  assert walked == [stage_with_body, good_in_body, bad]

  if_direct = [
    e.code for e in check_kernel_ir(KernelFn("k_if_d", args, (IfBranch("tid < 64", (bad,)),), lc, target=p80))
  ]
  if_wrapped = [
    e.code
    for e in check_kernel_ir(KernelFn("k_if_w", args, (IfBranch("tid < 64", (stage_with_body,)),), lc, target=p80))
  ]
  assert if_direct == if_wrapped
  assert "non_uniform_epoch_barrier" in if_wrapped


def test_task_tape_sequential_order_and_prior_signal_thresholds():
  """#791: MegakernelTaskTape must require feasible sequential execution order and sufficient prior signals."""
  p80 = TargetProfile.for_cuda_arch((8, 0), sm_count=108)
  args = (PageCounterArg("pages", num_pages=2, scope="gpu"),)
  lc = LaunchContract.from_params(
    args,
    threads_per_block=128,
    persistent_grid_ctas=4,
    has_runtime_separate_fallback=True,
  )
  wait = PageCounterBarrier("wait", "pages", 0, scope="gpu", order="acquire")
  signal = PageCounterBarrier("signal", "pages", 0, scope="gpu", order="release")

  # Consumer before producer: acyclic dependency graph, but deadlocks in sequential execution order.
  tape_bad = MegakernelTaskTape(
    tasks=(
      MegakernelTask("consumer", wait_deps=(wait,)),
      MegakernelTask("producer", signal_deps=(signal,)),
    ),
    resident_ctas=4,
  )
  assert "task_tape_wait_before_signal" in _codes(KernelFn("c_before_p", args, (tape_bad,), lc, target=p80))

  # Producer before consumer passes cleanly.
  tape_ok = MegakernelTaskTape(
    tasks=(
      MegakernelTask("producer", signal_deps=(signal,)),
      MegakernelTask("consumer", wait_deps=(wait,)),
    ),
    resident_ctas=4,
  )
  assert verify_kernel_ir(KernelFn("p_before_c", args, (tape_ok,), lc, target=p80)) == []

  # Insufficient prior signal threshold (signals 1, waits for 2) must fail.
  wait_two = PageCounterBarrier("wait", "pages", 0, expected_val=2, scope="gpu", order="acquire")
  tape_short = MegakernelTaskTape(
    tasks=(
      MegakernelTask("producer_a", signal_deps=(signal,)),
      MegakernelTask("consumer", wait_deps=(wait_two,)),
    ),
    resident_ctas=4,
  )
  assert "task_tape_insufficient_prior_signals" in _codes(KernelFn("short_sig", args, (tape_short,), lc, target=p80))

  # Two prior signals (1 + 1 >= 2) satisfy wait threshold 2.
  tape_two_ok = MegakernelTaskTape(
    tasks=(
      MegakernelTask("producer_a", signal_deps=(signal,)),
      MegakernelTask("producer_b", signal_deps=(signal,)),
      MegakernelTask("consumer", wait_deps=(wait_two,)),
    ),
    resident_ctas=4,
  )
  assert verify_kernel_ir(KernelFn("two_sigs_ok", args, (tape_two_ok,), lc, target=p80)) == []

  # Symbolic wait threshold ("parakeet_n_ctas") passes after a prior signal, fails before it.
  sig_1u = PageCounterBarrier("signal", "pages", 1, expected_val="1u", scope="gpu", order="release")
  wait_sym = PageCounterBarrier("wait", "pages", 1, expected_val="parakeet_n_ctas", scope="gpu", order="acquire")
  tape_sym_bad = MegakernelTaskTape(
    tasks=(MegakernelTask("c", wait_deps=(wait_sym,)), MegakernelTask("p", signal_deps=(sig_1u,))),
    resident_ctas=4,
  )
  assert "task_tape_wait_before_signal" in _codes(KernelFn("sym_bad", args, (tape_sym_bad,), lc, target=p80))
  tape_sym_ok = MegakernelTaskTape(
    tasks=(MegakernelTask("p", signal_deps=(sig_1u,)), MegakernelTask("c", wait_deps=(wait_sym,))),
    resident_ctas=4,
  )
  assert verify_kernel_ir(KernelFn("sym_ok", args, (tape_sym_ok,), lc, target=p80)) == []


def test_cp_async_dominance_zero_trip_loops_predicates_and_backedges():
  """#792: CpAsyncCommit dominance tracks minimum guaranteed copies across zero-trip loops, predicates, and backedges."""
  p80 = TargetProfile.for_cuda_arch((8, 0), sm_count=108)
  args = (BufferArg("x", Float32),)
  lc = LaunchContract.from_params(args, threads_per_block=128, static_smem_bytes=4096)
  ss = (SharedStage("sh", align_bytes=4096, byte_budget=4096),)

  def _run(name: str, body: tuple) -> set[str]:
    return _codes(KernelFn(name, args, body, lc, target=p80, shared_stages=ss))

  # Negative cases: all can reach CpAsyncCommit with 0 guaranteed executed copies.
  assert "empty_cp_async_commit" in _run("bare", (CpAsyncCommit(),))
  assert "empty_cp_async_commit" in _run(
    "zero_trip", (ForLoop("i", "0", "0", body=(CpAsyncCopy("sh", "x"),)), CpAsyncCommit())
  )
  assert "empty_cp_async_commit" in _run(
    "dyn_loop", (ForLoop("i", "0", "N", body=(CpAsyncCopy("sh", "x"),)), CpAsyncCommit())
  )
  assert "empty_cp_async_commit" in _run("pred_false", (CpAsyncCopy("sh", "x", pred_expr="0"), CpAsyncCommit()))
  assert "empty_cp_async_commit" in _run("pred_dyn", (CpAsyncCopy("sh", "x", pred_expr="tid < 64"), CpAsyncCommit()))
  assert "empty_cp_async_commit" in _run(
    "scope_only",
    (ScopeGuard(IssueScope.LANE, (CpAsyncCopy("sh", "x"),)), CpAsyncCommit()),
  )
  # Backedge violation: iteration 1 consumes the outer copy, leaving iteration 2 with 0 copies!
  assert "empty_cp_async_commit" in _run(
    "backedge_bad",
    (CpAsyncCopy("sh", "x"), ForLoop("i", "0", "4", body=(CpAsyncCommit(),))),
  )

  # Positive cases: valid guarded copy/commit pair, proven positive-trip loop, const-true pred, and pipelined backedge.
  assert _run("guarded_pair", (IfBranch("k < K", (CpAsyncCopy("sh", "x"), CpAsyncCommit()), ()),)) == set()
  assert _run("pos_trip_loop", (ForLoop("i", "0", "4", body=(CpAsyncCopy("sh", "x"),)), CpAsyncCommit())) == set()
  assert _run("pred_const_true", (CpAsyncCopy("sh", "x", pred_expr="1"), CpAsyncCommit())) == set()
  assert (
    _run(
      "pipelined_backedge_ok",
      (
        CpAsyncCopy("sh", "x"),
        ForLoop("i", "0", "4", body=(CpAsyncCommit(), CpAsyncCopy("sh", "x"))),
        CpAsyncCommit(),
      ),
    )
    == set()
  )


def test_tile_contract_mma_atom_consistency_validation():
  """#811: Verifier must reject mismatches between TileContract.atom_kind and TileContract.mma_atom."""
  p80 = TargetProfile.for_cuda_arch((8, 0), tensor_cores=True)
  p90 = TargetProfile.for_cuda_arch((9, 0), tensor_cores=True)
  p100 = TargetProfile.for_cuda_arch((10, 0), tensor_cores=True)
  params = _base_params()
  lc = LaunchContract.from_params(params, threads_per_block=128)
  wmma_atom = select_mma_atom("wmma", "float32")

  # Hopper wgmma contract paired with Ampere mma_sync atom (threads=32, kind=mma_sync_*)
  bad_wg = KernelFn("bad_wg", params, (TileContract(atom_kind="wgmma", mma_atom=wmma_atom),), lc, target=p90)
  assert {"tile_contract_mma_atom_mismatch", "tile_contract_mma_atom_threads"} <= _codes(bad_wg)

  # Blackwell tcgen05 contract paired with Ampere mma_sync atom (uses_tmem=False, threads=32)
  bad_tc = KernelFn("bad_tc", params, (TileContract(atom_kind="tcgen05", mma_atom=wmma_atom),), lc, target=p100)
  assert {"tile_contract_mma_atom_mismatch", "tile_contract_mma_atom_threads", "tile_contract_mma_atom_tmem"} <= _codes(
    bad_tc
  )

  # Blackwell tcgen05_2cta atom under cta_group=1 launch contract
  tc_2cta_atom = select_mma_atom("tcgen05_2cta", "float16")
  bad_cg = KernelFn("bad_cg", params, (TileContract(atom_kind="tcgen05", mma_atom=tc_2cta_atom),), lc, target=p100)
  assert "tile_contract_mma_atom_cta_group" in _codes(bad_cg)

  # SIMT contract with an attached MMA atom, and non-SIMT contract missing an MMA atom
  bad_simt = KernelFn("bad_simt", params, (TileContract(atom_kind="simt", mma_atom=wmma_atom),), lc, target=p80)
  assert "tile_contract_mma_atom_mismatch" in _codes(bad_simt)
  bad_missing = KernelFn("bad_missing", params, (TileContract(atom_kind="wgmma", mma_atom=None),), lc, target=p90)
  assert "tile_contract_missing_mma_atom" in _codes(bad_missing)

  # Mismatched uses_tmem on wgmma or tcgen05
  fake_wg = MmaAtom("wgmma_m64nNk8", 64, 64, 8, "float32", "float32", threads=128, uses_tmem=True)
  assert "tile_contract_mma_atom_tmem" in _codes(
    KernelFn("wg_tmem", params, (TileContract(atom_kind="wgmma", mma_atom=fake_wg),), lc, target=p90)
  )

  # Matching contracts pass cleanly
  assert verify_kernel_ir(KernelFn("ok_80", params, (TileContract("mma_sync", wmma_atom),), lc, target=p80)) == []
  assert (
    verify_kernel_ir(
      KernelFn("ok_90", params, (TileContract("wgmma", select_mma_atom("wgmma", "float32")),), lc, target=p90)
    )
    == []
  )
  assert (
    verify_kernel_ir(
      KernelFn("ok_100", params, (TileContract("tcgen05", select_mma_atom("tcgen05", "float32")),), lc, target=p100)
    )
    == []
  )
