"""Permanent regression and differential tests for unified GPU KernelIR semantics (#834, #835, #836, #837, #844)."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import replace

import numpy as np
import pytest

from parakeet.backends import cuda as cuda_mod
from parakeet.backends.device import KernelPlan
from parakeet.backends.kernel_emit_cuda import emit_cuda_kernel
from parakeet.backends.kernel_emit_ptx import (
  emit_ptx_from_kernel_fn,
  try_emit_ptx_entry_from_plan,
)
from parakeet.backends.kernel_ir import (
  AssignStmt,
  BufferArg,
  CpAsyncCommit,
  CpAsyncCopy,
  EpochBarrier,
  EpochBarrierArg,
  ForLoop,
  IfBranch,
  IRStmtBlock,
  IssueScope,
  KernelFn,
  LaunchContract,
  MegakernelStage,
  MegakernelTask,
  MegakernelTaskTape,
  PageCounterArg,
  PageCounterBarrier,
  ReturnGuard,
  ScalarArg,
  ScalarDecl,
  ScopeGuard,
  SharedStage,
  SyncThreads,
  WarpRole,
  WarpSpecialize,
)
from parakeet.backends.kernel_semantics import (
  INT64_MAX,
  INT64_MIN,
  analyze_for_loop,
)
from parakeet.backends.kernel_verify import check_kernel_ir
from parakeet.backends.ptx import PtxUnsupported, ptx_check, verify_ptx
from parakeet.ndtypes import BufType, Float32, Int32, Int64, UInt32
from parakeet.syntax import ir
from parakeet.syntax.ops import I
from parakeet.target import TargetProfile
from tests.test_kernel_emit_ptx import _run_ptx_cta_collectives

_SKIP_NON_POSIX = pytest.mark.skipif(os.name != "posix", reason="POSIX C++ host compiler test")


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------


def _counter_kernel(
  inc,
  wait,
  *,
  arg_scope: str = "gpu",
  sig_scope: str | None = None,
  wait_scope: str | None = None,
  resident_ctas: int = 1,
  cluster_shape: tuple[int, int, int] = (1, 1, 1),
  cc: tuple[int, int] = (8, 0),
  prefix_stmts: tuple = (),
  extra_params: tuple = (),
  extra_signals: tuple = (),
  fallback_variant: KernelFn | None = None,
) -> KernelFn:
  s_scope = arg_scope if sig_scope is None else sig_scope
  w_scope = arg_scope if wait_scope is None else wait_scope
  args = (PageCounterArg("pages", num_pages=1, scope=arg_scope), *extra_params)  # type: ignore[arg-type]
  lc = LaunchContract.from_params(
    args,
    threads_per_block=128,
    cluster_shape=cluster_shape,
    persistent_grid_ctas=resident_ctas,
    has_runtime_separate_fallback=True,
  )
  tasks = [
    MegakernelTask(
      "p0",
      signal_deps=(PageCounterBarrier("signal", "pages", 0, inc, s_scope, "release"),),  # type: ignore[arg-type]
    )
  ]
  for idx, extra_inc in enumerate(extra_signals, start=1):
    tasks.append(
      MegakernelTask(
        f"p{idx}",
        signal_deps=(PageCounterBarrier("signal", "pages", 0, extra_inc, s_scope, "release"),),  # type: ignore[arg-type]
      )
    )
  tasks.append(
    MegakernelTask(
      "c",
      wait_deps=(PageCounterBarrier("wait", "pages", 0, wait, w_scope, "acquire"),),  # type: ignore[arg-type]
    )
  )
  tape = MegakernelTaskTape(tasks=tuple(tasks), resident_ctas=resident_ctas)
  sm_count = 132 if cc >= (9, 0) else 108
  return KernelFn(
    "probe",
    args,
    (*prefix_stmts, tape),
    lc,
    target=TargetProfile.for_cuda_arch(cc, sm_count=sm_count),
    fallback_variant=fallback_variant,
  )


def _count_writes_ptx(
  wrap,
  *,
  extra_params: tuple = (),
  extra_raw_args: list | None = None,
  block: int = 32,
  max_steps: int = 50_000,
) -> int:
  y = ir.Var("y", BufType(Int64))
  args = (BufferArg("y", Int64, var=y, written=True), *extra_params)
  launch = LaunchContract.from_params(args, threads_per_block=block)
  zero = ir.Const(0, I)
  plus_one = ir.Prim("add", (ir.Load(y, zero), ir.Const(1, I)), I)
  write = IRStmtBlock((ir.Store(y, zero, plus_one),))
  single = ScopeGuard(IssueScope.LANE, (write,))
  fn = KernelFn("count", args, (wrap(single),), launch, target=TargetProfile.for_cuda_arch((8, 0)))
  ptx = emit_ptx_from_kernel_fn(fn, arch="sm_80")
  verify_ptx(ptx)
  out = np.zeros(1, dtype=np.int64)
  raw_args = [out, *(extra_raw_args or [])]
  _run_ptx_cta_collectives(ptx, raw_args, block=block, max_steps=max_steps)
  return int(out[0])


# ---------------------------------------------------------------------------
# #834: Task-Tape Forward Progress with Unified Typed uint32 Arithmetic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  "inc,wait,valid,expected_code",
  [
    (0, 1, False, "task_tape_wait_before_signal"),
    ("1-1", 1, False, "task_tape_wait_before_signal"),
    ("2 - 2", 1, False, "task_tape_wait_before_signal"),
    ("2 & 1 == 0", 1, False, "task_tape_wait_before_signal"),
    (1, 2, False, "task_tape_insufficient_prior_signals"),
    (1, "1+1", False, "task_tape_insufficient_prior_signals"),
    ("1u", "1u + 1u", False, "task_tape_insufficient_prior_signals"),
    (2**32, 1, False, "page_counter_uint32_overflow"),
    ("4294967296", 1, False, "page_counter_uint32_overflow"),
    ("0x100000000", 1, False, "page_counter_uint32_overflow"),
    ("0xFFFFFFFFu + 1u", 1, False, "page_counter_uint32_overflow"),
    (1, 2**32, False, "page_counter_uint32_overflow"),
    (-1, 1, False, "page_counter_negative_signal"),
    ("1 - 2", 1, False, "page_counter_negative_signal"),
    ("1u - 2u", 1, False, "page_counter_negative_signal"),
    (1, -1, False, "page_counter_negative_threshold"),
    (1, "1 - 2", False, "page_counter_negative_threshold"),
    (1, 1, True, None),
    ("1u", 1, True, None),
    (2, "1+1", True, None),
    ("1 + 1", "2u", True, None),
    ("(2 & 1) == 0", 1, True, None),
  ],
)
def test_task_tape_progress_typed_uint32_834(inc, wait, valid, expected_code):
  errors = check_kernel_ir(_counter_kernel(inc, wait))
  codes = {e.code for e in errors}
  if valid:
    assert errors == []
  else:
    assert expected_code in codes


def test_task_tape_equivalent_spellings_identical_diagnostics_834():
  assert [e.code for e in check_kernel_ir(_counter_kernel(0, 1))] == [
    e.code for e in check_kernel_ir(_counter_kernel("1-1", 1))
  ]
  assert [e.code for e in check_kernel_ir(_counter_kernel(1, 2))] == [
    e.code for e in check_kernel_ir(_counter_kernel(1, "1+1"))
  ]
  assert [e.code for e in check_kernel_ir(_counter_kernel(2**32, 1))] == [
    e.code for e in check_kernel_ir(_counter_kernel("0x100000000", 1))
  ]


def test_task_tape_accumulated_wraparound_and_symbolic_bounds_834():
  # Two increments whose individual values fit uint32, but whose sum wraps 2**32 -> 0!
  wrap_1cta = _counter_kernel(0x80000000, 1, extra_signals=(0x80000000,), resident_ctas=1)
  assert "task_tape_signal_overflow" in {e.code for e in check_kernel_ir(wrap_1cta)}

  # Across 2 resident CTAs, a single signal of 2**31 can accumulate to 2**32 and wrap!
  wrap_2cta = _counter_kernel(0x80000000, 1, resident_ctas=2)
  assert "task_tape_signal_overflow" in {e.code for e in check_kernel_ir(wrap_2cta)}

  # Non-wrapping control: 0x7FFFFFFF + 0x7FFFFFFF = 0xFFFFFFFE <= 0xFFFFFFFF on 1 CTA.
  nowrap = _counter_kernel(0x7FFFFFFF, 1, extra_signals=(0x7FFFFFFF,), resident_ctas=1)
  assert check_kernel_ir(nowrap) == []

  # Unknown symbolic increment cannot prove positive progress; unknown wait cannot prove upper bound.
  unk_sig = _counter_kernel("unknown_inc", 1)
  unk_sig_codes = {e.code for e in check_kernel_ir(unk_sig)}
  assert "task_tape_unproven_signal" in unk_sig_codes
  assert "task_tape_wait_before_signal" in unk_sig_codes

  unk_wait = _counter_kernel(1, "unknown_wait")
  assert "task_tape_unproven_wait_threshold" in {e.code for e in check_kernel_ir(unk_wait)}

  unguarded_grid = _counter_kernel(1, "gridDim.x", resident_ctas=4)
  assert "task_tape_unproven_wait_threshold" in {e.code for e in check_kernel_ir(unguarded_grid)}

  # Proven bounded symbolic launch count with clamp guard passes when sufficient and fails when insufficient.
  clamp = AssignStmt("parakeet_n_ctas", "(gridDim.x <= 4u ? gridDim.x : 4u)", decl_type="unsigned int", const=True)
  assert check_kernel_ir(_counter_kernel("1u", "parakeet_n_ctas", resident_ctas=4, prefix_stmts=(clamp,))) == []
  assert check_kernel_ir(_counter_kernel("2u", "2 * parakeet_n_ctas", resident_ctas=4, prefix_stmts=(clamp,))) == []
  assert "task_tape_insufficient_prior_signals" in {
    e.code
    for e in check_kernel_ir(_counter_kernel("1u", "parakeet_n_ctas + 1", resident_ctas=4, prefix_stmts=(clamp,)))
  }
  assert "task_tape_insufficient_prior_signals" in {
    e.code
    for e in check_kernel_ir(_counter_kernel("1u", "2 * parakeet_n_ctas", resident_ctas=4, prefix_stmts=(clamp,)))
  }

  # Constant local binding is resolved identically across verifier and emitters.
  cdecl = ScalarDecl("inc_c", scalar_type=UInt32, raw_c_init="2u", const=True)
  assert check_kernel_ir(_counter_kernel("inc_c", "1+1", prefix_stmts=(cdecl,))) == []
  zdecl = ScalarDecl("zero_c", scalar_type=UInt32, raw_c_init="1u - 1u", const=True)
  assert "task_tape_wait_before_signal" in {
    e.code for e in check_kernel_ir(_counter_kernel("zero_c", 1, prefix_stmts=(zdecl,)))
  }


# ---------------------------------------------------------------------------
# #835: Collective Participation Predicates & Barrier Uniformity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  "scope",
  [
    None,
    IssueScope.LANE,
    IssueScope.ELECTED_LEADER,
    IssueScope.SUBGROUP,
    IssueScope.WARPGROUP,
    IssueScope.CTA,
    IssueScope.CTA_PAIR_2SM,
  ],
)
@pytest.mark.parametrize("wrapped_stage", [False, True])
def test_epoch_barrier_participation_all_scopes_direct_and_trailing_835(scope, wrapped_stage):
  args = (EpochBarrierArg("ep"),)
  launch = LaunchContract.from_params(
    args, threads_per_block=128, persistent_grid_ctas=1, has_runtime_separate_fallback=True
  )
  init = ScalarDecl("parakeet_local_epoch", scalar_type=UInt32, raw_c_init="0u")
  barrier = EpochBarrier("ep", "1")
  target_stmt = MegakernelStage(0, "s0", (), barrier_after=barrier) if wrapped_stage else barrier
  node = target_stmt if scope is None else ScopeGuard(scope, (target_stmt,))
  fn = KernelFn("probe", args, (init, node), launch, target=TargetProfile.for_cuda_arch((8, 0), sm_count=108))
  codes = {e.code for e in check_kernel_ir(fn)}
  if scope is None:
    assert codes == set()
  else:
    assert "non_uniform_epoch_barrier" in codes


def test_collective_participation_explicit_predicates_nesting_and_syncthreads_835():
  flag_arg = ScalarArg("flag", UInt32)
  ep_args = (flag_arg, EpochBarrierArg("ep"))
  ep_lc = LaunchContract.from_params(
    ep_args, threads_per_block=128, persistent_grid_ctas=2, has_runtime_separate_fallback=True
  )
  init = ScalarDecl("parakeet_local_epoch", scalar_type=UInt32, raw_c_init="0u")
  ep = EpochBarrier("ep", "2")
  p80 = TargetProfile.for_cuda_arch((8, 0), sm_count=108)

  def _ep_codes(*stmts) -> set[str]:
    return {e.code for e in check_kernel_ir(KernelFn("ep_probe", ep_args, (init, *stmts), ep_lc, target=p80))}

  # Grid-uniform explicit predicates are legal for EpochBarrier.
  assert _ep_codes(ScopeGuard(IssueScope.CTA, (ep,), pred_expr="1")) == set()
  assert _ep_codes(ScopeGuard(IssueScope.CTA, (ep,), pred_expr="flag > 0")) == set()
  assert _ep_codes(ScopeGuard(IssueScope.CTA, (ep,), pred_expr="(2 & 1) == 0")) == set()

  # Thread-divergent, CTA-divergent, and unproven predicates must fail EpochBarrier.
  assert "non_uniform_epoch_barrier" in _ep_codes(ScopeGuard(IssueScope.CTA, (ep,), pred_expr="threadIdx.x == 0"))
  assert "non_uniform_epoch_barrier" in _ep_codes(ScopeGuard(IssueScope.CTA, (ep,), pred_expr="blockIdx.x == 0"))
  assert "non_uniform_epoch_barrier" in _ep_codes(ScopeGuard(IssueScope.CTA, (ep,), pred_expr="unknown_local"))

  # Nested uniform IfBranch inside a single-issuer ScopeGuard MUST NOT clear non-uniformity!
  assert "non_uniform_epoch_barrier" in _ep_codes(ScopeGuard(IssueScope.CTA, (IfBranch("1", (ep,), uniform=True),)))
  # Thread-divergent ReturnGuard or ForLoop before/around EpochBarrier must fail.
  assert "non_uniform_epoch_barrier" in _ep_codes(ReturnGuard("threadIdx.x == 0"), ep)
  assert "non_uniform_epoch_barrier" in _ep_codes(ForLoop("i", "0", "threadIdx.x", "1", body=(ep,)))
  assert "non_uniform_epoch_barrier" in _ep_codes(ForLoop("i", "0", "blockIdx.x", "1", body=(ep,)))

  # Full-block SyncThreads inside implicit ScopeGuards, thread-divergent guards, or partial WarpRole must fail,
  # while CTA-uniform blockIdx.x predicate is legal for intra-CTA SyncThreads.
  s_args = (flag_arg,)
  s_lc = LaunchContract.from_params(s_args, threads_per_block=128)

  def _sync_codes(*stmts) -> set[str]:
    return {e.code for e in check_kernel_ir(KernelFn("sync_probe", s_args, stmts, s_lc, target=p80))}

  assert _sync_codes(SyncThreads()) == set()
  assert _sync_codes(ScopeGuard(IssueScope.CTA, (SyncThreads(),), pred_expr="blockIdx.x == 0")) == set()
  for sc in (IssueScope.LANE, IssueScope.CTA, IssueScope.WARPGROUP, IssueScope.ELECTED_LEADER):
    assert "non_uniform_sync_threads" in _sync_codes(ScopeGuard(sc, (SyncThreads(),)))
  assert "non_uniform_sync_threads" in _sync_codes(
    ScopeGuard(IssueScope.CTA, (SyncThreads(),), pred_expr="threadIdx.x < 64")
  )
  assert "non_uniform_sync_threads" in _sync_codes(ReturnGuard("threadIdx.x >= 32"), SyncThreads())
  assert "non_uniform_sync_threads" in _sync_codes(ForLoop("i", "0", "threadIdx.x", "1", body=(SyncThreads(),)))
  p90 = TargetProfile.for_cuda_arch((9, 0), sm_count=132)
  ws = WarpSpecialize(
    roles=(
      WarpRole("r0", (0, 2), reg_budget=64, body=(SyncThreads(),)),
      WarpRole("r1", (2, 4), reg_budget=64, body=()),
    )
  )
  assert "non_uniform_sync_threads" in {
    e.code for e in check_kernel_ir(KernelFn("ws_sync", s_args, (ws,), s_lc, target=p90))
  }


# ---------------------------------------------------------------------------
# #836: Shared Counted-Loop Semantics (Verifier, Direct PTX, and CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  "start,stop,step",
  [
    (0, 4, 2),
    (4, 0, -2),
    (3, 0, -1),
    (1, 0, -3),
    (3, 1, 1),
    (0, 3, -1),
    (0, 0, 1),
    (0, 0, -1),
    (-2, 3, 2),
    (3, -2, -2),
    (INT64_MAX - 2, INT64_MAX, 1),
    (INT64_MAX - 2, INT64_MAX, 2),
    (INT64_MIN + 2, INT64_MIN, -1),
    (INT64_MIN + 2, INT64_MIN, -2),
  ],
)
@pytest.mark.parametrize("inclusive", [False, True])
def test_for_loop_direct_ptx_and_verifier_trip_counts_836(start, stop, step, inclusive):
  def loop(body):
    return ForLoop("i", ir.Const(start, I), ir.Const(stop, I), ir.Const(step, I), body=(body,), inclusive=inclusive)

  # Exact mathematical trip count without overflowing finite int64 stop +- 1.
  if step > 0:
    span = (stop - start + 1) if inclusive else (stop - start)
    expected = (span + step - 1) // step if span > 0 else 0
  else:
    span = (start - stop + 1) if inclusive else (start - stop)
    expected = (span + (-step) - 1) // (-step) if span > 0 else 0

  plan = analyze_for_loop(loop(IRStmtBlock(())))
  assert (plan.min_trips, plan.max_trips) == (expected, expected)
  assert _count_writes_ptx(loop, max_steps=20_000) == expected


@pytest.mark.parametrize("inclusive", [False, True])
@pytest.mark.parametrize(
  "start,stop,step,expected_excl,expected_incl",
  [
    (0, 5, 2, 3, 3),
    (0, 4, 2, 2, 3),
    (4, 0, -2, 2, 3),
    (3, 0, -1, 3, 4),
    (1, 0, -3, 1, 1),
    (0, 3, -1, 0, 0),
    (3, 0, 1, 0, 0),
    (0, 5, 0, 0, 0),  # Dynamic zero step MUST exit immediately (0 trips)!
    (5, 0, 0, 0, 0),
  ],
)
def test_for_loop_dynamic_step_and_zero_guard_ptx_836(start, stop, step, inclusive, expected_excl, expected_incl):
  s_v = ir.Var("s", I)
  e_v = ir.Var("e", I)
  st_v = ir.Var("st", I)
  extra = (
    ScalarArg("s", I, var=s_v),
    ScalarArg("e", I, var=e_v),
    ScalarArg("st", I, var=st_v),
  )

  def loop(body):
    return ForLoop("i", s_v, e_v, st_v, body=(body,), inclusive=inclusive)

  expected = expected_incl if inclusive else expected_excl
  assert _count_writes_ptx(loop, extra_params=extra, extra_raw_args=[start, stop, step], max_steps=20_000) == expected


def test_for_loop_zero_step_static_rejection_and_cp_async_dominance_836():
  p80 = TargetProfile.for_cuda_arch((8, 0), sm_count=108)
  args = (BufferArg("x", Float32),)
  lc = LaunchContract.from_params(args, threads_per_block=128, static_smem_bytes=4096)
  ss = (SharedStage("sh", align_bytes=16, byte_budget=4096),)

  # Static zero steps (literal int, string, or C expression) are rejected by verifier and declined by Direct PTX.
  for zero_step in (ir.Const(0, I), "0", "1 - 1"):
    fn_zero = KernelFn("zloop", args, (ForLoop("i", "0", "4", zero_step, body=()),), lc, target=p80)
    assert "for_loop_zero_step" in {e.code for e in check_kernel_ir(fn_zero)}
    with pytest.raises(PtxUnsupported):
      emit_ptx_from_kernel_fn(fn_zero, arch="sm_80", verify=False)

  # Negative string steps work identically across verifier, CUDA, and Direct PTX.
  fn_desc_ok = KernelFn(
    "desc_cp",
    args,
    (ForLoop("i", "3", "0", "-1LL", body=(CpAsyncCopy("sh", "x"),)), CpAsyncCommit()),
    lc,
    target=p80,
    shared_stages=ss,
  )
  assert check_kernel_ir(fn_desc_ok) == []
  cuda_src = emit_cuda_kernel(fn_desc_ok, cuda_mod.CudaEmitter(), cuda_mod.PRELUDE)
  assert "i > 0" in cuda_src and "--i" in cuda_src

  fn_desc_zero = KernelFn(
    "desc_zero_cp",
    args,
    (ForLoop("i", "0", "3", "-1LL", body=(CpAsyncCopy("sh", "x"),)), CpAsyncCommit()),
    lc,
    target=p80,
    shared_stages=ss,
  )
  assert "empty_cp_async_commit" in {e.code for e in check_kernel_ir(fn_desc_zero)}


# ---------------------------------------------------------------------------
# #837: True C Precedence, Signedness, Chained Comparisons, Short-Circuiting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  "predicate,writes",
  [
    ("2 & 1 == 0", 0),
    ("2 & (1 == 0)", 0),
    ("(2 & 1) == 0", 1),
    ("2 ^ 2 == 1", 1),
    ("2 ^ (2 == 1)", 1),
    ("(2 ^ 2) == 1", 0),
    ("1 | 2 == 0", 1),
    ("(1 | 2) == 0", 0),
    ("2 & 2 < 3", 0),
    ("(2 & 2) < 3", 1),
    ("!2 == 1", 0),
    ("!(2 == 1)", 1),
    ("0 == 0 == 1", 1),
    ("3 > 2 > 1", 0),
    ("2 > 1 > 0", 1),
    ("-1 < 0", 1),
    ("-1 < 0u", 0),
    ("(1 << 2) == 4", 1),
    ("1 << 2 == 4", 1),
    ("0 && (1 / 0)", 0),
    ("1 || (1 / 0)", 1),
  ],
)
def test_c_precedence_and_signedness_ptx_837(predicate, writes):
  def guard(write):
    return ScopeGuard(IssueScope.CTA, (write,), pred_expr=predicate)

  assert _count_writes_ptx(guard) == writes


@pytest.mark.parametrize(
  "predicate,x_val,expected",
  [
    ("x & 1 == 0", 0, 0),
    ("x & 1 == 0", 2, 0),
    ("x & 1 == 0", 3, 0),
    ("(x & 1) == 0", 2, 1),
    ("(x & 1) == 0", 3, 0),
    ("x ^ 2 == 1", 2, 1),
    ("(x ^ 2) == 1", 2, 0),
    ("(x ^ 2) == 1", 3, 1),
    ("!x == 1", 0, 1),
    ("!x == 1", 2, 0),
    ("x > 2 > 1", 10, 0),
    ("x > 2 > 0", 10, 1),
    ("x < 0", -1, 1),
    ("x < 0u", -1, 0),
    ("x == 0 || (10 / x) > 2", 0, 1),
    ("x == 0 || (10 / x) > 2", 2, 1),
    ("x == 0 || (10 / x) > 2", 5, 0),
    ("x != 0 && (10 / x) > 2", 0, 0),
    ("x != 0 && (10 / x) > 2", 2, 1),
    ("x != 0 && (10 / x) > 2", 5, 0),
  ],
)
def test_c_precedence_dynamic_signed_param_and_short_circuit_837(predicate, x_val, expected):
  xv = ir.Var("x", Int32)

  def guard(write):
    return ScopeGuard(IssueScope.CTA, (write,), pred_expr=predicate)

  assert (
    _count_writes_ptx(
      guard,
      extra_params=(ScalarArg("x", Int32, var=xv),),
      extra_raw_args=[x_val],
    )
    == expected
  )


def test_c_precedence_thread_id_per_lane_and_verifier_agreement_837():
  # Non-constant threadIdx.x predicate across 32 lanes:
  # `threadIdx.x & 1 == 0` groups as `threadIdx.x & (1 == 0)` == 0 for ALL lanes,
  # while `(threadIdx.x & 1) == 0` is true for the 16 even lanes!
  out_v = ir.Var("out", BufType(Int64))
  args = (BufferArg("out", Int64, var=out_v, written=True),)
  lc = LaunchContract.from_params(args, threads_per_block=32)
  p80 = TargetProfile.for_cuda_arch((8, 0))
  tid_v = ir.Var("tid_i64", Int64)
  for pred, expected_sum in (("threadIdx.x & 1 == 0", 0), ("(threadIdx.x & 1) == 0", 16)):
    fn = KernelFn(
      "lane_pred",
      args,
      (
        ScalarDecl(tid_v, scalar_type=Int64, raw_c_init="(long long)threadIdx.x"),
        ScopeGuard(
          IssueScope.CTA,
          (IRStmtBlock((ir.Store(out_v, tid_v, ir.Const(1, I)),)),),
          pred_expr=pred,
        ),
      ),
      lc,
      target=p80,
    )
    ptx = emit_ptx_from_kernel_fn(fn, arch="sm_80")
    verify_ptx(ptx)
    out = np.zeros(32, dtype=np.int64)
    _run_ptx_cta_collectives(ptx, [out], block=32)
    assert int(out.sum()) == expected_sum

  # Verifier CpAsyncCopy predicate dominance must use the exact same C precedence!
  x_args = (BufferArg("x", Float32),)
  x_lc = LaunchContract.from_params(x_args, threads_per_block=128, static_smem_bytes=4096)
  ss = (SharedStage("sh", align_bytes=16, byte_budget=4096),)
  fn_false_pred = KernelFn(
    "cp_c_false",
    x_args,
    (CpAsyncCopy("sh", "x", pred_expr="2 & 1 == 0"), CpAsyncCommit()),
    x_lc,
    target=p80,
    shared_stages=ss,
  )
  assert "empty_cp_async_commit" in {e.code for e in check_kernel_ir(fn_false_pred)}
  fn_true_pred = KernelFn(
    "cp_c_true",
    x_args,
    (CpAsyncCopy("sh", "x", pred_expr="(2 & 1) == 0"), CpAsyncCommit()),
    x_lc,
    target=p80,
    shared_stages=ss,
  )
  assert check_kernel_ir(fn_true_pred) == []

  # Unrepresentable C expressions cleanly decline direct PTX emission and fall back via plan dispatch.
  for bad_pred in ("foo(1)", "1.5 < 2.0", "x = 1"):
    bad_fn = KernelFn(
      "bad_pred",
      args,
      (
        ScopeGuard(
          IssueScope.CTA, (IRStmtBlock((ir.Store(out_v, ir.Const(0, I), ir.Const(1, I)),)),), pred_expr=bad_pred
        ),
      ),
      lc,
      target=p80,
    )
    with pytest.raises(PtxUnsupported):
      emit_ptx_from_kernel_fn(bad_fn, arch="sm_80")
    dummy_loop = ir.ParLoop(
      ir.Const(1, I), ir.Const(1, I), ir.Var("c", I), ir.Var("s", I), ir.Var("e", I), [], ir.Scope("p")
    )
    plan = KernelPlan(
      loop=dummy_loop,
      source="",
      scalars=[],
      bufs=[out_v],
      written={out_v.uid},
      errors=[],
      extra={"kernel_fn": bad_fn, "kernel_fn_executable": True},
    )
    assert try_emit_ptx_entry_from_plan(plan, arch="sm_80") is None


@_SKIP_NON_POSIX
def test_c_precedence_and_for_loop_differential_against_compiled_c_oracle(tmp_path):
  cxx = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
  if cxx is None:
    pytest.skip("no C++ compiler available for compiled C oracle")

  # Compare Direct PTX + interpreter against an actual compiled C++ binary for tricky C precedence
  # expressions and ascending/descending/inclusive/dynamic ForLoop counts.
  exprs = [
    "2 & 1 == 0",
    "2 & (1 == 0)",
    "(2 & 1) == 0",
    "2 ^ 2 == 1",
    "2 ^ (2 == 1)",
    "(2 ^ 2) == 1",
    "1 | 2 == 0",
    "(1 | 2) == 0",
    "!2 == 1",
    "!(2 == 1)",
    "0 == 0 == 1",
    "3 > 2 > 1",
    "-1 < 0",
    "-1 < 0u",
    "x & 1 == 0",
    "(x & 1) == 0",
    "x ^ 2 == 1",
    "!x == 1",
    "x > 2 > 1",
    "x < 0",
    "x < 0u",
    "x == 0 || (10 / x) > 2",
    "x != 0 && (10 / x) > 2",
  ]
  x_samples = [-1, 0, 2, 3, 10]
  lines = ["#include <cstdio>", "int main() {"]
  for x in x_samples:
    lines.append(f"  {{ int x = {x};")
    for idx, e in enumerate(exprs):
      lines.append(f'    std::printf("E {x} {idx} %d\\n", ({e}) ? 1 : 0);')
    lines.append("  }")
  lines.append("  return 0;\n}")
  src_path = tmp_path / "c_oracle.cpp"
  bin_path = tmp_path / "c_oracle"
  src_path.write_text("\n".join(lines), encoding="utf-8")
  subprocess.run([cxx, "-std=c++17", "-Wno-parentheses", str(src_path), "-o", str(bin_path)], check=True)
  res = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)

  oracle: dict[tuple[int, int], int] = {}
  for ln in res.stdout.splitlines():
    _, xs, is_, vs = ln.split()
    oracle[(int(xs), int(is_))] = int(vs)

  xv = ir.Var("x", Int32)
  for idx, e in enumerate(exprs):

    def guard(write, pred=e):
      return ScopeGuard(IssueScope.CTA, (write,), pred_expr=pred)

    for x in x_samples:
      got = _count_writes_ptx(guard, extra_params=(ScalarArg("x", Int32, var=xv),), extra_raw_args=[x])
      assert got == oracle[(x, idx)], f"mismatch for `{e}` at x={x}: ptx={got} != c={oracle[(x, idx)]}"

  # Differential check of CUDA-emitted ForLoop C++ source vs Direct PTX vs Python reference.
  s_v = ir.Var("s", I)
  e_v = ir.Var("e", I)
  st_v = ir.Var("st", I)
  y_v = ir.Var("y", BufType(Int64))
  f_params = (
    BufferArg(y_v.name, Int64, var=y_v, written=True),
    ScalarArg(s_v.name, I, var=s_v),
    ScalarArg(e_v.name, I, var=e_v),
    ScalarArg(st_v.name, I, var=st_v),
  )
  f_lc = LaunchContract.from_params(f_params, threads_per_block=32)
  zero = ir.Const(0, I)
  inc_stmt = IRStmtBlock((ir.Store(y_v, zero, ir.Prim("add", (ir.Load(y_v, zero), ir.Const(1, I)), I)),))
  loop_cases = [
    (0, 4, 2),
    (4, 0, -2),
    (3, 0, -1),
    (1, 0, -3),
    (3, 1, 1),
    (0, 3, -1),
    (0, 5, 0),
    (5, 0, 0),
  ]
  sim_hdr = "#include <cstdio>\n#define __global__\n#define __launch_bounds__(x)\n"
  cuda_fns: list[str] = [sim_hdr]
  for incl in (False, True):
    fn_dyn = KernelFn(
      f"loop_dyn_{int(incl)}",
      f_params,
      (ForLoop("i", s_v, e_v, st_v, body=(inc_stmt,), inclusive=incl, declare_var=True),),
      f_lc,
      target=TargetProfile.for_cuda_arch((8, 0)),
    )
    cuda_fns.append(emit_cuda_kernel(fn_dyn, cuda_mod.CudaEmitter(), ""))
  cuda_fns.append("int main() {")
  for incl in (False, True):
    for a, b, c in loop_cases:
      cuda_fns.append(f"  {{ long long y = 0; loop_dyn_{int(incl)}(&y, {a}LL, {b}LL, {c}LL);")
      cuda_fns.append(f'    std::printf("L {int(incl)} {a} {b} {c} %lld\\n", y); }}')
  cuda_fns.append("  return 0;\n}")
  loop_src = tmp_path / "cuda_loop_oracle.cpp"
  loop_bin = tmp_path / "cuda_loop_oracle"
  loop_src.write_text("\n".join(cuda_fns), encoding="utf-8")
  subprocess.run([cxx, "-std=c++17", str(loop_src), "-o", str(loop_bin)], check=True)
  loop_res = subprocess.run([str(loop_bin)], check=True, capture_output=True, text=True)
  for ln in loop_res.stdout.splitlines():
    _, incl_s, a_s, b_s, c_s, got_s = ln.split()
    incl_b, a, b, c, got_cuda = bool(int(incl_s)), int(a_s), int(b_s), int(c_s), int(got_s)
    if c == 0:
      want = 0
    elif c > 0:
      span = (b - a + 1) if incl_b else (b - a)
      want = (span + c - 1) // c if span > 0 else 0
    else:
      span = (a - b + 1) if incl_b else (a - b)
      want = (span + (-c) - 1) // (-c) if span > 0 else 0
    assert got_cuda == want, f"CUDA ForLoop mismatch ({a},{b},{c},incl={incl_b}): {got_cuda} != {want}"


# ---------------------------------------------------------------------------
# #844: Unified Memory Scope Resolution for Complete Sync Operations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  "scope,arch,cc", [("gpu", "sm_80", (8, 0)), ("sys", "sm_80", (8, 0)), ("cluster", "sm_90a", (9, 0))]
)
def test_page_counter_scope_ptx_and_cuda_qualifiers_844(scope, arch, cc):
  fn = _counter_kernel(1, 1, arg_scope=scope, cc=cc)
  assert check_kernel_ir(fn) == []

  ptx = emit_ptx_from_kernel_fn(fn, arch=arch)
  verify_ptx(ptx)
  ops = [
    s.strip().split()[0].rstrip(";")
    for s in ptx.splitlines()
    if s.strip().startswith(("fence.", "atom.", "ld.global."))
  ]
  assert any("acquire" in op and scope in op.split(".") for op in ops), ops
  assert any(("release" in op or "acq_rel" in op) and scope in op.split(".") for op in ops), ops
  assert any(op.startswith("atom.") and scope in op.split(".") for op in ops), ops
  assert any(op.startswith("fence.") and scope in op.split(".") for op in ops), ops

  cuda_src = emit_cuda_kernel(fn, cuda_mod.CudaEmitter(), cuda_mod.PRELUDE)
  expected_sig = {
    "gpu": "parakeet_page_signal(",
    "sys": "parakeet_page_signal_sys(",
    "cluster": "parakeet_page_signal_cluster(",
  }[scope]
  expected_wt = {
    "gpu": "parakeet_page_wait(",
    "sys": "parakeet_page_wait_sys(",
    "cluster": "parakeet_page_wait_cluster(",
  }[scope]
  assert expected_sig in cuda_src
  assert expected_wt in cuda_src


def test_epoch_barrier_sys_scope_ptx_and_cuda_844():
  args = (EpochBarrierArg("ep"),)
  lc = LaunchContract.from_params(
    args, threads_per_block=128, persistent_grid_ctas=1, has_runtime_separate_fallback=True
  )
  init = ScalarDecl("parakeet_local_epoch", scalar_type=UInt32, raw_c_init="0u")
  fn_sys = KernelFn(
    "ep_sys",
    args,
    (init, EpochBarrier("ep", "1", scope="sys")),
    lc,
    target=TargetProfile.for_cuda_arch((8, 0), sm_count=108),
  )
  assert check_kernel_ir(fn_sys) == []
  ptx = emit_ptx_from_kernel_fn(fn_sys, arch="sm_80")
  verify_ptx(ptx)
  assert "fence.acq_rel.sys;" in ptx
  assert "atom.acq_rel.sys.global.add.u32" in ptx
  assert "atom.release.sys.global.exch.b32" in ptx
  assert "ld.global.acquire.sys.b32" in ptx
  assert ".gpu" not in ptx
  cuda_src = emit_cuda_kernel(fn_sys, cuda_mod.CudaEmitter(), cuda_mod.PRELUDE)
  assert "parakeet_grid_epoch_barrier_dual_sys(" in cuda_src


def test_page_counter_scope_inconsistency_cluster_capabilities_and_ptx_check_844():
  # Declaration vs barrier scope mismatch must be diagnosed statically.
  assert "page_counter_scope_mismatch" in {
    e.code for e in check_kernel_ir(_counter_kernel(1, 1, arg_scope="gpu", sig_scope="sys", wait_scope="sys"))
  }
  assert "page_counter_scope_mismatch" in {
    e.code for e in check_kernel_ir(_counter_kernel(1, 1, arg_scope="sys", sig_scope="gpu", wait_scope="sys"))
  }
  assert "page_counter_invalid_scope" in {e.code for e in check_kernel_ir(_counter_kernel(1, 1, arg_scope="cta"))}

  # Cluster scope on sm_80 and consumer Blackwell sm_120 must fail verification AND decline direct PTX.
  for bad_cc, bad_arch in (((8, 0), "sm_80"), ((12, 0), "sm_120a")):
    fn_bad = _counter_kernel(1, 1, arg_scope="cluster", cc=bad_cc)
    assert "page_counter_cluster_unsupported_target" in {e.code for e in check_kernel_ir(fn_bad)}
    with pytest.raises(PtxUnsupported):
      emit_ptx_from_kernel_fn(fn_bad, arch=bad_arch, verify=False)

    # Plan dispatcher cleanly returns None (allowing CUDA fallback) when direct PTX declines.
    dummy_loop = ir.ParLoop(
      ir.Const(1, I), ir.Const(1, I), ir.Var("c", I), ir.Var("s", I), ir.Var("e", I), [], ir.Scope("p")
    )
    fn_for_plan = replace(fn_bad, target=TargetProfile.for_cuda_arch((9, 0), sm_count=132))
    plan = KernelPlan(
      loop=dummy_loop,
      source="",
      scalars=[],
      bufs=[],
      written=set(),
      errors=[],
      extra={"kernel_fn": fn_for_plan, "kernel_fn_executable": True},
    )
    assert try_emit_ptx_entry_from_plan(plan, arch=bad_arch) is None

  # Cluster scope on sm_90 with resident_ctas > cluster_size cannot synchronize CTAs across clusters.
  fn_multi_cluster = _counter_kernel(1, 1, arg_scope="cluster", resident_ctas=4, cluster_shape=(1, 1, 1), cc=(9, 0))
  assert "page_counter_cluster_scope_exceeds_cluster" in {e.code for e in check_kernel_ir(fn_multi_cluster)}

  # Cluster scope on sm_90 with matching cluster_shape=(4,1,1) and valid non-cluster fallback passes!
  fb_gpu = _counter_kernel(1, 1, arg_scope="gpu", resident_ctas=4, cluster_shape=(1, 1, 1), cc=(9, 0))
  fn_cluster_ok = _counter_kernel(
    1, 1, arg_scope="cluster", resident_ctas=4, cluster_shape=(4, 1, 1), cc=(9, 0), fallback_variant=fb_gpu
  )
  assert check_kernel_ir(fn_cluster_ok) == []

  # Static PTX validator rejects .cluster memory ops on sm_80 and sm_120a.
  for bad_tgt, ver in (("sm_80", "7.8"), ("sm_120a", "8.7")):
    bad_ptx = (
      f".version {ver}\n.target {bad_tgt}\n.address_size 64\n"
      ".visible .entry k(\n  .param .u64 p\n)\n{\n"
      "  .reg .b32 %r0;\n  .reg .b64 %rd0;\n"
      "  ld.param.u64 %rd0, [p];\n"
      "  fence.acq_rel.cluster;\n"
      "  atom.release.cluster.global.add.u32 %r0, [%rd0], 1;\n"
      "  ld.global.acquire.cluster.b32 %r0, [%rd0];\n"
      "  ret;\n}\n"
    )
    errs = ptx_check(bad_ptx)
    assert len(errs) >= 3, errs


@_SKIP_NON_POSIX
@pytest.mark.parametrize("hardware", [False, True])
def test_lexical_bindings_ptx_match_host_cpp(tmp_path, hardware):
  from parakeet.backends.kernel_ir import BlockScope

  if hardware:
    if os.environ.get("PARAKEET_CUDA_SIMULATE") == "1":
      pytest.skip("requires a physical NVIDIA GPU")
    cp = pytest.importorskip("cupy")
    try:
      devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
      devices = 0
    if not devices or int(cp.cuda.Device().compute_capability) < 80:
      pytest.skip("requires SM80 or newer")

  cxx = shutil.which("clang++") or shutil.which("g++")
  if not cxx:
    pytest.skip("host C++ compiler unavailable")

  def decl(name, value, dtype=Int64):
    return ScalarDecl(name, raw_c_init=str(value), scalar_type=dtype)

  cases = [
    (BlockScope((decl("j", 2),)), 1),
    (BlockScope((decl("n", 2),)), 1),
    (BlockScope((decl("n", 2, Int32),)), 1),
    (ForLoop("n", "2", "3", "1", body=(), declare_var=True), 1),
    (BlockScope((AssignStmt("n", "2"),)), 0),
    (IfBranch("0", (AssignStmt("n", "2"),)), 1),
    (IfBranch("1", (AssignStmt("n", "2"),)), 0),
    (IfBranch("0", (AssignStmt("n", "2"),), (AssignStmt("n", "1"),)), 1),
    (IfBranch("1", (decl("n", 2),), (AssignStmt("n", "2"),)), 1),
    (ForLoop("i", "0", "2", "1", body=(ForLoop("n", "0", "2", "1", body=(), declare_var=True),), declare_var=True), 1),
    (BlockScope((AssignStmt("j", "n", decl_type=Int64), AssignStmt("j", "2"))), 1),
  ]
  source = ["#include <cstdio>\n#define __global__\n#define __launch_bounds__(x)\n"]
  calls = []
  for i, (middle, expected) in enumerate(cases):
    y = ir.Var("y", BufType(Int64))
    args = (BufferArg(y.name, Int64, var=y, written=True),)
    store = IRStmtBlock((ir.Store(y, ir.Const(0, I), ir.Const(1, I)),))
    body = BlockScope((decl("n", 1), middle, IfBranch("n == 1", (store,))))
    fn = KernelFn(
      f"scope_{i}",
      args,
      (body,),
      LaunchContract.from_params(args, threads_per_block=1),
      target=TargetProfile.for_cuda_arch((8, 0)),
    )
    ptx = emit_ptx_from_kernel_fn(fn, arch="sm_80")
    verify_ptx(ptx)
    actual = np.zeros(1, dtype=np.int64)
    if hardware:
      buf = cp.zeros(1, dtype=cp.int64)
      module = cp.cuda.Module()
      module.load(ptx.encode() + b"\0")
      module.get_function(fn.name)((1,), (1,), (buf,))
      actual = cp.asnumpy(buf)
    else:
      _run_ptx_cta_collectives(ptx, [actual], block=1)
    assert actual[0] == expected, middle
    source.append(emit_cuda_kernel(fn, cuda_mod.CudaEmitter(), ""))
    calls.append(f'{{long long y = 0; scope_{i}(&y); std::printf("%lld\\n", y);}}')
  src = tmp_path / "scope.cpp"
  exe = tmp_path / "scope"
  src.write_text("\n".join([*source, "int main() {", *calls, "}"]), encoding="utf8")
  subprocess.run([cxx, "-std=c++17", str(src), "-o", str(exe)], check=True)
  out = subprocess.check_output([str(exe)], text=True)
  assert list(map(int, out.split())) == [expected for _, expected in cases]
