"""Single pre-emission ``O(nodes)`` static verifier for typed GPU :mod:`kernel_ir` (#761).

Runs before printing any CUDA C++, Direct PTX, or Metal source text, catching
ABI/launch mismatches, hardware capacity overflows, TMEM lifecycle leaks,
multi-role register overflows, async pipeline hazards, Split-K propagation bugs,
and persistent megakernel deadlock/residency/ordering violations by construction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..syntax import ir
from .gpu_schedule import compute_ctas_per_sm_py, cuda_sm_occupancy_limits
from .kernel_ir import (
  BlockScope,
  BufferArg,
  CheckGuardBlock,
  ClcQueryCancel,
  ClcTryCancel,
  ClusterPeerOp,
  CpAsyncCommit,
  CpAsyncCopy,
  EpochBarrier,
  EpochBarrierArg,
  FloatBitNeIf,
  ForLoop,
  GridStrideLoop,
  IfBranch,
  IssueScope,
  KernelFn,
  KernelStmt,
  MbarrierArrive,
  MbarrierChannel,
  MbarrierWait,
  MegakernelStage,
  MegakernelTaskTape,
  PageCounterArg,
  PageCounterBarrier,
  ReturnGuard,
  RingPipeline,
  ScalarArg,
  ScopeGuard,
  SharedArrayDecl,
  TensorMapArg,
  TileContract,
  TmaLoad,
  TmaPrefetch,
  TmaReduce,
  TmaStore,
  TmemAlloc,
  TmemCopy,
  TmemDealloc,
  TmemLoad,
  TmemStore,
  WarpSpecialize,
  WhileLoop,
  WorkQueueArg,
  walk_kernel_stmts,
)

OPTIN_SMEM_THRESHOLD_BYTES = 48 * 1024
MAX_REGS_PER_THREAD_CUDA = 255


@dataclass(frozen=True)
class KernelVerifyError:
  """One structured static verification failure on a :class:`KernelFn`."""

  code: str
  message: str
  kernel_name: str = ""

  def __str__(self) -> str:
    prefix = f"[{self.kernel_name}] " if self.kernel_name else ""
    return f"{prefix}{self.code}: {self.message}"


class KernelVerificationError(ValueError):
  """Raised when :func:`verify_kernel_ir` finds one or more static violations."""

  def __init__(self, errors: Sequence[KernelVerifyError]) -> None:
    self.errors = tuple(errors)
    summary = "\n".join(f"  - {e}" for e in self.errors)
    super().__init__(f"KernelIR static verification failed with {len(self.errors)} error(s):\n{summary}")


def _is_power_of_two(n: int) -> bool:
  return n > 0 and (n & (n - 1)) == 0


def _err(out: list[KernelVerifyError], fn: KernelFn, code: str, msg: str) -> None:
  out.append(KernelVerifyError(code=code, message=msg, kernel_name=fn.name))


# ---------------------------------------------------------------------------
# Path-sensitive checks (TMEM lifecycle & CpAsync non-empty commit dominance)
# ---------------------------------------------------------------------------


def _check_tmem_paths(
  stmts: Sequence[KernelStmt],
  live: dict[str, tuple[int, int, int]],
  fn: KernelFn,
  errors: list[KernelVerifyError],
  *,
  tmem_max_cols: int,
  tmem_min_alloc: int,
) -> tuple[dict[str, tuple[int, int, int]], bool]:
  """Walk ``stmts`` tracking live TMEM allocations ``name -> (total_cols, cta_group, acc_stages)``.

  Returns ``(exit_live_map, always_returns)``. Reports leaks across early
  ``ReturnGuard`` or end-of-kernel paths, double frees, out-of-bounds slices,
  capacity overflow, and granularity violations.
  """
  cur = dict(live)
  for st in stmts:
    if isinstance(st, TmemAlloc):
      if st.alloc_name in cur:
        _err(errors, fn, "tmem_duplicate_alloc", f"TMEM allocation `{st.alloc_name}` already live")
      if st.cols <= 0 or (tmem_min_alloc > 0 and (st.cols < tmem_min_alloc or st.cols % tmem_min_alloc != 0)):
        _err(
          errors,
          fn,
          "tmem_alloc_granularity",
          f"TMEM allocation `{st.alloc_name}` cols={st.cols} must be a positive multiple of {tmem_min_alloc}",
        )
      if st.cols > 0 and not _is_power_of_two(st.cols):
        _err(
          errors,
          fn,
          "tmem_alloc_pow2",
          f"TMEM allocation `{st.alloc_name}` cols={st.cols} must be a power of two",
        )
      if st.cta_group not in (1, 2):
        _err(errors, fn, "tmem_cta_group", f"TMEM allocation `{st.alloc_name}` invalid cta_group={st.cta_group}")
      if st.acc_stages < 1:
        _err(errors, fn, "tmem_acc_stages", f"TMEM allocation `{st.alloc_name}` acc_stages={st.acc_stages} < 1")
      if st.scale_factor_cols < 0:
        _err(
          errors,
          fn,
          "tmem_scale_cols",
          f"TMEM allocation `{st.alloc_name}` negative scale_factor_cols={st.scale_factor_cols}",
        )
      total_cols = max(0, st.cols) * max(1, st.acc_stages) + max(0, st.scale_factor_cols)
      cur[st.alloc_name] = (total_cols, st.cta_group, max(1, st.acc_stages))
      live_sum = sum(c for c, _, _ in cur.values())
      if tmem_max_cols > 0 and live_sum > tmem_max_cols:
        _err(
          errors,
          fn,
          "tmem_capacity_overflow",
          f"live TMEM columns ({live_sum}) exceed target limit ({tmem_max_cols})",
        )
    elif isinstance(st, (TmemLoad, TmemStore, TmemCopy)):
      sl = st.tmem_slice
      entry = cur.get(sl.alloc_name)
      if entry is None:
        _err(
          errors,
          fn,
          "tmem_use_unallocated",
          f"{type(st).__name__} references non-live TMEM allocation `{sl.alloc_name}`",
        )
      else:
        total_cols, alloc_cg, _ = entry
        if sl.col_off < 0 or sl.width <= 0 or (sl.col_off + sl.width) > total_cols:
          _err(
            errors,
            fn,
            "tmem_slice_oob",
            f"TmemSlice({sl.alloc_name}, off={sl.col_off}, width={sl.width}) exceeds allocated {total_cols} cols",
          )
        if isinstance(st, TmemCopy) and st.cta_group != alloc_cg:
          _err(
            errors,
            fn,
            "tmem_cta_group_mismatch",
            f"TmemCopy cta_group={st.cta_group} does not match TmemAlloc `{sl.alloc_name}` cta_group={alloc_cg}",
          )
    elif isinstance(st, TmemDealloc):
      entry = cur.get(st.alloc_name)
      if entry is None:
        _err(
          errors,
          fn,
          "tmem_double_or_unallocated_dealloc",
          f"TmemDealloc(`{st.alloc_name}`) has no matching live TmemAlloc",
        )
      else:
        _, alloc_cg, _ = entry
        if st.cta_group != alloc_cg:
          _err(
            errors,
            fn,
            "tmem_dealloc_cta_group_mismatch",
            f"TmemDealloc(`{st.alloc_name}`) cta_group={st.cta_group} != TmemAlloc cta_group={alloc_cg}",
          )
        del cur[st.alloc_name]
    elif isinstance(st, ReturnGuard):
      if cur:
        leaked = ", ".join(sorted(cur))
        _err(
          errors,
          fn,
          "tmem_leak_early_return",
          f"early ReturnGuard leaks live TMEM allocation(s) without TmemDealloc: {leaked}",
        )
    elif isinstance(st, IfBranch):
      then_live, _ = _check_tmem_paths(
        st.then_body, cur, fn, errors, tmem_max_cols=tmem_max_cols, tmem_min_alloc=tmem_min_alloc
      )
      else_live, _ = (
        _check_tmem_paths(st.else_body, cur, fn, errors, tmem_max_cols=tmem_max_cols, tmem_min_alloc=tmem_min_alloc)
        if st.else_body
        else (dict(cur), False)
      )
      if set(then_live) != set(else_live):
        diff = sorted(set(then_live) ^ set(else_live))
        _err(
          errors,
          fn,
          "tmem_branch_leak",
          f"divergent IfBranch leaves unbalanced TMEM allocation(s) across branches: {', '.join(diff)}",
        )
      # Merge union so subsequent exit check catches any remaining live allocations
      merged = dict(then_live)
      merged.update(else_live)
      cur = merged
    elif isinstance(st, ScopeGuard):
      cur, _ = _check_tmem_paths(st.body, cur, fn, errors, tmem_max_cols=tmem_max_cols, tmem_min_alloc=tmem_min_alloc)
    elif isinstance(st, WarpSpecialize):
      # Each role executes concurrently on disjoint warps; TMEM allocs inside a role must balance within that role.
      role_exit: dict[str, tuple[int, int, int]] = dict(cur)
      for role in st.roles:
        r_live, _ = _check_tmem_paths(
          role.body, cur, fn, errors, tmem_max_cols=tmem_max_cols, tmem_min_alloc=tmem_min_alloc
        )
        # Roles should not leak allocations created inside the role
        leaked_role = set(r_live) - set(cur)
        if leaked_role:
          _err(
            errors,
            fn,
            "tmem_role_leak",
            f"WarpRole `{role.name}` exits with un-deallocated TMEM allocation(s): {', '.join(sorted(leaked_role))}",
          )
        # Any deallocation of outer TMEM in one role removes it from role_exit
        for gone in set(cur) - set(r_live):
          role_exit.pop(gone, None)
      cur = role_exit
      if st.uniform_fallback:
        fb_live, _ = _check_tmem_paths(
          st.uniform_fallback, live, fn, errors, tmem_max_cols=tmem_max_cols, tmem_min_alloc=tmem_min_alloc
        )
        leaked_fb = set(fb_live) - set(live)
        if leaked_fb:
          _err(
            errors,
            fn,
            "tmem_fallback_leak",
            f"WarpSpecialize uniform_fallback leaks TMEM allocation(s): {', '.join(sorted(leaked_fb))}",
          )
    elif isinstance(st, RingPipeline):
      cur, _ = _check_tmem_paths(
        st.load_body, cur, fn, errors, tmem_max_cols=tmem_max_cols, tmem_min_alloc=tmem_min_alloc
      )
      cur, _ = _check_tmem_paths(
        st.compute_body, cur, fn, errors, tmem_max_cols=tmem_max_cols, tmem_min_alloc=tmem_min_alloc
      )
    elif isinstance(st, MegakernelStage):
      if st.body:
        cur, _ = _check_tmem_paths(st.body, cur, fn, errors, tmem_max_cols=tmem_max_cols, tmem_min_alloc=tmem_min_alloc)
      if st.barrier_after is not None:
        cur, _ = _check_tmem_paths(
          (st.barrier_after,), cur, fn, errors, tmem_max_cols=tmem_max_cols, tmem_min_alloc=tmem_min_alloc
        )
    elif isinstance(st, MegakernelTaskTape):
      for task in st.tasks:
        cur, _ = _check_tmem_paths(
          task.body, cur, fn, errors, tmem_max_cols=tmem_max_cols, tmem_min_alloc=tmem_min_alloc
        )
    else:
      for attr in ("body",):
        sub = getattr(st, attr, None)
        if isinstance(sub, tuple) and sub and isinstance(sub[0], KernelStmt):
          cur, _ = _check_tmem_paths(sub, cur, fn, errors, tmem_max_cols=tmem_max_cols, tmem_min_alloc=tmem_min_alloc)
  return cur, False


def _parse_const_int_expr(expr: int | str | ir.Expr | None) -> int | None:
  """Return exact integer value when ``expr`` is a simple integer/bool constant, else ``None``."""
  if expr is None:
    return None
  if isinstance(expr, bool):
    return int(expr)
  if isinstance(expr, int):
    return expr
  if isinstance(expr, ir.Const):
    if isinstance(expr.value, bool):
      return int(expr.value)
    if isinstance(expr.value, int):
      return expr.value
    return None
  if not isinstance(expr, str):
    return None
  s = expr.strip()
  while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
    depth = 0
    balanced = True
    for i, ch in enumerate(s):
      if ch == "(":
        depth += 1
      elif ch == ")":
        depth -= 1
        if depth == 0 and i != len(s) - 1:
          balanced = False
          break
    if balanced and depth == 0:
      s = s[1:-1].strip()
    else:
      break
  if not s:
    return None
  low = s.lower()
  if low == "true":
    return 1
  if low == "false":
    return 0
  # Strip standard C integer suffixes (u/U/l/L/ll/LL/ull/ULL)
  core = s
  while core and core[-1] in "uUlL":
    core = core[:-1]
  if not core:
    return None
  sign = 1
  if core[0] in "+-":
    sign = -1 if core[0] == "-" else 1
    core = core[1:].strip()
  if core.isdigit():
    return sign * int(core)
  if core.lower().startswith("0x") and len(core) > 2:
    try:
      return sign * int(core, 16)
    except ValueError:
      return None
  return None


def _const_truthiness(expr: int | str | ir.Expr | None) -> bool | None:
  """Return ``True``/``False`` when ``expr`` is statically constant boolean, else ``None``."""
  val = _parse_const_int_expr(expr)
  return None if val is None else (val != 0)


def _for_loop_trip_bounds(st: ForLoop) -> tuple[int, int | None]:
  """Return ``(min_trips, max_trips)`` for a :class:`ForLoop` (``None`` means unbounded/dynamic)."""
  start_v = _parse_const_int_expr(st.start)
  stop_v = _parse_const_int_expr(st.stop)
  step_v = _parse_const_int_expr(st.step)
  if start_v is None or stop_v is None or step_v is None or step_v == 0:
    return (0, None)
  if step_v > 0:
    span = (stop_v - start_v + 1) if st.inclusive else (stop_v - start_v)
    trips = (span + step_v - 1) // step_v if span > 0 else 0
    return (trips, trips)
  neg_step = -step_v
  span = (start_v - stop_v + 1) if st.inclusive else (start_v - stop_v)
  trips = (span + neg_step - 1) // neg_step if span > 0 else 0
  return (trips, trips)


def _check_cp_async_loop(
  body: Sequence[KernelStmt],
  pending_in: int,
  min_trips: int,
  max_trips: int | None,
  fn: KernelFn,
  errors: list[KernelVerifyError],
) -> int:
  """Transfer minimum guaranteed pending copies across a loop, checking backedge invariants."""
  if max_trips == 0:
    # Body never executes at runtime; still check body for internal unguarded commits,
    # but do not allow dead copies to increase guaranteed pending count after the loop.
    _check_cp_async_dominance(body, pending_in, fn, errors)
    return pending_in
  if min_trips == 1 and max_trips == 1:
    # Executes exactly once with no backedge.
    return _check_cp_async_dominance(body, pending_in, fn, errors)

  # Loop may execute >= 2 times: find greatest fixed-point header invariant p_hdr <= pending_in
  # such that every backedge preserves p_out >= p_hdr.
  p_hdr = pending_in
  for _ in range(4):
    probe_errs: list[KernelVerifyError] = []
    p_out = _check_cp_async_dominance(body, p_hdr, fn, probe_errs)
    next_hdr = min(p_hdr, p_out)
    if next_hdr == p_hdr:
      break
    p_hdr = next_hdr
  # Emit diagnostics once at the converged loop header invariant.
  p_out = _check_cp_async_dominance(body, p_hdr, fn, errors)
  return p_out if min_trips >= 1 else min(pending_in, p_out)


def _check_cp_async_dominance(
  stmts: Sequence[KernelStmt],
  pending_copies: int,
  fn: KernelFn,
  errors: list[KernelVerifyError],
) -> int:
  """Verify every :class:`CpAsyncCommit` is dominated by at least one guaranteed :class:`CpAsyncCopy`."""
  pending = pending_copies
  for st in stmts:
    if isinstance(st, CpAsyncCopy):
      # Only unconditional copies (pred_expr is None or statically constant true) guarantee a pending copy.
      if st.pred_expr is None or _const_truthiness(st.pred_expr) is True:
        pending += 1
    elif isinstance(st, CpAsyncCommit):
      if not st.non_empty_proven or pending <= 0:
        _err(
          errors,
          fn,
          "empty_cp_async_commit",
          "CpAsyncCommit is not dominated by a non-empty CpAsyncCopy on this path "
          "(empty cp.async.commit_group breaks wait_group ordering on hardware)",
        )
      pending = 0
    elif isinstance(st, IfBranch):
      truth = _const_truthiness(st.cond)
      if truth is True:
        pending = _check_cp_async_dominance(st.then_body, pending, fn, errors)
      elif truth is False:
        pending = _check_cp_async_dominance(st.else_body, pending, fn, errors) if st.else_body else pending
      else:
        p_then = _check_cp_async_dominance(st.then_body, pending, fn, errors)
        p_else = _check_cp_async_dominance(st.else_body, pending, fn, errors) if st.else_body else pending
        # Conservatively take min across branches so a commit after an If only passes if BOTH paths copied
        pending = min(p_then, p_else)
    elif isinstance(st, ForLoop):
      min_trips, max_trips = _for_loop_trip_bounds(st)
      pending = _check_cp_async_loop(st.body, pending, min_trips, max_trips, fn, errors)
    elif isinstance(st, (WhileLoop, GridStrideLoop)):
      pending = _check_cp_async_loop(st.body, pending, 0, None, fn, errors)
    elif isinstance(st, ScopeGuard):
      if st.pred_expr is not None:
        truth = _const_truthiness(st.pred_expr)
        if truth is True:
          pending = _check_cp_async_dominance(st.body, pending, fn, errors)
        elif truth is False:
          _check_cp_async_dominance(st.body, pending, fn, errors)
        else:
          p_body = _check_cp_async_dominance(st.body, pending, fn, errors)
          pending = min(pending, p_body)
      else:
        p_body = _check_cp_async_dominance(st.body, pending, fn, errors)
        pending = min(pending, p_body)
    elif isinstance(st, FloatBitNeIf):
      p_body = _check_cp_async_dominance(st.body, pending, fn, errors)
      pending = min(pending, p_body)
    elif isinstance(st, CheckGuardBlock):
      p_body = _check_cp_async_dominance(st.body, pending, fn, errors)
      pending = min(pending, p_body)
      if st.post_stmts:
        pending = _check_cp_async_dominance(st.post_stmts, pending, fn, errors)
    elif isinstance(st, (BlockScope, TileContract)):
      if st.body:
        pending = _check_cp_async_dominance(st.body, pending, fn, errors)
    elif isinstance(st, MegakernelStage):
      if st.body:
        pending = _check_cp_async_dominance(st.body, pending, fn, errors)
      if st.barrier_after is not None:
        pending = _check_cp_async_dominance((st.barrier_after,), pending, fn, errors)
    elif isinstance(st, RingPipeline):
      _check_cp_async_dominance(st.load_body, 0, fn, errors)
      _check_cp_async_dominance(st.compute_body, 0, fn, errors)
    elif isinstance(st, WarpSpecialize):
      for role in st.roles:
        _check_cp_async_dominance(role.body, 0, fn, errors)
      if st.uniform_fallback:
        _check_cp_async_dominance(st.uniform_fallback, 0, fn, errors)
    elif isinstance(st, MegakernelTaskTape):
      for task in st.tasks:
        _check_cp_async_dominance(task.body, 0, fn, errors)
    else:
      sub = getattr(st, "body", None)
      if isinstance(sub, tuple) and sub and isinstance(sub[0], KernelStmt):
        pending = _check_cp_async_dominance(sub, pending, fn, errors)
  return pending


# ---------------------------------------------------------------------------
# Megakernel Forward-Progress, Barrier Uniformity & Task-DAG Acyclicity
# ---------------------------------------------------------------------------


def _check_barrier_uniformity(
  stmts: Sequence[KernelStmt],
  divergent_ctx: str | None,
  fn: KernelFn,
  errors: list[KernelVerifyError],
) -> None:
  """Verify :class:`EpochBarrier` never executes under a non-uniform thread/lane condition."""
  for st in stmts:
    if isinstance(st, EpochBarrier):
      if divergent_ctx is not None:
        _err(
          errors,
          fn,
          "non_uniform_epoch_barrier",
          f"EpochBarrier executes inside non-uniform context ({divergent_ctx}), risking persistent CTA deadlock",
        )
      if st.scope not in ("gpu", "sys"):
        _err(
          errors,
          fn,
          "epoch_barrier_invalid_scope",
          f"EpochBarrier requires `gpu` or `sys` memory scope across CTAs, got `{st.scope}`",
        )
      if not st.dual_bank:
        _err(
          errors,
          fn,
          "epoch_barrier_not_dual_bank",
          "EpochBarrier must use dual-bank / monotonic generation counters for CUDA Graph replay safety",
        )
    elif isinstance(st, ScopeGuard):
      sub_div = divergent_ctx
      if st.scope in (IssueScope.LANE, IssueScope.ELECTED_LEADER, IssueScope.SUBGROUP) or st.pred_expr is not None:
        sub_div = f"ScopeGuard({st.scope.value})"
      _check_barrier_uniformity(st.body, sub_div, fn, errors)
    elif isinstance(st, IfBranch):
      sub_div = divergent_ctx if st.uniform else "non-uniform IfBranch"
      _check_barrier_uniformity(st.then_body, sub_div, fn, errors)
      if st.else_body:
        _check_barrier_uniformity(st.else_body, sub_div, fn, errors)
    elif isinstance(st, WarpSpecialize):
      for role in st.roles:
        _check_barrier_uniformity(role.body, f"WarpRole({role.name})", fn, errors)
      if st.uniform_fallback:
        _check_barrier_uniformity(st.uniform_fallback, divergent_ctx, fn, errors)
    elif isinstance(st, RingPipeline):
      _check_barrier_uniformity(st.load_body, divergent_ctx, fn, errors)
      _check_barrier_uniformity(st.compute_body, divergent_ctx, fn, errors)
    elif isinstance(st, MegakernelStage):
      if st.body:
        _check_barrier_uniformity(st.body, divergent_ctx, fn, errors)
      if st.barrier_after is not None:
        _check_barrier_uniformity((st.barrier_after,), divergent_ctx, fn, errors)
    elif isinstance(st, MegakernelTaskTape):
      for task in st.tasks:
        _check_barrier_uniformity(task.body, divergent_ctx, fn, errors)
    else:
      sub = getattr(st, "body", None)
      if isinstance(sub, tuple) and sub and isinstance(sub[0], KernelStmt):
        _check_barrier_uniformity(sub, divergent_ctx, fn, errors)


def _check_task_tape(
  tape: MegakernelTaskTape,
  page_params: dict[str, PageCounterArg],
  fn: KernelFn,
  errors: list[KernelVerifyError],
) -> None:
  """Verify acyclic ``Signal -> Wait`` dependencies, feasible sequential execution order, and legal scopes/orders."""
  if not tape.tasks:
    _err(errors, fn, "empty_task_tape", "MegakernelTaskTape has no tasks")
    return

  task_ids = [t.task_id for t in tape.tasks]
  if len(set(task_ids)) != len(task_ids):
    _err(errors, fn, "duplicate_task_id", "MegakernelTaskTape contains duplicate task_id values")

  # Map (counter_param, page_id) -> set of signaling task_ids
  signal_producers: dict[tuple[str, int], set[str]] = {}
  adj: dict[str, set[str]] = {t.task_id: set() for t in tape.tasks}

  def _validate_page_barrier(pb: PageCounterBarrier, expected_op: str) -> None:
    if pb.op != expected_op:
      _err(
        errors,
        fn,
        "page_counter_wrong_slot",
        f"PageCounterBarrier(page={pb.page_id}) has op=`{pb.op}` in `{expected_op}` list",
      )
    arg = page_params.get(pb.counter_param)
    if arg is None:
      _err(
        errors,
        fn,
        "undeclared_page_counter",
        f"PageCounterBarrier references undeclared PageCounterArg `{pb.counter_param}`",
      )
    elif pb.page_id < 0 or pb.page_id >= arg.num_pages:
      _err(
        errors,
        fn,
        "page_counter_oob",
        f"PageCounterBarrier page_id={pb.page_id} out of range [0, {arg.num_pages}) for `{pb.counter_param}`",
      )
    if pb.scope not in ("gpu", "sys", "cluster"):
      _err(
        errors,
        fn,
        "page_counter_invalid_scope",
        f"PageCounterBarrier(page={pb.page_id}) uses illegal inter-CTA scope `{pb.scope}` (need cluster/gpu/sys)",
      )
    if pb.op == "wait" and pb.order not in ("acquire", "acq_rel"):
      _err(
        errors,
        fn,
        "page_counter_wait_order",
        f"PageCounterBarrier wait on page {pb.page_id} requires `acquire` or `acq_rel`, got `{pb.order}`",
      )
    if pb.op == "signal" and pb.order not in ("release", "acq_rel"):
      _err(
        errors,
        fn,
        "page_counter_signal_order",
        f"PageCounterBarrier signal on page {pb.page_id} requires `release` or `acq_rel`, got `{pb.order}`",
      )

  for task in tape.tasks:
    for sig in task.signal_deps:
      _validate_page_barrier(sig, "signal")
      signal_producers.setdefault((sig.counter_param, sig.page_id), set()).add(task.task_id)

  for task in tape.tasks:
    for wt in task.wait_deps:
      _validate_page_barrier(wt, "wait")
      prods = signal_producers.get((wt.counter_param, wt.page_id))
      if not prods:
        _err(
          errors,
          fn,
          "unsignaled_page_wait",
          f"Task `{task.task_id}` waits on ({wt.counter_param}, page={wt.page_id}) which is never signaled",
        )
        continue
      for prod_id in prods:
        if prod_id == task.task_id:
          _err(
            errors,
            fn,
            "cyclic_signal_wait",
            f"Task `{task.task_id}` has a self-cycle waiting on page {wt.page_id} that it signals itself",
          )
        else:
          adj[prod_id].add(task.task_id)

  # Standard 3-color DFS cycle detection (0=unvisited, 1=visiting, 2=done)
  color: dict[str, int] = {tid: 0 for tid in adj}

  def _dfs(u: str) -> bool:
    color[u] = 1
    for v in adj[u]:
      if color[v] == 1:
        return True
      if color[v] == 0 and _dfs(v):
        return True
    color[u] = 2
    return False

  for tid in adj:
    if color[tid] == 0 and _dfs(tid):
      _err(
        errors,
        fn,
        "cyclic_signal_wait",
        f"MegakernelTaskTape contains a Signal->Wait cycle involving task `{tid}` (guaranteed deadlock)",
      )
      break

  # Sequential execution-order feasibility: CUDA and PTX execute tape.tasks in tuple order on every CTA,
  # with page counters initialized to 0. Each wait_dep must be satisfied by prior tasks' signal_deps.
  prior_const_sum: dict[tuple[str, int], int] = {}
  prior_pos_signals: dict[tuple[str, int], int] = {}
  prior_has_symbolic: dict[tuple[str, int], bool] = {}

  for task in tape.tasks:
    for wt in task.wait_deps:
      if wt.op != "wait":
        continue
      key = (wt.counter_param, wt.page_id)
      wt_val = _parse_const_int_expr(wt.expected_val)
      if wt_val is not None and wt_val < 0:
        _err(
          errors,
          fn,
          "page_counter_negative_threshold",
          f"Task `{task.task_id}` wait on ({wt.counter_param}, page={wt.page_id}) has negative threshold {wt_val}",
        )
        continue
      if key not in signal_producers:
        continue
      if wt_val is None or wt_val > 0:
        if prior_pos_signals.get(key, 0) <= 0:
          _err(
            errors,
            fn,
            "task_tape_wait_before_signal",
            f"Task `{task.task_id}` waits on ({wt.counter_param}, page={wt.page_id}, threshold={wt.expected_val}) "
            "before any prior task signals it in sequential execution order",
          )
        elif wt_val is not None and not prior_has_symbolic.get(key, False):
          avail = prior_const_sum.get(key, 0)
          if avail < wt_val:
            _err(
              errors,
              fn,
              "task_tape_insufficient_prior_signals",
              f"Task `{task.task_id}` waits for threshold {wt_val} on ({wt.counter_param}, page={wt.page_id}), "
              f"but prior tasks only signal {avail}",
            )
    for sig in task.signal_deps:
      if sig.op != "signal":
        continue
      key = (sig.counter_param, sig.page_id)
      sig_val = _parse_const_int_expr(sig.expected_val)
      if sig_val is None:
        prior_has_symbolic[key] = True
        prior_pos_signals[key] = prior_pos_signals.get(key, 0) + 1
      elif sig_val < 0:
        _err(
          errors,
          fn,
          "page_counter_negative_signal",
          f"Task `{task.task_id}` signal on ({sig.counter_param}, page={sig.page_id}) has negative increment {sig_val}",
        )
      elif sig_val > 0:
        prior_const_sum[key] = prior_const_sum.get(key, 0) + sig_val
        prior_pos_signals[key] = prior_pos_signals.get(key, 0) + 1


# ---------------------------------------------------------------------------
# Main O(nodes) KernelFn Verifier
# ---------------------------------------------------------------------------


def check_kernel_ir(fn: KernelFn) -> list[KernelVerifyError]:
  """Run all static ``O(nodes)`` checks on ``fn`` and return all discovered violations."""
  errors: list[KernelVerifyError] = []
  lc = fn.launch_contract
  target = fn.target

  # --- 1. LaunchContract <-> KernelFn.params 1-to-1 ABI match ---
  param_names = tuple(p.name for p in fn.params)
  if len(set(param_names)) != len(param_names):
    _err(errors, fn, "duplicate_param_name", f"duplicate parameter names in KernelFn.params: {param_names}")
  if lc.param_names != param_names:
    _err(
      errors,
      fn,
      "launch_contract_param_mismatch",
      f"LaunchContract.param_names {lc.param_names} != KernelFn.params {param_names}",
    )

  tma_params = {p.name: p for p in fn.params if isinstance(p, TensorMapArg)}
  tma_names = tuple(p.name for p in fn.params if isinstance(p, TensorMapArg))
  if lc.tma_param_names != tma_names:
    _err(
      errors,
      fn,
      "launch_contract_tma_mismatch",
      f"LaunchContract.tma_param_names {lc.tma_param_names} != TensorMapArg params {tma_names}",
    )

  work_queue_params = {p.name: p for p in fn.params if isinstance(p, WorkQueueArg)}
  epoch_params = {p.name: p for p in fn.params if isinstance(p, EpochBarrierArg)}
  page_params = {p.name: p for p in fn.params if isinstance(p, PageCounterArg)}
  buf_params = {p.name: p for p in fn.params if isinstance(p, BufferArg)}

  # 32-bit work queue wraparound guard
  for wq in work_queue_params.values():
    if wq.counter_bits <= 32 and not wq.wraparound_guarded:
      _err(
        errors,
        fn,
        "work_queue_wraparound_unguarded",
        f"WorkQueueArg `{wq.name}` ({wq.counter_bits}-bit) missing wraparound guard",
      )

  # --- 2. Cluster geometry, cta_group & mandatory non-cluster fallback ---
  if lc.cta_group not in (1, 2):
    _err(errors, fn, "invalid_cta_group", f"LaunchContract.cta_group must be 1 or 2, got {lc.cta_group}")
  if any(d <= 0 for d in lc.cluster_shape):
    _err(errors, fn, "invalid_cluster_shape", f"cluster_shape dimensions must be positive: {lc.cluster_shape}")
  elif lc.cta_group in (1, 2) and (lc.cluster_size % lc.cta_group) != 0:
    _err(
      errors,
      fn,
      "cluster_cta_group_indivisible",
      f"cluster_size={lc.cluster_size} ({lc.cluster_shape}) is not divisible by cta_group={lc.cta_group}",
    )

  if target is not None and target.kind == "cuda":
    if lc.cluster_size > max(1, target.max_cluster_size):
      _err(
        errors,
        fn,
        "cluster_exceeds_target",
        f"cluster_size={lc.cluster_size} exceeds target max_cluster_size={target.max_cluster_size} ({target.name})",
      )
    if lc.cta_group == 2 and target.tmem_columns <= 0:
      _err(
        errors,
        fn,
        "cta_group_2_unsupported",
        f"cta_group=2 requires datacenter Blackwell (tmem_columns > 0), unsupported on {target.name}",
      )

  if lc.cluster_size > 1 or lc.cta_group > 1:
    if fn.fallback_variant is None:
      _err(
        errors,
        fn,
        "missing_non_cluster_fallback",
        f"cluster_shape={lc.cluster_shape} / cta_group={lc.cta_group} requires a non-cluster fallback_variant",
      )
    else:
      fb_lc = fn.fallback_variant.launch_contract
      if fb_lc.cluster_shape != (1, 1, 1) or fb_lc.cta_group != 1:
        _err(
          errors,
          fn,
          "invalid_non_cluster_fallback",
          f"fallback_variant must have cluster_shape=(1,1,1) and cta_group=1, got {fb_lc.cluster_shape} / {fb_lc.cta_group}",
        )
      errors.extend(check_kernel_ir(fn.fallback_variant))

  # --- 3. Occupancy, threadblock limits & SMEM budget / >48 KiB opt-in ---
  max_tpb = target.max_threads_per_block if (target is not None and target.max_threads_per_block > 1) else 1024
  regs_per_sm, max_threads_per_sm = cuda_sm_occupancy_limits(target)
  if target is not None and target.register_file_bytes_per_sm > 0:
    regs_per_sm = target.register_file_bytes_per_sm // 4

  if lc.threads_per_block <= 0 or lc.threads_per_block > max_tpb:
    _err(
      errors,
      fn,
      "invalid_threads_per_block",
      f"threads_per_block={lc.threads_per_block} out of bounds [1, {max_tpb}]",
    )
  if lc.threads_per_block > max_threads_per_sm:
    _err(
      errors,
      fn,
      "threads_exceed_sm_limit",
      f"threads_per_block={lc.threads_per_block} exceeds SM max_threads_per_sm={max_threads_per_sm}",
    )
  if lc.min_blocks_per_sm > 0 and lc.threads_per_block * lc.min_blocks_per_sm > max_threads_per_sm:
    _err(
      errors,
      fn,
      "launch_bounds_exceed_sm_threads",
      f"__launch_bounds__({lc.threads_per_block}, {lc.min_blocks_per_sm}) exceeds max_threads_per_sm={max_threads_per_sm}",
    )
  if lc.max_regs_per_thread > MAX_REGS_PER_THREAD_CUDA:
    _err(
      errors,
      fn,
      "regs_per_thread_overflow",
      f"max_regs_per_thread={lc.max_regs_per_thread} exceeds hardware max {MAX_REGS_PER_THREAD_CUDA}",
    )
  if lc.max_regs_per_thread > 0 and lc.threads_per_block * lc.max_regs_per_thread > regs_per_sm:
    _err(
      errors,
      fn,
      "cta_register_file_overflow",
      f"threads({lc.threads_per_block}) * regs({lc.max_regs_per_thread}) = "
      f"{lc.threads_per_block * lc.max_regs_per_thread} exceeds SM register file ({regs_per_sm})",
    )

  # Sum declared SharedStages, SharedArrayDecls & MbarrierChannels SMEM
  stage_smem_bytes = sum(st.static_bytes for st in fn.shared_stages)
  static_arr_smem_bytes = sum(st.byte_size for st in walk_kernel_stmts(fn.body) if isinstance(st, SharedArrayDecl))
  mbar_smem_bytes = ((sum(max(1, ch.stages) for ch in fn.mbarrier_channels) * 8) + 15) & ~15
  declared_total_smem = max(lc.total_smem_bytes, stage_smem_bytes + static_arr_smem_bytes + mbar_smem_bytes)

  # Float64 target capability check (e.g. Apple Metal lacks float64)
  if target is not None and not target.supports_float64:
    for p in fn.params:
      if isinstance(p, ScalarArg) and p.scalar_type.name == "float64":
        _err(errors, fn, "unsupported_float64_param", f"ScalarArg `{p.name}` uses float64 unsupported on {target.name}")
      elif isinstance(p, BufferArg) and p.elt_type.name == "float64":
        _err(errors, fn, "unsupported_float64_param", f"BufferArg `{p.name}` uses float64 unsupported on {target.name}")

  if target is not None and target.is_gpu:
    smem_limit = target.effective_shared_mem_bytes(optin=True)
    if smem_limit > 0 and declared_total_smem > smem_limit:
      _err(
        errors,
        fn,
        "smem_budget_overflow",
        f"SMEM usage ({declared_total_smem} B) exceeds target opt-in limit ({smem_limit} B on {target.name})",
      )

  if lc.dynamic_smem_bytes > OPTIN_SMEM_THRESHOLD_BYTES:
    if not lc.optin_smem_required or lc.max_dynamic_smem_bytes < lc.dynamic_smem_bytes:
      _err(
        errors,
        fn,
        "missing_smem_optin_attribute",
        f"dynamic_smem_bytes={lc.dynamic_smem_bytes} > 48 KiB requires optin_smem_required=True "
        f"and max_dynamic_smem_bytes >= {lc.dynamic_smem_bytes} (got {lc.max_dynamic_smem_bytes})",
      )

  # --- 4. Split-K propagation check (tiled_sk == atom_sk on atomic mode) ---
  if lc.split_k_mode == "none":
    if lc.tiled_sk != 1 or lc.atom_sk != 1:
      _err(
        errors,
        fn,
        "split_k_mismatch",
        f"split_k_mode='none' requires tiled_sk == 1 and atom_sk == 1, got ({lc.tiled_sk}, {lc.atom_sk})",
      )
  elif lc.split_k_mode == "atomic":
    if lc.tiled_sk < 1 or lc.tiled_sk != lc.atom_sk:
      _err(
        errors,
        fn,
        "split_k_stale_tiled_sk",
        f"split_k_mode='atomic' requires tiled_sk == atom_sk >= 1, got tiled_sk={lc.tiled_sk}, atom_sk={lc.atom_sk}",
      )
  elif lc.split_k_mode == "workspace":
    if lc.tiled_sk < 2 or lc.atom_sk != 1:
      _err(
        errors,
        fn,
        "split_k_workspace_mismatch",
        f"split_k_mode='workspace' requires tiled_sk >= 2 and atom_sk == 1, got ({lc.tiled_sk}, {lc.atom_sk})",
      )

  # --- 5. Zero-trip guard check ---
  if not fn.zero_trip_guarded:
    _err(errors, fn, "missing_zero_trip_guard", "KernelFn missing zero-trip empty-tensor guard")

  # --- 6. Walk all KernelStmts in O(nodes) ---
  warp_size = target.vector_width if (target is not None and target.is_gpu and target.vector_width > 0) else 32
  cc = target.compute_capability if (target is not None and target.kind == "cuda") else (0, 0)
  has_cc = target is not None and target.kind == "cuda" and cc > (0, 0)

  channels_by_name: dict[str, MbarrierChannel] = {ch.name: ch for ch in fn.mbarrier_channels}
  shared_by_name = {st.name: st for st in fn.shared_stages}
  tma_tx_by_mbar: dict[str, int] = {}
  mbar_expect_tx: dict[str, int] = {
    ch.name: ch.expected_tx_bytes for ch in fn.mbarrier_channels if ch.expected_tx_bytes > 0
  }
  clc_try_stages: set[str] = set()
  clc_query_stages: set[str] = set()
  has_persistent_sync = False
  has_tmem_ops = False
  has_mbar_arrive = False
  extra_scratch_smem = 0

  for st in walk_kernel_stmts(fn.body):
    if isinstance(st, (TmemAlloc, TmemLoad, TmemStore, TmemCopy, TmemDealloc)):
      has_tmem_ops = True

    if isinstance(st, (TmaLoad, TmaPrefetch, TmaStore, TmaReduce)):
      if st.tmap_param not in tma_params:
        _err(
          errors,
          fn,
          "missing_tma_param",
          f"{type(st).__name__} references undeclared TensorMapArg `{st.tmap_param}`",
        )
      if has_cc and cc < (9, 0):
        _err(errors, fn, "tma_unsupported_target", f"{type(st).__name__} requires SM90+, target is sm_{cc[0]}{cc[1]}")
      if isinstance(st, TmaLoad):
        if st.tx_bytes <= 0:
          _err(errors, fn, "tma_zero_tx_bytes", f"TmaLoad(`{st.tmap_param}`) requires positive tx_bytes")
        tma_tx_by_mbar[st.mbar_name] = tma_tx_by_mbar.get(st.mbar_name, 0) + st.tx_bytes
        stg = shared_by_name.get(st.dst_smem)
        if stg is not None and stg.align_bytes < 16:
          _err(
            errors,
            fn,
            "smem_alignment_violation",
            f"SharedStage `{stg.name}` used by TmaLoad requires align_bytes >= 16, got {stg.align_bytes}",
          )
        if st.multicast_mask != 0 and lc.cluster_size <= 1:
          _err(
            errors,
            fn,
            "tma_multicast_without_cluster",
            f"TmaLoad multicast_mask={st.multicast_mask} requires cluster_size > 1",
          )

    elif isinstance(st, ClusterPeerOp):
      if lc.cluster_size <= 1 and st.kind != "cluster_sync":
        _err(errors, fn, "cluster_op_without_cluster", f"ClusterPeerOp({st.kind}) requires cluster_size > 1")
      if st.kind == "mbarrier_arrive_peer" and st.scope != "cluster":
        _err(
          errors,
          fn,
          "cluster_mbar_missing_scope",
          f"ClusterPeerOp(mbarrier_arrive_peer) requires scope='cluster', got `{st.scope}`",
        )

    elif isinstance(st, MbarrierArrive):
      has_mbar_arrive = True
      if st.tx_bytes > 0:
        prev = mbar_expect_tx.get(st.mbar_name)
        if prev is not None and prev != st.tx_bytes:
          _err(
            errors,
            fn,
            "mbarrier_expect_tx_mismatch",
            f"mbarrier `{st.mbar_name}` expects {prev} bytes, but MbarrierArrive sets {st.tx_bytes} bytes",
          )
        mbar_expect_tx[st.mbar_name] = st.tx_bytes
      if st.is_cp_async and not st.noinc and (channels_by_name or has_mbar_arrive):
        _err(
          errors,
          fn,
          "cp_async_mbarrier_missing_noinc",
          f"cp.async MbarrierArrive(`{st.mbar_name}`) must set noinc=True to prevent SM90/SM100 deadlock",
        )
      if st.peer_rank_expr is not None and st.scope != "cluster":
        _err(
          errors,
          fn,
          "peer_mbarrier_missing_cluster_scope",
          f"Peer MbarrierArrive(`{st.mbar_name}`) requires scope='cluster', got `{st.scope}`",
        )

    elif isinstance(st, MbarrierWait):
      if st.expected_tx_bytes > 0:
        prev = mbar_expect_tx.get(st.mbar_name)
        if prev is not None and prev != st.expected_tx_bytes:
          _err(
            errors,
            fn,
            "mbarrier_expect_tx_mismatch",
            f"MbarrierWait(`{st.mbar_name}`) expected_tx_bytes={st.expected_tx_bytes} != declared {prev}",
          )

    elif isinstance(st, WarpSpecialize):
      for ch in st.channels:
        channels_by_name[ch.name] = ch
        if ch.expected_tx_bytes > 0:
          mbar_expect_tx[ch.name] = ch.expected_tx_bytes
      cta_warps = max(1, lc.threads_per_block // warp_size)
      used_warps: set[int] = set()
      total_role_regs = 0
      role_names: set[str] = set()
      for role in st.roles:
        role_names.add(role.name)
        lo, hi = role.warp_range
        if lo < 0 or hi <= lo or hi > cta_warps:
          _err(
            errors,
            fn,
            "warp_role_range_oob",
            f"WarpRole `{role.name}` warp_range={role.warp_range} out of CTA warp range [0, {cta_warps})",
          )
        else:
          rset = set(range(lo, hi))
          if used_warps & rset:
            _err(
              errors,
              fn,
              "warp_role_overlap",
              f"WarpRole `{role.name}` warp_range={role.warp_range} overlaps another role",
            )
          used_warps |= rset
        if role.reg_budget <= 0 or role.reg_budget > MAX_REGS_PER_THREAD_CUDA:
          _err(
            errors,
            fn,
            "warp_role_invalid_regs",
            f"WarpRole `{role.name}` reg_budget={role.reg_budget} out of bounds [1, {MAX_REGS_PER_THREAD_CUDA}]",
          )
        total_role_regs += max(0, hi - lo) * warp_size * max(0, role.reg_budget)
      if total_role_regs > regs_per_sm:
        _err(
          errors,
          fn,
          "multi_role_register_overflow",
          f"WarpSpecialize total register demand ({total_role_regs}) exceeds per-SM register file ({regs_per_sm})",
        )
      for ch in st.channels:
        if ch.stages < 1:
          _err(errors, fn, "mbarrier_channel_stages", f"MbarrierChannel `{ch.name}` requires stages >= 1")
        if ch.producer_role not in role_names or ch.consumer_role not in role_names:
          _err(
            errors,
            fn,
            "mbarrier_channel_unknown_role",
            f"MbarrierChannel `{ch.name}` endpoints ({ch.producer_role} -> {ch.consumer_role}) not in roles {sorted(role_names)}",
          )
      if target is not None and target.kind == "cuda" and not target.supports_setmaxnreg and not st.uniform_fallback:
        _err(
          errors,
          fn,
          "warp_spec_missing_uniform_fallback",
          f"WarpSpecialize requires uniform_fallback on target without setmaxnreg ({target.name})",
        )

    elif isinstance(st, ClcTryCancel):
      clc_try_stages.add(st.stage_expr)
      if st.clc_stages < 2:
        _err(errors, fn, "clc_unpipelined_stages", f"ClcTryCancel requires clc_stages >= 2, got {st.clc_stages}")
      if has_cc and not (10 <= cc[0] < 12):
        _err(
          errors,
          fn,
          "clc_unsupported_target",
          f"ClcTryCancel requires datacenter Blackwell SM100+, got sm_{cc[0]}{cc[1]}",
        )

    elif isinstance(st, ClcQueryCancel):
      clc_query_stages.add(st.stage_expr)

    elif isinstance(st, CpAsyncCopy):
      if has_cc and cc < (8, 0):
        _err(errors, fn, "cp_async_unsupported_target", f"CpAsyncCopy requires SM80+, got sm_{cc[0]}{cc[1]}")
      stg = shared_by_name.get(st.dst_smem)
      if stg is not None and stg.align_bytes < 16:
        _err(
          errors,
          fn,
          "smem_alignment_violation",
          f"SharedStage `{stg.name}` used by CpAsyncCopy requires align_bytes >= 16, got {stg.align_bytes}",
        )

    elif isinstance(st, RingPipeline):
      if st.stages < 1 or st.bk <= 0:
        _err(errors, fn, "ring_pipeline_invalid_dims", f"RingPipeline invalid stages={st.stages}, bk={st.bk}")
      if st.stages >= 2 and st.sync in ("cp_async", "mbarrier_tma"):
        if not st.drain_tail:
          _err(
            errors,
            fn,
            "ring_pipeline_missing_tail_drain",
            f"Pipelined RingPipeline(stages={st.stages}, sync={st.sync}) requires drain_tail=True",
          )
        if not st.short_k_guarded:
          _err(
            errors,
            fn,
            "ring_pipeline_missing_short_k_guard",
            f"Pipelined RingPipeline(stages={st.stages}, sync={st.sync}) requires short_k_guarded=True",
          )
        if lc.split_k_mode != "none" and not st.split_k_guarded:
          _err(
            errors,
            fn,
            "ring_pipeline_missing_split_k_guard",
            "RingPipeline under Split-K requires split_k_guarded=True",
          )

    elif isinstance(st, TileContract):
      if not st.zero_trip_guarded:
        _err(errors, fn, "tile_contract_missing_zero_trip_guard", "TileContract missing zero_trip_guarded=True")
      if st.vec_width > 1 and not st.odd_tail_guarded:
        _err(
          errors,
          fn,
          "vectorized_odd_tail_unguarded",
          f"TileContract(vec_width={st.vec_width}) requires odd_tail_guarded=True for non-multiple tails",
        )
      if st.atom_kind not in ("simt", "simdgroup_mma", "mma_sync", "wgmma", "tcgen05"):
        _err(
          errors,
          fn,
          "tile_contract_invalid_atom_kind",
          f"TileContract has unrecognized atom_kind `{st.atom_kind}`",
        )
      if st.atom_kind == "wgmma" and has_cc and not (9 <= cc[0] < 10):
        _err(
          errors,
          fn,
          "wgmma_unsupported_target",
          f"TileContract(wgmma) is Hopper SM90-only, illegal on sm_{cc[0]}{cc[1]}",
        )
      if st.atom_kind == "tcgen05" and has_cc and not (10 <= cc[0] < 12):
        _err(
          errors,
          fn,
          "tcgen05_unsupported_target",
          f"TileContract(tcgen05) is datacenter Blackwell SM100-only, illegal on sm_{cc[0]}{cc[1]}",
        )
      atom = st.mma_atom
      if st.atom_kind == "simt":
        if atom is not None:
          _err(
            errors,
            fn,
            "tile_contract_mma_atom_mismatch",
            f"TileContract(atom_kind='simt') must not attach an MmaAtom (got `{atom.kind}`)",
          )
      elif st.atom_kind in ("simdgroup_mma", "mma_sync", "wgmma", "tcgen05"):
        if atom is None:
          _err(
            errors,
            fn,
            "tile_contract_missing_mma_atom",
            f"TileContract(atom_kind='{st.atom_kind}') requires a matching MmaAtom",
          )
        else:
          atom_k = atom.kind
          if st.atom_kind == "mma_sync":
            if not atom_k.startswith("mma_sync"):
              _err(
                errors,
                fn,
                "tile_contract_mma_atom_mismatch",
                f"TileContract(atom_kind='mma_sync') incompatible with mma_atom.kind=`{atom_k}`",
              )
            if atom.threads != 32:
              _err(
                errors,
                fn,
                "tile_contract_mma_atom_threads",
                f"TileContract(atom_kind='mma_sync') requires mma_atom.threads == 32, got {atom.threads}",
              )
            if atom.uses_tmem:
              _err(
                errors,
                fn,
                "tile_contract_mma_atom_tmem",
                "TileContract(atom_kind='mma_sync') requires mma_atom.uses_tmem=False",
              )
          elif st.atom_kind == "wgmma":
            if not atom_k.startswith("wgmma"):
              _err(
                errors,
                fn,
                "tile_contract_mma_atom_mismatch",
                f"TileContract(atom_kind='wgmma') incompatible with mma_atom.kind=`{atom_k}`",
              )
            if atom.threads != 128:
              _err(
                errors,
                fn,
                "tile_contract_mma_atom_threads",
                f"TileContract(atom_kind='wgmma') requires warpgroup mma_atom.threads == 128, got {atom.threads}",
              )
            if atom.uses_tmem:
              _err(
                errors,
                fn,
                "tile_contract_mma_atom_tmem",
                "TileContract(atom_kind='wgmma') requires mma_atom.uses_tmem=False",
              )
          elif st.atom_kind == "tcgen05":
            if not atom_k.startswith("tcgen05"):
              _err(
                errors,
                fn,
                "tile_contract_mma_atom_mismatch",
                f"TileContract(atom_kind='tcgen05') incompatible with mma_atom.kind=`{atom_k}`",
              )
            expected_threads = 128 * max(1, int(atom.cta_group))
            if atom.threads != expected_threads:
              _err(
                errors,
                fn,
                "tile_contract_mma_atom_threads",
                f"TileContract(atom_kind='tcgen05', cta_group={atom.cta_group}) requires "
                f"mma_atom.threads == {expected_threads}, got {atom.threads}",
              )
            if not atom.uses_tmem:
              _err(
                errors,
                fn,
                "tile_contract_mma_atom_tmem",
                "TileContract(atom_kind='tcgen05') requires mma_atom.uses_tmem=True",
              )
            if atom.cta_group != lc.cta_group:
              _err(
                errors,
                fn,
                "tile_contract_mma_atom_cta_group",
                f"TileContract(atom_kind='tcgen05') mma_atom.cta_group={atom.cta_group} != "
                f"LaunchContract.cta_group={lc.cta_group}",
              )
          elif st.atom_kind == "simdgroup_mma":
            if not atom_k.startswith("simdgroup"):
              _err(
                errors,
                fn,
                "tile_contract_mma_atom_mismatch",
                f"TileContract(atom_kind='simdgroup_mma') incompatible with mma_atom.kind=`{atom_k}`",
              )
            if atom.threads != 32:
              _err(
                errors,
                fn,
                "tile_contract_mma_atom_threads",
                f"TileContract(atom_kind='simdgroup_mma') requires mma_atom.threads == 32, got {atom.threads}",
              )
            if atom.uses_tmem:
              _err(
                errors,
                fn,
                "tile_contract_mma_atom_tmem",
                "TileContract(atom_kind='simdgroup_mma') requires mma_atom.uses_tmem=False",
              )
      is_tf32 = st.mma_atom is not None and st.mma_atom.a_dtype in ("float32", "tf32")
      if st.atom_kind in ("wgmma", "tcgen05") and is_tf32 and st.tf32_rounding == "rtz" and not st.allow_tf32_rtz:
        _err(
          errors,
          fn,
          "tf32_rtz_rounding_disallowed",
          f"TileContract({st.atom_kind} TF32) uses biased RTZ rounding instead of RTNE (cvt.rna.tf32.f32)",
        )
      if st.packed_null_buf is not None and st.packed_null_buf not in buf_params:
        _err(
          errors,
          fn,
          "undeclared_packed_null_buf",
          f"TileContract references undeclared packed_null_buf `{st.packed_null_buf}`",
        )

    elif isinstance(st, EpochBarrier):
      has_persistent_sync = True
      if st.barrier_param not in epoch_params:
        _err(
          errors,
          fn,
          "undeclared_epoch_barrier_param",
          f"EpochBarrier references undeclared EpochBarrierArg `{st.barrier_param}`",
        )

    elif isinstance(st, MegakernelStage):
      if st.barrier_after is not None:
        has_persistent_sync = True

    elif isinstance(st, MegakernelTaskTape):
      has_persistent_sync = True
      extra_scratch_smem += sum(sc.byte_size for sc in st.scratch if sc.space == "smem")
      _check_task_tape(st, page_params, fn, errors)

  # --- 7. MbarrierExpectTx byte equality ---
  for mbar_name, tx_sum in tma_tx_by_mbar.items():
    declared_tx = mbar_expect_tx.get(mbar_name)
    if declared_tx is None:
      _err(
        errors,
        fn,
        "mbarrier_missing_expect_tx",
        f"TmaLoad(s) targeting `{mbar_name}` transfer {tx_sum} B, but no expected_tx_bytes was declared",
      )
    elif declared_tx != tx_sum:
      _err(
        errors,
        fn,
        "mbarrier_expect_tx_mismatch",
        f"mbarrier `{mbar_name}` expected_tx_bytes={declared_tx} != sum of TmaLoad tx_bytes={tx_sum}",
      )

  if clc_try_stages != clc_query_stages:
    _err(
      errors,
      fn,
      "clc_unpaired_try_query",
      f"ClcTryCancel stages {sorted(clc_try_stages)} do not match ClcQueryCancel stages {sorted(clc_query_stages)}",
    )

  # --- 8. TMEM target legality & path-sensitive lifecycle verification ---
  tmem_max_cols = target.tmem_columns if (target is not None and target.kind == "cuda") else 512
  tmem_min_alloc = target.tmem_min_alloc_cols if (target is not None and target.kind == "cuda") else 32
  if has_tmem_ops:
    if target is not None and target.kind == "cuda" and target.tmem_columns <= 0:
      _err(
        errors,
        fn,
        "tmem_unsupported_target",
        f"TMEM operations require datacenter Blackwell SM100+ (tmem_columns > 0), illegal on {target.name}",
      )
    else:
      exit_live, _ = _check_tmem_paths(
        fn.body,
        {},
        fn,
        errors,
        tmem_max_cols=tmem_max_cols,
        tmem_min_alloc=tmem_min_alloc,
      )
      if exit_live:
        _err(
          errors,
          fn,
          "tmem_leak_at_exit",
          f"Kernel exits with un-deallocated TMEM allocation(s): {', '.join(sorted(exit_live))}",
        )

  # --- 9. CpAsync non-empty commit dominance ---
  _check_cp_async_dominance(fn.body, 0, fn, errors)

  # --- 10. Barrier uniformity & Megakernel simultaneous-residency bound ---
  _check_barrier_uniformity(fn.body, None, fn, errors)

  if has_persistent_sync or lc.persistent_grid_ctas > 0:
    total_mk_smem = declared_total_smem + extra_scratch_smem
    if lc.persistent_grid_ctas <= 0:
      _err(
        errors,
        fn,
        "megakernel_missing_residency_bound",
        "Persistent megakernel requires LaunchContract.persistent_grid_ctas > 0",
      )
    else:
      sm_count = target.num_compute_units if (target is not None and target.num_compute_units > 0) else 80
      smem_per_sm = (
        target.effective_shared_mem_bytes(optin=True)
        if (target is not None and target.is_gpu and target.effective_shared_mem_bytes(optin=True) > 0)
        else 164 * 1024
      )
      eff_regs = lc.max_regs_per_thread if lc.max_regs_per_thread > 0 else 40
      min_active_ctas_per_sm = compute_ctas_per_sm_py(
        threads=max(1, lc.threads_per_block),
        total_smem=total_mk_smem,
        regs_per_thread=eff_regs,
        smem_per_sm=smem_per_sm,
        regs_per_sm=regs_per_sm,
        max_threads_per_sm=max_threads_per_sm,
      )
      max_resident = sm_count * min_active_ctas_per_sm
      if min_active_ctas_per_sm <= 0 or lc.persistent_grid_ctas > max_resident:
        _err(
          errors,
          fn,
          "megakernel_residency_violation",
          f"persistent_grid_ctas={lc.persistent_grid_ctas} exceeds simultaneous residency bound "
          f"sm_count({sm_count}) * min_active_ctas_per_sm({min_active_ctas_per_sm}) = {max_resident}",
        )
    if not lc.has_runtime_separate_fallback:
      _err(
        errors,
        fn,
        "megakernel_missing_runtime_fallback",
        "Persistent megakernel requires LaunchContract.has_runtime_separate_fallback=True",
      )

  return errors


def verify_kernel_ir(fn: KernelFn, *, raise_on_error: bool = True) -> list[KernelVerifyError]:
  """Verify ``fn`` in ``O(nodes)`` before code emission.

  Raises :class:`KernelVerificationError` when ``raise_on_error=True`` and any
  invariant is violated; otherwise returns the error list.
  """
  errs = check_kernel_ir(fn)
  if errs and raise_on_error:
    raise KernelVerificationError(errs)
  return errs


__all__ = [
  "KernelVerificationError",
  "KernelVerifyError",
  "OPTIN_SMEM_THRESHOLD_BYTES",
  "check_kernel_ir",
  "verify_kernel_ir",
]
