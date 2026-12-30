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
  AssignStmt,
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
  IRStmtBlock,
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
  ScalarDecl,
  ScopeGuard,
  SharedArrayDecl,
  SyncThreads,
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
from .kernel_semantics import (
  UINT32_MAX,
  CExprError,
  TypedConst,
  analyze_counter_expr,
  analyze_for_loop,
  analyze_scope_guard,
  classify_expr_uniformity,
  eval_const_cexpr,
  eval_const_int,
  eval_const_truthiness,
  expr_explicitly_mentions_thread_id,
  extract_cta_clamp_bound,
  parse_c_expr,
  resolve_epoch_barrier_sync,
  resolve_page_counter_sync,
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
  """Return exact integer value when ``expr`` is a constant C/IR expression, else ``None``."""
  return eval_const_int(expr)


def _const_truthiness(expr: int | str | ir.Expr | None) -> bool | None:
  """Return ``True``/``False`` when ``expr`` is statically constant boolean under C precedence, else ``None``."""
  return eval_const_truthiness(expr)


def _for_loop_trip_bounds(st: ForLoop) -> tuple[int, int | None]:
  """Return ``(min_trips, max_trips)`` for a :class:`ForLoop` using shared counted-loop semantics."""
  plan = analyze_for_loop(st)
  return (plan.min_trips, plan.max_trips)


def _collect_kernel_env(
  fn: KernelFn,
) -> tuple[dict[str, TypedConst], frozenset[str], frozenset[str], frozenset[str], int | None]:
  """Collect immutable top-level constants, grid/CTA uniform variable names, and CTA clamp bounds."""
  # Identify any name reassigned in the kernel body so we only treat immutable bindings as constants.
  assign_counts: dict[str, int] = {}
  for st in walk_kernel_stmts(fn.body):
    if isinstance(st, AssignStmt):
      assign_counts[st.lhs] = assign_counts.get(st.lhs, 0) + 1
    elif isinstance(st, ScalarDecl):
      vname = st.var.name if isinstance(st.var, ir.Var) else str(st.var)
      assign_counts[vname] = assign_counts.get(vname, 0) + 1
    elif isinstance(st, IRStmtBlock):
      for ist in ir.walk_stmts(st.stmts):
        if isinstance(ist, ir.Assign):
          assign_counts[ist.var.name] = assign_counts.get(ist.var.name, 0) + 1

  const_env: dict[str, TypedConst] = {}
  grid_uniform: set[str] = {p.name for p in fn.params if isinstance(p, ScalarArg)}
  cta_uniform: set[str] = set()
  cta_vars: set[str] = {"parakeet_n_ctas"}
  cta_clamp_bound: int | None = None

  def _ingest_binding(name: str, init_expr: int | str | ir.Expr | None, *, is_const: bool) -> None:
    nonlocal cta_clamp_bound
    if init_expr is None:
      return
    if isinstance(init_expr, str):
      clamp_k = extract_cta_clamp_bound(init_expr)
      if clamp_k is not None:
        cta_vars.add(name)
        grid_uniform.add(name)
        if name == "parakeet_n_ctas" or cta_clamp_bound is None:
          cta_clamp_bound = clamp_k
        return
    u = classify_expr_uniformity(
      init_expr,
      grid_uniform_names=frozenset(grid_uniform),
      cta_uniform_names=frozenset(cta_uniform),
      const_env=const_env,
    )
    if u == "all_grid":
      grid_uniform.add(name)
    elif u == "subset_grid":
      cta_uniform.add(name)
    if is_const or assign_counts.get(name, 0) <= 1:
      if isinstance(init_expr, str):
        try:
          tc = eval_const_cexpr(parse_c_expr(init_expr), const_env)
        except CExprError:
          tc = None
        if tc is not None:
          const_env[name] = tc
      else:
        iv = eval_const_int(init_expr, env=const_env)
        if iv is not None:
          const_env[name] = TypedConst(iv, "int64", iv, False)

  for decl in fn.local_decls:
    vname = decl.var.name if isinstance(decl.var, ir.Var) else str(decl.var)
    init = decl.raw_c_init if decl.raw_c_init is not None else decl.init_expr
    _ingest_binding(vname, init, is_const=decl.const)

  for st in fn.body:
    if isinstance(st, ScalarDecl):
      vname = st.var.name if isinstance(st.var, ir.Var) else str(st.var)
      init = st.raw_c_init if st.raw_c_init is not None else st.init_expr
      _ingest_binding(vname, init, is_const=st.const)
    elif isinstance(st, AssignStmt):
      _ingest_binding(st.lhs, st.rhs, is_const=st.const)

  return const_env, frozenset(grid_uniform), frozenset(cta_uniform), frozenset(cta_vars), cta_clamp_bound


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
      sg_plan = analyze_scope_guard(st)
      if sg_plan.mode == "explicit_pred":
        if sg_plan.const_truth is True:
          pending = _check_cp_async_dominance(st.body, pending, fn, errors)
        elif sg_plan.const_truth is False:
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
  grid_div: str | None,
  cta_div: str | None,
  fn: KernelFn,
  errors: list[KernelVerifyError],
  *,
  epoch_params: dict[str, EpochBarrierArg],
  grid_uniform_names: frozenset[str],
  cta_uniform_names: frozenset[str],
  const_env: dict[str, TypedConst],
  cta_warps: int,
) -> None:
  """Verify full-block and grid collectives never execute under a partial-participation guard."""
  cur_grid_div = grid_div
  cur_cta_div = cta_div

  for st in stmts:
    if isinstance(st, EpochBarrier):
      if cur_grid_div is not None:
        _err(
          errors,
          fn,
          "non_uniform_epoch_barrier",
          f"EpochBarrier executes inside non-uniform context ({cur_grid_div}), risking persistent CTA deadlock",
        )
      sync_plan = resolve_epoch_barrier_sync(st, epoch_params.get(st.barrier_param))
      for code, msg in sync_plan.errors:
        _err(errors, fn, code, msg)
    elif isinstance(st, SyncThreads):
      if cur_cta_div is not None:
        _err(
          errors,
          fn,
          "non_uniform_sync_threads",
          f"SyncThreads({st.scope.value}) executes inside non-uniform CTA context ({cur_cta_div}), risking deadlock",
        )
      elif st.scope == IssueScope.CTA_PAIR_2SM and cur_grid_div is not None:
        _err(
          errors,
          fn,
          "non_uniform_sync_threads",
          f"SyncThreads({st.scope.value}) executes inside cluster-divergent context ({cur_grid_div}), risking deadlock",
        )
    elif isinstance(st, PageCounterBarrier):
      if cur_cta_div is not None:
        _err(
          errors,
          fn,
          "non_uniform_page_counter_barrier",
          f"PageCounterBarrier(page={st.page_id}) emits full-CTA barrier inside non-uniform context ({cur_cta_div})",
        )
    elif isinstance(st, ScopeGuard):
      sg_plan = analyze_scope_guard(
        st,
        grid_uniform_names=grid_uniform_names,
        cta_uniform_names=cta_uniform_names,
        const_env=const_env,
      )
      if sg_plan.participation == "subset_cta":
        sub_grid = cur_grid_div or sg_plan.reason
        sub_cta = cur_cta_div or sg_plan.reason
      elif sg_plan.participation == "subset_grid":
        sub_grid = cur_grid_div or sg_plan.reason
        sub_cta = cur_cta_div
      else:
        sub_grid = cur_grid_div
        sub_cta = cur_cta_div
      _check_barrier_uniformity(
        st.body,
        sub_grid,
        sub_cta,
        fn,
        errors,
        epoch_params=epoch_params,
        grid_uniform_names=grid_uniform_names,
        cta_uniform_names=cta_uniform_names,
        const_env=const_env,
        cta_warps=cta_warps,
      )
    elif isinstance(st, ReturnGuard):
      if expr_explicitly_mentions_thread_id(st.cond_expr):
        reason = f"thread-divergent ReturnGuard({st.cond_expr})"
        cur_cta_div = cur_cta_div or reason
        cur_grid_div = cur_grid_div or reason
      else:
        cond_u = classify_expr_uniformity(
          st.cond_expr,
          grid_uniform_names=grid_uniform_names,
          cta_uniform_names=cta_uniform_names,
          const_env=const_env,
        )
        # Clamping excess CTAs to parakeet_n_ctas defines the active persistent grid, so allow it.
        is_nctas_clamp = isinstance(st.cond_expr, str) and "parakeet_n_ctas" in st.cond_expr
        if cond_u == "subset_grid" and not is_nctas_clamp:
          cur_grid_div = cur_grid_div or f"cta-divergent ReturnGuard({st.cond_expr})"
    elif isinstance(st, IfBranch):
      if st.uniform:
        sub_grid = cur_grid_div
        sub_cta = cur_cta_div
      else:
        cond_u = classify_expr_uniformity(
          st.cond,
          grid_uniform_names=grid_uniform_names,
          cta_uniform_names=cta_uniform_names,
          const_env=const_env,
        )
        sub_grid = cur_grid_div if cond_u == "all_grid" else (cur_grid_div or f"non-uniform IfBranch({st.cond})")
        sub_cta = (
          cur_cta_div or f"thread-divergent IfBranch({st.cond})"
          if expr_explicitly_mentions_thread_id(st.cond)
          else cur_cta_div
        )
      _check_barrier_uniformity(
        st.then_body,
        sub_grid,
        sub_cta,
        fn,
        errors,
        epoch_params=epoch_params,
        grid_uniform_names=grid_uniform_names,
        cta_uniform_names=cta_uniform_names,
        const_env=const_env,
        cta_warps=cta_warps,
      )
      if st.else_body:
        _check_barrier_uniformity(
          st.else_body,
          sub_grid,
          sub_cta,
          fn,
          errors,
          epoch_params=epoch_params,
          grid_uniform_names=grid_uniform_names,
          cta_uniform_names=cta_uniform_names,
          const_env=const_env,
          cta_warps=cta_warps,
        )
    elif isinstance(st, ForLoop):
      sub_grid = cur_grid_div
      sub_cta = cur_cta_div
      for bound in (st.start, st.stop, st.step):
        if expr_explicitly_mentions_thread_id(bound):
          reason = f"thread-divergent ForLoop({st.var})"
          sub_cta = sub_cta or reason
          sub_grid = sub_grid or reason
          break
        bu = classify_expr_uniformity(
          bound,
          grid_uniform_names=grid_uniform_names,
          cta_uniform_names=cta_uniform_names,
          const_env=const_env,
        )
        if bu == "subset_grid":
          sub_grid = sub_grid or f"cta-divergent ForLoop({st.var})"
      _check_barrier_uniformity(
        st.body,
        sub_grid,
        sub_cta,
        fn,
        errors,
        epoch_params=epoch_params,
        grid_uniform_names=grid_uniform_names,
        cta_uniform_names=cta_uniform_names,
        const_env=const_env,
        cta_warps=cta_warps,
      )
    elif isinstance(st, WarpSpecialize):
      for role in st.roles:
        partial_cta = role.num_warps < cta_warps or len(st.roles) > 1
        role_reason = f"WarpRole({role.name})"
        _check_barrier_uniformity(
          role.body,
          cur_grid_div or role_reason,
          (cur_cta_div or role_reason) if partial_cta else cur_cta_div,
          fn,
          errors,
          epoch_params=epoch_params,
          grid_uniform_names=grid_uniform_names,
          cta_uniform_names=cta_uniform_names,
          const_env=const_env,
          cta_warps=cta_warps,
        )
      if st.uniform_fallback:
        _check_barrier_uniformity(
          st.uniform_fallback,
          cur_grid_div,
          cur_cta_div,
          fn,
          errors,
          epoch_params=epoch_params,
          grid_uniform_names=grid_uniform_names,
          cta_uniform_names=cta_uniform_names,
          const_env=const_env,
          cta_warps=cta_warps,
        )
    elif isinstance(st, RingPipeline):
      _check_barrier_uniformity(
        st.load_body,
        cur_grid_div,
        cur_cta_div,
        fn,
        errors,
        epoch_params=epoch_params,
        grid_uniform_names=grid_uniform_names,
        cta_uniform_names=cta_uniform_names,
        const_env=const_env,
        cta_warps=cta_warps,
      )
      _check_barrier_uniformity(
        st.compute_body,
        cur_grid_div,
        cur_cta_div,
        fn,
        errors,
        epoch_params=epoch_params,
        grid_uniform_names=grid_uniform_names,
        cta_uniform_names=cta_uniform_names,
        const_env=const_env,
        cta_warps=cta_warps,
      )
    elif isinstance(st, MegakernelStage):
      if st.body:
        _check_barrier_uniformity(
          st.body,
          cur_grid_div,
          cur_cta_div,
          fn,
          errors,
          epoch_params=epoch_params,
          grid_uniform_names=grid_uniform_names,
          cta_uniform_names=cta_uniform_names,
          const_env=const_env,
          cta_warps=cta_warps,
        )
      if st.barrier_after is not None:
        _check_barrier_uniformity(
          (st.barrier_after,),
          cur_grid_div,
          cur_cta_div,
          fn,
          errors,
          epoch_params=epoch_params,
          grid_uniform_names=grid_uniform_names,
          cta_uniform_names=cta_uniform_names,
          const_env=const_env,
          cta_warps=cta_warps,
        )
    elif isinstance(st, MegakernelTaskTape):
      for task in st.tasks:
        for blk in (task.wait_deps, task.body, task.signal_deps):
          if blk:
            _check_barrier_uniformity(
              blk,
              cur_grid_div,
              cur_cta_div,
              fn,
              errors,
              epoch_params=epoch_params,
              grid_uniform_names=grid_uniform_names,
              cta_uniform_names=cta_uniform_names,
              const_env=const_env,
              cta_warps=cta_warps,
            )
    else:
      sub = getattr(st, "body", None)
      if isinstance(sub, tuple) and sub and isinstance(sub[0], KernelStmt):
        _check_barrier_uniformity(
          sub,
          cur_grid_div,
          cur_cta_div,
          fn,
          errors,
          epoch_params=epoch_params,
          grid_uniform_names=grid_uniform_names,
          cta_uniform_names=cta_uniform_names,
          const_env=const_env,
          cta_warps=cta_warps,
        )


def _min_progress_margin(
  s_n: int,
  s_c: int,
  w_coeff: int,
  w_offset: int,
  max_ctas: int,
) -> int:
  """Return ``min_{1 <= N <= max_ctas} (N * (s_n * N + s_c) - (w_coeff * N + w_offset))``."""

  def _margin(n: int) -> int:
    return n * (s_n * n + s_c) - (w_coeff * n + w_offset)

  candidates = [1, max(1, max_ctas)]
  if s_n > 0:
    # Vertex of convex quadratic s_n * N^2 + (s_c - w_coeff) * N - w_offset
    v = (w_coeff - s_c) // (2 * s_n)
    for k in (v - 1, v, v + 1):
      if 1 <= k <= max_ctas:
        candidates.append(k)
  return min(_margin(n) for n in candidates)


def _check_task_tape(
  tape: MegakernelTaskTape,
  page_params: dict[str, PageCounterArg],
  fn: KernelFn,
  errors: list[KernelVerifyError],
  *,
  const_env: dict[str, TypedConst],
  cta_vars: frozenset[str],
  cta_clamp_bound: int | None,
) -> None:
  """Verify acyclic ``Signal -> Wait`` dependencies, typed uint32 progress, and scope/order compatibility."""
  if not tape.tasks:
    _err(errors, fn, "empty_task_tape", "MegakernelTaskTape has no tasks")
    return

  task_ids = [t.task_id for t in tape.tasks]
  if len(set(task_ids)) != len(task_ids):
    _err(errors, fn, "duplicate_task_id", "MegakernelTaskTape contains duplicate task_id values")

  lc = fn.launch_contract
  max_ctas = max(1, int(tape.resident_ctas))
  if lc.persistent_grid_ctas > 0:
    max_ctas = min(max_ctas, int(lc.persistent_grid_ctas))
  if cta_clamp_bound is not None and cta_clamp_bound > 0:
    max_ctas = min(max_ctas, cta_clamp_bound)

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
    sync_plan = resolve_page_counter_sync(
      pb,
      arg,
      target=fn.target,
      cluster_size=lc.cluster_size,
      resident_ctas=max_ctas,
    )
    for code, msg in sync_plan.errors:
      _err(errors, fn, code, msg)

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

  # Sequential execution-order forward-progress proof using exact uint32 counter semantics.
  # Across N in [1, max_ctas] active persistent CTAs, per-CTA signals (s_n * N + s_c) contribute
  # N * (s_n * N + s_c) to the 0-initialized 32-bit unsigned counter, without overflowing UINT32_MAX.
  prior_per_cta_const: dict[tuple[str, int], int] = {}
  prior_per_cta_n_coeff: dict[tuple[str, int], int] = {}
  prior_pos_signals: dict[tuple[str, int], int] = {}

  for task in tape.tasks:
    for wt in task.wait_deps:
      if wt.op != "wait":
        continue
      key = (wt.counter_param, wt.page_id)
      w_info = analyze_counter_expr(wt.expected_val, const_env=const_env, cta_vars=cta_vars)
      if w_info.kind == "invalid_syntax":
        _err(
          errors,
          fn,
          "page_counter_invalid_expr",
          f"Task `{task.task_id}` wait on ({wt.counter_param}, page={wt.page_id}) has invalid threshold "
          f"`{wt.expected_val}`: {w_info.reason}",
        )
        continue
      if w_info.kind == "const":
        if w_info.negative:
          _err(
            errors,
            fn,
            "page_counter_negative_threshold",
            f"Task `{task.task_id}` wait on ({wt.counter_param}, page={wt.page_id}) has negative threshold "
            f"{w_info.exact_val}",
          )
          continue
        if w_info.overflows_u32 or w_info.u32_val is None:
          _err(
            errors,
            fn,
            "page_counter_uint32_overflow",
            f"Task `{task.task_id}` wait on ({wt.counter_param}, page={wt.page_id}) threshold "
            f"`{wt.expected_val}` ({w_info.exact_val}) does not fit in uint32 [0, {UINT32_MAX}]",
          )
          continue
        w_coeff, w_offset = 0, w_info.u32_val
        w_max = w_info.u32_val
      elif w_info.kind == "cta_linear":
        w_lo = w_info.cta_coeff * 1 + w_info.cta_offset
        w_hi = w_info.cta_coeff * max_ctas + w_info.cta_offset
        if min(w_lo, w_hi) < 0:
          _err(
            errors,
            fn,
            "page_counter_negative_threshold",
            f"Task `{task.task_id}` wait on ({wt.counter_param}, page={wt.page_id}) symbolic threshold "
            f"`{wt.expected_val}` can be negative ({min(w_lo, w_hi)})",
          )
          continue
        if max(w_lo, w_hi) > UINT32_MAX:
          _err(
            errors,
            fn,
            "page_counter_uint32_overflow",
            f"Task `{task.task_id}` wait on ({wt.counter_param}, page={wt.page_id}) symbolic threshold "
            f"`{wt.expected_val}` can exceed uint32 ({max(w_lo, w_hi)})",
          )
          continue
        w_coeff, w_offset = w_info.cta_coeff, w_info.cta_offset
        w_max = max(w_lo, w_hi)
      else:
        if key not in signal_producers:
          continue
        if prior_pos_signals.get(key, 0) <= 0:
          _err(
            errors,
            fn,
            "task_tape_wait_before_signal",
            f"Task `{task.task_id}` waits on ({wt.counter_param}, page={wt.page_id}, threshold={wt.expected_val}) "
            "before any prior task proves a positive signal",
          )
        else:
          _err(
            errors,
            fn,
            "task_tape_unproven_wait_threshold",
            f"Task `{task.task_id}` waits on ({wt.counter_param}, page={wt.page_id}) with unproven symbolic "
            f"threshold `{wt.expected_val}` (no static upper bound under launch contract)",
          )
        continue

      if key not in signal_producers:
        continue
      if w_max == 0:
        continue
      if prior_pos_signals.get(key, 0) <= 0:
        _err(
          errors,
          fn,
          "task_tape_wait_before_signal",
          f"Task `{task.task_id}` waits on ({wt.counter_param}, page={wt.page_id}, threshold={wt.expected_val}) "
          "before any prior task proves a positive signal in sequential execution order",
        )
        continue

      s_c = prior_per_cta_const.get(key, 0)
      s_n = prior_per_cta_n_coeff.get(key, 0)
      margin = _min_progress_margin(s_n, s_c, w_coeff, w_offset, max_ctas)
      if margin < 0:
        _err(
          errors,
          fn,
          "task_tape_insufficient_prior_signals",
          f"Task `{task.task_id}` waits for threshold `{wt.expected_val}` on ({wt.counter_param}, page={wt.page_id}), "
          f"but prior tasks only guarantee {s_c} (+ {s_n}*N) per CTA across N in [1, {max_ctas}]",
        )

    for sig in task.signal_deps:
      if sig.op != "signal":
        continue
      key = (sig.counter_param, sig.page_id)
      s_info = analyze_counter_expr(sig.expected_val, const_env=const_env, cta_vars=cta_vars)
      if s_info.kind == "invalid_syntax":
        _err(
          errors,
          fn,
          "page_counter_invalid_expr",
          f"Task `{task.task_id}` signal on ({sig.counter_param}, page={sig.page_id}) has invalid increment "
          f"`{sig.expected_val}`: {s_info.reason}",
        )
        continue
      if s_info.kind == "const":
        if s_info.negative:
          _err(
            errors,
            fn,
            "page_counter_negative_signal",
            f"Task `{task.task_id}` signal on ({sig.counter_param}, page={sig.page_id}) has negative increment "
            f"{s_info.exact_val}",
          )
          continue
        if s_info.overflows_u32 or s_info.u32_val is None:
          _err(
            errors,
            fn,
            "page_counter_uint32_overflow",
            f"Task `{task.task_id}` signal on ({sig.counter_param}, page={sig.page_id}) increment "
            f"`{sig.expected_val}` ({s_info.exact_val}) does not fit in uint32 [0, {UINT32_MAX}]",
          )
          continue
        if s_info.u32_val > 0:
          prior_per_cta_const[key] = prior_per_cta_const.get(key, 0) + s_info.u32_val
          prior_pos_signals[key] = prior_pos_signals.get(key, 0) + 1
      elif s_info.kind == "cta_linear":
        s_lo = s_info.cta_coeff * 1 + s_info.cta_offset
        s_hi = s_info.cta_coeff * max_ctas + s_info.cta_offset
        if min(s_lo, s_hi) < 0:
          _err(
            errors,
            fn,
            "page_counter_negative_signal",
            f"Task `{task.task_id}` signal on ({sig.counter_param}, page={sig.page_id}) symbolic increment "
            f"`{sig.expected_val}` can be negative ({min(s_lo, s_hi)})",
          )
          continue
        if max(s_lo, s_hi) > UINT32_MAX:
          _err(
            errors,
            fn,
            "page_counter_uint32_overflow",
            f"Task `{task.task_id}` signal on ({sig.counter_param}, page={sig.page_id}) symbolic increment "
            f"`{sig.expected_val}` can exceed uint32 ({max(s_lo, s_hi)})",
          )
          continue
        prior_per_cta_n_coeff[key] = prior_per_cta_n_coeff.get(key, 0) + s_info.cta_coeff
        prior_per_cta_const[key] = prior_per_cta_const.get(key, 0) + s_info.cta_offset
        if min(s_lo, s_hi) > 0:
          prior_pos_signals[key] = prior_pos_signals.get(key, 0) + 1
      else:
        _err(
          errors,
          fn,
          "task_tape_unproven_signal",
          f"Task `{task.task_id}` signal on ({sig.counter_param}, page={sig.page_id}) has unproven symbolic "
          f"increment `{sig.expected_val}` (cannot prove positive contribution or absence of uint32 wraparound)",
        )
        continue

      # Verify accumulated signals across up to max_ctas CTAs never wrap uint32.
      s_c = prior_per_cta_const.get(key, 0)
      s_n = prior_per_cta_n_coeff.get(key, 0)
      max_accum = max_ctas * (s_n * max_ctas + s_c)
      if max_accum > UINT32_MAX:
        _err(
          errors,
          fn,
          "task_tape_signal_overflow",
          f"Accumulated signals on ({sig.counter_param}, page={sig.page_id}) can reach {max_accum} "
          f"across up to {max_ctas} CTAs, wrapping 32-bit unsigned counter (> {UINT32_MAX})",
        )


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
  const_env, grid_uniform_names, cta_uniform_names, cta_vars, cta_clamp_bound = _collect_kernel_env(fn)

  # 32-bit work queue wraparound guard
  for wq in work_queue_params.values():
    if wq.counter_bits <= 32 and not wq.wraparound_guarded:
      _err(
        errors,
        fn,
        "work_queue_wraparound_unguarded",
        f"WorkQueueArg `{wq.name}` ({wq.counter_bits}-bit) missing wraparound guard",
      )

  # Declared page counter scope & target capability validation
  for pa in page_params.values():
    if pa.scope not in ("cluster", "gpu", "sys"):
      _err(
        errors,
        fn,
        "page_counter_invalid_scope",
        f"PageCounterArg `{pa.name}` uses illegal inter-CTA scope `{pa.scope}` (need cluster/gpu/sys)",
      )
    elif pa.scope == "cluster" and target is not None and target.kind == "cuda" and target.max_cluster_size <= 1:
      _err(
        errors,
        fn,
        "page_counter_cluster_unsupported_target",
        f"PageCounterArg `{pa.name}` cluster scope is unsupported on {target.name} "
        f"(max_cluster_size={target.max_cluster_size})",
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
  tape_barrier_ids: set[int] = set()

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

    elif isinstance(st, ForLoop):
      loop_plan = analyze_for_loop(st, const_env=const_env)
      if loop_plan.error_code is not None:
        _err(errors, fn, loop_plan.error_code, loop_plan.error_message)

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
      for task in st.tasks:
        for pb in (*task.wait_deps, *task.signal_deps):
          tape_barrier_ids.add(id(pb))
      _check_task_tape(
        st,
        page_params,
        fn,
        errors,
        const_env=const_env,
        cta_vars=cta_vars,
        cta_clamp_bound=cta_clamp_bound,
      )

    elif isinstance(st, PageCounterBarrier) and id(st) not in tape_barrier_ids:
      has_persistent_sync = True
      arg = page_params.get(st.counter_param)
      if arg is None:
        _err(
          errors,
          fn,
          "undeclared_page_counter",
          f"PageCounterBarrier references undeclared PageCounterArg `{st.counter_param}`",
        )
      elif st.page_id < 0 or st.page_id >= arg.num_pages:
        _err(
          errors,
          fn,
          "page_counter_oob",
          f"PageCounterBarrier page_id={st.page_id} out of range [0, {arg.num_pages}) for `{st.counter_param}`",
        )
      sync_plan = resolve_page_counter_sync(
        st,
        arg,
        target=target,
        cluster_size=lc.cluster_size,
        resident_ctas=max(1, lc.persistent_grid_ctas),
      )
      for code, msg in sync_plan.errors:
        _err(errors, fn, code, msg)
      c_info = analyze_counter_expr(st.expected_val, const_env=const_env, cta_vars=cta_vars)
      if c_info.kind == "invalid_syntax":
        _err(
          errors,
          fn,
          "page_counter_invalid_expr",
          f"PageCounterBarrier invalid expr `{st.expected_val}`: {c_info.reason}",
        )
      elif c_info.kind == "const" and c_info.negative:
        code = "page_counter_negative_signal" if st.op == "signal" else "page_counter_negative_threshold"
        _err(errors, fn, code, f"PageCounterBarrier negative value {c_info.exact_val}")
      elif c_info.kind == "const" and c_info.overflows_u32:
        _err(errors, fn, "page_counter_uint32_overflow", f"PageCounterBarrier value {c_info.exact_val} exceeds uint32")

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
  cta_warps = max(1, lc.threads_per_block // max(1, warp_size))
  _check_barrier_uniformity(
    fn.body,
    None,
    None,
    fn,
    errors,
    epoch_params=epoch_params,
    grid_uniform_names=grid_uniform_names,
    cta_uniform_names=cta_uniform_names,
    const_env=const_env,
    cta_warps=cta_warps,
  )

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
