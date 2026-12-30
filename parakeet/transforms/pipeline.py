"""The middle end: passes over the operator statements, then lowering.

    elaboration  ->  IndexMap / IndexReduce / IndexScan / IndexFilter
                 ->  [ passes ]  ->  loops  ->  backends

Each pass takes a function and rewrites it in place.  ``PASSES`` is the
order they run in; ``parakeet.find_broken_transform`` switches them on one
at a time, and ``config.skip_transforms`` leaves some out.  Lowering always
runs.
"""

from __future__ import annotations

import inspect
import os
import time
from dataclasses import dataclass

from ..config import config
from ..syntax import ir
from . import (
  algebraic_rewrites,
  boundary_peel,
  fusion,
  index_network,
  loop_lift,
  lowering,
  map_distribution,
  memoize_gather,
  monoid_tile,
  normalize,
  outline,
  pairwise_fold,
  reassociate,
  recurrence,
  schedule,
  shared_factors,
  simplify,
  tile_scan,
  tiling,
)
from .algebraic_properties import collect_operator_folds, has_impure_rtcall
from .analysis_context import AnalysisContext, current_analysis_context
from .verify import LoweringLevel, verify, verify_level, verify_target_hull


@dataclass(slots=True)
class IRFeatures:
  """Lightweight single-pass IR inventory used for demand-driven pass gating.

  Skipping a pass whose required IR constructs are completely absent is a
  guaranteed semantic no-op that avoids rebuilding full-function analyses
  (``BufferInfo`` / ``IndexFacts``) on large unrolled models.
  """

  has_loops: bool = False
  has_maps: bool = False
  has_reduces: bool = False
  has_filters: bool = False
  has_scans: bool = False
  has_scatters: bool = False
  has_nested_owned_map: bool = False
  has_ordered_carry: bool = False
  has_gemm: bool = False
  has_callsubs: bool = False

  @classmethod
  def scan(cls, fn: ir.Function) -> IRFeatures:
    f = cls()
    for s in ir.walk_stmts(fn.body):
      if isinstance(s, (ir.ForRange, ir.While)):
        f.has_loops = True
      elif isinstance(s, ir.IndexMap):
        f.has_maps = True
        if s.scope.owned and not s.ordered:
          f.has_nested_owned_map = True
      elif isinstance(s, ir.IndexReduce):
        f.has_reduces = True
        if not f.has_ordered_carry and any(fld.carries for fld in s.folds):
          f.has_ordered_carry = True
      elif isinstance(s, ir.IndexFilter):
        f.has_filters = True
      elif isinstance(s, ir.IndexScan):
        f.has_scans = True
      elif isinstance(s, ir.IndexScatter):
        f.has_scatters = True
      elif isinstance(s, ir.CallSub):
        f.has_callsubs = True
      elif isinstance(s, ir.Assign) and isinstance(s.value, ir.RtCall) and s.value.name == "gemm":
        f.has_gemm = True
    return f


def _pass_needed(name: str, feats: IRFeatures, options) -> bool:
  is_gpu = bool(getattr(options.target, "is_gpu", False))
  if name == "loop lift":
    return feats.has_loops
  if name == "boundary peeling":
    return bool(options.fusion) and feats.has_callsubs
  if name == "pointwise recurrence interchange":
    return feats.has_loops and feats.has_maps
  if name == "algebraic graph rewrites":
    return bool(options.fusion) and (feats.has_reduces or feats.has_scans)
  if name == "index network planning":
    return bool(options.fusion) and (feats.has_reduces or (bool(options.blas) and feats.has_gemm))
  if name == "map distribution":
    return bool(options.fusion) and feats.has_nested_owned_map
  if name == "private workspace tiling":
    return is_gpu and feats.has_nested_owned_map
  if name == "vertical fusion":
    return bool(options.fusion) and (
      feats.has_maps or feats.has_scans or feats.has_reduces or feats.has_filters or feats.has_scatters
    )
  if name == "filter fusion":
    return bool(options.fusion) and feats.has_filters
  if name == "sibling fusion":
    return bool(options.fusion) and (feats.has_maps or feats.has_reduces or feats.has_scatters)
  if name == "memoize gather":
    return bool(options.fusion) and feats.has_maps and (feats.has_reduces or feats.has_loops)
  if name in ("contraction reassociation", "monoidal tiling", "row pipeline fusion"):
    return bool(options.fusion) and feats.has_reduces
  if name == "chunkwise scan":
    return bool(options.tiling) and (feats.has_scans or feats.has_loops)
  if name == "pairwise fold tiling":
    return bool(options.tiling) and feats.has_ordered_carry
  if name in ("projected reduction tiling", "shared-factor tiling"):
    return bool(options.tiling) and feats.has_reduces
  if name in ("reduction interchange", "tiling"):
    return bool(options.tiling) and (feats.has_reduces or feats.has_scatters)
  return True


# Passes that can introduce new operator kinds requiring an updated IRFeatures scan.
_REFRESH_AFTER = frozenset(
  {
    "loop lift",
    "dead code",
    "boundary peeling",
    "algebraic graph rewrites",
    "map distribution",
    "private workspace tiling",
    "index network planning",
    "sibling fusion",
    "memoize gather",
    "chunkwise scan",
  }
)


FUSION_PASSES = [
  ("vertical fusion", fusion.fuse_vertical),
  ("filter fusion", fusion.fuse_filters),
  ("sibling fusion", fusion.fuse_siblings),
  ("contraction reassociation", reassociate.reassociate_contractions),
  ("monoidal tiling", monoid_tile.fuse_monoidal_tiles),
  ("row pipeline fusion", fusion.fuse_row_pipelines),
  ("chunkwise scan", tile_scan.tile_scans),
  ("pairwise fold tiling", pairwise_fold.tile_pairwise_folds),
]


def _distribute_maps(fn, options, ctx=None):
  map_distribution.distribute_maps(fn, options, FUSION_PASSES, ctx=ctx)


PASSES: list[tuple[str, object]] = [
  ("loop lift", loop_lift.lift_loops),
  ("dead code", simplify.dead_code),
  ("normalize", normalize.normalize),
  ("boundary peeling", boundary_peel.peel_call_boundaries),
  ("pointwise recurrence interchange", recurrence.interchange_recurrences),
  ("algebraic graph rewrites", algebraic_rewrites.rewrite_algebraic_graph),
  ("index network planning", index_network.plan_index_networks),
  ("map distribution", _distribute_maps),
  ("private workspace tiling", map_distribution.private_workspace),
  *FUSION_PASSES,
  ("memoize gather", memoize_gather.memoize_gather),
  ("projected reduction tiling", tiling.tile_projected_reductions),
  ("reduction interchange", tiling.interchange),
  ("shared-factor tiling", shared_factors.fuse_shared_factors),
  ("tiling", tiling.tiling),
]

# Built-in passes that reliably notify ``AnalysisContext`` on every IR mutation.
# Any custom or monkeypatched pass outside this set is conservatively assumed to
# have mutated the IR so ``verify()`` is never skipped for it.
_CTX_TRACKED_PASSES = frozenset(apply for _, apply in PASSES)

_ACCEPTS_CTX_CACHE: dict[object, bool] = {}


def _accepts_ctx(apply: object) -> bool:
  cached = _ACCEPTS_CTX_CACHE.get(apply)
  if cached is not None:
    return cached
  try:
    sig = inspect.signature(apply)  # type: ignore[arg-type]
    ok = "ctx" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
  except (TypeError, ValueError):
    ok = False
  _ACCEPTS_CTX_CACHE[apply] = ok
  return ok


def _verify_analysis_enabled(options) -> bool:
  if bool(getattr(options, "verify", False)) or config.verify_analysis:
    return True
  env = os.environ.get("PARAKEET_VERIFY_ANALYSIS")
  if env is None:
    return False
  return env.strip().lower() not in ("", "0", "false", "no", "off")


def _verify_contracts_enabled(options) -> bool:
  if bool(getattr(options, "verify_contracts", False)) or config.verify_contracts:
    return True
  env = os.environ.get("PARAKEET_VERIFY_CONTRACTS")
  if env is None:
    return False
  return env.strip().lower() not in ("", "0", "false", "no", "off")


def run(fn: ir.Function, options, trace=None) -> None:
  """Optimize and lower ``fn`` in place; ``trace(name, fn)`` is told after every pass."""
  t_mid0 = time.perf_counter()
  ir_stmts_before = sum(1 for _ in ir.walk_stmts(fn.body))
  check = config.verify
  verify_analysis = _verify_analysis_enabled(options)
  verify_contracts = _verify_contracts_enabled(options)
  if verify_contracts:
    from .contracts import (
      ALL_PASS_CONTRACTS,
      SSA_PASS_CONTRACTS,
      abstract_interpret_ir,
      abstract_interpret_ssa,
      check_ir_contract,
      check_ssa_contract,
    )
  off = set(getattr(options, "skip", ()))
  outlined = False
  if "block outlining" not in off and not getattr(fn, "_is_subfunction", False):
    pre_outline = abstract_interpret_ir(fn) if verify_contracts else None
    outlined = outline.outline_repeated_blocks(fn)
    if verify_contracts and outlined and pre_outline is not None:
      check_ir_contract(ALL_PASS_CONTRACTS["block outlining"], pre_outline, abstract_interpret_ir(fn), fn)
  if check:
    verify(fn, "after block outlining" if outlined else "before passes")
  if not hasattr(fn, "_pre_lower_impure_rtcall"):
    fn._pre_lower_impure_rtcall = has_impure_rtcall(fn)
  parent_ctx = current_analysis_context()
  ctx = AnalysisContext(fn, algebraic_laws=parent_ctx.algebraic_laws if parent_ctx is not None else None)
  with ctx.activate():

    def _run_pass(name: str, apply: object) -> None:
      nonlocal feats
      pre_state = abstract_interpret_ir(fn) if verify_contracts else None
      epoch_before = ctx.mutation_epoch
      body_ids_before = tuple(id(s) for s in fn.body)
      if _accepts_ctx(apply):
        apply(fn, options, ctx=ctx)  # type: ignore[operator]
      else:
        apply(fn, options)  # type: ignore[operator]
        ctx.invalidate_all()
      mutated = (
        ctx.mutation_epoch != epoch_before
        or apply not in _CTX_TRACKED_PASSES
        or tuple(id(s) for s in fn.body) != body_ids_before
      )
      if mutated and name in _REFRESH_AFTER:
        feats = IRFeatures.scan(fn)
      if verify_analysis:
        ctx.verify_against_fresh(fn, after_pass=name)
      if check and (mutated or verify_analysis):
        verify(fn, f"after {name}", verify_subs=False)
      if verify_contracts and pre_state is not None:
        contract = ALL_PASS_CONTRACTS.get(name)
        if contract is not None:
          check_ir_contract(contract, pre_state, abstract_interpret_ir(fn), fn)

    feats = IRFeatures.scan(fn)
    post_ssa_passes = PASSES
    direct_ssa = None if outlined else getattr(fn, "_ssa_function", None)
    use_direct_ssa = "ssa ir" not in off and direct_ssa is not None
    if not use_direct_ssa:
      fn._ssa_direct_emitted = False
      if outlined:
        fn._ssa_direct_bailout_reason = "outlined"
      elif "ssa ir" in off:
        fn._ssa_direct_bailout_reason = "ssa_ir_skipped"
      elif getattr(fn, "_ssa_direct_bailout_reason", None) is None:
        fn._ssa_direct_bailout_reason = "unavailable"
      if PASSES and PASSES[0][0] == "loop lift":
        name, apply = PASSES[0]
        post_ssa_passes = PASSES[1:]
        if name not in off:
          if _pass_needed(name, feats, options):
            _run_pass(name, apply)
          if trace is not None:
            trace(name, fn)
    else:
      if PASSES and PASSES[0][0] == "loop lift":
        post_ssa_passes = PASSES[1:]

    if use_direct_ssa:
      from ..ssa import (
        bufferize_ssa_to_ir,
        lift_ssa_loops,
        ssa_algebraic_simplify,
        ssa_attach_schedules,
        verify_ssa,
      )

      do_fusion = bool(options.fusion)
      do_remat = do_fusion and "vertical fusion" not in off
      do_vert = do_fusion and "vertical fusion" not in off
      do_sib = do_fusion and "sibling fusion" not in off
      do_reassoc = do_fusion and "algebraic graph rewrites" not in off
      do_filt = do_fusion and "filter fusion" not in off
      fast_math = bool(getattr(options, "fast_math", False))
      ssa_fn = direct_ssa
      has_legacy = bool((getattr(ssa_fn, "_ssa_lift_stats", None) or {}).get("legacy_stmts"))
      if "loop lift" not in off:
        pre_ssa_lift = abstract_interpret_ssa(ssa_fn) if verify_contracts else None
        if lift_ssa_loops(ssa_fn):
          if check:
            verify_ssa(ssa_fn, "after lift_ssa_loops", allow_legacy=has_legacy)
          if verify_contracts and pre_ssa_lift is not None:
            check_ssa_contract(
              SSA_PASS_CONTRACTS["lift_ssa_loops"], pre_ssa_lift, abstract_interpret_ssa(ssa_fn), ssa_fn
            )
          stats = getattr(ssa_fn, "_ssa_lift_stats", None)
          if isinstance(stats, dict):
            from ..ssa import Expand, Map, Recur, Reduce, Scatter, walk_ssa_stmts

            op_counts = {"Map": 0, "Reduce": 0, "Recur": 0, "Expand": 0, "Scatter": 0}
            for st in walk_ssa_stmts(ssa_fn.body):
              if isinstance(st, Map):
                op_counts["Map"] += 1
              elif isinstance(st, Reduce):
                op_counts["Reduce"] += 1
              elif isinstance(st, Recur):
                op_counts["Recur"] += 1
              elif isinstance(st, Expand):
                op_counts["Expand"] += 1
              elif isinstance(st, Scatter):
                op_counts["Scatter"] += 1
            stats["lifted_ops"] = op_counts
      pre_ssa_simp = abstract_interpret_ssa(ssa_fn) if verify_contracts else None
      ssa_algebraic_simplify(
        ssa_fn,
        fuse_filters=do_filt,
        rematerialize_maps=do_remat,
        fuse_vertical=do_vert,
        fuse_siblings=do_sib,
        algebraic_reassociate=do_reassoc,
        fast_math=fast_math,
      )
      if check and getattr(ssa_fn, "_simplify_changed", True):
        verify_ssa(ssa_fn, "after ssa_algebraic_simplify", allow_legacy=has_legacy)
      if verify_contracts and pre_ssa_simp is not None:
        check_ssa_contract(
          SSA_PASS_CONTRACTS["ssa_algebraic_simplify"], pre_ssa_simp, abstract_interpret_ssa(ssa_fn), ssa_fn
        )
      pre_ssa_sched = abstract_interpret_ssa(ssa_fn) if verify_contracts else None
      ssa_attach_schedules(
        ssa_fn,
        target=getattr(options, "target", None),
        allow_parallel=bool(options.parallel),
        attach_tile_hints=False,
      )
      if check:
        verify_ssa(ssa_fn, "after ssa_attach_schedules", allow_legacy=has_legacy)
      if verify_contracts and pre_ssa_sched is not None:
        check_ssa_contract(
          SSA_PASS_CONTRACTS["ssa_attach_schedules"], pre_ssa_sched, abstract_interpret_ssa(ssa_fn), ssa_fn
        )
      fn._ssa_direct_emitted = True
      fn._ssa_direct_bailout_reason = None
      buf_fn = bufferize_ssa_to_ir(ssa_fn)
      fn.params = buf_fn.params
      fn.body = buf_fn.body
      fn.results = buf_fn.results
      fn.scope = buf_fn.scope
      fn.subfunctions = buf_fn.subfunctions
      fn._ssa_lift_stats = getattr(ssa_fn, "_ssa_lift_stats", None)
      fn._ssa_bufferize_stats = getattr(buf_fn, "_ssa_bufferize_stats", None)
      ctx.invalidate_all()
      feats = IRFeatures.scan(fn)
      if feats.has_loops and "loop lift" not in off and PASSES and PASSES[0][0] == "loop lift":
        _run_pass(PASSES[0][0], PASSES[0][1])
      if trace is not None and PASSES and PASSES[0][0] == "loop lift":
        trace(PASSES[0][0], fn)
      if verify_analysis:
        ctx.verify_against_fresh(fn, after_pass="ssa ir")
      if check:
        verify_level(fn, LoweringLevel.BUFFERIZED_OPS, "after ssa bufferize", verify_subs=False)
      if trace is not None:
        trace("ssa ir", fn)
    pre_tile_folds: tuple = ()
    for name, apply in post_ssa_passes:
      if name == "chunkwise scan" and (feats.has_reduces or feats.has_scans or feats.has_scatters):
        pre_tile_folds = collect_operator_folds(fn)
      if name not in off:
        if _pass_needed(name, feats, options):
          _run_pass(name, apply)
        if trace is not None:
          trace(name, fn)
    # Drop any unreferenced subfunctions, prune universally dead CallSub result slots,
    # and propagate cross-site parameter equalities/constants before lowering subfunctions.
    boundary_peel._compact_unused_subfunctions(fn)
    if fn.subfunctions and any(not getattr(s, "_lowered", False) for s in fn.subfunctions):
      outline.prune_dead_subfunction_results(fn)
      outline._optimize_subfunction_params(fn)
    # Optimize and lower all surviving subfunctions (from modular elaboration, modular AD,
    # post-hoc outlining, or boundary peeling) once after caller high-level passes finish.
    for sub in fn.subfunctions:
      if not getattr(sub, "_lowered", False):
        run(sub, options)
        sub_stats = getattr(sub, "_analysis_stats", None)
        if sub_stats:
          ctx.stats["law_cache_hits"] += sub_stats.get("law_cache_hits", 0)
          ctx.stats["law_cache_misses"] += sub_stats.get("law_cache_misses", 0)
          ctx.stats["verifications"] += sub_stats.get("verifications", 0)
    pre_sched = abstract_interpret_ir(fn) if verify_contracts else None
    schedule.schedule_ops(fn, options)
    if check:
      verify_level(fn, LoweringLevel.SCHEDULED_OPS, "after schedule", verify_subs=False)
    if verify_contracts and pre_sched is not None:
      check_ir_contract(ALL_PASS_CONTRACTS["schedule"], pre_sched, abstract_interpret_ir(fn), fn)
    if trace is not None:
      trace("schedule", fn)
    pre_lower_folds = collect_operator_folds(fn)
    fn._op_folds = pre_lower_folds if len(pre_lower_folds) >= len(pre_tile_folds) else pre_tile_folds
    pre_zero = abstract_interpret_ir(fn) if verify_contracts else None
    simplify.elide_dead_zero_allocs(fn)
    if verify_contracts and pre_zero is not None:
      check_ir_contract(ALL_PASS_CONTRACTS["elide dead zero allocs"], pre_zero, abstract_interpret_ir(fn), fn)
    t_low0 = time.perf_counter()
    middle_end_ms = round((t_low0 - t_mid0) * 1e3, 3)
    target = getattr(options, "target", None)
    pre_low = abstract_interpret_ir(fn) if verify_contracts else None
    lowering.lower(
      fn,
      target=target,
      tiling=bool(getattr(options, "tiling", True)),
      coalesce_parloops=bool(getattr(options, "fusion", True)) and "sibling fusion" not in off,
      fast_math=bool(getattr(options, "fast_math", False)),
    )
    fn._lowered = True  # type: ignore[attr-defined]
    if verify_contracts and pre_low is not None:
      check_ir_contract(ALL_PASS_CONTRACTS["lowering"], pre_low, abstract_interpret_ir(fn), fn)
  if check:
    verify_level(fn, LoweringLevel.LOWERED_LOOPS, "after lowering", target=target)
  else:
    verify_target_hull(fn, target)
  fn._analysis_stats = dict(ctx.stats)
  fn._compile_timings = {
    "middle_end_ms": middle_end_ms,
    "lower_ms": round((time.perf_counter() - t_low0) * 1e3, 3),
    "ir_stmts_before": ir_stmts_before,
    "ir_stmts_after": sum(1 for _ in ir.walk_stmts(fn.body)),
  }


def names() -> list[str]:
  return [name for name, _ in PASSES]


__all__ = ["PASSES", "names", "run"]
