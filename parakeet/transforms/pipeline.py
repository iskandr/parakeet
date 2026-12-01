"""The middle end: passes over the operator statements, then lowering.

    elaboration  ->  IndexMap / IndexReduce / IndexScan / IndexFilter
                 ->  [ passes ]  ->  loops  ->  backends

Each pass takes a function and rewrites it in place.  ``PASSES`` is the
order they run in; ``parakeet.find_broken_transform`` switches them on one
at a time, and ``config.skip_transforms`` leaves some out.  Lowering always
runs.
"""

from __future__ import annotations

from ..config import config
from ..syntax import ir
from . import (
  fusion,
  index_network,
  loop_lift,
  lowering,
  map_distribution,
  monoid_tile,
  normalize,
  pairwise_fold,
  reassociate,
  recurrence,
  schedule,
  shared_factors,
  simplify,
  stencil_loops,
  tile_scan,
  tiling,
)
from .verify import verify, verify_schedule, verify_target_hull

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


def _distribute_maps(fn, options):
  map_distribution.distribute_maps(fn, options, FUSION_PASSES)


PASSES: list[tuple[str, object]] = [
  ("loop lift", loop_lift.lift_loops),
  ("dead code", simplify.dead_code),
  ("normalize", normalize.normalize),
  ("causal loop scheduling", stencil_loops.schedule_stencil_loops),
  ("pointwise recurrence interchange", recurrence.interchange_recurrences),
  ("index network planning", index_network.plan_index_networks),
  ("map distribution", _distribute_maps),
  ("private workspace tiling", map_distribution.private_workspace),
  *FUSION_PASSES,
  ("projected reduction tiling", tiling.tile_projected_reductions),
  ("reduction interchange", tiling.interchange),
  ("shared-factor tiling", shared_factors.fuse_shared_factors),
  ("tiling", tiling.tiling),
]


def run(fn: ir.Function, options, trace=None) -> None:
  """Optimize and lower ``fn`` in place; ``trace(name, fn)`` is told after every pass."""
  check = config.verify
  if check:
    verify(fn, "before passes")
  off = set(getattr(options, "skip", ()))
  for name, apply in PASSES:
    if name not in off:
      apply(fn, options)  # type: ignore[operator]
      if check:
        verify(fn, f"after {name}")
      if trace is not None:
        trace(name, fn)
  schedule.schedule_ops(fn, options)
  if check:
    verify_schedule(fn, "after schedule")
  if trace is not None:
    trace("schedule", fn)
  target = getattr(options, "target", None)
  lowering.lower(fn, target=target)
  if check:
    verify(fn, "after lowering")
  verify_target_hull(fn, target)


def names() -> list[str]:
  return [name for name, _ in PASSES]


__all__ = ["PASSES", "names", "run"]
