"""Operator-agnostic, TargetProfile-parameterized GPU Persistent Megakernel Planner & Emitter (#752).

Decides when adjacent or DAG-connected compiled GPU stages should be folded into a
single persistent grid launch coordinated by device-side synchronization barriers vs.
separated by normal kernel launch boundaries (which Parakeet captures in CUDA Graphs).

Design invariants
-----------------
* **Zero hardcoded operator or layer allowlists**: decisions depend strictly on
  :class:`~parakeet.target.TargetProfile` hardware parameters and stage geometry /
  resource / memory-footprint / dependency facts.
* **Deadlock-free by construction**: any persistent cross-CTA synchronization barrier
  enforces ``resident_ctas <= num_compute_units * combined_ctas_per_sm`` so all
  participating CTAs are guaranteed concurrently resident on device.
* **Explicit memory ordering**: the sense-reversing global epoch barrier pairs
  ``__syncthreads()`` with ``fence.acq_rel.gpu`` (PTX) / ``std::atomic_thread_fence``
  (host C++ simulator) and a monotonically increasing generation counter, never
  resetting shared counters before every CTA leaves the previous epoch.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .gpu_schedule import compute_ctas_per_sm_py, cuda_sm_occupancy_limits

if TYPE_CHECKING:
  from ..target import TargetProfile

# Maximum folded stage count / IR ops per megakernel to cap cold NVRTC/ptxas compile time.
MAX_MEGAKERNEL_NODES = 10
MAX_MEGAKERNEL_OPS = 48


def cuda_megakernel_mode(allow_megakernel: bool | None = None) -> str:
  """Return active CUDA megakernel policy: ``"auto"``, ``"on"``, or ``"off"``."""
  if allow_megakernel is True:
    return "on"
  if allow_megakernel is False:
    return "off"
  raw = os.environ.get("PARAKEET_CUDA_MEGAKERNEL", "").strip().lower()
  if raw in ("1", "true", "yes", "on"):
    return "on"
  if raw in ("0", "false", "no", "off"):
    return "off"
  return "auto"


@dataclass(frozen=True)
class MegakernelNode:
  """Operator-agnostic resource and geometry descriptor for one scheduled GPU kernel stage."""

  node_id: int
  name: str
  est_ctas: int
  threads_per_block: int = 256
  smem_bytes: int = 0
  regs_per_thread: int = 40
  est_duration_us: float = 20.0
  read_bytes: int = 0
  output_bytes: int = 0
  cluster_dim: tuple[int, int, int] = (1, 1, 1)
  is_external_library: bool = False
  requires_host_sync: bool = False
  has_unproven_alias: bool = False
  loop_trip_count: int = 1
  op_count: int = 4
  reads: frozenset[str] = field(default_factory=frozenset)
  writes: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class MegakernelEdge:
  """Producer-consumer dependency edge between two scheduled GPU stages.

  ``dependency_kind`` classifies the tightest statically proven synchronization granularity:
  * ``"tile_local"``: consumer tile ``t`` depends only on producer tile ``t`` (0 global atomics).
  * ``"row_group"``: consumer group depends on a bounded row/group counter (~0.6 us).
  * ``"epoch"``: consumer stage needs a full sense-reversing epoch barrier across persistent CTAs (~1.5 us).
  * ``"all_to_all"``: global all-to-all transpose/reduction requiring 100% of producer completion.
  """

  src: int
  dst: int
  intermediate_bytes: int = 0
  dependency_kind: str = "epoch"
  fine_grained_spin_tiles: int = 0


@dataclass(frozen=True)
class MegakernelDecision:
  """Explainable fold-vs-launch-boundary decision for one candidate merge."""

  src_ids: tuple[int, ...]
  dst_id: int
  should_fold: bool
  reason: str
  hard_guard_triggered: str | None
  resident_ctas: int
  combined_ctas_per_sm: int
  benefit_us: float
  penalty_us: float
  net_gain_us: float
  breakdown: dict[str, float]


@dataclass(frozen=True)
class MegakernelRegion:
  """One planned persistent megakernel region (or singleton normal launch if len == 1 and loop == 1)."""

  node_ids: tuple[int, ...]
  resident_ctas: int
  threads_per_block: int
  smem_bytes: int
  max_regs_per_thread: int
  barrier_kind: str
  loop_trip_count: int
  is_megakernel: bool
  est_saved_us: float
  decisions: tuple[MegakernelDecision, ...] = ()


@dataclass(frozen=True)
class MegakernelPartitionPlan:
  """Complete DAG partition into persistent megakernels and normal kernel launch boundaries."""

  regions: tuple[MegakernelRegion, ...]
  cut_edges: tuple[tuple[int, int], ...]
  decisions: tuple[MegakernelDecision, ...]
  total_launches_before: int
  total_launches_after: int
  total_est_saved_us: float


def _profile_gpu_params(profile: TargetProfile | None) -> tuple[int, int, int, int, int, float, float, bool]:
  """Extract ``(sm_count, l2_bytes, smem_per_sm, regs_per_sm, max_threads_per_sm,
  launch_us, hbm_gbps, supports_setmaxnreg)`` purely from ``TargetProfile``."""
  if profile is None or profile.kind != "cuda":
    return 80, 40 * 1024 * 1024, 164 * 1024, 65536, 2048, 4.5, 1500.0, False
  sm = max(1, int(profile.num_compute_units))
  l2 = max(1, int(profile.l2_bytes))
  smem = max(48 * 1024, int(profile.optin_shared_mem_bytes or profile.shared_mem_bytes or 99 * 1024))
  lim_regs, max_threads_per_sm = cuda_sm_occupancy_limits(profile)
  regs_per_sm = (
    max(32768, int(profile.register_file_bytes_per_sm // 4)) if profile.register_file_bytes_per_sm else lim_regs
  )
  cc = profile.compute_capability
  # Hardware-parameterized nominal HBM bandwidth (GB/s) and CUDA-Graph/launch floor (us).
  if cc >= (10, 0) and profile.tmem_columns > 0:
    hbm_gbps, launch_us = 8000.0, 5.0
  elif cc >= (9, 0):
    hbm_gbps, launch_us = 3350.0, 4.5
  elif cc >= (8, 0):
    hbm_gbps, launch_us = 1555.0, 4.0
  else:
    hbm_gbps, launch_us = 900.0, 5.0
  return sm, l2, smem, regs_per_sm, max_threads_per_sm, launch_us, hbm_gbps, bool(profile.supports_setmaxnreg)


def _ctas_per_sm_for(
  threads: int, smem_bytes: int, regs_per_thread: int, smem_per_sm: int, regs_per_sm: int, max_threads_per_sm: int
) -> int:
  if threads <= 0 or threads > 1024 or smem_bytes > smem_per_sm:
    return 0
  return compute_ctas_per_sm_py(
    threads=threads,
    total_smem=smem_bytes,
    regs_per_thread=regs_per_thread,
    smem_per_sm=smem_per_sm,
    regs_per_sm=regs_per_sm,
    max_threads_per_sm=max_threads_per_sm,
  )


def _wave_efficiency(est_ctas: int, cap_ctas: int) -> float:
  if est_ctas <= 0 or cap_ctas <= 0:
    return 1.0
  waves = math.ceil(est_ctas / cap_ctas)
  return float(est_ctas) / float(waves * cap_ctas)


def evaluate_megakernel_fold(
  region_nodes: Sequence[MegakernelNode],
  candidate: MegakernelNode,
  edges: Sequence[MegakernelEdge],
  profile: TargetProfile | None,
  *,
  allow_megakernel: bool | None = None,
) -> MegakernelDecision:
  """Evaluate whether folding ``candidate`` into ``region_nodes`` beats keeping a launch boundary.

  Implements all 5 hard safety guards and all 6 quantitative heuristics from Issue #752.
  """
  src_ids = tuple(n.node_id for n in region_nodes)
  mode = cuda_megakernel_mode(allow_megakernel)
  if mode == "off":
    return MegakernelDecision(
      src_ids, candidate.node_id, False, "megakernel disabled (mode=off)", "policy_off", 0, 0, 0.0, 0.0, 0.0, {}
    )

  sm, l2, smem_per_sm, regs_per_sm, max_t_sm, launch_us, hbm_gbps, has_setmaxnreg = _profile_gpu_params(profile)
  all_nodes = (*region_nodes, candidate)

  # --- Hard Guard 1: External library / opaque call ---
  if any(n.is_external_library for n in all_nodes):
    return MegakernelDecision(
      src_ids,
      candidate.node_id,
      False,
      "keep launch boundary: external library call (cuBLASLt/cuSOLVER) cannot fold",
      "external_library_call",
      0,
      0,
      0.0,
      0.0,
      0.0,
      {},
    )

  # --- Hard Guard 2: Host synchronization / dynamic host-visible allocation ---
  if any(n.requires_host_sync for n in all_nodes):
    return MegakernelDecision(
      src_ids,
      candidate.node_id,
      False,
      "keep launch boundary: host synchronization or dynamic host allocation required",
      "host_sync_or_dynamic_alloc",
      0,
      0,
      0.0,
      0.0,
      0.0,
      {},
    )

  # --- Hard Guard 4: Incompatible cluster / threadblock geometry ---
  clusters = {n.cluster_dim for n in all_nodes}
  if len(clusters) > 1 or any(c != (1, 1, 1) for c in clusters):
    return MegakernelDecision(
      src_ids,
      candidate.node_id,
      False,
      "keep launch boundary: incompatible CTA cluster geometry",
      "incompatible_cluster_geometry",
      0,
      0,
      0.0,
      0.0,
      0.0,
      {},
    )

  # --- Hard Guard 5: Unproven memory ordering / alias hazard ---
  if any(n.has_unproven_alias for n in all_nodes):
    return MegakernelDecision(
      src_ids,
      candidate.node_id,
      False,
      "keep launch boundary: unproven cross-CTA memory ordering or aliasing mutation",
      "unproven_memory_ordering",
      0,
      0,
      0.0,
      0.0,
      0.0,
      {},
    )

  # --- Hard Guard 6: Mismatched iteration domains ---
  if len({max(1, n.loop_trip_count) for n in all_nodes}) > 1:
    return MegakernelDecision(
      src_ids,
      candidate.node_id,
      False,
      "keep launch boundary: mismatched loop_trip_count across stages cannot share one flat epoch loop",
      "mismatched_loop_trip_count",
      0,
      0,
      0.0,
      0.0,
      0.0,
      {},
    )

  # --- Hard Guard 3: Persistent residency deadlock guard ---
  comb_threads = max(n.threads_per_block for n in all_nodes)
  comb_smem = max(n.smem_bytes for n in all_nodes)
  comb_regs = max(n.regs_per_thread for n in all_nodes)
  comb_ctas_sm = _ctas_per_sm_for(comb_threads, comb_smem, comb_regs, smem_per_sm, regs_per_sm, max_t_sm)
  if comb_ctas_sm <= 0:
    return MegakernelDecision(
      src_ids,
      candidate.node_id,
      False,
      "keep launch boundary: combined SMEM/registers exceed per-SM residency (deadlock risk)",
      "residency_deadlock_risk",
      0,
      0,
      0.0,
      0.0,
      0.0,
      {},
    )
  max_resident = sm * comb_ctas_sm
  max_stage_ctas = max(max(1, n.est_ctas) for n in all_nodes)
  resident_ctas = min(max_resident, max_stage_ctas)

  # --- Factor 6: Compile-time & task-opcode budget cap ---
  total_ops = sum(max(1, n.op_count) for n in all_nodes)
  if mode != "on" and (len(all_nodes) > MAX_MEGAKERNEL_NODES or total_ops > MAX_MEGAKERNEL_OPS):
    return MegakernelDecision(
      src_ids,
      candidate.node_id,
      False,
      f"keep launch boundary: compile-time budget exceeded ({len(all_nodes)} nodes, {total_ops} ops)",
      None,
      resident_ctas,
      comb_ctas_sm,
      0.0,
      float(total_ops),
      -float(total_ops),
      {"compile_budget_exceeded": float(total_ops)},
    )

  # Edges connecting region_nodes -> candidate
  src_set = set(src_ids)
  connecting = [e for e in edges if e.src in src_set and e.dst == candidate.node_id]
  total_inter_bytes = sum(max(0, e.intermediate_bytes) for e in connecting)
  dep_kinds = {e.dependency_kind for e in connecting} if connecting else {"epoch"}
  worst_dep = (
    "all_to_all"
    if "all_to_all" in dep_kinds
    else ("epoch" if "epoch" in dep_kinds else ("row_group" if "row_group" in dep_kinds else "tile_local"))
  )
  trip = max(1, min(min(n.loop_trip_count for n in region_nodes), candidate.loop_trip_count))

  # --- Factor 1: Kernel duration & launch amortization ---
  region_dur = sum(max(0.5, n.est_duration_us) for n in region_nodes)
  cand_dur = max(0.5, candidate.est_duration_us)
  launch_saved_us = launch_us * trip

  # --- Factor 2: Wave quantization & tail-bubble savings ---
  tail_saved_us = 0.0
  for n in (region_nodes[-1], candidate):
    n_occ = max(
      1, _ctas_per_sm_for(n.threads_per_block, n.smem_bytes, n.regs_per_thread, smem_per_sm, regs_per_sm, max_t_sm)
    )
    cap = sm * n_occ
    eff = _wave_efficiency(n.est_ctas, cap)
    if eff < 0.80 or n.est_ctas < sm:
      tail_saved_us += n.est_duration_us * (1.0 - eff) * 0.5 * trip

  # --- Factor 3: Intermediate L2 residency savings ---
  l2_ratio = float(total_inter_bytes) / float(l2)
  hbm_saved_us = 0.0
  if total_inter_bytes > 0 and l2_ratio <= 0.50:
    # Avoided HBM write + read round-trip in microseconds: (2 * bytes) / (hbm_gbps * 1e3 B/us)
    hbm_saved_us = (2.0 * float(total_inter_bytes) / (hbm_gbps * 1e3)) * trip
  elif total_inter_bytes > 0 and l2_ratio <= 0.75 and worst_dep in ("tile_local", "row_group"):
    hbm_saved_us = (float(total_inter_bytes) / (hbm_gbps * 1e3)) * trip

  # Reject huge L2-spilling all-to-all boundaries in auto mode
  if mode == "auto" and l2_ratio > 0.75 and worst_dep == "all_to_all":
    return MegakernelDecision(
      src_ids,
      candidate.node_id,
      False,
      f"keep launch boundary: all-to-all intermediate ({total_inter_bytes / (1024 * 1024):.1f} MiB) exceeds 75% L2",
      None,
      resident_ctas,
      comb_ctas_sm,
      round(launch_saved_us, 3),
      round(hbm_saved_us + 25.0, 3),
      -25.0,
      {"l2_ratio": round(l2_ratio, 3)},
    )

  # Reject folding two long compute-bound stages (>500 us each, <2% launch+tail savings) in auto mode
  if mode == "auto" and region_dur > 500.0 and cand_dur > 500.0:
    rel_save = (launch_saved_us + tail_saved_us + hbm_saved_us) / max(1.0, (region_dur + cand_dur) * trip)
    if rel_save < 0.02:
      return MegakernelDecision(
        src_ids,
        candidate.node_id,
        False,
        f"keep launch boundary: both stages are compute-bound ({region_dur:.0f}us / {cand_dur:.0f}us, <2% gain)",
        None,
        resident_ctas,
        comb_ctas_sm,
        round(launch_saved_us + tail_saved_us + hbm_saved_us, 3),
        0.0,
        round(-(region_dur + cand_dur) * 0.01, 3),
        {"rel_save": round(rel_save, 4)},
      )

  # --- Factor 4: Resource watermark mismatch (Registers & SMEM occupancy loss) ---
  occ_penalty_us = 0.0
  for n in all_nodes:
    solo_occ = max(
      1, _ctas_per_sm_for(n.threads_per_block, n.smem_bytes, n.regs_per_thread, smem_per_sm, regs_per_sm, max_t_sm)
    )
    if comb_ctas_sm < solo_occ:
      # Lightweight memory-bound stages suffer proportional latency-hiding loss when forced to 1 CTA/SM.
      # SM90+ setmaxnreg mitigates register-only mismatches (but not SMEM-capacity mismatches).
      smem_only_occ = max(
        1, _ctas_per_sm_for(n.threads_per_block, comb_smem, n.regs_per_thread, smem_per_sm, regs_per_sm, max_t_sm)
      )
      eff_occ = smem_only_occ if has_setmaxnreg else comb_ctas_sm
      if eff_occ < solo_occ:
        loss_frac = (float(solo_occ - eff_occ) / float(solo_occ)) * 0.65
        occ_penalty_us += n.est_duration_us * loss_frac * trip

  # --- Factor 5: Device-side barrier overhead ---
  spin_tiles = max((e.fine_grained_spin_tiles for e in connecting), default=0)
  if worst_dep == "tile_local":
    barrier_us = 0.0
  elif worst_dep == "row_group":
    barrier_us = (0.6 + 0.002 * spin_tiles) * trip
  elif worst_dep == "epoch":
    barrier_us = 1.5 * trip
  else:  # all_to_all
    barrier_us = (2.5 + 0.003 * spin_tiles) * trip

  # Small amortized compile overhead penalty (avoid folding for negligible <0.5us savings)
  compile_penalty_us = 0.5 * len(all_nodes)

  benefit_us = launch_saved_us + tail_saved_us + hbm_saved_us
  penalty_us = occ_penalty_us + barrier_us + compile_penalty_us
  net_gain_us = benefit_us - penalty_us
  should_fold = True if mode == "on" else (net_gain_us > 0.0)
  reason = (
    f"fold into persistent megakernel (net +{net_gain_us:.2f}us, barrier={worst_dep}, resident={resident_ctas} CTAs)"
    if should_fold
    else f"keep launch boundary (net {net_gain_us:.2f}us: occ_pen={occ_penalty_us:.2f}us, bar={barrier_us:.2f}us)"
  )
  return MegakernelDecision(
    src_ids=src_ids,
    dst_id=candidate.node_id,
    should_fold=should_fold,
    reason=reason,
    hard_guard_triggered=None,
    resident_ctas=resident_ctas,
    combined_ctas_per_sm=comb_ctas_sm,
    benefit_us=round(benefit_us, 3),
    penalty_us=round(penalty_us, 3),
    net_gain_us=round(net_gain_us, 3),
    breakdown={
      "launch_saved_us": round(launch_saved_us, 3),
      "tail_saved_us": round(tail_saved_us, 3),
      "hbm_saved_us": round(hbm_saved_us, 3),
      "occ_penalty_us": round(occ_penalty_us, 3),
      "barrier_us": round(barrier_us, 3),
      "compile_penalty_us": round(compile_penalty_us, 3),
      "l2_ratio": round(l2_ratio, 3),
    },
  )


def _would_create_region_cycle(
  regions: list[list[MegakernelNode]],
  reg_of: dict[int, int],
  target_reg: int,
  cand_id: int,
  edges: Sequence[MegakernelEdge],
) -> bool:
  """Return True if merging ``cand_id`` into ``target_reg`` would introduce a cycle in the region DAG."""
  # Cycle exists iff there is a path target_reg -> ... -> other_reg -> cand_id where other_reg != target_reg.
  adj: dict[int, set[int]] = {}
  for e in edges:
    rs = reg_of.get(e.src)
    rd = reg_of.get(e.dst)
    if rs is not None and rd is not None and rs != rd:
      adj.setdefault(rs, set()).add(rd)
  # Also edges into cand_id from regions other than target_reg
  preds_of_cand = {reg_of[e.src] for e in edges if e.dst == cand_id and e.src in reg_of and reg_of[e.src] != target_reg}
  if not preds_of_cand:
    return False
  # BFS from target_reg in region DAG: if we can reach any region in preds_of_cand, merging creates a cycle!
  seen = {target_reg}
  stack = [target_reg]
  while stack:
    cur = stack.pop()
    for nxt in adj.get(cur, ()):
      if nxt in preds_of_cand:
        return True
      if nxt not in seen:
        seen.add(nxt)
        stack.append(nxt)
  return False


def partition_megakernel_dag(
  nodes: Sequence[MegakernelNode],
  edges: Sequence[MegakernelEdge],
  profile: TargetProfile | None,
  *,
  allow_megakernel: bool | None = None,
) -> MegakernelPartitionPlan:
  """Greedily partition a topologically ordered GPU kernel DAG into persistent megakernels
  and explicit kernel launch boundaries while preserving strict DAG acyclicity."""
  sm, _, smem_per_sm, regs_per_sm, max_t_sm, launch_us, _, _ = _profile_gpu_params(profile)
  mode = cuda_megakernel_mode(allow_megakernel)
  node_map = {n.node_id: n for n in nodes}
  regions_nodes: list[list[MegakernelNode]] = []
  regions_decs: list[list[MegakernelDecision]] = []
  reg_of: dict[int, int] = {}
  all_decisions: list[MegakernelDecision] = []

  for node in nodes:
    # Find predecessor regions that have an edge into this node
    pred_regs = []
    for e in edges:
      if e.dst == node.node_id and e.src in reg_of:
        r_idx = reg_of[e.src]
        if r_idx not in pred_regs:
          pred_regs.append(r_idx)

    best_r: int | None = None
    best_dec: MegakernelDecision | None = None
    for r_idx in pred_regs:
      if _would_create_region_cycle(regions_nodes, reg_of, r_idx, node.node_id, edges):
        dec = MegakernelDecision(
          tuple(n.node_id for n in regions_nodes[r_idx]),
          node.node_id,
          False,
          "keep launch boundary: folding would violate DAG convexity (cycle)",
          "dag_convexity",
          0,
          0,
          0.0,
          0.0,
          0.0,
          {},
        )
        all_decisions.append(dec)
        continue
      dec = evaluate_megakernel_fold(regions_nodes[r_idx], node, edges, profile, allow_megakernel=allow_megakernel)
      all_decisions.append(dec)
      if dec.should_fold and (best_dec is None or dec.net_gain_us > best_dec.net_gain_us):
        best_r = r_idx
        best_dec = dec

    if best_r is not None and best_dec is not None:
      regions_nodes[best_r].append(node)
      regions_decs[best_r].append(best_dec)
      reg_of[node.node_id] = best_r
    else:
      r_idx = len(regions_nodes)
      regions_nodes.append([node])
      regions_decs.append([])
      reg_of[node.node_id] = r_idx

  cut_edges = tuple((e.src, e.dst) for e in edges if reg_of.get(e.src) != reg_of.get(e.dst))
  built_regions: list[MegakernelRegion] = []
  total_before = 0
  total_after = 0
  total_saved = 0.0

  for r_nodes, r_decs in zip(regions_nodes, regions_decs, strict=True):
    threads = max(n.threads_per_block for n in r_nodes)
    smem = max(n.smem_bytes for n in r_nodes)
    regs = max(n.regs_per_thread for n in r_nodes)
    raw_occ = _ctas_per_sm_for(threads, smem, regs, smem_per_sm, regs_per_sm, max_t_sm)
    resident = min(sm * raw_occ, max(max(1, n.est_ctas) for n in r_nodes)) if raw_occ > 0 else 0
    trip = max(1, min(n.loop_trip_count for n in r_nodes))
    # Single-node iterative loop (loop_trip_count > 1, eligible) can also fold K launches -> 1 persistent launch,
    # strictly gated on raw_occ > 0 so impossible resource combinations never bypass the residency guard.
    single_loop_ok = (
      len(r_nodes) == 1
      and trip > 1
      and raw_occ > 0
      and mode != "off"
      and not r_nodes[0].is_external_library
      and not r_nodes[0].requires_host_sync
      and not r_nodes[0].has_unproven_alias
      and r_nodes[0].cluster_dim == (1, 1, 1)
      and (mode == "on" or r_nodes[0].est_duration_us < 200.0)
    )
    is_mk = len(r_nodes) > 1 or single_loop_ok
    internal_edges = [
      e for e in edges if reg_of.get(e.src) == reg_of.get(e.dst) and e.src in {n.node_id for n in r_nodes}
    ]
    bar = "epoch"
    if internal_edges:
      kinds = {e.dependency_kind for e in internal_edges}
      bar = (
        "epoch"
        if ("epoch" in kinds or "all_to_all" in kinds)
        else ("row_group" if "row_group" in kinds else "tile_local")
      )
    elif not is_mk:
      bar = "none"

    launches_b = sum(max(1, n.loop_trip_count) for n in r_nodes)
    launches_a = 1 if is_mk else launches_b
    saved = sum(d.net_gain_us for d in r_decs)
    if single_loop_ok:
      saved += max(0.0, (trip - 1) * (launch_us - 1.5))

    total_before += launches_b
    total_after += launches_a
    total_saved += saved
    built_regions.append(
      MegakernelRegion(
        node_ids=tuple(n.node_id for n in r_nodes),
        resident_ctas=resident,
        threads_per_block=threads,
        smem_bytes=smem,
        max_regs_per_thread=regs,
        barrier_kind=bar,
        loop_trip_count=trip,
        is_megakernel=is_mk,
        est_saved_us=round(saved, 3),
        decisions=tuple(r_decs),
      )
    )

  _ = node_map
  return MegakernelPartitionPlan(
    regions=tuple(built_regions),
    cut_edges=cut_edges,
    decisions=tuple(all_decisions),
    total_launches_before=total_before,
    total_launches_after=total_after,
    total_est_saved_us=round(total_saved, 3),
  )


# ---------------------------------------------------------------------------
# Phase 2: Sense-Reversing Persistent Grid Epoch Barrier & Iterative Emitter
# ---------------------------------------------------------------------------


def emit_persistent_epoch_barrier_helpers() -> str:
  """Return CUDA C++ + host-simulator sense-reversing lock-free grid epoch barrier.

  Requires ``gridDim.x <= num_compute_units * ctas_per_sm`` so every CTA is
  concurrently resident. Pairs ``__syncthreads()`` with ``fence.acq_rel.gpu``
  and a monotonically advancing generation counter (zero ABA / early-reset hazard).
  """
  return r"""
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__)
static __device__ __forceinline__ void parakeet_grid_epoch_barrier(
    unsigned int* arrive_ctr,
    unsigned int* epoch_gen,
    unsigned int n_ctas,
    unsigned int* local_epoch) {
  __syncthreads();
  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    unsigned int next_gen = (*local_epoch) + 1u;
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    unsigned int arrived = atomicAdd(arrive_ctr, 1u) + 1u;
    if (arrived == n_ctas) {
      atomicExch(arrive_ctr, 0u);
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      atomicExch(epoch_gen, next_gen);
    } else {
      unsigned int cur = 0u;
      do {
        asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(cur) : "l"(epoch_gen) : "memory");
      } while (cur < next_gen);
    }
    *local_epoch = next_gen;
  }
  __syncthreads();
}

static __device__ __forceinline__ void parakeet_grid_epoch_barrier_dual(
    unsigned int* arrive_ctr,
    unsigned int* epoch_gen,
    unsigned int n_ctas,
    unsigned int* local_epoch) {
  __syncthreads();
  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    unsigned int cur_ep = *local_epoch;
    unsigned int bank = cur_ep & 1u;
    unsigned int next_gen = cur_ep + 1u;
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    unsigned int arrived = atomicAdd(&arrive_ctr[bank], 1u) + 1u;
    if (arrived == n_ctas) {
      atomicExch(&arrive_ctr[bank], 0u);
      asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
      atomicExch(&epoch_gen[bank], next_gen);
    } else {
      unsigned int cur = 0u;
      do {
        asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(cur) : "l"(&epoch_gen[bank]) : "memory");
      } while (cur < next_gen);
    }
    *local_epoch = next_gen;
  }
  __syncthreads();
}

static __device__ __forceinline__ void parakeet_page_signal(
    unsigned int* page_ctr,
    unsigned int delta) {
  asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
#if __CUDA_ARCH__ >= 700
  unsigned int old_v;
  asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;\n" : "=r"(old_v) : "l"(page_ctr), "r"(delta) : "memory");
#else
  atomicAdd(page_ctr, delta);
#endif
}

static __device__ __forceinline__ void parakeet_page_wait(
    unsigned int* page_ctr,
    unsigned int target) {
  unsigned int cur = 0u;
  do {
    asm volatile("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(cur) : "l"(page_ctr) : "memory");
  } while (cur < target);
}

static __device__ __forceinline__ void parakeet_page_signal_sys(
    unsigned int* page_ctr,
    unsigned int delta) {
  asm volatile("fence.acq_rel.sys;\n" ::: "memory");
  unsigned int old_v;
  asm volatile("atom.release.sys.global.add.u32 %0, [%1], %2;\n" : "=r"(old_v) : "l"(page_ctr), "r"(delta) : "memory");
}

static __device__ __forceinline__ void parakeet_page_wait_sys(
    unsigned int* page_ctr,
    unsigned int target) {
  unsigned int cur = 0u;
  do {
    asm volatile("ld.global.acquire.sys.b32 %0, [%1];\n" : "=r"(cur) : "l"(page_ctr) : "memory");
  } while (cur < target);
}

static __device__ __forceinline__ void parakeet_page_signal_cluster(
    unsigned int* page_ctr,
    unsigned int delta) {
#if __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1200
  asm volatile("fence.acq_rel.cluster;\n" ::: "memory");
  unsigned int old_v;
  asm volatile(
      "atom.release.cluster.global.add.u32 %0, [%1], %2;\n"
      : "=r"(old_v)
      : "l"(page_ctr), "r"(delta)
      : "memory");
#else
  parakeet_page_signal(page_ctr, delta);
#endif
}

static __device__ __forceinline__ void parakeet_page_wait_cluster(
    unsigned int* page_ctr,
    unsigned int target) {
#if __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1200
  unsigned int cur = 0u;
  do {
    asm volatile("ld.global.acquire.cluster.b32 %0, [%1];\n" : "=r"(cur) : "l"(page_ctr) : "memory");
  } while (cur < target);
#else
  parakeet_page_wait(page_ctr, target);
#endif
}

static __device__ __forceinline__ void parakeet_grid_epoch_barrier_sys(
    unsigned int* arrive_ctr,
    unsigned int* epoch_gen,
    unsigned int n_ctas,
    unsigned int* local_epoch) {
  __syncthreads();
  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    unsigned int next_gen = (*local_epoch) + 1u;
    asm volatile("fence.acq_rel.sys;\n" ::: "memory");
    unsigned int old_v = 0u;
    asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], 1;\n" : "=r"(old_v) : "l"(arrive_ctr) : "memory");
    unsigned int arrived = old_v + 1u;
    if (arrived == n_ctas) {
      unsigned int sink_v = 0u;
      asm volatile("atom.release.sys.global.exch.b32 %0, [%1], %2;\n" : "=r"(sink_v) : "l"(arrive_ctr), "r"(0u) : "memory");
      asm volatile("fence.acq_rel.sys;\n" ::: "memory");
      asm volatile("atom.release.sys.global.exch.b32 %0, [%1], %2;\n" : "=r"(sink_v) : "l"(epoch_gen), "r"(next_gen) : "memory");
    } else {
      unsigned int cur = 0u;
      do {
        asm volatile("ld.global.acquire.sys.b32 %0, [%1];\n" : "=r"(cur) : "l"(epoch_gen) : "memory");
      } while (cur < next_gen);
    }
    *local_epoch = next_gen;
  }
  __syncthreads();
}

static __device__ __forceinline__ void parakeet_grid_epoch_barrier_dual_sys(
    unsigned int* arrive_ctr,
    unsigned int* epoch_gen,
    unsigned int n_ctas,
    unsigned int* local_epoch) {
  __syncthreads();
  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
    unsigned int cur_ep = *local_epoch;
    unsigned int bank = cur_ep & 1u;
    unsigned int next_gen = cur_ep + 1u;
    asm volatile("fence.acq_rel.sys;\n" ::: "memory");
    unsigned int old_v = 0u;
    asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], 1;\n" : "=r"(old_v) : "l"(&arrive_ctr[bank]) : "memory");
    unsigned int arrived = old_v + 1u;
    if (arrived == n_ctas) {
      unsigned int sink_v = 0u;
      asm volatile("atom.release.sys.global.exch.b32 %0, [%1], %2;\n" : "=r"(sink_v) : "l"(&arrive_ctr[bank]), "r"(0u) : "memory");
      asm volatile("fence.acq_rel.sys;\n" ::: "memory");
      asm volatile("atom.release.sys.global.exch.b32 %0, [%1], %2;\n" : "=r"(sink_v) : "l"(&epoch_gen[bank]), "r"(next_gen) : "memory");
    } else {
      unsigned int cur = 0u;
      do {
        asm volatile("ld.global.acquire.sys.b32 %0, [%1];\n" : "=r"(cur) : "l"(&epoch_gen[bank]) : "memory");
      } while (cur < next_gen);
    }
    *local_epoch = next_gen;
  }
  __syncthreads();
}

static __device__ __forceinline__ void parakeet_l2_prefetch_hint(
    const void* ptr,
    long long nbytes) {
#if __CUDA_ARCH__ >= 800
  const unsigned char* p = (const unsigned char*)ptr;
  const long long limit = nbytes < 4096LL ? nbytes : 4096LL;
  for (long long off = (long long)threadIdx.x * 128LL; off < limit; off += (long long)blockDim.x * 128LL) {
    const void* line = (const void*)(p + off);
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(line));
  }
#else
  (void)ptr;
  (void)nbytes;
#endif
}
#else
#include <atomic>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
static inline void parakeet_grid_epoch_barrier(
    unsigned int* arrive_ctr,
    unsigned int* epoch_gen,
    unsigned int n_ctas,
    unsigned int* local_epoch) {
#if defined(PARAKEET_SIM_CTA_SYNC)
  PARAKEET_SIM_CTA_SYNC();
  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
#endif
  unsigned int next_gen = (*local_epoch) + 1u;
  std::atomic_thread_fence(std::memory_order_acq_rel);
#if defined(_MSC_VER)
  unsigned int arrived = (unsigned int)_InterlockedIncrement((volatile long*)arrive_ctr);
  if (arrived == n_ctas) {
    _InterlockedExchange((volatile long*)arrive_ctr, 0L);
    std::atomic_thread_fence(std::memory_order_acq_rel);
    _InterlockedExchange((volatile long*)epoch_gen, (long)next_gen);
  } else {
    while ((unsigned int)_InterlockedOr((volatile long*)epoch_gen, 0L) < next_gen) {
    }
  }
#else
  unsigned int arrived = __atomic_fetch_add(arrive_ctr, 1u, __ATOMIC_ACQ_REL) + 1u;
  if (arrived == n_ctas) {
    __atomic_store_n(arrive_ctr, 0u, __ATOMIC_RELEASE);
    std::atomic_thread_fence(std::memory_order_acq_rel);
    __atomic_store_n(epoch_gen, next_gen, __ATOMIC_RELEASE);
  } else {
    while (__atomic_load_n(epoch_gen, __ATOMIC_ACQUIRE) < next_gen) {
    }
  }
#endif
  *local_epoch = next_gen;
#if defined(PARAKEET_SIM_CTA_SYNC)
  }
  PARAKEET_SIM_CTA_SYNC();
#endif
}

static inline void parakeet_grid_epoch_barrier_dual(
    unsigned int* arrive_ctr,
    unsigned int* epoch_gen,
    unsigned int n_ctas,
    unsigned int* local_epoch) {
#if defined(PARAKEET_SIM_CTA_SYNC)
  PARAKEET_SIM_CTA_SYNC();
  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
#endif
  unsigned int cur_ep = *local_epoch;
  unsigned int bank = cur_ep & 1u;
  unsigned int next_gen = cur_ep + 1u;
  std::atomic_thread_fence(std::memory_order_acq_rel);
#if defined(_MSC_VER)
  unsigned int arrived = (unsigned int)_InterlockedIncrement((volatile long*)&arrive_ctr[bank]);
  if (arrived == n_ctas) {
    _InterlockedExchange((volatile long*)&arrive_ctr[bank], 0L);
    std::atomic_thread_fence(std::memory_order_acq_rel);
    _InterlockedExchange((volatile long*)&epoch_gen[bank], (long)next_gen);
  } else {
    while ((unsigned int)_InterlockedOr((volatile long*)&epoch_gen[bank], 0L) < next_gen) {
    }
  }
#else
  unsigned int arrived = __atomic_fetch_add(&arrive_ctr[bank], 1u, __ATOMIC_ACQ_REL) + 1u;
  if (arrived == n_ctas) {
    __atomic_store_n(&arrive_ctr[bank], 0u, __ATOMIC_RELEASE);
    std::atomic_thread_fence(std::memory_order_acq_rel);
    __atomic_store_n(&epoch_gen[bank], next_gen, __ATOMIC_RELEASE);
  } else {
    while (__atomic_load_n(&epoch_gen[bank], __ATOMIC_ACQUIRE) < next_gen) {
    }
  }
#endif
  *local_epoch = next_gen;
#if defined(PARAKEET_SIM_CTA_SYNC)
  }
  PARAKEET_SIM_CTA_SYNC();
#endif
}

static inline void parakeet_page_signal(
    unsigned int* page_ctr,
    unsigned int delta) {
  std::atomic_thread_fence(std::memory_order_acq_rel);
#if defined(_MSC_VER)
  _InterlockedExchangeAdd((volatile long*)page_ctr, (long)delta);
#else
  __atomic_fetch_add(page_ctr, delta, __ATOMIC_ACQ_REL);
#endif
}

static inline void parakeet_page_wait(
    unsigned int* page_ctr,
    unsigned int target) {
#if defined(_MSC_VER)
  while ((unsigned int)_InterlockedOr((volatile long*)page_ctr, 0L) < target) {
  }
#else
  while (__atomic_load_n(page_ctr, __ATOMIC_ACQUIRE) < target) {
  }
#endif
}

static inline void parakeet_page_signal_sys(unsigned int* page_ctr, unsigned int delta) {
  parakeet_page_signal(page_ctr, delta);
}

static inline void parakeet_page_wait_sys(unsigned int* page_ctr, unsigned int target) {
  parakeet_page_wait(page_ctr, target);
}

static inline void parakeet_page_signal_cluster(unsigned int* page_ctr, unsigned int delta) {
  parakeet_page_signal(page_ctr, delta);
}

static inline void parakeet_page_wait_cluster(unsigned int* page_ctr, unsigned int target) {
  parakeet_page_wait(page_ctr, target);
}

static inline void parakeet_grid_epoch_barrier_sys(
    unsigned int* arrive_ctr,
    unsigned int* epoch_gen,
    unsigned int n_ctas,
    unsigned int* local_epoch) {
  parakeet_grid_epoch_barrier(arrive_ctr, epoch_gen, n_ctas, local_epoch);
}

static inline void parakeet_grid_epoch_barrier_dual_sys(
    unsigned int* arrive_ctr,
    unsigned int* epoch_gen,
    unsigned int n_ctas,
    unsigned int* local_epoch) {
  parakeet_grid_epoch_barrier_dual(arrive_ctr, epoch_gen, n_ctas, local_epoch);
}

static inline void parakeet_l2_prefetch_hint(const void* ptr, long long nbytes) {
  (void)ptr;
  (void)nbytes;
}
#endif
""".lstrip()


def emit_persistent_iterative_megakernel(
  kernel_name: str,
  stage_bodies: Sequence[str],
  *,
  extra_params: Sequence[str] = (),
  threads_per_block: int = 256,
  max_resident_ctas: int = 128,
) -> str:
  """Emit a 1-launch persistent iterative CUDA megakernel executing ``stage_bodies``
  for ``parakeet_iters`` epochs across ``gridDim.x <= max_resident_ctas`` persistent CTAs.

  Each stage body receives:
  * ``parakeet_iter`` (current epoch ``0 .. parakeet_iters - 1``),
  * ``parakeet_cta`` (``blockIdx.x``), ``parakeet_n_ctas`` (``gridDim.x``),
  * ``parakeet_tid`` (``threadIdx.x``), ``parakeet_nt`` (``blockDim.x``).
  """
  if not stage_bodies:
    raise ValueError("stage_bodies must be non-empty")
  if max_resident_ctas < 1:
    raise ValueError(f"max_resident_ctas must be >= 1, got {max_resident_ctas}")
  params = [
    "long long parakeet_iters",
    "unsigned int* parakeet_arrive_ctr",
    "unsigned int* parakeet_epoch_gen",
    *extra_params,
  ]
  lines: list[str] = [
    emit_persistent_epoch_barrier_helpers(),
    f"/* Persistent iterative megakernel: resident_ctas <= {int(max_resident_ctas)}, threads={int(threads_per_block)} */",
    f'extern "C" __global__ void __launch_bounds__({int(threads_per_block)}) {kernel_name}(',
    "    " + ",\n    ".join(params) + ") {",
    f"  const unsigned int parakeet_n_ctas = gridDim.x <= {int(max_resident_ctas)}u ? gridDim.x : {int(max_resident_ctas)}u;",
    "  const unsigned int parakeet_cta = blockIdx.x;",
    "  if (parakeet_cta >= parakeet_n_ctas) return;",
    "  const unsigned int parakeet_tid = threadIdx.x;",
    "  const unsigned int parakeet_nt = blockDim.x;",
    "  unsigned int parakeet_local_epoch = 0u;",
    "  for (long long parakeet_iter = 0; parakeet_iter < parakeet_iters; ++parakeet_iter) {",
  ]
  for s_idx, body in enumerate(stage_bodies):
    lines.append(f"    /* Stage {s_idx} */")
    lines.append("    {")
    for bl in body.splitlines():
      lines.append(f"      {bl}")
    lines.append("    }")
    lines.append(
      "    parakeet_grid_epoch_barrier(parakeet_arrive_ctr, parakeet_epoch_gen, parakeet_n_ctas, &parakeet_local_epoch);"
    )
  lines.append("  }")
  lines.append("}")
  return "\n".join(lines) + "\n"


emit_megakernel_sync_helpers = emit_persistent_epoch_barrier_helpers


__all__ = [
  "MAX_MEGAKERNEL_NODES",
  "MAX_MEGAKERNEL_OPS",
  "MegakernelDecision",
  "MegakernelEdge",
  "MegakernelNode",
  "MegakernelPartitionPlan",
  "MegakernelRegion",
  "cuda_megakernel_mode",
  "emit_megakernel_sync_helpers",
  "emit_persistent_epoch_barrier_helpers",
  "emit_persistent_iterative_megakernel",
  "evaluate_megakernel_fold",
  "partition_megakernel_dag",
]
