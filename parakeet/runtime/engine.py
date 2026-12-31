"""Cohesive runtime ExecutionEngine coordinating memory budgeting, vendor-library
selection, 2-stream CUDA overlap gating, and live-VRAM pressure adaptation.

Replaces scattered heuristic decisions with one explicit, inspectable
`ExecutionPlan` that:

1. Accounts for vendor-library scratch workspaces (such as cuBLASLt's 32 MiB
   workspace on CUDA) — inspecting compiled CUDA kernel descriptors first so
   planner and runtime always agree — before deciding whether a workload fits
   in direct mode.
2. Keeps direct mode completely free of arena evictions so CUDA Graphs and warm
   allocator arenas remain hot.
3. Re-evaluates `VendorLibRegistry` on the
   actual planned chunk shape when out-of-core chunking is required.
4. Roofline-gates 2-stream double-buffered CUDA overlap
   (`TwoStreamChunkPipeline`) against
   sequential chunk dependencies, overlap configuration/driver availability,
   multi-chunk count, non-zero transfer bytes, full double-buffer + live output
   headroom, and compute-vs-transfer overlap benefit.
5. Implements a deterministic 3-step live-VRAM pressure degradation ladder:
   `evict_idle_arenas -> drop_to_1stream -> shrink_chunk`, raising
   `MemoryError` if even `min_chunk_size` exceeds the live budget.
"""

from __future__ import annotations

import math
import pickle
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..backends.vendor_libs import (
  VendorCandidate,
  VendorDecision,
  VendorLibRegistry,
  VendorOpKind,
  get_vendor_registry,
  normalize_vendor_backend,
)
from ..config import config
from ..ndtypes import BufType
from ..syntax import ir

if TYPE_CHECKING:
  from ..backends.cuda_overlap import OverlapStats
  from ..target import TargetProfile
  from ..transforms.memory_budget import FootprintReport

#: Default cuBLASLt per-pool workspace size reserved on CUDA (matches native runtime).
CUBLASLT_WORKSPACE_BYTES = 32 * 1024 * 1024

#: Fraction of live free VRAM used as the safe working-set budget.
LIVE_VRAM_SAFETY_RATIO = 0.80

#: Reference PCIe Gen4 x16 sustained transfer bandwidth (24 GiB/s).
DEFAULT_PCIE_BW_BPS = 24 * 1024**3

#: Reference effective CUDA streaming memory bandwidth (400 GiB/s).
DEFAULT_HBM_BW_BPS = 400 * 1024**3

#: Reference FP32 compute throughput on an 80-SM CUDA GPU (16 TFLOP/s).
DEFAULT_PEAK_FLOPS = 16e12

#: Minimum per-chunk transfer payload before 2-stream overlap amortizes stream/event setup.
DEFAULT_MIN_OVERLAP_BYTES = 64 * 1024

#: Minimum compute/transfer and transfer/compute time ratio for meaningful overlap benefit.
OVERLAP_BENEFIT_MIN_RATIO = 0.05

_SEQUENTIAL_STREAM_MODES = frozenset({"scan", "scatter_copy_chain", "scatter_inplace"})


class ExecutionMode(StrEnum):
  """Top-level execution mode chosen by `ExecutionEngine`."""

  DIRECT = "direct"
  CHUNKED_1STREAM = "chunked_1stream"
  CHUNKED_2STREAM = "chunked_2stream"


class PressureStep(StrEnum):
  """Deterministic live-VRAM pressure degradation steps."""

  NONE = "none"
  EVICT_IDLE_ARENAS = "evict_idle_arenas"
  DROP_TO_1STREAM = "drop_to_1stream"
  SHRINK_CHUNK = "shrink_chunk"


@dataclass(frozen=True)
class VendorWorkspaceEstimate:
  """Summary of vendor-library matching and scratch workspace reservation for a function."""

  workspace_bytes: int
  matched_ops: int
  decisions: tuple[VendorDecision, ...]


@dataclass
class ThreeStageOverlapStats:
  """Execution statistics for 3-stage `[I/O ‖ H2D ‖ GPU Update]` streaming execution (#765)."""

  chunks_processed: int = 0
  rows_processed: int = 0
  h2d_transfers: int = 0
  gpu_updates: int = 0
  spill_count: int = 0
  peak_state_bytes: int = 0
  peak_chunk_bytes: int = 0


class SpillableGroupMap:
  """VRAM-watermarked external hash aggregation state for dynamic-key `GroupMap` streaming (#765).

  Accumulates arbitrary user-defined associative per-key states in active memory.
  Whenever `active_bytes` crosses `watermark_bytes` (e.g. 50% of free VRAM),
  spills the pre-aggregated partial table to disk (or host memory), resets active
  state to identity, and merges all spilled partials at finalization using the
  exact same associative `merge_value` combiner (zero hardcoded SQL allowlists).
  """

  def __init__(
    self,
    *,
    watermark_bytes: int,
    merge_value: Callable[[Any, Any], Any],
    entry_bytes: int = 64,
    spill_to_disk: bool = True,
  ) -> None:
    self.watermark_bytes = max(64, int(watermark_bytes))
    self._merge_value = merge_value
    self._entry_bytes = max(8, int(entry_bytes))
    self._spill_to_disk = bool(spill_to_disk)
    self._active: dict[Any, Any] = {}
    self._spilled_paths: list[Path] = []
    self._spilled_mem: list[dict[Any, Any]] = []
    self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
    self.spill_count = 0
    self.peak_active_bytes = 0

  @property
  def active_bytes(self) -> int:
    return len(self._active) * self._entry_bytes

  def update_entries(self, pairs: Iterable[tuple[Any, Any]]) -> None:
    """Fold `(key, partial_val)` pairs into active state, spilling if watermark is reached."""
    merge_fn = self._merge_value
    active = self._active
    for k, v in pairs:
      if k in active:
        active[k] = merge_fn(active[k], v)
      else:
        active[k] = v
      cur_b = len(active) * self._entry_bytes
      if cur_b > self.peak_active_bytes:
        self.peak_active_bytes = cur_b
      if cur_b >= self.watermark_bytes:
        self._spill_active()

  def _spill_active(self) -> None:
    if not self._active:
      return
    if self._spill_to_disk:
      if self._tmpdir is None:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="parakeet_groupmap_spill_")
      p = Path(self._tmpdir.name) / f"spill_{self.spill_count}.pkl"
      p.write_bytes(pickle.dumps(self._active, protocol=pickle.HIGHEST_PROTOCOL))
      self._spilled_paths.append(p)
    else:
      self._spilled_mem.append(dict(self._active))
    self._active.clear()
    self.spill_count += 1

  def finalize_merged(self) -> dict[Any, Any]:
    """Associatively merge spilled partial tables in input order, then the active tail, and clean up spills."""
    merged: dict[Any, Any] = {}
    merge_fn = self._merge_value
    try:
      for p in self._spilled_paths:
        partial: dict[Any, Any] = pickle.loads(p.read_bytes())
        for k, v in partial.items():
          merged[k] = merge_fn(merged[k], v) if k in merged else v
      for partial in self._spilled_mem:
        for k, v in partial.items():
          merged[k] = merge_fn(merged[k], v) if k in merged else v
      for k, v in self._active.items():
        merged[k] = merge_fn(merged[k], v) if k in merged else v
    finally:
      self.close()
    return merged

  def close(self) -> None:
    self._active.clear()
    self._spilled_paths.clear()
    self._spilled_mem.clear()
    if self._tmpdir is not None:
      self._tmpdir.cleanup()
      self._tmpdir = None


@dataclass(frozen=True)
class ExecutionPlan:
  """Complete, immutable runtime execution plan produced by `ExecutionEngine`."""

  mode: ExecutionMode
  backend: str
  budget_bytes: int
  free_vram_bytes: int
  total_vram_bytes: int
  estimated_peak_bytes: int
  vendor_workspace_bytes: int
  effective_budget_bytes: int
  chunk_size: int | None
  num_chunks: int
  overlap_enabled: bool
  overlap_reason: str
  chunk_vendor_decisions: tuple[VendorDecision, ...]
  pressure_history: tuple[PressureStep, ...]
  chunk_shape: tuple[int, ...] | None = None
  chunk_flops: int | None = None


def build_shape_env(fn: ir.Function, leaves: Sequence[Any] | None = None) -> dict[int, int]:
  """Build a `var.uid -> int` shape environment from `fn` and optional runtime `leaves`."""
  env: dict[int, int] = dict(getattr(fn, "dim_samples", {}) or {})
  if leaves is None:
    return env
  for idx, param in enumerate(fn.params):
    if idx >= len(leaves):
      break
    leaf = leaves[idx]
    if isinstance(param, ir.ArrayParam):
      shape = getattr(leaf, "shape", ())
      for dim_var, dim_val in zip(param.shape, shape):
        env[dim_var.uid] = int(dim_val)
    elif isinstance(param, ir.Var) and isinstance(leaf, (int, bool)):
      env[param.uid] = int(leaf)
  return env


def _compiled_cuda_dense_gemm_decisions(spec_or_fn: Any) -> tuple[VendorDecision, ...] | None:
  """Inspect compiled CUDA kernel descriptors for attached `dense_gemm` cuBLASLt plans.

  Returns `None` when `spec_or_fn` does not carry a compiled `module.kernels` table
  (so callers fall back to IR candidate analysis).  When a compiled module is present,
  returns a tuple of cuBLASLt `VendorDecision` entries for every kernel that
  attaches `extra["tiled"]["dense_gemm"]` (empty tuple if none do or vendor BLAS is off).
  """
  module = getattr(spec_or_fn, "module", None)
  kernels = getattr(module, "kernels", None) if module is not None else None
  if kernels is None:
    return None
  if not config.blas or not config.vendor_libs:
    return ()

  decisions: list[VendorDecision] = []
  for kernel in kernels:
    device_plan = getattr(kernel, "device", None)
    extra = getattr(device_plan, "extra", None)
    tiled = extra.get("tiled") if isinstance(extra, dict) else None
    if isinstance(tiled, dict) and (tiled.get("dense_gemm") is not None or tiled.get("multi_gemm") is not None):
      existing = tiled.get("vendor_decision")
      if isinstance(existing, VendorDecision) and existing.use_vendor and existing.library == "cublasLt":
        decisions.append(existing)
      else:
        decisions.append(
          VendorDecision(
            use_vendor=True,
            library="cublasLt",
            op_name="cublasLtMatmul",
            reason="compiled CUDA kernel attached dense_gemm descriptor (cublasLt reserves 32 MiB workspace)",
            vendor_est_us=0.0,
            compiled_est_us=0.0,
          )
        )
  return tuple(decisions)


def _resolve_dim_expr(
  expr: ir.Expr,
  uid_env: dict[int, int],
  name_env: dict[str, int],
) -> int | None:
  """Evaluate an IR integer dimension expression using `uid_env` and `name_env`."""
  if isinstance(expr, ir.Const):
    if isinstance(expr.value, bool):
      return int(expr.value)
    if isinstance(expr.value, int):
      return int(expr.value)
    return None
  if isinstance(expr, ir.Var):
    if expr.uid in uid_env:
      return uid_env[expr.uid]
    if expr.name in name_env:
      return name_env[expr.name]
    base = expr.name.rsplit("_", 1)[0]
    if base in name_env:
      return name_env[base]
    return None
  if isinstance(expr, ir.Cast):
    return _resolve_dim_expr(expr.arg, uid_env, name_env)
  if isinstance(expr, ir.Prim) and len(expr.args) == 2:
    lhs = _resolve_dim_expr(expr.args[0], uid_env, name_env)
    rhs = _resolve_dim_expr(expr.args[1], uid_env, name_env)
    if lhs is None or rhs is None:
      return None
    if expr.op == "add":
      return lhs + rhs
    if expr.op == "sub":
      return lhs - rhs
    if expr.op == "mul":
      return lhs * rhs
    if expr.op == "floordiv" and rhs != 0:
      return lhs // rhs
    if expr.op == "max":
      return max(lhs, rhs)
    if expr.op == "min":
      return min(lhs, rhs)
  return None


def _resolve_batch_dims(
  batch_dims: Sequence[ir.Expr],
  uid_env: dict[int, int],
  name_env: dict[str, int],
) -> int | None:
  if not batch_dims:
    return 1
  total = 1
  for dim_expr in batch_dims:
    val = _resolve_dim_expr(dim_expr, uid_env, name_env)
    if val is None:
      return None
    total *= val
  return total


def _stage_is_plain_load(stage: ir.TileStage, low_precision: bool) -> bool:
  val = stage.value
  if low_precision:
    return isinstance(val, ir.Cast) and isinstance(val.arg, ir.Load)
  return isinstance(val, ir.Load)


def _candidate_from_shared_tile(
  plan: ir.SharedTilePlan,
  uid_env: dict[int, int],
  name_env: dict[str, int],
) -> VendorCandidate | None:
  """Extract a `VendorCandidate` from a `SharedTilePlan`."""
  if plan.row_fold is not None or len(plan.shape) < 2 or len(plan.reduce.shape) != 1:
    return None

  from ..backends.dense_layout import match_gemm_epilogue
  from ..transforms.contraction_layout import match_matrix_unit_plan

  matched = match_matrix_unit_plan(plan)
  if matched is None:
    return None
  row_idx, col_idx, fold, initial = matched
  if initial != 0:
    return None

  stmts = [s for s in (*plan.before, *plan.after) if not isinstance(s, ir.Comment)]
  output_store: ir.Store | None = None
  for stmt in reversed(stmts):
    if isinstance(stmt, ir.Store):
      output_store = stmt
      break
  if output_store is None or output_store.atomic:
    return None

  elt = output_store.buf.type.elt
  dtype_name = elt.name
  low_prec = bool(getattr(elt, "low_precision", False))

  has_fused_prologue = not (
    _stage_is_plain_load(plan.stages[row_idx], low_prec) and _stage_is_plain_load(plan.stages[col_idx], low_prec)
  )

  defs = {s.var.uid: s.value for s in stmts if isinstance(s, ir.Assign)}
  ep_ok, bias_load, epilogue = match_gemm_epilogue(output_store.value, fold.result, elt, defs)
  has_bias = bias_load is not None
  has_fused_nonnative_epilogue = not ep_ok
  if not ep_ok:
    epilogue = "none"

  m_val = _resolve_dim_expr(plan.shape[-2], uid_env, name_env)
  n_val = _resolve_dim_expr(plan.shape[-1], uid_env, name_env)
  k_val = _resolve_dim_expr(plan.reduce.shape[0], uid_env, name_env)
  batch_val = _resolve_batch_dims(plan.shape[:-2], uid_env, name_env)

  if epilogue == "relu" and has_bias:
    kind = VendorOpKind.GEMM_BIAS_RELU
  elif epilogue == "gelu" and has_bias:
    kind = VendorOpKind.GEMM_BIAS_GELU
  elif has_bias:
    kind = VendorOpKind.GEMM_BIAS
  elif len(plan.shape) > 2:
    kind = VendorOpKind.BATCHED_GEMM
  else:
    kind = VendorOpKind.GEMM

  return VendorCandidate(
    kind=kind,
    dtype=dtype_name,
    m=m_val,
    n=n_val,
    k=k_val,
    batch=batch_val,
    has_bias=has_bias,
    epilogue=epilogue,
    has_fused_prologue=has_fused_prologue,
    has_fused_nonnative_epilogue=has_fused_nonnative_epilogue,
  )


def _candidate_from_rtcall(
  rtcall: ir.RtCall,
  uid_env: dict[int, int],
  name_env: dict[str, int],
) -> VendorCandidate | None:
  """Extract a `VendorCandidate` from a BLAS / cuBLASLt `RtCall`."""
  name_l = rtcall.name.lower()
  if rtcall.name in ("gemm", "gemm_acc") and len(rtcall.args) >= 14:
    dbl = _resolve_dim_expr(rtcall.args[0], uid_env, name_env)
    dtype_name = "float64" if dbl == 1 else "float32"
    m_val = _resolve_dim_expr(rtcall.args[11], uid_env, name_env)
    n_val = _resolve_dim_expr(rtcall.args[12], uid_env, name_env)
    k_val = _resolve_dim_expr(rtcall.args[13], uid_env, name_env)
    return VendorCandidate(
      kind=VendorOpKind.GEMM,
      dtype=dtype_name,
      m=m_val,
      n=n_val,
      k=k_val,
      batch=1,
    )

  is_vendor_rtcall = (
    "cublas" in name_l or name_l.startswith("gemm") or name_l.startswith("gemv") or name_l.startswith("syrk")
  )
  if not is_vendor_rtcall:
    return None

  if "gemv" in name_l:
    kind = VendorOpKind.GEMV
  elif "syrk" in name_l:
    kind = VendorOpKind.SYRK
  elif "batch" in name_l:
    kind = VendorOpKind.BATCHED_GEMM
  else:
    kind = VendorOpKind.GEMM

  dtype_name = "float32"
  int_dims: list[int] = []
  for arg in rtcall.args:
    if isinstance(arg.type, BufType):
      dtype_name = arg.type.elt.name
    else:
      resolved = _resolve_dim_expr(arg, uid_env, name_env)
      if resolved is not None and resolved > 0:
        int_dims.append(resolved)

  if len(int_dims) >= 3:
    m_val, n_val, k_val = int_dims[-3], int_dims[-2], int_dims[-1]
  else:
    m_val = n_val = k_val = None

  return VendorCandidate(
    kind=kind,
    dtype=dtype_name,
    m=m_val,
    n=n_val,
    k=k_val,
    batch=1,
  )


def _extract_vendor_candidates(
  fn: ir.Function,
  shape_env: Mapping[int | str, int] | None = None,
) -> tuple[VendorCandidate, ...]:
  """Inspect `fn` (and its subfunctions) for post-bufferization contraction / BLAS candidates."""
  uid_env: dict[int, int] = dict(getattr(fn, "dim_samples", {}) or {})
  name_env: dict[str, int] = {}
  if shape_env is not None:
    for key, val in shape_env.items():
      if isinstance(key, int):
        uid_env[key] = int(val)
      elif isinstance(key, str):
        name_env[key] = int(val)

  candidates: list[VendorCandidate] = []
  functions = [fn, *getattr(fn, "subfunctions", ())]
  for sub_fn in functions:
    local_uid = dict(uid_env)
    for stmt in ir.walk_stmts(sub_fn.body):
      if isinstance(stmt, ir.Assign) and not isinstance(stmt.var.type, BufType):
        val = _resolve_dim_expr(stmt.value, local_uid, name_env)
        if val is not None:
          local_uid[stmt.var.uid] = val

      if isinstance(stmt, (ir.ParLoop, ir.IndexTile)) and stmt.shared_tile is not None:
        cand = _candidate_from_shared_tile(stmt.shared_tile, local_uid, name_env)
        if cand is not None:
          candidates.append(cand)

      for expr in ir.stmt_exprs(stmt):
        for node in ir.walk_expr(expr):
          if isinstance(node, ir.RtCall):
            cand = _candidate_from_rtcall(node, local_uid, name_env)
            if cand is not None:
              candidates.append(cand)

  return tuple(candidates)


def _scale_candidate_for_chunk(
  candidate: VendorCandidate,
  *,
  chunk_size: int | None,
  extent: int | None,
) -> VendorCandidate:
  """Project `candidate` onto the actual planned chunk shape for late re-evaluation."""
  if chunk_size is None or chunk_size <= 0:
    return candidate
  if extent is not None and extent > 0 and chunk_size >= extent:
    return candidate

  m_val = candidate.m
  n_val = candidate.n
  k_val = candidate.k
  batch_val = candidate.batch

  if batch_val is not None and batch_val > 1 and (extent is None or batch_val == extent):
    batch_val = chunk_size
  elif m_val is not None and (extent is None or m_val == extent):
    m_val = chunk_size
  elif n_val is not None and extent is not None and n_val == extent:
    n_val = chunk_size
  elif k_val is not None and extent is not None and k_val == extent:
    k_val = chunk_size
  elif m_val is not None:
    if extent is not None and extent > 0:
      m_val = max(1, int(m_val * chunk_size / extent))
    else:
      m_val = min(m_val, chunk_size)
  else:
    m_val = chunk_size

  return replace(
    candidate,
    m=m_val,
    n=n_val,
    k=k_val,
    batch=batch_val,
    est_flops=None,
    est_bytes=None,
  )


def _select_vendor_decision(
  registry: VendorLibRegistry,
  backend: str,
  candidate: VendorCandidate,
  *,
  profile: TargetProfile | None = None,
) -> VendorDecision:
  if hasattr(registry, "select"):
    return registry.select(backend, candidate, profile=profile)
  return registry.decide(backend, candidate, profile=profile)


def _workspace_bytes_for_decisions(backend_key: str, decisions: Sequence[VendorDecision]) -> int:
  if backend_key != "cuda":
    return 0
  for dec in decisions:
    if dec.use_vendor and dec.library == "cublasLt":
      return CUBLASLT_WORKSPACE_BYTES
  return 0


def _estimate_chunk_compute_time_s(
  *,
  eff_chunk_peak: int,
  chunk_flops: int | None,
  chunk_cands: Sequence[VendorCandidate],
  profile: TargetProfile | None,
  hbm_bw_bps: float | None,
) -> float:
  """Estimate per-chunk GPU compute time in seconds for the overlap roofline gate."""
  sm_count = int(profile.num_compute_units) if (profile is not None and profile.num_compute_units > 0) else 80
  peak_flops = DEFAULT_PEAK_FLOPS * (max(sm_count, 8) / 80.0)
  eff_hbm_bw = float(hbm_bw_bps) if hbm_bw_bps is not None else float(DEFAULT_HBM_BW_BPS)

  if chunk_flops is not None:
    return max(0.0, float(chunk_flops)) / max(peak_flops, 1.0)

  resolved_flops = [c.resolved_flops() for c in chunk_cands]
  if resolved_flops and all(f is not None for f in resolved_flops):
    total_flops = sum(int(f) for f in resolved_flops if f is not None)
    return max(total_flops / max(peak_flops, 1.0), eff_chunk_peak / max(eff_hbm_bw, 1.0))

  return eff_chunk_peak / max(eff_hbm_bw, 1.0)


class ExecutionEngine:
  """Unified planner and runtime pressure adapter for Parakeet execution."""

  def __init__(self, *, vendor_registry: VendorLibRegistry | None = None) -> None:
    self._vendor_registry = vendor_registry
    self._last_plan: ExecutionPlan | None = None
    self._last_overlap_stats: OverlapStats | None = None
    self._last_stream_plan: Any = None
    self._last_stream_stats: ThreeStageOverlapStats | None = None

  @property
  def vendor_registry(self) -> VendorLibRegistry:
    return self._vendor_registry if self._vendor_registry is not None else get_vendor_registry()

  @property
  def last_plan(self) -> ExecutionPlan | None:
    return self._last_plan

  @property
  def last_overlap_stats(self) -> OverlapStats | None:
    return self._last_overlap_stats

  @property
  def last_stream_plan(self) -> Any:
    return self._last_stream_plan

  @property
  def last_stream_stats(self) -> ThreeStageOverlapStats | None:
    return self._last_stream_stats

  def record_plan(self, plan: ExecutionPlan) -> ExecutionPlan:
    """Record `plan` as `last_plan` and return it."""
    self._last_plan = plan
    return plan

  def record_overlap_stats(self, stats: OverlapStats | None) -> None:
    """Record the latest `OverlapStats` from a 2-stream execution."""
    self._last_overlap_stats = stats

  def estimate_vendor_workspace(
    self,
    spec_or_fn: Any,
    backend: str,
    shape_env: Mapping[int | str, int] | None = None,
    *,
    profile: TargetProfile | None = None,
    vendor_candidates: Sequence[VendorCandidate] = (),
  ) -> VendorWorkspaceEstimate:
    """Inspect `spec_or_fn` for vendor-library usage and compute reserved scratch workspace.

    When `spec_or_fn` is a compiled CUDA specialization with `spec.module.kernels`,
    inspects the compiled kernel descriptors FIRST so that any kernel attaching
    `extra["tiled"]["dense_gemm"]` reserves the exact 32 MiB cuBLASLt workspace
    allocated by the native CUDA runtime. Falls back to IR candidate inspection when
    no compiled module is available or explicit `vendor_candidates` are supplied.
    """
    backend_key = normalize_vendor_backend(backend)

    # 1. Authoritative compiled-kernel check on CUDA (matches cuda_rt.py parakeet_pool_lt)
    if not vendor_candidates and backend_key == "cuda":
      compiled_decs = _compiled_cuda_dense_gemm_decisions(spec_or_fn)
      if compiled_decs is not None:
        ws_bytes = CUBLASLT_WORKSPACE_BYTES if compiled_decs else 0
        return VendorWorkspaceEstimate(
          workspace_bytes=ws_bytes,
          matched_ops=len(compiled_decs),
          decisions=compiled_decs,
        )

    # 2. Fallback to IR candidate analysis (or explicit vendor_candidates)
    fn: ir.Function | None = None
    if isinstance(spec_or_fn, ir.Function):
      fn = spec_or_fn
    elif spec_or_fn is not None and isinstance(getattr(spec_or_fn, "function", None), ir.Function):
      fn = spec_or_fn.function

    if vendor_candidates:
      candidates = tuple(vendor_candidates)
    elif fn is not None:
      candidates = _extract_vendor_candidates(fn, shape_env=shape_env)
    else:
      candidates = ()

    if not candidates:
      return VendorWorkspaceEstimate(workspace_bytes=0, matched_ops=0, decisions=())

    reg = self.vendor_registry
    decisions = tuple(_select_vendor_decision(reg, backend_key, cand, profile=profile) for cand in candidates)
    matched_ops = sum(1 for dec in decisions if dec.use_vendor)
    workspace_bytes = _workspace_bytes_for_decisions(backend_key, decisions)
    return VendorWorkspaceEstimate(
      workspace_bytes=workspace_bytes,
      matched_ops=matched_ops,
      decisions=decisions,
    )

  def plan(
    self,
    spec_or_fn: Any,
    report: FootprintReport,
    backend: str,
    *,
    budget_bytes: int,
    free_vram_bytes: int = 0,
    total_vram_bytes: int = 0,
    stream_mode: str | None = None,
    chunk_size: int | None = None,
    chunk_shape: tuple[int, ...] | None = None,
    num_chunks: int | None = None,
    extent: int | None = None,
    chunk_peak_bytes: int | None = None,
    chunk_staging_bytes: int = 0,
    chunk_flops: int | None = None,
    pcie_bw_bps: float = DEFAULT_PCIE_BW_BPS,
    hbm_bw_bps: float | None = None,
    min_overlap_bytes: int = DEFAULT_MIN_OVERLAP_BYTES,
    overlap_available: bool = False,
    overlap_config: bool | None = None,
    has_sequential_chunk_dep: bool = False,
    vendor_candidates: Sequence[VendorCandidate] = (),
    chunk_vendor_candidates: Sequence[VendorCandidate] = (),
    shape_env: Mapping[int | str, int] | None = None,
    chunk_shape_env: Mapping[int | str, int] | None = None,
    profile: TargetProfile | None = None,
    use_additional_peak: bool = False,
    pressure_history: Sequence[PressureStep] = (),
  ) -> ExecutionPlan:
    """Construct a cohesive `ExecutionPlan` for `spec_or_fn` under `budget_bytes`."""
    backend_key = normalize_vendor_backend(backend)
    fn: ir.Function | None = None
    if isinstance(spec_or_fn, ir.Function):
      fn = spec_or_fn
    elif spec_or_fn is not None and isinstance(getattr(spec_or_fn, "function", None), ir.Function):
      fn = spec_or_fn.function

    if profile is None and spec_or_fn is not None:
      dev = getattr(getattr(spec_or_fn, "backend", None), "_device", None)
      profile = getattr(dev, "profile", None)

    reg = self.vendor_registry
    compiled_decs: tuple[VendorDecision, ...] | None = None
    if not vendor_candidates and backend_key == "cuda":
      compiled_decs = _compiled_cuda_dense_gemm_decisions(spec_or_fn)

    if vendor_candidates:
      full_candidates = tuple(vendor_candidates)
    elif fn is not None:
      full_candidates = _extract_vendor_candidates(fn, shape_env=shape_env)
    else:
      full_candidates = ()

    if compiled_decs is not None:
      full_vendor_ws = CUBLASLT_WORKSPACE_BYTES if compiled_decs else 0
    else:
      full_decisions = tuple(
        _select_vendor_decision(reg, backend_key, cand, profile=profile) for cand in full_candidates
      )
      full_vendor_ws = _workspace_bytes_for_decisions(backend_key, full_decisions)

    budget_i = max(0, int(budget_bytes))
    needed_peak = int(report.additional_peak_bytes if use_additional_peak else report.peak_bytes)
    history_t = tuple(pressure_history)

    # 1. Direct mode: fits within budget including vendor workspace -> zero eviction, keep CUDA Graphs hot
    if needed_peak + full_vendor_ws <= budget_i and chunk_size is None and chunk_shape is None and stream_mode is None:
      exec_plan = ExecutionPlan(
        mode=ExecutionMode.DIRECT,
        backend=backend_key,
        budget_bytes=budget_i,
        free_vram_bytes=max(0, int(free_vram_bytes)),
        total_vram_bytes=max(0, int(total_vram_bytes)),
        estimated_peak_bytes=needed_peak,
        vendor_workspace_bytes=full_vendor_ws,
        effective_budget_bytes=max(1, budget_i - full_vendor_ws),
        chunk_size=None,
        num_chunks=1,
        overlap_enabled=False,
        overlap_reason="fits_in_budget",
        chunk_vendor_decisions=(),
        pressure_history=history_t,
        chunk_shape=None,
      )
      return self.record_plan(exec_plan)

    # 2. Chunked mode: always extract/scale VendorCandidates on the actual planned chunk
    #    shape so chunk_vendor_decisions and derived chunk_flops reflect chunk dims, while
    #    still reserving 32 MiB whenever any compiled CUDA kernel attaches dense_gemm.
    if chunk_vendor_candidates:
      chunk_cands = tuple(chunk_vendor_candidates)
    elif chunk_shape_env is not None and fn is not None:
      chunk_cands = _extract_vendor_candidates(fn, shape_env=chunk_shape_env)
    elif full_candidates:
      chunk_cands = tuple(
        _scale_candidate_for_chunk(cand, chunk_size=chunk_size, extent=extent) for cand in full_candidates
      )
    else:
      chunk_cands = ()

    if chunk_cands:
      chunk_decisions = tuple(_select_vendor_decision(reg, backend_key, cand, profile=profile) for cand in chunk_cands)
    elif compiled_decs is not None:
      chunk_decisions = compiled_decs
    else:
      chunk_decisions = ()

    if compiled_decs is not None:
      chunk_vendor_ws = CUBLASLT_WORKSPACE_BYTES if compiled_decs else 0
    else:
      chunk_vendor_ws = _workspace_bytes_for_decisions(backend_key, chunk_decisions)

    if chunk_flops is not None:
      resolved_chunk_flops: int | None = max(0, int(chunk_flops))
    elif chunk_cands:
      cand_flops = [c.resolved_flops() for c in chunk_cands]
      if any(f is not None for f in cand_flops):
        resolved_chunk_flops = sum(int(f) for f in cand_flops if f is not None)
      else:
        resolved_chunk_flops = None
    else:
      resolved_chunk_flops = None

    effective_budget = max(1, budget_i - chunk_vendor_ws)

    resolved_chunk_shape: tuple[int, ...] | None
    if chunk_shape is not None:
      resolved_chunk_shape = tuple(int(d) for d in chunk_shape)
    elif chunk_size is not None:
      resolved_chunk_shape = (int(chunk_size),)
    else:
      resolved_chunk_shape = None

    if num_chunks is not None:
      resolved_num_chunks = max(1, int(num_chunks))
    elif chunk_size is not None and chunk_size > 0 and extent is not None and extent > 0:
      resolved_num_chunks = max(1, math.ceil(int(extent) / int(chunk_size)))
    else:
      resolved_num_chunks = 1

    if chunk_peak_bytes is not None:
      eff_chunk_peak = max(0, int(chunk_peak_bytes))
    elif chunk_size is not None and chunk_size > 0 and extent is not None and extent > 0:
      eff_chunk_peak = math.ceil(needed_peak * (int(chunk_size) / int(extent)))
    else:
      eff_chunk_peak = needed_peak

    staging_b = max(0, int(chunk_staging_bytes))
    # Two double-buffered staging slots PLUS the live computed chunk peak during copy
    two_stream_peak = eff_chunk_peak + 2 * staging_b
    overlap_cfg = bool(config.cuda_overlap) if overlap_config is None else bool(overlap_config)
    is_sequential = bool(has_sequential_chunk_dep) or (
      stream_mode is not None and stream_mode in _SEQUENTIAL_STREAM_MODES
    )

    # 3. Roofline-gate chunked_2stream vs chunked_1stream
    if backend_key != "cuda":
      mode = ExecutionMode.CHUNKED_1STREAM
      overlap_enabled = False
      overlap_reason = "non_cuda_backend"
    elif not overlap_cfg:
      mode = ExecutionMode.CHUNKED_1STREAM
      overlap_enabled = False
      overlap_reason = "overlap_disabled"
    elif not overlap_available:
      mode = ExecutionMode.CHUNKED_1STREAM
      overlap_enabled = False
      overlap_reason = "driver_unavailable"
    elif is_sequential:
      mode = ExecutionMode.CHUNKED_1STREAM
      overlap_enabled = False
      overlap_reason = "sequential_dependency"
    elif resolved_num_chunks < 2:
      mode = ExecutionMode.CHUNKED_1STREAM
      overlap_enabled = False
      overlap_reason = "single_chunk"
    elif staging_b <= 0:
      mode = ExecutionMode.CHUNKED_1STREAM
      overlap_enabled = False
      overlap_reason = "zero_transfer_bytes"
    elif two_stream_peak + chunk_vendor_ws > budget_i:
      mode = ExecutionMode.CHUNKED_1STREAM
      overlap_enabled = False
      overlap_reason = "insufficient_double_buffer_headroom"
    else:
      transfer_time_s = staging_b / max(float(pcie_bw_bps), 1.0)
      compute_time_s = _estimate_chunk_compute_time_s(
        eff_chunk_peak=eff_chunk_peak,
        chunk_flops=chunk_flops,
        chunk_cands=chunk_cands,
        profile=profile,
        hbm_bw_bps=hbm_bw_bps,
      )
      min_bytes = max(0, int(min_overlap_bytes))
      has_benefit = (
        staging_b >= min_bytes
        and compute_time_s >= OVERLAP_BENEFIT_MIN_RATIO * transfer_time_s
        and transfer_time_s >= OVERLAP_BENEFIT_MIN_RATIO * compute_time_s
      )
      if not has_benefit:
        mode = ExecutionMode.CHUNKED_1STREAM
        overlap_enabled = False
        overlap_reason = "no_overlap_benefit"
      else:
        mode = ExecutionMode.CHUNKED_2STREAM
        overlap_enabled = True
        overlap_reason = "2stream_roofline_ok"

    planned_peak = two_stream_peak if overlap_enabled else eff_chunk_peak
    exec_plan = ExecutionPlan(
      mode=mode,
      backend=backend_key,
      budget_bytes=budget_i,
      free_vram_bytes=max(0, int(free_vram_bytes)),
      total_vram_bytes=max(0, int(total_vram_bytes)),
      estimated_peak_bytes=planned_peak,
      vendor_workspace_bytes=chunk_vendor_ws,
      effective_budget_bytes=effective_budget,
      chunk_size=chunk_size,
      num_chunks=resolved_num_chunks,
      overlap_enabled=overlap_enabled,
      overlap_reason=overlap_reason,
      chunk_vendor_decisions=chunk_decisions,
      pressure_history=history_t,
      chunk_shape=resolved_chunk_shape,
      chunk_flops=resolved_chunk_flops,
    )
    return self.record_plan(exec_plan)

  def adapt_under_pressure(
    self,
    plan: ExecutionPlan,
    *,
    live_free_bytes: int,
    chunk_peak_bytes: int,
    chunk_staging_bytes: int,
    current_chunk_size: int,
    min_chunk_size: int = 1,
    evict_fn: Callable[[], int] | None = None,
    requery_free_fn: Callable[[], int | None] | None = None,
    estimate_chunk_peak_fn: Callable[[int], int] | None = None,
  ) -> tuple[ExecutionPlan, PressureStep]:
    """Apply the smooth live-VRAM pressure degradation ladder to `plan`.

    Ladder:
      0. Fits within `int(live_free_bytes * 0.80)` -> `PressureStep.NONE`.
      1. Evict idle arenas via `evict_fn()` and re-query `requery_free_fn()`;
         if now sufficient, keep current mode & chunk size -> `EVICT_IDLE_ARENAS`.
      2. If currently `CHUNKED_2STREAM` and 1-stream peak fits in `live_budget`,
         downgrade to `CHUNKED_1STREAM` without shrinking chunks -> `DROP_TO_1STREAM`.
      3. Otherwise proportionally shrink `chunk_size` (at least halving or scaling
         by `live_budget / needed`, clamped to `>= min_chunk_size`) -> `SHRINK_CHUNK`.
         Raises `MemoryError` if even `min_chunk_size` exceeds `live_budget`.
    """
    ws = max(0, int(plan.vendor_workspace_bytes))
    peak_1s = max(0, int(chunk_peak_bytes))
    staging_b = max(0, int(chunk_staging_bytes))
    needed_1stream = peak_1s + ws
    needed_2stream = peak_1s + 2 * staging_b + ws
    needed_current = needed_2stream if plan.mode is ExecutionMode.CHUNKED_2STREAM else needed_1stream

    cur_free = max(0, int(live_free_bytes))
    cur_budget = int(cur_free * LIVE_VRAM_SAFETY_RATIO)

    # 0. Already fits cleanly -> zero disruption
    if cur_budget >= needed_current:
      return plan, PressureStep.NONE

    history = list(plan.pressure_history)

    # Step 1: Evict idle arenas and re-query free VRAM
    if evict_fn is not None:
      evict_fn()
      if requery_free_fn is not None:
        requeried = requery_free_fn()
        if requeried is not None:
          cur_free = max(0, int(requeried))
          cur_budget = int(cur_free * LIVE_VRAM_SAFETY_RATIO)
      history.append(PressureStep.EVICT_IDLE_ARENAS)
      if cur_budget >= needed_current:
        updated = replace(
          plan,
          budget_bytes=max(1, cur_budget),
          free_vram_bytes=cur_free,
          effective_budget_bytes=max(1, cur_budget - ws),
          pressure_history=tuple(history),
        )
        return self.record_plan(updated), PressureStep.EVICT_IDLE_ARENAS

    # Step 2: Drop 2-stream to 1-stream before shrinking chunk size
    if plan.mode is ExecutionMode.CHUNKED_2STREAM and cur_budget >= needed_1stream:
      history.append(PressureStep.DROP_TO_1STREAM)
      updated = replace(
        plan,
        mode=ExecutionMode.CHUNKED_1STREAM,
        budget_bytes=max(1, cur_budget),
        free_vram_bytes=cur_free,
        estimated_peak_bytes=peak_1s,
        effective_budget_bytes=max(1, cur_budget - ws),
        chunk_size=current_chunk_size,
        chunk_shape=(current_chunk_size,)
        if (plan.chunk_shape is None or len(plan.chunk_shape) == 1)
        else plan.chunk_shape,
        overlap_enabled=False,
        overlap_reason="insufficient_double_buffer_headroom",
        pressure_history=tuple(history),
      )
      return self.record_plan(updated), PressureStep.DROP_TO_1STREAM

    # Step 3: Proportionally shrink chunk size (at least halving or scaling by live_budget / needed)
    if plan.mode is ExecutionMode.CHUNKED_2STREAM:
      history.append(PressureStep.DROP_TO_1STREAM)

    cur_sz = max(1, int(current_chunk_size))
    min_sz = max(1, int(min_chunk_size))

    def _est_peak(sz: int) -> int:
      if estimate_chunk_peak_fn is not None:
        return max(0, int(estimate_chunk_peak_fn(sz)))
      return max(0, math.ceil(peak_1s * (sz / cur_sz)))

    avail_for_chunk = max(0, cur_budget - ws)
    halved = cur_sz // 2
    scaled = int(cur_sz * (avail_for_chunk / max(peak_1s, 1)))
    new_chunk_size = max(min_sz, min(halved, scaled))
    if cur_sz < min_sz:
      new_chunk_size = min_sz

    new_peak = _est_peak(new_chunk_size)
    while new_peak + ws > cur_budget and new_chunk_size > min_sz:
      new_chunk_size = max(min_sz, new_chunk_size // 2)
      new_peak = _est_peak(new_chunk_size)

    if new_peak + ws > cur_budget:
      raise MemoryError(
        f"Live VRAM pressure exhausted minimum chunk size ({min_sz}): "
        f"chunk peak {new_peak:,} B + vendor workspace {ws:,} B = {new_peak + ws:,} B "
        f"exceeds live budget {cur_budget:,} B (free VRAM {cur_free:,} B)"
      )

    approx_extent = cur_sz * max(1, plan.num_chunks)
    new_num_chunks = max(1, math.ceil(approx_extent / new_chunk_size))

    history.append(PressureStep.SHRINK_CHUNK)
    updated = replace(
      plan,
      mode=ExecutionMode.CHUNKED_1STREAM,
      budget_bytes=max(1, cur_budget),
      free_vram_bytes=cur_free,
      estimated_peak_bytes=new_peak,
      effective_budget_bytes=max(1, cur_budget - ws),
      chunk_size=new_chunk_size,
      chunk_shape=(new_chunk_size,) if (plan.chunk_shape is None or len(plan.chunk_shape) == 1) else plan.chunk_shape,
      num_chunks=new_num_chunks,
      overlap_enabled=False,
      overlap_reason=(
        "insufficient_double_buffer_headroom" if plan.mode is ExecutionMode.CHUNKED_2STREAM else plan.overlap_reason
      ),
      pressure_history=tuple(history),
    )
    return self.record_plan(updated), PressureStep.SHRINK_CHUNK

  def run_host_plan_chunked(
    self,
    host_plan: Any,
    chunks: Sequence[tuple[Sequence[Any], int]],
    *,
    worker_cb: Callable[[int, list[int]], int] | None = None,
    cuda_launch_cb: Callable[[int, int, int, int, list[int]], int] | None = None,
    blas_cb: Callable[[int, list[int]], int] | None = None,
  ) -> list[tuple[Any, ...]]:
    """Invoke a precompiled loop-free `HostPlan` per chunk with runtime symbolic `n_c`.

    Preserves the single runtime hierarchy (#291 / #763 / #765): `ExecutionEngine`
    owns inter-chunk / out-of-core / multi-device scheduling while `libparakeet_exec`
    performs zero-gcc native intra-chunk host dispatch.
    """
    results: list[tuple[Any, ...]] = []
    for chunk_args, chunk_len in chunks:
      results.append(
        host_plan.run(
          chunk_args,
          worker_cb=worker_cb,
          cuda_launch_cb=cuda_launch_cb,
          blas_cb=blas_cb,
          chunk_len=chunk_len,
        )
      )
    return results

  def run_streaming_3stage(
    self,
    source: Iterable[Any],
    *,
    init_state: Callable[[], Any],
    update_chunk: Callable[[Any, Any, int], Any],
    merge_states: Callable[[Any, Any], Any] | None = None,
    stage_h2d: Callable[[Any], Any] | None = None,
    state_bytes_fn: Callable[[Any], int] | None = None,
    spill_watermark_bytes: int | None = None,
    is_gpu: bool = False,
  ) -> tuple[Any, ThreeStageOverlapStats]:
    """Execute 3-stage `[CPU I/O C+2 ‖ H2D C+1 ‖ GPU Update(S, C)]` streaming loop (#765).

    * Stage 1 is driven lazily by `ArrowStreamSource`'s background prefetch thread.
    * Stage 2 performs 1-chunk H2D lookahead when `stage_h2d` is provided so transfer
      for chunk `c + 1` is issued before `update_chunk` executes on chunk `c`.
    * Stage 3 runs `update_chunk(S, chunk, global_row_offset)` with optional
      watermark-triggered disk spilling and strict left-to-right associative
      `merge_states` finalization.
    * `stats.gpu_updates` counts updates only when `stage_h2d is not None` or
      `is_gpu=True`; `stats.chunks_processed` counts all processed chunks.
    """
    stats = ThreeStageOverlapStats()
    state = init_state()
    has_active_tail = False
    # Each spilled entry: ("disk", Path, orig_bytes) or ("mem", obj, orig_bytes)
    spilled_entries: list[tuple[str, Any, int]] = []
    in_mem_spill_bytes = 0
    tmpdir: tempfile.TemporaryDirectory[str] | None = None
    count_gpu = bool(is_gpu or stage_h2d is not None)

    def _chunk_nbytes(ch: Any) -> int:
      cols = getattr(ch, "columns", None)
      if isinstance(cols, dict):
        tot = 0
        for v in cols.values():
          if hasattr(v, "nbytes"):
            tot += int(v.nbytes)
          elif hasattr(v, "data") and hasattr(v.data, "nbytes"):
            tot += int(v.data.nbytes) + int(getattr(v, "validity_nbytes", 0))
        return tot
      return int(getattr(ch, "nbytes", 0))

    def _chunk_len(ch: Any) -> int:
      try:
        return len(ch)
      except TypeError:
        return 0

    def _unpack_item(item: Any, pulled_rows: int) -> tuple[Any, int, int]:
      if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], int):
        chunk, goff = item
      else:
        chunk, goff = item, pulled_rows
      nrows = _chunk_len(chunk)
      cbytes = _chunk_nbytes(chunk)
      if cbytes > stats.peak_chunk_bytes:
        stats.peak_chunk_bytes = cbytes
      return chunk, goff, nrows

    def _process_staged(staged_chunk: Any, global_off: int, nrows: int) -> None:
      nonlocal state, has_active_tail, in_mem_spill_bytes, tmpdir
      state = update_chunk(state, staged_chunk, global_off)
      has_active_tail = True
      stats.chunks_processed += 1
      if count_gpu:
        stats.gpu_updates += 1
      stats.rows_processed += nrows
      if state_bytes_fn is not None:
        sb = int(state_bytes_fn(state))
        live_b = sb + in_mem_spill_bytes
        if live_b > stats.peak_state_bytes:
          stats.peak_state_bytes = live_b
        if spill_watermark_bytes is not None and merge_states is not None and sb >= int(spill_watermark_bytes):
          try:
            payload = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
            if tmpdir is None:
              tmpdir = tempfile.TemporaryDirectory(prefix="parakeet_stream_spill_")
            spill_path = Path(tmpdir.name) / f"spill_{stats.spill_count}.pkl"
            spill_path.write_bytes(payload)
            spilled_entries.append(("disk", spill_path, sb))
          except Exception:  # noqa: BLE001
            spilled_entries.append(("mem", state, sb))
            in_mem_spill_bytes += sb
          state = init_state()
          has_active_tail = False
          stats.spill_count += 1

    src_iter = iter(source)
    pulled_rows = 0
    try:
      if stage_h2d is None:
        for item in src_iter:
          chunk, goff, nrows = _unpack_item(item, pulled_rows)
          pulled_rows += nrows
          _process_staged(chunk, goff, nrows)
      else:
        # Genuine 1-chunk H2D lookahead: stage(0) -> stage(1) -> update(0) -> stage(2) -> update(1) -> ...
        try:
          first_item = next(src_iter)
        except StopIteration:
          first_item = None
        if first_item is not None:
          cur_chunk, cur_off, cur_nrows = _unpack_item(first_item, pulled_rows)
          pulled_rows += cur_nrows
          cur_staged = stage_h2d(cur_chunk)
          stats.h2d_transfers += 1
          del cur_chunk
          for next_item in src_iter:
            nxt_chunk, nxt_off, nxt_nrows = _unpack_item(next_item, pulled_rows)
            pulled_rows += nxt_nrows
            nxt_staged = stage_h2d(nxt_chunk)
            stats.h2d_transfers += 1
            del nxt_chunk
            _process_staged(cur_staged, cur_off, cur_nrows)
            cur_staged, cur_off, cur_nrows = nxt_staged, nxt_off, nxt_nrows
          _process_staged(cur_staged, cur_off, cur_nrows)

      if spilled_entries and merge_states is not None:
        # Merge spilled partitions strictly left-to-right in input order, then fold unspilled tail last.
        # Keep tail presence strictly independent of the user's state payload so `None` is valid (#841).
        tail_present = has_active_tail
        tail_state = state
        tail_bytes = int(state_bytes_fn(tail_state)) if (tail_present and state_bytes_fn is not None) else 0
        state = None

        def _load_spilled(idx: int) -> tuple[Any, int]:
          nonlocal in_mem_spill_bytes
          kind, ref, orig_b = spilled_entries[idx]
          spilled_entries[idx] = ("done", None, 0)
          if kind == "disk":
            obj = pickle.loads(ref.read_bytes())
            return obj, (int(state_bytes_fn(obj)) if state_bytes_fn is not None else orig_b)
          in_mem_spill_bytes = max(0, in_mem_spill_bytes - orig_b)
          return ref, (int(state_bytes_fn(ref)) if state_bytes_fn is not None else orig_b)

        acc, acc_b = _load_spilled(0)
        if state_bytes_fn is not None:
          live_b = acc_b + tail_bytes + in_mem_spill_bytes
          if live_b > stats.peak_state_bytes:
            stats.peak_state_bytes = live_b
        for i in range(1, len(spilled_entries)):
          nxt_part, nxt_b = _load_spilled(i)
          if state_bytes_fn is not None:
            live_b = acc_b + nxt_b + tail_bytes + in_mem_spill_bytes
            if live_b > stats.peak_state_bytes:
              stats.peak_state_bytes = live_b
          acc = merge_states(acc, nxt_part)
          del nxt_part
          if state_bytes_fn is not None:
            acc_b = int(state_bytes_fn(acc))
            live_b = acc_b + tail_bytes + in_mem_spill_bytes
            if live_b > stats.peak_state_bytes:
              stats.peak_state_bytes = live_b
        if tail_present:
          acc = merge_states(acc, tail_state)
          if state_bytes_fn is not None:
            acc_b = int(state_bytes_fn(acc))
            if acc_b > stats.peak_state_bytes:
              stats.peak_state_bytes = acc_b
        state = acc
    finally:
      close_fn = getattr(src_iter, "close", None)
      if callable(close_fn):
        try:
          close_fn()
        except Exception:  # noqa: BLE001
          pass
      if tmpdir is not None:
        tmpdir.cleanup()
        tmpdir = None

    self._last_stream_stats = stats
    return state, stats

  def run_stream_query(
    self,
    jit_fn: Any,
    *args: Any,
    backend: str | None = None,
    stage_h2d: Callable[[Any], Any] | None = None,
    spill_watermark_bytes: int | None = None,
    is_gpu: bool = False,
    **kwargs: Any,
  ) -> Any:
    """Plan and execute a `@par.jit` query over an `ArrowStreamSource` (#812)."""
    opts = StreamQueryOptions(
      backend=backend,
      stage_h2d=stage_h2d,
      spill_watermark_bytes=spill_watermark_bytes,
      is_gpu=is_gpu,
    )
    return self._run_stream_query_bound(jit_fn, args, kwargs, opts)

  def _run_stream_query_bound(
    self,
    jit_fn: Any,
    user_args: tuple[Any, ...],
    user_kwargs: dict[str, Any],
    options: StreamQueryOptions | None = None,
  ) -> Any:
    """Bind `user_args` / `user_kwargs` independently of engine `options` (#826),
    plan over an isolated per-query scan view (#821), and execute the exact dependency schedule (#845)."""
    import numpy as np

    from ..arrow import ArrowStreamSource, MaskedArray, Table, _concat_columns
    from ..ragged import RaggedArray
    from ..transforms.memory_budget import (
      _analyze_streamable_reduce,
      _analyze_streamable_scan,
      _analyze_streamable_scatter,
      _compile_fold_combiner,
      _eval_ir_expr_numpy,
    )
    from ..transforms.streaming_plan import (
      NonRewindableStreamError,
      NonStreamableError,
      _analyze_fn_stream_plan,
      _extract_array_unit_flags_from_keys,
      _resolve_operator_ir,
    )

    opts = options if options is not None else StreamQueryOptions()
    backend = opts.backend
    stage_h2d = opts.stage_h2d
    spill_watermark_bytes = opts.spill_watermark_bytes
    is_gpu = opts.is_gpu

    # 1. Identify the ArrowStreamSource argument slot(s)
    source: ArrowStreamSource | None = None
    src_pos_slots: list[int] = []
    src_kw_slots: list[str] = []
    for i, a in enumerate(user_args):
      if isinstance(a, ArrowStreamSource):
        if source is not None and a is not source:
          raise ValueError("run_stream_query supports a single ArrowStreamSource per call")
        source = a
        src_pos_slots.append(i)
    for k, v in user_kwargs.items():
      if isinstance(v, ArrowStreamSource):
        if source is not None and v is not source:
          raise ValueError("run_stream_query supports a single ArrowStreamSource per call")
        source = v
        src_kw_slots.append(k)
    if source is None:
      raise TypeError("run_stream_query expects at least one ArrowStreamSource argument")

    def _build_schema_table(src_or_view: Any, n_rows: int) -> tuple[Table, list[tuple[str, str]]]:
      cols: dict[str, Any] = {}
      leaf_specs: list[tuple[str, str]] = []
      fields_map = src_or_view.fields
      for cname in src_or_view.column_names:
        fschema = fields_map[cname]
        cols[cname] = fschema.make_array(n_rows, for_empty_materialize=False)
        leaf_specs.extend(fschema.leaf_specs(column_name=cname))
      return Table(cols, src_or_view.nullable_columns, n_rows), leaf_specs

    def _sub_args(tbl: Table) -> tuple[tuple[Any, ...], dict[str, Any]]:
      a_list = list(user_args)
      for idx in src_pos_slots:
        a_list[idx] = tbl
      kw_dict = dict(user_kwargs)
      for k in src_kw_slots:
        kw_dict[k] = tbl
      return tuple(a_list), kw_dict

    def _count_array_leaves(val: Any) -> int:
      if isinstance(val, np.ndarray) or getattr(type(val), "__parakeet_device_array__", False):
        return 1
      if isinstance(val, MaskedArray):
        return _count_array_leaves(val.data) + _count_array_leaves(val.valid)
      if isinstance(val, RaggedArray):
        return _count_array_leaves(val.values) + _count_array_leaves(val.offsets)
      if isinstance(val, Table):
        return sum(_count_array_leaves(c) for c in val.columns.values())
      if isinstance(val, (tuple, list)):
        return sum(_count_array_leaves(x) for x in val)
      if isinstance(val, dict):
        return sum(_count_array_leaves(x) for x in val.values())
      return 0

    def _elaborate_stream_ir_unmasked(
      s_args: tuple[Any, ...], s_kwargs: dict[str, Any], spec_obj: Any
    ) -> tuple[ir.Function, list[Any], tuple[Any, Any]]:
      from ..api import _passed_leaves
      from ..frontend import signature as _sig
      from ..frontend.elab import ElabState

      names, values = jit_fn._bind(s_args, s_kwargs)
      raw_leaves: list[Any] = []
      raw_fixups: list[Any] = []
      with _sig.adapt_scope():
        raw_arg_keys = tuple([_sig.classify(v, raw_leaves, raw_fixups) for v in values])
        fn_key = _sig.classify(jit_fn.fn, raw_leaves, raw_fixups)
      cell_keys = fn_key[3] if isinstance(fn_key[3], tuple) else ()
      alg_src = getattr(spec_obj, "_algebra_source", None)
      elab_opts = alg_src[2] if alg_src is not None else jit_fn._options()
      elaborated, rw_keys, _, _ = jit_fn._elaborate(
        names, raw_arg_keys, cell_keys, raw_leaves, elab_opts, ElabState(), allow_input_mask=False
      )
      unmasked_passed: list[Any] = []
      pos = [0]
      for k in rw_keys[0]:
        _passed_leaves(k, raw_leaves, pos, unmasked_passed)
      for _, k in rw_keys[1]:
        _passed_leaves(k, raw_leaves, pos, unmasked_passed)
      for imp in elaborated.implicits:
        obj = imp.getter()
        lv: list[Any] = []
        k = _sig.classify(obj, lv, [])
        if imp.static:
          k = _sig.with_static_leaves(k, lv, imp.static)
        _passed_leaves(k, lv, [0], unmasked_passed)
      return elaborated.function, unmasked_passed, rw_keys

    def _specialize_with_table(
      tbl: Table, tbl_leaf_specs: list[tuple[str, str]]
    ) -> tuple[Any, list[Any], ir.Function, list[str], list[tuple[str, str]], set[int], Any]:
      s_args, s_kwargs = _sub_args(tbl)
      spec, passed_leaves, _ = jit_fn._prepare(s_args, s_kwargs, backend)
      if getattr(spec, "input_mask", None) is None:
        ir_fn = _resolve_operator_ir(spec)
        analysis_leaves = passed_leaves
        analysis_keys = spec.keys
      else:
        ir_fn, analysis_leaves, analysis_keys = _elaborate_stream_ir_unmasked(s_args, s_kwargs, spec)
      bound_names, bound_vals = jit_fn._bind(s_args, s_kwargs)
      all_arr_names: list[str] = []
      all_arr_specs: list[tuple[str, str]] = []
      streamed_arr_indices: set[int] = set()
      arr_cursor = 0
      for bname, bval in zip(bound_names, bound_vals, strict=True):
        if bval is tbl:
          for cn, role in tbl_leaf_specs:
            all_arr_names.append(cn)
            all_arr_specs.append((cn, role))
            streamed_arr_indices.add(arr_cursor)
            arr_cursor += 1
        else:
          cnt = _count_array_leaves(bval)
          for j in range(cnt):
            nm = f"__arg_{bname}_{j}"
            all_arr_names.append(nm)
            all_arr_specs.append((nm, "non_streamed"))
            arr_cursor += 1
      streamed_buf_uids: set[int] = set()
      arr_i = 0
      for p in ir_fn.params:
        if isinstance(p, ir.ArrayParam):
          if arr_i in streamed_arr_indices:
            streamed_buf_uids.add(p.buf.uid)
          arr_i += 1
      return spec, analysis_leaves, ir_fn, all_arr_names, all_arr_specs, streamed_buf_uids, analysis_keys

    def _analyze_spec(
      analysis_keys: Any,
      ir_fn_obj: ir.Function,
      tbl_leaf_specs: list[tuple[str, str]],
      arr_names: list[str],
    ) -> Any:
      uflags = _extract_array_unit_flags_from_keys(analysis_keys)
      p_obj, _ = _analyze_fn_stream_plan(
        ir_fn_obj,
        streamed_param_names=list(dict.fromkeys(cn for cn, _ in tbl_leaf_specs)),
        column_names=arr_names,
        rewindable=source.rewindable,
        raise_on_error=True,
        _array_unit_flags=uflags,
      )
      return p_obj

    # 2. Schema-first specialization & static StreamPlan analysis (0 batches read!)
    sample_tbl, leaf_specs = _build_schema_table(source, n_rows=2)
    spec, passed_leaves, ir_fn, all_arr_names, all_arr_specs, streamed_buf_uids, analysis_keys = _specialize_with_table(
      sample_tbl, leaf_specs
    )
    plan = _analyze_spec(analysis_keys, ir_fn, leaf_specs, all_arr_names)
    self._last_stream_plan = plan

    # 3. Create an isolated per-query scan view (NEVER mutating `source`) (#821)
    query_cols = plan.live_columns if plan.live_columns else None
    if plan.uses_global_positions and not source.tracks_skipped_row_offsets:
      query_preds: tuple[Any, ...] = ()
    else:
      query_preds = plan.predicate_clauses
    scan_view = source.open_scan(columns=query_cols, predicates=query_preds)

    # Re-specialize on the projected live-column schema (still 0 batches read!)
    if scan_view.column_names != source.column_names:
      sample_tbl, leaf_specs = _build_schema_table(scan_view, n_rows=2)
      spec, passed_leaves, ir_fn, all_arr_names, all_arr_specs, streamed_buf_uids, analysis_keys = (
        _specialize_with_table(sample_tbl, leaf_specs)
      )
      plan = _analyze_spec(analysis_keys, ir_fn, leaf_specs, all_arr_names)
      self._last_stream_plan = plan

    view_fields = scan_view.fields

    def _normalize_chunk_table(tbl: Table) -> Table:
      cols = {k: (view_fields[k].normalize_for_execution(v) if k in view_fields else v) for k, v in tbl.columns.items()}
      return Table(cols, scan_view.nullable_columns, len(tbl))

    def _call_chunk(tbl: Table) -> Any:
      c_args, c_kwargs = _sub_args(_normalize_chunk_table(tbl))
      c_spec, c_leaves, c_fixups = jit_fn._prepare(c_args, c_kwargs, backend)
      res = c_spec._run(c_leaves)
      if c_fixups:
        for original, converted in c_fixups:
          if original.flags.writeable:
            np.copyto(original, converted, casting="unsafe")
      return res

    def _empty_result() -> Any:
      empty_tbl, _ = _build_schema_table(scan_view, n_rows=0)
      return _call_chunk(empty_tbl)

    result_spec = spec.result_spec
    n_res = len(ir_fn.results)

    def _flatten_res(res: Any) -> tuple[Any, ...]:
      flat = _flatten_result_tree(result_spec, res)
      if len(flat) != n_res:
        raise ValueError(f"streaming result arity mismatch: expected {n_res} IR leaves, got {len(flat)}")
      return tuple(flat)

    def _rebuild_res(vals: Sequence[Any]) -> Any:
      if len(vals) != n_res:
        raise ValueError(f"streaming result arity mismatch: expected {n_res} IR leaves, got {len(vals)}")
      return _rebuild_result_tree(result_spec, vals)

    def _concat_chunk_outputs(chunks_out: list[Any]) -> Any:
      if not chunks_out:
        return _empty_result()
      return _concat_result_trees(result_spec, chunks_out, _concat_columns)

    slice_spec = [isinstance(p, ir.ArrayParam) and p.buf.uid in streamed_buf_uids for p in ir_fn.params]
    eff_gpu = bool(
      is_gpu or stage_h2d is not None or (backend or getattr(jit_fn, "backend", None)) in ("cuda", "gpu", "metal")
    )

    # 4a. Fast compiled chunk-local execution (when no global extent/positions/checks require scheduled pass threading)
    if (
      plan.mode == "chunk_local"
      and not plan.uses_global_positions
      and not plan.uses_global_extent
      and not plan.has_global_checks
    ):
      out_chunks: list[Any] = []

      def _upd_local(_st: None, tbl: Table, _goff: int) -> None:
        if len(tbl) > 0:
          out_chunks.append(_call_chunk(tbl))
        return None

      self.run_streaming_3stage(
        scan_view,
        init_state=lambda: None,
        update_chunk=_upd_local,
        stage_h2d=stage_h2d,
        is_gpu=eff_gpu,
      )
      return _concat_chunk_outputs(out_chunks)

    # 4b. Associative monoid_reduce / external_spill execution using general IR combiner proofs
    if (
      plan.mode in ("monoid_reduce", "external_spill") and not plan.has_global_checks and not plan.uses_global_positions
    ):
      if any(s.uses_global_offset for s in plan.stages):
        raise NonStreamableError(
          f"Query `{ir_fn.name}` requires global row offsets across chunks (e.g. argmax/argmin); "
          "use `stream_reduce(..., global_argmax_combiner(...))` or return both value and offset.",
          blocking_ops=tuple(s.node_id for s in plan.stages if s.uses_global_offset),
        )

      red_plan = _analyze_streamable_reduce(ir_fn, slice_spec, axis=0)
      scat_plan = None if red_plan is not None else _analyze_streamable_scatter(ir_fn, slice_spec, axis=0)
      fallback_mergers: list[Callable[[Any, Any], Any]] | None = None
      if red_plan is None and scat_plan is None:
        fallback_mergers = _compile_ir_result_fold_mergers(ir_fn, _compile_fold_combiner)

      if red_plan is not None or scat_plan is not None or fallback_mergers is not None:

        def _merge_reduce_pair(
          left: tuple[tuple[Any, ...], int], right: tuple[tuple[Any, ...], int]
        ) -> tuple[tuple[Any, ...], int]:
          l_vals, l_n = left
          r_vals, r_n = right
          if l_n == 0:
            return right
          if r_n == 0:
            return left
          out_list: list[Any] = list(l_vals)
          if red_plan is not None:
            tot_n = l_n + r_n
            for grp in red_plan.groups:
              idxs = grp.result_indices
              if grp.weighted_mean and len(idxs) == 1:
                ri = idxs[0]
                lv, rv = l_vals[ri], r_vals[ri]
                merged = (lv * l_n + rv * r_n) / tot_n
                out_list[ri] = (
                  np.asarray(lv).dtype.type(merged)
                  if np.isscalar(lv)
                  else np.asarray(merged, dtype=np.asarray(lv).dtype)
                )
              elif len(idxs) == 1:
                ri = idxs[0]
                out_list[ri] = grp.merge_fn(l_vals[ri], r_vals[ri])
              else:
                m_tup = grp.merge_fn(tuple(l_vals[ri] for ri in idxs), tuple(r_vals[ri] for ri in idxs))
                for ri, mv in zip(idxs, m_tup, strict=True):
                  out_list[ri] = mv
            return tuple(out_list), tot_n
          if scat_plan is not None:
            for tgt in scat_plan.targets:
              if tgt.merge_fn is None:
                raise NonStreamableError(
                  f"Scatter query `{ir_fn.name}` has non-associative scatter mode `{tgt.mode}`",
                  blocking_ops=(f"scatter_{tgt.mode}",),
                )
              if len(tgt.result_indices) > 1:
                m_tup = tgt.merge_fn(
                  tuple(l_vals[ri] for ri in tgt.result_indices),
                  tuple(r_vals[ri] for ri in tgt.result_indices),
                )
                for ri, mv in zip(tgt.result_indices, m_tup, strict=True):
                  out_list[ri] = mv
              else:
                ri = tgt.result_idx
                out_list[ri] = tgt.merge_fn(l_vals[ri], r_vals[ri])
            return tuple(out_list), l_n + r_n
          assert fallback_mergers is not None
          for ri, mfn in enumerate(fallback_mergers):
            out_list[ri] = mfn(l_vals[ri], r_vals[ri])
          return tuple(out_list), l_n + r_n

        def _upd_red(st: Any, tbl: Table, _goff: int) -> Any:
          n_c = len(tbl)
          if n_c == 0:
            return st
          cur_t = (_flatten_res(_call_chunk(tbl)), n_c)
          if st is None:
            return cur_t
          return _merge_reduce_pair(st, cur_t)

        def _mrg_red(a: Any, b: Any) -> Any:
          if a is None:
            return b
          if b is None:
            return a
          return _merge_reduce_pair(a, b)

        def _st_bytes(st: Any) -> int:
          if st is None:
            return 0
          tot = 0
          for v in st[0]:
            tot += int(getattr(v, "nbytes", 8))
          return max(8, tot)

        final_st, _stats = self.run_streaming_3stage(
          scan_view,
          init_state=lambda: None,
          update_chunk=_upd_red,
          merge_states=_mrg_red,
          stage_h2d=stage_h2d,
          state_bytes_fn=_st_bytes if spill_watermark_bytes is not None else None,
          spill_watermark_bytes=spill_watermark_bytes,
          is_gpu=eff_gpu,
        )
        if final_st is None:
          return _empty_result()
        return _rebuild_res(final_st[0])

      if not plan.uses_global_extent:
        raise NonStreamableError(
          f"Query `{ir_fn.name}` could not synthesize an exact chunk-state merger from its IR combiners; "
          "use `stream_reduce` with an explicit `StreamingCombiner`.",
          blocking_ops=(f"unmergeable_reduce({ir_fn.name})",),
        )

    # 4c. Associative prefix_scan execution using general IR combiner proof
    if (
      plan.mode == "prefix_scan"
      and not plan.has_global_checks
      and not plan.uses_global_positions
      and not plan.uses_global_extent
    ):
      scan_plan = _analyze_streamable_scan(ir_fn, slice_spec, axis=0)
      if scan_plan is None:
        raise NonStreamableError(
          f"Prefix-scan query `{ir_fn.name}` could not synthesize a cross-chunk carry combiner from its IR.",
          blocking_ops=(f"unmergeable_scan({ir_fn.name})",),
        )
      out_chunks_scan: list[Any] = []
      carry_holder: list[Any] = [None]

      def _upd_scan(_st: None, tbl: Table, _goff: int) -> None:
        if len(tbl) == 0:
          return None
        res_t = list(_flatten_res(_call_chunk(tbl)))
        idxs = scan_plan.result_indices
        if carry_holder[0] is not None:
          if scan_plan.arity == 1:
            ri = idxs[0]
            res_t[ri] = scan_plan.merge_fn(carry_holder[0], res_t[ri])
          else:
            merged_t = scan_plan.merge_fn(carry_holder[0], tuple(res_t[ri] for ri in idxs))
            for ri, mv in zip(idxs, merged_t, strict=True):
              res_t[ri] = mv
        if scan_plan.arity == 1:
          arr = np.asarray(res_t[idxs[0]])
          carry_holder[0] = arr[-1:] if arr.ndim > 1 else arr[-1]
        else:
          carry_holder[0] = tuple(
            (np.asarray(res_t[ri])[-1:] if np.asarray(res_t[ri]).ndim > 1 else np.asarray(res_t[ri])[-1]) for ri in idxs
          )
        out_chunks_scan.append(_rebuild_res(res_t))
        return None

      self.run_streaming_3stage(
        scan_view,
        init_state=lambda: None,
        update_chunk=_upd_scan,
        stage_h2d=stage_h2d,
        is_gpu=eff_gpu,
      )
      return _concat_chunk_outputs(out_chunks_scan)

    # 4d. Scheduled streaming execution (multi-pass #845, global extents #822, global positions #823, global checks #824)
    # Phase 1: PREFLIGHT capability check & schedule construction (0 batches read, 0 transfers issued!) (#825)
    exec_plan = _plan_scheduled_stream_exec(
      ir_fn=ir_fn,
      passed_leaves=passed_leaves,
      streamed_buf_uids=streamed_buf_uids,
      all_arr_specs=all_arr_specs,
      view_fields=view_fields,
      compile_fold_combiner=_compile_fold_combiner,
    )
    if exec_plan is not None:
      if len(exec_plan.passes) >= 2 and not scan_view.rewindable:
        raise NonRewindableStreamError(
          f"Query `{ir_fn.name}` requires {len(exec_plan.passes)} passes over the StreamedAxis, "
          "but the stream source is non-rewindable.",
          required_passes=len(exec_plan.passes),
          pass1_nodes=plan.pass1_nodes,
        )
      # Phase 2: TERMINAL execution — once started, any exception propagates immediately (#825)!
      return _execute_scheduled_stream_plan(
        engine=self,
        exec_plan=exec_plan,
        scan_view=scan_view,
        result_spec=result_spec,
        eval_ir_expr_numpy=_eval_ir_expr_numpy,
        empty_result_fn=_empty_result,
        stage_h2d=stage_h2d,
        is_gpu=eff_gpu,
      )

    # Preflight-decided rewindable fallback (0 batches have been pulled yet!)
    if plan.mode == "two_pass" or scan_view.rewindable:
      if not scan_view.rewindable:
        raise NonRewindableStreamError(
          f"Query `{ir_fn.name}` requires materialization or multiple passes on a non-rewindable stream.",
          required_passes=max(2, plan.num_passes),
          pass1_nodes=plan.pass1_nodes,
        )
      full_tbl = scan_view.materialize()
      return _call_chunk(full_tbl)

    raise NonStreamableError(f"Unsupported StreamPlan mode `{plan.mode}`", blocking_ops=plan.blocking_ops)


@dataclass(frozen=True)
class StreamQueryOptions:
  """Execution-engine controls kept strictly separate from user function kwargs (#826)."""

  backend: str | None = None
  stage_h2d: Callable[[Any], Any] | None = None
  spill_watermark_bytes: int | None = None
  is_gpu: bool = False


def _flatten_result_tree(result_spec: Any, py_val: Any) -> list[Any]:
  """Flatten a decoded Python return value into dynamic IR result leaves using `spec.result_spec` (#827)."""
  tag = result_spec[0]
  if tag in ("s", "a"):
    return [py_val]
  if tag in ("n", "static"):
    return []
  if tag == "r":
    if not isinstance(py_val, range):
      raise TypeError(f"expected range result, got {type(py_val).__name__}")
    return [py_val.start, py_val.stop, py_val.step]
  if tag == "t":
    subs = result_spec[1:]
    if not isinstance(py_val, tuple) or len(py_val) != len(subs):
      raise TypeError(f"expected tuple of length {len(subs)}, got {type(py_val).__name__}")
    out: list[Any] = []
    for sub, item in zip(subs, py_val, strict=True):
      out.extend(_flatten_result_tree(sub, item))
    return out
  if tag == "rec":
    rec = result_spec[1]
    sub = result_spec[2]
    if isinstance(py_val, dict) and rec.cls is dict:
      vals = tuple(py_val[name] for name in rec.names)
    elif isinstance(py_val, tuple) and issubclass(rec.cls, tuple):
      vals = tuple(py_val)
    else:
      vals = tuple(getattr(py_val, name) for name in rec.names)
    return _flatten_result_tree(sub, vals)
  return [py_val]


def _rebuild_result_tree(result_spec: Any, leaves: Sequence[Any]) -> Any:
  """Reconstruct the exact Python result tree from flat dynamic IR leaves using `spec.result_spec` (#827)."""
  from ..api import _scalar

  it = iter(leaves)

  def _build(spec: Any) -> Any:
    tag = spec[0]
    if tag == "s":
      return _scalar(spec[1], next(it))
    if tag == "a":
      return next(it)
    if tag == "n":
      return None
    if tag == "static":
      return spec[1]
    if tag == "r":
      return range(int(next(it)), int(next(it)), int(next(it)))
    if tag == "t":
      return tuple(_build(sub) for sub in spec[1:])
    if tag == "rec":
      rec = spec[1]
      built = rec.build(_build(spec[2]))
      unwrap = getattr(type(built), "__parakeet_result__", None)
      return built if unwrap is None else unwrap(built)
    return next(it)

  result = _build(result_spec)
  sentinel = object()
  if next(it, sentinel) is not sentinel:
    raise ValueError("extra dynamic leaves remaining after rebuilding result tree")
  return result


def _concat_result_trees(result_spec: Any, chunks_out: list[Any], concat_columns_fn: Callable[[list[Any]], Any]) -> Any:
  """Concatenate chunk-local Python outputs along axis 0 while preserving exact `result_spec` structure (#827)."""
  import numpy as np

  from ..arrow import MaskedArray, Table
  from ..ragged import RaggedArray

  first = chunks_out[0]
  if isinstance(first, (Table, MaskedArray, RaggedArray)):
    return concat_columns_fn(chunks_out)
  tag = result_spec[0]
  if tag == "t":
    subs = result_spec[1:]
    return tuple(_concat_result_trees(sub, [c[i] for c in chunks_out], concat_columns_fn) for i, sub in enumerate(subs))
  if tag in ("n", "static", "s"):
    return first
  if tag == "a":
    if len(chunks_out) == 1:
      return first
    return np.concatenate([np.asarray(c) for c in chunks_out], axis=0)
  if tag == "rec":
    rec = result_spec[1]
    sub = result_spec[2]
    sub_items = []
    for ch in chunks_out:
      if isinstance(ch, dict) and rec.cls is dict:
        sub_items.append(tuple(ch[n] for n in rec.names))
      elif isinstance(ch, tuple) and issubclass(rec.cls, tuple):
        sub_items.append(tuple(ch))
      else:
        sub_items.append(tuple(getattr(ch, n) for n in rec.names))
    built = rec.build(_concat_result_trees(sub, sub_items, concat_columns_fn))
    unwrap = getattr(type(built), "__parakeet_result__", None)
    return built if unwrap is None else unwrap(built)
  if len(chunks_out) == 1:
    return first
  return np.concatenate([np.asarray(c) for c in chunks_out], axis=0)


def _compile_ir_result_fold_mergers(
  ir_fn: ir.Function,
  compile_fold_combiner: Callable[[ir.Fold], tuple[Callable[..., Any], bool, int] | None],
) -> list[Callable[[Any, Any], Any]] | None:
  """Compile per-result associative merge callables directly from `ir.Fold` nodes
  (including `IndexFilter -> IndexReduce`, modular `CallSub -> IndexReduce`, and invariant leaves)."""
  uid_to_fold: dict[int, ir.Fold] = {}

  def _collect_fn_folds(f: ir.Function) -> dict[int, ir.Fold]:
    local_map: dict[int, ir.Fold] = {}
    for st in f.body:
      if isinstance(st, ir.IndexReduce):
        for fold in st.folds:
          if not fold.carries:
            local_map[fold.result.uid] = fold
      elif isinstance(st, ir.IndexMap):
        reds = [b for b in st.body if isinstance(b, ir.IndexReduce)]
        stores = [b for b in st.body if isinstance(b, ir.Store) and isinstance(b.buf, ir.Var)]
        if len(reds) == 1 and len(stores) == 1 and len(reds[0].folds) == 1 and not reds[0].folds[0].carries:
          fold = reds[0].folds[0]
          if isinstance(stores[0].value, ir.Var) and stores[0].value.uid == fold.result.uid:
            local_map[stores[0].buf.uid] = fold
      elif isinstance(st, ir.CallSub) and 0 <= st.sub_idx < len(f.subfunctions):
        sub_f = f.subfunctions[st.sub_idx]
        sub_map = _collect_fn_folds(sub_f)
        if len(sub_f.results) == len(st.outs):
          for r_sub, out_v in zip(sub_f.results, st.outs, strict=True):
            ruid = (
              r_sub.buf.uid
              if isinstance(r_sub, ir.ArrayResult) and isinstance(r_sub.buf, ir.Var)
              else (r_sub.uid if isinstance(r_sub, ir.Var) else -1)
            )
            if ruid in sub_map:
              local_map[out_v.uid] = sub_map[ruid]
    return local_map

  uid_to_fold = _collect_fn_folds(ir_fn)
  mergers: list[Callable[[Any, Any], Any]] = []
  has_any_fold = False
  for r in ir_fn.results:
    if isinstance(r, ir.Const):
      mergers.append(lambda a, _b: a)
      continue
    ruid = (
      r.buf.uid
      if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var)
      else (r.uid if isinstance(r, ir.Var) else -1)
    )
    fold = uid_to_fold.get(ruid)
    if fold is None:
      return None
    compiled = compile_fold_combiner(fold)
    if compiled is None:
      return None
    mfn, exact_id, arity = compiled
    if not exact_id or arity != 1:
      return None
    has_any_fold = True
    mergers.append(mfn)
  return mergers if has_any_fold else None


@dataclass
class _ScheduledPassPlan:
  """Executable description of one pass in a validated scheduled streaming plan (#845)."""

  pass_index: int
  kind: str  # "count" | "reduce" | "emit"
  counts_rows: bool = False
  reduces: list[tuple[ir.IndexReduce, list[tuple[Callable[..., Any], ir.Fold]]]] = field(default_factory=list)
  cse_aliases: list[tuple[int, int]] = field(default_factory=list)  # (dst_uid, src_uid)
  filter_counts: list[ir.IndexFilter] = field(default_factory=list)
  emit_stmts: list[ir.IndexFilter | ir.IndexMap] = field(default_factory=list)
  emit_result_slots: list[int] = field(default_factory=list)
  post_stmts: list[ir.Assign | ir.Check] = field(default_factory=list)


@dataclass
class _ScheduledExecPlan:
  """Preflight-validated execution schedule matching `StreamPlan.passes` (#822, #823, #824, #825, #845)."""

  ir_fn: ir.Function
  param_cols: dict[int, tuple[str, str, int, int]]  # buf_uid -> (col_name, leaf_role, off_uid, len_uid)
  len_uids: set[int]
  init_scalar_env: dict[int, Any]
  non_streamed_bufs: dict[int, Any]
  pre_stmts: list[ir.Assign | ir.Check]
  passes: list[_ScheduledPassPlan]
  filter_out_uids: set[int]
  filter_count_to_out: dict[int, int]
  view_fields: dict[str, Any]


def _plan_scheduled_stream_exec(
  *,
  ir_fn: ir.Function,
  passed_leaves: list[Any],
  streamed_buf_uids: set[int],
  all_arr_specs: list[tuple[str, str]],
  view_fields: dict[str, Any],
  compile_fold_combiner: Callable[[ir.Fold], tuple[Callable[..., Any], bool, int] | None],
) -> _ScheduledExecPlan | None:
  """Preflight-validate and schedule a streaming `ir.Function` BEFORE pulling any batch (#825, #845).

  Returns a concrete `_ScheduledExecPlan` or `None` if statically unsupported.
  Never touches the stream source or runs any user callback.
  """
  import numpy as np

  from ..transforms.memory_budget import _NP_BINARY_OPS, _NP_UNARY_OPS
  from ..transforms.streaming_plan import _is_stream_shape_tautology

  def _expr_supported(expr: ir.Expr) -> bool:
    for node in ir.walk_expr(expr):
      if isinstance(node, (ir.Var, ir.Const, ir.Cast, ir.Load)):
        continue
      if isinstance(node, ir.Prim):
        if node.op == "select" and len(node.args) == 3:
          continue
        if len(node.args) == 1 and node.op in _NP_UNARY_OPS:
          continue
        if len(node.args) == 2 and node.op in _NP_BINARY_OPS:
          continue
        return False
      return False
    return True

  # 1. Bind all parameters (streamed arrays, non-streamed arrays, trailing dims, scalar args)
  param_cols: dict[int, tuple[str, str, int, int]] = {}
  len_uids: set[int] = set()
  init_scalar_env: dict[int, Any] = {}
  non_streamed_bufs: dict[int, Any] = {}

  if len(passed_leaves) != len(ir_fn.params):
    return None

  arr_idx = 0
  for p, leaf_val in zip(ir_fn.params, passed_leaves, strict=True):
    if isinstance(p, ir.ArrayParam):
      cname, role = all_arr_specs[arr_idx] if arr_idx < len(all_arr_specs) else (p.buf.name, "dense")
      arr_idx += 1
      if p.buf.uid in streamed_buf_uids:
        if p.strides is not None:
          return None
        off_u = p.offset.uid if isinstance(p.offset, ir.Var) else -1
        len_u = p.shape[0].uid if (len(p.shape) >= 1 and isinstance(p.shape[0], ir.Var)) else -1
        if off_u >= 0:
          init_scalar_env[off_u] = np.int64(0)
        # Bind fixed trailing dimensions from the logical schema (axis >= 1)
        fschema = view_fields.get(cname)
        if len(p.shape) > 1:
          if fschema is None or fschema.kind != "dense":
            return None
          if len(fschema.trailing_shape) != len(p.shape) - 1:
            return None
          for d_expr, d_val in zip(p.shape[1:], fschema.trailing_shape, strict=True):
            if isinstance(d_expr, ir.Var):
              init_scalar_env[d_expr.uid] = np.int64(d_val)
        param_cols[p.buf.uid] = (cname, role, off_u, len_u)
        if len_u >= 0:
          len_uids.add(len_u)
      else:
        arr = np.asarray(leaf_val)
        non_streamed_bufs[p.buf.uid] = arr
        if isinstance(p.offset, ir.Var):
          init_scalar_env[p.offset.uid] = np.int64(0)
        for d_expr, d_val in zip(p.shape, arr.shape, strict=True):
          if isinstance(d_expr, ir.Var):
            init_scalar_env[d_expr.uid] = np.int64(d_val)
    elif isinstance(p, ir.Var):
      init_scalar_env[p.uid] = leaf_val

  if not param_cols:
    return None

  # Check if any streamed column in an IndexMap/IndexReduce/IndexFilter load has rank > 1 (keep 1D dense/masked for now)
  loaded_buf_uids: set[int] = set()
  for st in ir.walk_stmts(ir_fn.body):
    for ex in ir.stmt_exprs(st):
      for n in ir.walk_expr(ex):
        if isinstance(n, ir.Load) and isinstance(n.buf, ir.Var):
          loaded_buf_uids.add(n.buf.uid)
  for buid in loaded_buf_uids:
    if buid in param_cols:
      cname, role, _, _ = param_cols[buid]
      fschema = view_fields.get(cname)
      if fschema is not None and fschema.kind == "dense" and len(fschema.trailing_shape) > 0:
        return None
      if role not in ("dense", "masked_data", "masked_valid"):
        return None

  # 2. Identify filter counts used as global data (vs purely chunk-local loop/result bounds)
  filter_defs: dict[int, ir.IndexFilter] = {}
  filter_out_uids: set[int] = set()
  filter_count_to_out: dict[int, int] = {}
  filter_out_to_count: dict[int, int] = {}
  for st in ir_fn.body:
    if isinstance(st, ir.IndexFilter):
      filter_defs[st.count.uid] = st
      if isinstance(st.out, ir.Var):
        filter_out_uids.add(st.out.uid)
        filter_count_to_out[st.count.uid] = st.out.uid
        filter_out_to_count[st.out.uid] = st.count.uid

  filter_count_tainted: dict[int, set[int]] = {cid: {cid} for cid in filter_defs}
  filter_count_used_as_data: set[int] = set()

  def _scan_filter_count_data(stmts: Sequence[ir.Stmt]) -> None:
    for st in stmts:
      if isinstance(st, ir.Assign):
        deps: set[int] = set()
        for n in ir.walk_expr(st.value):
          if isinstance(n, ir.Var) and n.uid in filter_count_tainted:
            deps.update(filter_count_tainted[n.uid])
        if deps:
          filter_count_tainted[st.var.uid] = deps
      elif isinstance(st, ir.Store):
        for n in ir.walk_expr(st.value):
          if isinstance(n, ir.Var) and n.uid in filter_count_tainted:
            filter_count_used_as_data.update(filter_count_tainted[n.uid])
      elif isinstance(st, ir.Check):
        for ex in (st.cond, *st.args):
          for n in ir.walk_expr(ex):
            if isinstance(n, ir.Var) and n.uid in filter_count_tainted:
              filter_count_used_as_data.update(filter_count_tainted[n.uid])
      elif isinstance(st, ir.IndexFilter):
        _scan_filter_count_data(st.body)
        for n in ir.walk_expr(st.keep):
          if isinstance(n, ir.Var) and n.uid in filter_count_tainted:
            filter_count_used_as_data.update(filter_count_tainted[n.uid])
      elif isinstance(st, ir.IndexMap):
        _scan_filter_count_data(st.body)
      elif isinstance(st, ir.IndexReduce):
        _scan_filter_count_data(st.body)
        for f in st.folds:
          for n in ir.walk_expr(f.value):
            if isinstance(n, ir.Var) and n.uid in filter_count_tainted:
              filter_count_used_as_data.update(filter_count_tainted[n.uid])

  _scan_filter_count_data(ir_fn.body)
  for r in ir_fn.results:
    if isinstance(r, ir.Var) and r.uid in filter_count_tainted:
      filter_count_used_as_data.update(filter_count_tainted[r.uid])

  # 3. Dependency-order top-level statements into minimal passes (identical logic to `_build_pass_schedule`)
  passes: list[_ScheduledPassPlan] = []
  pre_stmts: list[ir.Assign | ir.Check] = []
  var_ready_pass: dict[int, int] = {}
  extent_dep_uids: set[int] = set(len_uids)
  scalar_defs: dict[int, ir.Expr] = {}
  deferred_extent_assigns: dict[int, ir.Assign] = {}
  last_check_pass = -1
  emit_pass_idx: int | None = None
  # Track structural keys of pure IndexReduce folds per pass for exact CSE reuse (#845)
  pass_fold_cse: dict[int, dict[tuple[Any, ...], int]] = {}

  def _ensure_count_pass() -> int:
    if not passes:
      passes.append(_ScheduledPassPlan(pass_index=0, kind="count", counts_rows=True))
      return 0
    passes[0].counts_rows = True
    return 0

  def _materialize_deferred_assign(uid: int) -> int:
    if uid in var_ready_pass:
      return var_ready_pass[uid]
    if uid in deferred_extent_assigns:
      ast = deferred_extent_assigns.pop(uid)
      dep = _expr_dep([ast.value], materialize_extent=True)
      if dep < 0:
        dep = _ensure_count_pass()
      passes[dep].post_stmts.append(ast)
      var_ready_pass[uid] = dep
      return dep
    return _ensure_count_pass()

  def _expr_dep(
    exprs: Sequence[ir.Expr],
    *,
    ignore_uids: set[int] = frozenset(),
    materialize_extent: bool = True,
  ) -> int:
    dep = -1
    for ex in exprs:
      for n in ir.walk_expr(ex):
        if isinstance(n, ir.Var):
          if n.uid in ignore_uids:
            continue
          if n.uid in var_ready_pass:
            dep = max(dep, var_ready_pass[n.uid])
          elif materialize_extent and n.uid in extent_dep_uids:
            dep = max(dep, _materialize_deferred_assign(n.uid))
    return dep

  def _find_or_add_reduce_pass(min_pass: int, kind: str) -> int:
    for idx in range(min_pass, len(passes)):
      if passes[idx].kind in ("count", "reduce"):
        if kind == "reduce":
          passes[idx].kind = "reduce"
        if idx == 0:
          passes[idx].counts_rows = True
        return idx
    while len(passes) < min_pass:
      passes.append(_ScheduledPassPlan(pass_index=len(passes), kind="count", counts_rows=(len(passes) == 0)))
    p_idx = len(passes)
    passes.append(_ScheduledPassPlan(pass_index=p_idx, kind=kind, counts_rows=(p_idx == 0)))
    return p_idx

  def _ensure_emit_pass(min_pass: int) -> int:
    nonlocal emit_pass_idx
    if emit_pass_idx is not None and emit_pass_idx >= min_pass:
      return emit_pass_idx
    while len(passes) < min_pass:
      passes.append(_ScheduledPassPlan(pass_index=len(passes), kind="count", counts_rows=(len(passes) == 0)))
    emit_pass_idx = len(passes)
    passes.append(_ScheduledPassPlan(pass_index=emit_pass_idx, kind="emit", counts_rows=(emit_pass_idx == 0)))
    return emit_pass_idx

  def _pure_fold_cse_key(st: ir.IndexReduce, fold: ir.Fold) -> tuple[Any, ...] | None:
    """Canonical alpha-equivalent key for a pure 1D reduction fold (for same-pass CSE reuse)."""
    if st.where is not None or any(isinstance(b, ir.Check) for b in st.body):
      return None
    if fold.combine or fold.carries:
      return None
    local_defs = {b.var.uid: b.value for b in st.body if isinstance(b, ir.Assign)}
    idx_uid = st.index[0].uid

    def _canon(e: ir.Expr) -> Any:
      if isinstance(e, ir.Var):
        if e.uid == idx_uid:
          return ("idx",)
        if e.uid in local_defs:
          return _canon(local_defs[e.uid])
        return ("var", e.uid)
      if isinstance(e, ir.Const):
        return ("const", e.value, str(e.type))
      if isinstance(e, ir.Cast):
        return ("cast", str(e.type), _canon(e.arg))
      if isinstance(e, ir.Load):
        buid = e.buf.uid if isinstance(e.buf, ir.Var) else id(e.buf)
        return ("load", buid, _canon(e.index))
      if isinstance(e, ir.Prim):
        return ("prim", e.op, tuple(_canon(a) for a in e.args))
      return ("other", id(e))

    init_k = _canon(fold.init) if fold.init is not None else None
    sh_k = tuple(_canon(d) for d in st.shape)
    return (sh_k, fold.op, init_k, _canon(fold.value))

  emit_out_bufs: set[int] = set(param_cols.keys())
  deferred_filter_emits: dict[int, ir.IndexFilter] = {}
  buf_emit_pass: dict[int, int] = {}
  pass_emitted_filters: dict[int, set[int]] = {}
  pass_produced_bufs: dict[int, set[int]] = {}

  def _ensure_filter_in_emit_pass(e_idx: int, cid: int) -> None:
    emitted = pass_emitted_filters.setdefault(e_idx, set())
    if cid in emitted:
      return
    f_st = filter_defs[cid]
    passes[e_idx].emit_stmts.append(f_st)
    emitted.add(cid)
    deferred_filter_emits.pop(cid, None)
    if isinstance(f_st.out, ir.Var):
      pass_produced_bufs.setdefault(e_idx, set()).add(f_st.out.uid)
      buf_emit_pass.setdefault(f_st.out.uid, e_idx)

  for st in ir_fn.body:
    if isinstance(st, (ir.Comment, ir.Alloc, ir.Incref, ir.Release, ir.ReleaseScope)):
      continue

    if isinstance(st, ir.Assign):
      if not _expr_supported(st.value):
        return None
      scalar_defs[st.var.uid] = st.value
      dep = _expr_dep([st.value], materialize_extent=False)
      uses_ext = any(isinstance(n, ir.Var) and n.uid in extent_dep_uids for n in ir.walk_expr(st.value))
      if dep >= 0:
        if uses_ext:
          dep = max(dep, _expr_dep([st.value], materialize_extent=True))
        passes[dep].post_stmts.append(st)
        var_ready_pass[st.var.uid] = dep
      elif uses_ext:
        extent_dep_uids.add(st.var.uid)
        deferred_extent_assigns[st.var.uid] = st
      else:
        pre_stmts.append(st)
      continue

    if isinstance(st, ir.Check):
      if _is_stream_shape_tautology(st.cond, len_uids, scalar_defs):
        continue
      if not _expr_supported(st.cond) or any(not _expr_supported(a) for a in st.args):
        return None
      # Constrain subsequent scalar checks by last_check_pass so source check order is never reversed (#884).
      dep = max(_expr_dep([st.cond, *st.args], materialize_extent=True), last_check_pass)
      if dep < 0:
        pre_stmts.append(st)
      else:
        passes[dep].post_stmts.append(st)
        last_check_pass = max(last_check_pass, dep)
      continue

    if isinstance(st, ir.IndexReduce):
      if len(st.index) != 1:
        return None
      # Validate shape is streamed extent or filter count
      if not (isinstance(st.shape[0], ir.Var) and (st.shape[0].uid in len_uids or st.shape[0].uid in filter_defs)):
        return None
      has_inner_chk = False
      body_exprs: list[ir.Expr] = []
      for b in st.body:
        if isinstance(b, ir.Assign):
          if not _expr_supported(b.value):
            return None
          body_exprs.append(b.value)
        elif isinstance(b, ir.Check):
          has_inner_chk = True
          if not _expr_supported(b.cond) or any(not _expr_supported(a) for a in b.args):
            return None
          body_exprs.extend([b.cond, *b.args])
        elif isinstance(b, (ir.Comment, ir.ReleaseScope)):
          continue
        else:
          return None
      if st.where is not None:
        if not _expr_supported(st.where):
          return None
        body_exprs.append(st.where)
      compiled_folds: list[tuple[Callable[..., Any], ir.Fold]] = []
      for f in st.folds:
        if f.carries or not _expr_supported(f.value):
          return None
        if f.init is not None and not _expr_supported(f.init):
          return None
        c = compile_fold_combiner(f)
        if c is None or not c[1] or c[2] != 1:
          return None
        compiled_folds.append((c[0], f))
        body_exprs.append(f.value)
      # Reject filtered reductions over IndexFilter inside scheduled multi-pass if filter isn't re-evaluated in same pass
      if st.shape[0].uid in filter_defs:
        return None
      can_fail = has_inner_chk or any(f.init is None and f.empty is not None for _, f in compiled_folds)
      dep = _expr_dep(body_exprs, ignore_uids={st.index[0].uid})
      if can_fail:
        dep = max(dep, last_check_pass)
      p_idx = _find_or_add_reduce_pass(dep + 1, "reduce")
      if can_fail:
        last_check_pass = max(last_check_pass, p_idx)
      # Reuse identical pure single-fold reduction within the same pass if present (#845)
      if len(compiled_folds) == 1 and not (
        compiled_folds[0][1].init is None and compiled_folds[0][1].empty is not None
      ):
        ckey = _pure_fold_cse_key(st, compiled_folds[0][1])
        cse_tbl = pass_fold_cse.setdefault(p_idx, {})
        if ckey is not None and ckey in cse_tbl:
          passes[p_idx].cse_aliases.append((compiled_folds[0][1].result.uid, cse_tbl[ckey]))
          var_ready_pass[compiled_folds[0][1].result.uid] = p_idx
          continue
        if ckey is not None:
          cse_tbl[ckey] = compiled_folds[0][1].result.uid
      passes[p_idx].reduces.append((st, compiled_folds))
      for _, f in compiled_folds:
        var_ready_pass[f.result.uid] = p_idx
      continue

    if isinstance(st, ir.IndexFilter):
      if not (isinstance(st.n, ir.Var) and st.n.uid in len_uids):
        return None
      has_inner_chk = False
      f_exprs: list[ir.Expr] = [st.keep]
      for b in st.body:
        if isinstance(b, ir.Assign):
          if not _expr_supported(b.value):
            return None
          f_exprs.append(b.value)
        elif isinstance(b, ir.Check):
          has_inner_chk = True
          if not _expr_supported(b.cond) or any(not _expr_supported(a) for a in b.args):
            return None
          f_exprs.extend([b.cond, *b.args])
        elif isinstance(b, (ir.Comment, ir.ReleaseScope)):
          continue
        else:
          return None
      if not _expr_supported(st.keep):
        return None
      dep = _expr_dep(f_exprs, ignore_uids={st.index.uid})
      if has_inner_chk:
        dep = max(dep, last_check_pass)
      if st.count.uid in filter_count_used_as_data:
        p_idx = _find_or_add_reduce_pass(dep + 1, "count")
        passes[p_idx].filter_counts.append(st)
        var_ready_pass[st.count.uid] = p_idx
        if has_inner_chk:
          last_check_pass = max(last_check_pass, p_idx)
        deferred_filter_emits[st.count.uid] = st
        if isinstance(st.out, ir.Var):
          emit_out_bufs.add(st.out.uid)
      else:
        e_idx = _ensure_emit_pass(max(dep + 1, last_check_pass + 1))
        _ensure_filter_in_emit_pass(e_idx, st.count.uid)
        if has_inner_chk:
          last_check_pass = max(last_check_pass, e_idx)
        if isinstance(st.out, ir.Var):
          emit_out_bufs.add(st.out.uid)
      continue

    if isinstance(st, ir.IndexMap):
      if len(st.index) != 1:
        return None
      sh0 = st.shape[0]
      if not (isinstance(sh0, ir.Var) and (sh0.uid in len_uids or sh0.uid in filter_defs)):
        return None
      has_inner_chk = False
      m_exprs: list[ir.Expr] = []
      written_bufs: list[int] = []
      for b in st.body:
        if isinstance(b, ir.Assign):
          if not _expr_supported(b.value):
            return None
          m_exprs.append(b.value)
        elif isinstance(b, ir.Store) and isinstance(b.buf, ir.Var):
          if not _expr_supported(b.value) or not _expr_supported(b.index):
            return None
          m_exprs.append(b.value)
          emit_out_bufs.add(b.buf.uid)
          written_bufs.append(b.buf.uid)
        elif isinstance(b, ir.Check):
          has_inner_chk = True
          if not _expr_supported(b.cond) or any(not _expr_supported(a) for a in b.args):
            return None
          m_exprs.extend([b.cond, *b.args])
        elif isinstance(b, (ir.Comment, ir.ReleaseScope)):
          continue
        else:
          return None
      dep = _expr_dep(m_exprs, ignore_uids={st.index[0].uid})
      if has_inner_chk:
        dep = max(dep, last_check_pass)
      e_idx = _ensure_emit_pass(max(dep + 1, last_check_pass + 1))
      # Ensure any required filter (from loop shape or loaded filter.out) runs in this emit pass (#883)
      if sh0.uid in filter_defs:
        _ensure_filter_in_emit_pass(e_idx, sh0.uid)
      for ex in m_exprs:
        for n in ir.walk_expr(ex):
          if isinstance(n, ir.Load) and isinstance(n.buf, ir.Var):
            lb = n.buf.uid
            if lb in filter_out_to_count:
              _ensure_filter_in_emit_pass(e_idx, filter_out_to_count[lb])
            elif lb not in param_cols and lb not in non_streamed_bufs and lb not in pass_produced_bufs.get(e_idx, ()):
              # Intermediate buffer produced in a different pass is not available in this chunk-local pass
              return None
      passes[e_idx].emit_stmts.append(st)
      if has_inner_chk:
        last_check_pass = max(last_check_pass, e_idx)
      for buid in written_bufs:
        buf_emit_pass[buid] = e_idx
        pass_produced_bufs.setdefault(e_idx, set()).add(buid)
      continue

    return None

  # Check scalar results for global extent dependency first (e.g. `return x, len(x)`)
  for r in ir_fn.results:
    if isinstance(r, ir.Var):
      _expr_dep([r])
    elif isinstance(r, (ir.ArrayResult, ir.Const)):
      continue
    else:
      return None

  # Associate every returned ArrayResult slot with the exact emit pass that collects it (#881, #883).
  arr_slot_i = 0
  for r in ir_fn.results:
    if not isinstance(r, ir.ArrayResult):
      continue
    if not (isinstance(r.buf, ir.Var) and r.buf.uid in emit_out_bufs):
      return None
    buid = r.buf.uid
    # Deferred filter `out` buffer returned directly (e.g. np.nonzero)
    if buid not in buf_emit_pass and buid in filter_out_to_count:
      cid = filter_out_to_count[buid]
      if cid in deferred_filter_emits:
        e_idx = _ensure_emit_pass(max(var_ready_pass.get(cid, -1) + 1, last_check_pass + 1))
        _ensure_filter_in_emit_pass(e_idx, cid)
    if buid in buf_emit_pass:
      e_idx = buf_emit_pass[buid]
    elif buid in param_cols:
      # Direct returned input column with no map (#881): ensure an emit pass collects it.
      min_emit = max(0, last_check_pass + 1)
      if emit_pass_idx is not None and emit_pass_idx >= min_emit:
        e_idx = emit_pass_idx
      elif (
        min_emit == 0 and passes and passes[0].kind == "count" and not passes[0].reduces and not passes[0].filter_counts
      ):
        # Upgrade pure count pass 0 into an emit+count pass so `return x, len(x)` stays single-pass!
        passes[0].kind = "emit"
        emit_pass_idx = 0
        e_idx = 0
      else:
        e_idx = _ensure_emit_pass(min_emit)
      buf_emit_pass[buid] = e_idx
    else:
      return None
    passes[e_idx].emit_result_slots.append(arr_slot_i)
    arr_slot_i += 1

  if not passes:
    passes.append(_ScheduledPassPlan(pass_index=0, kind="count", counts_rows=True))

  return _ScheduledExecPlan(
    ir_fn=ir_fn,
    param_cols=param_cols,
    len_uids=len_uids,
    init_scalar_env=init_scalar_env,
    non_streamed_bufs=non_streamed_bufs,
    pre_stmts=pre_stmts,
    passes=passes,
    filter_out_uids=filter_out_uids,
    filter_count_to_out=filter_count_to_out,
    view_fields=view_fields,
  )


def _execute_scheduled_stream_plan(
  *,
  engine: ExecutionEngine,
  exec_plan: _ScheduledExecPlan,
  scan_view: Any,
  result_spec: Any,
  eval_ir_expr_numpy: Callable[[ir.Expr, dict[int, Any]], Any],
  empty_result_fn: Callable[[], Any],
  stage_h2d: Callable[[Any], Any] | None,
  is_gpu: bool,
) -> Any:
  """Execute a preflight-validated `_ScheduledExecPlan` without swallowing errors (#824, #825, #845)."""
  import numpy as np

  from ..arrow import MaskedArray, PackedValidityColumn
  from ..backends.device import make_runtime_error
  from ..transforms.memory_budget import _NP_BINARY_OPS, _NP_UNARY_OPS, _np_dtype_for

  ir_fn = exec_plan.ir_fn
  scalar_env: dict[int, Any] = dict(exec_plan.init_scalar_env)

  def _extract_chunk_arrays(tbl: Any) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = dict(exec_plan.non_streamed_bufs)
    for buid, (cname, role, _off_u, _len_u) in exec_plan.param_cols.items():
      col = tbl.columns[cname]
      if isinstance(col, PackedValidityColumn):
        col = col.to_masked_array()
      if role == "masked_data":
        arr = col.data if isinstance(col, MaskedArray) else col
      elif role == "masked_valid":
        arr = col.valid if isinstance(col, MaskedArray) else np.ones(len(col), dtype=np.bool_)
      else:
        arr = col.data if isinstance(col, MaskedArray) else col
      if not isinstance(arr, np.ndarray):
        raise TypeError(f"Expected dense ndarray for column {cname!r} ({role}), got {type(arr).__name__}")
      out[buid] = arr
    return out

  def _eval_vec_expr(
    expr: ir.Expr,
    env: dict[int, Any],
    buf_vals: dict[int, np.ndarray],
    *,
    idx_uid: int = -1,
    global_coords: np.ndarray | None = None,
    active_filter_local_idx: np.ndarray | None = None,
    filter_global_idx: dict[int, np.ndarray] | None = None,
  ) -> Any:
    if isinstance(expr, ir.Load) and isinstance(expr.buf, ir.Var):
      buid = expr.buf.uid
      if filter_global_idx is not None and buid in filter_global_idx:
        # Loading an IndexFilter.out buffer as observable DATA yields global row positions (#823)
        return filter_global_idx[buid]
      if buid in buf_vals:
        arr = buf_vals[buid]
        if active_filter_local_idx is not None and buid in exec_plan.param_cols:
          return arr[active_filter_local_idx]
        return arr
      raise KeyError(buid)
    if isinstance(expr, ir.Var):
      if expr.uid == idx_uid and global_coords is not None:
        return global_coords
      if expr.uid in env:
        return env[expr.uid]
      raise KeyError(expr.uid)
    if isinstance(expr, ir.Const):
      return eval_ir_expr_numpy(expr, env)
    if isinstance(expr, ir.Cast):
      inner = _eval_vec_expr(
        expr.arg,
        env,
        buf_vals,
        idx_uid=idx_uid,
        global_coords=global_coords,
        active_filter_local_idx=active_filter_local_idx,
        filter_global_idx=filter_global_idx,
      )
      dt = _np_dtype_for(expr.type)
      return inner.astype(dt) if isinstance(inner, np.ndarray) else dt.type(inner)
    if isinstance(expr, ir.Prim):
      args_v = [
        _eval_vec_expr(
          a,
          env,
          buf_vals,
          idx_uid=idx_uid,
          global_coords=global_coords,
          active_filter_local_idx=active_filter_local_idx,
          filter_global_idx=filter_global_idx,
        )
        for a in expr.args
      ]
      if expr.op == "select" and len(args_v) == 3:
        return np.where(args_v[0], args_v[1], args_v[2])
      if len(args_v) == 1 and expr.op in _NP_UNARY_OPS:
        return _NP_UNARY_OPS[expr.op](args_v[0])
      if len(args_v) == 2 and expr.op in _NP_BINARY_OPS:
        return _NP_BINARY_OPS[expr.op](args_v[0], args_v[1])
      raise ValueError(f"unsupported IR prim in scheduled stream executor: {expr.op!r}")
    return eval_ir_expr_numpy(expr, env)

  def _eval_row_check(
    chk: ir.Check,
    env: dict[int, Any],
    buf_vals: dict[int, np.ndarray],
    loop_n: int,
    *,
    idx_uid: int,
    global_coords: np.ndarray,
    active_filter_local_idx: np.ndarray | None,
    filter_global_idx: dict[int, np.ndarray] | None,
  ) -> None:
    cond_v = _eval_vec_expr(
      chk.cond,
      env,
      buf_vals,
      idx_uid=idx_uid,
      global_coords=global_coords,
      active_filter_local_idx=active_filter_local_idx,
      filter_global_idx=filter_global_idx,
    )
    cond_arr = np.broadcast_to(np.asarray(cond_v, dtype=np.bool_), (loop_n,))
    if not bool(np.all(cond_arr)):
      fail_i = int(np.nonzero(~cond_arr)[0][0])
      eval_args: list[int] = []
      for a in chk.args:
        av = _eval_vec_expr(
          a,
          env,
          buf_vals,
          idx_uid=idx_uid,
          global_coords=global_coords,
          active_filter_local_idx=active_filter_local_idx,
          filter_global_idx=filter_global_idx,
        )
        eval_args.append(int(av[fail_i]) if isinstance(av, np.ndarray) else int(av))
      raise make_runtime_error(chk.err, eval_args)

  def _run_scalar_stmts(stmts: Sequence[ir.Assign | ir.Check]) -> None:
    for st in stmts:
      if isinstance(st, ir.Assign):
        scalar_env[st.var.uid] = _eval_vec_expr(st.value, scalar_env, {})
      elif isinstance(st, ir.Check):
        cond = _eval_vec_expr(st.cond, scalar_env, {})
        if not bool(cond):
          eval_args = [int(_eval_vec_expr(a, scalar_env, {})) for a in st.args]
          raise make_runtime_error(st.err, eval_args)

  _run_scalar_stmts(exec_plan.pre_stmts)

  array_result_slots: list[tuple[int, ir.ArrayResult]] = [
    (ri, r) for ri, r in enumerate(ir_fn.results) if isinstance(r, ir.ArrayResult)
  ]
  emitted_chunks: list[list[np.ndarray]] = [[] for _ in array_result_slots]
  total_rows_seen = 0

  for p_idx, p_spec in enumerate(exec_plan.passes):
    if p_idx > 0:
      scan_view.rewind()

    if p_spec.kind in ("count", "reduce"):
      phase_rows = [0]
      n_fcounts = len(p_spec.filter_counts)
      flat_folds: list[tuple[ir.IndexReduce, Callable[..., Any], ir.Fold]] = [
        (red_st, mfn, fold) for red_st, cfolds in p_spec.reduces for (mfn, fold) in cfolds
      ]

      def _upd_pass(
        st: Any,
        tbl: Any,
        goff: int,
        _p_spec: _ScheduledPassPlan = p_spec,
        _flat_folds: list[tuple[ir.IndexReduce, Callable[..., Any], ir.Fold]] = flat_folds,
        _n_fc: int = n_fcounts,
        _pr: list[int] = phase_rows,
      ) -> Any:
        n_c = len(tbl)
        if n_c == 0:
          return st
        _pr[0] += n_c
        c_arrs = _extract_chunk_arrays(tbl) if (_p_spec.reduces or _p_spec.filter_counts) else {}
        gcoords = np.arange(goff, goff + n_c, dtype=np.int64)

        cur_fc: list[int] = []
        for fst in _p_spec.filter_counts:
          f_env = dict(scalar_env)
          for b in fst.body:
            if isinstance(b, ir.Assign):
              f_env[b.var.uid] = _eval_vec_expr(b.value, f_env, c_arrs, idx_uid=fst.index.uid, global_coords=gcoords)
            elif isinstance(b, ir.Check):
              _eval_row_check(
                b,
                f_env,
                c_arrs,
                n_c,
                idx_uid=fst.index.uid,
                global_coords=gcoords,
                active_filter_local_idx=None,
                filter_global_idx=None,
              )
          keep_v = _eval_vec_expr(fst.keep, f_env, c_arrs, idx_uid=fst.index.uid, global_coords=gcoords)
          cur_fc.append(int(np.sum(np.broadcast_to(np.asarray(keep_v, dtype=np.bool_), (n_c,)))))

        cur_vals: list[Any] = []
        has_vals: list[bool] = []
        for red_st, cfolds in _p_spec.reduces:
          idx_u = red_st.index[0].uid
          local_env = dict(scalar_env)
          for b in red_st.body:
            if isinstance(b, ir.Assign):
              local_env[b.var.uid] = _eval_vec_expr(b.value, local_env, c_arrs, idx_uid=idx_u, global_coords=gcoords)
            elif isinstance(b, ir.Check):
              _eval_row_check(
                b,
                local_env,
                c_arrs,
                n_c,
                idx_uid=idx_u,
                global_coords=gcoords,
                active_filter_local_idx=None,
                filter_global_idx=None,
              )
          w_mask: np.ndarray | None = None
          if red_st.where is not None:
            wv = _eval_vec_expr(red_st.where, local_env, c_arrs, idx_uid=idx_u, global_coords=gcoords)
            w_mask = np.broadcast_to(np.asarray(wv, dtype=np.bool_), (n_c,))
          for mfn, fold in cfolds:
            raw_v = _eval_vec_expr(fold.value, local_env, c_arrs, idx_uid=idx_u, global_coords=gcoords)
            dt_f = _np_dtype_for(fold.result.type)
            vec = np.broadcast_to(np.asarray(raw_v, dtype=dt_f), (n_c,))
            if w_mask is not None:
              vec = vec[w_mask]
            if vec.size == 0:
              cur_vals.append(None)
              has_vals.append(False)
              continue
            if not fold.combine and fold.op == "add":
              c_red = vec.dtype.type(np.sum(vec))
            elif not fold.combine and fold.op == "mul":
              c_red = vec.dtype.type(np.prod(vec))
            elif not fold.combine and fold.op == "max":
              c_red = vec.dtype.type(np.max(vec))
            elif not fold.combine and fold.op == "min":
              c_red = vec.dtype.type(np.min(vec))
            else:
              acc = vec[0]
              for elem in vec[1:]:
                acc = mfn(acc, elem)
              c_red = acc
            cur_vals.append(c_red)
            has_vals.append(True)

        if st is None:
          return (tuple(cur_fc), tuple(cur_vals), tuple(has_vals))
        prev_fc, prev_vals, prev_has = st
        merged_fc = tuple(a + b for a, b in zip(prev_fc, cur_fc, strict=True))
        merged_vals: list[Any] = []
        merged_has: list[bool] = []
        for (_rst, mfn, _f), pa, ph, ca, ch in zip(_flat_folds, prev_vals, prev_has, cur_vals, has_vals, strict=True):
          if ph and ch:
            merged_vals.append(mfn(pa, ca))
            merged_has.append(True)
          elif ph:
            merged_vals.append(pa)
            merged_has.append(True)
          elif ch:
            merged_vals.append(ca)
            merged_has.append(True)
          else:
            merged_vals.append(None)
            merged_has.append(False)
        return (merged_fc, tuple(merged_vals), tuple(merged_has))

      def _mrg_pass(
        a: Any,
        b: Any,
        _flat_folds: list[tuple[ir.IndexReduce, Callable[..., Any], ir.Fold]] = flat_folds,
      ) -> Any:
        if a is None:
          return b
        if b is None:
          return a
        afc, av, ah = a
        bfc, bv, bh = b
        mfc = tuple(x + y for x, y in zip(afc, bfc, strict=True))
        mv: list[Any] = []
        mh: list[bool] = []
        for (_rst, mfn, _f), xa, xh, ya, yh in zip(_flat_folds, av, ah, bv, bh, strict=True):
          if xh and yh:
            mv.append(mfn(xa, ya))
            mh.append(True)
          elif xh:
            mv.append(xa)
            mh.append(True)
          elif yh:
            mv.append(ya)
            mh.append(True)
          else:
            mv.append(None)
            mh.append(False)
        return (mfc, tuple(mv), tuple(mh))

      res_st, _ = engine.run_streaming_3stage(
        scan_view,
        init_state=lambda: None,
        update_chunk=_upd_pass,
        merge_states=_mrg_pass,
        stage_h2d=stage_h2d,
        is_gpu=is_gpu,
      )
      if p_spec.counts_rows:
        total_rows_seen = phase_rows[0]
        for lu in exec_plan.len_uids:
          scalar_env[lu] = np.int64(total_rows_seen)

      if res_st is None:
        fc_vals = tuple(0 for _ in p_spec.filter_counts)
        red_vals = tuple(None for _ in flat_folds)
        red_has = tuple(False for _ in flat_folds)
      else:
        fc_vals, red_vals, red_has = res_st

      for fst, cnt_v in zip(p_spec.filter_counts, fc_vals, strict=True):
        scalar_env[fst.count.uid] = np.int64(cnt_v)
      for (_rst, _mfn, fold), val, present in zip(flat_folds, red_vals, red_has, strict=True):
        if present:
          scalar_env[fold.result.uid] = val
        elif fold.init is not None:
          scalar_env[fold.result.uid] = _eval_vec_expr(fold.init, scalar_env, {})
        elif fold.empty is not None:
          # Empty reduction with no identity must raise its declared error & source location (#882).
          raise make_runtime_error(fold.empty, ())
        else:
          dt_f = _np_dtype_for(fold.result.type)
          scalar_env[fold.result.uid] = dt_f.type(0)
      for dst_uid, src_uid in p_spec.cse_aliases:
        scalar_env[dst_uid] = scalar_env[src_uid]

      _run_scalar_stmts(p_spec.post_stmts)
      continue

    # Emit pass (chunk-local map/filter with global scalars + global row offsets bound)
    compacted_offsets: dict[int, int] = {}

    def _upd_final(
      _st: None,
      tbl: Any,
      goff: int,
      _p_spec: _ScheduledPassPlan = p_spec,
      _compacted_offsets: dict[int, int] = compacted_offsets,
    ) -> None:
      nonlocal total_rows_seen
      n_c = len(tbl)
      if n_c == 0:
        return None
      if _p_spec.counts_rows:
        total_rows_seen += n_c
      c_arrs = _extract_chunk_arrays(tbl)
      buf_vals: dict[int, np.ndarray] = dict(c_arrs)
      filter_local_idx: dict[int, np.ndarray] = {}
      filter_global_idx: dict[int, np.ndarray] = {}
      filter_chunk_nnz: dict[int, int] = {}
      filter_chunk_base: dict[int, int] = {}
      chunk_gcoords = np.arange(goff, goff + n_c, dtype=np.int64)

      for est in _p_spec.emit_stmts:
        if isinstance(est, ir.IndexFilter):
          f_env = dict(scalar_env)
          for b in est.body:
            if isinstance(b, ir.Assign):
              f_env[b.var.uid] = _eval_vec_expr(
                b.value,
                f_env,
                buf_vals,
                idx_uid=est.index.uid,
                global_coords=chunk_gcoords,
                filter_global_idx=filter_global_idx,
              )
            elif isinstance(b, ir.Check):
              _eval_row_check(
                b,
                f_env,
                buf_vals,
                n_c,
                idx_uid=est.index.uid,
                global_coords=chunk_gcoords,
                active_filter_local_idx=None,
                filter_global_idx=filter_global_idx,
              )
          keep_v = _eval_vec_expr(
            est.keep,
            f_env,
            buf_vals,
            idx_uid=est.index.uid,
            global_coords=chunk_gcoords,
            filter_global_idx=filter_global_idx,
          )
          local_idx = np.nonzero(np.broadcast_to(np.asarray(keep_v, dtype=np.bool_), (n_c,)))[0].astype(np.int64)
          global_idx = local_idx + np.int64(goff)
          if isinstance(est.out, ir.Var):
            filter_local_idx[est.out.uid] = local_idx
            filter_global_idx[est.out.uid] = global_idx
            buf_vals[est.out.uid] = global_idx
          nnz = int(local_idx.size)
          filter_chunk_nnz[est.count.uid] = nnz
          # Snapshot & advance compacted base ONCE per filter per chunk so all consumers see identical positions (#880).
          c_base = _compacted_offsets.get(est.count.uid, 0)
          filter_chunk_base[est.count.uid] = c_base
          _compacted_offsets[est.count.uid] = c_base + nnz
          continue

        # ir.IndexMap
        sh0 = est.shape[0]
        idx_u = est.index[0].uid
        if isinstance(sh0, ir.Var) and sh0.uid in filter_chunk_nnz:
          loop_n = filter_chunk_nnz[sh0.uid]
          fout_uid = exec_plan.filter_count_to_out.get(sh0.uid, -1)
          act_filt_local = filter_local_idx.get(fout_uid)
          c_base = filter_chunk_base[sh0.uid]
          loop_gcoords = np.arange(c_base, c_base + loop_n, dtype=np.int64)
        else:
          loop_n = n_c
          act_filt_local = None
          loop_gcoords = chunk_gcoords

        if loop_n == 0:
          for b in est.body:
            if isinstance(b, ir.Store) and isinstance(b.buf, ir.Var):
              dt = _np_dtype_for(b.buf.type.elt)
              buf_vals[b.buf.uid] = np.empty(0, dtype=dt)
          continue

        local_env = dict(scalar_env)
        for b in est.body:
          if isinstance(b, ir.Assign):
            local_env[b.var.uid] = _eval_vec_expr(
              b.value,
              local_env,
              buf_vals,
              idx_uid=idx_u,
              global_coords=loop_gcoords,
              active_filter_local_idx=act_filt_local,
              filter_global_idx=filter_global_idx,
            )
          elif isinstance(b, ir.Check):
            _eval_row_check(
              b,
              local_env,
              buf_vals,
              loop_n,
              idx_uid=idx_u,
              global_coords=loop_gcoords,
              active_filter_local_idx=act_filt_local,
              filter_global_idx=filter_global_idx,
            )
          elif isinstance(b, ir.Store) and isinstance(b.buf, ir.Var):
            val_v = _eval_vec_expr(
              b.value,
              local_env,
              buf_vals,
              idx_uid=idx_u,
              global_coords=loop_gcoords,
              active_filter_local_idx=act_filt_local,
              filter_global_idx=filter_global_idx,
            )
            dt = _np_dtype_for(b.buf.type.elt)
            buf_vals[b.buf.uid] = np.broadcast_to(np.asarray(val_v, dtype=dt), (loop_n,)).copy()

      # Collect ONLY the result slots produced by this pass (#881, #883).
      for slot_i in _p_spec.emit_result_slots:
        _ri, r = array_result_slots[slot_i]
        assert isinstance(r.buf, ir.Var)
        arr_out = buf_vals[r.buf.uid]
        if arr_out.size > 0:
          emitted_chunks[slot_i].append(arr_out)
      return None

    engine.run_streaming_3stage(
      scan_view,
      init_state=lambda: None,
      update_chunk=_upd_final,
      stage_h2d=stage_h2d,
      is_gpu=is_gpu,
    )
    if p_spec.counts_rows:
      for lu in exec_plan.len_uids:
        scalar_env[lu] = np.int64(total_rows_seen)
    _run_scalar_stmts(p_spec.post_stmts)

  # Assemble final leaves matching `ir_fn.results` and rebuild exact `spec.result_spec` tree (#827)
  if array_result_slots and all(not chs for chs in emitted_chunks) and total_rows_seen == 0:
    return empty_result_fn()

  slot_by_ri = {ri: slot_i for slot_i, (ri, _r) in enumerate(array_result_slots)}
  final_leaves: list[Any] = []
  for ri, r in enumerate(ir_fn.results):
    if isinstance(r, ir.ArrayResult):
      slot_i = slot_by_ri[ri]
      chs = emitted_chunks[slot_i]
      if not chs:
        dt = _np_dtype_for(r.elt)
        tail = tuple(int(eval_ir_expr_numpy(d, scalar_env)) for d in r.shape[1:])
        final_leaves.append(np.empty((0, *tail), dtype=dt))
      elif len(chs) == 1:
        final_leaves.append(chs[0])
      else:
        final_leaves.append(np.concatenate(chs, axis=0))
    elif isinstance(r, ir.Var):
      final_leaves.append(scalar_env[r.uid])
    elif isinstance(r, ir.Const):
      final_leaves.append(eval_ir_expr_numpy(r, scalar_env))
    else:
      raise TypeError(f"Unsupported IR result in scheduled stream executor: {r!r}")
  return _rebuild_result_tree(result_spec, final_leaves)


_default_execution_engine: ExecutionEngine | None = None


def get_execution_engine() -> ExecutionEngine:
  """Return the process-wide default `ExecutionEngine` singleton."""
  global _default_execution_engine
  if _default_execution_engine is None:
    _default_execution_engine = ExecutionEngine()
  return _default_execution_engine


__all__ = [
  "CUBLASLT_WORKSPACE_BYTES",
  "DEFAULT_HBM_BW_BPS",
  "DEFAULT_MIN_OVERLAP_BYTES",
  "DEFAULT_PCIE_BW_BPS",
  "DEFAULT_PEAK_FLOPS",
  "LIVE_VRAM_SAFETY_RATIO",
  "OVERLAP_BENEFIT_MIN_RATIO",
  "ExecutionEngine",
  "ExecutionMode",
  "ExecutionPlan",
  "PressureStep",
  "SpillableGroupMap",
  "StreamQueryOptions",
  "ThreeStageOverlapStats",
  "VendorWorkspaceEstimate",
  "build_shape_env",
  "get_execution_engine",
]
