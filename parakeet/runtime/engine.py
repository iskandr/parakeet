"""Cohesive runtime ExecutionEngine coordinating memory budgeting, vendor-library
selection, 2-stream CUDA overlap gating, and live-VRAM pressure adaptation.

Replaces scattered heuristic decisions with one explicit, inspectable
:class:`ExecutionPlan` that:

1. Accounts for vendor-library scratch workspaces (such as cuBLASLt's 32 MiB
   workspace on CUDA) — inspecting compiled CUDA kernel descriptors first so
   planner and runtime always agree — before deciding whether a workload fits
   in direct mode.
2. Keeps direct mode completely free of arena evictions so CUDA Graphs and warm
   allocator arenas remain hot.
3. Re-evaluates :class:`~parakeet.backends.vendor_libs.VendorLibRegistry` on the
   actual planned chunk shape when out-of-core chunking is required.
4. Roofline-gates 2-stream double-buffered CUDA overlap
   (:class:`~parakeet.backends.cuda_overlap.TwoStreamChunkPipeline`) against
   sequential chunk dependencies, overlap configuration/driver availability,
   multi-chunk count, non-zero transfer bytes, full double-buffer + live output
   headroom, and compute-vs-transfer overlap benefit.
5. Implements a deterministic 3-step live-VRAM pressure degradation ladder:
   ``evict_idle_arenas -> drop_to_1stream -> shrink_chunk``, raising
   :class:`MemoryError` if even ``min_chunk_size`` exceeds the live budget.
"""

from __future__ import annotations

import math
import pickle
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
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
  """Top-level execution mode chosen by :class:`ExecutionEngine`."""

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
  """Execution statistics for 3-stage ``[I/O ‖ H2D ‖ GPU Update]`` streaming execution (#765)."""

  chunks_processed: int = 0
  rows_processed: int = 0
  h2d_transfers: int = 0
  gpu_updates: int = 0
  spill_count: int = 0
  peak_state_bytes: int = 0
  peak_chunk_bytes: int = 0


class SpillableGroupMap:
  """VRAM-watermarked external hash aggregation state for dynamic-key ``GroupMap`` streaming (#765).

  Accumulates arbitrary user-defined associative per-key states in active memory.
  Whenever ``active_bytes`` crosses ``watermark_bytes`` (e.g. 50% of free VRAM),
  spills the pre-aggregated partial table to disk (or host memory), resets active
  state to identity, and merges all spilled partials at finalization using the
  exact same associative ``merge_value`` combiner (zero hardcoded SQL allowlists).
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
    """Fold ``(key, partial_val)`` pairs into active state, spilling if watermark is reached."""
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
    """Associatively merge active entries with every spilled partial table and clean up spills."""
    merged: dict[Any, Any] = dict(self._active)
    merge_fn = self._merge_value
    try:
      for p in self._spilled_paths:
        partial: dict[Any, Any] = pickle.loads(p.read_bytes())
        for k, v in partial.items():
          merged[k] = merge_fn(merged[k], v) if k in merged else v
      for partial in self._spilled_mem:
        for k, v in partial.items():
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
  """Complete, immutable runtime execution plan produced by :class:`ExecutionEngine`."""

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
  """Build a ``var.uid -> int`` shape environment from ``fn`` and optional runtime ``leaves``."""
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
  """Inspect compiled CUDA kernel descriptors for attached ``dense_gemm`` cuBLASLt plans.

  Returns ``None`` when ``spec_or_fn`` does not carry a compiled ``module.kernels`` table
  (so callers fall back to IR candidate analysis).  When a compiled module is present,
  returns a tuple of cuBLASLt :class:`VendorDecision` entries for every kernel that
  attaches ``extra["tiled"]["dense_gemm"]`` (empty tuple if none do or vendor BLAS is off).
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
  """Evaluate an IR integer dimension expression using ``uid_env`` and ``name_env``."""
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
  """Extract a :class:`VendorCandidate` from a :class:`~parakeet.syntax.ir.SharedTilePlan`."""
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
  """Extract a :class:`VendorCandidate` from a BLAS / cuBLASLt :class:`~parakeet.syntax.ir.RtCall`."""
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
  """Inspect ``fn`` (and its subfunctions) for post-bufferization contraction / BLAS candidates."""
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
  """Project ``candidate`` onto the actual planned chunk shape for late re-evaluation."""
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

  @property
  def vendor_registry(self) -> VendorLibRegistry:
    return self._vendor_registry if self._vendor_registry is not None else get_vendor_registry()

  @property
  def last_plan(self) -> ExecutionPlan | None:
    return self._last_plan

  @property
  def last_overlap_stats(self) -> OverlapStats | None:
    return self._last_overlap_stats

  def record_plan(self, plan: ExecutionPlan) -> ExecutionPlan:
    """Record ``plan`` as :attr:`last_plan` and return it."""
    self._last_plan = plan
    return plan

  def record_overlap_stats(self, stats: OverlapStats | None) -> None:
    """Record the latest :class:`OverlapStats` from a 2-stream execution."""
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
    """Inspect ``spec_or_fn`` for vendor-library usage and compute reserved scratch workspace.

    When ``spec_or_fn`` is a compiled CUDA specialization with ``spec.module.kernels``,
    inspects the compiled kernel descriptors FIRST so that any kernel attaching
    ``extra["tiled"]["dense_gemm"]`` reserves the exact 32 MiB cuBLASLt workspace
    allocated by the native CUDA runtime. Falls back to IR candidate inspection when
    no compiled module is available or explicit ``vendor_candidates`` are supplied.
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
    """Construct a cohesive :class:`ExecutionPlan` for ``spec_or_fn`` under ``budget_bytes``."""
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
    """Apply the smooth live-VRAM pressure degradation ladder to ``plan``.

    Ladder:
      0. Fits within ``int(live_free_bytes * 0.80)`` -> ``PressureStep.NONE``.
      1. Evict idle arenas via ``evict_fn()`` and re-query ``requery_free_fn()``;
         if now sufficient, keep current mode & chunk size -> ``EVICT_IDLE_ARENAS``.
      2. If currently ``CHUNKED_2STREAM`` and 1-stream peak fits in ``live_budget``,
         downgrade to ``CHUNKED_1STREAM`` without shrinking chunks -> ``DROP_TO_1STREAM``.
      3. Otherwise proportionally shrink ``chunk_size`` (at least halving or scaling
         by ``live_budget / needed``, clamped to ``>= min_chunk_size``) -> ``SHRINK_CHUNK``.
         Raises :class:`MemoryError` if even ``min_chunk_size`` exceeds ``live_budget``.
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
    """Invoke a precompiled loop-free :class:`HostPlan` per chunk with runtime symbolic ``n_c``.

    Preserves the single runtime hierarchy (#291 / #763 / #765): :class:`ExecutionEngine`
    owns inter-chunk / out-of-core / multi-device scheduling while ``libparakeet_exec``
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
  ) -> tuple[Any, ThreeStageOverlapStats]:
    """Execute 3-stage ``[CPU I/O C+2 ‖ H2D C+1 ‖ GPU Update(S, C)]`` streaming loop (#765).

    Stage 1 is driven lazily by ``ArrowStreamSource``'s background prefetch thread,
    Stage 2 stages each chunk via ``stage_h2d`` (or reusable fixed-capacity staging
    buffers), and Stage 3 runs ``update_chunk(S, chunk, global_row_offset)`` with
    optional VRAM-watermarked spill and associative ``merge_states`` reduction.
    """
    stats = ThreeStageOverlapStats()
    state = init_state()
    spilled_states: list[Any] = []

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

    for item in source:
      if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], int):
        chunk, global_off = item
      else:
        chunk, global_off = item, stats.rows_processed
      cbytes = _chunk_nbytes(chunk)
      if cbytes > stats.peak_chunk_bytes:
        stats.peak_chunk_bytes = cbytes
      staged = stage_h2d(chunk) if stage_h2d is not None else chunk
      if stage_h2d is not None:
        stats.h2d_transfers += 1
      state = update_chunk(state, staged, global_off)
      stats.chunks_processed += 1
      stats.gpu_updates += 1
      try:
        stats.rows_processed += len(chunk)
      except TypeError:
        pass
      if state_bytes_fn is not None:
        sb = int(state_bytes_fn(state))
        if sb > stats.peak_state_bytes:
          stats.peak_state_bytes = sb
        if spill_watermark_bytes is not None and merge_states is not None and sb >= int(spill_watermark_bytes):
          spilled_states.append(state)
          state = init_state()
          stats.spill_count += 1

    if spilled_states and merge_states is not None:
      for sp in spilled_states:
        state = merge_states(sp, state)
    return state, stats


_default_execution_engine: ExecutionEngine | None = None


def get_execution_engine() -> ExecutionEngine:
  """Return the process-wide default :class:`ExecutionEngine` singleton."""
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
  "ThreeStageOverlapStats",
  "VendorWorkspaceEstimate",
  "build_shape_env",
  "get_execution_engine",
]
