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
    is_gpu: bool = False,
  ) -> tuple[Any, ThreeStageOverlapStats]:
    """Execute 3-stage ``[CPU I/O C+2 ‖ H2D C+1 ‖ GPU Update(S, C)]`` streaming loop (#765).

    * Stage 1 is driven lazily by ``ArrowStreamSource``'s background prefetch thread.
    * Stage 2 performs 1-chunk H2D lookahead when ``stage_h2d`` is provided so transfer
      for chunk ``c + 1`` is issued before ``update_chunk`` executes on chunk ``c``.
    * Stage 3 runs ``update_chunk(S, chunk, global_row_offset)`` with optional
      watermark-triggered disk spilling and strict left-to-right associative
      ``merge_states`` finalization.
    * ``stats.gpu_updates`` counts updates only when ``stage_h2d is not None`` or
      ``is_gpu=True``; ``stats.chunks_processed`` counts all processed chunks.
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
        tail_state = state if has_active_tail else None
        tail_bytes = int(state_bytes_fn(tail_state)) if (tail_state is not None and state_bytes_fn is not None) else 0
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
        if tail_state is not None:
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
    """Plan and execute a ``@par.jit`` query over an :class:`~parakeet.arrow.ArrowStreamSource` (#812).

    Consumes :func:`~parakeet.transforms.streaming_plan.analyze_stream_plan` end-to-end:

    1. Specializes ``jit_fn`` schema-first on a synthetic 2-row schema-derived :class:`Table`
       without pulling any batches from ``source``.
    2. Classifies the query with ``analyze_stream_plan`` (failing fast with
       :class:`NonStreamableError` or :class:`NonRewindableStreamError` before reading
       a single byte when unsupported).
    3. Automatically pushes ``plan.live_columns`` and ``plan.predicate_clauses`` down
       onto ``source``.
    4. Executes ``chunk_local``, associative ``monoid_reduce`` / ``external_spill``
       (compiling chunk mergers directly from inferred IR combiners via
       :func:`analyze_combiner_ir`, never a hardcoded allowlist), ``prefix_scan``, or
       ``two_pass`` queries through :meth:`run_streaming_3stage`.
    """
    import numpy as np

    from ..arrow import ArrowStreamSource, MaskedArray, PackedValidityColumn, Table, _concat_columns
    from ..ragged import RaggedArray
    from ..transforms.memory_budget import (
      _analyze_streamable_reduce,
      _analyze_streamable_scan,
      _analyze_streamable_scatter,
      _compile_fold_combiner,
      _eval_ir_expr_numpy,
    )
    from ..transforms.streaming_plan import (
      NonStreamableError,
      _resolve_operator_ir,
      analyze_stream_plan,
    )

    # 1. Identify the ArrowStreamSource argument slot(s)
    source: ArrowStreamSource | None = None
    src_pos_slots: list[int] = []
    src_kw_slots: list[str] = []
    for i, a in enumerate(args):
      if isinstance(a, ArrowStreamSource):
        if source is not None and a is not source:
          raise ValueError("run_stream_query supports a single ArrowStreamSource per call")
        source = a
        src_pos_slots.append(i)
    for k, v in kwargs.items():
      if isinstance(v, ArrowStreamSource):
        if source is not None and v is not source:
          raise ValueError("run_stream_query supports a single ArrowStreamSource per call")
        source = v
        src_kw_slots.append(k)
    if source is None:
      raise TypeError("run_stream_query expects at least one ArrowStreamSource argument")

    def _build_schema_table(src: ArrowStreamSource, n_rows: int) -> tuple[Table, list[str]]:
      cols: dict[str, Any] = {}
      leaf_names: list[str] = []
      for cname in src.column_names:
        dt = src.dtypes.get(cname)
        if dt is not None:
          cols[cname] = np.zeros(n_rows, dtype=dt)
          leaf_names.append(cname)
        else:
          seqs = [b"a"] * n_rows
          cols[cname] = RaggedArray.from_sequences(seqs, dtype=np.uint8)
          leaf_names.extend([cname, cname])
      return Table(cols, src.nullable_columns, n_rows), leaf_names

    def _sub_args(tbl: Table) -> tuple[tuple[Any, ...], dict[str, Any]]:
      a_list = list(args)
      for idx in src_pos_slots:
        a_list[idx] = tbl
      kw_dict = dict(kwargs)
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

    def _specialize_with_table(tbl: Table, tbl_leaf_names: list[str]) -> tuple[Any, ir.Function, list[str], set[int]]:
      s_args, s_kwargs = _sub_args(tbl)
      if backend is not None:
        from ..config import options as cfg_options

        with cfg_options(backend=backend):
          spec = jit_fn.specialize(*s_args, **s_kwargs)
      else:
        spec = jit_fn.specialize(*s_args, **s_kwargs)
      ir_fn = _resolve_operator_ir(spec)
      # Map every ArrayParam leaf position in bound parameter order to logical column/arg names
      bound_names, bound_vals = jit_fn._bind(s_args, s_kwargs)
      all_arr_names: list[str] = []
      streamed_arr_indices: set[int] = set()
      arr_cursor = 0
      for bname, bval in zip(bound_names, bound_vals, strict=True):
        if bval is tbl:
          for cn in tbl_leaf_names:
            all_arr_names.append(cn)
            streamed_arr_indices.add(arr_cursor)
            arr_cursor += 1
        else:
          cnt = _count_array_leaves(bval)
          for j in range(cnt):
            all_arr_names.append(f"__arg_{bname}_{j}")
            arr_cursor += 1
      streamed_buf_uids: set[int] = set()
      arr_i = 0
      for p in ir_fn.params:
        if isinstance(p, ir.ArrayParam):
          if arr_i in streamed_arr_indices:
            streamed_buf_uids.add(p.buf.uid)
          arr_i += 1
      return spec, ir_fn, all_arr_names, streamed_buf_uids

    # 2. Schema-first specialization & static StreamPlan analysis (0 batches read!)
    sample_tbl, leaf_names = _build_schema_table(source, n_rows=2)
    spec, ir_fn, all_arr_names, streamed_buf_uids = _specialize_with_table(sample_tbl, leaf_names)
    plan = analyze_stream_plan(
      ir_fn,
      streamed_param_names=list(dict.fromkeys(leaf_names)),
      column_names=all_arr_names,
      rewindable=source.rewindable,
      raise_on_error=True,
    )
    self._last_stream_plan = plan

    # 3. Automatically push down column projection & conservative row-group predicates
    prev_cols = source.column_names
    if plan.live_columns:
      source.select_columns(plan.live_columns)
    if plan.predicate_clauses:
      existing_preds = getattr(source, "_predicates", ())
      merged_preds = tuple(dict.fromkeys((*existing_preds, *plan.predicate_clauses)))
      source.set_row_group_predicates(merged_preds)

    # Re-specialize on the pruned live-column schema (still 0 batches read!)
    if source.column_names != prev_cols:
      sample_tbl, leaf_names = _build_schema_table(source, n_rows=2)
      spec, ir_fn, all_arr_names, streamed_buf_uids = _specialize_with_table(sample_tbl, leaf_names)

    def _normalize_chunk_table(tbl: Table) -> Table:
      cols = {k: (v.to_masked_array() if isinstance(v, PackedValidityColumn) else v) for k, v in tbl.columns.items()}
      return Table(cols, tbl.nullable_columns, len(tbl))

    def _call_chunk(tbl: Table) -> Any:
      c_args, c_kwargs = _sub_args(_normalize_chunk_table(tbl))
      if backend is not None:
        return jit_fn(*c_args, _backend=backend, **c_kwargs)
      return jit_fn(*c_args, **c_kwargs)

    def _empty_result() -> Any:
      empty_tbl, _ = _build_schema_table(source, n_rows=0)
      return _call_chunk(empty_tbl)

    def _as_tuple(res: Any, n_res: int) -> tuple[Any, ...]:
      if n_res == 1:
        return (res,)
      if isinstance(res, tuple) and len(res) == n_res:
        return res
      return (res,)

    def _from_tuple(vals: tuple[Any, ...], n_res: int) -> Any:
      return vals[0] if n_res == 1 else vals

    def _concat_chunk_outputs(chunks_out: list[Any]) -> Any:
      if not chunks_out:
        return _empty_result()
      first = chunks_out[0]
      if isinstance(first, tuple):
        return tuple(_concat_chunk_outputs([c[i] for c in chunks_out]) for i in range(len(first)))
      if isinstance(first, (Table, MaskedArray, RaggedArray)):
        return _concat_columns(chunks_out)
      return np.concatenate([np.asarray(c) for c in chunks_out], axis=0)

    slice_spec = [isinstance(p, ir.ArrayParam) and p.buf.uid in streamed_buf_uids for p in ir_fn.params]
    eff_gpu = bool(
      is_gpu or stage_h2d is not None or (backend or getattr(jit_fn, "backend", None)) in ("cuda", "gpu", "metal")
    )

    # 4a. Chunk-local execution (Map / Filter / Expand / row-wise Reduce & Scan)
    if plan.mode == "chunk_local":
      out_chunks: list[Any] = []

      def _upd_local(_st: None, tbl: Table, _goff: int) -> None:
        if len(tbl) > 0:
          out_chunks.append(_call_chunk(tbl))
        return None

      self.run_streaming_3stage(
        source,
        init_state=lambda: None,
        update_chunk=_upd_local,
        stage_h2d=stage_h2d,
        is_gpu=eff_gpu,
      )
      return _concat_chunk_outputs(out_chunks)

    # 4b. Associative monoid_reduce / external_spill execution using general IR combiner proofs
    if plan.mode in ("monoid_reduce", "external_spill"):
      if any(s.uses_global_offset for s in plan.stages):
        raise NonStreamableError(
          f"Query `{ir_fn.name}` requires global row offsets across chunks (e.g. argmax/argmin); "
          "use `stream_reduce(..., global_argmax_combiner(...))` or return both value and offset.",
          blocking_ops=tuple(s.node_id for s in plan.stages if s.uses_global_offset),
        )

      n_res = len(ir_fn.results)
      red_plan = _analyze_streamable_reduce(ir_fn, slice_spec, axis=0)
      scat_plan = None if red_plan is not None else _analyze_streamable_scatter(ir_fn, slice_spec, axis=0)

      # General IR Fold fallback for IndexFilter -> IndexReduce and modular CallSub -> IndexReduce
      fallback_mergers: list[Callable[[Any, Any], Any]] | None = None
      if red_plan is None and scat_plan is None:
        fallback_mergers = _compile_ir_result_fold_mergers(ir_fn, _compile_fold_combiner)

      if red_plan is None and scat_plan is None and fallback_mergers is None:
        raise NonStreamableError(
          f"Query `{ir_fn.name}` could not synthesize an exact chunk-state merger from its IR combiners; "
          "use `stream_reduce` with an explicit `StreamingCombiner`.",
          blocking_ops=(f"unmergeable_reduce({ir_fn.name})",),
        )

      def _merge_reduce_pair(
        left: tuple[tuple[Any, ...], int], right: tuple[tuple[Any, ...], int]
      ) -> tuple[tuple[Any, ...], int]:
        l_vals, l_n = left
        r_vals, r_n = right
        if l_n == 0:
          return right
        if r_n == 0:
          return left
        out_list: list[Any] = [None] * n_res
        if red_plan is not None:
          tot_n = l_n + r_n
          for grp in red_plan.groups:
            idxs = grp.result_indices
            if grp.weighted_mean and len(idxs) == 1:
              ri = idxs[0]
              lv, rv = l_vals[ri], r_vals[ri]
              merged = (lv * l_n + rv * r_n) / tot_n
              out_list[ri] = (
                np.asarray(lv).dtype.type(merged) if np.isscalar(lv) else np.asarray(merged, dtype=np.asarray(lv).dtype)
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
        cur_t = (_as_tuple(_call_chunk(tbl), n_res), n_c)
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
        source,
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
      return _from_tuple(final_st[0], n_res)

    # 4c. Associative prefix_scan execution using general IR combiner proof
    if plan.mode == "prefix_scan":
      scan_plan = _analyze_streamable_scan(ir_fn, slice_spec, axis=0)
      if scan_plan is None:
        raise NonStreamableError(
          f"Prefix-scan query `{ir_fn.name}` could not synthesize a cross-chunk carry combiner from its IR.",
          blocking_ops=(f"unmergeable_scan({ir_fn.name})",),
        )
      n_res = len(ir_fn.results)
      out_chunks_scan: list[Any] = []
      carry_holder: list[Any] = [None]

      def _upd_scan(_st: None, tbl: Table, _goff: int) -> None:
        if len(tbl) == 0:
          return None
        res_t = list(_as_tuple(_call_chunk(tbl), n_res))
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
        out_chunks_scan.append(_from_tuple(tuple(res_t), n_res))
        return None

      self.run_streaming_3stage(
        source,
        init_state=lambda: None,
        update_chunk=_upd_scan,
        stage_h2d=stage_h2d,
        is_gpu=eff_gpu,
      )
      return _concat_chunk_outputs(out_chunks_scan)

    # 4d. Multi-pass streaming execution (e.g. centering / z-score) requiring source.rewind()
    if plan.mode == "two_pass":
      multi_res = _try_run_multipass_ir_stream(
        engine=self,
        ir_fn=ir_fn,
        source=source,
        streamed_buf_uids=streamed_buf_uids,
        all_arr_names=all_arr_names,
        compile_fold_combiner=_compile_fold_combiner,
        eval_ir_expr_numpy=_eval_ir_expr_numpy,
        stage_h2d=stage_h2d,
        is_gpu=eff_gpu,
      )
      if multi_res is not None:
        return multi_res
      # Rewindable fallback after column projection and predicate pushdown
      full_tbl = source.materialize()
      return _call_chunk(full_tbl)

    raise NonStreamableError(f"Unsupported StreamPlan mode `{plan.mode}`", blocking_ops=plan.blocking_ops)


def _compile_ir_result_fold_mergers(
  ir_fn: ir.Function,
  compile_fold_combiner: Callable[[ir.Fold], tuple[Callable[..., Any], bool, int] | None],
) -> list[Callable[[Any, Any], Any]] | None:
  """Compile per-result associative merge callables directly from ``ir.Fold`` nodes
  (including ``IndexFilter -> IndexReduce`` and modular ``CallSub -> IndexReduce``)."""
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
  for r in ir_fn.results:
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
    mergers.append(mfn)
  return mergers


def _try_run_multipass_ir_stream(
  *,
  engine: ExecutionEngine,
  ir_fn: ir.Function,
  source: Any,
  streamed_buf_uids: set[int],
  all_arr_names: list[str],
  compile_fold_combiner: Callable[[ir.Fold], tuple[Callable[..., Any], bool, int] | None],
  eval_ir_expr_numpy: Callable[[ir.Expr, dict[int, Any]], Any],
  stage_h2d: Callable[[Any], Any] | None,
  is_gpu: bool,
) -> Any | None:
  """Execute multi-pass streaming queries (top-level 1D scalar reductions + scalar assigns + chunk-local maps)
  using true ``O(chunk)`` streaming passes and ``source.rewind()``."""
  import numpy as np

  from ..arrow import PackedValidityColumn

  # Map streamed ArrayParam buf_uid -> (col_name, offset_uid, len_uid)
  param_cols: dict[int, tuple[str, int, int]] = {}
  len_uids: set[int] = set()
  arr_idx = 0
  for p in ir_fn.params:
    if isinstance(p, ir.ArrayParam):
      cname = all_arr_names[arr_idx] if arr_idx < len(all_arr_names) else p.buf.name
      arr_idx += 1
      if p.buf.uid in streamed_buf_uids:
        if len(p.shape) != 1 or p.strides is not None:
          return None
        off_u = p.offset.uid if isinstance(p.offset, ir.Var) else -1
        len_u = p.shape[0].uid if isinstance(p.shape[0], ir.Var) else -1
        param_cols[p.buf.uid] = (cname, off_u, len_u)
        if len_u >= 0:
          len_uids.add(len_u)
    elif isinstance(p, ir.Var):
      # Allow scalar metadata params like Table._num_rows if unused
      pass

  if not param_cols:
    return None

  # Partition top-level statements into (reduction passes, final chunk-local map pass)
  # Only accept simple straight-line IndexReduce / Assign / Alloc / IndexMap / Incref / Comment / Check
  red_stmts: list[tuple[ir.IndexReduce, list[tuple[Callable[..., Any], ir.Fold]]]] = []
  scalar_assigns_after: dict[int, list[ir.Assign]] = {}
  final_maps: list[ir.IndexMap] = []
  seen_final_map = False
  cur_phase = -1

  for st in ir_fn.body:
    if isinstance(st, (ir.Comment, ir.Alloc, ir.Incref, ir.Release, ir.ReleaseScope, ir.Check)):
      continue
    if isinstance(st, ir.IndexReduce):
      if seen_final_map or st.where is not None or len(st.index) != 1:
        return None
      compiled_folds: list[tuple[Callable[..., Any], ir.Fold]] = []
      for f in st.folds:
        if f.carries:
          return None
        c = compile_fold_combiner(f)
        if c is None or not c[1] or c[2] != 1:
          return None
        compiled_folds.append((c[0], f))
      cur_phase = len(red_stmts)
      red_stmts.append((st, compiled_folds))
      scalar_assigns_after[cur_phase] = []
      continue
    if isinstance(st, ir.Assign):
      if seen_final_map or cur_phase < 0:
        return None
      scalar_assigns_after[cur_phase].append(st)
      continue
    if isinstance(st, ir.IndexMap):
      if len(st.index) != 1:
        return None
      seen_final_map = True
      final_maps.append(st)
      continue
    return None

  if not red_stmts or not final_maps:
    return None

  # Verify every fn.result comes from a final_map Store buffer
  map_out_bufs: set[int] = set()
  for m in final_maps:
    for b in m.body:
      if isinstance(b, ir.Store) and isinstance(b.buf, ir.Var):
        map_out_bufs.add(b.buf.uid)
  for r in ir_fn.results:
    if not (isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var) and r.buf.uid in map_out_bufs):
      return None

  def _eval_vec_expr(expr: ir.Expr, env: dict[int, Any], chunk_cols: dict[int, np.ndarray], idx_uid: int) -> Any:
    if isinstance(expr, ir.Load) and isinstance(expr.buf, ir.Var) and expr.buf.uid in chunk_cols:
      return chunk_cols[expr.buf.uid]
    if isinstance(expr, ir.Var):
      if expr.uid in env:
        return env[expr.uid]
      raise KeyError(expr.uid)
    if isinstance(expr, ir.Const):
      return eval_ir_expr_numpy(expr, env)
    if isinstance(expr, ir.Cast):
      inner = _eval_vec_expr(expr.arg, env, chunk_cols, idx_uid)
      from ..transforms.memory_budget import _np_dtype_for

      dt = _np_dtype_for(expr.type)
      return inner.astype(dt) if isinstance(inner, np.ndarray) else dt.type(inner)
    if isinstance(expr, ir.Prim):
      from ..transforms.memory_budget import _NP_BINARY_OPS

      args_v = [_eval_vec_expr(a, env, chunk_cols, idx_uid) for a in expr.args]
      if expr.op in _NP_BINARY_OPS and len(args_v) == 2:
        return _NP_BINARY_OPS[expr.op](args_v[0], args_v[1])
      if expr.op == "sub" and len(args_v) == 2:
        return args_v[0] - args_v[1]
      if expr.op == "div" and len(args_v) == 2:
        return args_v[0] / args_v[1]
      if expr.op == "neg" and len(args_v) == 1:
        return -args_v[0]
      if expr.op == "sqrt" and len(args_v) == 1:
        return np.sqrt(args_v[0])
      if expr.op == "exp" and len(args_v) == 1:
        return np.exp(args_v[0])
      if expr.op == "log" and len(args_v) == 1:
        return np.log(args_v[0])
      if expr.op == "abs" and len(args_v) == 1:
        return np.abs(args_v[0])
      if expr.op == "select" and len(args_v) == 3:
        return np.where(args_v[0], args_v[1], args_v[2])
      # Fall back to standard IR expression evaluator when operands are scalars/arrays
      sub_env = dict(env)
      tmp_vars = [ir.Var(f"_t{k}", a.type) for k, a in enumerate(expr.args)]
      for tv, av in zip(tmp_vars, args_v, strict=True):
        sub_env[tv.uid] = av
      return eval_ir_expr_numpy(ir.Prim(expr.op, tuple(tmp_vars), expr.type), sub_env)
    return eval_ir_expr_numpy(expr, env)

  def _extract_chunk_arrays(tbl: Any) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    for buid, (cname, _off_u, _len_u) in param_cols.items():
      col = tbl.columns[cname]
      if isinstance(col, PackedValidityColumn):
        col = col.to_masked_array()
      if not isinstance(col, np.ndarray):
        raise TypeError("non-dense column")
      out[buid] = col
    return out

  scalar_env: dict[int, Any] = {}
  total_rows = 0

  try:
    for phase_idx, (red_st, compiled_folds) in enumerate(red_stmts):
      idx_uid = red_st.index[0].uid
      phase_rows = [0]

      def _upd_pass(
        st: Any, tbl: Any, _goff: int, _red_st=red_st, _cfolds=compiled_folds, _idx_u=idx_uid, _pr=phase_rows
      ) -> Any:
        n_c = len(tbl)
        if n_c == 0:
          return st
        _pr[0] += n_c
        c_arrs = _extract_chunk_arrays(tbl)
        local_env = dict(scalar_env)
        for b in _red_st.body:
          if isinstance(b, ir.Assign):
            local_env[b.var.uid] = _eval_vec_expr(b.value, local_env, c_arrs, _idx_u)
        cur_vals: list[Any] = []
        for mfn, fold in _cfolds:
          vec = np.asarray(_eval_vec_expr(fold.value, local_env, c_arrs, _idx_u))
          # Reduce chunk vector using fold's proven associative combiner (fast path only for plain primitive folds)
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
        if st is None:
          return tuple(cur_vals)
        return tuple(mfn(a, b) for (mfn, _f), a, b in zip(_cfolds, st, cur_vals, strict=True))

      def _mrg_pass(a: Any, b: Any, _cfolds=compiled_folds) -> Any:
        if a is None:
          return b
        if b is None:
          return a
        return tuple(mfn(x, y) for (mfn, _f), x, y in zip(_cfolds, a, b, strict=True))

      res_st, _ = engine.run_streaming_3stage(
        source,
        init_state=lambda: None,
        update_chunk=_upd_pass,
        merge_states=_mrg_pass,
        stage_h2d=stage_h2d,
        is_gpu=is_gpu,
      )
      if res_st is None:
        return None
      total_rows = phase_rows[0]
      for lu in len_uids:
        scalar_env[lu] = np.int64(total_rows)
      for (_mfn, fold), val in zip(compiled_folds, res_st, strict=True):
        scalar_env[fold.result.uid] = val
      for assign_st in scalar_assigns_after[phase_idx]:
        scalar_env[assign_st.var.uid] = _eval_vec_expr(assign_st.value, scalar_env, {}, -1)
      source.rewind()

    # Final pass: stream chunk-local IndexMap(s) with global pass-1 scalars bound
    chunk_results: list[Any] = []

    def _upd_final(_st: None, tbl: Any, _goff: int) -> None:
      n_c = len(tbl)
      if n_c == 0:
        return None
      c_arrs = _extract_chunk_arrays(tbl)
      buf_vals: dict[int, np.ndarray] = dict(c_arrs)
      for m in final_maps:
        local_env = dict(scalar_env)
        idx_u = m.index[0].uid
        for b in m.body:
          if isinstance(b, ir.Assign):
            local_env[b.var.uid] = _eval_vec_expr(b.value, local_env, buf_vals, idx_u)
          elif isinstance(b, ir.Store) and isinstance(b.buf, ir.Var):
            from ..transforms.memory_budget import _np_dtype_for

            val_v = _eval_vec_expr(b.value, local_env, buf_vals, idx_u)
            dt = _np_dtype_for(b.buf.type.elt)
            arr_out = np.broadcast_to(np.asarray(val_v, dtype=dt), (n_c,)).copy()
            buf_vals[b.buf.uid] = arr_out
      outs = [buf_vals[r.buf.uid] for r in ir_fn.results if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var)]
      chunk_results.append(outs[0] if len(outs) == 1 else tuple(outs))
      return None

    engine.run_streaming_3stage(
      source,
      init_state=lambda: None,
      update_chunk=_upd_final,
      stage_h2d=stage_h2d,
      is_gpu=is_gpu,
    )
    if not chunk_results:
      return None
    if isinstance(chunk_results[0], tuple):
      return tuple(np.concatenate([c[i] for c in chunk_results], axis=0) for i in range(len(chunk_results[0])))
    return np.concatenate(chunk_results, axis=0)
  except Exception:  # noqa: BLE001
    try:
      source.rewind()
    except Exception:  # noqa: BLE001
      pass
    return None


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
