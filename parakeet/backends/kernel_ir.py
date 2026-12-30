"""Unified typed structured GPU KernelIR (#761).

Models GPU kernels at the tile, subgroup, warpgroup, cluster, and persistent-grid
levels, parameterized strictly by :class:`~parakeet.target.TargetProfile`,
:class:`~parakeet.backends.gpu_layout.StageLayout`,
:class:`~parakeet.backends.gpu_layout.SwizzleSpec`, and declarative hardware
``Atom`` contracts — with zero hardcoded scalar operator allowlists.

All CUDA C++, C++17 ``PARAKEET_CUDA_SIMULATE=1``, Direct PTX (#763), and Metal
emitters consume verified :class:`KernelFn` trees produced by backend lowering
passes and checked in ``O(nodes)`` by :mod:`parakeet.backends.kernel_verify`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from ..ndtypes import ScalarType
from ..syntax import ir
from ..target import TargetProfile
from .gpu_layout import LoadAtom, MmaAtom, StageLayout, StoreAtom, SwizzleSpec

# ---------------------------------------------------------------------------
# Execution Scopes, Memory Ordering, and Hardware Enumerations
# ---------------------------------------------------------------------------


class IssueScope(StrEnum):
  """First-class GPU execution / instruction-issue scope."""

  LANE = "lane"
  ELECTED_LEADER = "elected_leader"  # elect.sync single-thread async tcgen05/TMA issue (SM100a+)
  SUBGROUP = "subgroup"  # 32-lane CUDA warp / Metal simdgroup / 64-lane CDNA wavefront
  WARPGROUP = "warpgroup"  # 128-thread Hopper wgmma warpgroup
  CTA = "cta"  # full threadblock / workgroup
  CTA_PAIR_2SM = "cta_pair_2sm"  # Blackwell 2-CTA cooperative execution (cta_group::2)


MemScope = Literal["cta", "cluster", "gpu", "sys"]
MemOrder = Literal["relaxed", "acquire", "release", "acq_rel"]
SwizzleAtom = Literal["NONE", "32B", "64B", "128B", "128B_ATOM_32B", "128B_ATOM_64B"]
L2Promote = Literal["none", "64B", "128B", "256B"]
CacheEviction = Literal["evict_normal", "evict_first", "evict_last"]
Tf32Rounding = Literal["rtne", "rtz"]
RingSyncKind = Literal["bar_sync", "cp_async", "mbarrier_tma"]
SplitKMode = Literal["none", "workspace", "atomic"]


# ---------------------------------------------------------------------------
# Typed Kernel Parameters & 1-to-1 LaunchContract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KernelParam:
  """Base class for typed GPU kernel ABI parameters."""

  name: str


@dataclass(frozen=True)
class ScalarArg(KernelParam):
  """Scalar kernel argument (int/float/bool/extent)."""

  scalar_type: ScalarType
  var: ir.Var | None = None
  is_runtime_extent: bool = False


@dataclass(frozen=True)
class BufferArg(KernelParam):
  """Typed global device buffer pointer argument (``<name>_d`` in CUDA C++)."""

  elt_type: ScalarType
  var: ir.Var | None = None
  written: bool = False
  restrict: bool = False
  const: bool = False
  align_bytes: int = 0
  is_packed_bitmap: bool = False
  c_param_name: str = ""  # defaults to f"{name}_d" when empty

  @property
  def emitted_name(self) -> str:
    return self.c_param_name if self.c_param_name else f"{self.name}_d"


@dataclass(frozen=True)
class TensorMapArg(KernelParam):
  """By-value 128-byte ``CUtensorMap`` TMA descriptor argument."""

  buf_name: str
  elem_type: ScalarType
  box_shape: tuple[int, ...] = ()
  swizzle: SwizzleAtom = "128B"
  l2_promote: L2Promote = "none"
  is_store: bool = False


@dataclass(frozen=True)
class WorkQueueArg(KernelParam):
  """Global atomic tile/work-queue counter pointer for persistent schedulers."""

  counter_bits: int = 32
  wraparound_guarded: bool = True


@dataclass(frozen=True)
class EpochBarrierArg(KernelParam):
  """Persistent grid epoch-barrier counter pair (arrive counter + generation)."""

  arrive_ctr_name: str = "parakeet_arrive_ctr"
  epoch_gen_name: str = "parakeet_epoch_gen"
  dual_bank: bool = True


@dataclass(frozen=True)
class PageCounterArg(KernelParam):
  """Fine-grained task-DAG page readiness counter array."""

  num_pages: int = 1
  scope: MemScope = "gpu"


@dataclass(frozen=True)
class ErrorFlagArg(KernelParam):
  """Parakeet runtime check failure flag and diagnostic payload pointers."""

  flag_name: str = "parakeet_flag"
  info_name: str = "parakeet_info"


@dataclass(frozen=True)
class LaunchContract:
  """Launch geometry, resource, and ABI contract derived 1-to-1 from :attr:`KernelFn.params`.

  Deriving ``param_names`` and ``tma_param_names`` directly from ``KernelFn.params``
  makes missing TMA ``CUtensorMap`` arguments or Split-K stride mismatches
  statically catchable before emitting any backend code.
  """

  threads_per_block: int = 256
  min_blocks_per_sm: int = 0
  cluster_shape: tuple[int, int, int] = (1, 1, 1)
  cta_group: int = 1
  static_smem_bytes: int = 0
  dynamic_smem_bytes: int = 0
  max_dynamic_smem_bytes: int = 0
  optin_smem_required: bool = False
  tmem_columns: int = 0
  max_regs_per_thread: int = 0
  split_k_mode: SplitKMode = "none"
  tiled_sk: int = 1
  atom_sk: int = 1
  persistent_grid_ctas: int = 0
  has_runtime_separate_fallback: bool = False
  param_names: tuple[str, ...] = ()
  tma_param_names: tuple[str, ...] = ()
  grid_shape_meta: tuple[tuple[str, object], ...] = ()
  extra_meta: dict[str, object] = field(default_factory=dict)

  @property
  def cluster_size(self) -> int:
    cm, cn, ck = self.cluster_shape
    return cm * cn * ck

  @property
  def total_smem_bytes(self) -> int:
    return self.static_smem_bytes + self.dynamic_smem_bytes

  @classmethod
  def from_params(
    cls,
    params: Sequence[KernelParam],
    *,
    threads_per_block: int = 256,
    min_blocks_per_sm: int = 0,
    cluster_shape: tuple[int, int, int] = (1, 1, 1),
    cta_group: int = 1,
    static_smem_bytes: int = 0,
    dynamic_smem_bytes: int = 0,
    max_dynamic_smem_bytes: int = 0,
    optin_smem_required: bool | None = None,
    tmem_columns: int = 0,
    max_regs_per_thread: int = 0,
    split_k_mode: SplitKMode = "none",
    tiled_sk: int = 1,
    atom_sk: int = 1,
    persistent_grid_ctas: int = 0,
    has_runtime_separate_fallback: bool = False,
    grid_shape_meta: tuple[tuple[str, object], ...] = (),
    extra_meta: dict[str, object] | None = None,
  ) -> LaunchContract:
    """Derive a 1-to-1 :class:`LaunchContract` from typed kernel parameters."""
    needs_optin = (dynamic_smem_bytes > 48 * 1024) if optin_smem_required is None else bool(optin_smem_required)
    max_dyn = max(max_dynamic_smem_bytes, dynamic_smem_bytes) if needs_optin else max_dynamic_smem_bytes
    return cls(
      threads_per_block=threads_per_block,
      min_blocks_per_sm=min_blocks_per_sm,
      cluster_shape=cluster_shape,
      cta_group=cta_group,
      static_smem_bytes=static_smem_bytes,
      dynamic_smem_bytes=dynamic_smem_bytes,
      max_dynamic_smem_bytes=max_dyn,
      optin_smem_required=needs_optin,
      tmem_columns=tmem_columns,
      max_regs_per_thread=max_regs_per_thread,
      split_k_mode=split_k_mode,
      tiled_sk=tiled_sk,
      atom_sk=atom_sk,
      persistent_grid_ctas=persistent_grid_ctas,
      has_runtime_separate_fallback=has_runtime_separate_fallback,
      param_names=tuple(p.name for p in params),
      tma_param_names=tuple(p.name for p in params if isinstance(p, TensorMapArg)),
      grid_shape_meta=grid_shape_meta,
      extra_meta=dict(extra_meta) if extra_meta else {},
    )


# ---------------------------------------------------------------------------
# Shared Memory, Mbarrier, TMEM, Cluster/DSMEM & Warp-Specialization Nodes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SharedStage:
  """Shared-memory stage buffer declaration with layout, swizzle, and cache hints."""

  name: str
  layout: StageLayout | None = None
  stages: int = 1
  elt_type: ScalarType | None = None
  count_expr: ir.Expr | None = None
  swizzle_atom: SwizzleAtom = "NONE"
  swizzle_spec: SwizzleSpec | None = None
  l2_promote: L2Promote = "none"
  eviction: CacheEviction = "evict_normal"
  zero_init: bool = False
  align_bytes: int = 16
  dynamic: bool = True
  byte_budget: int = 0

  @property
  def static_bytes(self) -> int:
    if self.layout is not None:
      return self.layout.stage_bytes * max(1, self.stages)
    if self.byte_budget > 0:
      return self.byte_budget
    return 0


@dataclass(frozen=True)
class MbarrierChannel:
  """Typed producer-consumer mbarrier phase channel connecting warp roles or pipeline stages."""

  name: str
  producer_role: str = "producer"
  consumer_role: str = "consumer"
  stages: int = 2
  expected_tx_bytes: int = 0
  scope: MemScope = "cta"
  arrive_count: int = 1


@dataclass(frozen=True)
class TmemSlice:
  """Typed column slice within a Blackwell SM100+ Tensor Memory allocation."""

  alloc_name: str
  col_off: int
  width: int
  stage_expr: str | int = 0


@dataclass(frozen=True)
class CtaGroup:
  """Declarative Blackwell cooperative CTA-group contract (1-CTA or 2-CTA pair)."""

  size: int = 1


@dataclass(frozen=True)
class DsmemRef:
  """Distributed Shared Memory (DSMEM) reference to a peer CTA's stage buffer."""

  smem_name: str
  peer_rank_expr: str
  stage_expr: str = "0"


@dataclass(frozen=True)
class ResidentScratch:
  """Inter-stage SMEM or register-resident scratch handoff inside a persistent megakernel."""

  name: str
  elt_type: ScalarType
  count: int
  space: Literal["smem", "register"] = "smem"
  l2_pin_hint: bool = False

  @property
  def byte_size(self) -> int:
    return max(0, self.count) * max(1, self.elt_type.bits // 8)


@dataclass(frozen=True)
class L2PinHint:
  """Advisory L2 cache persistence hint for resident megakernel buffers."""

  buf_name: str
  bytes_hint: int
  persistence: float = 1.0


# ---------------------------------------------------------------------------
# Structured Kernel Statements
# ---------------------------------------------------------------------------


class KernelStmt:
  """Base class for all structured statements in :class:`KernelFn`."""


@dataclass(frozen=True)
class IRStmtBlock(KernelStmt):
  """Embedded Parakeet scalar/buffer :mod:`parakeet.syntax.ir` statements."""

  stmts: tuple[ir.Stmt, ...]


@dataclass(frozen=True)
class ScalarDecl(KernelStmt):
  """Local scalar variable declaration inside a kernel body."""

  var: ir.Var | str
  init_expr: ir.Expr | None = None
  const: bool = False
  raw_c_init: str | None = None
  scalar_type: ScalarType | None = None


@dataclass(frozen=True)
class SmemSliceDecl(KernelStmt):
  """Dynamic shared-memory slice carved from ``parakeet_smem_ptr`` with optional zero-init."""

  buf: ir.Var
  count_expr: ir.Expr
  zero_init: bool = False
  align_bytes: int = 8


@dataclass(frozen=True)
class SyncThreads(KernelStmt):
  """Intra-CTA or intra-cluster barrier synchronization."""

  scope: IssueScope = IssueScope.CTA


@dataclass(frozen=True)
class ReturnGuard(KernelStmt):
  """Early kernel exit guard (``if (<cond>) return;``)."""

  cond_expr: str | ir.Expr


@dataclass(frozen=True)
class ScopeGuard(KernelStmt):
  """Predicated execution block restricted to an :class:`IssueScope`."""

  scope: IssueScope
  body: tuple[KernelStmt, ...]
  lane_id: int = 0
  pred_expr: str | ir.Expr | None = None


@dataclass(frozen=True)
class BlockScope(KernelStmt):
  """Lexical ``{ ... }`` block scoping local temporaries."""

  body: tuple[KernelStmt, ...]


@dataclass(frozen=True)
class IfBranch(KernelStmt):
  """Structured conditional branch."""

  cond: ir.Expr | str
  then_body: tuple[KernelStmt, ...]
  else_body: tuple[KernelStmt, ...] = ()
  uniform: bool = False


@dataclass(frozen=True)
class ForLoop(KernelStmt):
  """Structured counted loop with optional unroll pragma and loop-local declarations."""

  var: ir.Var | str
  start: ir.Expr | str
  stop: ir.Expr | str
  step: ir.Expr | str = "1"
  body: tuple[KernelStmt, ...] = ()
  var_type: ScalarType | None = None
  unroll: int | bool | None = None
  inclusive: bool = False
  declare_var: bool = False
  local_decls: tuple[ir.Var, ...] = ()


@dataclass(frozen=True)
class WhileLoop(KernelStmt):
  """Structured unbounded loop (terminated by ``ir.Break`` inside ``body``)."""

  body: tuple[KernelStmt, ...]


@dataclass(frozen=True)
class GridStrideLoop(KernelStmt):
  """Thread-level or subgroup-level (warp-striped) grid-stride loop."""

  kind: Literal["flat", "chunk"]
  iv: ir.Var
  total_expr: str | ir.Expr
  body: tuple[KernelStmt, ...]
  row_var: ir.Var | None = None
  width_expr: ir.Expr | None = None
  warp_level: bool = False
  subgroup_size: int = 32


@dataclass(frozen=True)
class CoopIndexMap(KernelStmt):
  """CTA-cooperative 1-D or N-D parallel ``IndexMap`` strided across all block threads."""

  shape: tuple[ir.Expr, ...]
  index_vars: tuple[ir.Var, ...]
  body: tuple[ir.Stmt, ...]
  declared_uids: frozenset[int] = frozenset()


@dataclass(frozen=True)
class AntiDiagonalWavefront(KernelStmt):
  """3-row rolling SMEM ring anti-diagonal wavefront loop for 2-D DP recurrences."""

  wavefront_id: int
  i_var: ir.Var
  i_start: ir.Expr
  i_stop: ir.Expr
  j_var: ir.Var
  j_start: ir.Expr
  j_stop: ir.Expr
  curr_buf: ir.Var
  prev_buf: ir.Var
  row_count_expr: ir.Expr
  prefix_stmts: tuple[ir.Stmt, ...]
  left_val: ir.Expr | None
  jbody: tuple[ir.Stmt, ...]
  load_kinds: dict[int, str]
  store_stmt_id: int


# ---- TMEM lifecycle statements (Blackwell SM100a+) -------------------------


@dataclass(frozen=True)
class TmemAlloc(KernelStmt):
  """Allocate Blackwell Tensor Memory columns (must be balanced by :class:`TmemDealloc`)."""

  alloc_name: str
  cols: int
  acc_stages: int = 1
  cta_group: int = 1
  scale_factor_cols: int = 0


@dataclass(frozen=True)
class TmemLoad(KernelStmt):
  """Load accumulator registers from a :class:`TmemSlice`."""

  dst_regs: str
  tmem_slice: TmemSlice
  shape: str = "32x32b"
  num_vecs: int = 1


@dataclass(frozen=True)
class TmemStore(KernelStmt):
  """Store register values into a :class:`TmemSlice`."""

  tmem_slice: TmemSlice
  src_regs: str
  shape: str = "32x32b"
  num_vecs: int = 1


@dataclass(frozen=True)
class TmemCopy(KernelStmt):
  """Copy SMEM-to-TMEM (e.g. MXFP8/NVFP4 scale factors or staging tiles)."""

  tmem_slice: TmemSlice
  src_smem: str
  direction: Literal["s2t"] = "s2t"
  cta_group: int = 1


@dataclass(frozen=True)
class TmemDealloc(KernelStmt):
  """Mandatory TMEM release on every control-flow exit path."""

  alloc_name: str
  cta_group: int = 1


# ---- TMA, Mbarrier, Cluster Peer, Warp Specialization & CLC ---------------


@dataclass(frozen=True)
class TmaLoad(KernelStmt):
  """Asynchronous bulk tensor global-to-shared TMA copy."""

  tmap_param: str
  dst_smem: str
  stage_expr: str
  coords: tuple[str, ...]
  mbar_name: str
  tx_bytes: int
  multicast_mask: int = 0
  eviction: CacheEviction = "evict_normal"
  l2_promote: L2Promote = "none"
  issue_scope: IssueScope = IssueScope.ELECTED_LEADER


@dataclass(frozen=True)
class TmaPrefetch(KernelStmt):
  """Advisory L2 TMA prefetch of an upcoming tile."""

  tmap_param: str
  coords: tuple[str, ...]
  l2_promote: L2Promote = "128B"
  issue_scope: IssueScope = IssueScope.ELECTED_LEADER


@dataclass(frozen=True)
class TmaStore(KernelStmt):
  """Asynchronous bulk tensor shared-to-global TMA store."""

  tmap_param: str
  src_smem: str
  coords: tuple[str, ...]
  eviction: CacheEviction = "evict_normal"
  issue_scope: IssueScope = IssueScope.ELECTED_LEADER


@dataclass(frozen=True)
class TmaReduce(KernelStmt):
  """Asynchronous bulk tensor shared-to-global TMA reduction."""

  tmap_param: str
  src_smem: str
  coords: tuple[str, ...]
  reduce_op: str = "add"
  issue_scope: IssueScope = IssueScope.ELECTED_LEADER


@dataclass(frozen=True)
class ClusterPeerOp(KernelStmt):
  """Cluster-scope DSMEM or peer-CTA synchronization operation."""

  kind: Literal["tma_multicast", "mbarrier_arrive_peer", "cluster_sync", "dsmem_load", "dsmem_store"]
  peer_rank_expr: str = "0"
  mbar_name: str = ""
  dsmem_ref: DsmemRef | None = None
  cta_mask: int = 0
  scope: MemScope = "cluster"


@dataclass(frozen=True)
class MbarrierArrive(KernelStmt):
  """Mbarrier arrival with optional expected transaction byte count or cp.async tracking."""

  mbar_name: str
  stage_expr: str = "0"
  tx_bytes: int = 0
  scope: MemScope = "cta"
  is_cp_async: bool = False
  noinc: bool = False
  peer_rank_expr: str | None = None


@dataclass(frozen=True)
class MbarrierWait(KernelStmt):
  """Phase-parity wait on a typed mbarrier slot."""

  mbar_name: str
  stage_expr: str = "0"
  phase_expr: str = "0u"
  expected_tx_bytes: int = 0
  scope: MemScope = "cta"


@dataclass(frozen=True)
class WarpRole:
  """One specialized warp role inside a :class:`WarpSpecialize` region."""

  name: str
  warp_range: tuple[int, int]  # half-open [start_warp, end_warp)
  reg_budget: int
  body: tuple[KernelStmt, ...] = ()
  issue_scope: IssueScope = IssueScope.SUBGROUP

  @property
  def num_warps(self) -> int:
    return max(0, self.warp_range[1] - self.warp_range[0])


@dataclass(frozen=True)
class WarpSpecialize(KernelStmt):
  """Multi-role warp-specialized region with independent register budgets and mbarrier channels."""

  roles: tuple[WarpRole, ...]
  channels: tuple[MbarrierChannel, ...] = ()
  uniform_fallback: tuple[KernelStmt, ...] = ()


@dataclass(frozen=True)
class ClcTryCancel(KernelStmt):
  """Blackwell SM100 Cluster Launch Control asynchronous work-stealing request."""

  stage_expr: str
  mbar_name: str
  multicast_all: bool = True
  clc_stages: int = 2


@dataclass(frozen=True)
class ClcQueryCancel(KernelStmt):
  """Query completed CLC cancellation response for next CTA tile coordinates."""

  stage_expr: str
  out_valid_var: str
  out_cta_m_var: str
  out_cta_n_var: str


# ---- Async Copy, Ring Pipeline, TileContract & Packed-Null Unpacking -------


@dataclass(frozen=True)
class CpAsyncCopy(KernelStmt):
  """Single ``cp.async`` global-to-shared async copy instruction."""

  dst_smem: str
  src_global: str
  nbytes: int = 16
  pred_expr: str | None = None
  eviction: CacheEviction = "evict_normal"


@dataclass(frozen=True)
class CpAsyncCommit(KernelStmt):
  """``cp.async.commit_group`` barrier (must be dominated by a non-empty copy)."""

  non_empty_proven: bool = True


@dataclass(frozen=True)
class CpAsyncWait(KernelStmt):
  """``cp.async.wait_group <wait_group>`` synchronization."""

  wait_group: int = 0


@dataclass(frozen=True)
class RingPipeline(KernelStmt):
  """Multi-stage circular-buffer pipeline degrading TMA -> cp.async -> bar_sync."""

  stages: int
  sync: RingSyncKind
  bk: int
  k_start: str | ir.Expr
  k_end: str | ir.Expr
  load_body: tuple[KernelStmt, ...] = ()
  compute_body: tuple[KernelStmt, ...] = ()
  threads: int = 256
  drain_tail: bool = True
  short_k_guarded: bool = True
  split_k_guarded: bool = True
  mbar_channel: str | None = None


@dataclass(frozen=True)
class TileContract(KernelStmt):
  """Declarative matrix/monoidal tile contract with arbitrary user prologue/combiner/epilogue IR."""

  atom_kind: Literal["simt", "simdgroup_mma", "mma_sync", "wgmma", "tcgen05"]
  mma_atom: MmaAtom | None = None
  load_atom: LoadAtom | None = None
  store_atom: StoreAtom | None = None
  prologue_ir: tuple[ir.Stmt, ...] = ()
  combiner_ir: tuple[ir.Stmt, ...] = ()
  epilogue_ir: tuple[ir.Stmt, ...] = ()
  tf32_rounding: Tf32Rounding = "rtne"
  allow_tf32_rtz: bool = False
  odd_tail_guarded: bool = True
  zero_trip_guarded: bool = True
  vec_width: int = 1
  packed_null_buf: str | None = None
  body: tuple[KernelStmt, ...] = ()


@dataclass(frozen=True)
class PackedNullUnpack(KernelStmt):
  """Unpack a 1-bit Arrow validity bitmask element in registers inside a GPU kernel."""

  bitmap_buf: str
  index_expr: str | ir.Expr
  out_valid_var: str
  bit_offset_expr: str | ir.Expr = "0"


# ---- General User-Combiner Collectives -------------------------------------


class CollectiveOp(KernelStmt):
  """Base class for collective primitives parameterized by general user combiner IR."""


@dataclass(frozen=True)
class WarpReduce(CollectiveOp):
  """Subgroup butterfly reduction for arbitrary associative/commutative user combiners."""

  acc_vars: tuple[ir.Var, ...]
  peer_vars: tuple[ir.Var, ...]
  combiner_exprs: tuple[ir.Expr, ...]
  combiner_stmts: tuple[ir.Stmt, ...] = ()
  broadcast_lane0: bool = True
  subgroup_size: int = 32


@dataclass(frozen=True)
class BlockReduce(CollectiveOp):
  """CTA-wide reduction parameterized by arbitrary user combiner IR."""

  acc_vars: tuple[ir.Var, ...]
  peer_vars: tuple[ir.Var, ...]
  combiner_exprs: tuple[ir.Expr, ...]
  combiner_stmts: tuple[ir.Stmt, ...] = ()
  smem_name: str = ""
  threads: int = 256


@dataclass(frozen=True)
class WarpBallotCompact(CollectiveOp):
  """Subgroup ballot prefix-count compaction primitive for ``BlockFilter``/``Expand``."""

  pred_expr: str | ir.Expr
  out_lane_offset: str
  out_warp_count: str
  subgroup_size: int = 32


@dataclass(frozen=True)
class ChainedScan(CollectiveOp):
  """Decoupled look-back chained prefix scan for arbitrary associative user combiners."""

  acc_vars: tuple[ir.Var, ...]
  peer_vars: tuple[ir.Var, ...]
  combiner_exprs: tuple[ir.Expr, ...]
  combiner_stmts: tuple[ir.Stmt, ...] = ()
  state_buf: str = ""
  flag_buf: str = ""
  inclusive: bool = True


@dataclass(frozen=True)
class PrivatizedScatter(CollectiveOp):
  """SMEM-privatized or CAS/ordered scatter-reduce for arbitrary user combiners."""

  index_expr: ir.Expr
  value_exprs: tuple[ir.Expr, ...]
  dst_bufs: tuple[ir.Var, ...]
  combiner_exprs: tuple[ir.Expr, ...]
  combiner_stmts: tuple[ir.Stmt, ...] = ()
  strategy: Literal["privatized_merge", "cas", "ordered"] = "privatized_merge"
  smem_name: str = ""


@dataclass(frozen=True)
class SharedArrayDecl(KernelStmt):
  """Static CTA ``__shared__`` array or scalar declaration."""

  name: str
  elt_type: ScalarType
  count: int | None = None
  align_bytes: int = 0

  @property
  def byte_size(self) -> int:
    elt_b = max(1, self.elt_type.bits // 8)
    return elt_b * (self.count if self.count is not None else 1)


@dataclass(frozen=True)
class LocalArrayDecl(KernelStmt):
  """Per-thread register-resident small fixed-size local array."""

  name: str
  elt_type: ScalarType
  count: int


@dataclass(frozen=True)
class AssignStmt(KernelStmt):
  """Typed scalar/expression declaration or assignment."""

  lhs: str
  rhs: str | ir.Expr
  decl_type: ScalarType | str | None = None
  const: bool = False


@dataclass(frozen=True)
class BuiltinThreadIds(KernelStmt):
  """Portable CTA/block, thread, subgroup/warp, and lane index bindings."""

  need_blk: bool = False
  need_tid: bool = False
  need_wid: bool = False
  need_lane: bool = False
  lane_unsigned: bool = False
  tid_name: str = "parakeet_tid"
  wid_name: str = "parakeet_warp"
  lane_name: str = "parakeet_lane"
  blk_name: str = "parakeet_blk"


@dataclass(frozen=True)
class LocalDeclsForIR(KernelStmt):
  """Declare local scalar variables defined by ``stmts`` not in ``declared_uids``."""

  stmts: tuple[ir.Stmt, ...]
  declared_uids: frozenset[int] = frozenset()


@dataclass(frozen=True)
class UnravelCoordsStmt(KernelStmt):
  """Unravel a linear flat index variable into N-D row-major coordinate variables."""

  flat_var: str
  index_vars: tuple[ir.Var, ...]
  shape: tuple[ir.Expr, ...]
  use_floordiv: bool = False


@dataclass(frozen=True)
class AtomicStoreStmt(KernelStmt):
  """Typed atomic store (native hardware atomic or lock-free CAS for arbitrary ``ir.Fold``)."""

  store: ir.Store
  value_expr: str | ir.Expr | None = None


@dataclass(frozen=True)
class FoldCombineStmt(KernelStmt):
  """Combine ``rhs_vars`` into ``acc_vars`` via arbitrary ``ir.Fold``+``Carry`` monoid IR."""

  fold: ir.Fold
  info: object
  acc_vars: tuple[ir.Var, ...]
  rhs_vars: tuple[ir.Var, ...]
  index_tiebreak: bool = False
  unit_rhs: bool = False


@dataclass(frozen=True)
class CheckGuardBlock(KernelStmt):
  """Deadlock-free ``ir.Check`` redirect block guaranteeing uniform CTA synchronization."""

  fail_label: str
  fail_flag_var: str
  blk_fail_smem: str
  body: tuple[KernelStmt, ...]
  atomic_blk_fail: bool = True
  break_on_fail: bool = False
  wrap_block: bool = False
  post_stmts: tuple[KernelStmt, ...] = ()


@dataclass(frozen=True)
class FailCheckStmt(KernelStmt):
  """Emit a guarded runtime error failure (e.g. empty reduction or check-with-break)."""

  err: ir.ErrorInfo
  args: tuple[ir.Expr, ...] = ()
  cond_expr: ir.Expr | str | None = None
  guard_expr: str | None = None
  extra_on_fail: str = ""
  do_return: bool = True


@dataclass(frozen=True)
class WarpShuffleReduce(CollectiveOp):
  """Portable subgroup shuffle-down tree reduction for multi-fold ``Fold``+``Carry`` state."""

  folds: tuple[ir.Fold, ...]
  infos: tuple[object, ...]
  acc_vars: tuple[tuple[ir.Var, ...], ...]
  has_var: str | None = None
  ordered: bool = False
  subgroup_size: int = 32
  offsets: tuple[int, ...] = ()
  limit: int = 32
  index_tiebreak: bool = False
  pair_masked: bool = False
  tag: str = "w"
  stage_idx: int = 0


@dataclass(frozen=True)
class WarpShuffleBroadcast(CollectiveOp):
  """Broadcast scalar variables from ``src_lane`` across the subgroup."""

  vars: tuple[ir.Var, ...]
  src_lane: int = 0


@dataclass(frozen=True)
class WarpInclusiveScan(CollectiveOp):
  """Order-preserving intra-subgroup inclusive scan via ``shfl_up`` with optional exclusive output."""

  acc_names: tuple[str, ...]
  valid_var: str
  field_types: tuple[ScalarType, ...]
  fold: ir.Fold
  info: object
  width: int = 32
  out_excl_prefix: str = "parakeet_tw_excl"
  out_has_excl: str = "parakeet_tw_has_excl"
  scratch_acc: tuple[ir.Var, ...] = ()
  scratch_rhs: tuple[ir.Var, ...] = ()
  tag: str = "w"


@dataclass(frozen=True)
class DecoupledLookbackStep(CollectiveOp):
  """Single-pass CTA decoupled look-back prefix synchronization step for :class:`ChainedScan`."""

  fold: ir.Fold
  info: object
  field_types: tuple[ScalarType, ...]
  status_buf: str
  agg_bufs: tuple[str, ...]
  pfx_bufs: tuple[str, ...]
  blk_agg_names: tuple[str, ...]
  sh_excl_names: tuple[str, ...]
  sh_has_excl_name: str
  seeded: bool = False
  init_exprs: tuple[ir.Expr, ...] = ()
  scratch_acc: tuple[ir.Var, ...] = ()
  scratch_rhs: tuple[ir.Var, ...] = ()


@dataclass(frozen=True)
class WarpBallotStep(CollectiveOp):
  """Warp-ballot + popcount + warp-0 prefix compaction step for ``BlockFilter``."""

  keep_var: str
  out_loff_var: str
  sh_wcnt_name: str
  step_tot_name: str
  num_warps: int


@dataclass(frozen=True)
class SmemPtrCast(KernelStmt):
  """Carve an aligned typed pointer from a static ``unsigned long long`` SMEM backing array."""

  buf: ir.Var
  raw_buf_name: str
  offset_var: str
  count_var: str
  align_bytes: int = 8


@dataclass(frozen=True)
class FloatBitNeIf(KernelStmt):
  """Bit-exact float inequality guard (safe for NaNs/-0.0) around ``body``."""

  val_var: ir.Var
  id_var: ir.Var
  tag: str
  body: tuple[KernelStmt, ...]


# ---- Persistent Megakernel Nodes (#752 Phase 2-3) --------------------------


@dataclass(frozen=True)
class EpochBarrier(KernelStmt):
  """Monotonically epoch-tagged sense-reversing persistent grid barrier."""

  barrier_param: str
  n_ctas_expr: str
  local_epoch_var: str = "parakeet_local_epoch"
  dual_bank: bool = True
  scope: MemScope = "gpu"


@dataclass(frozen=True)
class MegakernelStage(KernelStmt):
  """Bulk-synchronous persistent megakernel stage followed by optional :class:`EpochBarrier`."""

  stage_id: int
  name: str
  body: tuple[KernelStmt, ...]
  barrier_after: EpochBarrier | None = None


@dataclass(frozen=True)
class PageCounterBarrier(KernelStmt):
  """Fine-grained task-DAG page readiness signal or wait with explicit scope/ordering."""

  op: Literal["signal", "wait"]
  counter_param: str
  page_id: int
  expected_val: int | str = 1
  scope: MemScope = "gpu"
  order: MemOrder = "acq_rel"
  task_id: str = ""


@dataclass(frozen=True)
class MegakernelTask:
  """One fine-grained task entry inside a :class:`MegakernelTaskTape`."""

  task_id: str
  wait_deps: tuple[PageCounterBarrier, ...] = ()
  body: tuple[KernelStmt, ...] = ()
  signal_deps: tuple[PageCounterBarrier, ...] = ()


@dataclass(frozen=True)
class MegakernelTaskTape(KernelStmt):
  """Persistent 1-CTA-per-SM task-DAG execution tape with page counters and scratch handoff."""

  tasks: tuple[MegakernelTask, ...]
  resident_ctas: int = 1
  scratch: tuple[ResidentScratch, ...] = ()
  l2_pins: tuple[L2PinHint, ...] = ()
  iterative_iters_expr: str | None = None


# ---------------------------------------------------------------------------
# Top-Level Kernel Function & Structural Traversal
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KernelFn:
  """Top-level typed GPU kernel function verified prior to backend code emission."""

  name: str
  params: tuple[KernelParam, ...]
  body: tuple[KernelStmt, ...]
  launch_contract: LaunchContract
  target: TargetProfile | None = None
  shared_stages: tuple[SharedStage, ...] = ()
  mbarrier_channels: tuple[MbarrierChannel, ...] = ()
  l2_pins: tuple[L2PinHint, ...] = ()
  fallback_variant: KernelFn | None = None
  local_decls: tuple[ScalarDecl, ...] = ()
  stack_bufs: tuple[tuple[ir.Var, int], ...] = ()
  zero_trip_guarded: bool = True
  uses_dynamic_smem: bool = False
  use_launch_bounds: bool = True


def child_stmt_blocks(stmt: KernelStmt) -> tuple[tuple[KernelStmt, ...], ...]:
  """Return all nested child statement sequences owned by ``stmt``."""
  if isinstance(
    stmt,
    (ScopeGuard, BlockScope, WhileLoop, ForLoop, GridStrideLoop, FloatBitNeIf),
  ):
    return (stmt.body,)
  if isinstance(stmt, MegakernelStage):
    return (stmt.body, (stmt.barrier_after,)) if stmt.barrier_after is not None else (stmt.body,)
  if isinstance(stmt, CheckGuardBlock):
    return (stmt.body, stmt.post_stmts) if stmt.post_stmts else (stmt.body,)
  if isinstance(stmt, IfBranch):
    return (stmt.then_body, stmt.else_body) if stmt.else_body else (stmt.then_body,)
  if isinstance(stmt, RingPipeline):
    return (stmt.load_body, stmt.compute_body)
  if isinstance(stmt, TileContract):
    return (stmt.body,) if stmt.body else ()
  if isinstance(stmt, WarpSpecialize):
    blocks = [role.body for role in stmt.roles]
    if stmt.uniform_fallback:
      blocks.append(stmt.uniform_fallback)
    return tuple(blocks)
  if isinstance(stmt, MegakernelTaskTape):
    blocks = []
    for task in stmt.tasks:
      blocks.append(task.wait_deps)
      blocks.append(task.body)
      blocks.append(task.signal_deps)
    return tuple(blocks)
  return ()


def walk_kernel_stmts(stmts: Sequence[KernelStmt]) -> Iterator[KernelStmt]:
  """Pre-order traversal of all :class:`KernelStmt` nodes in ``stmts``."""
  stack: list[KernelStmt] = list(reversed(stmts))
  while stack:
    st = stack.pop()
    yield st
    for blk in reversed(child_stmt_blocks(st)):
      stack.extend(reversed(blk))


__all__ = [
  "AntiDiagonalWavefront",
  "AssignStmt",
  "AtomicStoreStmt",
  "BlockReduce",
  "BlockScope",
  "BufferArg",
  "BuiltinThreadIds",
  "CacheEviction",
  "ChainedScan",
  "CheckGuardBlock",
  "ClcQueryCancel",
  "ClcTryCancel",
  "ClusterPeerOp",
  "CollectiveOp",
  "CoopIndexMap",
  "CpAsyncCommit",
  "CpAsyncCopy",
  "CpAsyncWait",
  "CtaGroup",
  "DecoupledLookbackStep",
  "DsmemRef",
  "EpochBarrier",
  "EpochBarrierArg",
  "ErrorFlagArg",
  "FailCheckStmt",
  "FloatBitNeIf",
  "FoldCombineStmt",
  "ForLoop",
  "GridStrideLoop",
  "IRStmtBlock",
  "IfBranch",
  "IssueScope",
  "KernelFn",
  "KernelParam",
  "KernelStmt",
  "L2PinHint",
  "L2Promote",
  "LaunchContract",
  "LocalArrayDecl",
  "LocalDeclsForIR",
  "MbarrierArrive",
  "MbarrierChannel",
  "MbarrierWait",
  "MegakernelStage",
  "MegakernelTask",
  "MegakernelTaskTape",
  "MemOrder",
  "MemScope",
  "PackedNullUnpack",
  "PageCounterArg",
  "PageCounterBarrier",
  "PrivatizedScatter",
  "ResidentScratch",
  "ReturnGuard",
  "RingPipeline",
  "RingSyncKind",
  "ScalarArg",
  "ScalarDecl",
  "ScopeGuard",
  "SharedArrayDecl",
  "SharedStage",
  "SmemPtrCast",
  "SmemSliceDecl",
  "SplitKMode",
  "SwizzleAtom",
  "SyncThreads",
  "TensorMapArg",
  "Tf32Rounding",
  "TileContract",
  "TmaLoad",
  "TmaPrefetch",
  "TmaReduce",
  "TmaStore",
  "TmemAlloc",
  "TmemCopy",
  "TmemDealloc",
  "TmemLoad",
  "TmemSlice",
  "TmemStore",
  "UnravelCoordsStmt",
  "WarpBallotCompact",
  "WarpBallotStep",
  "WarpInclusiveScan",
  "WarpReduce",
  "WarpRole",
  "WarpShuffleBroadcast",
  "WarpShuffleReduce",
  "WarpSpecialize",
  "WhileLoop",
  "WorkQueueArg",
  "child_stmt_blocks",
  "walk_kernel_stmts",
]
