"""Unified verified KernelIR lowering for tiled GPU contractions & matrix units (#761 Step 1C + #751 Phase 2).

Replaces both legacy raw-string emitters ``tiled_gpu.py`` (-5,936 LOC) and
``gpu_modern_mma.py`` (-3,824 LOC) with a single capability-parameterized,
statically verified lowering module covering:

* Generic SIMT multi-stage ``cp.async`` / ``mbarrier`` / TMA block-tiled kernels
  (CUDA ``__shared__`` and Apple Metal ``threadgroup``) for arbitrary user
  prologues, semirings, multi-carry folds, and fused epilogues.
* Apple Silicon ``simdgroup_matrix<float, 8, 8>`` exact FP32 matrix-unit kernels.
* NVIDIA Ampere+/Ada/Hopper/Blackwell ``mma.sync`` (FP16/BF16 ``m16n8k16`` and
  TF32 ``m16n8k8``) kernels with ``ldmatrix``/``stmatrix``, XOR-swizzled SMEM,
  persistent CTAs, Lock-Free Split-K, and lazy multi-variant dispatch.
* Hopper SM90a ``wgmma`` warpgroup-MMA kernels with multi-slab 128B swizzle,
  overlapped ``wgmma.wait_group 1``, Lock-Free Split-K, and hardware RTNE TF32.
* Blackwell SM100a ``tcgen05`` + TMEM kernels with **2-stage TMEM accumulator
  ping-pong** (``acc_stages = 2`` overlapping tile ``i`` epilogue with tile
  ``i + 1`` MMA), 1-SM & 2-SM cooperative ``cta_group::2`` execution, and
  mandatory verified non-cluster ``cta_group=1`` fallbacks.

Every emitted tiled kernel (and every non-cluster fallback) builds a typed
:class:`~parakeet.backends.kernel_ir.KernelFn` verified in ``O(nodes)`` by
:func:`~parakeet.backends.kernel_verify.verify_kernel_ir` prior to return.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace

from ..ndtypes import BFloat16, BufType, Float16, Float32, Int64, ScalarType
from ..syntax import ir
from ..target import (
  BK,
  DEFAULT_SHARED_BUDGET,
  STATIC_CUDA_SHARED_LIMIT,
  PipelineBudget,
  TargetProfile,
  _resolve_async_pipeline_caps,
  choose_pipeline_budget,
  choose_tile_config,
  choose_tmem_tile_tradeoff,
)
from ..transforms.contraction_layout import (
  match_low_precision_stage,
  match_matrix_unit_plan,
  match_matrix_unit_precision,
)
from .cfamily import CFamilyEmitter, Unsupported, defined_vars, expr_types, used_vars
from .cuda_rt import MAX_TMA_OPS
from .device import KernelPlan
from .gpu_layout import (
  MmaAtom,
  StageLayout,
  StoreAtom,
  SwizzleSpec,
  select_load_atom,
  select_mma_atom,
  select_store_atom,
)
from .gpu_pipeline import (
  RingBufferPlan,
  emit_ring_buffer_decls,
  emit_ring_buffer_loop,
  mbarrier_smem_bytes,
)
from .gpu_schedule import (
  choose_l2_swizzle_group,
  choose_tile_scheduler,
  emit_c_clc_persistent_scaffold,
  emit_c_snake_tile_coords,
  emit_c_static_persistent_loop_begin,
  emit_c_static_persistent_loop_end,
)
from .gpu_tma import (
  ClusterPlan,
  TmaStageOperand,
  WarpRolePlan,
  choose_cluster_plan,
  choose_warp_role_plan,
  emit_warp_specialized_tma_pipeline,
  extract_tma_2d_operand_meta,
  stage_supports_tma,
  tma_swizzle_for_bytes,
)
from .kernel_ir import (
  BufferArg,
  CpAsyncCommit,
  CpAsyncCopy,
  ErrorFlagArg,
  KernelFn,
  KernelParam,
  KernelStmt,
  LaunchContract,
  MbarrierChannel,
  ReturnGuard,
  RingPipeline,
  ScalarArg,
  SharedStage,
  SwizzleAtom,
  TensorMapArg,
  TileContract,
  TmaLoad,
  TmemAlloc,
  TmemDealloc,
  TmemLoad,
  TmemSlice,
  WarpRole,
  WarpSpecialize,
)
from .kernel_verify import verify_kernel_ir

BLOCK_THREADS = 256  # 16 x 16 threads per block / threadgroup for general SIMT tiled kernels
MATRIX_UNIT_THREADS = 128  # 4 warps / SIMD-groups (2 x 2) for simdgroup_matrix & wmma kernels
NTX = 16
NTY = 16
PAD = BK + 1  # +1 padding eliminates shared-memory bank conflicts (gcd(17, 32) = 1)

_DESC_SWIZ_TO_TMA = {
  0: "none",
  1: "128B",
  2: "64B",
  3: "32B",
  4: "128B_32B",
}

_TMA_SWIZ_TO_IR: dict[str, SwizzleAtom] = {
  "none": "NONE",
  "NONE": "NONE",
  "32B": "32B",
  "64B": "64B",
  "128B": "128B",
  "128B_32B": "128B_ATOM_32B",
}

# Canonical 64-bit Hopper / Blackwell SMEM Matrix Descriptor Encoding (PTX ISA 8.4 / 8.7)
SMEM_DESC_SWIZZLE_NONE = 0
SMEM_DESC_SWIZZLE_128B = 1
SMEM_DESC_SWIZZLE_64B = 2
SMEM_DESC_SWIZZLE_32B = 3
SMEM_DESC_SWIZZLE_128B_32B = 4

SMEM_DESC_SWIZZLE_MAP: dict[str | int, int] = {
  0: SMEM_DESC_SWIZZLE_NONE,
  1: SMEM_DESC_SWIZZLE_128B,
  2: SMEM_DESC_SWIZZLE_64B,
  3: SMEM_DESC_SWIZZLE_32B,
  4: SMEM_DESC_SWIZZLE_128B_32B,
  "none": SMEM_DESC_SWIZZLE_NONE,
  "NONE": SMEM_DESC_SWIZZLE_NONE,
  "128b": SMEM_DESC_SWIZZLE_128B,
  "128B": SMEM_DESC_SWIZZLE_128B,
  "128b_32b": SMEM_DESC_SWIZZLE_128B_32B,
  "128B_32B": SMEM_DESC_SWIZZLE_128B_32B,
  "64b": SMEM_DESC_SWIZZLE_64B,
  "64B": SMEM_DESC_SWIZZLE_64B,
  "32b": SMEM_DESC_SWIZZLE_32B,
  "32B": SMEM_DESC_SWIZZLE_32B,
}

# Blackwell tcgen05 32-bit instruction descriptor format codes (PTX ISA 8.7)
TCGEN05_DTYPE_F16 = 0
TCGEN05_DTYPE_BF16 = 1
TCGEN05_DTYPE_TF32 = 2
TCGEN05_ACC_F32 = 1

_TCGEN05_DTYPE_CODE: dict[str, int] = {
  "float16": TCGEN05_DTYPE_F16,
  "bfloat16": TCGEN05_DTYPE_BF16,
  "float32": TCGEN05_DTYPE_TF32,
}


# ---------------------------------------------------------------------------
# 1. Unified KernelIR Verification Gate & Shared Metadata Helpers
# ---------------------------------------------------------------------------


def _verify_tiled_kernel_fn(
  plan: ir.SharedTilePlan,
  scalars: list[ir.Var],
  bufs: list[ir.Var],
  written: set[int],
  *,
  atom_kind: str,
  threads: int,
  bm: int,
  bn: int,
  bk: int,
  in_stages: int,
  static_smem_bytes: int,
  dynamic_smem_bytes: int,
  regs_per_thread: int,
  target: TargetProfile | None,
  tiled_meta: dict,
  mma_atom: MmaAtom | None = None,
  smem_align: int = 16,
  cluster_shape: tuple[int, int, int] = (1, 1, 1),
  cta_group: int = 1,
  tmem_alloc_cols: int = 0,
  acc_stages: int = 1,
  use_ws_tma: bool = False,
  tma_ops: tuple[dict, ...] = (),
  ws_roles: WarpRolePlan | None = None,
  ws_stage_tx_bytes: tuple[tuple[str, int, int], ...] = (),  # (tmap_param, tx_bytes, mcast_mask)
  has_cp_async: bool = False,
  vec_width: int = 1,
  fallback_fn: KernelFn | None = None,
) -> KernelFn:
  """Construct and statically verify a typed :class:`KernelFn` for any tiled kernel."""
  params: list[KernelParam] = [
    ScalarArg("parakeet_total", Int64, is_runtime_extent=True),
    ScalarArg("parakeet_csize", Int64, is_runtime_extent=True),
    *(ScalarArg(v.name, v.type, var=v) for v in scalars),
    ErrorFlagArg("parakeet_error", flag_name="parakeet_flag", info_name="parakeet_info"),
    *(BufferArg(v.name, v.type.elt, var=v, written=v.uid in written) for v in bufs),
  ]
  if use_ws_tma:
    for op in tma_ops:
      bvar = bufs[int(op["buf_idx"])]
      params.append(
        TensorMapArg(
          name=str(op["param_name"]),
          buf_name=bvar.name,
          elem_type=bvar.type.elt,
          box_shape=(int(op["box0"]), int(op["box1"])),
          swizzle=_TMA_SWIZ_TO_IR.get(str(op.get("swizzle", "none")), "NONE"),
        )
      )

  params_t = tuple(params)
  eff_threads = ws_roles.total_threads if (use_ws_tma and ws_roles is not None) else threads
  total_smem = static_smem_bytes + dynamic_smem_bytes
  shared_stages = (
    (
      SharedStage(
        name="parakeet_sh_tile",
        stages=max(1, in_stages),
        align_bytes=max(16, smem_align),
        dynamic=dynamic_smem_bytes > 0,
        byte_budget=total_smem,
      ),
    )
    if total_smem > 0
    else ()
  )

  mbar_channels: list[MbarrierChannel] = []
  body: list[KernelStmt] = [ReturnGuard(chk.cond) for chk in plan.pre_checks]

  tmem_total_cols = tmem_alloc_cols * max(1, acc_stages) if tmem_alloc_cols > 0 else 0
  if tmem_alloc_cols > 0:
    body.append(
      TmemAlloc(
        alloc_name="parakeet_tmem",
        cols=tmem_alloc_cols,
        acc_stages=max(1, acc_stages),
        cta_group=cta_group,
      )
    )

  inner_body: list[KernelStmt] = []
  if use_ws_tma and ws_roles is not None and ws_roles.is_specialized:
    is_clustered = (cluster_shape[0] * cluster_shape[1] * cluster_shape[2]) > 1
    tx_total = sum(tx for _, tx, _ in ws_stage_tx_bytes)
    tma_loads = tuple(
      TmaLoad(
        tmap_param=tp,
        dst_smem="parakeet_sh_tile",
        stage_expr="parakeet_prod_stage",
        coords=("c0", "c1"),
        mbar_name="ab_full_mbar",
        tx_bytes=tx,
        multicast_mask=mmask if is_clustered else 0,
      )
      for tp, tx, mmask in ws_stage_tx_bytes
    )
    ab_chan = MbarrierChannel(
      name="ab_full_mbar",
      producer_role="producer",
      consumer_role="compute",
      stages=max(2, in_stages),
      expected_tx_bytes=tx_total,
      scope="cluster" if is_clustered else "cta",
    )
    ws_chans = [ab_chan]
    mbar_channels.append(ab_chan)
    roles: list[WarpRole] = []
    if ws_roles.uses_tmem:
      acc_chan = MbarrierChannel(
        name="parakeet_acc_full_mbar",
        producer_role="compute",
        consumer_role="epilogue",
        stages=max(1, acc_stages),
      )
      ws_chans.append(acc_chan)
      mbar_channels.append(acc_chan)
      roles.append(
        WarpRole(
          name="epilogue",
          warp_range=ws_roles.epilogue_warp_range,
          reg_budget=min(255, max(24, ws_roles.consumer_regs)),
          body=(
            (
              TmemLoad(
                dst_regs="parakeet_tmem_r",
                tmem_slice=TmemSlice("parakeet_tmem", 0, tmem_alloc_cols),
              ),
            )
            if tmem_alloc_cols > 0
            else ()
          ),
        )
      )
      roles.append(
        WarpRole(
          name="producer",
          warp_range=ws_roles.producer_warp_range,
          reg_budget=min(255, max(24, ws_roles.producer_regs)),
          body=tma_loads,
        )
      )
      roles.append(
        WarpRole(
          name="compute",
          warp_range=ws_roles.compute_warp_range,
          reg_budget=min(255, max(24, ws_roles.producer_regs)),
          body=(),
        )
      )
      if ws_roles.scheduler_warps > 0:
        roles.append(
          WarpRole(
            name="scheduler",
            warp_range=ws_roles.scheduler_warp_range,
            reg_budget=min(255, max(24, ws_roles.producer_regs)),
            body=(),
          )
        )
    else:
      roles.append(
        WarpRole(
          name="producer",
          warp_range=ws_roles.producer_warp_range,
          reg_budget=min(255, max(24, ws_roles.producer_regs)),
          body=tma_loads,
        )
      )
      roles.append(
        WarpRole(
          name="compute",
          warp_range=ws_roles.compute_warp_range,
          reg_budget=min(255, max(24, ws_roles.consumer_regs)),
          body=(),
        )
      )
    inner_body.append(WarpSpecialize(roles=tuple(roles), channels=tuple(ws_chans)))
  else:
    ring_sync = "cp_async" if (has_cp_async and in_stages >= 2) else "bar_sync"
    load_stmts: tuple[KernelStmt, ...] = (
      (
        CpAsyncCopy(dst_smem="parakeet_sh_tile", src_global="gmem_tile", nbytes=16),
        CpAsyncCommit(non_empty_proven=True),
      )
      if ring_sync == "cp_async"
      else ()
    )
    inner_body.append(
      RingPipeline(
        stages=max(1, in_stages),
        sync=ring_sync,
        bk=max(1, bk),
        k_start="parakeet_k_start",
        k_end="parakeet_k_end",
        load_body=load_stmts,
        compute_body=(),
        threads=eff_threads,
        drain_tail=True,
        short_k_guarded=True,
        split_k_guarded=True,
      )
    )
    if tmem_alloc_cols > 0:
      inner_body.append(
        TmemLoad(
          dst_regs="parakeet_tmem_r",
          tmem_slice=TmemSlice("parakeet_tmem", 0, tmem_alloc_cols),
        )
      )

  body.append(
    TileContract(
      atom_kind=atom_kind,  # type: ignore[arg-type]
      mma_atom=mma_atom,
      prologue_ir=tuple(s for st in plan.stages for s in st.body),
      combiner_ir=tuple(plan.mixed_body),
      epilogue_ir=tuple(plan.after),
      tf32_rounding="rtne",
      odd_tail_guarded=True,
      zero_trip_guarded=True,
      vec_width=max(1, vec_width),
      body=tuple(inner_body),
    )
  )

  if tmem_alloc_cols > 0:
    body.append(TmemDealloc(alloc_name="parakeet_tmem", cta_group=cta_group))

  # For WarpSpecialize kernels, per-role register budgets are verified directly on WarpRole.
  lc_regs = (
    0 if (use_ws_tma and ws_roles is not None and ws_roles.is_specialized) else min(255, max(0, regs_per_thread))
  )
  contract = LaunchContract.from_params(
    params_t,
    threads_per_block=eff_threads,
    cluster_shape=cluster_shape,
    cta_group=cta_group,
    static_smem_bytes=static_smem_bytes,
    dynamic_smem_bytes=dynamic_smem_bytes,
    optin_smem_required=dynamic_smem_bytes > 48 * 1024,
    max_dynamic_smem_bytes=dynamic_smem_bytes if dynamic_smem_bytes > 48 * 1024 else 0,
    tmem_columns=tmem_total_cols,
    max_regs_per_thread=lc_regs,
    extra_meta=tiled_meta,
  )
  fn = KernelFn(
    name="parakeet_kernel",
    params=params_t,
    body=tuple(body),
    launch_contract=contract,
    target=target,
    shared_stages=shared_stages,
    mbarrier_channels=tuple(mbar_channels),
    fallback_variant=fallback_fn,
    zero_trip_guarded=True,
    uses_dynamic_smem=dynamic_smem_bytes > 0,
  )
  verify_kernel_ir(fn)
  return fn


def _build_fallback_dict(fb_plan: KernelPlan, default_bk: int, default_aa: bool) -> dict:
  fb_tiled = fb_plan.extra["tiled"]
  return {
    "source": fb_plan.source,
    "compiled": None,
    "threads": int(fb_tiled["threads"]),
    "dynamic_smem_bytes": int(fb_tiled.get("dynamic_smem_bytes", 0)),
    "bm": int(fb_tiled["bm"]),
    "bn": int(fb_tiled["bn"]),
    "bk": int(fb_tiled.get("bk", default_bk)),
    "arch_accelerated": bool(fb_plan.extra.get("arch_accelerated", default_aa)),
  }


def _stage_prefers_dim0_fast(st: ir.TileStage) -> bool:
  """Return True when a 2D ``TileStage(index=(d0, d1))`` loads memory with unit
  stride along ``d0`` rather than ``d1``."""
  if len(st.index) != 2:
    return False
  d0, d1 = st.index
  local_defs = {t.var.uid: t.value for t in st.body if isinstance(t, ir.Assign)}

  def has_unit(e: ir.Expr, target_uid: int, depth: int = 8) -> bool:
    if depth <= 0:
      return False
    if isinstance(e, ir.Var):
      if e.uid == target_uid:
        return True
      if e.uid in local_defs:
        return has_unit(local_defs[e.uid], target_uid, depth - 1)
      return False
    if isinstance(e, ir.Prim):
      if e.op in ("add", "sub"):
        return any(has_unit(a, target_uid, depth - 1) for a in e.args)
      if e.op == "mul" and len(e.args) == 2:
        a, b = e.args
        if isinstance(a, ir.Const) and a.value == 1:
          return has_unit(b, target_uid, depth - 1)
        if isinstance(b, ir.Const) and b.value == 1:
          return has_unit(a, target_uid, depth - 1)
    return False

  unit0 = unit1 = False
  for expr in (*[e for t in st.body for e in ir.stmt_exprs(t)], st.value):
    for x in ir.walk_expr(expr):
      if isinstance(x, ir.Load):
        if has_unit(x.index, d0.uid):
          unit0 = True
        if has_unit(x.index, d1.uid):
          unit1 = True
  return unit0 and not unit1


def tiled_num_blocks(tiled_meta: dict, ctx) -> int:
  """Compute the 1D threadblock grid size for a tiled GPU launch from ``ctx``."""
  dims = [val if kind == "c" else int(getattr(ctx, val)) for kind, val in tiled_meta["shape"]]
  if any(d <= 0 for d in dims):
    return 0
  bm, bn = tiled_meta["bm"], tiled_meta["bn"]
  batch = math.prod(dims[:-2]) if len(dims) > 2 else 1
  return batch * ((dims[-2] + bm - 1) // bm) * ((dims[-1] + bn - 1) // bn)


def _zero_literal(t: ScalarType) -> str:
  return "false" if t.kind == "b" else "0"


def _has_interior_checks(plan: ir.SharedTilePlan) -> bool:
  """Return True if ``plan`` contains ``ir.Check`` inside tile-body blocks or a
  ``pre_check`` that references loop index variables."""
  idx_uids = {v.uid for v in plan.index}
  for chk in plan.pre_checks:
    for e in (chk.cond, *chk.args):
      if any(isinstance(x, ir.Var) and x.uid in idx_uids for x in ir.walk_expr(e)):
        return True
  blks = [plan.before, plan.after, plan.mixed_body]
  for st in plan.stages:
    blks.append(st.body)
  for f in plan.mixed_folds:
    blks.append(f.combine)
  return any(isinstance(s, ir.Check) for blk in blks for s in ir.walk_stmts(blk))


def _collect_epilogue_before(before: list[ir.Stmt], after: list[ir.Stmt]) -> list[ir.Stmt]:
  """Return the minimal prefix of ``before`` assigns still needed by ``after``."""
  assigns = [s for s in before if isinstance(s, ir.Assign)]
  by_uid = {s.var.uid: s for s in assigns}
  order = {s.var.uid: k for k, s in enumerate(assigns)}
  need: set[int] = set()

  def visit_expr(e: ir.Expr) -> None:
    for x in ir.walk_expr(e):
      if isinstance(x, ir.Var) and x.uid in by_uid and x.uid not in need:
        need.add(x.uid)
        visit_expr(by_uid[x.uid].value)

  for s in ir.walk_stmts(after):
    for e in ir.stmt_exprs(s):
      visit_expr(e)
  return [by_uid[u] for u in sorted(need, key=lambda u: order[u])]


def _plan_types(plan: ir.SharedTilePlan) -> set[ScalarType]:
  types: set[ScalarType] = set()
  for e in (*plan.shape, *plan.reduce.shape):
    for x in ir.walk_expr(e):
      if isinstance(x.type, ScalarType):
        types.add(x.type)
  for st in plan.stages:
    types.add(st.buf.type.elt)
    types |= expr_types(st.body)
    for x in ir.walk_expr(st.value):
      if isinstance(x.type, ScalarType):
        types.add(x.type)
  types |= expr_types(plan.mixed_body)
  types |= expr_types(plan.before)
  types |= expr_types(plan.after)
  for f in plan.mixed_folds:
    for v in (f.result, f.a, f.b):
      if isinstance(v.type, ScalarType):
        types.add(v.type)
    for e in (f.value, f.combined, *(a for a in (f.init,) if a is not None)):
      for x in ir.walk_expr(e):
        if isinstance(x.type, ScalarType):
          types.add(x.type)
    types |= expr_types(f.combine)
    for c in f.carries:
      for v in (c.result, c.a, c.b):
        if isinstance(v.type, ScalarType):
          types.add(v.type)
      for e in (c.value, c.combined):
        for x in ir.walk_expr(e):
          if isinstance(x.type, ScalarType):
            types.add(x.type)
  for chk in plan.pre_checks:
    for e in (chk.cond, *chk.args):
      for x in ir.walk_expr(e):
        if isinstance(x.type, ScalarType):
          types.add(x.type)
  return types


def _emit_decl_locals(em: CFamilyEmitter, stmts: list[ir.Stmt], skip_uids: set[int], out: list[str], pad: str) -> None:
  locs = defined_vars(stmts, into_parloops=True)
  for uid, v in sorted(locs.items()):
    if uid in skip_uids:
      continue
    if isinstance(v.type, BufType):
      raise Unsupported("it creates arrays inside the tiled GPU loop")
    out.append(f"{pad}{em.ctype(v.type)} {v.name} = {_zero_literal(v.type)};")


def _emit_fold_step(
  em: CFamilyEmitter,
  f: ir.Fold,
  acc_name: str,
  pacc_names: list[str],
  val_expr: str,
  pval_exprs: list[str],
  out: list[str],
  pad: str,
) -> None:
  """Emit one accumulation step updating ``acc_name`` (and any carried accumulators)."""
  if not f.combine and not f.carries and f.op is not None:
    if f.op == "add" and f.a.type.kind == "f" and not f.a.type.low_precision:
      out.append(f"{pad}{acc_name} += ({em.ctype(f.a.type)})({val_expr});")
      return
    if f.op == "mul" and f.a.type.kind == "f" and not f.a.type.low_precision:
      out.append(f"{pad}{acc_name} *= ({em.ctype(f.a.type)})({val_expr});")
      return
    a_tmp = ir.Var("parakeet_fa", f.a.type)
    b_tmp = ir.Var("parakeet_fv", f.b.type)
    out.append(f"{pad}{{ const {em.ctype(f.a.type)} {a_tmp.name} = {acc_name};")
    out.append(f"{pad}  const {em.ctype(f.b.type)} {b_tmp.name} = ({em.ctype(f.b.type)})({val_expr});")
    comb_expr = em.expr(ir.Prim(f.op, (a_tmp, b_tmp), f.a.type))
    out.append(f"{pad}  {acc_name} = {comb_expr}; }}")
    return

  out.append(f"{pad}{{")
  out.append(f"{pad}  const {em.ctype(f.a.type)} {f.a.name} = {acc_name};")
  out.append(f"{pad}  const {em.ctype(f.b.type)} {f.b.name} = ({em.ctype(f.b.type)})({val_expr});")
  for c, pacc, pval in zip(f.carries, pacc_names, pval_exprs):
    out.append(f"{pad}  const {em.ctype(c.a.type)} {c.a.name} = {pacc};")
    out.append(f"{pad}  const {em.ctype(c.b.type)} {c.b.name} = ({pval});")
  skip = {f.a.uid, f.b.uid} | {c.a.uid for c in f.carries} | {c.b.uid for c in f.carries}
  _emit_decl_locals(em, f.combine, skip, out, pad + "  ")
  em.block(f.combine, out, len(pad) // 2 + 1)
  out.append(f"{pad}  {acc_name} = {em.expr(f.combined)};")
  for c, pacc in zip(f.carries, pacc_names):
    out.append(f"{pad}  {pacc} = {em.expr(c.combined)};")
  out.append(f"{pad}}}")


def _split_store_defs(prefix: list[ir.Stmt], fold: ir.Fold):
  """Only follow aliases that refer to the same value throughout the epilogue."""
  defs = {}
  seen = {fold.result.uid}
  for stmt in prefix:
    if not isinstance(stmt, ir.Assign):
      return None
    seen.update(x.uid for x in ir.walk_expr(stmt.value) if isinstance(x, ir.Var))
    if stmt.var.uid in seen:
      return None
    seen.add(stmt.var.uid)
    defs[stmt.var.uid] = stmt.value
  return defs


def _split_destination_independent(expr: ir.Expr, fold: ir.Fold, defs: dict) -> bool:
  pending = [expr]
  seen = set()
  while pending:
    for x in ir.walk_expr(pending.pop()):
      if isinstance(x, (ir.Load, ir.RtCall)):
        return False
      if isinstance(x, ir.Var):
        if x.uid == fold.result.uid:
          return False
        if x.uid in defs and x.uid not in seen:
          pending.append(defs[x.uid])
          seen.add(x.uid)
  return True


def _match_pure_store_epilogue(plan: ir.SharedTilePlan, fold: ir.Fold) -> tuple[list[ir.Stmt], ir.Store] | None:
  """Return ``(index_assigns, store)`` when ``plan``'s epilogue is a pure
  linear ``out[idx] = fold.result`` store into a float32 buffer."""
  epilogue_before = _collect_epilogue_before(plan.before, plan.after)
  stmts = [s for s in epilogue_before + plan.after if not isinstance(s, ir.Comment)]
  if not stmts or not isinstance(stmts[-1], ir.Store):
    return None
  st = stmts[-1]
  if st.atomic is not None or st.atomic_fold is not None or st.buf.type.elt != Float32:
    return None
  defs = _split_store_defs(stmts[:-1], fold)
  if defs is None:
    return None
  v: ir.Expr = st.value
  for _ in range(8):
    if isinstance(v, ir.Cast) and v.type == Float32:
      v = v.arg
    elif isinstance(v, ir.Var) and v.uid in defs:
      v = defs[v.uid]
    else:
      break
  if not (isinstance(v, ir.Var) and v.uid == fold.result.uid):
    return None
  if not _split_destination_independent(st.index, fold, defs):
    return None
  return stmts[:-1], st


def _match_piecewise_pure_store_epilogue(
  plan: ir.SharedTilePlan, fold: ir.Fold
) -> tuple[list[ir.Stmt], ir.If, list[int]] | None:
  """Match a pure ``If`` decision tree of float32 stores of ``fold.result`` into
  distinct output buffers (eligible for multi-output atomic Split-K)."""
  epilogue_before = _collect_epilogue_before(plan.before, plan.after)
  stmts = [s for s in epilogue_before + plan.after if not isinstance(s, ir.Comment)]
  if not stmts or not isinstance(stmts[-1], ir.If):
    return None
  defs = _split_store_defs(stmts[:-1], fold)
  if defs is None:
    return None
  out_uids: list[int] = []

  def _check_branch(block: list[ir.Stmt]) -> bool:
    clean = [s for s in block if not isinstance(s, ir.Comment)]
    if len(clean) != 1:
      return False
    s = clean[0]
    if isinstance(s, ir.Store):
      if s.atomic is not None or s.atomic_fold is not None or s.buf.type.elt != Float32:
        return False
      v: ir.Expr = s.value
      for _ in range(8):
        if isinstance(v, ir.Cast) and v.type == Float32:
          v = v.arg
        elif isinstance(v, ir.Var) and v.uid in defs:
          v = defs[v.uid]
        else:
          break
      if not (isinstance(v, ir.Var) and v.uid == fold.result.uid):
        return False
      if not _split_destination_independent(s.index, fold, defs):
        return False
      if s.buf.uid not in out_uids:
        out_uids.append(s.buf.uid)
      return True
    if isinstance(s, ir.If):
      if not _split_destination_independent(s.cond, fold, defs):
        return False
      return _check_branch(s.then) and _check_branch(s.orelse)
    return False

  root_if = stmts[-1]
  if not _check_branch([root_if]) or len(out_uids) < 2:
    return None
  return stmts[:-1], root_if, out_uids


def _split_k_output_mask(bufs: list[ir.Var], outputs: list[int]) -> int:
  """The CUDA runtime can clear and accumulate at most 64 distinct output slots."""
  slots = {v.uid: i for i, v in enumerate(bufs[:64])}
  mask = 0
  for uid in outputs:
    if uid not in slots:
      return 0
    mask |= 1 << slots[uid]
  return mask


def _analyze_split_k_epilogue(
  plan: ir.SharedTilePlan,
  fold: ir.Fold,
  init_val: float,
  bufs: list[ir.Var],
  *,
  allow: bool = True,
  allow_piecewise: bool = True,
):
  """Unified Split-K output buffer & mask analysis shared across SIMT, WMMA, WGMMA, and tcgen05."""
  if not (allow and init_val == 0.0):
    return None, None, -1, 0, False
  pure_ep = _match_pure_store_epilogue(plan, fold)
  piecewise_ep = _match_piecewise_pure_store_epilogue(plan, fold) if (pure_ep is None and allow_piecewise) else None
  out_buf = -1
  out_mask = 0
  if pure_ep is not None:
    out_uid = pure_ep[1].buf.uid
    for b_i, bv in enumerate(bufs):
      if bv.uid == out_uid:
        out_buf = b_i
        break
  elif piecewise_ep is not None:
    out_mask = _split_k_output_mask(bufs, piecewise_ep[2])
    if out_mask:
      out_buf = -2
  return pure_ep, piecewise_ep, out_buf, out_mask, (out_buf >= 0 or out_buf == -2)


def _emit_piecewise_atomic_if(em: CFamilyEmitter, stmt: ir.If, lines: list[str], pad: str) -> None:
  """Emit a piecewise ``If`` tree replacing each leaf ``Store`` with ``atomicAdd``."""
  lines.append(f"{pad}if ({em.expr(stmt.cond)}) {{")
  for s in stmt.then:
    if isinstance(s, ir.Store):
      lines.append(f"{pad}  atomicAdd(&{em.data(s.buf)}[{em.expr(s.index)}], {em.expr(s.value)});")
    elif isinstance(s, ir.If):
      _emit_piecewise_atomic_if(em, s, lines, pad + "  ")
  lines.append(f"{pad}}} else {{")
  for s in stmt.orelse:
    if isinstance(s, ir.Store):
      lines.append(f"{pad}  atomicAdd(&{em.data(s.buf)}[{em.expr(s.index)}], {em.expr(s.value)});")
    elif isinstance(s, ir.If):
      _emit_piecewise_atomic_if(em, s, lines, pad + "  ")
  lines.append(f"{pad}}}")


def _maybe_attach_dense_gemm(
  tiled_info: dict,
  plan: ir.SharedTilePlan,
  fold: ir.Fold,
  init_val: float,
  row_idx: int,
  col_idx: int,
  mma_dtype: str,
  allow_blas: bool,
  em: CFamilyEmitter,
  scalars: list[ir.Var],
  bufs: list[ir.Var],
  a_unit,
  b_unit,
  profile: TargetProfile | None,
  *,
  pure_ep=None,
) -> None:
  """Attach optional cuBLASLt/vendor-BLAS dense GEMM descriptor when eligible."""
  if not (allow_blas and mma_dtype == "float32" and init_val == 0.0 and not em.errors and not plan.pre_checks):
    return
  pe = pure_ep if pure_ep is not None else _match_pure_store_epilogue(plan, fold)
  if pe is None or len(plan.index) > 8 or not a_unit or not b_unit:
    return
  from .dense_layout import matrix_layout
  from .vendor_libs import VendorCandidate, VendorLibRegistry, VendorOpKind

  st_row = plan.stages[row_idx]
  st_col = plan.stages[col_idx]
  preparations, output = pe
  layouts = [
    matrix_layout(indices, address, assigns, scalars)
    for indices, address, assigns in (
      ((*plan.index[:-2], *st_row.index), a_unit[2], a_unit[1]),
      ((*plan.index[:-2], *st_col.index[::-1]), b_unit[2], b_unit[1]),
      (plan.index, output.index, preparations),
    )
  ]
  if not all(layouts):
    return
  m_const = int(plan.shape[-2].value) if isinstance(plan.shape[-2], ir.Const) else None
  n_const = int(plan.shape[-1].value) if isinstance(plan.shape[-1], ir.Const) else None
  k_dim = plan.reduce.shape[0]
  k_const = int(k_dim.value) if isinstance(k_dim, ir.Const) else None
  batch_dims = plan.shape[:-2]
  if not batch_dims:
    batch_const: int | None = 1
  elif all(isinstance(d, ir.Const) for d in batch_dims):
    batch_const = 1
    for d in batch_dims:
      assert isinstance(d, ir.Const)
      batch_const *= int(d.value)
  else:
    batch_const = None
  decision = VendorLibRegistry.default().decide(
    "cuda",
    VendorCandidate(
      kind=VendorOpKind.BATCHED_GEMM if batch_dims else VendorOpKind.GEMM,
      dtype="float32",
      m=m_const,
      n=n_const,
      k=k_const,
      batch=batch_const,
    ),
    profile=profile,
    enabled=allow_blas,
  )
  if decision.use_vendor:
    tiled_info["dense_gemm"] = ([bufs.index(v) for v in (a_unit[0], b_unit[0], output.buf)], layouts)
    tiled_info["gemm_epilogue"] = "none"
    tiled_info["vendor_decision"] = decision


# ---------------------------------------------------------------------------
# 2. Shared Unit-Stride Load, Swizzle, Epilogue & Matrix-Unit Primitives
# ---------------------------------------------------------------------------


def _choose_cuda_wmma_config(
  plan: ir.SharedTilePlan, *, mma_dtype: str = "float32"
) -> tuple[int, int, int, int, int, int, int, int]:
  """Select a shape-adapted CUDA WMMA block/warp/register tile configuration
  ``(bm, bn, bk, wm, wn, r_m, r_n, threads)``."""
  m_hi, n_hi, k_hi = _plan_dim_bounds(plan)
  is_half = mma_dtype in ("float16", "bfloat16")
  large_bk = 32 if (not is_half or (k_hi is not None and k_hi <= 64)) else 64
  if (m_hi is not None and m_hi <= 64) or (n_hi is not None and n_hi <= 64):
    return 64, 64, 32, 2, 2, 2, 2, 128
  if n_hi is not None and n_hi <= 127:
    return 128, 64, large_bk, 2, 2, 4, 2, 128
  if m_hi is not None and m_hi <= 127:
    return 64, 128, large_bk, 2, 2, 2, 4, 128
  if m_hi is not None and n_hi is not None:
    batch_prod = 1
    batch_known = True
    for d in plan.shape[:-2]:
      if isinstance(d, ir.Const):
        batch_prod *= max(1, int(d.value))
      else:
        batch_known = False
        break
    if batch_known:
      blocks_128 = batch_prod * ((m_hi + 127) // 128) * ((n_hi + 127) // 128)
      if blocks_128 <= 32:
        return 64, 64, 32, 2, 2, 2, 2, 128
      if blocks_128 < 96:
        if m_hi >= n_hi:
          return 128, 64, large_bk, 2, 2, 4, 2, 128
        return 64, 128, large_bk, 2, 2, 2, 4, 128
  return 128, 128, large_bk, 4, 2, 2, 4, 256


def _extract_unit_stride_load(
  st: ir.TileStage,
  fast_var: ir.Var,
  *,
  expected_elt: ScalarType | None = None,
) -> tuple[ir.Var, list[ir.Stmt], ir.Expr] | None:
  """If ``st`` is a pure global load of ``expected_elt`` whose index has exact
  coefficient +1 along ``fast_var``, return ``(buf, index_prep_stmts, raw_index_expr)``."""
  if len(st.index) != 2:
    return None
  want_elt = st.buf.type.elt if expected_elt is None else expected_elt
  if want_elt != st.buf.type.elt and not (st.buf.type.elt == Float32 and want_elt in (Float16, BFloat16)):
    return None
  local_defs: dict[int, ir.Expr] = {}
  assign_order: list[ir.Assign] = []
  for s in st.body:
    if isinstance(s, ir.Comment):
      continue
    if not isinstance(s, ir.Assign):
      return None
    local_defs[s.var.uid] = s.value
    assign_order.append(s)

  val: ir.Expr = st.value
  for _ in range(8):
    if isinstance(val, ir.Cast) and (
      val.type == want_elt or (val.type == Float32 and want_elt in (Float16, BFloat16) and val.arg.type == want_elt)
    ):
      val = val.arg
    elif isinstance(val, ir.Var) and val.uid in local_defs:
      val = local_defs[val.uid]
    else:
      break
  if not isinstance(val, ir.Load) or val.buf.type.elt != want_elt:
    return None
  raw_idx = val.index
  needed_uids: set[int] = set()

  def _visit_idx(e: ir.Expr) -> None:
    for x in ir.walk_expr(e):
      if isinstance(x, ir.Var) and x.uid in local_defs and x.uid not in needed_uids:
        needed_uids.add(x.uid)
        _visit_idx(local_defs[x.uid])

  _visit_idx(raw_idx)
  prep_stmts = [s for s in assign_order if s.var.uid in needed_uids]
  if any(isinstance(x, (ir.Load, ir.RtCall)) for s in prep_stmts for x in ir.walk_expr(s.value)):
    return None
  if any(isinstance(x, (ir.Load, ir.RtCall)) for x in ir.walk_expr(raw_idx)):
    return None

  fast_uid = fast_var.uid

  def mentions_fast(e: ir.Expr, depth: int = 12) -> bool:
    if depth <= 0:
      return True
    for x in ir.walk_expr(e):
      if isinstance(x, ir.Var):
        if x.uid == fast_uid:
          return True
        if x.uid in local_defs and mentions_fast(local_defs[x.uid], depth - 1):
          return True
    return False

  def coeff_of_fast(e: ir.Expr, depth: int = 12) -> tuple[bool, int]:
    if depth <= 0:
      return False, 0
    if isinstance(e, ir.Const):
      return True, 0
    if isinstance(e, ir.Cast):
      if e.type.kind in ("i", "u") and e.arg.type.kind in ("i", "u") and e.type.bits >= e.arg.type.bits:
        return coeff_of_fast(e.arg, depth - 1)
      return False, 0
    if isinstance(e, ir.Var):
      if e.uid == fast_uid:
        return True, 1
      if e.uid in local_defs:
        return coeff_of_fast(local_defs[e.uid], depth - 1)
      return True, 0
    if isinstance(e, ir.Prim):
      if e.op == "add" and len(e.args) == 2:
        ok0, c0 = coeff_of_fast(e.args[0], depth - 1)
        ok1, c1 = coeff_of_fast(e.args[1], depth - 1)
        return ok0 and ok1, c0 + c1
      if e.op == "sub" and len(e.args) == 2:
        ok0, c0 = coeff_of_fast(e.args[0], depth - 1)
        ok1, c1 = coeff_of_fast(e.args[1], depth - 1)
        return ok0 and ok1, c0 - c1
      if e.op == "mul" and len(e.args) == 2:
        a, b = e.args
        ok0, c0 = coeff_of_fast(a, depth - 1)
        ok1, c1 = coeff_of_fast(b, depth - 1)
        if ok0 and ok1 and c0 == 0 and c1 == 0:
          return True, 0
        if ok0 and c0 == 0 and isinstance(a, ir.Const) and a.value == 1:
          return ok1, c1
        if ok1 and c1 == 0 and isinstance(b, ir.Const) and b.value == 1:
          return ok0, c0
        return False, 0
    if not mentions_fast(e, depth):
      return True, 0
    return False, 0

  ok, c = coeff_of_fast(raw_idx)
  if not ok or c != 1:
    return None
  return val.buf, prep_stmts, raw_idx


def _swizzle_col_expr(row_expr: str, col_expr: str, swiz_mode: int | SwizzleSpec) -> str:
  """Return the bank-conflict-free XOR-swizzled column index expression."""
  spec = swiz_mode if isinstance(swiz_mode, SwizzleSpec) else SwizzleSpec.from_legacy_mode(swiz_mode)
  return spec.c_col_expr(row_expr, col_expr)


def _partitioned_load(em, stage, fast):
  """Return a pointer choice and the interval boundaries a vector must avoid."""
  if stage.body or not isinstance(stage.value, ir.Prim) or stage.value.op != "select":
    return None
  edges = []

  def pointer(value):
    if isinstance(value, ir.Load):
      load = _extract_unit_stride_load(replace(stage, value=value), fast)
      return None if load is None else f"(&{em.data(value.buf)}[{em.expr(value.index)}])"
    if not isinstance(value, ir.Prim) or value.op != "select":
      return None
    pred, yes, no = value.args
    if any(isinstance(e, (ir.Load, ir.RtCall)) for e in ir.walk_expr(pred)):
      return None
    if any(v is fast for v in ir.walk_expr(pred)):
      if (
        not isinstance(pred, ir.Prim)
        or pred.op != "lt"
        or pred.args[0] is not fast
        or any(v is fast for v in ir.walk_expr(pred.args[1]))
      ):
        return None
      edges.append(em.expr(pred.args[1]))
    left, right = pointer(yes), pointer(no)
    if left is None or right is None:
      return None
    return f"({em.expr(pred)} ? {left} : {right})"

  addr = pointer(stage.value)
  return (addr, edges) if addr is not None else None


def _emit_cuda_wmma_stage_load(
  em: CFamilyEmitter,
  st: ir.TileStage,
  sh_name: str,
  buf_expr: str,
  slow_dim: int,
  fast_dim: int,
  sh_stride: int,
  slow_var: ir.Var,
  fast_var: ir.Var,
  slow_base: str,
  fast_base: str,
  slow_lim: str,
  fast_lim: str,
  threads: int,
  unit_load: tuple[ir.Var, list[ir.Stmt], ir.Expr] | None,
  lines: list[str],
  pad: str,
  *,
  slow_full: bool = False,
  fast_full: bool = False,
  aligned_16: bool = False,
  swizzle: bool = False,
  swiz_mode: int | SwizzleSpec | None = None,
  flat_tile_size: int | None = None,
  sh_offset: int = 0,
  mma_dtype: str = "float32",
  low_inner: tuple[ScalarType, ir.Expr, set[int]] | None = None,
  round_tf32: bool = False,
) -> None:
  """Emit cooperative loading of one A or B tile into ``sh_name`` stage ``buf_expr``,
  using 128-bit ``cp.async.cg`` DMA when ``unit_load`` is contiguous."""
  is_half = mma_dtype in ("float16", "bfloat16")
  elem_bytes = 2 if is_half else 4
  if isinstance(swiz_mode, SwizzleSpec):
    eff_swiz = swiz_mode
  elif swiz_mode is not None:
    eff_swiz = SwizzleSpec.from_legacy_mode(swiz_mode)
  elif swizzle:
    eff_swiz = SwizzleSpec.from_legacy_mode(1)
  else:
    eff_swiz = SwizzleSpec.identity(elem_bytes=elem_bytes, fast_dim=fast_dim)
  cp_atom = select_load_atom("cp_async_16", elem_bytes=elem_bytes)
  elem_ct = "unsigned short" if is_half else "float"
  zero_lit = "0u" if is_half else "0.0f"
  vec_elts = cp_atom.elems_per_inst
  vec_shift = vec_elts.bit_length() - 1
  align_mask = cp_atom.align_bytes - 1
  eff_aligned_16 = aligned_16 and not is_half
  off_s = f" + {sh_offset}" if sh_offset else ""

  def _sh_elem(ts_expr: str, tf_expr: str) -> str:
    col = eff_swiz.c_col_expr(ts_expr, tf_expr)
    if flat_tile_size is not None:
      return f"{sh_name}[({buf_expr}) * {flat_tile_size}{off_s} + ({ts_expr}) * {sh_stride} + {col}]"
    return f"{sh_name}[{buf_expr}][({ts_expr}) * {sh_stride}{off_s} + {col}]"

  def _emit_unit_vec_copy(dst_p: str, src_p: str, p: str) -> None:
    if round_tf32 and not is_half:
      lines.append(f"{p}if ((((unsigned long long){src_p}) & {align_mask}ULL) == 0ULL) {{")
      lines.append(f"{p}  const float4 parakeet_gv = *(const float4*){src_p};")
      lines.append(
        f"{p}  *(float4*){dst_p} = make_float4("
        "parakeet_round_tf32_f32(parakeet_gv.x), parakeet_round_tf32_f32(parakeet_gv.y), "
        "parakeet_round_tf32_f32(parakeet_gv.z), parakeet_round_tf32_f32(parakeet_gv.w));"
      )
      lines.append(f"{p}}} else {{")
      lines.append(f"{p}  #pragma unroll")
      lines.append(
        f"{p}  for (int parakeet_v = 0; parakeet_v < {vec_elts}; ++parakeet_v) "
        f"{dst_p}[parakeet_v] = parakeet_round_tf32_f32({src_p}[parakeet_v]);"
      )
      lines.append(f"{p}}}")
      return
    if eff_aligned_16:
      lines.append(f"{p}parakeet_cp_async_16({dst_p}, {src_p});")
    else:
      lines.append(f"{p}if ((((unsigned long long){src_p}) & {align_mask}ULL) == 0ULL) {{")
      lines.append(f"{p}  parakeet_cp_async_16({dst_p}, {src_p});")
      lines.append(f"{p}}} else {{")
      lines.append(f"{p}  #pragma unroll")
      lines.append(
        f"{p}  for (int parakeet_v = 0; parakeet_v < {vec_elts}; ++parakeet_v) {dst_p}[parakeet_v] = {src_p}[parakeet_v];"
      )
      lines.append(f"{p}}}")

  chunks_per_row = fast_dim // vec_elts
  if (
    unit_load is not None
    and fast_dim % vec_elts == 0
    and chunks_per_row > 0
    and (chunks_per_row & (chunks_per_row - 1)) == 0
  ):
    u_buf, u_prep, u_idx = unit_load
    chunks_shift = chunks_per_row.bit_length() - 1
    total_chunks = slow_dim * chunks_per_row
    b_ptr = em.data(u_buf)
    lines.append(
      f"{pad}for (long long parakeet_c = parakeet_tid; parakeet_c < {total_chunks}; parakeet_c += {threads}) {{"
    )
    lines.append(f"{pad}  const long long parakeet_ts = parakeet_c >> {chunks_shift};")
    lines.append(f"{pad}  const long long parakeet_tf = (parakeet_c & {chunks_per_row - 1}) << {vec_shift};")
    lines.append(f"{pad}  const long long {slow_var.name} = {slow_base} + parakeet_ts;")
    lines.append(f"{pad}  const long long {fast_var.name} = {fast_base} + parakeet_tf;")
    lines.append(f"{pad}  {elem_ct}* parakeet_sp = &{_sh_elem('parakeet_ts', 'parakeet_tf')};")
    if slow_full and fast_full:
      _emit_decl_locals(em, u_prep, {slow_var.uid, fast_var.uid}, lines, pad + "  ")
      em.block(u_prep, lines, len(pad) // 2 + 1)
      lines.append(f"{pad}  const long long parakeet_goff = (long long)({em.expr(u_idx)});")
      lines.append(f"{pad}  const {elem_ct}* parakeet_gp = &{b_ptr}[parakeet_goff];")
      _emit_unit_vec_copy("parakeet_sp", "parakeet_gp", pad + "  ")
      lines.append(f"{pad}}}")
      return
    lines.append(f"{pad}  if ({slow_var.name} < {slow_lim}) {{")
    _emit_decl_locals(em, u_prep, {slow_var.uid, fast_var.uid}, lines, pad + "    ")
    em.block(u_prep, lines, len(pad) // 2 + 2)
    lines.append(f"{pad}    const long long parakeet_goff = (long long)({em.expr(u_idx)});")
    if fast_full:
      lines.append(f"{pad}    const {elem_ct}* parakeet_gp = &{b_ptr}[parakeet_goff];")
      _emit_unit_vec_copy("parakeet_sp", "parakeet_gp", pad + "    ")
    else:
      lines.append(f"{pad}    if (({fast_var.name} + {vec_elts - 1}) < {fast_lim}) {{")
      lines.append(f"{pad}      const {elem_ct}* parakeet_gp = &{b_ptr}[parakeet_goff];")
      _emit_unit_vec_copy("parakeet_sp", "parakeet_gp", pad + "      ")
      lines.append(f"{pad}    }} else {{")
      lines.append(f"{pad}      #pragma unroll")
      lines.append(f"{pad}      for (int parakeet_v = 0; parakeet_v < {vec_elts}; ++parakeet_v)")
      if round_tf32 and not is_half:
        lines.append(
          f"{pad}        parakeet_sp[parakeet_v] = (({fast_var.name} + parakeet_v) < {fast_lim}) ? parakeet_round_tf32_f32({b_ptr}[parakeet_goff + parakeet_v]) : {zero_lit};"
        )
      else:
        lines.append(
          f"{pad}        parakeet_sp[parakeet_v] = (({fast_var.name} + parakeet_v) < {fast_lim}) ? {b_ptr}[parakeet_goff + parakeet_v] : {zero_lit};"
        )
      lines.append(f"{pad}    }}")
    lines.append(f"{pad}  }} else {{")
    lines.append(f"{pad}    #pragma unroll")
    lines.append(
      f"{pad}    for (int parakeet_v = 0; parakeet_v < {vec_elts}; ++parakeet_v) parakeet_sp[parakeet_v] = {zero_lit};"
    )
    lines.append(f"{pad}  }}")
    lines.append(f"{pad}}}")
    return

  partition = None if (is_half or round_tf32) else _partitioned_load(em, st, fast_var)
  if partition is not None and fast_dim % 4 == 0:
    addr, edges = partition
    chunks = fast_dim // 4
    slow, fast = slow_var.name, fast_var.name
    whole = [f"({slow} < {slow_lim})", f"({fast} + 3 < {fast_lim})"]
    whole.extend(f"({fast} >= ({edge}) || {fast} + 3 < ({edge}))" for edge in edges)
    lines.extend(
      [
        f"{pad}for (int parakeet_chunk = parakeet_tid; parakeet_chunk < {slow_dim * chunks}; parakeet_chunk += {threads}) {{",
        f"{pad}  const int parakeet_ts = parakeet_chunk / {chunks}, parakeet_tf = 4 * (parakeet_chunk % {chunks});",
        f"{pad}  const long long {slow} = {slow_base} + parakeet_ts, {fast} = {fast_base} + parakeet_tf;",
        f"{pad}  float* parakeet_dst = &{_sh_elem('parakeet_ts', 'parakeet_tf')};",
        f"{pad}  if ({' && '.join(whole)}) {{",
        f"{pad}    const float* parakeet_src = {addr};",
        f"{pad}    if (((unsigned long long)parakeet_src & 15ULL) == 0ULL) {{",
        f"{pad}      parakeet_cp_async_16(parakeet_dst, parakeet_src);",
        f"{pad}      continue;",
        f"{pad}    }}",
        f"{pad}  }}",
        f"{pad}  #pragma unroll",
        f"{pad}  for (int parakeet_v = 0; parakeet_v < 4; ++parakeet_v) {{",
        f"{pad}    const long long {fast} = {fast_base} + parakeet_tf + parakeet_v;",
        f"{pad}    parakeet_dst[parakeet_v] = {slow} < {slow_lim} && {fast} < {fast_lim} ? {em.expr(st.value)} : 0.0f;",
        f"{pad}  }}",
        f"{pad}}}",
      ]
    )
    return

  if is_half and low_inner is not None:
    _low_t, inner_expr, skip_uids = low_inner
    elem_body = [s for s in st.body if not (isinstance(s, ir.Assign) and s.var.uid in skip_uids)]
    val_expr_s = f"(unsigned short)({em.expr(inner_expr)})"
  else:
    elem_body = st.body
    raw_val_s = f"(float)({em.expr(st.value)})"
    val_expr_s = f"parakeet_round_tf32_f32({raw_val_s})" if (round_tf32 and not is_half) else raw_val_s

  fast_shift = fast_dim.bit_length() - 1
  lines.append(
    f"{pad}for (long long parakeet_idx = parakeet_tid; parakeet_idx < {slow_dim * fast_dim}; parakeet_idx += {threads}) {{"
  )
  lines.append(f"{pad}  const long long parakeet_ts = parakeet_idx >> {fast_shift};")
  lines.append(f"{pad}  const long long parakeet_tf = parakeet_idx & {fast_dim - 1};")
  lines.append(f"{pad}  const long long {slow_var.name} = {slow_base} + parakeet_ts;")
  lines.append(f"{pad}  const long long {fast_var.name} = {fast_base} + parakeet_tf;")
  if slow_full and fast_full:
    _emit_decl_locals(em, elem_body, {slow_var.uid, fast_var.uid}, lines, pad + "  ")
    em.block(elem_body, lines, len(pad) // 2 + 1)
    lines.append(f"{pad}  {_sh_elem('parakeet_ts', 'parakeet_tf')} = {val_expr_s};")
  else:
    cond_parts = []
    if not slow_full:
      cond_parts.append(f"{slow_var.name} < {slow_lim}")
    if not fast_full:
      cond_parts.append(f"{fast_var.name} < {fast_lim}")
    lines.append(f"{pad}  if ({' && '.join(cond_parts)}) {{")
    _emit_decl_locals(em, elem_body, {slow_var.uid, fast_var.uid}, lines, pad + "    ")
    em.block(elem_body, lines, len(pad) // 2 + 2)
    lines.append(f"{pad}    {_sh_elem('parakeet_ts', 'parakeet_tf')} = {val_expr_s};")
    lines.append(f"{pad}  }} else {{")
    lines.append(f"{pad}    {_sh_elem('parakeet_ts', 'parakeet_tf')} = {zero_lit};")
    lines.append(f"{pad}  }}")
  lines.append(f"{pad}}}")


_CUDA_WMMA_VARIANTS: tuple[tuple[int, int, int, int, int, int, int, int], ...] = (
  (128, 128, 32, 4, 2, 2, 4, 256),
  (128, 64, 32, 2, 2, 4, 2, 128),
  (64, 128, 32, 2, 2, 2, 4, 128),
  (64, 64, 32, 2, 2, 2, 2, 128),
  (32, 64, 32, 2, 2, 1, 2, 128),
)

_CUDA_WMMA_HALF_VARIANTS: tuple[tuple[int, int, int, int, int, int, int, int], ...] = (
  (128, 128, 64, 4, 2, 2, 4, 256),
  (128, 64, 64, 2, 2, 4, 2, 128),
  (64, 128, 64, 2, 2, 2, 4, 128),
  (64, 64, 32, 2, 2, 2, 2, 128),
  (32, 64, 32, 2, 2, 1, 2, 128),
)


def _select_cuda_wmma_variants(
  plan: ir.SharedTilePlan,
  primary: tuple[int, int, int, int, int, int, int, int],
  *,
  mma_dtype: str = "float32",
  max_shared_mem_bytes: int = 96 * 1024,
) -> list[tuple[int, int, int, int, int, int, int, int]]:
  m_hi, n_hi = _extract_plan_mn_hints(plan)
  variants = _CUDA_WMMA_HALF_VARIANTS if mma_dtype in ("float16", "bfloat16") else _CUDA_WMMA_VARIANTS
  elem_bytes = 2 if mma_dtype in ("float16", "bfloat16") else 4
  out = [primary]
  for cfg in variants:
    if cfg in out:
      continue
    bm, bn, bk = cfg[0], cfg[1], cfg[2]
    if m_hi is not None and bm > 64 and m_hi <= 64:
      continue
    if n_hi is not None and bn > 64 and n_hi <= 64:
      continue
    if bn >= 256 and ((n_hi is not None and n_hi < 256) or 3 * (bm * bk + bn * bk) * elem_bytes > max_shared_mem_bytes):
      continue
    out.append(cfg)
  return out


def _is_lossless_int_cast(src: ScalarType, dst: ScalarType) -> bool:
  if not (src.is_int and dst.is_int):
    return False
  if src.is_signed == dst.is_signed:
    return dst.bits >= src.bits
  return dst.is_signed and dst.bits > src.bits


def _collect_safe_local_defs(
  prefix: list[ir.Stmt],
  reserved_uids: set[int] | frozenset[int],
) -> tuple[dict[int, ir.Expr], set[int]]:
  local_defs: dict[int, ir.Expr] = {}
  reassigned: set[int] = set()
  seen_uids = set(reserved_uids)
  for s in prefix:
    if not isinstance(s, ir.Assign):
      continue
    seen_uids.update(x.uid for x in ir.walk_expr(s.value) if isinstance(x, ir.Var))
    if s.var.uid in seen_uids:
      reassigned.add(s.var.uid)
      local_defs.pop(s.var.uid, None)
    else:
      seen_uids.add(s.var.uid)
      local_defs[s.var.uid] = s.value
  return local_defs, reassigned


def _expr_has_unit_stride_in(
  expr: ir.Expr,
  var: ir.Var,
  local_defs: dict[int, ir.Expr] | None = None,
  *,
  forbidden_uids: set[int] | frozenset[int] | None = None,
  prefix_stmts: list[ir.Stmt] | None = None,
) -> bool:
  uid = var.uid
  forbidden = set(forbidden_uids) if forbidden_uids is not None else set()
  if prefix_stmts is not None:
    defs, reassigned = _collect_safe_local_defs(prefix_stmts, forbidden | {uid})
    forbidden |= reassigned
  else:
    defs = local_defs or {}
  if uid in forbidden:
    return False

  def _is_safe(e: ir.Expr, visiting: frozenset[int], depth: int = 12) -> bool:
    if depth <= 0:
      return False
    for x in ir.walk_expr(e):
      if isinstance(x, (ir.Load, ir.RtCall)):
        return False
      if isinstance(x, ir.Cast) and not _is_lossless_int_cast(x.arg.type, x.type):
        return False
      if isinstance(x, ir.Var):
        if x.uid in forbidden or x.uid in visiting:
          return False
        if x.uid in defs and not _is_safe(defs[x.uid], visiting | {x.uid}, depth - 1):
          return False
    return True

  if not _is_safe(expr, frozenset()):
    return False

  def _mentions(e: ir.Expr, visiting: frozenset[int], depth: int = 12) -> bool:
    if depth <= 0:
      return True
    for x in ir.walk_expr(e):
      if isinstance(x, ir.Var):
        if x.uid == uid or x.uid in visiting:
          return True
        if x.uid in defs and _mentions(defs[x.uid], visiting | {x.uid}, depth - 1):
          return True
    return False

  def _coeff(e: ir.Expr, visiting: frozenset[int], depth: int = 12) -> tuple[bool, int]:
    if depth <= 0:
      return False, 0
    if isinstance(e, ir.Const):
      return True, 0
    if isinstance(e, ir.Cast):
      if _is_lossless_int_cast(e.arg.type, e.type):
        return _coeff(e.arg, visiting, depth - 1)
      return False, 0
    if isinstance(e, ir.Var):
      if e.uid in forbidden or e.uid in visiting:
        return False, 0
      if e.uid == uid:
        return True, 1
      if e.uid in defs:
        return _coeff(defs[e.uid], visiting | {e.uid}, depth - 1)
      return True, 0
    if isinstance(e, ir.Prim):
      if e.op == "add" and len(e.args) == 2:
        ok0, c0 = _coeff(e.args[0], visiting, depth - 1)
        ok1, c1 = _coeff(e.args[1], visiting, depth - 1)
        return ok0 and ok1, c0 + c1
      if e.op == "sub" and len(e.args) == 2:
        ok0, c0 = _coeff(e.args[0], visiting, depth - 1)
        ok1, c1 = _coeff(e.args[1], visiting, depth - 1)
        return ok0 and ok1, c0 - c1
      if e.op == "mul" and len(e.args) == 2:
        a, b = e.args
        ok0, c0 = _coeff(a, visiting, depth - 1)
        ok1, c1 = _coeff(b, visiting, depth - 1)
        if ok0 and ok1 and c0 == 0 and c1 == 0:
          return True, 0
        if ok0 and c0 == 0 and isinstance(a, ir.Const) and a.value == 1:
          return ok1, c1
        if ok1 and c1 == 0 and isinstance(b, ir.Const) and b.value == 1:
          return ok0, c0
        return False, 0
    if _mentions(e, visiting, depth):
      return False, 0
    return True, 0

  ok, c = _coeff(expr, frozenset())
  return ok and c == 1


def _normalize_epilogue_dtype(dtype: str | ScalarType) -> str:
  if isinstance(dtype, ScalarType):
    return dtype.name
  d = str(dtype).strip().lower()
  return {
    "f16": "float16",
    "fp16": "float16",
    "half": "float16",
    "float16": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "f32": "float32",
    "fp32": "float32",
    "float": "float32",
    "float32": "float32",
  }.get(d, d)


@dataclass(frozen=True)
class EpilogueStrategy:
  """Cost-gated CUDA matrix-unit epilogue writeout strategy."""

  mode: str  # "smem_tma_pipelined" | "smem_vec128" | "paired_vec32" | "vec2_f32" | "scalar"
  epi_n: int = 0
  epi_stages: int = 1
  use_stmatrix: bool = False
  use_tma_store: bool = False
  swizzle: SwizzleSpec | None = None
  smem_stride: int = 0
  smem_bytes: int = 0
  store_atom: StoreAtom | None = None


def choose_epilogue_strategy(
  out_dtype: str | ScalarType,
  bm: int,
  bn: int,
  dead_smem_bytes: int,
  *,
  profile: TargetProfile | None = None,
  unit_stride_n: bool = True,
  split_k_enabled: bool = False,
  m_hint: int | None = None,
  n_hint: int | None = None,
  ep_full: bool = False,
  vec2_contiguous: bool = True,
  has_straight_line_store: bool = True,
  pure_f32_store: bool = False,
  warp_n: int | None = None,
) -> EpilogueStrategy:
  """Holistic cost-gated selector for CUDA matrix-unit epilogue writeout."""
  dt = _normalize_epilogue_dtype(out_dtype)
  if not has_straight_line_store or not unit_stride_n or not vec2_contiguous:
    return EpilogueStrategy(mode="scalar")
  if dt == "float32":
    if ep_full and (pure_f32_store or not split_k_enabled):
      return EpilogueStrategy(mode="vec2_f32", store_atom=select_store_atom("st_global_v2", elem_bytes=4))
    return EpilogueStrategy(mode="scalar")
  if dt not in ("float16", "bfloat16") or split_k_enabled:
    return EpilogueStrategy(mode="scalar")

  eff_cc = profile.compute_capability if (profile is not None and profile.compute_capability != (0, 0)) else (8, 0)
  eff_warp_n = warp_n if warp_n is not None else (bn // 2 if bn >= 32 else bn)
  paired_atom = select_store_atom("st_global_v2", elem_bytes=2)
  is_tiny_tile = (
    bm < 32
    or bn < 32
    or (m_hint is not None and m_hint < 32)
    or (n_hint is not None and n_hint < 32)
    or (m_hint is not None and n_hint is not None and m_hint * n_hint < 32 * 32)
  )
  if eff_cc < (8, 0) or is_tiny_tile or bm % 16 != 0 or bn % 16 != 0 or eff_warp_n % 16 != 0:
    return EpilogueStrategy(mode="paired_vec32", store_atom=paired_atom)

  stmatrix_atom = select_store_atom("stmatrix_x4", elem_bytes=2)
  tma_atom = select_store_atom("tma_store", elem_bytes=2)
  supports_sm90_tma = eff_cc >= stmatrix_atom.min_sm and eff_cc >= tma_atom.min_sm
  if supports_sm90_tma:
    for epi_n in (64, 32, 16):
      if epi_n > bn // 2 or bn % epi_n != 0:
        continue
      ident_swiz = SwizzleSpec.identity(elem_bytes=2, fast_dim=epi_n)
      epi_stride = ident_swiz.smem_stride(epi_n)
      need_bytes = 2 * bm * epi_stride * 2
      if need_bytes <= dead_smem_bytes:
        return EpilogueStrategy(
          mode="smem_tma_pipelined",
          epi_n=epi_n,
          epi_stages=2,
          use_stmatrix=True,
          use_tma_store=True,
          swizzle=ident_swiz,
          smem_stride=epi_stride,
          smem_bytes=need_bytes,
          store_atom=tma_atom,
        )

  vec128_atom = select_store_atom("st_global_v4", elem_bytes=4)
  for epi_n in (128, 64, 32, 16):
    if epi_n > bn or bn % epi_n != 0:
      continue
    swiz = SwizzleSpec.for_tile(2, epi_n)
    epi_stride = swiz.smem_stride(epi_n)
    need_bytes = bm * epi_stride * 2
    if need_bytes <= dead_smem_bytes:
      return EpilogueStrategy(
        mode="smem_vec128",
        epi_n=epi_n,
        epi_stages=1,
        use_stmatrix=supports_sm90_tma,
        use_tma_store=False,
        swizzle=swiz,
        smem_stride=epi_stride,
        smem_bytes=need_bytes,
        store_atom=vec128_atom,
      )

  return EpilogueStrategy(mode="paired_vec32", store_atom=paired_atom)


def _match_lowp_unit_stride_epilogue(
  epilogue_stmts: list[ir.Stmt],
  fold: ir.Fold,
  i_var: ir.Var,
  j_var: ir.Var,
) -> tuple[list[ir.Stmt], list[ir.Stmt], list[ir.Stmt], ir.Store] | None:
  """Match any straight-line ``Assign`` prefix + final non-atomic ``Store`` into
  a ``float16``/``bfloat16`` buffer with unit stride along ``j_var``."""
  non_cmt = [s for s in epilogue_stmts if not isinstance(s, ir.Comment)]
  if not non_cmt or not isinstance(non_cmt[-1], ir.Store):
    return None
  st_last = non_cmt[-1]
  if st_last.atomic is not None or st_last.atomic_fold is not None:
    return None
  if st_last.buf.type.elt not in (Float16, BFloat16):
    return None
  prefix = non_cmt[:-1]
  if not all(isinstance(s, ir.Assign) for s in prefix):
    return None
  reads_dst = any(
    isinstance(e, ir.Load) and e.buf.uid == st_last.buf.uid
    for s in non_cmt
    for ex in ir.stmt_exprs(s)
    for e in ir.walk_expr(ex)
  )
  if reads_dst:
    return None
  local_defs: dict[int, ir.Expr] = {}
  seen_uids = {fold.result.uid, i_var.uid, j_var.uid}
  for s in prefix:
    assert isinstance(s, ir.Assign)
    seen_uids.update(x.uid for x in ir.walk_expr(s.value) if isinstance(x, ir.Var))
    if s.var.uid in seen_uids:
      return None
    seen_uids.add(s.var.uid)
    local_defs[s.var.uid] = s.value

  idx_needed: set[int] = set()

  def _collect_idx(e: ir.Expr) -> bool:
    for x in ir.walk_expr(e):
      if isinstance(x, (ir.Load, ir.RtCall)):
        return False
      if isinstance(x, ir.Var):
        if x.uid == fold.result.uid:
          return False
        if x.uid in local_defs and x.uid not in idx_needed:
          idx_needed.add(x.uid)
          if not _collect_idx(local_defs[x.uid]):
            return False
    return True

  if not _collect_idx(st_last.index):
    return None
  if not _expr_has_unit_stride_in(st_last.index, j_var, local_defs, forbidden_uids={fold.result.uid}):
    return None

  val_needed: set[int] = set()

  def _collect_val(e: ir.Expr) -> None:
    for x in ir.walk_expr(e):
      if isinstance(x, ir.Var) and x.uid in local_defs and x.uid not in val_needed:
        val_needed.add(x.uid)
        _collect_val(local_defs[x.uid])

  _collect_val(st_last.value)
  val_prep = [s for s in prefix if isinstance(s, ir.Assign) and s.var.uid in val_needed]
  idx_prep = [s for s in prefix if isinstance(s, ir.Assign) and s.var.uid in idx_needed]
  return prefix, val_prep, idx_prep, st_last


def _emit_store_value_expr(em: CFamilyEmitter, store_ep: ir.Store) -> str:
  value = em.expr(store_ep.value)
  if store_ep.value.type is not store_ep.buf.type.elt and store_ep.value.type.name != store_ep.buf.type.elt.name:
    value = em.pack(em.unpack(value, store_ep.value.type), store_ep.buf.type.elt, store_ep.value.type)
    value = f"(({em.ctype(store_ep.buf.type.elt)})({value}))"
  return value


def _emit_cuda_ldmatrix_x4(
  lines: list[str],
  ptr_expr: str,
  r0: str,
  r1: str,
  r2: str,
  r3: str,
  *,
  trans: bool,
  pad: str,
) -> None:
  op = "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16" if trans else "ldmatrix.sync.aligned.m8n8.x4.shared.b16"
  lines.append(f"{pad}{{")
  lines.append(f"{pad}  const unsigned short* parakeet_lptr = {ptr_expr};")
  lines.append("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800")
  lines.append(f"{pad}  unsigned int parakeet_lsa;")
  lines.append(
    f'{pad}  asm("{{\\n .reg .u64 smem64;\\n cvta.to.shared.u64 smem64, %1;\\n cvt.u32.u64 %0, smem64;\\n}}\\n" : "=r"(parakeet_lsa) : "l"(parakeet_lptr));'
  )
  lines.append(
    f'{pad}  asm volatile("{op} {{%0, %1, %2, %3}}, [%4];\\n" : "=r"({r0}), "=r"({r1}), "=r"({r2}), "=r"({r3}) : "r"(parakeet_lsa));'
  )
  lines.append("#else")
  lines.append(f"{pad}  const int parakeet_w = (int)(parakeet_sgid & 7);")
  lines.append(
    f"{pad}  for (int parakeet_v = 0; parakeet_v < 8; ++parakeet_v) parakeet_ldm_sim[parakeet_w][parakeet_lane][parakeet_v] = parakeet_lptr[parakeet_v];"
  )
  lines.append(f"{pad}  __syncwarp();")
  for m_i, r_dst in enumerate((r0, r1, r2, r3)):
    base = m_i * 8
    if trans:
      lo = f"parakeet_ldm_sim[parakeet_w][{base} + parakeet_tid4 * 2][parakeet_grp]"
      hi = f"parakeet_ldm_sim[parakeet_w][{base} + parakeet_tid4 * 2 + 1][parakeet_grp]"
    else:
      lo = f"parakeet_ldm_sim[parakeet_w][{base} + parakeet_grp][parakeet_tid4 * 2]"
      hi = f"parakeet_ldm_sim[parakeet_w][{base} + parakeet_grp][parakeet_tid4 * 2 + 1]"
    lines.append(f"{pad}  {r_dst} = (unsigned int)({lo}) | ((unsigned int)({hi}) << 16);")
  lines.append(f"{pad}  __syncwarp();")
  lines.append("#endif")
  lines.append(f"{pad}}}")


def _emit_cuda_stmatrix_x4(
  lines: list[str],
  ptr_expr: str,
  r0: str,
  r1: str,
  r2: str,
  r3: str,
  *,
  trans: bool,
  pad: str,
) -> None:
  helper = "parakeet_stmatrix_m8n8_x4_trans" if trans else "parakeet_stmatrix_m8n8_x4"
  lines.append(f"{pad}{{")
  lines.append(f"{pad}  unsigned short* parakeet_sptr = {ptr_expr};")
  lines.append("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900")
  lines.append(f"{pad}  const unsigned int parakeet_ssa = parakeet_cvta_shared_u32(parakeet_sptr);")
  lines.append(f"{pad}  {helper}(parakeet_ssa, {r0}, {r1}, {r2}, {r3});")
  lines.append("#else")
  lines.append(f"{pad}  const int parakeet_w = (int)(parakeet_sgid & 7);")
  for m_i, r_src in enumerate((r0, r1, r2, r3)):
    base = m_i * 8
    lo_v = f"(unsigned short)(({r_src}) & 0xffffu)"
    hi_v = f"(unsigned short)((unsigned int)({r_src}) >> 16)"
    if trans:
      lines.append(f"{pad}  parakeet_stm_sim[parakeet_w][{base} + parakeet_tid4 * 2][parakeet_grp] = {lo_v};")
      lines.append(f"{pad}  parakeet_stm_sim[parakeet_w][{base} + parakeet_tid4 * 2 + 1][parakeet_grp] = {hi_v};")
    else:
      lines.append(f"{pad}  parakeet_stm_sim[parakeet_w][{base} + parakeet_grp][parakeet_tid4 * 2] = {lo_v};")
      lines.append(f"{pad}  parakeet_stm_sim[parakeet_w][{base} + parakeet_grp][parakeet_tid4 * 2 + 1] = {hi_v};")
  lines.append(f"{pad}  __syncwarp();")
  lines.append(f"{pad}  parakeet_copy_16b(parakeet_sptr, &parakeet_stm_sim[parakeet_w][parakeet_lane][0]);")
  lines.append(f"{pad}  __syncwarp();")
  lines.append("#endif")
  lines.append(f"{pad}}}")


def _emit_cuda_mma_m16n8k16(
  lines: list[str],
  mma_dtype: str,
  rm: int,
  rn: int,
  pad: str,
) -> None:
  ptx_ty = "f16" if mma_dtype == "float16" else "bf16"
  unpack = "parakeet_f16_to_f32" if mma_dtype == "float16" else "parakeet_bf16_to_f32"
  c0, c1, c2, c3 = (
    f"parakeet_c[{rm}][{rn}][0]",
    f"parakeet_c[{rm}][{rn}][1]",
    f"parakeet_c[{rm}][{rn}][2]",
    f"parakeet_c[{rm}][{rn}][3]",
  )
  a0, a1, a2, a3 = f"parakeet_fa[{rm}][0]", f"parakeet_fa[{rm}][1]", f"parakeet_fa[{rm}][2]", f"parakeet_fa[{rm}][3]"
  b0, b1 = f"parakeet_fb[{rn}][0]", f"parakeet_fb[{rn}][1]"
  lines.append("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800")
  lines.append(
    f'{pad}asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.{ptx_ty}.{ptx_ty}.f32 '
    f'{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%10, %11, %12, %13}};\\n" '
    f': "=f"({c0}), "=f"({c1}), "=f"({c2}), "=f"({c3}) '
    f': "r"({a0}), "r"({a1}), "r"({a2}), "r"({a3}), "r"({b0}), "r"({b1}), '
    f'"f"({c0}), "f"({c1}), "f"({c2}), "f"({c3}));'
  )
  lines.append("#else")
  lines.append(f"{pad}{{")
  lines.append(f"{pad}  const int parakeet_w = (int)(parakeet_sgid & 7);")
  lines.append(
    f"{pad}  parakeet_mma_a[parakeet_w][parakeet_grp    ][parakeet_tid4 * 2    ] = {unpack}((unsigned short)({a0} & 0xffffu));"
  )
  lines.append(
    f"{pad}  parakeet_mma_a[parakeet_w][parakeet_grp    ][parakeet_tid4 * 2 + 1] = {unpack}((unsigned short)({a0} >> 16));"
  )
  lines.append(
    f"{pad}  parakeet_mma_a[parakeet_w][parakeet_grp + 8][parakeet_tid4 * 2    ] = {unpack}((unsigned short)({a1} & 0xffffu));"
  )
  lines.append(
    f"{pad}  parakeet_mma_a[parakeet_w][parakeet_grp + 8][parakeet_tid4 * 2 + 1] = {unpack}((unsigned short)({a1} >> 16));"
  )
  lines.append(
    f"{pad}  parakeet_mma_a[parakeet_w][parakeet_grp    ][parakeet_tid4 * 2 + 8] = {unpack}((unsigned short)({a2} & 0xffffu));"
  )
  lines.append(
    f"{pad}  parakeet_mma_a[parakeet_w][parakeet_grp    ][parakeet_tid4 * 2 + 9] = {unpack}((unsigned short)({a2} >> 16));"
  )
  lines.append(
    f"{pad}  parakeet_mma_a[parakeet_w][parakeet_grp + 8][parakeet_tid4 * 2 + 8] = {unpack}((unsigned short)({a3} & 0xffffu));"
  )
  lines.append(
    f"{pad}  parakeet_mma_a[parakeet_w][parakeet_grp + 8][parakeet_tid4 * 2 + 9] = {unpack}((unsigned short)({a3} >> 16));"
  )
  lines.append(
    f"{pad}  parakeet_mma_b[parakeet_w][parakeet_tid4 * 2    ][parakeet_grp] = {unpack}((unsigned short)({b0} & 0xffffu));"
  )
  lines.append(
    f"{pad}  parakeet_mma_b[parakeet_w][parakeet_tid4 * 2 + 1][parakeet_grp] = {unpack}((unsigned short)({b0} >> 16));"
  )
  lines.append(
    f"{pad}  parakeet_mma_b[parakeet_w][parakeet_tid4 * 2 + 8][parakeet_grp] = {unpack}((unsigned short)({b1} & 0xffffu));"
  )
  lines.append(
    f"{pad}  parakeet_mma_b[parakeet_w][parakeet_tid4 * 2 + 9][parakeet_grp] = {unpack}((unsigned short)({b1} >> 16));"
  )
  lines.append(f"{pad}  __syncwarp();")
  lines.append(f"{pad}  for (int parakeet_mk = 0; parakeet_mk < 16; ++parakeet_mk) {{")
  lines.append(
    f"{pad}    {c0} += parakeet_mma_a[parakeet_w][parakeet_grp    ][parakeet_mk] * parakeet_mma_b[parakeet_w][parakeet_mk][parakeet_tid4 * 2    ];"
  )
  lines.append(
    f"{pad}    {c1} += parakeet_mma_a[parakeet_w][parakeet_grp    ][parakeet_mk] * parakeet_mma_b[parakeet_w][parakeet_mk][parakeet_tid4 * 2 + 1];"
  )
  lines.append(
    f"{pad}    {c2} += parakeet_mma_a[parakeet_w][parakeet_grp + 8][parakeet_mk] * parakeet_mma_b[parakeet_w][parakeet_mk][parakeet_tid4 * 2    ];"
  )
  lines.append(
    f"{pad}    {c3} += parakeet_mma_a[parakeet_w][parakeet_grp + 8][parakeet_mk] * parakeet_mma_b[parakeet_w][parakeet_mk][parakeet_tid4 * 2 + 1];"
  )
  lines.append(f"{pad}  }}")
  lines.append(f"{pad}  __syncwarp();")
  lines.append(f"{pad}}}")
  lines.append("#endif")


def _extract_plan_mn_hints(plan: ir.SharedTilePlan) -> tuple[int | None, int | None]:
  m_hi, n_hi, _ = _plan_dim_bounds(plan)
  return m_hi, n_hi


def _plan_dim_bounds(plan: ir.SharedTilePlan) -> tuple[int | None, int | None, int | None]:
  m_hi = int(plan.shape[-2].value) if isinstance(plan.shape[-2], ir.Const) else None
  n_hi = int(plan.shape[-1].value) if isinstance(plan.shape[-1], ir.Const) else None
  k_hi = int(plan.reduce.shape[0].value) if isinstance(plan.reduce.shape[0], ir.Const) else None
  if plan.dim_hints is not None:
    mh, nh, kh = plan.dim_hints
    if m_hi is None and mh.hi is not None:
      m_hi = mh.hi
    if n_hi is None and nh.hi is not None:
      n_hi = nh.hi
    if k_hi is None and kh.hi is not None:
      k_hi = kh.hi
  return m_hi, n_hi, k_hi


def _pick_cuda_wmma_swiz(fast_dim: int, is_half_mma: bool) -> tuple[int, int]:
  if is_half_mma:
    if fast_dim >= 64 and fast_dim % 64 == 0:
      return 64, fast_dim
    if fast_dim == 32:
      return 32, fast_dim
    return 0, fast_dim + 8
  if fast_dim >= 32 and fast_dim % 32 == 0:
    return 1, fast_dim
  return 0, fast_dim + 4


def _effective_cuda_pipeline_profile(profile: TargetProfile | None, max_shared_mem_bytes: int) -> TargetProfile:
  if profile is None:
    smem = max(int(max_shared_mem_bytes), STATIC_CUDA_SHARED_LIMIT)
    return replace(TargetProfile.for_cuda_arch((8, 0), shared_mem_bytes=smem), optin_shared_mem_bytes=smem)
  eff_smem = profile.effective_shared_mem_bytes(optin=True)
  if max_shared_mem_bytes > 0 and (eff_smem <= 0 or max_shared_mem_bytes < eff_smem):
    return replace(
      profile,
      shared_mem_bytes=min(profile.shared_mem_bytes, max_shared_mem_bytes)
      if profile.shared_mem_bytes > 0
      else max_shared_mem_bytes,
      optin_shared_mem_bytes=min(profile.optin_shared_mem_bytes, max_shared_mem_bytes)
      if profile.optin_shared_mem_bytes > 0
      else max_shared_mem_bytes,
    )
  return profile


def _plan_cuda_wmma_pipeline(
  plan: ir.SharedTilePlan,
  row_idx: int,
  col_idx: int,
  vcfg: tuple[int, int, int, int, int, int, int, int],
  *,
  mma_dtype: str,
  max_shared_mem_bytes: int,
  profile: TargetProfile | None = None,
):
  is_half_mma = mma_dtype in ("float16", "bfloat16")
  elem_bytes = 2 if is_half_mma else 4
  st_row = plan.stages[row_idx]
  st_col = plan.stages[col_idx]
  a_col_major = _stage_prefers_dim0_fast(st_row)
  b_col_major = not _stage_prefers_dim0_fast(st_col)
  bm, bn, bk, wm, wn, r_m, r_n, threads = vcfg

  eff_prof = _effective_cuda_pipeline_profile(profile, max_shared_mem_bytes)
  eff_total_smem = eff_prof.effective_shared_mem_bytes(optin=True)
  if eff_total_smem <= 0:
    eff_total_smem = max(int(max_shared_mem_bytes), STATIC_CUDA_SHARED_LIMIT)
  _, eff_barrier = _resolve_async_pipeline_caps(eff_prof)
  mbar_meta = 64 if eff_barrier == "mbarrier" else 0

  if threads >= 256 or (bm * bn) >= 128 * 128:
    target_ctas = 1
  elif (bm * bn) <= 32 * 64:
    target_ctas = 4
  elif (bm * bn) <= 64 * 64:
    target_ctas = 3
  else:
    target_ctas = 2

  def _stage_geom(cur_bk: int):
    a_s, a_f = (cur_bk, bm) if a_col_major else (bm, cur_bk)
    b_s, b_f = (bn, cur_bk) if b_col_major else (cur_bk, bn)
    a_sw, a_st = _pick_cuda_wmma_swiz(a_f, is_half_mma)
    b_sw, b_st = _pick_cuda_wmma_swiz(b_f, is_half_mma)
    return a_s, a_f, b_s, b_f, a_sw, a_st, b_sw, b_st, (a_s * a_st + b_s * b_st) * elem_bytes

  a_slow, a_fast, b_slow, b_fast, a_swiz_mode, a_stride, b_swiz_mode, b_stride, in_stage_bytes = _stage_geom(bk)
  min_bk = 32 if is_half_mma else 16
  if eff_total_smem < mbar_meta + 2 * in_stage_bytes and bk > min_bk:
    bk = min_bk
    a_slow, a_fast, b_slow, b_fast, a_swiz_mode, a_stride, b_swiz_mode, b_stride, in_stage_bytes = _stage_geom(bk)

  k_const = int(plan.reduce.shape[0].value) if isinstance(plan.reduce.shape[0], ir.Const) else None
  k_tiles_hint = max(1, (k_const + bk - 1) // bk) if (k_const is not None and k_const > 0) else None
  acc_cols = bn if eff_prof.tmem_columns > 0 else 0

  budget = choose_pipeline_budget(
    eff_prof,
    in_stage_bytes,
    meta_bytes=mbar_meta,
    acc_cols=acc_cols,
    k_tiles_hint=k_tiles_hint,
    target_ctas_per_sm=target_ctas,
    allow_dynamic_smem=True,
  )
  raw_ab_bytes = budget.in_stages * in_stage_bytes
  if budget.use_dynamic_smem or (
    not is_half_mma and budget.in_stages >= 3 and raw_ab_bytes >= STATIC_CUDA_SHARED_LIMIT
  ):
    dynamic_smem_bytes = raw_ab_bytes
  else:
    dynamic_smem_bytes = 0
  return (
    bm,
    bn,
    bk,
    wm,
    wn,
    r_m,
    r_n,
    threads,
    a_col_major,
    b_col_major,
    a_slow,
    a_fast,
    b_slow,
    b_fast,
    a_swiz_mode,
    a_stride,
    b_swiz_mode,
    b_stride,
    budget,
    dynamic_smem_bytes,
  )


def _plan_tma_cluster_for_shared_tile(
  plan: ir.SharedTilePlan,
  profile: TargetProfile | None,
  bm: int,
  bn: int,
  threads: int,
  stage_checks: list[tuple[ir.TileStage, tuple[ir.Var, list[ir.Stmt], ir.Expr] | None, int, int, int]],
  *,
  allow_tmem: bool = False,
) -> tuple[ClusterPlan, WarpRolePlan, bool] | None:
  if profile is None or profile.kind != "cuda" or profile.async_copy_kind != "tma":
    return None
  m_e, n_e = plan.shape[-2], plan.shape[-1]
  tiles_m = max(1, (int(m_e.value) + bm - 1) // bm) if isinstance(m_e, ir.Const) else None
  tiles_n = max(1, (int(n_e.value) + bn - 1) // bn) if isinstance(n_e, ir.Const) else None
  tma_ok = (
    bool(stage_checks)
    and len(stage_checks) <= MAX_TMA_OPS
    and all(
      stage_supports_tma(
        st,
        uload,
        tma_swizzle_for_bytes(fdim * ebytes),
        box_shape=(fdim, sdim),
        smem_elem_bytes=ebytes,
      )
      for st, uload, fdim, sdim, ebytes in stage_checks
    )
  )
  if not tma_ok:
    return ClusterPlan(1, 1), choose_warp_role_plan(None, default_threads=threads), False
  cplan = choose_cluster_plan(profile, tiles_m=tiles_m, tiles_n=tiles_n, allow_2d=True)
  wroles = choose_warp_role_plan(
    profile,
    default_threads=threads,
    compute_warpgroups=max(1, (int(threads) // 32) // 4),
    allow_tmem=allow_tmem,
  )
  return cplan, wroles, True


def _resolve_cuda_epilogue_plan(
  plan: ir.SharedTilePlan,
  fold: ir.Fold,
  pure_ep: tuple[list[ir.Stmt], ir.Store] | None,
  split_k_enabled: bool,
  mma_atom,
  bm: int,
  bn: int,
  warp_n: int,
  dead_smem_bytes: int,
  profile: TargetProfile | None,
):
  epilogue_before = _collect_epilogue_before(plan.before, plan.after)
  epilogue_stmts = epilogue_before + plan.after
  i_var, j_var = plan.index[-2], plan.index[-1]

  m_div_bm = isinstance(plan.shape[-2], ir.Const) and int(plan.shape[-2].value) % bm == 0
  n_div_bn = isinstance(plan.shape[-1], ir.Const) and int(plan.shape[-1].value) % bn == 0
  if plan.dim_hints is not None:
    mh, nh, _kh = plan.dim_hints
    m_div_bm = m_div_bm or mh.divisible_by(bm)
    n_div_bn = n_div_bn or nh.divisible_by(bn)
  ep_full = m_div_bm and n_div_bn
  m_hi, n_hi = _extract_plan_mn_hints(plan)

  lowp_ep = _match_lowp_unit_stride_epilogue(epilogue_stmts, fold, i_var, j_var)
  can_vec2_f32 = (
    ep_full
    and mma_atom.vec2_epilogue_contiguous
    and pure_ep is not None
    and len(pure_ep[0]) == 0
    and pure_ep[1].buf.type.elt == Float32
    and isinstance(pure_ep[1].value, ir.Var)
    and pure_ep[1].value.uid == fold.result.uid
    and _expr_has_unit_stride_in(pure_ep[1].index, j_var, forbidden_uids={fold.result.uid})
  )
  fused_vec2_f32: tuple[list[ir.Stmt], ir.Store] | None = None
  if ep_full and mma_atom.vec2_epilogue_contiguous and not can_vec2_f32 and not split_k_enabled:
    non_cmt = [s for s in epilogue_stmts if not isinstance(s, ir.Comment)]
    if (
      non_cmt
      and isinstance(non_cmt[-1], ir.Store)
      and non_cmt[-1].atomic is None
      and non_cmt[-1].atomic_fold is None
      and non_cmt[-1].buf.type.elt == Float32
      and all(isinstance(s, ir.Assign) for s in non_cmt[:-1])
    ):
      st_last = non_cmt[-1]
      reserved = {fold.result.uid, i_var.uid, j_var.uid}
      ldefs, reassigned = _collect_safe_local_defs(non_cmt[:-1], reserved)
      reads_dst = any(
        isinstance(e, ir.Load) and e.buf.uid == st_last.buf.uid
        for s in non_cmt
        for ex in ir.stmt_exprs(s)
        for e in ir.walk_expr(ex)
      )
      if (
        not reads_dst
        and not (reserved & reassigned)
        and _expr_has_unit_stride_in(st_last.index, j_var, ldefs, forbidden_uids={fold.result.uid} | reassigned)
      ):
        fused_vec2_f32 = (non_cmt[:-1], st_last)

  if lowp_ep is not None:
    out_dtype, has_sl, unit_n, pure_f32 = lowp_ep[3].buf.type.elt.name, True, True, False
  elif can_vec2_f32:
    out_dtype, has_sl, unit_n, pure_f32 = "float32", True, True, True
  elif fused_vec2_f32 is not None:
    out_dtype, has_sl, unit_n, pure_f32 = "float32", True, True, False
  else:
    non_cmt_all = [s for s in epilogue_stmts if not isinstance(s, ir.Comment)]
    last_st = non_cmt_all[-1] if (non_cmt_all and isinstance(non_cmt_all[-1], ir.Store)) else None
    out_dtype = last_st.buf.type.elt.name if last_st is not None else "float32"
    has_sl = unit_n = pure_f32 = False

  epi_strat = choose_epilogue_strategy(
    out_dtype,
    bm,
    bn,
    dead_smem_bytes,
    profile=profile,
    unit_stride_n=unit_n,
    split_k_enabled=split_k_enabled,
    m_hint=m_hi,
    n_hint=n_hi,
    ep_full=ep_full,
    vec2_contiguous=mma_atom.vec2_epilogue_contiguous,
    has_straight_line_store=has_sl,
    pure_f32_store=pure_f32,
    warp_n=warp_n,
  )
  return epi_strat, epilogue_stmts, lowp_ep, can_vec2_f32, fused_vec2_f32, m_div_bm, n_div_bn


def _emit_cuda_lowp_epilogue(
  em: CFamilyEmitter,
  lines: list[str],
  epi_strat: EpilogueStrategy,
  lowp_ep: tuple[list[ir.Stmt], list[ir.Stmt], list[ir.Stmt], ir.Store],
  fold: ir.Fold,
  i_var: ir.Var,
  j_var: ir.Var,
  skip_ep: set[int],
  mma_atom,
  *,
  bm: int,
  bn: int,
  warp_m: int,
  warp_n: int,
  r_m: int,
  r_n: int,
  n_tiles_8: int,
  threads: int,
  m_div_bm: bool,
  n_div_bn: bool,
  use_dyn_smem: bool,
  idx_t: str,
) -> None:
  prefix_ep, val_prep, idx_prep, store_ep = lowp_ep
  st_buf = em.data(store_ep.buf)
  st_idx = em.expr(store_ep.index)
  st_val = _emit_store_value_expr(em, store_ep)
  ep_full = m_div_bm and n_div_bn
  warp_m_base = f"parakeet_i0 + parakeet_sg_m * {warp_m}"
  warp_n_base = f"parakeet_j0 + parakeet_sg_n * {warp_n}"

  if epi_strat.mode == "paired_vec32":
    align_mask = (epi_strat.store_atom.align_bytes - 1) if epi_strat.store_atom is not None else 3
    ep_coords = mma_atom.c_coord_exprs(warp_m_base, warp_n_base, "parakeet_rm", "parakeet_rn", 0)
    assert ep_coords is not None
    ep_r0, ep_c0 = ep_coords
    lines.append("  #pragma unroll")
    lines.append(f"  for (int parakeet_rm = 0; parakeet_rm < {r_m}; ++parakeet_rm) {{")
    lines.append("    #pragma unroll")
    lines.append(f"    for (int parakeet_rn = 0; parakeet_rn < {n_tiles_8}; ++parakeet_rn) {{")
    lines.append(f"      const {idx_t} parakeet_jb = {ep_c0};")
    lines.append("      #pragma unroll")
    lines.append("      for (int parakeet_er = 0; parakeet_er < 2; ++parakeet_er) {")
    lines.append(f"        const {idx_t} {i_var.name} = {ep_r0} + (parakeet_er << 3);")
    if ep_full:
      lines.append("        unsigned short parakeet_v0, parakeet_v1;")
      lines.append(f"        {idx_t} parakeet_ep_off;")
      lines.append("        {")
      lines.append(f"          const {idx_t} {j_var.name} = parakeet_jb;")
      lines.append(f"          const float {fold.result.name} = parakeet_c[parakeet_rm][parakeet_rn][parakeet_er * 2];")
      _emit_decl_locals(em, prefix_ep, skip_ep, lines, "          ")
      em.block(prefix_ep, lines, 5)
      lines.append(f"          parakeet_ep_off = ({idx_t})({st_idx});")
      lines.append(f"          parakeet_v0 = (unsigned short)({st_val});")
      lines.append("        }")
      lines.append("        {")
      lines.append(f"          const {idx_t} {j_var.name} = parakeet_jb + 1;")
      lines.append(
        f"          const float {fold.result.name} = parakeet_c[parakeet_rm][parakeet_rn][parakeet_er * 2 + 1];"
      )
      _emit_decl_locals(em, val_prep, skip_ep, lines, "          ")
      em.block(val_prep, lines, 5)
      lines.append(f"          parakeet_v1 = (unsigned short)({st_val});")
      lines.append("        }")
      lines.append(f"        unsigned short* parakeet_dp = &{st_buf}[parakeet_ep_off];")
      lines.append(f"        if ((((unsigned long long)parakeet_dp) & {align_mask}ULL) == 0ULL) {{")
      lines.append(
        "          parakeet_store_u32_to_u16(parakeet_dp, (unsigned int)parakeet_v0 | ((unsigned int)parakeet_v1 << 16));"
      )
      lines.append("        } else {")
      lines.append("          parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
      lines.append("        }")
    else:
      lines.append(f"        if ({i_var.name} < parakeet_M && parakeet_jb < parakeet_N) {{")
      lines.append("          unsigned short parakeet_v0;")
      lines.append(f"          {idx_t} parakeet_ep_off;")
      lines.append("          {")
      lines.append(f"            const {idx_t} {j_var.name} = parakeet_jb;")
      lines.append(
        f"            const float {fold.result.name} = parakeet_c[parakeet_rm][parakeet_rn][parakeet_er * 2];"
      )
      _emit_decl_locals(em, prefix_ep, skip_ep, lines, "            ")
      em.block(prefix_ep, lines, 6)
      lines.append(f"            parakeet_ep_off = ({idx_t})({st_idx});")
      lines.append(f"            parakeet_v0 = (unsigned short)({st_val});")
      lines.append("          }")
      lines.append(f"          unsigned short* parakeet_dp = &{st_buf}[parakeet_ep_off];")
      lines.append("          if (parakeet_jb + 1 < parakeet_N) {")
      lines.append("            unsigned short parakeet_v1;")
      lines.append("            {")
      lines.append(f"              const {idx_t} {j_var.name} = parakeet_jb + 1;")
      lines.append(
        f"              const float {fold.result.name} = parakeet_c[parakeet_rm][parakeet_rn][parakeet_er * 2 + 1];"
      )
      _emit_decl_locals(em, val_prep, skip_ep, lines, "              ")
      em.block(val_prep, lines, 7)
      lines.append(f"              parakeet_v1 = (unsigned short)({st_val});")
      lines.append("            }")
      lines.append(f"            if ((((unsigned long long)parakeet_dp) & {align_mask}ULL) == 0ULL) {{")
      lines.append(
        "              parakeet_store_u32_to_u16(parakeet_dp, (unsigned int)parakeet_v0 | ((unsigned int)parakeet_v1 << 16));"
      )
      lines.append("            } else {")
      lines.append("              parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
      lines.append("            }")
      lines.append("          } else {")
      lines.append("            parakeet_dp[0] = parakeet_v0;")
      lines.append("          }")
      lines.append("        }")
    lines.append("      }")
    lines.append("    }")
    lines.append("  }")
    return

  epi_n = epi_strat.epi_n
  epi_stride = epi_strat.smem_stride
  epi_swiz = epi_strat.swizzle if epi_strat.swizzle is not None else SwizzleSpec.identity(elem_bytes=2, fast_dim=epi_n)
  n_subtiles = bn // epi_n
  is_tma = epi_strat.mode == "smem_tma_pipelined"
  sh_epi_src = "(unsigned short*)parakeet_dyn_smem" if use_dyn_smem else "(unsigned short*)parakeet_sh_pool"
  ep_coords = mma_atom.c_coord_exprs(warp_m_base, warp_n_base, "parakeet_rm", "(parakeet_rp * 2)", 0)
  assert ep_coords is not None
  ep_r0, ep_c0 = ep_coords

  def _emit_reg_eval_and_smem_store(sh_ptr_name: str, sub_n0_expr: str | None, pad_base: str) -> None:
    ind_base = len(pad_base) // 2
    lines.append(f"{pad_base}#pragma unroll")
    lines.append(f"{pad_base}for (int parakeet_rm = 0; parakeet_rm < {r_m}; ++parakeet_rm) {{")
    lines.append(f"{pad_base}  #pragma unroll")
    lines.append(f"{pad_base}  for (int parakeet_rp = 0; parakeet_rp < {r_n}; ++parakeet_rp) {{")
    if sub_n0_expr is not None:
      lines.append(f"{pad_base}    const {idx_t} parakeet_wn_off = parakeet_sg_n * {warp_n} + parakeet_rp * 16;")
      lines.append(
        f"{pad_base}    if (parakeet_wn_off >= {sub_n0_expr} && parakeet_wn_off < {sub_n0_expr} + {epi_n}) {{"
      )
      p_in = pad_base + "      "
      i_in = ind_base + 3
      lines.append(f"{p_in}const {idx_t} parakeet_smem_c_tile = parakeet_wn_off - {sub_n0_expr};")
    else:
      p_in = pad_base + "    "
      i_in = ind_base + 2
      lines.append(f"{p_in}const {idx_t} parakeet_smem_c_tile = parakeet_sg_n * {warp_n} + parakeet_rp * 16;")
    lines.append(f"{p_in}const {idx_t} parakeet_ep_r0 = {ep_r0};")
    lines.append(f"{p_in}const {idx_t} parakeet_ep_c0 = {ep_c0};")
    lines.append(f"{p_in}unsigned short parakeet_ev[4][2];")
    lines.append(f"{p_in}#pragma unroll")
    lines.append(f"{p_in}for (int parakeet_hn = 0; parakeet_hn < 2; ++parakeet_hn) {{")
    lines.append(f"{p_in}  #pragma unroll")
    lines.append(f"{p_in}  for (int parakeet_er = 0; parakeet_er < 2; ++parakeet_er) {{")
    lines.append(f"{p_in}    #pragma unroll")
    lines.append(f"{p_in}    for (int parakeet_el = 0; parakeet_el < 2; ++parakeet_el) {{")
    lines.append(f"{p_in}      const {idx_t} {i_var.name} = parakeet_ep_r0 + (parakeet_er << 3);")
    lines.append(f"{p_in}      const {idx_t} {j_var.name} = parakeet_ep_c0 + (parakeet_hn << 3) + parakeet_el;")
    lines.append(f"{p_in}      unsigned short parakeet_out_v = 0u;")
    if not ep_full:
      lines.append(f"{p_in}      if ({i_var.name} < parakeet_M && {j_var.name} < parakeet_N) {{")
      p_ev = p_in + "        "
      i_ev = i_in + 4
    else:
      p_ev = p_in + "      "
      i_ev = i_in + 3
    lines.append(
      f"{p_ev}const float {fold.result.name} = parakeet_c[parakeet_rm][parakeet_rp * 2 + parakeet_hn][parakeet_er * 2 + parakeet_el];"
    )
    _emit_decl_locals(em, val_prep, skip_ep, lines, p_ev)
    em.block(val_prep, lines, i_ev)
    lines.append(f"{p_ev}parakeet_out_v = (unsigned short)({st_val});")
    if not ep_full:
      lines.append(f"{p_in}      }}")
    lines.append(f"{p_in}      parakeet_ev[parakeet_hn * 2 + parakeet_er][parakeet_el] = parakeet_out_v;")
    lines.append(f"{p_in}    }}")
    lines.append(f"{p_in}  }}")
    lines.append(f"{p_in}}}")
    lines.append(
      f"{p_in}const unsigned int parakeet_r0 = (unsigned int)parakeet_ev[0][0] | ((unsigned int)parakeet_ev[0][1] << 16);"
    )
    lines.append(
      f"{p_in}const unsigned int parakeet_r1 = (unsigned int)parakeet_ev[1][0] | ((unsigned int)parakeet_ev[1][1] << 16);"
    )
    lines.append(
      f"{p_in}const unsigned int parakeet_r2 = (unsigned int)parakeet_ev[2][0] | ((unsigned int)parakeet_ev[2][1] << 16);"
    )
    lines.append(
      f"{p_in}const unsigned int parakeet_r3 = (unsigned int)parakeet_ev[3][0] | ((unsigned int)parakeet_ev[3][1] << 16);"
    )
    if epi_strat.use_stmatrix:
      lines.append(
        f"{p_in}const {idx_t} parakeet_sr = parakeet_sg_m * {warp_m} + parakeet_rm * 16 + (parakeet_lane & 15);"
      )
      lines.append(f"{p_in}const {idx_t} parakeet_sc = parakeet_smem_c_tile + ((parakeet_lane >> 4) << 3);")
      col_e = epi_swiz.c_col_expr("parakeet_sr", "parakeet_sc")
      ptr_e = f"&{sh_ptr_name}[parakeet_sr * {epi_stride} + {col_e}]"
      _emit_cuda_stmatrix_x4(
        lines, ptr_e, "parakeet_r0", "parakeet_r1", "parakeet_r2", "parakeet_r3", trans=False, pad=p_in
      )
    else:
      lines.append(
        f"{p_in}const {idx_t} parakeet_smem_r0 = parakeet_sg_m * {warp_m} + parakeet_rm * 16 + parakeet_grp;"
      )
      lines.append(f"{p_in}const {idx_t} parakeet_smem_r1 = parakeet_smem_r0 + 8;")
      lines.append(f"{p_in}const {idx_t} parakeet_smem_c0 = parakeet_smem_c_tile + (parakeet_tid4 << 1);")
      lines.append(f"{p_in}const {idx_t} parakeet_smem_c1 = parakeet_smem_c0 + 8;")
      c00 = epi_swiz.c_col_expr("parakeet_smem_r0", "parakeet_smem_c0")
      c10 = epi_swiz.c_col_expr("parakeet_smem_r1", "parakeet_smem_c0")
      c01 = epi_swiz.c_col_expr("parakeet_smem_r0", "parakeet_smem_c1")
      c11 = epi_swiz.c_col_expr("parakeet_smem_r1", "parakeet_smem_c1")
      lines.append(
        f"{p_in}parakeet_store_u32_to_u16(&{sh_ptr_name}[parakeet_smem_r0 * {epi_stride} + {c00}], parakeet_r0);"
      )
      lines.append(
        f"{p_in}parakeet_store_u32_to_u16(&{sh_ptr_name}[parakeet_smem_r1 * {epi_stride} + {c10}], parakeet_r1);"
      )
      lines.append(
        f"{p_in}parakeet_store_u32_to_u16(&{sh_ptr_name}[parakeet_smem_r0 * {epi_stride} + {c01}], parakeet_r2);"
      )
      lines.append(
        f"{p_in}parakeet_store_u32_to_u16(&{sh_ptr_name}[parakeet_smem_r1 * {epi_stride} + {c11}], parakeet_r3);"
      )
    if sub_n0_expr is not None:
      lines.append(f"{pad_base}    }}")
    lines.append(f"{pad_base}  }}")
    lines.append(f"{pad_base}}}")

  lines.append("  parakeet_cp_async_wait();")
  lines.append("  __syncthreads();")
  lines.append("  {")
  lines.append(f"    unsigned short* parakeet_sh_epi = {sh_epi_src};")

  if is_tma:
    epi_stage_elts = bm * epi_stride
    lines.append(f"    constexpr int PARAKEET_EPI_STAGES = {epi_strat.epi_stages};")
    lines.append("    #pragma unroll")
    lines.append(f"    for (int parakeet_sub = 0; parakeet_sub < {n_subtiles}; ++parakeet_sub) {{")
    lines.append("      const int parakeet_epi_stage = parakeet_sub & (PARAKEET_EPI_STAGES - 1);")
    lines.append(f"      const {idx_t} parakeet_sub_n0 = ({idx_t})parakeet_sub * {epi_n}LL;")
    lines.append(f"      unsigned short* parakeet_sh_stg = parakeet_sh_epi + parakeet_epi_stage * {epi_stage_elts};")
    _emit_reg_eval_and_smem_store("parakeet_sh_stg", "parakeet_sub_n0", "      ")
    lines.append("      parakeet_fence_proxy_async_shared();")
    lines.append(f"      parakeet_bar_sync(1, {threads});")
    lines.append(f"      for ({idx_t} parakeet_er = parakeet_tid; parakeet_er < {bm}; parakeet_er += {threads}) {{")
    lines.append(f"        const {idx_t} {i_var.name} = parakeet_i0 + parakeet_er;")
    lines.append(f"        const {idx_t} {j_var.name} = parakeet_j0 + parakeet_sub_n0;")
    if ep_full:
      p_fl, i_fl = "        ", 4
    else:
      conds = []
      if not m_div_bm:
        conds.append(f"{i_var.name} < parakeet_M")
      if not n_div_bn:
        conds.append(f"{j_var.name} < parakeet_N")
      lines.append(f"        if ({' && '.join(conds)}) {{")
      p_fl, i_fl = "          ", 5
    _emit_decl_locals(em, idx_prep, {i_var.uid, j_var.uid}, lines, p_fl)
    em.block(idx_prep, lines, i_fl)
    lines.append(f"{p_fl}const {idx_t} parakeet_ep_off = ({idx_t})({st_idx});")
    lines.append(f"{p_fl}unsigned short* parakeet_gptr = &{st_buf}[parakeet_ep_off];")
    lines.append(f"{p_fl}const unsigned short* parakeet_sptr = &parakeet_sh_stg[parakeet_er * {epi_stride}];")
    if n_div_bn:
      lines.append(f"{p_fl}if ((((unsigned long long)parakeet_gptr) & 15ULL) == 0ULL) {{")
      lines.append(f"{p_fl}  parakeet_cp_async_bulk_s2g(parakeet_gptr, parakeet_sptr, {epi_n * 2}u);")
      lines.append(f"{p_fl}}} else {{")
      lines.append(f"{p_fl}  parakeet_copy_u16(parakeet_gptr, parakeet_sptr, {epi_n}LL);")
      lines.append(f"{p_fl}}}")
    else:
      lines.append(
        f"{p_fl}if (({j_var.name} + {epi_n} <= parakeet_N) && ((((unsigned long long)parakeet_gptr) & 15ULL) == 0ULL)) {{"
      )
      lines.append(f"{p_fl}  parakeet_cp_async_bulk_s2g(parakeet_gptr, parakeet_sptr, {epi_n * 2}u);")
      lines.append(f"{p_fl}}} else {{")
      lines.append(
        f"{p_fl}  const {idx_t} parakeet_rem = (parakeet_N - {j_var.name} < {epi_n}) ? (parakeet_N - {j_var.name}) : {epi_n};"
      )
      lines.append(f"{p_fl}  parakeet_copy_u16(parakeet_gptr, parakeet_sptr, (long long)parakeet_rem);")
      lines.append(f"{p_fl}}}")
    if not ep_full:
      lines.append("        }")
    lines.append("      }")
    lines.append("      parakeet_cp_async_bulk_commit_group();")
    lines.append("      parakeet_cp_async_bulk_wait_group_read<PARAKEET_EPI_STAGES - 1>();")
    lines.append(f"      parakeet_bar_sync(2, {threads});")
    lines.append("    }")
    lines.append("    parakeet_cp_async_bulk_wait_group_read<0>();")
    lines.append("    __syncthreads();")
    lines.append("  }")
    return

  chunks_per_row = epi_n // 8
  chunks_shift = chunks_per_row.bit_length() - 1
  total_chunks = bm * chunks_per_row
  if n_subtiles > 1:
    lines.append("    #pragma unroll")
    lines.append(f"    for (int parakeet_sub = 0; parakeet_sub < {n_subtiles}; ++parakeet_sub) {{")
    lines.append("      if (parakeet_sub > 0) __syncthreads();")
    lines.append(f"      const {idx_t} parakeet_sub_n0 = ({idx_t})parakeet_sub * {epi_n}LL;")
    pad_s, sub_e, j_sub_prefix = "      ", "parakeet_sub_n0", "parakeet_sub_n0 + "
  else:
    pad_s, sub_e, j_sub_prefix = "    ", None, ""

  _emit_reg_eval_and_smem_store("parakeet_sh_epi", sub_e, pad_s)
  lines.append(f"{pad_s}__syncthreads();")
  lines.append(
    f"{pad_s}for ({idx_t} parakeet_ec = parakeet_tid; parakeet_ec < {total_chunks}; parakeet_ec += {threads}) {{"
  )
  lines.append(f"{pad_s}  const {idx_t} parakeet_er = parakeet_ec >> {chunks_shift};")
  lines.append(f"{pad_s}  const {idx_t} parakeet_ec8 = (parakeet_ec & {chunks_per_row - 1}) << 3;")
  lines.append(f"{pad_s}  const {idx_t} {i_var.name} = parakeet_i0 + parakeet_er;")
  lines.append(f"{pad_s}  const {idx_t} {j_var.name} = parakeet_j0 + {j_sub_prefix}parakeet_ec8;")
  if ep_full:
    p_fl = pad_s + "  "
    i_fl = len(p_fl) // 2
  else:
    conds = []
    if not m_div_bm:
      conds.append(f"{i_var.name} < parakeet_M")
    if not n_div_bn:
      conds.append(f"{j_var.name} < parakeet_N")
    lines.append(f"{pad_s}  if ({' && '.join(conds)}) {{")
    p_fl = pad_s + "    "
    i_fl = len(p_fl) // 2
  fl_col = epi_swiz.c_col_expr("parakeet_er", "parakeet_ec8")
  lines.append(f"{p_fl}const unsigned short* parakeet_sp = &parakeet_sh_epi[parakeet_er * {epi_stride} + {fl_col}];")
  _emit_decl_locals(em, idx_prep, {i_var.uid, j_var.uid}, lines, p_fl)
  em.block(idx_prep, lines, i_fl)
  lines.append(f"{p_fl}const {idx_t} parakeet_ep_off = ({idx_t})({st_idx});")
  lines.append(f"{p_fl}unsigned short* parakeet_dp = &{st_buf}[parakeet_ep_off];")
  if n_div_bn:
    lines.append(f"{p_fl}if ((((unsigned long long)parakeet_dp) & 15ULL) == 0ULL) {{")
    lines.append(f"{p_fl}  parakeet_copy_16b(parakeet_dp, parakeet_sp);")
    lines.append(f"{p_fl}}} else {{")
    lines.append(f"{p_fl}  parakeet_copy_u16(parakeet_dp, parakeet_sp, 8LL);")
    lines.append(f"{p_fl}}}")
  else:
    lines.append(
      f"{p_fl}if (({j_var.name} + 7 < parakeet_N) && ((((unsigned long long)parakeet_dp) & 15ULL) == 0ULL)) {{"
    )
    lines.append(f"{p_fl}  parakeet_copy_16b(parakeet_dp, parakeet_sp);")
    lines.append(f"{p_fl}}} else {{")
    lines.append(
      f"{p_fl}  const {idx_t} parakeet_rem = (parakeet_N - {j_var.name} < 8) ? (parakeet_N - {j_var.name}) : 8;"
    )
    lines.append(f"{p_fl}  parakeet_copy_u16(parakeet_dp, parakeet_sp, (long long)parakeet_rem);")
    lines.append(f"{p_fl}}}")
  if not ep_full:
    lines.append(f"{pad_s}  }}")
  lines.append(f"{pad_s}}}")
  if n_subtiles > 1:
    lines.append("    }")
  lines.append("  }")


# ---------------------------------------------------------------------------
# 3. Hopper SM90a (wgmma) & Blackwell SM100a (tcgen05 + 2-Stage TMEM Ping-Pong)
# ---------------------------------------------------------------------------


def _normalize_smem_desc_swizzle(swizzle_mode: int | str) -> int:
  key = swizzle_mode.strip() if isinstance(swizzle_mode, str) else swizzle_mode
  if key not in SMEM_DESC_SWIZZLE_MAP:
    raise ValueError(f"Unsupported SMEM descriptor swizzle mode: {swizzle_mode!r}")
  return SMEM_DESC_SWIZZLE_MAP[key]


def smem_desc_swizzle_for_tile(fast_bytes: int) -> int:
  w = int(fast_bytes)
  if w >= 128 and w % 128 == 0:
    return SMEM_DESC_SWIZZLE_128B
  if w == 64:
    return SMEM_DESC_SWIZZLE_64B
  if w == 32:
    return SMEM_DESC_SWIZZLE_32B
  return SMEM_DESC_SWIZZLE_NONE


def encode_smem_matrix_desc(
  base_addr: int,
  lbo_bytes: int,
  sbo_bytes: int,
  swizzle_mode: int | str = SMEM_DESC_SWIZZLE_NONE,
  *,
  base_offset: int = 0,
  version: int = 0,
) -> int:
  """Encode a canonical 64-bit Hopper/Blackwell SMEM matrix descriptor."""
  addr, lbo, sbo, boff, ver = int(base_addr), int(lbo_bytes), int(sbo_bytes), int(base_offset), int(version)
  if addr < 0 or (addr & 15) != 0:
    raise ValueError(f"base_addr must be a non-negative multiple of 16, got {base_addr}")
  if lbo < 0 or (lbo & 15) != 0:
    raise ValueError(f"lbo_bytes must be a non-negative multiple of 16, got {lbo_bytes}")
  if sbo < 0 or (sbo & 15) != 0:
    raise ValueError(f"sbo_bytes must be a non-negative multiple of 16, got {sbo_bytes}")
  if not (0 <= boff <= 7):
    raise ValueError(f"base_offset must be in [0, 7], got {base_offset}")
  if not (0 <= ver <= 7):
    raise ValueError(f"version must be in [0, 7], got {version}")
  swiz = _normalize_smem_desc_swizzle(swizzle_mode)
  swiz_bits = (1 << 61) if swiz == SMEM_DESC_SWIZZLE_128B_32B else ((swiz & 0x3) << 62)
  return (
    ((addr >> 4) & 0x3FFF)
    | (((lbo >> 4) & 0x3FFF) << 16)
    | (((sbo >> 4) & 0x3FFF) << 32)
    | ((ver & 0x7) << 46)
    | ((boff & 0x7) << 49)
    | swiz_bits
  )


@dataclass(frozen=True)
class WgmmaSmemDesc:
  """Canonical 64-bit Hopper/Blackwell SMEM matrix descriptor specification."""

  base_addr: int
  lbo_bytes: int
  sbo_bytes: int
  swizzle_mode: int = SMEM_DESC_SWIZZLE_NONE
  base_offset: int = 0
  version: int = 0

  def encode(self) -> int:
    return encode_smem_matrix_desc(
      self.base_addr,
      self.lbo_bytes,
      self.sbo_bytes,
      self.swizzle_mode,
      base_offset=self.base_offset,
      version=self.version,
    )

  @classmethod
  def decode(cls, desc: int) -> WgmmaSmemDesc:
    d = int(desc)
    lt = (d >> 61) & 0x7
    swiz = SMEM_DESC_SWIZZLE_128B_32B if lt == 1 else ((d >> 62) & 0x3)
    return cls(
      base_addr=(d & 0x3FFF) << 4,
      lbo_bytes=((d >> 16) & 0x3FFF) << 4,
      sbo_bytes=((d >> 32) & 0x3FFF) << 4,
      swizzle_mode=swiz,
      base_offset=(d >> 49) & 0x7,
      version=(d >> 46) & 0x7,
    )


def emit_wgmma_smem_desc_helper() -> str:
  """Return inline CUDA C++ device helpers for 64-bit SMEM matrix descriptors."""
  return r"""__device__ __forceinline__ unsigned int parakeet_smem_ptr_to_u32(const void* ptr) {
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  unsigned int s;
  asm("{\n .reg .u64 smem64;\n cvta.to.shared.u64 smem64, %1;\n cvt.u32.u64 %0, smem64;\n}\n"
      : "=r"(s) : "l"(ptr));
  return s;
#else
  return (unsigned int)((unsigned long long)ptr & 0x3FFFFULL);
#endif
}
__device__ __forceinline__ unsigned long long parakeet_make_smem_desc(
    unsigned int smem_addr,
    unsigned int lbo_bytes,
    unsigned int sbo_bytes,
    unsigned int swizzle_mode,
    unsigned int version = 0u,
    unsigned int base_offset = 0u) {
  unsigned long long d = 0ULL;
  d |= (unsigned long long)((smem_addr >> 4) & 0x3FFFu);
  d |= (unsigned long long)((lbo_bytes >> 4) & 0x3FFFu) << 16;
  d |= (unsigned long long)((sbo_bytes >> 4) & 0x3FFFu) << 32;
  d |= (unsigned long long)(version & 0x7u) << 46;
  d |= (unsigned long long)(base_offset & 0x7u) << 49;
  if (swizzle_mode == 4u) {
    d |= (1ULL << 61);
  } else {
    d |= (unsigned long long)(swizzle_mode & 0x3u) << 62;
  }
  return d;
}"""


def encode_tcgen05_inst_desc(
  m: int,
  n: int,
  mma_dtype: str,
  *,
  a_major: int = 0,
  b_major: int = 0,
) -> int:
  """Encode a Blackwell SM100a 32-bit ``tcgen05.mma`` instruction descriptor."""
  if mma_dtype not in _TCGEN05_DTYPE_CODE:
    raise ValueError(f"Unsupported tcgen05 dtype: {mma_dtype!r}")
  if m <= 0 or m % 16 != 0 or n <= 0 or n % 8 != 0:
    raise ValueError(f"Invalid tcgen05 MMA shape ({m}, {n})")
  dt = _TCGEN05_DTYPE_CODE[mma_dtype]
  return (
    (TCGEN05_ACC_F32 << 4)
    | (dt << 7)
    | (dt << 10)
    | ((int(a_major) & 1) << 15)
    | ((int(b_major) & 1) << 16)
    | (((n >> 3) & 0x3F) << 17)
    | (((m >> 4) & 0x1F) << 24)
  )


def cuda_modern_mma_mode(allow_modern_mma: bool | None = None) -> str:
  """Return the active CUDA matrix-unit policy: ``"on"``, ``"off"``, or ``"auto"``."""
  if allow_modern_mma is True:
    return "on"
  if allow_modern_mma is False:
    return "off"
  raw = os.environ.get("PARAKEET_CUDA_MODERN_MMA", "").strip().lower()
  if raw in ("1", "true", "yes", "on"):
    return "on"
  if raw in ("0", "false", "no", "off"):
    return "off"
  return "auto"


def modern_mma_enabled(allow_modern_mma: bool | None = None) -> bool:
  return cuda_modern_mma_mode(allow_modern_mma) == "on"


def select_modern_mma_kind(profile: TargetProfile | None, mma_dtype: str) -> str | None:
  """Return ``"tcgen05"`` (SM100a), ``"wgmma"`` (SM90a), or ``None`` for ``profile``."""
  if profile is None or profile.kind != "cuda":
    return None
  if profile.compute_capability < (9, 0) or not profile.supports_arch_accelerated():
    return None
  if not profile.matrix_units:
    return None
  if profile.tmem_columns > 0 and any(
    mu.kind == "tcgen05" and mma_dtype in mu.input_dtypes for mu in profile.matrix_units
  ):
    return "tcgen05"
  if any(mu.kind == "wgmma" and mma_dtype in mu.input_dtypes for mu in profile.matrix_units):
    return "wgmma"
  return None


def select_cuda_matrix_unit_backend(
  profile: TargetProfile | None,
  mma_dtype: str,
  *,
  m_hi: int | None = None,
  n_hi: int | None = None,
  k_hi: int | None = None,
  batch_hi: int = 1,
  allow_modern_mma: bool | None = None,
  workload: str = "gemm",
) -> str | None:
  """Unified hardware-parameterized selector returning ``"tcgen05"``, ``"wgmma"``, or ``None``."""
  mode = cuda_modern_mma_mode(allow_modern_mma)
  if mode == "off":
    return None
  kind = select_modern_mma_kind(profile, mma_dtype)
  if kind is None:
    return None
  if mode == "on":
    return kind
  _ = batch_hi
  if kind in ("tcgen05", "wgmma") and workload == "gemm":
    if (m_hi is None or m_hi >= 64) and (n_hi is None or n_hi >= 64) and (k_hi is None or k_hi >= 32):
      return kind
  return None


def _modern_mma_smem_swiz(fast_dim: int, elem_bytes: int) -> tuple[int, int, int, int, int]:
  fast_bytes = int(fast_dim) * int(elem_bytes)
  is_half = int(elem_bytes) == 2
  if fast_bytes == 128:
    return (64 if is_half else 128), int(fast_dim), 16, 8 * 128, SMEM_DESC_SWIZZLE_128B
  if fast_bytes == 64:
    return (32 if is_half else 644), int(fast_dim), 16, 8 * 64, SMEM_DESC_SWIZZLE_64B
  if fast_bytes == 32:
    return (322 if is_half else 324), int(fast_dim), 16, 8 * 32, SMEM_DESC_SWIZZLE_32B
  raise ValueError(
    f"Modern MMA SMEM tile fast dimension must be 32, 64, or 128 bytes (got {fast_dim} x {elem_bytes}B = {fast_bytes}B)"
  )


def _modern_mma_smem_layout(
  slow_dim: int,
  fast_dim: int,
  elem_bytes: int,
  *,
  atom_32b: bool = False,
) -> tuple[int, int, int, int, int, int, int]:
  fast_bytes = int(fast_dim) * int(elem_bytes)
  if atom_32b:
    if int(elem_bytes) != 4 or fast_bytes < 128 or (fast_bytes % 128) != 0:
      raise ValueError(
        f"32B-atomic 128B swizzle requires 4-byte elements and fast_bytes % 128 == 0, "
        f"got {fast_dim} x {elem_bytes}B = {fast_bytes}B"
      )
    slab_fast = 32
    n_slabs = int(fast_dim) // slab_fast
    slab_elems = int(slow_dim) * slab_fast
    return 12832, slab_fast, n_slabs, slab_elems, int(slow_dim) * 128, 4 * 128, SMEM_DESC_SWIZZLE_128B_32B
  if fast_bytes in (32, 64, 128):
    swiz_col, stride, lbo, sbo, swiz_desc = _modern_mma_smem_swiz(fast_dim, elem_bytes)
    return swiz_col, stride, 1, int(slow_dim) * stride, lbo, sbo, swiz_desc
  if fast_bytes > 128 and (fast_bytes % 128) == 0:
    slab_fast = 128 // int(elem_bytes)
    n_slabs = int(fast_dim) // slab_fast
    slab_elems = int(slow_dim) * slab_fast
    swiz_col = 64 if int(elem_bytes) == 2 else 128
    return swiz_col, slab_fast, n_slabs, slab_elems, int(slow_dim) * 128, 8 * 128, SMEM_DESC_SWIZZLE_128B
  raise ValueError(
    f"Modern MMA SMEM tile fast dimension must be 32, 64, or a multiple of 128 bytes "
    f"(got {fast_dim} x {elem_bytes}B = {fast_bytes}B)"
  )


def _sh_slab_rd_expr(
  name: str,
  stg: str,
  slow_e: str,
  fast_e: str,
  slab_fast: int,
  slab_elems: int,
  n_slabs: int,
  swiz_m: int,
  flat_sz: int | None,
) -> str:
  if n_slabs == 1:
    c_idx = _swizzle_col_expr(slow_e, fast_e, swiz_m)
    if flat_sz is not None:
      return f"{name}[({stg}) * {flat_sz} + ({slow_e}) * {slab_fast} + {c_idx}]"
    return f"{name}[{stg}][({slow_e}) * {slab_fast} + {c_idx}]"
  slab_shift = slab_fast.bit_length() - 1
  slab_mask = slab_fast - 1
  rem_e = f"(({fast_e}) & {slab_mask})"
  slab_e = f"(({fast_e}) >> {slab_shift})"
  c_idx = _swizzle_col_expr(slow_e, rem_e, swiz_m)
  if flat_sz is not None:
    return f"{name}[({stg}) * {flat_sz} + ({slab_e}) * {slab_elems} + ({slow_e}) * {slab_fast} + {c_idx}]"
  return f"{name}[{stg}][({slab_e}) * {slab_elems} + ({slow_e}) * {slab_fast} + {c_idx}]"


def _analyze_modern_epilogue(
  plan: ir.SharedTilePlan,
  fold: ir.Fold,
  init_val: float,
  bufs: list[ir.Var],
  ep_full: bool,
):
  epilogue_before = _collect_epilogue_before(plan.before, plan.after)
  epilogue_stmts = epilogue_before + plan.after
  i_var, j_var = plan.index[-2], plan.index[-1]
  pure_ep, piecewise_ep, split_k_out_buf, split_k_out_mask, split_k_enabled = _analyze_split_k_epilogue(
    plan, fold, init_val, bufs
  )
  can_vec2_f32 = (
    ep_full
    and pure_ep is not None
    and len(pure_ep[0]) == 0
    and pure_ep[1].buf.type.elt == Float32
    and isinstance(pure_ep[1].value, ir.Var)
    and pure_ep[1].value.uid == fold.result.uid
    and _expr_has_unit_stride_in(pure_ep[1].index, j_var, forbidden_uids={fold.result.uid})
  )
  fused_vec2_f32: tuple[list[ir.Stmt], ir.Store] | None = None
  if ep_full and not can_vec2_f32 and not split_k_enabled:
    non_cmt = [s for s in epilogue_stmts if not isinstance(s, ir.Comment)]
    if (
      non_cmt
      and isinstance(non_cmt[-1], ir.Store)
      and non_cmt[-1].atomic is None
      and non_cmt[-1].atomic_fold is None
      and non_cmt[-1].buf.type.elt == Float32
      and all(isinstance(s, ir.Assign) for s in non_cmt[:-1])
    ):
      st_last = non_cmt[-1]
      reserved = {fold.result.uid, i_var.uid, j_var.uid}
      ldefs, reassigned = _collect_safe_local_defs(non_cmt[:-1], reserved)
      reads_dst = any(
        isinstance(e, ir.Load) and e.buf.uid == st_last.buf.uid
        for s in non_cmt
        for ex in ir.stmt_exprs(s)
        for e in ir.walk_expr(ex)
      )
      if (
        not reads_dst
        and not (reserved & reassigned)
        and _expr_has_unit_stride_in(st_last.index, j_var, ldefs, forbidden_uids={fold.result.uid} | reassigned)
      ):
        fused_vec2_f32 = (non_cmt[:-1], st_last)

  lowp_ep = (
    _match_lowp_unit_stride_epilogue(epilogue_stmts, fold, i_var, j_var)
    if (ep_full and not can_vec2_f32 and fused_vec2_f32 is None and not split_k_enabled)
    else None
  )
  return (
    epilogue_stmts,
    pure_ep,
    piecewise_ep,
    split_k_out_buf,
    split_k_out_mask,
    split_k_enabled,
    can_vec2_f32,
    fused_vec2_f32,
    lowp_ep,
  )


def _emit_modern_epilogue_pair(
  em: CFamilyEmitter,
  plan: ir.SharedTilePlan,
  fold: ir.Fold,
  epilogue_stmts: list[ir.Stmt],
  skip_ep: set[int],
  *,
  pure_ep,
  piecewise_ep,
  split_k_enabled: bool,
  can_vec2_f32: bool,
  fused_vec2_f32,
  lowp_ep,
  ep_full: bool,
  row_expr: str,
  col_expr: str,
  v0_expr: str,
  v1_expr: str,
  lines: list[str],
  pad: str,
) -> None:
  i_var, j_var = plan.index[-2], plan.index[-1]
  ind = len(pad) // 2

  if can_vec2_f32:
    assert pure_ep is not None
    _, store_ep = pure_ep
    st_buf = em.data(store_ep.buf)
    lines.append(f"{pad}const long long {i_var.name} = {row_expr};")
    lines.append(f"{pad}const long long {j_var.name} = {col_expr};")
    lines.append(f"{pad}const float parakeet_v0 = {v0_expr};")
    lines.append(f"{pad}const float parakeet_v1 = {v1_expr};")
    lines.append(f"{pad}const long long parakeet_ep_off = (long long)({em.expr(store_ep.index)});")
    if split_k_enabled:
      lines.append(f"{pad}if (parakeet_sk_ws_mode) {{")
      lines.append(f"{pad}  float* parakeet_dp = &{st_buf}[parakeet_sk * parakeet_batch_mn + parakeet_ep_off];")
      lines.append(f"{pad}  if ((((unsigned long long)parakeet_dp) & 7ULL) == 0ULL) {{")
      lines.append(f"{pad}    *(float2*)parakeet_dp = make_float2(parakeet_v0, parakeet_v1);")
      lines.append(f"{pad}  }} else {{")
      lines.append(f"{pad}    parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
      lines.append(f"{pad}  }}")
      lines.append(f"{pad}}} else if (parakeet_split_k > 1) {{")
      lines.append(f"{pad}  atomicAdd(&{st_buf}[parakeet_ep_off], parakeet_v0);")
      lines.append(f"{pad}  atomicAdd(&{st_buf}[parakeet_ep_off + 1], parakeet_v1);")
      lines.append(f"{pad}}} else {{")
      lines.append(f"{pad}  float* parakeet_dp = &{st_buf}[parakeet_ep_off];")
      lines.append(f"{pad}  if ((((unsigned long long)parakeet_dp) & 7ULL) == 0ULL) {{")
      lines.append(f"{pad}    *(float2*)parakeet_dp = make_float2(parakeet_v0, parakeet_v1);")
      lines.append(f"{pad}  }} else {{")
      lines.append(f"{pad}    parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
      lines.append(f"{pad}  }}")
      lines.append(f"{pad}}}")
    else:
      lines.append(f"{pad}float* parakeet_dp = &{st_buf}[parakeet_ep_off];")
      lines.append(f"{pad}if ((((unsigned long long)parakeet_dp) & 7ULL) == 0ULL) {{")
      lines.append(f"{pad}  *(float2*)parakeet_dp = make_float2(parakeet_v0, parakeet_v1);")
      lines.append(f"{pad}}} else {{")
      lines.append(f"{pad}  parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
      lines.append(f"{pad}}}")
    return

  if fused_vec2_f32 is not None:
    prefix_ep, store_ep = fused_vec2_f32
    st_buf = em.data(store_ep.buf)
    st_idx = em.expr(store_ep.index)
    st_val = _emit_store_value_expr(em, store_ep)
    lines.append(f"{pad}const long long {i_var.name} = {row_expr};")
    lines.append(f"{pad}const long long parakeet_jb = {col_expr};")
    lines.append(f"{pad}float parakeet_v0, parakeet_v1;")
    lines.append(f"{pad}long long parakeet_ep_off;")
    lines.append(f"{pad}{{")
    lines.append(f"{pad}  const long long {j_var.name} = parakeet_jb;")
    lines.append(f"{pad}  const float {fold.result.name} = {v0_expr};")
    _emit_decl_locals(em, prefix_ep, skip_ep, lines, pad + "  ")
    em.block(prefix_ep, lines, ind + 1)
    lines.append(f"{pad}  parakeet_ep_off = (long long)({st_idx});")
    lines.append(f"{pad}  parakeet_v0 = (float)({st_val});")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}{{")
    lines.append(f"{pad}  const long long {j_var.name} = parakeet_jb + 1;")
    lines.append(f"{pad}  const float {fold.result.name} = {v1_expr};")
    _emit_decl_locals(em, prefix_ep, skip_ep, lines, pad + "  ")
    em.block(prefix_ep, lines, ind + 1)
    lines.append(f"{pad}  parakeet_v1 = (float)({st_val});")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}float* parakeet_dp = &{st_buf}[parakeet_ep_off];")
    lines.append(f"{pad}if ((((unsigned long long)parakeet_dp) & 7ULL) == 0ULL) {{")
    lines.append(f"{pad}  *(float2*)parakeet_dp = make_float2(parakeet_v0, parakeet_v1);")
    lines.append(f"{pad}}} else {{")
    lines.append(f"{pad}  parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
    lines.append(f"{pad}}}")
    return

  if lowp_ep is not None:
    prefix_ep, _val_prep, _idx_prep, store_ep = lowp_ep
    st_buf = em.data(store_ep.buf)
    st_idx = em.expr(store_ep.index)
    st_val = _emit_store_value_expr(em, store_ep)
    lines.append(f"{pad}const long long {i_var.name} = {row_expr};")
    lines.append(f"{pad}const long long parakeet_jb = {col_expr};")
    lines.append(f"{pad}unsigned short parakeet_h0, parakeet_h1;")
    lines.append(f"{pad}long long parakeet_ep_off;")
    lines.append(f"{pad}{{")
    lines.append(f"{pad}  const long long {j_var.name} = parakeet_jb;")
    lines.append(f"{pad}  const float {fold.result.name} = {v0_expr};")
    _emit_decl_locals(em, prefix_ep, skip_ep, lines, pad + "  ")
    em.block(prefix_ep, lines, ind + 1)
    lines.append(f"{pad}  parakeet_ep_off = (long long)({st_idx});")
    lines.append(f"{pad}  parakeet_h0 = (unsigned short)({st_val});")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}{{")
    lines.append(f"{pad}  const long long {j_var.name} = parakeet_jb + 1;")
    lines.append(f"{pad}  const float {fold.result.name} = {v1_expr};")
    _emit_decl_locals(em, prefix_ep, skip_ep, lines, pad + "  ")
    em.block(prefix_ep, lines, ind + 1)
    lines.append(f"{pad}  parakeet_h1 = (unsigned short)({st_val});")
    lines.append(f"{pad}}}")
    lines.append(f"{pad}unsigned short* parakeet_dp = &{st_buf}[parakeet_ep_off];")
    lines.append(f"{pad}if ((((unsigned long long)parakeet_dp) & 3ULL) == 0ULL) {{")
    lines.append(
      f"{pad}  *(unsigned int*)parakeet_dp = ((unsigned int)parakeet_h0) | (((unsigned int)parakeet_h1) << 16);"
    )
    lines.append(f"{pad}}} else {{")
    lines.append(f"{pad}  parakeet_dp[0] = parakeet_h0; parakeet_dp[1] = parakeet_h1;")
    lines.append(f"{pad}}}")
    return

  for pe, val_e in ((0, v0_expr), (1, v1_expr)):
    lines.append(f"{pad}{{")
    ep_p = pad + "  "
    lines.append(f"{ep_p}const long long {i_var.name} = {row_expr};")
    lines.append(f"{ep_p}const long long {j_var.name} = ({col_expr}) + {pe};")
    inner_p = ep_p if ep_full else (ep_p + "  ")
    inner_ind = len(inner_p) // 2
    if not ep_full:
      lines.append(f"{ep_p}if ({i_var.name} < parakeet_M && {j_var.name} < parakeet_N) {{")
    lines.append(f"{inner_p}const float {fold.result.name} = {val_e};")
    if split_k_enabled and pure_ep is not None:
      prefix_ep, store_ep = pure_ep
      _emit_decl_locals(em, epilogue_stmts, skip_ep, lines, inner_p)
      em.block(prefix_ep, lines, inner_ind)
      st_idx = em.expr(store_ep.index)
      st_val = em.expr(store_ep.value)
      lines.append(f"{inner_p}if (parakeet_sk_ws_mode) {{")
      lines.append(f"{inner_p}  {em.data(store_ep.buf)}[parakeet_sk * parakeet_batch_mn + ({st_idx})] = {st_val};")
      lines.append(f"{inner_p}}} else if (parakeet_split_k > 1) {{")
      lines.append(f"{inner_p}  atomicAdd(&{em.data(store_ep.buf)}[{st_idx}], {st_val});")
      lines.append(f"{inner_p}}} else {{")
      lines.append(f"{inner_p}  {em.data(store_ep.buf)}[{st_idx}] = {st_val};")
      lines.append(f"{inner_p}}}")
    elif split_k_enabled and piecewise_ep is not None:
      prefix_ep, root_if, _ = piecewise_ep
      _emit_decl_locals(em, epilogue_stmts, skip_ep, lines, inner_p)
      em.block(prefix_ep, lines, inner_ind)
      lines.append(f"{inner_p}if (parakeet_split_k > 1) {{")
      _emit_piecewise_atomic_if(em, root_if, lines, inner_p + "  ")
      lines.append(f"{inner_p}}} else {{")
      em.block([root_if], lines, inner_ind + 1)
      lines.append(f"{inner_p}}}")
    else:
      _emit_decl_locals(em, epilogue_stmts, skip_ep, lines, inner_p)
      em.block(epilogue_stmts, lines, inner_ind)
    if not ep_full:
      lines.append(f"{ep_p}}}")
    lines.append(f"{pad}}}")


def _emit_modern_mma_header_and_coords(
  em: CFamilyEmitter,
  plan: ir.SharedTilePlan,
  scalars: list[ir.Var],
  bufs: list[ir.Var],
  prelude: str,
  *,
  bm: int,
  bn: int,
  bk: int,
  use_ws_tma: bool,
  is_clustered: bool,
  split_k_enabled: bool,
  swizzle_group: int,
  defer_tile_coords: bool = False,
) -> tuple[list[str], str, str, str]:
  """Shared kernel header, shape dims, Split-K slicing, batch/L2-snake tile coords, and pre-checks
  for both Hopper SM90a ``wgmma`` and Blackwell SM100a ``tcgen05``."""
  lines: list[str] = [prelude]
  params = ["long long parakeet_total", "long long parakeet_csize"]
  params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
  params += ["int* parakeet_flag", "long long* parakeet_info"]
  params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]
  if use_ws_tma:
    params += ["const void* parakeet_tmap_a", "const void* parakeet_tmap_b"]
  lines.append('extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {")

  if is_clustered:
    lines.append(
      "  const long long parakeet_blk = (((long long)blockIdx.z * (long long)gridDim.y + (long long)blockIdx.y) * (long long)gridDim.x) + (long long)blockIdx.x;"
    )
  else:
    lines.append("  const long long parakeet_blk = (long long)blockIdx.x;")
  lines.append("  const long long parakeet_tid = (long long)threadIdx.x;")
  lines.append("  const int parakeet_lane = (int)(parakeet_tid & 31);")
  lines.append("  const int parakeet_grp = parakeet_lane >> 2;")
  lines.append("  const int parakeet_tid4 = parakeet_lane & 3;")

  lines.append(f"  const long long parakeet_M = (long long)({em.expr(plan.shape[-2])});")
  lines.append(f"  const long long parakeet_N = (long long)({em.expr(plan.shape[-1])});")
  lines.append(f"  const long long parakeet_K = (long long)({em.expr(plan.reduce.shape[0])});")
  lines.append(f"  const long long parakeet_nb_n = (parakeet_N + {bn - 1}) / {bn};")
  lines.append(f"  const long long parakeet_nb_m = (parakeet_M + {bm - 1}) / {bm};")
  if split_k_enabled:
    lines.append(
      "  const long long parakeet_split_k = parakeet_csize < -1 ? -parakeet_csize : (parakeet_csize > 1 ? parakeet_csize : 1);"
    )
    lines.append("  const int parakeet_sk_ws_mode = (parakeet_csize < -1);")
    lines.append("  const long long parakeet_sk = parakeet_blk % parakeet_split_k;")
    lines.append("  const long long parakeet_tile_blk = parakeet_blk / parakeet_split_k;")
    lines.append(f"  const long long parakeet_k_tiles_tot = (parakeet_K + {bk - 1}) / {bk};")
    lines.append(
      "  const long long parakeet_k_tiles_per_sk = (parakeet_k_tiles_tot + parakeet_split_k - 1) / parakeet_split_k;"
    )
    lines.append(
      f"  const long long parakeet_k_start = (parakeet_split_k > 1) ? (parakeet_sk * parakeet_k_tiles_per_sk * {bk}) : 0LL;"
    )
    lines.append(f"  const long long parakeet_k_end_raw = parakeet_k_start + parakeet_k_tiles_per_sk * {bk};")
    lines.append(
      "  const long long parakeet_k_end = (parakeet_split_k > 1 && parakeet_k_end_raw < parakeet_K) ? parakeet_k_end_raw : parakeet_K;"
    )
    if len(plan.shape) > 2:
      bprod_expr = " * ".join(f"(long long)({em.expr(bd)})" for bd in plan.shape[:-2])
      lines.append(f"  const long long parakeet_batch_prod = {bprod_expr};")
      lines.append("  const long long parakeet_batch_mn = parakeet_batch_prod * parakeet_M * parakeet_N;")
    else:
      lines.append("  const long long parakeet_batch_mn = parakeet_M * parakeet_N;")
    blk_for_tile = "parakeet_tile_blk"
    k_start_e = "parakeet_k_start"
    k_end_e = "parakeet_k_end"
  else:
    blk_for_tile = "parakeet_blk"
    k_start_e = "0LL"
    k_end_e = "parakeet_K"

  if not defer_tile_coords:
    _emit_modern_tile_coords(
      em,
      plan,
      blk_for_tile,
      lines,
      bm=bm,
      bn=bn,
      swizzle_group=swizzle_group,
      is_clustered=is_clustered,
      split_k_enabled=split_k_enabled,
      pad="  ",
    )

  for chk in plan.pre_checks:
    eid = em.error_id(chk.err)
    cargs = [f"(long long)({em.expr(a)})" for a in chk.args[:4]]
    cargs += ["0LL"] * (4 - len(cargs))
    lines.append(f"  if (!({em.expr(chk.cond)})) {{")
    lines.append("    if (parakeet_M > 0 && parakeet_N > 0 && parakeet_tid == 0) {")
    lines.append(f"      parakeet_fail(parakeet_flag, parakeet_info, {eid}, {', '.join(cargs)});")
    lines.append("    }")
    lines.append("    return;")
    lines.append("  }")
  return lines, blk_for_tile, k_start_e, k_end_e


def _emit_modern_tile_coords(
  em: CFamilyEmitter,
  plan: ir.SharedTilePlan,
  blk_expr: str,
  lines: list[str],
  *,
  bm: int,
  bn: int,
  swizzle_group: int,
  is_clustered: bool,
  split_k_enabled: bool,
  pad: str,
) -> None:
  """Emit `(parakeet_blk_m, parakeet_blk_n, parakeet_i0, parakeet_j0)` + optional batch vars."""
  if is_clustered:
    lines.append(
      f"{pad}const int parakeet_grid_3d = (gridDim.y > 1u || gridDim.z > 1u) && ({'parakeet_split_k == 1' if split_k_enabled else '1'});"
    )
    lines.append(
      f"{pad}const long long parakeet_blk_m = parakeet_grid_3d ? (long long)blockIdx.x : (({blk_expr} / parakeet_nb_n) % parakeet_nb_m);"
    )
    lines.append(
      f"{pad}const long long parakeet_blk_n = parakeet_grid_3d ? (long long)blockIdx.y : ({blk_expr} % parakeet_nb_n);"
    )
    lines.append(f"{pad}const long long parakeet_rem0 = {blk_expr} / parakeet_nb_n;")
    if len(plan.shape) > 2:
      lines.append(
        f"{pad}long long parakeet_bflat = parakeet_grid_3d ? (long long)blockIdx.z : (parakeet_rem0 / parakeet_nb_m);"
      )
      batch_dims = plan.shape[:-2]
      batch_vars = plan.index[:-2]
      for b_idx in range(len(batch_dims) - 1, 0, -1):
        d_expr = em.expr(batch_dims[b_idx])
        bv = batch_vars[b_idx]
        lines.append(f"{pad}const long long {bv.name} = parakeet_bflat % (long long)({d_expr});")
        lines.append(f"{pad}parakeet_bflat = parakeet_bflat / (long long)({d_expr});")
      lines.append(f"{pad}const long long {batch_vars[0].name} = parakeet_bflat;")
  else:
    if len(plan.shape) > 2:
      lines.append(f"{pad}const long long parakeet_mn_tiles = parakeet_nb_m * parakeet_nb_n;")
      lines.append(f"{pad}long long parakeet_bflat = {blk_expr} / parakeet_mn_tiles;")
      lines.append(f"{pad}const long long parakeet_tile_in_batch = {blk_expr} - parakeet_bflat * parakeet_mn_tiles;")
      emit_c_snake_tile_coords(
        "parakeet_tile_in_batch", "parakeet_nb_m", "parakeet_nb_n", "long long", swizzle_group, lines, pad=pad
      )
      batch_dims = plan.shape[:-2]
      batch_vars = plan.index[:-2]
      for b_idx in range(len(batch_dims) - 1, 0, -1):
        d_expr = em.expr(batch_dims[b_idx])
        bv = batch_vars[b_idx]
        lines.append(f"{pad}const long long {bv.name} = parakeet_bflat % (long long)({d_expr});")
        lines.append(f"{pad}parakeet_bflat = parakeet_bflat / (long long)({d_expr});")
      lines.append(f"{pad}const long long {batch_vars[0].name} = parakeet_bflat;")
    else:
      emit_c_snake_tile_coords(blk_expr, "parakeet_nb_m", "parakeet_nb_n", "long long", swizzle_group, lines, pad=pad)
  lines.append(f"{pad}const long long parakeet_i0 = parakeet_blk_m * {bm};")
  lines.append(f"{pad}const long long parakeet_j0 = parakeet_blk_n * {bn};")


def _emit_modern_smem_decls(
  lines: list[str],
  *,
  use_dyn_smem: bool,
  elem_ct: str,
  n_stages: int,
  a_size: int,
  b_size: int,
  a_total_elems: int,
) -> None:
  if use_dyn_smem:
    lines.append("  PARAKEET_EXTERN_SMEM_ALIGNED(parakeet_dyn_smem, 1024);")
    lines.append(f"  {elem_ct}* parakeet_sh_a = ({elem_ct}*)parakeet_dyn_smem;")
    lines.append(f"  {elem_ct}* parakeet_sh_b = parakeet_sh_a + {a_total_elems};")
  else:
    lines.append(f"  __align__(1024) __shared__ {elem_ct} parakeet_sh_a[{n_stages}][{a_size}];")
    lines.append(f"  __align__(1024) __shared__ {elem_ct} parakeet_sh_b[{n_stages}][{b_size}];")


def _setup_modern_ws_tma(
  plan: ir.SharedTilePlan,
  st_row: ir.TileStage,
  st_col: ir.TileStage,
  a_unit,
  b_unit,
  bufs: list[ir.Var],
  scalars: list[ir.Var],
  tma_plan,
  *,
  warp_specialized: bool,
  mma_dtype: str,
  bm: int,
  bn: int,
  m_hi: int | None,
  n_hi: int | None,
  a_slab_fast: int,
  a_slow: int,
  b_slab_fast: int,
  b_hw_slow: int,
  swiz_desc_a: int,
  swiz_desc_b: int,
  a_col_major: bool,
  b_col_major: bool,
  split_k_enabled: bool,
  cta_group: int = 1,
) -> tuple[bool, tuple[dict, ...], ClusterPlan | None]:
  if not (
    warp_specialized
    and len(plan.shape) == 2
    and tma_plan is not None
    and tma_plan[2]
    and tma_plan[1].is_specialized
    and a_unit is not None
    and b_unit is not None
  ):
    return False, (), None
  tma_elem_dtype = "tfloat32" if mma_dtype == "float32" else mma_dtype
  op_a = extract_tma_2d_operand_meta(
    st_row,
    a_unit,
    bufs,
    scalars,
    param_name="parakeet_tmap_a",
    box_fast=a_slab_fast,
    box_slow=a_slow,
    elem_dtype=tma_elem_dtype,
    swizzle_mode=_DESC_SWIZ_TO_TMA.get(swiz_desc_a, "none"),
    d0_fast=a_col_major,
  )
  op_b = extract_tma_2d_operand_meta(
    st_col,
    b_unit,
    bufs,
    scalars,
    param_name="parakeet_tmap_b",
    box_fast=b_slab_fast,
    box_slow=b_hw_slow,
    elem_dtype=tma_elem_dtype,
    swizzle_mode=_DESC_SWIZ_TO_TMA.get(swiz_desc_b, "none"),
    d0_fast=not b_col_major,
  )
  if op_a is None or op_b is None:
    return False, (), None
  ws_cluster = ClusterPlan(2, 1, 1, uses_dsmem=True, uses_2sm_mma=True) if cta_group == 2 else tma_plan[0]
  if cta_group == 1:
    if split_k_enabled or m_hi is None or n_hi is None:
      ws_cluster = ClusterPlan(1, 1, 1, uses_dsmem=False, uses_2sm_mma=False)
    else:
      nb_m_hi = (m_hi + bm - 1) // bm
      nb_n_hi = (n_hi + bn - 1) // bn
      if (ws_cluster.cluster_m > 1 and nb_m_hi % ws_cluster.cluster_m != 0) or (
        ws_cluster.cluster_n > 1 and nb_n_hi % ws_cluster.cluster_n != 0
      ):
        ws_cluster = ClusterPlan(1, 1, 1, uses_dsmem=False, uses_2sm_mma=False)
  return True, (op_a, op_b), ws_cluster


def _build_modern_tma_operands(
  *,
  a_n_slabs: int,
  a_slab_elems: int,
  a_slab_fast: int,
  a_size: int,
  b_n_slabs: int,
  b_slab_elems: int,
  b_slab_fast: int,
  b_size: int,
  b_hw_slow: int,
  elem_bytes: int,
  use_dyn_smem: bool,
  a_col_major: bool,
  b_col_major: bool,
  cta_group: int = 1,
) -> tuple[TmaStageOperand, ...]:
  b_j0_expr = (
    f"(parakeet_j0 + (long long)(parakeet_tmem_cta_rank & 1u) * {b_hw_slow})" if cta_group == 2 else "parakeet_j0"
  )
  ws_ops_list: list[TmaStageOperand] = []
  for a_sl in range(a_n_slabs):
    a_off_sl = a_sl * a_slab_elems
    a_c_off = a_sl * a_slab_fast
    ws_ops_list.append(
      TmaStageOperand(
        name=f"a{a_sl}" if a_n_slabs > 1 else "a",
        tmap_param="parakeet_tmap_a",
        smem_stage_expr=(
          (lambda stg, _o=a_off_sl: f"(void*)&parakeet_sh_a[({stg}) * {a_size} + {_o}]")
          if use_dyn_smem
          else (lambda stg, _o=a_off_sl: f"(void*)&parakeet_sh_a[{stg}][{_o}]")
        ),
        coord0_expr=(
          (lambda _k, _c=a_c_off: f"(parakeet_i0 + {_c})" if _c else "parakeet_i0")
          if a_col_major
          else (lambda k, _c=a_c_off: f"({k} + {_c})" if _c else k)
        ),
        coord1_expr=(lambda k: k) if a_col_major else (lambda _k: "parakeet_i0"),
        stage_bytes=a_slab_elems * elem_bytes,
        side="row",
      )
    )
  for b_sl in range(b_n_slabs):
    b_off_sl = b_sl * b_slab_elems
    b_c_off = b_sl * b_slab_fast
    ws_ops_list.append(
      TmaStageOperand(
        name=f"b{b_sl}" if b_n_slabs > 1 else "b",
        tmap_param="parakeet_tmap_b",
        smem_stage_expr=(
          (lambda stg, _o=b_off_sl: f"(void*)&parakeet_sh_b[({stg}) * {b_size} + {_o}]")
          if use_dyn_smem
          else (lambda stg, _o=b_off_sl: f"(void*)&parakeet_sh_b[{stg}][{_o}]")
        ),
        coord0_expr=(
          (lambda k, _c=b_c_off: f"({k} + {_c})" if _c else k)
          if b_col_major
          else (lambda _k, _c=b_c_off: f"({b_j0_expr} + {_c})" if _c else b_j0_expr)
        ),
        coord1_expr=(lambda _k: b_j0_expr) if b_col_major else (lambda k: k),
        stage_bytes=(b_hw_slow * b_slab_fast * elem_bytes) if cta_group == 2 else (b_slab_elems * elem_bytes),
        side="none" if cta_group == 2 else "col",
      )
    )
  return tuple(ws_ops_list)


# ---------------------------------------------------------------------------
# 4. Hopper SM90a WGMMA & Blackwell SM100a tcgen05 (with 2-Stage TMEM Ping-Pong)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WgmmaConfig:
  """Hopper SM90a warpgroup MMA tile, instruction shape, and pipeline schedule."""

  bm: int
  bn: int
  bk: int
  wgmma_m: int
  wgmma_n: int
  wgmma_k: int
  num_compute_wgs: int
  mma_dtype: str
  wait_group: int
  swizzle_mode: int
  pipeline: PipelineBudget
  dynamic_smem_bytes: int

  @property
  def wgmma_shape(self) -> tuple[int, int, int]:
    return (self.wgmma_m, self.wgmma_n, self.wgmma_k)

  @property
  def threads(self) -> int:
    return self.num_compute_wgs * 128

  @property
  def acc_regs_per_thread(self) -> int:
    return (self.wgmma_m * self.wgmma_n) // 128


def choose_wgmma_config(
  profile: TargetProfile | None,
  mma_dtype: str = "bfloat16",
  *,
  m_hi: int | None = None,
  n_hi: int | None = None,
  k_hi: int | None = None,
  allow_dynamic_smem: bool = True,
) -> WgmmaConfig | None:
  """Select a Hopper SM90a :class:`WgmmaConfig` from ``profile`` and shape hints."""
  if profile is None or profile.kind != "cuda" or profile.compute_capability < (9, 0):
    return None
  if not any(mu.kind == "wgmma" and mma_dtype in mu.input_dtypes for mu in profile.matrix_units):
    return None

  is_half = mma_dtype in ("float16", "bfloat16")
  elem_bytes = 2 if is_half else 4
  wgmma_m = 64
  wgmma_k = 16 if is_half else 8
  bk_default = 32 if (not is_half or (k_hi is not None and k_hi <= 64)) else 64

  if m_hi is not None and m_hi <= 64:
    if n_hi is not None and n_hi <= 64:
      bm, bn, bk, n_wgs = 64, 64, 32, 1
    elif is_half and n_hi is not None and n_hi >= 256:
      bm, bn, bk, n_wgs = 64, 256, bk_default, 1
    else:
      bm, bn, bk, n_wgs = 64, 128, bk_default, 1
  elif n_hi is not None and n_hi <= 64:
    bm, bn, bk, n_wgs = 128, 64, bk_default, 2
  elif is_half and m_hi is not None and m_hi >= 128 and n_hi is not None and n_hi >= 512 and n_hi >= 2 * m_hi:
    bm, bn, bk, n_wgs = 128, 256, bk_default, 2
  else:
    bm, bn, bk, n_wgs = 128, 128, bk_default, 2

  wgmma_n = bn
  eff_smem = profile.effective_shared_mem_bytes(optin=allow_dynamic_smem)
  if eff_smem <= 0:
    eff_smem = STATIC_CUDA_SHARED_LIMIT
  mbar_meta = max(1024, mbarrier_smem_bytes(7, warp_specialized=True) + 16)
  in_stage_bytes = (bm * bk + bn * bk) * elem_bytes
  min_bk = 32 if is_half else 16
  while eff_smem < mbar_meta + 2 * in_stage_bytes and bk > min_bk:
    bk = max(min_bk, bk // 2)
    in_stage_bytes = (bm * bk + bn * bk) * elem_bytes

  k_tiles_hint = max(1, (k_hi + bk - 1) // bk) if (k_hi is not None and k_hi > 0) else None
  target_ctas = 1 if (bm * bn >= 128 * 128 or n_wgs >= 2) else 2
  budget = choose_pipeline_budget(
    profile,
    in_stage_bytes,
    meta_bytes=mbar_meta,
    acc_cols=0,
    k_tiles_hint=k_tiles_hint,
    target_ctas_per_sm=target_ctas,
    allow_dynamic_smem=allow_dynamic_smem,
  )
  raw_ab_bytes = budget.in_stages * in_stage_bytes
  dyn_smem = raw_ab_bytes if budget.use_dynamic_smem else 0
  swiz = smem_desc_swizzle_for_tile(bk * elem_bytes)
  return WgmmaConfig(
    bm=bm,
    bn=bn,
    bk=bk,
    wgmma_m=wgmma_m,
    wgmma_n=wgmma_n,
    wgmma_k=wgmma_k,
    num_compute_wgs=n_wgs,
    mma_dtype=mma_dtype,
    wait_group=0,
    swizzle_mode=swiz,
    pipeline=budget,
    dynamic_smem_bytes=dyn_smem,
  )


def _emit_wgmma_ptx_instruction(
  lines: list[str],
  wgmma_n: int,
  wgmma_k: int,
  mma_dtype: str,
  acc_arr: str,
  desc_a_var: str,
  desc_b_var: str,
  *,
  trans_a: int,
  trans_b: int,
  pad: str,
) -> None:
  n_regs = wgmma_n // 2
  ptx_ty = "f16" if mma_dtype == "float16" else ("bf16" if mma_dtype == "bfloat16" else "tf32")
  reg_phs = ", ".join(f"%{i}" for i in range(n_regs))
  out_ops = ", ".join(f'"+f"({acc_arr}[{i}])' for i in range(n_regs))
  da_ph, db_ph = f"%{n_regs}", f"%{n_regs + 1}"
  lines.append(
    "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000"
  )
  if mma_dtype in ("float16", "bfloat16"):
    insn = (
      f"wgmma.mma_async.sync.aligned.m64n{wgmma_n}k{wgmma_k}.f32.{ptx_ty}.{ptx_ty} "
      f"{{{reg_phs}}}, {da_ph}, {db_ph}, 1, 1, 1, {trans_a}, {trans_b};\\n"
    )
  else:
    insn = (
      f"wgmma.mma_async.sync.aligned.m64n{wgmma_n}k{wgmma_k}.f32.tf32.tf32 {{{reg_phs}}}, {da_ph}, {db_ph}, 1, 1, 1;\\n"
    )
  lines.append(f'{pad}asm volatile("{insn}"')
  lines.append(f"{pad}  : {out_ops}")
  lines.append(f'{pad}  : "l"({desc_a_var}), "l"({desc_b_var}));')
  lines.append("#endif")


def emit_wgmma_cuda_kernel(
  loop: ir.ParLoop,
  plan: ir.SharedTilePlan,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  row_idx: int,
  col_idx: int,
  fold: ir.Fold,
  init_val: float,
  *,
  profile: TargetProfile,
  mma_dtype: str = "bfloat16",
  max_buffers: int | None = None,
  allow_blas: bool = True,
  warp_specialized: bool = False,
  config: WgmmaConfig | None = None,
) -> KernelPlan:
  """Emit a statically verified Hopper SM90a ``wgmma`` CUDA kernel for ``plan``."""
  m_hi, n_hi, k_hi = _plan_dim_bounds(plan)
  cfg = config or choose_wgmma_config(profile, mma_dtype=mma_dtype, m_hi=m_hi, n_hi=n_hi, k_hi=k_hi)
  if cfg is None:
    raise Unsupported("TargetProfile does not support Hopper wgmma for this dtype")

  is_half = mma_dtype in ("float16", "bfloat16")
  elem_bytes = 2 if is_half else 4
  bm, bn, bk = cfg.bm, cfg.bn, cfg.bk
  threads = cfg.threads
  st_row, st_col = plan.stages[row_idx], plan.stages[col_idx]

  a_col_major = bool(
    is_half
    and _stage_prefers_dim0_fast(st_row)
    and ((bm * elem_bytes) in (32, 64, 128) or (bm * elem_bytes) % 128 == 0)
  )
  b_col_major = bool(
    (not is_half)
    or (not _stage_prefers_dim0_fast(st_col))
    or ((bn * elem_bytes) not in (32, 64, 128) and (bn * elem_bytes) % 128 != 0)
  )

  a_slow, a_fast = (bk, bm) if a_col_major else (bm, bk)
  b_slow, b_fast = (bn, bk) if b_col_major else (bk, bn)
  a_swiz_mode, a_slab_fast, a_n_slabs, a_slab_elems, lbo_a, sbo_a, swiz_desc_a = _modern_mma_smem_layout(
    a_slow, a_fast, elem_bytes
  )
  b_swiz_mode, b_slab_fast, b_n_slabs, b_slab_elems, lbo_b, sbo_b, swiz_desc_b = _modern_mma_smem_layout(
    b_slow, b_fast, elem_bytes
  )
  wgmma_lbo_a = 16 if (a_col_major and a_n_slabs > 1 and a_slab_fast == 64) else lbo_a
  a_size, b_size = a_n_slabs * a_slab_elems, b_n_slabs * b_slab_elems

  in_stage_bytes = (a_size + b_size) * elem_bytes
  k_const = int(plan.reduce.shape[0].value) if isinstance(plan.reduce.shape[0], ir.Const) else None
  k_tiles_hint = max(1, (k_const + bk - 1) // bk) if (k_const is not None and k_const > 0) else None
  wgmma_meta_bytes = max(1024, mbarrier_smem_bytes(7, warp_specialized=True) + 16)
  budget = choose_pipeline_budget(
    profile,
    in_stage_bytes,
    meta_bytes=wgmma_meta_bytes,
    acc_cols=0,
    k_tiles_hint=k_tiles_hint,
    target_ctas_per_sm=1 if (bm * bn >= 128 * 128 or cfg.num_compute_wgs >= 2) else 2,
    allow_dynamic_smem=True,
  )
  n_stages = budget.in_stages
  a_total_elems = ((n_stages * a_size * elem_bytes + 1023) // 1024) * (1024 // elem_bytes)
  dynamic_smem_bytes = (a_total_elems + n_stages * b_size) * elem_bytes if budget.use_dynamic_smem else 0

  expected_elt = Float16 if mma_dtype == "float16" else (BFloat16 if mma_dtype == "bfloat16" else Float32)
  a_unit = _extract_unit_stride_load(
    st_row, st_row.index[0] if a_col_major else st_row.index[1], expected_elt=expected_elt
  )
  b_unit = _extract_unit_stride_load(
    st_col, st_col.index[1] if b_col_major else st_col.index[0], expected_elt=expected_elt
  )
  row_low_inner = match_low_precision_stage(st_row) if is_half else None
  col_low_inner = match_low_precision_stage(st_col) if is_half else None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  if max_buffers is not None and len(bufs) > max_buffers:
    raise Unsupported(f"it uses {len(bufs)} arrays (cuda kernels are limited to {max_buffers})")

  m_div_bm = isinstance(plan.shape[-2], ir.Const) and int(plan.shape[-2].value) % bm == 0
  n_div_bn = isinstance(plan.shape[-1], ir.Const) and int(plan.shape[-1].value) % bn == 0
  k_div_bk = isinstance(plan.reduce.shape[0], ir.Const) and int(plan.reduce.shape[0].value) % bk == 0
  if plan.dim_hints is not None:
    mh, nh, kh = plan.dim_hints
    m_div_bm = m_div_bm or mh.divisible_by(bm)
    n_div_bn = n_div_bn or nh.divisible_by(bn)
    k_div_bk = k_div_bk or kh.divisible_by(bk)
  ep_full = m_div_bm and n_div_bn
  (
    epilogue_stmts,
    pure_ep,
    piecewise_ep,
    split_k_out_buf,
    split_k_out_mask,
    split_k_enabled,
    can_vec2_f32,
    fused_vec2_f32,
    lowp_ep,
  ) = _analyze_modern_epilogue(plan, fold, init_val, bufs, ep_full)

  tma_plan = _plan_tma_cluster_for_shared_tile(
    plan,
    profile,
    bm,
    bn,
    threads,
    [
      (st_row, a_unit, a_slab_fast, a_slow, elem_bytes),
      (st_col, b_unit, b_slab_fast, b_slow, elem_bytes),
    ],
    allow_tmem=False,
  )
  use_ws_tma, ws_tma_ops, ws_cluster_eff = _setup_modern_ws_tma(
    plan,
    st_row,
    st_col,
    a_unit,
    b_unit,
    bufs,
    scalars,
    tma_plan,
    warp_specialized=warp_specialized,
    mma_dtype=mma_dtype,
    bm=bm,
    bn=bn,
    m_hi=m_hi,
    n_hi=n_hi,
    a_slab_fast=a_slab_fast,
    a_slow=a_slow,
    b_slab_fast=b_slab_fast,
    b_hw_slow=b_slow,
    swiz_desc_a=swiz_desc_a,
    swiz_desc_b=swiz_desc_b,
    a_col_major=a_col_major,
    b_col_major=b_col_major,
    split_k_enabled=split_k_enabled,
    cta_group=1,
  )

  for t in _plan_types(plan):
    em.ctype(t)
  for v in free:
    em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)

  wgmma_swizzle_group = choose_l2_swizzle_group(profile, bm, bn, elem_bytes, k_hint=k_const)
  is_clustered = bool(use_ws_tma and ws_cluster_eff is not None and ws_cluster_eff.is_clustered)
  lines, _blk_for_tile, k_start_e, k_end_e = _emit_modern_mma_header_and_coords(
    em,
    plan,
    scalars,
    bufs,
    prelude,
    bm=bm,
    bn=bn,
    bk=bk,
    use_ws_tma=use_ws_tma,
    is_clustered=is_clustered,
    split_k_enabled=split_k_enabled,
    swizzle_group=wgmma_swizzle_group,
  )
  if use_ws_tma and tma_plan is not None:
    comp_lo = tma_plan[1].compute_warp_range[0]
    lines.append(
      f"  const int parakeet_comp_warp = ((int)(parakeet_tid >> 5) >= {comp_lo}) ? ((int)(parakeet_tid >> 5) - {comp_lo}) : 0;"
    )
  else:
    lines.append("  const int parakeet_comp_warp = (int)(parakeet_tid >> 5);")
  lines.append("  const int parakeet_wg_id = parakeet_comp_warp >> 2;")
  lines.append("  const int parakeet_wg_warp = parakeet_comp_warp & 3;")

  use_dyn_smem = dynamic_smem_bytes > 0
  elem_ct = "unsigned short" if is_half else "float"
  _emit_modern_smem_decls(
    lines,
    use_dyn_smem=use_dyn_smem,
    elem_ct=elem_ct,
    n_stages=n_stages,
    a_size=a_size,
    b_size=b_size,
    a_total_elems=a_total_elems,
  )

  rb_plan = RingBufferPlan(
    in_stages=n_stages,
    bk=bk,
    barrier_kind=budget.barrier_kind,
    threads=threads,
    k_start_expr=k_start_e,
    k_end_expr=k_end_e,
    idx_t="long long",
    barrier_stmt="__syncthreads();",
  )
  if not use_ws_tma:
    emit_ring_buffer_decls(rb_plan, lines, "  ")

  acc_regs = cfg.acc_regs_per_thread
  n_chunks_8 = cfg.wgmma_n // 8
  init_lit = repr(float(init_val)) + "f"
  lines.append(f"  float parakeet_d[{acc_regs}];")
  lines.append("  #pragma unroll")
  lines.append(
    f"  for (int parakeet_di = 0; parakeet_di < {acc_regs}; ++parakeet_di) parakeet_d[parakeet_di] = {init_lit};"
  )

  a_slow_v, a_fast_v = (st_row.index[1], st_row.index[0]) if a_col_major else (st_row.index[0], st_row.index[1])
  b_slow_v, b_fast_v = (st_col.index[0], st_col.index[1]) if b_col_major else (st_col.index[1], st_col.index[0])
  a_slow_lim, a_fast_lim = ("parakeet_K", "parakeet_M") if a_col_major else ("parakeet_M", "parakeet_K")
  b_slow_lim, b_fast_lim = ("parakeet_N", "parakeet_K") if b_col_major else ("parakeet_K", "parakeet_N")
  a_slow_full, a_fast_full = (k_div_bk, m_div_bm) if a_col_major else (m_div_bm, k_div_bk)
  b_slow_full, b_fast_full = (n_div_bn, k_div_bk) if b_col_major else (k_div_bk, n_div_bn)
  a_aligned_16 = plan.stage_align4[row_idx][0 if a_col_major else 1] if row_idx < len(plan.stage_align4) else False
  b_aligned_16 = plan.stage_align4[col_idx][1 if b_col_major else 0] if col_idx < len(plan.stage_align4) else False
  round_tf32_nonws = not is_half
  a_flat_sz = a_size if use_dyn_smem else None
  b_flat_sz = b_size if use_dyn_smem else None

  def _sh_ptr(name: str, stg: str, off_e: str, flat_sz: int | None) -> str:
    if flat_sz is not None:
      return f"(const void*)&{name}[({stg}) * {flat_sz} + ({off_e})]"
    return f"(const void*)&{name}[{stg}][{off_e}]"

  def _emit_ab_stage(stg_expr: str | None, k_expr: str, pad_s: str) -> None:
    stg_s = stg_expr if stg_expr is not None else "0"
    for a_sl in range(a_n_slabs):
      a_fb = (
        (f"(parakeet_i0 + {a_sl * a_slab_fast})" if a_sl else "parakeet_i0")
        if a_col_major
        else (f"({k_expr} + {a_sl * a_slab_fast})" if a_sl else k_expr)
      )
      _emit_cuda_wmma_stage_load(
        em,
        st_row,
        "parakeet_sh_a",
        stg_s,
        a_slow,
        a_slab_fast,
        a_slab_fast,
        a_slow_v,
        a_fast_v,
        k_expr if a_col_major else "parakeet_i0",
        a_fb,
        a_slow_lim,
        a_fast_lim,
        threads,
        a_unit,
        lines,
        pad_s,
        slow_full=a_slow_full,
        fast_full=a_fast_full,
        aligned_16=a_aligned_16,
        swiz_mode=a_swiz_mode,
        flat_tile_size=a_flat_sz,
        sh_offset=a_sl * a_slab_elems,
        mma_dtype=mma_dtype,
        low_inner=row_low_inner,
        round_tf32=round_tf32_nonws,
      )
    for b_sl in range(b_n_slabs):
      b_fb = (
        (f"({k_expr} + {b_sl * b_slab_fast})" if b_sl else k_expr)
        if b_col_major
        else (f"(parakeet_j0 + {b_sl * b_slab_fast})" if b_sl else "parakeet_j0")
      )
      _emit_cuda_wmma_stage_load(
        em,
        st_col,
        "parakeet_sh_b",
        stg_s,
        b_slow,
        b_slab_fast,
        b_slab_fast,
        b_slow_v,
        b_fast_v,
        "parakeet_j0" if b_col_major else k_expr,
        b_fb,
        b_slow_lim,
        b_fast_lim,
        threads,
        b_unit,
        lines,
        pad_s,
        slow_full=b_slow_full,
        fast_full=b_fast_full,
        aligned_16=b_aligned_16,
        swiz_mode=b_swiz_mode,
        flat_tile_size=b_flat_sz,
        sh_offset=b_sl * b_slab_elems,
        mma_dtype=mma_dtype,
        low_inner=col_low_inner,
        round_tf32=round_tf32_nonws,
      )

  trans_a, trans_b = (1 if a_col_major else 0), (0 if b_col_major else 1)
  unpack_fn = (
    "parakeet_f16_to_f32" if mma_dtype == "float16" else ("parakeet_bf16_to_f32" if mma_dtype == "bfloat16" else "")
  )

  def _unpack(expr_s: str) -> str:
    return f"{unpack_fn}({expr_s})" if unpack_fn else expr_s

  ws_has_mcast_row = bool(use_ws_tma and ws_cluster_eff is not None and ws_cluster_eff.uses_multicast_a)
  ws_has_mcast_col = bool(use_ws_tma and ws_cluster_eff is not None and ws_cluster_eff.uses_multicast_b)

  def _emit_wgmma_empty_arrive(stg_var: str, pad_a: str) -> None:
    lines.append(f"{pad_a}__syncwarp();")
    lines.append(f"{pad_a}if (parakeet_elect_one_sync()) {{")
    lines.append(f"{pad_a}  parakeet_mbarrier_arrive(&ab_empty_mbar[{stg_var}]);")
    if ws_has_mcast_row:
      lines.append(
        f"{pad_a}  if (parakeet_cta_n != 0u) parakeet_mbarrier_arrive_cluster(&ab_empty_mbar[{stg_var}], parakeet_cta_m);"
      )
    if ws_has_mcast_col and ws_cluster_eff is not None:
      lines.append(
        f"{pad_a}  if (parakeet_cta_m != 0u) parakeet_mbarrier_arrive_cluster(&ab_empty_mbar[{stg_var}], parakeet_cta_n * {ws_cluster_eff.cluster_m}u);"
      )
    lines.append(f"{pad_a}}}")

  def _emit_wgmma_compute(stg_expr: str | None, pad_c: str, *, pipelined_ws: bool = False) -> None:
    stg_s = stg_expr if stg_expr is not None else "0"
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000"
    )
    if not pipelined_ws:
      lines.append(f'{pad_c}asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");')
    lines.append(f'{pad_c}asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");')
    lines.append(f"{pad_c}#pragma unroll")
    lines.append(f"{pad_c}for (int parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk += {cfg.wgmma_k}) {{")
    if a_col_major:
      a_off = (
        f"parakeet_wg_id * {a_slab_elems} + parakeet_tk * {a_slab_fast}"
        if a_n_slabs > 1
        else f"parakeet_tk * {a_slab_fast} + parakeet_wg_id * 64"
      )
    else:
      a_off = f"(parakeet_wg_id * 64) * {a_slab_fast} + parakeet_tk"
    b_off = "parakeet_tk" if b_col_major else f"parakeet_tk * {b_slab_fast}"
    lines.append(
      f"{pad_c}  const unsigned long long parakeet_desc_a = parakeet_make_smem_desc("
      f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_a', stg_s, a_off, a_flat_sz)}), "
      f"{wgmma_lbo_a}u, {sbo_a}u, {swiz_desc_a}u, 0u);"
    )
    lines.append(
      f"{pad_c}  const unsigned long long parakeet_desc_b = parakeet_make_smem_desc("
      f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_b', stg_s, b_off, b_flat_sz)}), "
      f"{lbo_b}u, {sbo_b}u, {swiz_desc_b}u, 0u);"
    )
    _emit_wgmma_ptx_instruction(
      lines,
      cfg.wgmma_n,
      cfg.wgmma_k,
      mma_dtype,
      "parakeet_d",
      "parakeet_desc_a",
      "parakeet_desc_b",
      trans_a=trans_a,
      trans_b=trans_b,
      pad=pad_c + "  ",
    )
    lines.append(f"{pad_c}}}")
    lines.append(f'{pad_c}asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");')
    if pipelined_ws:
      lines.append(f"{pad_c}if (parakeet_prev_stage >= 0) {{")
      lines.append(f'{pad_c}  asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory");')
      lines.append(f"{pad_c}}}")
    else:
      lines.append(f'{pad_c}asm volatile("wgmma.wait_group.sync.aligned {cfg.wait_group};\\n" ::: "memory");')
    lines.append("#else")
    lines.append(f"{pad_c}{{")
    lines.append(f"{pad_c}  const int parakeet_wr0 = parakeet_wg_id * 64 + parakeet_wg_warp * 16 + parakeet_grp;")
    lines.append(f"{pad_c}  const int parakeet_wr1 = parakeet_wr0 + 8;")
    lines.append(f"{pad_c}  for (int parakeet_tk = 0; parakeet_tk < {bk}; ++parakeet_tk) {{")
    a_r0_e = (
      _sh_slab_rd_expr(
        "parakeet_sh_a",
        stg_s,
        "parakeet_tk",
        "parakeet_wr0",
        a_slab_fast,
        a_slab_elems,
        a_n_slabs,
        a_swiz_mode,
        a_flat_sz,
      )
      if a_col_major
      else _sh_slab_rd_expr(
        "parakeet_sh_a",
        stg_s,
        "parakeet_wr0",
        "parakeet_tk",
        a_slab_fast,
        a_slab_elems,
        a_n_slabs,
        a_swiz_mode,
        a_flat_sz,
      )
    )
    a_r1_e = (
      _sh_slab_rd_expr(
        "parakeet_sh_a",
        stg_s,
        "parakeet_tk",
        "parakeet_wr1",
        a_slab_fast,
        a_slab_elems,
        a_n_slabs,
        a_swiz_mode,
        a_flat_sz,
      )
      if a_col_major
      else _sh_slab_rd_expr(
        "parakeet_sh_a",
        stg_s,
        "parakeet_wr1",
        "parakeet_tk",
        a_slab_fast,
        a_slab_elems,
        a_n_slabs,
        a_swiz_mode,
        a_flat_sz,
      )
    )
    lines.append(f"{pad_c}    const float parakeet_av0 = {_unpack(a_r0_e)};")
    lines.append(f"{pad_c}    const float parakeet_av1 = {_unpack(a_r1_e)};")
    lines.append(f"{pad_c}    #pragma unroll")
    lines.append(f"{pad_c}    for (int parakeet_c8 = 0; parakeet_c8 < {n_chunks_8}; ++parakeet_c8) {{")
    lines.append(f"{pad_c}      const int parakeet_wc0 = parakeet_c8 * 8 + (parakeet_tid4 << 1);")
    lines.append(f"{pad_c}      const int parakeet_wc1 = parakeet_wc0 + 1;")
    b_c0_e = (
      _sh_slab_rd_expr(
        "parakeet_sh_b",
        stg_s,
        "parakeet_wc0",
        "parakeet_tk",
        b_slab_fast,
        b_slab_elems,
        b_n_slabs,
        b_swiz_mode,
        b_flat_sz,
      )
      if b_col_major
      else _sh_slab_rd_expr(
        "parakeet_sh_b",
        stg_s,
        "parakeet_tk",
        "parakeet_wc0",
        b_slab_fast,
        b_slab_elems,
        b_n_slabs,
        b_swiz_mode,
        b_flat_sz,
      )
    )
    b_c1_e = (
      _sh_slab_rd_expr(
        "parakeet_sh_b",
        stg_s,
        "parakeet_wc1",
        "parakeet_tk",
        b_slab_fast,
        b_slab_elems,
        b_n_slabs,
        b_swiz_mode,
        b_flat_sz,
      )
      if b_col_major
      else _sh_slab_rd_expr(
        "parakeet_sh_b",
        stg_s,
        "parakeet_tk",
        "parakeet_wc1",
        b_slab_fast,
        b_slab_elems,
        b_n_slabs,
        b_swiz_mode,
        b_flat_sz,
      )
    )
    lines.append(f"{pad_c}      const float parakeet_bv0 = {_unpack(b_c0_e)};")
    lines.append(f"{pad_c}      const float parakeet_bv1 = {_unpack(b_c1_e)};")
    lines.append(f"{pad_c}      parakeet_d[parakeet_c8 * 4 + 0] += parakeet_av0 * parakeet_bv0;")
    lines.append(f"{pad_c}      parakeet_d[parakeet_c8 * 4 + 1] += parakeet_av0 * parakeet_bv1;")
    lines.append(f"{pad_c}      parakeet_d[parakeet_c8 * 4 + 2] += parakeet_av1 * parakeet_bv0;")
    lines.append(f"{pad_c}      parakeet_d[parakeet_c8 * 4 + 3] += parakeet_av1 * parakeet_bv1;")
    lines.append(f"{pad_c}    }}")
    lines.append(f"{pad_c}  }}")
    lines.append(f"{pad_c}}}")
    lines.append("#endif")
    if pipelined_ws:
      lines.append(f"{pad_c}if (parakeet_prev_stage >= 0) {{")
      _emit_wgmma_empty_arrive("parakeet_prev_stage", pad_c + "  ")
      lines.append(f"{pad_c}}}")
      lines.append(f"{pad_c}parakeet_prev_stage = {stg_s};")

  i_var, j_var = plan.index[-2], plan.index[-1]
  skip_ep = {fold.result.uid, i_var.uid, j_var.uid}

  def _emit_wgmma_epilogue(ep_pad: str) -> None:
    lines.append(f"{ep_pad}#pragma unroll")
    lines.append(f"{ep_pad}for (int parakeet_c8 = 0; parakeet_c8 < {n_chunks_8}; ++parakeet_c8) {{")
    lines.append(f"{ep_pad}  #pragma unroll")
    lines.append(f"{ep_pad}  for (int parakeet_er = 0; parakeet_er < 2; ++parakeet_er) {{")
    _emit_modern_epilogue_pair(
      em,
      plan,
      fold,
      epilogue_stmts,
      skip_ep,
      pure_ep=pure_ep,
      piecewise_ep=piecewise_ep,
      split_k_enabled=split_k_enabled,
      can_vec2_f32=can_vec2_f32,
      fused_vec2_f32=fused_vec2_f32,
      lowp_ep=lowp_ep,
      ep_full=ep_full,
      row_expr="parakeet_i0 + parakeet_wg_id * 64 + parakeet_wg_warp * 16 + parakeet_grp + (parakeet_er << 3)",
      col_expr="parakeet_j0 + parakeet_c8 * 8 + (parakeet_tid4 << 1)",
      v0_expr="parakeet_d[parakeet_c8 * 4 + parakeet_er * 2]",
      v1_expr="parakeet_d[parakeet_c8 * 4 + parakeet_er * 2 + 1]",
      lines=lines,
      pad=ep_pad + "    ",
    )
    lines.append(f"{ep_pad}  }}")
    lines.append(f"{ep_pad}}}")

  ws_ops_tuple: tuple[TmaStageOperand, ...] = ()
  if use_ws_tma:
    assert tma_plan is not None and ws_cluster_eff is not None and a_unit is not None and b_unit is not None
    ws_roles = tma_plan[1]
    ws_ops_tuple = _build_modern_tma_operands(
      a_n_slabs=a_n_slabs,
      a_slab_elems=a_slab_elems,
      a_slab_fast=a_slab_fast,
      a_size=a_size,
      b_n_slabs=b_n_slabs,
      b_slab_elems=b_slab_elems,
      b_slab_fast=b_slab_fast,
      b_size=b_size,
      b_hw_slow=b_slow,
      elem_bytes=elem_bytes,
      use_dyn_smem=use_dyn_smem,
      a_col_major=a_col_major,
      b_col_major=b_col_major,
      cta_group=1,
    )

    def _emit_wgmma_before_compute(pad_b: str) -> None:
      lines.append(f"{pad_b}int parakeet_prev_stage = -1;")

    def _emit_wgmma_after_compute(pad_a: str) -> None:
      lines.append(f"{pad_a}if (parakeet_prev_stage >= 0) {{")
      lines.append(
        "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000"
      )
      lines.append(f'{pad_a}  asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");')
      lines.append("#endif")
      _emit_wgmma_empty_arrive("parakeet_prev_stage", pad_a + "  ")
      lines.append(f"{pad_a}}}")

    emit_warp_specialized_tma_pipeline(
      n_stages,
      bk,
      ws_roles,
      ws_cluster_eff,
      ws_ops_tuple,
      lambda stg, _kv, p: _emit_wgmma_compute(stg, p, pipelined_ws=True),
      lines,
      emit_epilogue=_emit_wgmma_epilogue,
      emit_before_compute=_emit_wgmma_before_compute,
      emit_after_compute=_emit_wgmma_after_compute,
      async_empty_commit=True,
      acc_stages=1,
      k_start_expr=k_start_e,
      k_end_expr=k_end_e,
      k_var="parakeet_k0",
      idx_t="long long",
      pad="  ",
    )
  else:
    emit_ring_buffer_loop(
      rb_plan,
      _emit_ab_stage,
      lambda stg, p: _emit_wgmma_compute(stg, p, pipelined_ws=False),
      lines,
      pad="  ",
      has_async_stage=(not round_tf32_nonws) and (a_unit is not None or b_unit is not None),
      single_stage_indexed=True,
    )
    _emit_wgmma_epilogue("  ")

  lines.append("}")

  written = {s.buf.uid for s in ir.walk_stmts(plan.after) if isinstance(s, ir.Store)}
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in plan.shape]
  wgmma_static_smem = 0 if dynamic_smem_bytes > 0 else (n_stages * (a_size + b_size) * elem_bytes)
  regs_pt = min(255, cfg.acc_regs_per_thread + 48)
  tiled_info: dict = {
    "bm": bm,
    "bn": bn,
    "bk": bk,
    "tm": 4,
    "tn": 4,
    "threads": threads,
    "dynamic_smem_bytes": dynamic_smem_bytes,
    "static_smem_bytes": wgmma_static_smem,
    "regs_per_thread": regs_pt,
    "elem_bytes": elem_bytes,
    "in_stages": n_stages,
    "epi_stages": budget.epi_stages,
    "acc_stages": 1,
    "tmem_columns_used": 0,
    "cta_group": 1,
    "barrier_kind": budget.barrier_kind,
    "ctas_per_sm": budget.ctas_per_sm,
    "matrix_unit": "wgmma",
    "wgmma_shape": cfg.wgmma_shape,
    "mma_dtype": mma_dtype,
    "swizzle_group": wgmma_swizzle_group,
    "arch_accelerated": True,
    "shape": shape_meta,
  }
  if n_stages >= 2:
    tiled_info["cp_async_stages"] = n_stages
  if split_k_enabled:
    kd = plan.reduce.shape[0]
    sk_dict: dict = {
      "k_dim": ("c", int(kd.value)) if isinstance(kd, ir.Const) else ("v", kd.name),
      "out_buf_idx": split_k_out_buf,
    }
    if split_k_out_mask:
      sk_dict["out_buf_mask"] = split_k_out_mask
    tiled_info["split_k"] = sk_dict

  fb_fn: KernelFn | None = None
  eff_cluster_dim = (1, 1, 1)
  if tma_plan is not None:
    tma_cluster, ws_roles, uses_tma = tma_plan
    eff_cluster = ws_cluster_eff if (use_ws_tma and ws_cluster_eff is not None) else tma_cluster
    tiled_info["cluster_shape"] = eff_cluster.cluster_shape
    tiled_info["warp_roles"] = ws_roles
    tiled_info["tma_eligible"] = uses_tma
    tiled_info["uses_tma"] = bool(use_ws_tma)
    if use_ws_tma:
      tiled_info["threads"] = ws_roles.total_threads
      tiled_info["warp_specialized"] = True
      tiled_info["tma_descriptor_params"] = ("parakeet_tmap_a", "parakeet_tmap_b")
      tiled_info["tma_operands"] = ws_tma_ops
      if eff_cluster.is_clustered:
        eff_cluster_dim = eff_cluster.cluster_dim
        tiled_info["launch_cluster"] = eff_cluster_dim
      fb_plan = emit_wgmma_cuda_kernel(
        loop,
        plan,
        free,
        type(em)(),
        prelude,
        row_idx,
        col_idx,
        fold,
        init_val,
        mma_dtype=mma_dtype,
        profile=profile,
        max_buffers=max_buffers,
        allow_blas=False,
        warp_specialized=False,
        config=cfg,
      )
      tiled_info["non_cluster_fallback"] = _build_fallback_dict(fb_plan, bk, True)
      fb_fn = fb_plan.extra.get("kernel_fn")

  _maybe_attach_dense_gemm(
    tiled_info,
    plan,
    fold,
    init_val,
    row_idx,
    col_idx,
    mma_dtype,
    allow_blas,
    em,
    scalars,
    bufs,
    a_unit,
    b_unit,
    profile,
    pure_ep=pure_ep,
  )
  ws_tx_ir = tuple(
    (op.tmap_param, op.stage_bytes, 1 if (is_clustered and op.side in ("row", "col")) else 0) for op in ws_ops_tuple
  )
  kfn = _verify_tiled_kernel_fn(
    plan,
    scalars,
    bufs,
    written,
    atom_kind="wgmma",
    threads=threads,
    bm=bm,
    bn=bn,
    bk=bk,
    in_stages=n_stages,
    static_smem_bytes=wgmma_static_smem,
    dynamic_smem_bytes=dynamic_smem_bytes,
    regs_per_thread=regs_pt,
    target=profile,
    tiled_meta=tiled_info,
    mma_atom=select_mma_atom("wmma", mma_dtype),
    smem_align=1024,
    cluster_shape=eff_cluster_dim,
    cta_group=1,
    use_ws_tma=use_ws_tma,
    tma_ops=ws_tma_ops,
    ws_roles=tma_plan[1] if (use_ws_tma and tma_plan is not None) else None,
    ws_stage_tx_bytes=ws_tx_ir,
    has_cp_async=(not use_ws_tma) and (not round_tf32_nonws) and (a_unit is not None or b_unit is not None),
    vec_width=2 if (can_vec2_f32 or fused_vec2_f32 is not None or lowp_ep is not None) else 1,
    fallback_fn=fb_fn if eff_cluster_dim != (1, 1, 1) else None,
  )
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": tiled_info, "arch_accelerated": True, "kernel_fn": kfn},
  )


# ---------------------------------------------------------------------------
# Blackwell SM100a tcgen05 + Multi-Stage TMEM Accumulator Ring & 2-SM Support
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Tcgen05Config:
  """Blackwell SM100a ``tcgen05`` MMA geometry and TMEM accumulator-ring plan."""

  bm: int
  bn: int
  bk: int
  cta_group: int
  tcgen05_m: int
  tcgen05_n: int
  tcgen05_k: int
  mma_dtype: str
  acc_cols: int
  acc_stages: int
  tmem_columns_used: int
  acc_stage_stride_cols: int
  cluster_shape: tuple[int, int]
  swizzle_mode: int
  pipeline: PipelineBudget
  dynamic_smem_bytes: int

  @property
  def tcgen05_shape(self) -> tuple[int, int, int]:
    return (self.tcgen05_m, self.tcgen05_n, self.tcgen05_k)

  @property
  def threads(self) -> int:
    return 128


def choose_tcgen05_config(
  profile: TargetProfile | None,
  mma_dtype: str = "bfloat16",
  *,
  m_hi: int | None = None,
  n_hi: int | None = None,
  k_hi: int | None = None,
  allow_2sm: bool = False,
  force_cta_group: int | None = None,
  allow_dynamic_smem: bool = True,
  persistent_tiles: bool = False,
) -> Tcgen05Config | None:
  """Select a Blackwell SM100a :class:`Tcgen05Config` via ``choose_tmem_tile_tradeoff``."""
  if profile is None or profile.kind != "cuda" or profile.tmem_columns <= 0:
    return None
  if not any(mu.kind == "tcgen05" and mma_dtype in mu.input_dtypes for mu in profile.matrix_units):
    return None

  is_half = mma_dtype in ("float16", "bfloat16")
  elem_bytes = 2 if is_half else 4
  tcgen05_k = 16 if is_half else 8
  bk_large = 32 if (not is_half or (k_hi is not None and k_hi <= 64)) else 64
  bk_small = 32

  if m_hi is not None and m_hi <= 64 and n_hi is not None and n_hi <= 64:
    candidates: list[tuple[int, int, int, int]] = [(64, 64, bk_small, 64)]
  elif m_hi is not None and m_hi <= 64:
    candidates = [(64, 128, bk_large, 128), (64, 64, bk_small, 64)]
  elif n_hi is not None and n_hi <= 64:
    candidates = [(128, 64, bk_large, 64), (64, 64, bk_small, 64)]
  elif n_hi is not None and n_hi >= 256 and k_hi is not None:
    candidates = [(128, 128, bk_large, 128), (128, 256, bk_large, 256)]
  else:
    candidates = [(128, 128, bk_large, 128), (64, 128, bk_large, 128)]

  k_tiles_hint = max(1, (k_hi + bk_large - 1) // bk_large) if (k_hi is not None and k_hi > 0) else None
  choice = choose_tmem_tile_tradeoff(
    profile, candidates, elem_bytes=elem_bytes, acc_elem_bytes=4, k_tiles_hint=k_tiles_hint, meta_bytes=256
  )
  if choice is None:
    choice = choose_tmem_tile_tradeoff(
      profile,
      [(64, 64, 32 if is_half else 16, 64)],
      elem_bytes=elem_bytes,
      acc_elem_bytes=4,
      k_tiles_hint=k_tiles_hint,
      meta_bytes=256,
    )
  if choice is None:
    return None

  bm_cta, bn, bk = choice.bm, choice.bn, choice.bk
  min_alloc = max(1, int(profile.tmem_min_alloc_cols))
  alloc_cols = ((choice.acc_cols + min_alloc - 1) // min_alloc) * min_alloc
  p2_cols = 32
  while p2_cols < alloc_cols and p2_cols < 512:
    p2_cols <<= 1
  alloc_cols = p2_cols
  if persistent_tiles:
    raw_stages = max(1, int(profile.tmem_columns) // alloc_cols)
    acc_stages = 4 if raw_stages >= 4 else (2 if raw_stages >= 2 else 1)
  else:
    acc_stages = 1
  tmem_columns_used = acc_stages * alloc_cols
  acc_stage_stride_cols = alloc_cols

  supports_2sm = (
    profile.has_dsmem
    and profile.max_cluster_size >= 2
    and any(
      mu.kind == "tcgen05" and mu.scope == "cta_group_2" and mma_dtype in mu.input_dtypes for mu in profile.matrix_units
    )
  )
  tiles_m_even = m_hi is not None and m_hi >= 2 * bm_cta and ((m_hi + bm_cta - 1) // bm_cta) % 2 == 0
  if force_cta_group == 2 and supports_2sm and bm_cta == 128:
    cta_group = 2
  elif force_cta_group == 1:
    cta_group = 1
  elif allow_2sm and supports_2sm and bm_cta == 128 and tiles_m_even:
    cta_group = 2
  else:
    cta_group = 1

  tcgen05_m = bm_cta * cta_group
  cluster_shape = (2, 1) if cta_group == 2 else (1, 1)
  in_stage_bytes = (bm_cta * bk + bn * bk) * elem_bytes
  mbar_meta = max(1024, mbarrier_smem_bytes(7, warp_specialized=True, acc_stages=acc_stages, uses_tmem=True) + 64)
  budget = choose_pipeline_budget(
    profile,
    in_stage_bytes,
    meta_bytes=mbar_meta,
    acc_cols=alloc_cols,
    k_tiles_hint=max(1, (k_hi + bk - 1) // bk) if (k_hi is not None and k_hi > 0) else None,
    target_ctas_per_sm=1,
    allow_dynamic_smem=allow_dynamic_smem,
  )
  raw_ab_bytes = budget.in_stages * in_stage_bytes
  dyn_smem = raw_ab_bytes if budget.use_dynamic_smem else 0
  swiz = smem_desc_swizzle_for_tile(bk * elem_bytes)
  return Tcgen05Config(
    bm=bm_cta,
    bn=bn,
    bk=bk,
    cta_group=cta_group,
    tcgen05_m=tcgen05_m,
    tcgen05_n=bn,
    tcgen05_k=tcgen05_k,
    mma_dtype=mma_dtype,
    acc_cols=alloc_cols,
    acc_stages=acc_stages,
    tmem_columns_used=tmem_columns_used,
    acc_stage_stride_cols=acc_stage_stride_cols,
    cluster_shape=cluster_shape,
    swizzle_mode=swiz,
    pipeline=budget,
    dynamic_smem_bytes=dyn_smem,
  )


def _emit_tcgen05_ld_16x256b_x8(lines: list[str], arr: str, addr_var: str, pad: str) -> None:
  reg_phs = ", ".join(f"%{i}" for i in range(32))
  out_ops = ", ".join(f'"=f"({arr}[{i}])' for i in range(32))
  lines.append(
    "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
  )
  lines.append(f'{pad}asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 {{{reg_phs}}}, [%32];\\n"')
  lines.append(f"{pad}  : {out_ops}")
  lines.append(f'{pad}  : "r"({addr_var}) : "memory");')
  lines.append(f'{pad}asm volatile("tcgen05.wait::ld.sync.aligned;\\n" ::: "memory");')
  lines.append("#endif")


def emit_tcgen05_cuda_kernel(
  loop: ir.ParLoop,
  plan: ir.SharedTilePlan,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  row_idx: int,
  col_idx: int,
  fold: ir.Fold,
  init_val: float,
  *,
  profile: TargetProfile,
  mma_dtype: str = "bfloat16",
  max_buffers: int | None = None,
  allow_blas: bool = True,
  warp_specialized: bool = False,
  persistent_tiles: bool | None = None,
  allow_2sm: bool | None = None,
  config: Tcgen05Config | None = None,
) -> KernelPlan:
  """Emit a statically verified Blackwell SM100a ``tcgen05`` + TMEM CUDA kernel.

  Supports:
  * Single-CTA (``cta_group=1``) and two-SM cooperative (``cta_group=2``) execution
    with mandatory verified non-cluster ``cta_group=1`` fallback.
  * **2-stage TMEM accumulator ping-pong** (#751 Phase 2) when ``persistent_tiles=True``
    (or automatically on multi-wave 1-CTA non-Split-K WS-TMA GEMMs when
    ``persistent_tiles is None``), allocating ``acc_stages = 2`` TMEM accumulator
    buffers so tile ``i``'s epilogue ``tcgen05.ld`` + activation + store overlaps
    with tile ``i + 1``'s ``tcgen05.mma`` — with exact 2-slot C++17 simulation parity.
  """
  m_hi, n_hi, k_hi = _plan_dim_bounds(plan)
  env_2sm = os.environ.get("PARAKEET_CUDA_TCGEN05_2SM", "").strip().lower() in ("1", "true", "yes", "on")
  eff_allow_2sm = env_2sm if allow_2sm is None else bool(allow_2sm)
  cfg = config or choose_tcgen05_config(
    profile,
    mma_dtype=mma_dtype,
    m_hi=m_hi,
    n_hi=n_hi,
    k_hi=k_hi,
    allow_2sm=eff_allow_2sm,
  )
  if cfg is None:
    raise Unsupported("TargetProfile does not support Blackwell tcgen05 for this dtype")

  is_half = mma_dtype in ("float16", "bfloat16")
  elem_bytes = 2 if is_half else 4
  bm, bn, bk = cfg.bm, cfg.bn, cfg.bk
  cta_group = cfg.cta_group
  threads = cfg.threads
  st_row, st_col = plan.stages[row_idx], plan.stages[col_idx]

  a_col_major = bool(
    _stage_prefers_dim0_fast(st_row)
    and (
      ((bm * elem_bytes) in (32, 64, 128) or (bm * elem_bytes) % 128 == 0)
      if is_half
      else ((bm * elem_bytes) >= 128 and (bm * elem_bytes) % 128 == 0)
    )
  )
  b_col_major = bool(
    cta_group == 2
    or (not _stage_prefers_dim0_fast(st_col))
    or (
      ((bn * elem_bytes) not in (32, 64, 128) and (bn * elem_bytes) % 128 != 0)
      if is_half
      else ((bn * elem_bytes) < 128 or (bn * elem_bytes) % 128 != 0)
    )
  )
  a_slow, a_fast = (bk, bm) if a_col_major else (bm, bk)
  b_slow, b_fast = (bn, bk) if b_col_major else (bk, bn)
  b_hw_slow = (bn // 2) if cta_group == 2 else b_slow
  a_swiz_mode, a_slab_fast, a_n_slabs, a_slab_elems, lbo_a, sbo_a, swiz_desc_a = _modern_mma_smem_layout(
    a_slow, a_fast, elem_bytes, atom_32b=(not is_half and a_col_major)
  )
  b_swiz_mode, b_slab_fast, b_n_slabs, b_slab_elems, lbo_b, sbo_b, swiz_desc_b = _modern_mma_smem_layout(
    b_slow, b_fast, elem_bytes, atom_32b=(not is_half and not b_col_major)
  )
  a_size, b_size = a_n_slabs * a_slab_elems, b_n_slabs * b_slab_elems

  expected_elt = Float16 if mma_dtype == "float16" else (BFloat16 if mma_dtype == "bfloat16" else Float32)
  a_unit = _extract_unit_stride_load(
    st_row, st_row.index[0] if a_col_major else st_row.index[1], expected_elt=expected_elt
  )
  b_unit = _extract_unit_stride_load(
    st_col, st_col.index[1] if b_col_major else st_col.index[0], expected_elt=expected_elt
  )
  row_low_inner = match_low_precision_stage(st_row) if is_half else None
  col_low_inner = match_low_precision_stage(st_col) if is_half else None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  if max_buffers is not None and len(bufs) > max_buffers:
    raise Unsupported(f"it uses {len(bufs)} arrays (cuda kernels are limited to {max_buffers})")

  m_div_bm = isinstance(plan.shape[-2], ir.Const) and int(plan.shape[-2].value) % bm == 0
  n_div_bn = isinstance(plan.shape[-1], ir.Const) and int(plan.shape[-1].value) % bn == 0
  k_div_bk = isinstance(plan.reduce.shape[0], ir.Const) and int(plan.reduce.shape[0].value) % bk == 0
  if plan.dim_hints is not None:
    mh, nh, kh = plan.dim_hints
    m_div_bm = m_div_bm or mh.divisible_by(bm)
    n_div_bn = n_div_bn or nh.divisible_by(bn)
    k_div_bk = k_div_bk or kh.divisible_by(bk)
  ep_full = m_div_bm and n_div_bn
  (
    epilogue_stmts,
    pure_ep,
    piecewise_ep,
    split_k_out_buf,
    split_k_out_mask,
    split_k_enabled,
    can_vec2_f32,
    fused_vec2_f32,
    lowp_ep,
  ) = _analyze_modern_epilogue(plan, fold, init_val, bufs, ep_full)
  if cta_group == 2:
    split_k_enabled = False
    split_k_out_buf = -1
    split_k_out_mask = 0

  tma_plan = _plan_tma_cluster_for_shared_tile(
    plan,
    profile,
    bm,
    bn,
    threads,
    [
      (st_row, a_unit, a_slab_fast, a_slow, elem_bytes),
      (st_col, b_unit, b_slab_fast, b_hw_slow, elem_bytes),
    ],
    allow_tmem=True,
  )
  use_ws_tma, ws_tma_ops, ws_cluster = _setup_modern_ws_tma(
    plan,
    st_row,
    st_col,
    a_unit,
    b_unit,
    bufs,
    scalars,
    tma_plan,
    warp_specialized=warp_specialized,
    mma_dtype=mma_dtype,
    bm=bm,
    bn=bn,
    m_hi=m_hi,
    n_hi=n_hi,
    a_slab_fast=a_slab_fast,
    a_slow=a_slow,
    b_slab_fast=b_slab_fast,
    b_hw_slow=b_hw_slow,
    swiz_desc_a=swiz_desc_a,
    swiz_desc_b=swiz_desc_b,
    a_col_major=a_col_major,
    b_col_major=b_col_major,
    split_k_enabled=split_k_enabled,
    cta_group=cta_group,
  )

  # #751 Phase 2: 2-stage TMEM accumulator ping-pong for persistent multi-tile 1-CTA WS-TMA kernels.
  env_pp_raw = os.environ.get("PARAKEET_CUDA_TCGEN05_PINGPONG", "").strip().lower()
  eff_persistent_tiles: bool | None = persistent_tiles
  if eff_persistent_tiles is None:
    if env_pp_raw in ("1", "true", "yes", "on"):
      eff_persistent_tiles = True
    elif env_pp_raw in ("0", "false", "no", "off"):
      eff_persistent_tiles = False
  max_tmem_stages = max(1, int(profile.tmem_columns) // cfg.acc_cols)
  can_persistent_pingpong = (
    use_ws_tma and cta_group == 1 and not split_k_enabled and not _has_interior_checks(plan) and max_tmem_stages >= 2
  )
  if eff_persistent_tiles is True and can_persistent_pingpong:
    use_persistent_pingpong = True
    ws_cluster = ClusterPlan(1, 1, 1, uses_dsmem=False, uses_2sm_mma=False)
  elif (
    eff_persistent_tiles is None
    and can_persistent_pingpong
    and (ws_cluster is None or not ws_cluster.is_clustered)
    and m_hi is not None
    and n_hi is not None
  ):
    total_tiles_hi = ((m_hi + bm - 1) // bm) * ((n_hi + bn - 1) // bn)
    sm_cnt = max(1, int(profile.num_compute_units))
    use_persistent_pingpong = total_tiles_hi >= 2 * sm_cnt
  else:
    use_persistent_pingpong = False

  acc_stages = 2 if use_persistent_pingpong else 1
  tmem_cols = cfg.acc_cols * acc_stages
  acc_stride = cfg.acc_cols

  in_stage_bytes = (a_size + b_size) * elem_bytes
  k_const = int(plan.reduce.shape[0].value) if isinstance(plan.reduce.shape[0], ir.Const) else None
  k_tiles_hint = max(1, (k_const + bk - 1) // bk) if (k_const is not None and k_const > 0) else None
  mbar_meta = max(1024, mbarrier_smem_bytes(7, warp_specialized=True, acc_stages=acc_stages, uses_tmem=True) + 128)
  budget = choose_pipeline_budget(
    profile,
    in_stage_bytes,
    meta_bytes=mbar_meta,
    acc_cols=cfg.acc_cols,
    k_tiles_hint=k_tiles_hint,
    target_ctas_per_sm=1,
    allow_dynamic_smem=True,
  )
  n_stages = budget.in_stages
  a_total_elems = ((n_stages * a_size * elem_bytes + 1023) // 1024) * (1024 // elem_bytes)
  dynamic_smem_bytes = (a_total_elems + n_stages * b_size) * elem_bytes if budget.use_dynamic_smem else 0

  ws_has_mcast_row = bool(use_ws_tma and ws_cluster is not None and cta_group == 1 and ws_cluster.uses_multicast_a)
  ws_has_mcast_col = bool(use_ws_tma and ws_cluster is not None and cta_group == 1 and ws_cluster.uses_multicast_b)
  ws_any_mcast = ws_has_mcast_row or ws_has_mcast_col

  for t in _plan_types(plan):
    em.ctype(t)
  for v in free:
    em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)

  tc_swizzle_group = choose_l2_swizzle_group(profile, bm, bn, elem_bytes, k_hint=k_const)
  is_clustered = bool((use_ws_tma and ws_cluster is not None and ws_cluster.is_clustered) or cta_group == 2)
  lines, _blk_for_tile, k_start_e, k_end_e = _emit_modern_mma_header_and_coords(
    em,
    plan,
    scalars,
    bufs,
    prelude,
    bm=bm,
    bn=bn,
    bk=bk,
    use_ws_tma=use_ws_tma,
    is_clustered=is_clustered,
    split_k_enabled=split_k_enabled,
    swizzle_group=tc_swizzle_group,
    defer_tile_coords=use_persistent_pingpong,
  )
  lines.append("  const int parakeet_ep_warp = (int)(parakeet_tid >> 5);")

  use_dyn_smem = dynamic_smem_bytes > 0
  elem_ct = "unsigned short" if is_half else "float"
  _emit_modern_smem_decls(
    lines,
    use_dyn_smem=use_dyn_smem,
    elem_ct=elem_ct,
    n_stages=n_stages,
    a_size=a_size,
    b_size=b_size,
    a_total_elems=a_total_elems,
  )

  rb_plan = RingBufferPlan(
    in_stages=n_stages,
    bk=bk,
    barrier_kind=budget.barrier_kind,
    threads=threads,
    k_start_expr=k_start_e,
    k_end_expr=k_end_e,
    idx_t="long long",
    barrier_stmt="__syncthreads();",
  )
  use_async_nonws_tc = (not use_ws_tma) and cta_group == 1 and rb_plan.is_pipelined

  lines.append("  __shared__ unsigned int parakeet_tmem_addr_smem;")
  if not use_ws_tma:
    if use_async_nonws_tc:
      lines.append(f"  __shared__ unsigned long long parakeet_tc_done_mbar[{n_stages}];")
    else:
      lines.append("  __shared__ unsigned long long parakeet_tc_step_mbar;")
  if cta_group == 2:
    lines.append("  __shared__ unsigned long long parakeet_tmem_dealloc_mbar;")
    if use_ws_tma:
      lines.append(f"  __shared__ unsigned long long parakeet_peer_full_mbar[{n_stages}];")
  lines.append("#if defined(PARAKEET_CUDA_SIMULATE)")
  lines.append(f"  __shared__ float parakeet_tmem_sim[{acc_stages}][{bm}][{bn}];")
  lines.append("#endif")

  if not use_ws_tma:
    emit_ring_buffer_decls(rb_plan, lines, "  ")
    lines.append(f"  __shared__ unsigned long long parakeet_acc_full_mbar[{acc_stages}];")
    lines.append(f"  __shared__ unsigned long long parakeet_acc_empty_mbar[{acc_stages}];")

  lines.append(f"  static const int PARAKEET_ACC_STAGES = {acc_stages};")
  lines.append(f"  static const unsigned int PARAKEET_ACC_STAGE_STRIDE_COLS = {acc_stride}u;")
  if cta_group == 2:
    lines.append("  const unsigned int parakeet_tmem_cta_rank = parakeet_cluster_rank();")
    lines.append(
      "  const unsigned short parakeet_tmem_peer_mask = (unsigned short)(0x3u << (parakeet_tmem_cta_rank & ~1u));"
    )
  lines.append("  if (parakeet_tid == 0) {")
  if not use_ws_tma:
    if use_async_nonws_tc:
      lines.append("    #pragma unroll")
      lines.append(f"    for (int parakeet_ds = 0; parakeet_ds < {n_stages}; ++parakeet_ds) {{")
      lines.append("      parakeet_mbarrier_init(&parakeet_tc_done_mbar[parakeet_ds], 1u);")
      lines.append("    }")
    else:
      lines.append("    parakeet_mbarrier_init(&parakeet_tc_step_mbar, 1u);")
    lines.append("    #pragma unroll")
    lines.append("    for (int parakeet_as = 0; parakeet_as < PARAKEET_ACC_STAGES; ++parakeet_as) {")
    lines.append("      parakeet_mbarrier_init(&parakeet_acc_full_mbar[parakeet_as], 1u);")
    lines.append("      parakeet_mbarrier_init(&parakeet_acc_empty_mbar[parakeet_as], 4u);")
    lines.append("    }")
  if cta_group == 2:
    lines.append("    parakeet_mbarrier_init(&parakeet_tmem_dealloc_mbar, 1u);")
    if use_ws_tma:
      lines.append("    #pragma unroll")
      lines.append(f"    for (int parakeet_ps = 0; parakeet_ps < {n_stages}; ++parakeet_ps) {{")
      lines.append("      parakeet_mbarrier_init(&parakeet_peer_full_mbar[parakeet_ps], 1u);")
      lines.append("    }")
  lines.append("  }")
  if cta_group == 2:
    lines.append("  parakeet_fence_mbarrier_init_cluster();")
    lines.append("  parakeet_cluster_sync();")
  lines.append("  if (parakeet_ep_warp == 0) {")
  lines.append(
    "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
  )
  lines.append("    unsigned int parakeet_tmem_s = parakeet_smem_ptr_to_u32(&parakeet_tmem_addr_smem);")
  lines.append(
    f'    asm volatile("tcgen05.alloc.cta_group::{cta_group}.sync.aligned.shared::cta.b32 [%0], %1;\\n" '
    f':: "r"(parakeet_tmem_s), "r"({tmem_cols}u) : "memory");'
  )
  lines.append(
    f'    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::{cta_group}.sync.aligned;\\n" ::: "memory");'
  )
  lines.append("#else")
  lines.append("    if (parakeet_tid == 0) parakeet_tmem_addr_smem = 0u;")
  lines.append("#endif")
  lines.append("  }")
  lines.append("  __syncthreads();")
  lines.append("  const unsigned int parakeet_tmem_base = parakeet_tmem_addr_smem;")
  if not use_ws_tma:
    if use_async_nonws_tc:
      lines.append(f"  unsigned int parakeet_tc_done_phase[{n_stages}];")
      lines.append("  #pragma unroll")
      lines.append(
        f"  for (int parakeet_ds = 0; parakeet_ds < {n_stages}; ++parakeet_ds) parakeet_tc_done_phase[parakeet_ds] = 0u;"
      )
    else:
      lines.append("  unsigned int parakeet_tc_step_phase = 0u;")
  if not use_persistent_pingpong:
    lines.append("  const unsigned int parakeet_tmem_stage_addr = parakeet_tmem_base;")
    lines.append("#if defined(PARAKEET_CUDA_SIMULATE)")
    sim_threads = tma_plan[1].total_threads if (use_ws_tma and tma_plan is not None) else threads
    lines.append(
      f"  for (int parakeet_zi = (int)parakeet_tid; parakeet_zi < {bm * bn}; parakeet_zi += {sim_threads}) {{"
    )
    lines.append(f"    parakeet_tmem_sim[0][parakeet_zi / {bn}][parakeet_zi % {bn}] = 0.0f;")
    lines.append("  }")
    lines.append("  __syncthreads();")
    lines.append("#endif")

  a_slow_v, a_fast_v = (st_row.index[1], st_row.index[0]) if a_col_major else (st_row.index[0], st_row.index[1])
  b_slow_v, b_fast_v = (st_col.index[0], st_col.index[1]) if b_col_major else (st_col.index[1], st_col.index[0])
  a_slow_lim, a_fast_lim = ("parakeet_K", "parakeet_M") if a_col_major else ("parakeet_M", "parakeet_K")
  b_slow_lim, b_fast_lim = ("parakeet_N", "parakeet_K") if b_col_major else ("parakeet_K", "parakeet_N")
  a_slow_full, a_fast_full = (k_div_bk, m_div_bm) if a_col_major else (m_div_bm, k_div_bk)
  b_slow_full, b_fast_full = (n_div_bn, k_div_bk) if b_col_major else (k_div_bk, n_div_bn)
  a_aligned_16 = plan.stage_align4[row_idx][0 if a_col_major else 1] if row_idx < len(plan.stage_align4) else False
  b_aligned_16 = plan.stage_align4[col_idx][1 if b_col_major else 0] if col_idx < len(plan.stage_align4) else False
  round_tf32_nonws = not is_half
  a_flat_sz = a_size if use_dyn_smem else None
  b_flat_sz = b_size if use_dyn_smem else None

  def _sh_ptr(name: str, stg: str, off_e: str, flat_sz: int | None) -> str:
    if flat_sz is not None:
      return f"(const void*)&{name}[({stg}) * {flat_sz} + ({off_e})]"
    return f"(const void*)&{name}[{stg}][{off_e}]"

  def _emit_ab_stage(stg_expr: str | None, k_expr: str, pad_s: str) -> None:
    stg_s = stg_expr if stg_expr is not None else "0"
    if use_async_nonws_tc and stg_expr == "parakeet_pref_stage":
      lines.append(
        "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
      )
      lines.append(f"{pad_s}if (parakeet_k0 > {k_start_e}) {{")
      lines.append(
        f"{pad_s}  parakeet_mbarrier_wait(&parakeet_tc_done_mbar[parakeet_pref_stage], parakeet_tc_done_phase[parakeet_pref_stage]);"
      )
      lines.append(f"{pad_s}  parakeet_tc_done_phase[parakeet_pref_stage] ^= 1u;")
      lines.append(f"{pad_s}  __syncthreads();")
      lines.append(f"{pad_s}}}")
      lines.append("#endif")
    for a_sl in range(a_n_slabs):
      a_fb = (
        (f"(parakeet_i0 + {a_sl * a_slab_fast})" if a_sl else "parakeet_i0")
        if a_col_major
        else (f"({k_expr} + {a_sl * a_slab_fast})" if a_sl else k_expr)
      )
      _emit_cuda_wmma_stage_load(
        em,
        st_row,
        "parakeet_sh_a",
        stg_s,
        a_slow,
        a_slab_fast,
        a_slab_fast,
        a_slow_v,
        a_fast_v,
        k_expr if a_col_major else "parakeet_i0",
        a_fb,
        a_slow_lim,
        a_fast_lim,
        threads,
        a_unit,
        lines,
        pad_s,
        slow_full=a_slow_full,
        fast_full=a_fast_full,
        aligned_16=a_aligned_16,
        swiz_mode=a_swiz_mode,
        flat_tile_size=a_flat_sz,
        sh_offset=a_sl * a_slab_elems,
        mma_dtype=mma_dtype,
        low_inner=row_low_inner,
        round_tf32=round_tf32_nonws,
      )
    if cta_group == 2:
      lines.append(
        "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
      )
      _emit_cuda_wmma_stage_load(
        em,
        st_col,
        "parakeet_sh_b",
        stg_s,
        b_hw_slow,
        b_slab_fast,
        b_slab_fast,
        b_slow_v,
        b_fast_v,
        f"(parakeet_j0 + (long long)(parakeet_tmem_cta_rank & 1u) * {b_hw_slow})",
        k_expr,
        b_slow_lim,
        b_fast_lim,
        threads,
        b_unit,
        lines,
        pad_s,
        slow_full=b_slow_full,
        fast_full=b_fast_full,
        aligned_16=b_aligned_16,
        swiz_mode=b_swiz_mode,
        flat_tile_size=b_flat_sz,
        mma_dtype=mma_dtype,
        low_inner=col_low_inner,
        round_tf32=round_tf32_nonws,
      )
      lines.append("#else")
      _emit_cuda_wmma_stage_load(
        em,
        st_col,
        "parakeet_sh_b",
        stg_s,
        b_slow,
        b_slab_fast,
        b_slab_fast,
        b_slow_v,
        b_fast_v,
        "parakeet_j0",
        k_expr,
        b_slow_lim,
        b_fast_lim,
        threads,
        b_unit,
        lines,
        pad_s,
        slow_full=b_slow_full,
        fast_full=b_fast_full,
        aligned_16=b_aligned_16,
        swiz_mode=b_swiz_mode,
        flat_tile_size=b_flat_sz,
        mma_dtype=mma_dtype,
        low_inner=col_low_inner,
        round_tf32=round_tf32_nonws,
      )
      lines.append("#endif")
    else:
      for b_sl in range(b_n_slabs):
        b_fb = (
          (f"({k_expr} + {b_sl * b_slab_fast})" if b_sl else k_expr)
          if b_col_major
          else (f"(parakeet_j0 + {b_sl * b_slab_fast})" if b_sl else "parakeet_j0")
        )
        _emit_cuda_wmma_stage_load(
          em,
          st_col,
          "parakeet_sh_b",
          stg_s,
          b_slow,
          b_slab_fast,
          b_slab_fast,
          b_slow_v,
          b_fast_v,
          "parakeet_j0" if b_col_major else k_expr,
          b_fb,
          b_slow_lim,
          b_fast_lim,
          threads,
          b_unit,
          lines,
          pad_s,
          slow_full=b_slow_full,
          fast_full=b_fast_full,
          aligned_16=b_aligned_16,
          swiz_mode=b_swiz_mode,
          flat_tile_size=b_flat_sz,
          sh_offset=b_sl * b_slab_elems,
          mma_dtype=mma_dtype,
          low_inner=col_low_inner,
          round_tf32=round_tf32_nonws,
        )

  idesc_val = encode_tcgen05_inst_desc(
    cfg.tcgen05_m, cfg.tcgen05_n, mma_dtype, a_major=1 if a_col_major else 0, b_major=0 if b_col_major else 1
  )
  tc_kind = "f16" if is_half else "tf32"
  unpack_fn = (
    "parakeet_f16_to_f32" if mma_dtype == "float16" else ("parakeet_bf16_to_f32" if mma_dtype == "bfloat16" else "")
  )
  sim_slot_idx = "parakeet_acc_stage" if use_persistent_pingpong else "0"

  def _unpack(expr_s: str) -> str:
    return f"{unpack_fn}({expr_s})" if unpack_fn else expr_s

  def _emit_tcgen05_mma_step(stg_expr: str | None, pad_c: str, *, in_ws_mma_warp: bool = False) -> None:
    stg_s = stg_expr if stg_expr is not None else "0"
    base_leader = (
      "parakeet_elect_one_sync()" if in_ws_mma_warp else "(parakeet_ep_warp == 0 && parakeet_elect_one_sync())"
    )
    a_off = f"parakeet_tk * {a_slab_fast}" if a_col_major else "parakeet_tk"
    b_off = "parakeet_tk" if b_col_major else f"parakeet_tk * {b_slab_fast}"
    en_d_cond = f"(parakeet_k0 == {k_start_e} && parakeet_tk == 0) ? 0u : 1u"
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
    )
    if not in_ws_mma_warp:
      lines.append(f'{pad_c}asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");')
      if cta_group == 2:
        lines.append(f"{pad_c}parakeet_cluster_sync();")
      leader_cond = f"((parakeet_tmem_cta_rank & 1u) == 0u && {base_leader})" if cta_group == 2 else base_leader
      lines.append(f"{pad_c}if ({leader_cond}) {{")
      lines.append(f"{pad_c}  #pragma unroll")
      lines.append(f"{pad_c}  for (int parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk += {cfg.tcgen05_k}) {{")
      lines.append(
        f"{pad_c}    const unsigned long long parakeet_desc_a = parakeet_make_smem_desc("
        f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_a', stg_s, a_off, a_flat_sz)}), "
        f"{lbo_a}u, {sbo_a}u, {swiz_desc_a}u, 1u);"
      )
      lines.append(
        f"{pad_c}    const unsigned long long parakeet_desc_b = parakeet_make_smem_desc("
        f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_b', stg_s, b_off, b_flat_sz)}), "
        f"{lbo_b}u, {sbo_b}u, {swiz_desc_b}u, 1u);"
      )
      lines.append(f"{pad_c}    const unsigned int parakeet_en_d = {en_d_cond};")
      lines.append(
        f'{pad_c}    asm volatile("{{\\n .reg .pred p;\\n setp.ne.u32 p, %4, 0;\\n '
        f'tcgen05.mma.cta_group::{cta_group}.kind::{tc_kind} [%0], %1, %2, %3, p;\\n}}\\n"'
      )
      lines.append(
        f'{pad_c}      :: "r"(parakeet_tmem_stage_addr), "l"(parakeet_desc_a), "l"(parakeet_desc_b), '
        f'"r"({idesc_val}u), "r"(parakeet_en_d) : "memory");'
      )
      lines.append(f"{pad_c}  }}")
      if use_async_nonws_tc:
        lines.append(
          f"{pad_c}  const unsigned int parakeet_dn_s = parakeet_smem_ptr_to_u32(&parakeet_tc_done_mbar[{stg_s}]);"
        )
        lines.append(
          f'{pad_c}  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" '
          ':: "r"(parakeet_dn_s) : "memory");'
        )
        lines.append(f"{pad_c}}}")
      else:
        lines.append(f"{pad_c}  const unsigned int parakeet_step_s = parakeet_smem_ptr_to_u32(&parakeet_tc_step_mbar);")
        if cta_group == 2:
          lines.append(
            f'{pad_c}  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\\n" '
            ':: "r"(parakeet_step_s), "h"(parakeet_tmem_peer_mask) : "memory");'
          )
        else:
          lines.append(
            f'{pad_c}  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" '
            ':: "r"(parakeet_step_s) : "memory");'
          )
        lines.append(f"{pad_c}}}")
        lines.append(f"{pad_c}parakeet_mbarrier_wait(&parakeet_tc_step_mbar, parakeet_tc_step_phase);")
        lines.append(f"{pad_c}parakeet_tc_step_phase ^= 1u;")
    elif cta_group == 2:
      lines.append(f"{pad_c}if ((parakeet_tmem_cta_rank & 1u) != 0u) {{")
      lines.append(f"{pad_c}  if (parakeet_elect_one_sync()) {{")
      lines.append(
        f"{pad_c}    parakeet_mbarrier_arrive_cluster(&parakeet_peer_full_mbar[{stg_s}], parakeet_tmem_cta_rank ^ 1u);"
      )
      lines.append(f"{pad_c}  }}")
      lines.append(f"{pad_c}}} else {{")
      lines.append(f"{pad_c}  parakeet_mbarrier_wait(&parakeet_peer_full_mbar[{stg_s}], parakeet_cons_phase);")
      lines.append(f"{pad_c}  if (parakeet_elect_one_sync()) {{")
      lines.append(f"{pad_c}    #pragma unroll")
      lines.append(f"{pad_c}    for (int parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk += {cfg.tcgen05_k}) {{")
      lines.append(
        f"{pad_c}      const unsigned long long parakeet_desc_a = parakeet_make_smem_desc("
        f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_a', stg_s, a_off, a_flat_sz)}), "
        f"{lbo_a}u, {sbo_a}u, {swiz_desc_a}u, 1u);"
      )
      lines.append(
        f"{pad_c}      const unsigned long long parakeet_desc_b = parakeet_make_smem_desc("
        f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_b', stg_s, b_off, b_flat_sz)}), "
        f"{lbo_b}u, {sbo_b}u, {swiz_desc_b}u, 1u);"
      )
      lines.append(f"{pad_c}      const unsigned int parakeet_en_d = {en_d_cond};")
      lines.append(
        f'{pad_c}      asm volatile("{{\\n .reg .pred p;\\n setp.ne.u32 p, %4, 0;\\n '
        f'tcgen05.mma.cta_group::2.kind::{tc_kind} [%0], %1, %2, %3, p;\\n}}\\n"'
      )
      lines.append(
        f'{pad_c}        :: "r"(parakeet_tmem_stage_addr), "l"(parakeet_desc_a), "l"(parakeet_desc_b), '
        f'"r"({idesc_val}u), "r"(parakeet_en_d) : "memory");'
      )
      lines.append(f"{pad_c}    }}")
      lines.append(f"{pad_c}    const unsigned int parakeet_em_s = parakeet_smem_ptr_to_u32(&ab_empty_mbar[{stg_s}]);")
      lines.append(
        f'{pad_c}    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\\n" '
        ':: "r"(parakeet_em_s), "h"(parakeet_tmem_peer_mask) : "memory");'
      )
      lines.append(f"{pad_c}  }}")
      lines.append(f"{pad_c}}}")
    else:
      lines.append(f"{pad_c}if (parakeet_elect_one_sync()) {{")
      lines.append(f"{pad_c}  #pragma unroll")
      lines.append(f"{pad_c}  for (int parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk += {cfg.tcgen05_k}) {{")
      lines.append(
        f"{pad_c}    const unsigned long long parakeet_desc_a = parakeet_make_smem_desc("
        f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_a', stg_s, a_off, a_flat_sz)}), "
        f"{lbo_a}u, {sbo_a}u, {swiz_desc_a}u, 1u);"
      )
      lines.append(
        f"{pad_c}    const unsigned long long parakeet_desc_b = parakeet_make_smem_desc("
        f"parakeet_smem_ptr_to_u32({_sh_ptr('parakeet_sh_b', stg_s, b_off, b_flat_sz)}), "
        f"{lbo_b}u, {sbo_b}u, {swiz_desc_b}u, 1u);"
      )
      lines.append(f"{pad_c}    const unsigned int parakeet_en_d = {en_d_cond};")
      lines.append(
        f'{pad_c}    asm volatile("{{\\n .reg .pred p;\\n setp.ne.u32 p, %4, 0;\\n '
        f'tcgen05.mma.cta_group::1.kind::{tc_kind} [%0], %1, %2, %3, p;\\n}}\\n"'
      )
      lines.append(
        f'{pad_c}      :: "r"(parakeet_tmem_stage_addr), "l"(parakeet_desc_a), "l"(parakeet_desc_b), '
        f'"r"({idesc_val}u), "r"(parakeet_en_d) : "memory");'
      )
      lines.append(f"{pad_c}  }}")
      lines.append(f"{pad_c}  const unsigned int parakeet_em_s = parakeet_smem_ptr_to_u32(&ab_empty_mbar[{stg_s}]);")
      if ws_any_mcast and ws_cluster is not None:
        lines.append(f"{pad_c}  unsigned short parakeet_em_mask = (unsigned short)(1u << parakeet_cta_rank);")
        if ws_has_mcast_row:
          lines.append(
            f"{pad_c}  if (parakeet_cta_n != 0u) parakeet_em_mask |= (unsigned short)(1u << parakeet_cta_m);"
          )
        if ws_has_mcast_col:
          lines.append(
            f"{pad_c}  if (parakeet_cta_m != 0u) parakeet_em_mask |= (unsigned short)(1u << (parakeet_cta_n * {ws_cluster.cluster_m}u));"
          )
        lines.append(
          f'{pad_c}  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\\n" '
          ':: "r"(parakeet_em_s), "h"(parakeet_em_mask) : "memory");'
        )
      else:
        lines.append(
          f'{pad_c}  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" '
          ':: "r"(parakeet_em_s) : "memory");'
        )
      lines.append(f"{pad_c}}}")
    lines.append("#elif defined(PARAKEET_CUDA_SIMULATE)")
    if in_ws_mma_warp:
      lines.append(f"{pad_c}for (int parakeet_tr = parakeet_lane; parakeet_tr < {bm}; parakeet_tr += 32) {{")
      lines.append(f"{pad_c}  float parakeet_arow[{bk}];")
      lines.append(f"{pad_c}  for (int parakeet_tk = 0; parakeet_tk < {bk}; ++parakeet_tk) {{")
      a_sim_e = (
        _sh_slab_rd_expr(
          "parakeet_sh_a",
          stg_s,
          "parakeet_tk",
          "parakeet_tr",
          a_slab_fast,
          a_slab_elems,
          a_n_slabs,
          a_swiz_mode,
          a_flat_sz,
        )
        if a_col_major
        else _sh_slab_rd_expr(
          "parakeet_sh_a",
          stg_s,
          "parakeet_tr",
          "parakeet_tk",
          a_slab_fast,
          a_slab_elems,
          a_n_slabs,
          a_swiz_mode,
          a_flat_sz,
        )
      )
      lines.append(f"{pad_c}    parakeet_arow[parakeet_tk] = {_unpack(a_sim_e)};")
      lines.append(f"{pad_c}  }}")
      lines.append(f"{pad_c}  for (int parakeet_tc = 0; parakeet_tc < {bn}; ++parakeet_tc) {{")
      lines.append(f"{pad_c}    float parakeet_s = parakeet_tmem_sim[{sim_slot_idx}][parakeet_tr][parakeet_tc];")
      lines.append(f"{pad_c}    for (int parakeet_tk = 0; parakeet_tk < {bk}; ++parakeet_tk) {{")
      b_sim_e = (
        _sh_slab_rd_expr(
          "parakeet_sh_b",
          stg_s,
          "parakeet_tc",
          "parakeet_tk",
          b_slab_fast,
          b_slab_elems,
          b_n_slabs,
          b_swiz_mode,
          b_flat_sz,
        )
        if b_col_major
        else _sh_slab_rd_expr(
          "parakeet_sh_b",
          stg_s,
          "parakeet_tk",
          "parakeet_tc",
          b_slab_fast,
          b_slab_elems,
          b_n_slabs,
          b_swiz_mode,
          b_flat_sz,
        )
      )
      lines.append(f"{pad_c}      parakeet_s += parakeet_arow[parakeet_tk] * {_unpack(b_sim_e)};")
      lines.append(f"{pad_c}    }}")
      lines.append(f"{pad_c}    parakeet_tmem_sim[{sim_slot_idx}][parakeet_tr][parakeet_tc] = parakeet_s;")
      lines.append(f"{pad_c}  }}")
      lines.append(f"{pad_c}}}")
      lines.append(f"{pad_c}__syncwarp();")
      lines.append(f"{pad_c}if (parakeet_elect_one_sync()) parakeet_mbarrier_arrive(&ab_empty_mbar[{stg_s}]);")
    else:
      cols_per_chunk = bn if bm == 128 else (bn // 2)
      lines.append(f"{pad_c}{{")
      if bm == 128:
        lines.append(f"{pad_c}  const int parakeet_tr = (int)parakeet_tid;")
        lines.append(f"{pad_c}  const int parakeet_tc0 = 0;")
      else:
        lines.append(f"{pad_c}  const int parakeet_tr = (int)(parakeet_tid >> 1);")
        lines.append(f"{pad_c}  const int parakeet_tc0 = (int)(parakeet_tid & 1) * {cols_per_chunk};")
      lines.append(f"{pad_c}  float parakeet_arow[{bk}];")
      lines.append(f"{pad_c}  for (int parakeet_tk = 0; parakeet_tk < {bk}; ++parakeet_tk) {{")
      a_sim_e = (
        _sh_slab_rd_expr(
          "parakeet_sh_a",
          stg_s,
          "parakeet_tk",
          "parakeet_tr",
          a_slab_fast,
          a_slab_elems,
          a_n_slabs,
          a_swiz_mode,
          a_flat_sz,
        )
        if a_col_major
        else _sh_slab_rd_expr(
          "parakeet_sh_a",
          stg_s,
          "parakeet_tr",
          "parakeet_tk",
          a_slab_fast,
          a_slab_elems,
          a_n_slabs,
          a_swiz_mode,
          a_flat_sz,
        )
      )
      lines.append(f"{pad_c}    parakeet_arow[parakeet_tk] = {_unpack(a_sim_e)};")
      lines.append(f"{pad_c}  }}")
      lines.append(
        f"{pad_c}  for (int parakeet_tc = parakeet_tc0; parakeet_tc < parakeet_tc0 + {cols_per_chunk}; ++parakeet_tc) {{"
      )
      lines.append(f"{pad_c}    float parakeet_s = parakeet_tmem_sim[0][parakeet_tr][parakeet_tc];")
      lines.append(f"{pad_c}    for (int parakeet_tk = 0; parakeet_tk < {bk}; ++parakeet_tk) {{")
      b_sim_e = (
        _sh_slab_rd_expr(
          "parakeet_sh_b",
          stg_s,
          "parakeet_tc",
          "parakeet_tk",
          b_slab_fast,
          b_slab_elems,
          b_n_slabs,
          b_swiz_mode,
          b_flat_sz,
        )
        if b_col_major
        else _sh_slab_rd_expr(
          "parakeet_sh_b",
          stg_s,
          "parakeet_tk",
          "parakeet_tc",
          b_slab_fast,
          b_slab_elems,
          b_n_slabs,
          b_swiz_mode,
          b_flat_sz,
        )
      )
      lines.append(f"{pad_c}      parakeet_s += parakeet_arow[parakeet_tk] * {_unpack(b_sim_e)};")
      lines.append(f"{pad_c}    }}")
      lines.append(f"{pad_c}    parakeet_tmem_sim[0][parakeet_tr][parakeet_tc] = parakeet_s;")
      lines.append(f"{pad_c}  }}")
      lines.append(f"{pad_c}}}")
    if in_ws_mma_warp:
      lines.append("#else")
      lines.append(f"{pad_c}__syncwarp();")
      lines.append(f"{pad_c}if (parakeet_elect_one_sync()) parakeet_mbarrier_arrive(&ab_empty_mbar[{stg_s}]);")
    lines.append("#endif")

  i_var, j_var = plan.index[-2], plan.index[-1]
  skip_ep = {fold.result.uid, i_var.uid, j_var.uid}
  m_passes = max(1, bm // 64)
  init_add = f" + {repr(float(init_val))}f" if init_val != 0.0 else ""
  dp_expr = "(parakeet_ep_warp * 32 + parakeet_mp * 16)" if bm == 128 else "(parakeet_ep_warp * 32)"
  cta_row_expr = (
    "parakeet_ep_warp * 32 + parakeet_mp * 16 + (parakeet_lane >> 2) + 8 * parakeet_row_half"
    if bm == 128
    else "parakeet_ep_warp * 16 + (parakeet_lane >> 2) + 8 * parakeet_row_half"
  )

  def _emit_tcgen05_epilogue(ep_pad: str) -> None:
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
    )
    lines.append(f'{ep_pad}asm volatile("tcgen05.fence::after_thread_sync;\\n" ::: "memory");')
    lines.append("#endif")
    lines.append(f"{ep_pad}#pragma unroll")
    lines.append(f"{ep_pad}for (int parakeet_mp = 0; parakeet_mp < {m_passes}; ++parakeet_mp) {{")
    lines.append(f"{ep_pad}  #pragma unroll")
    lines.append(f"{ep_pad}  for (int parakeet_cs = 0; parakeet_cs < {bn}; parakeet_cs += 64) {{")
    lines.append(f"{ep_pad}    float parakeet_tmem_r[32];")
    lines.append(f"{ep_pad}    if ({k_start_e} >= {k_end_e}) {{")
    lines.append(f"{ep_pad}      #pragma unroll")
    lines.append(
      f"{ep_pad}      for (int parakeet_zi = 0; parakeet_zi < 32; ++parakeet_zi) parakeet_tmem_r[parakeet_zi] = 0.0f;"
    )
    lines.append(f"{ep_pad}    }} else {{")
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
    )
    lines.append(
      f"{ep_pad}      const unsigned int parakeet_ld_addr = parakeet_tmem_stage_addr "
      f"+ (((unsigned int){dp_expr}) << 16) + (unsigned int)parakeet_cs;"
    )
    _emit_tcgen05_ld_16x256b_x8(lines, "parakeet_tmem_r", "parakeet_ld_addr", ep_pad + "      ")
    lines.append("#elif defined(PARAKEET_CUDA_SIMULATE)")
    lines.append(f"{ep_pad}      #pragma unroll")
    lines.append(f"{ep_pad}      for (int parakeet_k8 = 0; parakeet_k8 < 8; ++parakeet_k8) {{")
    lines.append(f"{ep_pad}        #pragma unroll")
    lines.append(f"{ep_pad}        for (int parakeet_e = 0; parakeet_e < 4; ++parakeet_e) {{")
    lines.append(f"{ep_pad}          const int parakeet_row_half = parakeet_e >> 1;")
    lines.append(f"{ep_pad}          const int parakeet_cta_row = {cta_row_expr};")
    lines.append(
      f"{ep_pad}          const int parakeet_cta_col = parakeet_cs + parakeet_k8 * 8 + (parakeet_tid4 << 1) + (parakeet_e & 1);"
    )
    lines.append(
      f"{ep_pad}          parakeet_tmem_r[parakeet_k8 * 4 + parakeet_e] = parakeet_tmem_sim[{sim_slot_idx}][parakeet_cta_row][parakeet_cta_col];"
    )
    lines.append(f"{ep_pad}        }}")
    lines.append(f"{ep_pad}      }}")
    lines.append("#else")
    lines.append(f"{ep_pad}      #pragma unroll")
    lines.append(
      f"{ep_pad}      for (int parakeet_zi = 0; parakeet_zi < 32; ++parakeet_zi) parakeet_tmem_r[parakeet_zi] = 0.0f;"
    )
    lines.append("#endif")
    lines.append(f"{ep_pad}    }}")
    lines.append(f"{ep_pad}    #pragma unroll")
    lines.append(f"{ep_pad}    for (int parakeet_k8 = 0; parakeet_k8 < 8; ++parakeet_k8) {{")
    lines.append(f"{ep_pad}      #pragma unroll")
    lines.append(f"{ep_pad}      for (int parakeet_row_half = 0; parakeet_row_half < 2; ++parakeet_row_half) {{")
    lines.append(f"{ep_pad}        const int parakeet_cta_row = {cta_row_expr};")
    lines.append(f"{ep_pad}        const int parakeet_cta_col = parakeet_cs + parakeet_k8 * 8 + (parakeet_tid4 << 1);")
    _emit_modern_epilogue_pair(
      em,
      plan,
      fold,
      epilogue_stmts,
      skip_ep,
      pure_ep=pure_ep,
      piecewise_ep=piecewise_ep,
      split_k_enabled=split_k_enabled,
      can_vec2_f32=can_vec2_f32,
      fused_vec2_f32=fused_vec2_f32,
      lowp_ep=lowp_ep,
      ep_full=ep_full,
      row_expr="parakeet_i0 + parakeet_cta_row",
      col_expr="parakeet_j0 + parakeet_cta_col",
      v0_expr=f"parakeet_tmem_r[parakeet_k8 * 4 + parakeet_row_half * 2]{init_add}",
      v1_expr=f"parakeet_tmem_r[parakeet_k8 * 4 + parakeet_row_half * 2 + 1]{init_add}",
      lines=lines,
      pad=ep_pad + "        ",
    )
    lines.append(f"{ep_pad}      }}")
    lines.append(f"{ep_pad}    }}")
    lines.append(f"{ep_pad}  }}")
    lines.append(f"{ep_pad}}}")

  ws_ops_tuple: tuple[TmaStageOperand, ...] = ()
  if use_ws_tma:
    assert tma_plan is not None and ws_cluster is not None and a_unit is not None and b_unit is not None
    ws_roles = tma_plan[1]
    ws_ops_tuple = _build_modern_tma_operands(
      a_n_slabs=a_n_slabs,
      a_slab_elems=a_slab_elems,
      a_slab_fast=a_slab_fast,
      a_size=a_size,
      b_n_slabs=b_n_slabs,
      b_slab_elems=b_slab_elems,
      b_slab_fast=b_slab_fast,
      b_size=b_size,
      b_hw_slow=b_hw_slow,
      elem_bytes=elem_bytes,
      use_dyn_smem=use_dyn_smem,
      a_col_major=a_col_major,
      b_col_major=b_col_major,
      cta_group=cta_group,
    )

    def _emit_tcgen05_ws_before_compute(pad_b: str) -> None:
      if not use_persistent_pingpong:
        return
      lines.append("#if defined(PARAKEET_CUDA_SIMULATE)")
      lines.append(f"{pad_b}for (int parakeet_zr = parakeet_lane; parakeet_zr < {bm}; parakeet_zr += 32) {{")
      lines.append(f"{pad_b}  for (int parakeet_zc = 0; parakeet_zc < {bn}; ++parakeet_zc) {{")
      lines.append(f"{pad_b}    parakeet_tmem_sim[parakeet_acc_stage][parakeet_zr][parakeet_zc] = 0.0f;")
      lines.append(f"{pad_b}  }}")
      lines.append(f"{pad_b}}}")
      lines.append(f"{pad_b}__syncwarp();")
      lines.append("#endif")

    def _emit_tcgen05_ws_after_compute(pad_a: str) -> None:
      acc_mbar_idx = "parakeet_acc_stage" if use_persistent_pingpong else "0"
      lines.append(
        "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
      )
      fin_ws_cond = (
        "(parakeet_tmem_cta_rank & 1u) == 0u && parakeet_elect_one_sync()"
        if cta_group == 2
        else "parakeet_elect_one_sync()"
      )
      lines.append(f"{pad_a}if ({fin_ws_cond}) {{")
      lines.append(
        f"{pad_a}  const unsigned int parakeet_cm_s = parakeet_smem_ptr_to_u32(&parakeet_acc_full_mbar[{acc_mbar_idx}]);"
      )
      if cta_group == 2:
        lines.append(
          f'{pad_a}  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\\n" '
          ':: "r"(parakeet_cm_s), "h"(parakeet_tmem_peer_mask) : "memory");'
        )
      else:
        lines.append(
          f'{pad_a}  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" '
          ':: "r"(parakeet_cm_s) : "memory");'
        )
      lines.append(f"{pad_a}}}")
      lines.append("#else")
      lines.append(f"{pad_a}__syncwarp();")
      lines.append(
        f"{pad_a}if (parakeet_elect_one_sync()) parakeet_mbarrier_arrive(&parakeet_acc_full_mbar[{acc_mbar_idx}]);"
      )
      lines.append("#endif")

    def _emit_tc_pers_coords(tile_id_var: str, p: str) -> None:
      _emit_modern_tile_coords(
        em,
        plan,
        tile_id_var,
        lines,
        bm=bm,
        bn=bn,
        swizzle_group=tc_swizzle_group,
        is_clustered=False,
        split_k_enabled=False,
        pad=p,
      )

    emit_warp_specialized_tma_pipeline(
      n_stages,
      bk,
      ws_roles,
      ws_cluster,
      ws_ops_tuple,
      lambda stg, _kv, p: _emit_tcgen05_mma_step(stg, p, in_ws_mma_warp=True),
      lines,
      emit_epilogue=_emit_tcgen05_epilogue,
      emit_before_compute=_emit_tcgen05_ws_before_compute if use_persistent_pingpong else None,
      emit_after_compute=_emit_tcgen05_ws_after_compute,
      emit_tile_coords=_emit_tc_pers_coords if use_persistent_pingpong else None,
      async_empty_commit=True,
      async_acc_commit=True,
      acc_stages=acc_stages,
      persistent_tiles=use_persistent_pingpong,
      total_tiles_expr="(parakeet_nb_m * parakeet_nb_n)",
      k_start_expr=k_start_e,
      k_end_expr=k_end_e,
      k_var="parakeet_k0",
      idx_t="long long",
      pad="  ",
    )
  else:
    emit_ring_buffer_loop(
      rb_plan,
      _emit_ab_stage,
      lambda stg, p: _emit_tcgen05_mma_step(stg, p, in_ws_mma_warp=False),
      lines,
      pad="  ",
      has_async_stage=(not round_tf32_nonws) and (a_unit is not None or b_unit is not None),
      single_stage_indexed=True,
    )
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
    )
    fin_cond = (
      "(parakeet_tmem_cta_rank & 1u) == 0u && parakeet_ep_warp == 0 && parakeet_elect_one_sync()"
      if cta_group == 2
      else "parakeet_ep_warp == 0 && parakeet_elect_one_sync()"
    )
    lines.append(f"  if ({fin_cond}) {{")
    lines.append("    const unsigned int parakeet_cm_s = parakeet_smem_ptr_to_u32(&parakeet_acc_full_mbar[0]);")
    if cta_group == 2:
      lines.append(
        '    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\\n" '
        ':: "r"(parakeet_cm_s), "h"(parakeet_tmem_peer_mask) : "memory");'
      )
    else:
      lines.append(
        '    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" '
        ':: "r"(parakeet_cm_s) : "memory");'
      )
    lines.append("  }")
    lines.append("  parakeet_mbarrier_wait(&parakeet_acc_full_mbar[0], 0u);")
    lines.append("#else")
    lines.append("  __syncthreads();")
    lines.append("#endif")
    _emit_tcgen05_epilogue("  ")
    lines.append("  if (parakeet_elect_one_sync()) parakeet_mbarrier_arrive(&parakeet_acc_empty_mbar[0]);")

  lines.append("  __syncthreads();")
  if cta_group == 2:
    lines.append(
      "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
    )
    lines.append("  if (parakeet_tid == 0) {")
    lines.append("    parakeet_mbarrier_arrive_cluster(&parakeet_tmem_dealloc_mbar, parakeet_tmem_cta_rank ^ 1u);")
    lines.append("    parakeet_mbarrier_wait(&parakeet_tmem_dealloc_mbar, 0u);")
    lines.append("  }")
    lines.append("  parakeet_cluster_sync();")
    lines.append("#endif")
  lines.append("  if (parakeet_ep_warp == 0) {")
  lines.append(
    "#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200"
  )
  lines.append(
    f'    asm volatile("tcgen05.dealloc.cta_group::{cta_group}.sync.aligned.b32 %0, %1;\\n" '
    f':: "r"(parakeet_tmem_base), "r"({tmem_cols}u) : "memory");'
  )
  lines.append("#endif")
  lines.append("  }")
  lines.append("}")

  written = {s.buf.uid for s in ir.walk_stmts(plan.after) if isinstance(s, ir.Store)}
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in plan.shape]
  tc_static_smem = 0 if dynamic_smem_bytes > 0 else (n_stages * (a_size + b_size) * elem_bytes)
  tiled_info: dict = {
    "bm": bm,
    "bn": bn,
    "bk": bk,
    "tm": 4,
    "tn": 4,
    "threads": threads,
    "dynamic_smem_bytes": dynamic_smem_bytes,
    "static_smem_bytes": tc_static_smem,
    "regs_per_thread": 96,
    "elem_bytes": elem_bytes,
    "persistent_mode": 1 if use_persistent_pingpong else 0,
    "scheduler": "static_persistent" if use_persistent_pingpong else "direct_grid",
    "in_stages": n_stages,
    "epi_stages": budget.epi_stages,
    "acc_stages": acc_stages,
    "tmem_columns_used": tmem_cols,
    "acc_stage_stride_cols": acc_stride,
    "cta_group": cta_group,
    "barrier_kind": budget.barrier_kind,
    "ctas_per_sm": budget.ctas_per_sm,
    "matrix_unit": "tcgen05",
    "tcgen05_shape": cfg.tcgen05_shape,
    "mma_dtype": mma_dtype,
    "swizzle_group": tc_swizzle_group,
    "arch_accelerated": True,
    "shape": shape_meta,
  }
  if n_stages >= 2:
    tiled_info["cp_async_stages"] = n_stages
  if split_k_enabled:
    kd = plan.reduce.shape[0]
    sk_dict = {
      "k_dim": ("c", int(kd.value)) if isinstance(kd, ir.Const) else ("v", kd.name),
      "out_buf_idx": split_k_out_buf,
    }
    if split_k_out_mask:
      sk_dict["out_buf_mask"] = split_k_out_mask
    tiled_info["split_k"] = sk_dict

  eff_cluster_dim = (1, 1, 1)
  if tma_plan is not None:
    tma_cluster, ws_roles, uses_tma = tma_plan
    eff_cluster = ws_cluster if (use_ws_tma and ws_cluster is not None) else tma_cluster
    tiled_info["cluster_shape"] = eff_cluster.cluster_shape if (use_ws_tma or not uses_tma) else cfg.cluster_shape
    tiled_info["warp_roles"] = ws_roles
    tiled_info["tma_eligible"] = uses_tma
    tiled_info["uses_tma"] = bool(use_ws_tma)
    if use_ws_tma:
      tiled_info["threads"] = ws_roles.total_threads
      tiled_info["warp_specialized"] = True
      tiled_info["tma_descriptor_params"] = ("parakeet_tmap_a", "parakeet_tmap_b")
      tiled_info["tma_operands"] = ws_tma_ops
      if eff_cluster.is_clustered:
        eff_cluster_dim = eff_cluster.cluster_dim
        tiled_info["launch_cluster"] = eff_cluster_dim
    elif cta_group == 2:
      tiled_info["cluster_shape"] = cfg.cluster_shape
      eff_cluster_dim = (cfg.cluster_shape[0], cfg.cluster_shape[1], 1)
      tiled_info["launch_cluster"] = eff_cluster_dim
  elif cta_group == 2:
    tiled_info["cluster_shape"] = cfg.cluster_shape
    eff_cluster_dim = (cfg.cluster_shape[0], cfg.cluster_shape[1], 1)
    tiled_info["launch_cluster"] = eff_cluster_dim

  fb_fn: KernelFn | None = None
  if use_ws_tma or cta_group == 2 or tiled_info.get("launch_cluster") is not None:
    fb_cfg = replace(cfg, cta_group=1, tcgen05_m=cfg.bm, cluster_shape=(1, 1)) if cta_group == 2 else cfg
    fb_plan = emit_tcgen05_cuda_kernel(
      loop,
      plan,
      free,
      type(em)(),
      prelude,
      row_idx,
      col_idx,
      fold,
      init_val,
      mma_dtype=mma_dtype,
      profile=profile,
      max_buffers=max_buffers,
      allow_blas=False,
      warp_specialized=False,
      persistent_tiles=False,
      allow_2sm=False,
      config=fb_cfg,
    )
    tiled_info["non_cluster_fallback"] = _build_fallback_dict(fb_plan, bk, True)
    fb_fn = fb_plan.extra.get("kernel_fn")

  _maybe_attach_dense_gemm(
    tiled_info,
    plan,
    fold,
    init_val,
    row_idx,
    col_idx,
    mma_dtype,
    allow_blas,
    em,
    scalars,
    bufs,
    a_unit,
    b_unit,
    profile,
    pure_ep=pure_ep,
  )
  ws_tx_ir = tuple(
    (op.tmap_param, op.stage_bytes, 1 if (eff_cluster_dim != (1, 1, 1) and op.side in ("row", "col")) else 0)
    for op in ws_ops_tuple
  )
  kfn = _verify_tiled_kernel_fn(
    plan,
    scalars,
    bufs,
    written,
    atom_kind="tcgen05",
    threads=threads,
    bm=bm,
    bn=bn,
    bk=bk,
    in_stages=n_stages,
    static_smem_bytes=tc_static_smem,
    dynamic_smem_bytes=dynamic_smem_bytes,
    regs_per_thread=96,
    target=profile,
    tiled_meta=tiled_info,
    mma_atom=select_mma_atom("wmma", mma_dtype),
    smem_align=1024,
    cluster_shape=eff_cluster_dim,
    cta_group=cta_group,
    tmem_alloc_cols=cfg.acc_cols,
    acc_stages=acc_stages,
    use_ws_tma=use_ws_tma,
    tma_ops=ws_tma_ops,
    ws_roles=tma_plan[1] if (use_ws_tma and tma_plan is not None) else None,
    ws_stage_tx_bytes=ws_tx_ir,
    has_cp_async=(not use_ws_tma) and (not round_tf32_nonws) and (a_unit is not None or b_unit is not None),
    vec_width=2 if (can_vec2_f32 or fused_vec2_f32 is not None or lowp_ep is not None) else 1,
    fallback_fn=fb_fn if (eff_cluster_dim != (1, 1, 1) or cta_group > 1) else None,
  )
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": tiled_info, "arch_accelerated": True, "kernel_fn": kfn},
  )


# ---------------------------------------------------------------------------
# Hopper WGMMA & Blackwell tcgen05 FlashAttention QK / PV Helpers (used until Step 1D)
# ---------------------------------------------------------------------------


def emit_wgmma_monoidal_qk_pv_helpers(
  mma_dtype: str = "float32",
  *,
  qk_n: int = 64,
  pv_n: int = 64,
) -> str:
  """Build Hopper SM90a ``wgmma`` device helpers for FlashAttention ``Q @ K^T`` and ``P @ V`` tiles."""
  if mma_dtype != "float32":
    raise ValueError(f"wgmma monoidal QK/PV helpers only support mma_dtype='float32' (TF32), got {mma_dtype!r}")
  if qk_n != 64 or pv_n != 64:
    raise ValueError(f"wgmma monoidal QK/PV helpers require qk_n == 64 and pv_n == 64, got ({qk_n}, {pv_n})")
  wgmma_k, ptx_ty = 8, "tf32"

  def _make_reg_list(frag_var: str, n_cols: int) -> tuple[str, str]:
    ops = [f'"+f"({frag_var}[{rk}][{e}])' for rk in range(n_cols // 16) for e in range(8)]
    return ", ".join(f"%{i}" for i in range(len(ops))), ", ".join(ops)

  qk_tiles, pv_tiles = qk_n // 16, pv_n // 16
  qk_phs, qk_ops = _make_reg_list("s_frag", qk_n)
  pv_phs, pv_ops = _make_reg_list("o_frag", pv_n)
  qk_nregs, pv_nregs = qk_tiles * 8, pv_tiles * 8

  return f"""__device__ __forceinline__ void parakeet_wgmma_flash_qk_64x{qk_n}(
    float s_frag[{qk_tiles}][8],
    const float* sh_q,
    int q_stride,
    const float* sh_k,
    int k_stride,
    int k_len) {{
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
  __align__(1024) __shared__ float cm_q[64 * 32];
  __align__(1024) __shared__ float cm_k[{qk_n} * 32];
  const int tid = (int)threadIdx.x;
  for (int tk = 0; tk < k_len; tk += 32) {{
    for (int idx = tid; idx < 64 * 32; idx += 128) {{
      const int r = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((r & 7) << 2);
      cm_q[r * 32 + sc] = (tk + c < k_len) ? parakeet_round_tf32_f32(sh_q[r * q_stride + tk + c]) : 0.0f;
    }}
    for (int idx = tid; idx < {qk_n} * 32; idx += 128) {{
      const int r = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((r & 7) << 2);
      cm_k[r * 32 + sc] = (tk + c < k_len) ? parakeet_round_tf32_f32(sh_k[r * k_stride + tk + c]) : 0.0f;
    }}
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
    asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");
    #pragma unroll
    for (int sk = 0; sk < 32; sk += {wgmma_k}) {{
      if (tk + sk < k_len) {{
        const unsigned long long desc_q = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_q[sk]), 16u, 1024u, 1u, 0u);
        const unsigned long long desc_k = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_k[sk]), 16u, 1024u, 1u, 0u);
        asm volatile(
          "wgmma.mma_async.sync.aligned.m64n{qk_n}k{wgmma_k}.f32.{ptx_ty}.{ptx_ty} {{{qk_phs}}}, %{qk_nregs}, %{qk_nregs + 1}, 1, 1, 1;\\n"
          : {qk_ops}
          : "l"(desc_q), "l"(desc_k));
      }}
    }}
    asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");
    __syncthreads();
  }}
#else
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int col = (lane & 3) * 2;
  const int r0 = warp * 16 + grp;
  const int r1 = r0 + 8;
  for (int kk = 0; kk < k_len; ++kk) {{
    const float q0 = sh_q[r0 * q_stride + kk];
    const float q1 = sh_q[r1 * q_stride + kk];
    #pragma unroll
    for (int rk = 0; rk < {qk_tiles}; ++rk) {{
      const int c0 = rk * 16 + col;
      const int c8 = c0 + 8;
      const float k0 = sh_k[c0 * k_stride + kk];
      const float k1 = sh_k[(c0 + 1) * k_stride + kk];
      const float k2 = sh_k[c8 * k_stride + kk];
      const float k3 = sh_k[(c8 + 1) * k_stride + kk];
      s_frag[rk][0] += q0 * k0;
      s_frag[rk][1] += q0 * k1;
      s_frag[rk][2] += q1 * k0;
      s_frag[rk][3] += q1 * k1;
      s_frag[rk][4] += q0 * k2;
      s_frag[rk][5] += q0 * k3;
      s_frag[rk][6] += q1 * k2;
      s_frag[rk][7] += q1 * k3;
    }}
  }}
#endif
}}

__device__ __forceinline__ void parakeet_wgmma_flash_pv_64x{pv_n}(
    float o_frag[{pv_tiles}][8],
    const float* sh_p,
    int p_stride,
    const float* sh_v,
    int v_stride,
    int n_len) {{
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && __CUDA_ARCH__ < 1000
  __align__(1024) __shared__ float cm_p[64 * 32];
  __align__(1024) __shared__ float cm_vt[{pv_n} * 32];
  const int tid = (int)threadIdx.x;
  for (int tk = 0; tk < n_len; tk += 32) {{
    for (int idx = tid; idx < 64 * 32; idx += 128) {{
      const int r = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((r & 7) << 2);
      cm_p[r * 32 + sc] = (tk + c < n_len) ? parakeet_round_tf32_f32(sh_p[r * p_stride + tk + c]) : 0.0f;
    }}
    for (int idx = tid; idx < {pv_n} * 32; idx += 128) {{
      const int col_v = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((col_v & 7) << 2);
      cm_vt[col_v * 32 + sc] = (tk + c < n_len) ? parakeet_round_tf32_f32(sh_v[(tk + c) * v_stride + col_v]) : 0.0f;
    }}
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
    asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory");
    #pragma unroll
    for (int sk = 0; sk < 32; sk += {wgmma_k}) {{
      if (tk + sk < n_len) {{
        const unsigned long long desc_p = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_p[sk]), 16u, 1024u, 1u, 0u);
        const unsigned long long desc_v = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_vt[sk]), 16u, 1024u, 1u, 0u);
        asm volatile(
          "wgmma.mma_async.sync.aligned.m64n{pv_n}k{wgmma_k}.f32.{ptx_ty}.{ptx_ty} {{{pv_phs}}}, %{pv_nregs}, %{pv_nregs + 1}, 1, 1, 1;\\n"
          : {pv_ops}
          : "l"(desc_p), "l"(desc_v));
      }}
    }}
    asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\\n" ::: "memory");
    __syncthreads();
  }}
#else
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int col = (lane & 3) * 2;
  const int r0 = warp * 16 + grp;
  const int r1 = r0 + 8;
  for (int kk = 0; kk < n_len; ++kk) {{
    const float p0 = sh_p[r0 * p_stride + kk];
    const float p1 = sh_p[r1 * p_stride + kk];
    #pragma unroll
    for (int rn = 0; rn < {pv_tiles}; ++rn) {{
      const int c0 = rn * 16 + col;
      const int c8 = c0 + 8;
      const float v0 = sh_v[kk * v_stride + c0];
      const float v1 = sh_v[kk * v_stride + c0 + 1];
      const float v2 = sh_v[kk * v_stride + c8];
      const float v3 = sh_v[kk * v_stride + c8 + 1];
      o_frag[rn][0] += p0 * v0;
      o_frag[rn][1] += p0 * v1;
      o_frag[rn][2] += p1 * v0;
      o_frag[rn][3] += p1 * v1;
      o_frag[rn][4] += p0 * v2;
      o_frag[rn][5] += p0 * v3;
      o_frag[rn][6] += p1 * v2;
      o_frag[rn][7] += p1 * v3;
    }}
  }}
#endif
}}"""


def emit_tcgen05_monoidal_qk_pv_helpers(
  mma_dtype: str = "float32",
  *,
  qk_n: int = 64,
  pv_n: int = 64,
) -> str:
  """Build Blackwell SM100a ``tcgen05`` + TMEM device helpers for FlashAttention ``Q @ K^T`` and ``P @ V`` tiles."""
  if mma_dtype != "float32":
    raise ValueError(f"tcgen05 monoidal QK/PV helpers only support mma_dtype='float32' (TF32), got {mma_dtype!r}")
  if qk_n != 64 or pv_n != 64:
    raise ValueError(f"tcgen05 monoidal QK/PV helpers require qk_n == 64 and pv_n == 64, got ({qk_n}, {pv_n})")
  tc_k, tc_kind = 8, "tf32"
  qk_tiles, pv_tiles = qk_n // 16, pv_n // 16
  idesc_qk = encode_tcgen05_inst_desc(64, qk_n, mma_dtype, a_major=0, b_major=0)
  idesc_pv = encode_tcgen05_inst_desc(64, pv_n, mma_dtype, a_major=0, b_major=0)
  ld_phs = ", ".join(f"%{i}" for i in range(32))
  ld_ops = ", ".join(f'"=f"(r[{i}])' for i in range(32))

  return f"""__device__ __forceinline__ void parakeet_tcgen05_flash_qk_64x{qk_n}(
    float s_frag[{qk_tiles}][8],
    const float* sh_q,
    int q_stride,
    const float* sh_k,
    int k_stride,
    int k_len,
    unsigned int tmem_addr,
    unsigned long long* acc_mbar,
    unsigned int acc_phase) {{
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  if (k_len <= 0) {{
    if (warp == 0 && parakeet_elect_one_sync()) parakeet_mbarrier_arrive(acc_mbar);
    parakeet_mbarrier_wait(acc_mbar, acc_phase);
    return;
  }}
  __align__(1024) __shared__ float cm_q[64 * 32];
  __align__(1024) __shared__ float cm_k[{qk_n} * 32];
  __shared__ unsigned long long step_mbar;
  if (tid == 0) parakeet_mbarrier_init(&step_mbar, 1u);
  __syncthreads();
  unsigned int step_phase = 0u;
  for (int tk = 0; tk < k_len; tk += 32) {{
    for (int idx = tid; idx < 64 * 32; idx += 128) {{
      const int r = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((r & 7) << 2);
      cm_q[r * 32 + sc] = (tk + c < k_len) ? parakeet_round_tf32_f32(sh_q[r * q_stride + tk + c]) : 0.0f;
    }}
    for (int idx = tid; idx < {qk_n} * 32; idx += 128) {{
      const int r = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((r & 7) << 2);
      cm_k[r * 32 + sc] = (tk + c < k_len) ? parakeet_round_tf32_f32(sh_k[r * k_stride + tk + c]) : 0.0f;
    }}
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
    if (warp == 0 && parakeet_elect_one_sync()) {{
      #pragma unroll
      for (int sk = 0; sk < 32; sk += {tc_k}) {{
        if (tk + sk < k_len) {{
          const unsigned long long desc_q = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_q[sk]), 16u, 1024u, 1u, 1u);
          const unsigned long long desc_k = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_k[sk]), 16u, 1024u, 1u, 1u);
          const unsigned int en_d = (tk == 0 && sk == 0) ? 0u : 1u;
          asm volatile(
            "{{\\n .reg .pred p;\\n setp.ne.u32 p, %4, 0;\\n "
            "tcgen05.mma.cta_group::1.kind::{tc_kind} [%0], %1, %2, %3, p;\\n}}\\n"
            :: "r"(tmem_addr), "l"(desc_q), "l"(desc_k), "r"({idesc_qk}u), "r"(en_d) : "memory");
        }}
      }}
      const unsigned int st_s = parakeet_smem_ptr_to_u32(&step_mbar);
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" :: "r"(st_s) : "memory");
    }}
    parakeet_mbarrier_wait(&step_mbar, step_phase);
    step_phase ^= 1u;
    __syncthreads();
  }}
  if (tid == 0) parakeet_mbarrier_inval(&step_mbar);
  if (warp == 0 && parakeet_elect_one_sync()) {{
    const unsigned int cm_s = parakeet_smem_ptr_to_u32(acc_mbar);
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" :: "r"(cm_s) : "memory");
  }}
  parakeet_mbarrier_wait(acc_mbar, acc_phase);
  asm volatile("tcgen05.fence::after_thread_sync;\\n" ::: "memory");
  float r[32];
  const unsigned int ld_addr = tmem_addr + (((unsigned int)(warp * 32)) << 16);
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 {{{ld_phs}}}, [%32];\\n" : {ld_ops} : "r"(ld_addr) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;\\n" ::: "memory");
  #pragma unroll
  for (int rk = 0; rk < {qk_tiles}; ++rk) {{
    #pragma unroll
    for (int e = 0; e < 8; ++e) s_frag[rk][e] += r[rk * 8 + e];
  }}
#else
  (void)tmem_addr; (void)acc_mbar; (void)acc_phase;
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int col = (lane & 3) * 2;
  const int r0 = warp * 16 + grp;
  const int r1 = r0 + 8;
  for (int kk = 0; kk < k_len; ++kk) {{
    const float q0 = sh_q[r0 * q_stride + kk];
    const float q1 = sh_q[r1 * q_stride + kk];
    #pragma unroll
    for (int rk = 0; rk < {qk_tiles}; ++rk) {{
      const int c0 = rk * 16 + col;
      const int c8 = c0 + 8;
      const float k0 = sh_k[c0 * k_stride + kk];
      const float k1 = sh_k[(c0 + 1) * k_stride + kk];
      const float k2 = sh_k[c8 * k_stride + kk];
      const float k3 = sh_k[(c8 + 1) * k_stride + kk];
      s_frag[rk][0] += q0 * k0;
      s_frag[rk][1] += q0 * k1;
      s_frag[rk][2] += q1 * k0;
      s_frag[rk][3] += q1 * k1;
      s_frag[rk][4] += q0 * k2;
      s_frag[rk][5] += q0 * k3;
      s_frag[rk][6] += q1 * k2;
      s_frag[rk][7] += q1 * k3;
    }}
  }}
#endif
}}

__device__ __forceinline__ void parakeet_tcgen05_flash_pv_64x{pv_n}(
    float o_frag[{pv_tiles}][8],
    const float* sh_p,
    int p_stride,
    const float* sh_v,
    int v_stride,
    int n_len,
    unsigned int tmem_addr,
    unsigned long long* acc_mbar,
    unsigned int acc_phase) {{
#if !defined(PARAKEET_CUDA_SIMULATE) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  if (n_len <= 0) {{
    if (warp == 0 && parakeet_elect_one_sync()) parakeet_mbarrier_arrive(acc_mbar);
    parakeet_mbarrier_wait(acc_mbar, acc_phase);
    return;
  }}
  __align__(1024) __shared__ float cm_p[64 * 32];
  __align__(1024) __shared__ float cm_vt[{pv_n} * 32];
  __shared__ unsigned long long step_mbar;
  if (tid == 0) parakeet_mbarrier_init(&step_mbar, 1u);
  __syncthreads();
  unsigned int step_phase = 0u;
  for (int tk = 0; tk < n_len; tk += 32) {{
    for (int idx = tid; idx < 64 * 32; idx += 128) {{
      const int r = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((r & 7) << 2);
      cm_p[r * 32 + sc] = (tk + c < n_len) ? parakeet_round_tf32_f32(sh_p[r * p_stride + tk + c]) : 0.0f;
    }}
    for (int idx = tid; idx < {pv_n} * 32; idx += 128) {{
      const int col_v = idx >> 5;
      const int c = idx & 31;
      const int sc = c ^ ((col_v & 7) << 2);
      cm_vt[col_v * 32 + sc] = (tk + c < n_len) ? parakeet_round_tf32_f32(sh_v[(tk + c) * v_stride + col_v]) : 0.0f;
    }}
    __syncthreads();
    asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
    if (warp == 0 && parakeet_elect_one_sync()) {{
      #pragma unroll
      for (int sk = 0; sk < 32; sk += {tc_k}) {{
        if (tk + sk < n_len) {{
          const unsigned long long desc_p = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_p[sk]), 16u, 1024u, 1u, 1u);
          const unsigned long long desc_v = parakeet_make_smem_desc(parakeet_smem_ptr_to_u32(&cm_vt[sk]), 16u, 1024u, 1u, 1u);
          const unsigned int en_d = (tk == 0 && sk == 0) ? 0u : 1u;
          asm volatile(
            "{{\\n .reg .pred p;\\n setp.ne.u32 p, %4, 0;\\n "
            "tcgen05.mma.cta_group::1.kind::{tc_kind} [%0], %1, %2, %3, p;\\n}}\\n"
            :: "r"(tmem_addr), "l"(desc_p), "l"(desc_v), "r"({idesc_pv}u), "r"(en_d) : "memory");
        }}
      }}
      const unsigned int st_s = parakeet_smem_ptr_to_u32(&step_mbar);
      asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" :: "r"(st_s) : "memory");
    }}
    parakeet_mbarrier_wait(&step_mbar, step_phase);
    step_phase ^= 1u;
    __syncthreads();
  }}
  if (tid == 0) parakeet_mbarrier_inval(&step_mbar);
  if (warp == 0 && parakeet_elect_one_sync()) {{
    const unsigned int cm_s = parakeet_smem_ptr_to_u32(acc_mbar);
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\\n" :: "r"(cm_s) : "memory");
  }}
  parakeet_mbarrier_wait(acc_mbar, acc_phase);
  asm volatile("tcgen05.fence::after_thread_sync;\\n" ::: "memory");
  float r[32];
  const unsigned int ld_addr = tmem_addr + (((unsigned int)(warp * 32)) << 16);
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 {{{ld_phs}}}, [%32];\\n" : {ld_ops} : "r"(ld_addr) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;\\n" ::: "memory");
  #pragma unroll
  for (int rn = 0; rn < {pv_tiles}; ++rn) {{
    #pragma unroll
    for (int e = 0; e < 8; ++e) o_frag[rn][e] += r[rn * 8 + e];
  }}
#else
  (void)tmem_addr; (void)acc_mbar; (void)acc_phase;
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31u);
  const int grp = lane >> 2;
  const int col = (lane & 3) * 2;
  const int r0 = warp * 16 + grp;
  const int r1 = r0 + 8;
  for (int kk = 0; kk < n_len; ++kk) {{
    const float p0 = sh_p[r0 * p_stride + kk];
    const float p1 = sh_p[r1 * p_stride + kk];
    #pragma unroll
    for (int rn = 0; rn < {pv_tiles}; ++rn) {{
      const int c0 = rn * 16 + col;
      const int c8 = c0 + 8;
      const float v0 = sh_v[kk * v_stride + c0];
      const float v1 = sh_v[kk * v_stride + c0 + 1];
      const float v2 = sh_v[kk * v_stride + c8];
      const float v3 = sh_v[kk * v_stride + c8 + 1];
      o_frag[rn][0] += p0 * v0;
      o_frag[rn][1] += p0 * v1;
      o_frag[rn][2] += p1 * v0;
      o_frag[rn][3] += p1 * v1;
      o_frag[rn][4] += p0 * v2;
      o_frag[rn][5] += p0 * v3;
      o_frag[rn][6] += p1 * v2;
      o_frag[rn][7] += p1 * v3;
    }}
  }}
#endif
}}"""


# ---------------------------------------------------------------------------
# 5. CUDA mma.sync (WMMA) & Apple Metal simdgroup_matrix Kernel Lowerer
# ---------------------------------------------------------------------------


def _generate_matrix_unit_kernel(
  loop: ir.ParLoop,
  plan: ir.SharedTilePlan,
  free: list[ir.Var],
  target: str,
  em: CFamilyEmitter,
  prelude: str,
  row_idx: int,
  col_idx: int,
  fold: ir.Fold,
  init_val: float,
  max_buffers: int | None = None,
  wmma_cfg: tuple[int, int, int, int, int, int, int, int] | None = None,
  max_shared_mem_bytes: int = 48 * 1024,
  mma_dtype: str = "float32",
  allow_blas: bool = True,
  profile: TargetProfile | None = None,
  warp_specialized: bool = False,
) -> KernelPlan:
  """Generate a statically verified CUDA ``mma.sync`` or Metal ``simdgroup_matrix`` kernel."""
  is_cuda = target == "cuda"
  is_half_mma = is_cuda and mma_dtype in ("float16", "bfloat16")
  mma_atom = select_mma_atom("wmma" if is_cuda else "simdgroup_matrix", mma_dtype if is_cuda else "float32")
  st_row, st_col = plan.stages[row_idx], plan.stages[col_idx]
  row_d0_fast, col_d0_fast = _stage_prefers_dim0_fast(st_row), _stage_prefers_dim0_fast(st_col)
  dynamic_smem_bytes = dead_smem_bytes = a_swiz_mode = b_swiz_mode = 0
  n_stages = 1
  pipeline_budget: PipelineBudget | None = None
  row_low_inner = match_low_precision_stage(st_row) if is_half_mma else None
  col_low_inner = match_low_precision_stage(st_col) if is_half_mma else None

  if is_cuda:
    cfg_in = wmma_cfg if wmma_cfg is not None else _choose_cuda_wmma_config(plan, mma_dtype=mma_dtype)
    (
      bm,
      bn,
      bk,
      wm,
      wn,
      r_m,
      r_n,
      threads,
      a_col_major,
      b_col_major,
      a_slow,
      a_fast,
      b_slow,
      b_fast,
      a_swiz_mode,
      a_stride,
      b_swiz_mode,
      b_stride,
      pipeline_budget,
      dynamic_smem_bytes,
    ) = _plan_cuda_wmma_pipeline(
      plan,
      row_idx,
      col_idx,
      cfg_in,
      mma_dtype=mma_dtype,
      max_shared_mem_bytes=max_shared_mem_bytes,
      profile=profile,
    )
    n_stages = pipeline_budget.in_stages
    a_size, b_size = a_slow * a_stride, b_slow * b_stride
    elem_bytes = 2 if is_half_mma else 4
    dead_smem_bytes = n_stages * (a_size + b_size) * elem_bytes
    warp_m, warp_n = bm // wm, bn // wn
    expected_elt = Float16 if mma_dtype == "float16" else (BFloat16 if mma_dtype == "bfloat16" else Float32)
    a_unit = _extract_unit_stride_load(
      st_row, st_row.index[0] if a_col_major else st_row.index[1], expected_elt=expected_elt
    )
    b_unit = _extract_unit_stride_load(
      st_col, st_col.index[1] if b_col_major else st_col.index[0], expected_elt=expected_elt
    )
    a_swiz = (
      SwizzleSpec.from_legacy_mode(a_swiz_mode)
      if a_swiz_mode
      else SwizzleSpec.identity(elem_bytes=elem_bytes, fast_dim=a_fast)
    )
    b_swiz = (
      SwizzleSpec.from_legacy_mode(b_swiz_mode)
      if b_swiz_mode
      else SwizzleSpec.identity(elem_bytes=elem_bytes, fast_dim=b_fast)
    )
    a_stage = StageLayout(
      slow_dim=a_slow,
      fast_dim=a_fast,
      stride=a_stride,
      elem_bytes=elem_bytes,
      swizzle=a_swiz,
      col_major=a_col_major,
      copy_kind="cp_async_16" if a_unit is not None else "elementwise",
    )
    b_stage = StageLayout(
      slow_dim=b_slow,
      fast_dim=b_fast,
      stride=b_stride,
      elem_bytes=elem_bytes,
      swizzle=b_swiz,
      col_major=b_col_major,
      copy_kind="cp_async_16" if b_unit is not None else "elementwise",
    )
    tma_plan = _plan_tma_cluster_for_shared_tile(
      plan,
      profile,
      bm,
      bn,
      threads,
      [(st_row, a_unit, a_fast, a_slow, elem_bytes), (st_col, b_unit, b_fast, b_slow, elem_bytes)],
    )
  else:
    cfg_in = (64, 64, 16, 2, 2, 4, 4, MATRIX_UNIT_THREADS)
    bm, bn, bk, wm, wn, r_m, r_n, threads = cfg_in
    a_col_major, b_col_major = False, True
    a_stage = StageLayout.for_operand(bm, bk, 4, col_major=False, copy_kind="elementwise", use_swizzle=False)
    b_stage = StageLayout.for_operand(bn, bk, 4, col_major=True, copy_kind="elementwise", use_swizzle=False)
    a_stride, b_stride, a_size, b_size = a_stage.stride, b_stage.stride, a_stage.stage_elts, b_stage.stage_elts
    a_slow, a_fast, b_slow, b_fast = bm, bk, bn, bk
    warp_m = warp_n = 32
    a_unit = b_unit = None
    elem_bytes = 4
    tma_plan = None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  if max_buffers is not None and len(bufs) > max_buffers:
    raise Unsupported(f"it uses {len(bufs)} arrays ({target} kernels are limited to {max_buffers})")

  ws_tma_ops: tuple[dict, ...] = ()
  use_ws_tma = False
  if (
    is_cuda
    and warp_specialized
    and len(plan.shape) == 2
    and tma_plan is not None
    and tma_plan[2]
    and tma_plan[1].is_specialized
    and a_unit is not None
    and b_unit is not None
  ):
    a_tma_swiz = (
      "128B"
      if (is_half_mma and a_swiz_mode == 64 and a_fast * elem_bytes == 128)
      else ("64B" if (is_half_mma and a_swiz_mode == 32 and a_fast * elem_bytes == 64) else "none")
    )
    b_tma_swiz = (
      "128B"
      if (is_half_mma and b_swiz_mode == 64 and b_fast * elem_bytes == 128)
      else ("64B" if (is_half_mma and b_swiz_mode == 32 and b_fast * elem_bytes == 64) else "none")
    )
    op_a = extract_tma_2d_operand_meta(
      st_row,
      a_unit,
      bufs,
      scalars,
      param_name="parakeet_tmap_a",
      box_fast=a_fast,
      box_slow=a_slow,
      elem_dtype=mma_dtype,
      swizzle_mode=a_tma_swiz,
      d0_fast=a_col_major,
    )
    op_b = extract_tma_2d_operand_meta(
      st_col,
      b_unit,
      bufs,
      scalars,
      param_name="parakeet_tmap_b",
      box_fast=b_fast,
      box_slow=b_slow,
      elem_dtype=mma_dtype,
      swizzle_mode=b_tma_swiz,
      d0_fast=not b_col_major,
    )
    if op_a is not None and op_b is not None:
      use_ws_tma = True
      ws_tma_ops = (op_a, op_b)
      if a_tma_swiz == "none":
        a_swiz_mode, a_stride, a_size = 0, a_fast, a_slow * a_fast
        a_stage = StageLayout(
          slow_dim=a_slow,
          fast_dim=a_fast,
          stride=a_stride,
          elem_bytes=elem_bytes,
          swizzle=SwizzleSpec.identity(elem_bytes=elem_bytes, fast_dim=a_fast),
          col_major=a_col_major,
          copy_kind="cp_async_16",
        )
      if b_tma_swiz == "none":
        b_swiz_mode, b_stride, b_size = 0, b_fast, b_slow * b_fast
        b_stage = StageLayout(
          slow_dim=b_slow,
          fast_dim=b_fast,
          stride=b_stride,
          elem_bytes=elem_bytes,
          swizzle=SwizzleSpec.identity(elem_bytes=elem_bytes, fast_dim=b_fast),
          col_major=b_col_major,
          copy_kind="cp_async_16",
        )
      if dynamic_smem_bytes > 0:
        dynamic_smem_bytes = n_stages * (a_size + b_size) * elem_bytes

  bk_shift = bk.bit_length() - 1
  idx_t = "long long" if is_cuda else "long"
  sh_qual = "__shared__" if is_cuda else "threadgroup"
  barrier = "__syncthreads();" if is_cuda else "threadgroup_barrier(mem_flags::mem_threadgroup);"
  fail_zero = "0LL" if is_cuda else "0L"

  for t in _plan_types(plan):
    em.ctype(t)
  for v in free:
    em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)

  if not is_cuda:
    scalars = sorted(scalars, key=lambda v: -v.type.itemsize)

  mu_elem_bytes = 2 if is_half_mma else 4
  mu_k_hint = int(plan.reduce.shape[0].value) if isinstance(plan.reduce.shape[0], ir.Const) else None
  swizzle_group = choose_l2_swizzle_group(profile, bm, bn, mu_elem_bytes, k_hint=mu_k_hint)
  mu_sched = choose_tile_scheduler(
    profile,
    has_irregular_work=False,
    allow_persistent=is_cuda and not use_ws_tma and not _has_interior_checks(plan),
    allow_split_k=False,
    swizzle_group=swizzle_group,
  )
  use_static_persistent = is_cuda and mu_sched.kind == "static_persistent"
  mu_static_smem = 0 if (is_cuda and dynamic_smem_bytes > 0) else (n_stages * (a_size + b_size) * mu_elem_bytes)
  mu_regs_per_thread = min(255, r_m * r_n * 8 + 48) if is_cuda else 64

  if is_cuda:
    hdr = prelude + (emit_c_clc_persistent_scaffold(mu_sched.clc_stages) if mu_sched.clc_scaffold else "")
  else:
    hdr = prelude.replace("#include <metal_stdlib>", "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>", 1)

  lines: list[str] = [hdr]
  if is_cuda:
    params = ["long long parakeet_total", "long long parakeet_csize"]
    params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
    params += ["int* parakeet_flag", "long long* parakeet_info"]
    params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]
    if use_ws_tma:
      params += ["const void* parakeet_tmap_a", "const void* parakeet_tmap_b"]
    lines.append('extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {")
  else:
    lines += ["struct parakeet_args {", "  long total;", "  long csize;"]
    for v in scalars:
      lines.append(f"  {em.ctype(v.type)} {v.name};")
    lines.append("};")
    params = [
      "constant parakeet_args& parakeet_a [[buffer(0)]]",
      "device atomic_int* parakeet_flag [[buffer(1)]]",
      "device long* parakeet_info [[buffer(2)]]",
    ]
    for k, v in enumerate(bufs):
      params.append(f"device {em.ctype(v.type.elt)}* {v.name}_d [[buffer({k + 3})]]")
    params.append("uint3 parakeet_bid [[threadgroup_position_in_grid]]")
    params.append("uint3 parakeet_ltid [[thread_position_in_threadgroup]]")
    params.append("uint parakeet_sgid_u [[simdgroup_index_in_threadgroup]]")
    params.append("uint parakeet_lane_u [[thread_index_in_simdgroup]]")
    lines.append("kernel void parakeet_kernel(" + ",\n    ".join(params) + ") {")
    for v in scalars:
      lines.append(f"  const {em.ctype(v.type)} {v.name} = parakeet_a.{v.name};")

  if is_cuda:
    if use_ws_tma and tma_plan is not None and tma_plan[0].is_clustered:
      lines.append(
        f"  const {idx_t} parakeet_blk = ((({idx_t})blockIdx.z * ({idx_t})gridDim.y + ({idx_t})blockIdx.y) * ({idx_t})gridDim.x) + ({idx_t})blockIdx.x;"
      )
    elif not use_static_persistent:
      lines.append(f"  const {idx_t} parakeet_blk = ({idx_t})blockIdx.x;")
    lines.append(f"  const {idx_t} parakeet_tid = ({idx_t})threadIdx.x;")
    if use_ws_tma and tma_plan is not None:
      _ws_roles = tma_plan[1]
      _ws_off = _ws_roles.epilogue_warp_range[0] if _ws_roles.uses_tmem else _ws_roles.compute_warp_range[0]
      lines.append(
        f"  const {idx_t} parakeet_sgid = ((parakeet_tid >> 5) >= {_ws_off}) ? ((parakeet_tid >> 5) - {_ws_off}) : 0;"
      )
    else:
      lines.append(f"  const {idx_t} parakeet_sgid = parakeet_tid >> 5;")
    lines.append(f"  const {idx_t} parakeet_lane = parakeet_tid & 31;")
  else:
    lines.append(f"  const {idx_t} parakeet_blk = ({idx_t})parakeet_bid.x;")
    lines.append(f"  const {idx_t} parakeet_tid = ({idx_t})parakeet_ltid.x;")
    lines.append(f"  const {idx_t} parakeet_sgid = ({idx_t})parakeet_sgid_u;")
    lines.append(f"  const {idx_t} parakeet_lane = ({idx_t})parakeet_lane_u;")
  wn_shift = wn.bit_length() - 1
  lines.append(f"  const {idx_t} parakeet_sg_m = parakeet_sgid >> {wn_shift};")
  lines.append(f"  const {idx_t} parakeet_sg_n = parakeet_sgid & {wn - 1};")

  pure_ep, piecewise_ep, split_k_out_buf, split_k_out_mask, split_k_enabled = _analyze_split_k_epilogue(
    plan, fold, init_val, bufs, allow=is_cuda
  )

  lines.append(f"  const {idx_t} parakeet_M = ({idx_t})({em.expr(plan.shape[-2])});")
  lines.append(f"  const {idx_t} parakeet_N = ({idx_t})({em.expr(plan.shape[-1])});")
  lines.append(f"  const {idx_t} parakeet_K = ({idx_t})({em.expr(plan.reduce.shape[0])});")
  lines.append(f"  const {idx_t} parakeet_nb_n = (parakeet_N + {bn - 1}) / {bn};")
  lines.append(f"  const {idx_t} parakeet_nb_m = (parakeet_M + {bm - 1}) / {bm};")
  if split_k_enabled:
    lines.append(
      f"  const {idx_t} parakeet_split_k = parakeet_csize < -1 ? -parakeet_csize : (parakeet_csize > 1 ? parakeet_csize : 1);"
    )
    lines.append("  const int parakeet_sk_ws_mode = (parakeet_csize < -1);")
  if len(plan.shape) > 2:
    batch_dims, batch_vars = plan.shape[:-2], plan.index[:-2]
    lines.append(f"  const {idx_t} parakeet_mn_tiles = parakeet_nb_m * parakeet_nb_n;")
    bprod_expr = " * ".join(f"({idx_t})({em.expr(bd)})" for bd in batch_dims)
    if use_static_persistent or split_k_enabled:
      lines.append(f"  const {idx_t} parakeet_batch_prod = {bprod_expr};")
    if split_k_enabled:
      lines.append(f"  const {idx_t} parakeet_batch_mn = parakeet_batch_prod * parakeet_M * parakeet_N;")
  elif split_k_enabled:
    lines.append(f"  const {idx_t} parakeet_batch_mn = parakeet_M * parakeet_N;")

  def _emit_mu_pre_checks() -> None:
    for chk in plan.pre_checks:
      eid = em.error_id(chk.err)
      cargs = [f"({idx_t})({em.expr(a)})" for a in chk.args[:4]]
      cargs += [fail_zero] * (4 - len(cargs))
      lines.append(f"  if (!({em.expr(chk.cond)})) {{")
      lines.append("    if (parakeet_M > 0 && parakeet_N > 0 && parakeet_tid == 0) {")
      lines.append(f"      parakeet_fail(parakeet_flag, parakeet_info, {eid}, {', '.join(cargs)});")
      lines.append("    }")
      lines.append("    return;")
      lines.append("  }")

  def _emit_mu_tile_unravel() -> None:
    if split_k_enabled:
      lines.append(f"  const {idx_t} parakeet_sk = parakeet_blk % parakeet_split_k;")
      lines.append(f"  const {idx_t} parakeet_tile_blk = parakeet_blk / parakeet_split_k;")
      blk_expr = "parakeet_tile_blk"
    else:
      blk_expr = "parakeet_blk"
    if is_cuda and use_ws_tma and tma_plan is not None and tma_plan[0].is_clustered:
      lines.append(
        f"  const int parakeet_grid_3d = (gridDim.y > 1u || gridDim.z > 1u) && ({'parakeet_split_k == 1' if split_k_enabled else '1'});"
      )
      lines.append(
        f"  const {idx_t} parakeet_blk_m = parakeet_grid_3d ? ({idx_t})blockIdx.x : (({blk_expr} / parakeet_nb_n) % parakeet_nb_m);"
      )
      lines.append(
        f"  const {idx_t} parakeet_blk_n = parakeet_grid_3d ? ({idx_t})blockIdx.y : ({blk_expr} % parakeet_nb_n);"
      )
      lines.append(f"  const {idx_t} parakeet_rem0 = {blk_expr} / parakeet_nb_n;")
      if len(plan.shape) > 2:
        lines.append(
          f"  {idx_t} parakeet_bflat = parakeet_grid_3d ? ({idx_t})blockIdx.z : (parakeet_rem0 / parakeet_nb_m);"
        )
        for b_idx in range(len(batch_dims) - 1, 0, -1):
          d_expr, bv = em.expr(batch_dims[b_idx]), batch_vars[b_idx]
          lines.append(f"  const {idx_t} {bv.name} = parakeet_bflat % ({idx_t})({d_expr});")
          lines.append(f"  parakeet_bflat = parakeet_bflat / ({idx_t})({d_expr});")
        lines.append(f"  const {idx_t} {batch_vars[0].name} = parakeet_bflat;")
    elif len(plan.shape) > 2:
      lines.append(f"  {idx_t} parakeet_bflat = {blk_expr} / parakeet_mn_tiles;")
      lines.append(f"  const {idx_t} parakeet_tile_in_batch = {blk_expr} - parakeet_bflat * parakeet_mn_tiles;")
      emit_c_snake_tile_coords("parakeet_tile_in_batch", "parakeet_nb_m", "parakeet_nb_n", idx_t, swizzle_group, lines)
      for b_idx in range(len(batch_dims) - 1, 0, -1):
        d_expr, bv = em.expr(batch_dims[b_idx]), batch_vars[b_idx]
        lines.append(f"  const {idx_t} {bv.name} = parakeet_bflat % ({idx_t})({d_expr});")
        lines.append(f"  parakeet_bflat = parakeet_bflat / ({idx_t})({d_expr});")
      lines.append(f"  const {idx_t} {batch_vars[0].name} = parakeet_bflat;")
    else:
      emit_c_snake_tile_coords(blk_expr, "parakeet_nb_m", "parakeet_nb_n", idx_t, swizzle_group, lines)
    lines.append(f"  const {idx_t} parakeet_i0 = parakeet_blk_m * {bm};")
    lines.append(f"  const {idx_t} parakeet_j0 = parakeet_blk_n * {bn};")

  if not use_static_persistent:
    _emit_mu_tile_unravel()
  _emit_mu_pre_checks()

  epi_strat: EpilogueStrategy | None = None
  lowp_ep = None
  can_vec2_ep = False
  fused_vec2_ep: tuple[list[ir.Stmt], ir.Store] | None = None
  if is_cuda:
    epi_strat, epilogue_stmts, lowp_ep, can_vec2_ep, fused_vec2_ep, m_div_bm, n_div_bn = _resolve_cuda_epilogue_plan(
      plan, fold, pure_ep, split_k_enabled, mma_atom, bm, bn, warp_n, dead_smem_bytes, profile
    )
  else:
    epilogue_stmts = _collect_epilogue_before(plan.before, plan.after) + plan.after
    m_div_bm = n_div_bn = False

  use_dyn_smem = is_cuda and dynamic_smem_bytes > 0
  use_smem_epilogue = (
    is_cuda and not use_ws_tma and epi_strat is not None and epi_strat.mode in ("smem_vec128", "smem_tma_pipelined")
  )
  use_flat_smem = use_dyn_smem or use_smem_epilogue
  rb_plan: RingBufferPlan | None = None
  tma_smem_align = 16
  if is_cuda:
    assert pipeline_budget is not None
    rb_plan = RingBufferPlan(
      in_stages=n_stages,
      bk=bk,
      barrier_kind=pipeline_budget.barrier_kind,
      threads=threads,
      k_start_expr="parakeet_k_start",
      k_end_expr="parakeet_k_end",
      idx_t=idx_t,
      barrier_stmt=barrier,
      drain_after_loop=bool(use_static_persistent and pipeline_budget.barrier_kind == "mbarrier"),
    )
    tma_smem_align = (
      1024 if (use_ws_tma and (a_swiz_mode in (32, 64) or b_swiz_mode in (32, 64))) else (128 if use_ws_tma else 16)
    )
    if is_half_mma:
      if use_dyn_smem:
        if use_ws_tma:
          lines.append(f"  PARAKEET_EXTERN_SMEM_ALIGNED(parakeet_dyn_smem, {tma_smem_align});")
        else:
          lines.append("  PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);")
        lines.append("  unsigned short* parakeet_sh_a = (unsigned short*)parakeet_dyn_smem;")
        lines.append(f"  unsigned short* parakeet_sh_b = parakeet_sh_a + {n_stages * a_size};")
      elif use_smem_epilogue:
        lines.append(f"  __align__(16) __shared__ unsigned char parakeet_sh_pool[{n_stages * (a_size + b_size) * 2}];")
        lines.append("  unsigned short* parakeet_sh_a = (unsigned short*)parakeet_sh_pool;")
        lines.append(f"  unsigned short* parakeet_sh_b = parakeet_sh_a + {n_stages * a_size};")
      else:
        lines.append(f"  __align__({tma_smem_align}) __shared__ unsigned short parakeet_sh_a[{n_stages}][{a_size}];")
        lines.append(f"  __align__({tma_smem_align}) __shared__ unsigned short parakeet_sh_b[{n_stages}][{b_size}];")
      lines.append("#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800")
      lines.append("  __shared__ unsigned short parakeet_ldm_sim[8][32][8];")
      lines.append("  __shared__ float parakeet_mma_a[8][16][16];")
      lines.append("  __shared__ float parakeet_mma_b[8][16][8];")
      lines.append("#endif")
    elif use_dyn_smem:
      if use_ws_tma:
        lines.append(f"  PARAKEET_EXTERN_SMEM_ALIGNED(parakeet_dyn_smem, {tma_smem_align});")
      else:
        lines.append("  PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);")
      lines.append("  float* parakeet_sh_a = parakeet_dyn_smem;")
      lines.append(f"  float* parakeet_sh_b = parakeet_dyn_smem + {n_stages * a_size};")
      if (not a_col_major) or b_col_major:
        lines.append("#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800")
        lines.append("  __shared__ unsigned short parakeet_ldm_sim[8][32][8];")
        lines.append("#endif")
    elif use_smem_epilogue:
      lines.append(f"  __align__(16) __shared__ unsigned char parakeet_sh_pool[{n_stages * (a_size + b_size) * 4}];")
      lines.append("  float* parakeet_sh_a = (float*)parakeet_sh_pool;")
      lines.append(f"  float* parakeet_sh_b = parakeet_sh_a + {n_stages * a_size};")
      if (not a_col_major) or b_col_major:
        lines.append("#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800")
        lines.append("  __shared__ unsigned short parakeet_ldm_sim[8][32][8];")
        lines.append("#endif")
    else:
      lines.append(f"  __align__({tma_smem_align}) __shared__ float parakeet_sh_a[{n_stages}][{a_size}];")
      lines.append(f"  __align__({tma_smem_align}) __shared__ float parakeet_sh_b[{n_stages}][{b_size}];")
      if (not a_col_major) or b_col_major:
        lines.append("#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800")
        lines.append("  __shared__ unsigned short parakeet_ldm_sim[8][32][8];")
        lines.append("#endif")
    if not use_ws_tma:
      emit_ring_buffer_decls(rb_plan, lines, "  ")
      if epi_strat is not None and epi_strat.use_stmatrix:
        lines.append("#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 900")
        lines.append("  __shared__ unsigned short parakeet_stm_sim[8][32][8];")
        lines.append("#endif")
  else:
    lines.append(f"  {sh_qual} float parakeet_sh_a[{a_size}];")
    lines.append(f"  {sh_qual} float parakeet_sh_b[{b_size}];")

  if use_static_persistent:
    tiles_base = "parakeet_batch_prod * parakeet_mn_tiles" if len(plan.shape) > 2 else "parakeet_nb_m * parakeet_nb_n"
    num_tiles_expr = f"({tiles_base}) * parakeet_split_k" if split_k_enabled else tiles_base
    emit_c_static_persistent_loop_begin(num_tiles_expr, idx_t, lines)
    _emit_mu_tile_unravel()

  init_lit = repr(float(init_val)) + ("f" if is_cuda else "")
  n_tiles_8 = (warp_n // mma_atom.n) if is_cuda else (r_n * 2)
  if is_cuda:
    lines.append("  const int parakeet_grp = (int)(parakeet_lane >> 2);")
    lines.append("  const int parakeet_tid4 = (int)(parakeet_lane & 3);")
    lines.append(f"  float parakeet_c[{r_m}][{n_tiles_8}][{mma_atom.acc_elems_per_thread}];")
    lines.append("  #pragma unroll")
    lines.append(f"  for (int parakeet_rm = 0; parakeet_rm < {r_m}; ++parakeet_rm) {{")
    lines.append("    #pragma unroll")
    lines.append(f"    for (int parakeet_rn = 0; parakeet_rn < {n_tiles_8}; ++parakeet_rn) {{")
    lines.append(f"      parakeet_c[parakeet_rm][parakeet_rn][0] = {init_lit};")
    lines.append(f"      parakeet_c[parakeet_rm][parakeet_rn][1] = {init_lit};")
    lines.append(f"      parakeet_c[parakeet_rm][parakeet_rn][2] = {init_lit};")
    lines.append(f"      parakeet_c[parakeet_rm][parakeet_rn][3] = {init_lit};")
    lines.append("    }")
    lines.append("  }")
  else:
    lines.append("  simdgroup_float8x8 parakeet_c[4][4];")
    lines.append("  #pragma unroll")
    lines.append("  for (int parakeet_rm = 0; parakeet_rm < 4; ++parakeet_rm) {")
    lines.append("    #pragma unroll")
    lines.append("    for (int parakeet_rn = 0; parakeet_rn < 4; ++parakeet_rn) {")
    lines.append(f"      parakeet_c[parakeet_rm][parakeet_rn] = make_filled_simdgroup_matrix<float, 8, 8>({init_lit});")
    lines.append("    }")
    lines.append("  }")

  mu_sk_guarded = is_cuda and split_k_enabled and use_static_persistent
  ws_operands_ir: tuple[TmaStageOperand, ...] = ()
  if is_cuda:
    if split_k_enabled:
      lines.append(f"  const {idx_t} parakeet_ktiles = (parakeet_K + {bk - 1}) / {bk};")
      lines.append(f"  const {idx_t} parakeet_kt_per = (parakeet_ktiles + parakeet_split_k - 1) / parakeet_split_k;")
      lines.append(f"  const {idx_t} parakeet_k_start = (parakeet_sk * parakeet_kt_per) * {bk};")
      lines.append(f"  const {idx_t} parakeet_k_end = min(parakeet_K, ((parakeet_sk + 1) * parakeet_kt_per) * {bk});")
      if mu_sk_guarded:
        lines.append("  if (parakeet_sk_ws_mode || parakeet_split_k <= 1 || parakeet_k_start < parakeet_K) {")
      else:
        lines.append("  if (!parakeet_sk_ws_mode && parakeet_split_k > 1 && parakeet_k_start >= parakeet_K) return;")
    else:
      lines.append(f"  const {idx_t} parakeet_k_start = 0;")
      lines.append(f"  const {idx_t} parakeet_k_end = parakeet_K;")

    a_slow_v, a_fast_v = (st_row.index[1], st_row.index[0]) if a_col_major else (st_row.index[0], st_row.index[1])
    b_slow_v, b_fast_v = (st_col.index[0], st_col.index[1]) if b_col_major else (st_col.index[1], st_col.index[0])
    a_slow_lim, a_fast_lim = ("parakeet_K", "parakeet_M") if a_col_major else ("parakeet_M", "parakeet_K")
    b_slow_lim, b_fast_lim = ("parakeet_N", "parakeet_K") if b_col_major else ("parakeet_K", "parakeet_N")

    m_div_bm = isinstance(plan.shape[-2], ir.Const) and int(plan.shape[-2].value) % bm == 0
    n_div_bn = isinstance(plan.shape[-1], ir.Const) and int(plan.shape[-1].value) % bn == 0
    k_div_bk = isinstance(plan.reduce.shape[0], ir.Const) and int(plan.reduce.shape[0].value) % bk == 0
    if plan.dim_hints is not None:
      mh, nh, kh = plan.dim_hints
      m_div_bm = m_div_bm or mh.divisible_by(bm)
      n_div_bn = n_div_bn or nh.divisible_by(bn)
      k_div_bk = k_div_bk or kh.divisible_by(bk)
    a_slow_full, a_fast_full = (k_div_bk, m_div_bm) if a_col_major else (m_div_bm, k_div_bk)
    b_slow_full, b_fast_full = (n_div_bn, k_div_bk) if b_col_major else (k_div_bk, n_div_bn)
    a_aligned_16 = plan.stage_align4[row_idx][0 if a_col_major else 1] if row_idx < len(plan.stage_align4) else False
    b_aligned_16 = plan.stage_align4[col_idx][1 if b_col_major else 0] if col_idx < len(plan.stage_align4) else False
    a_flat_sz = a_size if use_flat_smem else None
    b_flat_sz = b_size if use_flat_smem else None

    def _sh_rd(name: str, stg: str, row_e: str, col_e: str, stage_layout: StageLayout, flat_sz: int | None) -> str:
      return stage_layout.smem_offset_expr(name, stg, row_e, col_e, flat_tile_size=flat_sz)

    def _emit_ab_stage(stg_expr: str | None, k_expr: str, pad_s: str) -> None:
      stg_s = stg_expr if stg_expr is not None else "0"
      _emit_cuda_wmma_stage_load(
        em,
        st_row,
        "parakeet_sh_a",
        stg_s,
        a_slow,
        a_fast,
        a_stride,
        a_slow_v,
        a_fast_v,
        k_expr if a_col_major else "parakeet_i0",
        "parakeet_i0" if a_col_major else k_expr,
        a_slow_lim,
        a_fast_lim,
        threads,
        a_unit,
        lines,
        pad_s,
        slow_full=a_slow_full,
        fast_full=a_fast_full,
        aligned_16=a_aligned_16,
        swiz_mode=a_stage.swizzle,
        flat_tile_size=a_flat_sz,
        mma_dtype=mma_dtype,
        low_inner=row_low_inner,
      )
      _emit_cuda_wmma_stage_load(
        em,
        st_col,
        "parakeet_sh_b",
        stg_s,
        b_slow,
        b_fast,
        b_stride,
        b_slow_v,
        b_fast_v,
        "parakeet_j0" if b_col_major else k_expr,
        k_expr if b_col_major else "parakeet_j0",
        b_slow_lim,
        b_fast_lim,
        threads,
        b_unit,
        lines,
        pad_s,
        slow_full=b_slow_full,
        fast_full=b_fast_full,
        aligned_16=b_aligned_16,
        swiz_mode=b_stage.swizzle,
        flat_tile_size=b_flat_sz,
        mma_dtype=mma_dtype,
        low_inner=col_low_inner,
      )

    def _emit_mma_compute(stg_expr: str | None, pad_c: str) -> None:
      stg_s = stg_expr if stg_expr is not None else "0"
      if is_half_mma:
        lines.append(f"{pad_c}#pragma unroll")
        lines.append(f"{pad_c}for ({idx_t} parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk += {mma_atom.k}) {{")
        lines.append(f"{pad_c}  unsigned int parakeet_fa[{r_m}][4];")
        lines.append(f"{pad_c}  unsigned int parakeet_fb[{n_tiles_8}][2];")
        for rm in range(r_m):
          am = f"parakeet_sg_m * {warp_m} + {rm * mma_atom.m}"
          if a_col_major:
            a_r = "parakeet_tk + ((parakeet_lane >> 4) << 3) + (parakeet_lane & 7)"
            a_c = f"{am} + (((parakeet_lane >> 3) & 1) << 3)"
          else:
            a_r = f"{am} + (parakeet_lane & 15)"
            a_c = "parakeet_tk + ((parakeet_lane >> 4) << 3)"
          a_ptr = f"&{_sh_rd('parakeet_sh_a', stg_s, a_r, a_c, a_stage, a_flat_sz)}"
          _emit_cuda_ldmatrix_x4(
            lines,
            a_ptr,
            f"parakeet_fa[{rm}][0]",
            f"parakeet_fa[{rm}][1]",
            f"parakeet_fa[{rm}][2]",
            f"parakeet_fa[{rm}][3]",
            trans=a_col_major,
            pad=pad_c + "  ",
          )
        for rp in range(r_n):
          bn_off = f"parakeet_sg_n * {warp_n} + {rp * 16}"
          if b_col_major:
            b_r = f"{bn_off} + ((parakeet_lane >> 4) << 3) + (parakeet_lane & 7)"
            b_c = "parakeet_tk + (((parakeet_lane >> 3) & 1) << 3)"
          else:
            b_r = "parakeet_tk + (parakeet_lane & 15)"
            b_c = f"{bn_off} + ((parakeet_lane >> 4) << 3)"
          b_ptr = f"&{_sh_rd('parakeet_sh_b', stg_s, b_r, b_c, b_stage, b_flat_sz)}"
          _emit_cuda_ldmatrix_x4(
            lines,
            b_ptr,
            f"parakeet_fb[{2 * rp}][0]",
            f"parakeet_fb[{2 * rp}][1]",
            f"parakeet_fb[{2 * rp + 1}][0]",
            f"parakeet_fb[{2 * rp + 1}][1]",
            trans=(not b_col_major),
            pad=pad_c + "  ",
          )
        for rm in range(r_m):
          for rn in range(n_tiles_8):
            _emit_cuda_mma_m16n8k16(lines, mma_dtype, rm, rn, pad_c + "  ")
        lines.append(f"{pad_c}}}")
      else:
        lines.append(f"{pad_c}#pragma unroll")
        lines.append(f"{pad_c}for ({idx_t} parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk += {mma_atom.k}) {{")
        lines.append(f"{pad_c}  unsigned int parakeet_fa[{r_m}][4];")
        lines.append(f"{pad_c}  unsigned int parakeet_fb[{n_tiles_8}][2];")
        for rm in range(r_m):
          am = f"parakeet_sg_m * {warp_m} + {rm * mma_atom.m}"
          if a_col_major:
            r0, r1 = "parakeet_tk + parakeet_tid4", "parakeet_tk + parakeet_tid4 + 4"
            c0, c1 = f"{am} + parakeet_grp", f"{am} + parakeet_grp + 8"
            lines.append(
              f"{pad_c}  parakeet_fa[{rm}][0] = parakeet_f32_to_tf32({_sh_rd('parakeet_sh_a', stg_s, r0, c0, a_stage, a_flat_sz)});"
            )
            lines.append(
              f"{pad_c}  parakeet_fa[{rm}][1] = parakeet_f32_to_tf32({_sh_rd('parakeet_sh_a', stg_s, r0, c1, a_stage, a_flat_sz)});"
            )
            lines.append(
              f"{pad_c}  parakeet_fa[{rm}][2] = parakeet_f32_to_tf32({_sh_rd('parakeet_sh_a', stg_s, r1, c0, a_stage, a_flat_sz)});"
            )
            lines.append(
              f"{pad_c}  parakeet_fa[{rm}][3] = parakeet_f32_to_tf32({_sh_rd('parakeet_sh_a', stg_s, r1, c1, a_stage, a_flat_sz)});"
            )
          else:
            a_r = f"{am} + (parakeet_lane & 15)"
            a_c = "parakeet_tk + ((parakeet_lane >> 4) << 2)"
            a_ptr = f"(const unsigned short*)&{_sh_rd('parakeet_sh_a', stg_s, a_r, a_c, a_stage, a_flat_sz)}"
            _emit_cuda_ldmatrix_x4(
              lines,
              a_ptr,
              f"parakeet_fa[{rm}][0]",
              f"parakeet_fa[{rm}][1]",
              f"parakeet_fa[{rm}][2]",
              f"parakeet_fa[{rm}][3]",
              trans=False,
              pad=pad_c + "  ",
            )
            lines.append(
              f"{pad_c}  parakeet_fa[{rm}][0] = parakeet_u32_to_tf32(parakeet_fa[{rm}][0]); "
              f"parakeet_fa[{rm}][1] = parakeet_u32_to_tf32(parakeet_fa[{rm}][1]); "
              f"parakeet_fa[{rm}][2] = parakeet_u32_to_tf32(parakeet_fa[{rm}][2]); "
              f"parakeet_fa[{rm}][3] = parakeet_u32_to_tf32(parakeet_fa[{rm}][3]);"
            )
        if b_col_major:
          for rp in range(r_n):
            bn_off = f"parakeet_sg_n * {warp_n} + {rp * 16}"
            b_r = f"{bn_off} + ((parakeet_lane >> 4) << 3) + (parakeet_lane & 7)"
            b_c = "parakeet_tk + (((parakeet_lane >> 3) & 1) << 2)"
            b_ptr = f"(const unsigned short*)&{_sh_rd('parakeet_sh_b', stg_s, b_r, b_c, b_stage, b_flat_sz)}"
            _emit_cuda_ldmatrix_x4(
              lines,
              b_ptr,
              f"parakeet_fb[{2 * rp}][0]",
              f"parakeet_fb[{2 * rp}][1]",
              f"parakeet_fb[{2 * rp + 1}][0]",
              f"parakeet_fb[{2 * rp + 1}][1]",
              trans=False,
              pad=pad_c + "  ",
            )
            lines.append(
              f"{pad_c}  parakeet_fb[{2 * rp}][0] = parakeet_u32_to_tf32(parakeet_fb[{2 * rp}][0]); "
              f"parakeet_fb[{2 * rp}][1] = parakeet_u32_to_tf32(parakeet_fb[{2 * rp}][1]); "
              f"parakeet_fb[{2 * rp + 1}][0] = parakeet_u32_to_tf32(parakeet_fb[{2 * rp + 1}][0]); "
              f"parakeet_fb[{2 * rp + 1}][1] = parakeet_u32_to_tf32(parakeet_fb[{2 * rp + 1}][1]);"
            )
        else:
          for rn in range(n_tiles_8):
            bn_off = f"parakeet_sg_n * {warp_n} + {rn * mma_atom.n}"
            r0, r1 = "parakeet_tk + parakeet_tid4", "parakeet_tk + parakeet_tid4 + 4"
            c0 = f"{bn_off} + parakeet_grp"
            lines.append(
              f"{pad_c}  parakeet_fb[{rn}][0] = parakeet_f32_to_tf32({_sh_rd('parakeet_sh_b', stg_s, r0, c0, b_stage, b_flat_sz)});"
            )
            lines.append(
              f"{pad_c}  parakeet_fb[{rn}][1] = parakeet_f32_to_tf32({_sh_rd('parakeet_sh_b', stg_s, r1, c0, b_stage, b_flat_sz)});"
            )
        for rm in range(r_m):
          for rn in range(n_tiles_8):
            lines.append(
              f"{pad_c}  parakeet_mma_m16n8k8_tf32("
              f"parakeet_c[{rm}][{rn}][0], parakeet_c[{rm}][{rn}][1], parakeet_c[{rm}][{rn}][2], parakeet_c[{rm}][{rn}][3], "
              f"parakeet_fa[{rm}][0], parakeet_fa[{rm}][1], parakeet_fa[{rm}][2], parakeet_fa[{rm}][3], "
              f"parakeet_fb[{rn}][0], parakeet_fb[{rn}][1], "
              f"parakeet_c[{rm}][{rn}][0], parakeet_c[{rm}][{rn}][1], parakeet_c[{rm}][{rn}][2], parakeet_c[{rm}][{rn}][3]);"
            )
        lines.append(f"{pad_c}}}")

    assert rb_plan is not None
    if use_ws_tma:
      assert tma_plan is not None and a_unit is not None and b_unit is not None and pipeline_budget is not None
      ws_cluster, ws_roles, _ = tma_plan
      ws_operands_ir = (
        TmaStageOperand(
          name="a",
          tmap_param="parakeet_tmap_a",
          smem_stage_expr=(
            (lambda stg: f"(void*)&parakeet_sh_a[({stg}) * {a_size}]")
            if use_dyn_smem
            else (lambda stg: f"(void*)parakeet_sh_a[{stg}]")
          ),
          coord0_expr=(lambda _k: "parakeet_i0") if a_col_major else (lambda k: k),
          coord1_expr=(lambda k: k) if a_col_major else (lambda _k: "parakeet_i0"),
          stage_bytes=a_slow * a_fast * elem_bytes,
          side="row",
        ),
        TmaStageOperand(
          name="b",
          tmap_param="parakeet_tmap_b",
          smem_stage_expr=(
            (lambda stg: f"(void*)&parakeet_sh_b[({stg}) * {b_size}]")
            if use_dyn_smem
            else (lambda stg: f"(void*)parakeet_sh_b[{stg}]")
          ),
          coord0_expr=(lambda k: k) if b_col_major else (lambda _k: "parakeet_j0"),
          coord1_expr=(lambda _k: "parakeet_j0") if b_col_major else (lambda k: k),
          stage_bytes=b_slow * b_fast * elem_bytes,
          side="col",
        ),
      )
      ws_ep_stmts = _collect_epilogue_before(plan.before, plan.after) + plan.after
      ws_i_var, ws_j_var = plan.index[-2], plan.index[-1]
      ws_skip_ep = {fold.result.uid, ws_i_var.uid, ws_j_var.uid}
      ws_ep_full = m_div_bm and n_div_bn

      def _emit_ws_epilogue(ep_base_pad: str) -> None:
        lines.append(f"{ep_base_pad}#pragma unroll")
        lines.append(f"{ep_base_pad}for (int parakeet_rm = 0; parakeet_rm < {r_m}; ++parakeet_rm) {{")
        lines.append(f"{ep_base_pad}  #pragma unroll")
        lines.append(f"{ep_base_pad}  for (int parakeet_rn = 0; parakeet_rn < {n_tiles_8}; ++parakeet_rn) {{")
        lines.append(f"{ep_base_pad}    #pragma unroll")
        lines.append(f"{ep_base_pad}    for (int parakeet_e = 0; parakeet_e < 4; ++parakeet_e) {{")
        lines.append(
          f"{ep_base_pad}      const {idx_t} {ws_i_var.name} = parakeet_i0 + parakeet_sg_m * {warp_m} + parakeet_rm * 16 + parakeet_grp + ((parakeet_e >> 1) << 3);"
        )
        lines.append(
          f"{ep_base_pad}      const {idx_t} {ws_j_var.name} = parakeet_j0 + parakeet_sg_n * {warp_n} + parakeet_rn * 8 + (parakeet_tid4 << 1) + (parakeet_e & 1);"
        )
        inner_pad = ep_base_pad + ("      " if ws_ep_full else "        ")
        inner_ind = len(inner_pad) // 2
        if not ws_ep_full:
          lines.append(f"{ep_base_pad}      if ({ws_i_var.name} < parakeet_M && {ws_j_var.name} < parakeet_N) {{")
        lines.append(f"{inner_pad}const float {fold.result.name} = parakeet_c[parakeet_rm][parakeet_rn][parakeet_e];")
        _emit_decl_locals(em, ws_ep_stmts, ws_skip_ep, lines, inner_pad)
        em.block(ws_ep_stmts, lines, inner_ind)
        if not ws_ep_full:
          lines.append(f"{ep_base_pad}      }}")
        lines.append(f"{ep_base_pad}    }}")
        lines.append(f"{ep_base_pad}  }}")
        lines.append(f"{ep_base_pad}}}")

      emit_warp_specialized_tma_pipeline(
        n_stages,
        bk,
        ws_roles,
        ws_cluster,
        ws_operands_ir,
        lambda stg, _kv, p: _emit_mma_compute(stg, p),
        lines,
        emit_epilogue=_emit_ws_epilogue,
        acc_stages=pipeline_budget.acc_stages,
        k_start_expr="parakeet_k_start",
        k_end_expr="parakeet_k_end",
        k_var="parakeet_k0",
        idx_t=idx_t,
        pad="  ",
      )
    else:
      emit_ring_buffer_loop(
        rb_plan,
        _emit_ab_stage,
        _emit_mma_compute,
        lines,
        pad="  ",
        has_async_stage=(a_unit is not None or b_unit is not None),
        single_stage_indexed=True,
      )
  else:
    bm_shift, bn_shift = bm.bit_length() - 1, bn.bit_length() - 1
    lines.append(f"  for ({idx_t} parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += {bk}) {{")
    lines.append(
      f"    for ({idx_t} parakeet_idx = parakeet_tid; parakeet_idx < {bm * bk}; parakeet_idx += {threads}) {{"
    )
    if row_d0_fast:
      lines.append(f"      const {idx_t} parakeet_tk = parakeet_idx >> {bm_shift};")
      lines.append(f"      const {idx_t} parakeet_ti = parakeet_idx & {bm - 1};")
    else:
      lines.append(f"      const {idx_t} parakeet_ti = parakeet_idx >> {bk_shift};")
      lines.append(f"      const {idx_t} parakeet_tk = parakeet_idx & {bk - 1};")
    lines.append(f"      const {idx_t} {st_row.index[0].name} = parakeet_i0 + parakeet_ti;")
    lines.append(f"      const {idx_t} {st_row.index[1].name} = parakeet_k0 + parakeet_tk;")
    lines.append(f"      if ({st_row.index[0].name} < parakeet_M && {st_row.index[1].name} < parakeet_K) {{")
    _emit_decl_locals(em, st_row.body, {st_row.index[0].uid, st_row.index[1].uid}, lines, "        ")
    em.block(st_row.body, lines, 4)
    lines.append(f"        parakeet_sh_a[parakeet_ti * {a_stride} + parakeet_tk] = (float)({em.expr(st_row.value)});")
    lines.append("      } else {")
    lines.append(f"        parakeet_sh_a[parakeet_ti * {a_stride} + parakeet_tk] = 0.0f;")
    lines.append("      }")
    lines.append("    }")
    lines.append(
      f"    for ({idx_t} parakeet_idx = parakeet_tid; parakeet_idx < {bn * bk}; parakeet_idx += {threads}) {{"
    )
    if col_d0_fast:
      lines.append(f"      const {idx_t} parakeet_tk = parakeet_idx >> {bn_shift};")
      lines.append(f"      const {idx_t} parakeet_tj = parakeet_idx & {bn - 1};")
    else:
      lines.append(f"      const {idx_t} parakeet_tj = parakeet_idx >> {bk_shift};")
      lines.append(f"      const {idx_t} parakeet_tk = parakeet_idx & {bk - 1};")
    lines.append(f"      const {idx_t} {st_col.index[0].name} = parakeet_j0 + parakeet_tj;")
    lines.append(f"      const {idx_t} {st_col.index[1].name} = parakeet_k0 + parakeet_tk;")
    lines.append(f"      if ({st_col.index[0].name} < parakeet_N && {st_col.index[1].name} < parakeet_K) {{")
    _emit_decl_locals(em, st_col.body, {st_col.index[0].uid, st_col.index[1].uid}, lines, "        ")
    em.block(st_col.body, lines, 4)
    lines.append(f"        parakeet_sh_b[parakeet_tj * {b_stride} + parakeet_tk] = (float)({em.expr(st_col.value)});")
    lines.append("      } else {")
    lines.append(f"        parakeet_sh_b[parakeet_tj * {b_stride} + parakeet_tk] = 0.0f;")
    lines.append("      }")
    lines.append("    }")
    lines.append(f"    {barrier}")
    lines.append("    #pragma unroll")
    lines.append(f"    for ({idx_t} parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk += 8) {{")
    lines.append("      simdgroup_float8x8 parakeet_fa[4];")
    lines.append("      simdgroup_float8x8 parakeet_fb[4];")
    for rm in range(4):
      lines.append(
        f"      simdgroup_load(parakeet_fa[{rm}], &parakeet_sh_a[(parakeet_sg_m * 32 + {rm * 8}) * {a_stride} + parakeet_tk], {a_stride});"
      )
    for rn in range(4):
      lines.append(
        f"      simdgroup_load(parakeet_fb[{rn}], &parakeet_sh_b[(parakeet_sg_n * 32 + {rn * 8}) * {b_stride} + parakeet_tk], {b_stride}, ulong2(0, 0), true);"
      )
    for rm in range(4):
      for rn in range(4):
        lines.append(
          f"      simdgroup_multiply_accumulate(parakeet_c[{rm}][{rn}], parakeet_fa[{rm}], parakeet_fb[{rn}], parakeet_c[{rm}][{rn}]);"
        )
    lines.append("    }")
    lines.append(f"    {barrier}")
    lines.append("  }")

  i_var, j_var = plan.index[-2], plan.index[-1]
  skip_ep = {fold.result.uid, i_var.uid, j_var.uid}

  if is_cuda and not use_ws_tma:
    assert epi_strat is not None
    ep_full = m_div_bm and n_div_bn
    ep_pad = "        " if ep_full else "          "
    ep_ind = 4 if ep_full else 5
    warp_m_base = f"parakeet_i0 + parakeet_sg_m * {warp_m}"
    warp_n_base = f"parakeet_j0 + parakeet_sg_n * {warp_n}"
    v2_store = select_store_atom("st_global_v2", elem_bytes=4)
    v2_align_mask = v2_store.align_bytes - 1
    ep_coords = mma_atom.c_coord_exprs(warp_m_base, warp_n_base, "parakeet_rm", "parakeet_rn", 0)
    assert ep_coords is not None
    ep_r0, ep_c0 = ep_coords
    if epi_strat.mode in ("smem_vec128", "smem_tma_pipelined", "paired_vec32") and lowp_ep is not None:
      _emit_cuda_lowp_epilogue(
        em,
        lines,
        epi_strat,
        lowp_ep,
        fold,
        i_var,
        j_var,
        skip_ep,
        mma_atom,
        bm=bm,
        bn=bn,
        warp_m=warp_m,
        warp_n=warp_n,
        r_m=r_m,
        r_n=r_n,
        n_tiles_8=n_tiles_8,
        threads=threads,
        m_div_bm=m_div_bm,
        n_div_bn=n_div_bn,
        use_dyn_smem=use_dyn_smem,
        idx_t=idx_t,
      )
    elif can_vec2_ep:
      assert pure_ep is not None
      _, store_ep = pure_ep
      st_buf, st_idx = em.data(store_ep.buf), em.expr(store_ep.index)
      lines.append("  #pragma unroll")
      lines.append(f"  for (int parakeet_rm = 0; parakeet_rm < {r_m}; ++parakeet_rm) {{")
      lines.append("    #pragma unroll")
      lines.append(f"    for (int parakeet_rn = 0; parakeet_rn < {n_tiles_8}; ++parakeet_rn) {{")
      lines.append(f"      const {idx_t} {j_var.name} = {ep_c0};")
      lines.append("      #pragma unroll")
      lines.append("      for (int parakeet_er = 0; parakeet_er < 2; ++parakeet_er) {")
      lines.append(f"        const {idx_t} {i_var.name} = {ep_r0} + (parakeet_er << 3);")
      lines.append("        const float parakeet_v0 = parakeet_c[parakeet_rm][parakeet_rn][parakeet_er * 2];")
      lines.append("        const float parakeet_v1 = parakeet_c[parakeet_rm][parakeet_rn][parakeet_er * 2 + 1];")
      lines.append(f"        const {idx_t} parakeet_ep_off = ({st_idx});")
      if split_k_enabled:
        lines.append("        if (parakeet_sk_ws_mode) {")
        lines.append(f"          float* parakeet_dp = &{st_buf}[parakeet_sk * parakeet_batch_mn + parakeet_ep_off];")
        lines.append(f"          if ((((unsigned long long)parakeet_dp) & {v2_align_mask}ULL) == 0ULL) {{")
        lines.append("            *(float2*)parakeet_dp = make_float2(parakeet_v0, parakeet_v1);")
        lines.append("          } else {")
        lines.append("            parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
        lines.append("          }")
        lines.append("        } else if (parakeet_split_k > 1) {")
        lines.append(f"          atomicAdd(&{st_buf}[parakeet_ep_off], parakeet_v0);")
        lines.append(f"          atomicAdd(&{st_buf}[parakeet_ep_off + 1], parakeet_v1);")
        lines.append("        } else {")
        lines.append(f"          float* parakeet_dp = &{st_buf}[parakeet_ep_off];")
        lines.append(f"          if ((((unsigned long long)parakeet_dp) & {v2_align_mask}ULL) == 0ULL) {{")
        lines.append("            *(float2*)parakeet_dp = make_float2(parakeet_v0, parakeet_v1);")
        lines.append("          } else {")
        lines.append("            parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
        lines.append("          }")
        lines.append("        }")
      else:
        lines.append(f"        float* parakeet_dp = &{st_buf}[parakeet_ep_off];")
        lines.append(f"        if ((((unsigned long long)parakeet_dp) & {v2_align_mask}ULL) == 0ULL) {{")
        lines.append("          *(float2*)parakeet_dp = make_float2(parakeet_v0, parakeet_v1);")
        lines.append("        } else {")
        lines.append("          parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
        lines.append("        }")
      lines.append("      }")
      lines.append("    }")
      lines.append("  }")
    elif fused_vec2_ep is not None:
      prefix_ep, store_ep = fused_vec2_ep
      st_buf, st_idx, st_val = em.data(store_ep.buf), em.expr(store_ep.index), _emit_store_value_expr(em, store_ep)
      lines.append("  #pragma unroll")
      lines.append(f"  for (int parakeet_rm = 0; parakeet_rm < {r_m}; ++parakeet_rm) {{")
      lines.append("    #pragma unroll")
      lines.append(f"    for (int parakeet_rn = 0; parakeet_rn < {n_tiles_8}; ++parakeet_rn) {{")
      lines.append(f"      const {idx_t} parakeet_jb = {ep_c0};")
      lines.append("      #pragma unroll")
      lines.append("      for (int parakeet_er = 0; parakeet_er < 2; ++parakeet_er) {")
      lines.append(f"        const {idx_t} {i_var.name} = {ep_r0} + (parakeet_er << 3);")
      lines.append("        float parakeet_v0, parakeet_v1;")
      lines.append(f"        {idx_t} parakeet_ep_off;")
      lines.append("        {")
      lines.append(f"          const {idx_t} {j_var.name} = parakeet_jb;")
      lines.append(f"          const float {fold.result.name} = parakeet_c[parakeet_rm][parakeet_rn][parakeet_er * 2];")
      _emit_decl_locals(em, prefix_ep, skip_ep, lines, "          ")
      em.block(prefix_ep, lines, 5)
      lines.append(f"          parakeet_ep_off = ({st_idx});")
      lines.append(f"          parakeet_v0 = (float)({st_val});")
      lines.append("        }")
      lines.append("        {")
      lines.append(f"          const {idx_t} {j_var.name} = parakeet_jb + 1;")
      lines.append(
        f"          const float {fold.result.name} = parakeet_c[parakeet_rm][parakeet_rn][parakeet_er * 2 + 1];"
      )
      _emit_decl_locals(em, prefix_ep, skip_ep, lines, "          ")
      em.block(prefix_ep, lines, 5)
      lines.append(f"          parakeet_v1 = (float)({st_val});")
      lines.append("        }")
      lines.append(f"        float* parakeet_dp = &{st_buf}[parakeet_ep_off];")
      lines.append(f"        if ((((unsigned long long)parakeet_dp) & {v2_align_mask}ULL) == 0ULL) {{")
      lines.append("          *(float2*)parakeet_dp = make_float2(parakeet_v0, parakeet_v1);")
      lines.append("        } else {")
      lines.append("          parakeet_dp[0] = parakeet_v0; parakeet_dp[1] = parakeet_v1;")
      lines.append("        }")
      lines.append("      }")
      lines.append("    }")
      lines.append("  }")
    else:
      ep_coords_e = mma_atom.c_coord_exprs(warp_m_base, warp_n_base, "parakeet_rm", "parakeet_rn", "parakeet_e")
      assert ep_coords_e is not None
      ep_row, ep_col = ep_coords_e
      lines.append("  #pragma unroll")
      lines.append(f"  for (int parakeet_rm = 0; parakeet_rm < {r_m}; ++parakeet_rm) {{")
      lines.append("    #pragma unroll")
      lines.append(f"    for (int parakeet_rn = 0; parakeet_rn < {n_tiles_8}; ++parakeet_rn) {{")
      lines.append("      #pragma unroll")
      lines.append(f"      for (int parakeet_e = 0; parakeet_e < {mma_atom.acc_elems_per_thread}; ++parakeet_e) {{")
      lines.append(f"        const {idx_t} {i_var.name} = {ep_row};")
      lines.append(f"        const {idx_t} {j_var.name} = {ep_col};")
      if not ep_full:
        lines.append(f"        if ({i_var.name} < parakeet_M && {j_var.name} < parakeet_N) {{")
      lines.append(f"{ep_pad}const float {fold.result.name} = parakeet_c[parakeet_rm][parakeet_rn][parakeet_e];")
      if split_k_enabled and pure_ep is not None:
        prefix_ep, store_ep = pure_ep
        _emit_decl_locals(em, epilogue_stmts, skip_ep, lines, ep_pad)
        em.block(prefix_ep, lines, ep_ind)
        st_idx, st_val = em.expr(store_ep.index), em.expr(store_ep.value)
        lines.append(f"{ep_pad}if (parakeet_sk_ws_mode) {{")
        lines.append(f"{ep_pad}  {em.data(store_ep.buf)}[parakeet_sk * parakeet_batch_mn + ({st_idx})] = {st_val};")
        lines.append(f"{ep_pad}}} else if (parakeet_split_k > 1) {{")
        lines.append(f"{ep_pad}  atomicAdd(&{em.data(store_ep.buf)}[{st_idx}], {st_val});")
        lines.append(f"{ep_pad}}} else {{")
        lines.append(f"{ep_pad}  {em.data(store_ep.buf)}[{st_idx}] = {st_val};")
        lines.append(f"{ep_pad}}}")
      elif split_k_enabled and piecewise_ep is not None:
        prefix_ep, root_if, _ = piecewise_ep
        _emit_decl_locals(em, epilogue_stmts, skip_ep, lines, ep_pad)
        em.block(prefix_ep, lines, ep_ind)
        lines.append(f"{ep_pad}if (parakeet_split_k > 1) {{")
        _emit_piecewise_atomic_if(em, root_if, lines, ep_pad + "  ")
        lines.append(f"{ep_pad}}} else {{")
        em.block([root_if], lines, ep_ind + 1)
        lines.append(f"{ep_pad}}}")
      else:
        _emit_decl_locals(em, epilogue_stmts, skip_ep, lines, ep_pad)
        em.block(epilogue_stmts, lines, ep_ind)
      if not ep_full:
        lines.append("        }")
      lines.append("      }")
      lines.append("    }")
      lines.append("  }")
  elif not is_cuda:
    lines.append("  threadgroup float* parakeet_ep = &parakeet_sh_a[parakeet_sgid * 256];")
    lines.append("  for (int parakeet_rm = 0; parakeet_rm < 4; ++parakeet_rm) {")
    for rn in range(4):
      lines.append(f"    simdgroup_store(parakeet_c[parakeet_rm][{rn}], parakeet_ep + {rn * 8}, 32);")
    lines.append("    simdgroup_barrier(mem_flags::mem_threadgroup);")
    lines.append(f"    for ({idx_t} parakeet_e = parakeet_lane; parakeet_e < 256; parakeet_e += 32) {{")
    lines.append(
      f"      const {idx_t} {i_var.name} = parakeet_i0 + parakeet_sg_m * 32 + parakeet_rm * 8 + (parakeet_e >> 5);"
    )
    lines.append(f"      const {idx_t} {j_var.name} = parakeet_j0 + parakeet_sg_n * 32 + (parakeet_e & 31);")
    lines.append(f"      if ({i_var.name} < parakeet_M && {j_var.name} < parakeet_N) {{")
    lines.append(f"        const float {fold.result.name} = parakeet_ep[parakeet_e];")
    _emit_decl_locals(em, epilogue_stmts, skip_ep, lines, "        ")
    em.block(epilogue_stmts, lines, 4)
    lines.append("      }")
    lines.append("    }")
    lines.append("    simdgroup_barrier(mem_flags::mem_threadgroup);")
    lines.append("  }")

  if mu_sk_guarded:
    lines.append("  }")
  if use_static_persistent:
    emit_c_static_persistent_loop_end(lines, idx_t=idx_t, barrier=barrier, drain_cp_async=True)
  lines.append("}")

  written = {s.buf.uid for s in ir.walk_stmts(plan.after) if isinstance(s, ir.Store)}
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in plan.shape]
  tiled_info: dict = {
    "bm": bm,
    "bn": bn,
    "bk": bk,
    "tm": 4,
    "tn": 4,
    "threads": threads,
    "dynamic_smem_bytes": dynamic_smem_bytes,
    "static_smem_bytes": mu_static_smem,
    "regs_per_thread": mu_regs_per_thread,
    "elem_bytes": mu_elem_bytes,
    "persistent_mode": 1 if use_static_persistent else 0,
    "scheduler": "static_persistent" if use_static_persistent else "direct_grid",
    "clc_scaffold": bool(is_cuda and mu_sched.clc_scaffold),
    "in_stages": n_stages,
    "epi_stages": pipeline_budget.epi_stages if pipeline_budget is not None else 0,
    "acc_stages": pipeline_budget.acc_stages if pipeline_budget is not None else 1,
    "barrier_kind": pipeline_budget.barrier_kind if pipeline_budget is not None else "bar_sync",
    "ctas_per_sm": pipeline_budget.ctas_per_sm if pipeline_budget is not None else 1,
    "matrix_unit": "wmma" if is_cuda else "simdgroup_matrix",
    "mma_dtype": mma_dtype if is_cuda else "float32",
    "swizzle_group": swizzle_group,
    "shape": shape_meta,
  }
  if is_cuda and epi_strat is not None and not use_ws_tma:
    tiled_info["epilogue_mode"] = epi_strat.mode
    if epi_strat.epi_n > 0:
      tiled_info["epilogue_subtiles"] = bn // epi_strat.epi_n
      tiled_info["epilogue_stages"] = epi_strat.epi_stages
  if is_cuda and n_stages >= 2:
    tiled_info["cp_async_stages"] = n_stages

  eff_cluster_dim = (1, 1, 1)
  fb_fn: KernelFn | None = None
  if tma_plan is not None:
    ws_cluster, ws_roles, uses_tma = tma_plan
    tiled_info["cluster_shape"] = ws_cluster.cluster_shape
    tiled_info["warp_roles"] = ws_roles
    tiled_info["tma_eligible"] = uses_tma
    tiled_info["uses_tma"] = bool(use_ws_tma)
    if use_ws_tma:
      tiled_info["threads"] = ws_roles.total_threads
      tiled_info["warp_specialized"] = True
      tiled_info["tma_descriptor_params"] = ("parakeet_tmap_a", "parakeet_tmap_b")
      tiled_info["tma_operands"] = ws_tma_ops
      if ws_cluster.is_clustered:
        eff_cluster_dim = ws_cluster.cluster_dim
        tiled_info["launch_cluster"] = eff_cluster_dim
      fb_plan = _generate_matrix_unit_kernel(
        loop,
        plan,
        free,
        target,
        type(em)(),
        prelude,
        row_idx,
        col_idx,
        fold,
        init_val,
        max_buffers=max_buffers,
        wmma_cfg=cfg_in,
        max_shared_mem_bytes=max_shared_mem_bytes,
        mma_dtype=mma_dtype,
        allow_blas=False,
        profile=profile,
        warp_specialized=False,
      )
      tiled_info["non_cluster_fallback"] = _build_fallback_dict(fb_plan, bk, False)
      fb_fn = fb_plan.extra.get("kernel_fn")
  if split_k_enabled and not use_ws_tma:
    kd = plan.reduce.shape[0]
    sk_dict: dict = {
      "k_dim": ("c", int(kd.value)) if isinstance(kd, ir.Const) else ("v", kd.name),
      "out_buf_idx": split_k_out_buf,
    }
    if split_k_out_mask:
      sk_dict["out_buf_mask"] = split_k_out_mask
    tiled_info["split_k"] = sk_dict
  if is_cuda:
    _maybe_attach_dense_gemm(
      tiled_info,
      plan,
      fold,
      init_val,
      row_idx,
      col_idx,
      mma_dtype,
      allow_blas,
      em,
      scalars,
      bufs,
      a_unit,
      b_unit,
      profile,
      pure_ep=pure_ep,
    )

  ws_tx_ir = tuple(
    (op.tmap_param, op.stage_bytes, 1 if (eff_cluster_dim != (1, 1, 1) and op.side in ("row", "col")) else 0)
    for op in ws_operands_ir
  )
  kfn = _verify_tiled_kernel_fn(
    plan,
    scalars,
    bufs,
    written,
    atom_kind="mma_sync" if is_cuda else "simdgroup_mma",
    threads=threads,
    bm=bm,
    bn=bn,
    bk=bk,
    in_stages=n_stages,
    static_smem_bytes=mu_static_smem,
    dynamic_smem_bytes=dynamic_smem_bytes,
    regs_per_thread=mu_regs_per_thread,
    target=profile,
    tiled_meta=tiled_info,
    mma_atom=mma_atom,
    smem_align=tma_smem_align,
    cluster_shape=eff_cluster_dim,
    cta_group=1,
    use_ws_tma=use_ws_tma,
    tma_ops=ws_tma_ops,
    ws_roles=tma_plan[1] if (use_ws_tma and tma_plan is not None) else None,
    ws_stage_tx_bytes=ws_tx_ir,
    has_cp_async=is_cuda and (not use_ws_tma) and (a_unit is not None or b_unit is not None),
    vec_width=2 if (can_vec2_ep or fused_vec2_ep is not None or lowp_ep is not None) else 1,
    fallback_fn=fb_fn if eff_cluster_dim != (1, 1, 1) else None,
  )
  mu_extra: dict = {"tiled": tiled_info, "kernel_fn": kfn}
  if use_ws_tma and profile is not None and profile.supports_arch_accelerated():
    mu_extra["arch_accelerated"] = True
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra=mu_extra,
  )


# ---------------------------------------------------------------------------
# 6. Generic SIMT Multi-Stage Pipelined Tiled Kernel Lowerer (CUDA & Metal)
# ---------------------------------------------------------------------------


def _plan_simt_stage_layouts(
  plan: ir.SharedTilePlan,
  bm: int,
  bn: int,
  bk: int,
  *,
  is_cuda: bool,
  allow_async: bool,
) -> list[dict]:
  layouts: list[dict] = []
  for s_idx, (st, side) in enumerate(zip(plan.stages, plan.stage_sides)):
    elt = st.buf.type.elt
    itemsize = elt.itemsize
    if side == "k":
      layouts.append(
        {
          "s_idx": s_idx,
          "side": side,
          "d0_fast": False,
          "slow_dim": 1,
          "fast_dim": bk,
          "stride": bk,
          "size": bk,
          "itemsize": itemsize,
          "unit_load": None,
          "cp_mode": 0,
        }
      )
      continue
    dim_mn = bm if side == "row" else bn
    d0_fast = _stage_prefers_dim0_fast(st)
    if not is_cuda or not allow_async:
      layouts.append(
        {
          "s_idx": s_idx,
          "side": side,
          "d0_fast": d0_fast,
          "slow_dim": dim_mn,
          "fast_dim": bk,
          "stride": bk + 1,
          "size": dim_mn * (bk + 1),
          "itemsize": itemsize,
          "unit_load": None,
          "cp_mode": 0,
          "natural_transposed": False,
        }
      )
      continue
    fast_var = st.index[0] if d0_fast else st.index[1]
    unit_load = _extract_unit_stride_load(st, fast_var, expected_elt=elt)
    if d0_fast:
      slow_dim, fast_dim, stride = bk, dim_mn, dim_mn
      vec_elts = 16 // itemsize if itemsize > 0 and 16 % itemsize == 0 else 0
      if (
        unit_load is not None
        and vec_elts > 0
        and fast_dim % vec_elts == 0
        and ((fast_dim // vec_elts) & ((fast_dim // vec_elts) - 1)) == 0
      ):
        cp_mode = 16
      elif unit_load is not None and itemsize in (4, 8):
        cp_mode = itemsize
      else:
        cp_mode = 0
      layouts.append(
        {
          "s_idx": s_idx,
          "side": side,
          "d0_fast": True,
          "slow_dim": slow_dim,
          "fast_dim": fast_dim,
          "stride": stride,
          "size": slow_dim * stride,
          "itemsize": itemsize,
          "unit_load": unit_load,
          "cp_mode": cp_mode,
          "natural_transposed": True,
        }
      )
    elif side == "row":
      vec_elts = 16 // itemsize if itemsize > 0 and 16 % itemsize == 0 else 0
      if (
        unit_load is not None
        and vec_elts > 0
        and bk % vec_elts == 0
        and ((bk // vec_elts) & ((bk // vec_elts) - 1)) == 0
      ):
        stride, cp_mode = bk + vec_elts, 16
      else:
        stride = bk + 1
        cp_mode = itemsize if (unit_load is not None and itemsize in (4, 8)) else 0
      layouts.append(
        {
          "s_idx": s_idx,
          "side": side,
          "d0_fast": False,
          "slow_dim": bm,
          "fast_dim": bk,
          "stride": stride,
          "size": bm * stride,
          "itemsize": itemsize,
          "unit_load": unit_load,
          "cp_mode": cp_mode,
          "natural_transposed": False,
        }
      )
    else:
      stride = bk + 1
      cp_mode = itemsize if (unit_load is not None and itemsize in (4, 8)) else 0
      layouts.append(
        {
          "s_idx": s_idx,
          "side": side,
          "d0_fast": False,
          "slow_dim": bn,
          "fast_dim": bk,
          "stride": stride,
          "size": bn * stride,
          "itemsize": itemsize,
          "unit_load": unit_load,
          "cp_mode": cp_mode,
          "natural_transposed": False,
        }
      )
  return layouts


def _simt_stage_smem_bytes(layouts: list[dict]) -> int:
  return sum(((lay["size"] * lay["itemsize"]) + 15) & ~15 for lay in layouts)


def _simt_sh_base(lay: dict, stg_expr: str | None) -> str:
  s_idx = lay["s_idx"]
  dyn_stride = lay.get("dyn_stride_elts")
  if dyn_stride is not None:
    return f"(parakeet_sh_{s_idx} + ({stg_expr}) * {dyn_stride})" if stg_expr is not None else f"parakeet_sh_{s_idx}"
  return f"parakeet_sh_{s_idx}[{stg_expr}]" if stg_expr is not None else f"parakeet_sh_{s_idx}"


def _choose_cuda_simt_tile_config(
  plan: ir.SharedTilePlan,
  profile: TargetProfile | None,
) -> tuple[int, int, int, int, int] | None:
  if plan.row_fold is not None:
    return plan.row_fold.tile_config
  eff_prof = _effective_cuda_pipeline_profile(profile, 0)
  smem_cap = (
    eff_prof.effective_shared_mem_bytes(optin=True)
    if eff_prof.effective_shared_mem_bytes(optin=True) > 0
    else STATIC_CUDA_SHARED_LIMIT
  )
  _, eff_barrier = _resolve_async_pipeline_caps(eff_prof)

  def _aligned_stage_fits(bm: int, bn: int, bk: int, *, min_stages: int = 1) -> bool:
    layouts = _plan_simt_stage_layouts(plan, bm, bn, bk, is_cuda=True, allow_async=True)
    stage_bytes = _simt_stage_smem_bytes(layouts)
    has_async = any(lay["cp_mode"] > 0 for lay in layouts)
    meta_b = 64 if (has_async and eff_barrier == "mbarrier") else 0
    return meta_b + min_stages * stage_bytes <= smem_cap

  n_accs = sum(1 + len(f.carries) for f in plan.mixed_folds)
  can_8x8 = (
    profile is not None
    and profile.kind == "cuda"
    and n_accs == 1
    and not plan.has_mixed_loads
    and len(plan.stages) <= 3
    and all(f.a.type.itemsize <= 4 for f in plan.mixed_folds)
    and all(st.buf.type.elt.itemsize <= 4 for st in plan.stages)
  )
  if can_8x8:
    m_hi, n_hi = _extract_plan_mn_hints(plan)
    shape_ok = not ((m_hi is not None and m_hi < 128) or (n_hi is not None and n_hi < 128))
    if shape_ok and m_hi is not None and n_hi is not None:
      batch_prod, batch_known = 1, True
      for d in plan.shape[:-2]:
        if isinstance(d, ir.Const):
          batch_prod *= max(1, int(d.value))
        else:
          batch_known = False
          break
      if batch_known and batch_prod * ((m_hi + 127) // 128) * ((n_hi + 127) // 128) < 32:
        shape_ok = False
    if shape_ok and _aligned_stage_fits(128, 128, 16, min_stages=2):
      return (128, 128, 16, 8, 8)

  candidates: list[tuple[int, int, int, int, int]] = []
  if n_accs <= 2:
    if profile is not None and profile.kind == "cuda" and smem_cap >= 32 * 1024:
      candidates.append((64, 64, 32, 4, 4))
    candidates.append((64, 64, BK, 4, 4))
  if n_accs <= 8:
    candidates.append((32, 32, BK, 2, 2))
  candidates.append((16, 16, BK, 1, 1))
  for bm, bn, bk, tm, tn in candidates:
    if _aligned_stage_fits(bm, bn, bk, min_stages=1):
      return (bm, bn, bk, tm, tn)
  return None


def _emit_cuda_simt_stage_load(
  em: CFamilyEmitter,
  plan: ir.SharedTilePlan,
  lay: dict,
  stg_expr: str | None,
  k_expr: str,
  lines: list[str],
  pad: str,
  *,
  m_div_bm: bool,
  n_div_bn: bool,
  k_div_bk: bool,
  idx_t: str,
) -> None:
  s_idx = lay["s_idx"]
  st = plan.stages[s_idx]
  side = lay["side"]
  ct = em.ctype(st.buf.type.elt)
  zero = _zero_literal(st.buf.type.elt)
  sh_base = _simt_sh_base(lay, stg_expr)

  if side == "k":
    bk = lay["fast_dim"]
    lines.append(f"{pad}if (parakeet_tid < {bk}) {{")
    lines.append(f"{pad}  const {idx_t} {st.index[0].name} = {k_expr} + parakeet_tid;")
    if k_div_bk:
      _emit_decl_locals(em, st.body, {st.index[0].uid}, lines, pad + "  ")
      em.block(st.body, lines, len(pad) // 2 + 1)
      lines.append(f"{pad}  {sh_base}[parakeet_tid] = ({ct})({em.expr(st.value)});")
    else:
      lines.append(f"{pad}  if ({st.index[0].name} < parakeet_K) {{")
      _emit_decl_locals(em, st.body, {st.index[0].uid}, lines, pad + "    ")
      em.block(st.body, lines, len(pad) // 2 + 2)
      lines.append(f"{pad}    {sh_base}[parakeet_tid] = ({ct})({em.expr(st.value)});")
      lines.append(f"{pad}  }} else {{")
      lines.append(f"{pad}    {sh_base}[parakeet_tid] = {zero};")
      lines.append(f"{pad}  }}")
    lines.append(f"{pad}}}")
    return

  d0_fast = lay["d0_fast"]
  nat_t = lay.get("natural_transposed", False)
  slow_dim, fast_dim, stride = lay["slow_dim"], lay["fast_dim"], lay["stride"]
  itemsize, cp_mode, unit_load = lay["itemsize"], lay["cp_mode"], lay["unit_load"]
  mn_base = "parakeet_i0" if side == "row" else "parakeet_j0"
  mn_lim = "parakeet_M" if side == "row" else "parakeet_N"
  mn_full = m_div_bm if side == "row" else n_div_bn

  if nat_t:
    slow_var, fast_var = st.index[1], st.index[0]
    slow_base, fast_base = k_expr, mn_base
    slow_lim, fast_lim = "parakeet_K", mn_lim
    slow_full, fast_full = k_div_bk, mn_full
  else:
    slow_var, fast_var = st.index[0], st.index[1]
    slow_base, fast_base = mn_base, k_expr
    slow_lim, fast_lim = mn_lim, "parakeet_K"
    slow_full, fast_full = mn_full, k_div_bk

  if cp_mode == 16 and unit_load is not None:
    u_buf, u_prep, u_idx = unit_load
    vec_elts = 16 // itemsize
    vec_shift = vec_elts.bit_length() - 1
    chunks_per_row = fast_dim // vec_elts
    chunks_shift = chunks_per_row.bit_length() - 1
    total_chunks = slow_dim * chunks_per_row
    b_ptr = em.data(u_buf)
    align_idx = 0 if d0_fast else 1
    aligned_16 = itemsize >= 4 and s_idx < len(plan.stage_align4) and bool(plan.stage_align4[s_idx][align_idx])
    lines.append(
      f"{pad}for ({idx_t} parakeet_c = parakeet_tid; parakeet_c < {total_chunks}; parakeet_c += {BLOCK_THREADS}) {{"
    )
    lines.append(f"{pad}  const {idx_t} parakeet_ts = parakeet_c >> {chunks_shift};")
    lines.append(f"{pad}  const {idx_t} parakeet_tf = (parakeet_c & {chunks_per_row - 1}) << {vec_shift};")
    lines.append(f"{pad}  const {idx_t} {slow_var.name} = {slow_base} + parakeet_ts;")
    lines.append(f"{pad}  const {idx_t} {fast_var.name} = {fast_base} + parakeet_tf;")
    lines.append(f"{pad}  {ct}* parakeet_sp = &{sh_base}[parakeet_ts * {stride} + parakeet_tf];")

    def _emit_vec_copy(inner_pad: str) -> None:
      lines.append(f"{inner_pad}const {ct}* parakeet_gp = &{b_ptr}[parakeet_goff];")
      if aligned_16:
        lines.append(f"{inner_pad}parakeet_cp_async_16(parakeet_sp, parakeet_gp);")
      else:
        lines.append(f"{inner_pad}if ((((unsigned long long)parakeet_gp) & 15ULL) == 0ULL) {{")
        lines.append(f"{inner_pad}  parakeet_cp_async_16(parakeet_sp, parakeet_gp);")
        lines.append(f"{inner_pad}}} else {{")
        lines.append(f"{inner_pad}  #pragma unroll")
        lines.append(
          f"{inner_pad}  for (int parakeet_v = 0; parakeet_v < {vec_elts}; ++parakeet_v) parakeet_sp[parakeet_v] = parakeet_gp[parakeet_v];"
        )
        lines.append(f"{inner_pad}}}")

    if slow_full and fast_full:
      _emit_decl_locals(em, u_prep, {slow_var.uid, fast_var.uid}, lines, pad + "  ")
      em.block(u_prep, lines, len(pad) // 2 + 1)
      lines.append(f"{pad}  const {idx_t} parakeet_goff = ({idx_t})({em.expr(u_idx)});")
      _emit_vec_copy(pad + "  ")
    else:
      lines.append(f"{pad}  if ({slow_var.name} < {slow_lim}) {{")
      _emit_decl_locals(em, u_prep, {slow_var.uid, fast_var.uid}, lines, pad + "    ")
      em.block(u_prep, lines, len(pad) // 2 + 2)
      lines.append(f"{pad}    const {idx_t} parakeet_goff = ({idx_t})({em.expr(u_idx)});")
      if fast_full:
        _emit_vec_copy(pad + "    ")
      else:
        lines.append(f"{pad}    if (({fast_var.name} + {vec_elts - 1}) < {fast_lim}) {{")
        _emit_vec_copy(pad + "      ")
        lines.append(f"{pad}    }} else {{")
        lines.append(f"{pad}      #pragma unroll")
        lines.append(f"{pad}      for (int parakeet_v = 0; parakeet_v < {vec_elts}; ++parakeet_v)")
        lines.append(
          f"{pad}        parakeet_sp[parakeet_v] = (({fast_var.name} + parakeet_v) < {fast_lim}) ? {b_ptr}[parakeet_goff + parakeet_v] : ({ct})({zero});"
        )
        lines.append(f"{pad}    }}")
      lines.append(f"{pad}  }} else {{")
      lines.append(f"{pad}    #pragma unroll")
      lines.append(
        f"{pad}    for (int parakeet_v = 0; parakeet_v < {vec_elts}; ++parakeet_v) parakeet_sp[parakeet_v] = ({ct})({zero});"
      )
      lines.append(f"{pad}  }}")
    lines.append(f"{pad}}}")
    return

  if cp_mode in (4, 8) and unit_load is not None:
    u_buf, u_prep, u_idx = unit_load
    fast_shift = fast_dim.bit_length() - 1
    b_ptr = em.data(u_buf)
    lines.append(
      f"{pad}for ({idx_t} parakeet_idx = parakeet_tid; parakeet_idx < {slow_dim * fast_dim}; parakeet_idx += {BLOCK_THREADS}) {{"
    )
    lines.append(f"{pad}  const {idx_t} parakeet_ts = parakeet_idx >> {fast_shift};")
    lines.append(f"{pad}  const {idx_t} parakeet_tf = parakeet_idx & {fast_dim - 1};")
    lines.append(f"{pad}  const {idx_t} {slow_var.name} = {slow_base} + parakeet_ts;")
    lines.append(f"{pad}  const {idx_t} {fast_var.name} = {fast_base} + parakeet_tf;")
    lines.append(f"{pad}  {ct}* parakeet_sp = &{sh_base}[parakeet_ts * {stride} + parakeet_tf];")

    def _emit_ca_copy(inner_pad: str) -> None:
      lines.append(f"{inner_pad}const {ct}* parakeet_gp = &{b_ptr}[parakeet_goff];")
      lines.append("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800")
      lines.append(f"{inner_pad}{{")
      lines.append(f"{inner_pad}  unsigned int parakeet_sa;")
      lines.append(
        f'{inner_pad}  asm("{{\\n .reg .u64 smem64;\\n cvta.to.shared.u64 smem64, %1;\\n cvt.u32.u64 %0, smem64;\\n}}\\n" : "=r"(parakeet_sa) : "l"(parakeet_sp));'
      )
      lines.append(
        f'{inner_pad}  asm volatile("cp.async.ca.shared.global [%0], [%1], {cp_mode};\\n" :: "r"(parakeet_sa), "l"(parakeet_gp) : "memory");'
      )
      lines.append(f"{inner_pad}}}")
      lines.append("#else")
      lines.append(f"{inner_pad}*parakeet_sp = *parakeet_gp;")
      lines.append("#endif")

    if slow_full and fast_full:
      _emit_decl_locals(em, u_prep, {slow_var.uid, fast_var.uid}, lines, pad + "  ")
      em.block(u_prep, lines, len(pad) // 2 + 1)
      lines.append(f"{pad}  const {idx_t} parakeet_goff = ({idx_t})({em.expr(u_idx)});")
      _emit_ca_copy(pad + "  ")
    else:
      conds = []
      if not slow_full:
        conds.append(f"{slow_var.name} < {slow_lim}")
      if not fast_full:
        conds.append(f"{fast_var.name} < {fast_lim}")
      lines.append(f"{pad}  if ({' && '.join(conds)}) {{")
      _emit_decl_locals(em, u_prep, {slow_var.uid, fast_var.uid}, lines, pad + "    ")
      em.block(u_prep, lines, len(pad) // 2 + 2)
      lines.append(f"{pad}    const {idx_t} parakeet_goff = ({idx_t})({em.expr(u_idx)});")
      _emit_ca_copy(pad + "    ")
      lines.append(f"{pad}  }} else {{")
      lines.append(f"{pad}    *parakeet_sp = ({ct})({zero});")
      lines.append(f"{pad}  }}")
    lines.append(f"{pad}}}")
    return

  total_elts = slow_dim * fast_dim
  lines.append(
    f"{pad}for ({idx_t} parakeet_idx = parakeet_tid; parakeet_idx < {total_elts}; parakeet_idx += {BLOCK_THREADS}) {{"
  )
  if nat_t:
    fast_shift = fast_dim.bit_length() - 1
    lines.append(f"{pad}  const {idx_t} parakeet_ts = parakeet_idx >> {fast_shift};")
    lines.append(f"{pad}  const {idx_t} parakeet_tf = parakeet_idx & {fast_dim - 1};")
    lines.append(f"{pad}  const {idx_t} {slow_var.name} = {slow_base} + parakeet_ts;")
    lines.append(f"{pad}  const {idx_t} {fast_var.name} = {fast_base} + parakeet_tf;")
    dst_cell = f"{sh_base}[parakeet_ts * {stride} + parakeet_tf]"
  else:
    if d0_fast:
      mn_shift = slow_dim.bit_length() - 1
      lines.append(f"{pad}  const {idx_t} parakeet_tk = parakeet_idx >> {mn_shift};")
      lines.append(f"{pad}  const {idx_t} parakeet_tmn = parakeet_idx & {slow_dim - 1};")
    else:
      bk_shift = fast_dim.bit_length() - 1
      lines.append(f"{pad}  const {idx_t} parakeet_tmn = parakeet_idx >> {bk_shift};")
      lines.append(f"{pad}  const {idx_t} parakeet_tk = parakeet_idx & {fast_dim - 1};")
    lines.append(f"{pad}  const {idx_t} {slow_var.name} = {slow_base} + parakeet_tmn;")
    lines.append(f"{pad}  const {idx_t} {fast_var.name} = {fast_base} + parakeet_tk;")
    dst_cell = f"{sh_base}[parakeet_tmn * {stride} + parakeet_tk]"
  if slow_full and fast_full:
    _emit_decl_locals(em, st.body, {slow_var.uid, fast_var.uid}, lines, pad + "  ")
    em.block(st.body, lines, len(pad) // 2 + 1)
    lines.append(f"{pad}  {dst_cell} = ({ct})({em.expr(st.value)});")
  else:
    conds = []
    if not slow_full:
      conds.append(f"{slow_var.name} < {slow_lim}")
    if not fast_full:
      conds.append(f"{fast_var.name} < {fast_lim}")
    lines.append(f"{pad}  if ({' && '.join(conds)}) {{")
    _emit_decl_locals(em, st.body, {slow_var.uid, fast_var.uid}, lines, pad + "    ")
    em.block(st.body, lines, len(pad) // 2 + 2)
    lines.append(f"{pad}    {dst_cell} = ({ct})({em.expr(st.value)});")
    lines.append(f"{pad}  }} else {{")
    lines.append(f"{pad}    {dst_cell} = {zero};")
    lines.append(f"{pad}  }}")
  lines.append(f"{pad}}}")


def _generate_shared_tile_kernel(
  loop: ir.ParLoop,
  plan: ir.SharedTilePlan,
  free: list[ir.Var],
  target: str,
  em: CFamilyEmitter,
  prelude: str,
  max_buffers: int | None = None,
  profile: TargetProfile | None = None,
  warp_specialized: bool = False,
) -> KernelPlan | None:
  """Generate a statically verified generic SIMT block-tiled contraction kernel for ``plan``."""
  is_cuda = target == "cuda"
  row_fold = plan.row_fold
  if is_cuda and row_fold is None:
    cfg = _choose_cuda_simt_tile_config(plan, profile)
  else:
    cfg = row_fold.tile_config if row_fold is not None else choose_tile_config(plan, profile=profile)
  if cfg is None:
    return None
  bm, bn, bk, tm, tn = cfg

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  if max_buffers is not None and len(bufs) > max_buffers:
    raise Unsupported(f"it uses {len(bufs)} arrays ({target} kernels are limited to {max_buffers})")

  for t in _plan_types(plan):
    em.ctype(t)
  for v in free:
    em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)

  idx_t = "long long" if is_cuda else "long"
  sh_qual = "__shared__" if is_cuda else "threadgroup"
  barrier = "__syncthreads();" if is_cuda else "threadgroup_barrier(mem_flags::mem_threadgroup);"
  fail_zero = "0LL" if is_cuda else "0L"

  allow_async = is_cuda and row_fold is None
  stage_layouts = _plan_simt_stage_layouts(plan, bm, bn, bk, is_cuda=is_cuda, allow_async=allow_async)
  stage_bytes = _simt_stage_smem_bytes(stage_layouts)
  has_async_stage = any(lay["cp_mode"] > 0 for lay in stage_layouts)
  score_meta_bytes = bm * bn * row_fold.scores.type.elt.itemsize if row_fold is not None else 0
  k_const = int(plan.reduce.shape[0].value) if isinstance(plan.reduce.shape[0], ir.Const) else None
  k_tiles_hint = max(1, (k_const + bk - 1) // bk) if (k_const is not None and k_const > 0) else None
  if allow_async and has_async_stage:
    eff_prof = _effective_cuda_pipeline_profile(profile, 0)
    _, eff_barrier = _resolve_async_pipeline_caps(eff_prof)
    mbar_meta = 64 if eff_barrier == "mbarrier" else 0
    simt_budget = choose_pipeline_budget(
      eff_prof,
      stage_bytes,
      meta_bytes=mbar_meta,
      k_tiles_hint=k_tiles_hint,
      target_ctas_per_sm=2 if (tm * tn >= 64) else 3,
      allow_dynamic_smem=True,
    )
  else:
    simt_budget = choose_pipeline_budget(
      profile,
      stage_bytes,
      meta_bytes=score_meta_bytes,
      max_in_stages=1,
      allow_dynamic_smem=is_cuda and row_fold is None,
    )
  if is_cuda and simt_budget.ctas_per_sm <= 0:
    return None
  n_pipe = simt_budget.in_stages
  barrier_kind = simt_budget.barrier_kind
  use_dyn_smem = is_cuda and simt_budget.use_dynamic_smem
  dynamic_smem_bytes = (n_pipe * stage_bytes) if use_dyn_smem else 0
  if use_dyn_smem:
    for lay in stage_layouts:
      nb = (lay["size"] * lay["itemsize"] + 15) & ~15
      lay["dyn_stride_bytes"] = nb
      lay["dyn_stride_elts"] = nb // lay["itemsize"]

  simt_stage_checks = []
  if is_cuda and row_fold is None and all(lay["side"] in ("row", "col") for lay in stage_layouts):
    for lay in stage_layouts:
      simt_stage_checks.append(
        (plan.stages[lay["s_idx"]], lay["unit_load"], lay["fast_dim"], lay["slow_dim"], lay["itemsize"])
      )
  simt_tma_plan = (
    _plan_tma_cluster_for_shared_tile(plan, profile, bm, bn, BLOCK_THREADS, simt_stage_checks)
    if (is_cuda and row_fold is None)
    else None
  )
  simt_tma_ops: list[dict] = []
  use_simt_ws_tma = False
  if (
    is_cuda
    and row_fold is None
    and warp_specialized
    and len(plan.shape) == 2
    and len(stage_layouts) <= MAX_TMA_OPS
    and simt_tma_plan is not None
    and simt_tma_plan[2]
    and simt_tma_plan[1].is_specialized
    and n_pipe >= 2
  ):
    cand_ops: list[dict] = []
    for lay in stage_layouts:
      op_meta = extract_tma_2d_operand_meta(
        plan.stages[lay["s_idx"]],
        lay["unit_load"],
        bufs,
        scalars,
        param_name=f"parakeet_tmap_{lay['s_idx']}",
        box_fast=lay["fast_dim"],
        box_slow=lay["slow_dim"],
        elem_dtype=plan.stages[lay["s_idx"]].buf.type.elt,
        swizzle_mode="none",
        d0_fast=bool(lay["d0_fast"]),
      )
      if op_meta is None:
        cand_ops = []
        break
      cand_ops.append(op_meta)
    if cand_ops:
      use_simt_ws_tma = True
      simt_tma_ops = cand_ops
      for lay in stage_layouts:
        lay["stride"] = lay["fast_dim"]
        lay["size"] = lay["slow_dim"] * lay["fast_dim"]
      stage_bytes = _simt_stage_smem_bytes(stage_layouts)
      if use_dyn_smem:
        dynamic_smem_bytes = n_pipe * stage_bytes
        for lay in stage_layouts:
          nb = (lay["size"] * lay["itemsize"] + 15) & ~15
          lay["dyn_stride_bytes"] = nb
          lay["dyn_stride_elts"] = nb // lay["itemsize"]

  if not is_cuda:
    scalars = sorted(scalars, key=lambda v: -v.type.itemsize)

  simt_elem_bytes = max((max(st.buf.type.elt.bits // 8, 1) for st in plan.stages), default=4)
  simt_k_hint = int(plan.reduce.shape[0].value) if isinstance(plan.reduce.shape[0], ir.Const) else None
  swizzle_group = choose_l2_swizzle_group(profile, bm, bn, simt_elem_bytes, k_hint=simt_k_hint)
  simt_sched = choose_tile_scheduler(
    profile,
    has_irregular_work=False,
    allow_persistent=is_cuda and row_fold is None and not use_simt_ws_tma and not _has_interior_checks(plan),
    allow_split_k=False,
    swizzle_group=swizzle_group,
  )
  use_static_persistent = (
    is_cuda and row_fold is None and not use_simt_ws_tma and simt_sched.kind == "static_persistent"
  )
  simt_static_smem = (0 if (is_cuda and use_dyn_smem) else (n_pipe * stage_bytes)) + (
    bm * bn * max(row_fold.scores.type.elt.bits // 8, 1) if row_fold is not None else 0
  )
  simt_n_accs = sum(1 + len(f.carries) for f in plan.mixed_folds)
  simt_regs_per_thread = min(255, simt_n_accs * tm * tn + 32)

  hdr = prelude + (
    emit_c_clc_persistent_scaffold(simt_sched.clc_stages) if (is_cuda and simt_sched.clc_scaffold) else ""
  )
  lines: list[str] = [hdr]
  if is_cuda:
    params = ["long long parakeet_total", "long long parakeet_csize"]
    params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
    params += ["int* parakeet_flag", "long long* parakeet_info"]
    params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]
    if use_simt_ws_tma:
      for lay in stage_layouts:
        params.append(f"const void* parakeet_tmap_{lay['s_idx']}")
    lines.append('extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {")
  else:
    lines += ["struct parakeet_args {", "  long total;", "  long csize;"]
    for v in scalars:
      lines.append(f"  {em.ctype(v.type)} {v.name};")
    lines.append("};")
    params = [
      "constant parakeet_args& parakeet_a [[buffer(0)]]",
      "device atomic_int* parakeet_flag [[buffer(1)]]",
      "device long* parakeet_info [[buffer(2)]]",
    ]
    for k, v in enumerate(bufs):
      params.append(f"device {em.ctype(v.type.elt)}* {v.name}_d [[buffer({k + 3})]]")
    params.append("uint3 parakeet_bid [[threadgroup_position_in_grid]]")
    params.append("uint3 parakeet_ltid [[thread_position_in_threadgroup]]")
    lines.append("kernel void parakeet_kernel(" + ",\n    ".join(params) + ") {")
    for v in scalars:
      lines.append(f"  const {em.ctype(v.type)} {v.name} = parakeet_a.{v.name};")

  if is_cuda:
    if use_simt_ws_tma and simt_tma_plan is not None and simt_tma_plan[0].is_clustered:
      lines.append(
        f"  const {idx_t} parakeet_blk = ((({idx_t})blockIdx.z * ({idx_t})gridDim.y + ({idx_t})blockIdx.y) * ({idx_t})gridDim.x) + ({idx_t})blockIdx.x;"
      )
    elif not use_static_persistent:
      lines.append(f"  const {idx_t} parakeet_blk = ({idx_t})blockIdx.x;")
    lines.append(f"  const {idx_t} parakeet_tid = ({idx_t})threadIdx.x;")
  else:
    lines.append(f"  const {idx_t} parakeet_blk = ({idx_t})parakeet_bid.x;")
    lines.append(f"  const {idx_t} parakeet_tid = ({idx_t})parakeet_ltid.x;")
  if use_simt_ws_tma and simt_tma_plan is not None:
    _simt_roles = simt_tma_plan[1]
    _simt_off = (
      _simt_roles.epilogue_warp_range[0] * 32 if _simt_roles.uses_tmem else _simt_roles.compute_warp_range[0] * 32
    )
    lines.append(f"  const {idx_t} parakeet_ctid = (parakeet_tid >= {_simt_off}) ? (parakeet_tid - {_simt_off}) : 0;")
    lines.append(f"  const {idx_t} parakeet_tx = parakeet_ctid & {NTX - 1};")
    lines.append(f"  const {idx_t} parakeet_ty = (parakeet_ctid >> 4) & {NTY - 1};")
  else:
    lines.append(f"  const {idx_t} parakeet_tx = parakeet_tid & {NTX - 1};")
    lines.append(f"  const {idx_t} parakeet_ty = parakeet_tid >> 4;")

  m_div_bm = isinstance(plan.shape[-2], ir.Const) and int(plan.shape[-2].value) % bm == 0
  n_div_bn = isinstance(plan.shape[-1], ir.Const) and int(plan.shape[-1].value) % bn == 0
  k_div_bk = isinstance(plan.reduce.shape[0], ir.Const) and int(plan.reduce.shape[0].value) % bk == 0
  if plan.dim_hints is not None:
    mh, nh, kh = plan.dim_hints
    m_div_bm = m_div_bm or mh.divisible_by(bm)
    n_div_bn = n_div_bn or nh.divisible_by(bn)
    k_div_bk = k_div_bk or kh.divisible_by(bk)
  simt_ep_full = m_div_bm and n_div_bn

  allow_simt_sk = (
    is_cuda
    and row_fold is None
    and len(plan.mixed_folds) == 1
    and plan.mixed_folds[0].op == "add"
    and not plan.mixed_folds[0].carries
    and plan.mixed_folds[0].a.type == Float32
    and isinstance(plan.mixed_folds[0].init, ir.Const)
    and float(plan.mixed_folds[0].init.value) == 0.0
  )
  simt_pure_ep, simt_piecewise_ep, simt_split_k_out_buf, simt_split_k_mask, simt_split_k = _analyze_split_k_epilogue(
    plan,
    plan.mixed_folds[0],
    0.0,
    bufs,
    allow=allow_simt_sk,
    allow_piecewise=simt_ep_full,
  )

  lines.append(f"  const {idx_t} parakeet_M = ({idx_t})({em.expr(plan.shape[-2])});")
  lines.append(f"  const {idx_t} parakeet_N = ({idx_t})({em.expr(plan.shape[-1])});")
  lines.append(f"  const {idx_t} parakeet_K = ({idx_t})({em.expr(plan.reduce.shape[0])});")
  lines.append(f"  const {idx_t} parakeet_nb_n = (parakeet_N + {bn - 1}) / {bn};")
  lines.append(f"  const {idx_t} parakeet_nb_m = (parakeet_M + {bm - 1}) / {bm};")
  if simt_split_k:
    lines.append(
      f"  const {idx_t} parakeet_split_k = parakeet_csize < -1 ? -parakeet_csize : (parakeet_csize > 1 ? parakeet_csize : 1);"
    )
    lines.append("  const int parakeet_sk_ws_mode = (parakeet_csize < -1);")
  if len(plan.shape) > 2:
    batch_dims, batch_vars = plan.shape[:-2], plan.index[:-2]
    lines.append(f"  const {idx_t} parakeet_mn_tiles = parakeet_nb_m * parakeet_nb_n;")
    bprod_expr = " * ".join(f"({idx_t})({em.expr(bd)})" for bd in batch_dims)
    if use_static_persistent or simt_split_k:
      lines.append(f"  const {idx_t} parakeet_batch_prod = {bprod_expr};")
    if simt_split_k:
      lines.append(f"  const {idx_t} parakeet_batch_mn = parakeet_batch_prod * parakeet_M * parakeet_N;")
  elif simt_split_k:
    lines.append(f"  const {idx_t} parakeet_batch_mn = parakeet_M * parakeet_N;")

  def _emit_simt_tile_unravel() -> None:
    if simt_split_k:
      lines.append(f"  const {idx_t} parakeet_sk = parakeet_blk % parakeet_split_k;")
      lines.append(f"  const {idx_t} parakeet_tile_blk = parakeet_blk / parakeet_split_k;")
      blk_expr = "parakeet_tile_blk"
    else:
      blk_expr = "parakeet_blk"
    if is_cuda and use_simt_ws_tma and simt_tma_plan is not None and simt_tma_plan[0].is_clustered:
      lines.append(
        f"  const int parakeet_grid_3d = (gridDim.y > 1u || gridDim.z > 1u) && ({'parakeet_split_k == 1' if simt_split_k else '1'});"
      )
      lines.append(
        f"  const {idx_t} parakeet_blk_m = parakeet_grid_3d ? ({idx_t})blockIdx.x : (({blk_expr} / parakeet_nb_n) % parakeet_nb_m);"
      )
      lines.append(
        f"  const {idx_t} parakeet_blk_n = parakeet_grid_3d ? ({idx_t})blockIdx.y : ({blk_expr} % parakeet_nb_n);"
      )
      lines.append(f"  const {idx_t} parakeet_rem0 = {blk_expr} / parakeet_nb_n;")
      if len(plan.shape) > 2:
        lines.append(
          f"  {idx_t} parakeet_bflat = parakeet_grid_3d ? ({idx_t})blockIdx.z : (parakeet_rem0 / parakeet_nb_m);"
        )
        for b_idx in range(len(batch_dims) - 1, 0, -1):
          d_expr, bv = em.expr(batch_dims[b_idx]), batch_vars[b_idx]
          lines.append(f"  const {idx_t} {bv.name} = parakeet_bflat % ({idx_t})({d_expr});")
          lines.append(f"  parakeet_bflat = parakeet_bflat / ({idx_t})({d_expr});")
        lines.append(f"  const {idx_t} {batch_vars[0].name} = parakeet_bflat;")
    elif len(plan.shape) > 2:
      lines.append(f"  {idx_t} parakeet_bflat = {blk_expr} / parakeet_mn_tiles;")
      lines.append(f"  const {idx_t} parakeet_tile_in_batch = {blk_expr} - parakeet_bflat * parakeet_mn_tiles;")
      emit_c_snake_tile_coords("parakeet_tile_in_batch", "parakeet_nb_m", "parakeet_nb_n", idx_t, swizzle_group, lines)
      for b_idx in range(len(batch_dims) - 1, 0, -1):
        d_expr, bv = em.expr(batch_dims[b_idx]), batch_vars[b_idx]
        lines.append(f"  const {idx_t} {bv.name} = parakeet_bflat % ({idx_t})({d_expr});")
        lines.append(f"  parakeet_bflat = parakeet_bflat / ({idx_t})({d_expr});")
      lines.append(f"  const {idx_t} {batch_vars[0].name} = parakeet_bflat;")
    else:
      emit_c_snake_tile_coords(blk_expr, "parakeet_nb_m", "parakeet_nb_n", idx_t, swizzle_group, lines)
    lines.append(f"  const {idx_t} parakeet_i0 = parakeet_blk_m * {bm};")
    lines.append(f"  const {idx_t} parakeet_j0 = parakeet_blk_n * {bn};")

  if not use_static_persistent:
    _emit_simt_tile_unravel()

  for chk in plan.pre_checks:
    eid = em.error_id(chk.err)
    cargs = [f"({idx_t})({em.expr(a)})" for a in chk.args[:4]]
    cargs += [fail_zero] * (4 - len(cargs))
    lines.append(f"  if (!({em.expr(chk.cond)})) {{")
    lines.append("    if (parakeet_M > 0 && parakeet_N > 0 && parakeet_tid == 0) {")
    lines.append(f"      parakeet_fail(parakeet_flag, parakeet_info, {eid}, {', '.join(cargs)});")
    lines.append("    }")
    lines.append("    return;")
    lines.append("  }")

  empty_err = next((f.empty for f in plan.mixed_folds if f.init is None and f.empty is not None), None)
  if empty_err is not None:
    eid = em.error_id(empty_err)
    lines.append("  if (parakeet_K <= 0) {")
    lines.append("    if (parakeet_M > 0 && parakeet_N > 0 && parakeet_tid == 0) {")
    lines.append(
      f"      parakeet_fail(parakeet_flag, parakeet_info, {eid}, {fail_zero}, {fail_zero}, {fail_zero}, {fail_zero});"
    )
    lines.append("    }")
    lines.append("    return;")
    lines.append("  }")

  simt_smem_align = 128 if use_simt_ws_tma else 16
  if is_cuda and use_dyn_smem:
    if use_simt_ws_tma:
      lines.append(f"  PARAKEET_EXTERN_SMEM_ALIGNED(parakeet_dyn_smem, {simt_smem_align});")
    else:
      lines.append("  PARAKEET_EXTERN_SMEM(parakeet_dyn_smem);")
    lines.append("  unsigned char* parakeet_dyn_bytes = (unsigned char*)parakeet_dyn_smem;")
    byte_off = 0
    for lay in stage_layouts:
      s_idx = lay["s_idx"]
      ct = em.ctype(plan.stages[s_idx].buf.type.elt)
      lines.append(f"  {ct}* parakeet_sh_{s_idx} = ({ct}*)(parakeet_dyn_bytes + {byte_off});")
      byte_off += n_pipe * lay["dyn_stride_bytes"]
  else:
    for lay in stage_layouts:
      s_idx, size = lay["s_idx"], lay["size"]
      ct = em.ctype(plan.stages[s_idx].buf.type.elt)
      if is_cuda:
        if n_pipe >= 2:
          lines.append(f"  __align__({simt_smem_align}) __shared__ {ct} parakeet_sh_{s_idx}[{n_pipe}][{size}];")
        else:
          lines.append(f"  __align__({simt_smem_align}) __shared__ {ct} parakeet_sh_{s_idx}[{size}];")
      else:
        lines.append(f"  {sh_qual} {ct} parakeet_sh_{s_idx}[{size}];")

  if row_fold is not None:
    lines.append(f"  {sh_qual} {em.ctype(row_fold.scores.type.elt)} {em.data(row_fold.scores)}[{bm * bn}];")

  simt_rb_plan: RingBufferPlan | None = None
  if is_cuda:
    simt_rb_plan = RingBufferPlan(
      in_stages=n_pipe,
      bk=bk,
      barrier_kind=barrier_kind,
      threads=BLOCK_THREADS,
      k_start_expr="parakeet_k_start" if simt_split_k else "0LL",
      k_end_expr="parakeet_k_end" if simt_split_k else "parakeet_K",
      idx_t=idx_t,
      barrier_stmt=barrier,
      drain_after_loop=bool(use_static_persistent and barrier_kind == "mbarrier"),
      warp_specialized=use_simt_ws_tma,
    )
    if not use_simt_ws_tma:
      emit_ring_buffer_decls(simt_rb_plan, lines, "  ")

  if use_static_persistent:
    tiles_base = "parakeet_batch_prod * parakeet_mn_tiles" if len(plan.shape) > 2 else "parakeet_nb_m * parakeet_nb_n"
    num_tiles_expr = f"({tiles_base}) * parakeet_split_k" if simt_split_k else tiles_base
    emit_c_static_persistent_loop_begin(num_tiles_expr, idx_t, lines)
    _emit_simt_tile_unravel()

  for f_idx, f in enumerate(plan.mixed_folds):
    ct = em.ctype(f.a.type)
    init_expr = em.expr(f.init) if f.init is not None else _zero_literal(f.a.type)
    for mi in range(tm):
      for nj in range(tn):
        lines.append(f"  {ct} parakeet_acc_{f_idx}_{mi}_{nj} = ({ct})({init_expr});")
        for c_idx, c in enumerate(f.carries):
          lines.append(f"  {em.ctype(c.a.type)} parakeet_pacc_{f_idx}_{c_idx}_{mi}_{nj} = {_zero_literal(c.a.type)};")

  mixed_used = used_vars(plan.mixed_body)
  for f in plan.mixed_folds:
    for e in (f.value, *(c.value for c in f.carries)):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Var):
          mixed_used[x.uid] = x
  i_var, j_var, k_var = plan.index[-2], plan.index[-1], plan.reduce.index[0]
  mixed_uses_i, mixed_uses_j, mixed_uses_k = i_var.uid in mixed_used, j_var.uid in mixed_used, k_var.uid in mixed_used
  stage_var_uids = {sv.uid for sv in plan.stage_vars}
  has_unseeded_fold = any(f.init is None for f in plan.mixed_folds)

  def _emit_all_stages(stg_expr: str | None, k_expr: str, pad_s: str) -> None:
    for lay in stage_layouts:
      _emit_cuda_simt_stage_load(
        em,
        plan,
        lay,
        stg_expr,
        k_expr,
        lines,
        pad_s,
        m_div_bm=m_div_bm,
        n_div_bn=n_div_bn,
        k_div_bk=k_div_bk,
        idx_t=idx_t,
      )

  def _emit_compute_grid(first_k_branch: bool, pad_c: str) -> None:
    for mi in range(tm):
      for nj in range(tn):
        lines.append(f"{pad_c}{{")
        pad_in = pad_c + "  "
        if plan.has_mixed_loads or mixed_uses_i:
          lines.append(f"{pad_in}const {idx_t} {i_var.name} = parakeet_i0 + parakeet_ty + {mi * NTY};")
        if plan.has_mixed_loads or mixed_uses_j:
          lines.append(f"{pad_in}const {idx_t} {j_var.name} = parakeet_j0 + parakeet_tx + {nj * NTX};")
        if plan.has_mixed_loads:
          lines.append(f"{pad_in}if ({i_var.name} < parakeet_M && {j_var.name} < parakeet_N) {{")
          pad_in += "  "
        for s_idx, (sv, side) in enumerate(zip(plan.stage_vars, plan.stage_sides)):
          src = (
            f"parakeet_r_{s_idx}_{mi}"
            if side == "row"
            else (f"parakeet_c_{s_idx}_{nj}" if side == "col" else f"parakeet_k_{s_idx}")
          )
          lines.append(f"{pad_in}const {em.ctype(sv.type)} {sv.name} = {src};")
        _emit_decl_locals(em, plan.mixed_body, stage_var_uids | {i_var.uid, j_var.uid, k_var.uid}, lines, pad_in)
        em.block(plan.mixed_body, lines, len(pad_in) // 2)
        for f_idx, f in enumerate(plan.mixed_folds):
          acc_name = f"parakeet_acc_{f_idx}_{mi}_{nj}"
          pacc_names = [f"parakeet_pacc_{f_idx}_{c_idx}_{mi}_{nj}" for c_idx in range(len(f.carries))]
          val_expr = em.expr(f.value)
          pval_exprs = [em.expr(c.value) for c in f.carries]
          if f.init is None and first_k_branch:
            lines.append(f"{pad_in}{acc_name} = ({em.ctype(f.a.type)})({val_expr});")
            for c, pacc, pval in zip(f.carries, pacc_names, pval_exprs):
              lines.append(f"{pad_in}{pacc} = ({em.ctype(c.a.type)})({pval});")
          else:
            _emit_fold_step(em, f, acc_name, pacc_names, val_expr, pval_exprs, lines, pad_in)
        if plan.has_mixed_loads:
          lines.append(f"{pad_c}  }}")
        lines.append(f"{pad_c}}}")

  def _emit_compute_k_tile(stg_expr: str | None, pad_k: str) -> None:
    if k_div_bk:
      lines.append(f"{pad_k}#pragma unroll")
      lines.append(f"{pad_k}for ({idx_t} parakeet_tk = 0; parakeet_tk < {bk}; parakeet_tk++) {{")
    else:
      lines.append(
        f"{pad_k}const {idx_t} parakeet_klim = (parakeet_K - parakeet_k0 < {bk}) ? (parakeet_K - parakeet_k0) : {bk};"
      )
      lines.append(f"{pad_k}#pragma unroll")
      lines.append(f"{pad_k}for ({idx_t} parakeet_tk = 0; parakeet_tk < parakeet_klim; parakeet_tk++) {{")
    pad_tk = pad_k + "  "
    if mixed_uses_k:
      lines.append(f"{pad_tk}const {idx_t} {k_var.name} = parakeet_k0 + parakeet_tk;")
    for lay in stage_layouts:
      s_idx, side, stride = lay["s_idx"], lay["side"], lay["stride"]
      nat_t = lay.get("natural_transposed", False)
      ct = em.ctype(plan.stages[s_idx].buf.type.elt)
      sh_base = _simt_sh_base(lay, stg_expr)
      if side == "row":
        for mi in range(tm):
          idx_e = (
            f"parakeet_tk * {stride} + (parakeet_ty + {mi * NTY})"
            if nat_t
            else f"(parakeet_ty + {mi * NTY}) * {stride} + parakeet_tk"
          )
          lines.append(f"{pad_tk}const {ct} parakeet_r_{s_idx}_{mi} = {sh_base}[{idx_e}];")
      elif side == "col":
        for nj in range(tn):
          idx_e = (
            f"parakeet_tk * {stride} + (parakeet_tx + {nj * NTX})"
            if nat_t
            else f"(parakeet_tx + {nj * NTX}) * {stride} + parakeet_tk"
          )
          lines.append(f"{pad_tk}const {ct} parakeet_c_{s_idx}_{nj} = {sh_base}[{idx_e}];")
      else:
        lines.append(f"{pad_tk}const {ct} parakeet_k_{s_idx} = {sh_base}[parakeet_tk];")
    if has_unseeded_fold:
      lines.append(f"{pad_tk}if (parakeet_k0 == 0 && parakeet_tk == 0) {{")
      _emit_compute_grid(True, pad_tk + "  ")
      lines.append(f"{pad_tk}}} else {{")
      _emit_compute_grid(False, pad_tk + "  ")
      lines.append(f"{pad_tk}}}")
    else:
      _emit_compute_grid(False, pad_tk)
    lines.append(f"{pad_k}}}")

  simt_sk_guarded = simt_split_k and use_static_persistent
  if simt_split_k:
    lines.append(f"  const {idx_t} parakeet_ktiles = (parakeet_K + {bk - 1}) / {bk};")
    lines.append(f"  const {idx_t} parakeet_kt_per = (parakeet_ktiles + parakeet_split_k - 1) / parakeet_split_k;")
    lines.append(f"  const {idx_t} parakeet_k_start = (parakeet_sk * parakeet_kt_per) * {bk};")
    lines.append(f"  const {idx_t} parakeet_k_end = min(parakeet_K, ((parakeet_sk + 1) * parakeet_kt_per) * {bk});")
    if simt_sk_guarded:
      lines.append("  if (parakeet_sk_ws_mode || parakeet_split_k <= 1 || parakeet_k_start < parakeet_K) {")
    else:
      lines.append("  if (!parakeet_sk_ws_mode && parakeet_split_k > 1 && parakeet_k_start >= parakeet_K) return;")
    k_start_expr, k_end_expr = "parakeet_k_start", "parakeet_k_end"
  else:
    k_start_expr, k_end_expr = "0LL", "parakeet_K"

  epilogue_before = _collect_epilogue_before(plan.before, plan.after)
  epilogue_stmts = epilogue_before + plan.after
  fold_result_uids = {f.result.uid for f in plan.mixed_folds} | {
    c.result.uid for f in plan.mixed_folds for c in f.carries
  }

  def _emit_simt_epilogue(base_pad: str) -> None:
    base_ind = len(base_pad) // 2
    for mi in range(tm):
      for nj in range(tn):
        lines.append(f"{base_pad}{{")
        lines.append(f"{base_pad}  const {idx_t} {i_var.name} = parakeet_i0 + parakeet_ty + {mi * NTY};")
        lines.append(f"{base_pad}  const {idx_t} {j_var.name} = parakeet_j0 + parakeet_tx + {nj * NTX};")
        ep_pad = (base_pad + "  ") if simt_ep_full else (base_pad + "    ")
        ep_ind = (base_ind + 1) if simt_ep_full else (base_ind + 2)
        if not simt_ep_full:
          lines.append(f"{base_pad}  if ({i_var.name} < parakeet_M && {j_var.name} < parakeet_N) {{")
        for f_idx, f in enumerate(plan.mixed_folds):
          lines.append(f"{ep_pad}const {em.ctype(f.result.type)} {f.result.name} = parakeet_acc_{f_idx}_{mi}_{nj};")
          for c_idx, c in enumerate(f.carries):
            lines.append(
              f"{ep_pad}const {em.ctype(c.result.type)} {c.result.name} = parakeet_pacc_{f_idx}_{c_idx}_{mi}_{nj};"
            )
        if simt_split_k and simt_pure_ep is not None and not use_simt_ws_tma:
          prefix_ep, store_ep = simt_pure_ep
          _emit_decl_locals(em, epilogue_stmts, fold_result_uids | {i_var.uid, j_var.uid}, lines, ep_pad)
          em.block(epilogue_before + prefix_ep, lines, ep_ind)
          st_idx, st_val = em.expr(store_ep.index), em.expr(store_ep.value)
          lines.append(f"{ep_pad}if (parakeet_sk_ws_mode) {{")
          lines.append(f"{ep_pad}  {em.data(store_ep.buf)}[parakeet_sk * parakeet_batch_mn + ({st_idx})] = {st_val};")
          lines.append(f"{ep_pad}}} else if (parakeet_split_k > 1) {{")
          lines.append(f"{ep_pad}  atomicAdd(&{em.data(store_ep.buf)}[{st_idx}], {st_val});")
          lines.append(f"{ep_pad}}} else {{")
          lines.append(f"{ep_pad}  {em.data(store_ep.buf)}[{st_idx}] = {st_val};")
          lines.append(f"{ep_pad}}}")
        elif simt_split_k and simt_piecewise_ep is not None and not use_simt_ws_tma:
          prefix_ep, root_if, _ = simt_piecewise_ep
          _emit_decl_locals(em, epilogue_stmts, fold_result_uids | {i_var.uid, j_var.uid}, lines, ep_pad)
          em.block(prefix_ep, lines, ep_ind)
          lines.append(f"{ep_pad}if (parakeet_split_k > 1) {{")
          _emit_piecewise_atomic_if(em, root_if, lines, ep_pad + "  ")
          lines.append(f"{ep_pad}}} else {{")
          em.block([root_if], lines, ep_ind + 1)
          lines.append(f"{ep_pad}}}")
        else:
          _emit_decl_locals(em, epilogue_stmts, fold_result_uids | {i_var.uid, j_var.uid}, lines, ep_pad)
          em.block(epilogue_stmts, lines, ep_ind)
        if not simt_ep_full:
          lines.append(f"{base_pad}  }}")
        lines.append(f"{base_pad}}}")

  ws_ops_ir: list[TmaStageOperand] = []
  if is_cuda and use_simt_ws_tma:
    assert simt_tma_plan is not None
    ws_cluster, ws_roles, _ = simt_tma_plan
    for lay in stage_layouts:
      s_idx = lay["s_idx"]
      tmap_name = f"parakeet_tmap_{s_idx}"
      side = lay["side"]
      d0_fast = lay["d0_fast"]
      outer_origin = "parakeet_i0" if side == "row" else "parakeet_j0"
      ws_ops_ir.append(
        TmaStageOperand(
          name=f"s{s_idx}",
          tmap_param=tmap_name,
          smem_stage_expr=lambda stg, _lay=lay: f"(void*){_simt_sh_base(_lay, stg)}",
          coord0_expr=(lambda _k, _o=outer_origin: _o) if d0_fast else (lambda k: k),
          coord1_expr=(lambda k: k) if d0_fast else (lambda _k, _o=outer_origin: _o),
          stage_bytes=lay["slow_dim"] * lay["fast_dim"] * lay["itemsize"],
          side=side,
        )
      )
    emit_warp_specialized_tma_pipeline(
      n_pipe,
      bk,
      ws_roles,
      ws_cluster,
      ws_ops_ir,
      lambda stg, _kv, p: _emit_compute_k_tile(stg, p),
      lines,
      emit_epilogue=_emit_simt_epilogue,
      acc_stages=simt_budget.acc_stages,
      k_start_expr=k_start_expr,
      k_end_expr=k_end_expr,
      k_var="parakeet_k0",
      idx_t=idx_t,
      pad="  ",
    )
  elif is_cuda and simt_rb_plan is not None:
    emit_ring_buffer_loop(
      simt_rb_plan,
      _emit_all_stages,
      _emit_compute_k_tile,
      lines,
      pad="  ",
      has_async_stage=has_async_stage,
      single_stage_indexed=False,
    )
    _emit_simt_epilogue("  ")
  else:
    lines.append(f"  for ({idx_t} parakeet_k0 = {k_start_expr}; parakeet_k0 < {k_end_expr}; parakeet_k0 += {bk}) {{")
    _emit_all_stages(None, "parakeet_k0", "    ")
    lines.append(f"    {barrier}")
    _emit_compute_k_tile(None, "    ")
    lines.append(f"    {barrier}")
    lines.append("  }")
    _emit_simt_epilogue("  ")

  if row_fold is not None:
    lines.append(f"  {barrier}")
    lines.append(f"  if (parakeet_tid < {bm} && parakeet_i0 + parakeet_tid < parakeet_M) {{")
    r, c = row_fold.origin
    lines.append(f"    const {idx_t} {r.name} = parakeet_i0, {c.name} = parakeet_j0;")
    lines.append(f"    const {idx_t} {row_fold.rows.index[0].name} = parakeet_tid;")
    lines.append(
      f"    const {idx_t} {row_fold.width.name} = (parakeet_N - parakeet_j0 < {bn}) ? parakeet_N - parakeet_j0 : {bn};"
    )
    _emit_decl_locals(em, row_fold.rows.body, set(), lines, "    ")
    em.block(row_fold.rows.body, lines, 2)
    lines.append("  }")
  if simt_sk_guarded:
    lines.append("  }")
  if use_static_persistent:
    emit_c_static_persistent_loop_end(lines, idx_t=idx_t, barrier=barrier, drain_cp_async=(n_pipe >= 2))
  lines.append("}")

  stores = row_fold.rows.body if row_fold is not None else plan.after
  written = {s.buf.uid for s in ir.walk_stmts(stores) if isinstance(s, ir.Store)}
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in plan.shape]
  tiled_meta: dict = {
    "bm": bm,
    "bn": bn,
    "bk": bk,
    "tm": tm,
    "tn": tn,
    "threads": BLOCK_THREADS,
    "dynamic_smem_bytes": dynamic_smem_bytes,
    "static_smem_bytes": simt_static_smem,
    "regs_per_thread": simt_regs_per_thread,
    "elem_bytes": simt_elem_bytes,
    "persistent_mode": 1 if use_static_persistent else 0,
    "scheduler": "static_persistent" if use_static_persistent else "direct_grid",
    "clc_scaffold": bool(is_cuda and simt_sched.clc_scaffold),
    "in_stages": n_pipe,
    "epi_stages": simt_budget.epi_stages,
    "acc_stages": simt_budget.acc_stages,
    "barrier_kind": barrier_kind,
    "ctas_per_sm": simt_budget.ctas_per_sm,
    "shape": shape_meta,
    "swizzle_group": swizzle_group,
  }
  if is_cuda and n_pipe >= 2:
    tiled_meta["cp_async_stages"] = n_pipe

  eff_cluster_dim = (1, 1, 1)
  fb_fn: KernelFn | None = None
  if simt_tma_plan is not None:
    ws_cluster, ws_roles, uses_tma = simt_tma_plan
    tiled_meta["cluster_shape"] = ws_cluster.cluster_shape
    tiled_meta["warp_roles"] = ws_roles
    tiled_meta["tma_eligible"] = uses_tma
    tiled_meta["uses_tma"] = bool(use_simt_ws_tma)
    if use_simt_ws_tma:
      tiled_meta["threads"] = ws_roles.total_threads
      tiled_meta["warp_specialized"] = True
      tiled_meta["tma_descriptor_params"] = tuple(f"parakeet_tmap_{lay['s_idx']}" for lay in stage_layouts)
      tiled_meta["tma_operands"] = tuple(simt_tma_ops)
      if ws_cluster.is_clustered:
        eff_cluster_dim = ws_cluster.cluster_dim
        tiled_meta["launch_cluster"] = eff_cluster_dim
      fb_plan = _generate_shared_tile_kernel(
        loop,
        plan,
        free,
        target,
        type(em)(),
        prelude,
        max_buffers=max_buffers,
        profile=profile,
        warp_specialized=False,
      )
      if fb_plan is not None:
        tiled_meta["non_cluster_fallback"] = _build_fallback_dict(fb_plan, bk, False)
        fb_fn = fb_plan.extra.get("kernel_fn")
  if simt_split_k and not use_simt_ws_tma:
    kd = plan.reduce.shape[0]
    tiled_meta["simt_split_k"] = {
      "k_dim": ("c", int(kd.value)) if isinstance(kd, ir.Const) else ("v", kd.name),
      "out_buf_idx": simt_split_k_out_buf,
    }
    if simt_split_k_mask:
      tiled_meta["simt_split_k"]["out_buf_mask"] = simt_split_k_mask

  ws_tx_ir = tuple(
    (op.tmap_param, op.stage_bytes, 1 if (eff_cluster_dim != (1, 1, 1) and op.side in ("row", "col")) else 0)
    for op in ws_ops_ir
  )
  kfn = _verify_tiled_kernel_fn(
    plan,
    scalars,
    bufs,
    written,
    atom_kind="simt",
    threads=BLOCK_THREADS,
    bm=bm,
    bn=bn,
    bk=bk,
    in_stages=n_pipe,
    static_smem_bytes=simt_static_smem,
    dynamic_smem_bytes=dynamic_smem_bytes,
    regs_per_thread=simt_regs_per_thread,
    target=profile,
    tiled_meta=tiled_meta,
    smem_align=simt_smem_align,
    cluster_shape=eff_cluster_dim,
    cta_group=1,
    use_ws_tma=use_simt_ws_tma,
    tma_ops=tuple(simt_tma_ops),
    ws_roles=simt_tma_plan[1] if (use_simt_ws_tma and simt_tma_plan is not None) else None,
    ws_stage_tx_bytes=ws_tx_ir,
    has_cp_async=is_cuda and (not use_simt_ws_tma) and has_async_stage,
    fallback_fn=fb_fn if eff_cluster_dim != (1, 1, 1) else None,
  )
  simt_extra: dict = {"tiled": tiled_meta, "kernel_fn": kfn}
  if use_simt_ws_tma and profile is not None and profile.supports_arch_accelerated():
    simt_extra["arch_accelerated"] = True
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra=simt_extra,
  )


# ---------------------------------------------------------------------------
# 7. Lazy CUDA WMMA Builder & Unified Entry Point
# ---------------------------------------------------------------------------


def _cuda_wmma_variant_meta(
  plan: ir.SharedTilePlan,
  row_idx: int,
  col_idx: int,
  vcfg: tuple[int, int, int, int, int, int, int, int],
  *,
  mma_dtype: str,
  max_shared_mem_bytes: int,
  profile: TargetProfile | None = None,
) -> tuple[int, int, int, int, int, int, int, PipelineBudget]:
  (
    bm,
    bn,
    bk,
    _wm,
    _wn,
    r_m,
    r_n,
    threads,
    _acm,
    _bcm,
    a_slow,
    _af,
    b_slow,
    _bf,
    _asw,
    a_stride,
    _bsw,
    b_stride,
    budget,
    dynamic_smem_bytes,
  ) = _plan_cuda_wmma_pipeline(
    plan,
    row_idx,
    col_idx,
    vcfg,
    mma_dtype=mma_dtype,
    max_shared_mem_bytes=max_shared_mem_bytes,
    profile=profile,
  )
  elem_bytes = 2 if mma_dtype in ("float16", "bfloat16") else 4
  static_smem_bytes = (
    0 if dynamic_smem_bytes > 0 else budget.in_stages * (a_slow * a_stride + b_slow * b_stride) * elem_bytes
  )
  regs_per_thread = min(255, r_m * r_n * 8 + 48)
  return bm, bn, bk, threads, dynamic_smem_bytes, static_smem_bytes, regs_per_thread, budget


def _can_defer_cuda_wmma_source(plan: ir.SharedTilePlan, row_idx: int, col_idx: int) -> bool:
  if plan.pre_checks:
    return False
  st_row, st_col = plan.stages[row_idx], plan.stages[col_idx]
  for blk in (plan.before, plan.after, st_row.body, st_col.body):
    for st in ir.walk_stmts(blk):
      if isinstance(st, (ir.Check, ir.Alloc, ir.ParLoop, ir.Incref, ir.Release)):
        return False
      if isinstance(st, ir.Store) and st.atomic is not None:
        return False
      for ex in ir.stmt_exprs(st):
        for x in ir.walk_expr(ex):
          if isinstance(x, ir.RtCall):
            return False
  return True


def _build_lazy_cuda_wmma_plan(
  loop: ir.ParLoop,
  plan: ir.SharedTilePlan,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  row_idx: int,
  col_idx: int,
  fold: ir.Fold,
  init_val: float,
  *,
  max_buffers: int | None,
  primary_cfg: tuple[int, int, int, int, int, int, int, int],
  max_shared_mem_bytes: int,
  mma_dtype: str,
  allow_blas: bool,
  profile: TargetProfile | None,
) -> KernelPlan:
  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  if max_buffers is not None and len(bufs) > max_buffers:
    raise Unsupported(f"it uses {len(bufs)} arrays (cuda kernels are limited to {max_buffers})")
  for t in _plan_types(plan):
    em.ctype(t)
  for v in free:
    em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)

  (
    bm,
    bn,
    bk,
    _wm,
    wn,
    r_m,
    r_n,
    threads,
    a_col_major,
    b_col_major,
    a_slow,
    a_fast,
    b_slow,
    b_fast,
    _a_swiz,
    a_stride,
    _b_swiz,
    b_stride,
    pipeline_budget,
    dynamic_smem_bytes,
  ) = _plan_cuda_wmma_pipeline(
    plan,
    row_idx,
    col_idx,
    primary_cfg,
    mma_dtype=mma_dtype,
    max_shared_mem_bytes=max_shared_mem_bytes,
    profile=profile,
  )
  elem_bytes = 2 if mma_dtype in ("float16", "bfloat16") else 4
  dead_smem_bytes = pipeline_budget.in_stages * (a_slow * a_stride + b_slow * b_stride) * elem_bytes
  static_smem_bytes = 0 if dynamic_smem_bytes > 0 else dead_smem_bytes
  regs_per_thread = min(255, r_m * r_n * 8 + 48)
  warp_n = bn // wn
  mma_atom = select_mma_atom("wmma", mma_dtype)
  st_row, st_col = plan.stages[row_idx], plan.stages[col_idx]
  expected_elt = Float16 if mma_dtype == "float16" else (BFloat16 if mma_dtype == "bfloat16" else Float32)
  a_unit = _extract_unit_stride_load(
    st_row, st_row.index[0] if a_col_major else st_row.index[1], expected_elt=expected_elt
  )
  b_unit = _extract_unit_stride_load(
    st_col, st_col.index[1] if b_col_major else st_col.index[0], expected_elt=expected_elt
  )
  tma_plan = _plan_tma_cluster_for_shared_tile(
    plan,
    profile,
    bm,
    bn,
    threads,
    [(st_row, a_unit, a_fast, a_slow, elem_bytes), (st_col, b_unit, b_fast, b_slow, elem_bytes)],
  )
  pure_ep, _piecewise_ep, split_k_out_buf, split_k_out_mask, split_k_enabled = _analyze_split_k_epilogue(
    plan, fold, init_val, bufs
  )
  epi_strat = _resolve_cuda_epilogue_plan(
    plan, fold, pure_ep, split_k_enabled, mma_atom, bm, bn, warp_n, dead_smem_bytes, profile
  )[0]

  written = {s.buf.uid for s in ir.walk_stmts(plan.after) if isinstance(s, ir.Store)}
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in plan.shape]
  lazy_k_hint = int(plan.reduce.shape[0].value) if isinstance(plan.reduce.shape[0], ir.Const) else None
  lazy_swizzle_group = choose_l2_swizzle_group(profile, bm, bn, elem_bytes, k_hint=lazy_k_hint)
  lazy_sched = choose_tile_scheduler(
    profile,
    has_irregular_work=False,
    allow_persistent=not _has_interior_checks(plan),
    allow_split_k=False,
    swizzle_group=lazy_swizzle_group,
  )
  lazy_persistent = lazy_sched.kind == "static_persistent"
  tiled_info: dict = {
    "bm": bm,
    "bn": bn,
    "bk": bk,
    "tm": 4,
    "tn": 4,
    "threads": threads,
    "dynamic_smem_bytes": dynamic_smem_bytes,
    "static_smem_bytes": static_smem_bytes,
    "regs_per_thread": regs_per_thread,
    "elem_bytes": elem_bytes,
    "persistent_mode": 1 if lazy_persistent else 0,
    "scheduler": "static_persistent" if lazy_persistent else "direct_grid",
    "clc_scaffold": bool(lazy_sched.clc_scaffold),
    "in_stages": pipeline_budget.in_stages,
    "epi_stages": pipeline_budget.epi_stages,
    "acc_stages": pipeline_budget.acc_stages,
    "barrier_kind": pipeline_budget.barrier_kind,
    "ctas_per_sm": pipeline_budget.ctas_per_sm,
    "matrix_unit": "wmma",
    "mma_dtype": mma_dtype,
    "epilogue_mode": epi_strat.mode,
    "swizzle_group": lazy_swizzle_group,
    "shape": shape_meta,
  }
  if pipeline_budget.in_stages >= 2:
    tiled_info["cp_async_stages"] = pipeline_budget.in_stages
  if tma_plan is not None:
    ws_cluster, ws_roles, uses_tma = tma_plan
    tiled_info["cluster_shape"] = ws_cluster.cluster_shape
    tiled_info["warp_roles"] = ws_roles
    tiled_info["tma_eligible"] = uses_tma
    tiled_info["uses_tma"] = False
  if split_k_enabled:
    kd = plan.reduce.shape[0]
    sk_dict: dict = {
      "k_dim": ("c", int(kd.value)) if isinstance(kd, ir.Const) else ("v", kd.name),
      "out_buf_idx": split_k_out_buf,
    }
    if split_k_out_mask:
      sk_dict["out_buf_mask"] = split_k_out_mask
    tiled_info["split_k"] = sk_dict
  _maybe_attach_dense_gemm(
    tiled_info,
    plan,
    fold,
    init_val,
    row_idx,
    col_idx,
    mma_dtype,
    allow_blas,
    em,
    scalars,
    bufs,
    a_unit,
    b_unit,
    profile,
    pure_ep=pure_ep,
  )

  kfn = _verify_tiled_kernel_fn(
    plan,
    scalars,
    bufs,
    written,
    atom_kind="mma_sync",
    threads=threads,
    bm=bm,
    bn=bn,
    bk=bk,
    in_stages=pipeline_budget.in_stages,
    static_smem_bytes=static_smem_bytes,
    dynamic_smem_bytes=dynamic_smem_bytes,
    regs_per_thread=regs_per_thread,
    target=profile,
    tiled_meta=tiled_info,
    mma_atom=mma_atom,
    has_cp_async=(a_unit is not None or b_unit is not None),
  )

  em_cls = type(em)
  approx_flag = bool(getattr(em, "approx_math", False))
  cached_src: list[str] = []

  def _make_primary_source() -> str:
    if not cached_src:
      p_em = em_cls(approx_math=approx_flag) if approx_flag else em_cls()
      p_kp = _generate_matrix_unit_kernel(
        loop,
        plan,
        free,
        "cuda",
        p_em,
        prelude,
        row_idx,
        col_idx,
        fold,
        init_val,
        max_buffers=max_buffers,
        wmma_cfg=primary_cfg,
        max_shared_mem_bytes=max_shared_mem_bytes,
        mma_dtype=mma_dtype,
        allow_blas=allow_blas,
        profile=profile,
      )
      cached_src.append(p_kp.source)
    return cached_src[0]

  lazy_extra: dict = {"tiled": tiled_info, "kernel_fn": kfn}
  if tma_plan is not None and tma_plan[2] and profile is not None and profile.supports_arch_accelerated():
    lazy_extra["arch_accelerated"] = True
  return KernelPlan(
    loop=loop,
    source=None,
    source_fn=_make_primary_source,
    scalars=scalars,
    bufs=bufs,
    errors=[],
    written={v.uid for v in bufs if v.uid in written},
    extra=lazy_extra,
  )


def generate_tiled_gpu_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  target: str,
  em: CFamilyEmitter,
  prelude: str,
  max_buffers: int | None = None,
  profile: TargetProfile | None = None,
  allow_blas: bool = True,
  warp_specialized: bool | None = False,
  allow_modern_mma: bool | None = None,
  persistent_tiles: bool | None = None,
  allow_2sm: bool | None = None,
) -> KernelPlan | None:
  """Generate a statically verified block-tiled GPU kernel (CUDA or Metal) for ``loop.shared_tile``."""
  plan = loop.shared_tile
  if plan is None:
    return None

  if plan.row_fold is None and profile is not None and (profile.matrix_unit is not None or profile.matrix_units):
    mu = profile.matrix_unit
    mm = match_matrix_unit_plan(plan)
    if mm is not None:
      row_idx, col_idx, fold, init_val = mm
      if target == "metal" and mu is not None and mu.kind == "simdgroup_matrix":
        return _generate_matrix_unit_kernel(
          loop,
          plan,
          free,
          target,
          em,
          prelude,
          row_idx,
          col_idx,
          fold,
          init_val,
          max_buffers=max_buffers,
          profile=profile,
        )
      cc = profile.compute_capability
      has_wmma = mu is not None and mu.kind == "wmma" and (cc == (0, 0) or cc >= (8, 0))
      has_modern = any(u.kind in ("wgmma", "tcgen05") for u in profile.matrix_units) and cc >= (9, 0)
      if target == "cuda" and (has_wmma or has_modern):
        mma_dtype = match_matrix_unit_precision(plan, row_idx, col_idx)
        use_cuda_mu = (mma_dtype in ("float16", "bfloat16")) or bool(profile.tensor_cores)
        if use_cuda_mu:
          m_hi, n_hi, k_hi = _plan_dim_bounds(plan)
          batch_hi = 1
          for bd in plan.shape[:-2]:
            if isinstance(bd, ir.Const):
              batch_hi *= max(1, int(bd.value))
          modern_mode = cuda_modern_mma_mode(allow_modern_mma)
          modern_kind = select_cuda_matrix_unit_backend(
            profile,
            mma_dtype,
            m_hi=m_hi,
            n_hi=n_hi,
            k_hi=k_hi,
            batch_hi=batch_hi,
            allow_modern_mma=allow_modern_mma,
            workload="gemm",
          )
          modern_ws = True if warp_specialized is None else bool(warp_specialized)
          wmma_ws = bool(warp_specialized) if warp_specialized is not None else False
          if modern_kind == "tcgen05":
            kp = emit_tcgen05_cuda_kernel(
              loop,
              plan,
              free,
              type(em)() if modern_mode == "auto" else em,
              prelude,
              row_idx,
              col_idx,
              fold,
              init_val,
              profile=profile,
              mma_dtype=mma_dtype,
              max_buffers=max_buffers,
              allow_blas=allow_blas,
              warp_specialized=modern_ws,
              persistent_tiles=persistent_tiles,
              allow_2sm=allow_2sm,
            )
            if modern_mode != "auto" or kp.extra["tiled"].get("uses_tma", False):
              kp.extra["tiled"]["variants"] = [
                {
                  "bm": int(kp.extra["tiled"]["bm"]),
                  "bn": int(kp.extra["tiled"]["bn"]),
                  "bk": int(kp.extra["tiled"]["bk"]),
                  "threads": int(kp.extra["tiled"]["threads"]),
                  "dynamic_smem_bytes": int(kp.extra["tiled"].get("dynamic_smem_bytes", 0)),
                  "static_smem_bytes": int(kp.extra["tiled"].get("static_smem_bytes", 0)),
                  "regs_per_thread": int(kp.extra["tiled"].get("regs_per_thread", 0)),
                  "in_stages": int(kp.extra["tiled"].get("in_stages", 1)),
                  "arch_accelerated": True,
                  "source": kp.source,
                  "compiled": None,
                }
              ]
              return kp
          if modern_kind == "wgmma":
            kp = emit_wgmma_cuda_kernel(
              loop,
              plan,
              free,
              type(em)() if modern_mode == "auto" else em,
              prelude,
              row_idx,
              col_idx,
              fold,
              init_val,
              profile=profile,
              mma_dtype=mma_dtype,
              max_buffers=max_buffers,
              allow_blas=allow_blas,
              warp_specialized=modern_ws,
            )
            if modern_mode != "auto" or kp.extra["tiled"].get("uses_tma", False):
              kp.extra["tiled"]["variants"] = [
                {
                  "bm": int(kp.extra["tiled"]["bm"]),
                  "bn": int(kp.extra["tiled"]["bn"]),
                  "bk": int(kp.extra["tiled"]["bk"]),
                  "threads": int(kp.extra["tiled"]["threads"]),
                  "dynamic_smem_bytes": int(kp.extra["tiled"].get("dynamic_smem_bytes", 0)),
                  "static_smem_bytes": int(kp.extra["tiled"].get("static_smem_bytes", 0)),
                  "regs_per_thread": int(kp.extra["tiled"].get("regs_per_thread", 0)),
                  "in_stages": int(kp.extra["tiled"].get("in_stages", 1)),
                  "arch_accelerated": True,
                  "source": kp.source,
                  "compiled": None,
                }
              ]
              return kp
          if not has_wmma:
            return _generate_shared_tile_kernel(
              loop,
              plan,
              free,
              target,
              em,
              prelude,
              max_buffers=max_buffers,
              profile=profile,
              warp_specialized=wmma_ws,
            )
          eff_smem = profile.effective_shared_mem_bytes(optin=True) if profile is not None else 0
          max_smem = int(eff_smem) if eff_smem > 0 else STATIC_CUDA_SHARED_LIMIT
          primary_cfg = _choose_cuda_wmma_config(plan, mma_dtype=mma_dtype)
          if not wmma_ws and _can_defer_cuda_wmma_source(plan, row_idx, col_idx):
            kp = _build_lazy_cuda_wmma_plan(
              loop,
              plan,
              free,
              em,
              prelude,
              row_idx,
              col_idx,
              fold,
              init_val,
              max_buffers=max_buffers,
              primary_cfg=primary_cfg,
              max_shared_mem_bytes=max_smem,
              mma_dtype=mma_dtype,
              allow_blas=allow_blas,
              profile=profile,
            )
            primary_var: dict = {
              "bm": int(kp.extra["tiled"]["bm"]),
              "bn": int(kp.extra["tiled"]["bn"]),
              "bk": int(kp.extra["tiled"]["bk"]),
              "threads": int(kp.extra["tiled"]["threads"]),
              "dynamic_smem_bytes": int(kp.extra["tiled"].get("dynamic_smem_bytes", 0)),
              "static_smem_bytes": int(kp.extra["tiled"].get("static_smem_bytes", 0)),
              "regs_per_thread": int(kp.extra["tiled"].get("regs_per_thread", 0)),
              "in_stages": int(kp.extra["tiled"].get("in_stages", 1)),
              "source": None,
              "source_fn": kp._source_fn,
              "compiled": None,
            }
          else:
            kp = _generate_matrix_unit_kernel(
              loop,
              plan,
              free,
              target,
              em,
              prelude,
              row_idx,
              col_idx,
              fold,
              init_val,
              max_buffers=max_buffers,
              wmma_cfg=primary_cfg,
              max_shared_mem_bytes=max_smem,
              mma_dtype=mma_dtype,
              allow_blas=allow_blas,
              profile=profile,
              warp_specialized=wmma_ws,
            )
            primary_var = {
              "bm": int(kp.extra["tiled"]["bm"]),
              "bn": int(kp.extra["tiled"]["bn"]),
              "bk": int(kp.extra["tiled"]["bk"]),
              "threads": int(kp.extra["tiled"]["threads"]),
              "dynamic_smem_bytes": int(kp.extra["tiled"].get("dynamic_smem_bytes", 0)),
              "static_smem_bytes": int(kp.extra["tiled"].get("static_smem_bytes", 0)),
              "regs_per_thread": int(kp.extra["tiled"].get("regs_per_thread", 0)),
              "in_stages": int(kp.extra["tiled"].get("in_stages", 1)),
              "source": kp.source,
              "compiled": None,
            }
          variants: list[dict] = [primary_var]
          primary_has_ws_tma = bool(kp.extra["tiled"].get("uses_tma") or kp.extra["tiled"].get("launch_cluster"))
          if not primary_has_ws_tma:
            for vcfg in _select_cuda_wmma_variants(
              plan, primary_cfg, mma_dtype=mma_dtype, max_shared_mem_bytes=max_smem
            )[1:]:
              vbm, vbn, vbk, vthr, vsmem, vstatic, vregs, vbudget = _cuda_wmma_variant_meta(
                plan, row_idx, col_idx, vcfg, mma_dtype=mma_dtype, max_shared_mem_bytes=max_smem, profile=profile
              )

              def _make_variant_source(_vcfg=vcfg):
                v_em = type(em)()
                v_kp = _generate_matrix_unit_kernel(
                  loop,
                  plan,
                  free,
                  target,
                  v_em,
                  prelude,
                  row_idx,
                  col_idx,
                  fold,
                  init_val,
                  max_buffers=max_buffers,
                  wmma_cfg=_vcfg,
                  max_shared_mem_bytes=max_smem,
                  mma_dtype=mma_dtype,
                  allow_blas=allow_blas,
                  profile=profile,
                )
                return v_kp.source

              variants.append(
                {
                  "bm": int(vbm),
                  "bn": int(vbn),
                  "bk": int(vbk),
                  "threads": int(vthr),
                  "dynamic_smem_bytes": int(vsmem),
                  "static_smem_bytes": int(vstatic),
                  "regs_per_thread": int(vregs),
                  "in_stages": int(vbudget.in_stages),
                  "source": None,
                  "source_fn": _make_variant_source,
                  "compiled": None,
                }
              )
          kp.extra["tiled"]["variants"] = variants
          return kp

  return _generate_shared_tile_kernel(
    loop,
    plan,
    free,
    target,
    em,
    prelude,
    max_buffers=max_buffers,
    profile=profile,
    warp_specialized=bool(warp_specialized) if warp_specialized is not None else False,
  )


__all__ = [
  "BK",
  "BLOCK_THREADS",
  "DEFAULT_SHARED_BUDGET",
  "EpilogueStrategy",
  "MATRIX_UNIT_THREADS",
  "NTX",
  "NTY",
  "PAD",
  "SMEM_DESC_SWIZZLE_32B",
  "SMEM_DESC_SWIZZLE_64B",
  "SMEM_DESC_SWIZZLE_128B",
  "SMEM_DESC_SWIZZLE_128B_32B",
  "SMEM_DESC_SWIZZLE_MAP",
  "SMEM_DESC_SWIZZLE_NONE",
  "TCGEN05_ACC_F32",
  "TCGEN05_DTYPE_BF16",
  "TCGEN05_DTYPE_F16",
  "TCGEN05_DTYPE_TF32",
  "Tcgen05Config",
  "WgmmaConfig",
  "WgmmaSmemDesc",
  "choose_epilogue_strategy",
  "choose_tcgen05_config",
  "choose_tile_config",
  "choose_wgmma_config",
  "cuda_modern_mma_mode",
  "emit_tcgen05_cuda_kernel",
  "emit_tcgen05_monoidal_qk_pv_helpers",
  "emit_wgmma_cuda_kernel",
  "emit_wgmma_monoidal_qk_pv_helpers",
  "emit_wgmma_smem_desc_helper",
  "encode_smem_matrix_desc",
  "encode_tcgen05_inst_desc",
  "generate_tiled_gpu_kernel",
  "match_matrix_unit_plan",
  "modern_mma_enabled",
  "select_cuda_matrix_unit_backend",
  "select_modern_mma_kind",
  "smem_desc_swizzle_for_tile",
  "tiled_num_blocks",
]
