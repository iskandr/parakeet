"""Shared GPU block-tiled kernel generator (CUDA ``__shared__`` & Metal ``threadgroup``).

Given a :class:`~parakeet.syntax.ir.SharedTilePlan` attached to a lowered
:class:`~parakeet.syntax.ir.ParLoop`, this module analytically sizes the
threadblock and register micro-tile ``(BM, BN, BK, TM, TN)`` from the target
SRAM/register budget and generates a bank-conflict-free, coalesced,
register-blocked GPU kernel supporting:

* arbitrary batch rank ``(B..., M, N)`` via a 1D block grid,
* arbitrary number of staged row/col/k prologue expressions (``a @ b``,
  ``sin(a) @ cos(b)``, ``allpairs``, multi-input contractions),
* arbitrary folds (seeded or unseeded, associative or custom ``combine``,
  multiple folds, and arbitrary ``Carry``s), and
* arbitrary fused epilogues (``np.tanh(a @ b + c)``, ``sqrt(...) + 1.0``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ..ndtypes import BFloat16, BufType, Float16, Float32, ScalarType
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
)
from ..transforms.contraction_layout import (
  match_low_precision_stage,
  match_matrix_unit_plan,
  match_matrix_unit_precision,
)
from .cfamily import CFamilyEmitter, Unsupported, defined_vars, expr_types, used_vars
from .cuda_rt import MAX_TMA_OPS
from .device import KernelPlan
from .gpu_layout import StageLayout, StoreAtom, SwizzleSpec, select_load_atom, select_mma_atom, select_store_atom
from .gpu_pipeline import (
  RingBufferPlan,
  emit_ring_buffer_decls,
  emit_ring_buffer_loop,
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

BLOCK_THREADS = 256  # 16 x 16 threads per block / threadgroup for general SIMT tiled kernels
MATRIX_UNIT_THREADS = 128  # 4 warps / SIMD-groups (2 x 2) for simdgroup_matrix & wmma kernels
NTX = 16
NTY = 16
PAD = BK + 1  # +1 padding eliminates shared-memory bank conflicts (gcd(17, 32) = 1)


def _stage_prefers_dim0_fast(st: ir.TileStage) -> bool:
  """Return True when a 2D ``TileStage(index=(d0, d1))`` loads memory with unit
  stride along ``d0`` rather than ``d1`` (e.g., an un-transposed C-contiguous
  ``B[k, j]`` where ``d0 = j, d1 = k``).  Mapping adjacent GPU threads along the
  unit-stride axis ensures 100% warp-coalesced HBM loads with zero transpose copy."""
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
  ``pre_check`` that references loop index variables (making persistent early
  returns unsafe across CTA barriers)."""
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
  # Collect any uniform pre-checks' types as well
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

  # General combine block and/or multi-carry fold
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
  # Partial sums must all choose the same destination. Inspect aliases too.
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
  linear ``out[idx] = fold.result`` store into a float32 buffer (eligible for
  Split-K WMMA accumulation via ``atomicAdd``)."""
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
  distinct output buffers (e.g. horizontally-fused ``dW_q, dW_k, dW_v``), eligible
  for multi-output atomic Split-K."""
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
  if not _check_branch([root_if]):
    return None
  if len(out_uids) < 2:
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


def _choose_cuda_wmma_config(
  plan: ir.SharedTilePlan, *, mma_dtype: str = "float32"
) -> tuple[int, int, int, int, int, int, int, int]:
  """Select a shape-adapted CUDA WMMA block/warp/register tile configuration
  ``(bm, bn, bk, wm, wn, r_m, r_n, threads)`` whose pipelined shared memory
  fits comfortably inside target SMEM."""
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
  is_half = mma_dtype in ("float16", "bfloat16")
  # Half/BF16 elements are 2 bytes: BK=64 has the exact same SMEM footprint as TF32 BK=32,
  # while small-K contractions (K <= 64) prefer BK=32 to avoid zero-padding half the tile.
  large_bk = 32 if (not is_half or (k_hi is not None and k_hi <= 64)) else 64
  if (m_hi is not None and m_hi <= 64) or (n_hi is not None and n_hi <= 64):
    # 64x64x32 3-stage XOR-swizzled: 4 warps (2x2), 2x2 logical 16x16/warp
    return 64, 64, 32, 2, 2, 2, 2, 128
  if n_hi is not None and n_hi <= 127:
    # 128x64 3-stage XOR-swizzled: 4 warps (2x2), 4x2 logical 16x16/warp
    return 128, 64, large_bk, 2, 2, 4, 2, 128
  if m_hi is not None and m_hi <= 127:
    # 64x128 3-stage XOR-swizzled: 4 warps (2x2), 2x4 logical 16x16/warp
    return 64, 128, large_bk, 2, 2, 2, 4, 128
  # SM-occupancy guard for large GPUs (e.g. A100 has 108 SMs): avoid leaving
  # >40% of SMs idle when 128x128 produces fewer than 96 blocks (e.g. 4096x256 -> 64 blocks).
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
  # Default / large / dynamic: 128x128 3-stage XOR-swizzled: 8 warps (4x2), 2x4 logical 16x16/warp
  return 128, 128, large_bk, 4, 2, 2, 4, 256


def _extract_unit_stride_load(
  st: ir.TileStage,
  fast_var: ir.Var,
  *,
  expected_elt: ScalarType | None = None,
) -> tuple[ir.Var, list[ir.Stmt], ir.Expr] | None:
  """If ``st`` is a pure global load of ``expected_elt`` (defaulting to
  ``st.buf.type.elt``) whose index has exact coefficient +1 along ``fast_var``
  (enabling ``cp.async`` DMA), return ``(buf, index_prep_stmts, raw_index_expr)``;
  else ``None``."""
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
  # Collect only the index-preparation assigns needed by raw_idx.
  needed_uids: set[int] = set()

  def _visit_idx(e: ir.Expr) -> None:
    for x in ir.walk_expr(e):
      if isinstance(x, ir.Var) and x.uid in local_defs and x.uid not in needed_uids:
        needed_uids.add(x.uid)
        _visit_idx(local_defs[x.uid])

  _visit_idx(raw_idx)
  prep_stmts = [s for s in assign_order if s.var.uid in needed_uids]
  # Reject any other Load or RtCall inside the index preparation or index expression.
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
  """Return the bank-conflict-free XOR-swizzled column index expression.

  Accepts either a :class:`~parakeet.backends.gpu_layout.SwizzleSpec` or a
  legacy integer mode code (``0``, ``1``, ``32``, ``64``, ``128``, ``644``,
  ``322``, ``324``).
  """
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
  using 128-bit ``cp.async.cg`` DMA when ``unit_load`` is contiguous.

  Supports both 32-bit TF32 (4 elements / 16-byte chunk) and native 16-bit
  ``float16``/``bfloat16`` (8 elements / 16-byte chunk) with 0-way bank-conflict
  XOR swizzling and clean elementwise fallback for fused prologue expressions."""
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
  # For 16-bit elements, stage_align4 only guarantees 8-byte alignment, so always use
  # the cheap runtime 16-byte pointer check unless explicitly proven 16-byte aligned.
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

  # A contiguous vector can span two logical operands when widths are not
  # multiples of four. Only that vector (and unaligned or outer tails) needs
  # scalar loads. Selecting addresses permits the async path on every other tile.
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
  (128, 128, 32, 4, 2, 2, 4, 256),  # 96 KiB dyn SMEM (3-stage BK=32): large GEMMs
  (128, 64, 32, 2, 2, 4, 2, 128),  # 72 KiB dyn SMEM (3-stage BK=32, 2 blk/SM): tall-skinny M >> N
  (64, 128, 32, 2, 2, 2, 4, 128),  # 72 KiB dyn SMEM (3-stage BK=32, 2 blk/SM): short-wide N >> M
  (64, 64, 32, 2, 2, 2, 2, 128),  # 48 KiB dyn SMEM (3-stage BK=32, 3 blk/SM): medium GEMMs & dW
  (32, 64, 32, 2, 2, 1, 2, 128),  # 36 KiB dyn SMEM (3-stage BK=32, 4 blk/SM): small GEMMs
)

_CUDA_WMMA_HALF_VARIANTS: tuple[tuple[int, int, int, int, int, int, int, int], ...] = (
  (128, 128, 64, 4, 2, 2, 4, 256),  # 96 KiB dyn SMEM (3-stage BK=64): large fp16/bf16 GEMMs
  (128, 64, 64, 2, 2, 4, 2, 128),  # 72 KiB dyn SMEM (3-stage BK=64): tall-skinny M >> N
  (64, 128, 64, 2, 2, 2, 4, 128),  # 72 KiB dyn SMEM (3-stage BK=64): short-wide N >> M
  (64, 64, 32, 2, 2, 2, 2, 128),  # 24 KiB static SMEM (3-stage BK=32): medium fp16/bf16 GEMMs
  (32, 64, 32, 2, 2, 1, 2, 128),  # 18 KiB static SMEM (3-stage BK=32): small fp16/bf16 GEMMs
)


def _select_cuda_wmma_variants(
  plan: ir.SharedTilePlan,
  primary: tuple[int, int, int, int, int, int, int, int],
  *,
  mma_dtype: str = "float32",
  max_shared_mem_bytes: int = 96 * 1024,
) -> list[tuple[int, int, int, int, int, int, int, int]]:
  """Return the compact family of CUDA WMMA tile configs to attach for runtime
  SM wave-efficiency selection in ``parakeet_cu_dispatch``, with ``primary`` first."""
  m_hi = int(plan.shape[-2].value) if isinstance(plan.shape[-2], ir.Const) else None
  n_hi = int(plan.shape[-1].value) if isinstance(plan.shape[-1], ir.Const) else None
  if plan.dim_hints is not None:
    mh, nh, _kh = plan.dim_hints
    if m_hi is None and mh.hi is not None:
      m_hi = mh.hi
    if n_hi is None and nh.hi is not None:
      n_hi = nh.hi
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
  """Collect single-assignment local definitions from straight-line ``ir.Assign``
  prefix statements and return ``(local_defs, reassigned_uids)``.

  A variable is marked in ``reassigned_uids`` (and removed from ``local_defs``)
  if it is assigned more than once, overwrites a reserved variable, or is
  assigned after being read in an earlier statement.
  """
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
  """Return True if ``expr`` is pure, safe to hoist/reuse across ``var`` and
  ``var + 1``, and has exact additive coefficient +1 in ``var`` (so
  ``expr(var + 1) == expr(var) + 1``).

  Enforces the full safety invariants of ``_collect_idx``:
  * Rejects any ``ir.Load`` or ``ir.RtCall`` reachable from ``expr``.
  * Rejects any reference to ``forbidden_uids`` (e.g. ``fold.result``) or any
    locally reassigned variable when ``prefix_stmts`` is supplied.
  * Rejects cyclic local definitions and narrowing / non-lossless ``ir.Cast``.
  """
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
  """Holistic cost-gated selector for CUDA matrix-unit epilogue writeout.

  Selects between:
  * ``"smem_tma_pipelined"`` — SM90/SM100 double-buffered (``EPI_STAGES=2``)
    ``stmatrix.x4`` + ``fence.proxy.async.shared`` + named barrier + TMA bulk
    store pipeline reusing dead A/B SMEM with zero extra SMEM footprint.
  * ``"smem_vec128"`` — SM80+ swizzled SMEM staging in dead A/B SMEM followed
    by cooperative 128-bit ``uint4`` (``st.global.v4``) coalesced stores (8
    ``float16``/``bfloat16`` elements per instruction) with runtime alignment
    and tail-bounds fallback.
  * ``"paired_vec32"`` — direct register-to-global 32-bit paired ``unsigned int``
    stores for tiny tiles, pre-SM80 targets, or SMEM-constrained tiles where
    staging + barrier overhead does not pay off.
  * ``"vec2_f32"`` — direct 64-bit ``float2`` register stores for full
    ``float32`` tiles (already 100% cache-line coalesced without SMEM bounce).
  * ``"scalar"`` — general scalar fallback (Split-K atomics, non-unit-stride
    outputs, piecewise ``If`` trees, or unsupported output element types).
  """
  dt = _normalize_epilogue_dtype(out_dtype)
  if not has_straight_line_store or not unit_stride_n or not vec2_contiguous:
    return EpilogueStrategy(mode="scalar")

  if dt == "float32":
    if ep_full and (pure_f32_store or not split_k_enabled):
      return EpilogueStrategy(
        mode="vec2_f32",
        store_atom=select_store_atom("st_global_v2", elem_bytes=4),
      )
    return EpilogueStrategy(mode="scalar")

  if dt not in ("float16", "bfloat16"):
    return EpilogueStrategy(mode="scalar")

  if split_k_enabled:
    return EpilogueStrategy(mode="scalar")

  eff_cc = profile.compute_capability if (profile is not None and profile.compute_capability != (0, 0)) else (8, 0)
  eff_warp_n = warp_n if warp_n is not None else (bn // 2 if bn >= 32 else bn)
  paired_atom = select_store_atom("st_global_v2", elem_bytes=2)

  # Pre-Ampere (< sm_80) or tiny tiles: barrier + SMEM staging does not pay off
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

  # SM90/SM100 double-buffered EPI_STAGES=2 stmatrix.x4 + TMA bulk-store pipeline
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

  # SM80+ swizzled SMEM staging + cooperative 128-bit uint4 (st.global.v4) stores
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
  """Match any straight-line ``Assign`` prefix + final non-atomic ``Store``
  into a ``float16``/``bfloat16`` buffer with unit stride along ``j_var`` and
  no read alias of the destination buffer.

  Returns ``(prefix_stmts, val_prep_stmts, idx_prep_stmts, store_stmt)``
  supporting arbitrary user-defined fused epilogue payloads (``gelu``,
  ``tanh``, bias/residual adds, casts, ``select``, etc.) without operator
  allowlists.
  """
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
  """Emit the exact stored element expression matching ``CFamilyEmitter.store``."""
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
  """Emit ``ldmatrix.sync.aligned.m8n8.x4{.trans}.shared.b16`` on ``sm_80+``
  with an exact lane-for-lane warp-exchange fallback for CPU simulation / pre-Ampere."""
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
  """Emit ``stmatrix.sync.aligned.m8n8.x4{.trans}.shared::cta.b16`` on ``sm_90+``
  via :c:func:`parakeet_stmatrix_m8n8_x4` with an exact lane-for-lane
  warp-exchange fallback on ``< sm_90`` and ``PARAKEET_CUDA_SIMULATE=1``
  (exact inverse of :func:`_emit_cuda_ldmatrix_x4`)."""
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
  """Emit ``mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}.{f16,bf16}.f32`` on
  ``sm_80+`` with an exact PTX-ISA lane-for-lane fallback for CPU simulation."""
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
  m_hi = int(plan.shape[-2].value) if isinstance(plan.shape[-2], ir.Const) else None
  n_hi = int(plan.shape[-1].value) if isinstance(plan.shape[-1], ir.Const) else None
  if plan.dim_hints is not None:
    mh, nh, _kh = plan.dim_hints
    if m_hi is None and mh.hi is not None:
      m_hi = mh.hi
    if n_hi is None and nh.hi is not None:
      n_hi = nh.hi
  return m_hi, n_hi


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
  """Return a CUDA :class:`TargetProfile` consistent with ``profile`` and ``max_shared_mem_bytes``."""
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
) -> tuple[
  int,
  int,
  int,
  int,
  int,
  int,
  int,
  int,
  bool,
  bool,
  int,
  int,
  int,
  int,
  int,
  int,
  int,
  int,
  PipelineBudget,
  int,
]:
  """Analytically plan tile geometry, swizzled SMEM strides, and circular-buffer
  stage budget for a CUDA WMMA/MMA kernel variant."""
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

  def _stage_geom(cur_bk: int) -> tuple[int, int, int, int, int, int, int, int, int]:
    a_s, a_f = (cur_bk, bm) if a_col_major else (bm, cur_bk)
    b_s, b_f = (bn, cur_bk) if b_col_major else (cur_bk, bn)
    a_sw, a_st = _pick_cuda_wmma_swiz(a_f, is_half_mma)
    b_sw, b_st = _pick_cuda_wmma_swiz(b_f, is_half_mma)
    a_sz = a_s * a_st
    b_sz = b_s * b_st
    return a_s, a_f, b_s, b_f, a_sw, a_st, b_sw, b_st, (a_sz + b_sz) * elem_bytes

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
  """Derive ``(ClusterPlan, WarpRolePlan, uses_tma)`` for SM90+/SM100+ TMA targets.

  Returns ``None`` on pre-Hopper / Metal / CPU targets so SM80 behavior is
  untouched. When ``profile.async_copy_kind == "tma"``, validates every stage
  via :func:`stage_supports_tma`; if any stage carries a fused prologue,
  returns ``(ClusterPlan(1, 1), uniform_roles, False)`` for clean fallback.
  """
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
  """Analyze ``plan``'s epilogue IR and invoke :func:`choose_epilogue_strategy`."""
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
    out_dtype = lowp_ep[3].buf.type.elt.name
    has_sl = True
    unit_n = True
    pure_f32 = False
  elif can_vec2_f32:
    out_dtype = "float32"
    has_sl = True
    unit_n = True
    pure_f32 = True
  elif fused_vec2_f32 is not None:
    out_dtype = "float32"
    has_sl = True
    unit_n = True
    pure_f32 = False
  else:
    non_cmt_all = [s for s in epilogue_stmts if not isinstance(s, ir.Comment)]
    last_st = non_cmt_all[-1] if (non_cmt_all and isinstance(non_cmt_all[-1], ir.Store)) else None
    out_dtype = last_st.buf.type.elt.name if last_st is not None else "float32"
    has_sl = False
    unit_n = False
    pure_f32 = False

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
  """Emit coalesced ``float16``/``bfloat16`` epilogue writeout according to
  ``epi_strat`` (``"smem_vec128"``, ``"smem_tma_pipelined"``, or ``"paired_vec32"``)."""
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

  # SMEM-staged coalesced writeout ("smem_vec128" or "smem_tma_pipelined")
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
      p_fl = "        "
      i_fl = 4
    else:
      conds = []
      if not m_div_bm:
        conds.append(f"{i_var.name} < parakeet_M")
      if not n_div_bn:
        conds.append(f"{j_var.name} < parakeet_N")
      lines.append(f"        if ({' && '.join(conds)}) {{")
      p_fl = "          "
      i_fl = 5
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

  # SM80+ "smem_vec128": swizzled SMEM staging + cooperative 128-bit uint4 (st.global.v4) stores
  chunks_per_row = epi_n // 8
  chunks_shift = chunks_per_row.bit_length() - 1
  total_chunks = bm * chunks_per_row
  if n_subtiles > 1:
    lines.append("    #pragma unroll")
    lines.append(f"    for (int parakeet_sub = 0; parakeet_sub < {n_subtiles}; ++parakeet_sub) {{")
    lines.append("      if (parakeet_sub > 0) __syncthreads();")
    lines.append(f"      const {idx_t} parakeet_sub_n0 = ({idx_t})parakeet_sub * {epi_n}LL;")
    pad_s = "      "
    sub_e = "parakeet_sub_n0"
    j_sub_prefix = "parakeet_sub_n0 + "
  else:
    pad_s = "    "
    sub_e = None
    j_sub_prefix = ""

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
  """Generate a hardware matrix-unit block-tiled kernel:

  * ``target == "metal"``: Apple Silicon ``simdgroup_matrix<float, 8, 8>`` (full
    IEEE FP32, 128 threads = 4 SIMD-groups, ``64x64x16`` block, 10 KiB SRAM).
  * ``target == "cuda"``:
    - ``mma_dtype in ("float16", "bfloat16")``: NVIDIA Ampere+/Ada native
      ``mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}.{f16,bf16}.f32`` with
      ``ldmatrix.sync.aligned.m8n8.x4{.trans}.shared.b16``, 0-way bank-conflict
      XOR-swizzled 16-bit SMEM, and analytic multi-stage circular-buffer
      ``cp.async.cg`` / ``mbarrier`` pipelining (exact IEEE half/bf16 multiply +
      f32 accumulate).
    - ``mma_dtype == "float32"``: NVIDIA Ampere+/Ada ``mma.sync.aligned.m16n8k8``
      TF32 Tensor Cores with analytic multi-stage circular-buffer dynamic SMEM
      pipelining and 0-way bank-conflict XOR-swizzled SMEM.

  All paths support arbitrary batch rank, arbitrary fused prologue stages
  (``relu(a16) @ b16``, ``sin(a) @ cos(b)``), non-multiple-of-tile tail bounds,
  all four NN/NT/TN/TT orientations, and arbitrary fused epilogues
  (``np.tanh(a @ b + c)``, ``gelu(a @ b)``) with zero extra shared memory.
  """
  is_cuda = target == "cuda"
  is_half_mma = is_cuda and mma_dtype in ("float16", "bfloat16")
  mma_atom = select_mma_atom("wmma" if is_cuda else "simdgroup_matrix", mma_dtype if is_cuda else "float32")
  st_row = plan.stages[row_idx]
  st_col = plan.stages[col_idx]
  row_d0_fast = _stage_prefers_dim0_fast(st_row)
  col_d0_fast = _stage_prefers_dim0_fast(st_col)
  dynamic_smem_bytes = 0
  dead_smem_bytes = 0
  n_stages = 1
  a_swiz_mode = 0
  b_swiz_mode = 0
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
    a_size = a_slow * a_stride
    b_size = b_slow * b_stride
    elem_bytes = 2 if is_half_mma else 4
    dead_smem_bytes = n_stages * (a_size + b_size) * elem_bytes
    warp_m = bm // wm
    warp_n = bn // wn
    expected_elt = Float16 if mma_dtype == "float16" else (BFloat16 if mma_dtype == "bfloat16" else Float32)
    a_unit = _extract_unit_stride_load(
      st_row, st_row.index[0] if a_col_major else st_row.index[1], expected_elt=expected_elt
    )
    b_unit = _extract_unit_stride_load(
      st_col, st_col.index[1] if b_col_major else st_col.index[0], expected_elt=expected_elt
    )
    elem_bytes = 2 if is_half_mma else 4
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
      [
        (st_row, a_unit, a_fast, a_slow, elem_bytes),
        (st_col, b_unit, b_fast, b_slow, elem_bytes),
      ],
    )
  else:
    bm, bn, bk = 64, 64, 16
    wm, wn, r_m, r_n, threads = 2, 2, 4, 4, MATRIX_UNIT_THREADS
    a_col_major = False
    b_col_major = True
    a_stage = StageLayout.for_operand(bm, bk, 4, col_major=False, copy_kind="elementwise", use_swizzle=False)
    b_stage = StageLayout.for_operand(bn, bk, 4, col_major=True, copy_kind="elementwise", use_swizzle=False)
    a_stride = a_stage.stride
    b_stride = b_stage.stride
    a_size = a_stage.stage_elts
    b_size = b_stage.stage_elts
    warp_m = 32
    warp_n = 32
    a_unit = None
    b_unit = None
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
        a_swiz_mode = 0
        a_stride = a_fast
        a_size = a_slow * a_stride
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
        b_swiz_mode = 0
        b_stride = b_fast
        b_size = b_slow * b_stride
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

  # Block / warp / SIMD-group coordinates (wm x wn warps, wn == 2)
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

  pure_ep = _match_pure_store_epilogue(plan, fold) if (is_cuda and init_val == 0.0) else None
  piecewise_ep = (
    _match_piecewise_pure_store_epilogue(plan, fold) if (is_cuda and init_val == 0.0 and pure_ep is None) else None
  )
  split_k_out_buf = -1
  split_k_out_mask = 0
  if pure_ep is not None:
    out_uid = pure_ep[1].buf.uid
    for b_i, bv in enumerate(bufs):
      if bv.uid == out_uid:
        split_k_out_buf = b_i
        break
  elif piecewise_ep is not None:
    split_k_out_mask = _split_k_output_mask(bufs, piecewise_ep[2])
    if split_k_out_mask:
      split_k_out_buf = -2
  split_k_enabled = split_k_out_buf >= 0 or split_k_out_buf == -2

  # Shape dimensions & uniform grid metadata (supports arbitrary batch rank >= 0 and Split-K on CUDA)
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
    batch_dims = plan.shape[:-2]
    batch_vars = plan.index[:-2]
    lines.append(f"  const {idx_t} parakeet_mn_tiles = parakeet_nb_m * parakeet_nb_n;")
    bprod_terms = [f"({idx_t})({em.expr(bd)})" for bd in batch_dims]
    bprod_expr = " * ".join(bprod_terms)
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
          d_expr = em.expr(batch_dims[b_idx])
          bv = batch_vars[b_idx]
          lines.append(f"  const {idx_t} {bv.name} = parakeet_bflat % ({idx_t})({d_expr});")
          lines.append(f"  parakeet_bflat = parakeet_bflat / ({idx_t})({d_expr});")
        lines.append(f"  const {idx_t} {batch_vars[0].name} = parakeet_bflat;")
    elif len(plan.shape) > 2:
      lines.append(f"  {idx_t} parakeet_bflat = {blk_expr} / parakeet_mn_tiles;")
      lines.append(f"  const {idx_t} parakeet_tile_in_batch = {blk_expr} - parakeet_bflat * parakeet_mn_tiles;")
      emit_c_snake_tile_coords("parakeet_tile_in_batch", "parakeet_nb_m", "parakeet_nb_n", idx_t, swizzle_group, lines)
      for b_idx in range(len(batch_dims) - 1, 0, -1):
        d_expr = em.expr(batch_dims[b_idx])
        bv = batch_vars[b_idx]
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

  # Resolve epilogue strategy before SMEM declaration so dead A/B SMEM reuse
  # and SM90+ stmatrix simulator buffers are allocated with zero extra GPU SMEM.
  epi_strat: EpilogueStrategy | None = None
  lowp_ep = None
  can_vec2_ep = False
  fused_vec2_ep: tuple[list[ir.Stmt], ir.Store] | None = None
  if is_cuda:
    (
      epi_strat,
      epilogue_stmts,
      lowp_ep,
      can_vec2_ep,
      fused_vec2_ep,
      m_div_bm,
      n_div_bn,
    ) = _resolve_cuda_epilogue_plan(
      plan, fold, pure_ep, split_k_enabled, mma_atom, bm, bn, warp_n, dead_smem_bytes, profile
    )
  else:
    epilogue_before = _collect_epilogue_before(plan.before, plan.after)
    epilogue_stmts = epilogue_before + plan.after
    m_div_bm = False
    n_div_bn = False

  # Shared / threadgroup tiles (analytic circular-buffer SMEM budget)
  use_dyn_smem = is_cuda and dynamic_smem_bytes > 0
  use_smem_epilogue = (
    is_cuda and not use_ws_tma and epi_strat is not None and epi_strat.mode in ("smem_vec128", "smem_tma_pipelined")
  )
  use_flat_smem = use_dyn_smem or use_smem_epilogue
  rb_plan: RingBufferPlan | None = None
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
  n_tiles_8 = (warp_n // mma_atom.n) if is_cuda else (r_n * 2)  # each 16x16 logical tile = two 16x8 mma.sync tiles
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

    # Shape-divisibility facts for Hielscher's interior f^k fast path
    m_div_bm = isinstance(plan.shape[-2], ir.Const) and int(plan.shape[-2].value) % bm == 0
    n_div_bn = isinstance(plan.shape[-1], ir.Const) and int(plan.shape[-1].value) % bn == 0
    k_div_bk = isinstance(plan.reduce.shape[0], ir.Const) and int(plan.reduce.shape[0].value) % bk == 0
    if plan.dim_hints is not None:
      mh, nh, kh = plan.dim_hints
      m_div_bm = m_div_bm or mh.divisible_by(bm)
      n_div_bn = n_div_bn or nh.divisible_by(bn)
      k_div_bk = k_div_bk or kh.divisible_by(bk)
    a_slow_full = k_div_bk if a_col_major else m_div_bm
    a_fast_full = m_div_bm if a_col_major else k_div_bk
    b_slow_full = n_div_bn if b_col_major else k_div_bk
    b_fast_full = k_div_bk if b_col_major else n_div_bn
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
        # Each pair of adjacent 16x8 B tiles (16x16 total) loads in one ldmatrix.x4!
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
      ws_operands = (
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
      ws_ep_before = _collect_epilogue_before(plan.before, plan.after)
      ws_ep_stmts = ws_ep_before + plan.after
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
        ws_operands,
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
    bm_shift = bm.bit_length() - 1
    bn_shift = bn.bit_length() - 1
    lines.append(f"  for ({idx_t} parakeet_k0 = 0; parakeet_k0 < parakeet_K; parakeet_k0 += {bk}) {{")
    # Cooperative load of row stage A[BM x BK] (coalesced along whichever of i/k is unit-stride)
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
    # Cooperative load of col stage B (coalesced along whichever of j/k is unit-stride)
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

  # Epilogue writeout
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
      st_idx = em.expr(store_ep.index)
      st_buf = em.data(store_ep.buf)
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
      st_buf = em.data(store_ep.buf)
      st_idx = em.expr(store_ep.index)
      st_val = _emit_store_value_expr(em, store_ep)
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
        st_idx = em.expr(store_ep.index)
        st_val = em.expr(store_ep.value)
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
        tiled_info["launch_cluster"] = ws_cluster.cluster_dim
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
      fb_tiled = fb_plan.extra["tiled"]
      tiled_info["non_cluster_fallback"] = {
        "source": fb_plan.source,
        "compiled": None,
        "threads": int(fb_tiled["threads"]),
        "dynamic_smem_bytes": int(fb_tiled.get("dynamic_smem_bytes", 0)),
        "bm": int(fb_tiled["bm"]),
        "bn": int(fb_tiled["bn"]),
        "bk": int(fb_tiled.get("bk", bk)),
        "arch_accelerated": bool(fb_plan.extra.get("arch_accelerated", False)),
      }
  if split_k_enabled and not use_ws_tma:
    kd = plan.reduce.shape[0]
    sk_dict: dict = {
      "k_dim": ("c", int(kd.value)) if isinstance(kd, ir.Const) else ("v", kd.name),
      "out_buf_idx": split_k_out_buf,
    }
    if split_k_out_mask:
      sk_dict["out_buf_mask"] = split_k_out_mask
    tiled_info["split_k"] = sk_dict
  if (
    allow_blas
    and is_cuda
    and mma_dtype == "float32"
    and pure_ep is not None
    and not em.errors
    and not plan.pre_checks
    and len(plan.index) <= 8
    and a_unit
    and b_unit
  ):
    from .dense_layout import matrix_layout
    from .vendor_libs import VendorCandidate, VendorLibRegistry, VendorOpKind

    preparations, output = pure_ep
    layouts = [
      matrix_layout(indices, address, assigns, scalars)
      for indices, address, assigns in (
        ((*plan.index[:-2], *st_row.index), a_unit[2], a_unit[1]),
        ((*plan.index[:-2], *st_col.index[::-1]), b_unit[2], b_unit[1]),
        (plan.index, output.index, preparations),
      )
    ]
    if all(layouts):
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
  mu_extra: dict = {"tiled": tiled_info}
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


def column_reduce_geometry(plan):
  return (32 if plan.partitions > 1 else 4), 256


def generate_column_reduce_cuda_kernel(loop, free, em, prelude):
  """Neighboring lanes own adjacent outputs. Other lanes partition the fold."""
  plan = loop.column_reduce
  red = plan.reduce
  if any(
    f.op not in ("add", "mul")
    or f.combine
    or f.carries
    or f.empty is not None
    or f.a.type.name not in ("float32", "float64", "int32", "int64")
    for f in red.folds
  ):
    from .kernel_lower_collectives import generate_column_reduce_cuda_kernel_general

    return generate_column_reduce_cuda_kernel_general(
      loop, free, em, prelude, column_reduce_geometry, _emit_decl_locals
    )
  cols, threads = column_reduce_geometry(plan)
  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  params = ["long long parakeet_total", "long long parakeet_csize", *(f"{em.ctype(v.type)} {v.name}" for v in scalars)]
  params += ["int* parakeet_flag", "long long* parakeet_info", *(f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs)]
  col = plan.column_index
  lines = [
    prelude,
    'extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {",
    "  const int tid = threadIdx.x;",
    f"  const long long {col.name} = ((long long)blockIdx.x / {plan.partitions}) * {cols} + tid % {cols};",
    f"  const bool live = {col.name} < {em.expr(plan.columns)};",
  ]
  has_checks = any(isinstance(t, ir.Check) for t in (*plan.before, *red.body))
  declared = {col.uid}
  _emit_decl_locals(em, plan.before, declared, lines, "  ")
  declared |= set(defined_vars(plan.before))
  for i, f in enumerate(red.folds):
    ct = em.ctype(f.a.type)
    lines.append(f"  {ct} acc{i} = {0 if f.op == 'add' else 1};")
    lines.append(f"  __shared__ {ct} partial{i}[{threads}];")
  if has_checks:
    lines.extend(
      (
        "  bool parakeet_col_failed = false;",
        "  __shared__ int parakeet_blk_fail;",
        "  if (tid == 0) parakeet_blk_fail = 0;",
        "  __syncthreads();",
      )
    )
  lines.append("  if (live) {")
  prev_goto = getattr(em, "_check_goto", None)
  prev_flag = getattr(em, "_check_fail_flag", None)
  if has_checks:
    em._check_goto = "parakeet_col_fail"
    em._check_fail_flag = "parakeet_col_failed"
  try:
    em.block(plan.before, lines, 2)
    if plan.partitions > 1:
      # Contiguous row chunk per partition so each CTA sweeps contiguous rows in L2.
      dims = [em.expr(size) for size in red.shape]
      count = " * ".join(f"({size})" for size in dims)
      group = threads // cols
      p_c = plan.partitions
      lines.append(f"    const long long parakeet_col_total = {count};")
      lines.append(
        f"    const long long parakeet_col_chunk = (((parakeet_col_total + {p_c - 1}) / {p_c} + {group - 1}) / {group}) * {group};"
      )
      lines.append(f"    const long long parakeet_col_base = (blockIdx.x % {p_c}) * parakeet_col_chunk;")
      lines.append(
        "    const long long parakeet_col_end = (parakeet_col_base + parakeet_col_chunk < parakeet_col_total) "
        "? (parakeet_col_base + parakeet_col_chunk) : parakeet_col_total;"
      )
      lines.append(
        f"    for (long long flat = parakeet_col_base + tid / {cols}; flat < parakeet_col_end; flat += {group}) {{"
      )
      lines.append("      long long coord = flat;")
      for axis in reversed(range(1, len(red.index))):
        # A zero dimension skips the loop. Use a nonzero divisor even in dead code.
        stride = f"(({dims[axis]}) > 0 ? ({dims[axis]}) : 1LL)"
        lines.append(f"      const long long {red.index[axis].name} = coord % {stride};")
        lines.append(f"      coord /= {stride};")
      lines.append(f"      const long long {red.index[0].name} = coord;")
      indent = 3
    else:
      for axis, (index, size) in enumerate(zip(red.index, red.shape, strict=True)):
        inner = axis == len(red.index) - 1
        begin = f"tid / {cols}" if inner else "0"
        step = threads // cols if inner else 1
        pad = "  " * (2 + axis)
        lines.append(
          f"{pad}for (long long {index.name} = {begin}; {index.name} < {em.expr(size)}; {index.name} += {step}) {{"
        )
      indent = 2 + len(red.index)
    pad = "  " * indent
    _emit_decl_locals(em, red.body, declared | {v.uid for v in red.index}, lines, pad)
    em.block(red.body, lines, indent)
    for i, f in enumerate(red.folds):
      sign = "+" if f.op == "add" else "*"
      lines.append(f"{pad}acc{i} {sign}= {em.expr(f.value)};")
    for depth in reversed(range(1, indent)):
      lines.append("  " * depth + "}")
  finally:
    if has_checks:
      em._check_goto = prev_goto
      em._check_fail_flag = prev_flag
  if has_checks:
    lines.append("parakeet_col_fail:;")
    lines.append("  if (parakeet_col_failed) parakeet_blk_fail = 1;")
  for i in range(len(red.folds)):
    lines.append(f"  partial{i}[tid] = acc{i};")
  lines.extend(
    (
      "  __syncthreads();",
      "  #pragma unroll",
      f"  for (int delta = {threads // 2}; delta >= {cols}; delta /= 2) {{",
      "    if (tid < delta) {",
    )
  )
  for i, f in enumerate(red.folds):
    sign = "+" if f.op == "add" else "*"
    lines.append(f"      partial{i}[tid] {sign}= partial{i}[tid + delta];")
  epilogue_cond = f"tid < {cols} && live && !parakeet_blk_fail" if has_checks else f"tid < {cols} && live"
  lines.extend(("    }", "    __syncthreads();", "  }", f"  if ({epilogue_cond}) {{"))
  for i, f in enumerate(red.folds):
    sign = "+" if f.op == "add" else "*"
    init = f"({em.expr(f.init)}) {sign} " if f.init is not None else ""
    lines.append(f"    const {em.ctype(f.a.type)} {f.result.name} = {init}partial{i}[tid];")
    declared.add(f.result.uid)
  _emit_decl_locals(em, plan.after, declared, lines, "    ")
  epilogue = (
    [replace(t, atomic="add") if isinstance(t, ir.Store) else t for t in plan.after]
    if plan.partitions > 1
    else plan.after
  )
  em.block(epilogue, lines, 2)
  lines.extend(("  }", "}"))
  dim = ("c", int(plan.columns.value)) if isinstance(plan.columns, ir.Const) else ("v", plan.columns.name)
  meta = {
    "bm": 1,
    "bn": cols,
    "bk": threads // cols,
    "tm": 1,
    "tn": 1,
    "threads": threads,
    "shape": [("c", plan.partitions), dim],
    "column_reduce": True,
  }
  written = {s.buf.uid for s in (*red.body, *plan.after) if isinstance(s, ir.Store)}
  return KernelPlan(loop, "\n".join(lines), scalars, bufs, em.errors, written, extra={"tiled": meta})


def hoist_warp_reduce_plan(
  plan: ir.WarpRowReducePlan,
  free_uids: set[int],
  *,
  use_recip_hoist: bool = False,
) -> tuple[
  set[int],
  list[tuple[list[ir.Assign], list[ir.Stmt], list[ir.Expr], list[list[ir.Expr]]]],
  tuple[list[ir.Assign], list[ir.Stmt]] | None,
]:
  """General warp-scope LICM + cross-stage CSE + alias/reciprocal hoisting for ``WarpRowReducePlan``.

  Hoists row-constant read-only ``Load``s, pure float/index expressions, and float32 loop-invariant
  reciprocals out of every ``k`` reduction/epilogue loop so they execute once per row instead of
  ``K / 32`` times. Shared by both CUDA C and direct PTX warp-reduce emitters.
  """
  all_written_bufs: set[int] = {
    s.buf.uid
    for st in plan.stages
    for s in ir.walk_stmts([*st.before, *st.reduce.body, *st.after])
    if isinstance(s, ir.Store)
  }
  if plan.epilogue is not None:
    all_written_bufs |= {s.buf.uid for s in ir.walk_stmts(plan.epilogue.body) if isinstance(s, ir.Store)}

  declared_uids: set[int] = {v.uid for v in plan.index}
  if plan.stages and plan.stages[0].before:
    declared_uids |= set(defined_vars(plan.stages[0].before))

  inv_cache: dict[tuple, ir.Var] = {}
  inv_seq = [0]
  _HOIST_PRIMS = frozenset(
    (
      "sqrt",
      "rsqrt",
      "div",
      "exp",
      "exp2",
      "log",
      "log2",
      "tanh",
      "pow",
      "sin",
      "cos",
      "erf",
      "mul",
      "add",
      "sub",
      "neg",
    )
  )
  _INT_DIV_PRIMS = frozenset(("div", "floordiv", "mod", "rem"))

  def _expr_key(e: ir.Expr) -> tuple | None:
    if isinstance(e, ir.Const):
      return ("c", e.type.name, e.value)
    if isinstance(e, ir.Var):
      return ("v", e.uid)
    if isinstance(e, ir.Cast):
      ak = _expr_key(e.arg)
      return ("cast", e.type.name, ak) if ak is not None else None
    if isinstance(e, ir.Load):
      ik = _expr_key(e.index)
      return ("ld", e.buf.uid, e.type.name, ik) if ik is not None else None
    if isinstance(e, ir.Prim):
      aks = tuple(_expr_key(a) for a in e.args)
      return ("p", e.op, e.type.name, aks) if all(a is not None for a in aks) else None
    return None

  def _is_float_zero_guard(cond: ir.Expr) -> bool:
    if isinstance(cond, ir.Prim) and cond.op in ("eq", "ne") and len(cond.args) == 2:
      a, b = cond.args
      if isinstance(b, ir.Const) and b.value == 0 and isinstance(a.type, ScalarType) and a.type.kind == "f":
        return True
      if isinstance(a, ir.Const) and a.value == 0 and isinstance(b.type, ScalarType) and b.type.kind == "f":
        return True
    return False

  def _expr_is_hoistable(e: ir.Expr, avail: set[int], *, guarded: bool) -> bool:
    if not isinstance(e.type, ScalarType):
      return False
    for x in ir.walk_expr(e):
      if isinstance(x, ir.Var):
        if not isinstance(x.type, BufType) and x.uid not in avail:
          return False
      elif isinstance(x, ir.Load):
        if x.buf.uid in all_written_bufs:
          return False
        if guarded:
          lk = _expr_key(x)
          if lk is None or lk not in inv_cache:
            return False
      elif isinstance(x, ir.RtCall):
        return False
      elif isinstance(x, ir.Prim) and x.op in _INT_DIV_PRIMS and isinstance(x.type, ScalarType) and x.type.kind != "f":
        if guarded:
          return False
    return True

  def _hoist_expr(
    e: ir.Expr,
    avail: set[int],
    hoisted: list[ir.Assign],
    subst: dict[int, ir.Expr],
    *,
    guarded: bool = False,
  ) -> ir.Expr:
    if isinstance(e, ir.Const):
      return e
    if isinstance(e, ir.Var):
      return subst.get(e.uid, e)
    if isinstance(e, ir.Prim) and e.op == "select" and len(e.args) == 3:
      c = _hoist_expr(e.args[0], avail, hoisted, subst, guarded=guarded)
      branch_guarded = guarded if _is_float_zero_guard(c) else True
      t = _hoist_expr(e.args[1], avail, hoisted, subst, guarded=branch_guarded)
      f = _hoist_expr(e.args[2], avail, hoisted, subst, guarded=branch_guarded)
      return (
        ir.Prim("select", (c, t, f), e.type) if (c is not e.args[0] or t is not e.args[1] or f is not e.args[2]) else e
      )
    if isinstance(e, ir.Load):
      idx_r = _hoist_expr(e.index, avail, hoisted, subst, guarded=guarded)
      e_r = ir.Load(e.buf, idx_r) if idx_r is not e.index else e
      if _expr_is_hoistable(e_r, avail, guarded=guarded):
        k = _expr_key(e_r)
        if k is not None:
          if k in inv_cache:
            return inv_cache[k]
          hv = ir.Var(f"parakeet_licm_{inv_seq[0]}", e_r.type)
          inv_seq[0] += 1
          hoisted.append(ir.Assign(hv, e_r))
          avail.add(hv.uid)
          inv_cache[k] = hv
          return hv
      return e_r
    if isinstance(e, ir.Cast):
      v_r = _hoist_expr(e.arg, avail, hoisted, subst, guarded=guarded)
      e_r = ir.Cast(v_r, e.type) if v_r is not e.arg else e
      if _expr_is_hoistable(e_r, avail, guarded=guarded):
        k = _expr_key(e_r)
        if k is not None:
          if k in inv_cache:
            return inv_cache[k]
          hv = ir.Var(f"parakeet_licm_{inv_seq[0]}", e_r.type)
          inv_seq[0] += 1
          hoisted.append(ir.Assign(hv, e_r))
          avail.add(hv.uid)
          inv_cache[k] = hv
          return hv
      return e_r
    if isinstance(e, ir.Prim):
      new_args = tuple(_hoist_expr(a, avail, hoisted, subst, guarded=guarded) for a in e.args)
      e_r = ir.Prim(e.op, new_args, e.type) if any(na is not oa for na, oa in zip(new_args, e.args)) else e
      if (
        e.op == "div"
        and e.type.name == "float32"
        and use_recip_hoist
        and not _expr_is_hoistable(new_args[0], avail, guarded=guarded)
        and _expr_is_hoistable(new_args[1], avail, guarded=guarded)
      ):
        recip_e = ir.Prim("div", (ir.Const(1.0, e.type), new_args[1]), e.type)
        rk = _expr_key(recip_e)
        if rk is not None:
          inv_v = inv_cache.get(rk)
          if inv_v is None:
            inv_v = ir.Var(f"parakeet_licm_{inv_seq[0]}", e.type)
            inv_seq[0] += 1
            hoisted.append(ir.Assign(inv_v, recip_e))
            avail.add(inv_v.uid)
            inv_cache[rk] = inv_v
          return ir.Prim("mul", (new_args[0], inv_v), e.type)
      if e.op in _HOIST_PRIMS and _expr_is_hoistable(e_r, avail, guarded=guarded):
        k = _expr_key(e_r)
        if k is not None:
          if k in inv_cache:
            return inv_cache[k]
          hv = ir.Var(f"parakeet_licm_{inv_seq[0]}", e_r.type)
          inv_seq[0] += 1
          hoisted.append(ir.Assign(hv, e_r))
          avail.add(hv.uid)
          inv_cache[k] = hv
          return hv
      return e_r
    return e

  def _hoist_stmts(stmts: list[ir.Stmt], avail: set[int]) -> tuple[list[ir.Assign], list[ir.Stmt], dict[int, ir.Expr]]:
    hoisted: list[ir.Assign] = []
    out: list[ir.Stmt] = []
    straight = all(isinstance(t, (ir.Assign, ir.Store, ir.Comment, ir.ReleaseScope)) for t in stmts)
    subst: dict[int, ir.Expr] = {}
    for st_i in stmts:
      if isinstance(st_i, ir.Assign):
        nv = _hoist_expr(st_i.value, avail, hoisted, subst, guarded=False)
        if straight and ((isinstance(nv, ir.Var) and nv.uid in avail) or isinstance(nv, ir.Const)):
          subst[st_i.var.uid] = nv
        else:
          out.append(ir.Assign(st_i.var, nv) if nv is not st_i.value else st_i)
      elif isinstance(st_i, ir.Store):
        ni = _hoist_expr(st_i.index, avail, hoisted, subst, guarded=False)
        nv = _hoist_expr(st_i.value, avail, hoisted, subst, guarded=False)
        out.append(replace(st_i, index=ni, value=nv) if (ni is not st_i.index or nv is not st_i.value) else st_i)
      else:
        out.append(st_i)
    return hoisted, out, subst

  stage_opt: list[tuple[list[ir.Assign], list[ir.Stmt], list[ir.Expr], list[list[ir.Expr]]]] = []
  for si, stage in enumerate(plan.stages):
    if si > 0 and stage.before:
      declared_uids |= set(defined_vars(stage.before))
    avail_uids = free_uids | declared_uids
    stage_hoisted, red_body_opt, subst = _hoist_stmts(stage.reduce.body, avail_uids)
    fold_vals_opt = [_hoist_expr(f.value, avail_uids, stage_hoisted, subst, guarded=False) for f in stage.reduce.folds]
    carry_vals_opt = [
      [_hoist_expr(cy.value, avail_uids, stage_hoisted, subst, guarded=False) for cy in f.carries]
      for f in stage.reduce.folds
    ]
    declared_uids |= {h.var.uid for h in stage_hoisted}
    declared_uids |= {bv.uid for bv in stage.broadcast_vars}
    stage_opt.append((stage_hoisted, red_body_opt, fold_vals_opt, carry_vals_opt))

  ep_opt: tuple[list[ir.Assign], list[ir.Stmt]] | None = None
  if plan.epilogue is not None:
    ep = plan.epilogue
    ep_body = [t for t in ep.body if not (isinstance(t, ir.ReleaseScope) and t.scope is ep.scope)]
    ep_hoisted, ep_body_opt, _ = _hoist_stmts(ep_body, free_uids | declared_uids)
    ep_opt = (ep_hoisted, ep_body_opt)

  return all_written_bufs, stage_opt, ep_opt


def generate_warp_reduce_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
) -> KernelPlan | None:
  """Generate a CUDA 1-warp-per-row coalesced row-pipeline kernel for
  ``loop.warp_reduce`` (8 warps = 256 threads/block, 100% coalesced stride-32
  reads, 5-step ``__shfl_down_sync`` reductions + ``__shfl_sync`` broadcasts
  + optional trailing coalesced row epilogue, with zero shared memory)."""
  plan = loop.warp_reduce
  if plan is None or not plan.stages:
    return None
  from .. import config

  use_recip_hoist = bool(config.tensor_cores or config.fast_math)
  if (plan.epilogue is not None and len(plan.epilogue.index) > 1) or any(
    len(st.reduce.index) > 1
    or any(isinstance(b, ir.ForRange) for b in st.reduce.body)
    or any(
      f.op not in ("add", "mul", "max", "min")
      or f.combine
      or f.carries
      or f.a.type.name not in ("float32", "float64", "int32", "int64")
      for f in st.reduce.folds
    )
    for st in plan.stages
  ):
    from .kernel_lower_collectives import generate_warp_reduce_cuda_kernel_general

    return generate_warp_reduce_cuda_kernel_general(loop, free, em, prelude, _emit_decl_locals)

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]

  for v in free:
    em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)
  for e in (*plan.shape, plan.k_dim):
    for x in ir.walk_expr(e):
      if isinstance(x.type, ScalarType):
        em.ctype(x.type)
  for st in plan.stages:
    for f in st.reduce.folds:
      em.ctype(f.a.type)

  lines: list[str] = [prelude]
  params = ["long long parakeet_total", "long long parakeet_csize"]
  params += [f"{em.ctype(v.type)} {v.name}" for v in scalars]
  params += ["int* parakeet_flag", "long long* parakeet_info"]
  params += [f"{em.ctype(v.type.elt)}* {v.name}_d" for v in bufs]
  lines.append('extern "C" __global__ void parakeet_kernel(' + ",\n    ".join(params) + ") {")
  lines.append("  const long long parakeet_blk = (long long)blockIdx.x;")
  lines.append("  const long long parakeet_tid = (long long)threadIdx.x;")
  lines.append("  const long long parakeet_wid = parakeet_tid >> 5;")
  lines.append("  const int parakeet_lane = (int)(parakeet_tid & 31LL);")

  n_div_8 = False
  k_nonempty = False
  k_unroll_iters = 0
  if plan.dim_hints is not None:
    nh, kh = plan.dim_hints
    n_div_8 = nh.divisible_by(8)
    k_nonempty = kh.lo >= 1
    if kh.exact is not None and 32 <= kh.exact <= 256 and kh.exact % 32 == 0:
      k_unroll_iters = kh.exact // 32

  lines.append(f"  const long long parakeet_N = (long long)({em.expr(plan.shape[-1])});")
  lines.append("  const long long parakeet_nb_n = (parakeet_N + 7LL) / 8LL;")
  lines.append("  const long long parakeet_blk_n = parakeet_blk % parakeet_nb_n;")
  lines.append(f"  const long long {plan.index[-1].name} = parakeet_blk_n * 8LL + parakeet_wid;")
  if not n_div_8:
    lines.append(f"  if ({plan.index[-1].name} >= parakeet_N) return;")

  if len(plan.shape) >= 2:
    lines.append("  long long parakeet_rem = parakeet_blk / parakeet_nb_n;")
    for ax in range(len(plan.shape) - 2, 0, -1):
      d_e = em.expr(plan.shape[ax])
      iv = plan.index[ax]
      lines.append(f"  const long long {iv.name} = parakeet_rem % (long long)({d_e});")
      lines.append(f"  parakeet_rem = parakeet_rem / (long long)({d_e});")
    lines.append(f"  const long long {plan.index[0].name} = parakeet_rem;")

  declared_uids: set[int] = {v.uid for v in plan.index}
  written: set[int] = set()
  free_uids: set[int] = {v.uid for v in free}
  _all_written_bufs, stage_opt, ep_opt = hoist_warp_reduce_plan(plan, free_uids, use_recip_hoist=use_recip_hoist)

  # Emit stage-0 prelude before evaluating parakeet_K: lifted reductions may define k_dim in stage[0].before.
  if plan.stages and plan.stages[0].before:
    _emit_decl_locals(em, plan.stages[0].before, declared_uids, lines, "  ")
    em.block(plan.stages[0].before, lines, 1)
    declared_uids |= set(defined_vars(plan.stages[0].before))

  lines.append(f"  const long long parakeet_K = (long long)({em.expr(plan.k_dim)});")

  # Empty-reduction check for unseeded folds (e.g. np.max on 0-length axis)
  empty_errs = [f.empty for st in plan.stages for f in st.reduce.folds if f.empty is not None]
  if empty_errs and not k_nonempty:
    eid = em.error_id(empty_errs[0])
    lines.append("  if (parakeet_K <= 0LL) {")
    lines.append(f"    if (parakeet_lane == 0) parakeet_fail(parakeet_flag, parakeet_info, {eid}, 0LL, 0LL, 0LL, 0LL);")
    lines.append("    return;")
    lines.append("  }")

  for si, stage in enumerate(plan.stages):
    red = stage.reduce
    folds = red.folds
    if si > 0 and stage.before:
      _emit_decl_locals(em, stage.before, declared_uids, lines, "  ")
      em.block(stage.before, lines, 1)
      declared_uids |= set(defined_vars(stage.before))

    # Emit k-invariant hoisted expressions for this reduction stage
    stage_hoisted, red_body_opt, fold_vals_opt, _carry_vals_opt = stage_opt[si]
    if stage_hoisted:
      _emit_decl_locals(em, stage_hoisted, declared_uids, lines, "  ")
      em.block(stage_hoisted, lines, 1)
      declared_uids |= {h.var.uid for h in stage_hoisted}

    has_unseeded = any(f.op in ("max", "min") for f in folds)
    acc_vars = [ir.Var(f"parakeet_acc_{si}_{fi}", f.a.type) for fi, f in enumerate(folds)]
    for fi, f in enumerate(folds):
      ct = em.ctype(f.a.type)
      av = acc_vars[fi]
      if f.op == "mul":
        lines.append(f"  {ct} {av.name} = ({ct})1;")
      else:
        lines.append(f"  {ct} {av.name} = ({ct})0;")
    has_name = f"parakeet_has_{si}"
    if has_unseeded:
      lines.append(f"  int {has_name} = 0;")

    # Coalesced stride-32 warp reduction loop
    k_var = red.index[0]
    if k_unroll_iters > 0:
      lines.append("  #pragma unroll")
      lines.append(f"  for (int parakeet_ki = 0; parakeet_ki < {k_unroll_iters}; ++parakeet_ki) {{")
      lines.append(f"    const long long {k_var.name} = (long long)parakeet_ki * 32LL + (long long)parakeet_lane;")
    else:
      lines.append(
        f"  for (long long {k_var.name} = (long long)parakeet_lane; {k_var.name} < parakeet_K; {k_var.name} += 32LL) {{"
      )
    _emit_decl_locals(em, red_body_opt, declared_uids | {k_var.uid}, lines, "    ")
    em.block(red_body_opt, lines, 2)
    for fi, f in enumerate(folds):
      ct = em.ctype(f.a.type)
      av = acc_vars[fi]
      ve = em.expr(fold_vals_opt[fi])
      if f.op == "add":
        lines.append(f"    {av.name} += ({ct})({ve});")
      elif f.op == "mul":
        lines.append(f"    {av.name} *= ({ct})({ve});")
      else:
        v_tmp = ir.Var(f"parakeet_val_{si}_{fi}", f.a.type)
        lines.append(f"    const {ct} {v_tmp.name} = ({ct})({ve});")
        comb = em.expr(ir.Prim(f.op, (av, v_tmp), f.a.type))
        lines.append(f"    {av.name} = {has_name} ? ({comb}) : {v_tmp.name};")
    if has_unseeded:
      lines.append(f"    {has_name} = 1;")
    lines.append("  }")
    written |= {s.buf.uid for s in ir.walk_stmts(red_body_opt) if isinstance(s, ir.Store)}

    # 5-step butterfly warp shuffle reduction (zero shared memory, zero __syncthreads!)
    lines.append("  #pragma unroll")
    lines.append("  for (int parakeet_off = 16; parakeet_off > 0; parakeet_off >>= 1) {")
    if has_unseeded:
      lines.append(f"    const int parakeet_ohas = parakeet_shfl_down({has_name}, parakeet_off);")
    for fi, f in enumerate(folds):
      ct = em.ctype(f.a.type)
      av = acc_vars[fi]
      o_tmp = ir.Var(f"parakeet_o_{si}_{fi}", f.a.type)
      lines.append(f"    const {ct} {o_tmp.name} = parakeet_shfl_down({av.name}, parakeet_off);")
      if f.op == "add":
        lines.append(f"    {av.name} += {o_tmp.name};")
      elif f.op == "mul":
        lines.append(f"    {av.name} *= {o_tmp.name};")
      else:
        comb = em.expr(ir.Prim(f.op, (av, o_tmp), f.a.type))
        lines.append(f"    if (parakeet_ohas) {av.name} = {has_name} ? ({comb}) : {o_tmp.name};")
    if has_unseeded:
      lines.append(f"    {has_name} |= parakeet_ohas;")
    lines.append("  }")

    # Declare broadcast row scalars at warp scope so all 32 lanes see them after lane 0 computes them
    bcast_uids = {bv.uid for bv in stage.broadcast_vars}
    for bv in stage.broadcast_vars:
      if bv.uid not in declared_uids:
        ct = em.ctype(bv.type)
        lines.append(f"  {ct} {bv.name} = ({ct})0;")
        declared_uids.add(bv.uid)

    # Lane 0 applies any non-identity init and runs stage.after (scalar row math + write-through stores)
    lines.append("  if (parakeet_lane == 0) {")
    fold_res_uids: set[int] = set()
    for fi, f in enumerate(folds):
      ct = em.ctype(f.a.type)
      av = acc_vars[fi]
      if f.init is not None:
        is_triv_id = isinstance(f.init, ir.Const) and (
          (f.op == "add" and f.init.value == 0) or (f.op == "mul" and f.init.value == 1)
        )
        if not is_triv_id:
          init_e = em.expr(f.init)
          if f.op == "add":
            lines.append(f"    {av.name} = ({ct})({init_e}) + {av.name};")
          elif f.op == "mul":
            lines.append(f"    {av.name} = ({ct})({init_e}) * {av.name};")
          else:
            i_tmp = ir.Var(f"parakeet_init_{si}_{fi}", f.a.type)
            lines.append(f"    const {ct} {i_tmp.name} = ({ct})({init_e});")
            comb = em.expr(ir.Prim(f.op, (i_tmp, av), f.a.type))
            lines.append(f"    {av.name} = {has_name} ? ({comb}) : {i_tmp.name};")
      if f.result.uid in bcast_uids:
        lines.append(f"    {f.result.name} = {av.name};")
      else:
        lines.append(f"    const {ct} {f.result.name} = {av.name};")
      fold_res_uids.add(f.result.uid)
    _emit_decl_locals(em, stage.after, declared_uids | fold_res_uids, lines, "    ")
    em.block(stage.after, lines, 2)
    lines.append("  }")
    for bv in stage.broadcast_vars:
      lines.append(f"  {bv.name} = parakeet_shfl_bcast({bv.name}, 0);")
    written |= {s.buf.uid for s in ir.walk_stmts(stage.after) if isinstance(s, ir.Store)}

  # Optional trailing coalesced 1-D row epilogue over parakeet_K (all 32 warp lanes!)
  if plan.epilogue is not None and ep_opt is not None:
    ep = plan.epilogue
    ep_k = ep.index[0]
    ep_hoisted, ep_body_opt = ep_opt
    if ep_hoisted:
      _emit_decl_locals(em, ep_hoisted, declared_uids, lines, "  ")
      em.block(ep_hoisted, lines, 1)
      declared_uids |= {h.var.uid for h in ep_hoisted}
    if k_unroll_iters > 0:
      lines.append("  #pragma unroll")
      lines.append(f"  for (int parakeet_ki = 0; parakeet_ki < {k_unroll_iters}; ++parakeet_ki) {{")
      lines.append(f"    const long long {ep_k.name} = (long long)parakeet_ki * 32LL + (long long)parakeet_lane;")
    else:
      lines.append(
        f"  for (long long {ep_k.name} = (long long)parakeet_lane; {ep_k.name} < parakeet_K; {ep_k.name} += 32LL) {{"
      )
    _emit_decl_locals(em, ep_body_opt, declared_uids | {ep_k.uid}, lines, "    ")
    em.block(ep_body_opt, lines, 2)
    lines.append("  }")
    written |= {s.buf.uid for s in ir.walk_stmts(ep_body_opt) if isinstance(s, ir.Store)}

  lines.append("}")

  raw_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in plan.shape]
  shape_meta = [("c", 1), raw_meta[0]] if len(raw_meta) == 1 else raw_meta
  tiled_info: dict = {
    "bm": 1,
    "bn": 8,
    "bk": 32,
    "tm": 1,
    "tn": 1,
    "threads": 256,
    "warp_reduce": True,
    "shape": shape_meta,
  }
  return KernelPlan(
    loop=loop,
    source="\n".join(lines),
    scalars=scalars,
    bufs=bufs,
    errors=em.errors,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": tiled_info},
  )


def _plan_simt_stage_layouts(
  plan: ir.SharedTilePlan,
  bm: int,
  bn: int,
  bk: int,
  *,
  is_cuda: bool,
  allow_async: bool,
) -> list[dict]:
  """Plan bank-conflict-free SMEM orientation, stride, and ``cp.async`` mode
  (16-byte ``cp.async.cg``, 4/8-byte ``cp.async.ca``, or synchronous fallback)
  for every stage of a generic SIMT ``SharedTilePlan``."""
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
      # Store naturally as [bk][dim_mn]: 100% contiguous along dim_mn, zero padding, zero bank conflicts!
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
      # Row stage [bm][stride]: all 16 threads with same parakeet_ty broadcast-read the same address,
      # and only ty = 2q vs 2q+1 differ per warp -> +16B padding keeps rows 16B-aligned with 0 bank conflicts!
      vec_elts = 16 // itemsize if itemsize > 0 and 16 % itemsize == 0 else 0
      if (
        unit_load is not None
        and vec_elts > 0
        and bk % vec_elts == 0
        and ((bk // vec_elts) & ((bk // vec_elts) - 1)) == 0
      ):
        stride = bk + vec_elts
        cp_mode = 16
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
      # Col stage [bn][bk + 1]: gcd(bk + 1, 32) == 1 eliminates all 16-lane read bank conflicts,
      # while coalesced 4B/8B cp.async.ca pipelines HBM->SMEM asynchronously without 16B stride restrictions.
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
  total = 0
  for lay in layouts:
    nb = lay["size"] * lay["itemsize"]
    total += (nb + 15) & ~15
  return total


def _simt_sh_base(lay: dict, stg_expr: str | None) -> str:
  """Return the C/CUDA array base expression for SIMT shared-memory stage ``lay``."""
  s_idx = lay["s_idx"]
  dyn_stride = lay.get("dyn_stride_elts")
  if dyn_stride is not None:
    if stg_expr is not None:
      return f"(parakeet_sh_{s_idx} + ({stg_expr}) * {dyn_stride})"
    return f"parakeet_sh_{s_idx}"
  return f"parakeet_sh_{s_idx}[{stg_expr}]" if stg_expr is not None else f"parakeet_sh_{s_idx}"


def _choose_cuda_simt_tile_config(
  plan: ir.SharedTilePlan,
  profile: TargetProfile | None,
) -> tuple[int, int, int, int, int] | None:
  """Select a shape-adapted CUDA SIMT ``SharedTilePlan`` tile config
  ``(BM, BN, BK, TM, TN)``, upgrading eligible large contractions (FP32 GEMM,
  ``sqdist``, tropical ``min_plus``, custom semirings) to ``8x8`` register
  micro-tiling (``128x128x16``) when register and 2-stage SMEM budgets fit
  (including opt-in dynamic SMEM on GPUs with >48 KiB SMEM), and falling back
  cleanly to smaller tiles whenever actual aligned/padded stage layouts exceed
  the target shared-memory limit."""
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
    m_hi = int(plan.shape[-2].value) if isinstance(plan.shape[-2], ir.Const) else None
    n_hi = int(plan.shape[-1].value) if isinstance(plan.shape[-1], ir.Const) else None
    if plan.dim_hints is not None:
      mh, nh, _kh = plan.dim_hints
      if m_hi is None and mh.hi is not None:
        m_hi = mh.hi
      if n_hi is None and nh.hi is not None:
        n_hi = nh.hi
    shape_ok = not ((m_hi is not None and m_hi < 128) or (n_hi is not None and n_hi < 128))
    if shape_ok and m_hi is not None and n_hi is not None:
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
        if blocks_128 < 32:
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
  """Emit cooperative loading of one stage in a generic SIMT ``SharedTilePlan``
  kernel, using 16-byte ``cp.async.cg`` or 4/8-byte ``cp.async.ca`` when the
  stage is a direct unit-stride load, and falling back cleanly to elementwise
  fill for fused prologue expressions or older architectures."""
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
  slow_dim = lay["slow_dim"]
  fast_dim = lay["fast_dim"]
  stride = lay["stride"]
  itemsize = lay["itemsize"]
  cp_mode = lay["cp_mode"]
  unit_load = lay["unit_load"]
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

  # Generic synchronous elementwise fill (fused prologues, non-unit-stride loads, or Metal)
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
  """Generate the generic SIMT block-tiled contraction kernel for ``plan``.

  Used uniformly by FP32 GEMM, pairwise ``sqdist``, tropical ``min_plus``, and
  arbitrary semiring/multi-fold contractions. On CUDA, selects shape-adapted
  ``8x8`` (``128x128x16``) or ``4x4``/``2x2``/``1x1`` micro-tiling with
  bank-conflict-free SMEM layouts and 2- or 3-stage ``cp.async`` software
  pipelining on ``sm_80+`` (with clean synchronous fallback on older archs,
  fused prologues, or SMEM-constrained shapes)."""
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

  # Validate all types up front (rejects float64 on Metal cleanly)
  for t in _plan_types(plan):
    em.ctype(t)
  for v in free:
    em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)

  idx_t = "long long" if is_cuda else "long"
  sh_qual = "__shared__" if is_cuda else "threadgroup"
  barrier = "__syncthreads();" if is_cuda else "threadgroup_barrier(mem_flags::mem_threadgroup);"
  fail_zero = "0LL" if is_cuda else "0L"

  # Plan SMEM orientation, padding, and analytic multi-stage circular-buffer pipelining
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
    target_ctas = 2 if (tm * tn >= 64) else 3
    simt_budget = choose_pipeline_budget(
      eff_prof,
      stage_bytes,
      meta_bytes=mbar_meta,
      k_tiles_hint=k_tiles_hint,
      target_ctas_per_sm=target_ctas,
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

  simt_stage_checks: list[tuple[ir.TileStage, tuple[ir.Var, list[ir.Stmt], ir.Expr] | None, int, int, int]] = []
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
      # TMA 2D loads write packed [slow_dim x fast_dim] rows without +pad stride slack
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

  # Keep uniforms largest-first on Metal (matching MetalPlanner's arg_struct layout)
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

  # Block / thread coordinates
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
  # Single outputs may use a reduction workspace. For partitioned stores the
  # same runtime mask as the matrix-unit path selects atomic accumulation.
  simt_pure_ep = None
  simt_piecewise_ep = None
  simt_split_k_mask = 0
  simt_split_k_out_buf = -1
  if (
    is_cuda
    and row_fold is None
    and len(plan.mixed_folds) == 1
    and plan.mixed_folds[0].op == "add"
    and not plan.mixed_folds[0].carries
    and plan.mixed_folds[0].a.type == Float32
    and isinstance(plan.mixed_folds[0].init, ir.Const)
    and float(plan.mixed_folds[0].init.value) == 0.0
  ):
    cand_ep = _match_pure_store_epilogue(plan, plan.mixed_folds[0])
    if cand_ep is not None and cand_ep[1].buf.type.elt == Float32:
      simt_pure_ep = cand_ep
      out_uid = cand_ep[1].buf.uid
      for b_i, bv in enumerate(bufs):
        if bv.uid == out_uid:
          simt_split_k_out_buf = b_i
          break
    elif cand_ep is None and simt_ep_full:
      # Edge tiles already guard every output. Duplicating the entire store
      # tree inside each guard for atomic updates is expensive to compile.
      simt_piecewise_ep = _match_piecewise_pure_store_epilogue(plan, plan.mixed_folds[0])
      if simt_piecewise_ep is not None:
        simt_split_k_mask = _split_k_output_mask(bufs, simt_piecewise_ep[2])
        if simt_split_k_mask:
          simt_split_k_out_buf = -2
  simt_split_k = simt_split_k_out_buf != -1

  # Shape dimensions & uniform grid metadata (supports arbitrary batch rank >= 0 and Split-K on CUDA)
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
    batch_dims = plan.shape[:-2]
    batch_vars = plan.index[:-2]
    lines.append(f"  const {idx_t} parakeet_mn_tiles = parakeet_nb_m * parakeet_nb_n;")
    bprod_terms = [f"({idx_t})({em.expr(bd)})" for bd in batch_dims]
    bprod_expr = " * ".join(bprod_terms)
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
          d_expr = em.expr(batch_dims[b_idx])
          bv = batch_vars[b_idx]
          lines.append(f"  const {idx_t} {bv.name} = parakeet_bflat % ({idx_t})({d_expr});")
          lines.append(f"  parakeet_bflat = parakeet_bflat / ({idx_t})({d_expr});")
        lines.append(f"  const {idx_t} {batch_vars[0].name} = parakeet_bflat;")
    elif len(plan.shape) > 2:
      lines.append(f"  {idx_t} parakeet_bflat = {blk_expr} / parakeet_mn_tiles;")
      lines.append(f"  const {idx_t} parakeet_tile_in_batch = {blk_expr} - parakeet_bflat * parakeet_mn_tiles;")
      emit_c_snake_tile_coords("parakeet_tile_in_batch", "parakeet_nb_m", "parakeet_nb_n", idx_t, swizzle_group, lines)
      for b_idx in range(len(batch_dims) - 1, 0, -1):
        d_expr = em.expr(batch_dims[b_idx])
        bv = batch_vars[b_idx]
        lines.append(f"  const {idx_t} {bv.name} = parakeet_bflat % ({idx_t})({d_expr});")
        lines.append(f"  parakeet_bflat = parakeet_bflat / ({idx_t})({d_expr});")
      lines.append(f"  const {idx_t} {batch_vars[0].name} = parakeet_bflat;")
    else:
      emit_c_snake_tile_coords(blk_expr, "parakeet_nb_m", "parakeet_nb_n", idx_t, swizzle_group, lines)
    lines.append(f"  const {idx_t} parakeet_i0 = parakeet_blk_m * {bm};")
    lines.append(f"  const {idx_t} parakeet_j0 = parakeet_blk_n * {bn};")

  if not use_static_persistent:
    _emit_simt_tile_unravel()

  # Uniform pre-checks from m.before (e.g. broadcast dimension checks in allpairs)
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

  # Empty reduction check (uniform across all threads in the block -> deadlock-free)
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

  # Shared / threadgroup memory declarations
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
      s_idx = lay["s_idx"]
      ct = em.ctype(plan.stages[s_idx].buf.type.elt)
      size = lay["size"]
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

  # Register accumulators for TM x TN micro-tile across all folds (and any carries)
  for f_idx, f in enumerate(plan.mixed_folds):
    ct = em.ctype(f.a.type)
    init_expr = em.expr(f.init) if f.init is not None else _zero_literal(f.a.type)
    for mi in range(tm):
      for nj in range(tn):
        lines.append(f"  {ct} parakeet_acc_{f_idx}_{mi}_{nj} = ({ct})({init_expr});")
        for c_idx, c in enumerate(f.carries):
          cct = em.ctype(c.a.type)
          lines.append(f"  {cct} parakeet_pacc_{f_idx}_{c_idx}_{mi}_{nj} = {_zero_literal(c.a.type)};")

  # Inspect which coordinate vars mixed_body / mixed_folds reference
  mixed_used = used_vars(plan.mixed_body)
  for f in plan.mixed_folds:
    for e in (f.value, *(c.value for c in f.carries)):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Var):
          mixed_used[x.uid] = x
  i_var, j_var = plan.index[-2], plan.index[-1]
  k_var = plan.reduce.index[0]
  mixed_uses_i = i_var.uid in mixed_used
  mixed_uses_j = j_var.uid in mixed_used
  mixed_uses_k = k_var.uid in mixed_used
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
          ct = em.ctype(sv.type)
          if side == "row":
            src = f"parakeet_r_{s_idx}_{mi}"
          elif side == "col":
            src = f"parakeet_c_{s_idx}_{nj}"
          else:
            src = f"parakeet_k_{s_idx}"
          lines.append(f"{pad_in}const {ct} {sv.name} = {src};")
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
      s_idx = lay["s_idx"]
      side = lay["side"]
      stride = lay["stride"]
      nat_t = lay.get("natural_transposed", False)
      ct = em.ctype(plan.stages[s_idx].buf.type.elt)
      sh_base = _simt_sh_base(lay, stg_expr)
      if side == "row":
        for mi in range(tm):
          if nat_t:
            lines.append(
              f"{pad_tk}const {ct} parakeet_r_{s_idx}_{mi} = {sh_base}[parakeet_tk * {stride} + (parakeet_ty + {mi * NTY})];"
            )
          else:
            lines.append(
              f"{pad_tk}const {ct} parakeet_r_{s_idx}_{mi} = {sh_base}[(parakeet_ty + {mi * NTY}) * {stride} + parakeet_tk];"
            )
      elif side == "col":
        for nj in range(tn):
          if nat_t:
            lines.append(
              f"{pad_tk}const {ct} parakeet_c_{s_idx}_{nj} = {sh_base}[parakeet_tk * {stride} + (parakeet_tx + {nj * NTX})];"
            )
          else:
            lines.append(
              f"{pad_tk}const {ct} parakeet_c_{s_idx}_{nj} = {sh_base}[(parakeet_tx + {nj * NTX}) * {stride} + parakeet_tk];"
            )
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

  # Main K-tile loop (analytic multi-stage circular buffer on CUDA, or synchronous 1-stage)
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

  # Epilogue helper shared by uniform and warp-specialized SIMT paths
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
          st_idx = em.expr(store_ep.index)
          st_val = em.expr(store_ep.value)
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

  if is_cuda and use_simt_ws_tma:
    assert simt_tma_plan is not None
    ws_cluster, ws_roles, _ = simt_tma_plan
    ws_ops: list[TmaStageOperand] = []
    for lay in stage_layouts:
      s_idx = lay["s_idx"]
      u_load = lay["unit_load"]
      assert u_load is not None
      tmap_name = f"parakeet_tmap_{s_idx}"
      side = lay["side"]
      d0_fast = lay["d0_fast"]
      outer_origin = "parakeet_i0" if side == "row" else "parakeet_j0"
      ws_ops.append(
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
      ws_ops,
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
    # The score producer and row reduction share SRAM. Each row folds a
    # contiguous reference interval and writes its original structured state.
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
  }
  if is_cuda and n_pipe >= 2:
    tiled_meta["cp_async_stages"] = n_pipe
  tiled_meta["swizzle_group"] = swizzle_group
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
        tiled_meta["launch_cluster"] = ws_cluster.cluster_dim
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
        fb_tiled = fb_plan.extra["tiled"]
        tiled_meta["non_cluster_fallback"] = {
          "source": fb_plan.source,
          "compiled": None,
          "threads": int(fb_tiled["threads"]),
          "dynamic_smem_bytes": int(fb_tiled.get("dynamic_smem_bytes", 0)),
          "bm": int(fb_tiled["bm"]),
          "bn": int(fb_tiled["bn"]),
          "bk": int(fb_tiled.get("bk", bk)),
          "arch_accelerated": bool(fb_plan.extra.get("arch_accelerated", False)),
        }
  if simt_split_k and not use_simt_ws_tma:
    kd = plan.reduce.shape[0]
    tiled_meta["simt_split_k"] = {
      "k_dim": ("c", int(kd.value)) if isinstance(kd, ir.Const) else ("v", kd.name),
      "out_buf_idx": simt_split_k_out_buf,
    }
    if simt_split_k_mask:
      tiled_meta["simt_split_k"]["out_buf_mask"] = simt_split_k_mask
  simt_extra: dict = {"tiled": tiled_meta}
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
  """Compute ``(bm, bn, bk, threads, dynamic_smem_bytes, static_smem_bytes, regs_per_thread, budget)``
  for a CUDA WMMA variant without emitting its full CUDA C++ source string."""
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
  """Return True when the primary CUDA WMMA kernel has no checks or unsupported-raising
  statements inside its stages/epilogue, so its C++ source can be emitted lazily on demand."""
  if plan.pre_checks:
    return False
  st_row = plan.stages[row_idx]
  st_col = plan.stages[col_idx]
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
  """Construct the primary CUDA WMMA :class:`KernelPlan` metadata directly from IR,
  deferring ~25-30 KiB of CUDA C++ template string generation until (and unless)
  the primary variant is actually selected for compilation."""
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
  st_row = plan.stages[row_idx]
  st_col = plan.stages[col_idx]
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
    [
      (st_row, a_unit, a_fast, a_slow, elem_bytes),
      (st_col, b_unit, b_fast, b_slow, elem_bytes),
    ],
  )

  pure_ep = _match_pure_store_epilogue(plan, fold) if init_val == 0.0 else None
  piecewise_ep = _match_piecewise_pure_store_epilogue(plan, fold) if (init_val == 0.0 and pure_ep is None) else None
  split_k_out_buf = -1
  split_k_out_mask = 0
  if pure_ep is not None:
    out_uid = pure_ep[1].buf.uid
    for b_i, bv in enumerate(bufs):
      if bv.uid == out_uid:
        split_k_out_buf = b_i
        break
  elif piecewise_ep is not None:
    split_k_out_mask = _split_k_output_mask(bufs, piecewise_ep[2])
    if split_k_out_mask:
      split_k_out_buf = -2
  split_k_enabled = split_k_out_buf >= 0 or split_k_out_buf == -2
  epi_strat = _resolve_cuda_epilogue_plan(
    plan, fold, pure_ep, split_k_enabled, mma_atom, bm, bn, warp_n, dead_smem_bytes, profile
  )[0]

  written = {s.buf.uid for s in ir.walk_stmts(plan.after) if isinstance(s, ir.Store)}
  shape_meta = [("c", int(d.value)) if isinstance(d, ir.Const) else ("v", d.name) for d in plan.shape]
  lazy_elem_bytes = 2 if mma_dtype in ("float16", "bfloat16") else 4
  lazy_k_hint = int(plan.reduce.shape[0].value) if isinstance(plan.reduce.shape[0], ir.Const) else None
  lazy_swizzle_group = choose_l2_swizzle_group(profile, bm, bn, lazy_elem_bytes, k_hint=lazy_k_hint)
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
    "elem_bytes": lazy_elem_bytes,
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
  if allow_blas and mma_dtype == "float32" and pure_ep is not None and len(plan.index) <= 8 and a_unit and b_unit:
    from .dense_layout import matrix_layout
    from .vendor_libs import VendorCandidate, VendorLibRegistry, VendorOpKind

    preparations, output = pure_ep
    layouts = [
      matrix_layout(indices, address, assigns, scalars)
      for indices, address, assigns in (
        ((*plan.index[:-2], *st_row.index), a_unit[2], a_unit[1]),
        ((*plan.index[:-2], *st_col.index[::-1]), b_unit[2], b_unit[1]),
        (plan.index, output.index, preparations),
      )
    ]
    if all(layouts):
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

  lazy_extra: dict = {"tiled": tiled_info}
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
) -> KernelPlan | None:
  """Generate a cooperative ``__shared__`` (``target="cuda"``) or ``threadgroup``
  (``target="metal"``) block-tiled GPU kernel for ``loop.shared_tile``.

  When ``profile`` reports a supported hardware matrix unit:
  * Apple Silicon ``simdgroup_matrix`` (exact float32): enabled automatically.
  * CUDA ``sm_100a`` ``tcgen05`` + multi-stage TMEM accumulator ring and CUDA
    ``sm_90a`` ``wgmma`` warpgroup MMA: gated on ``profile.matrix_units``,
    ``profile.compute_capability >= (9, 0)``, ``profile.supports_arch_accelerated()``,
    and ``allow_modern_mma``.
  * CUDA ``sm_80+`` ``wmma`` with ``float16``/``bfloat16`` inputs (exact IEEE
    half/bf16 multiply + f32 accumulate via ``mma.sync.aligned.m16n8k16``):
    enabled automatically even when ``profile.tensor_cores`` is False.
  * CUDA ``sm_80+`` ``wmma`` with ``float32`` inputs (TF32 ``m16n8k8``):
    gated strictly on ``profile.tensor_cores``.

  All other contractions use :func:`_generate_shared_tile_kernel` (generic
  multi-stage ``cp.async`` pipelined SIMT kernel with ``8x8`` micro-tiling).

  Returns ``None`` if the plan exceeds SRAM limits (so the caller can fall back
  to the ordinary 1D GPU loop), or raises :class:`Unsupported` if the body uses
  types/ops unavailable on ``target`` (e.g. ``float64`` on Metal).
  """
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
          from .gpu_modern_mma import (
            _plan_dim_bounds,
            cuda_modern_mma_mode,
            emit_tcgen05_cuda_kernel,
            emit_wgmma_cuda_kernel,
            select_cuda_matrix_unit_backend,
          )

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
            )
            # In "auto" mode, only promote tcgen05 when the warp-specialized TMA pipeline
            # is active (verified 1.66x-4.52x faster on B200); non-TMA prologues / batched
            # contractions stay on TargetProfile-adapted mma.sync + cp.async + multi-tile.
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
            # In "auto" mode, only promote Hopper wgmma when WS-TMA is active (verified
            # 1.33x-2.47x faster on H100 across FP16/BF16 NN/NT/TN and TF32 NT/Split-K);
            # TF32 NN/TN (no hardware MN-major SMEM in wgmma.tf32) and non-TMA prologues
            # fall through cleanly to TargetProfile-adapted mma.sync + cp.async.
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
  "choose_epilogue_strategy",
  "choose_tile_config",
  "generate_tiled_gpu_kernel",
  "match_matrix_unit_plan",
  "tiled_num_blocks",
]
