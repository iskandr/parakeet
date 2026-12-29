"""Cooperative GPU kernel lowering onto unified typed :mod:`kernel_ir` (#761 Step 1A).

Replaces legacy raw-string emitters ``slice_cuda.py`` (warp-striped split slice
reductions) and ``coop_block_gpu.py`` (1-CTA-per-lane SMEM-resident cooperative
blocks with anti-diagonal rolling-row 2-D DP wavefronts) by lowering directly
into verified :class:`~parakeet.backends.kernel_ir.KernelFn` trees emitted via
:mod:`parakeet.backends.kernel_emit_cuda`.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ndtypes import Bool, BufType, Int32, Int64, ScalarType
from ..syntax import ir
from ..syntax.clone import subst_expr
from ..target import TargetProfile
from ..transforms.algebraic_properties import analyze_combiner_ir
from .cfamily import CFamilyEmitter, defined_vars, used_vars
from .device import KernelPlan
from .kernel_emit_cuda import emit_cuda_kernel_plan
from .kernel_ir import (
  AntiDiagonalWavefront,
  BufferArg,
  CoopIndexMap,
  ErrorFlagArg,
  ForLoop,
  GridStrideLoop,
  IfBranch,
  IRStmtBlock,
  IssueScope,
  KernelFn,
  KernelParam,
  KernelStmt,
  LaunchContract,
  ReturnGuard,
  ScalarArg,
  ScalarDecl,
  ScopeGuard,
  SharedStage,
  SmemSliceDecl,
  SyncThreads,
  WarpReduce,
  WhileLoop,
)

BLOCK_RESIDENT_SMEM_BUDGET = 32768


# ---------------------------------------------------------------------------
# Warp-Striped Split Slice Lowering (replaces slice_cuda.py)
# ---------------------------------------------------------------------------


def _shuffle_combiner(loop: ir.ForRange, seed: ir.Stmt | None) -> tuple[ir.Var, ir.Var, ir.Expr] | None:
  """Recover a binary accumulation with a proven neutral seed for empty lanes.

  Uses :func:`~parakeet.transforms.algebraic_properties.analyze_combiner_ir`
  directly — never checks against a hardcoded operator allowlist.
  """
  if not loop.simd or not loop.reduction or not isinstance(seed, ir.Assign) or not isinstance(seed.value, ir.Const):
    return None
  acc = seed.var
  # Other carried fields require their own shuffles. Preserve the general
  # schedule until we can prove and lower the whole state together.
  carried = loop.reduction[1]
  fields = tuple(carried) if isinstance(carried, (list, tuple)) else (carried,)
  if fields != (acc,) or acc.type.bits not in (32, 64):
    return None
  stmts = [s for s in loop.body if not isinstance(s, (ir.Comment, ir.ReleaseScope))]
  if not stmts or not all(isinstance(s, ir.Assign) for s in stmts):
    return None
  last = stmts[-1]
  if last.var is not acc or not isinstance(last.value, ir.Prim) or len(last.value.args) != 2:
    return None
  if acc.uid in defined_vars(stmts[:-1]) or acc.uid in used_vars(stmts[:-1]):
    return None
  a, b = last.value.args
  if a is not acc or b.type != acc.type or any(x is acc for x in ir.walk_expr(b)):
    return None
  rhs = ir.Var("peer", acc.type)
  combine = ir.Prim(last.value.op, (acc, rhs), acc.type)
  laws = analyze_combiner_ir([], [acc], [rhs], [combine])
  if len(laws) != 1 or not (laws[0].associative and laws[0].commutative and laws[0].identity == (seed.value.value,)):
    return None
  return acc, rhs, combine


def _unit_range(loop: ir.ForRange) -> bool:
  return (
    isinstance(loop.step, ir.Const)
    and loop.step.value == 1
    and isinstance(loop.start, ir.Const)
    and loop.start.value == 0
  )


def match_warp_slices_body(
  body: list[ir.Stmt],
  *,
  subgroup_size: int = 32,
) -> tuple[KernelStmt, ...] | None:
  """Lower a split-slice ``ParLoop`` body into typed :mod:`kernel_ir` statements
  using one subgroup (warp) per subrange when all feature loops are independent."""
  top = [s for s in body if isinstance(s, ir.ForRange)]
  if len(top) < 2 or any(not _unit_range(s) for s in top[:-1]):
    return None
  rows = top[-1]
  if not isinstance(rows.step, ir.Const) or rows.step.value != 1:
    return None
  columns: set[int] = set()
  reductions: dict[ir.ForRange, tuple[ir.Var, ir.Var, ir.Expr]] = {}
  for s in top[:-1]:
    stores = [st for st in s.body if isinstance(st, ir.Store)]
    if len(stores) != 1 or any(not isinstance(st, (ir.Store, ir.Assign, ir.ReleaseScope, ir.Comment)) for st in s.body):
      return None
    columns.add(stores[0].buf.uid)
  for i, s in enumerate(rows.body):
    if not isinstance(s, ir.ForRange):
      if any(isinstance(st, (ir.Store, ir.ForRange, ir.While)) for st in ir.walk_stmts([s])):
        return None
      continue
    if not _unit_range(s) or any(
      not isinstance(st, (ir.Assign, ir.Store, ir.ReleaseScope, ir.Comment)) for st in s.body
    ):
      return None
    # Only the accumulator may carry a lane-local value into uniform code.
    local = set(defined_vars(s.body)) | {s.var.uid}
    outside = rows.body[:i] + rows.body[i + 1 :]
    escapes = local.intersection(used_vars(outside))
    stores = [st for st in s.body if isinstance(st, ir.Store)]
    if stores:
      if escapes or s.reduction:
        return None
      if len(stores) != 1 or stores[0].buf.uid not in columns:
        return None
    else:
      combine = _shuffle_combiner(s, rows.body[i - 1] if i else None)
      if combine is None or escapes - {combine[0].uid}:
        return None
      reductions[s] = combine
  if not reductions:
    return None

  def _striped(s: ir.ForRange) -> list[KernelStmt]:
    out: list[KernelStmt] = [
      ForLoop(
        var=s.var,
        start="parakeet_lane",
        stop=s.stop,
        step=str(subgroup_size),
        body=(IRStmtBlock(tuple(s.body)),),
        unroll=4,
      )
    ]
    if s in reductions:
      acc, rhs, combine = reductions[s]
      out.append(
        WarpReduce(
          acc_vars=(acc,),
          peer_vars=(rhs,),
          combiner_exprs=(combine,),
          broadcast_lane0=True,
          subgroup_size=subgroup_size,
        )
      )
    return out

  kstmts: list[KernelStmt] = [
    ScalarDecl("parakeet_lane", scalar_type=Int32, const=True, raw_c_init=f"threadIdx.x & {subgroup_size - 1}"),
  ]
  for s in body:
    if s is rows:
      row_body: list[KernelStmt] = []
      for st in s.body:
        if isinstance(st, ir.ForRange):
          row_body.extend(_striped(st))
        else:
          row_body.append(IRStmtBlock((st,)))
      kstmts.append(
        ForLoop(
          var=s.var,
          start=s.start,
          stop=s.stop,
          step=s.step,
          body=tuple(row_body),
        )
      )
    elif isinstance(s, ir.ForRange):
      kstmts.extend(_striped(s))
    elif isinstance(s, ir.Store):
      kstmts.append(ScopeGuard(IssueScope.LANE, (IRStmtBlock((s,)),), lane_id=0))
    else:
      kstmts.append(IRStmtBlock((s,)))
  return tuple(kstmts)


def build_warp_slices_kernel_fn(
  loop: ir.ParLoop,
  *,
  gs_iv: ir.Var,
  gs_row: ir.Var,
  gs_w: ir.Var,
  gs_inner: list[ir.Stmt],
  scalars: list[ir.Var],
  bufs: list[ir.Var],
  written_set: set[int],
  disjoint_ro: bool,
  stack_bufs: dict[int, int],
  target: TargetProfile | None = None,
) -> KernelFn | None:
  """Lower an eligible split-slice ``ParLoop`` into a typed :class:`KernelFn`."""
  subgroup_size = target.vector_width if (target is not None and target.is_gpu and target.vector_width > 0) else 32
  warp_stmts = match_warp_slices_body(gs_inner, subgroup_size=subgroup_size)
  if warp_stmts is None:
    return None

  gs_defined = defined_vars(gs_inner, into_parloops=True)
  skip_uids = {loop.chunk.uid, loop.start.uid, loop.stop.uid, gs_iv.uid, gs_row.uid}
  local_decls: list[ScalarDecl] = []
  emitted_stack_bufs: list[tuple[ir.Var, int]] = []
  for _uid, v in sorted(gs_defined.items()):
    if v.uid in skip_uids:
      continue
    if isinstance(v.type, BufType):
      if v.uid in stack_bufs:
        emitted_stack_bufs.append((v, stack_bufs[v.uid]))
        continue
      return None
    local_decls.append(ScalarDecl(v))

  params: list[KernelParam] = [
    ScalarArg("parakeet_total", Int64, is_runtime_extent=True),
    ScalarArg("parakeet_csize", Int64, is_runtime_extent=True),
    *(ScalarArg(v.name, v.type, var=v) for v in scalars),
    ErrorFlagArg("parakeet_error", flag_name="parakeet_flag", info_name="parakeet_info"),
    *(
      BufferArg(
        v.name,
        v.type.elt,
        var=v,
        written=v.uid in written_set,
        restrict=disjoint_ro,
        const=disjoint_ro and (v.uid not in written_set),
      )
      for v in bufs
    ),
  ]

  contract = LaunchContract.from_params(
    params,
    threads_per_block=256,
    grid_shape_meta=(("c", loop.split_slice_rows), ("v", gs_w.name)),
    extra_meta={
      "bm": 1,
      "bn": 8,
      "bk": subgroup_size,
      "tm": 1,
      "tn": 1,
      "threads": 256,
      "warp_slices": True,
      "shape": [("c", loop.split_slice_rows), ("v", gs_w.name)],
    },
  )

  return KernelFn(
    name="parakeet_kernel",
    params=tuple(params),
    body=(
      GridStrideLoop(
        kind="chunk",
        iv=gs_iv,
        row_var=gs_row,
        width_expr=gs_w,
        total_expr="parakeet_total",
        body=warp_stmts,
        warp_level=True,
        subgroup_size=subgroup_size,
      ),
    ),
    launch_contract=contract,
    target=target,
    local_decls=tuple(local_decls),
    stack_bufs=tuple(emitted_stack_bufs),
    zero_trip_guarded=True,
    uses_dynamic_smem=False,
    use_launch_bounds=False,
  )


def generate_warp_slices_cuda_kernel(
  loop: ir.ParLoop,
  *,
  gs_iv: ir.Var,
  gs_row: ir.Var,
  gs_w: ir.Var,
  gs_inner: list[ir.Stmt],
  scalars: list[ir.Var],
  bufs: list[ir.Var],
  written_set: set[int],
  disjoint_ro: bool,
  stack_bufs: dict[int, int],
  em: CFamilyEmitter,
  prelude: str,
  approx_math: bool = False,
  target: TargetProfile | None = None,
) -> KernelPlan | None:
  """Build, statically verify, and emit a warp-striped split-slice CUDA kernel via ``KernelIR``."""
  fn = build_warp_slices_kernel_fn(
    loop,
    gs_iv=gs_iv,
    gs_row=gs_row,
    gs_w=gs_w,
    gs_inner=gs_inner,
    scalars=scalars,
    bufs=bufs,
    written_set=written_set,
    disjoint_ro=disjoint_ro,
    stack_bufs=stack_bufs,
    target=target,
  )
  if fn is None:
    return None
  extra: dict = {"tiled": dict(fn.launch_contract.extra_meta)}
  if approx_math:
    extra["approx_math"] = True
  if disjoint_ro:
    extra["disjoint_ro"] = True
  return emit_cuda_kernel_plan(
    loop,
    fn,
    em,
    prelude,
    scalars=scalars,
    bufs=bufs,
    written=written_set,
    extra=extra,
    verify=True,
  )


# ---------------------------------------------------------------------------
# Block-Resident 1-CTA-Per-Lane Cooperative Lowering (replaces coop_block_gpu.py)
# ---------------------------------------------------------------------------


@dataclass
class _WavefrontMatch:
  i_var: ir.Var
  i_start: ir.Expr
  i_stop: ir.Expr
  j_var: ir.Var
  j_start: ir.Expr
  j_stop: ir.Expr
  prefix_stmts: list[ir.Stmt]
  left_val: ir.Expr | None
  jbody: list[ir.Stmt]
  curr_buf: ir.Var
  prev_buf: ir.Var
  load_kinds: dict[int, str]
  store_stmt_id: int


def _resolve_affine_j(e: ir.Expr, j_uid: int, local_defs: dict[int, ir.Expr], depth: int = 0) -> int | None:
  """Return ``0`` if ``e`` equals ``j``, ``-1`` if ``e`` equals ``j - 1``, else ``None``."""
  if depth > 12:
    return None
  if isinstance(e, ir.Var):
    if e.uid == j_uid:
      return 0
    rhs = local_defs.get(e.uid)
    if rhs is not None:
      return _resolve_affine_j(rhs, j_uid, local_defs, depth + 1)
    return None
  if isinstance(e, ir.Cast):
    return _resolve_affine_j(e.arg, j_uid, local_defs, depth + 1)
  if isinstance(e, ir.Prim):
    if e.op == "select" and len(e.args) == 3:
      cond, _tval, fval = e.args
      if (
        isinstance(cond, ir.Prim)
        and cond.op == "lt"
        and len(cond.args) == 2
        and isinstance(cond.args[1], ir.Const)
        and cond.args[1].value == 0
      ):
        c_off = _resolve_affine_j(cond.args[0], j_uid, local_defs, depth + 1)
        f_off = _resolve_affine_j(fval, j_uid, local_defs, depth + 1)
        if c_off is not None and c_off == f_off and c_off in (0, -1):
          return c_off
      return None
    if e.op == "sub" and len(e.args) == 2 and isinstance(e.args[1], ir.Const) and e.args[1].value == 1:
      base = _resolve_affine_j(e.args[0], j_uid, local_defs, depth + 1)
      return -1 if base == 0 else None
    if e.op == "add" and len(e.args) == 2:
      if isinstance(e.args[1], ir.Const) and e.args[1].value == -1:
        base = _resolve_affine_j(e.args[0], j_uid, local_defs, depth + 1)
        return -1 if base == 0 else None
      if isinstance(e.args[0], ir.Const) and e.args[0].value == -1:
        base = _resolve_affine_j(e.args[1], j_uid, local_defs, depth + 1)
        return -1 if base == 0 else None
  return None


def _match_row_copy_map(st: ir.Stmt, curr_uid: int, prev_uid: int) -> bool:
  """True iff ``st`` is an ``IndexMap`` copying ``curr[k] -> prev[k]``."""
  if not isinstance(st, ir.IndexMap) or st.ordered or len(st.shape) != 1 or len(st.index) != 1:
    return False
  k_uid = st.index[0].uid
  local_defs: dict[int, ir.Expr] = {}
  stores: list[ir.Store] = []
  for sub in st.body:
    if isinstance(sub, (ir.Comment, ir.ReleaseScope)):
      continue
    if isinstance(sub, ir.Assign):
      local_defs[sub.var.uid] = sub.value
    elif isinstance(sub, ir.Store):
      stores.append(sub)
    else:
      return False
  if len(stores) != 1:
    return False
  sto = stores[0]
  if sto.buf.uid != prev_uid or not (isinstance(sto.index, ir.Var) and sto.index.uid == k_uid):
    return False
  val = sto.value
  while isinstance(val, ir.Var) and val.uid in local_defs:
    val = local_defs[val.uid]
  return (
    isinstance(val, ir.Load) and val.buf.uid == curr_uid and isinstance(val.index, ir.Var) and val.index.uid == k_uid
  )


def match_rolling_row_wavefront(s: ir.ForRange, smem_uids: set[int]) -> _WavefrontMatch | None:
  """Match a general 2-row rolling 2-D DP ``ForRange(i) -> [prefix, ForRange(j), copy(curr->prev)]``
  whose cell recurrence only depends on ``(prev[j], prev[j-1], curr[j-1])``."""
  if not (isinstance(s.step, ir.Const) and s.step.value == 1):
    return None
  inner_idx = -1
  for idx, st in enumerate(s.body):
    if isinstance(st, ir.ForRange):
      if inner_idx >= 0:
        return None
      inner_idx = idx
  if inner_idx < 0:
    return None
  inner = s.body[inner_idx]
  assert isinstance(inner, ir.ForRange)
  if not (isinstance(inner.step, ir.Const) and inner.step.value == 1):
    return None
  if not (isinstance(inner.start, ir.Const) and inner.start.value == 1):
    return None

  prefix_raw = s.body[:inner_idx]
  suffix_raw = s.body[inner_idx + 1 :]

  disallowed = (ir.ForRange, ir.While, ir.Alloc, ir.ParLoop, ir.CallSub, *ir.OPERATORS)
  inner_stores: list[ir.Store] = []
  for st in ir.walk_stmts(inner.body):
    if isinstance(st, disallowed):
      return None
    if isinstance(st, ir.Store):
      inner_stores.append(st)
  if len(inner_stores) != 1:
    return None
  sto = inner_stores[0]
  curr_buf = sto.buf
  if curr_buf.uid not in smem_uids:
    return None
  if not (isinstance(sto.index, ir.Var) and sto.index.uid == inner.var.uid):
    return None
  inner_defs = set(defined_vars(inner.body, into_parloops=True))
  outer_defs = {s.var.uid} | set(defined_vars(prefix_raw, into_parloops=True))
  if inner_defs & outer_defs:
    return None
  if sto not in inner.body:
    return None

  def _is_check_only_if(st: ir.Stmt) -> bool:
    return (
      isinstance(st, ir.If)
      and not st.orelse
      and bool(st.then)
      and all(isinstance(t, ir.Check) or _is_check_only_if(t) for t in st.then)
    )

  prefix_stmts: list[ir.Stmt] = []
  left_val: ir.Expr | None = None
  for st in prefix_raw:
    if isinstance(st, (ir.Assign, ir.Check, ir.Comment)) or _is_check_only_if(st):
      prefix_stmts.append(st)
    elif (
      isinstance(st, ir.Store)
      and st.buf.uid == curr_buf.uid
      and isinstance(st.index, ir.Const)
      and st.index.value == 0
      and left_val is None
    ):
      left_val = st.value
    else:
      return None

  prev_buf: ir.Var | None = None
  copy_maps = [st for st in suffix_raw if isinstance(st, ir.IndexMap)]
  if len(copy_maps) != 1:
    return None
  for st in suffix_raw:
    if isinstance(st, (ir.Assign, ir.Comment, ir.ReleaseScope)):
      continue
    if st is copy_maps[0]:
      continue
    return None
  for sub in copy_maps[0].body:
    if isinstance(sub, ir.Store) and sub.buf.uid in smem_uids and sub.buf.uid != curr_buf.uid:
      prev_buf = sub.buf
      break
  if prev_buf is None or not _match_row_copy_map(copy_maps[0], curr_buf.uid, prev_buf.uid):
    return None
  if prev_buf.type.elt != curr_buf.type.elt:
    return None

  for st in prefix_raw:
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and x.buf.uid in (curr_buf.uid, prev_buf.uid):
          return None

  local_defs: dict[int, ir.Expr] = {}
  load_kinds: dict[int, str] = {}
  for st in ir.walk_stmts(inner.body):
    if isinstance(st, ir.Assign):
      local_defs[st.var.uid] = st.value
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and x.buf.uid in (curr_buf.uid, prev_buf.uid):
          off = _resolve_affine_j(x.index, inner.var.uid, local_defs)
          if x.buf.uid == curr_buf.uid:
            if off != -1:
              return None
            load_kinds[id(x)] = "curr_jm1"
          else:
            if off == 0:
              load_kinds[id(x)] = "prev_j"
            elif off == -1:
              load_kinds[id(x)] = "prev_jm1"
            else:
              return None
  if not load_kinds:
    return None

  prefix_defs: dict[int, ir.Expr] = {}
  for st in prefix_stmts:
    if isinstance(st, ir.Assign):
      rhs = st.value
      for _ in range(8):
        if isinstance(rhs, ir.Var) and rhs.uid in prefix_defs:
          rhs = prefix_defs[rhs.uid]
        else:
          break
      if not any(isinstance(x, ir.Var) and x.uid == s.var.uid for x in ir.walk_expr(rhs)):
        prefix_defs[st.var.uid] = rhs

  j_start_ext = subst_expr(inner.start, prefix_defs)
  j_stop_ext = subst_expr(inner.stop, prefix_defs)
  prefix_def_uids = {s.var.uid} | {st.var.uid for st in prefix_stmts if isinstance(st, ir.Assign)}
  for bound_e in (j_start_ext, j_stop_ext):
    if any(isinstance(x, ir.Var) and x.uid in prefix_def_uids for x in ir.walk_expr(bound_e)):
      return None

  return _WavefrontMatch(
    i_var=s.var,
    i_start=s.start,
    i_stop=s.stop,
    j_var=inner.var,
    j_start=j_start_ext,
    j_stop=j_stop_ext,
    prefix_stmts=prefix_stmts,
    left_val=left_val,
    jbody=inner.body,
    curr_buf=curr_buf,
    prev_buf=prev_buf,
    load_kinds=load_kinds,
    store_stmt_id=id(sto),
  )


def find_wavefront_extra_bufs(
  stmts: list[ir.Stmt], smem_uids: set[int], alloc_counts: dict[int, ir.Expr]
) -> list[tuple[ScalarType, ir.Expr]]:
  """Return extra SMEM rolling buffers ``(elt, count_expr)`` needed by matched
  rolling-row 2-D wavefront loops inside ``stmts``."""
  extra: list[tuple[ScalarType, ir.Expr]] = []
  for st in ir.walk_stmts(stmts):
    if isinstance(st, ir.ForRange):
      wf = match_rolling_row_wavefront(st, smem_uids)
      if wf is not None:
        elt = wf.curr_buf.type.elt
        cnt = alloc_counts[wf.curr_buf.uid]
        extra.extend([(elt, cnt), (elt, cnt), (elt, cnt)])
        break
  return extra


def build_block_resident_kernel_fn(
  loop: ir.ParLoop,
  free: list[ir.Var],
  *,
  target: TargetProfile | None = None,
) -> tuple[KernelFn, list[ir.Var], list[ir.Var], set[int]] | None:
  """Lower a :class:`~parakeet.syntax.ir.BlockResidentPlan` into a typed :class:`KernelFn`."""
  plan = loop.block_resident
  if plan is None:
    return None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  smem_uids = {bv.uid for bv, _cnt, _z in plan.allocs}
  bufs = [b for b in bufs if b.uid not in smem_uids]

  params: list[KernelParam] = [
    ScalarArg("parakeet_total", Int64, is_runtime_extent=True),
    ScalarArg("parakeet_csize", Int64, is_runtime_extent=True),
    *(ScalarArg(v.name, v.type, var=v) for v in scalars),
    ErrorFlagArg("parakeet_error", flag_name="parakeet_flag", info_name="parakeet_info"),
    *(BufferArg(v.name, v.type.elt, var=v) for v in bufs),
  ]

  body: list[KernelStmt] = [
    ScalarDecl("parakeet_tid", scalar_type=Int32, const=True, raw_c_init="(int)threadIdx.x"),
    ScalarDecl(plan.lane_var, const=True, raw_c_init="(long long)blockIdx.x"),
    ReturnGuard(ir.Prim("ge", (plan.lane_var, ir.Cast(plan.n_lanes, Int64)), Bool)),
  ]

  alloc_counts: dict[int, ir.Expr] = {}
  shared_stages: list[SharedStage] = []
  for bv, cnt_e, zero in plan.allocs:
    alloc_counts[bv.uid] = cnt_e
    body.append(SmemSliceDecl(buf=bv, count_expr=cnt_e, zero_init=zero, align_bytes=8))
    shared_stages.append(
      SharedStage(
        name=bv.name,
        elt_type=bv.type.elt,
        count_expr=cnt_e,
        zero_init=zero,
        align_bytes=8,
        dynamic=True,
      )
    )
  body.append(SyncThreads(IssueScope.CTA))

  # Collect non-IndexMap scalar locals defined in plan.body
  declared_uids: set[int] = {
    plan.lane_var.uid,
    *(v.uid for v in scalars),
    *(b.uid for b in bufs),
    *smem_uids,
  }
  outer_locals: dict[int, ir.Var] = {}

  def _collect_outer_locals(stmts: list[ir.Stmt]) -> None:
    for st in stmts:
      if isinstance(st, ir.IndexMap):
        continue
      for v in ir.stmt_defs(st):
        if v.uid not in declared_uids and not isinstance(v.type, BufType):
          outer_locals[v.uid] = v
      for blk in ir.sub_blocks(st):
        _collect_outer_locals(blk)

  _collect_outer_locals(plan.body)
  for uid, v in sorted(outer_locals.items()):
    body.append(ScalarDecl(v))
    declared_uids.add(uid)

  wf_counter = [0]

  def _lower_stmts(stmts: list[ir.Stmt]) -> tuple[KernelStmt, ...]:
    out: list[KernelStmt] = []
    for s in stmts:
      if isinstance(s, (ir.Comment, ir.ReleaseScope, ir.Release, ir.Alloc)):
        continue
      if isinstance(s, ir.IndexMap) and not s.ordered:
        out.append(
          CoopIndexMap(
            shape=tuple(s.shape),
            index_vars=tuple(s.index),
            body=tuple(s.body),
            declared_uids=frozenset(declared_uids),
          )
        )
        continue
      if isinstance(s, ir.ForRange):
        wf = match_rolling_row_wavefront(s, smem_uids)
        if wf is not None:
          wid = wf_counter[0]
          wf_counter[0] += 1
          out.append(
            AntiDiagonalWavefront(
              wavefront_id=wid,
              i_var=wf.i_var,
              i_start=wf.i_start,
              i_stop=wf.i_stop,
              j_var=wf.j_var,
              j_start=wf.j_start,
              j_stop=wf.j_stop,
              curr_buf=wf.curr_buf,
              prev_buf=wf.prev_buf,
              row_count_expr=alloc_counts[wf.curr_buf.uid],
              prefix_stmts=tuple(wf.prefix_stmts),
              left_val=wf.left_val,
              jbody=tuple(wf.jbody),
              load_kinds=wf.load_kinds,
              store_stmt_id=wf.store_stmt_id,
            )
          )
          continue
        out.append(ForLoop(var=s.var, start=s.start, stop=s.stop, step=s.step, body=_lower_stmts(s.body)))
        continue
      if isinstance(s, ir.If):
        out.append(
          IfBranch(
            cond=s.cond,
            then_body=_lower_stmts(s.then),
            else_body=_lower_stmts(s.orelse) if s.orelse else (),
          )
        )
        continue
      if isinstance(s, ir.While):
        out.append(WhileLoop(body=_lower_stmts(s.body)))
        continue
      if isinstance(s, ir.Store):
        out.append(ScopeGuard(IssueScope.CTA, (IRStmtBlock((s,)),), lane_id=0))
        if s.buf.uid in smem_uids:
          out.append(SyncThreads(IssueScope.CTA))
        continue
      if isinstance(s, ir.Check):
        out.append(ScopeGuard(IssueScope.CTA, (IRStmtBlock((s,)),), lane_id=0))
        continue
      out.append(IRStmtBlock((s,)))
    return tuple(out)

  body.extend(_lower_stmts(plan.body))

  n_dim = ("c", int(plan.n_lanes.value)) if isinstance(plan.n_lanes, ir.Const) else ("v", plan.n_lanes.name)
  meta = {
    "bm": 1,
    "bn": 1,
    "bk": 1,
    "tm": 1,
    "tn": 1,
    "threads": plan.threads,
    "dynamic_smem_bytes": plan.smem_budget,
    "shape": [("c", 1), n_dim],
  }
  contract = LaunchContract.from_params(
    params,
    threads_per_block=plan.threads,
    min_blocks_per_sm=2,
    dynamic_smem_bytes=plan.smem_budget,
    grid_shape_meta=(("c", 1), n_dim),
    extra_meta=meta,
  )
  fn = KernelFn(
    name="parakeet_kernel",
    params=tuple(params),
    body=tuple(body),
    launch_contract=contract,
    target=target,
    shared_stages=tuple(shared_stages),
    zero_trip_guarded=True,
    uses_dynamic_smem=True,
    use_launch_bounds=True,
  )
  written = {st.buf.uid for st in ir.walk_stmts(plan.body) if isinstance(st, ir.Store) and st.buf.uid not in smem_uids}
  return fn, scalars, bufs, {v.uid for v in bufs if v.uid in written}


def generate_block_resident_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  *,
  target: TargetProfile | None = None,
) -> KernelPlan | None:
  """Build, statically verify, and emit a 1-CTA-per-lane block-resident CUDA kernel via ``KernelIR``."""
  built = build_block_resident_kernel_fn(loop, free, target=target)
  if built is None:
    return None
  fn, scalars, bufs, written = built
  return emit_cuda_kernel_plan(
    loop,
    fn,
    em,
    prelude,
    scalars=scalars,
    bufs=bufs,
    written=written,
    extra={"tiled": dict(fn.launch_contract.extra_meta)},
    verify=True,
  )


__all__ = [
  "BLOCK_RESIDENT_SMEM_BUDGET",
  "_shuffle_combiner",
  "build_block_resident_kernel_fn",
  "build_warp_slices_kernel_fn",
  "find_wavefront_extra_bufs",
  "generate_block_resident_cuda_kernel",
  "generate_warp_slices_cuda_kernel",
  "match_rolling_row_wavefront",
  "match_warp_slices_body",
]
