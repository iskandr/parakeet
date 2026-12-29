"""Unified KernelIR lowering for GPU reductions, scans, filters, and scatters (#761 Step 1B).

Replaces legacy raw-string emitter ``monoid_reduce_gpu.py`` (-3,004 LOC) by lowering
all 7 generalized collective/scatter kernel families into verified
:class:`~parakeet.backends.kernel_ir.KernelFn` trees emitted via
:mod:`parakeet.backends.kernel_emit_cuda` and
:mod:`parakeet.backends.kernel_emit_metal`:

* Column reductions (``ColumnReducePlan``)
* Warp / Metal simdgroup row-pipeline reductions (``WarpRowReducePlan`` — ONE shared builder for CUDA & Metal)
* SMEM-privatized 2-D row-indexed atomic scatters (``generate_row_scatter_cuda_kernel``)
* Single-pass decoupled look-back chained scans (``ChainedScanPlan``)
* Multi-block coalesced grid-stride / ordered block reductions (``BlockReducePlan``)
* Warp-ballot stream compaction filters (``BlockFilterPlan``)
* Multi-target SMEM-privatized block scatters (``BlockScatterPlan``)

All combiners are analyzed via :func:`~parakeet.transforms.tiling.analyze_fold_monoid`
and :func:`~parakeet.transforms.algebraic_properties.analyze_combiner_ir` — never
restricted to hardcoded scalar operator allowlists.
"""

from __future__ import annotations

from dataclasses import replace

from ..ndtypes import Bool, BufType, Int32, Int64, ScalarType, UInt32, UInt64
from ..syntax import ir
from ..syntax.clone import Cloner
from ..target import TargetProfile
from ..transforms.lowering import identity as fold_identity
from ..transforms.tiling import FoldMonoidInfo, analyze_fold_monoid
from .cfamily import CFamilyEmitter, defined_vars
from .device import KernelPlan
from .kernel_emit_cuda import (
  CUDA_ATOMIC_CAS_TYPES,
  CUDA_ATOMIC_INT_TYPES,
  CUDA_ATOMIC_OPS,
  c_identity_literal,
  c_zero_literal,
  canonical_atomic_op,
  emit_cuda_atomic_cas_monoid,
  emit_cuda_atomic_store,
  emit_cuda_kernel_plan,
  emit_host_atomic_store,
)
from .kernel_emit_metal import emit_metal_kernel_plan
from .kernel_ir import (
  AssignStmt,
  AtomicStoreStmt,
  BlockScope,
  BufferArg,
  BuiltinThreadIds,
  CheckGuardBlock,
  DecoupledLookbackStep,
  ErrorFlagArg,
  FailCheckStmt,
  FloatBitNeIf,
  FoldCombineStmt,
  ForLoop,
  IfBranch,
  IRStmtBlock,
  IssueScope,
  KernelFn,
  KernelParam,
  KernelStmt,
  LaunchContract,
  LocalArrayDecl,
  LocalDeclsForIR,
  ReturnGuard,
  ScalarArg,
  ScalarDecl,
  ScopeGuard,
  SharedArrayDecl,
  SmemPtrCast,
  SyncThreads,
  UnravelCoordsStmt,
  WarpBallotStep,
  WarpInclusiveScan,
  WarpShuffleBroadcast,
  WarpShuffleReduce,
)


def _is_trivial_init(f: ir.Fold, info: FoldMonoidInfo) -> bool:
  if not info.has_safe_identity or f.init is None or not isinstance(f.init, ir.Const):
    return False
  id_c = fold_identity(info.primitive_op, f.a.type)
  return id_c is not None and f.init.value == id_c.value


def _std_params(
  scalars: list[ir.Var],
  bufs: list[ir.Var],
  *,
  written_set: set[int] | None = None,
  disjoint_ro: bool = False,
) -> tuple[KernelParam, ...]:
  wset = written_set or set()
  return (
    ScalarArg("parakeet_total", Int64, is_runtime_extent=True),
    ScalarArg("parakeet_csize", Int64, is_runtime_extent=True),
    *(ScalarArg(v.name, v.type, var=v) for v in scalars),
    ErrorFlagArg("parakeet_error", flag_name="parakeet_flag", info_name="parakeet_info"),
    *(
      BufferArg(
        v.name,
        v.type.elt,
        var=v,
        written=v.uid in wset,
        restrict=disjoint_ro,
        const=disjoint_ro and (v.uid not in wset),
      )
      for v in bufs
    ),
  )


def _fold_init_combine_stmts(
  em: CFamilyEmitter,
  folds: tuple[ir.Fold, ...],
  infos: list[FoldMonoidInfo],
  acc_vars: list[list[ir.Var]],
  *,
  has_var: str | None,
  tag_prefix: str,
  bcast_uids: set[int] = frozenset(),  # type: ignore[assignment]
) -> tuple[list[KernelStmt], set[int]]:
  """Build KernelIR statements applying non-trivial ``Fold.init`` and binding fold results."""
  stmts: list[KernelStmt] = []
  bound_uids: set[int] = set()
  for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
    f_accs = acc_vars[fi]
    if f.init is not None and not _is_trivial_init(f, info):
      init_vars: list[ir.Var] = []
      iv0 = ir.Var(f"{tag_prefix}_{fi}_0", f.a.type)
      stmts.append(AssignStmt(iv0.name, f"({em.ctype(f.a.type)})({em.expr(f.init)})", decl_type=f.a.type))
      init_vars.append(iv0)
      for ci, cy in enumerate(f.carries):
        ivc = ir.Var(f"{tag_prefix}_{fi}_{1 + ci}", cy.a.type)
        ci_lit = em.expr(cy.init) if cy.init is not None else c_zero_literal(em, cy.a.type)
        stmts.append(AssignStmt(ivc.name, f"({em.ctype(cy.a.type)})({ci_lit})", decl_type=cy.a.type))
        init_vars.append(ivc)
      comb = FoldCombineStmt(f, info, tuple(init_vars), tuple(f_accs))
      if has_var is not None:
        stmts.append(IfBranch(has_var, (comb,)))
      else:
        stmts.append(comb)
      for av, iv in zip(f_accs, init_vars, strict=True):
        stmts.append(AssignStmt(av.name, iv.name))

    res_vars = [f.result, *(cy.result for cy in f.carries)]
    for rv, av in zip(res_vars, f_accs, strict=True):
      ct = em.ctype(rv.type)
      if rv.uid in bcast_uids:
        stmts.append(AssignStmt(rv.name, f"({ct}){av.name}"))
      else:
        stmts.append(AssignStmt(rv.name, f"({ct}){av.name}", decl_type=rv.type, const=True))
      bound_uids.add(rv.uid)
  return stmts, bound_uids


def _named_combine_stmts(
  f: ir.Fold,
  info: FoldMonoidInfo,
  acc_vars: list[ir.Var],
  rhs_vars: list[ir.Var],
  lhs_names: list[str],
  rhs_names: list[str],
  dst_names: list[str],
) -> tuple[KernelStmt, ...]:
  out: list[KernelStmt] = []
  for av, ln in zip(acc_vars, lhs_names, strict=True):
    out.append(AssignStmt(av.name, ln))
  for rv, rn in zip(rhs_vars, rhs_names, strict=True):
    out.append(AssignStmt(rv.name, rn))
  out.append(FoldCombineStmt(f, info, tuple(acc_vars), tuple(rhs_vars)))
  for dn, av in zip(dst_names, acc_vars, strict=True):
    out.append(AssignStmt(dn, av.name))
  return tuple(out)


# ---------------------------------------------------------------------------
# 1. Generalized ColumnReduce Kernel (CUDA)
# ---------------------------------------------------------------------------


def column_reduce_geometry(plan: ir.ColumnReducePlan) -> tuple[int, int]:
  return (32 if plan.partitions > 1 else 4), 256


def build_column_reduce_kernel_fn(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  column_reduce_geometry_fn=None,
  *,
  target: TargetProfile | None = None,
) -> tuple[KernelFn, list[ir.Var], list[ir.Var], set[int]]:
  """Lower a generalized ``ColumnReducePlan`` into a typed :class:`KernelFn`."""
  plan = loop.column_reduce
  assert plan is not None
  red = plan.reduce
  folds = red.folds
  infos = [analyze_fold_monoid(f, red_indices=red.index, red_shape=red.shape, red_body=red.body) for f in folds]
  has_unseeded = any(not info.has_safe_identity for info in infos)

  geom_fn = column_reduce_geometry if column_reduce_geometry_fn is None else column_reduce_geometry_fn
  cols, threads = geom_fn(plan)
  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  for v in free:
    em.ctype(v.type.elt if isinstance(v.type, BufType) else v.type)
  for f in folds:
    em.ctype(f.a.type)
    for cy in f.carries:
      em.ctype(cy.a.type)

  params = _std_params(scalars, bufs)
  col = plan.column_index
  body: list[KernelStmt] = [
    BuiltinThreadIds(need_tid=True, tid_name="tid"),
    AssignStmt(
      col.name,
      f"((long long)blockIdx.x / {plan.partitions}) * {cols} + tid % {cols}",
      decl_type=Int64,
      const=True,
    ),
    AssignStmt("live", f"{col.name} < {em.expr(plan.columns)}", decl_type=Bool, const=True),
  ]

  empty_errs = [f.empty for f in folds if f.empty is not None]
  if empty_errs:
    dims_chk = [em.expr(size) for size in red.shape]
    count_chk = " * ".join(f"(long long)({size})" for size in dims_chk)
    body.append(
      IfBranch(
        f"({count_chk}) <= 0LL",
        (FailCheckStmt(empty_errs[0], guard_expr="tid == 0 && live", do_return=True),),
      )
    )

  declared: set[int] = {col.uid}
  if plan.before:
    body.append(LocalDeclsForIR(tuple(plan.before), frozenset(declared)))
    declared |= set(defined_vars(plan.before))

  acc_vars: list[list[ir.Var]] = []
  sh_names: list[list[str]] = []
  for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
    st_types = [f.a.type, *(cy.a.type for cy in f.carries)]
    f_accs: list[ir.Var] = []
    f_sh: list[str] = []
    for si, st_t in enumerate(st_types):
      av = ir.Var(f"acc_{fi}_{si}", st_t)
      sh = f"partial_{fi}_{si}"
      init_lit = (
        c_identity_literal(em, info.primitive_op, st_t)  # type: ignore[arg-type]
        if info.has_safe_identity
        else c_zero_literal(em, st_t)
      )
      body.append(ScalarDecl(av, raw_c_init=init_lit))
      body.append(SharedArrayDecl(sh, st_t, count=threads))
      f_accs.append(av)
      f_sh.append(sh)
    acc_vars.append(f_accs)
    sh_names.append(f_sh)

  has_checks = any(isinstance(t, ir.Check) for t in (*plan.before, *red.body))
  if has_unseeded:
    body.append(AssignStmt("parakeet_has", "0", decl_type=Int32))
    body.append(SharedArrayDecl("parakeet_sh_has", Int32, count=threads))
  if has_checks:
    body.extend(
      (
        AssignStmt("parakeet_col_failed", "false", decl_type=Bool),
        SharedArrayDecl("parakeet_blk_fail", Int32, count=None),
        IfBranch("tid == 0", (AssignStmt("parakeet_blk_fail", "0"),)),
        SyncThreads(IssueScope.CTA),
      )
    )

  # Build inner reduction body
  inner_body: list[KernelStmt] = [
    LocalDeclsForIR(tuple(red.body), frozenset(declared | {v.uid for v in red.index})),
    IRStmtBlock(tuple(red.body)),
  ]
  for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
    st_exprs = [f.value, *(cy.value for cy in f.carries)]
    f_accs = acc_vars[fi]
    rhs_vars: list[ir.Var] = []
    for si, (av, se) in enumerate(zip(f_accs, st_exprs, strict=True)):
      rv = ir.Var(f"parakeet_cv_{fi}_{si}", av.type)
      inner_body.append(AssignStmt(rv.name, f"({em.ctype(av.type)})({em.expr(se)})", decl_type=av.type, const=True))
      rhs_vars.append(rv)
    if not has_unseeded or info.has_safe_identity:
      inner_body.append(FoldCombineStmt(f, info, tuple(f_accs), tuple(rhs_vars)))
    else:
      inner_body.append(
        IfBranch(
          "!parakeet_has",
          tuple(AssignStmt(av.name, rv.name) for av, rv in zip(f_accs, rhs_vars, strict=True)),
          (FoldCombineStmt(f, info, tuple(f_accs), tuple(rhs_vars)),),
        )
      )
  if has_unseeded:
    inner_body.append(AssignStmt("parakeet_has", "1"))

  loop_stmts: list[KernelStmt] = []
  if plan.partitions > 1:
    # Contiguous row chunk per partition so each CTA sweeps contiguous rows in L2 for all combiners.
    dims = [em.expr(size) for size in red.shape]
    count = " * ".join(f"(long long)({size})" for size in dims)
    group = threads // cols
    p_c = plan.partitions
    loop_stmts.extend(
      (
        AssignStmt("parakeet_col_total", count, decl_type=Int64, const=True),
        AssignStmt(
          "parakeet_col_chunk",
          f"(((parakeet_col_total + {p_c - 1}) / {p_c} + {group - 1}) / {group}) * {group}",
          decl_type=Int64,
          const=True,
        ),
        AssignStmt(
          "parakeet_col_base",
          f"(blockIdx.x % {p_c}) * parakeet_col_chunk",
          decl_type=Int64,
          const=True,
        ),
        AssignStmt(
          "parakeet_col_end",
          "(parakeet_col_base + parakeet_col_chunk < parakeet_col_total) "
          "? (parakeet_col_base + parakeet_col_chunk) : parakeet_col_total",
          decl_type=Int64,
          const=True,
        ),
        ForLoop(
          var="flat",
          start=f"parakeet_col_base + tid / {cols}",
          stop="parakeet_col_end",
          step=str(group),
          declare_var=True,
          var_type=Int64,
          body=(UnravelCoordsStmt("flat", tuple(red.index), tuple(red.shape)), *inner_body),
        ),
      )
    )
  else:
    cur_body: tuple[KernelStmt, ...] = tuple(inner_body)
    for axis in reversed(range(len(red.index))):
      index, size = red.index[axis], red.shape[axis]
      inner = axis == len(red.index) - 1
      begin = f"tid / {cols}" if inner else "0"
      step = str(threads // cols) if inner else "1"
      cur_body = (
        ForLoop(
          var=index,
          start=begin,
          stop=size,
          step=step,
          declare_var=True,
          var_type=Int64,
          body=cur_body,
        ),
      )
    loop_stmts.append(cur_body[0])

  live_block = IfBranch("live", (IRStmtBlock(tuple(plan.before)), *loop_stmts))
  if has_checks:
    body.append(
      CheckGuardBlock(
        fail_label="parakeet_col_fail",
        fail_flag_var="parakeet_col_failed",
        blk_fail_smem="parakeet_blk_fail",
        body=(live_block,),
        atomic_blk_fail=False,
      )
    )
  else:
    body.append(live_block)

  for fi, f_accs in enumerate(acc_vars):
    for si, av in enumerate(f_accs):
      body.append(AssignStmt(f"{sh_names[fi][si]}[tid]", av.name))
  if has_unseeded:
    body.append(AssignStmt("parakeet_sh_has[tid]", "parakeet_has"))

  body.append(SyncThreads(IssueScope.CTA))

  # Shared-memory tree reduction over delta = threads // 2 .. cols
  tree_inner: list[KernelStmt] = []
  if has_unseeded:
    tree_inner.append(AssignStmt("parakeet_ohas", "parakeet_sh_has[tid + delta]", decl_type=Int32, const=True))
    ohas_body: list[KernelStmt] = []
    for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
      f_accs = acc_vars[fi]
      o_vars: list[ir.Var] = []
      for si, av in enumerate(f_accs):
        ov = ir.Var(f"parakeet_co_{fi}_{si}", av.type)
        ohas_body.append(AssignStmt(ov.name, f"{sh_names[fi][si]}[tid + delta]", decl_type=av.type, const=True))
        o_vars.append(ov)
      if info.has_safe_identity:
        ohas_body.append(FoldCombineStmt(f, info, tuple(f_accs), tuple(o_vars)))
      else:
        ohas_body.append(
          IfBranch(
            "!parakeet_has",
            tuple(AssignStmt(av.name, ov.name) for av, ov in zip(f_accs, o_vars, strict=True)),
            (FoldCombineStmt(f, info, tuple(f_accs), tuple(o_vars), index_tiebreak=True),),
          )
        )
      for si, av in enumerate(f_accs):
        ohas_body.append(AssignStmt(f"{sh_names[fi][si]}[tid]", av.name))
    ohas_body.append(AssignStmt("parakeet_has", "1"))
    ohas_body.append(AssignStmt("parakeet_sh_has[tid]", "1"))
    tree_inner.append(IfBranch("parakeet_ohas", tuple(ohas_body)))
  else:
    for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
      f_accs = acc_vars[fi]
      o_vars = []
      for si, av in enumerate(f_accs):
        ov = ir.Var(f"parakeet_co_{fi}_{si}", av.type)
        tree_inner.append(AssignStmt(ov.name, f"{sh_names[fi][si]}[tid + delta]", decl_type=av.type, const=True))
        o_vars.append(ov)
      tree_inner.append(FoldCombineStmt(f, info, tuple(f_accs), tuple(o_vars)))
      for si, av in enumerate(f_accs):
        tree_inner.append(AssignStmt(f"{sh_names[fi][si]}[tid]", av.name))

  body.append(
    ForLoop(
      var="delta",
      start=str(threads // 2),
      stop=str(cols),
      step="/= 2",
      declare_var=True,
      var_type=Int32,
      inclusive=True,
      unroll=True,
      body=(IfBranch("tid < delta", tuple(tree_inner)), SyncThreads(IssueScope.CTA)),
    )
  )

  # Epilogue on tid < cols && live
  init_stmts, bound_uids = _fold_init_combine_stmts(
    em,
    folds,
    infos,
    acc_vars,
    has_var="parakeet_has" if has_unseeded else None,
    tag_prefix="parakeet_ci",
  )
  declared |= bound_uids
  epilogue = (
    [replace(t, atomic="add") if isinstance(t, ir.Store) else t for t in plan.after]
    if plan.partitions > 1
    else list(plan.after)
  )
  ep_cond = f"tid < {cols} && live && !parakeet_blk_fail" if has_checks else f"tid < {cols} && live"
  body.append(
    IfBranch(
      ep_cond,
      (*init_stmts, LocalDeclsForIR(tuple(plan.after), frozenset(declared)), IRStmtBlock(tuple(epilogue))),
    )
  )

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
  contract = LaunchContract.from_params(
    params,
    threads_per_block=threads,
    grid_shape_meta=(("c", plan.partitions), dim),
    extra_meta=meta,
  )
  fn = KernelFn(
    name="parakeet_kernel",
    params=params,
    body=tuple(body),
    launch_contract=contract,
    target=target,
    zero_trip_guarded=True,
    use_launch_bounds=False,
  )
  written = {s.buf.uid for s in (*red.body, *plan.after) if isinstance(s, ir.Store)}
  return fn, scalars, bufs, written


def generate_column_reduce_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  *,
  target: TargetProfile | None = None,
) -> KernelPlan:
  """Generate a CUDA column-reduce kernel (all combiners) verified through ``KernelIR``."""
  fn, scalars, bufs, written = build_column_reduce_kernel_fn(loop, free, em, column_reduce_geometry, target=target)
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


def generate_column_reduce_cuda_kernel_general(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  column_reduce_geometry_fn=None,
  emit_decl_locals=None,
  *,
  target: TargetProfile | None = None,
) -> KernelPlan:
  """Generalized CUDA column-reduce kernel lowered and verified through ``KernelIR``."""
  _ = emit_decl_locals
  fn, scalars, bufs, written = build_column_reduce_kernel_fn(
    loop, free, em, column_reduce_geometry_fn or column_reduce_geometry, target=target
  )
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


# ---------------------------------------------------------------------------
# 2. Unified Warp / Metal Simdgroup Row-Pipeline Kernel (CUDA + Metal)
# ---------------------------------------------------------------------------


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


def build_warp_reduce_kernel_fn(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  *,
  is_metal: bool = False,
  max_buffers: int = 28,
  target: TargetProfile | None = None,
) -> tuple[KernelFn, list[ir.Var], list[ir.Var], set[int]] | None:
  """Lower ``WarpRowReducePlan`` into ONE shared :class:`KernelFn` targeting CUDA or Metal."""
  plan = loop.warp_reduce
  if plan is None or not plan.stages:
    return None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  if is_metal and len(bufs) > max_buffers:
    return None

  for v in free:
    t = v.type.elt if isinstance(v.type, BufType) else v.type
    if is_metal and t.name == "float64":
      return None
    em.ctype(t)
  for e in (*plan.shape, plan.k_dim):
    for x in ir.walk_expr(e):
      if isinstance(x.type, ScalarType):
        if is_metal and x.type.name == "float64":
          return None
        em.ctype(x.type)
  for st in plan.stages:
    for f in st.reduce.folds:
      for t in (f.a.type, *(cy.a.type for cy in f.carries)):
        if is_metal and t.name == "float64":
          return None
        em.ctype(t)

  if is_metal:
    scalars = sorted(scalars, key=lambda v: -v.type.itemsize)

  idx_t = "long" if is_metal else "long long"
  lit_sfx = "L" if is_metal else "LL"
  lane_zero = "0u" if is_metal else "0"

  params = _std_params(scalars, bufs)
  body: list[KernelStmt] = [
    BuiltinThreadIds(
      need_blk=True, need_tid=not is_metal, need_wid=not is_metal, need_lane=not is_metal, wid_name="parakeet_wid"
    ),
  ]

  n_div_8 = False
  k_nonempty = False
  k_unroll_iters = 0
  if not is_metal and plan.dim_hints is not None:
    nh, kh = plan.dim_hints
    n_div_8 = nh.divisible_by(8)
    k_nonempty = kh.lo >= 1
    if kh.exact is not None and 32 <= kh.exact <= 256 and kh.exact % 32 == 0:
      k_unroll_iters = kh.exact // 32

  body.extend(
    (
      AssignStmt("parakeet_N", f"({idx_t})({em.expr(plan.shape[-1])})", decl_type="idx_t", const=True),
      AssignStmt("parakeet_nb_n", f"(parakeet_N + 7{lit_sfx}) / 8{lit_sfx}", decl_type="idx_t", const=True),
      AssignStmt("parakeet_blk_n", "parakeet_blk % parakeet_nb_n", decl_type="idx_t", const=True),
      AssignStmt(
        plan.index[-1].name,
        f"parakeet_blk_n * 8{lit_sfx} + ({idx_t})parakeet_wid",
        decl_type="idx_t",
        const=True,
      ),
    )
  )
  if not n_div_8:
    body.append(ReturnGuard(f"{plan.index[-1].name} >= parakeet_N"))

  if len(plan.shape) >= 2:
    body.append(AssignStmt("parakeet_rem", "parakeet_blk / parakeet_nb_n", decl_type="idx_t"))
    for ax in range(len(plan.shape) - 2, 0, -1):
      d_e = em.expr(plan.shape[ax])
      iv = plan.index[ax]
      body.append(AssignStmt(iv.name, f"parakeet_rem % ({idx_t})({d_e})", decl_type="idx_t", const=True))
      body.append(AssignStmt("parakeet_rem", f"parakeet_rem / ({idx_t})({d_e})"))
    body.append(AssignStmt(plan.index[0].name, "parakeet_rem", decl_type="idx_t", const=True))

  declared_uids: set[int] = {v.uid for v in plan.index}
  written: set[int] = set()

  can_hoist = (
    (not is_metal)
    and (plan.epilogue is None or len(plan.epilogue.index) == 1)
    and all(
      len(st.reduce.index) == 1 and not any(isinstance(b, ir.ForRange) for b in st.reduce.body) for st in plan.stages
    )
  )
  stage_opt: list[tuple[list[ir.Assign], list[ir.Stmt], list[ir.Expr], list[list[ir.Expr]]]] | None = None
  ep_opt: tuple[list[ir.Assign], list[ir.Stmt]] | None = None
  if can_hoist:
    from .. import config

    use_recip_hoist = bool(config.tensor_cores or config.fast_math)
    _all_w, stage_opt, ep_opt = hoist_warp_reduce_plan(plan, {v.uid for v in free}, use_recip_hoist=use_recip_hoist)

  # Emit stage-0 prelude BEFORE evaluating parakeet_K and empty-reduction check
  if plan.stages[0].before:
    body.append(LocalDeclsForIR(tuple(plan.stages[0].before), frozenset(declared_uids)))
    body.append(IRStmtBlock(tuple(plan.stages[0].before)))
    declared_uids |= set(defined_vars(plan.stages[0].before))

  body.append(AssignStmt("parakeet_K", f"({idx_t})({em.expr(plan.k_dim)})", decl_type="idx_t", const=True))
  empty_errs = [f.empty for st in plan.stages for f in st.reduce.folds if f.empty is not None]
  if empty_errs and not k_nonempty:
    body.append(
      IfBranch(
        f"parakeet_K <= 0{lit_sfx}",
        (FailCheckStmt(empty_errs[0], guard_expr=f"parakeet_lane == {lane_zero}", do_return=True),),
      )
    )

  for si, stage in enumerate(plan.stages):
    red = stage.reduce
    folds = red.folds
    infos = [analyze_fold_monoid(f, red_indices=red.index, red_shape=red.shape, red_body=red.body) for f in folds]
    is_ordered = any(not info.commutative and not info.is_witnessed_arg for info in infos)
    has_unseeded = is_ordered or any(not info.has_safe_identity for info in infos)
    multi_axis = len(red.index) > 1

    if si > 0 and stage.before:
      body.append(LocalDeclsForIR(tuple(stage.before), frozenset(declared_uids)))
      body.append(IRStmtBlock(tuple(stage.before)))
      declared_uids |= set(defined_vars(stage.before))

    if stage_opt is not None:
      stage_hoisted, red_body_opt, fold_vals_opt, carry_vals_opt = stage_opt[si]
      if stage_hoisted:
        body.append(LocalDeclsForIR(tuple(stage_hoisted), frozenset(declared_uids)))
        body.append(IRStmtBlock(tuple(stage_hoisted)))
        declared_uids |= {h.var.uid for h in stage_hoisted}
    else:
      red_body_opt = red.body
      fold_vals_opt = [f.value for f in folds]
      carry_vals_opt = [[cy.value for cy in f.carries] for f in folds]

    acc_vars: list[list[ir.Var]] = []
    for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
      st_types = [f.a.type, *(cy.a.type for cy in f.carries)]
      f_accs: list[ir.Var] = []
      for ci, st_t in enumerate(st_types):
        av = ir.Var(f"parakeet_acc_{si}_{fi}_{ci}", st_t)
        init_lit = (
          c_identity_literal(em, info.primitive_op, st_t)  # type: ignore[arg-type]
          if info.has_safe_identity
          else c_zero_literal(em, st_t)
        )
        body.append(ScalarDecl(av, raw_c_init=init_lit))
        f_accs.append(av)
      acc_vars.append(f_accs)

    has_name = f"parakeet_has_{si}"
    if has_unseeded:
      body.append(AssignStmt(has_name, "0", decl_type=Int32))

    unit_rhs_flags = [
      (not is_metal)
      and len(f.carries) == 1
      and isinstance(f.carries[0].value, ir.Const)
      and not isinstance(f.carries[0].value.value, bool)
      and float(f.carries[0].value.value) == 1.0
      for f in folds
    ]
    peel_first = (not is_metal) and (not is_ordered) and (not multi_axis) and (k_unroll_iters == 0) and has_unseeded

    def _emit_step_body(
      tag: str,
      *,
      first_peel: bool = False,
      skip_has_check: bool = False,
    ) -> list[KernelStmt]:
      stmts: list[KernelStmt] = [
        LocalDeclsForIR(tuple(red_body_opt), frozenset(declared_uids | {v.uid for v in red.index})),
        IRStmtBlock(tuple(red_body_opt)),
      ]
      for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
        f_accs = acc_vars[fi]
        st_exprs = [fold_vals_opt[fi], *carry_vals_opt[fi]]
        rhs_vars: list[ir.Var] = []
        for ci, (av, se) in enumerate(zip(f_accs, st_exprs, strict=True)):
          rv = ir.Var(f"{tag}_{si}_{fi}_{ci}", av.type)
          stmts.append(AssignStmt(rv.name, f"({em.ctype(av.type)})({em.expr(se)})", decl_type=av.type, const=True))
          rhs_vars.append(rv)
        if first_peel:
          if info.has_safe_identity:
            stmts.append(FoldCombineStmt(f, info, tuple(f_accs), tuple(rhs_vars), unit_rhs=unit_rhs_flags[fi]))
          else:
            for av, rv in zip(f_accs, rhs_vars, strict=True):
              stmts.append(AssignStmt(av.name, rv.name))
        elif skip_has_check or not has_unseeded or info.has_safe_identity:
          stmts.append(FoldCombineStmt(f, info, tuple(f_accs), tuple(rhs_vars), unit_rhs=unit_rhs_flags[fi]))
        else:
          stmts.append(
            IfBranch(
              f"!{has_name}",
              tuple(AssignStmt(av.name, rv.name) for av, rv in zip(f_accs, rhs_vars, strict=True)),
              (FoldCombineStmt(f, info, tuple(f_accs), tuple(rhs_vars), unit_rhs=unit_rhs_flags[fi]),),
            )
          )
      if first_peel or (has_unseeded and not skip_has_check):
        stmts.append(AssignStmt(has_name, "1"))
      return stmts

    written |= {s.buf.uid for s in ir.walk_stmts(red_body_opt) if isinstance(s, ir.Store)}

    if peel_first:
      k_var = red.index[0]
      body.append(
        IfBranch(
          f"({idx_t})parakeet_lane < parakeet_K",
          (
            AssignStmt(k_var.name, f"({idx_t})parakeet_lane", decl_type="idx_t", const=True),
            *_emit_step_body("parakeet_val0", first_peel=True),
          ),
        )
      )
      has_inner_loop = any(isinstance(st, ir.ForRange) for st in ir.walk_stmts(red.body))
      body.append(
        ForLoop(
          var=k_var,
          start=f"({idx_t})parakeet_lane + 32{lit_sfx}",
          stop="parakeet_K",
          step=f"32{lit_sfx}",
          declare_var=True,
          var_type=Int64,
          unroll=None if has_inner_loop else 4,
          body=tuple(_emit_step_body("parakeet_val", skip_has_check=True)),
        )
      )
    else:
      step_stmts = _emit_step_body("parakeet_val")
      if is_ordered:
        body.extend(
          (
            AssignStmt(f"parakeet_ch_{si}", f"(parakeet_K + 31{lit_sfx}) / 32{lit_sfx}", decl_type="idx_t", const=True),
            AssignStmt(
              f"parakeet_ks_{si}",
              f"({idx_t})parakeet_lane * parakeet_ch_{si}",
              decl_type="idx_t",
              const=True,
            ),
            AssignStmt(
              f"parakeet_ke_{si}",
              f"(parakeet_ks_{si} + parakeet_ch_{si}) < parakeet_K ? (parakeet_ks_{si} + parakeet_ch_{si}) : parakeet_K",
              decl_type="idx_t",
              const=True,
            ),
          )
        )
        if multi_axis:
          body.append(
            ForLoop(
              var="parakeet_flat",
              start=f"parakeet_ks_{si}",
              stop=f"parakeet_ke_{si}",
              step="1",
              declare_var=True,
              body=(UnravelCoordsStmt("parakeet_flat", tuple(red.index), tuple(red.shape)), *step_stmts),
            )
          )
        else:
          body.append(
            ForLoop(
              var=red.index[0],
              start=f"parakeet_ks_{si}",
              stop=f"parakeet_ke_{si}",
              step="1",
              declare_var=True,
              body=tuple(step_stmts),
            )
          )
      elif not multi_axis and k_unroll_iters > 0:
        k_var = red.index[0]
        has_inner_loop = any(isinstance(st, ir.ForRange) for st in ir.walk_stmts(red.body))
        body.append(
          ForLoop(
            var="parakeet_ki",
            start="0",
            stop=str(k_unroll_iters),
            step="1",
            declare_var=True,
            var_type=Int32,
            unroll=None if has_inner_loop else True,
            body=(
              AssignStmt(
                k_var.name,
                f"({idx_t})parakeet_ki * 32{lit_sfx} + ({idx_t})parakeet_lane",
                decl_type="idx_t",
                const=True,
              ),
              *step_stmts,
            ),
          )
        )
      elif multi_axis:
        body.append(
          ForLoop(
            var="parakeet_flat",
            start=f"({idx_t})parakeet_lane",
            stop="parakeet_K",
            step=f"32{lit_sfx}",
            declare_var=True,
            body=(UnravelCoordsStmt("parakeet_flat", tuple(red.index), tuple(red.shape)), *step_stmts),
          )
        )
      else:
        body.append(
          ForLoop(
            var=red.index[0],
            start=f"({idx_t})parakeet_lane",
            stop="parakeet_K",
            step=f"32{lit_sfx}",
            declare_var=True,
            body=tuple(step_stmts),
          )
        )

    # 5-step subgroup shuffle reduction
    body.append(
      WarpShuffleReduce(
        folds=tuple(folds),
        infos=tuple(infos),
        acc_vars=tuple(tuple(fa) for fa in acc_vars),
        has_var=has_name if has_unseeded else None,
        ordered=is_ordered,
        subgroup_size=32,
        stage_idx=si,
      )
    )

    bcast_uids = {bv.uid for bv in stage.broadcast_vars}
    for bv in stage.broadcast_vars:
      if bv.uid not in declared_uids:
        body.append(ScalarDecl(bv))
        declared_uids.add(bv.uid)

    init_stmts, fold_res_uids = _fold_init_combine_stmts(
      em,
      folds,
      infos,
      acc_vars,
      has_var=has_name if has_unseeded else None,
      tag_prefix=f"parakeet_init_{si}",
      bcast_uids=bcast_uids,
    )
    body.append(
      ScopeGuard(
        IssueScope.LANE,
        (
          *init_stmts,
          LocalDeclsForIR(tuple(stage.after), frozenset(declared_uids | fold_res_uids)),
          IRStmtBlock(tuple(stage.after)),
        ),
        lane_id=0,
      )
    )
    if stage.broadcast_vars:
      body.append(WarpShuffleBroadcast(tuple(stage.broadcast_vars), src_lane=0))
    written |= {s.buf.uid for s in ir.walk_stmts(stage.after) if isinstance(s, ir.Store)}

  # Optional trailing coalesced row epilogue
  if plan.epilogue is not None:
    ep = plan.epilogue
    if ep_opt is not None:
      ep_hoisted, ep_body = ep_opt
      if ep_hoisted:
        body.append(LocalDeclsForIR(tuple(ep_hoisted), frozenset(declared_uids)))
        body.append(IRStmtBlock(tuple(ep_hoisted)))
        declared_uids |= {h.var.uid for h in ep_hoisted}
    else:
      ep_body = [t for t in ep.body if not (isinstance(t, ir.ReleaseScope) and t.scope is ep.scope)]
    ep_stmts: tuple[KernelStmt, ...] = (
      LocalDeclsForIR(tuple(ep_body), frozenset(declared_uids | {v.uid for v in ep.index})),
      IRStmtBlock(tuple(ep_body)),
    )
    if len(ep.index) > 1:
      body.append(
        ForLoop(
          var="parakeet_flat",
          start=f"({idx_t})parakeet_lane",
          stop="parakeet_K",
          step=f"32{lit_sfx}",
          declare_var=True,
          body=(UnravelCoordsStmt("parakeet_flat", tuple(ep.index), tuple(ep.shape)), *ep_stmts),
        )
      )
    elif k_unroll_iters > 0:
      ep_k = ep.index[0]
      body.append(
        ForLoop(
          var="parakeet_ki",
          start="0",
          stop=str(k_unroll_iters),
          step="1",
          declare_var=True,
          var_type=Int32,
          unroll=True,
          body=(
            AssignStmt(
              ep_k.name,
              f"({idx_t})parakeet_ki * 32{lit_sfx} + ({idx_t})parakeet_lane",
              decl_type="idx_t",
              const=True,
            ),
            *ep_stmts,
          ),
        )
      )
    else:
      body.append(
        ForLoop(
          var=ep.index[0],
          start=f"({idx_t})parakeet_lane",
          stop="parakeet_K",
          step=f"32{lit_sfx}",
          declare_var=True,
          body=ep_stmts,
        )
      )
    written |= {s.buf.uid for s in ir.walk_stmts(ep_body) if isinstance(s, ir.Store)}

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
  contract = LaunchContract.from_params(
    params,
    threads_per_block=256,
    grid_shape_meta=tuple(shape_meta),
    extra_meta=tiled_info,
  )
  fn = KernelFn(
    name="parakeet_kernel",
    params=params,
    body=tuple(body),
    launch_contract=contract,
    target=target,
    zero_trip_guarded=True,
    use_launch_bounds=False,
  )
  return fn, scalars, bufs, {v.uid for v in bufs if v.uid in written}


def generate_warp_reduce_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  *,
  target: TargetProfile | None = None,
) -> KernelPlan | None:
  """Generate a CUDA 1-warp-per-row coalesced row-pipeline kernel (all combiners) via ``KernelIR``."""
  built = build_warp_reduce_kernel_fn(loop, free, em, is_metal=False, target=target)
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


def generate_warp_reduce_cuda_kernel_general(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  emit_decl_locals=None,
  *,
  target: TargetProfile | None = None,
) -> KernelPlan | None:
  """Generate a generalized CUDA 1-warp-per-row coalesced row-pipeline kernel via ``KernelIR``."""
  _ = emit_decl_locals
  return generate_warp_reduce_cuda_kernel(loop, free, em, prelude, target=target)


def generate_warp_reduce_metal_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  *,
  max_buffers: int = 28,
  target: TargetProfile | None = None,
) -> KernelPlan | None:
  """Generate a Metal 1-simdgroup-per-row coalesced row-pipeline kernel via ``KernelIR``."""
  built = build_warp_reduce_kernel_fn(loop, free, em, is_metal=True, max_buffers=max_buffers, target=target)
  if built is None:
    return None
  fn, scalars, bufs, written = built
  return emit_metal_kernel_plan(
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


# ---------------------------------------------------------------------------
# 3. SMEM-Privatized 2-D Row-Indexed Atomic Scatter Kernel (CUDA)
# ---------------------------------------------------------------------------


def _extract_linear_col_index(
  idx: ir.Expr, col_uid: int, row_defined: set[int]
) -> tuple[ir.Expr, ir.Expr, ir.Expr | None] | None:
  """Match ``base + dest_row * stride + col_var`` (commutatively)."""

  def _uses(e: ir.Expr, uid: int) -> bool:
    return any(isinstance(x, ir.Var) and x.uid == uid for x in ir.walk_expr(e))

  terms: list[ir.Expr] = []

  def _collect(e: ir.Expr) -> None:
    if isinstance(e, ir.Prim) and e.op == "add":
      _collect(e.args[0])
      _collect(e.args[1])
    else:
      terms.append(e)

  _collect(idx)
  col_idx = -1
  for i, t in enumerate(terms):
    if isinstance(t, ir.Var) and t.uid == col_uid:
      if col_idx >= 0:
        return None
      col_idx = i
  if col_idx < 0:
    return None
  rest = [t for i, t in enumerate(terms) if i != col_idx]
  if any(_uses(t, col_uid) for t in rest):
    return None

  mul_idx = -1
  dest_row: ir.Expr | None = None
  stride: ir.Expr | None = None
  for i, t in enumerate(rest):
    if isinstance(t, ir.Prim) and t.op == "mul":
      a, b = t.args
      a_inv = isinstance(a, ir.Const) or (isinstance(a, ir.Var) and a.uid not in row_defined)
      b_inv = isinstance(b, ir.Const) or (isinstance(b, ir.Var) and b.uid not in row_defined)
      if b_inv and not a_inv:
        mul_idx, dest_row, stride = i, a, b
        break
      if a_inv and not b_inv:
        mul_idx, dest_row, stride = i, b, a
        break
  if mul_idx < 0 or dest_row is None or stride is None:
    return None
  base_terms = [t for i, t in enumerate(rest) if i != mul_idx]
  base_off: ir.Expr | None = None
  for bt in base_terms:
    base_off = bt if base_off is None else ir.Prim("add", (base_off, bt), bt.type)
  return dest_row, stride, base_off


def _infer_row_bound(dest_row: ir.Expr, row_stmts: list[ir.Stmt], free_scalar_uids: set[int]) -> ir.Expr | None:
  """Infer a loop-invariant upper bound ``V`` such that ``0 <= dest_row < V``."""
  if not isinstance(dest_row, ir.Var):
    return None
  dr_uid = dest_row.uid

  def _is_inv(e: ir.Expr) -> bool:
    return isinstance(e, ir.Const) or (isinstance(e, ir.Var) and e.uid in free_scalar_uids)

  def _check_lt(cond: ir.Expr) -> ir.Expr | None:
    if isinstance(cond, ir.Prim) and cond.op == "and":
      return _check_lt(cond.args[0]) or _check_lt(cond.args[1])
    if (
      isinstance(cond, ir.Prim)
      and cond.op == "lt"
      and isinstance(cond.args[0], ir.Var)
      and cond.args[0].uid == dr_uid
      and _is_inv(cond.args[1])
    ):
      return cond.args[1]
    return None

  assigns: dict[int, ir.Expr] = {}
  for s in row_stmts:
    if isinstance(s, ir.Check):
      v = _check_lt(s.cond)
      if v is not None:
        return v
    elif isinstance(s, ir.Assign):
      assigns[s.var.uid] = s.value

  rhs = assigns.get(dr_uid)
  if isinstance(rhs, ir.Prim):
    if rhs.op == "mod" and _is_inv(rhs.args[1]):
      return rhs.args[1]
    if rhs.op == "sub" and isinstance(rhs.args[1], ir.Prim) and rhs.args[1].op == "mul":
      ma, mb = rhs.args[1].args
      for cand_q, cand_v in ((ma, mb), (mb, ma)):
        if _is_inv(cand_v) and isinstance(cand_q, ir.Var):
          qrhs = assigns.get(cand_q.uid)
          if (
            isinstance(qrhs, ir.Prim)
            and qrhs.op == "floordiv"
            and repr(qrhs.args[0]) == repr(rhs.args[0])
            and repr(qrhs.args[1]) == repr(cand_v)
          ):
            return cand_v
  return None


def generate_row_scatter_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  *,
  disjoint_ro: bool = False,
  written_set: set[int] | None = None,
  sm_count: int = 0,
  target: TargetProfile | None = None,
) -> KernelPlan | None:
  """Lower an SMEM-privatized column-tiled 2-D row atomic scatter kernel via ``KernelIR``."""
  from .cuda import match_grid_stride_map

  gs = match_grid_stride_map(loop)
  if gs is None:
    return None
  gs_kind, gs_iv, gs_row, gs_w, gs_inner = gs
  stmts = [s for s in gs_inner if not isinstance(s, (ir.Comment, ir.ReleaseScope))]
  if not stmts or any(not isinstance(s, (ir.Assign, ir.Check, ir.Store)) for s in stmts):
    return None
  stores = [s for s in stmts if isinstance(s, ir.Store)]
  if len(stores) != 1 or stores[-1] is not stmts[-1]:
    return None
  st_store = stores[0]
  if not st_store.atomic:
    return None
  elt = st_store.buf.type.elt
  if elt.name != "float32":
    return None

  ident_expr: ir.Expr | None = None
  if st_store.atomic == "fold" and st_store.atomic_fold is not None:
    minfo = analyze_fold_monoid(st_store.atomic_fold)
    if (
      minfo is None
      or not minfo.associative
      or not minfo.commutative
      or not minfo.has_safe_identity
      or st_store.atomic_fold.init is None
    ):
      return None
    ident_expr = st_store.atomic_fold.init
  else:
    op = canonical_atomic_op(st_store.atomic)
    if op is None:
      return None
    try:
      ident_expr = fold_identity(op, elt)
    except Exception:  # noqa: BLE001
      return None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  free_scalar_uids = {v.uid for v in scalars}

  def _is_inv_scalar(e: ir.Expr) -> bool:
    return isinstance(e, ir.Const) or (isinstance(e, ir.Var) and e.uid in free_scalar_uids)

  row_var: ir.Var
  col_var: ir.Var
  c_expr: ir.Expr
  body_stmts: list[ir.Stmt]

  if gs_kind == "chunk":
    if gs_row is None or gs_w is None or not _is_inv_scalar(gs_w):
      return None
    row_var, col_var, c_expr = gs_row, gs_iv, gs_w
    flat_aliases: set[int] = set()
    body_stmts = []
    for s in stmts[:-1]:
      if isinstance(s, ir.Assign):
        v = s.value
        if (
          isinstance(v, ir.Prim)
          and v.op == "add"
          and (
            (
              isinstance(v.args[1], ir.Var)
              and v.args[1].uid == col_var.uid
              and isinstance(v.args[0], ir.Prim)
              and v.args[0].op == "mul"
              and {repr(v.args[0].args[0]), repr(v.args[0].args[1])} == {repr(row_var), repr(c_expr)}
            )
            or (
              isinstance(v.args[0], ir.Var)
              and v.args[0].uid == col_var.uid
              and isinstance(v.args[1], ir.Prim)
              and v.args[1].op == "mul"
              and {repr(v.args[1].args[0]), repr(v.args[1].args[1])} == {repr(row_var), repr(c_expr)}
            )
          )
        ):
          flat_aliases.add(s.var.uid)
          body_stmts.append(s)
          continue
        if (
          isinstance(v, ir.Prim)
          and v.op == "floordiv"
          and isinstance(v.args[0], ir.Var)
          and v.args[0].uid in flat_aliases
          and repr(v.args[1]) == repr(c_expr)
        ):
          body_stmts.append(ir.Assign(s.var, row_var))
          continue
      body_stmts.append(s)
  elif gs_kind == "flat":
    flat_uids = {gs_iv.uid}
    found_row: ir.Var | None = None
    found_col: ir.Var | None = None
    found_c: ir.Expr | None = None
    rebuilt: list[ir.Stmt] = []
    for s in stmts[:-1]:
      if isinstance(s, ir.Assign):
        v = s.value
        if isinstance(v, ir.Var) and v.uid in flat_uids:
          flat_uids.add(s.var.uid)
          continue
        if (
          found_row is None
          and isinstance(v, ir.Prim)
          and v.op == "floordiv"
          and isinstance(v.args[0], ir.Var)
          and v.args[0].uid in flat_uids
          and _is_inv_scalar(v.args[1])
        ):
          found_row = s.var
          found_c = v.args[1]
          continue
        if found_row is not None and found_col is None and found_c is not None:
          if (
            isinstance(v, ir.Prim)
            and v.op == "mod"
            and isinstance(v.args[0], ir.Var)
            and v.args[0].uid in flat_uids
            and repr(v.args[1]) == repr(found_c)
          ):
            found_col = s.var
            continue
          if (
            isinstance(v, ir.Prim)
            and v.op == "sub"
            and isinstance(v.args[0], ir.Var)
            and v.args[0].uid in flat_uids
            and isinstance(v.args[1], ir.Prim)
            and v.args[1].op == "mul"
            and {repr(v.args[1].args[0]), repr(v.args[1].args[1])} == {repr(found_row), repr(found_c)}
          ):
            found_col = s.var
            continue
      rebuilt.append(s)
    if found_row is None or found_col is None or found_c is None:
      return None
    row_var, col_var, c_expr = found_row, found_col, found_c
    used_in_rest = {
      x.uid
      for st_r in (*rebuilt, st_store)
      for e_r in ir.stmt_exprs(st_r)
      for x in ir.walk_expr(e_r)
      if isinstance(x, ir.Var)
    }
    flat_expr = ir.Prim("add", (ir.Prim("mul", (row_var, c_expr), row_var.type), col_var), row_var.type)
    prefix_flats: list[ir.Stmt] = []
    if gs_iv.uid in used_in_rest:
      prefix_flats.append(ir.Assign(gs_iv, flat_expr))
    for s in stmts[:-1]:
      if isinstance(s, ir.Assign) and s.var.uid in flat_uids and s.var.uid != gs_iv.uid and s.var.uid in used_in_rest:
        prefix_flats.append(ir.Assign(s.var, flat_expr))
    body_stmts = [*prefix_flats, *rebuilt]
  else:
    return None

  col_dep: set[int] = {col_var.uid}
  row_stmts: list[ir.Stmt] = []
  col_stmts: list[ir.Stmt] = []
  for s in body_stmts:
    uses_col = any(isinstance(x, ir.Var) and x.uid in col_dep for e in ir.stmt_exprs(s) for x in ir.walk_expr(e))
    if uses_col:
      col_stmts.append(s)
      if isinstance(s, ir.Assign):
        col_dep.add(s.var.uid)
    else:
      row_stmts.append(s)

  if any(isinstance(s, ir.Check) for s in col_stmts):
    return None
  if any(
    isinstance(e_node, ir.Load) and e_node.buf.uid == st_store.buf.uid
    for s in (*body_stmts, st_store)
    for e_root in ir.stmt_exprs(s)
    for e_node in ir.walk_expr(e_root)
  ):
    return None

  row_defined = {row_var.uid} | {s.var.uid for s in row_stmts if isinstance(s, ir.Assign)}
  lin = _extract_linear_col_index(st_store.index, col_var.uid, row_defined)
  if lin is None:
    return None
  dest_row_expr, c_stride_expr, base_off_expr = lin
  if any(isinstance(x, ir.Var) and x.uid in col_dep for x in ir.walk_expr(dest_row_expr)):
    return None
  if any(isinstance(x, ir.Var) and x.uid not in free_scalar_uids for x in ir.walk_expr(c_stride_expr)):
    return None
  if base_off_expr is not None and any(
    isinstance(x, ir.Var) and x.uid not in free_scalar_uids for x in ir.walk_expr(base_off_expr)
  ):
    return None
  v_expr = _infer_row_bound(dest_row_expr, row_stmts, free_scalar_uids)
  if v_expr is None:
    return None

  # Probe atomic support before emitting
  probe_out: list[str] = []
  if not emit_cuda_atomic_store(em, st_store, em.ctype(elt), "0.0f", probe_out, ""):
    return None

  ct = em.ctype(elt)
  ident_c = em.expr(ident_expr)
  max_smem_v = 256
  row_stripes = 64 if sm_count >= 64 else 16
  rows_per_cta = 8
  threads = 32 * rows_per_cta

  wset = written_set if written_set is not None else {st_store.buf.uid}
  params = _std_params(scalars, bufs, written_set=wset, disjoint_ro=disjoint_ro)

  sh_var = ir.Var("parakeet_sh", BufType(elt))
  sh_idx_v = ir.Var("parakeet_sh_idx", Int64)
  v_var = ir.Var("parakeet_v", Int64)
  acc_var = ir.Var("parakeet_acc", elt)
  sh_arr = em.data(sh_var)

  body: list[KernelStmt] = [
    AssignStmt("parakeet_C", f"(long long)({em.expr(c_expr)})", decl_type=Int64, const=True),
    AssignStmt("parakeet_V", f"(long long)({em.expr(v_expr)})", decl_type=Int64, const=True),
    ReturnGuard("parakeet_total <= 0 || parakeet_C <= 0"),
    AssignStmt("parakeet_R", "(parakeet_total + parakeet_C - 1) / parakeet_C", decl_type=Int64, const=True),
    AssignStmt("parakeet_nb_c", "(parakeet_C + 31) / 32", decl_type=Int64, const=True),
    BuiltinThreadIds(need_blk=True, need_tid=True),
    AssignStmt("parakeet_blk_c", "parakeet_blk % parakeet_nb_c", decl_type=Int64, const=True),
    AssignStmt("parakeet_blk_r", "parakeet_blk / parakeet_nb_c", decl_type=Int64, const=True),
    AssignStmt("parakeet_tx", "parakeet_tid & 31", decl_type=Int32, const=True),
    AssignStmt("parakeet_ty", "parakeet_tid >> 5", decl_type=Int32, const=True),
    AssignStmt(
      col_var.name,
      f"({em.ctype(col_var.type)})(parakeet_blk_c * 32 + parakeet_tx)",
      decl_type=col_var.type,
      const=True,
    ),
    AssignStmt("parakeet_in_c", f"((long long){col_var.name} < parakeet_C)", decl_type=Int32, const=True),
    SharedArrayDecl(sh_arr, elt, count=max_smem_v * 32),
    SharedArrayDecl("parakeet_err", Int32, count=None),
    AssignStmt("parakeet_use_smem", f"(parakeet_V > 0 && parakeet_V <= {max_smem_v})", decl_type=Int32, const=True),
    ScopeGuard(IssueScope.CTA, (AssignStmt("parakeet_err", "0"),), lane_id=0),
    IfBranch(
      "parakeet_use_smem",
      (
        AssignStmt("parakeet_sh_n", "(int)(parakeet_V * 32)", decl_type=Int32, const=True),
        ForLoop(
          var="parakeet_si",
          start="parakeet_tid",
          stop="parakeet_sh_n",
          step=str(threads),
          declare_var=True,
          var_type=Int32,
          body=(AssignStmt(f"{sh_arr}[parakeet_si]", f"({ct})({ident_c})"),),
        ),
      ),
    ),
    SyncThreads(IssueScope.CTA),
    LocalDeclsForIR(tuple([*row_stmts, *col_stmts]), frozenset({row_var.uid, col_var.uid})),
  ]

  row_loop_body: list[KernelStmt] = [
    AssignStmt(row_var.name, f"({em.ctype(row_var.type)})parakeet_r", decl_type=row_var.type, const=True),
  ]
  for s in row_stmts:
    if isinstance(s, ir.Check):
      row_loop_body.append(
        FailCheckStmt(
          s.err, args=tuple(s.args), cond_expr=s.cond, extra_on_fail="parakeet_err = 1; break;", do_return=False
        )
      )
    else:
      row_loop_body.append(IRStmtBlock((s,)))

  row_loop_body.append(AssignStmt("parakeet_dr", f"(long long)({em.expr(dest_row_expr)})", decl_type=Int64, const=True))
  sh_store = replace(st_store, buf=sh_var, index=sh_idx_v)
  col_update_stmts: list[KernelStmt] = [
    *(IRStmtBlock((s,)) for s in col_stmts),
    IfBranch(
      "parakeet_use_smem && parakeet_dr >= 0 && parakeet_dr < parakeet_V",
      (
        AssignStmt(sh_idx_v.name, "parakeet_dr * 32 + parakeet_tx", decl_type=Int64, const=True),
        AtomicStoreStmt(sh_store, value_expr=st_store.value),
      ),
      (AtomicStoreStmt(st_store, value_expr=st_store.value),),
    ),
  ]
  row_loop_body.append(
    IfBranch(
      f"parakeet_in_c && parakeet_r * parakeet_C + (long long){col_var.name} < parakeet_total", tuple(col_update_stmts)
    )
  )

  body.append(
    ForLoop(
      var="parakeet_r",
      start=f"parakeet_blk_r * {rows_per_cta} + parakeet_ty",
      stop="parakeet_R",
      step=str(row_stripes * rows_per_cta),
      declare_var=True,
      var_type=Int64,
      body=tuple(row_loop_body),
    )
  )

  g_idx: ir.Expr = ir.Prim("add", (ir.Prim("mul", (v_var, c_stride_expr), Int64), col_var), Int64)
  if base_off_expr is not None:
    g_idx = ir.Prim("add", (base_off_expr, g_idx), Int64)
  g_store = replace(st_store, index=g_idx, value=acc_var)

  body.append(
    IfBranch(
      "parakeet_use_smem",
      (
        SyncThreads(IssueScope.CTA),
        IfBranch(
          "parakeet_in_c && !parakeet_err",
          (
            ForLoop(
              var=v_var,
              start="parakeet_ty",
              stop="parakeet_V",
              step=str(rows_per_cta),
              declare_var=True,
              var_type=Int64,
              body=(
                AssignStmt(acc_var.name, f"{sh_arr}[{v_var.name} * 32 + parakeet_tx]", decl_type=elt, const=True),
                IfBranch(f"{acc_var.name} != ({ct})({ident_c})", (AtomicStoreStmt(g_store, value_expr=acc_var.name),)),
              ),
            ),
          ),
        ),
      ),
    )
  )

  c_meta = ("c", int(c_expr.value)) if isinstance(c_expr, ir.Const) else ("v", c_expr.name)
  meta = {
    "bm": 1,
    "bn": 32,
    "bk": 1,
    "tm": 1,
    "tn": 1,
    "threads": threads,
    "shape": [("c", row_stripes), c_meta],
  }
  contract = LaunchContract.from_params(
    params,
    threads_per_block=threads,
    grid_shape_meta=(("c", row_stripes), c_meta),
    extra_meta=meta,
  )
  fn = KernelFn(
    name="parakeet_kernel",
    params=params,
    body=tuple(body),
    launch_contract=contract,
    target=target,
    zero_trip_guarded=True,
    use_launch_bounds=False,
  )
  return emit_cuda_kernel_plan(
    loop,
    fn,
    em,
    prelude,
    scalars=scalars,
    bufs=bufs,
    written={v.uid for v in bufs if v.uid in wset},
    extra={"tiled": meta},
    verify=True,
  )


# ---------------------------------------------------------------------------
# 4. Single-Pass Decoupled Look-Back Chained Scan Kernel (CUDA)
# ---------------------------------------------------------------------------


def generate_chained_scan_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  *,
  target: TargetProfile | None = None,
) -> KernelPlan | None:
  """Lower a single-pass decoupled look-back ``ChainedScanPlan`` via ``KernelIR``."""
  plan = loop.chained_scan
  if plan is None:
    return None
  f = plan.fold
  info = analyze_fold_monoid(f)
  field_types: list[ScalarType] = [f.a.type.strong, *(cy.a.type.strong for cy in f.carries)]
  nfields = len(field_types)
  threads = plan.threads
  tile_items = plan.tile_items
  if threads <= 0 or threads > 256 or (threads & 31) != 0 or tile_items % threads != 0:
    return None
  ipt = tile_items // threads
  num_warps = threads // 32
  if num_warps < 1 or num_warps > 8:
    return None
  seeded = f.init is not None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  params = _std_params(scalars, bufs)

  cts = [em.ctype(t) for t in field_types]
  zeros = [c_zero_literal(em, t) for t in field_types]
  status_d = f"{plan.status_buf.name}_d"
  agg_ds = tuple(f"{b.name}_d" for b in plan.agg_bufs)
  pfx_ds = tuple(f"{b.name}_d" for b in plan.prefix_bufs)
  acc_vars = [ir.Var(f"parakeet_cs_acc_{k}", t) for k, t in enumerate(field_types)]
  rhs_vars = [ir.Var(f"parakeet_cs_rhs_{k}", t) for k, t in enumerate(field_types)]

  body: list[KernelStmt] = [
    SharedArrayDecl("parakeet_sh_tile_id", Int32, count=None),
    SharedArrayDecl("parakeet_sh_warp_valid", Int32, count=num_warps),
    SharedArrayDecl("parakeet_sh_has_blk_excl", Int32, count=None),
  ]
  for k, ft in enumerate(field_types):
    body.append(SharedArrayDecl(f"parakeet_sh_buf_{k}", ft, count=tile_items))
    body.append(SharedArrayDecl(f"parakeet_sh_warp_{k}", ft, count=num_warps))
    body.append(SharedArrayDecl(f"parakeet_sh_blk_excl_{k}", ft, count=None))

  body.extend(
    (
      BuiltinThreadIds(need_tid=True, need_wid=True, need_lane=True),
      AssignStmt("parakeet_n", f"(long long)({em.expr(plan.n)})", decl_type=Int64, const=True),
      ScopeGuard(IssueScope.CTA, (AssignStmt("parakeet_sh_tile_id", f"atomicAdd(&{status_d}[0], 1)"),), lane_id=0),
      SyncThreads(IssueScope.CTA),
      AssignStmt("parakeet_tile_id", "parakeet_sh_tile_id", decl_type=Int32, const=True),
      AssignStmt("parakeet_tile_base", f"(long long)parakeet_tile_id * {tile_items}LL", decl_type=Int64, const=True),
      ReturnGuard("parakeet_tile_base >= parakeet_n"),
    )
  )
  for av, rv in zip(acc_vars, rhs_vars, strict=True):
    body.append(ScalarDecl(av))
    body.append(ScalarDecl(rv))

  # Step 1: Coalesced load into SMEM
  gidx_var = ir.Var("parakeet_gidx", plan.index.type)
  cl_load = Cloner({plan.index.uid: gidx_var})
  load_body = [t for t in cl_load.block(plan.body) if not isinstance(t, ir.ReleaseScope)]
  val_exprs = [cl_load.expr(f.value), *(cl_load.expr(cy.value) for cy in f.carries)]
  declared_outer = frozenset(v.uid for v in (*scalars, *bufs, gidx_var))

  body.append(
    ForLoop(
      var="parakeet_ki",
      start="0",
      stop=str(ipt),
      step="1",
      declare_var=True,
      var_type=Int32,
      body=(
        AssignStmt("parakeet_off", f"parakeet_ki * {threads} + parakeet_tid", decl_type=Int32, const=True),
        AssignStmt(gidx_var.name, "parakeet_tile_base + (long long)parakeet_off", decl_type=Int64, const=True),
        IfBranch(
          f"{gidx_var.name} < parakeet_n",
          (
            LocalDeclsForIR(tuple(load_body), declared_outer),
            IRStmtBlock(tuple(load_body)),
            *(
              AssignStmt(f"parakeet_sh_buf_{k}[parakeet_off]", f"({ct})({em.expr(ve)})")
              for k, (ve, ct) in enumerate(zip(val_exprs, cts, strict=True))
            ),
          ),
        ),
      ),
    )
  )
  body.append(SyncThreads(IssueScope.CTA))

  # Step 2: Thread-local sequential scan over IPT contiguous items
  for k, ft in enumerate(field_types):
    body.append(LocalArrayDecl(f"parakeet_r_{k}", ft, ipt))
  body.extend(
    (
      AssignStmt("parakeet_t_base", f"parakeet_tid * {ipt}", decl_type=Int32, const=True),
      AssignStmt("parakeet_rem", "parakeet_n - (parakeet_tile_base + (long long)parakeet_t_base)", decl_type=Int64),
      AssignStmt(
        "parakeet_t_cnt",
        f"(parakeet_rem <= 0LL) ? 0 : (parakeet_rem >= {ipt}LL ? {ipt} : (int)parakeet_rem)",
        decl_type=Int32,
        const=True,
      ),
      IfBranch(
        "parakeet_t_cnt > 0",
        (
          *(AssignStmt(f"parakeet_r_{k}[0]", f"parakeet_sh_buf_{k}[parakeet_t_base]") for k in range(nfields)),
          ForLoop(
            var="parakeet_m",
            start="1",
            stop="parakeet_t_cnt",
            step="1",
            declare_var=True,
            var_type=Int32,
            body=_named_combine_stmts(
              f,
              info,
              acc_vars,
              rhs_vars,
              [f"parakeet_r_{k}[parakeet_m - 1]" for k in range(nfields)],
              [f"parakeet_sh_buf_{k}[parakeet_t_base + parakeet_m]" for k in range(nfields)],
              [f"parakeet_r_{k}[parakeet_m]" for k in range(nfields)],
            ),
          ),
        ),
      ),
    )
  )

  # Step 3: Intra-warp inclusive scan via shfl_up
  for k, (ft, z) in enumerate(zip(field_types, zeros, strict=True)):
    body.append(
      AssignStmt(
        f"parakeet_w_acc_{k}", f"(parakeet_t_cnt > 0) ? parakeet_r_{k}[parakeet_t_cnt - 1] : {z}", decl_type=ft
      )
    )
  body.append(AssignStmt("parakeet_w_valid", "(parakeet_t_cnt > 0) ? 1 : 0", decl_type=Int32))
  body.append(
    WarpInclusiveScan(
      acc_names=tuple(f"parakeet_w_acc_{k}" for k in range(nfields)),
      valid_var="parakeet_w_valid",
      field_types=tuple(field_types),
      fold=f,
      info=info,
      width=32,
      out_excl_prefix="parakeet_tw_excl",
      out_has_excl="parakeet_tw_has_excl",
      scratch_acc=tuple(acc_vars),
      scratch_rhs=tuple(rhs_vars),
      tag="w",
    )
  )
  body.append(
    ScopeGuard(
      IssueScope.LANE,
      (
        *(AssignStmt(f"parakeet_sh_warp_{k}[parakeet_warp]", f"parakeet_w_acc_{k}") for k in range(nfields)),
        AssignStmt("parakeet_sh_warp_valid[parakeet_warp]", "parakeet_w_valid"),
      ),
      lane_id=31,
    )
  )
  body.append(SyncThreads(IssueScope.CTA))

  # Step 4: Warp 0 scans warp aggregates + decoupled look-back across CTAs
  init_exprs = tuple([f.init, *(cy.init for cy in f.carries)]) if seeded else ()
  warp0_body: list[KernelStmt] = [
    *(
      AssignStmt(
        f"parakeet_b_acc_{k}",
        f"(parakeet_lane < {num_warps}) ? parakeet_sh_warp_{k}[parakeet_lane] : {z}",
        decl_type=ft,
      )
      for k, (ft, z) in enumerate(zip(field_types, zeros, strict=True))
    ),
    AssignStmt(
      "parakeet_b_valid", f"(parakeet_lane < {num_warps}) ? parakeet_sh_warp_valid[parakeet_lane] : 0", decl_type=Int32
    ),
    WarpInclusiveScan(
      acc_names=tuple(f"parakeet_b_acc_{k}" for k in range(nfields)),
      valid_var="parakeet_b_valid",
      field_types=tuple(field_types),
      fold=f,
      info=info,
      width=num_warps,
      out_excl_prefix="parakeet_bw_excl",
      out_has_excl="parakeet_bw_has_excl",
      scratch_acc=tuple(acc_vars),
      scratch_rhs=tuple(rhs_vars),
      tag="b",
    ),
    IfBranch(
      f"parakeet_lane < {num_warps}",
      (
        *(AssignStmt(f"parakeet_sh_warp_{k}[parakeet_lane]", f"parakeet_bw_excl_{k}") for k in range(nfields)),
        AssignStmt("parakeet_sh_warp_valid[parakeet_lane]", "parakeet_bw_has_excl"),
      ),
    ),
    *(
      AssignStmt(f"parakeet_blk_agg_{k}", f"parakeet_shfl_bcast(parakeet_b_acc_{k}, {num_warps - 1})", decl_type=ft)
      for k, ft in enumerate(field_types)
    ),
    ScopeGuard(
      IssueScope.LANE,
      (
        DecoupledLookbackStep(
          fold=f,
          info=info,
          field_types=tuple(field_types),
          status_buf=status_d,
          agg_bufs=agg_ds,
          pfx_bufs=pfx_ds,
          blk_agg_names=tuple(f"parakeet_blk_agg_{k}" for k in range(nfields)),
          sh_excl_names=tuple(f"parakeet_sh_blk_excl_{k}" for k in range(nfields)),
          sh_has_excl_name="parakeet_sh_has_blk_excl",
          seeded=seeded,
          init_exprs=init_exprs,  # type: ignore[arg-type]
          scratch_acc=tuple(acc_vars),
          scratch_rhs=tuple(rhs_vars),
        ),
      ),
      lane_id=0,
    ),
  ]
  body.append(IfBranch("parakeet_warp == 0", tuple(warp0_body)))
  body.append(SyncThreads(IssueScope.CTA))

  # Step 5: Compose exclusive prefix, apply to IPT items, transpose via SMEM, coalesced emit
  for k, (ft, z) in enumerate(zip(field_types, zeros, strict=True)):
    body.append(AssignStmt(f"parakeet_pfx_{k}", z, decl_type=ft))
  body.append(AssignStmt("parakeet_has_pfx", "0", decl_type=Int32))
  body.append(
    IfBranch(
      "parakeet_sh_has_blk_excl",
      (
        *(AssignStmt(f"parakeet_pfx_{k}", f"parakeet_sh_blk_excl_{k}") for k in range(nfields)),
        AssignStmt("parakeet_has_pfx", "1"),
      ),
    )
  )
  for cond_s, src_names in (
    ("parakeet_sh_warp_valid[parakeet_warp]", [f"parakeet_sh_warp_{k}[parakeet_warp]" for k in range(nfields)]),
    ("parakeet_tw_has_excl", [f"parakeet_tw_excl_{k}" for k in range(nfields)]),
  ):
    body.append(
      IfBranch(
        cond_s,
        (
          IfBranch(
            "parakeet_has_pfx",
            _named_combine_stmts(
              f,
              info,
              acc_vars,
              rhs_vars,
              [f"parakeet_pfx_{k}" for k in range(nfields)],
              src_names,
              [f"parakeet_pfx_{k}" for k in range(nfields)],
            ),
            (
              *(AssignStmt(f"parakeet_pfx_{k}", src_names[k]) for k in range(nfields)),
              AssignStmt("parakeet_has_pfx", "1"),
            ),
          ),
        ),
      )
    )
  body.append(
    ForLoop(
      var="parakeet_m",
      start="0",
      stop="parakeet_t_cnt",
      step="1",
      declare_var=True,
      var_type=Int32,
      body=(
        IfBranch(
          "parakeet_has_pfx",
          _named_combine_stmts(
            f,
            info,
            acc_vars,
            rhs_vars,
            [f"parakeet_pfx_{k}" for k in range(nfields)],
            [f"parakeet_r_{k}[parakeet_m]" for k in range(nfields)],
            [f"parakeet_sh_buf_{k}[parakeet_t_base + parakeet_m]" for k in range(nfields)],
          ),
          tuple(
            AssignStmt(f"parakeet_sh_buf_{k}[parakeet_t_base + parakeet_m]", f"parakeet_r_{k}[parakeet_m]")
            for k in range(nfields)
          ),
        ),
      ),
    )
  )
  body.append(SyncThreads(IssueScope.CTA))

  egidx_var = ir.Var("parakeet_egidx", plan.index.type)
  res_vars = [
    ir.Var(f"parakeet_eres_{k}", t) for k, t in enumerate([f.result.type, *(cy.result.type for cy in f.carries)])
  ]
  emit_subst: dict[int, ir.Expr] = {plan.index.uid: egidx_var, f.result.uid: res_vars[0]}
  for ci, cy in enumerate(f.carries):
    emit_subst[cy.result.uid] = res_vars[1 + ci]
  cl_emit = Cloner(emit_subst)
  emit_stmts = [t for t in cl_emit.block(plan.emit) if not isinstance(t, ir.ReleaseScope)]
  declared_emit = frozenset(v.uid for v in (*scalars, *bufs, egidx_var, *res_vars))

  body.append(
    ForLoop(
      var="parakeet_ki",
      start="0",
      stop=str(ipt),
      step="1",
      declare_var=True,
      var_type=Int32,
      body=(
        AssignStmt("parakeet_off", f"parakeet_ki * {threads} + parakeet_tid", decl_type=Int32, const=True),
        AssignStmt(egidx_var.name, "parakeet_tile_base + (long long)parakeet_off", decl_type=Int64, const=True),
        IfBranch(
          f"{egidx_var.name} < parakeet_n",
          (
            *(
              AssignStmt(
                rv.name, f"({em.ctype(rv.type)})parakeet_sh_buf_{k}[parakeet_off]", decl_type=rv.type, const=True
              )
              for k, rv in enumerate(res_vars)
            ),
            LocalDeclsForIR(tuple(emit_stmts), declared_emit),
            IRStmtBlock(tuple(emit_stmts)),
          ),
        ),
      ),
    )
  )

  dim = ("c", int(plan.n.value)) if isinstance(plan.n, ir.Const) else ("v", plan.n.name)
  meta = {
    "bm": 1,
    "bn": tile_items,
    "bk": 1,
    "tm": 1,
    "tn": 1,
    "threads": threads,
    "shape": [("c", 1), dim],
  }
  contract = LaunchContract.from_params(
    params,
    threads_per_block=threads,
    min_blocks_per_sm=2,
    grid_shape_meta=(("c", 1), dim),
    extra_meta=meta,
  )
  fn = KernelFn(
    name="parakeet_kernel",
    params=params,
    body=tuple(body),
    launch_contract=contract,
    target=target,
    zero_trip_guarded=True,
    use_launch_bounds=True,
  )
  written = {plan.status_buf.uid, *(b.uid for b in plan.agg_bufs), *(b.uid for b in plan.prefix_bufs)}
  written |= {s.buf.uid for s in ir.walk_stmts(plan.body) if isinstance(s, ir.Store)}
  written |= {s.buf.uid for s in ir.walk_stmts(plan.emit) if isinstance(s, ir.Store)}
  return emit_cuda_kernel_plan(
    loop,
    fn,
    em,
    prelude,
    scalars=scalars,
    bufs=bufs,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": meta},
    verify=True,
  )


# ---------------------------------------------------------------------------
# 5. Coalesced Multi-Block 1-D GPU Block Reduction Kernel (CUDA)
# ---------------------------------------------------------------------------


def generate_block_reduce_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  *,
  target: TargetProfile | None = None,
) -> KernelPlan | None:
  """Lower a generalized multi-block ``BlockReducePlan`` via ``KernelIR``."""
  plan = loop.block_reduce
  if plan is None:
    return None
  threads = plan.threads
  if threads <= 0 or threads > 256 or (threads & 31) != 0:
    return None
  num_warps = threads // 32
  folds = plan.folds
  if not folds or not isinstance(plan.nblocks, (ir.Const, ir.Var)):
    return None
  infos = [analyze_fold_monoid(f, red_indices=plan.index, red_shape=plan.shape, red_body=plan.body) for f in folds]
  if not all(info.associative for info in infos):
    return None
  all_grid_stride = all(info.commutative or info.is_witnessed_arg for info in infos)
  use_identity = (
    plan.where is None
    and plan.has_partials is None
    and all(
      info.has_safe_identity and info.primitive_op is not None and not f.combine and not f.carries
      for f, info in zip(folds, infos, strict=True)
    )
  )
  for f in folds:
    for t in (f.a.type, f.a.type.strong, *(t2 for cy in f.carries for t2 in (cy.a.type, cy.a.type.strong))):
      if isinstance(t, BufType) or t.itemsize > 8:
        return None
    if any(isinstance(st, ir.Check) for st in ir.walk_stmts(f.combine)):
      return None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  params = _std_params(scalars, bufs)
  has_checks = any(isinstance(st, ir.Check) for st in ir.walk_stmts([*plan.pre, *plan.body]))

  body: list[KernelStmt] = [
    BuiltinThreadIds(need_tid=True, need_wid=True, need_lane=True),
    AssignStmt("parakeet_n", f"(long long)({em.expr(plan.total)})", decl_type=Int64, const=True),
  ]
  if not use_identity:
    body.append(SharedArrayDecl("parakeet_sh_has", Int32, count=num_warps))
  if has_checks:
    body.extend(
      (
        SharedArrayDecl("parakeet_blk_fail", Int32, count=None),
        AssignStmt("parakeet_br_failed", "0", decl_type=Int32),
        ScopeGuard(IssueScope.CTA, (AssignStmt("parakeet_blk_fail", "0"),), lane_id=0),
        SyncThreads(IssueScope.CTA),
      )
    )

  acc_vars: list[list[ir.Var]] = []
  sh_names: list[list[str]] = []
  zeros: list[list[str]] = []
  for fi, (f, info) in enumerate(zip(folds, infos, strict=True)):
    f_types = [f.a.type, *(cy.a.type for cy in f.carries)]
    f_accs: list[ir.Var] = []
    f_sh: list[str] = []
    f_z: list[str] = []
    for si, t in enumerate(f_types):
      z = (
        c_identity_literal(em, info.primitive_op, t)
        if (use_identity and si == 0 and info.primitive_op)
        else c_zero_literal(em, t)
      )
      av = ir.Var(f"parakeet_br_acc_{fi}_{si}", t)
      sh = f"parakeet_sh_br_{fi}_{si}"
      body.append(SharedArrayDecl(sh, t, count=num_warps))
      body.append(ScalarDecl(av, raw_c_init=z))
      f_accs.append(av)
      f_sh.append(sh)
      f_z.append(z)
    acc_vars.append(f_accs)
    sh_names.append(f_sh)
    zeros.append(f_z)

  if not use_identity:
    body.append(AssignStmt("parakeet_has", "0", decl_type=Int32))

  declared = {v.uid for v in (*scalars, *bufs)}
  for f_accs in acc_vars:
    declared.update(av.uid for av in f_accs)

  idx_uids = {v.uid for v in plan.index}
  pre_stmts = [t for t in plan.pre if not isinstance(t, ir.ReleaseScope)]
  body_stmts = [t for t in plan.body if not isinstance(t, ir.ReleaseScope)]
  pre_defs = defined_vars(pre_stmts, into_parloops=True)

  iter_stmts: list[KernelStmt] = [
    UnravelCoordsStmt("parakeet_flat", tuple(plan.index), tuple(plan.shape)),
  ]
  if pre_stmts:
    iter_stmts.append(LocalDeclsForIR(tuple(pre_stmts), frozenset(declared | idx_uids)))
    iter_stmts.append(IRStmtBlock(tuple(pre_stmts)))

  elem_stmts: list[KernelStmt] = [
    LocalDeclsForIR(tuple(body_stmts), frozenset(declared | idx_uids | set(pre_defs))),
    IRStmtBlock(tuple(body_stmts)),
  ]
  rhs_all: list[list[ir.Var]] = []
  for fi, f in enumerate(folds):
    st_exprs = [f.value, *(cy.value for cy in f.carries)]
    r_list: list[ir.Var] = []
    for si, (av, se) in enumerate(zip(acc_vars[fi], st_exprs, strict=True)):
      rv = ir.Var(f"parakeet_br_v_{fi}_{si}", av.type)
      cast_se = se if se.type == av.type else ir.Cast(se, av.type)
      elem_stmts.append(AssignStmt(rv.name, cast_se, decl_type=av.type, const=True))
      r_list.append(rv)
    rhs_all.append(r_list)

  if use_identity:
    for f, info, f_accs, r_list in zip(folds, infos, acc_vars, rhs_all, strict=True):
      elem_stmts.append(FoldCombineStmt(f, info, tuple(f_accs), tuple(r_list)))
  else:
    elem_stmts.append(
      IfBranch(
        "!parakeet_has",
        (
          *(
            AssignStmt(av.name, rv.name)
            for f_accs, r_list in zip(acc_vars, rhs_all, strict=True)
            for av, rv in zip(f_accs, r_list, strict=True)
          ),
          AssignStmt("parakeet_has", "1"),
        ),
        tuple(
          FoldCombineStmt(
            f,
            info,
            tuple(f_accs),
            tuple(r_list),
            index_tiebreak=all_grid_stride and info.is_witnessed_arg,
          )
          for f, info, f_accs, r_list in zip(folds, infos, acc_vars, rhs_all, strict=True)
        ),
      )
    )
  if plan.where is not None:
    iter_stmts.append(IfBranch(plan.where, tuple(elem_stmts)))
  else:
    iter_stmts.extend(elem_stmts)

  if all_grid_stride:
    body.append(AssignStmt("parakeet_gstride", f"(long long)gridDim.x * {threads}LL", decl_type=Int64, const=True))
    main_loop: KernelStmt = ForLoop(
      var="parakeet_flat",
      start=f"(long long)blockIdx.x * {threads}LL + (long long)parakeet_tid",
      stop="parakeet_n",
      step="parakeet_gstride",
      declare_var=True,
      var_type=Int64,
      body=tuple(iter_stmts),
    )
  else:
    body.extend(
      (
        AssignStmt("parakeet_nb", "(long long)gridDim.x", decl_type=Int64, const=True),
        AssignStmt("parakeet_bq", "parakeet_n / parakeet_nb", decl_type=Int64, const=True),
        AssignStmt("parakeet_br", "parakeet_n % parakeet_nb", decl_type=Int64, const=True),
        AssignStmt("parakeet_bid", "(long long)blockIdx.x", decl_type=Int64, const=True),
        AssignStmt(
          "parakeet_bst",
          "parakeet_bid * parakeet_bq + (parakeet_bid < parakeet_br ? parakeet_bid : parakeet_br)",
          decl_type=Int64,
          const=True,
        ),
        AssignStmt(
          "parakeet_blen", "parakeet_bq + (parakeet_bid < parakeet_br ? 1LL : 0LL)", decl_type=Int64, const=True
        ),
        AssignStmt("parakeet_tq", f"parakeet_blen / {threads}LL", decl_type=Int64, const=True),
        AssignStmt("parakeet_tr", f"parakeet_blen % {threads}LL", decl_type=Int64, const=True),
        AssignStmt("parakeet_tl", "(long long)parakeet_tid", decl_type=Int64, const=True),
        AssignStmt(
          "parakeet_tst",
          "parakeet_bst + parakeet_tl * parakeet_tq + (parakeet_tl < parakeet_tr ? parakeet_tl : parakeet_tr)",
          decl_type=Int64,
          const=True,
        ),
        AssignStmt(
          "parakeet_tsp",
          "parakeet_tst + parakeet_tq + (parakeet_tl < parakeet_tr ? 1LL : 0LL)",
          decl_type=Int64,
          const=True,
        ),
      )
    )
    main_loop = ForLoop(
      var="parakeet_flat",
      start="parakeet_tst",
      stop="parakeet_tsp",
      step="1",
      declare_var=True,
      var_type=Int64,
      body=tuple(iter_stmts),
    )

  if has_checks:
    body.append(
      CheckGuardBlock(
        fail_label="parakeet_br_fail",
        fail_flag_var="parakeet_br_failed",
        blk_fail_smem="parakeet_blk_fail",
        body=(main_loop,),
        atomic_blk_fail=True,
      )
    )
  else:
    body.append(main_loop)

  # Two-level warp -> SMEM -> warp-0 reduction
  body.append(
    WarpShuffleReduce(
      folds=tuple(folds),
      infos=tuple(infos),
      acc_vars=tuple(tuple(fa) for fa in acc_vars),
      has_var=None if use_identity else "parakeet_has",
      offsets=(1, 2, 4, 8, 16),
      limit=32,
      index_tiebreak=all_grid_stride,
      pair_masked=True,
      tag="w",
    )
  )
  lane0_store: list[KernelStmt] = []
  if not use_identity:
    lane0_store.append(AssignStmt("parakeet_sh_has[parakeet_warp]", "parakeet_has"))
  for f_accs, f_sh in zip(acc_vars, sh_names, strict=True):
    for av, sh in zip(f_accs, f_sh, strict=True):
      lane0_store.append(AssignStmt(f"{sh}[parakeet_warp]", av.name))
  body.append(ScopeGuard(IssueScope.LANE, tuple(lane0_store), lane_id=0))
  body.append(SyncThreads(IssueScope.CTA))

  warp0_stmts: list[KernelStmt] = []
  if not use_identity:
    warp0_stmts.append(
      AssignStmt("parakeet_has", f"(parakeet_lane < {num_warps}) ? parakeet_sh_has[parakeet_lane] : 0")
    )
  for f_accs, f_sh, f_z in zip(acc_vars, sh_names, zeros, strict=True):
    for av, sh, z in zip(f_accs, f_sh, f_z, strict=True):
      warp0_stmts.append(AssignStmt(av.name, f"(parakeet_lane < {num_warps}) ? {sh}[parakeet_lane] : {z}"))
  w_offs = tuple(o for o in (1, 2, 4) if o < num_warps)
  if w_offs:
    warp0_stmts.append(
      WarpShuffleReduce(
        folds=tuple(folds),
        infos=tuple(infos),
        acc_vars=tuple(tuple(fa) for fa in acc_vars),
        has_var=None if use_identity else "parakeet_has",
        offsets=w_offs,
        limit=num_warps,
        index_tiebreak=all_grid_stride,
        pair_masked=True,
        tag="b",
      )
    )

  out_writes: list[KernelStmt] = []
  if plan.has_partials is not None:
    out_writes.append(AssignStmt(f"{plan.has_partials.name}_d[blockIdx.x]", "(parakeet_has != 0)"))
  for pbuf, pbufs, f_accs in zip(plan.partials, plan.p_partials, acc_vars, strict=True):
    out0 = f_accs[0] if f_accs[0].type == pbuf.type.elt else ir.Cast(f_accs[0], pbuf.type.elt)
    out_writes.append(AssignStmt(f"{pbuf.name}_d[blockIdx.x]", out0))
    for ci, pb in enumerate(pbufs):
      outc = f_accs[1 + ci] if f_accs[1 + ci].type == pb.type.elt else ir.Cast(f_accs[1 + ci], pb.type.elt)
      out_writes.append(AssignStmt(f"{pb.name}_d[blockIdx.x]", outc))
  lane0_final = (IfBranch("!parakeet_blk_fail", tuple(out_writes)),) if has_checks else tuple(out_writes)
  warp0_stmts.append(ScopeGuard(IssueScope.LANE, lane0_final, lane_id=0))
  body.append(IfBranch("parakeet_warp == 0", tuple(warp0_stmts)))

  dim = ("c", int(plan.nblocks.value)) if isinstance(plan.nblocks, ir.Const) else ("v", plan.nblocks.name)
  meta = {
    "bm": 1,
    "bn": 1,
    "bk": 1,
    "tm": 1,
    "tn": 1,
    "threads": threads,
    "shape": [("c", 1), dim],
  }
  contract = LaunchContract.from_params(
    params,
    threads_per_block=threads,
    min_blocks_per_sm=2,
    grid_shape_meta=(("c", 1), dim),
    extra_meta=meta,
  )
  fn = KernelFn(
    name="parakeet_kernel",
    params=params,
    body=tuple(body),
    launch_contract=contract,
    target=target,
    zero_trip_guarded=True,
    use_launch_bounds=True,
  )
  written = {b.uid for b in plan.partials}
  for pbs in plan.p_partials:
    written.update(pb.uid for pb in pbs)
  if plan.has_partials is not None:
    written.add(plan.has_partials.uid)
  return emit_cuda_kernel_plan(
    loop,
    fn,
    em,
    prelude,
    scalars=scalars,
    bufs=bufs,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": meta},
    verify=True,
  )


# ---------------------------------------------------------------------------
# 6. Coalesced Multi-Block Warp-Ballot Stream Compaction Kernel (CUDA)
# ---------------------------------------------------------------------------


def generate_block_filter_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  *,
  target: TargetProfile | None = None,
) -> KernelPlan | None:
  """Lower a warp-ballot ``BlockFilterPlan`` (count or write mode) via ``KernelIR``."""
  plan = loop.block_filter
  if plan is None or not isinstance(plan.n, (ir.Const, ir.Var)):
    return None
  threads = plan.threads
  tile_items = plan.tile_items
  if threads <= 0 or threads > 256 or (threads & 31) != 0 or tile_items % threads != 0:
    return None
  ipt = tile_items // threads
  num_warps = threads // 32
  if num_warps < 1 or num_warps > 8:
    return None

  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  params = _std_params(scalars, bufs)
  body_stmts = [t for t in plan.body if not isinstance(t, ir.ReleaseScope)]
  has_checks = any(isinstance(st, ir.Check) for st in ir.walk_stmts(body_stmts))
  declared = frozenset(v.uid for v in (*scalars, *bufs, plan.index))

  body: list[KernelStmt] = [
    BuiltinThreadIds(need_tid=True, need_wid=True, need_lane=True, lane_unsigned=True),
    AssignStmt("parakeet_n", f"(long long)({em.expr(plan.n)})", decl_type=Int64, const=True),
    AssignStmt("parakeet_tile_base", f"(long long)blockIdx.x * {tile_items}LL", decl_type=Int64, const=True),
  ]
  if has_checks:
    body.extend(
      (
        SharedArrayDecl("parakeet_blk_fail", Int32, count=None),
        AssignStmt("parakeet_bf_failed", "0", decl_type=Int32),
        ScopeGuard(IssueScope.CTA, (AssignStmt("parakeet_blk_fail", "0"),), lane_id=0),
        SyncThreads(IssueScope.CTA),
      )
    )

  if plan.mode == "count":
    body.append(SharedArrayDecl("parakeet_sh_cnt", UInt32, count=num_warps))
    body.append(AssignStmt("parakeet_cnt", "0u", decl_type=UInt32))
    step_body = IfBranch(
      f"{plan.index.name} < parakeet_n",
      (
        LocalDeclsForIR(tuple(body_stmts), declared),
        IRStmtBlock(tuple(body_stmts)),
        IfBranch(plan.keep, (AssignStmt("parakeet_cnt", "parakeet_cnt + 1u"),)),
      ),
    )
    count_loop: KernelStmt = ForLoop(
      var="parakeet_j",
      start="0",
      stop=str(ipt),
      step="1",
      declare_var=True,
      var_type=Int32,
      body=(
        AssignStmt(
          plan.index.name,
          f"parakeet_tile_base + (long long)parakeet_j * {threads}LL + (long long)parakeet_tid",
          decl_type=Int64,
          const=True,
        ),
        step_body,
      ),
    )
    if has_checks:
      body.append(
        CheckGuardBlock(
          fail_label="parakeet_bf_fail",
          fail_flag_var="parakeet_bf_failed",
          blk_fail_smem="parakeet_blk_fail",
          body=(count_loop,),
          atomic_blk_fail=True,
        )
      )
    else:
      body.append(count_loop)

    body.extend(
      (
        ForLoop(
          var="parakeet_off",
          start="16",
          stop="0",
          step=">>= 1",
          declare_var=True,
          var_type=Int32,
          unroll=True,
          body=(AssignStmt("parakeet_cnt", "parakeet_cnt + parakeet_shfl_down(parakeet_cnt, parakeet_off)"),),
        ),
        IfBranch("parakeet_lane == 0u", (AssignStmt("parakeet_sh_cnt[parakeet_warp]", "parakeet_cnt"),)),
        SyncThreads(IssueScope.CTA),
        IfBranch(
          "parakeet_warp == 0",
          (
            AssignStmt(
              "parakeet_w",
              f"(parakeet_lane < {num_warps}u) ? parakeet_sh_cnt[parakeet_lane] : 0u",
              decl_type=UInt32,
            ),
            *(
              AssignStmt("parakeet_w", f"parakeet_w + parakeet_shfl_down(parakeet_w, {off})")
              for off in (4, 2, 1)
              if off < num_warps
            ),
            IfBranch(
              "parakeet_lane == 0u && !parakeet_blk_fail" if has_checks else "parakeet_lane == 0u",
              (AssignStmt(f"{plan.starts.name}_d[blockIdx.x]", "(long long)parakeet_w"),),
            ),
          ),
        ),
      )
    )
    written = {plan.starts.uid}
  elif plan.mode == "write" and plan.out is not None:
    out_ct = em.ctype(plan.out.type.elt)
    body.extend(
      (
        SharedArrayDecl("parakeet_blk_off", Int64, count=None),
        SharedArrayDecl("parakeet_sh_wcnt", UInt32, count=num_warps),
        SharedArrayDecl("parakeet_step_tot", UInt32, count=None),
        ScopeGuard(IssueScope.CTA, (AssignStmt("parakeet_blk_off", f"{plan.starts.name}_d[blockIdx.x]"),), lane_id=0),
        SyncThreads(IssueScope.CTA),
      )
    )
    guard = (
      f"{plan.index.name} < parakeet_n && !parakeet_bf_failed" if has_checks else f"{plan.index.name} < parakeet_n"
    )
    eval_if = IfBranch(
      guard,
      (
        LocalDeclsForIR(tuple(body_stmts), declared),
        IRStmtBlock(tuple(body_stmts)),
        AssignStmt("parakeet_keep", f"(bool)({em.expr(plan.keep)})"),
      ),
    )
    eval_stmt: KernelStmt = (
      CheckGuardBlock(
        fail_label="parakeet_bf_step_fail",
        fail_flag_var="parakeet_bf_failed",
        blk_fail_smem="parakeet_blk_fail",
        body=(eval_if,),
        atomic_blk_fail=True,
        post_stmts=(AssignStmt("parakeet_keep", "false"),),
      )
      if has_checks
      else eval_if
    )
    body.append(
      ForLoop(
        var="parakeet_j",
        start="0",
        stop=str(ipt),
        step="1",
        declare_var=True,
        var_type=Int32,
        body=(
          AssignStmt(
            plan.index.name,
            f"parakeet_tile_base + (long long)parakeet_j * {threads}LL + (long long)parakeet_tid",
            decl_type=Int64,
            const=True,
          ),
          AssignStmt("parakeet_keep", "false", decl_type=Bool),
          eval_stmt,
          WarpBallotStep(
            keep_var="parakeet_keep",
            out_loff_var="parakeet_loff",
            sh_wcnt_name="parakeet_sh_wcnt",
            step_tot_name="parakeet_step_tot",
            num_warps=num_warps,
          ),
          IfBranch(
            "parakeet_keep && !parakeet_blk_fail" if has_checks else "parakeet_keep",
            (
              AssignStmt(
                f"{plan.out.name}_d[parakeet_blk_off + (long long)(parakeet_sh_wcnt[parakeet_warp] + parakeet_loff)]",
                f"({out_ct}){plan.index.name}",
              ),
            ),
          ),
          SyncThreads(IssueScope.CTA),
          ScopeGuard(
            IssueScope.CTA,
            (AssignStmt("parakeet_blk_off", "parakeet_blk_off + (long long)parakeet_step_tot"),),
            lane_id=0,
          ),
          SyncThreads(IssueScope.CTA),
        ),
      )
    )
    written = {plan.out.uid}
  else:
    return None

  dim = ("c", int(plan.n.value)) if isinstance(plan.n, ir.Const) else ("v", plan.n.name)
  meta = {
    "bm": 1,
    "bn": tile_items,
    "bk": 1,
    "tm": 1,
    "tn": 1,
    "threads": threads,
    "shape": [("c", 1), dim],
  }
  contract = LaunchContract.from_params(
    params,
    threads_per_block=threads,
    min_blocks_per_sm=2,
    grid_shape_meta=(("c", 1), dim),
    extra_meta=meta,
  )
  fn = KernelFn(
    name="parakeet_kernel",
    params=params,
    body=tuple(body),
    launch_contract=contract,
    target=target,
    zero_trip_guarded=True,
    use_launch_bounds=True,
  )
  return emit_cuda_kernel_plan(
    loop,
    fn,
    em,
    prelude,
    scalars=scalars,
    bufs=bufs,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": meta},
    verify=True,
  )


# ---------------------------------------------------------------------------
# 7. Coalesced Multi-Block SMEM-Privatized Scatter Kernel (CUDA)
# ---------------------------------------------------------------------------


def generate_block_scatter_cuda_kernel(
  loop: ir.ParLoop,
  free: list[ir.Var],
  em: CFamilyEmitter,
  prelude: str,
  *,
  target: TargetProfile | None = None,
) -> KernelPlan | None:
  """Lower a multi-target SMEM-privatized ``BlockScatterPlan`` via ``KernelIR``."""
  plan = loop.block_scatter
  if plan is None or not plan.updates:
    return None
  threads = plan.threads
  smem_words = max(1, (plan.smem_bytes + 7) // 8)
  scalars = [v for v in free if not isinstance(v.type, BufType)]
  bufs = [v for v in free if isinstance(v.type, BufType)]
  body_stmts = [t for t in plan.body if not isinstance(t, ir.ReleaseScope)]
  has_checks = any(isinstance(t, ir.Check) for t in ir.walk_stmts(body_stmts))
  params = _std_params(scalars, bufs)

  # Deduplicate SMEM histograms across multiple updates targeting the same destination buffer
  unique_slots: list[tuple[ir.ScatterUpdate, ir.Expr]] = []
  slot_of_upd: list[int] = []
  buf_to_slot: dict[int, int] = {}
  for u, ident in zip(plan.updates, plan.identities, strict=True):
    si = buf_to_slot.get(u.buf.uid)
    if si is None:
      si = len(unique_slots)
      buf_to_slot[u.buf.uid] = si
      unique_slots.append((u, ident))
    slot_of_upd.append(si)

  # Probe atomic support before emitting
  for u in plan.updates:
    probe_st = ir.Store(u.buf, ir.Const(0, Int64), ir.Const(0, u.buf.type.elt), atomic=u.op, atomic_fold=u.fold)
    if not emit_cuda_atomic_store(em, probe_st, em.ctype(u.buf.type.elt), c_zero_literal(em, u.buf.type.elt), [], ""):
      return None

  sh_vars = [ir.Var(f"parakeet_bsh_{k}", BufType(u.buf.type.elt)) for k, (u, _) in enumerate(unique_slots)]
  id_vars = [ir.Var(f"parakeet_bsid_{k}", u.buf.type.elt) for k, (u, _) in enumerate(unique_slots)]

  body: list[KernelStmt] = [
    BuiltinThreadIds(need_tid=True),
    AssignStmt("parakeet_n", f"(long long)({em.expr(plan.total)})", decl_type=Int64, const=True),
    AssignStmt("parakeet_dsize", f"(long long)({em.expr(plan.dest_size)})", decl_type=Int64, const=True),
    ReturnGuard("parakeet_n <= 0"),
    AssignStmt(
      "parakeet_use_smem",
      f"(parakeet_dsize > 0 && parakeet_dsize <= {plan.max_bins}LL && parakeet_n >= parakeet_dsize * 4LL)",
      decl_type=Int32,
      const=True,
    ),
    SharedArrayDecl("parakeet_sh_raw", UInt64, count=smem_words),
  ]
  if has_checks:
    body.append(SharedArrayDecl("parakeet_blk_fail", Int32, count=None))
    body.append(ScopeGuard(IssueScope.CTA, (AssignStmt("parakeet_blk_fail", "0"),), lane_id=0))

  body.append(AssignStmt("parakeet_sh_off", "0", decl_type=Int64))
  for (u, ident), sh_v, id_v in zip(unique_slots, sh_vars, id_vars, strict=True):
    elt = u.buf.type.elt
    body.append(SmemPtrCast(sh_v, "parakeet_sh_raw", "parakeet_sh_off", "parakeet_dsize", align_bytes=8))
    body.append(AssignStmt(id_v.name, f"({em.ctype(elt)})({em.expr(ident)})", decl_type=elt, const=True))

  body.append(
    IfBranch(
      "parakeet_use_smem",
      (
        ForLoop(
          var="parakeet_si",
          start="parakeet_tid",
          stop="parakeet_dsize",
          step=str(threads),
          declare_var=True,
          var_type=Int64,
          body=tuple(
            AssignStmt(f"{em.data(sh_v)}[parakeet_si]", id_v.name) for sh_v, id_v in zip(sh_vars, id_vars, strict=True)
          ),
        ),
      ),
    )
  )
  body.append(SyncThreads(IssueScope.CTA))

  declared = frozenset(v.uid for v in (*scalars, *bufs, *plan.index))
  body.append(LocalDeclsForIR(tuple(body_stmts), declared))
  if has_checks:
    body.append(AssignStmt("parakeet_bs_failed", "0", decl_type=Int32))
  body.append(
    AssignStmt("parakeet_gstride", f"(long long)gridDim.x * (long long){threads}", decl_type=Int64, const=True)
  )

  pos_v = ir.Var("parakeet_bs_pos", Int64)
  val_vars = [ir.Var(f"parakeet_bs_v_{k}", u.buf.type.elt) for k, u in enumerate(plan.updates)]
  upd_stmts: list[KernelStmt] = []
  if any(u.target is None for u in plan.updates):
    upd_stmts.append(AssignStmt(pos_v.name, f"(long long)({em.expr(plan.target)})", decl_type=Int64, const=True))
  upd_pos_vars: list[ir.Var] = []
  for k, u in enumerate(plan.updates):
    if u.target is None:
      upd_pos_vars.append(pos_v)
    else:
      upv = ir.Var(f"parakeet_bs_pos_{k}", Int64)
      upd_stmts.append(AssignStmt(upv.name, f"(long long)({em.expr(u.target)})", decl_type=Int64, const=True))
      upd_pos_vars.append(upv)
  for u, vv in zip(plan.updates, val_vars, strict=True):
    upd_stmts.append(
      AssignStmt(vv.name, f"({em.ctype(u.buf.type.elt)})({em.expr(u.value)})", decl_type=u.buf.type.elt, const=True)
    )

  smem_atomics = tuple(
    AtomicStoreStmt(ir.Store(sh_vars[slot_of_upd[k]], upv, vv, atomic=u.op, atomic_fold=u.fold), value_expr=vv.name)
    for k, (u, upv, vv) in enumerate(zip(plan.updates, upd_pos_vars, val_vars, strict=True))
  )
  glob_atomics = tuple(
    AtomicStoreStmt(ir.Store(u.buf, upv, vv, atomic=u.op, atomic_fold=u.fold), value_expr=vv.name)
    for u, upv, vv in zip(plan.updates, upd_pos_vars, val_vars, strict=True)
  )
  upd_stmts.append(IfBranch("parakeet_use_smem", smem_atomics, glob_atomics))

  inner_exec: tuple[KernelStmt, ...] = (
    IRStmtBlock(tuple(body_stmts)),
    IfBranch(plan.where, tuple(upd_stmts)) if plan.where is not None else BlockScope(tuple(upd_stmts)),
  )
  checked_exec: KernelStmt = (
    CheckGuardBlock(
      fail_label="parakeet_bs_fail",
      fail_flag_var="parakeet_bs_failed",
      blk_fail_smem="parakeet_blk_fail",
      body=inner_exec,
      atomic_blk_fail=True,
      break_on_fail=True,
      wrap_block=True,
    )
    if has_checks
    else BlockScope(inner_exec)
  )

  body.append(
    ForLoop(
      var="parakeet_flat",
      start=f"(long long)blockIdx.x * (long long){threads} + (long long)parakeet_tid",
      stop="parakeet_n",
      step="parakeet_gstride",
      declare_var=True,
      var_type=Int64,
      body=(
        UnravelCoordsStmt("parakeet_flat", tuple(plan.index), tuple(plan.shape), use_floordiv=True),
        checked_exec,
      ),
    )
  )

  # Flush non-identity SMEM bins to global memory
  bi_v = ir.Var("parakeet_bi", Int64)
  flush_stmts: list[KernelStmt] = []
  for k, ((u, _ident), sh_v, id_v) in enumerate(zip(unique_slots, sh_vars, id_vars, strict=True)):
    elt = u.buf.type.elt
    bv_v = ir.Var(f"parakeet_bv_{k}", elt)
    flush_stmts.append(AssignStmt(bv_v.name, f"{em.data(sh_v)}[{bi_v.name}]", decl_type=elt, const=True))
    fl_atomic = AtomicStoreStmt(ir.Store(u.buf, bi_v, bv_v, atomic=u.op, atomic_fold=u.fold), value_expr=bv_v.name)
    if u.op == "fold" and elt.is_float:
      flush_stmts.append(FloatBitNeIf(bv_v, id_v, str(k), (fl_atomic,)))
    else:
      flush_stmts.append(IfBranch(f"{bv_v.name} != {id_v.name}", (fl_atomic,)))

  flush_loop = ForLoop(
    var=bi_v,
    start="parakeet_tid",
    stop="parakeet_dsize",
    step=str(threads),
    declare_var=True,
    var_type=Int64,
    body=tuple(flush_stmts),
  )
  body.append(
    IfBranch(
      "parakeet_use_smem",
      (
        SyncThreads(IssueScope.CTA),
        IfBranch("!parakeet_blk_fail", (flush_loop,)) if has_checks else flush_loop,
      ),
    )
  )

  dim = ("c", int(plan.nblocks.value)) if isinstance(plan.nblocks, ir.Const) else ("v", plan.nblocks.name)
  meta = {
    "bm": 1,
    "bn": 1,
    "bk": 1,
    "tm": 1,
    "tn": 1,
    "threads": threads,
    "shape": [("c", 1), dim],
  }
  contract = LaunchContract.from_params(
    params,
    threads_per_block=threads,
    grid_shape_meta=(("c", 1), dim),
    extra_meta=meta,
  )
  fn = KernelFn(
    name="parakeet_kernel",
    params=params,
    body=tuple(body),
    launch_contract=contract,
    target=target,
    zero_trip_guarded=True,
    use_launch_bounds=False,
  )
  written = {u.buf.uid for u in plan.updates}
  return emit_cuda_kernel_plan(
    loop,
    fn,
    em,
    prelude,
    scalars=scalars,
    bufs=bufs,
    written={v.uid for v in bufs if v.uid in written},
    extra={"tiled": meta, "block_scatter": True},
    verify=True,
  )


__all__ = [
  "CUDA_ATOMIC_CAS_TYPES",
  "CUDA_ATOMIC_INT_TYPES",
  "CUDA_ATOMIC_OPS",
  "build_column_reduce_kernel_fn",
  "build_warp_reduce_kernel_fn",
  "canonical_atomic_op",
  "column_reduce_geometry",
  "emit_cuda_atomic_cas_monoid",
  "emit_cuda_atomic_store",
  "emit_host_atomic_store",
  "generate_block_filter_cuda_kernel",
  "generate_block_reduce_cuda_kernel",
  "generate_block_scatter_cuda_kernel",
  "generate_chained_scan_cuda_kernel",
  "generate_column_reduce_cuda_kernel",
  "generate_column_reduce_cuda_kernel_general",
  "generate_row_scatter_cuda_kernel",
  "generate_warp_reduce_cuda_kernel",
  "generate_warp_reduce_cuda_kernel_general",
  "generate_warp_reduce_metal_kernel",
  "hoist_warp_reduce_plan",
]
