"""Target-aware execution scheduling pass (Issue #155).

Decouples *dependence semantics* (``ordered``, associative ``Fold.op``,
``IndexScatter`` associative updates) from *hardware execution schedules*
(:class:`~parakeet.syntax.ir.OpSchedule` and
:class:`~parakeet.syntax.ir.AxisBinding`).

Semantic frontend and middle-end passes (elaboration, autodiff, ``loop_lift``,
``fusion``, ``pairwise_fold``, ``monoid_tile``, ``tiling``) rewrite operator
trees without committing to flat parallelization flags.  Right before lowering,
:func:`schedule_ops` walks the function once with :class:`IndexFacts` and
:class:`TargetProfile`, binding every operator to a validated, conflict-free
:class:`OpSchedule` covering:

- CPU hierarchy: ``THREAD_POOL``, ``CACHE_TILE``, ``SIMD``, ``SERIAL``
- GPU hierarchy: ``GPU_GRID``, ``GPU_SHARED``, ``GPU_WARP``, ``GPU_LANE``, ``GPU_REG``
"""

from __future__ import annotations

from ..syntax import ir, ops
from ..syntax.ir import AxisBinding, OpSchedule
from .algebraic_properties import analyze_combiner_ir
from .analysis import IndexFacts
from .lowering import depth as loop_depth
from .lowering import identity as fold_identity

TINY_PARALLEL_THRESHOLD = 64

SIMD_REDUCE_OPS = ops.ASSOCIATIVE  # add, mul, min, max, and, or, bitand, bitor, bitxor

SCHEDULABLE_OPERATORS = (
  ir.IndexMap,
  ir.IndexReduce,
  ir.IndexFilter,
  ir.IndexExpand,
  ir.IndexScan,
  ir.IndexTile,
  ir.IndexScatter,
)


def _simd_reduce_op(f: ir.Fold) -> str | None:
  """Return the SIMD-vectorizable associative primitive op for ``f``, or ``None``."""
  if f.carries:
    return None
  if not f.combine:
    return f.op if f.op in SIMD_REDUCE_OPS else None
  laws = analyze_combiner_ir(f.combine, [f.a], [f.b], [f.combined])
  if len(laws) == 1 and laws[0].associative and laws[0].canonical_op in SIMD_REDUCE_OPS:
    return laws[0].canonical_op
  return None


def _shape_upper_bound(shape: tuple[ir.Expr, ...], facts: IndexFacts) -> int | None:
  """Return a static compile-time upper bound on ``prod(shape)`` from constants
  and pure single-assignment integer definitions (without adding demand-driven
  shape specialization guards)."""
  total = 1
  for d in shape:
    c = facts.const(d) if hasattr(facts, "const") else (int(d.value) if isinstance(d, ir.Const) else None)
    if c is None:
      return None
    if c <= 0:
      return 0
    total *= c
  return total


def _cpu_serial_axes(rank: int, vectorizable: bool = True) -> tuple[AxisBinding, ...]:
  if rank <= 0:
    return ()
  if not vectorizable:
    return (AxisBinding.SERIAL,) * rank
  return (*((AxisBinding.SERIAL,) * (rank - 1)), AxisBinding.SIMD)


def _gpu_inner_axes(rank: int, enclosing: AxisBinding) -> tuple[AxisBinding, ...]:
  if rank <= 0:
    return ()
  if enclosing in (AxisBinding.GPU_SHARED, AxisBinding.GPU_WARP):
    return (*((AxisBinding.GPU_LANE,) * (rank - 1)), AxisBinding.GPU_REG)
  return (AxisBinding.GPU_REG,) * rank


def _outer_parallel_axes(rank: int, is_gpu: bool, vectorizable: bool = True) -> tuple[AxisBinding, ...]:
  if rank <= 0:
    return ()
  if is_gpu:
    if rank == 1:
      return (AxisBinding.GPU_GRID,)
    return (*((AxisBinding.GPU_GRID,) * (rank - 1)), AxisBinding.GPU_LANE)
  if rank == 1:
    return (AxisBinding.THREAD_POOL,)
  inner = AxisBinding.SIMD if vectorizable else AxisBinding.SERIAL
  return (AxisBinding.THREAD_POOL, *((AxisBinding.SERIAL,) * (rank - 2)), inner)


def _decide_general(
  shape: tuple[ir.Expr, ...],
  *,
  semantically_parallel: bool,
  non_par_reason: str,
  vectorizable: bool,
  heavy: bool,
  facts: IndexFacts,
  allow_parallel: bool,
  is_gpu: bool,
  in_parallel: bool,
  enclosing: AxisBinding,
) -> OpSchedule:
  rank = len(shape)
  if not semantically_parallel:
    return OpSchedule((AxisBinding.SERIAL,) * rank, AxisBinding.SERIAL, non_par_reason)
  if in_parallel:
    axes = _gpu_inner_axes(rank, enclosing) if is_gpu else _cpu_serial_axes(rank, vectorizable)
    return OpSchedule(axes, AxisBinding.SERIAL, "nested")
  if not allow_parallel:
    return OpSchedule(_cpu_serial_axes(rank, vectorizable), AxisBinding.SERIAL, "backend_serial")
  hi = _shape_upper_bound(shape, facts)
  # One output can combine a whole grid of partials. Keep such work on the
  # GPU even when the number of output lanes cannot amortize a CPU thread pool.
  if hi is not None and hi < TINY_PARALLEL_THRESHOLD and (not heavy or hi == 0 or (hi == 1 and not is_gpu)):
    axes = (AxisBinding.SERIAL,) * rank if is_gpu else _cpu_serial_axes(rank, vectorizable)
    return OpSchedule(axes, AxisBinding.SERIAL, "unit" if hi <= 1 else "tiny")
  dispatch = AxisBinding.GPU_GRID if is_gpu else AxisBinding.THREAD_POOL
  axes = _outer_parallel_axes(rank, is_gpu, vectorizable)
  return OpSchedule(axes, dispatch, "gpu_grid" if is_gpu else "cpu_threads")


def _coalesce_map(s, facts):
  """Choose a contiguous lane axis when it benefits all accesses of an independent map."""
  if len(s.index) < 2 or s.warp_reduce is not None or s.column_reduce is not None:
    return False
  addresses = []
  for stmt in s.body:
    if not isinstance(stmt, (ir.Assign, ir.Store, ir.Comment, ir.ReleaseScope)):
      return False
    if isinstance(stmt, ir.Store):
      if stmt.atomic:
        return False
      addresses.append(stmt.index)
    for expr in ir.stmt_exprs(stmt):
      for e in ir.walk_expr(expr):
        if isinstance(e, ir.RtCall):
          return False
        if isinstance(e, ir.Load):
          addresses.append(e.index)

  # Adjacent lanes may broadcast a read or traverse it in either direction.
  # Keep source order on ties and when accesses disagree about the fast axis.
  def contiguous(axis):
    return all(facts.axis_stride(addr, axis) in (-1, 0, 1) for addr in addresses)

  if not addresses or contiguous(s.index[-1]):
    return False
  for k in reversed(range(len(s.index) - 1)):
    if isinstance(s.shape[k], ir.Const) and s.shape[k].value < 8:
      continue
    if contiguous(s.index[k]) and any(facts.axis_stride(addr, s.index[k]) in (-1, 1) for addr in addresses):
      s.shape = (*s.shape[:k], *s.shape[k + 1 :], s.shape[k])
      s.index = (*s.index[:k], *s.index[k + 1 :], s.index[k])
      return True
  return False


def _schedule_stmt(
  s: ir.Stmt,
  *,
  facts: IndexFacts,
  allow_parallel: bool,
  is_gpu: bool,
  in_parallel: bool,
  enclosing: AxisBinding,
) -> None:
  if isinstance(s, ir.IndexMap):
    rank = len(s.shape)
    if s.warp_reduce is not None and is_gpu and allow_parallel and not in_parallel and not s.ordered:
      axes = (*((AxisBinding.GPU_GRID,) * max(rank - 1, 0)), AxisBinding.GPU_WARP) if rank > 0 else ()
      sched = OpSchedule(axes, AxisBinding.GPU_WARP, "gpu_warp_reduce")
    else:
      heavy = loop_depth(s.body) > 0
      sched = _decide_general(
        s.shape,
        semantically_parallel=not s.ordered,
        non_par_reason="ordered",
        vectorizable=not s.ordered,
        heavy=heavy,
        facts=facts,
        allow_parallel=allow_parallel,
        is_gpu=is_gpu,
        in_parallel=in_parallel,
        enclosing=enclosing,
      )
    if sched.dispatch == AxisBinding.GPU_GRID and _coalesce_map(s, facts):
      sched = OpSchedule(sched.axes, sched.dispatch, "gpu_coalesced")
    s.schedule = sched
    s.parallel = sched.is_parallel
    child_in_par = in_parallel or sched.is_parallel
    child_enc = sched.dispatch if sched.is_parallel else enclosing
    _schedule_block(
      s.body, facts=facts, allow_parallel=allow_parallel, is_gpu=is_gpu, in_parallel=child_in_par, enclosing=child_enc
    )
    return

  if isinstance(s, ir.IndexTile):
    has_gpu_plan = s.monoidal_tile is not None or s.shared_tile is not None
    if has_gpu_plan and is_gpu and allow_parallel and not in_parallel:
      axes = tuple(AxisBinding.GPU_SHARED if b is not None else AxisBinding.GPU_GRID for b in s.tile_shape)
      reason = "gpu_monoidal_tile" if s.monoidal_tile is not None else "gpu_shared_tile"
      sched = OpSchedule(axes, AxisBinding.GPU_SHARED, reason)
    elif in_parallel:
      axes = tuple(AxisBinding.CACHE_TILE if b is not None else AxisBinding.SERIAL for b in s.tile_shape)
      sched = OpSchedule(axes, AxisBinding.SERIAL, "nested")
    elif not allow_parallel:
      axes = tuple(AxisBinding.CACHE_TILE if b is not None else AxisBinding.SERIAL for b in s.tile_shape)
      sched = OpSchedule(axes, AxisBinding.SERIAL, "backend_serial")
    else:
      dispatch = AxisBinding.GPU_GRID if is_gpu else AxisBinding.THREAD_POOL
      axes = tuple(
        (AxisBinding.GPU_SHARED if is_gpu else AxisBinding.CACHE_TILE) if b is not None else dispatch
        for b in s.tile_shape
      )
      sched = OpSchedule(axes, dispatch, "gpu_tile" if is_gpu else "cpu_cache_tile")
    s.schedule = sched
    s.parallel = sched.is_parallel
    child_in_par = in_parallel or sched.is_parallel
    child_enc = sched.dispatch if sched.is_parallel else enclosing
    for st in s.stages:
      _schedule_block(
        st.body,
        facts=facts,
        allow_parallel=allow_parallel,
        is_gpu=is_gpu,
        in_parallel=child_in_par,
        enclosing=child_enc,
      )
    _schedule_block(
      s.body, facts=facts, allow_parallel=allow_parallel, is_gpu=is_gpu, in_parallel=child_in_par, enclosing=child_enc
    )
    return

  if isinstance(s, ir.IndexReduce):
    assoc = all(f.op is not None for f in s.folds)
    vec = s.where is None and bool(s.folds) and all(_simd_reduce_op(f) is not None for f in s.folds)
    heavy = loop_depth(s.body) > 0
    sched = _decide_general(
      s.shape,
      semantically_parallel=assoc,
      non_par_reason="non_associative",
      vectorizable=vec,
      heavy=heavy,
      facts=facts,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=in_parallel,
      enclosing=enclosing,
    )
    s.schedule = sched
    s.parallel = sched.is_parallel
    child_in_par = in_parallel or sched.is_parallel
    child_enc = sched.dispatch if sched.is_parallel else enclosing
    _schedule_block(
      s.pre, facts=facts, allow_parallel=allow_parallel, is_gpu=is_gpu, in_parallel=child_in_par, enclosing=child_enc
    )
    _schedule_block(
      s.body, facts=facts, allow_parallel=allow_parallel, is_gpu=is_gpu, in_parallel=child_in_par, enclosing=child_enc
    )
    for f in s.folds:
      _schedule_block(
        f.combine,
        facts=facts,
        allow_parallel=allow_parallel,
        is_gpu=is_gpu,
        in_parallel=child_in_par,
        enclosing=child_enc,
      )
    return

  if isinstance(s, ir.IndexScan):
    assoc = s.fold.op is not None or s.parallel
    heavy = loop_depth(s.body) > 0
    sched = _decide_general(
      (s.n,),
      semantically_parallel=assoc,
      non_par_reason="non_associative",
      vectorizable=False,
      heavy=heavy,
      facts=facts,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=in_parallel,
      enclosing=enclosing,
    )
    s.schedule = sched
    s.parallel = sched.is_parallel
    child_in_par = in_parallel or sched.is_parallel
    child_enc = sched.dispatch if sched.is_parallel else enclosing
    _schedule_block(
      s.body, facts=facts, allow_parallel=allow_parallel, is_gpu=is_gpu, in_parallel=child_in_par, enclosing=child_enc
    )
    _schedule_block(
      s.fold.combine,
      facts=facts,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
    )
    _schedule_block(
      s.emit, facts=facts, allow_parallel=allow_parallel, is_gpu=is_gpu, in_parallel=child_in_par, enclosing=child_enc
    )
    return

  if isinstance(s, ir.IndexFilter):
    heavy = loop_depth(s.body) > 0
    sched = _decide_general(
      (s.n,),
      semantically_parallel=True,
      non_par_reason="",
      vectorizable=False,
      heavy=heavy,
      facts=facts,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=in_parallel,
      enclosing=enclosing,
    )
    s.schedule = sched
    s.parallel = sched.is_parallel
    child_in_par = in_parallel or sched.is_parallel
    child_enc = sched.dispatch if sched.is_parallel else enclosing
    _schedule_block(
      s.body, facts=facts, allow_parallel=allow_parallel, is_gpu=is_gpu, in_parallel=child_in_par, enclosing=child_enc
    )
    return

  if isinstance(s, ir.IndexExpand):
    heavy = loop_depth(s.count_body) > 0 or loop_depth(s.emit_body) > 0
    sched = _decide_general(
      (s.n,),
      semantically_parallel=True,
      non_par_reason="",
      vectorizable=False,
      heavy=heavy,
      facts=facts,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=in_parallel,
      enclosing=enclosing,
    )
    s.schedule = sched
    s.parallel = sched.is_parallel
    child_in_par = in_parallel or sched.is_parallel
    child_enc = sched.dispatch if sched.is_parallel else enclosing
    _schedule_block(
      s.count_body,
      facts=facts,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
    )
    _schedule_block(
      s.emit_body,
      facts=facts,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
    )
    return

  if isinstance(s, ir.IndexScatter):
    assoc = bool(s.updates) and all(fold_identity(u.op, u.buf.type.elt) is not None for u in s.updates)
    heavy = loop_depth(s.body) > 0
    sched = _decide_general(
      s.shape,
      semantically_parallel=assoc,
      non_par_reason="non_associative",
      vectorizable=False,
      heavy=heavy,
      facts=facts,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=in_parallel,
      enclosing=enclosing,
    )
    s.schedule = sched
    s.parallel = sched.is_parallel
    child_in_par = in_parallel or sched.is_parallel
    child_enc = sched.dispatch if sched.is_parallel else enclosing
    _schedule_block(
      s.body, facts=facts, allow_parallel=allow_parallel, is_gpu=is_gpu, in_parallel=child_in_par, enclosing=child_enc
    )
    return

  if isinstance(s, ir.ParLoop):
    enc = AxisBinding.GPU_GRID if is_gpu else AxisBinding.THREAD_POOL
    _schedule_block(s.body, facts=facts, allow_parallel=allow_parallel, is_gpu=is_gpu, in_parallel=True, enclosing=enc)
    return

  for blk in ir.sub_blocks(s):
    _schedule_block(
      blk, facts=facts, allow_parallel=allow_parallel, is_gpu=is_gpu, in_parallel=in_parallel, enclosing=enclosing
    )


def _schedule_block(
  stmts: list[ir.Stmt],
  *,
  facts: IndexFacts,
  allow_parallel: bool,
  is_gpu: bool,
  in_parallel: bool,
  enclosing: AxisBinding,
) -> None:
  for s in stmts:
    _schedule_stmt(
      s, facts=facts, allow_parallel=allow_parallel, is_gpu=is_gpu, in_parallel=in_parallel, enclosing=enclosing
    )


def schedule_ops(fn: ir.Function, options=None, target=None) -> None:
  """Attach a target-aware :class:`OpSchedule` to every operator in ``fn``."""
  if target is None and options is not None:
    target = getattr(options, "target", None)
  is_gpu = bool(target is not None and getattr(target, "is_gpu", False))
  allow_parallel = bool(getattr(options, "parallel", True)) if options is not None else True
  facts = IndexFacts.from_function(fn)
  _schedule_block(
    fn.body,
    facts=facts,
    allow_parallel=allow_parallel,
    is_gpu=is_gpu,
    in_parallel=False,
    enclosing=AxisBinding.SERIAL,
  )
