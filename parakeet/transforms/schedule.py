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


def _const_int(
  e: ir.Expr,
  facts: IndexFacts,
  depth: int = 0,
  *,
  mutable_uids: frozenset[int] = frozenset(),
) -> int | None:
  """Return statically sound integer constant value of ``e`` without chasing mutable vars."""
  if depth > 8:
    return None
  if isinstance(e, ir.Const) and isinstance(e.value, (int, bool)):
    return int(e.value)
  if isinstance(e, ir.Var):
    if e.uid in mutable_uids:
      return None
    if hasattr(facts, "defs"):
      defn = facts.defs.get(e.uid)
      if defn is not None:
        return _const_int(defn, facts, depth + 1, mutable_uids=mutable_uids)
    return None
  if isinstance(e, ir.Cast):
    if e.type == ops.I and e.arg.type.strong.kind in "iu":
      return _const_int(e.arg, facts, depth + 1, mutable_uids=mutable_uids)
    return None
  if isinstance(e, ir.Prim) and len(e.args) == 2:
    a = _const_int(e.args[0], facts, depth + 1, mutable_uids=mutable_uids)
    b = _const_int(e.args[1], facts, depth + 1, mutable_uids=mutable_uids)
    if a is None or b is None:
      return None
    if e.op == "add":
      return a + b
    if e.op == "sub" and e.type.strong.kind == "i":
      return a - b
    if e.op == "mul":
      return a * b
    if e.op == "min":
      return min(a, b)
    if e.op == "max":
      return max(a, b)
  return None


def _collect_mutable_uids(fn: ir.Function) -> frozenset[int]:
  """Return UIDs of variables defined more than once (including parameters that
  are later reassigned) or defined anywhere inside a loop/operator body."""
  counts: dict[int, int] = {}
  for p in fn.params:
    if isinstance(p, ir.Var):
      counts[p.uid] = 1
    elif isinstance(p, ir.ArrayParam):
      counts[p.buf.uid] = 1
      counts[p.offset.uid] = 1
      for d in p.shape:
        counts[d.uid] = 1
      if p.strides:
        for st in p.strides:
          counts[st.uid] = 1
  mutable: set[int] = set()

  def _walk(block: list[ir.Stmt], in_loop: bool) -> None:
    for st in block:
      for v in ir.stmt_defs(st):
        c = counts.get(v.uid, 0) + 1
        counts[v.uid] = c
        if in_loop or c > 1:
          mutable.add(v.uid)
      child_in_loop = in_loop or isinstance(
        st,
        (
          ir.ForRange,
          ir.While,
          ir.ParLoop,
          ir.IndexMap,
          ir.IndexTile,
          ir.IndexReduce,
          ir.IndexScan,
          ir.IndexWavefront,
          ir.IndexFilter,
          ir.IndexExpand,
          ir.IndexScatter,
        ),
      )
      for blk in ir.sub_blocks(st):
        _walk(blk, child_in_loop)

  _walk(fn.body, False)
  return frozenset(mutable)


def _expr_upper_bound(
  e: ir.Expr,
  facts: IndexFacts,
  upper: dict[int, int] | None = None,
  depth: int = 0,
  *,
  mutable_uids: frozenset[int] = frozenset(),
  in_def: bool = False,
) -> int | None:
  """Return a statically sound constant upper bound on integer expression ``e``."""
  if depth > 8:
    return None
  c = _const_int(e, facts, mutable_uids=mutable_uids)
  if c is not None:
    return c
  if isinstance(e, ir.Var):
    ub = upper.get(e.uid) if (upper and (not in_def or e.uid not in mutable_uids)) else None
    defn = facts.defs.get(e.uid) if hasattr(facts, "defs") else None
    if defn is not None and e.uid not in mutable_uids:
      du = _expr_upper_bound(defn, facts, upper, depth + 1, mutable_uids=mutable_uids, in_def=True)
      if du is not None:
        ub = du if ub is None else min(ub, du)
    return ub
  if isinstance(e, ir.Cast):
    if e.type == ops.I and e.arg.type.strong.kind in "iu":
      return _expr_upper_bound(e.arg, facts, upper, depth + 1, mutable_uids=mutable_uids, in_def=in_def)
    return None
  if isinstance(e, ir.Prim) and len(e.args) == 2:
    if e.op == "min":
      ua = _expr_upper_bound(e.args[0], facts, upper, depth + 1, mutable_uids=mutable_uids, in_def=in_def)
      ub = _expr_upper_bound(e.args[1], facts, upper, depth + 1, mutable_uids=mutable_uids, in_def=in_def)
      if ua is not None and ub is not None:
        return min(ua, ub)
      return ua if ua is not None else ub
    if e.op == "max":
      ua = _expr_upper_bound(e.args[0], facts, upper, depth + 1, mutable_uids=mutable_uids, in_def=in_def)
      ub = _expr_upper_bound(e.args[1], facts, upper, depth + 1, mutable_uids=mutable_uids, in_def=in_def)
      if ua is not None and ub is not None:
        return max(ua, ub)
      return None
    if e.op == "add":
      ua = _expr_upper_bound(e.args[0], facts, upper, depth + 1, mutable_uids=mutable_uids, in_def=in_def)
      ub = _expr_upper_bound(e.args[1], facts, upper, depth + 1, mutable_uids=mutable_uids, in_def=in_def)
      if ua is not None and ub is not None:
        return ua + ub
      return None
    if e.op == "sub":
      # Unsigned subtraction wraps modulo 2^w when a < b, invalidating ua - cb.
      if e.type.strong.kind == "i":
        ua = _expr_upper_bound(e.args[0], facts, upper, depth + 1, mutable_uids=mutable_uids, in_def=in_def)
        cb = _const_int(e.args[1], facts, mutable_uids=mutable_uids)
        if ua is not None and cb is not None:
          return ua - cb
      return None
  return None


def _shape_upper_bound(
  shape: tuple[ir.Expr, ...],
  facts: IndexFacts,
  upper: dict[int, int] | None = None,
  *,
  mutable_uids: frozenset[int] = frozenset(),
) -> int | None:
  """Return a static compile-time upper bound on ``prod(shape)`` from constants,
  pure single-assignment integer definitions, and dominating ``Check`` / ``If``
  guards (without adding demand-driven shape specialization guards)."""
  total = 1
  for d in shape:
    c = _expr_upper_bound(d, facts, upper, mutable_uids=mutable_uids)
    if c is None:
      return None
    if c <= 0:
      return 0
    total *= c
  return total


def _record_cond_upper(
  cond: ir.Expr,
  facts: IndexFacts,
  upper: dict[int, int],
  *,
  mutable_uids: frozenset[int] = frozenset(),
) -> None:
  """Record constant upper bounds ``v <= c`` implied by a true boolean ``cond``."""
  if isinstance(cond, ir.Prim):
    if cond.op == "and" and len(cond.args) == 2:
      _record_cond_upper(cond.args[0], facts, upper, mutable_uids=mutable_uids)
      _record_cond_upper(cond.args[1], facts, upper, mutable_uids=mutable_uids)
      return
    if len(cond.args) == 2:
      lhs, rhs = cond.args
      if cond.op in ("le", "lt", "eq"):
        cr = _const_int(rhs, facts, mutable_uids=mutable_uids)
        if isinstance(lhs, ir.Var) and cr is not None:
          ub = cr - 1 if cond.op == "lt" else cr
          prev = upper.get(lhs.uid)
          upper[lhs.uid] = ub if prev is None else min(prev, ub)
      if cond.op in ("ge", "gt", "eq"):
        cl = _const_int(lhs, facts, mutable_uids=mutable_uids)
        if isinstance(rhs, ir.Var) and cl is not None:
          ub = cl - 1 if cond.op == "gt" else cl
          prev = upper.get(rhs.uid)
          upper[rhs.uid] = ub if prev is None else min(prev, ub)


def _positivity_guard_var(
  cond: ir.Expr,
  facts: IndexFacts,
  *,
  mutable_uids: frozenset[int] = frozenset(),
) -> ir.Var | None:
  """If ``cond`` is equivalent to ``v > 0`` (or ``v >= 1``), return ``v``."""
  if not (isinstance(cond, ir.Prim) and len(cond.args) == 2):
    return None
  lhs, rhs = cond.args
  if cond.op == "gt" and isinstance(lhs, ir.Var) and _const_int(rhs, facts, mutable_uids=mutable_uids) == 0:
    return lhs
  if cond.op == "ge" and isinstance(lhs, ir.Var) and _const_int(rhs, facts, mutable_uids=mutable_uids) == 1:
    return lhs
  if cond.op == "lt" and isinstance(rhs, ir.Var) and _const_int(lhs, facts, mutable_uids=mutable_uids) == 0:
    return rhs
  if cond.op == "le" and isinstance(rhs, ir.Var) and _const_int(lhs, facts, mutable_uids=mutable_uids) == 1:
    return rhs
  return None


def _record_if_check_upper(
  s: ir.If,
  facts: IndexFacts,
  upper: dict[int, int],
  *,
  mutable_uids: frozenset[int] = frozenset(),
) -> None:
  """If ``s`` is ``if (v > 0): ... check (v <= C) ...`` with empty ``orelse`` and
  ``C >= 0`` and ``v`` is never mutated anywhere inside ``s.then``, then
  ``v <= C`` holds unconditionally after ``s``."""
  if s.orelse:
    return
  v = _positivity_guard_var(s.cond, facts, mutable_uids=mutable_uids)
  if v is None:
    return
  if any(u.uid == v.uid for st in ir.walk_stmts(s.then) for u in ir.stmt_defs(st)):
    return
  branch_upper: dict[int, int] = {}
  for st in s.then:
    if isinstance(st, ir.Check):
      _record_cond_upper(st.cond, facts, branch_upper, mutable_uids=mutable_uids)
    elif any(isinstance(u, (ir.Break, ir.Continue)) for u in ir.walk_stmts([st])):
      break
  ub = branch_upper.get(v.uid)
  if ub is not None and ub >= 0:
    prev = upper.get(v.uid)
    upper[v.uid] = ub if prev is None else min(prev, ub)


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
  upper: dict[int, int] | None,
  allow_parallel: bool,
  is_gpu: bool,
  in_parallel: bool,
  enclosing: AxisBinding,
  mutable_uids: frozenset[int] = frozenset(),
) -> OpSchedule:
  rank = len(shape)
  if not semantically_parallel:
    return OpSchedule((AxisBinding.SERIAL,) * rank, AxisBinding.SERIAL, non_par_reason)
  if in_parallel:
    axes = _gpu_inner_axes(rank, enclosing) if is_gpu else _cpu_serial_axes(rank, vectorizable)
    return OpSchedule(axes, AxisBinding.SERIAL, "nested")
  if not allow_parallel:
    return OpSchedule(_cpu_serial_axes(rank, vectorizable), AxisBinding.SERIAL, "backend_serial")
  hi = _shape_upper_bound(shape, facts, upper, mutable_uids=mutable_uids)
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
  upper: dict[int, int],
  mutable_uids: frozenset[int],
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
        upper=upper,
        mutable_uids=mutable_uids,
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
      s.body,
      facts=facts,
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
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
        upper=dict(upper),
        mutable_uids=mutable_uids,
        allow_parallel=allow_parallel,
        is_gpu=is_gpu,
        in_parallel=child_in_par,
        enclosing=child_enc,
      )
    _schedule_block(
      s.body,
      facts=facts,
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
    )
    return

  if isinstance(s, ir.IndexReduce):
    from .algebraic_properties import is_associative_fold

    assoc = all(is_associative_fold(f, s.body)[0] for f in s.folds)
    vec = s.where is None and bool(s.folds) and all(_simd_reduce_op(f) is not None for f in s.folds)
    heavy = loop_depth(s.body) > 0
    sched = _decide_general(
      s.shape,
      semantically_parallel=assoc,
      non_par_reason="non_associative",
      vectorizable=vec,
      heavy=heavy,
      facts=facts,
      upper=upper,
      mutable_uids=mutable_uids,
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
      s.pre,
      facts=facts,
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
    )
    _schedule_block(
      s.body,
      facts=facts,
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
    )
    for f in s.folds:
      _schedule_block(
        f.combine,
        facts=facts,
        upper=dict(upper),
        mutable_uids=mutable_uids,
        allow_parallel=allow_parallel,
        is_gpu=is_gpu,
        in_parallel=child_in_par,
        enclosing=child_enc,
      )
    return

  if isinstance(s, ir.IndexScan):
    from .algebraic_properties import is_associative_fold

    assoc = s.parallel or is_associative_fold(s.fold, s.body)[0]
    heavy = loop_depth(s.body) > 0
    sched = _decide_general(
      (s.n,),
      semantically_parallel=assoc,
      non_par_reason="non_associative",
      vectorizable=False,
      heavy=heavy,
      facts=facts,
      upper=upper,
      mutable_uids=mutable_uids,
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
      s.body,
      facts=facts,
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
    )
    _schedule_block(
      s.fold.combine,
      facts=facts,
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
    )
    _schedule_block(
      s.emit,
      facts=facts,
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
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
      upper=upper,
      mutable_uids=mutable_uids,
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
      s.body,
      facts=facts,
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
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
      upper=upper,
      mutable_uids=mutable_uids,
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
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
    )
    _schedule_block(
      s.emit_body,
      facts=facts,
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
    )
    return

  if isinstance(s, ir.IndexScatter):

    def _scatter_update_parallelizable(u: ir.ScatterUpdate) -> bool:
      if u.op == "assign" or not (u.associative and u.commutative):
        return False
      if u.op == "fold":
        if u.fold is None:
          return False
        if u.fold.carries:
          # Coupled multi-field scatters parallelize via CPU privatization when all fields have proven identities.
          return False if is_gpu else (u.fold.init is not None and all(c.init is not None for c in u.fold.carries))
        # GPU lock-free CAS atomics do not require an identity; CPU privatization requires u.fold.init
        return True if is_gpu else (u.fold.init is not None)
      if u.op == "fold_carry":
        return not is_gpu
      return fold_identity(u.op, u.buf.type.elt) is not None

    assoc = bool(s.updates) and all(_scatter_update_parallelizable(u) for u in s.updates)
    heavy = loop_depth(s.body) > 0
    sched = _decide_general(
      s.shape,
      semantically_parallel=assoc,
      non_par_reason="non_associative",
      vectorizable=False,
      heavy=heavy,
      facts=facts,
      upper=upper,
      mutable_uids=mutable_uids,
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
      s.body,
      facts=facts,
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=child_in_par,
      enclosing=child_enc,
    )
    return

  if isinstance(s, ir.ParLoop):
    enc = AxisBinding.GPU_GRID if is_gpu else AxisBinding.THREAD_POOL
    _schedule_block(
      s.body,
      facts=facts,
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=True,
      enclosing=enc,
    )
    return

  if isinstance(s, ir.If):
    then_upper = dict(upper)
    _record_cond_upper(s.cond, facts, then_upper, mutable_uids=mutable_uids)
    _schedule_block(
      s.then,
      facts=facts,
      upper=then_upper,
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=in_parallel,
      enclosing=enclosing,
    )
    _schedule_block(
      s.orelse,
      facts=facts,
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=in_parallel,
      enclosing=enclosing,
    )
    return

  if isinstance(s, (ir.ForRange, ir.While)):
    mutated = {v.uid for st in ir.walk_stmts(s.body) for v in ir.stmt_defs(st)}
    if isinstance(s, ir.ForRange):
      mutated.add(s.var.uid)
    loop_upper = {uid: ub for uid, ub in upper.items() if uid not in mutated}
    _schedule_block(
      s.body,
      facts=facts,
      upper=loop_upper,
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=in_parallel,
      enclosing=enclosing,
    )
    return

  for blk in ir.sub_blocks(s):
    _schedule_block(
      blk,
      facts=facts,
      upper=dict(upper),
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=in_parallel,
      enclosing=enclosing,
    )


def _schedule_block(
  stmts: list[ir.Stmt],
  *,
  facts: IndexFacts,
  upper: dict[int, int],
  mutable_uids: frozenset[int],
  allow_parallel: bool,
  is_gpu: bool,
  in_parallel: bool,
  enclosing: AxisBinding,
) -> None:
  for s in stmts:
    _schedule_stmt(
      s,
      facts=facts,
      upper=upper,
      mutable_uids=mutable_uids,
      allow_parallel=allow_parallel,
      is_gpu=is_gpu,
      in_parallel=in_parallel,
      enclosing=enclosing,
    )
    if isinstance(s, ir.Check):
      _record_cond_upper(s.cond, facts, upper, mutable_uids=mutable_uids)
    elif isinstance(s, ir.If):
      for st in ir.walk_stmts(s.then) if s.then else ():
        for v in ir.stmt_defs(st):
          upper.pop(v.uid, None)
      for st in ir.walk_stmts(s.orelse) if s.orelse else ():
        for v in ir.stmt_defs(st):
          upper.pop(v.uid, None)
      _record_if_check_upper(s, facts, upper, mutable_uids=mutable_uids)
    elif isinstance(s, (ir.ForRange, ir.While)):
      if isinstance(s, ir.ForRange):
        upper.pop(s.var.uid, None)
      for st in ir.walk_stmts(s.body):
        for v in ir.stmt_defs(st):
          upper.pop(v.uid, None)
    else:
      for v in ir.stmt_defs(s):
        upper.pop(v.uid, None)


def schedule_ops(fn: ir.Function, options=None, target=None, ctx=None) -> None:
  """Attach a target-aware :class:`OpSchedule` to every operator in ``fn``."""
  from .analysis_context import current_analysis_context

  if ctx is None:
    active = current_analysis_context()
    if active is not None and active.fn is fn:
      ctx = active
  if target is None and options is not None:
    target = getattr(options, "target", None)
  is_gpu = bool(target is not None and getattr(target, "is_gpu", False))
  allow_parallel = bool(getattr(options, "parallel", True)) if options is not None else True
  facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  mutable_uids = _collect_mutable_uids(fn)
  _schedule_block(
    fn.body,
    facts=facts,
    upper={},
    mutable_uids=mutable_uids,
    allow_parallel=allow_parallel,
    is_gpu=is_gpu,
    in_parallel=False,
    enclosing=AxisBinding.SERIAL,
  )
