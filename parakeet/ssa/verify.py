"""Strict verifier for Parakeet's 5-op Value-Level SSA IR (`parakeet.ssa`).

Enforces:
1. Strict single-assignment SSA discipline (no duplicate SSA value definitions
   anywhere in a function, no use-before-def across nested blocks/regions).
2. `TensorGet` coordinate rank matches `TensorType.ndim` and every coordinate
   is integer-typed.
3. `ssa.Recur` causal offset cones (every offset tuple is strictly causal /
   lexicographically negative, non-zero, and matches recurrence rank) and field
   count parity across `fields`, `init_regions`, `predecessors`,
   `next_vals`, `initial`, and `results`.
4. `ssa.Scatter` enforces `ordered=True` whenever `op == "assign"`, and a
   valid `Fold` or scatter combiner op otherwise.
5. `SliceView` / `SetItem` / `SetSlice` base & `view_of` lineage validity
   and coordinate/slice rank matching.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import InternalError
from ..ndtypes import BufType, ScalarType
from ..syntax import ir
from . import ir as ssa
from .ir import (
  VALID_SCATTER_OPS,
  SetItem,
  SetSlice,
  SliceView,
  TensorGet,
  TensorType,
  walk_ssa_expr,
)


def _fail(fn: ssa.Function, phase: str, msg: str) -> None:
  where = f" ({phase})" if phase else ""
  raise InternalError(f"SSA verification failed for {fn.name}{where}: {msg}")


def _is_int(t: object) -> bool:
  return isinstance(t, ScalarType) and t.kind in "iu"


def _is_strictly_lex_negative(delta: tuple[int, ...]) -> bool:
  for d in delta:
    if d < 0:
      return True
    if d > 0:
      return False
  return False


class _ScopedSet:
  """Mutable visibility set with O(|added|) scoped rollback (avoids O(N^2) set copies)."""

  __slots__ = ("_items", "_trail")

  def __init__(self) -> None:
    self._items: set[int] = set()
    self._trail: list[int] = []

  def __contains__(self, uid: int) -> bool:
    return uid in self._items

  def add(self, uid: int) -> None:
    if uid not in self._items:
      self._items.add(uid)
      self._trail.append(uid)

  def update(self, uids) -> None:
    items = self._items
    trail = self._trail
    for uid in uids:
      if uid not in items:
        items.add(uid)
        trail.append(uid)

  def mark(self) -> int:
    return len(self._trail)

  def pop_to(self, m: int) -> None:
    items = self._items
    trail = self._trail
    while len(trail) > m:
      items.discard(trail.pop())

  def pop_returning(self, m: int) -> list[int]:
    items = self._items
    trail = self._trail
    popped = trail[m:]
    del trail[m:]
    for uid in popped:
      items.discard(uid)
    return popped


@dataclass(frozen=True, slots=True)
class _VerifyCtx:
  """Explicit recursive verification context carried into every nested SSA block."""

  allow_legacy: bool
  in_parallel: bool

  def with_parallel(self, child_in_par: bool) -> _VerifyCtx:
    if child_in_par == self.in_parallel:
      return self
    return _VerifyCtx(allow_legacy=self.allow_legacy, in_parallel=child_in_par)

  def with_legacy_allowed(self) -> _VerifyCtx:
    if self.allow_legacy:
      return self
    return _VerifyCtx(allow_legacy=True, in_parallel=self.in_parallel)


def verify_ssa(fn: ssa.Function, phase: str = "", *, allow_legacy: bool = True) -> ssa.Function:
  """Verify all structural, SSA, typing, causality, and lineage invariants of `fn`.

  When `allow_legacy=False`, any `LegacyStmt` outside an opaque
  `ssa.CustomAD.primal_body` fails verification so migrated operator families
  can assert zero fallback statements. `ssa.CustomAD.primal_body` explicitly
  permits `LegacyStmt` for opaque custom derivative rules while still
  enforcing nested-parallelism restrictions.

  Returns `fn` on success; raises `InternalError` on
  the first violation found.
  """
  all_defined_ssa: set[int] = set()
  visible_ssa = _ScopedSet()
  visible_vars = _ScopedSet()
  # Map SliceView result uid -> set of valid ancestor ssa.Val uids (including itself)
  view_ancestors: dict[int, set[int]] = {}
  val_t = ssa.Val
  tget_t = TensorGet
  var_t = ir.Var
  load_t = ir.Load
  const_t = ir.Const

  def define_ssa(v: ssa.Val, vis: _ScopedSet, context: str) -> None:
    if not isinstance(v, val_t):
      _fail(fn, phase, f"expected ssa.Val in {context}, got {type(v).__name__}")
    if v.uid in all_defined_ssa:
      _fail(fn, phase, f"duplicate SSA definition of {v!r} in {context}")
    all_defined_ssa.add(v.uid)
    vis.add(v.uid)
    if v.uid not in view_ancestors:
      view_ancestors[v.uid] = {v.uid}

  # Recursively verify any value-level SSA subfunctions attached to fn.
  for sub_idx, sub in enumerate(fn.subfunctions):
    if isinstance(sub, ssa.Function):
      verify_ssa(sub, f"{phase} [sub {sub_idx}:{sub.name}]", allow_legacy=allow_legacy)

  # Register parameters (scalar Val params first so tensor Val params whose shapes reference them are valid)
  for p in fn.params:
    if isinstance(p, val_t) and p.is_scalar:
      define_ssa(p, visible_ssa, "function parameter")
  for p in fn.params:
    if isinstance(p, val_t):
      if not p.is_scalar:
        define_ssa(p, visible_ssa, "function parameter")
      if isinstance(p.ty, TensorType):
        for d in p.ty.shape:
          for node in walk_ssa_expr(d):
            if type(node) is var_t:
              visible_vars.add(node.uid)  # type: ignore[union-attr]
    elif isinstance(p, ir.ArrayParam):
      visible_vars.add(p.buf.uid)
      for e_p in (p.offset, *p.shape, *(p.strides or ())):
        for n_p in walk_ssa_expr(e_p):
          if type(n_p) is var_t:
            visible_vars.add(n_p.uid)  # type: ignore[union-attr]
          elif isinstance(n_p, val_t):
            all_defined_ssa.add(n_p.uid)
            visible_ssa.add(n_p.uid)
            view_ancestors.setdefault(n_p.uid, {n_p.uid})
    elif isinstance(p, var_t):
      visible_vars.add(p.uid)
    else:
      _fail(fn, phase, f"unsupported parameter type {type(p).__name__}")

  for p in fn.ir_params:
    if isinstance(p, ir.ArrayParam):
      visible_vars.add(p.buf.uid)
      for e_p in (p.offset, *p.shape, *(p.strides or ())):
        for n_p in walk_ssa_expr(e_p):
          if type(n_p) is var_t:
            visible_vars.add(n_p.uid)  # type: ignore[union-attr]
          elif isinstance(n_p, val_t):
            all_defined_ssa.add(n_p.uid)
            visible_ssa.add(n_p.uid)
            view_ancestors.setdefault(n_p.uid, {n_p.uid})
    elif isinstance(p, var_t):
      visible_vars.add(p.uid)

  for off_e, str_es in fn.param_layouts.values():
    for e_l in (off_e, *str_es):
      if type(e_l) is var_t:
        visible_vars.add(e_l.uid)  # type: ignore[union-attr]
      else:
        for n_l in walk_ssa_expr(e_l):
          if type(n_l) is var_t:
            visible_vars.add(n_l.uid)  # type: ignore[union-attr]

  def check_expr(e: ir.Expr, vis_ssa: _ScopedSet, vis_vars: _ScopedSet, context: str) -> None:
    et = type(e)
    if et is const_t:
      return
    if et is val_t:
      if e.uid not in vis_ssa._items:  # type: ignore[union-attr]
        _fail(fn, phase, f"SSA value {e!r} used before definition in {context}")
      return
    if et is var_t:
      if e.uid not in vis_vars._items:  # type: ignore[union-attr]
        _fail(fn, phase, f"IR variable {e.name} used before definition in {context}")  # type: ignore[union-attr]
      return
    ssa_items = vis_ssa._items
    var_items = vis_vars._items
    for node in walk_ssa_expr(e):
      nt = type(node)
      if nt is const_t:
        continue
      if nt is val_t:
        if node.uid not in ssa_items:  # type: ignore[union-attr]
          _fail(fn, phase, f"SSA value {node!r} used before definition in {context}")
      elif nt is var_t:
        if node.uid not in var_items:  # type: ignore[union-attr]
          _fail(fn, phase, f"IR variable {node.name} used before definition in {context}")  # type: ignore[union-attr]
      elif nt is tget_t:
        if not isinstance(node.tensor, val_t):  # type: ignore[union-attr]
          _fail(fn, phase, f"TensorGet target in {context} is not an ssa.Val")
        if node.tensor.uid not in ssa_items:  # type: ignore[union-attr]
          _fail(fn, phase, f"TensorGet target {node.tensor!r} used before definition in {context}")  # type: ignore[union-attr]
        if not isinstance(node.tensor.ty, TensorType):  # type: ignore[union-attr]
          _fail(fn, phase, f"TensorGet target {node.tensor!r} has non-tensor type {node.tensor.ty}")  # type: ignore[union-attr]
        expected_rank = node.tensor.ty.ndim  # type: ignore[union-attr]
        if len(node.coords) != expected_rank:  # type: ignore[union-attr]
          _fail(
            fn,
            phase,
            f"TensorGet on {node.tensor!r} has rank mismatch: got {len(node.coords)} coords, expected {expected_rank}",  # type: ignore[union-attr]
          )
        for c in node.coords:  # type: ignore[union-attr]
          if not _is_int(c.type):
            _fail(fn, phase, f"TensorGet coordinate on {node.tensor!r} has non-integer type {c.type}")  # type: ignore[union-attr]
      elif nt is load_t:
        if not isinstance(node.buf.type, BufType):  # type: ignore[union-attr]
          _fail(fn, phase, f"Load from non-buffer {node.buf.name}: {node.buf.type} in {context}")  # type: ignore[union-attr]
        if not _is_int(node.index.type):  # type: ignore[union-attr]
          _fail(fn, phase, f"Load index on {node.buf.name} has non-integer type {node.index.type} in {context}")  # type: ignore[union-attr]

  def check_legacy_stmt(s: ir.Stmt, vis_ssa: _ScopedSet, vis_vars: _ScopedSet) -> None:
    if isinstance(s, ir.Assign):
      check_expr(s.value, vis_ssa, vis_vars, "legacy Assign")
      vis_vars.add(s.var.uid)
    elif isinstance(s, ir.Alloc):
      check_expr(s.count, vis_ssa, vis_vars, "legacy Alloc")
      vis_vars.add(s.var.uid)
    elif isinstance(s, ir.Store):
      check_expr(s.buf, vis_ssa, vis_vars, "legacy Store buf")
      check_expr(s.index, vis_ssa, vis_vars, "legacy Store index")
      check_expr(s.value, vis_ssa, vis_vars, "legacy Store value")
    elif isinstance(s, ir.Check):
      check_expr(s.cond, vis_ssa, vis_vars, "legacy Check cond")
      for a in s.args:
        check_expr(a, vis_ssa, vis_vars, "legacy Check arg")
    elif isinstance(s, ir.IndexFilter):
      check_expr(s.n, vis_ssa, vis_vars, "legacy IndexFilter n")
      mv = vis_vars.mark()
      vis_vars.add(s.index.uid)
      for sub in s.body:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      check_expr(s.keep, vis_ssa, vis_vars, "legacy IndexFilter keep")
      vis_vars.pop_to(mv)
      vis_vars.add(s.out.uid)
      vis_vars.add(s.count.uid)
    elif isinstance(s, ir.IndexExpand):
      check_expr(s.n, vis_ssa, vis_vars, "legacy IndexExpand n")
      mv = vis_vars.mark()
      vis_vars.add(s.index.uid)
      for sub in s.count_body:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      check_expr(s.count, vis_ssa, vis_vars, "legacy IndexExpand count")
      vis_vars.pop_to(mv)
      mv = vis_vars.mark()
      vis_vars.add(s.index.uid)
      vis_vars.add(s.emit_index.uid)
      for sub in s.emit_body:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      for _, val in s.values:
        check_expr(val, vis_ssa, vis_vars, "legacy IndexExpand value")
      vis_vars.pop_to(mv)
      vis_vars.add(s.offsets.uid)
      vis_vars.add(s.total.uid)
      for b, _ in s.values:
        vis_vars.add(b.uid)
    elif isinstance(s, ir.IndexMap):
      for d in s.shape:
        check_expr(d, vis_ssa, vis_vars, "legacy IndexMap shape")
      mv = vis_vars.mark()
      for v in s.index:
        vis_vars.add(v.uid)
      for sub in s.body:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      vis_vars.pop_to(mv)
    elif isinstance(s, ir.IndexReduce):
      for d in s.shape:
        check_expr(d, vis_ssa, vis_vars, "legacy IndexReduce shape")
      for f in s.folds:
        if f.init is not None:
          check_expr(f.init, vis_ssa, vis_vars, "legacy IndexReduce init")
      mv = vis_vars.mark()
      for v in s.index:
        vis_vars.add(v.uid)
      for sub in s.pre:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      if s.where is not None:
        check_expr(s.where, vis_ssa, vis_vars, "legacy IndexReduce where")
      for sub in s.body:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      for f in s.folds:
        check_expr(f.value, vis_ssa, vis_vars, "legacy IndexReduce value")
        for c in f.carries:
          check_expr(c.value, vis_ssa, vis_vars, "legacy IndexReduce carry value")
        mc = vis_vars.mark()
        vis_vars.add(f.a.uid)
        vis_vars.add(f.b.uid)
        for c in f.carries:
          vis_vars.add(c.a.uid)
          vis_vars.add(c.b.uid)
        for sub in f.combine:
          check_legacy_stmt(sub, vis_ssa, vis_vars)
        check_expr(f.combined, vis_ssa, vis_vars, "legacy IndexReduce combined")
        for c in f.carries:
          check_expr(c.combined, vis_ssa, vis_vars, "legacy IndexReduce carry combined")
        vis_vars.pop_to(mc)
      vis_vars.pop_to(mv)
      for f in s.folds:
        vis_vars.add(f.result.uid)
        for c in f.carries:
          vis_vars.add(c.result.uid)
    elif isinstance(s, ir.IndexScan):
      check_expr(s.n, vis_ssa, vis_vars, "legacy IndexScan n")
      f = s.fold
      if f.init is not None:
        check_expr(f.init, vis_ssa, vis_vars, "legacy IndexScan init")
      for c in f.carries:
        if c.init is not None:
          check_expr(c.init, vis_ssa, vis_vars, "legacy IndexScan carry init")
      mv = vis_vars.mark()
      vis_vars.add(s.index.uid)
      for sub in s.body:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      check_expr(f.value, vis_ssa, vis_vars, "legacy IndexScan value")
      for c in f.carries:
        check_expr(c.value, vis_ssa, vis_vars, "legacy IndexScan carry value")
      mc = vis_vars.mark()
      vis_vars.add(f.a.uid)
      vis_vars.add(f.b.uid)
      for c in f.carries:
        vis_vars.add(c.a.uid)
        vis_vars.add(c.b.uid)
      for sub in f.combine:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      check_expr(f.combined, vis_ssa, vis_vars, "legacy IndexScan combined")
      for c in f.carries:
        check_expr(c.combined, vis_ssa, vis_vars, "legacy IndexScan carry combined")
      vis_vars.pop_to(mc)
      vis_vars.add(f.result.uid)
      for c in f.carries:
        vis_vars.add(c.result.uid)
      for sub in s.emit:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      vis_vars.pop_to(mv)
    elif isinstance(s, ir.IndexWavefront):
      for d in s.shape:
        check_expr(d, vis_ssa, vis_vars, "legacy IndexWavefront shape")
      if s.band is not None:
        check_expr(s.band, vis_ssa, vis_vars, "legacy IndexWavefront band")
      for e in (*s.initial, *(x for g in s.boundaries for x in g)):
        check_expr(e, vis_ssa, vis_vars, "legacy IndexWavefront init")
      mv = vis_vars.mark()
      for v in s.coords:
        vis_vars.add(v.uid)
      for pg in s.predecessors:
        for v in pg:
          vis_vars.add(v.uid)
      for sub in s.body:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      for nv in s.next_vals:
        check_expr(nv, vis_ssa, vis_vars, "legacy IndexWavefront next_val")
      vis_vars.pop_to(mv)
      for v in s.results:
        vis_vars.add(v.uid)
      if s.track_max:
        for v in (s.max_val, s.best_i, s.best_j):
          if v is not None:
            vis_vars.add(v.uid)
    elif isinstance(s, ir.IndexScatter):
      for d in s.shape:
        check_expr(d, vis_ssa, vis_vars, "legacy IndexScatter shape")
      check_expr(s.dest_size, vis_ssa, vis_vars, "legacy IndexScatter dest_size")
      for u in s.updates:
        if u.fold is not None:
          if u.fold.init is not None:
            check_expr(u.fold.init, vis_ssa, vis_vars, "legacy IndexScatter fold init")
          for c in u.fold.carries:
            if c.init is not None:
              check_expr(c.init, vis_ssa, vis_vars, "legacy IndexScatter fold carry init")
      mv = vis_vars.mark()
      for v in s.index:
        vis_vars.add(v.uid)
      for sub in s.body:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      check_expr(s.target, vis_ssa, vis_vars, "legacy IndexScatter target")
      for u in s.updates:
        check_expr(u.value, vis_ssa, vis_vars, "legacy IndexScatter value")
        if u.fold is not None:
          mfc = vis_vars.mark()
          vis_vars.add(u.fold.a.uid)
          vis_vars.add(u.fold.b.uid)
          for c in u.fold.carries:
            vis_vars.add(c.a.uid)
            vis_vars.add(c.b.uid)
          for sub in u.fold.combine:
            check_legacy_stmt(sub, vis_ssa, vis_vars)
          check_expr(u.fold.combined, vis_ssa, vis_vars, "legacy IndexScatter fold combiner")
          for c in u.fold.carries:
            check_expr(c.combined, vis_ssa, vis_vars, "legacy IndexScatter fold carry combiner")
          vis_vars.pop_to(mfc)
      if s.where is not None:
        check_expr(s.where, vis_ssa, vis_vars, "legacy IndexScatter where")
      vis_vars.pop_to(mv)
    elif isinstance(s, ir.ForRange):
      for e in (s.start, s.stop, s.step):
        check_expr(e, vis_ssa, vis_vars, "legacy ForRange bound")
      had_idx = s.var.uid in vis_vars
      vis_vars.add(s.var.uid)
      for sub in s.body:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      if not had_idx:
        vis_vars._items.discard(s.var.uid)
    elif isinstance(s, ir.While):
      for sub in s.body:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
    elif isinstance(s, ir.If):
      check_expr(s.cond, vis_ssa, vis_vars, "legacy If cond")
      mv = vis_vars.mark()
      for sub in s.then:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      then_added = vis_vars.pop_returning(mv)
      for sub in s.orelse:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      vis_vars.update(then_added)
    elif isinstance(s, ir.ParLoop):
      for e in (s.total, s.nchunks):
        check_expr(e, vis_ssa, vis_vars, "legacy ParLoop bound")
      mv = vis_vars.mark()
      vis_vars.add(s.chunk.uid)
      vis_vars.add(s.start.uid)
      vis_vars.add(s.stop.uid)
      for sub in s.body:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      vis_vars.pop_to(mv)
    elif isinstance(s, ir.CallSub):
      for a in s.args:
        check_expr(a, vis_ssa, vis_vars, "legacy CallSub arg")
      for v in s.outs:
        vis_vars.add(v.uid)
    elif isinstance(s, ir.IndexTile):
      for d in s.shape:
        check_expr(d, vis_ssa, vis_vars, "legacy IndexTile shape")
      mv = vis_vars.mark()
      for v in (*s.origin, *s.extent):
        vis_vars.add(v.uid)
      for st in s.stages:
        ms = vis_vars.mark()
        for v in st.index:
          vis_vars.add(v.uid)
        for sub in st.body:
          check_legacy_stmt(sub, vis_ssa, vis_vars)
        check_expr(st.value, vis_ssa, vis_vars, "legacy TileStage value")
        vis_vars.pop_to(ms)
        vis_vars.add(st.buf.uid)
      for sub in s.body:
        check_legacy_stmt(sub, vis_ssa, vis_vars)
      vis_vars.pop_to(mv)
    else:
      for e in ir.stmt_exprs(s):
        check_expr(e, vis_ssa, vis_vars, f"legacy {type(s).__name__}")

  def check_schedule_annotations(
    op_name: str,
    s: ssa.Map | ssa.Reduce | ssa.Recur | ssa.Expand | ssa.Scatter,
    vis_ssa: _ScopedSet,
    vis_vars: _ScopedSet,
    *,
    in_parallel: bool,
    forbid_parallel_reason: str | None = None,
  ) -> bool:
    """Validate `schedule_hint` and `op_schedule` on any of the 5 core SSA ops.

    Returns whether child blocks execute inside a parallel region.
    """
    rank = len(s.shape)
    hint = s.schedule_hint
    if hint is not None:
      if not isinstance(hint, ssa.IndexTileHint):
        _fail(fn, phase, f"{op_name} schedule_hint must be IndexTileHint, got {type(hint).__name__}")
      if len(hint.tile_shape) != rank:
        _fail(
          fn,
          phase,
          f"{op_name} IndexTileHint rank {len(hint.tile_shape)} != op rank {rank}",
        )
      for t in hint.tile_shape:
        if t is None:
          continue
        if isinstance(t, int) and not isinstance(t, bool):
          if t <= 0:
            _fail(fn, phase, f"{op_name} IndexTileHint tile size must be > 0, got {t}")
          continue
        if isinstance(t, ir.Expr):
          if not _is_int(t.type):
            _fail(fn, phase, f"{op_name} IndexTileHint tile expr has non-integer type {t.type}")
          check_expr(t, vis_ssa, vis_vars, f"{op_name} IndexTileHint tile")
          if isinstance(t, ir.Const) and isinstance(t.value, int) and not isinstance(t.value, bool) and t.value <= 0:
            _fail(fn, phase, f"{op_name} IndexTileHint tile size must be > 0, got {t.value}")
          continue
        _fail(fn, phase, f"{op_name} IndexTileHint tile entry has invalid type {type(t).__name__}")

    sched = s.op_schedule
    if sched is not None:
      if not isinstance(sched, ir.OpSchedule):
        _fail(fn, phase, f"{op_name} op_schedule must be OpSchedule, got {type(sched).__name__}")
      if len(sched.axes) != rank:
        _fail(
          fn,
          phase,
          f"{op_name} has rank {rank} but OpSchedule has {len(sched.axes)} axis bindings",
        )
      if not isinstance(sched.dispatch, ir.AxisBinding):
        _fail(fn, phase, f"{op_name} OpSchedule dispatch must be AxisBinding, got {type(sched.dispatch).__name__}")
      for ax in sched.axes:
        if not isinstance(ax, ir.AxisBinding):
          _fail(fn, phase, f"{op_name} OpSchedule axis must be AxisBinding, got {type(ax).__name__}")
      if sched.is_parallel:
        if forbid_parallel_reason is not None:
          _fail(fn, phase, f"{forbid_parallel_reason} must not be scheduled in parallel")
        if in_parallel:
          _fail(fn, phase, f"nested parallel {op_name} inside an already-parallel region")
      return in_parallel or sched.is_parallel
    return in_parallel

  def check_block(
    block: list[ssa.Stmt],
    vis_ssa: _ScopedSet,
    vis_vars: _ScopedSet,
    ctx: _VerifyCtx,
  ) -> None:
    for s in block:
      if isinstance(s, ssa.Map):
        if len(s.shape) != len(s.indices):
          _fail(fn, phase, f"ssa.Map rank mismatch: {len(s.shape)} shape dims vs {len(s.indices)} indices")
        for d in s.shape:
          if not _is_int(d.type):
            _fail(fn, phase, f"ssa.Map shape dim has non-integer type {d.type}")
          check_expr(d, vis_ssa, vis_vars, "ssa.Map shape")
        for idx_v in s.indices:
          if not _is_int(idx_v.type):
            _fail(fn, phase, f"ssa.Map index {idx_v.name} has non-integer type {idx_v.type}")
        child_in_par = check_schedule_annotations(
          "ssa.Map",
          s,
          vis_ssa,
          vis_vars,
          in_parallel=ctx.in_parallel,
          forbid_parallel_reason="ordered ssa.Map" if s.ordered else None,
        )
        if len(s.yields) != len(s.results):
          _fail(fn, phase, f"ssa.Map yields count ({len(s.yields)}) != results count ({len(s.results)})")
        ms = vis_ssa.mark()
        mv = vis_vars.mark()
        for v in s.indices:
          vis_vars.add(v.uid)
        check_block(s.body, vis_ssa, vis_vars, ctx.with_parallel(child_in_par))
        for y, r in zip(s.yields, s.results):
          check_expr(y, vis_ssa, vis_vars, f"ssa.Map yield for {r!r}")
          if not isinstance(y.type, ScalarType):
            _fail(fn, phase, f"ssa.Map yield for {r!r} has non-scalar type {y.type}")
          if not isinstance(r.ty, TensorType):
            _fail(fn, phase, f"ssa.Map result {r!r} must have TensorType, got {r.ty}")
          if r.ty.ndim != len(s.shape):
            _fail(fn, phase, f"ssa.Map result {r!r} rank {r.ty.ndim} != map rank {len(s.shape)}")
        vis_ssa.pop_to(ms)
        vis_vars.pop_to(mv)
        for r in s.results:
          define_ssa(r, vis_ssa, "ssa.Map result")

      elif isinstance(s, ssa.Reduce):
        if len(s.shape) != len(s.indices):
          _fail(fn, phase, f"ssa.Reduce rank mismatch: {len(s.shape)} shape dims vs {len(s.indices)} indices")
        if not s.folds:
          _fail(fn, phase, "ssa.Reduce must have at least one Fold")
        expected_results = sum(1 + len(f.carries) for f in s.folds)
        if len(s.results) != expected_results:
          _fail(
            fn,
            phase,
            f"ssa.Reduce result count ({len(s.results)}) != fold+carry outputs ({expected_results})",
          )
        for d in s.shape:
          if not _is_int(d.type):
            _fail(fn, phase, f"ssa.Reduce shape dim has non-integer type {d.type}")
          check_expr(d, vis_ssa, vis_vars, "ssa.Reduce shape")
        for idx_v in s.indices:
          if not _is_int(idx_v.type):
            _fail(fn, phase, f"ssa.Reduce index {idx_v.name} has non-integer type {idx_v.type}")
        child_in_par = check_schedule_annotations("ssa.Reduce", s, vis_ssa, vis_vars, in_parallel=ctx.in_parallel)
        child_ctx = ctx.with_parallel(child_in_par)
        for f in s.folds:
          if f.init is not None:
            check_expr(f.init, vis_ssa, vis_vars, f"ssa.Reduce init for {f.result.name}")
          for c in f.carries:
            if c.init is not None:
              check_expr(c.init, vis_ssa, vis_vars, f"ssa.Reduce carry init for {c.result.name}")
        ms = vis_ssa.mark()
        mv = vis_vars.mark()
        for v in s.indices:
          vis_vars.add(v.uid)
        check_block(s.pre, vis_ssa, vis_vars, child_ctx)
        if s.where is not None:
          if not isinstance(s.where.type, ScalarType):
            _fail(fn, phase, f"ssa.Reduce where guard has non-scalar type {s.where.type}")
          check_expr(s.where, vis_ssa, vis_vars, "ssa.Reduce where")
        check_block(s.body, vis_ssa, vis_vars, child_ctx)
        for f in s.folds:
          check_expr(f.value, vis_ssa, vis_vars, f"ssa.Reduce fold value for {f.result.name}")
          for c in f.carries:
            check_expr(c.value, vis_ssa, vis_vars, f"ssa.Reduce carry value for {c.result.name}")
          mc = vis_vars.mark()
          vis_vars.add(f.a.uid)
          vis_vars.add(f.b.uid)
          for c in f.carries:
            vis_vars.add(c.a.uid)
            vis_vars.add(c.b.uid)
          for sub in f.combine:
            check_legacy_stmt(sub, vis_ssa, vis_vars)
          check_expr(f.combined, vis_ssa, vis_vars, f"ssa.Reduce combiner for {f.result.name}")
          for c in f.carries:
            check_expr(c.combined, vis_ssa, vis_vars, f"ssa.Reduce carry combiner for {c.result.name}")
          vis_vars.pop_to(mc)
        vis_ssa.pop_to(ms)
        vis_vars.pop_to(mv)
        for r in s.results:
          if not r.is_scalar:
            _fail(fn, phase, f"ssa.Reduce result {r!r} must be scalar, got {r.ty}")
          define_ssa(r, vis_ssa, "ssa.Reduce result")
        for f in s.folds:
          vis_vars.add(f.result.uid)
          for c in f.carries:
            vis_vars.add(c.result.uid)

      elif isinstance(s, ssa.Recur):
        rank = len(s.shape)
        if rank < 1:
          _fail(fn, phase, "ssa.Recur must have rank >= 1")
        if len(s.indices) != rank:
          _fail(fn, phase, f"ssa.Recur rank mismatch: {rank} dims vs {len(s.indices)} indices")
        for d in s.shape:
          if not _is_int(d.type):
            _fail(fn, phase, f"ssa.Recur shape dim has non-integer type {d.type}")
          check_expr(d, vis_ssa, vis_vars, "ssa.Recur shape")
        for idx_v in s.indices:
          if not _is_int(idx_v.type):
            _fail(fn, phase, f"ssa.Recur index {idx_v.name} has non-integer type {idx_v.type}")
        child_in_par = check_schedule_annotations("ssa.Recur", s, vis_ssa, vis_vars, in_parallel=ctx.in_parallel)
        child_ctx = ctx.with_parallel(child_in_par)
        if not s.offsets:
          _fail(fn, phase, "ssa.Recur must specify at least one causal offset")
        if s.normal is not None and len(s.normal) != rank:
          _fail(fn, phase, f"ssa.Recur normal rank {len(s.normal)} != recurrence rank {rank}")
        for delta in s.offsets:
          if len(delta) != rank:
            _fail(fn, phase, f"ssa.Recur offset {delta} has length {len(delta)}, expected {rank}")
          if all(d == 0 for d in delta):
            _fail(fn, phase, f"ssa.Recur offset {delta} is zero (non-causal)")
          if s.normal is not None:
            if sum(a * b for a, b in zip(s.normal, delta)) >= 0:
              _fail(fn, phase, f"ssa.Recur offset {delta} is not strictly causal for normal {s.normal}")
          elif not _is_strictly_lex_negative(delta):
            _fail(fn, phase, f"ssa.Recur offset {delta} is not strictly lexicographically negative")
        k_fields = len(s.fields)
        if k_fields < 1:
          _fail(fn, phase, "ssa.Recur must have at least one state field")
        if len(s.results) != k_fields:
          _fail(fn, phase, f"ssa.Recur field count mismatch: {k_fields} fields vs {len(s.results)} results")
        if s.init_regions:
          if len(s.init_regions) != len(s.offsets):
            _fail(
              fn,
              phase,
              f"ssa.Recur init_regions count ({len(s.init_regions)}) != offsets count ({len(s.offsets)})",
            )
          for reg in s.init_regions:
            if len(reg.values) != k_fields:
              _fail(
                fn,
                phase,
                f"ssa.Recur init_region field count ({len(reg.values)}) != fields count ({k_fields})",
              )
            mrs = vis_ssa.mark()
            mrv = vis_vars.mark()
            check_block(reg.body, vis_ssa, vis_vars, child_ctx)
            for v_expr in reg.values:
              check_expr(v_expr, vis_ssa, vis_vars, "ssa.Recur init_region")
            vis_ssa.pop_to(mrs)
            vis_vars.pop_to(mrv)
        if s.initial:
          if len(s.initial) != k_fields:
            _fail(fn, phase, f"ssa.Recur initial count ({len(s.initial)}) != fields count ({k_fields})")
          for e in s.initial:
            check_expr(e, vis_ssa, vis_vars, "ssa.Recur initial")
        if s.band is not None:
          if not _is_int(s.band.type):
            _fail(fn, phase, f"ssa.Recur band has non-integer type {s.band.type}")
          check_expr(s.band, vis_ssa, vis_vars, "ssa.Recur band")
        if s.predecessors:
          if len(s.predecessors) != len(s.offsets):
            _fail(
              fn,
              phase,
              f"ssa.Recur predecessors count ({len(s.predecessors)}) != offsets count ({len(s.offsets)})",
            )
          for pg in s.predecessors:
            if len(pg) != k_fields:
              _fail(fn, phase, f"ssa.Recur predecessor group has {len(pg)} vars, expected {k_fields}")
        if s.next_vals and len(s.next_vals) != k_fields:
          _fail(fn, phase, f"ssa.Recur next_vals count ({len(s.next_vals)}) != fields count ({k_fields})")
        if s.scan_fold is not None:
          f = s.scan_fold
          if f.init is not None:
            check_expr(f.init, vis_ssa, vis_vars, "ssa.Recur scan_fold init")
          for c in f.carries:
            if c.init is not None:
              check_expr(c.init, vis_ssa, vis_vars, "ssa.Recur scan carry init")
        ms = vis_ssa.mark()
        mv = vis_vars.mark()
        for v in s.indices:
          vis_vars.add(v.uid)
        for pg in s.predecessors:
          for v in pg:
            vis_vars.add(v.uid)
        check_block(s.step_body, vis_ssa, vis_vars, child_ctx)
        for nv in s.next_vals:
          check_expr(nv, vis_ssa, vis_vars, "ssa.Recur next_val")
        if s.scan_fold is not None:
          f = s.scan_fold
          check_expr(f.value, vis_ssa, vis_vars, "ssa.Recur scan_fold value")
          for c in f.carries:
            check_expr(c.value, vis_ssa, vis_vars, "ssa.Recur scan carry value")
          mc = vis_vars.mark()
          vis_vars.add(f.a.uid)
          vis_vars.add(f.b.uid)
          for c in f.carries:
            vis_vars.add(c.a.uid)
            vis_vars.add(c.b.uid)
          for sub in f.combine:
            check_legacy_stmt(sub, vis_ssa, vis_vars)
          check_expr(f.combined, vis_ssa, vis_vars, "ssa.Recur scan combiner")
          for c in f.carries:
            check_expr(c.combined, vis_ssa, vis_vars, "ssa.Recur scan carry combiner")
          vis_vars.pop_to(mc)
          me_s = vis_ssa.mark()
          me_v = vis_vars.mark()
          vis_vars.add(f.result.uid)
          for c in f.carries:
            vis_vars.add(c.result.uid)
          check_block(s.scan_emit, vis_ssa, vis_vars, child_ctx)
          vis_ssa.pop_to(me_s)
          vis_vars.pop_to(me_v)
        vis_ssa.pop_to(ms)
        vis_vars.pop_to(mv)
        for r in s.results:
          define_ssa(r, vis_ssa, "ssa.Recur result")
        if s.max_results is not None:
          for mr in s.max_results:
            define_ssa(mr, vis_ssa, "ssa.Recur max_result")

      elif isinstance(s, ssa.Expand):
        if len(s.shape) != len(s.indices):
          _fail(fn, phase, f"ssa.Expand rank mismatch: {len(s.shape)} dims vs {len(s.indices)} indices")
        for d in s.shape:
          if not _is_int(d.type):
            _fail(fn, phase, f"ssa.Expand shape dim has non-integer type {d.type}")
          check_expr(d, vis_ssa, vis_vars, "ssa.Expand shape")
        for idx_v in s.indices:
          if not _is_int(idx_v.type):
            _fail(fn, phase, f"ssa.Expand index {idx_v.name} has non-integer type {idx_v.type}")
        child_in_par = check_schedule_annotations("ssa.Expand", s, vis_ssa, vis_vars, in_parallel=ctx.in_parallel)
        child_ctx = ctx.with_parallel(child_in_par)
        if not s.total_result.is_scalar or not _is_int(s.total_result.ty):
          _fail(fn, phase, f"ssa.Expand total_result must be integer scalar, got {s.total_result.ty}")
        if s.offsets_result is not None:
          if not isinstance(s.offsets_result.ty, TensorType) or s.offsets_result.ty.ndim != 1:
            _fail(fn, phase, f"ssa.Expand offsets_result must be 1D TensorType, got {s.offsets_result.ty}")
          if not _is_int(s.offsets_result.ty.dtype):
            _fail(fn, phase, f"ssa.Expand offsets_result must have integer dtype, got {s.offsets_result.ty.dtype}")
        for fr in s.flat_results:
          if not isinstance(fr.ty, TensorType) or fr.ty.ndim != 1:
            _fail(fn, phase, f"ssa.Expand flat_result {fr!r} must be 1D TensorType, got {fr.ty}")
        ms = vis_ssa.mark()
        mv = vis_vars.mark()
        for v in s.indices:
          vis_vars.add(v.uid)
        check_block(s.count_body, vis_ssa, vis_vars, child_ctx)
        if s.is_filter:
          if s.keep_expr is None:
            _fail(fn, phase, "ssa.Expand(is_filter=True) requires keep_expr")
          if not isinstance(s.keep_expr.type, ScalarType):
            _fail(fn, phase, f"ssa.Expand keep_expr has non-scalar type {s.keep_expr.type}")
          check_expr(s.keep_expr, vis_ssa, vis_vars, "ssa.Expand keep_expr")
          vis_ssa.pop_to(ms)
          vis_vars.pop_to(mv)
        else:
          if s.count_expr is None:
            _fail(fn, phase, "ssa.Expand requires count_expr")
          if not _is_int(s.count_expr.type):
            _fail(fn, phase, f"ssa.Expand count_expr has non-integer type {s.count_expr.type}")
          check_expr(s.count_expr, vis_ssa, vis_vars, "ssa.Expand count_expr")
          vis_ssa.pop_to(ms)
          vis_vars.pop_to(mv)
          ms = vis_ssa.mark()
          mv = vis_vars.mark()
          for v in s.indices:
            vis_vars.add(v.uid)
          if s.emit_index is not None:
            if not _is_int(s.emit_index.type):
              _fail(fn, phase, f"ssa.Expand emit_index {s.emit_index.name} has non-integer type {s.emit_index.type}")
            vis_vars.add(s.emit_index.uid)
          check_block(s.emit_body, vis_ssa, vis_vars, child_ctx)
          if len(s.emit_exprs) != len(s.flat_results):
            _fail(
              fn,
              phase,
              f"ssa.Expand emit_exprs count ({len(s.emit_exprs)}) != flat_results count ({len(s.flat_results)})",
            )
          for ee in s.emit_exprs:
            check_expr(ee, vis_ssa, vis_vars, "ssa.Expand emit_expr")
          vis_ssa.pop_to(ms)
          vis_vars.pop_to(mv)
        for fr in s.flat_results:
          define_ssa(fr, vis_ssa, "ssa.Expand flat_result")
        if s.offsets_result is not None:
          define_ssa(s.offsets_result, vis_ssa, "ssa.Expand offsets_result")
        define_ssa(s.total_result, vis_ssa, "ssa.Expand total_result")

      elif isinstance(s, ssa.Scatter):
        if len(s.shape) != len(s.indices):
          _fail(fn, phase, f"ssa.Scatter rank mismatch: {len(s.shape)} dims vs {len(s.indices)} indices")
        if not s.updates:
          _fail(fn, phase, "ssa.Scatter must have at least one update")
        inits = s.init_tensors
        results = s.result_tensors
        if not (len(inits) == len(s.updates) == len(results)):
          _fail(
            fn,
            phase,
            f"ssa.Scatter arity mismatch: {len(inits)} init_tensors, {len(s.updates)} updates, {len(results)} results",
          )
        expect_carries = 0
        for u in s.updates:
          if expect_carries > 0:
            if u.op != "fold_carry":
              _fail(fn, phase, f"ssa.Scatter expected coupled op='fold_carry', got {u.op!r}")
            expect_carries -= 1
            continue
          if u.op == "fold_carry":
            _fail(fn, phase, "ssa.Scatter op='fold_carry' must immediately follow an owning op='fold' update")
          if u.op == "assign" and not s.ordered and not s.injective:
            _fail(
              fn,
              phase,
              "ssa.Scatter with op='assign' MUST set ordered=True (unless injective=True proves disjoint destinations)",
            )
          if u.op == "fold":
            if u.fold is None or not isinstance(u.fold, ir.Fold):
              _fail(fn, phase, "ssa.Scatter with op='fold' requires a valid ir.Fold")
            expect_carries = len(u.fold.carries)
          elif u.op not in VALID_SCATTER_OPS:
            _fail(fn, phase, f"ssa.Scatter has invalid op {u.op!r}")
        if expect_carries != 0:
          _fail(fn, phase, f"ssa.Scatter missing {expect_carries} coupled 'fold_carry' update(s)")
        for it in inits:
          if it.uid not in vis_ssa:
            _fail(fn, phase, f"ssa.Scatter init_tensor {it!r} used before definition")
          if not isinstance(it.ty, TensorType):
            _fail(fn, phase, f"ssa.Scatter init_tensor {it!r} must have TensorType, got {it.ty}")
        for d in s.shape:
          if not _is_int(d.type):
            _fail(fn, phase, f"ssa.Scatter shape dim has non-integer type {d.type}")
          check_expr(d, vis_ssa, vis_vars, "ssa.Scatter shape")
        for idx_v in s.indices:
          if not _is_int(idx_v.type):
            _fail(fn, phase, f"ssa.Scatter index {idx_v.name} has non-integer type {idx_v.type}")
        scatter_non_par = (
          "ordered ssa.Scatter"
          if s.ordered
          else (
            None
            if s.injective
            else (
              "non-commutative ssa.Scatter"
              if any(u.op == "assign" or not (u.associative and u.commutative) for u in s.updates)
              else None
            )
          )
        )
        child_in_par = check_schedule_annotations(
          "ssa.Scatter",
          s,
          vis_ssa,
          vis_vars,
          in_parallel=ctx.in_parallel,
          forbid_parallel_reason=scatter_non_par,
        )
        if s.dest_size is not None:
          if not _is_int(s.dest_size.type):
            _fail(fn, phase, f"ssa.Scatter dest_size has non-integer type {s.dest_size.type}")
          check_expr(s.dest_size, vis_ssa, vis_vars, "ssa.Scatter dest_size")
        if not s.dests:
          _fail(fn, phase, "ssa.Scatter must specify at least one destination coordinate")
        ms = vis_ssa.mark()
        mv = vis_vars.mark()
        for v in s.indices:
          vis_vars.add(v.uid)
        check_block(s.body, vis_ssa, vis_vars, ctx.with_parallel(child_in_par))
        for dst_e in s.dests:
          if not _is_int(dst_e.type):
            _fail(fn, phase, f"ssa.Scatter dest has non-integer type {dst_e.type}")
          check_expr(dst_e, vis_ssa, vis_vars, "ssa.Scatter dest")
        for u in s.updates:
          check_expr(u.value, vis_ssa, vis_vars, "ssa.Scatter update value")
          if u.fold is not None:
            if u.fold.init is not None:
              check_expr(u.fold.init, vis_ssa, vis_vars, "ssa.Scatter fold init")
            for c in u.fold.carries:
              if c.init is not None:
                check_expr(c.init, vis_ssa, vis_vars, "ssa.Scatter fold carry init")
            mfc = vis_vars.mark()
            vis_vars.add(u.fold.a.uid)
            vis_vars.add(u.fold.b.uid)
            for c in u.fold.carries:
              vis_vars.add(c.a.uid)
              vis_vars.add(c.b.uid)
            for sub in u.fold.combine:
              check_legacy_stmt(sub, vis_ssa, vis_vars)
            check_expr(u.fold.combined, vis_ssa, vis_vars, "ssa.Scatter fold combiner")
            for c in u.fold.carries:
              check_expr(c.combined, vis_ssa, vis_vars, "ssa.Scatter fold carry combiner")
            vis_vars.pop_to(mfc)
        if s.where is not None:
          if not isinstance(s.where.type, ScalarType):
            _fail(fn, phase, f"ssa.Scatter where guard has non-scalar type {s.where.type}")
          check_expr(s.where, vis_ssa, vis_vars, "ssa.Scatter where")
        vis_ssa.pop_to(ms)
        vis_vars.pop_to(mv)
        for rt in results:
          if not isinstance(rt.ty, TensorType):
            _fail(fn, phase, f"ssa.Scatter result {rt!r} must have TensorType, got {rt.ty}")
          define_ssa(rt, vis_ssa, "ssa.Scatter result")

      elif isinstance(s, SliceView):
        if s.base.uid not in vis_ssa:
          _fail(fn, phase, f"SliceView base {s.base!r} used before definition")
        if not isinstance(s.base.ty, TensorType):
          _fail(fn, phase, f"SliceView base {s.base!r} must have TensorType, got {s.base.ty}")
        if not isinstance(s.result.ty, TensorType):
          _fail(fn, phase, f"SliceView result {s.result!r} must have TensorType, got {s.result.ty}")
        if s.result.ty.dtype is not s.base.ty.dtype:
          _fail(
            fn,
            phase,
            f"SliceView dtype mismatch: base is {s.base.ty.dtype}, result is {s.result.ty.dtype}",
          )
        rank = s.base.ty.ndim
        if not (len(s.starts) == len(s.stops) == len(s.steps) == rank):
          _fail(fn, phase, f"SliceView bounds rank mismatch: expected {rank}")
        for e in (*s.starts, *s.stops, *s.steps):
          if not _is_int(e.type):
            _fail(fn, phase, f"SliceView bound has non-integer type {e.type}")
          check_expr(e, vis_ssa, vis_vars, "SliceView bound")
        if s.view_of is not None:
          if s.view_of.uid not in vis_ssa:
            _fail(fn, phase, f"SliceView view_of {s.view_of!r} used before definition")
          base_anc = view_ancestors.get(s.base.uid, {s.base.uid})
          if s.view_of.uid not in base_anc:
            _fail(
              fn,
              phase,
              f"SliceView view_of {s.view_of!r} is not in base lineage of {s.base!r}",
            )
        define_ssa(s.result, vis_ssa, "SliceView result")
        anc = set(view_ancestors.get(s.base.uid, {s.base.uid}))
        anc.add(s.result.uid)
        if s.view_of is not None:
          anc.add(s.view_of.uid)
        view_ancestors[s.result.uid] = anc

      elif isinstance(s, SetItem):
        if s.base.uid not in vis_ssa:
          _fail(fn, phase, f"SetItem base {s.base!r} used before definition")
        if not isinstance(s.base.ty, TensorType):
          _fail(fn, phase, f"SetItem base {s.base!r} must have TensorType, got {s.base.ty}")
        if not isinstance(s.result.ty, TensorType):
          _fail(fn, phase, f"SetItem result {s.result!r} must have TensorType, got {s.result.ty}")
        if s.result.ty.ndim != s.base.ty.ndim or s.result.ty.dtype is not s.base.ty.dtype:
          _fail(fn, phase, f"SetItem result type {s.result.ty} incompatible with base {s.base.ty}")
        if len(s.coords) != s.base.ty.ndim:
          _fail(fn, phase, f"SetItem coords rank {len(s.coords)} != base rank {s.base.ty.ndim}")
        for c in s.coords:
          if not _is_int(c.type):
            _fail(fn, phase, f"SetItem coord has non-integer type {c.type}")
          check_expr(c, vis_ssa, vis_vars, "SetItem coord")
        if not isinstance(s.value.type, ScalarType):
          _fail(fn, phase, f"SetItem value has non-scalar type {s.value.type}")
        check_expr(s.value, vis_ssa, vis_vars, "SetItem value")
        define_ssa(s.result, vis_ssa, "SetItem result")

      elif isinstance(s, SetSlice):
        if s.base.uid not in vis_ssa:
          _fail(fn, phase, f"SetSlice base {s.base!r} used before definition")
        if not isinstance(s.base.ty, TensorType):
          _fail(fn, phase, f"SetSlice base {s.base!r} must have TensorType, got {s.base.ty}")
        if not isinstance(s.result.ty, TensorType):
          _fail(fn, phase, f"SetSlice result {s.result!r} must have TensorType, got {s.result.ty}")
        rank = s.base.ty.ndim
        if not (len(s.starts) == len(s.stops) == len(s.steps) == rank):
          _fail(fn, phase, f"SetSlice bounds rank mismatch: expected {rank}")
        for e in (*s.starts, *s.stops, *s.steps):
          if not _is_int(e.type):
            _fail(fn, phase, f"SetSlice bound has non-integer type {e.type}")
          check_expr(e, vis_ssa, vis_vars, "SetSlice bound")
        check_expr(s.value, vis_ssa, vis_vars, "SetSlice value")
        define_ssa(s.result, vis_ssa, "SetSlice result")

      elif isinstance(s, ssa.LiteralTensor):
        if not isinstance(s.result.ty, TensorType):
          _fail(fn, phase, f"ssa.LiteralTensor result {s.result!r} must have TensorType, got {s.result.ty}")
        for d in s.result.ty.shape:
          if not _is_int(d.type):
            _fail(fn, phase, f"ssa.LiteralTensor shape dim has non-integer type {d.type}")
          check_expr(d, vis_ssa, vis_vars, "ssa.LiteralTensor shape")
        if s.fill_value is not None:
          check_expr(s.fill_value, vis_ssa, vis_vars, "ssa.LiteralTensor fill_value")
        define_ssa(s.result, vis_ssa, "ssa.LiteralTensor result")
        if s.backing_buf is not None:
          vis_vars.add(s.backing_buf.uid)

      elif isinstance(s, ssa.Const):
        check_expr(s.value, vis_ssa, vis_vars, f"ssa.Const {s.result!r}")
        define_ssa(s.result, vis_ssa, "ssa.Const result")
        if s.ir_var is not None:
          vis_vars.add(s.ir_var.uid)

      elif isinstance(s, ssa.BridgeFromBuf):
        if s.buf.uid not in vis_vars:
          _fail(fn, phase, f"ssa.BridgeFromBuf buffer {s.buf.name} is not in scope")
        if not isinstance(s.buf.type, BufType):
          _fail(fn, phase, f"ssa.BridgeFromBuf buffer {s.buf.name} has non-buffer type {s.buf.type}")
        check_expr(s.offset, vis_ssa, vis_vars, "ssa.BridgeFromBuf offset")
        if s.strides is not None:
          for st in s.strides:
            check_expr(st, vis_ssa, vis_vars, "ssa.BridgeFromBuf stride")
        define_ssa(s.result, vis_ssa, "ssa.BridgeFromBuf result")

      elif isinstance(s, ssa.BridgeToBuf):
        if s.tensor.uid not in vis_ssa:
          _fail(fn, phase, f"ssa.BridgeToBuf tensor {s.tensor!r} used before definition")
        if s.define_buf:
          vis_vars.add(s.buf.uid)
        elif s.buf.uid not in vis_vars:
          _fail(fn, phase, f"ssa.BridgeToBuf buffer {s.buf.name} is not in scope")
        if s.offset is not None:
          check_expr(s.offset, vis_ssa, vis_vars, "ssa.BridgeToBuf offset")
        if s.strides is not None:
          for st in s.strides:
            check_expr(st, vis_ssa, vis_vars, "ssa.BridgeToBuf stride")

      elif isinstance(s, ssa.Check):
        if not isinstance(s.cond.type, ScalarType):
          _fail(fn, phase, f"ssa.Check condition has non-scalar type {s.cond.type}")
        check_expr(s.cond, vis_ssa, vis_vars, "ssa.Check cond")
        for a in s.args:
          check_expr(a, vis_ssa, vis_vars, "ssa.Check arg")

      elif isinstance(s, ssa.If):
        if not isinstance(s.cond.type, ScalarType):
          _fail(fn, phase, f"ssa.If condition has non-scalar type {s.cond.type}")
        check_expr(s.cond, vis_ssa, vis_vars, "ssa.If cond")
        ms = vis_ssa.mark()
        mv = vis_vars.mark()
        check_block(s.then, vis_ssa, vis_vars, ctx)
        for p in s.phis:
          check_expr(p.then_val, vis_ssa, vis_vars, f"ssa.If phi then for {p.result!r}")
        vis_ssa.pop_to(ms)
        then_added_vars = vis_vars.pop_returning(mv)
        check_block(s.orelse, vis_ssa, vis_vars, ctx)
        for p in s.phis:
          check_expr(p.else_val, vis_ssa, vis_vars, f"ssa.If phi else for {p.result!r}")
        vis_ssa.pop_to(ms)
        for p in s.phis:
          define_ssa(p.result, vis_ssa, "ssa.If phi")
        vis_vars.update(then_added_vars)

      elif isinstance(s, ssa.ForRange):
        for lbl, expr in (("start", s.start), ("stop", s.stop), ("step", s.step)):
          if not _is_int(expr.type):
            _fail(fn, phase, f"ssa.ForRange {lbl} has non-integer type {expr.type}")
          check_expr(expr, vis_ssa, vis_vars, f"ssa.ForRange {lbl}")
        if not _is_int(s.var.type):
          _fail(fn, phase, f"ssa.ForRange index {s.var.name} has non-integer type {s.var.type}")
        for c in s.carries:
          check_expr(c.init, vis_ssa, vis_vars, f"ssa.ForRange carry init for {c.result!r}")
        ms = vis_ssa.mark()
        had_idx = s.var.uid in vis_vars
        vis_vars.add(s.var.uid)
        for c in s.carries:
          define_ssa(c.iter_arg, vis_ssa, "ssa.ForRange carry iter_arg")
        check_block(s.body, vis_ssa, vis_vars, ctx)
        for c in s.carries:
          check_expr(c.next_val, vis_ssa, vis_vars, f"ssa.ForRange carry next for {c.result!r}")
        vis_ssa.pop_to(ms)
        if not had_idx:
          vis_vars._items.discard(s.var.uid)
        for c in s.carries:
          define_ssa(c.result, vis_ssa, "ssa.ForRange carry result")

      elif isinstance(s, ssa.While):
        for c in s.carries:
          check_expr(c.init, vis_ssa, vis_vars, f"ssa.While carry init for {c.result!r}")
        ms = vis_ssa.mark()
        for c in s.carries:
          define_ssa(c.iter_arg, vis_ssa, "ssa.While carry iter_arg")
        if s.cond_body:
          check_block(s.cond_body, vis_ssa, vis_vars, ctx)
        if s.cond is not None:
          if not isinstance(s.cond.type, ScalarType):
            _fail(fn, phase, f"ssa.While cond has non-scalar type {s.cond.type}")
          check_expr(s.cond, vis_ssa, vis_vars, "ssa.While cond")
        check_block(s.body, vis_ssa, vis_vars, ctx)
        for c in s.carries:
          check_expr(c.next_val, vis_ssa, vis_vars, f"ssa.While carry next for {c.result!r}")
        vis_ssa.pop_to(ms)
        for c in s.carries:
          define_ssa(c.result, vis_ssa, "ssa.While carry result")

      elif isinstance(s, ssa.StopGrad):
        check_expr(s.value, vis_ssa, vis_vars, f"ssa.StopGrad {s.result!r}")
        define_ssa(s.result, vis_ssa, "ssa.StopGrad result")
        if isinstance(s.value, ssa.Val):
          anc = set(view_ancestors.get(s.value.uid, {s.value.uid}))
          anc.add(s.result.uid)
          view_ancestors[s.result.uid] = anc

      elif isinstance(s, ssa.Checkpoint):
        if len(s.results) != len(s.yields):
          _fail(fn, phase, f"ssa.Checkpoint results ({len(s.results)}) != yields ({len(s.yields)})")
        ms = vis_ssa.mark()
        mv = vis_vars.mark()
        check_block(s.body, vis_ssa, vis_vars, ctx)
        for r, y in zip(s.results, s.yields):
          check_expr(y, vis_ssa, vis_vars, f"ssa.Checkpoint yield for {r!r}")
        vis_ssa.pop_to(ms)
        vis_vars.pop_to(mv)
        for r, y in zip(s.results, s.yields):
          define_ssa(r, vis_ssa, "ssa.Checkpoint result")
          if isinstance(y, ssa.Val):
            anc = set(view_ancestors.get(y.uid, {y.uid}))
            anc.add(r.uid)
            view_ancestors[r.uid] = anc

      elif isinstance(s, ssa.CustomAD):
        if len(s.outputs) != len(s.primal_yields):
          _fail(fn, phase, f"ssa.CustomAD outputs ({len(s.outputs)}) != primal_yields ({len(s.primal_yields)})")
        if len(s.residuals) != len(s.residual_yields):
          _fail(fn, phase, f"ssa.CustomAD residuals ({len(s.residuals)}) != residual_yields ({len(s.residual_yields)})")
        for inp in s.inputs:
          check_expr(inp, vis_ssa, vis_vars, f"ssa.CustomAD[{s.name}] input")
        ms = vis_ssa.mark()
        mv = vis_vars.mark()
        # Opaque custom AD primal bodies may splice elaborated LegacyStmt nodes while
        # still inheriting enclosing parallelism constraints.
        check_block(s.primal_body, vis_ssa, vis_vars, ctx.with_legacy_allowed())
        for res, ry in zip(s.residuals, s.residual_yields):
          if res.is_scalar:
            check_expr(ry, vis_ssa, vis_vars, f"ssa.CustomAD[{s.name}] residual yield for {res!r}")
        for o, y in zip(s.outputs, s.primal_yields):
          check_expr(y, vis_ssa, vis_vars, f"ssa.CustomAD[{s.name}] primal yield for {o!r}")
        for res, ry in zip(s.residuals, s.residual_yields):
          if not res.is_scalar:
            check_expr(ry, vis_ssa, vis_vars, f"ssa.CustomAD[{s.name}] residual yield for {res!r}")
        vis_ssa.pop_to(ms)
        vis_vars.pop_to(mv)
        for res in s.residuals:
          if res.is_scalar:
            define_ssa(res, vis_ssa, f"ssa.CustomAD[{s.name}] residual")
        for o in s.outputs:
          define_ssa(o, vis_ssa, f"ssa.CustomAD[{s.name}] output")
        for res in s.residuals:
          if not res.is_scalar:
            define_ssa(res, vis_ssa, f"ssa.CustomAD[{s.name}] residual")

      elif isinstance(s, ssa.CallSub):
        if not (0 <= s.sub_idx < len(fn.subfunctions)):
          _fail(fn, phase, f"ssa.CallSub references invalid subfunction index {s.sub_idx}")
        sub_target = fn.subfunctions[s.sub_idx]
        if isinstance(sub_target, ssa.Function):
          if len(s.args) != len(sub_target.params):
            _fail(
              fn,
              phase,
              f"ssa.CallSub[{s.sub_idx}] expects {len(sub_target.params)} args, got {len(s.args)}",
            )
          if len(s.outs) != len(sub_target.results):
            _fail(
              fn,
              phase,
              f"ssa.CallSub[{s.sub_idx}] expects {len(sub_target.results)} outs, got {len(s.outs)}",
            )
        for a in s.args:
          check_expr(a, vis_ssa, vis_vars, f"ssa.CallSub[{s.sub_idx}] arg")
        for o in s.outs:
          if o.is_scalar:
            define_ssa(o, vis_ssa, f"ssa.CallSub[{s.sub_idx}] out")
        for o in s.outs:
          if not o.is_scalar:
            if isinstance(o.ty, TensorType):
              for d in o.ty.shape:
                check_expr(d, vis_ssa, vis_vars, f"ssa.CallSub[{s.sub_idx}] out shape")
            define_ssa(o, vis_ssa, f"ssa.CallSub[{s.sub_idx}] out")
        for v in s.ir_outs:
          vis_vars.add(v.uid)

      elif isinstance(s, ssa.LegacyStmt):
        if not ctx.allow_legacy:
          _fail(fn, phase, f"disallowed ssa.LegacyStmt({type(s.stmt).__name__}) when allow_legacy=False")
        check_legacy_stmt(s.stmt, vis_ssa, vis_vars)

      else:
        _fail(fn, phase, f"unknown SSA statement type {type(s).__name__}")

  check_block(fn.body, visible_ssa, visible_vars, _VerifyCtx(allow_legacy=allow_legacy, in_parallel=False))

  for r in fn.results:
    if isinstance(r, ir.ArrayResult):
      check_expr(r.buf, visible_ssa, visible_vars, "returned ArrayResult buf")
      check_expr(r.offset, visible_ssa, visible_vars, "returned ArrayResult offset")
      for d in r.shape:
        check_expr(d, visible_ssa, visible_vars, "returned ArrayResult shape")
      for st in r.strides:
        check_expr(st, visible_ssa, visible_vars, "returned ArrayResult stride")
    elif isinstance(r, ir.Expr):
      check_expr(r, visible_ssa, visible_vars, "function return value")

  return fn


__all__ = ["verify_ssa"]
