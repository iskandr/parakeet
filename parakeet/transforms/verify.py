"""IR verifier for Parakeet's operator and loop representations.

Continuing Parakeet 0.x's ``verify`` pass, :func:`verify` checks that every
function (before passes, after each rewrite, and after lowering) satisfies the
invariants the middle end and backends depend on:

* every variable read is in scope (params, enclosing definitions, or the
  current operator/loop's bindings; ``ParLoop`` and operator-body locals never
  escape into sibling loops);
* every buffer operation (``Load``, ``Store``, ``Alloc``, ``Incref``,
  ``Release``) operates on a ``BufType`` with integer indices/counts;
* every loop/operator bound and index is integer-typed, and every condition is
  a scalar;
* every buffer listed in a ``Scope.owned`` is actually allocated in the
  function (catching dangling releases after fusion or dead-code removal).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from ..config import config
from ..errors import BackendUnavailable, InternalError, SourceLocation
from ..ndtypes import CUDA_ATOMIC_ADD_TYPES, BufType, ScalarType
from ..syntax import ir
from ..syntax.ir import (
  Alloc,
  ArrayParam,
  ArrayResult,
  Assign,
  Check,
  Expr,
  ForRange,
  Function,
  If,
  Incref,
  IndexExpand,
  IndexFilter,
  IndexMap,
  IndexReduce,
  IndexScan,
  IndexScatter,
  IndexTile,
  IndexWavefront,
  Load,
  ParLoop,
  Release,
  ReleaseScope,
  Store,
  Var,
  While,
)
from ..target import TargetProfile


def _fail(fn: Function, phase: str, msg: str) -> None:
  """Raise an ``InternalError`` identifying the failing function, pipeline phase, and invariant."""
  where = f" ({phase})" if phase else ""
  raise InternalError(f"IR verification failed for {fn.name}{where}: {msg}")


def _is_int(t) -> bool:
  """Return ``True`` for signed or unsigned integer scalar types."""
  return isinstance(t, ScalarType) and t.kind in "iu"


class _ScopedSet:
  """Mutable visibility set with O(|added|) scoped rollback (avoids O(N^2) set copies)."""

  __slots__ = ("_items", "_trail")

  def __init__(self, initial: set[int]) -> None:
    self._items: set[int] = set(initial)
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


def verify(fn: Function, phase: str = "", *, verify_subs: bool = True) -> Function:
  """Verify structural, scoping, typing, and ownership invariants of ``fn``.

  Returns ``fn`` so it can be used inline; raises :class:`InternalError` on any
  violation."""
  # Collect every buffer that is allocated anywhere in ``fn`` (Alloc or IndexFilter.out)
  # plus buffer parameters so dangling scope.owned entries are caught immediately.
  allocated_bufs: set[int] = set()
  param_vars: set[int] = set()
  for p in fn.params:
    if isinstance(p, ArrayParam):
      param_vars.add(p.buf.uid)
      allocated_bufs.add(p.buf.uid)
      param_vars.add(p.offset.uid)
      for v in p.shape:
        param_vars.add(v.uid)
      if p.strides is not None:
        for v in p.strides:
          param_vars.add(v.uid)
    else:
      param_vars.add(p.uid)
      if isinstance(p.type, BufType):
        allocated_bufs.add(p.uid)

  for s in ir.walk_stmts(fn.body):
    st = type(s)
    if st is Alloc:
      allocated_bufs.add(s.var.uid)  # type: ignore[union-attr]
    elif st is Assign:
      if isinstance(s.var.type, BufType):  # type: ignore[union-attr]
        allocated_bufs.add(s.var.uid)  # type: ignore[union-attr]
    elif st is IndexFilter:
      allocated_bufs.add(s.out.uid)  # type: ignore[union-attr]
    elif st is IndexExpand:
      allocated_bufs.add(s.offsets.uid)  # type: ignore[union-attr]
      for buf, _ in s.values:  # type: ignore[union-attr]
        allocated_bufs.add(buf.uid)
    elif st is IndexTile:
      for stage in s.stages:  # type: ignore[union-attr]
        allocated_bufs.add(stage.buf.uid)
    elif st is ir.CallSub:
      for v in s.outs:  # type: ignore[union-attr]
        if isinstance(v.type, BufType):
          allocated_bufs.add(v.uid)

  def check_scope(scope: ir.Scope) -> None:
    """Verify every buffer owned by ``scope`` is a ``BufType`` allocated in ``fn``."""
    for v in scope.owned:
      if not isinstance(v.type, BufType):
        _fail(fn, phase, f"scope owns non-buffer variable {v.name}: {v.type}")
      if v.uid not in allocated_bufs:
        _fail(fn, phase, f"scope owns buffer {v.name} that is never allocated in {fn.name}")

  const_t = ir.Const
  var_t = Var
  load_t = Load

  def check_expr(e: Expr, visible: _ScopedSet, context: str) -> None:
    """Verify every variable read in ``e`` is visible and every ``Load`` uses a valid buffer and int index."""
    et = type(e)
    if et is const_t:
      return
    vis_items = visible._items
    if et is var_t:
      if e.uid not in vis_items:  # type: ignore[union-attr]
        _fail(fn, phase, f"variable {e.name} used in {context} is not in scope")  # type: ignore[union-attr]
      return
    for node in ir.walk_expr(e):
      nt = type(node)
      if nt is const_t:
        continue
      if nt is var_t:
        if node.uid not in vis_items:  # type: ignore[union-attr]
          _fail(fn, phase, f"variable {node.name} used in {context} is not in scope")  # type: ignore[union-attr]
      elif nt is load_t:
        if not isinstance(node.buf.type, BufType):  # type: ignore[union-attr]
          _fail(fn, phase, f"Load from non-buffer {node.buf.name}: {node.buf.type}")  # type: ignore[union-attr]
        if not _is_int(node.index.type):  # type: ignore[union-attr]
          _fail(fn, phase, f"Load index on {node.buf.name} has non-integer type {node.index.type}")  # type: ignore[union-attr]

  def check_block(block: list[ir.Stmt], visible: _ScopedSet) -> None:
    """Walk statements in order, enforcing typing, scoping, and operator-isolation invariants."""
    for s in block:
      st = type(s)
      if st is Assign:
        check_expr(s.value, visible, f"assignment to {s.var.name}")  # type: ignore[union-attr]
        visible.add(s.var.uid)  # type: ignore[union-attr]
      elif st is Store:
        if s.buf.uid not in visible:  # type: ignore[union-attr]
          _fail(fn, phase, f"Store target {s.buf.name} is not in scope")  # type: ignore[union-attr]
        if not isinstance(s.buf.type, BufType):  # type: ignore[union-attr]
          _fail(fn, phase, f"Store into non-buffer {s.buf.name}: {s.buf.type}")  # type: ignore[union-attr]
        if not _is_int(s.index.type):  # type: ignore[union-attr]
          _fail(fn, phase, f"Store index on {s.buf.name} has non-integer type {s.index.type}")  # type: ignore[union-attr]
        if not isinstance(s.value.type, ScalarType):  # type: ignore[union-attr]
          _fail(fn, phase, f"Store value into {s.buf.name} has non-scalar type {s.value.type}")  # type: ignore[union-attr]
        check_expr(s.index, visible, f"Store index on {s.buf.name}")  # type: ignore[union-attr]
        check_expr(s.value, visible, f"Store value on {s.buf.name}")  # type: ignore[union-attr]
      elif st is Alloc:
        if not isinstance(s.var.type, BufType):  # type: ignore[union-attr]
          _fail(fn, phase, f"Alloc target {s.var.name} has non-buffer type {s.var.type}")  # type: ignore[union-attr]
        if not _is_int(s.count.type):  # type: ignore[union-attr]
          _fail(fn, phase, f"Alloc count for {s.var.name} has non-integer type {s.count.type}")  # type: ignore[union-attr]
        check_expr(s.count, visible, f"Alloc {s.var.name}")  # type: ignore[union-attr]
        visible.add(s.var.uid)  # type: ignore[union-attr]
      elif st is Incref:
        if not isinstance(s.buf.type, BufType):  # type: ignore[union-attr]
          _fail(fn, phase, f"Incref on non-buffer expression of type {s.buf.type}")  # type: ignore[union-attr]
        check_expr(s.buf, visible, "Incref")  # type: ignore[union-attr]
      elif st is Release:
        # Loop-carried buffer holders (``keep_N``) are NULL-initialised at function entry
        # and released at the top of a loop before their first assignment.
        if s.var.uid not in visible and s.var.uid not in allocated_bufs:  # type: ignore[union-attr]
          _fail(fn, phase, f"Release of {s.var.name} not in scope")  # type: ignore[union-attr]
        if not isinstance(s.var.type, BufType):  # type: ignore[union-attr]
          _fail(fn, phase, f"Release of non-buffer {s.var.name}: {s.var.type}")  # type: ignore[union-attr]
      elif st is ReleaseScope:
        check_scope(s.scope)  # type: ignore[union-attr]
      elif st is Check:
        if not isinstance(s.cond.type, ScalarType):  # type: ignore[union-attr]
          _fail(fn, phase, f"Check condition has non-scalar type {s.cond.type}")  # type: ignore[union-attr]
        check_expr(s.cond, visible, "Check condition")  # type: ignore[union-attr]
        for arg in s.args:  # type: ignore[union-attr]
          check_expr(arg, visible, "Check argument")
      elif st is ir.CallSub:
        if not (0 <= s.sub_idx < len(fn.subfunctions)):  # type: ignore[union-attr]
          _fail(fn, phase, f"CallSub references invalid subfunction index {s.sub_idx}")  # type: ignore[union-attr]
        sub = fn.subfunctions[s.sub_idx]  # type: ignore[union-attr]
        if len(s.args) != len(sub.params):  # type: ignore[union-attr]
          _fail(fn, phase, f"CallSub[{s.sub_idx}] expects {len(sub.params)} args, got {len(s.args)}")  # type: ignore[union-attr]
        if len(s.outs) != len(sub.results):  # type: ignore[union-attr]
          _fail(fn, phase, f"CallSub[{s.sub_idx}] expects {len(sub.results)} outs, got {len(s.outs)}")  # type: ignore[union-attr]
        for arg in s.args:  # type: ignore[union-attr]
          check_expr(arg, visible, f"CallSub[{s.sub_idx}] argument")  # type: ignore[union-attr]
        for out in s.outs:  # type: ignore[union-attr]
          visible.add(out.uid)
      elif st is If:
        if not isinstance(s.cond.type, ScalarType):
          _fail(fn, phase, f"If condition has non-scalar type {s.cond.type}")
        check_expr(s.cond, visible, "If condition")
        m = visible.mark()
        check_block(s.then, visible)
        then_added = visible.pop_returning(m)
        check_block(s.orelse, visible)
        # Python variables assigned in an if-branch live in the enclosing function scope
        visible.update(then_added)
      elif isinstance(s, ForRange):
        for label, expr in (("start", s.start), ("stop", s.stop), ("step", s.step)):
          if not _is_int(expr.type):
            _fail(fn, phase, f"ForRange {label} has non-integer type {expr.type}")
          check_expr(expr, visible, f"ForRange {label}")
        if not _is_int(s.var.type):
          _fail(fn, phase, f"ForRange index {s.var.name} has non-integer type {s.var.type}")
        check_scope(s.scope)
        had_idx = s.var.uid in visible
        visible.add(s.var.uid)
        check_block(s.body, visible)
        # Loop-assigned locals (other than the loop index) remain visible in Python function scope
        if not had_idx:
          visible._items.discard(s.var.uid)
      elif isinstance(s, While):
        check_scope(s.scope)
        check_block(s.body, visible)
      elif isinstance(s, ParLoop):
        for label, expr in (("total", s.total), ("nchunks", s.nchunks)):
          if not _is_int(expr.type):
            _fail(fn, phase, f"ParLoop {label} has non-integer type {expr.type}")
          check_expr(expr, visible, f"ParLoop {label}")
        if s.work is not None:
          check_expr(s.work, visible, "ParLoop work")
        check_scope(s.scope)
        # ParLoop is outlined into its own function: body locals never leak out
        m = visible.mark()
        visible.add(s.chunk.uid)
        visible.add(s.start.uid)
        visible.add(s.stop.uid)
        check_block(s.body, visible)
        visible.pop_to(m)
      elif isinstance(s, IndexMap):
        if len(s.shape) != len(s.index):
          _fail(fn, phase, f"IndexMap rank mismatch: {len(s.shape)} dims vs {len(s.index)} indices")
        for d in s.shape:
          if not _is_int(d.type):
            _fail(fn, phase, f"IndexMap shape dim has non-integer type {d.type}")
          check_expr(d, visible, "IndexMap shape")
        for v in s.index:
          if not _is_int(v.type):
            _fail(fn, phase, f"IndexMap index {v.name} has non-integer type {v.type}")
        check_scope(s.scope)
        m = visible.mark()
        for v in s.index:
          visible.add(v.uid)
        check_block(s.body, visible)
        visible.pop_to(m)
      elif isinstance(s, IndexTile):
        rank = len(s.shape)
        if len(s.tile_shape) != rank or len(s.origin) != rank or len(s.extent) != rank:
          _fail(fn, phase, f"IndexTile rank mismatch: shape={rank}, tile={len(s.tile_shape)}")
        if s.level not in ("cache", "shared", "register"):
          _fail(fn, phase, f"IndexTile has unknown level {s.level!r}")
        for d in s.shape:
          if not _is_int(d.type):
            _fail(fn, phase, f"IndexTile shape dim has non-integer type {d.type}")
          check_expr(d, visible, "IndexTile shape")
        for b in s.tile_shape:
          if b is not None:
            if not _is_int(b.type):
              _fail(fn, phase, f"IndexTile tile_shape has non-integer type {b.type}")
            check_expr(b, visible, "IndexTile tile_shape")
        for v in (*s.origin, *s.extent):
          if not _is_int(v.type):
            _fail(fn, phase, f"IndexTile coordinate {v.name} has non-integer type {v.type}")
        check_scope(s.scope)
        m = visible.mark()
        for v in s.origin:
          visible.add(v.uid)
        for v in s.extent:
          visible.add(v.uid)
        for st in s.stages:
          if not isinstance(st.buf.type, BufType):
            _fail(fn, phase, f"TileStage buffer {st.buf.name} has non-buffer type {st.buf.type}")
          if len(st.shape) != len(st.index):
            _fail(fn, phase, f"TileStage rank mismatch on {st.buf.name}")
          for d in st.shape:
            if not _is_int(d.type):
              _fail(fn, phase, f"TileStage shape dim has non-integer type {d.type}")
            check_expr(d, visible, f"TileStage shape for {st.buf.name}")
          check_scope(st.scope)
          ms = visible.mark()
          for v in st.index:
            visible.add(v.uid)
          check_block(st.body, visible)
          check_expr(st.value, visible, f"TileStage value for {st.buf.name}")
          visible.pop_to(ms)
          visible.add(st.buf.uid)
        check_block(s.body, visible)
        visible.pop_to(m)
      elif isinstance(s, IndexReduce):
        if len(s.shape) != len(s.index):
          _fail(fn, phase, f"IndexReduce rank mismatch: {len(s.shape)} dims vs {len(s.index)} indices")
        for d in s.shape:
          if not _is_int(d.type):
            _fail(fn, phase, f"IndexReduce shape dim has non-integer type {d.type}")
          check_expr(d, visible, "IndexReduce shape")
        for v in s.index:
          if not _is_int(v.type):
            _fail(fn, phase, f"IndexReduce index {v.name} has non-integer type {v.type}")
        for f in s.folds:
          if f.init is not None:
            check_expr(f.init, visible, f"IndexReduce init for {f.result.name}")
          for c in f.carries:
            if c.init is not None:
              check_expr(c.init, visible, f"IndexReduce carry init for {c.result.name}")
        check_scope(s.scope)
        m = visible.mark()
        for v in s.index:
          visible.add(v.uid)
        if s.pre:
          check_block(s.pre, visible)
        if s.where is not None:
          if not isinstance(s.where.type, ScalarType):
            _fail(fn, phase, f"IndexReduce where guard has non-scalar type {s.where.type}")
          check_expr(s.where, visible, "IndexReduce where")
        check_block(s.body, visible)
        for f in s.folds:
          check_expr(f.value, visible, f"IndexReduce fold value for {f.result.name}")
          for c in f.carries:
            check_expr(c.value, visible, f"IndexReduce carry value for {c.result.name}")
          mc = visible.mark()
          visible.add(f.a.uid)
          visible.add(f.b.uid)
          for c in f.carries:
            visible.add(c.a.uid)
            visible.add(c.b.uid)
          check_block(f.combine, visible)
          check_expr(f.combined, visible, f"IndexReduce combiner for {f.result.name}")
          for c in f.carries:
            check_expr(c.combined, visible, f"IndexReduce carry combiner for {c.result.name}")
          visible.pop_to(mc)
        visible.pop_to(m)
        for f in s.folds:
          visible.add(f.result.uid)
          for c in f.carries:
            visible.add(c.result.uid)
      elif isinstance(s, IndexFilter):
        if not _is_int(s.n.type):
          _fail(fn, phase, f"IndexFilter length has non-integer type {s.n.type}")
        if not _is_int(s.index.type):
          _fail(fn, phase, f"IndexFilter index {s.index.name} has non-integer type {s.index.type}")
        if not isinstance(s.out.type, BufType):
          _fail(fn, phase, f"IndexFilter output {s.out.name} has non-buffer type {s.out.type}")
        if not _is_int(s.count.type):
          _fail(fn, phase, f"IndexFilter count {s.count.name} has non-integer type {s.count.type}")
        check_expr(s.n, visible, "IndexFilter length")
        check_scope(s.scope)
        m = visible.mark()
        visible.add(s.index.uid)
        check_block(s.body, visible)
        if not isinstance(s.keep.type, ScalarType):
          _fail(fn, phase, f"IndexFilter predicate has non-scalar type {s.keep.type}")
        check_expr(s.keep, visible, "IndexFilter predicate")
        visible.pop_to(m)
        visible.add(s.out.uid)
        visible.add(s.count.uid)
      elif isinstance(s, IndexExpand):
        if not _is_int(s.n.type):
          _fail(fn, phase, f"IndexExpand length has non-integer type {s.n.type}")
        if not _is_int(s.index.type):
          _fail(fn, phase, f"IndexExpand index {s.index.name} has non-integer type {s.index.type}")
        if not _is_int(s.emit_index.type):
          _fail(fn, phase, f"IndexExpand emit_index {s.emit_index.name} has non-integer type {s.emit_index.type}")
        if not isinstance(s.offsets.type, BufType):
          _fail(fn, phase, f"IndexExpand offsets {s.offsets.name} has non-buffer type {s.offsets.type}")
        if not _is_int(s.total.type):
          _fail(fn, phase, f"IndexExpand total {s.total.name} has non-integer type {s.total.type}")
        check_expr(s.n, visible, "IndexExpand length")
        check_scope(s.count_scope)
        m = visible.mark()
        visible.add(s.index.uid)
        check_block(s.count_body, visible)
        if not _is_int(s.count.type):
          _fail(fn, phase, f"IndexExpand count has non-integer type {s.count.type}")
        check_expr(s.count, visible, "IndexExpand count")
        visible.pop_to(m)
        check_scope(s.emit_scope)
        m = visible.mark()
        visible.add(s.index.uid)
        visible.add(s.emit_index.uid)
        check_block(s.emit_body, visible)
        for buf, val in s.values:
          if not isinstance(buf.type, BufType):
            _fail(fn, phase, f"IndexExpand output {buf.name} has non-buffer type {buf.type}")
          if not isinstance(val.type, ScalarType):
            _fail(fn, phase, f"IndexExpand output value for {buf.name} has non-scalar type {val.type}")
          check_expr(val, visible, f"IndexExpand value for {buf.name}")
        visible.pop_to(m)
        visible.add(s.offsets.uid)
        visible.add(s.total.uid)
        for buf, _ in s.values:
          visible.add(buf.uid)
      elif isinstance(s, IndexWavefront):
        rank = len(s.shape)
        if rank < 2 or len(s.coords) != rank or not all(_is_int(d.type) for d in s.shape):
          _fail(fn, phase, "IndexWavefront needs matching integer dimensions and coordinates")
        if (
          len(s.normal) != rank
          or not s.offsets
          or any(len(delta) != rank or sum(a * b for a, b in zip(s.normal, delta)) <= 0 for delta in s.offsets)
        ):
          _fail(fn, phase, "IndexWavefront predecessor offsets must precede the current hyperplane")
        if len(s.predecessors) != len(s.offsets) or len(s.boundaries) != len(s.offsets):
          _fail(fn, phase, "IndexWavefront must have a predecessor and boundary per offset")
        fields = len(s.results)
        if any(len(group) != fields for group in (*s.predecessors, *s.boundaries, s.next_vals, s.initial)):
          _fail(fn, phase, "IndexWavefront state field counts differ")
        for d in s.shape:
          check_expr(d, visible, "IndexWavefront dimension")
        if s.band is not None:
          if not _is_int(s.band.type):
            _fail(fn, phase, "IndexWavefront band must be integer")
          check_expr(s.band, visible, "IndexWavefront band")
        for e in (*s.initial, *(e for fields in s.boundaries for e in fields)):
          check_expr(e, visible, "IndexWavefront init")
        check_scope(s.scope)
        m = visible.mark()
        for v in s.coords:
          visible.add(v.uid)
        for fields in s.predecessors:
          for v in fields:
            visible.add(v.uid)
        check_block(s.body, visible)
        for e in s.next_vals:
          check_expr(e, visible, "IndexWavefront next_val")
        visible.pop_to(m)
        for v in s.results:
          visible.add(v.uid)
        if s.track_max:
          for v in (s.max_val, s.best_i, s.best_j):
            if v is not None:
              visible.add(v.uid)
      elif isinstance(s, IndexScatter):
        if len(s.shape) != len(s.index):
          _fail(fn, phase, f"IndexScatter rank mismatch: {len(s.shape)} dims vs {len(s.index)} indices")
        if not s.updates:
          _fail(fn, phase, "empty scatter")
        expect_carries = 0
        for u in s.updates:
          if u.op not in (
            "add",
            "mul",
            "min",
            "max",
            "bitand",
            "bitor",
            "bitxor",
            "and",
            "or",
            "xor",
            "fold",
            "fold_carry",
            "assign",
          ):
            _fail(fn, phase, f"IndexScatter has unknown op {u.op!r}")
          if expect_carries > 0:
            if u.op != "fold_carry":
              _fail(fn, phase, f"IndexScatter expected coupled op='fold_carry', got {u.op!r}")
            expect_carries -= 1
          elif u.op == "fold_carry":
            _fail(fn, phase, "IndexScatter op='fold_carry' must immediately follow an owning op='fold' update")
          elif u.op == "fold":
            if u.fold is None:
              _fail(fn, phase, "IndexScatter update with op='fold' requires a Fold combiner")
            expect_carries = len(u.fold.carries)
          if u.fold is not None:
            if u.fold.init is not None:
              check_expr(u.fold.init, visible, "IndexScatter fold init")
            for c in u.fold.carries:
              if c.init is not None:
                check_expr(c.init, visible, "IndexScatter fold carry init")
          if not isinstance(u.buf.type, BufType):
            _fail(fn, phase, f"IndexScatter destination {u.buf.name} has non-buffer type {u.buf.type}")
          if u.buf.uid not in visible:
            _fail(fn, phase, f"IndexScatter destination {u.buf.name} is not in scope")
        if expect_carries != 0:
          _fail(fn, phase, f"IndexScatter missing {expect_carries} coupled 'fold_carry' update(s)")
        if not _is_int(s.dest_size.type):
          _fail(fn, phase, f"IndexScatter dest_size has non-integer type {s.dest_size.type}")
        check_expr(s.dest_size, visible, "IndexScatter dest_size")
        for d in s.shape:
          if not _is_int(d.type):
            _fail(fn, phase, f"IndexScatter shape dim has non-integer type {d.type}")
          check_expr(d, visible, "IndexScatter shape")
        for v in s.index:
          if not _is_int(v.type):
            _fail(fn, phase, f"IndexScatter index {v.name} has non-integer type {v.type}")
        check_scope(s.scope)
        m = visible.mark()
        for v in s.index:
          visible.add(v.uid)
        check_block(s.body, visible)
        if not _is_int(s.target.type):
          _fail(fn, phase, f"IndexScatter target has non-integer type {s.target.type}")
        check_expr(s.target, visible, "IndexScatter target")
        for u in s.updates:
          check_expr(u.value, visible, "IndexScatter value")
          if u.target is not None:
            if not _is_int(u.target.type):
              _fail(fn, phase, f"IndexScatter update target has non-integer type {u.target.type}")
            check_expr(u.target, visible, "IndexScatter update target")
          if u.fold is not None:
            mc = visible.mark()
            visible.add(u.fold.a.uid)
            visible.add(u.fold.b.uid)
            for c in u.fold.carries:
              visible.add(c.a.uid)
              visible.add(c.b.uid)
            check_block(u.fold.combine, visible)
            check_expr(u.fold.combined, visible, "IndexScatter fold combiner")
            for c in u.fold.carries:
              check_expr(c.combined, visible, "IndexScatter fold carry combiner")
            visible.pop_to(mc)
        if s.where is not None:
          if not isinstance(s.where.type, ScalarType):
            _fail(fn, phase, f"IndexScatter where guard has non-scalar type {s.where.type}")
          check_expr(s.where, visible, "IndexScatter where")
        visible.pop_to(m)
      elif isinstance(s, IndexScan):
        if not _is_int(s.n.type):
          _fail(fn, phase, f"IndexScan length has non-integer type {s.n.type}")
        if not _is_int(s.index.type):
          _fail(fn, phase, f"IndexScan index {s.index.name} has non-integer type {s.index.type}")
        check_expr(s.n, visible, "IndexScan length")
        f = s.fold
        if f.init is not None:
          check_expr(f.init, visible, f"IndexScan init for {f.result.name}")
        for cy in f.carries:
          if cy.init is not None:
            check_expr(cy.init, visible, f"IndexScan carry init for {cy.result.name}")
        check_scope(s.scope)
        m = visible.mark()
        visible.add(s.index.uid)
        check_block(s.body, visible)
        check_expr(f.value, visible, "IndexScan fold value")
        for cy in f.carries:
          check_expr(cy.value, visible, "IndexScan carry value")
        mc = visible.mark()
        visible.add(f.a.uid)
        visible.add(f.b.uid)
        for cy in f.carries:
          visible.add(cy.a.uid)
          visible.add(cy.b.uid)
        check_block(f.combine, visible)
        check_expr(f.combined, visible, "IndexScan combiner")
        for cy in f.carries:
          check_expr(cy.combined, visible, "IndexScan carry combiner")
        visible.pop_to(mc)
        visible.add(f.result.uid)
        for cy in f.carries:
          visible.add(cy.result.uid)
        check_block(s.emit, visible)
        visible.pop_to(m)

  check_scope(fn.scope)
  visible = _ScopedSet(param_vars)
  check_block(fn.body, visible)
  for r in fn.results:
    if isinstance(r, Expr):
      check_expr(r, visible, "return value")
    elif isinstance(r, ArrayResult):
      check_expr(r.buf, visible, "returned array buffer")
      check_expr(r.offset, visible, "returned array offset")
      for d in r.shape:
        check_expr(d, visible, "returned array shape")
      for st in r.strides:
        check_expr(st, visible, "returned array stride")
  if verify_subs:
    for idx, sub in enumerate(fn.subfunctions):
      verify(sub, f"{phase} [sub_{idx}]")
  return fn


def verify_schedule(fn: Function, stage: str = "after schedule") -> Function:
  """Verify that every schedulable operator in ``fn`` carries a valid,
  conflict-free :class:`~parakeet.syntax.ir.OpSchedule`."""
  from .schedule import SCHEDULABLE_OPERATORS

  def fail(msg: str) -> None:
    raise InternalError(f"IR schedule check failed {stage} in {fn.name}: {msg}")

  def expected_rank(s: ir.Stmt) -> int:
    if isinstance(s, (ir.IndexFilter, ir.IndexExpand, ir.IndexScan)):
      return 1
    return len(s.shape)  # type: ignore[attr-defined]

  def check_block(stmts: list[ir.Stmt], in_parallel: bool) -> None:
    for s in stmts:
      if isinstance(s, SCHEDULABLE_OPERATORS):
        sched = s.schedule
        if sched is None:
          fail(f"{type(s).__name__} is missing an OpSchedule")
          continue
        rk = expected_rank(s)
        if len(sched.axes) != rk:
          fail(f"{type(s).__name__} has rank {rk} but OpSchedule has {len(sched.axes)} axis bindings")
        if isinstance(s, ir.IndexMap) and s.ordered and sched.is_parallel:
          fail("ordered IndexMap must not be scheduled in parallel")
        if in_parallel and sched.is_parallel:
          fail(f"nested parallel {type(s).__name__} inside an already-parallel region")
        child_in_par = in_parallel or sched.is_parallel
        for blk in ir.sub_blocks(s):
          check_block(blk, child_in_par)
      elif isinstance(s, ir.ParLoop):
        check_block(s.body, True)
      else:
        for blk in ir.sub_blocks(s):
          check_block(blk, in_parallel)

  check_block(fn.body, False)
  return fn


# ---------------------------------------------------------------------------
# Early target semantic-hull verification
# ---------------------------------------------------------------------------

# Float libm primitives emitted by C/CUDA that Metal Shading Language lacks.
_METAL_UNSUPPORTED_MATH = frozenset({"erfc", "lgamma", "tgamma"})
_METAL_MAX_BUFFERS = 28
_MAX_GPU_STACK_ALLOC = 4096


@dataclass(frozen=True, slots=True)
class TargetHullViolation:
  """One lowered parallel-loop construct that falls outside a target's semantic hull."""

  target: str
  construct: str
  reason: str
  hint: str | None = None
  location: SourceLocation | None = None

  def format(self, fn_name: str) -> str:
    where = f" at {self.location.short()}" if self.location is not None else ""
    parts = [f"{fn_name}: parallel loop{where} is outside the {self.target} target hull because {self.reason}"]
    if self.hint:
      parts.append(f"hint: {self.hint}")
    if self.location is not None:
      parts.append(self.location.frame())
    return "\n".join(parts)


def _check_parloop_hull(loop: ParLoop, target: TargetProfile) -> list[TargetHullViolation]:
  from ..backends.device import DevicePlanner

  metal = target.kind == "metal"
  label = "Metal" if metal else "CUDA"
  violations: dict[tuple[str, str], TargetHullViolation] = {}
  fallback_hint = "use backend='auto' or parakeet.options(device_fallback='warn') to run this loop on CPU"

  def add(construct: str, reason: str, hint: str = fallback_hint) -> None:
    key = (construct, reason)
    if key not in violations:
      violations[key] = TargetHullViolation(label, construct, reason, hint, loop.loc)

  def check_type(t: ScalarType | BufType) -> None:
    elt = t.elt if isinstance(t, BufType) else t
    if not target.supports_float64 and elt.name == "float64":
      add(
        "float64",
        "it uses float64, which Apple GPUs do not support",
        "use float32 inputs and np.float32 scalars, or enable CPU fallback",
      )

  device_linalg_rtcalls = (
    frozenset({"svd_tall_f32", "eigh_jacobi_f32"})
    if metal
    else frozenset({"svd_tall_f32", "svd_tall_f64", "eigh_jacobi_f32", "eigh_jacobi_f64"})
  )

  def check_expr(expr: Expr) -> None:
    for x in ir.walk_expr(expr):
      check_type(x.type)
      if isinstance(x, ir.Prim) and metal and x.op in _METAL_UNSUPPORTED_MATH:
        add(f"math:{x.op}", f"the math function '{x.op}' is not available in Metal")
      elif isinstance(x, ir.RtCall) and (
        (not x.pure and x.name not in device_linalg_rtcalls) or (metal and x.name == "rand_f64")
      ):
        add(f"rtcall:{x.name}", f"the runtime function '{x.name}' is not available on the GPU")

  def check_block(stmts, *, allow_stack_alloc: bool = False) -> None:
    for s in ir.walk_stmts(stmts):
      if isinstance(s, Alloc):
        stack_ok = (
          allow_stack_alloc and s.stack and isinstance(s.count, ir.Const) and 1 <= s.count.value <= _MAX_GPU_STACK_ALLOC
        )
        if not stack_ok:
          add("device_alloc", "it allocates temporary arrays inside a GPU parallel loop")
      elif isinstance(s, Incref):
        add("device_refcount", "it keeps references to temporary arrays inside a GPU parallel loop")
      elif isinstance(s, Release) or (isinstance(s, ReleaseScope) and s.scope.owned):
        add("device_alloc", "it releases temporary arrays inside a GPU parallel loop")
      elif isinstance(s, Assign) and isinstance(s.var.type, BufType):
        add("device_buf_select", "it selects between arrays at run time inside a GPU parallel loop")
      elif isinstance(s, ParLoop) and not (isinstance(s.nchunks, ir.Const) and s.nchunks.value == 1):
        add("nested_parloop", "it contains a nested parallel loop inside a GPU kernel")
      elif isinstance(s, Store) and s.atomic is not None:
        elt = s.buf.type.elt.name
        cuda_ok = not metal and (
          (s.atomic in ("add", "min", "max", "mul") and elt in CUDA_ATOMIC_ADD_TYPES)
          or (
            s.atomic in ("and", "or", "xor", "bitand", "bitor", "bitxor")
            and elt in ("int32", "uint32", "int64", "uint64")
          )
          or (
            s.atomic == "fold"
            and s.atomic_fold is not None
            and not s.atomic_fold.carries
            and elt in ("float32", "float64", "int32", "uint32", "int64", "uint64")
          )
        )
        if not cuda_ok:
          add(f"atomic:{s.atomic}", f"atomic {s.atomic} stores on {elt} are not supported in {label} kernels")
        if s.atomic_fold is not None:
          check_block(s.atomic_fold.combine)
          check_expr(s.atomic_fold.combined)
      for v in ir.stmt_defs(s):
        check_type(v.type)
      for e in ir.stmt_exprs(s):
        check_expr(e)

  free = DevicePlanner.free_vars(loop)
  for v in free:
    check_type(v.type)
  nbufs = sum(isinstance(v.type, BufType) for v in free)
  if metal and nbufs > _METAL_MAX_BUFFERS:
    add("buffer_limit", f"it uses {nbufs} arrays (Metal kernels are limited to {_METAL_MAX_BUFFERS})")

  def check_stage(stage: ir.TileStage) -> None:
    check_type(stage.buf.type)
    check_block(stage.body)
    check_expr(stage.value)

  # Specialized kernels execute the attached device plan. The lowered scalar
  # body can contain allocations solely for the corresponding host algorithm.
  mp = loop.monoidal_tile
  wp = loop.warp_reduce
  sp = loop.shared_tile
  if mp is not None:
    check_type(mp.elt)
    if metal and mp.kind in ("flash_monoid_bwd", "cce_bwd") and mp.elt.name != "float32":
      add("metal_atomic_dtype", "Metal monoidal backward atomics require float32")
    for stage in mp.stages.values():
      check_stage(stage)
    for e in (
      *mp.batch_shape,
      mp.m_dim,
      mp.n_dim,
      mp.k_dim,
      mp.d_dim,
      mp.score_scale,
      mp.mask_cond,
      mp.mask_index,
      mp.mask_fill,
      mp.tile_false_guard,
      mp.tile_true_guard,
      *mp.aux_exprs.values(),
    ):
      if e is not None:
        check_expr(e)
  elif loop.column_reduce is not None and not metal:
    cp = loop.column_reduce
    for e in (cp.columns, *cp.reduce.shape):
      check_expr(e)
    check_block(cp.before)
    check_block([cp.reduce])
    check_block(cp.after)
  elif loop.block_resident is not None and not metal:
    br = loop.block_resident
    check_expr(br.n_lanes)
    for bv, cnt, _z in br.allocs:
      check_type(bv.type)
      check_expr(cnt)
    check_block(br.body)
  elif loop.chained_scan is not None and not metal:
    cs = loop.chained_scan
    check_expr(cs.n)
    check_block(cs.body)
    check_block(cs.fold.combine)
    check_block(cs.emit)
    for e in (cs.fold.value, cs.fold.combined, cs.fold.init):
      if e is not None:
        check_expr(e)
    for cy in cs.fold.carries:
      for e in (cy.value, cy.combined, cy.init):
        if e is not None:
          check_expr(e)
  elif loop.block_reduce is not None and not metal:
    bred = loop.block_reduce
    for e in (*bred.shape, bred.total, bred.nblocks):
      check_expr(e)
    if bred.where is not None:
      check_expr(bred.where)
    check_block(bred.pre)
    check_block(bred.body)
    for f in bred.folds:
      check_block(f.combine)
      for e in (f.value, f.combined, f.init):
        if e is not None:
          check_expr(e)
      for cy in f.carries:
        for e in (cy.value, cy.combined, cy.init):
          if e is not None:
            check_expr(e)
  elif loop.block_filter is not None and not metal:
    bflt = loop.block_filter
    check_expr(bflt.n)
    check_block(bflt.body)
    check_expr(bflt.keep)
  elif loop.block_scatter is not None and not metal:
    bsc = loop.block_scatter
    for e in (*bsc.shape, bsc.total, bsc.nblocks, bsc.dest_size, bsc.target):
      check_expr(e)
    if bsc.where is not None:
      check_expr(bsc.where)
    check_block(bsc.body)
    for u, ident in zip(bsc.updates, bsc.identities, strict=True):
      check_expr(u.value)
      if u.target is not None:
        check_expr(u.target)
      check_expr(ident)
      if u.fold is not None:
        check_block(u.fold.combine)
        for e in (u.fold.value, u.fold.combined, u.fold.init):
          if e is not None:
            check_expr(e)
  elif wp is not None and wp.stages and not metal:
    for e in (*wp.shape, wp.k_dim):
      check_expr(e)
    for stage in wp.stages:
      check_block(stage.before)
      check_block([stage.reduce])
      check_block(stage.after)
    if wp.epilogue is not None:
      check_block([wp.epilogue])
  elif sp is not None:
    for e in (*sp.shape, *sp.reduce.shape):
      check_expr(e)
    for stage in sp.stages:
      check_stage(stage)
    for block in (sp.mixed_body, sp.before, sp.after, sp.pre_checks):
      check_block(block)
    for fold in sp.mixed_folds:
      check_block(fold.combine)
      for e in (fold.value, fold.combined, fold.init):
        if e is not None:
          check_expr(e)
      for carry in fold.carries:
        check_expr(carry.value)
        check_expr(carry.combined)
    if sp.row_fold is not None:
      check_block(sp.row_fold.rows.body)
  else:
    check_block(loop.body, allow_stack_alloc=True)
  return list(violations.values())


def check_target_hull(fn: Function, target: TargetProfile | None) -> list[TargetHullViolation]:
  """Inspect a lowered ``ir.Function`` and return any target semantic-hull violations.

  Runs right after lowering and before backend code generation so out-of-hull
  GPU constructs (e.g. ``float64`` or unsupported libm calls on Metal, heap
  allocations or host-only runtime calls inside a GPU ``ParLoop``) are detected
  deterministically at compile time.
  """
  if target is None or not getattr(target, "is_gpu", False):
    return []
  violations: list[TargetHullViolation] = []

  def walk(stmts: list[ir.Stmt]) -> None:
    for s in stmts:
      if isinstance(s, ParLoop):
        violations.extend(_check_parloop_hull(s, target))
      else:
        for blk in ir.sub_blocks(s):
          walk(blk)

  walk(fn.body)
  return violations


def verify_target_hull(
  fn: Function, target: TargetProfile | None, *, fallback: str | None = None
) -> list[TargetHullViolation]:
  """Verify that every lowered parallel loop in ``fn`` fits ``target``'s semantic hull.

  When ``fallback`` (defaulting to ``parakeet.config.device_fallback``) is
  ``"error"`` and any violation is found, raises :class:`BackendUnavailable`
  immediately before backend code generation.  Under ``"warn"`` or ``"silent"``,
  returns the violation list and leaves CPU fallback handling to the device
  planner.
  """
  violations = check_target_hull(fn, target)
  policy = config.device_fallback if fallback is None else fallback
  if violations and policy == "error":
    msg = "\n\n".join(v.format(fn.name) for v in violations)
    raise BackendUnavailable(msg)
  return violations


class LoweringLevel(IntEnum):
  """Five progressive lowering levels enforced by :func:`verify_level`.

  * ``VALUE_SSA`` (0): 5-op value-level SSA (``Map``, ``Reduce``, ``Recur``, ``Expand``, ``Scatter``).
  * ``ALGEBRAIC_SSA`` (1): Post-AD / algebraically simplified 5-op SSA (no AD boundary barriers).
  * ``BUFFERIZED_OPS`` (2): Bufferized ``Index*`` operator IR (explicit buffers & scopes, no ``ParLoop``).
  * ``SCHEDULED_OPS`` (3): Bufferized ``Index*`` IR with attached hardware :class:`~parakeet.syntax.ir.OpSchedule`.
  * ``LOWERED_LOOPS`` (4): Fully lowered loop IR (zero high-level ``Index*`` operators) + target semantic hull.
  """

  VALUE_SSA = 0
  ALGEBRAIC_SSA = 1
  BUFFERIZED_OPS = 2
  SCHEDULED_OPS = 3
  LOWERED_LOOPS = 4


def verify_level(
  fn,
  level: LoweringLevel | int,
  phase: str = "",
  *,
  target: TargetProfile | None = None,
  allow_legacy: bool = True,
  verify_subs: bool = True,
) -> None:
  """Verify that ``fn`` satisfies every structural invariant of progressive-lowering ``level``.

  Raises :class:`~parakeet.errors.InternalError` on any IR invariant violation (or
  :class:`~parakeet.errors.BackendUnavailable` at ``LOWERED_LOOPS`` if ``target``'s
  semantic hull is exceeded under ``device_fallback="error"``).
  """
  lvl = LoweringLevel(level)
  label = phase or f"level {int(lvl)} ({lvl.name})"

  if lvl in (LoweringLevel.VALUE_SSA, LoweringLevel.ALGEBRAIC_SSA):
    from ..ssa import ir as ssa
    from ..ssa.verify import verify_ssa

    if not isinstance(fn, ssa.Function):
      raise InternalError(
        f"IR verification failed ({label}): level {lvl.name} requires ssa.Function, got {type(fn).__name__}"
      )
    verify_ssa(fn, label, allow_legacy=allow_legacy)
    if lvl is LoweringLevel.ALGEBRAIC_SSA:
      for st in ssa.walk_ssa_stmts(fn.body):
        if isinstance(st, (ssa.StopGrad, ssa.Checkpoint, ssa.CustomAD)):
          raise InternalError(
            f"IR verification failed ({label}): residual AD barrier {type(st).__name__} in {fn.name} at level ALGEBRAIC_SSA"
          )
    return

  if not isinstance(fn, Function):
    raise InternalError(
      f"IR verification failed ({label}): level {lvl.name} requires ir.Function, got {type(fn).__name__}"
    )
  verify(fn, label, verify_subs=verify_subs)

  if lvl is LoweringLevel.BUFFERIZED_OPS:
    for st in ir.walk_stmts(fn.body):
      if isinstance(st, ParLoop):
        _fail(fn, label, "premature ParLoop present at level BUFFERIZED_OPS")
  elif lvl is LoweringLevel.SCHEDULED_OPS:
    verify_schedule(fn, label)
  elif lvl is LoweringLevel.LOWERED_LOOPS:
    for st in ir.walk_stmts(fn.body):
      if isinstance(st, ir.OPERATORS):
        _fail(fn, label, f"unlowered operator {type(st).__name__} present at level LOWERED_LOOPS")
    if target is not None:
      verify_target_hull(fn, target)


__all__ = [
  "LoweringLevel",
  "TargetHullViolation",
  "check_target_hull",
  "verify",
  "verify_level",
  "verify_schedule",
  "verify_target_hull",
]
