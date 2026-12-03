"""Simplification at the operator level.

The C compiler removes dead scalar code well enough, but it will not remove
a parallel loop whose result nobody reads: by the time it sees one, the loop
is a call through a function pointer.  So dead operators are removed here,
where they are still statements with visible results:

*dead folds*
    a fold of an ``IndexReduce`` whose result is never read is dropped; a
    reduction left without folds is dropped whole.
*dead maps, scans, filters and allocations*
    a pure ``IndexMap`` or ``IndexScan`` that only writes to freshly allocated
    buffers nobody reads (or returns), an ``IndexFilter`` whose output and
    count are never read, and allocations left with neither readers nor
    writers are all removed.

Anything that could raise (a fold without an ``init``, a ``Check``, a write
to an input array, an impure runtime call) is kept.
"""

from __future__ import annotations

from ..syntax import ir
from ..syntax.ir import (
  Expr,
  IndexExpand,
  IndexFilter,
  IndexMap,
  IndexReduce,
  IndexScan,
  IndexScatter,
  IndexWavefront,
  Var,
)

EFFECTS = (
  ir.Store,
  ir.Check,
  ir.Alloc,
  ir.Incref,
  ir.Release,
  ir.IndexMap,
  ir.IndexFilter,
  ir.IndexExpand,
  ir.IndexScan,
  ir.IndexWavefront,
  ir.IndexScatter,
  ir.ParLoop,
  ir.While,
)
NON_STORE_EFFECTS = tuple(t for t in EFFECTS if t is not ir.Store)


def _note_exprs(e, out: set[int]) -> None:
  if isinstance(e, Expr):
    out.update(x.uid for x in ir.walk_expr(e) if isinstance(x, Var))
  elif isinstance(e, (tuple, list)):
    for x in e:
      _note_exprs(x, out)


def live_vars(fn: ir.Function, *, keep_folds: bool = False) -> set[int]:
  """Backward mark-and-sweep scalar & buffer liveness from observable roots.

  Unlike a one-pass syntactic read scan, backward propagation from observable roots
  (results, stores, checks, control conditions, loop bounds, impure calls, and
  unseeded/effectful folds) eliminates dead loop-carried copy cycles such as
  unused Python ``for`` loop variables threaded through enclosing loops."""
  roots: set[int] = set()
  for r in fn.results:
    if isinstance(r, Expr):
      _note_exprs(r, roots)
    else:
      for name in getattr(type(r), "__dataclass_fields__", ()):
        _note_exprs(getattr(r, name), roots)

  assign_deps: dict[int, set[int]] = {}
  fold_groups: list[tuple[set[int], set[int]]] = []

  for s in ir.walk_stmts(fn.body):
    if isinstance(s, ir.Assign):
      rhs_vars: set[int] = set()
      _note_exprs(s.value, rhs_vars)
      if isinstance(s.var.type, ir.BufType) or any(
        isinstance(x, ir.RtCall) and not x.pure for x in ir.walk_expr(s.value)
      ):
        roots.add(s.var.uid)
        roots.update(rhs_vars)
      else:
        assign_deps.setdefault(s.var.uid, set()).update(rhs_vars)
    elif isinstance(s, IndexReduce):
      for e in (*s.shape, *(() if s.where is None else (s.where,))):
        _note_exprs(e, roots)
      for f in s.folds:
        outs = {f.result.uid, *(c.result.uid for c in f.carries)}
        deps: set[int] = set()
        _note_exprs(f.value, deps)
        if f.init is not None:
          _note_exprs(f.init, deps)
        _note_exprs(f.combined, deps)
        for st in ir.walk_stmts(f.combine):
          _note_exprs(ir.stmt_exprs(st), deps)
        for c in f.carries:
          _note_exprs(c.value, deps)
          if c.init is not None:
            _note_exprs(c.init, deps)
          _note_exprs(c.combined, deps)
        if keep_folds or f.init is None or has_effects(f.combine):
          roots.update(outs)
          roots.update(deps)
        else:
          fold_groups.append((outs, deps))
    else:
      _note_exprs(ir.stmt_exprs(s), roots)

  live = set(roots)
  worklist = list(roots)
  while worklist:
    uid = worklist.pop()
    for dep in assign_deps.get(uid, ()):
      if dep not in live:
        live.add(dep)
        worklist.append(dep)
    if fold_groups:
      for outs, deps in fold_groups:
        if uid in outs:
          for dep in deps:
            if dep not in live:
              live.add(dep)
              worklist.append(dep)
  return live


def read_vars(fn: ir.Function) -> set[int]:
  """Every variable live from observable roots of ``fn``."""
  return live_vars(fn)


def buffer_liveness(fn: ir.Function) -> tuple[set[int], set[int], set[int]]:
  """Return ``(local_allocs, read_bufs, stored_bufs)`` across ``fn``.

  ``read_bufs`` collects every buffer variable that is loaded, returned,
  reference-counted, assigned to another variable, or passed to a runtime call
  — i.e. anything other than being allocated, stored into, or released."""
  allocs: set[int] = set()
  read_bufs: set[int] = set()
  stored_bufs: set[int] = set()
  for s in ir.walk_stmts(fn.body):
    if isinstance(s, ir.Alloc):
      allocs.add(s.var.uid)
    elif isinstance(s, ir.Store):
      stored_bufs.add(s.buf.uid)
      _note_exprs(s.index, read_bufs)
      _note_exprs(s.value, read_bufs)
    elif isinstance(s, IndexScatter):
      stored_bufs.update(u.buf.uid for u in s.updates)
      for e in (
        *s.shape,
        s.dest_size,
        s.target,
        *(u.value for u in s.updates),
        *(() if s.where is None else (s.where,)),
      ):
        _note_exprs(e, read_bufs)
    else:
      _note_exprs(ir.stmt_exprs(s), read_bufs)
  for r in fn.results:
    if isinstance(r, Expr):
      _note_exprs(r, read_bufs)
    else:
      for name in getattr(type(r), "__dataclass_fields__", ()):
        _note_exprs(getattr(r, name), read_bufs)
  return allocs, read_bufs, stored_bufs


def has_effects(block: list) -> bool:
  """True if ``block`` performs any observable effect (stores, checks,
  allocations, nested operators/loops, or impure runtime calls)."""
  return any(
    isinstance(s, EFFECTS)
    or (isinstance(s, ir.Assign) and any(isinstance(x, ir.RtCall) and not x.pure for x in ir.walk_expr(s.value)))
    for s in ir.walk_stmts(block)
  )


def pure_writes_only(block: list, dead_bufs: set[int]) -> bool:
  """True if ``block`` has no observable effects other than stores into ``dead_bufs``."""
  for s in ir.walk_stmts(block):
    if isinstance(s, ir.Store):
      if s.buf.uid not in dead_bufs:
        return False
    elif isinstance(s, NON_STORE_EFFECTS):
      return False
    elif isinstance(s, IndexReduce):
      if any(f.init is None or has_effects(f.combine) for f in s.folds):
        return False
    elif isinstance(s, ir.Assign):
      if any(isinstance(x, ir.RtCall) and not x.pure for x in ir.walk_expr(s.value)):
        return False
  return True


def drop_buffers(
  fn: ir.Function, gone: set[int], drop_allocs: bool = False, removed: list[ir.Stmt] | None = None
) -> None:
  """Drop scope ownership, explicit releases (and optionally allocations) for
  eliminated temporary buffers."""
  if not gone:
    return
  fn.scope.owned[:] = [v for v in fn.scope.owned if v.uid not in gone]
  for s in ir.walk_stmts(fn.body):
    for attr in ("scope", "count_scope", "emit_scope"):
      sc = getattr(s, attr, None)
      if sc is not None:
        sc.owned[:] = [v for v in sc.owned if v.uid not in gone]

  def drop_stmts(block: list) -> None:
    kept: list = []
    for s in block:
      if (isinstance(s, ir.Release) and s.var.uid in gone) or (
        drop_allocs and isinstance(s, ir.Alloc) and s.var.uid in gone
      ):
        if removed is not None:
          removed.append(s)
        continue
      kept.append(s)
    block[:] = kept
    for s in block:
      for b in ir.sub_blocks(s):
        drop_stmts(b)

  drop_stmts(fn.body)


def sweep(
  block: list,
  live: set[int],
  dead_bufs: set[int],
  stored_bufs: set[int],
  gone: set[int],
  *,
  removed: list[ir.Stmt] | None = None,
  modified: list[ir.Stmt] | None = None,
) -> tuple[list, bool]:
  """Remove dead operators and unused allocations from ``block`` in one pass."""
  out: list = []
  changed = False
  for s in block:
    for b in ir.sub_blocks(s):
      b[:], inner = sweep(b, live, dead_bufs, stored_bufs, gone, removed=removed, modified=modified)
      changed |= inner
    if isinstance(s, IndexReduce):
      keep = [
        f
        for f in s.folds
        if f.result.uid in live
        or any(c.result.uid in live for c in f.carries)
        or f.init is None
        or has_effects(f.combine)
      ]
      if not keep and not has_effects(s.body) and not has_effects(s.pre):
        if removed is not None:
          removed.append(s)
        changed = True
        continue
      if keep and len(keep) < len(s.folds):
        if removed is not None:
          keep_ids = {id(f) for f in keep}
          for f in s.folds:
            if id(f) not in keep_ids:
              removed.extend(f.combine)
        if modified is not None:
          modified.append(s)
        s.folds[:] = keep
        changed = True
    elif isinstance(s, IndexMap):
      if not s.scope.owned and pure_writes_only(s.body, dead_bufs):
        if removed is not None:
          removed.append(s)
        changed = True
        continue
    elif isinstance(s, IndexFilter):
      if s.out.uid not in live and s.count.uid not in live and not has_effects(s.body):
        gone.add(s.out.uid)
        if removed is not None:
          removed.append(s)
        changed = True
        continue
    elif isinstance(s, IndexExpand):
      live_vals = [(buf, val) for buf, val in s.values if buf.uid in live]
      dead_val_bufs = [buf for buf, _ in s.values if buf.uid not in live]
      if (
        not s.count_scope.owned
        and not s.emit_scope.owned
        and s.offsets.uid not in live
        and s.total.uid not in live
        and not live_vals
        and not has_effects(s.count_body)
        and not has_effects(s.emit_body)
      ):
        gone.add(s.offsets.uid)
        for buf, _ in s.values:
          gone.add(buf.uid)
        if removed is not None:
          removed.append(s)
        changed = True
        continue
      if dead_val_bufs and not s.emit_scope.owned and not has_effects(s.emit_body):
        for buf in dead_val_bufs:
          gone.add(buf.uid)
        s.values[:] = live_vals
        if not s.values:
          if removed is not None:
            removed.extend(s.emit_body)
          s.emit_body[:] = []
        if modified is not None:
          modified.append(s)
        changed = True
    elif isinstance(s, IndexWavefront):
      outs = [v.uid for v in s.results]
      if s.track_max:
        outs += [v.uid for v in (s.max_val, s.best_i, s.best_j) if v is not None]
      if not s.scope.owned and not any(u in live for u in outs) and not has_effects(s.body):
        if removed is not None:
          removed.append(s)
        changed = True
        continue
    elif isinstance(s, IndexScan):
      if (
        not s.scope.owned
        and not has_effects(s.body)
        and not has_effects(s.fold.combine)
        and pure_writes_only(s.emit, dead_bufs)
      ):
        if removed is not None:
          removed.append(s)
        changed = True
        continue
    elif isinstance(s, IndexScatter):
      if not s.scope.owned and all(u.buf.uid in dead_bufs for u in s.updates) and pure_writes_only(s.body, dead_bufs):
        if removed is not None:
          removed.append(s)
        changed = True
        continue
    elif isinstance(s, ir.Assign):
      if (
        not isinstance(s.var.type, ir.BufType)
        and s.var.uid not in live
        and not any(isinstance(x, ir.RtCall) and not x.pure for x in ir.walk_expr(s.value))
      ):
        if removed is not None:
          removed.append(s)
        changed = True
        continue
    elif isinstance(s, ir.Alloc):
      if s.var.uid in dead_bufs and s.var.uid not in stored_bufs:
        gone.add(s.var.uid)
        if removed is not None:
          removed.append(s)
        changed = True
        continue
    out.append(s)
  return out, changed


def dead_code(fn: ir.Function, options, ctx=None) -> None:
  """Remove dead operators and allocations nobody reads."""
  gone: set[int] = set()
  for _ in range(8):  # removing one dead operator can make its producers dead too
    live = ctx.def_use.live_vars() if ctx is not None else read_vars(fn)
    allocs, read_bufs, stored_bufs = buffer_liveness(fn)
    dead_bufs = allocs - read_bufs
    removed_stmts: list[ir.Stmt] = []
    modified_stmts: list[ir.Stmt] = []
    fn.body[:], changed = sweep(
      fn.body,
      live,
      dead_bufs,
      stored_bufs,
      gone,
      removed=removed_stmts if ctx is not None else None,
      modified=modified_stmts if ctx is not None else None,
    )
    had_gone = bool(gone)
    if gone:
      drop_buffers(fn, gone, removed=removed_stmts if ctx is not None else None)
      gone.clear()
    if (changed or had_gone) and ctx is not None:
      if removed_stmts or modified_stmts:
        ctx.notify_block_changed(removed=removed_stmts, modified=modified_stmts)
      else:
        ctx.notify_block_changed()
    if not changed:
      break


__all__ = ["buffer_liveness", "dead_code", "drop_buffers", "has_effects", "pure_writes_only", "read_vars", "sweep"]
