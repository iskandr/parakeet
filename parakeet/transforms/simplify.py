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


def _row_major_expr(indices: tuple[Expr, ...], shape: tuple[Expr, ...]) -> Expr:
  from ..syntax.ops import ZERO, iadd, imul

  if not indices:
    return ZERO
  acc: Expr = indices[0]
  for iv, dim in zip(indices[1:], shape[1:]):
    acc = iadd(imul(acc, dim), iv)
  return acc


def _buf_read_in_stmt(st: ir.Stmt, buf_uid: int) -> bool:
  """True iff ``buf_uid`` is read, aliased, refcounted, passed to a call, or atomically updated in ``st``."""
  for sub in ir.walk_stmts([st]):
    if isinstance(sub, ir.Store):
      if sub.buf.uid == buf_uid and (sub.atomic is not None or sub.atomic_fold is not None):
        return True
      for e in (sub.index, sub.value):
        for x in ir.walk_expr(e):
          if isinstance(x, Var) and x.uid == buf_uid:
            return True
    elif isinstance(sub, ir.IndexScatter):
      for u in sub.updates:
        if u.buf.uid == buf_uid:
          return True
      for e in ir.stmt_exprs(sub):
        for x in ir.walk_expr(e):
          if isinstance(x, Var) and x.uid == buf_uid:
            return True
    elif isinstance(sub, (ir.Incref, ir.Release, ir.CallSub)):
      for e in ir.stmt_exprs(sub):
        for x in ir.walk_expr(e):
          if isinstance(x, Var) and x.uid == buf_uid:
            return True
    elif isinstance(sub, ir.IndexTile):
      for stg in sub.stages:
        if stg.buf.uid == buf_uid:
          return True
        for e in (stg.value, *stg.shape):
          for x in ir.walk_expr(e):
            if isinstance(x, Var) and x.uid == buf_uid:
              return True
      if sub.monoidal_tile is not None:
        mp = sub.monoidal_tile
        for stg in mp.stages.values():
          if stg.buf.uid == buf_uid:
            return True
          for e in (stg.value, *stg.shape):
            for x in ir.walk_expr(e):
              if isinstance(x, Var) and x.uid == buf_uid:
                return True
        if mp.mask_buf is not None and mp.mask_buf.uid == buf_uid:
          return True
        for ex in mp.aux_exprs.values():
          for x in ir.walk_expr(ex):
            if isinstance(x, Var) and x.uid == buf_uid:
              return True
    else:
      for e in ir.stmt_exprs(sub):
        for x in ir.walk_expr(e):
          if isinstance(x, Var) and x.uid == buf_uid:
            return True
  return False


def _stmt_mentions_buf(st: ir.Stmt, buf_uid: int) -> bool:
  for sub in ir.walk_stmts([st]):
    if isinstance(sub, ir.Store) and sub.buf.uid == buf_uid:
      return True
    if isinstance(sub, ir.Alloc) and sub.var.uid == buf_uid:
      return True
    if isinstance(sub, ir.Release) and sub.var.uid == buf_uid:
      return True
    if isinstance(sub, ir.IndexScatter) and any(u.buf.uid == buf_uid for u in sub.updates):
      return True
    if isinstance(sub, ir.IndexTile) and sub.monoidal_tile is not None:
      if any(v.uid == buf_uid for v in sub.monoidal_tile.out_bufs.values()):
        return True
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, Var) and x.uid == buf_uid:
          return True
  return False


def _is_total_overwrite_map(m: IndexMap, buf_uid: int, count: Expr, facts) -> bool:
  """True iff ``m`` unconditionally writes every element ``0..count-1`` of ``buf_uid`` without reading it."""
  from ..syntax.ops import iprod

  if (
    m.ordered
    or not m.shape
    or (m.column_reduce is not None and m.column_reduce.partitions > 1)
    or _buf_read_in_stmt(m, buf_uid)
  ):
    return False
  if not facts.same_expr(iprod(m.shape), count):
    return False
  loc = facts.fork()
  loc.activate_nonempty(m.shape)
  expected_idx = _row_major_expr(m.index, m.shape)
  for t in m.body:
    if isinstance(t, (ir.Comment, ir.ReleaseScope)):
      continue
    if isinstance(t, ir.Assign):
      loc.record_stmt(t)
      continue
    if isinstance(t, ir.IndexReduce):
      continue
    if isinstance(t, ir.Store):
      if t.buf.uid == buf_uid and t.atomic is None and t.atomic_fold is None and loc.same_expr(t.index, expected_idx):
        return True
      continue
    # Any Check, If, loop, or other control flow may skip or abort before storing
    return False
  return False


def _is_total_overwrite_tile(t: ir.IndexTile, buf_uid: int, count: Expr, facts) -> bool:
  """True iff ``IndexTile`` ``t`` unconditionally overwrites ``0..count-1`` of ``buf_uid`` without reading it."""
  from ..syntax.ops import iadd, iprod

  if t.level != "cache" or not t.shape or _buf_read_in_stmt(t, buf_uid):
    return False
  if t.monoidal_tile is not None:
    mp = t.monoidal_tile
    matched_keys = [k for k, bv in mp.out_bufs.items() if bv.uid == buf_uid]
    if len(matched_keys) != 1:
      return False
    k = matched_keys[0]
    acc_flag = mp.aux_exprs.get(f"{k}_out_accum")
    if acc_flag is not None and not (isinstance(acc_flag, ir.Const) and acc_flag.value == 0):
      return False
    # Check total element count matches allocation size for standard monoidal outputs
    if k in ("out", "o") and mp.d_dim is not None:
      exp_cnt = iprod((*mp.batch_shape, mp.m_dim, mp.d_dim))
    elif k in ("out", "lse", "m", "l", "argmax", "argmin"):
      exp_cnt = iprod((*mp.batch_shape, mp.m_dim))
    elif k in ("dk", "dv") and mp.d_dim is not None:
      # Note: ``dq`` in flash_monoid_bwd accumulates across KV tiles via atomicAdd
      # even when ``dq_out_accum == 0``, so its zero-initialization must be preserved.
      exp_cnt = iprod((*mp.batch_shape, mp.n_dim, mp.d_dim))
    else:
      return False
    return facts.same_expr(exp_cnt, count)

  # Standard nested cache -> register -> IndexMap contraction tile
  if not facts.same_expr(iprod(t.shape), count):
    return False
  regs = [s for s in t.body if isinstance(s, ir.IndexTile) and s.level == "register"]
  if len(regs) != 1:
    return False
  reg = regs[0]
  maps = [s for s in reg.body if isinstance(s, IndexMap)]
  if len(maps) != 1:
    return False
  em = maps[0]
  if len(em.index) != len(t.shape):
    return False
  full_coords = tuple(iadd(iadd(co, ro), u) for co, ro, u in zip(t.origin, reg.origin, em.index))
  expected_idx = _row_major_expr(full_coords, t.shape)
  loc = facts.fork()
  loc.activate_nonempty(t.shape)
  for sub in em.body:
    if isinstance(sub, (ir.Comment, ir.ReleaseScope, ir.IndexReduce)):
      continue
    if isinstance(sub, ir.Assign):
      loc.record_stmt(sub)
      continue
    if isinstance(sub, ir.Store):
      if (
        sub.buf.uid == buf_uid
        and sub.atomic is None
        and sub.atomic_fold is None
        and loc.same_expr(sub.index, expected_idx)
      ):
        return True
      continue
    return False
  return False


def _elide_dead_zero_in_block(block: list[ir.Stmt], facts) -> int:
  from ..syntax.ops import ONE, ZERO

  loc = facts.fork()
  elided = 0
  for i, s in enumerate(block):
    loc.record_stmt(s)
    for b in ir.sub_blocks(s):
      elided += _elide_dead_zero_in_block(b, loc)
    if not (isinstance(s, ir.Alloc) and s.zero):
      continue
    buf_uid = s.var.uid
    count = s.count
    scan_facts = loc.fork()
    for nxt in block[i + 1 :]:
      if not _stmt_mentions_buf(nxt, buf_uid):
        scan_facts.record_stmt(nxt)
        continue
      # First statement referencing buf_uid: elide zero-init iff guaranteed total non-reading overwrite!
      if isinstance(nxt, IndexMap) and _is_total_overwrite_map(nxt, buf_uid, count, scan_facts):
        s.zero = False
        elided += 1
      elif isinstance(nxt, ir.IndexTile) and _is_total_overwrite_tile(nxt, buf_uid, count, scan_facts):
        s.zero = False
        elided += 1
      elif (
        isinstance(nxt, ir.Store)
        and nxt.buf.uid == buf_uid
        and nxt.atomic is None
        and nxt.atomic_fold is None
        and scan_facts.same_expr(count, ONE)
        and scan_facts.same_expr(nxt.index, ZERO)
        and not _buf_read_in_stmt(nxt, buf_uid)
      ):
        s.zero = False
        elided += 1
      break
  return elided


def elide_dead_zero_allocs(fn: ir.Function) -> int:
  """Set ``Alloc.zero = False`` whenever a freshly zero-allocated buffer is guaranteed to be
  totally overwritten on every element ``[0, count)`` before any read, alias, or atomic update.

  Eliminates redundant ``calloc`` / ``cudaMemsetAsync`` traffic across ``fn`` and all outlined
  subfunctions (e.g. AD gradient outputs overwritten by promoted bijective maps, GEMMs, or
  non-accumulating FlashAttention backward tiles)."""
  from .analysis import IndexFacts

  total = _elide_dead_zero_in_block(fn.body, IndexFacts.from_function(fn))
  for sf in getattr(fn, "subfunctions", ()) or ():
    total += _elide_dead_zero_in_block(sf.body, IndexFacts.from_function(sf))
  return total


__all__ = [
  "buffer_liveness",
  "dead_code",
  "drop_buffers",
  "elide_dead_zero_allocs",
  "has_effects",
  "pure_writes_only",
  "read_vars",
  "sweep",
]
