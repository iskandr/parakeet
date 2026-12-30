"""Homogeneous repeated-block outlining for deep models.

Deep models (L-layer Transformers, ResNets, stacked RNNs/MLPs) elaborate to L
structurally identical contiguous sequences of top-level statements in forward
and L structurally identical sequences in reverse-mode VJP.  Outlining each
equivalence class into a single sub-function lets middle-end passes, lowering,
C compilation, and GPU kernel generation scale O(1) in model depth L rather
than O(L) (or superlinearly in the native compiler).
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from ..ndtypes import BufType
from ..syntax import clone, ir
from .analysis import IndexFacts, is_pure_expr


@dataclass(frozen=True, slots=True)
class OutlineSummary:
  """Pre-lowering interprocedural summary of an outlined sub-function.

  Captured immediately when ``outline_repeated_blocks`` builds ``sub_fn`` (before
  middle-end passes lower ``sub_fn.body``) so ``IndexFacts`` and ``BufferInfo``
  in the caller preserve scalar definitions, checked shape equalities, and
  read-only buffer param facts across ``CallSub`` boundaries.
  """

  out_exprs: tuple[ir.Expr | None, ...]
  check_conds: tuple[ir.Expr, ...]
  written_param_indices: frozenset[int]
  escaped_param_indices: frozenset[int]
  passthru_outs: dict[int, int]


class _UnsupportedSlice(Exception):
  pass


def _coarse_tag(s: ir.Stmt) -> tuple:
  """Fast structural fingerprint for a single top-level statement."""
  if isinstance(s, ir.IndexMap):
    has_red = any(isinstance(t, ir.IndexReduce) for t in s.body)
    has_scan = any(isinstance(t, ir.IndexScan) for t in s.body)
    return ("IndexMap", len(s.shape), s.ordered, s.parallel, len(s.body), has_red, has_scan)
  if isinstance(s, ir.IndexTile):
    mp_kind = None if s.monoidal_tile is None else s.monoidal_tile.kind
    return ("IndexTile", len(s.shape), s.level, s.parallel, mp_kind, s.shared_tile is not None)
  if isinstance(s, ir.IndexReduce):
    return ("IndexReduce", len(s.shape), len(s.folds), tuple(f.op for f in s.folds), s.where is not None)
  if isinstance(s, ir.IndexScan):
    return ("IndexScan", s.fold.op, len(s.fold.carries))
  if isinstance(s, ir.IndexFilter):
    return ("IndexFilter", len(s.body))
  if isinstance(s, ir.IndexExpand):
    return ("IndexExpand", len(s.values))
  if isinstance(s, ir.IndexScatter):
    return ("IndexScatter", len(s.shape), tuple(u.op for u in s.updates))
  if isinstance(s, ir.IndexWavefront):
    return ("IndexWavefront", len(s.shape), len(s.offsets))
  if isinstance(s, ir.Alloc):
    return ("Alloc", s.var.type.elt.name, s.zero, s.stack)
  if isinstance(s, ir.Assign):
    v = s.value
    if isinstance(v, ir.Prim):
      return ("AssignPrim", s.var.type, v.op, len(v.args))
    if isinstance(v, ir.RtCall):
      return ("AssignRt", s.var.type, v.name, len(v.args))
    if isinstance(v, ir.Const):
      return ("AssignConst", s.var.type)
    return ("Assign", s.var.type, type(v).__name__)
  if isinstance(s, ir.Store):
    return ("Store", s.buf.type.elt.name, s.atomic)
  if isinstance(s, ir.Check):
    return ("Check", s.err.exc, s.err.fmt, len(s.args), tuple((c.exc, c.fmt, c.loc) for c in s.err.children))
  if isinstance(s, ir.ForRange):
    return ("ForRange", len(s.body), s.simd)
  if isinstance(s, ir.If):
    return ("If", len(s.then), len(s.orelse))
  if isinstance(s, ir.CallSub):
    return ("CallSub", s.sub_idx)
  return (type(s).__name__,)


def _is_heavy(s: ir.Stmt) -> bool:
  return isinstance(
    s,
    (
      ir.IndexMap,
      ir.IndexTile,
      ir.IndexReduce,
      ir.IndexScan,
      ir.IndexFilter,
      ir.IndexExpand,
      ir.IndexScatter,
      ir.IndexWavefront,
      ir.ForRange,
    ),
  )


def _slice_safe(stmts: list[ir.Stmt]) -> bool:
  """True if ``stmts`` has no top-level control-flow escapes or external refcount ops."""
  local_allocs: set[int] = set()
  for s in stmts:
    if isinstance(s, (ir.Break, ir.Continue, ir.CallSub, ir.Incref, ir.ReleaseScope)):
      return False
    if isinstance(s, ir.Alloc):
      local_allocs.add(s.var.uid)
    elif isinstance(s, ir.IndexFilter):
      local_allocs.add(s.out.uid)
    elif isinstance(s, ir.IndexExpand):
      local_allocs.add(s.offsets.uid)
      for b, _ in s.values:
        local_allocs.add(b.uid)
    elif isinstance(s, ir.Release) and s.var.uid not in local_allocs:
      return False
  # Also disallow Incref/Release of external buffers inside nested blocks
  for sub in ir.walk_stmts(stmts):
    if isinstance(sub, ir.Incref):
      return False
    if isinstance(sub, ir.Release) and sub.var.uid not in local_allocs:
      return False
  return True


_LEAF_STMT_TYPES = (
  ir.Assign,
  ir.Store,
  ir.Alloc,
  ir.Check,
  ir.ReleaseScope,
  ir.Comment,
  ir.Incref,
  ir.Release,
  ir.CallSub,
  ir.Break,
  ir.Continue,
)


def _mark_expr_vars(e: ir.Expr, idx: int, last_use: dict[int, int], last_non_incref: dict[int, int] | None) -> None:
  t = type(e)
  if t is ir.Var:
    u = e.uid  # type: ignore[union-attr]
    last_use[u] = idx
    if last_non_incref is not None:
      last_non_incref[u] = idx
    return
  if t is ir.Const or t is ir.Null:
    return
  stack = [e]
  pop = stack.pop
  append = stack.append
  extend = stack.extend
  while stack:
    cur = pop()
    tc = type(cur)
    if tc is ir.Var:
      u = cur.uid  # type: ignore[union-attr]
      last_use[u] = idx
      if last_non_incref is not None:
        last_non_incref[u] = idx
    elif tc is ir.Prim or tc is ir.RtCall:
      extend(cur.args)  # type: ignore[union-attr]
    elif tc is ir.Load:
      append(cur.buf)  # type: ignore[union-attr]
      append(cur.index)  # type: ignore[union-attr]
    elif tc is ir.Cast:
      append(cur.arg)  # type: ignore[union-attr]
    elif tc is not ir.Const and tc is not ir.Null:
      ch = ir.children(cur)
      if ch:
        extend(ch)


def _compute_liveness(fn: ir.Function) -> tuple[dict[int, int], dict[int, int], dict[int, int]]:
  """Single O(N) pass returning ``(last_use, last_non_incref_use, first_def)``."""
  last_use: dict[int, int] = {}
  last_non_incref: dict[int, int] = {}
  first_def: dict[int, int] = {}
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      for v in (p.buf, p.offset, *p.shape, *(p.strides or ())):
        first_def.setdefault(v.uid, -1)
    elif isinstance(p, ir.Var):
      first_def.setdefault(p.uid, -1)

  for idx, top_stmt in enumerate(fn.body):
    ts = type(top_stmt)
    if ts is ir.Incref:
      u = top_stmt.buf.uid  # type: ignore[union-attr]
      last_use[u] = idx
      continue
    if ts is ir.Release:
      u = top_stmt.var.uid  # type: ignore[union-attr]
      last_use[u] = idx
      last_non_incref[u] = idx
      first_def.setdefault(u, idx)
      continue
    if ts is ir.Assign:
      first_def.setdefault(top_stmt.var.uid, idx)  # type: ignore[union-attr]
      _mark_expr_vars(top_stmt.value, idx, last_use, last_non_incref)  # type: ignore[union-attr]
      continue
    if ts is ir.Store:
      _mark_expr_vars(top_stmt.buf, idx, last_use, last_non_incref)  # type: ignore[union-attr]
      _mark_expr_vars(top_stmt.index, idx, last_use, last_non_incref)  # type: ignore[union-attr]
      _mark_expr_vars(top_stmt.value, idx, last_use, last_non_incref)  # type: ignore[union-attr]
      continue
    if ts is ir.Alloc:
      first_def.setdefault(top_stmt.var.uid, idx)  # type: ignore[union-attr]
      _mark_expr_vars(top_stmt.count, idx, last_use, last_non_incref)  # type: ignore[union-attr]
      continue
    if ts is ir.CallSub:
      for v in top_stmt.outs:  # type: ignore[union-attr]
        first_def.setdefault(v.uid, idx)
      for a in top_stmt.args:  # type: ignore[union-attr]
        _mark_expr_vars(a, idx, last_use, last_non_incref)
      continue
    if ts is ir.Check:
      _mark_expr_vars(top_stmt.cond, idx, last_use, last_non_incref)  # type: ignore[union-attr]
      for a in top_stmt.args:  # type: ignore[union-attr]
        _mark_expr_vars(a, idx, last_use, last_non_incref)
      continue
    if ts is ir.ReleaseScope or ts is ir.Comment or ts is ir.Break or ts is ir.Continue:
      continue

    for s in ir.walk_stmts([top_stmt]):
      for v in ir.stmt_defs(s):
        first_def.setdefault(v.uid, idx)
      if type(s) is ir.Release:
        u = s.var.uid  # type: ignore[union-attr]
        last_use[u] = idx
        last_non_incref[u] = idx
      for e in ir.stmt_exprs(s):
        _mark_expr_vars(e, idx, last_use, last_non_incref)

  n = len(fn.body)
  for r in fn.results:
    if isinstance(r, ir.Expr):
      _mark_expr_vars(r, n, last_use, None)
    elif isinstance(r, ir.ArrayResult):
      for e in (r.buf, r.offset, *r.shape, *r.strides):
        _mark_expr_vars(e, n, last_use, None)
  return last_use, last_non_incref, first_def


def _compute_last_uses(fn: ir.Function) -> tuple[dict[int, int], dict[int, int]]:
  """Single O(N) pass returning ``(last_use, last_non_incref_use)``."""
  lu, lni, _ = _compute_liveness(fn)
  return lu, lni


def _compute_last_use(fn: ir.Function) -> dict[int, int]:
  """Single O(N) pass mapping each variable uid to the largest top-level statement index that reads it."""
  return _compute_liveness(fn)[0]


def _compute_first_def(fn: ir.Function) -> dict[int, int]:
  """Single O(N) pass mapping each variable uid to its first defining statement index (-1 for params)."""
  return _compute_liveness(fn)[2]


def _slice_live_io(
  fn: ir.Function,
  start: int,
  end: int,
  fn_owned: set[int],
  last_use: dict[int, int] | None = None,
  first_def: dict[int, int] | None = None,
) -> tuple[list[ir.Var], list[ir.Var], set[int], dict[int, ir.Var]] | None:
  """Compute ``(escaping_vars, local_owned_vars, defined_uids, var_by_uid)`` for ``fn.body[start:end]`` in O(slice_len)."""
  stmts = fn.body[start:end]
  if not _slice_safe(stmts):
    return None
  if last_use is None:
    last_use = _compute_last_use(fn)
  if first_def is None:
    first_def = _compute_first_def(fn)

  # Collect every variable defined anywhere in the slice
  defined_order: list[ir.Var] = []
  defined_by_uid: dict[int, ir.Var] = {}
  buf_aliases: dict[int, set[int]] = defaultdict(set)  # dst_uid -> src_uids
  for s in ir.walk_stmts(stmts):
    for v in ir.stmt_defs(s):
      if v.uid not in defined_by_uid:
        defined_by_uid[v.uid] = v
        defined_order.append(v)
    if isinstance(s, ir.Assign) and isinstance(s.var.type, BufType) and isinstance(s.value, ir.Var):
      buf_aliases[s.var.uid].add(s.value.uid)

  # Reject non-SSA slices that reassign a variable already defined before ``start`` (or in fn.params).
  # Treating such a variable as a local would leave reads before the reassignment uninitialized.
  if any(first_def.get(u, start) < start for u in defined_by_uid):
    return None

  # Top-level defined variables (only these can be live-out after the slice)
  top_defs: list[ir.Var] = []
  top_def_uids: set[int] = set()
  for s in stmts:
    for v in ir.stmt_defs(s):
      if v.uid not in top_def_uids:
        top_def_uids.add(v.uid)
        top_defs.append(v)
    # Assignments inside top-level If/ForRange/While also live in function scope in Python IR
    if isinstance(s, (ir.If, ir.ForRange, ir.While)):
      for sub in ir.walk_stmts([s]):
        if isinstance(sub, (ir.Assign, ir.Alloc)):
          if sub.var.uid not in top_def_uids:
            top_def_uids.add(sub.var.uid)
            top_defs.append(sub.var)

  # O(slice_len) live-out query using precomputed last_use table
  # Reject if any variable defined strictly inside a nested operator is read after ``end``
  if any(u not in top_def_uids and last_use.get(u, -1) >= end for u in defined_by_uid):
    return None

  # Transitive closure over BufType aliases: if an alias escapes, its source buffer must not be freed inside sub!
  escaping_uids: set[int] = set()
  work = [v.uid for v in top_defs if last_use.get(v.uid, -1) >= end]
  while work:
    u = work.pop()
    if u in escaping_uids:
      continue
    escaping_uids.add(u)
    for src_u in buf_aliases.get(u, ()):
      if src_u in top_def_uids and src_u not in escaping_uids:
        work.append(src_u)

  escaping = [v for v in top_defs if v.uid in escaping_uids]
  # Owned buffers created anywhere inside the slice that do NOT escape move to sub_fn.scope.owned
  local_owned = [v for v in defined_by_uid.values() if v.uid in fn_owned and v.uid not in escaping_uids]
  return escaping, local_owned, set(defined_by_uid), defined_by_uid


def _canonical_slice(
  stmts: list[ir.Stmt],
  defined_uids: set[int],
  escaping: list[ir.Var],
  local_owned: list[ir.Var],
) -> tuple[tuple, list[ir.Var]] | None:
  """Return ``(canonical_key, free_vars)`` up to alpha-renaming of locals and free vars."""
  free: list[ir.Var] = []
  free_idx: dict[int, int] = {}
  local_idx: dict[int, int] = {}

  def vkey(v: ir.Var) -> tuple:
    if v.uid in defined_uids:
      slot = local_idx.get(v.uid)
      if slot is None:
        slot = local_idx[v.uid] = len(local_idx)
      return ("L", slot, v.type)
    slot = free_idx.get(v.uid)
    if slot is None:
      slot = free_idx[v.uid] = len(free)
      free.append(v)
    return ("F", slot, v.type)

  def ekey(e: ir.Expr) -> tuple:
    t = type(e)
    if t is ir.Var:
      return vkey(e)  # type: ignore[arg-type]
    if t is ir.Const:
      val = e.value  # type: ignore[union-attr]
      if type(val) is float:
        tag = ("nan",) if math.isnan(val) else (val, math.copysign(1.0, val))
        return ("C", e.type, tag)
      return ("C", e.type, type(val), val)
    if t is ir.Prim:
      args = e.args  # type: ignore[union-attr]
      n = len(args)
      if n == 2:
        return ("P", e.op, e.type, (ekey(args[0]), ekey(args[1])))  # type: ignore[union-attr]
      if n == 1:
        return ("P", e.op, e.type, (ekey(args[0]),))  # type: ignore[union-attr]
      return ("P", e.op, e.type, tuple(ekey(a) for a in args))  # type: ignore[union-attr]
    if t is ir.Load:
      return ("Ld", vkey(e.buf), ekey(e.index))  # type: ignore[union-attr]
    if t is ir.Cast:
      return ("K", e.type, ekey(e.arg))  # type: ignore[union-attr]
    if t is ir.RtCall:
      return ("Rt", e.name, e.pure, e.type, tuple(ekey(a) for a in e.args))  # type: ignore[union-attr]
    if t is ir.Null:
      return ("Null", e.type)
    return ("?", id(e))

  def fkey(f: ir.Fold) -> tuple:
    return (
      vkey(f.result),
      ekey(f.value),
      vkey(f.a),
      vkey(f.b),
      bkey(f.combine),
      ekey(f.combined),
      None if f.init is None else ekey(f.init),
      f.op,
      None if f.empty is None else (f.empty.exc, f.empty.fmt),
      tuple(
        (
          vkey(c.result),
          ekey(c.value),
          vkey(c.a),
          vkey(c.b),
          ekey(c.combined),
          None if c.init is None else ekey(c.init),
        )
        for c in f.carries
      ),
    )

  def stkey(st: ir.TileStage) -> tuple:
    return (
      vkey(st.buf),
      tuple(ekey(d) for d in st.shape),
      tuple(vkey(v) for v in st.index),
      bkey(st.body),
      ekey(st.value),
      tuple(vkey(v) for v in st.scope.owned),
    )

  def mpkey(mp: ir.MonoidalTilePlan) -> tuple:
    return (
      mp.kind,
      mp.elt,
      tuple(ekey(d) for d in mp.batch_shape),
      tuple(vkey(v) for v in mp.batch_index),
      ekey(mp.m_dim),
      ekey(mp.n_dim),
      ekey(mp.k_dim),
      None if mp.d_dim is None else ekey(mp.d_dim),
      tuple((k, stkey(mp.stages[k])) for k in sorted(mp.stages)),
      mp.score_op,
      None if mp.score_scale is None else ekey(mp.score_scale),
      None if mp.mask_cond is None else ekey(mp.mask_cond),
      None if mp.mask_index_vars is None else (vkey(mp.mask_index_vars[0]), vkey(mp.mask_index_vars[1])),
      None if mp.mask_buf is None else vkey(mp.mask_buf),
      None if mp.mask_index is None else ekey(mp.mask_index),
      None if mp.mask_fill is None else ekey(mp.mask_fill),
      None if mp.tile_false_guard is None else ekey(mp.tile_false_guard),
      None if mp.tile_true_guard is None else ekey(mp.tile_true_guard),
      None if mp.tile_origin_vars is None else (vkey(mp.tile_origin_vars[0]), vkey(mp.tile_origin_vars[1])),
      tuple((k, vkey(mp.out_bufs[k])) for k in sorted(mp.out_bufs)),
      tuple((k, ekey(mp.aux_exprs[k])) for k in sorted(mp.aux_exprs)),
      mp.split_k,
    )

  def bkey(blk: list[ir.Stmt]) -> tuple:
    out = []
    for s in blk:
      if isinstance(s, ir.Comment):
        continue
      if isinstance(s, ir.Assign):
        out.append(("As", vkey(s.var), ekey(s.value)))
      elif isinstance(s, ir.Store):
        out.append(("St", vkey(s.buf), ekey(s.index), ekey(s.value), s.atomic))
      elif isinstance(s, ir.Alloc):
        out.append(("Al", vkey(s.var), ekey(s.count), s.zero, s.stack))
      elif isinstance(s, ir.Release):
        out.append(("Rl", vkey(s.var)))
      elif isinstance(s, ir.ReleaseScope):
        out.append(("Rs", tuple(vkey(v) for v in s.scope.owned)))
      elif isinstance(s, ir.Check):
        child_key = tuple((c.exc, c.fmt, c.loc) for c in s.err.children) if s.err.children else ()
        out.append(("Ch", ekey(s.cond), s.err.exc, s.err.fmt, child_key, tuple(ekey(a) for a in s.args)))
      elif isinstance(s, ir.If):
        out.append(("If", ekey(s.cond), bkey(s.then), bkey(s.orelse)))
      elif isinstance(s, ir.ForRange):
        red = s.reduction
        if red is not None:
          accs = red[1] if isinstance(red[1], (list, tuple)) else [red[1]]
          red = (red[0], tuple(vkey(a) for a in accs))
        out.append(("For", vkey(s.var), ekey(s.start), ekey(s.stop), ekey(s.step), s.simd, red, bkey(s.body)))
      elif isinstance(s, ir.While):
        out.append(("Wh", bkey(s.body)))
      elif isinstance(s, ir.Break):
        out.append(("Br",))
      elif isinstance(s, ir.Continue):
        out.append(("Co",))
      elif isinstance(s, ir.IndexMap):
        out.append(
          (
            "Im",
            tuple(ekey(d) for d in s.shape),
            tuple(vkey(v) for v in s.index),
            s.ordered,
            s.parallel,
            bkey(s.body),
            tuple(vkey(v) for v in s.scope.owned),
          )
        )
      elif isinstance(s, ir.IndexTile):
        if s.shared_tile is not None:
          raise _UnsupportedSlice
        out.append(
          (
            "It",
            tuple(ekey(d) for d in s.shape),
            tuple(None if d is None else ekey(d) for d in s.tile_shape),
            tuple(vkey(v) for v in s.origin),
            tuple(vkey(v) for v in s.extent),
            tuple(stkey(st) for st in s.stages),
            bkey(s.body),
            tuple(vkey(v) for v in s.scope.owned),
            s.level,
            s.parallel,
            None if s.monoidal_tile is None else mpkey(s.monoidal_tile),
          )
        )
      elif isinstance(s, ir.IndexReduce):
        out.append(
          (
            "Ir",
            tuple(ekey(d) for d in s.shape),
            tuple(vkey(v) for v in s.index),
            s.parallel,
            None if s.where is None else ekey(s.where),
            bkey(s.pre),
            bkey(s.body),
            tuple(fkey(f) for f in s.folds),
            tuple(vkey(v) for v in s.scope.owned),
          )
        )
      elif isinstance(s, ir.IndexScan):
        out.append(
          (
            "Is",
            ekey(s.n),
            vkey(s.index),
            s.parallel,
            bkey(s.body),
            fkey(s.fold),
            bkey(s.emit),
            tuple(vkey(v) for v in s.scope.owned),
          )
        )
      elif isinstance(s, ir.IndexFilter):
        out.append(
          ("Ifi", ekey(s.n), vkey(s.index), vkey(s.out), vkey(s.count), ekey(s.keep), s.parallel, bkey(s.body))
        )
      elif isinstance(s, ir.IndexExpand):
        out.append(
          (
            "Iex",
            ekey(s.n),
            vkey(s.index),
            vkey(s.emit_index),
            vkey(s.offsets),
            vkey(s.total),
            ekey(s.count),
            s.parallel,
            bkey(s.count_body),
            bkey(s.emit_body),
            tuple((vkey(b), ekey(val)) for b, val in s.values),
          )
        )
      elif isinstance(s, ir.IndexScatter):
        out.append(
          (
            "Isc",
            tuple(ekey(d) for d in s.shape),
            tuple(vkey(v) for v in s.index),
            ekey(s.dest_size),
            ekey(s.target),
            s.parallel,
            None if s.where is None else ekey(s.where),
            bkey(s.body),
            tuple(
              (
                vkey(u.buf),
                u.op,
                ekey(u.value),
                None if u.fold is None else fkey(u.fold),
                u.associative,
                u.commutative,
                None if u.target is None else ekey(u.target),
              )
              for u in s.updates
            ),
          )
        )
      elif isinstance(s, ir.IndexWavefront):
        out.append(
          (
            "Iw",
            tuple(ekey(d) for d in s.shape),
            tuple(vkey(v) for v in s.coords),
            s.offsets,
            tuple(tuple(vkey(v) for v in group) for group in s.predecessors),
            tuple(tuple(ekey(e) for e in group) for group in s.boundaries),
            tuple(ekey(v) for v in s.initial),
            s.normal,
            s.legacy_edges,
            None if s.band is None else ekey(s.band),
            s.track_max,
            None if s.max_val is None else vkey(s.max_val),
            None if s.best_i is None else vkey(s.best_i),
            None if s.best_j is None else vkey(s.best_j),
            bkey(s.body),
            tuple(vkey(r) for r in s.results),
            tuple(ekey(v) for v in s.next_vals),
            tuple(vkey(v) for v in s.scope.owned),
          )
        )
      else:
        raise _UnsupportedSlice
    return tuple(out)

  try:
    body_key = bkey(stmts)
  except _UnsupportedSlice:
    return None
  # Include escaping output slots and local owned slots so every occurrence has identical I/O & ownership
  esc_key = tuple(vkey(v) for v in escaping)
  own_key = tuple(vkey(v) for v in local_owned)
  return (body_key, esc_key, own_key), free


def _stmt_written_bufs(
  s: ir.Stmt,
  cache: dict[int, tuple[ir.Stmt, tuple[frozenset[int], bool]]] | None = None,
) -> tuple[frozenset[int], bool]:
  """Return ``(written_buf_uids, has_reduction)`` for a top-level operator statement."""
  if cache is not None:
    hit = cache.get(id(s))
    if hit is not None and hit[0] is s:
      return hit[1]
  writes: set[int] = set()
  has_red = False
  for sub in ir.walk_stmts([s]):
    if isinstance(sub, ir.Store):
      writes.add(sub.buf.uid)
    elif isinstance(sub, ir.IndexReduce):
      has_red = True
    elif isinstance(sub, ir.IndexScatter):
      writes.update(u.buf.uid for u in sub.updates)
    elif isinstance(sub, ir.IndexTile) and sub.monoidal_tile is not None:
      writes.update(v.uid for v in sub.monoidal_tile.out_bufs.values())
  res = (frozenset(writes), has_red)
  if cache is not None:
    cache[id(s)] = (s, res)
  return res


def _stmt_read_bufs(
  s: ir.Stmt,
  cache: dict[int, tuple[ir.Stmt, tuple[frozenset[int], frozenset[str]]]] | None = None,
) -> tuple[frozenset[int], frozenset[str]]:
  """Return ``(read_buf_uids, fold_ops)`` for a top-level operator statement."""
  if cache is not None:
    hit = cache.get(id(s))
    if hit is not None and hit[0] is s:
      return hit[1]
  reads: set[int] = set()
  ops_seen: set[str] = set()
  for sub in ir.walk_stmts([s]):
    if isinstance(sub, ir.IndexReduce):
      for fld in sub.folds:
        if fld.op:
          ops_seen.add(fld.op)
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load):
          reads.add(x.buf.uid)
  res = (frozenset(reads), frozenset(ops_seen))
  if cache is not None:
    cache[id(s)] = (s, res)
  return res


def _cut_penalty(
  stmts: list[ir.Stmt],
  cut: int,
  next_end: int,
  last_use: dict[int, int],
  write_cache: dict[int, tuple[ir.Stmt, tuple[frozenset[int], bool]]] | None = None,
  read_cache: dict[int, tuple[ir.Stmt, tuple[frozenset[int], frozenset[str]]]] | None = None,
) -> int:
  """Score how cleanly ``cut`` respects producer->consumer fusion boundaries (0 = ideal)."""
  n = len(stmts)
  penalty = 0
  # Strongly avoid splitting an Alloc just before its writing operator
  win_alloc_lo = max(0, cut - 8)
  win_after_hi = min(next_end, cut + 8)
  pre_allocs = {stmts[i].var.uid for i in range(win_alloc_lo, cut) if isinstance(stmts[i], ir.Alloc)}
  if pre_allocs:
    for j in range(cut, win_after_hi):
      if _is_heavy(stmts[j]):
        w_after, _ = _stmt_written_bufs(stmts[j], write_cache)
        if pre_allocs & w_after:
          penalty += 200

  # Penalize severing a local temporary buffer produced just before ``cut`` and consumed right after ``cut``
  win_lo = max(0, cut - 24)
  win_hi = min(next_end, cut + 24)
  pre_writes: dict[int, bool] = {}  # buf_uid -> is_contraction
  for i in range(win_lo, cut):
    if _is_heavy(stmts[i]):
      ws, has_red = _stmt_written_bufs(stmts[i], write_cache)
      for b in ws:
        pre_writes[b] = pre_writes.get(b, False) or has_red
  if pre_writes:
    post_reads: set[int] = set()
    post_red_reads: set[int] = set()
    for j in range(cut, min(n, win_hi)):
      if _is_heavy(stmts[j]):
        rs, fold_ops = _stmt_read_bufs(stmts[j], read_cache)
        post_reads.update(rs)
        if fold_ops & {"max", "add"}:
          post_red_reads.update(rs)
    for b, is_red in pre_writes.items():
      if b in post_reads and last_use.get(b, n) < next_end:
        if is_red and b in post_red_reads:
          # Severing contraction -> softmax/reduction (FlashAttention / CCE!)
          penalty += 500
        elif is_red:
          # Severing GEMM / contraction -> elementwise epilogue
          penalty += 100
        else:
          penalty += 10
      elif b in post_red_reads and is_red:
        # Even when saved for backward, avoid cutting between Q/K/V projections and Attention!
        penalty += 40
  # Penalize severing sibling contractions that share an input buffer (e.g. Q vs K/V reading ln1)
  # across ``cut``, which breaks horizontal shared-factor GEMM fusion!
  pre_red_inputs: set[int] = set()
  for i in range(win_lo, cut):
    if _is_heavy(stmts[i]):
      _, has_red = _stmt_written_bufs(stmts[i], write_cache)
      if has_red:
        rs_i, _ = _stmt_read_bufs(stmts[i], read_cache)
        pre_red_inputs.update(rs_i)
  if pre_red_inputs:
    post_red_inputs: set[int] = set()
    for j in range(cut, min(n, win_hi)):
      if _is_heavy(stmts[j]):
        _, has_red = _stmt_written_bufs(stmts[j], write_cache)
        if has_red:
          rs_j, _ = _stmt_read_bufs(stmts[j], read_cache)
          post_red_inputs.update(rs_j)
    shared_sib = pre_red_inputs & post_red_inputs
    if shared_sib:
      penalty += 150 * len(shared_sib)
  return penalty


def _severs_monoid_chain(
  stmts: list[ir.Stmt],
  start: int,
  end: int,
  last_use: dict[int, int],
  write_cache: dict[int, tuple[ir.Stmt, tuple[frozenset[int], bool]]] | None = None,
  read_cache: dict[int, tuple[ir.Stmt, tuple[frozenset[int], frozenset[str]]]] | None = None,
) -> bool:
  """True if ``start`` or ``end`` cuts between a contraction (e.g. Q@K^T) and its downstream softmax/reduction."""
  n = len(stmts)
  # Check cut at ``start``: contraction before ``start``, max/add reduction inside ``[start:end)``
  pre_contraction_bufs: set[int] = set()
  for i in range(max(0, start - 20), start):
    if isinstance(stmts[i], ir.IndexMap):
      ws, has_red = _stmt_written_bufs(stmts[i], write_cache)
      if has_red:
        pre_contraction_bufs.update(ws)
  if pre_contraction_bufs:
    for j in range(start, min(end, start + 24)):
      if isinstance(stmts[j], ir.IndexMap):
        rs, fold_ops = _stmt_read_bufs(stmts[j], read_cache)
        if (fold_ops & {"max", "add"}) and any(b in pre_contraction_bufs and last_use.get(b, n) < end for b in rs):
          return True
  # Check cut at ``end``: contraction inside ``[start:end)``, max/add reduction after ``end``
  in_contraction_bufs: set[int] = set()
  for i in range(max(start, end - 20), end):
    if isinstance(stmts[i], ir.IndexMap):
      ws, has_red = _stmt_written_bufs(stmts[i], write_cache)
      if has_red:
        in_contraction_bufs.update(ws)
  if in_contraction_bufs:
    for j in range(end, min(n, end + 24)):
      if isinstance(stmts[j], ir.IndexMap):
        rs, fold_ops = _stmt_read_bufs(stmts[j], read_cache)
        if (fold_ops & {"max", "add"}) and any(b in in_contraction_bufs for b in rs):
          return True
  return False


def _align_contiguous_spans(
  stmts: list[ir.Stmt],
  spans: list[tuple[int, int]],
  tags: list[tuple],
  safe_top: list[bool],
  last_use: dict[int, int],
  write_cache: dict[int, tuple[ir.Stmt, tuple[frozenset[int], bool]]] | None = None,
  read_cache: dict[int, tuple[ir.Stmt, tuple[frozenset[int], frozenset[str]]]] | None = None,
) -> list[tuple[int, int]]:
  """For contiguous periodic repeated spans, shift the phase to avoid splitting fusion boundaries."""
  if len(spans) < 2:
    return spans
  period = spans[0][1] - spans[0][0]
  if period <= 0 or any(
    spans[i + 1][0] != spans[i][1] or spans[i][1] - spans[i][0] != period for i in range(len(spans) - 1)
  ):
    return spans
  n = len(stmts)
  max_shift = 0
  limit = period - 1
  while max_shift < limit:
    d = max_shift
    if spans[-1][1] + d >= n:
      break
    t0 = tags[spans[0][1] + d]
    if not safe_top[spans[0][1] + d]:
      break
    if not all(safe_top[e + d] and tags[e + d] == t0 for _, e in spans):
      break
    max_shift += 1
  if max_shift == 0:
    return spans

  base_s, base_e = spans[0]
  best_delta = 0
  best_pen = _cut_penalty(stmts, base_s, base_e, last_use, write_cache, read_cache)
  if best_pen == 0:
    return spans
  # Evaluate candidate cut points right after each heavy operator in the shift window (plus small deltas)
  cand_deltas = [delta for delta in range(1, max_shift + 1) if delta <= 16 or _is_heavy(stmts[base_s + delta - 1])]
  for delta in cand_deltas:
    pen = _cut_penalty(stmts, base_s + delta, base_e + delta, last_use, write_cache, read_cache)
    if pen < best_pen:
      best_pen = pen
      best_delta = delta
      if best_pen == 0:
        break
  if best_delta == 0:
    return spans
  return [(s + best_delta, e + best_delta) for s, e in spans]


def _expand_positions(
  positions: list[int],
  tags: list[tuple],
  safe_top: list[bool],
  anchor: int,
  n: int,
  max_drops: int = 2,
) -> list[list[tuple[int, int]]]:
  """Expand ``positions`` left and right; also try dropping minority outlier positions when expansion stalls."""
  results: list[list[tuple[int, int]]] = []
  seen_pos: set[tuple[int, ...]] = set()

  def _run(pos_list: list[int], drops_left: int) -> None:
    pkey = tuple(pos_list)
    if len(pos_list) < 2 or pkey in seen_pos:
      return
    seen_pos.add(pkey)

    back = 0
    left_mismatch = False
    while True:
      if pos_list[0] - back - 1 < 0:
        break
      t0 = tags[pos_list[0] - back - 1]
      if not safe_top[pos_list[0] - back - 1]:
        left_mismatch = True
        break
      ok = True
      for idx, p in enumerate(pos_list):
        pos = p - back - 1
        if not safe_top[pos] or tags[pos] != t0:
          ok = False
          left_mismatch = True
          break
        if idx > 0 and pos < pos_list[idx - 1] + anchor:
          ok = False
          break
      if not ok:
        break
      back += 1

    fwd = anchor
    right_mismatch = False
    while True:
      if pos_list[-1] + fwd >= n:
        break
      t0 = tags[pos_list[0] + fwd]
      if not safe_top[pos_list[0] + fwd]:
        right_mismatch = True
        break
      ok = True
      for idx, p in enumerate(pos_list):
        pos = p + fwd
        if pos >= n or not safe_top[pos] or tags[pos] != t0:
          ok = False
          right_mismatch = True
          break
        if idx + 1 < len(pos_list) and pos >= pos_list[idx + 1] - back:
          ok = False
          break
      if not ok:
        break
      fwd += 1

    results.append([(p - back, p + fwd) for p in pos_list])

    # If a minority outlier (e.g. layer 0 with one-time shape Checks) stopped expansion,
    # try continuing with the strict majority subset that agrees on the next tag.
    if drops_left > 0 and len(pos_list) >= 3:
      if left_mismatch:
        by_tag: dict[tuple, list[int]] = defaultdict(list)
        for p in pos_list:
          idx_l = p - back - 1
          if idx_l >= 0 and safe_top[idx_l]:
            by_tag[tags[idx_l]].append(p)
        if by_tag:
          maj = max(by_tag.values(), key=len)
          if 2 <= len(maj) < len(pos_list) and len(maj) * 2 > len(pos_list):
            _run(maj, drops_left - 1)
      if right_mismatch:
        by_tag_r: dict[tuple, list[int]] = defaultdict(list)
        for p in pos_list:
          idx_r = p + fwd
          if idx_r < n and safe_top[idx_r]:
            by_tag_r[tags[idx_r]].append(p)
        if by_tag_r:
          maj_r = max(by_tag_r.values(), key=len)
          if 2 <= len(maj_r) < len(pos_list) and len(maj_r) * 2 > len(pos_list):
            _run(maj_r, drops_left - 1)

  _run(positions, max_drops)
  return results


def _find_candidate_span_groups(
  stmts: list[ir.Stmt],
  min_len: int = 24,
  anchor: int = 16,
  last_use: dict[int, int] | None = None,
  min_heavy: int = 2,
  min_occ: int = 2,
  write_cache: dict[int, tuple[ir.Stmt, tuple[frozenset[int], bool]]] | None = None,
  read_cache: dict[int, tuple[ir.Stmt, tuple[frozenset[int], frozenset[str]]]] | None = None,
) -> list[list[tuple[int, int]]]:
  """Return non-overlapping repeated coarse-tag span groups ranked by statement savings."""
  n = len(stmts)
  if n < min_len * min_occ:
    return []
  if write_cache is None:
    write_cache = {}
  if read_cache is None:
    read_cache = {}
  tags = [_coarse_tag(s) for s in stmts]
  heavy = [_is_heavy(s) for s in stmts]
  safe_top = [not isinstance(s, (ir.Break, ir.Continue, ir.CallSub, ir.Incref, ir.ReleaseScope)) for s in stmts]

  # Prefix sum of heavy ops and unsafe stmts for O(1) window checks
  h_pref = [0] * (n + 1)
  u_pref = [0] * (n + 1)
  for i in range(n):
    h_pref[i + 1] = h_pref[i] + (1 if heavy[i] else 0)
    u_pref[i + 1] = u_pref[i] + (0 if safe_top[i] else 1)

  # Map each safe anchor window (with >= 1 heavy op) to its start positions
  by_anchor: dict[tuple, list[int]] = defaultdict(list)
  for i in range(n - anchor + 1):
    if u_pref[i + anchor] == u_pref[i] and h_pref[i + anchor] > h_pref[i]:
      by_anchor[tuple(tags[i : i + anchor])].append(i)

  scored: list[tuple[int, list[tuple[int, int]]]] = []
  seen_groups: set[tuple[int, ...]] = set()
  covered_by_k: dict[int, list[tuple[int, int]]] = defaultdict(list)
  expansions = 0

  # Inspect deduplicated anchors across ALL frequency tiers (so high-frequency small sub-blocks
  # like LayerNorm cannot starve lower-frequency full-layer Transformer blocks).
  candidates = [(pos, len(pos)) for pos in by_anchor.values() if len(pos) >= min_occ]
  candidates.sort(key=lambda item: (-item[1], item[0][0]))
  for raw_positions, _ in candidates:
    if expansions >= 64:
      break
    # Greedily keep non-overlapping anchor starts spaced by >= min_len
    positions: list[int] = []
    for p in raw_positions:
      if not positions or p >= positions[-1] + min_len:
        positions.append(p)
    k = len(positions)
    if k < min_occ:
      continue
    p0 = positions[0]
    if any(s0 <= p0 < e0 for s0, e0 in covered_by_k[k]):
      continue
    expansions += 1

    expanded_list = _expand_positions(positions, tags, safe_top, anchor, n)
    for spans in expanded_list:
      if len(spans) < min_occ:
        continue
      s0, e0 = spans[0]
      covered_by_k[len(spans)].append((s0, e0))
      span_len = e0 - s0
      if span_len < min_len:
        continue
      if last_use is not None:
        spans = _align_contiguous_spans(stmts, spans, tags, safe_top, last_use, write_cache, read_cache)
        s0, e0 = spans[0]
        span_len = e0 - s0
      # Require >= min_heavy heavy operators in the block
      if h_pref[e0] - h_pref[s0] < min_heavy:
        continue
      # Never outline a span that severs a contraction -> softmax/reduction chain (FlashAttention / CCE)
      if last_use is not None and any(
        _severs_monoid_chain(stmts, s, e, last_use, write_cache, read_cache) for s, e in spans
      ):
        continue
      sig = tuple(s for s, _ in spans)
      if sig in seen_groups:
        continue
      seen_groups.add(sig)
      cut_pen = _cut_penalty(stmts, s0, e0, last_use, write_cache, read_cache) if last_use is not None else 0
      score = span_len * (len(spans) - 1) - min(cut_pen // 2, span_len)
      scored.append((score, spans))

  scored.sort(key=lambda item: -item[0])
  return [spans for _, spans in scored]


def _build_outline_summary(sub_fn: ir.Function) -> OutlineSummary:
  """Compute the immutable pre-lowering summary for ``sub_fn``."""
  param_idx_by_uid = {p.uid: i for i, p in enumerate(sub_fn.params) if isinstance(p, ir.Var)}
  counts: dict[int, int] = {}
  values: dict[int, ir.Expr] = {}
  buf_aliases: dict[int, int] = {}
  written_uids: set[int] = set()
  incref_uids: set[int] = set()

  for st in ir.walk_stmts(sub_fn.body):
    if isinstance(st, ir.Assign):
      if not isinstance(st.var.type, BufType) and st.var.type.kind in "iu":
        uid = st.var.uid
        counts[uid] = counts.get(uid, 0) + 1
        values[uid] = st.value
      elif isinstance(st.var.type, BufType) and isinstance(st.value, ir.Var):
        buf_aliases[st.var.uid] = st.value.uid
    elif isinstance(st, ir.Store):
      written_uids.add(st.buf.uid)
    elif isinstance(st, ir.IndexScatter):
      written_uids.update(u.buf.uid for u in st.updates)
    elif isinstance(st, ir.IndexTile) and st.monoidal_tile is not None:
      written_uids.update(v.uid for v in st.monoidal_tile.out_bufs.values())
    elif isinstance(st, ir.Incref) and isinstance(st.buf, ir.Var):
      incref_uids.add(st.buf.uid)

  def _root_param_idx(uid: int) -> int | None:
    seen: set[int] = set()
    cur = uid
    while cur not in seen:
      seen.add(cur)
      if cur in param_idx_by_uid:
        return param_idx_by_uid[cur]
      nxt = buf_aliases.get(cur)
      if nxt is None:
        return None
      cur = nxt
    return None

  written_params: set[int] = set()
  for u in written_uids:
    pi = _root_param_idx(u)
    if pi is not None:
      written_params.add(pi)

  escaped_params: set[int] = set()
  for u in incref_uids:
    pi = _root_param_idx(u)
    if pi is not None:
      escaped_params.add(pi)

  passthru_outs: dict[int, int] = {}
  for out_i, r in enumerate(sub_fn.results):
    if isinstance(r, ir.Var) and isinstance(r.type, BufType):
      pi = _root_param_idx(r.uid)
      if pi is not None:
        passthru_outs[out_i] = pi
        escaped_params.add(pi)

  pure_defs = {u: values[u] for u, c in counts.items() if c == 1 and is_pure_expr(values[u])}

  def _resolve_to_params(e: ir.Expr, budget: int = 20, nodes_left: list[int] | None = None) -> ir.Expr | None:
    if nodes_left is None:
      nodes_left = [16]
    if budget <= 0 or nodes_left[0] <= 0:
      return None
    nodes_left[0] -= 1
    if isinstance(e, ir.Const):
      return e
    if isinstance(e, ir.Var):
      if e.uid in param_idx_by_uid:
        return e
      d = pure_defs.get(e.uid)
      return None if d is None else _resolve_to_params(d, budget - 1, nodes_left)
    if isinstance(e, ir.Prim):
      if e.op == "select" and len(e.args) == 3:
        # Collapse trivial select(cond, x, x) -> x; refuse branching select trees to prevent
        # exponential expression blowup when chaining L CallSub layers in IndexFacts.
        a_t = _resolve_to_params(e.args[1], budget - 1, nodes_left)
        a_f = _resolve_to_params(e.args[2], budget - 1, nodes_left)
        if a_t is not None and a_f is not None:
          u_t = a_t.arg if isinstance(a_t, ir.Cast) and a_t.arg.type.kind == a_t.type.kind else a_t
          u_f = a_f.arg if isinstance(a_f, ir.Cast) and a_f.arg.type.kind == a_f.type.kind else a_f
          if ir.same(u_t, u_f):
            return u_t
        return None
      args = tuple(_resolve_to_params(a, budget - 1, nodes_left) for a in e.args)
      return None if any(a is None for a in args) else ir.Prim(e.op, args, e.type)  # type: ignore[arg-type]
    if isinstance(e, ir.Cast):
      arg = _resolve_to_params(e.arg, budget - 1, nodes_left)
      return None if arg is None else ir.Cast(arg, e.type)
    return None

  out_exprs = tuple(
    _resolve_to_params(r)
    if (isinstance(r, ir.Var) and not isinstance(r.type, BufType) and r.type.kind in "iu")
    else None
    for r in sub_fn.results
  )
  check_conds = tuple(
    rc for st in sub_fn.body if isinstance(st, ir.Check) and (rc := _resolve_to_params(st.cond)) is not None
  )
  return OutlineSummary(
    out_exprs=out_exprs,
    check_conds=check_conds,
    written_param_indices=frozenset(written_params),
    escaped_param_indices=frozenset(escaped_params),
    passthru_outs=passthru_outs,
  )


def _reparent_sub_scopes(sub_body: list[ir.Stmt], cloner: clone.Cloner, old_root: ir.Scope, new_root: ir.Scope) -> None:
  """Re-parent ALL nested scopes & home pointers recursively so nothing points back to ``old_root``."""
  scope_map: dict[int, ir.Scope] = dict(cloner.scopes)
  scope_map[id(old_root)] = new_root
  cloned_scopes: list[ir.Scope] = []
  seen_sc: set[int] = set()

  def _collect_scope(sc: ir.Scope | None) -> None:
    if isinstance(sc, ir.Scope) and id(sc) not in seen_sc:
      seen_sc.add(id(sc))
      cloned_scopes.append(sc)

  for sc in cloner.scopes.values():
    _collect_scope(sc)
  for st in ir.walk_stmts(sub_body):
    for attr in ("scope", "count_scope", "emit_scope", "home"):
      sc = getattr(st, attr, None)
      if isinstance(sc, ir.Scope):
        mapped = scope_map.get(id(sc))
        if mapped is not None:
          setattr(st, attr, mapped)
          sc = mapped
        _collect_scope(sc)
    if isinstance(st, ir.IndexTile):
      for stage in st.stages:
        _collect_scope(stage.scope)
      if st.monoidal_tile is not None:
        for stage in st.monoidal_tile.stages.values():
          _collect_scope(stage.scope)

  for sc in cloned_scopes:
    if sc.parent is not None and id(sc.parent) in scope_map:
      sc.parent = scope_map[id(sc.parent)]

  def _fix_depth(sc: ir.Scope) -> int:
    if sc.parent is None:
      sc.depth = 0
    else:
      sc.depth = _fix_depth(sc.parent) + 1
    return sc.depth

  for sc in cloned_scopes:
    _fix_depth(sc)


def prune_dead_subfunction_results(fn: ir.Function) -> bool:
  """Drop ``CallSub`` result slots that are dead across every call site in ``fn``.

  Modular AD differentiates a repeated layer subfunction once in isolation, which
  can emit cotangent outputs for non-differentiated inputs (such as scalar attributes
  like ``LayerNorm.eps``) whose caller outputs are discarded. Pruning universally dead
  result slots before subfunction optimization lets each callee's own DCE eliminate
  dead reductions, temporary allocations, and GPU-to-CPU partial syncs.
  """
  if not fn.subfunctions:
    return False

  # Collect top-level CallSub sites and detect any nested/inter-subfunction calls.
  top_sites: dict[int, list[int]] = defaultdict(list)
  blocked_subs: set[int] = set()
  for idx, st in enumerate(fn.body):
    if isinstance(st, ir.CallSub):
      top_sites[st.sub_idx].append(idx)
    else:
      for sub_s in ir.walk_stmts([st]):
        if isinstance(sub_s, ir.CallSub):
          blocked_subs.add(sub_s.sub_idx)
  for sf in fn.subfunctions:
    for sub_s in ir.walk_stmts(sf.body):
      if isinstance(sub_s, ir.CallSub):
        blocked_subs.add(sub_s.sub_idx)

  # Collect every variable UID genuinely used in fn (excluding pure Release of dead bufs).
  live_uids: set[int] = set()
  for r in fn.results:
    if isinstance(r, ir.ArrayResult):
      live_uids.add(r.buf.uid)
      for e in (r.offset, *r.shape, *r.strides):
        for n in ir.walk_expr(e):
          if isinstance(n, ir.Var):
            live_uids.add(n.uid)
    elif isinstance(r, ir.Expr):
      for n in ir.walk_expr(r):
        if isinstance(n, ir.Var):
          live_uids.add(n.uid)

  for st in ir.walk_stmts(fn.body):
    if isinstance(st, ir.Release):
      continue
    if isinstance(st, ir.Incref):
      for n in ir.walk_expr(st.buf):
        if isinstance(n, ir.Var):
          live_uids.add(n.uid)
      continue
    if isinstance(st, ir.CallSub):
      for a in st.args:
        for n in ir.walk_expr(a):
          if isinstance(n, ir.Var):
            live_uids.add(n.uid)
      continue
    if isinstance(st, ir.Store):
      live_uids.add(st.buf.uid)
    elif isinstance(st, ir.IndexScatter):
      for u in st.updates:
        live_uids.add(u.buf.uid)
    for e in ir.stmt_exprs(st):
      for n in ir.walk_expr(e):
        if isinstance(n, ir.Var):
          live_uids.add(n.uid)

  changed = False
  dead_caller_buf_uids: set[int] = set()
  for sub_idx, sites in top_sites.items():
    if sub_idx in blocked_subs or not (0 <= sub_idx < len(fn.subfunctions)):
      continue
    sub_fn = fn.subfunctions[sub_idx]
    if getattr(sub_fn, "_lowered", False) or not sub_fn.results:
      continue
    calls = [fn.body[i] for i in sites]
    n_res = len(sub_fn.results)
    if any(not isinstance(c, ir.CallSub) or len(c.outs) != n_res for c in calls):
      continue

    # Determine which callee BufType results can safely have ownership returned to sub_fn.
    sub_param_uids = {p.uid for p in sub_fn.params if isinstance(p, ir.Var)}
    sub_local_allocs: set[int] = set()
    sub_increfs: set[int] = set()
    for st in ir.walk_stmts(sub_fn.body):
      if isinstance(st, ir.Alloc):
        sub_local_allocs.add(st.var.uid)
      elif isinstance(st, ir.IndexFilter):
        sub_local_allocs.add(st.out.uid)
      elif isinstance(st, ir.IndexExpand):
        sub_local_allocs.add(st.offsets.uid)
        for b, _ in st.values:
          sub_local_allocs.add(b.uid)
      elif isinstance(st, ir.CallSub):
        for ov in st.outs:
          if isinstance(ov.type, BufType):
            sub_local_allocs.add(ov.uid)
      elif isinstance(st, ir.Incref):
        for n in ir.walk_expr(st.buf):
          if isinstance(n, ir.Var):
            sub_increfs.add(n.uid)

    keep_indices: list[int] = []
    drop_indices: list[int] = []
    for r_idx in range(n_res):
      if any(c.outs[r_idx].uid in live_uids for c in calls):  # type: ignore[union-attr]
        keep_indices.append(r_idx)
        continue
      res_v = sub_fn.results[r_idx]
      if isinstance(res_v, ir.Var) and isinstance(res_v.type, BufType):
        if res_v.uid in sub_param_uids or res_v.uid in sub_increfs or res_v.uid not in sub_local_allocs:
          keep_indices.append(r_idx)
          continue
      drop_indices.append(r_idx)

    if not drop_indices:
      continue

    kept_buf_uids = {
      sub_fn.results[r_idx].uid
      for r_idx in keep_indices
      if isinstance(sub_fn.results[r_idx], ir.Var) and isinstance(sub_fn.results[r_idx].type, BufType)
    }
    sub_owned_uids = {v.uid for v in sub_fn.scope.owned}
    final_keep = list(keep_indices)
    final_drop: list[int] = []
    for r_idx in drop_indices:
      res_v = sub_fn.results[r_idx]
      if isinstance(res_v, ir.Var) and isinstance(res_v.type, BufType) and res_v.uid in kept_buf_uids:
        # Buffer still returned at another kept slot; leave untouched to keep refcounts balanced.
        final_keep.append(r_idx)
      else:
        final_drop.append(r_idx)
    if not final_drop:
      continue
    final_keep.sort()

    for r_idx in final_drop:
      res_v = sub_fn.results[r_idx]
      if isinstance(res_v, ir.Var) and isinstance(res_v.type, BufType) and res_v.uid not in sub_owned_uids:
        sub_fn.scope.owned.append(res_v)
        sub_owned_uids.add(res_v.uid)
      for c in calls:
        ov = c.outs[r_idx]  # type: ignore[union-attr]
        if isinstance(ov.type, BufType):
          dead_caller_buf_uids.add(ov.uid)

    sub_fn.results = [sub_fn.results[r_idx] for r_idx in final_keep]
    for site_idx in sites:
      c = fn.body[site_idx]
      assert isinstance(c, ir.CallSub)
      fn.body[site_idx] = ir.CallSub(sub_idx, c.args, tuple(c.outs[r_idx] for r_idx in final_keep), c.slot_base)
    sub_fn._outline_summary = _build_outline_summary(sub_fn)  # type: ignore[attr-defined]
    changed = True

  if dead_caller_buf_uids:
    fn.scope.owned = [v for v in fn.scope.owned if v.uid not in dead_caller_buf_uids]
    fn.body = [st for st in fn.body if not (isinstance(st, ir.Release) and st.var.uid in dead_caller_buf_uids)]

  return changed


def _optimize_subfunction_params(fn: ir.Function) -> None:
  """Unify proven-equal scalar params and constant 0-offsets in each outlined subfunction.

  Runs AFTER all outlining rounds finish (in earliest-call-site order) so dropping
  redundant args in a backward subfunction never perturbs forward-layer liveness during
  outlining, while forward ``_outline_summary`` facts propagate cleanly into backward
  subfunctions.
  """
  if not fn.subfunctions:
    return
  # Map each sub_idx to all its CallSub positions in fn.body
  call_sites: dict[int, list[int]] = defaultdict(list)
  for idx, st in enumerate(fn.body):
    if isinstance(st, ir.CallSub):
      call_sites[st.sub_idx].append(idx)

  # Process subfunctions in topological/execution order (earliest call site first),
  # advancing a single incremental IndexFacts over fn.body in O(N) instead of rebuilding
  # IndexFacts from scratch for each subfunction in O(K * N).
  order = sorted(call_sites, key=lambda si: call_sites[si][0])
  seed_fn = ir.Function(
    name=fn.name,
    params=fn.params,
    body=[],
    results=[],
    scope=fn.scope,
    dim_facts=fn.dim_facts,
    dim_guards=fn.dim_guards,
    subfunctions=fn.subfunctions,
  )
  inc_facts = IndexFacts.from_function(seed_fn)
  inc_counts: dict[int, int] = {}
  inc_cursor = 0

  def _advance_facts_to(limit: int) -> None:
    nonlocal inc_cursor
    if limit <= inc_cursor:
      return
    chunk = fn.body[inc_cursor:limit]
    defs_changed = False
    defs_mut = inc_facts._mut_defs()
    vmap = inc_facts.vars_by_uid
    for top_s in chunk:
      for s in ir.walk_stmts([top_s]):
        for v in ir.stmt_defs(s):
          vmap[v.uid] = v
        if isinstance(s, ir.Assign) and not isinstance(s.var.type, BufType) and s.var.type.kind in "iu":
          uid = s.var.uid
          c_new = inc_counts.get(uid, 0) + 1
          inc_counts[uid] = c_new
          if c_new == 1 and is_pure_expr(s.value):
            defs_mut[uid] = s.value
            defs_changed = True
          elif c_new > 1 and uid in defs_mut:
            del defs_mut[uid]
            defs_changed = True
        elif isinstance(s, ir.CallSub) and 0 <= s.sub_idx < len(fn.subfunctions):
          sub = fn.subfunctions[s.sub_idx]
          summary = getattr(sub, "_outline_summary", None)
          if summary is not None and summary.out_exprs:
            amap = {p.uid: a for p, a in zip(sub.params, s.args) if isinstance(p, ir.Var)}
            for out_v, oe in zip(s.outs, summary.out_exprs):
              if oe is not None and not isinstance(out_v.type, BufType) and out_v.type.kind in "iu":
                uid = out_v.uid
                c_new = inc_counts.get(uid, 0) + 1
                inc_counts[uid] = c_new
                val = clone.subst_expr(oe, amap)
                if c_new == 1 and is_pure_expr(val):
                  defs_mut[uid] = val
                  defs_changed = True
                elif c_new > 1 and uid in defs_mut:
                  del defs_mut[uid]
                  defs_changed = True
    if defs_changed:
      inc_facts._clear_poly()
    for s in chunk:
      inc_facts.record_stmt(s)
      if isinstance(s, ir.CallSub) and 0 <= s.sub_idx < len(fn.subfunctions):
        sub = fn.subfunctions[s.sub_idx]
        summary = getattr(sub, "_outline_summary", None)
        if summary is not None and summary.check_conds:
          amap = {p.uid: a for p, a in zip(sub.params, s.args) if isinstance(p, ir.Var)}
          for cond in summary.check_conds:
            inc_facts.record_stmt(ir.Check(clone.subst_expr(cond, amap), ir.ErrorInfo("ValueError", ""), ()))
    inc_cursor = limit

  for sub_idx in order:
    sub_fn = fn.subfunctions[sub_idx]
    if getattr(sub_fn, "_lowered", False):
      continue
    sites = call_sites[sub_idx]
    earliest = sites[0]
    calls = [fn.body[i] for i in sites]
    _advance_facts_to(earliest)
    fn_facts_pre = inc_facts

    n_params = len(sub_fn.params)
    canon_map: dict[int, int] = {}
    const_map: dict[int, int] = {}
    for i, pi in enumerate(sub_fn.params):
      if not isinstance(pi, ir.Var) or isinstance(pi.type, BufType) or pi.type.kind not in "iu":
        continue
      for j in range(i):
        if j in canon_map or j in const_map:
          continue
        pj = sub_fn.params[j]
        if not isinstance(pj, ir.Var) or pj.type != pi.type:
          continue
        if all(fn_facts_pre.same_expr(c.args[i], c.args[j]) for c in calls):  # type: ignore[union-attr]
          canon_map[i] = j
          break
      if i not in canon_map:
        vals: list[int | None] = []
        for c in calls:
          arg = c.args[i]  # type: ignore[union-attr]
          info, deps = fn_facts_pre.dim_info(arg)
          if info.exact is not None and not deps:
            vals.append(info.exact)
          else:
            vals.append(fn_facts_pre.affine(arg).is_const())
        if vals and vals[0] is not None and all(v == vals[0] for v in vals):
          const_map[i] = vals[0]

    if canon_map or const_map:
      keep_indices = [i for i in range(n_params) if i not in canon_map and i not in const_map]
      new_scope = ir.Scope("function")
      new_params = [ir.Var(sub_fn.params[i].name.rsplit("_", 1)[0], sub_fn.params[i].type) for i in keep_indices]  # type: ignore[union-attr]
      kept_by_orig = {orig_i: p for orig_i, p in zip(keep_indices, new_params, strict=True)}
      subst: dict[int, ir.Expr] = {}
      for orig_i, p in kept_by_orig.items():
        subst[sub_fn.params[orig_i].uid] = p  # type: ignore[union-attr]
      for orig_i, rep_j in canon_map.items():
        subst[sub_fn.params[orig_i].uid] = kept_by_orig[rep_j]  # type: ignore[union-attr]
      for orig_i, val in const_map.items():
        subst[sub_fn.params[orig_i].uid] = ir.Const(val, sub_fn.params[orig_i].type)  # type: ignore[union-attr]

      cloner = clone.Cloner(subst=subst, home=None)
      new_body = cloner.block(sub_fn.body)
      _reparent_sub_scopes(new_body, cloner, sub_fn.scope, new_scope)
      new_results = [cloner.var(r) if isinstance(r, ir.Var) else r for r in sub_fn.results]
      new_scope.owned = [cloner.var(o) for o in sub_fn.scope.owned]

      new_dim_samples: dict[int, int] = {}
      new_dim_facts: dict[int, tuple] = {}
      new_disjoint: set[int] = set()
      for orig_i, p in zip(keep_indices, new_params, strict=True):
        old_uid = sub_fn.params[orig_i].uid  # type: ignore[union-attr]
        if old_uid in sub_fn.dim_samples:
          new_dim_samples[p.uid] = sub_fn.dim_samples[old_uid]
        if old_uid in sub_fn.dim_facts:
          new_dim_facts[p.uid] = sub_fn.dim_facts[old_uid]
        if old_uid in sub_fn.disjoint_var_params:
          new_disjoint.add(p.uid)

      sub_fn.params = new_params
      sub_fn.body = new_body
      sub_fn.results = new_results
      sub_fn.scope = new_scope
      sub_fn.dim_samples = new_dim_samples
      sub_fn.dim_facts = new_dim_facts
      sub_fn.disjoint_var_params = new_disjoint
      for site_idx in sites:
        c = fn.body[site_idx]
        assert isinstance(c, ir.CallSub)
        fn.body[site_idx] = ir.CallSub(sub_idx, tuple(c.args[i] for i in keep_indices), c.outs, c.slot_base)
      calls = [fn.body[i] for i in sites]

    # Propagate derived scalar parameter definitions (e.g. ``dim = B * T``, ``stride = T * C``,
    # ``head_dim = C // H``) and product-guarded parameter equalities (e.g. ``(B*T) * wq_n1 == (B*T) * C``)
    # that hold across all call sites so fusion & shared-factor passes inside ``sub_fn`` match un-outlined IR.
    int_param_indices = [
      i
      for i, p in enumerate(sub_fn.params)
      if isinstance(p, ir.Var) and not isinstance(p.type, BufType) and p.type.kind in "iu"
    ]
    if int_param_indices:
      # Map resolved canonical expr key -> param index for each call site
      call_key_to_pidx: list[dict[object, int]] = []
      for c in calls:
        m: dict[object, int] = {}
        for i in int_param_indices:
          arg = c.args[i]  # type: ignore[union-attr]
          res = fn_facts_pre.resolve(arg)
          if isinstance(res, ir.Var):
            m.setdefault(("v", res.uid), i)
          if isinstance(arg, ir.Var):
            m.setdefault(("v", arg.uid), i)
        call_key_to_pidx.append(m)

      def _translate_to_params(
        e: ir.Expr, key_map: dict[object, int], skip_idx: int, budget: int = 12
      ) -> ir.Expr | None:
        if budget <= 0:
          return None
        if isinstance(e, ir.Const):
          return e
        if isinstance(e, ir.Var):
          pi = key_map.get(("v", e.uid))
          if pi is not None and pi != skip_idx:
            return sub_fn.params[pi]  # type: ignore[return-value]
          return None
        if isinstance(e, ir.Prim):
          args = tuple(_translate_to_params(a, key_map, skip_idx, budget - 1) for a in e.args)
          if any(a is None for a in args):
            return None
          return ir.Prim(e.op, args, e.type)  # type: ignore[arg-type]
        if isinstance(e, ir.Cast):
          arg = _translate_to_params(e.arg, key_map, skip_idx, budget - 1)
          return None if arg is None else ir.Cast(arg, e.type)
        return None

      param_defs: dict[int, ir.Expr] = {}
      derived_indices: list[int] = []
      for i in int_param_indices:
        templates: list[ir.Expr] = []
        ok = True
        for c, kmap in zip(calls, call_key_to_pidx, strict=True):
          arg = c.args[i]  # type: ignore[union-attr]
          res = fn_facts_pre.resolve(arg)
          if res is arg or isinstance(res, ir.Var):
            ok = False
            break
          t = _translate_to_params(res, kmap, i)
          if t is None:
            ok = False
            break
          templates.append(t)
        if ok and templates and all(ir.same(t, templates[0]) for t in templates[1:]):
          p_i = sub_fn.params[i]
          assert isinstance(p_i, ir.Var)
          param_defs[p_i.uid] = templates[0]
          derived_indices.append(i)
      if param_defs:
        sub_fn._param_defs = param_defs  # type: ignore[attr-defined]

      # Check product-guarded parameter equalities ``d * p_a == d * p_b`` (e.g. reshape Checks
      # ``(B*T) * wq_n1 == (B*T) * C``) across all call sites.
      base_indices = [i for i in int_param_indices if i not in set(derived_indices)]
      param_eqs: list[tuple[ir.Expr, ir.Expr]] = []
      if derived_indices and len(base_indices) >= 2:
        from ..syntax import ops

        for d_idx in derived_indices:
          dp = sub_fn.params[d_idx]
          assert isinstance(dp, ir.Var)
          if dp.type.kind not in "iu":
            continue
          # Group base params whose product with ``d_idx`` is proven equal across all calls
          rep_by_base: dict[int, int] = {}
          for pos_a, ia in enumerate(base_indices):
            if ia in rep_by_base:
              continue
            pa = sub_fn.params[ia]
            assert isinstance(pa, ir.Var)
            if pa.type != dp.type:
              continue
            for ib in base_indices[pos_a + 1 :]:
              if ib in rep_by_base:
                continue
              pb = sub_fn.params[ib]
              assert isinstance(pb, ir.Var)
              if pb.type != dp.type:
                continue
              if all(
                fn_facts_pre.same_expr(
                  ops.imul(c.args[d_idx], c.args[ia]),  # type: ignore[union-attr]
                  ops.imul(c.args[d_idx], c.args[ib]),  # type: ignore[union-attr]
                )
                for c in calls
              ):
                rep_by_base[ib] = ia
                param_eqs.append((ops.imul(dp, pa), ops.imul(dp, pb)))
      # Also propagate exact-divisibility equalities ``d * p_num == d * (p_den * p_q)``
      # when ``p_q = floordiv(p_num, p_den)`` (e.g. ``(B*T) * C == (B*T) * (H * head_dim)``).
      if param_defs and derived_indices:
        from ..syntax import ops

        p_uid_to_idx = {
          p.uid: pi
          for pi, p in enumerate(sub_fn.params)
          if isinstance(p, ir.Var) and not isinstance(p.type, ir.BufType)
        }
        for q_uid, q_def in param_defs.items():
          if (
            isinstance(q_def, ir.Prim)
            and q_def.op == "floordiv"
            and len(q_def.args) == 2
            and isinstance(q_def.args[0], ir.Var)
            and isinstance(q_def.args[1], ir.Var)
          ):
            q_idx = p_uid_to_idx.get(q_uid)
            num_idx = p_uid_to_idx.get(q_def.args[0].uid)
            den_idx = p_uid_to_idx.get(q_def.args[1].uid)
            if q_idx is None or num_idx is None or den_idx is None:
              continue
            pq, pnum, pden = sub_fn.params[q_idx], sub_fn.params[num_idx], sub_fn.params[den_idx]
            assert isinstance(pq, ir.Var) and isinstance(pnum, ir.Var) and isinstance(pden, ir.Var)
            if pq.type != pnum.type or pden.type != pnum.type:
              continue
            if all(
              fn_facts_pre.same_expr(
                c.args[num_idx],  # type: ignore[arg-type]
                ops.imul(c.args[den_idx], c.args[q_idx]),  # type: ignore[arg-type]
              )
              for c in calls
            ):
              param_eqs.append((pnum, ops.imul(pden, pq)))
            else:
              for d_idx in derived_indices:
                dp = sub_fn.params[d_idx]
                assert isinstance(dp, ir.Var)
                if dp.type != pnum.type:
                  continue
                if all(
                  fn_facts_pre.same_expr(
                    ops.imul(c.args[d_idx], c.args[num_idx]),  # type: ignore[arg-type]
                    ops.imul(c.args[d_idx], ops.imul(c.args[den_idx], c.args[q_idx])),  # type: ignore[arg-type]
                  )
                  for c in calls
                ):
                  param_eqs.append((ops.imul(dp, pnum), ops.imul(dp, ops.imul(pden, pq))))
                  break
      if param_eqs:
        sub_fn._param_eqs = param_eqs  # type: ignore[attr-defined]

    sub_fn._outline_summary = _build_outline_summary(sub_fn)  # type: ignore[attr-defined]


def _sink_exported_increfs(fn: ir.Function) -> bool:
  """Sink top-level ``Incref(buf)`` statements for returned/unreleased buffers to the end
  of ``fn.body`` (right before any trailing ``ReleaseScope``).

  Tree-mapped updates (e.g. ``par.tree_map`` AdamW leaf updates) emit an ``Incref``
  immediately after each leaf's ``IndexMap`` when returning from the leaf callable.
  Those interleaved ``Incref``s fragment identical layer-level update blocks into tiny
  3-4 statement pieces; sinking provably unreleased exported-result ``Incref``s exposes
  the full repeated layer structure to ``outline_repeated_blocks`` without changing
  refcount semantics (and avoids leaking returned buffers if a later ``Check`` fails).
  """
  body = fn.body
  if not any(isinstance(s, ir.Incref) for s in body):
    return False

  # Collect buffers that are directly exported in fn.results
  result_bufs: set[int] = set()
  for r in fn.results:
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      result_bufs.add(r.buf.uid)
    elif isinstance(r, ir.Var) and isinstance(r.type, BufType):
      result_bufs.add(r.uid)
  if not result_bufs:
    return False

  # Any buffer explicitly Released or involved in a BufType Assign (e.g. `keep_*` transfers)
  # or defined inside nested control flow is left untouched in place.
  unsafe_bufs: set[int] = set()
  top_defined: set[int] = set()
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      top_defined.add(p.buf.uid)
    elif isinstance(p, ir.Var) and isinstance(p.type, BufType):
      top_defined.add(p.uid)
  for s in body:
    if isinstance(s, ir.Alloc):
      if s.var.uid in top_defined:
        unsafe_bufs.add(s.var.uid)
      top_defined.add(s.var.uid)
    elif isinstance(s, ir.Assign) and isinstance(s.var.type, BufType):
      unsafe_bufs.add(s.var.uid)
      for x in ir.walk_expr(s.value):
        if isinstance(x, ir.Var) and isinstance(x.type, BufType):
          unsafe_bufs.add(x.uid)
    for sub in ir.walk_stmts([s]):
      if isinstance(sub, ir.Release):
        unsafe_bufs.add(sub.var.uid)
      elif isinstance(sub, ir.Assign) and isinstance(sub.var.type, BufType):
        unsafe_bufs.add(sub.var.uid)
        for x in ir.walk_expr(sub.value):
          if isinstance(x, ir.Var) and isinstance(x.type, BufType):
            unsafe_bufs.add(x.uid)

  # Find insertion point right before any trailing ReleaseScope statements
  tail_start = len(body)
  while tail_start > 0 and isinstance(body[tail_start - 1], ir.ReleaseScope):
    tail_start -= 1
  # If a non-trailing top-level ReleaseScope exists, do not sink across it
  if any(isinstance(s, ir.ReleaseScope) for s in body[:tail_start]):
    return False

  kept: list[ir.Stmt] = []
  sunk: list[ir.Stmt] = []
  for s in body[:tail_start]:
    if (
      isinstance(s, ir.Incref)
      and isinstance(s.buf, ir.Var)
      and s.buf.uid in result_bufs
      and s.buf.uid in top_defined
      and s.buf.uid not in unsafe_bufs
    ):
      sunk.append(s)
    else:
      kept.append(s)
  if not sunk:
    return False
  new_body = kept + sunk + body[tail_start:]
  if new_body == body:
    return False
  fn.body = new_body
  return True


def outline_repeated_blocks(fn: ir.Function, max_rounds: int = 8) -> bool:
  """Outline homogeneous repeated top-level blocks into ``fn.subfunctions``.

  Returns True if at least one repeated block was outlined.
  """
  if getattr(fn, "_is_subfunction", False) or len(fn.body) < 80:
    return False

  _sink_exported_increfs(fn)
  changed = False

  from .analysis import BufferInfo, IndexFacts

  # Outlining replaces spans with CallSub reusing existing variable/buffer UIDs without
  # mutating scalar SSA defs or creating new aliases, so lazy fn_facts and fn_binfo
  # remain sound across all rounds and both outlining stages (computed at most once).
  shared_facts: IndexFacts | None = None
  shared_binfo: BufferInfo | None = None

  def _outline_pass(
    *,
    rounds: int,
    min_len: int,
    anchor: int,
    min_heavy: int,
    min_occ: int,
    require_leaf_outputs: bool,
  ) -> bool:
    nonlocal shared_facts, shared_binfo
    pass_changed = False
    # Untouched statements keep their identity across rounds while outlined slices
    # are replaced by fresh CallSub objects, so read/write caches stay valid across rounds.
    write_cache: dict[int, tuple[ir.Stmt, tuple[frozenset[int], bool]]] = {}
    read_cache: dict[int, tuple[ir.Stmt, tuple[frozenset[int], frozenset[str]]]] = {}
    for _ in range(rounds):
      last_use, last_non_incref, first_def = _compute_liveness(fn)
      cand_groups = _find_candidate_span_groups(
        fn.body,
        min_len=min_len,
        anchor=anchor,
        last_use=last_use,
        min_heavy=min_heavy,
        min_occ=min_occ,
        write_cache=write_cache,
        read_cache=read_cache,
      )
      if not cand_groups:
        break

      fn_owned = {v.uid for v in fn.scope.owned}
      best_group = None
      best_gain = 0

      for spans in cand_groups[:12]:
        if len(spans) < min_occ:
          continue
        groups: dict[tuple, list[tuple[int, int, list[ir.Var], list[ir.Var], list[ir.Var]]]] = defaultdict(list)
        for start, end in spans:
          io = _slice_live_io(fn, start, end, fn_owned, last_use, first_def)
          if io is None:
            continue
          escaping, local_owned, defined_uids, _ = io
          if require_leaf_outputs and any(
            isinstance(v.type, BufType) and last_non_incref.get(v.uid, -1) >= end for v in escaping
          ):
            continue
          canon = _canonical_slice(fn.body[start:end], defined_uids, escaping, local_owned)
          if canon is None:
            continue
          key, free_vars = canon
          groups[key].append((start, end, free_vars, escaping, local_owned))

        for occs in groups.values():
          if len(occs) >= min_occ:
            if len(occs) == 2:
              # Skip outlining tiny 2-call fragments (<= 3 heavy ops) whose escaping
              # buffers are consumed downstream in the caller: outlining saves negligible
              # compile time while severing vertical/sibling fusion across CallSub.
              s0_c, e0_c, _, esc0_c, _ = occs[0]
              n_heavy = sum(1 for st in fn.body[s0_c:e0_c] if _is_heavy(st))
              if n_heavy <= 3 and any(
                isinstance(v.type, BufType) and last_use.get(v.uid, len(fn.body)) < len(fn.body) for v in esc0_c
              ):
                continue
            gain = (occs[0][1] - occs[0][0]) * (len(occs) - 1)
            if gain > best_gain:
              best_gain = gain
              best_group = occs
        if best_group is not None:
          break

      if best_group is None:
        break

      best_group.sort(key=lambda o: o[0])

      # Build one canonical sub-function from the first occurrence
      s0, e0, free0, esc0, own0 = best_group[0]
      sub_idx = len(fn.subfunctions)
      sub_scope = ir.Scope("function")
      sub_params = [ir.Var(v.name.rsplit("_", 1)[0], v.type) for v in free0]
      subst: dict[int, ir.Expr] = {v.uid: p for v, p in zip(free0, sub_params, strict=True)}
      cloner = clone.Cloner(subst=subst, home=None)
      sub_body = cloner.block(fn.body[s0:e0])
      _reparent_sub_scopes(sub_body, cloner, fn.scope, sub_scope)

      sub_results = [cloner.var(v) for v in esc0]
      sub_scope.owned = [cloner.var(v) for v in own0]

      # Propagate consistent dim_samples and dim_facts (including derived integer params
      # like `dim = B * T` or `head_dim = C // H`) to sub_fn params for optimal tiling/scheduling
      sub_dim_samples: dict[int, int] = {}
      sub_dim_facts: dict[int, tuple] = {}
      for p_idx, p in enumerate(sub_params):
        samples = {fn.dim_samples.get(occ[2][p_idx].uid) for occ in best_group}
        if len(samples) == 1:
          val = next(iter(samples))
          if val is not None:
            sub_dim_samples[p.uid] = val
        raw_entries = [fn.dim_facts.get(occ[2][p_idx].uid) for occ in best_group]
        if all(e is not None for e in raw_entries):
          uniq_entries = set(raw_entries)
          if len(uniq_entries) == 1:
            sub_dim_facts[p.uid] = raw_entries[0]  # type: ignore[assignment]
          else:
            all_guards: set[tuple] = set()
            infos: set = set()
            for e in raw_entries:
              assert e is not None
              if len(e) == 2:
                infos.add(e[0])
                all_guards.update(e[1])
              else:
                infos.add(e[2])
                all_guards.add(e)
            if len(infos) == 1 and all_guards:
              sub_dim_facts[p.uid] = (next(iter(infos)), tuple(sorted(all_guards, key=lambda g: (g[0], g[1]))))
        elif fn.dim_facts and not isinstance(p.type, BufType) and p.type.kind in "iu":
          if shared_facts is None:
            shared_facts = IndexFacts.from_function(fn)
          derived_infos: set = set()
          derived_guards: set[tuple] = set()
          all_known = True
          for occ in best_group:
            d_info, d_deps = shared_facts.dim_info(occ[2][p_idx])
            if d_info.is_top:
              all_known = False
              break
            derived_infos.add(d_info)
            derived_guards.update(d_deps)
          if all_known and len(derived_infos) == 1:
            sub_dim_facts[p.uid] = (
              next(iter(derived_infos)),
              tuple(sorted(derived_guards, key=lambda g: (g[0], g[1]))),
            )

      # Propagate proven buffer disjointness for BufType subfunction params when every
      # CallSub site passes a buffer provably non-aliasing every other BufType arg at that site.
      sub_disjoint_var_params: set[int] = set()
      buf_param_indices = [
        idx for idx, p in enumerate(sub_params) if isinstance(p, ir.Var) and isinstance(p.type, BufType)
      ]
      if len(buf_param_indices) == 1:
        sub_disjoint_var_params.add(sub_params[buf_param_indices[0]].uid)
      elif len(buf_param_indices) >= 2:
        if shared_binfo is None:
          shared_binfo = BufferInfo.analyze(fn)
        for p_idx in buf_param_indices:
          all_disjoint = True
          for occ in best_group:
            caller_v = occ[2][p_idx]
            for o_idx in buf_param_indices:
              if o_idx == p_idx:
                continue
              other_v = occ[2][o_idx]
              if caller_v.uid == other_v.uid or shared_binfo.may_alias({caller_v.uid}, {other_v.uid}):
                all_disjoint = False
                break
            if not all_disjoint:
              break
          if all_disjoint:
            sub_disjoint_var_params.add(sub_params[p_idx].uid)

      sub_fn = ir.Function(
        name=f"{fn.name}_block_{sub_idx}",
        params=sub_params,
        body=sub_body,
        results=sub_results,
        scope=sub_scope,
        loc=fn.loc,
        dim_facts=sub_dim_facts,
        dim_samples=sub_dim_samples,
        dim_guards=fn.dim_guards,
        disjoint_var_params=sub_disjoint_var_params,
      )
      sub_fn._is_subfunction = True  # type: ignore[attr-defined]
      fn.subfunctions.append(sub_fn)

      # Replace every occurrence in fn.body with CallSub and remove moved non-escaping temps from fn.scope.owned
      removed_owned_uids: set[int] = set()
      new_body: list[ir.Stmt] = []
      cursor = 0
      for start, end, free_vars, escaping, local_owned in best_group:
        new_body.extend(fn.body[cursor:start])
        new_body.append(ir.CallSub(sub_idx, tuple(free_vars), tuple(escaping)))
        removed_owned_uids.update(v.uid for v in local_owned)
        cursor = end
      new_body.extend(fn.body[cursor:])
      fn.body = new_body
      fn.scope.owned = [v for v in fn.scope.owned if v.uid not in removed_owned_uids]
      pass_changed = True
    return pass_changed

  # Stage 1: Full-layer / medium repeated blocks (Transformer fwd/bwd, multi-leaf AdamW blocks)
  changed |= _outline_pass(
    rounds=max_rounds,
    min_len=24,
    anchor=16,
    min_heavy=2,
    min_occ=2,
    require_leaf_outputs=False,
  )
  # Stage 2: High-frequency short leaf blocks (e.g. par.tree_map AdamW leaf updates whose
  # escaping buffers are only Incref'd/returned, so outlining never severs fusion).
  changed |= _outline_pass(
    rounds=4,
    min_len=2,
    anchor=2,
    min_heavy=1,
    min_occ=6,
    require_leaf_outputs=True,
  )

  if changed:
    _optimize_subfunction_params(fn)

  return changed
