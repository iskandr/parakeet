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

from ..ndtypes import BufType
from ..syntax import clone, ir


def _coarse_tag(s: ir.Stmt) -> tuple:
  """Fast structural fingerprint for a single top-level statement."""
  if isinstance(s, ir.IndexMap):
    has_red = any(isinstance(t, ir.IndexReduce) for t in s.body)
    has_scan = any(isinstance(t, ir.IndexScan) for t in s.body)
    return ("IndexMap", len(s.shape), s.ordered, s.parallel, len(s.body), has_red, has_scan)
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
    return ("Check", s.err.exc, s.err.fmt, len(s.args))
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


def _compute_last_use(fn: ir.Function) -> dict[int, int]:
  """Single O(N) pass mapping each variable uid to the largest top-level statement index that reads it.

  Variables referenced in ``fn.results`` receive index ``len(fn.body)``.
  """
  last_use: dict[int, int] = {}
  for idx, top_stmt in enumerate(fn.body):
    for s in ir.walk_stmts([top_stmt]):
      if isinstance(s, ir.Release):
        last_use[s.var.uid] = idx
      for e in ir.stmt_exprs(s):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var):
            last_use[x.uid] = idx
  n = len(fn.body)
  for r in fn.results:
    if isinstance(r, ir.Expr):
      for x in ir.walk_expr(r):
        if isinstance(x, ir.Var):
          last_use[x.uid] = n
    elif isinstance(r, ir.ArrayResult):
      for e in (r.buf, r.offset, *r.shape, *r.strides):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var):
            last_use[x.uid] = n
  return last_use


def _compute_first_def(fn: ir.Function) -> dict[int, int]:
  """Single O(N) pass mapping each variable uid to its first defining statement index (-1 for params)."""
  first_def: dict[int, int] = {}
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      for v in (p.buf, p.offset, *p.shape, *(p.strides or ())):
        first_def.setdefault(v.uid, -1)
    elif isinstance(p, ir.Var):
      first_def.setdefault(p.uid, -1)
  for idx, top_stmt in enumerate(fn.body):
    for s in ir.walk_stmts([top_stmt]):
      for v in ir.stmt_defs(s):
        first_def.setdefault(v.uid, idx)
  return first_def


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
  # Owned buffers created inside the slice that do NOT escape move to sub_fn.scope.owned
  local_owned = [v for v in top_defs if v.uid in fn_owned and v.uid not in escaping_uids]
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
    if isinstance(e, ir.Var):
      return vkey(e)
    if isinstance(e, ir.Const):
      val = e.value
      if isinstance(val, float):
        tag = ("nan",) if math.isnan(val) else (val, math.copysign(1.0, val))
        return ("C", e.type, tag)
      return ("C", e.type, type(val), val)
    if isinstance(e, ir.Prim):
      return ("P", e.op, e.type, tuple(ekey(a) for a in e.args))
    if isinstance(e, ir.Cast):
      return ("K", e.type, ekey(e.arg))
    if isinstance(e, ir.Load):
      return ("Ld", vkey(e.buf), ekey(e.index))
    if isinstance(e, ir.RtCall):
      return ("Rt", e.name, e.pure, e.type, tuple(ekey(a) for a in e.args))
    if isinstance(e, ir.Null):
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
        out.append(("Ch", ekey(s.cond), s.err.exc, s.err.fmt, tuple(ekey(a) for a in s.args)))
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
            tuple((vkey(u.buf), u.op, ekey(u.value)) for u in s.updates),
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
        return ("UNSUPPORTED", id(s))
    return tuple(out)

  body_key = bkey(stmts)
  if any(isinstance(item, tuple) and item and item[0] == "UNSUPPORTED" for item in body_key):
    return None
  # Include escaping output slots and local owned slots so every occurrence has identical I/O & ownership
  esc_key = tuple(vkey(v) for v in escaping)
  own_key = tuple(vkey(v) for v in local_owned)
  return (body_key, esc_key, own_key), free


def _find_best_candidate_spans(
  stmts: list[ir.Stmt],
  min_len: int = 24,
  anchor: int = 16,
) -> list[tuple[int, int]]:
  """Find the highest-savings non-overlapping repeated coarse-tag spans in ``stmts``."""
  n = len(stmts)
  if n < min_len * 2:
    return []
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

  best_score = 0
  best_spans: list[tuple[int, int]] = []
  seen_groups: set[tuple[int, ...]] = set()

  # Inspect top-frequency anchors (sorted by count descending, bounded for O(N) runtime)
  candidates = [(pos, len(pos)) for pos in by_anchor.values() if len(pos) >= 2]
  candidates.sort(key=lambda item: -item[1])
  for raw_positions, _ in candidates[:24]:
    # Greedily keep non-overlapping anchor starts spaced by >= min_len
    positions: list[int] = []
    for p in raw_positions:
      if not positions or p >= positions[-1] + min_len:
        positions.append(p)
    if len(positions) < 2:
      continue
    # Expand left and right as far as all positions match coarse tags without overlapping
    back = 0
    while True:
      if positions[0] - back - 1 < 0:
        break
      t0 = tags[positions[0] - back - 1]
      if not safe_top[positions[0] - back - 1]:
        break
      ok = True
      for idx, p in enumerate(positions):
        pos = p - back - 1
        if not safe_top[pos] or tags[pos] != t0:
          ok = False
          break
        if idx > 0 and pos < positions[idx - 1] + anchor:
          ok = False
          break
      if not ok:
        break
      back += 1

    fwd = anchor
    while True:
      if positions[-1] + fwd >= n:
        break
      t0 = tags[positions[0] + fwd]
      if not safe_top[positions[0] + fwd]:
        break
      ok = True
      for idx, p in enumerate(positions):
        pos = p + fwd
        if pos >= n or not safe_top[pos] or tags[pos] != t0:
          ok = False
          break
        if idx + 1 < len(positions) and pos >= positions[idx + 1] - back:
          ok = False
          break
      if not ok:
        break
      fwd += 1

    span_len = back + fwd
    if span_len < min_len:
      continue
    spans = [(p - back, p + fwd) for p in positions]
    # Require >= 2 heavy operators in the block
    s0, e0 = spans[0]
    if h_pref[e0] - h_pref[s0] < 2:
      continue
    sig = tuple(s for s, _ in spans)
    if sig in seen_groups:
      continue
    seen_groups.add(sig)
    score = span_len * (len(spans) - 1)
    if score > best_score:
      best_score = score
      best_spans = spans

  return best_spans


def outline_repeated_blocks(fn: ir.Function, max_rounds: int = 6) -> bool:
  """Outline homogeneous repeated top-level blocks into ``fn.subfunctions``.

  Returns True if at least one repeated block was outlined.
  """
  if getattr(fn, "_is_subfunction", False) or len(fn.body) < 80:
    return False

  changed = False
  for _ in range(max_rounds):
    spans = _find_best_candidate_spans(fn.body)
    if len(spans) < 2:
      break

    fn_owned = {v.uid for v in fn.scope.owned}
    last_use = _compute_last_use(fn)
    first_def = _compute_first_def(fn)
    groups: dict[tuple, list[tuple[int, int, list[ir.Var], list[ir.Var], list[ir.Var]]]] = defaultdict(list)

    for start, end in spans:
      io = _slice_live_io(fn, start, end, fn_owned, last_use, first_def)
      if io is None:
        continue
      escaping, local_owned, defined_uids, _ = io
      canon = _canonical_slice(fn.body[start:end], defined_uids, escaping, local_owned)
      if canon is None:
        continue
      key, free_vars = canon
      groups[key].append((start, end, free_vars, escaping, local_owned))

    # Pick the largest valid equivalence class with >= 2 occurrences
    best_group = None
    best_gain = 0
    for occs in groups.values():
      if len(occs) >= 2:
        gain = (occs[0][1] - occs[0][0]) * (len(occs) - 1)
        if gain > best_gain:
          best_gain = gain
          best_group = occs
    if best_group is None:
      break

    # Build one canonical sub-function from the first occurrence
    s0, e0, free0, esc0, own0 = best_group[0]
    sub_idx = len(fn.subfunctions)
    sub_scope = ir.Scope("function")
    sub_params = [ir.Var(v.name.rsplit("_", 1)[0], v.type) for v in free0]
    subst: dict[int, ir.Expr] = {v.uid: p for v, p in zip(free0, sub_params, strict=True)}
    cloner = clone.Cloner(subst=subst, home=None)
    sub_body = cloner.block(fn.body[s0:e0])
    # Re-parent ALL nested scopes & home pointers recursively so nothing points back to fn.scope
    scope_map: dict[int, ir.Scope] = dict(cloner.scopes)
    scope_map[id(fn.scope)] = sub_scope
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

    sub_results = [cloner.var(v) for v in esc0]
    sub_scope.owned = [cloner.var(v) for v in own0]

    # Propagate consistent dim_samples to sub_fn params for optimal tiling/scheduling
    sub_dim_samples: dict[int, int] = {}
    for p_idx, p in enumerate(sub_params):
      samples = {fn.dim_samples.get(occ[2][p_idx].uid) for occ in best_group}
      if len(samples) == 1:
        val = next(iter(samples))
        if val is not None:
          sub_dim_samples[p.uid] = val

    sub_fn = ir.Function(
      name=f"{fn.name}_block_{sub_idx}",
      params=sub_params,
      body=sub_body,
      results=sub_results,
      scope=sub_scope,
      loc=fn.loc,
      dim_samples=sub_dim_samples,
    )
    sub_fn._is_subfunction = True  # type: ignore[attr-defined]
    fn.subfunctions.append(sub_fn)

    # Replace every occurrence in fn.body with CallSub and remove moved non-escaping temps from fn.scope.owned
    removed_owned_uids: set[int] = set()
    new_body: list[ir.Stmt] = []
    cursor = 0
    for start, end, free_vars, escaping, local_owned in sorted(best_group, key=lambda o: o[0]):
      new_body.extend(fn.body[cursor:start])
      new_body.append(ir.CallSub(sub_idx, tuple(free_vars), tuple(escaping)))
      removed_owned_uids.update(v.uid for v in local_owned)
      cursor = end
    new_body.extend(fn.body[cursor:])
    fn.body = new_body
    fn.scope.owned = [v for v in fn.scope.owned if v.uid not in removed_owned_uids]
    changed = True

  return changed
