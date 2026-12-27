"""Combine sibling index reductions along a virtual output axis.

Two or more maps may read one identical scalar factor while computing
independent outputs, even when their final extents differ. Place the output
domains next to each other along that axis. A lane loads the private factor
and stores to the destination for its interval. No concatenated array is
allocated. Existing IndexTile lowering can stage the shared factor normally.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ..syntax import ir, ops
from ..syntax.clone import defined, subst_expr
from .analysis import BufferInfo, IndexFacts, buffer_accesses
from .fusion import _alpha_expr_key
from .monoid_tile import _resolve_local
from .tiling import match


@dataclass
class Candidate:
  loop: ir.IndexMap
  reduce: ir.IndexReduce
  store: ir.Store
  value: ir.Prim
  index: ir.Expr
  axis_keys: tuple
  inputs: set[int]


def _candidate(loop, facts, locals_):
  shape = match(loop, facts.defs)
  if shape is None or len(shape.reduce.index) != 1 or len(shape.reduce.folds) != 1:
    return None
  red = shape.reduce
  fold = red.folds[0]
  if (
    red.pre
    or red.scope.owned
    or fold.carries
    or fold.combine
    or fold.op is None
    or not isinstance(fold.init, ir.Const)
    or fold.empty is not None
    or len(shape.after) != 1
    or not isinstance(shape.after[0], ir.Store)
  ):
    return None
  store = shape.after[0]
  if store.value is not fold.result or store.atomic or store.buf.uid not in locals_:
    return None
  defs = {}
  for stmt in (*shape.before, *red.body):
    if isinstance(stmt, ir.ReleaseScope) and not stmt.scope.owned:
      continue
    if not isinstance(stmt, ir.Assign) or stmt.var.uid in defs:
      return None
    defs[stmt.var.uid] = stmt.value
  value = _resolve_local(fold.value, defs)
  index = _resolve_local(store.index, defs)
  if not isinstance(value, ir.Prim) or len(value.args) != 2:
    return None
  nodes = [q for e in (index, value, *defs.values()) for q in ir.walk_expr(e)]
  if any(isinstance(e, ir.RtCall) for e in nodes):
    return None
  if any(isinstance(e, ir.Var) and e.uid in defs for expr in (index, value) for e in ir.walk_expr(expr)):
    return None
  coords = {v.uid: i for i, v in enumerate(loop.index + red.index)}
  keys = tuple(
    _alpha_expr_key(arg, coords, facts)
    if any(isinstance(v, ir.Load) for v in ir.walk_expr(arg))
    and not any(v is loop.index[-1] for v in ir.walk_expr(arg))
    else None
    for arg in value.args
  )
  if not any(keys):
    return None
  return Candidate(loop, red, store, value, index, keys, {e.buf.uid for e in nodes if isinstance(e, ir.Load)})


def _shared_side(group, nxt, facts, binfo):
  first = group[0]
  a, b = first.reduce.folds[0], nxt.reduce.folds[0]
  if (
    first.value.op != nxt.value.op
    or a.op != b.op
    or a.result.type is not b.result.type
    or tuple(e.type for e in first.value.args) != tuple(e.type for e in nxt.value.args)
    or not facts.same_expr(a.init, b.init)
    or first.reduce.parallel != nxt.reduce.parallel
    or not facts.same_shape(first.loop.shape[:-1], nxt.loop.shape[:-1])
    or not facts.same_shape(first.reduce.shape, nxt.reduce.shape)
    or any(
      binfo.may_alias({c.store.buf.uid}, nxt.inputs | {nxt.store.buf.uid})
      or binfo.may_alias({nxt.store.buf.uid}, c.inputs)
      for c in group
    )
  ):
    return None
  for idx, key in enumerate(nxt.axis_keys):
    if key is not None and all(c.axis_keys[idx] == key for c in group):
      return idx
  return None


def _combine(group, shared):
  first = group[0]
  loop, red = first.loop, first.reduce
  col = loop.index[-1]
  end = ops.ZERO
  choices, predicates, stores = [], [], []
  for c in group:
    binding = {v.uid: w for v, w in zip(c.loop.index + c.reduce.index, loop.index + red.index, strict=True)}
    binding[c.loop.index[-1].uid] = ops.isub(col, end)
    choices.append(subst_expr(c.value.args[1 - shared], binding))
    stores.append(ir.Store(c.store.buf, subst_expr(c.index, binding), red.folds[0].result))
    end = ops.iadd(end, c.loop.shape[-1])
    predicates.append(ops.cmp("lt", col, end))

  private = choices[-1]
  write = stores[-1]
  for predicate, choice, store in reversed(list(zip(predicates[:-1], choices[:-1], stores[:-1], strict=True))):
    private = ops.select(predicate, choice, private)
    write = ir.If(predicate, [store], [write])
  values = list(first.value.args)
  values[1 - shared] = private
  red.folds[0].value = ops.prim(first.value.op, tuple(values), first.value.type)
  red.body = []
  loop.shape = (*loop.shape[:-1], end)
  loop.body = [red, write, ir.ReleaseScope(loop.scope)]
  return loop


def _combine_virtual_k(group: list[Candidate]) -> ir.IndexMap:
  """Combine ``C = A_0 @ B_0 + A_1 @ B_1 + ...`` into one contraction over virtual ``K = sum(K_s)``."""
  first = group[0]
  loop, red = first.loop, first.reduce
  k_var = red.index[0]
  end = ops.ZERO
  lhs_choices, rhs_choices, predicates = [], [], []
  for c in group:
    binding = {v.uid: w for v, w in zip(c.loop.index, loop.index, strict=True)}
    binding[c.reduce.index[0].uid] = ops.isub(k_var, end)
    lhs_choices.append(subst_expr(c.value.args[0], binding))
    rhs_choices.append(subst_expr(c.value.args[1], binding))
    end = ops.iadd(end, c.reduce.shape[0])
    predicates.append(ops.cmp("lt", k_var, end))

  lhs_e = lhs_choices[-1]
  rhs_e = rhs_choices[-1]
  for pred, la, ra in reversed(list(zip(predicates[:-1], lhs_choices[:-1], rhs_choices[:-1], strict=True))):
    lhs_e = ops.select(pred, la, lhs_e)
    rhs_e = ops.select(pred, ra, rhs_e)
  red.shape = (end,)
  red.folds[0].value = ops.prim(first.value.op, (lhs_e, rhs_e), first.value.type)
  red.body = []
  loop.body = [red, ir.Store(first.store.buf, first.index, red.folds[0].result), ir.ReleaseScope(loop.scope)]
  return loop


def _stmt_used_vars(stmt: ir.Stmt) -> set[int]:
  return {e.uid for expr in ir.stmt_exprs(stmt) for e in ir.walk_expr(expr) if isinstance(e, ir.Var)}


def _has_rtcall(stmt: ir.Stmt) -> bool:
  return any(isinstance(e, ir.RtCall) for expr in ir.stmt_exprs(stmt) for e in ir.walk_expr(expr))


@dataclass
class _PendingGroup:
  candidates: list[Candidate]
  shared: int | None
  outputs: set[int]
  inputs: set[int]
  defs: set[int]
  used_vars: set[int]
  retains: list[ir.Incref]

  @classmethod
  def from_candidate(cls, c: Candidate) -> _PendingGroup:
    return cls(
      candidates=[c],
      shared=None,
      outputs={c.store.buf.uid},
      inputs=set(c.inputs),
      defs=set(defined([c.loop])),
      used_vars=_stmt_used_vars(c.loop),
      retains=[],
    )

  def add(self, c: Candidate, side: int) -> None:
    self.candidates.append(c)
    self.shared = side
    self.outputs.add(c.store.buf.uid)
    self.inputs.update(c.inputs)
    self.defs.update(defined([c.loop]))
    self.used_vars.update(_stmt_used_vars(c.loop))

  def conflicts(
    self,
    stmt: ir.Stmt,
    s_reads: set[int],
    s_writes: set[int],
    s_uses: set[int],
    s_defs: set[int],
    binfo: BufferInfo,
  ) -> bool:
    if isinstance(stmt, ir.Release):
      return binfo.may_alias(self.inputs | self.outputs, {stmt.var.uid})
    return (
      binfo.may_alias(self.outputs, s_reads | s_writes)
      or binfo.may_alias(self.inputs, s_writes)
      or bool(s_uses & self.defs)
      or bool(s_defs & self.used_vars)
    )


def _flatten_add(e: ir.Expr) -> list[ir.Expr]:
  if isinstance(e, ir.Prim) and e.op == "add" and len(e.args) == 2:
    return _flatten_add(e.args[0]) + _flatten_add(e.args[1])
  return [e]


def _rebuild_add(terms: list[ir.Expr], elt) -> ir.Expr:
  acc = terms[0]
  for t in terms[1:]:
    acc = ops.prim("add", (acc, t), elt)
  return acc


def _rewrite_summed_loads_expr(
  e: ir.Expr,
  keep_buf: ir.Var,
  group_uids: set[int],
  facts: IndexFacts,
  *,
  dry_run: bool,
  matched_counts: Counter[int],
) -> ir.Expr:
  if isinstance(e, ir.Prim) and e.op == "add" and len(e.args) == 2:
    terms = _flatten_add(e)
    # Recurse into non-matching sub-expressions first
    new_terms: list[ir.Expr] = []
    # Find loads belonging to group_uids directly in this add chain
    by_uid: dict[int, list[int]] = {u: [] for u in group_uids}
    for i, t in enumerate(terms):
      if isinstance(t, ir.Load) and t.buf.uid in group_uids:
        by_uid[t.buf.uid].append(i)
    consumed: set[int] = set()
    replacements: dict[int, ir.Expr] = {}
    if all(by_uid[u] for u in group_uids):
      # Match tuples of loads with equal index expressions
      keep_uid = keep_buf.uid
      other_uids = [u for u in group_uids if u != keep_uid]
      for k_idx in by_uid[keep_uid]:
        if k_idx in consumed:
          continue
        k_load = terms[k_idx]
        assert isinstance(k_load, ir.Load)
        chosen: list[int] = [k_idx]
        for ou in other_uids:
          hit = None
          for o_idx in by_uid[ou]:
            if o_idx in consumed:
              continue
            o_load = terms[o_idx]
            assert isinstance(o_load, ir.Load)
            if facts.same_expr(k_load.index, o_load.index):
              hit = o_idx
              break
          if hit is None:
            break
          chosen.append(hit)
        if len(chosen) == len(group_uids):
          for ci in chosen:
            consumed.add(ci)
            t_load = terms[ci]
            assert isinstance(t_load, ir.Load)
            matched_counts[t_load.buf.uid] += 1
          replacements[k_idx] = k_load
    for i, t in enumerate(terms):
      if i in replacements:
        new_terms.append(replacements[i])
      elif i in consumed:
        continue
      else:
        new_terms.append(
          _rewrite_summed_loads_expr(t, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
        )
    return e if dry_run else _rebuild_add(new_terms, e.type)
  if isinstance(e, ir.Prim):
    new_args = tuple(
      _rewrite_summed_loads_expr(a, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
      for a in e.args
    )
    return e if dry_run else ir.Prim(e.op, new_args, e.type)
  if isinstance(e, ir.Cast):
    nv = _rewrite_summed_loads_expr(e.arg, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
    return e if dry_run else ir.Cast(nv, e.type)
  if isinstance(e, ir.Load):
    ni = _rewrite_summed_loads_expr(
      e.index, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts
    )
    return e if dry_run else ir.Load(e.buf, ni)
  if isinstance(e, ir.RtCall):
    na = tuple(
      _rewrite_summed_loads_expr(a, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
      for a in e.args
    )
    return e if dry_run else ir.RtCall(e.name, na, e.type)
  return e


def _rewrite_summed_loads_block(
  stmts: list[ir.Stmt],
  keep_buf: ir.Var,
  group_uids: set[int],
  facts: IndexFacts,
  *,
  dry_run: bool,
  matched_counts: Counter[int],
) -> None:
  def rw_e(e: ir.Expr) -> ir.Expr:
    return _rewrite_summed_loads_expr(e, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)

  for s in stmts:
    if isinstance(s, ir.Assign):
      nv = rw_e(s.value)
      if not dry_run:
        s.value = nv
    elif isinstance(s, ir.Store):
      ni, nv = rw_e(s.index), rw_e(s.value)
      if not dry_run:
        s.index, s.value = ni, nv
    elif isinstance(s, ir.Check):
      nc = rw_e(s.cond)
      na = tuple(rw_e(a) for a in s.args)
      if not dry_run:
        s.cond, s.args = nc, na
    elif isinstance(s, ir.IndexMap):
      _rewrite_summed_loads_block(s.body, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
    elif isinstance(s, ir.IndexReduce):
      _rewrite_summed_loads_block(s.body, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
      if s.pre:
        _rewrite_summed_loads_block(s.pre, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
      for f in s.folds:
        nv = rw_e(f.value)
        if not dry_run:
          f.value = nv
    elif isinstance(s, ir.IndexFilter):
      _rewrite_summed_loads_block(s.body, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
      nk = rw_e(s.keep)
      if not dry_run:
        s.keep = nk
    elif isinstance(s, ir.IndexScan):
      _rewrite_summed_loads_block(s.body, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
      nv = rw_e(s.fold.value)
      if not dry_run:
        s.fold.value = nv
      for cy in s.fold.carries:
        ncv = rw_e(cy.value)
        if not dry_run:
          cy.value = ncv
      _rewrite_summed_loads_block(s.emit, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
    elif isinstance(s, ir.IndexScatter):
      _rewrite_summed_loads_block(s.body, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
      nt = rw_e(s.target)
      nw = None if s.where is None else rw_e(s.where)
      if not dry_run:
        s.target, s.where = nt, nw
      for u in s.updates:
        nv = rw_e(u.value)
        nut = None if u.target is None else rw_e(u.target)
        if not dry_run:
          u.value = nv
          u.target = nut
    elif isinstance(s, (ir.ForRange, ir.While)):
      for blk in ir.sub_blocks(s):
        _rewrite_summed_loads_block(blk, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
    elif isinstance(s, ir.If):
      nc = rw_e(s.cond)
      if not dry_run:
        s.cond = nc
      _rewrite_summed_loads_block(s.then, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
      _rewrite_summed_loads_block(s.orelse, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)
    elif isinstance(s, ir.IndexExpand):
      for blk in ir.sub_blocks(s):
        _rewrite_summed_loads_block(blk, keep_buf, group_uids, facts, dry_run=dry_run, matched_counts=matched_counts)


def _fuse_summed_contractions(
  fn: ir.Function, *, facts: IndexFacts | None = None, binfo: BufferInfo | None = None
) -> None:
  """Combine ``C_0 = A_0 @ B_0; C_1 = A_1 @ B_1; ...`` when only read as ``C_0[idx] + C_1[idx] + ...``."""
  if sum(1 for s in fn.body if isinstance(s, ir.IndexMap)) < 2:
    return
  if facts is None:
    facts = IndexFacts.from_function(fn)
  if binfo is None:
    binfo = BufferInfo.analyze(fn)
  assignments = Counter(s.var.uid for s in ir.walk_stmts(fn.body) if isinstance(s, ir.Assign))

  # Collect top-level add-mul contraction candidates that are local, non-escaping, single-write.
  cands_at: dict[int, Candidate] = {}
  for idx, stmt in enumerate(fn.body):
    c = _candidate(stmt, facts, binfo.local_allocs)
    if c is None:
      continue
    fold = c.reduce.folds[0]
    if (
      c.value.op != "mul"
      or fold.op != "add"
      or not (isinstance(fold.init, ir.Const) and float(fold.init.value) == 0.0)
      or c.store.buf.uid in binfo.escapes
      or binfo.store_counts.get(c.store.buf.uid, 0) != 1
      or binfo.readers.get(c.store.buf.uid, 0) == 0
      or binfo.may_alias({c.store.buf.uid}, c.inputs)
    ):
      continue
    cands_at[idx] = c
  if len(cands_at) < 2:
    return

  # Group mutually independent candidates that share output shape and output element type
  # and have no conflicting statements between first and last member.
  used_indices: set[int] = set()
  dead_bufs: set[int] = set()
  removals: set[int] = set()
  replacements: dict[int, ir.IndexMap] = {}

  sorted_idxs = sorted(cands_at)
  for pos_i, i in enumerate(sorted_idxs):
    if i in used_indices:
      continue
    c0 = cands_at[i]
    rc0 = binfo.readers.get(c0.store.buf.uid, 0)
    group_idxs = [i]
    group_cands = [c0]
    g_outputs = {c0.store.buf.uid}
    g_inputs = set(c0.inputs)
    g_defs = set(defined([c0.loop]))
    g_uses = _stmt_used_vars(c0.loop)

    for j in sorted_idxs[pos_i + 1 :]:
      if j in used_indices or len(group_cands) >= 8:
        break
      cj = cands_at[j]
      # Verify intervening statements from group_idxs[-1]+1 .. j-1 do not conflict with group
      conflict_between = False
      for mid in range(group_idxs[-1] + 1, j):
        ms = fn.body[mid]
        if isinstance(ms, (ir.ForRange, ir.While, ir.If, ir.ReleaseScope)) or _has_rtcall(ms):
          conflict_between = True
          break
        if isinstance(ms, ir.Assign) and (isinstance(ms.var.type, ir.BufType) or assignments[ms.var.uid] != 1):
          conflict_between = True
          break
        sr, sw = buffer_accesses([ms])
        su = _stmt_used_vars(ms)
        sd = set(defined([ms]))
        if isinstance(ms, ir.Release) and binfo.may_alias(g_inputs | g_outputs, {ms.var.uid}):
          conflict_between = True
          break
        if binfo.may_alias(g_outputs, sr | sw) or binfo.may_alias(g_inputs, sw) or (su & g_defs) or (sd & g_uses):
          conflict_between = True
          break
      if conflict_between:
        break
      # Check if cj can join this sum group
      if (
        binfo.readers.get(cj.store.buf.uid, 0) != rc0
        or cj.store.buf.type.elt is not c0.store.buf.type.elt
        or cj.reduce.parallel != c0.reduce.parallel
        or tuple(e.type for e in cj.value.args) != tuple(e.type for e in c0.value.args)
        or not facts.same_shape(cj.loop.shape, c0.loop.shape)
      ):
        continue
      # Check same store index modulo loop index renaming
      ren = {v.uid: w for v, w in zip(cj.loop.index, c0.loop.index, strict=True)}
      if not facts.same_expr(subst_expr(cj.index, ren), c0.index):
        continue
      # Check no aliasing with group
      if binfo.may_alias(g_outputs, cj.inputs | {cj.store.buf.uid}) or binfo.may_alias({cj.store.buf.uid}, g_inputs):
        continue
      group_idxs.append(j)
      group_cands.append(cj)
      g_outputs.add(cj.store.buf.uid)
      g_inputs.update(cj.inputs)
      g_defs.update(defined([cj.loop]))
      g_uses.update(_stmt_used_vars(cj.loop))

    if len(group_cands) < 2:
      continue

    # Dry-run verify that EVERY read of every buffer in g_outputs across fn.body
    # occurs inside a full matched sum chain at identical indices!
    matched: Counter[int] = Counter()
    _rewrite_summed_loads_block(fn.body, c0.store.buf, g_outputs, facts, dry_run=True, matched_counts=matched)
    if not all(matched[u] == rc0 for u in g_outputs):
      continue

    # Perform rewrite: emit combined virtual-K contraction at group_idxs[-1], drop earlier members
    _rewrite_summed_loads_block(fn.body, c0.store.buf, g_outputs, facts, dry_run=False, matched_counts=Counter())
    combined = _combine_virtual_k(group_cands)
    replacements[group_idxs[-1]] = combined
    for gi in group_idxs[:-1]:
      removals.add(gi)
    used_indices.update(group_idxs)
    for c_drop in group_cands[1:]:
      dead_bufs.add(c_drop.store.buf.uid)

  if not replacements:
    return

  new_body: list[ir.Stmt] = []
  for idx, stmt in enumerate(fn.body):
    if idx in removals:
      continue
    if idx in replacements:
      new_body.append(replacements[idx])
      continue
    if isinstance(stmt, ir.Alloc) and stmt.var.uid in dead_bufs:
      continue
    if isinstance(stmt, ir.Release) and stmt.var.uid in dead_bufs:
      continue
    if isinstance(stmt, ir.Incref) and isinstance(stmt.buf, ir.Var) and stmt.buf.uid in dead_bufs:
      continue
    new_body.append(stmt)
  fn.body = new_body
  fn.scope.owned[:] = [v for v in fn.scope.owned if v.uid not in dead_bufs]


def _collapse_in_map_summed_reduces(fn: ir.Function) -> None:
  """Collapse ``map i, j: r0 = reduce(a0*b0); r1 = reduce(a1*b1); out[i,j] = r0 + r1`` into one virtual-K reduce."""
  for stmt in fn.body:
    if not isinstance(stmt, ir.IndexMap) or stmt.ordered or len(stmt.shape) < 2 or stmt.scope.owned:
      continue
    body = [t for t in stmt.body if not (isinstance(t, ir.ReleaseScope) and t.scope is stmt.scope)]
    reds = [t for t in body if isinstance(t, ir.IndexReduce)]
    if len(reds) < 2 or len(reds) > 8:
      continue
    if any(not isinstance(t, (ir.Assign, ir.Comment, ir.IndexReduce, ir.Store)) for t in body):
      continue
    stores = [t for t in body if isinstance(t, ir.Store)]
    if len(stores) != 1 or body[-1] is not stores[0]:
      continue
    st = stores[0]
    if st.atomic is not None:
      continue

    # Collect local defs and validate every IndexReduce is a pure 1D add-mul contraction
    defs: dict[int, ir.Expr] = {}
    ok = True
    for t in body:
      if isinstance(t, ir.Assign):
        if t.var.uid in defs or isinstance(t.var.type, ir.BufType):
          ok = False
          break
        defs[t.var.uid] = t.value
    if not ok:
      continue

    terms_data: list[tuple[ir.IndexReduce, ir.Expr, ir.Expr]] = []
    first_type = None
    first_arg_types = None
    for red in reds:
      if len(red.shape) != 1 or len(red.folds) != 1 or red.pre or red.where is not None or red.scope.owned:
        ok = False
        break
      fold = red.folds[0]
      if (
        fold.op != "add"
        or fold.carries
        or fold.combine
        or fold.empty is not None
        or not (isinstance(fold.init, ir.Const) and float(fold.init.value) == 0.0)
      ):
        ok = False
        break
      rdefs = dict(defs)
      for rs in red.body:
        if isinstance(rs, ir.ReleaseScope) and not rs.scope.owned:
          continue
        if not isinstance(rs, ir.Assign) or rs.var.uid in rdefs:
          ok = False
          break
        rdefs[rs.var.uid] = rs.value
      if not ok:
        break
      val = _resolve_local(fold.value, rdefs)
      if not isinstance(val, ir.Prim) or val.op != "mul" or len(val.args) != 2:
        ok = False
        break
      if any(isinstance(e, ir.RtCall) for e in ir.walk_expr(val)):
        ok = False
        break
      if any(isinstance(e, ir.Var) and e.uid in rdefs for e in ir.walk_expr(val)):
        ok = False
        break
      if first_type is None:
        first_type = fold.result.type
        first_arg_types = tuple(a.type for a in val.args)
      elif fold.result.type is not first_type or tuple(a.type for a in val.args) != first_arg_types:
        ok = False
        break
      terms_data.append((red, val.args[0], val.args[1]))
    if not ok or first_type is None:
      continue

    # Verify store.value is strictly the sum of all red.folds[0].result variables (and none used elsewhere)
    st_val = _resolve_local(st.value, defs)
    st_idx = _resolve_local(st.index, defs)
    if any(isinstance(e, ir.Var) and e.uid in defs for e in ir.walk_expr(st_idx)):
      continue
    add_terms = _flatten_add(st_val)
    red_res_uids = [r.folds[0].result.uid for r, _, _ in terms_data]
    if len(add_terms) != len(red_res_uids) or not all(isinstance(t, ir.Var) for t in add_terms):
      continue
    if set(t.uid for t in add_terms) != set(red_res_uids):
      continue
    # Ensure none of red_res_uids are used inside another reduce or store.index
    res_set = set(red_res_uids)
    if any(isinstance(e, ir.Var) and e.uid in res_set for e in ir.walk_expr(st_idx)):
      continue
    if any(
      isinstance(e, ir.Var) and e.uid in res_set
      for _, la, ra in terms_data
      for e in (*ir.walk_expr(la), *ir.walk_expr(ra))
    ):
      continue

    # Combine into a single virtual-K IndexReduce!
    base_red = terms_data[0][0]
    k_var = base_red.index[0]
    end = ops.ZERO
    lhs_choices, rhs_choices, predicates = [], [], []
    for red, la, ra in terms_data:
      binding = {red.index[0].uid: ops.isub(k_var, end)}
      lhs_choices.append(subst_expr(la, binding))
      rhs_choices.append(subst_expr(ra, binding))
      end = ops.iadd(end, red.shape[0])
      predicates.append(ops.cmp("lt", k_var, end))
    lhs_e = lhs_choices[-1]
    rhs_e = rhs_choices[-1]
    for pred, la, ra in reversed(list(zip(predicates[:-1], lhs_choices[:-1], rhs_choices[:-1], strict=True))):
      lhs_e = ops.select(pred, la, lhs_e)
      rhs_e = ops.select(pred, ra, rhs_e)
    base_red.shape = (end,)
    base_red.folds[0].value = ops.prim("mul", (lhs_e, rhs_e), first_type)
    base_red.body = []
    stmt.body = [
      base_red,
      ir.Store(st.buf, st_idx, base_red.folds[0].result),
      ir.ReleaseScope(stmt.scope),
    ]


def fuse_shared_factors(fn, options, ctx=None):
  if not options.fusion or not options.tiling or getattr(options.target, "kind", None) != "cuda":
    return
  # On TF32 Tensor Cores, cuBLAS dense_gemm outperforms select-branching virtual-axis WMMA
  # when fusing separate dense backward contractions across interleaved statements; keep
  # adjacent sibling fusion and in-map summed-reduce collapse active in all modes, and enable
  # cross-statement multi-group N-axis + virtual-K sum fusion on FP32 (non-tensor-core) paths.
  aggressive_multi = not getattr(options, "tensor_cores", False)
  before = tuple(id(s) for s in ir.walk_stmts(fn.body)) if ctx is not None else ()
  facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
  assignments = Counter(s.var.uid for s in ir.walk_stmts(fn.body) if isinstance(s, ir.Assign))
  out: list[ir.Stmt] = []
  pending: list[_PendingGroup] = []

  def flush_one(g: _PendingGroup) -> None:
    out.append(_combine(g.candidates, g.shared) if len(g.candidates) > 1 else g.candidates[0].loop)
    out.extend(g.retains)

  def flush_all() -> None:
    for g in pending:
      flush_one(g)
    pending.clear()

  def flush_conflicting(stmt: ir.Stmt, sr: set[int], sw: set[int], su: set[int], sd: set[int]) -> None:
    keep: list[_PendingGroup] = []
    for g in pending:
      if g.conflicts(stmt, sr, sw, su, sd, binfo):
        flush_one(g)
      else:
        keep.append(g)
    pending[:] = keep

  for stmt in fn.body:
    if isinstance(stmt, ir.Incref):
      attached = False
      if isinstance(stmt.buf, ir.Var):
        for g in pending:
          if stmt.buf.uid in g.outputs:
            g.retains.append(stmt)
            attached = True
            break
      if not attached:
        out.append(stmt)
      continue

    if isinstance(stmt, (ir.ForRange, ir.While, ir.If, ir.ReleaseScope)) or _has_rtcall(stmt):
      flush_all()
      out.append(stmt)
      continue

    sr, sw = buffer_accesses([stmt])
    su = _stmt_used_vars(stmt)
    sd = set(defined([stmt]))

    # Pure scalar setup / independent allocations / checks may pass non-conflicting groups.
    if (
      isinstance(stmt, (ir.Comment, ir.Assign, ir.Alloc, ir.Check))
      and not sr
      and not sw
      and not (
        isinstance(stmt, ir.Assign) and (isinstance(stmt.var.type, ir.BufType) or assignments[stmt.var.uid] != 1)
      )
    ):
      flush_conflicting(stmt, sr, sw, su, sd)
      out.append(stmt)
      continue

    candidate = _candidate(stmt, facts, binfo.local_allocs)
    if candidate is None or binfo.may_alias({candidate.store.buf.uid}, candidate.inputs):
      if aggressive_multi:
        flush_conflicting(stmt, sr, sw, su, sd)
      else:
        flush_all()
      out.append(stmt)
      continue

    flush_conflicting(stmt, sr, sw, su, sd)
    matched_group = None
    for g in pending:
      if len(g.candidates) < 8:
        side = _shared_side(g.candidates, candidate, facts, binfo)
        if side is not None:
          g.add(candidate, side)
          matched_group = g
          break
    if matched_group is None:
      if not aggressive_multi:
        flush_all()
      elif len(pending) >= 8:
        flush_one(pending.pop(0))
      pending.append(_PendingGroup.from_candidate(candidate))

  flush_all()
  body_changed = len(out) != len(fn.body) or any(a is not b for a, b in zip(out, fn.body))
  fn.body = out
  if aggressive_multi:
    _fuse_summed_contractions(fn, facts=None if body_changed else facts, binfo=None if body_changed else binfo)
  _collapse_in_map_summed_reduces(fn)
  if ctx is not None and tuple(id(s) for s in ir.walk_stmts(fn.body)) != before:
    ctx.notify_block_changed()
