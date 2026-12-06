"""Distribute a map of structured folds over rectangular tiles.

A query strip owns its summaries. For each consecutive reference tile: evaluate
the score map in register tiles, fold each row into a partial summary, then
merge that partial on the right. The score and merge are cloned from the IR.
"""

from dataclasses import dataclass

from ..syntax import ir, ops
from ..syntax.clone import Cloner, defined
from ..syntax.ops import ONE, ZERO, I, cmp, iadd, idiv, imod, imul, iprod
from ..target import choose_tile_config
from . import lowering, normalize, tiling
from .algebraic_properties import CoupledGroupLaw, analyze_combiner_ir, infer_fold_sign_fields
from .analysis import BufferInfo, IndexFacts, buffer_accesses, is_pure_expr
from .tiling import UNROLL_I, UNROLL_J

ROWS = 16
COLUMNS = 128

_KNOWN_ASSOC_OPS = frozenset(
  {"add", "mul", "min", "max", "and", "or", "bitand", "bitor", "bitxor", "argmin", "argmax", "topk"}
)


def _fold_associative_laws(
  fold: ir.Fold, body: list[ir.Stmt] | tuple[ir.Stmt, ...] = ()
) -> tuple[bool, tuple[CoupledGroupLaw, ...]]:
  """Verify associativity of ``fold`` via :func:`analyze_combiner_ir` and proven built-in monoids."""
  fields = (fold, *fold.carries)
  laws: tuple[CoupledGroupLaw, ...] = ()
  try:
    pos_f, nn_f = infer_fold_sign_fields([f.value for f in fields], body, [f.init for f in fields])
    laws = analyze_combiner_ir(
      fold.combine,
      [f.a for f in fields],
      [f.b for f in fields],
      [f.combined for f in fields],
      positive_fields=pos_f,
      nonneg_fields=nn_f,
    )
  except Exception:  # noqa: BLE001
    laws = ()
  if laws and all(law.associative for law in laws):
    return True, laws
  if any(not law.associative and law.counterexample is not None for law in laws):
    return False, laws
  if fold.op in _KNOWN_ASSOC_OPS:
    return True, laws
  return False, laws


def _unravel_exprs(
  flat: ir.Expr, shape: tuple[ir.Expr, ...], targets: tuple[ir.Var, ...]
) -> tuple[dict[int, ir.Expr], list[ir.Stmt]]:
  """Map ``targets`` to row-major coordinates of ``flat`` within ``shape``."""
  if len(shape) == 1:
    return {targets[0].uid: flat}, []
  strides: list[ir.Expr] = [ONE] * len(shape)
  for k in range(len(shape) - 2, -1, -1):
    strides[k] = imul(strides[k + 1], shape[k + 1])
  mapping: dict[int, ir.Expr] = {}
  stmts: list[ir.Stmt] = []
  rem: ir.Expr = flat
  for k, (_dim, stride, tgt) in enumerate(zip(shape, strides, targets)):
    coord = ir.Var(f"ref_c{k}", I)
    if k == len(shape) - 1:
      stmts.append(ir.Assign(coord, rem))
    else:
      stmts.append(ir.Assign(coord, idiv(rem, stride)))
      next_rem = ir.Var(f"ref_rem{k}", I)
      stmts.append(ir.Assign(next_rem, imod(rem, stride)))
      rem = next_rem
    mapping[tgt.uid] = coord
  return mapping, stmts


def _depends(exprs, ids):
  """Return ``True`` if any expression in ``exprs`` references a variable UID in ``ids``."""
  return any(isinstance(v, ir.Var) and v.uid in ids for e in exprs for v in ir.walk_expr(e))


def _split(block, kind):
  """Split ``block`` around the unique statement of type ``kind``, or return ``None``."""
  hits = [k for k, s in enumerate(block) if isinstance(s, kind)]
  if len(hits) == 1:
    k = hits[0]
    return block[:k], block[k], block[k + 1 :]
  return None


def _scalar_code(block):
  """Return ``True`` if ``block`` consists solely of pure non-buffer scalar assignments."""
  return all(
    isinstance(s, ir.Assign) and not isinstance(s.var.type, ir.BufType) and is_pure_expr(s.value) for s in block
  )


def _pure_output_code(block):
  """Allow pure scalar Assigns, pure scalar Ifs (e.g. seeded fold merge), and top-level Stores."""
  for s in block:
    if isinstance(s, ir.Store):
      continue
    if isinstance(s, ir.If):
      if any(isinstance(t, ir.Store) for t in ir.walk_stmts(s.then + s.orelse)):
        return False
      if not is_pure_expr(s.cond) or not _pure_output_code(s.then) or not _pure_output_code(s.orelse):
        return False
    elif not _scalar_code([s]):
      return False
  return True


@dataclass
class ScoreProgram:
  """Pairwise score IR slice cached per ``(query, ref)`` tile, plus optional epilogue ``lift``."""

  body: list
  value: ir.Expr
  lift: list | None

  def tile_fold(self, fold, cloner, tile_value):
    """Read the cached score and reconstruct all dependent state fields."""
    if self.lift is None:
      partial = cloner.fold(fold)
      partial.value = tile_value
      return [], partial
    cloner.m[self.value.uid] = tile_value
    body = cloner.block(self.lift)
    return body, cloner.fold(fold)


def _match(rows, info, *, only_uncarried: bool = False):
  """Find a rectangular, single-use score and a regroupable row reduction."""
  if len(rows.shape) < 1 or rows.ordered or rows.scope.owned:
    return None
  parts = _split(
    [s for s in rows.body if not (isinstance(s, ir.ReleaseScope) and s.scope is rows.scope)], ir.IndexReduce
  )
  if parts is None:
    return None
  before, refs, outputs = parts
  if len(refs.shape) < 1 or refs.pre or refs.where is not None or refs.scope.owned or len(refs.folds) != 1:
    return None
  fold = refs.folds[0]
  if only_uncarried and fold.carries:
    return None
  scalar_merge = all(isinstance(s, ir.If) or _scalar_code([s]) for s in ir.walk_stmts(fold.combine))
  if not scalar_merge:
    return None
  is_assoc, _laws = _fold_associative_laws(fold, refs.body)
  if not is_assoc:
    return None
  fields = (fold, *fold.carries)
  seeded = fold.init is not None
  if seeded:
    if any(f.init is None for f in fields):
      return None
  else:
    if fold.empty is None or any(f.init is not None for f in fields):
      return None
  score = _split(refs.body, ir.IndexReduce)
  if score is None:
    return None
  pre, features, post = score
  if (
    features.pre
    or features.where is not None
    or features.scope.owned
    or not _scalar_code([*pre, *features.body, *post])
    or any(f.init is None or f.combine or f.carries or not f.op for f in features.folds)
  ):
    return None
  # Hoist only uniform shape checks. Keep row-offset definitions in the point program.
  row_defs = [s for s in before if isinstance(s, ir.Assign)]
  checks = [s for s in before if not isinstance(s, ir.Assign)]
  row_ids = {v.uid for v in rows.index} | set(defined(row_defs))
  ref_ids = {v.uid for v in refs.index}
  if (
    not _scalar_code(row_defs)
    or _depends(refs.shape, row_ids)
    or any(
      not isinstance(s, (ir.If, ir.Check))
      or _depends(ir.stmt_exprs(s), row_ids)
      or any(isinstance(v, (ir.Load, ir.RtCall)) for e in ir.stmt_exprs(s) for v in ir.walk_expr(e))
      for s in ir.walk_stmts(checks)
    )
  ):
    return None
  stores = [s for s in outputs if isinstance(s, ir.Store)]
  if not stores or any(s.atomic or s.buf.uid not in info.local_allocs for s in stores):
    return None
  if not _pure_output_code(outputs):
    return None
  writes = {s.buf.uid for s in stores}
  reads, _ = buffer_accesses(rows.body)
  if info.may_alias(reads, writes):
    return None
  points = set(defined(refs.body))
  if _depends(features.shape, row_ids | ref_ids | set(defined(pre))):
    return None
  # The tile merge can depend on the query, but has no distinguished reference.
  merge_exprs = [e for stmt in ir.walk_stmts(fold.combine) for e in ir.stmt_exprs(stmt)] + [f.combined for f in fields]
  if _depends(merge_exprs, points | ref_ids):
    return None
  if seeded and _depends([f.init for f in fields], points | ref_ids):
    return None
  if not all(is_pure_expr(e) for s in ir.walk_stmts([refs, *outputs]) for e in ir.stmt_exprs(s)):
    return None

  if _depends([c.value for c in fold.carries], points):
    # Cache the feature reduction once. Its epilogue can lift the scalar
    # into any number of dependent fields inside the consuming row fold.
    if len(features.folds) != 1:
      return None
    program = ScoreProgram([*pre, features], features.folds[0].result, [*pre, *post])
  else:
    program = ScoreProgram(refs.body, fold.value, None)
  return refs, fold, row_defs, checks, outputs, program


def _tile(rows, refs, fold, row_defs, checks, outputs, program):
  """Build CPU cache/register-tiled ``IndexTile`` over query strips and reference column blocks."""
  batch_shape = rows.shape[:-1]
  batch_idx = rows.index[:-1]
  row = rows.index[-1]
  b_origins = tuple(ir.Var(f"batch_base_{k}", I) for k in range(len(batch_shape)))
  b_extents = tuple(ir.Var(f"batch_count_{k}", I) for k in range(len(batch_shape)))
  batch_map = {bv.uid: bo for bv, bo in zip(batch_idx, b_origins)}
  base, height = ir.Var("query_base", I), ir.Var("query_count", I)
  scope = ir.Scope("loop")
  fields = [fold, *fold.carries]
  seeded = fold.init is not None
  scores = ir.Var("score_tile", ir.BufType(program.value.type.strong))
  states = [ir.Var("row_summary", ir.BufType(f.result.type.strong)) for f in fields]
  scope.owned.extend([scores, *states])
  body = list(checks)
  if len(refs.shape) == 1:
    total_refs: ir.Expr = refs.shape[0]
  else:
    total_refs = ir.Var("ref_total", I)
    body.append(ir.Assign(total_refs, iprod(refs.shape)))
  if not seeded:
    body.append(ir.Check(cmp("gt", total_refs, ZERO), fold.empty))
  body += [ir.Alloc(scores, ir.Const(ROWS * COLUMNS, I)), *(ir.Alloc(s, ir.Const(ROWS, I)) for s in states)]

  if seeded:
    r_init = ir.Var("r_init", I)
    init_cl = Cloner({**batch_map, row.uid: iadd(base, r_init)})
    init_body = init_cl.block(row_defs)
    for buf, f in zip(states, fields):
      init_body.append(ir.Store(buf, r_init, ops.cast(init_cl.expr(f.init), f.result.type.strong)))
    body.append(ir.IndexMap((height,), (r_init,), init_body, ir.Scope("loop"), parallel=False))

  tile = ir.Var("ref_tile", I)
  offset, width = ir.Var("ref_base", I), ir.Var("ref_count", I)
  ref_body = [
    ir.Assign(offset, imul(tile, COLUMNS)),
    ir.Assign(width, ops.imin(COLUMNS, ops.isub(total_refs, offset))),
  ]
  # The existing register tile schedule jams the feature folds for adjacent pairs.
  axes = (height, width)
  origin = tuple(ir.Var("micro_base", I) for _ in axes)
  extent = tuple(ir.Var("micro_count", I) for _ in axes)
  index = tuple(ir.Var("point", I) for _ in axes)
  r, j = (iadd(o, i) for o, i in zip(origin, index))
  ref_map_pt, ref_stmts_pt = _unravel_exprs(iadd(offset, j), refs.shape, refs.index)
  cl = Cloner({**batch_map, row.uid: iadd(base, r), **ref_map_pt}, home=scope)
  point = [*ref_stmts_pt, *cl.block([*row_defs, *program.body])]
  point.append(ir.Store(scores, iadd(imul(r, COLUMNS), j), cl.expr(program.value)))
  point_map = ir.IndexMap(extent, index, point, ir.Scope("loop"), parallel=False)
  ref_body.append(
    ir.IndexTile(
      axes,
      (ir.Const(UNROLL_I, I), ir.Const(UNROLL_J, I)),
      origin,
      extent,
      [],
      [point_map],
      ir.Scope("loop"),
      level="register",
      parallel=False,
    )
  )

  r, j = ir.Var("r", I), ir.Var("j", I)
  ref_map_row, ref_stmts_row = _unravel_exprs(iadd(offset, j), refs.shape, refs.index)
  row_cl = Cloner({**batch_map, row.uid: iadd(base, r), **ref_map_row})
  update = row_cl.block(row_defs)
  lift, partial = program.tile_fold(fold, row_cl, ir.Load(scores, iadd(imul(r, COLUMNS), j)))
  partial.init = None
  partial.empty = None
  for cy in partial.carries:
    cy.init = None
  if ref_stmts_row and (
    program.lift is not None
    or _depends(
      [partial.value, *(c.value for c in partial.carries)],
      {v.uid for v in ref_map_row.values() if isinstance(v, ir.Var)},
    )
  ):
    lift = [*ref_stmts_row, *lift]
  update.append(ir.IndexReduce((width,), (j,), lift, [partial], ir.Scope("loop"), scope))
  pieces = [p.result for p in (partial, *partial.carries)]
  previous = [ir.Var("previous", f.a.type) for f in fields]
  merge = [ir.Assign(v, ir.Load(buf, r)) for v, buf in zip(previous, states)]
  bindings = dict(row_cl.m)
  for f, a, b in zip(fields, previous, pieces):
    bindings.update({f.a.uid: a, f.b.uid: b})
  combine = Cloner(bindings)
  merge.extend(combine.block(fold.combine))
  merge.extend(
    ir.Store(buf, r, ops.cast(combine.expr(f.combined), f.result.type.strong)) for buf, f in zip(states, fields)
  )
  if seeded:
    update.extend(merge)
  else:
    first = [ir.Store(buf, r, ops.cast(v, f.result.type.strong)) for buf, f, v in zip(states, fields, pieces)]
    update.append(ir.If(cmp("eq", tile, ZERO), first, merge))
  ref_body.append(ir.IndexMap((height,), (r,), update, ir.Scope("loop"), parallel=False))

  blocks = iadd(ops.idiv(total_refs, COLUMNS), ops.cast(cmp("ne", ops.imod(total_refs, COLUMNS), ZERO), I))
  body.append(ir.IndexMap((blocks,), (tile,), ref_body, ir.Scope("loop"), ordered=True, parallel=False))
  r = ir.Var("r", I)
  out = Cloner(
    {**batch_map, row.uid: iadd(base, r), **{f.result.uid: ir.Load(buf, r) for f, buf in zip(fields, states)}}
  )
  body.append(ir.IndexMap((height,), (r,), out.block([*row_defs, *outputs]), ir.Scope("loop"), parallel=False))
  tile_shape = (*(ONE,) * len(batch_shape), ir.Const(ROWS, I))
  return ir.IndexTile(
    rows.shape,
    tile_shape,
    (*b_origins, base),
    (*b_extents, height),
    [],
    body,
    scope,
    parallel=rows.parallel,
    loc=rows.loc,
  )


def _gpu_tiles(rows, refs, fold, row_defs, checks, outputs, program, owner, target):
  """Produce one structured partial per rectangular score tile, then reduce its rows in reference order."""
  if not rows.parallel or len(rows.shape) != 1 or len(refs.shape) != 1:
    return None
  seeded = fold.init is not None
  if seeded and fold.carries:
    # Seeded multi-field folds lower cleanly without GPU shared-tile packing.
    return None
  row, col = rows.index[0], refs.index[0]
  prefix = []
  lp = lowering.Loops(prefix, {}, owner)
  shape = tuple(lp.tmp(d, "pair_extent") for d in (rows.shape[0], refs.shape[0]))
  point = ir.IndexMap(shape, (row, col), [*row_defs, *program.body], ir.Scope("loop"))
  match = tiling.match(point, {}, min_rank=1)
  if match is None:
    return None
  # Register accumulators are initialized before tile coordinates are bound.
  # Only a uniform seed is valid for every point, including padded edge lanes.
  bound = set(defined(point.body)) | {row.uid, col.uid}
  if _depends([f.init for f in match.reduce.folds], bound):
    return None
  plan = tiling.extract_shared_tile_plan(point, match, shape, match.extent)
  if plan is None:
    return None
  scores = ir.Var("score_tile", ir.BufType(program.value.type.strong))
  cfg = choose_tile_config(plan, profile=target, score_bytes=scores.type.elt.itemsize)
  if cfg is None:
    return None
  bm, bn = cfg[:2]
  nq, nr = shape
  blocks = lp.tmp(iadd(ops.idiv(nr, bn), ops.cast(cmp("ne", ops.imod(nr, bn), ZERO), I)), "ref_tiles")
  fields = (fold, *fold.carries)
  # Pack same-dtype carry states into one strided partial buffer per unique dtype so
  # multi-field folds (e.g. top-k with 2*K carries or 3x3 Kabsch) stay well within
  # GPU kernel buffer limits (e.g. Metal's 28-buffer cap).
  dtype_groups: dict = {}
  field_slots: list[tuple[ir.Var, int, int]] = []  # (buf, group_size, slot_idx)
  for f in fields:
    t = f.result.type.strong
    dtype_groups.setdefault(t, []).append(f)
  states: list[ir.Var] = []
  state_counts: list[ir.Expr] = []
  buf_for_type: dict = {}
  count = lp.tmp(imul(nq, blocks), "summary_count")
  for t, grp in dtype_groups.items():
    buf = ir.Var("tile_summary", ir.BufType(t))
    states.append(buf)
    state_counts.append(count if len(grp) == 1 else lp.tmp(imul(count, len(grp)), "summary_count"))
    buf_for_type[t] = (buf, len(grp))
  slot_cursor: dict = {}
  for f in fields:
    t = f.result.type.strong
    buf, gsize = buf_for_type[t]
    slot = slot_cursor.get(t, 0)
    slot_cursor[t] = slot + 1
    field_slots.append((buf, gsize, slot))
  owner.owned.extend(states)
  if not seeded:
    prefix.append(ir.If(cmp("gt", nq, ZERO), [*checks, ir.Check(cmp("gt", nr, ZERO), fold.empty)], []))
  elif checks:
    prefix.append(ir.If(cmp("gt", nq, ZERO), list(checks), []))
  prefix.extend(ir.Alloc(buf, cnt) for buf, cnt in zip(states, state_counts))

  q0, j0 = ir.Var("query_base", I), ir.Var("ref_base", I)
  height, width = ir.Var("query_count", I), ir.Var("ref_count", I)
  r, j = ir.Var("r", I), ir.Var("j", I)
  q, ref = iadd(q0, r), iadd(j0, j)
  tile_scope = ir.Scope("loop")
  tile_scope.owned.append(scores)
  # Both the generic tile body and the shared-memory schedule compute the same
  # point program. Only the location and lifetime of its tile differ.
  plan.after.append(ir.Store(scores, iadd(imul(ops.imod(row, bm), bn), ops.imod(col, bn)), program.value))
  score_copy = Cloner({row.uid: q, col.uid: ref}, home=tile_scope)
  score_body = score_copy.block(point.body)
  score_body.append(ir.Store(scores, iadd(imul(r, bn), j), score_copy.expr(program.value)))
  score_map = ir.IndexMap((height, width), (r, j), score_body, ir.Scope("loop"), parallel=False)

  row_copy = Cloner({row.uid: q, col.uid: ref}, home=tile_scope)
  row_body = row_copy.block(row_defs)
  lift, local = program.tile_fold(fold, row_copy, ir.Load(scores, iadd(imul(r, bn), j)))
  local.init = None
  local.empty = None  # Every dispatched reference tile has positive width.
  for cy in local.carries:
    cy.init = None
  row_body.append(ir.IndexReduce((width,), (j,), lift, [local], ir.Scope("loop"), tile_scope))
  dest = iadd(imul(q, blocks), ops.idiv(j0, bn))
  for (buf, gsize, slot), f in zip(field_slots, (local, *local.carries)):
    idx_e = dest if gsize == 1 else iadd(imul(dest, gsize), slot)
    row_body.append(ir.Store(buf, idx_e, f.result))
  partial_rows = ir.IndexMap((height,), (r,), row_body, ir.Scope("loop"), parallel=False)
  plan.row_fold = ir.TileRowFold(scores, (q0, j0), width, partial_rows, cfg)
  tile = ir.IndexTile(
    shape,
    (ir.Const(bm, I), ir.Const(bn, I)),
    (q0, j0),
    (height, width),
    [],
    [
      ir.Alloc(scores, ir.Const(bm * bn, I)),
      score_map,
      partial_rows,
    ],
    tile_scope,
    level="shared",
    loc=rows.loc,
    shared_tile=plan,
  )

  tile_id = ir.Var("ref_tile", I)
  merge_copy = Cloner(home=rows.scope)
  merge_body = merge_copy.block(row_defs)
  final = merge_copy.fold(fold)
  at = iadd(imul(row, blocks), tile_id)
  for f, (buf, gsize, slot) in zip((final, *final.carries), field_slots):
    idx_e = at if gsize == 1 else iadd(imul(at, gsize), slot)
    f.value = ir.Load(buf, idx_e)
  final.empty = None  # Checked before the first stage (or seeded).
  merge_body.append(ir.IndexReduce((blocks,), (tile_id,), [], [final], ir.Scope("loop"), rows.scope))
  merge_body.extend(merge_copy.block(outputs))
  merge = ir.IndexMap((nq,), (row,), merge_body, rows.scope, loc=rows.loc)
  return [*prefix, tile, merge, *(ir.Release(buf) for buf in states)]


def tile_pairwise_folds(fn, options, *, only_uncarried: bool = False, ctx=None):
  """Rewrite pairwise query-vs-reference associative folds into tiled CPU or GPU schedules."""
  if not (options.tiling and options.fusion):
    return
  info = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
  changed = False

  def visit(block, owner):
    """Recursively replace matched pairwise ``IndexMap`` nodes within ``block``."""
    nonlocal changed
    out = []
    for s in block:
      match = _match(s, info, only_uncarried=only_uncarried) if isinstance(s, ir.IndexMap) else None
      if match is not None:
        if not options.target.is_gpu:
          out.append(_tile(s, *match))
          changed = True
          continue
        tiles = _gpu_tiles(s, *match, owner, options.target)
        if tiles is not None:
          out.extend(tiles)
          changed = True
          continue
      for child in ir.sub_blocks(s):
        visit(child, getattr(s, "scope", owner))
      out.append(s)
    block[:] = out

  visit(fn.body, fn.scope)
  if changed and ctx is not None:
    ctx.notify_block_changed()

  if only_uncarried:
    return

  # Unroll tiny static inner reductions (1 <= K <= 8) inside carried reductions that
  # pairwise tiling intentionally left untiled (e.g. seeded online-LSE Sinkhorn on GPU),
  # enabling GPU WarpRowReducePlan and scalarization without interfering with pairwise_fold.
  facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  unrolled = False

  def unroll_untiled(block, f):
    nonlocal unrolled
    local = f.fork()
    for s in block:
      local.record_stmt(s)
      if isinstance(s, ir.IndexReduce) and any(fld.carries for fld in s.folds):
        if normalize.unroll_small_nested_reduce(s, local, allow_carried=True):
          unrolled = True
      for child in ir.sub_blocks(s):
        unroll_untiled(child, local)

  unroll_untiled(fn.body, facts)
  if unrolled and ctx is not None:
    ctx.notify_block_changed()
