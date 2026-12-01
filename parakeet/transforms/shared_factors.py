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
from .analysis import BufferInfo, IndexFacts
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


def fuse_shared_factors(fn, options):
  if not options.fusion or not options.tiling or getattr(options.target, "kind", None) != "cuda":
    return
  facts = IndexFacts.from_function(fn)
  binfo = BufferInfo.analyze(fn)
  assignments = Counter(s.var.uid for s in ir.walk_stmts(fn.body) if isinstance(s, ir.Assign))
  out = []
  group = []
  shared = None
  retains = []
  group_defs = set()

  def flush():
    if group:
      out.append(_combine(group, shared) if len(group) > 1 else group[0].loop)
      out.extend(retains)
      retains.clear()
      group.clear()
      group_defs.clear()

  for stmt in fn.body:
    if group and isinstance(stmt, ir.Incref):
      retains.append(stmt)
      continue
    # Results are newly allocated local buffers. Only pure scalar setup,
    # independent allocations and scalar shape checks may pass the group.
    if (
      isinstance(stmt, (ir.Comment, ir.Assign, ir.Alloc, ir.Check))
      and all(
        not isinstance(e, (ir.RtCall, ir.Load)) and not (isinstance(e, ir.Var) and e.uid in group_defs)
        for expr in ir.stmt_exprs(stmt)
        for e in ir.walk_expr(expr)
      )
      and not (
        isinstance(stmt, ir.Assign) and (isinstance(stmt.var.type, ir.BufType) or assignments[stmt.var.uid] != 1)
      )
    ):
      out.append(stmt)
      continue
    candidate = _candidate(stmt, facts, binfo.local_allocs)
    if candidate is None or binfo.may_alias({candidate.store.buf.uid}, candidate.inputs):
      flush()
      out.append(stmt)
      continue
    if group:
      side = _shared_side(group, candidate, facts, binfo) if len(group) < 8 else None
      if side is None:
        flush()
      else:
        shared = side
    group.append(candidate)
    group_defs.update(defined([stmt]))
  flush()
  fn.body = out
