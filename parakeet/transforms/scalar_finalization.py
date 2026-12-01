"""Schedule scalar tensor writes and their final reductions on CUDA."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..ndtypes import BufType
from ..syntax import ir


@dataclass
class Finalization:
  body: list = field(default_factory=list)
  releases: list = field(default_factory=list)


def plan_scalar_results(fn):
  """Find device-backed scalar expressions that feed a singleton array store."""
  outputs = {
    r.buf.uid for r in fn.results if isinstance(r, ir.ArrayResult) and not r.shape and isinstance(r.buf, ir.Var)
  }
  # The scalar adjoint of a tensor operation may live in an internal singleton
  # rather than a function result. Its producer and consumers share device storage.
  outputs.update(
    s.var.uid for s in fn.body if isinstance(s, ir.Alloc) and isinstance(s.count, ir.Const) and s.count.value == 1
  )
  if not outputs:
    return {}
  definitions = Counter()
  consumers = defaultdict(set)

  def record_uses(expressions, consumer):
    for e in expressions:
      for v in ir.walk_expr(e):
        if isinstance(v, ir.Var):
          consumers[v.uid].add(id(consumer))

  for s in ir.walk_stmts(fn.body):
    definitions.update(v.uid for v in ir.stmt_defs(s))
    record_uses(ir.stmt_exprs(s), s)
  for r in fn.results:
    record_uses((r.buf, r.offset, *r.shape, *r.strides) if isinstance(r, ir.ArrayResult) else (r,), r)

  locations = {}
  sources = {}
  for s in fn.body:
    if isinstance(s, ir.Assign) and not isinstance(s.var.type, BufType):
      if all(isinstance(x, (ir.Const, ir.Var, ir.Cast, ir.Prim)) for x in ir.walk_expr(s.value)):
        sources[s.var.uid] = s
    elif isinstance(s, ir.IndexReduce) and s.parallel:
      if all(
        isinstance(f.init, ir.Const)
        and f.op in ("add", "mul", "min", "max", "and", "or")
        and not (f.carries or f.combine)
        for f in s.folds
      ):
        sources.update((f.result.uid, s) for f in s.folds)
    elif (
      isinstance(s, ir.Store)
      and not s.atomic
      and s.buf.uid in outputs
      and isinstance(s.index, ir.Const)
      and s.index.value == 0
    ):
      if any(isinstance(node, ir.Load) for node in ir.walk_expr(s.value)) and all(
        isinstance(node, (ir.Const, ir.Var, ir.Load, ir.Cast, ir.Prim)) for node in ir.walk_expr(s.value)
      ):
        locations[id(s)] = Finalization()
        continue
      producers = {}
      work = [s.value]
      has_fold = False
      while work:
        value = work.pop()
        if not all(isinstance(x, (ir.Var, ir.Const, ir.Cast, ir.Prim)) for x in ir.walk_expr(value)):
          break
        refs = [v.uid for v in ir.walk_expr(value) if isinstance(v, ir.Var)]
        if any(definitions[uid] > 1 for uid in refs):
          break
        for uid in refs:
          if uid not in producers and uid in sources:
            source = producers[uid] = sources[uid]
            if isinstance(source, ir.Assign):
              work.append(source.value)
            else:
              producers.update((f.result.uid, source) for f in source.folds)
              has_fold = True
      else:
        selected = {id(s), *(id(p) for p in producers.values())}
        readers = {id(s), *(id(p) for p in producers.values() if isinstance(p, ir.Assign))}
        if has_fold and all(consumers[uid] <= readers for uid in producers) and selected.isdisjoint(locations):
          final = Finalization()
          locations.update(dict.fromkeys(selected, final))
  return locations
