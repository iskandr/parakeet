"""Schedule scalar tensor writes and their final reductions on CUDA."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..ndtypes import BufType
from ..syntax import ir
from .algebraic_properties import infer_fold_identity, is_associative_fold
from .tiling import analyze_fold_monoid


class _FinalBody(list):
  """Kernel body list for :class:`Finalization` that routes top-level
  ``ir.Release`` statements (e.g. carried-partial scratch buffers) into
  ``Finalization.releases`` so they execute on the host after the 1-thread
  finalization kernel."""

  def __init__(self, releases: list, items=()) -> None:
    super().__init__()
    self._releases = releases
    self.extend(items)

  def append(self, item) -> None:
    if isinstance(item, ir.Release):
      self._releases.append(item)
    else:
      super().append(item)

  def extend(self, items) -> None:
    for item in items:
      self.append(item)


@dataclass
class Finalization:
  body: list = field(default_factory=list)
  releases: list = field(default_factory=list)

  def __post_init__(self) -> None:
    if not isinstance(self.body, _FinalBody):
      self.body = _FinalBody(self.releases, self.body)


def _is_pure_scalar_expr(expr: ir.Expr) -> bool:
  return all(
    isinstance(x, (ir.Const, ir.Var, ir.Cast, ir.Prim)) and not isinstance(x.type, BufType) for x in ir.walk_expr(expr)
  )


def _is_finalizable_reduce(s: ir.IndexReduce, definitions: Counter) -> bool:
  """True when ``s`` is a parallel associative reduction whose partial-combine
  finalization can run entirely inside a 1-thread CUDA kernel without host syncs."""
  if not s.parallel or not s.folds:
    return False
  if not all(is_associative_fold(f, s.body)[0] for f in s.folds):
    return False
  if s.where is not None and not all(
    not f.carries and is_associative_fold(f, s.body)[0] and infer_fold_identity(f, s.body) is not None for f in s.folds
  ):
    return False
  seeded = s.folds[0].init is not None
  if seeded:
    for f in s.folds:
      if f.init is None or f.carries or not _is_pure_scalar_expr(f.init):
        return False
      if any(definitions[v.uid] > 1 for v in ir.walk_expr(f.init) if isinstance(v, ir.Var)):
        return False
  else:
    if s.where is not None:
      return False
    if any(f.init is not None for f in s.folds):
      return False
    if not any(f.empty is not None for f in s.folds):
      return False
  for f in s.folds:
    info = analyze_fold_monoid(f)
    if not info.associative:
      return False
    if f.combine or f.carries:
      for st in ir.walk_stmts(f.combine):
        if not isinstance(st, (ir.Assign, ir.If, ir.Comment)):
          return False
        if isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
          return False
        if not all(_is_pure_scalar_expr(e) for e in ir.stmt_exprs(st)):
          return False
      if not _is_pure_scalar_expr(f.combined):
        return False
      if any(not _is_pure_scalar_expr(cy.combined) for cy in f.carries):
        return False
  return True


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
      if _is_pure_scalar_expr(s.value):
        sources[s.var.uid] = s
    elif isinstance(s, ir.IndexReduce) and _is_finalizable_reduce(s, definitions):
      for f in s.folds:
        sources[f.result.uid] = s
        for cy in f.carries:
          sources[cy.result.uid] = s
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
              for f in source.folds:
                producers[f.result.uid] = source
                for cy in f.carries:
                  producers[cy.result.uid] = source
              has_fold = True
      else:
        selected = {id(s), *(id(p) for p in producers.values())}
        readers = {id(s), *(id(p) for p in producers.values() if isinstance(p, ir.Assign))}
        if has_fold and all(consumers[uid] <= readers for uid in producers) and selected.isdisjoint(locations):
          final = Finalization()
          locations.update(dict.fromkeys(selected, final))
  return locations
