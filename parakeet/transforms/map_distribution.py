"""Distribute independent rectangular maps across their inner array operations.

A lane-private buffer of length K acquires a leading map dimension. Lane i's
element j is then element i*K+j of the virtual batched buffer. A reduction
result crossing a phase boundary is the scalar (K=1) case of the same rule.
The resulting ordinary maps can be flattened, fused and tiled by existing passes.
"""

from __future__ import annotations

from copy import deepcopy

from ..ndtypes import BufType
from ..syntax import ir, ops
from ..syntax.clone import Cloner, defined, subst_expr
from .analysis import BufferInfo, IndexFacts
from .fusion import combine_nested_map
from .lowering import row_major_index


class _Lane(Cloner):
  def __init__(self, subst, views, lane, scope):
    super().__init__(subst, home=scope)
    self.views = views
    self.lane = lane

  def scope(self, old):
    scope = self.scopes.get(id(old))
    if scope is None:
      parent = self.scopes.get(id(old.parent), self.home)
      scope = self.scopes[id(old)] = ir.Scope(old.kind, parent)
      scope.owned = [self.var(v) for v in old.owned]
    return scope

  def offset(self, buf, index):
    if buf.uid in self.views:
      return ops.iadd(ops.imul(self.lane, self.views[buf.uid]), index)
    return index

  def expr(self, e):
    if isinstance(e, ir.Load):
      return ir.Load(e.buf, self.offset(e.buf, self.expr(e.index)))
    if isinstance(e, ir.Prim):
      return ops.prim(e.op, tuple(self.expr(a) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ops.cast(self.expr(e.arg), e.type)
    return super().expr(e)

  def stmt(self, s):
    if isinstance(s, ir.Store):
      return ir.Store(s.buf, self.offset(s.buf, self.expr(s.index)), self.expr(s.value), s.atomic)
    return super().stmt(s)


def _uniform(e, local):
  return not any(
    isinstance(x, (ir.Load, ir.RtCall)) or isinstance(x, ir.Var) and x.uid in local for x in ir.walk_expr(e)
  )


def _distribute(m, owner, info, promoted):
  if m.ordered or m.warp_reduce or not m.scope.owned:
    return None
  owned = {v.uid for v in m.scope.owned}
  allocs = {s.var.uid for s in m.body if isinstance(s, ir.Alloc)}
  if owned != allocs or owned & info.escapes:
    return None
  # Only distribute rectangular, single-assignment array code. An unordered
  # IndexMap already guarantees disjoint writes between outer lanes.
  assigned = set()
  for s in ir.walk_stmts(m.body):
    if isinstance(s, ir.Alloc) and s.var.uid not in owned:
      return None
    if isinstance(s, ir.Assign):
      if s.var.uid in assigned:
        return None
      assigned.add(s.var.uid)
    if not isinstance(
      s, (ir.IndexMap, ir.IndexReduce, ir.Assign, ir.Alloc, ir.Store, ir.Check, ir.If, ir.ReleaseScope, ir.Comment)
    ):
      return None
    if isinstance(s, ir.Store) and (
      s.atomic or s.buf.uid not in info.local_allocs or info.store_counts.get(s.buf.uid) != 1
    ):
      return None
    if isinstance(s, ir.Assign) and isinstance(s.var.type, BufType):
      return None
    if isinstance(s, ir.IndexMap) and (s.ordered or s.warp_reduce):
      return None
    if any(isinstance(x, ir.RtCall) for e in ir.stmt_exprs(s) for x in ir.walk_expr(e)):
      return None

  out, allocated = [], []
  local = set(defined(m.body)) | {v.uid for v in m.index}
  size = ops.iprod(m.shape)
  lane = row_major_index(m.index, m.shape)
  empty = ops.cmp("eq", size, ops.ZERO)
  values, views = {}, {}
  hidden = set()
  for s in m.body:
    # Only named fold outputs may cross a phase boundary. Other definitions
    # made in a nested phase are scoped to its own loop.
    if hidden and any(
      isinstance(v, ir.Var) and v.uid in hidden
      for t in ir.walk_stmts([s])
      for e in ir.stmt_exprs(t)
      for v in ir.walk_expr(e)
    ):
      return None
    scope = ir.Scope("map", owner)
    c = _Lane(values, views, lane, scope)
    if isinstance(s, ir.Assign):
      e = c.expr(s.value)
      # Hoist only total shape/address arithmetic, including on empty domains.
      if not s.var.type.is_int or any(
        isinstance(x, (ir.Load, ir.RtCall))
        or isinstance(x, ir.Prim)
        and x.op not in {"mul", "add", "sub", "select", "min", "max", "eq", "lt", "le", "gt", "ge"}
        for x in ir.walk_expr(e)
      ):
        return None
      if _uniform(e, local):
        out.append(ir.Assign(s.var, e))
        local.discard(s.var.uid)
      else:
        values[s.var.uid] = e
    elif isinstance(s, ir.Alloc):
      count = c.expr(s.count)
      if not _uniform(count, local) or s.stack:
        return None
      views[s.var.uid] = count
      allocated.append(s.var)
      out.append(ir.Alloc(s.var, ops.imul(size, count), s.zero))
    elif isinstance(s, (ir.Check, ir.If)):
      # A shape check inside a zero-trip domain must stay dormant.
      def checks(stmt, guard):
        if isinstance(stmt, ir.If) and not stmt.orelse:
          cond = c.expr(stmt.cond)
          return _uniform(cond, local) and all(checks(t, ops.lor(guard, ops.lnot(cond))) for t in stmt.then)
        if not isinstance(stmt, ir.Check):
          return False
        cond = c.expr(stmt.cond)
        args = tuple(c.expr(a) for a in stmt.args)
        if not all(_uniform(e, local) for e in (cond, *args)):
          return False
        out.append(ir.Check(ops.lor(guard, cond), stmt.err, args))
        return True

      if not checks(s, empty):
        return None
      if isinstance(s, ir.Check):
        cond = c.expr(s.cond)
        if isinstance(cond, ir.Prim) and cond.op == "eq":
          left, right = cond.args
          if isinstance(left, ir.Var) and isinstance(right, ir.Var) and left.type is right.type and left.type.is_int:
            values[right.uid] = left
    elif isinstance(s, (ir.IndexReduce, ir.IndexMap, ir.Store)):
      index = tuple(ir.Var("lane", v.type) for v in m.index)
      c.m.update((old.uid, new) for old, new in zip(m.index, index))
      c.lane = c.expr(lane)
      # Substitutions may themselves contain an index of the outer map.
      indices = {old.uid: new for old, new in zip(m.index, index)}
      c.m.update((uid, subst_expr(value, indices)) for uid, value in values.items())
      body = [c.stmt(s)]
      hidden.update(defined([s]))
      if isinstance(s, ir.IndexReduce):
        for fold in s.folds:
          if fold.empty is not None:
            extent = c.expr(ops.iprod(s.shape))
            if not _uniform(extent, local):
              return None
            out.append(ir.Check(ops.lor(empty, ops.cmp("gt", extent, ops.ZERO)), fold.empty))
          for v in (fold.result, *(cy.result for cy in fold.carries)):
            buf = ir.Var("batch", BufType(v.type.strong))
            out.append(ir.Alloc(buf, size))
            allocated.append(buf)
            body.append(ir.Store(buf, c.lane, c.expr(v)))
            values[v.uid] = ir.Load(buf, lane)
            hidden.discard(v.uid)
      lifted = ir.IndexMap(m.shape, index, body, scope, parallel=m.parallel, loc=m.loc)
      out.append(combine_nested_map(lifted, IndexFacts()) or lifted)
    elif not (isinstance(s, ir.Comment) or isinstance(s, ir.ReleaseScope) and s.scope is m.scope):
      return None
  promoted.update(allocs)
  owner.owned.extend(allocated)
  return out


def _expand(fn):
  info = BufferInfo.analyze(fn)
  promoted = set()

  def run(block, owner):
    result = []
    for s in block:
      for sub in ir.sub_blocks(s):
        run(sub, getattr(s, "scope", owner))
      expanded = _distribute(s, owner, info, promoted) if isinstance(s, ir.IndexMap) else None
      result.extend(expanded if expanded is not None else [s])
    block[:] = result

  run(fn.body, fn.scope)
  return promoted


def distribute_maps(fn, options, fusion_passes):
  if not options.fusion or not getattr(options.target, "is_gpu", False):
    return
  if not any(isinstance(s, ir.IndexMap) and s.scope.owned and not s.ordered for s in ir.walk_stmts(fn.body)):
    return

  # Expansion creates virtual arrays. Only commit when subsequent enabled
  # fusion passes consume them or prove their size equal to a returned array.
  # Keep the original scopes and dimension guards intact if the proof fails.
  trial = deepcopy(fn)
  promoted = _expand(trial)
  if not promoted:
    return
  for name, transform in fusion_passes:
    if name not in options.skip:
      transform(trial, options)
  facts = IndexFacts.from_function(trial)
  outputs = [ops.iprod(r.shape) for r in trial.results if isinstance(r, ir.ArrayResult)]
  for stmt in ir.walk_stmts(trial.body):
    if isinstance(stmt, ir.Alloc) and stmt.var.uid in promoted:
      if not any(facts.same_expr(stmt.count, size) for size in outputs):
        return
  _expand(fn)
