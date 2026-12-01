"""Lower nonescaping per-lane arrays to slices of bounded, typed scratch buffers."""

from ..ndtypes import BufType
from ..syntax import ir, ops
from ..syntax.clone import Cloner, defined


class _CannotLift(Exception):
  pass


def _bound(expr, ranges, locals_, shape_vars, upper):
  """A lane-independent size bound, or None. Clamp and affine slice lengths compose."""
  if isinstance(expr, ir.Const):
    return expr
  if isinstance(expr, ir.Var):
    if expr.uid in ranges:
      return ranges[expr.uid][upper]
    if expr.uid in locals_:
      return None
    return ops.ZERO if not upper and expr.uid in shape_vars else expr
  if isinstance(expr, ir.Prim) and expr.op == "select":
    a, b = (_bound(x, ranges, locals_, shape_vars, upper) for x in expr.args[1:])
    if a is None or b is None:
      return None
    return (ops.imax if upper else ops.imin)(a, b)
  if not isinstance(expr, ir.Prim) or len(expr.args) != 2:
    return None
  op = expr.op
  a, b = expr.args
  lo = _bound(a, ranges, locals_, shape_vars, upper)
  hi = _bound(b, ranges, locals_, shape_vars, not upper if op == "sub" else upper)
  if op in ("min", "max"):
    if lo is None or hi is None:
      if (op == "min") == upper:
        return lo if hi is None else hi
      return None
    return (ops.imin if op == "min" else ops.imax)(lo, hi)
  if lo is None or hi is None:
    return None
  if op == "add":
    return ops.iadd(lo, hi)
  if op == "sub":
    return ops.isub(lo, hi)
  if op == "floordiv" and isinstance(b, ir.Const) and b.value > 0:
    return ops.idiv(lo, b)
  if op == "mul":
    if any(isinstance(v, ir.Const) and v.value >= 0 for v in expr.args):
      return ops.imul(lo, hi)
    other = [_bound(x, ranges, locals_, shape_vars, not upper) for x in expr.args]
    lows, highs = (other, (lo, hi)) if upper else ((lo, hi), other)
    # Exact lane-independent factors give the actual extent for either sign.
    # A product of one-sided bounds still needs a sign proof.
    if all(l is not None and h is not None and ir.same(l, h) for l, h in zip(lows, highs, strict=True)):
      return ops.imul(lo, hi)
    if all(isinstance(v, ir.Const) and v.value >= 0 for v in lows):
      return ops.imul(lo, hi)
  return None


def _layout(m, shape_vars):
  local = defined(m.body) | {v.uid: v for v in m.index}
  sizes, allocations, aliases = {}, {}, {}
  repeated = set()

  def walk(block, ranges, in_loop=False):
    for s in block:
      if isinstance(s, ir.Assign):
        if isinstance(s.var.type, BufType):
          if not isinstance(s.value, (ir.Var, ir.Null)):
            raise _CannotLift
          aliases.setdefault(s.var.uid, []).append(s.value)
        elif s.var.type.is_int:
          ranges[s.var.uid] = tuple(_bound(s.value, ranges, local, shape_vars, up) for up in (False, True))
      elif isinstance(s, ir.Alloc):
        size = _bound(s.count, ranges, local, shape_vars, True)
        if size is None or s.var.uid in allocations:
          raise _CannotLift
        allocations[s.var.uid] = s.var
        sizes[s.var.uid] = ops.imax(ops.ZERO, size)
        if in_loop:
          repeated.add(s.var.uid)
      branches = ir.sub_blocks(s)
      if isinstance(s, ir.If):
        paths = [walk(child, ranges.copy(), in_loop) for child in branches]
        for uid in set().union(*(defined(child) for child in branches)):
          bounds = []
          for side, merge in ((0, ops.imin), (1, ops.imax)):
            a, b = (r.get(uid, (None, None))[side] for r in paths)
            bounds.append(None if a is None or b is None else a if ir.same(a, b) else merge(a, b))
          ranges[uid] = tuple(bounds)
      else:
        for child in branches:
          for uid in defined(child):
            ranges.pop(uid, None)
          walk(child, ranges.copy(), True)
    return ranges

  walk(m.body, {})
  private = allocations.keys() | aliases.keys()
  if not allocations or allocations.keys() & aliases.keys():
    raise _CannotLift
  # An alias of a previous loop iteration could keep the old allocation live.
  for sources in aliases.values():
    if any(isinstance(v, ir.Var) and (v.uid not in private or v.uid in repeated) for v in sources):
      raise _CannotLift
  return allocations, sizes, aliases


class _ScratchCloner(Cloner):
  def __init__(self, subst, home, buffers, bases, extent, lane):
    super().__init__(subst, home=home)
    self.buffers, self.bases, self.extent, self.lane = buffers, bases, extent, lane

  def scope(self, old):
    if id(old) not in self.scopes:
      self.scopes[id(old)] = ir.Scope(old.kind, self.scopes.get(id(old.parent), self.home))
    return self.scopes[id(old)]

  def address(self, buf, index):
    return ops.iadd(ops.imul(ops.iadd(self.bases[buf.uid], self.expr(index)), self.extent), self.lane)

  def expr(self, e):
    if isinstance(e, ir.Load):
      if e.buf.uid in self.bases:
        return ir.Load(self.buffers[e.buf.type.elt], self.address(e.buf, e.index))
      return ir.Load(e.buf, self.expr(e.index))
    if isinstance(e, ir.Var) and e.uid in self.bases:
      raise _CannotLift
    if isinstance(e, ir.Prim):
      return ops.prim(e.op, tuple(self.expr(a) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ops.cast(self.expr(e.arg), e.type)
    if isinstance(e, ir.RtCall):
      return ir.RtCall(e.name, tuple(self.expr(a) for a in e.args), e.type, e.pure)
    return super().expr(e)

  def stmt(self, s):
    if isinstance(s, ir.Alloc):
      if not s.zero:
        return ir.Comment("lane-private workspace")
      i = ir.Var("clear", ops.I)
      fill = ir.Store(self.buffers[s.var.type.elt], self.address(s.var, i), ir.Const(0, s.var.type.elt))
      return ir.ForRange(i, ops.ZERO, self.expr(s.count), ops.ONE, [fill], ir.Scope("loop", self.home))
    if isinstance(s, ir.Assign) and isinstance(s.var.type, BufType):
      value = ops.ZERO if isinstance(s.value, ir.Null) else self.bases[s.value.uid]
      return ir.Assign(self.bases[s.var.uid], value)
    if isinstance(s, (ir.Incref, ir.Release)):
      v = s.buf if isinstance(s, ir.Incref) else s.var
      if v.uid not in self.bases:
        raise _CannotLift
      return ir.Comment("workspace lifetime belongs to the outer tile")
    if isinstance(s, ir.Store) and s.buf.uid in self.bases:
      return ir.Store(self.buffers[s.buf.type.elt], self.address(s.buf, s.index), self.expr(s.value), s.atomic)
    if isinstance(
      s, (ir.IndexScatter, ir.IndexScan, ir.IndexTile, ir.IndexExpand, ir.IndexFilter, ir.IndexWavefront, ir.ParLoop)
    ):
      raise _CannotLift
    return super().stmt(s)


def lift_private_storage(m, owner, budget, outside, shape_vars):
  """Preserve run-time array swaps as scalar offset assignments within each lane."""
  if len(m.index) != 1:
    return None
  try:
    allocs, sizes, aliases = _layout(m, shape_vars)
    private = allocs.keys() | aliases.keys()
    if defined(m.body).keys() & outside:
      return None
    # Retain caller-owned references whenever their lifetime is observable.
    if any(
      v.uid not in private for s in ir.walk_stmts(m.body) if isinstance(s, ir.ReleaseScope) for v in s.scope.owned
    ):
      return None
    tile, start, extent, lane = (ir.Var(n, ops.I) for n in ("workspace_tile", "origin", "extent", "lane"))
    scope = ir.Scope("loop", owner)
    map_scope = ir.Scope("map", scope)
    totals, buffers, bases = {}, {}, {}
    for uid, var in allocs.items():
      elt = var.type.elt
      bases[uid] = totals.get(elt, ops.ZERO)
      totals[elt] = ops.iadd(bases[uid], sizes[uid])
      if elt not in buffers:
        buffers[elt] = ir.Var("scratch", BufType(elt))
    for uid in aliases:
      bases[uid] = ir.Var("scratch_offset", ops.I)
    cl = _ScratchCloner({m.index[0].uid: ops.iadd(start, lane)}, map_scope, buffers, bases, extent, lane)
    cl.scopes[id(m.scope)] = map_scope
    body = cl.block(m.body)
    footprint = ops.ZERO
    tile_body = [ir.Assign(extent, ops.imin(tile, ops.isub(m.shape[0], start)))]
    for elt, total in totals.items():
      footprint = ops.iadd(footprint, ops.imul(total, ir.Const(max(1, elt.bits // 8), ops.I)))
      tile_body.append(ir.Alloc(buffers[elt], ops.imul(total, extent)))
      scope.owned.append(buffers[elt])
    tile_body.extend(
      (ir.IndexMap((extent,), (lane,), body, map_scope, parallel=True, loc=m.loc), ir.ReleaseScope(scope))
    )
    step = ops.imax(ops.ONE, ops.idiv(ir.Const(budget, ops.I), ops.imax(ops.ONE, footprint)))
    return [ir.Assign(tile, step), ir.ForRange(start, ops.ZERO, m.shape[0], tile, tile_body, scope)]
  except _CannotLift:
    return None
