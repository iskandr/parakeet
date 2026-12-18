"""Interchange an iterative pointwise recurrence with its index domain."""

from __future__ import annotations

from ..ndtypes import BufType
from ..syntax import ir, ops
from .analysis import IndexFacts


class _Unsupported(Exception):
  pass


def _require(condition):
  if not condition:
    raise _Unsupported


class _Scalars:
  """Evaluate shape metadata symbolically, preserving shared expressions."""

  def __init__(self, bindings, facts, domain=None, singleton=None):
    self.bindings = bindings.copy()
    self.facts = facts
    self.domain = domain
    self.singleton = singleton

  def expr(self, e):
    if isinstance(e, ir.Var):
      return self.bindings.get(e.uid, e)
    if isinstance(e, ir.Const):
      return e
    if isinstance(e, ir.Cast):
      return ops.cast(self.expr(e.arg), e.type)
    _require(isinstance(e, ir.Prim))
    args = tuple(self.expr(a) for a in e.args)
    if e.op == "eq":
      a, b = args
      if self.facts.same_expr(a, b):
        return ir.Const(True, e.type)
      if self.singleton is not None and any(
        ops.is_const(one, 1) and self.facts.same_expr(dim, self.domain) for one, dim in ((a, b), (b, a))
      ):
        return ir.Const(self.singleton, e.type)
    if e.op == "select" and self.facts.same_expr(args[1], args[2]):
      return args[1]
    return ops.prim(e.op, args, e.type)

  def assign(self, stmt):
    self.bindings[stmt.var.uid] = self.expr(stmt.value)


def _interchange(loop, preceding, live_after):
  _require(isinstance(loop, ir.ForRange) and ops.is_const(loop.step, 1) and loop.reduction is None)
  # Scalar bindings at loop entry can differ from later iterations when a
  # strided input view is rebound to a newly allocated contiguous array.
  maps = [s for s in loop.body if isinstance(s, ir.IndexMap)]
  _require(maps and all(not m.ordered and len(m.shape) == 1 and not m.scope.owned for m in maps))
  prec_defs = {v.uid for stmt in preceding for v in ir.stmt_defs(stmt)}
  last_map = max(i for i, s in enumerate(loop.body) if isinstance(s, ir.IndexMap))
  cut = next(
    (
      i
      for i in range(last_map + 1, len(loop.body))
      if isinstance(loop.body[i], (ir.Release, ir.Incref, ir.ReleaseScope))
      or (
        isinstance(loop.body[i], ir.Assign)
        and (isinstance(loop.body[i].var.type, BufType) or loop.body[i].var.uid in prec_defs)
      )
    ),
    last_map + 1,
  )
  setup, finish = loop.body[:cut], loop.body[cut:]
  fresh = {s.var.uid: s for s in setup if isinstance(s, ir.Alloc)}
  _require(all(isinstance(s, (ir.Assign, ir.Comment, ir.Incref, ir.Release, ir.ReleaseScope)) for s in finish))
  pointers = {}
  metadata = []
  nulled_fresh: set[int] = set()
  for s in finish:
    if isinstance(s, ir.Assign):
      if isinstance(s.var.type, BufType):
        if isinstance(s.value, ir.Null) and s.var.uid in fresh:
          nulled_fresh.add(s.var.uid)
        else:
          _require(isinstance(s.value, ir.Var) and s.value.uid in fresh)
          pointers[s.var.uid] = s.value
      else:
        _require(s.var.type.kind in "iu")
        metadata.append(s)
  _require(pointers)
  written = {v.uid for stmt in ir.walk_stmts([loop]) for v in ir.stmt_defs(stmt)}
  _require((written & live_after) <= set(pointers) | {s.var.uid for s in metadata})
  for s in finish:
    if isinstance(s, ir.Incref):
      _require(isinstance(s.buf, ir.Var) and s.buf.uid in fresh)
    if isinstance(s, ir.Release):
      _require(s.var.uid in pointers or s.var.uid in nulled_fresh)
    if isinstance(s, ir.ReleaseScope):
      _require(s.scope is loop.scope)
  meta_uids = {s.var.uid for s in metadata}
  _require(len(metadata) == len(meta_uids))
  # Ignore a loop-carried buffer only when its ownership is handled entirely by
  # the original postamble. Every temporary stored by a map is lane-private.
  _require(all(isinstance(s, (ir.Assign, ir.Alloc, ir.IndexMap, ir.Check, ir.Comment)) for s in setup))
  assignments = [s for s in setup if isinstance(s, ir.Assign)]
  _require(all(s.var.type.kind in "iub" and s.var.uid not in meta_uids for s in assignments))
  _require(len({s.var.uid for s in assignments}) == len(assignments))
  scalar_input = {}
  clobbered = set()
  for stmt in reversed(preceding):
    if isinstance(stmt, ir.Assign) and stmt.var.uid in meta_uids and stmt.var.uid not in clobbered:
      _require(
        not any(
          isinstance(e, (ir.Load, ir.RtCall)) or isinstance(e, ir.Var) and e.uid in clobbered | written
          for e in ir.walk_expr(stmt.value)
        )
      )
      scalar_input[stmt.var.uid] = stmt.value
      if scalar_input.keys() == meta_uids:
        break
    clobbered.update(v.uid for node in ir.walk_stmts([stmt]) for v in ir.stmt_defs(node))
  _require(scalar_input.keys() == meta_uids)
  facts = IndexFacts()
  for stmt in preceding:
    facts.record_stmt(stmt)

  def evaluate(bindings, domain=None, singleton=None):
    state = _Scalars(bindings, facts, domain, singleton)
    for s in assignments:
      state.assign(s)
    return state

  start = evaluate(scalar_input)
  domain = start.expr(maps[0].shape[0])
  _require(not any(isinstance(x, ir.Var) and x.uid in meta_uids | {loop.var.uid} for x in ir.walk_expr(domain)))
  steady_meta = {s.var.uid: start.expr(s.value) for s in metadata}
  _require(
    not any(isinstance(e, ir.Var) and e.uid in written for val in steady_meta.values() for e in ir.walk_expr(val))
  )
  steady = evaluate(steady_meta)
  for s in metadata:
    _require(facts.same_expr(steady.expr(s.value), steady_meta[s.var.uid]))
  for state in (start, steady):
    for alloc in fresh.values():
      _require(facts.same_expr(state.expr(alloc.count), domain))
    for m in maps:
      _require(facts.same_expr(state.expr(m.shape[0]), domain))
    for s in setup:
      if isinstance(s, ir.Check):
        cond = state.expr(s.cond)
        _require(isinstance(cond, ir.Const) and cond.value)

  start_lanes = [evaluate(scalar_input, domain, b) for b in (False, True)]
  steady_lanes = [evaluate(steady_meta, domain, b) for b in (False, True)]
  lane = ir.Var("lane", ops.I)
  regs = {}
  initial = {}
  temps = {}
  steps = []
  for m in maps:
    for state, idx in [
      (start, lane),
      (steady, lane),
      *(
        (state, lane if i == 0 else ops.ZERO)
        for states in (start_lanes, steady_lanes)
        for i, state in enumerate(states)
      ),
    ]:
      state.bindings[m.index[0].uid] = idx

    local_vars: dict[int, ir.Var] = {}

    def scalar(e):
      if isinstance(e, ir.Load):
        uid = e.buf.uid
        if uid in temps or uid in pointers:
          for i, state in enumerate(steady_lanes):
            _require(facts.same_expr(state.expr(e.index), lane if i == 0 else ops.ZERO))
          if uid in temps:
            for i, state in enumerate(start_lanes):
              _require(facts.same_expr(state.expr(e.index), lane if i == 0 else ops.ZERO))
            return temps[uid]
          addresses = [state.expr(e.index) for state in start_lanes]
          if uid not in regs:
            regs[uid] = ir.Var("state", e.buf.type.elt)
            initial[uid] = (ir.Load(e.buf, start.expr(e.index)), addresses)
          else:
            _require(all(facts.same_expr(a, b) for a, b in zip(initial[uid][1], addresses, strict=True)))
          return regs[uid]
        _require(uid not in fresh)
        before, after = start.expr(e.index), steady.expr(e.index)
        _require(facts.same_expr(before, after))
        return ir.Load(e.buf, before)
      if isinstance(e, ir.Prim):
        return ops.prim(e.op, tuple(scalar(a) for a in e.args), e.type)
      if isinstance(e, ir.Cast):
        return ops.cast(scalar(e.arg), e.type)
      if isinstance(e, ir.Var) and e.uid in local_vars:
        return local_vars[e.uid]
      if isinstance(e, ir.Var) and e.uid in start.bindings:
        _require(facts.same_expr(start.expr(e), steady.expr(e)))
        return steady.expr(e)
      _require(isinstance(e, (ir.Var, ir.Const)))
      return e

    for s in m.body:
      if isinstance(s, ir.Store):
        uid = s.buf.uid
        _require(uid in fresh and uid not in temps and not s.atomic)
        _require(facts.same_expr(start.expr(s.index), lane) and facts.same_expr(steady.expr(s.index), lane))
        value = scalar(s.value)
        temps[uid] = ir.Var("element", s.buf.type.elt)
        steps.append(ir.Assign(temps[uid], value))

      elif (
        isinstance(s, ir.Assign)
        and not isinstance(s.var.type, BufType)
        and s.var.uid not in local_vars
        and s.var.uid not in start.bindings
        and s.var.uid not in steady.bindings
      ):
        val = scalar(s.value)
        lv = ir.Var(s.var.name.rsplit("_", 1)[0], s.var.type)
        local_vars[s.var.uid] = lv
        steps.append(ir.Assign(lv, val))
      else:
        _require(isinstance(s, (ir.Comment, ir.ReleaseScope)) and not getattr(getattr(s, "scope", None), "owned", []))

  result_bufs = {buf.uid: buf for buf in pointers.values()}
  _require(regs and result_bufs.keys() <= temps.keys())
  _require(not any(isinstance(s, ir.Release) and s.var.uid in regs and s.var.uid not in pointers for s in finish))
  for uid, reg in regs.items():
    steps.append(ir.Assign(reg, temps[pointers[uid].uid]))
  # All stored outputs must retain their last value across the scalar loop.
  # The pointer postamble is executed only for a nonempty time domain.
  scope = ir.Scope("loop", loop.scope.parent)
  inner = ir.Scope("loop", scope)
  body = [ir.Assign(reg, initial[uid][0]) for uid, reg in regs.items()]
  inner_loop = ir.ForRange(loop.var, loop.start, loop.stop, loop.step, steps, inner)
  body.append(inner_loop)
  body.extend(ir.Store(buf, lane, temps[uid]) for uid, buf in result_bufs.items())
  body.append(ir.ReleaseScope(scope))
  pointwise = ir.IndexMap((domain,), (lane,), body, scope, parallel=True, loc=maps[0].loc)
  final = [
    ir.Assign(s.var, steady_meta[s.var.uid]) if isinstance(s, ir.Assign) and s.var.uid in meta_uids else s
    for s in finish
  ]
  loop.scope.owned[:] = [v for v in loop.scope.owned if v.uid not in fresh or v.uid in result_bufs]
  return ir.If(
    ops.cmp("lt", loop.start, loop.stop),
    [*(ir.Alloc(buf, domain, False) for buf in result_bufs.values()), pointwise, *final],
    [],
  )


def interchange_recurrences(fn, options, ctx=None):
  if not options.fusion:
    return
  changed = False
  for i, loop in enumerate(fn.body):
    if not isinstance(loop, ir.ForRange) or not any(isinstance(stmt, ir.IndexMap) for stmt in loop.body):
      continue
    later = [e for stmt in ir.walk_stmts(fn.body[i + 1 :]) for e in ir.stmt_exprs(stmt)]
    for result in fn.results:
      if isinstance(result, ir.ArrayResult):
        later.extend((result.buf, result.offset, *result.shape, *result.strides))
      else:
        later.append(result)
    live_after = {v.uid for e in later for v in ir.walk_expr(e) if isinstance(v, ir.Var)}
    try:
      fn.body[i] = _interchange(loop, fn.body[:i], live_after)
      changed = True
    except _Unsupported:
      continue
  if changed and ctx is not None:
    ctx.notify_block_changed()
