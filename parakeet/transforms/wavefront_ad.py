"""Linearize a causal scalar recurrence over the same hyperplanes as its primal."""

from dataclasses import replace

from ..errors import UnsupportedError
from ..syntax import ir
from .derivatives import pushforward

_FLAT_OPS = frozenset({"floor", "ceil", "trunc", "rint", "floordiv"})


def _collect_body_assigned(block, out: set[int]) -> None:
  for stmt in block:
    if isinstance(stmt, ir.Assign):
      out.add(stmt.var.uid)
    elif isinstance(stmt, ir.If):
      _collect_body_assigned(stmt.then, out)
      _collect_body_assigned(stmt.orelse, out)


def linearize(el, wf, ctx):
  float_fields = [i for i, r in enumerate(wf.results) if r.type.kind == "f"]
  if not float_fields:
    return wf

  step_local_uids: set[int] = {v.uid for group in wf.predecessors for v in group}
  _collect_body_assigned(wf.body, step_local_uids)

  def expr_active(e: ir.Expr, active_uids: set[int]) -> bool:
    if isinstance(e, ir.Const) or e.type.kind != "f":
      return False
    if isinstance(e, ir.Var):
      if e.uid in active_uids:
        return True
      if e.uid in step_local_uids:
        return False
      return ctx.has_tangent_expr(el, e)
    if isinstance(e, ir.Load):
      return ctx.has_tangent_expr(el, e)
    if isinstance(e, ir.Cast):
      return e.arg.type.kind == "f" and expr_active(e.arg, active_uids)
    if isinstance(e, ir.Prim):
      if e.op in _FLAT_OPS:
        return False
      if e.op == "select":
        return expr_active(e.args[1], active_uids) or expr_active(e.args[2], active_uids)
      if e.op == "copysign":
        return expr_active(e.args[0], active_uids)
      if e.op == "pow" and isinstance(e.args[1], ir.Const) and e.args[1].value == 0:
        return False
      return any(a.type.kind == "f" and expr_active(a, active_uids) for a in e.args)
    return False

  active_fields: set[int] = set()
  for i in float_fields:
    if expr_active(wf.initial[i], set()) or any(expr_active(b[i], set()) for b in wf.boundaries):
      active_fields.add(i)

  active_uids: set[int] = set()
  for i in active_fields:
    for pred in wf.predecessors:
      active_uids.add(pred[i].uid)

  def propagate_block(block) -> bool:
    changed = False
    for stmt in block:
      if isinstance(stmt, ir.Assign) and stmt.var.type.kind == "f":
        if stmt.var.uid not in active_uids and expr_active(stmt.value, active_uids):
          active_uids.add(stmt.var.uid)
          changed = True
      elif isinstance(stmt, ir.If):
        if propagate_block(stmt.then):
          changed = True
        if propagate_block(stmt.orelse):
          changed = True
      elif not isinstance(stmt, (ir.Assign, ir.Check, ir.Comment, ir.ReleaseScope)):
        raise el.error(UnsupportedError, f"wavefront differentiation requires a scalar step, got {type(stmt).__name__}")
    return changed

  while True:
    changed = propagate_block(wf.body)
    for i in float_fields:
      if i not in active_fields and expr_active(wf.next_vals[i], active_uids):
        active_fields.add(i)
        for pred in wf.predecessors:
          active_uids.add(pred[i].uid)
        changed = True
    if not changed:
      break

  fields = [i for i in float_fields if i in active_fields]
  if not fields:
    return wf
  if wf.track_max:
    raise el.error(UnsupportedError, "differentiating a wavefront with tracked maximum is unsupported")
  local = {}

  def pair(var):
    d = local.get(var.uid)
    if d is None:
      d = local[var.uid] = ir.Var("d_" + var.name, var.type)
    return d

  def tangent(x):
    def lookup(v):
      if v.uid in local:
        return local[v.uid]
      if v.uid in step_local_uids:
        return None
      return ctx.tangent_var(el, v)

    dx = pushforward(el, x, lookup, lambda ld: ctx.tangent_load(el, ld))
    return dx if dx is not None else ir.Const(0.0, x.type)

  def extend(values, deriv):
    return (*values, *(deriv(values[i]) for i in fields))

  def step(block, out):
    with el.in_block(out, wf.scope, loop=True):
      for stmt in block:
        if isinstance(stmt, ir.Assign) and stmt.var.type.kind == "f" and stmt.var.uid in active_uids:
          # Compute d(rhs) while both the primal and tangent still hold the old
          # value. Branches may assign the same target more than once.
          d = el.copy_scalar(tangent(stmt.value), "d_next")
          out.extend((stmt, ir.Assign(pair(stmt.var), d)))
        elif isinstance(stmt, ir.If):
          yes, no = [], []
          step(stmt.then, yes)
          step(stmt.orelse, no)
          out.append(ir.If(stmt.cond, yes, no))
        elif isinstance(stmt, (ir.Assign, ir.Check, ir.Comment, ir.ReleaseScope)):
          out.append(stmt)
        else:
          raise el.error(
            UnsupportedError, f"wavefront differentiation requires a scalar step, got {type(stmt).__name__}"
          )

  with ctx.computing(el):
    boundaries = tuple(extend(v, tangent) for v in wf.boundaries)
    initial = extend(wf.initial, tangent)
    predecessors = tuple(extend(v, pair) for v in wf.predecessors)
    body = []
    step(wf.body, body)
    with el.in_block(body, wf.scope, loop=True):
      values = extend(wf.next_vals, tangent)
    results = extend(wf.results, pair)
  for i in fields:
    ctx.scalar_t[wf.results[i].uid] = pair(wf.results[i])
  return replace(
    wf, boundaries=boundaries, initial=initial, predecessors=predecessors, body=body, next_vals=values, results=results
  )
