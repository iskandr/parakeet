"""Linearize a causal scalar recurrence over the same hyperplanes as its primal."""

from dataclasses import replace

from ..errors import UnsupportedError
from ..syntax import ir
from .derivatives import pushforward


def linearize(el, wf, ctx):
  fields = [i for i, r in enumerate(wf.results) if r.type.kind == "f"]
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
      return local[v.uid] if v.uid in local else ctx.tangent_var(el, v)

    dx = pushforward(el, x, lookup, lambda ld: ctx.tangent_load(el, ld))
    return dx if dx is not None else ir.Const(0.0, x.type)

  def extend(values, deriv):
    return (*values, *(deriv(values[i]) for i in fields))

  def step(block, out):
    with el.in_block(out, wf.scope, loop=True):
      for stmt in block:
        if isinstance(stmt, ir.Assign) and stmt.var.type.kind == "f":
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
