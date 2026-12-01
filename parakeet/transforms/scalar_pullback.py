"""Reverse a pure scalar Index body, retaining the taken branch and each SSA definition."""

from ..errors import UnsupportedError
from ..syntax import ir, ops
from ..syntax.clone import subst_expr
from .derivatives import backprop


def pullback(el, body, values, seeds, bindings, on_scalar, on_load):
  """Replay one cell and route cotangents to its external scalar and buffer operands."""
  zeroes = []
  locals_ = {}
  start = len(el.block)

  def variable(t):
    var = ir.Var("primal", t)
    if t.kind == "f":
      adj = locals_[var.uid] = ir.Var("cotangent", t)
      el.mutables.add(adj.uid)
      zeroes.append(ir.Assign(adj, ir.Const(0.0, t)))
    return var

  def bind(value, reverse):
    if isinstance(value, (ir.Var, ir.Const)):
      return value
    target = variable(value.type)
    el.emit(ir.Assign(target, value))
    if value.type.kind == "f":
      reverse.append(ir.Assign(target, value))
    return target

  def expression(e, env, reverse):
    if isinstance(e, ir.Var):
      return env.get(e.uid, e)
    if isinstance(e, ir.Const):
      return e
    if isinstance(e, ir.Load):
      return bind(ir.Load(e.buf, subst_expr(e.index, env)), reverse)
    if isinstance(e, ir.Cast):
      return bind(ir.Cast(expression(e.arg, env, reverse), e.type), reverse)
    if isinstance(e, ir.Prim):
      if e.op == "select":
        cond = expression(e.args[0], env, reverse)
        result = variable(e.type)
        branches, rules = [], []
        for arm in e.args[1:]:
          branch, rule = [], []
          with el.in_block(branch):
            value = expression(arm, env, rule)
            assign = ir.Assign(result, value)
            el.emit(assign)
            if result.type.kind == "f":
              rule.append(assign)
          branches.append(branch)
          rules.append(rule)
        el.emit(ir.If(cond, *branches))
        reverse.append(ir.If(cond, *rules))
        return result
      return bind(ir.Prim(e.op, tuple(expression(a, env, reverse) for a in e.args), e.type), reverse)
    raise el.error(UnsupportedError, f"scalar pullback does not support {type(e).__name__}")

  def replay(block, env, reverse):
    for s in block:
      if isinstance(s, ir.Assign):
        env[s.var.uid] = expression(s.value, env, reverse)
      elif isinstance(s, ir.If):
        cond = expression(s.cond, env, reverse)
        branches, rules, branches_env = [], [], []
        for arm in (s.then, s.orelse):
          branch, rule, local = [], [], env.copy()
          with el.in_block(branch):
            replay(arm, local, rule)
          branches.append(branch)
          rules.append(rule)
          branches_env.append(local)
        lhs, rhs = branches_env
        for uid in lhs.keys() & rhs.keys():
          if lhs[uid] is rhs[uid]:
            env[uid] = lhs[uid]
          else:
            joined = env[uid] = variable(lhs[uid].type)
            for branch, rule, val in zip(branches, rules, (lhs[uid], rhs[uid]), strict=True):
              assign = ir.Assign(joined, val)
              branch.append(assign)
              if joined.type.kind == "f":
                rule.append(assign)
        el.emit(ir.If(cond, *branches))
        reverse.append(ir.If(cond, *rules))
      elif isinstance(s, ir.Check):
        el.emit(ir.Check(subst_expr(s.cond, env), s.err, tuple(subst_expr(a, env) for a in s.args)))
      elif not isinstance(s, (ir.Comment, ir.ReleaseScope)):
        raise el.error(UnsupportedError, f"scalar pullback expects a pure step, got {type(s).__name__}")

  def add(var, cotangent):
    target = locals_.get(var.uid)
    if target is None:
      on_scalar(var, cotangent)
    else:
      el.emit(ir.Assign(target, ops.prim("add", (target, ops.cast(cotangent, target.type)), target.type)))

  def transpose(block):
    for s in reversed(block):
      if isinstance(s, ir.If):
        yes, no = [], []
        with el.in_block(yes):
          transpose(s.then)
        with el.in_block(no):
          transpose(s.orelse)
        el.emit(ir.If(s.cond, yes, no))
      else:
        backprop(el, s.value, locals_[s.var.uid], add, on_load)

  env, reverse = bindings.copy(), []
  replay(body, env, reverse)
  for value, seed in zip(values, seeds, strict=True):
    if seed is not None:
      backprop(el, expression(value, env, reverse), seed, add, on_load)
  transpose(reverse)
  el.block[start:start] = zeroes
