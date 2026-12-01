"""Schedule rectangular scalar loop nests with proved causal dependences on a private table."""

from collections import Counter

from ..ndtypes import BufType
from ..syntax import ir, ops
from .analysis import IndexFacts
from .lowering import row_major_index


class _Unproved(Exception):
  pass


def _require(condition):
  if not condition:
    raise _Unproved


def _uses(expr, uids):
  return any(isinstance(x, ir.Var) and x.uid in uids for x in ir.walk_expr(expr))


class _Domain:
  """Scoped integer definitions and known nonnegative affine differences."""

  def __init__(self, facts, bounds=()):
    self.facts = facts
    self.bounds = list(bounds)

  def fork(self):
    return _Domain(self.facts.fork(), self.bounds)

  def difference(self, a, b):
    return self.facts.affine(a).add(self.facts.affine(b), -1)

  def ge(self, a, b):
    expr = self.difference(a, b)
    direct = expr.is_const()
    if direct is not None:
      return direct >= 0
    return any((k := expr.add(bound, -1).is_const()) is not None and k >= 0 for bound in self.bounds)

  def comparisons(self, cond, truth):
    if isinstance(cond, ir.Var):
      cond = self.facts.defs.get(cond.uid, cond)
    if isinstance(cond, ir.Prim):
      if cond.op == "not":
        return self.comparisons(cond.args[0], not truth)
      if (cond.op == "and" and truth) or (cond.op == "or" and not truth):
        return [c for arg in cond.args for c in self.comparisons(arg, truth)]
      if cond.op in {"lt", "le", "gt", "ge"} and all(a.type == ops.I for a in cond.args):
        a, b = cond.args
        if (cond.op in {"lt", "le"}) == truth:
          a, b = b, a
        strict = (cond.op in {"lt", "gt"}) == truth
        return [(a, ops.iadd(b, ops.ONE) if strict else b)]
    return [None]

  def assume(self, cond, truth):
    for pair in self.comparisons(cond, truth):
      if pair is not None:
        self.bounds.append(self.difference(*pair))

  def proves(self, cond, truth):
    return all(pair is not None and self.ge(*pair) for pair in self.comparisons(cond, truth))


def _rewrite(fn, position, outer):
  loops = []
  loop = outer
  while isinstance(loop, ir.ForRange):
    _require(not loop.scope.owned and loop.reduction is None)
    _require(ops.is_const(loop.start, 0) and ops.is_const(loop.step, 1))
    loops.append(loop)
    body = [s for s in loop.body if not isinstance(s, (ir.Comment, ir.ReleaseScope))]
    if len(body) != 1 or not isinstance(body[0], ir.ForRange):
      break
    loop = body[0]
  _require(len(loops) >= 2 and body and isinstance(body[-1], ir.Store))
  store = body[-1]
  _require(store.atomic is None)
  buf = store.buf
  coords, shape = tuple(s.var for s in loops), tuple(s.stop for s in loops)
  local = {v.uid for s in ir.walk_stmts([outer]) for v in ir.stmt_defs(s)}
  _require(all(not _uses(e, local) for e in shape))
  prefix = fn.body[:position]
  allocations = [s for s in prefix if isinstance(s, ir.Alloc) and s.var is buf]
  _require(len(allocations) == 1 and buf in fn.scope.owned)
  alloc = allocations[0]
  # Refuse external aliases and scalar loop-carried variables. Dead storage must
  # have no prior use, including writes or dependencies in other operators.
  for stmt in ir.walk_stmts(prefix):
    _require(not any(_uses(e, {buf.uid}) for e in ir.stmt_exprs(stmt)))
    _require(all(v.uid not in local and (v is not buf or stmt is alloc) for v in ir.stmt_defs(stmt)))
  _require(all(not isinstance(s, ir.ReleaseScope) or not s.scope.owned for s in ir.walk_stmts([outer])))
  counts = Counter(v.uid for s in ir.walk_stmts(fn.body) for v in ir.stmt_defs(s))
  facts = IndexFacts()

  def bind_metadata(stmt):
    if isinstance(stmt, ir.Assign) and stmt.var.type == ops.I:
      # A captured dimension can be reused only while its dependencies retain
      # their values. Keep all equalities independent of runtime shape samples.
      _require(counts[stmt.var.uid] == 1)
      nodes = tuple(ir.walk_expr(stmt.value))
      if all(isinstance(x, (ir.Var, ir.Const, ir.Prim)) and x.type == ops.I for x in nodes):
        _require(all(counts[x.uid] <= 1 for x in nodes if isinstance(x, ir.Var)))
        facts.defs[stmt.var.uid] = stmt.value

  for s in prefix:
    bind_metadata(s)
  _require(facts.same_expr(alloc.count, ops.iprod(shape)))
  lane = row_major_index(coords, shape)
  strides = [facts.affine(ops.iprod(shape[i + 1 :])).terms for i in range(len(shape))]
  _require(all(len(terms) == 1 for terms in strides))
  bases = [terms[0] for terms in strides]
  _require(len({monomial for monomial, _ in bases}) == len(shape))
  state = _Domain(facts.fork())
  for coord, dim in zip(coords, shape, strict=True):
    state.bounds.extend((state.difference(coord, ops.ZERO), state.difference(ops.isub(dim, ops.ONE), coord)))
  predecessors = {}

  def expr(e, st, defined):
    if isinstance(e, ir.Var):
      _require(e is not buf and (e.uid not in local or e.uid in defined))
      return e
    if isinstance(e, ir.Const):
      return e
    if isinstance(e, ir.Cast):
      _require(e.type.kind == "f" or e.arg.type.kind == "f" or e.type == e.arg.type)
      return ir.Cast(expr(e.arg, st, defined), e.type)
    if isinstance(e, ir.Prim):
      if e.op == "select":
        cond = expr(e.args[0], st, defined)
        for truth, branch in ((True, e.args[1]), (False, e.args[2])):
          if st.proves(cond, truth):
            return expr(branch, st, defined)
      return ir.Prim(e.op, tuple(expr(a, st, defined) for a in e.args), e.type)
    _require(isinstance(e, ir.Load))
    at = expr(e.index, st, defined)
    if e.buf is not buf:
      return ir.Load(e.buf, at)
    terms = st.difference(lane, at).as_dict()
    delta = []
    for (monomial, scale), coord, dim in zip(bases, coords, shape, strict=True):
      n = terms.pop(monomial, 0)
      _require(n % scale == 0)
      dist = n // scale
      if dist > 0:
        _require(st.ge(coord, ir.Const(dist, ops.I)))
      elif dist < 0:
        _require(st.ge(ops.iadd(dim, ir.Const(dist - 1, ops.I)), coord))
      delta.append(dist)
    key = tuple(delta)
    # Prove causality in both the original lexicographic traversal and the
    # hyperplane schedule. Actual memory bounds follow from the guarded axes.
    _require(not terms and next((d for d in key if d), 0) > 0 and sum(key) > 0)
    if key not in predecessors:
      predecessors[key] = ir.Var("stencil_prev", buf.type.elt)
    return predecessors[key]

  def rewrite_block(block, st, defined):
    out = []
    for s in block:
      if isinstance(s, ir.If):
        cond = expr(s.cond, st, defined)
        yes, no = st.fork(), st.fork()
        yes.assume(cond, True)
        no.assume(cond, False)
        then, td = rewrite_block(s.then, yes, defined.copy())
        otherwise, od = rewrite_block(s.orelse, no, defined.copy())
        for uid in (td | od) - defined:
          st.facts.defs.pop(uid, None)
        defined |= td & od
        out.append(ir.If(cond, then, otherwise))
      elif isinstance(s, ir.Assign):
        _require(not isinstance(s.var.type, BufType))
        value = expr(s.value, st, defined)
        if s.var.type.kind in "ib":
          # Substitution is valid only for SSA locals. Reassigning an operand
          # would also invalidate any previous expression that referred to it.
          _require(s.var.uid not in defined)
          st.facts.defs[s.var.uid] = value
        defined.add(s.var.uid)
        out.append(ir.Assign(s.var, value))
      elif isinstance(s, ir.Check):
        _require(st.proves(expr(s.cond, st, defined), True))
      else:
        _require(isinstance(s, (ir.Comment, ir.ReleaseScope)))
    return out, defined

  code, defined = rewrite_block(body[:-1], state, {v.uid for v in coords})
  _require(state.facts.same_expr(expr(store.index, state, defined), lane))
  next_val = expr(store.value, state, defined)
  _require(predecessors)
  corner = row_major_index(tuple(ops.isub(d, ops.ONE) for d in shape), shape)
  result = ir.Var("stencil_corner", buf.type.elt)
  tail = []
  for s in fn.body[position + 1 :]:
    _require(isinstance(s, (ir.Assign, ir.Check, ir.Release, ir.Comment, ir.ReleaseScope)))
    _require(not any(_uses(e, local) for e in ir.stmt_exprs(s)))
    if isinstance(s, ir.Release) and s.var is buf:
      continue
    if isinstance(s, ir.Assign) and isinstance(s.value, ir.Load) and s.value.buf is buf:
      _require(facts.same_expr(s.value.index, corner))
      s = ir.Assign(s.var, result)
    else:
      _require(not any(_uses(e, {buf.uid}) for e in ir.stmt_exprs(s)))
    if isinstance(s, ir.Assign):
      _require(s.var is not buf and s.var.uid not in local)
      _require(not any(_uses(dim, {s.var.uid}) for dim in shape))
      bind_metadata(s)
    tail.append(s)
  for r in fn.results:
    leaves = (r.buf, r.offset, *r.shape, *r.strides) if isinstance(r, ir.ArrayResult) else (r,)
    _require(not any(_uses(e, local | {buf.uid}) for e in leaves))
  zero = (ir.Const(0, buf.type.elt),)
  wf = ir.IndexWavefront(
    shape,
    coords,
    tuple(predecessors),
    tuple((v,) for v in predecessors.values()),
    (zero,) * len(predecessors),
    zero,
    code,
    (next_val,),
    (result,),
    loop.scope,
    normal=(1,) * len(shape),
  )
  fn.scope.owned.remove(buf)
  fn.body[:] = [s for s in prefix if s is not alloc] + [wf, *tail]


def schedule_stencil_loops(fn, options):
  if options.fusion:
    for pos, s in enumerate(fn.body):
      if isinstance(s, ir.ForRange):
        try:
          _rewrite(fn, pos, s)
        except _Unproved:
          continue
