"""Plan distributive IndexMap/IndexReduce computations by their axis dependencies.

Each factor names the axes its value depends on. An intermediate retains only
axes required by the output or another factor. Dynamic programming compares
binary trees by scalar combine/reduction iterations, then by temporary
size. The same plan can be emitted as index operators or supplied library calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import prod

from ..ndtypes import BufType
from ..syntax import ir, ops
from ..syntax.clone import subst_expr
from .analysis import IndexFacts
from .lowering import row_major_index
from .monoid_tile import _resolve_local

Tree = int | tuple["Tree", "Tree"]
Axes = frozenset[int]


@dataclass(frozen=True)
class Network:
  factors: tuple[Axes, ...]
  output: Axes

  ordered: bool = False

  def boundary(self, mask):
    inside = set()
    outside = set(self.output)
    for i, axes in enumerate(self.factors):
      (inside if mask & (1 << i) else outside).update(axes)
    return frozenset(inside & outside)


@lru_cache(maxsize=512)
def choose_tree(network: Network, sizes: tuple[int, ...], original: Tree | None) -> Tree | None:
  """Minimize combine/reduction iterations, then the largest intermediate."""
  if 0 in sizes:
    return None

  def volume(axes):
    return prod(sizes[i] for i in axes)

  n = len(network.factors)
  full = (1 << n) - 1
  best = {1 << i: (0, 0, axes, i) for i, axes in enumerate(network.factors)}

  def solve(mask, left_masks):
    axes = network.boundary(mask)
    size = volume(axes) if mask != full else 0
    for left in left_masks:
      lc, lp, la, lt = best[left]
      rc, rp, ra, rt = best[mask ^ left]
      score = lc + rc + volume(la | ra), max(lp, rp, size)
      if mask not in best or score < best[mask][:2]:
        best[mask] = (*score, axes, (lt, rt))

  if network.ordered or n > 8:
    # Interval DP bounds compiler time for long products and preserves the ABI
    # of pairwise kernels that require factors in their original order.
    for width in range(2, n + 1):
      for i in range(n - width + 1):
        solve(((1 << width) - 1) << i, (((1 << k) - 1) << i for k in range(1, width)))
  else:
    # Scalar factors commute. Consider all partitions, including nonadjacent
    # factors, once by placing the lowest numbered leaf on the left.
    for mask in range(1, full + 1):
      if mask in best:
        continue
      left = (mask - 1) & mask
      subsets = []
      while left:
        if left & (mask & -mask):
          subsets.append(left)
        left = (left - 1) & mask
      solve(mask, subsets)

  def old_cost(t):
    if isinstance(t, int):
      return 1 << t, 0, 0
    l, lc, lp = old_cost(t[0])
    r, rc, rp = old_cost(t[1])
    mask = l | r
    work = volume(best[l][2] | best[r][2])
    size = volume(best[mask][2]) if mask != full else 0
    return mask, lc + rc + work, max(lp, rp, size)

  orig_score = old_cost(original)[1:] if original is not None else (volume(frozenset().union(*network.factors)), 0)
  cost, peak, _, tree = best[full]
  return tree if (cost, peak) < orig_score else None


@dataclass(frozen=True)
class OrderGuard:
  network: Network
  dimensions: tuple[int | tuple[int, int], ...]
  original: Tree | None
  chosen: Tree | None

  def matches(self, leaves):
    sizes = tuple(dim if isinstance(dim, int) else leaves[dim[0]].shape[dim[1]] for dim in self.dimensions)
    return choose_tree(self.network, sizes, self.original) == self.chosen


def _plan(fn, factors, dimensions, outputs, original, *, ordered=False):
  if not 3 <= len(factors) <= 32:
    return None
  network = Network(tuple(map(frozenset, factors)), frozenset(outputs), ordered)
  observed = []
  sources = []
  for extent in dimensions:
    if isinstance(extent, ir.Const):
      observed.append(int(extent.value))
      sources.append(int(extent.value))
    elif isinstance(extent, ir.Var) and extent.uid in fn.dim_samples:
      leaf, axis, _ = fn.dim_facts[extent.uid]
      sources.append((leaf, axis))
      observed.append(fn.dim_samples[extent.uid])
    else:
      return None
  tree = choose_tree(network, tuple(observed), original)
  if any(isinstance(s, tuple) for s in sources):
    fn.order_guards.append(OrderGuard(network, tuple(sources), original, tree))
  return tree


def _terms(value, op):
  if isinstance(value, ir.Prim) and value.op == op and len(value.args) == 2:
    for arg in value.args:
      yield from _terms(arg, op)
  else:
    yield value


def _equation(m, facts, allocated):
  if not isinstance(m, ir.IndexMap) or m.ordered or m.warp_reduce or m.scope.owned:
    return None
  reductions = [s for s in m.body if isinstance(s, ir.IndexReduce)]
  stores = [s for s in m.body if isinstance(s, ir.Store)]
  if len(reductions) != 1 or len(stores) != 1:
    return None
  red, store = reductions[0], stores[0]
  if (
    store.atomic
    or store.buf.uid not in allocated
    or red.where is not None
    or red.pre
    or red.scope.owned
    or len(red.folds) != 1
    or not red.index
  ):
    return None
  fold = red.folds[0]
  if fold.carries or fold.combine or store.value is not fold.result:
    return None
  if not facts.same_expr(store.index, row_major_index(m.index, m.shape)):
    return None
  defs = {}
  for s in [*m.body, *red.body]:
    if (
      isinstance(s, ir.Assign)
      and s.var.uid not in defs
      and not any(isinstance(e, ir.RtCall) for e in ir.walk_expr(s.value))
    ):
      defs[s.var.uid] = s.value
    elif s is not red and s is not store and not isinstance(s, (ir.Comment, ir.ReleaseScope)):
      return None
  value = _resolve_local(fold.value, defs)
  if not isinstance(value, ir.Prim) or value.type is not fold.result.type:
    return None
  combine = value.op
  # Only laws with a known distributive operation and a neutral initializer.
  # Integer min-plus is unsound when addition wraps.
  law = fold.op, combine
  if law == ("add", "mul"):
    neutral = 0
  elif law in (("or", "and"), ("bitor", "bitand")):
    neutral = 0
  elif law == ("and", "or"):
    neutral = True
  elif law in (("min", "max"), ("max", "min")) and value.type.kind in "iu":
    neutral = None
  else:
    return None
  if fold.init is not None and (not isinstance(fold.init, ir.Const) or fold.init.value != neutral):
    return None
  terms = list(_terms(value, combine))
  if any(
    term.type is not value.type
    or any(isinstance(v, ir.Var) and (v.uid in defs or v is store.buf) for v in ir.walk_expr(term))
    for term in terms
  ):
    return None
  return m, red, store, combine, terms


def _emit_plan(fn, m, red, store, combine, factors, indexes, dims, original):
  fold = red.folds[0]
  elt = fold.result.type
  axes_by_var = {v.uid: i for i, v in enumerate(indexes)}
  axes = []
  for term in factors:
    refs = [x for x in ir.walk_expr(term) if isinstance(x, ir.Var)]
    axes.append(frozenset(axes_by_var[x.uid] for x in refs if x.uid in axes_by_var))
  if frozenset().union(*axes) != frozenset(range(len(indexes))):
    return None
  output = tuple(range(len(m.index)))
  tree = _plan(fn, axes, dims, output, original)
  if tree is None:
    return None
  emitted = []
  network = Network(tuple(axes), frozenset(output))

  def emit(t):
    if isinstance(t, int):
      return 1 << t, factors[t], axes[t]
    left_mask, a, ax = emit(t[0])
    right_mask, b, bx = emit(t[1])
    mask = left_mask | right_mask
    root = t is tree
    keep = tuple(sorted(network.boundary(mask)))
    contracted = tuple(sorted((ax | bx).difference(keep)))
    scope = ir.Scope("loop", fn.scope)
    active = (*keep, *contracted)
    new = {i: ir.Var("coord", ops.I) for i in active}
    subst = {indexes[i].uid: v for i, v in new.items()}
    product = ops.prim(combine, (subst_expr(a, subst), subst_expr(b, subst)), elt)
    body = []
    if contracted:
      acc, other, result = (ir.Var(n, elt) for n in ("acc", "other", "fold"))
      combined = subst_expr(fold.combined, {fold.a.uid: acc, fold.b.uid: other})
      step = ir.Fold(result, product, acc, other, [], combined, fold.init, fold.op, fold.empty)
      body.append(
        ir.IndexReduce(
          tuple(dims[i] for i in contracted),
          tuple(new[i] for i in contracted),
          [],
          [step],
          ir.Scope("loop", scope),
          scope,
          loc=red.loc,
        )
      )
      product = result
    shape = tuple(dims[i] for i in keep)
    indices = tuple(new[i] for i in keep)
    buf = store.buf if root else ir.Var("factor", BufType(elt))
    if not root:
      emitted.append(ir.Alloc(buf, ops.iprod(shape), False))
      fn.scope.owned.append(buf)
    body.extend([ir.Store(buf, row_major_index(indices, shape), product), ir.ReleaseScope(scope)])
    emitted.append(ir.IndexMap(shape, indices, body, scope, loc=m.loc))
    for subtree, operand in [(t[0], a), (t[1], b)]:
      if not isinstance(subtree, int):
        emitted.append(ir.Release(operand.buf))
    return mask, ir.Load(buf, row_major_index(tuple(indexes[i] for i in keep), shape)), frozenset(keep)

  emit(tree)
  return emitted


@dataclass(frozen=True)
class MatrixView:
  buf: ir.Var
  offset: ir.Expr
  stride: ir.Expr
  transposed: ir.Expr
  rows: ir.Expr
  cols: ir.Expr

  @property
  def arguments(self):
    return self.buf, self.offset, self.stride, self.transposed


@dataclass
class LibraryProduct:
  position: int
  precision: ir.Expr
  dest: MatrixView
  left: MatrixView
  right: MatrixView


def _reference_counts(fn):
  from collections import Counter

  uses = Counter()
  for s in ir.walk_stmts(fn.body):
    for e in ir.stmt_exprs(s):
      uses.update(v.uid for v in ir.walk_expr(e) if isinstance(v, ir.Var))
    if isinstance(s, ir.Release):
      uses[s.var.uid] += 1
  for result in fn.results:
    values = (
      (result.buf, *result.shape, *result.strides, result.offset) if isinstance(result, ir.ArrayResult) else (result,)
    )
    for expr in values:
      uses.update(v.uid for v in ir.walk_expr(expr) if isinstance(v, ir.Var))

  return uses


def _blas_regions(fn, facts, uses):
  """Recover indexed factors from effect-free regions of the CPU BLAS ABI."""
  replacement = {}
  removed = set()
  retired = set()
  producers = {}
  alloc = {}

  def flush():
    # Walk roots first so a full network is considered before its subtrees.
    handled = set()
    for root in reversed(list(producers.values())):
      if root.position in handled:
        continue
      leaves = []
      operations = []

      def visit(view):
        source = producers.get(view.buf.uid)
        if (
          source is not None
          and len(operations) < 31
          and uses[view.buf.uid] == 2
          and facts.same_expr(view.offset, ops.ZERO)
          and facts.same_expr(view.transposed, ops.ZERO)
          and facts.same_expr(view.stride, source.dest.stride)
          and facts.same_expr(view.rows, source.dest.rows)
          and facts.same_expr(view.cols, source.dest.cols)
        ):
          operations.append(source)
          return visit(source.left), visit(source.right)
        leaves.append(view)
        return len(leaves) - 1

      original = visit(root.left), visit(root.right)
      handled.update(s.position for s in operations)
      if not operations:
        continue
      dims = (leaves[0].rows, *(a.cols for a in leaves))
      axes = [(i, i + 1) for i in range(len(leaves))]
      plan = _plan(fn, axes, dims, (0, len(leaves)), original, ordered=True)
      if plan is None:
        continue
      code = []

      def emit(t):
        if isinstance(t, int):
          return leaves[t]
        a, b = emit(t[0]), emit(t[1])
        if t is plan:
          dest = root.dest
        else:
          buf = ir.Var("factor", root.dest.buf.type)
          fn.scope.owned.append(buf)
          code.append(ir.Alloc(buf, ops.imul(a.rows, b.cols), False))
          dest = MatrixView(buf, ops.ZERO, b.cols, ops.ZERO, a.rows, b.cols)
        args = (root.precision, dest.buf, dest.offset, *a.arguments, *b.arguments, a.rows, b.cols, a.cols)
        code.append(ir.Assign(ir.Var("blas", ops.I), ir.RtCall("gemm", args, ops.I)))
        for node, operand in [(t[0], a), (t[1], b)]:
          if not isinstance(node, int):
            code.append(ir.Release(operand.buf))
        return dest

      emit(plan)
      replacement[root.position] = code
      for source in operations:
        uid = source.dest.buf.uid
        removed.update((alloc[uid], source.position))
        retired.add(uid)
    producers.clear()
    alloc.clear()

  for pos, s in enumerate(fn.body):
    if isinstance(s, ir.Alloc) and s.var.uid not in alloc:
      alloc[s.var.uid] = pos
      continue
    if isinstance(s, ir.Assign) and isinstance(s.value, ir.RtCall) and s.value.name == "gemm":
      flag, dest, offset, a, ao, lda, ta, b, bo, ldb, tb, m, n, k = s.value.args
      if dest.uid in alloc and dest.uid not in producers and uses[s.var.uid] == 0 and facts.same_expr(offset, ops.ZERO):
        producers[dest.uid] = LibraryProduct(
          pos,
          flag,
          MatrixView(dest, offset, n, ops.ZERO, m, n),
          MatrixView(a, ao, lda, ta, m, k),
          MatrixView(b, bo, ldb, tb, k, n),
        )
        continue
    if isinstance(s, (ir.Check, ir.Assign, ir.Comment)) and all(
      not isinstance(v, (ir.Load, ir.RtCall)) for expr in ir.stmt_exprs(s) for v in ir.walk_expr(expr)
    ):
      continue
    flush()
  flush()
  if replacement:
    fn.body = [part for pos, s in enumerate(fn.body) if pos not in removed for part in replacement.get(pos, [s])]
    fn.scope.owned = [v for v in fn.scope.owned if v.uid not in retired]


def _coordinates(index, shape, indexes, dims, facts):
  """Prove a read of a producer is a projection or permutation of consumer axes."""
  from itertools import product

  choices = [[i for i, d in enumerate(dims) if facts.same_expr(d, extent)] for extent in shape]
  if prod(map(len, choices)) > 256:
    return None
  for axes in product(*choices):
    if len(set(axes)) == len(axes):
      coords = tuple(indexes[i] for i in axes)
      if facts.same_expr(index, row_major_index(coords, shape)):
        return coords
  return None


def _index_regions(fn, facts, uses):
  equations = {}
  allocated = {}
  replace = {}
  retired = set()

  def flush():
    handled = set()
    for pos, eq in reversed(list(equations.values())):
      if pos in handled:
        continue
      m, red, store, combine, terms = eq
      fold = red.folds[0]
      indexes = list(m.index + red.index)
      dims = list(m.shape + red.shape)
      factors = []
      consumed = []

      def visit(term):
        source = equations.get(term.buf.uid) if isinstance(term, ir.Load) else None
        if source is not None and len(consumed) < 31 and uses[term.buf.uid] == 2:
          ppos, (pm, pr, ps, pc, pt) = source
          if (
            ppos < pos
            and pc == combine
            and pr.folds[0].op == fold.op
            and len(pt) == 2
            and ps.value.type is fold.result.type
          ):
            coords = _coordinates(term.index, pm.shape, indexes, dims, facts)
            if coords is not None:
              consumed.append((ppos, ps.buf.uid))
              subst = {v.uid: w for v, w in zip(pm.index, coords, strict=True)}
              indexes.extend(pr.index)
              dims.extend(pr.shape)
              return tuple(visit(subst_expr(t, subst)) for t in pt)
        factors.append(term)
        return len(factors) - 1

      if len(terms) == 2:
        original = tuple(visit(term) for term in terms)
        if not consumed:
          continue
      else:
        original = None
        factors = list(terms)
      code = _emit_plan(fn, m, red, store, combine, factors, indexes, dims, original)
      if code is None:
        continue
      replace[pos] = code
      for ppos, uid in consumed:
        handled.add(ppos)
        replace[ppos] = []
        replace[allocated[uid]] = []
        retired.add(uid)
    equations.clear()
    allocated.clear()

  for pos, s in enumerate(fn.body):
    if isinstance(s, ir.Alloc) and s.var.uid not in allocated:
      allocated[s.var.uid] = pos
      continue
    if isinstance(s, ir.IndexMap):
      eq = _equation(s, facts, allocated)
      if eq is not None and eq[2].buf.uid not in equations:
        equations[eq[2].buf.uid] = (pos, eq)
        continue
      # Harmless layout copies can sit between contractions on the CPU.
      writes = [st for st in s.body if isinstance(st, ir.Store)]
      if (
        len(writes) == 1
        and writes[0].buf.uid in allocated
        and uses[writes[0].buf.uid] == 2
        and isinstance(writes[0].value, ir.Load)
        and all(isinstance(st, (ir.Store, ir.ReleaseScope)) for st in s.body)
      ):
        continue
    if isinstance(s, (ir.Check, ir.Assign, ir.Comment)) and all(
      not isinstance(v, (ir.Load, ir.RtCall)) for expr in ir.stmt_exprs(s) for v in ir.walk_expr(expr)
    ):
      continue
    flush()
  flush()
  fn.body = [part for pos, s in enumerate(fn.body) for part in replace.get(pos, [s])]
  fn.scope.owned = [v for v in fn.scope.owned if v.uid not in retired]


def plan_index_networks(fn, options):
  if not options.fusion:
    return
  facts = IndexFacts.from_function(fn)
  uses = _reference_counts(fn)
  _index_regions(fn, facts, uses)
  if options.blas:
    _blas_regions(fn, facts, uses)
