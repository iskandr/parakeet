"""Generalized Variable Elimination (GVE) over distributive IndexMap/IndexReduce networks.

Unifies multi-tensor contraction ordering across scalar semirings, structured
multi-field semimodules, arbitrary nonlinear factor payloads, varying tensor
ranks, and carried witness reductions (e.g. tropical argmin / Viterbi):

* **Hypergraph representation:** Each pure factor sub-expression ``phi_e`` is an
  opaque hyperedge over the subset of index axes ``S_e`` it depends on, carrying
  a payload width (field count / byte weight). Factors may be arbitrary pure
  expressions (transcendentals, masks, higher-rank indexing) over any number of
  input tensors of varying ranks and shapes.
* **Semirings & semimodules:** Supports commutative distributive pairs
  ``(⊕, ⊗)`` — sum-product ``(+, *)``, float tropical ``(min, +)`` / ``(max, +)``,
  bottleneck ``(min, max)`` / ``(max, min)``, boolean ``(or, and)`` / ``(and, or)``,
  bitwise ``(|, &)`` / ``(&, |)`` / ``(^, &)`` — as well as **multi-field
  semimodule actions** ``a_scalar ⊙ (p_0, ..., p_{k-1})`` where a structured
  tuple/record payload shares one scalar factor network, and **carried witness
  folds** where non-witness axes can be eliminated before the carried reduction.
* **Roofline & payload-width cost model:** Minimizes compute + bandwidth-weighted
  traffic and peak intermediate footprint, naturally contracting cheap scalar
  sub-networks before touching wide structured payloads.
* **On-chip lazy fusion:** Tree steps that eliminate no axes (``contracted == ()``)
  are inlined directly into their consumer instead of materializing an outer-
  product temporary.
* **Dynamic shape guards:** Emits ``OrderGuard`` entries so specializations reuse
  compiled plans whenever runtime shapes select the same optimal elimination tree.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import prod

from ..ndtypes import BufType, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import Cloner, subst_expr
from .algebraic_properties import infer_semiring_ir
from .analysis import IndexFacts, is_pure_expr
from .lowering import row_major_index

Tree = int | tuple["Tree", "Tree"]
Axes = frozenset[int]

# Relative weight of memory traffic (elements * field_width) vs. combine iterations.
# Keeps scalar iteration count dominant while breaking ties and wide-payload
# trade-offs in favor of lower memory traffic.
_TRAFFIC_NUM = 1
_TRAFFIC_DEN = 8


@dataclass(frozen=True)
class Network:
  factors: tuple[Axes, ...]
  output: Axes
  ordered: bool = False
  widths: tuple[int, ...] = ()

  def factor_width(self, idx: int) -> int:
    return self.widths[idx] if idx < len(self.widths) else 1

  def mask_width(self, mask: int) -> int:
    if not self.widths:
      return 1
    w = 1
    m = mask
    i = 0
    while m:
      if m & 1:
        fw = self.widths[i]
        if fw > w:
          w = fw
      m >>= 1
      i += 1
    return w

  def boundary(self, mask: int) -> Axes:
    inside: set[int] = set()
    outside: set[int] = set(self.output)
    for i, axes in enumerate(self.factors):
      (inside if mask & (1 << i) else outside).update(axes)
    return frozenset(inside & outside)


def _step_score(
  la: Axes,
  ra: Axes,
  keep: Axes,
  lw: int,
  rw: int,
  out_w: int,
  sizes: tuple[int, ...],
  is_root: bool,
) -> tuple[int, int]:
  """Roofline-inspired (work + weighted traffic, peak intermediate volume) for merging two subtrees."""

  def volume(axes: Axes) -> int:
    return prod(sizes[i] for i in axes)

  union_axes = la | ra
  contracted = union_axes - keep
  work = volume(union_axes) * out_w
  # Uncontracted steps are inlined lazily by the emitter, so they incur no write traffic or temp storage.
  if not contracted or is_root:
    temp_vol = 0
  else:
    temp_vol = volume(keep) * out_w
  read_vol = volume(la) * lw + volume(ra) * rw
  traffic = read_vol + temp_vol
  # Integer-scaled score avoids float nondeterminism in lru_cache / tuple comparison.
  cost = work * _TRAFFIC_DEN + traffic * _TRAFFIC_NUM
  return cost, temp_vol


def _greedy_tree(network: Network, sizes: tuple[int, ...]) -> tuple[int, int, Tree]:
  """Greedy minimum-cost hypergraph contraction for large unordered networks (n > 10)."""
  n = len(network.factors)
  # Each active item: (mask, cost, peak, axes, width, tree)
  active = [(1 << i, 0, 0, axes, network.factor_width(i), i) for i, axes in enumerate(network.factors)]
  full = (1 << n) - 1
  while len(active) > 1:
    best_pair = None
    best_entry = None
    m_len = len(active)
    for i in range(m_len):
      mi, ci, pi, ai, wi, ti = active[i]
      for j in range(i + 1, m_len):
        mj, cj, pj, aj, wj, tj = active[j]
        mask = mi | mj
        keep = network.boundary(mask)
        out_w = max(wi, wj)
        step_cost, temp_vol = _step_score(ai, aj, keep, wi, wj, out_w, sizes, mask == full)
        # Prefer pairs that share axes (reduce dimensionality) on ties.
        shared = len(ai & aj)
        rank = (step_cost, temp_vol, -shared, i, j)
        if best_pair is None or rank < best_pair:
          best_pair = rank
          best_entry = (i, j, (mask, ci + cj + step_cost, max(pi, pj, temp_vol), keep, out_w, (ti, tj)))
    assert best_entry is not None
    i, j, merged = best_entry
    active[i] = merged
    active.pop(j)
  _, cost, peak, _, _, tree = active[0]
  return cost, peak, tree


@lru_cache(maxsize=1024)
def choose_tree(network: Network, sizes: tuple[int, ...], original: Tree | None) -> Tree | None:
  """Minimize roofline-weighted combine/traffic cost, then largest intermediate."""
  if 0 in sizes:
    return None

  n = len(network.factors)
  full = (1 << n) - 1

  def volume(axes: Axes) -> int:
    return prod(sizes[i] for i in axes)

  if not network.ordered and n > 10:
    cost, peak, tree = _greedy_tree(network, sizes)
    best_full = (cost, peak, tree)
  else:
    best: dict[int, tuple[int, int, Axes, int, Tree]] = {
      1 << i: (0, 0, axes, network.factor_width(i), i) for i, axes in enumerate(network.factors)
    }

    def solve(mask: int, left_masks):
      keep = network.boundary(mask)
      is_root = mask == full
      for left in left_masks:
        lc, lp, la, lw, lt = best[left]
        rc, rp, ra, rw, rt = best[mask ^ left]
        out_w = max(lw, rw)
        step_cost, temp_vol = _step_score(la, ra, keep, lw, rw, out_w, sizes, is_root)
        score = (lc + rc + step_cost, max(lp, rp, temp_vol))
        if mask not in best or score < best[mask][:2]:
          best[mask] = (*score, keep, out_w, (lt, rt))

    if network.ordered:
      # Interval DP preserves the ABI of pairwise kernels (e.g. BLAS chains)
      # that require factors in their original left-to-right order.
      for width in range(2, n + 1):
        for i in range(n - width + 1):
          solve(((1 << width) - 1) << i, (((1 << k) - 1) << i for k in range(1, width)))
    else:
      # Commutative factors: consider every partition once by pinning the lowest bit to the left.
      for mask in range(1, full + 1):
        if mask in best:
          continue
        left = (mask - 1) & mask
        subsets = []
        low = mask & -mask
        while left:
          if left & low:
            subsets.append(left)
          left = (left - 1) & mask
        solve(mask, subsets)
    c, p, _, _, t = best[full]
    best_full = (c, p, t)

  def old_cost(t: Tree) -> tuple[int, int, int, Axes, int]:
    if isinstance(t, int):
      return 1 << t, 0, 0, network.factors[t], network.factor_width(t)
    lm, lc, lp, la, lw = old_cost(t[0])
    rm, rc, rp, ra, rw = old_cost(t[1])
    mask = lm | rm
    keep = network.boundary(mask)
    out_w = max(lw, rw)
    step_cost, temp_vol = _step_score(la, ra, keep, lw, rw, out_w, sizes, mask == full)
    return mask, lc + rc + step_cost, max(lp, rp, temp_vol), keep, out_w

  if original is not None:
    _, oc, op, _, _ = old_cost(original)
    orig_score = (oc, op)
  else:
    all_axes = frozenset().union(*network.factors)
    total_w = network.mask_width(full)
    # Single flat loop over all axes: reads every factor over the full union box.
    flat_work = volume(all_axes) * total_w
    flat_read = sum(volume(ax) * network.factor_width(i) for i, ax in enumerate(network.factors))
    orig_score = (flat_work * _TRAFFIC_DEN + flat_read * _TRAFFIC_NUM, 0)

  cost, peak, tree = best_full
  return tree if (cost, peak) < orig_score else None


@dataclass(frozen=True)
class OrderGuard:
  network: Network
  dimensions: tuple[int | tuple[int, int], ...]
  original: Tree | None
  chosen: Tree | None

  def matches(self, leaves) -> bool:
    sizes = tuple(dim if isinstance(dim, int) else leaves[dim[0]].shape[dim[1]] for dim in self.dimensions)
    return choose_tree(self.network, sizes, self.original) == self.chosen


def _plan(fn, factors, dimensions, outputs, original, *, ordered=False, widths=()):
  if not 3 <= len(factors) <= 32:
    return None
  network = Network(tuple(map(frozenset, factors)), frozenset(outputs), ordered, tuple(widths))
  observed = []
  sources = []
  for extent in dimensions:
    if isinstance(extent, ir.Const):
      observed.append(int(extent.value))
      sources.append(int(extent.value))
    elif isinstance(extent, ir.Var) and extent.uid in fn.dim_samples and extent.uid in fn.dim_facts:
      leaf, axis, _ = fn.dim_facts[extent.uid]
      sources.append((leaf, axis))
      observed.append(fn.dim_samples[extent.uid])
    else:
      return None
  tree = choose_tree(network, tuple(observed), original)
  if any(isinstance(s, tuple) for s in sources):
    fn.order_guards.append(OrderGuard(network, tuple(sources), original, tree))
  return tree


# ---------------------------------------------------------------------------
# Semiring & semimodule recognition
# ---------------------------------------------------------------------------


def _semiring_neutral(fold_op: str | None, combine_op: str, elt: ScalarType) -> tuple[bool, object]:
  """Return ``(supported, neutral_init)`` for a commutative distributive pair ``(fold_op, combine_op)``.

  ``neutral_init`` is the identity value accepted for ``fold.init`` (in addition
  to ``None`` for empty-checked reductions).
  """
  law = (fold_op, combine_op)
  if law == ("add", "mul"):
    return True, 0
  if law in (("min", "add"), ("max", "add")):
    # Floating-point tropical (min-plus / max-plus) distributes cleanly without
    # integer wraparound overflow.
    if elt.kind == "f":
      return True, (float("inf") if fold_op == "min" else float("-inf"))
    return False, None
  if law in (("min", "max"), ("max", "min")):
    if elt.kind in "iuf":
      if elt.kind == "f":
        return True, (float("inf") if fold_op == "min" else float("-inf"))
      return True, None
    return False, None
  if law in (("or", "and"), ("bitor", "bitand"), ("xor", "and"), ("bitxor", "bitand")):
    return True, 0
  if law == ("and", "or"):
    return True, True
  if law == ("bitand", "bitor"):
    return True, -1
  return False, None


def _init_matches_neutral(init: ir.Expr | None, neutral: object) -> bool:
  if init is None:
    return True
  if not isinstance(init, ir.Const):
    return False
  if neutral is None:
    return False
  val = init.value
  if isinstance(neutral, bool):
    return bool(val) is neutral
  return val == neutral


def _inline_pure_defs(expr: ir.Expr, defs: dict[int, ir.Expr], seen: frozenset[int] = frozenset()) -> ir.Expr:
  """Recursively inline pure local SSA definitions so arbitrary factor payloads become self-contained."""
  if isinstance(expr, ir.Var):
    if expr.uid in defs and expr.uid not in seen:
      return _inline_pure_defs(defs[expr.uid], defs, seen | {expr.uid})
    return expr
  if isinstance(expr, ir.Load):
    return ir.Load(expr.buf, _inline_pure_defs(expr.index, defs, seen))
  if isinstance(expr, ir.Prim):
    return ops.prim(expr.op, tuple(_inline_pure_defs(a, defs, seen) for a in expr.args), expr.type)
  if isinstance(expr, ir.Cast):
    return ops.cast(_inline_pure_defs(expr.arg, defs, seen), expr.type)
  return expr


def _terms(value: ir.Expr, op: str):
  if isinstance(value, ir.Prim) and value.op == op and len(value.args) == 2:
    for arg in value.args:
      yield from _terms(arg, op)
  else:
    yield value


def _expr_axes(expr: ir.Expr, axes_by_var: dict[int, int]) -> Axes:
  return frozenset(axes_by_var[v.uid] for v in ir.walk_expr(expr) if isinstance(v, ir.Var) and v.uid in axes_by_var)


def _expr_key(expr: ir.Expr) -> object:
  """Structural equality key for matching shared scalar factors across multi-field folds."""
  if isinstance(expr, ir.Const):
    return ("c", expr.value, expr.type.name)
  if isinstance(expr, ir.Var):
    return ("v", expr.uid)
  if isinstance(expr, ir.Load):
    return ("l", expr.buf.uid, _expr_key(expr.index))
  if isinstance(expr, ir.Cast):
    return ("cast", expr.type.name, _expr_key(expr.arg))
  if isinstance(expr, ir.Prim):
    return ("p", expr.op, expr.type.name, tuple(_expr_key(a) for a in expr.args))
  return ("o", id(expr))


def _group_same_scope_factors(
  factors: list[ir.Expr],
  axes: list[Axes],
  combine: str,
  elt: ScalarType,
) -> tuple[list[ir.Expr], list[Axes]]:
  """Merge scalar factors that share the exact same axis support into one hyperedge.

  Shrinks the hypergraph before DP and prevents redundant temporary buffers
  when several terms live on identical coordinates (e.g. ``f(A[i,j]) * g(B[i,j])``).
  """
  grouped: dict[Axes, list[ir.Expr]] = {}
  order: list[Axes] = []
  for expr, ax in zip(factors, axes, strict=True):
    if ax not in grouped:
      grouped[ax] = [expr]
      order.append(ax)
    else:
      grouped[ax].append(expr)
  if len(order) == len(factors):
    return factors, axes
  out_factors: list[ir.Expr] = []
  out_axes: list[Axes] = []
  for ax in order:
    exprs = grouped[ax]
    acc = exprs[0]
    for nxt in exprs[1:]:
      acc = ops.prim(combine, (acc, nxt), elt)
    out_factors.append(acc)
    out_axes.append(ax)
  return out_factors, out_axes


def _collect_local_defs(m: ir.IndexMap, red: ir.IndexReduce, stores: list[ir.Store]) -> dict[int, ir.Expr] | None:
  """Extract pure local SSA assignments inside ``m`` and ``red``."""
  store_ids = {id(st) for st in stores}
  defs: dict[int, ir.Expr] = {}
  for s in [*m.body, *red.body]:
    if isinstance(s, ir.Assign):
      if s.var.uid in defs or not is_pure_expr(s.value):
        return None
      defs[s.var.uid] = s.value
    elif s is not red and id(s) not in store_ids and not isinstance(s, (ir.Comment, ir.ReleaseScope)):
      return None
  return defs


# ---------------------------------------------------------------------------
# Single-field scalar & carried-witness equations
# ---------------------------------------------------------------------------


def _equation(m: ir.IndexMap, facts: IndexFacts, allocated: dict[int, int]):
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
  if fold.carries or store.value is not fold.result:
    return None
  if not facts.same_expr(store.index, row_major_index(m.index, m.shape)):
    return None
  defs = _collect_local_defs(m, red, stores)
  if defs is None:
    return None
  value = _inline_pure_defs(fold.value, defs)
  if not isinstance(value, ir.Prim) or value.type is not fold.result.type:
    return None
  combine = value.op
  sr = infer_semiring_ir(fold, combine, value.type)
  if sr is None or not _init_matches_neutral(fold.init, sr.add_identity):
    return None
  terms = list(_terms(value, combine))
  if any(
    term.type is not value.type
    or not is_pure_expr(term)
    or any(isinstance(v, ir.Var) and v is store.buf for v in ir.walk_expr(term))
    for term in terms
  ):
    return None
  return m, red, store, combine, terms


# ---------------------------------------------------------------------------
# Structured multi-field semimodule equations:
#   Out_c[O] = ⊕_E ( (⊗_i phi_i(S_i)) ⊙ P_c(S_P) )
# ---------------------------------------------------------------------------


@dataclass
class _SemimoduleEq:
  m: ir.IndexMap
  red: ir.IndexReduce
  stores: list[ir.Store]
  folds: list[ir.Fold]
  combine: str
  shared_factors: list[ir.Expr]
  payload_fields: list[ir.Expr]  # one per fold/store


def _semimodule_equation(m: ir.IndexMap, facts: IndexFacts, allocated: dict[int, int]) -> _SemimoduleEq | None:
  """Recognize a multi-field structured reduction sharing a distributive scalar factor network."""
  if not isinstance(m, ir.IndexMap) or m.ordered or m.warp_reduce or m.scope.owned:
    return None
  reductions = [s for s in m.body if isinstance(s, ir.IndexReduce)]
  stores = [s for s in m.body if isinstance(s, ir.Store)]
  if len(reductions) != 1 or len(stores) < 2:
    return None
  red = reductions[0]
  if red.where is not None or red.pre or red.scope.owned or not red.index:
    return None
  if len(red.folds) != len(stores):
    return None
  expected_idx = row_major_index(m.index, m.shape)
  store_by_result: dict[int, ir.Store] = {}
  for st in stores:
    if st.atomic or st.buf.uid not in allocated or not isinstance(st.value, ir.Var):
      return None
    if not facts.same_expr(st.index, expected_idx):
      return None
    store_by_result[st.value.uid] = st
  ordered_stores: list[ir.Store] = []
  for fold in red.folds:
    st = store_by_result.get(fold.result.uid)
    if st is None or fold.carries or fold.combine:
      return None
    ordered_stores.append(st)

  defs = _collect_local_defs(m, red, stores)
  if defs is None:
    return None

  base_fold = red.folds[0]
  elt = base_fold.result.type
  if any(f.op != base_fold.op or f.result.type is not elt for f in red.folds):
    return None
  val0 = _inline_pure_defs(base_fold.value, defs)
  if not isinstance(val0, ir.Prim) or val0.type is not elt:
    return None
  combine = val0.op
  supported, neutral = _semiring_neutral(base_fold.op, combine, elt)
  if not supported or any(not _init_matches_neutral(f.init, neutral) for f in red.folds):
    return None

  out_bufs = {st.buf.uid for st in ordered_stores}
  term_lists: list[list[ir.Expr]] = []
  for f in red.folds:
    v = _inline_pure_defs(f.value, defs)
    if not isinstance(v, ir.Prim) or v.op != combine or v.type is not elt:
      return None
    ts = list(_terms(v, combine))
    if len(ts) < 3:
      return None
    if any(
      t.type is not elt
      or not is_pure_expr(t)
      or any(isinstance(x, ir.Var) and x.uid in out_bufs for x in ir.walk_expr(t))
      for t in ts
    ):
      return None
    term_lists.append(ts)

  # Find the maximal multiset of factors common to all p fields; the remainder in each field is its payload P_c.
  key_lists = [[_expr_key(t) for t in ts] for ts in term_lists]
  common_counts = Counter(key_lists[0])
  for kl in key_lists[1:]:
    common_counts &= Counter(kl)
  if sum(common_counts.values()) < 2:
    return None

  shared_factors: list[ir.Expr] = []
  rem0 = Counter(common_counts)
  for t, k in zip(term_lists[0], key_lists[0], strict=True):
    if rem0[k] > 0:
      shared_factors.append(t)
      rem0[k] -= 1

  payload_fields: list[ir.Expr] = []
  for ts, kl in zip(term_lists, key_lists, strict=True):
    rem = Counter(common_counts)
    private = []
    for t, k in zip(ts, kl, strict=True):
      if rem[k] > 0:
        rem[k] -= 1
      else:
        private.append(t)
    if not private:
      return None
    acc = private[0]
    for nxt in private[1:]:
      acc = ops.prim(combine, (acc, nxt), elt)
    payload_fields.append(acc)

  return _SemimoduleEq(m, red, ordered_stores, list(red.folds), combine, shared_factors, payload_fields)


# ---------------------------------------------------------------------------
# Carried-witness (e.g. tropical argmin / Viterbi) pre-elimination
# ---------------------------------------------------------------------------


@dataclass
class _CarriedEq:
  m: ir.IndexMap
  red: ir.IndexReduce
  stores: list[ir.Store]
  fold: ir.Fold
  combine: str
  terms: list[ir.Expr]
  witness_axes: Axes  # reduction axes referenced by carries (must stay in the final carried reduction)


def _carried_equation(m: ir.IndexMap, facts: IndexFacts, allocated: dict[int, int]) -> _CarriedEq | None:
  """Recognize a carried witness fold (e.g. argmin/argmax over a distributive score network)."""
  if not isinstance(m, ir.IndexMap) or m.ordered or m.warp_reduce or m.scope.owned:
    return None
  reductions = [s for s in m.body if isinstance(s, ir.IndexReduce)]
  stores = [s for s in m.body if isinstance(s, ir.Store)]
  if len(reductions) != 1 or not stores:
    return None
  red = reductions[0]
  if red.where is not None or red.pre or red.scope.owned or len(red.folds) != 1 or len(red.index) < 2:
    return None
  fold = red.folds[0]
  if not fold.carries or fold.combine or fold.op not in ("min", "max"):
    return None
  expected_idx = row_major_index(m.index, m.shape)
  allowed_vals = {fold.result.uid, *(c.result.uid for c in fold.carries)}
  for st in stores:
    if (
      st.atomic
      or st.buf.uid not in allocated
      or not isinstance(st.value, ir.Var)
      or st.value.uid not in allowed_vals
      or not facts.same_expr(st.index, expected_idx)
    ):
      return None
  defs = _collect_local_defs(m, red, stores)
  if defs is None:
    return None
  value = _inline_pure_defs(fold.value, defs)
  if not isinstance(value, ir.Prim) or value.type is not fold.result.type:
    return None
  combine = value.op
  supported, neutral = _semiring_neutral(fold.op, combine, value.type)
  if not supported or not _init_matches_neutral(fold.init, neutral):
    return None
  out_bufs = {st.buf.uid for st in stores}
  terms = list(_terms(value, combine))
  if len(terms) < 3:
    return None
  if any(
    t.type is not value.type
    or not is_pure_expr(t)
    or any(isinstance(x, ir.Var) and x.uid in out_bufs for x in ir.walk_expr(t))
    for t in terms
  ):
    return None

  indexes = list(m.index + red.index)
  axes_by_var = {v.uid: i for i, v in enumerate(indexes)}
  witness_axes: set[int] = set()
  for carry in fold.carries:
    cval = _inline_pure_defs(carry.value, defs)
    witness_axes.update(_expr_axes(cval, axes_by_var))
  # Witness axes must be a strict subset of reduction axes so at least one non-witness axis can be eliminated.
  red_axis_set = set(range(len(m.index), len(indexes)))
  if not (witness_axes & red_axis_set) or red_axis_set <= witness_axes:
    return None
  return _CarriedEq(m, red, stores, fold, combine, terms, frozenset(witness_axes))


# ---------------------------------------------------------------------------
# Emitters (scalar, multi-field semimodule, and carried witness)
# ---------------------------------------------------------------------------


def _emit_plan(fn, m, red, store, combine, factors, indexes, dims, original):
  fold = red.folds[0]
  elt = fold.result.type
  axes_by_var = {v.uid: i for i, v in enumerate(indexes)}
  raw_axes = [_expr_axes(term, axes_by_var) for term in factors]
  if original is None:
    factors, axes = _group_same_scope_factors(factors, raw_axes, combine, elt)
  else:
    axes = raw_axes
  if frozenset().union(*axes) != frozenset(range(len(indexes))):
    return None
  output = tuple(range(len(m.index)))
  tree = _plan(fn, axes, dims, output, original)
  if tree is None:
    return None
  emitted: list[ir.Stmt] = []
  network = Network(tuple(axes), frozenset(output))

  def emit(t: Tree):
    if isinstance(t, int):
      return 1 << t, factors[t], axes[t], None
    left_mask, a, ax, a_buf = emit(t[0])
    right_mask, b, bx, b_buf = emit(t[1])
    mask = left_mask | right_mask
    root = t is tree
    keep = tuple(sorted(network.boundary(mask)))
    contracted = tuple(sorted((ax | bx).difference(keep)))
    # On-chip lazy fusion: if an internal node contracts zero axes, inline the
    # pointwise combination directly into its parent instead of materializing an
    # outer-product temporary buffer.
    if not contracted and not root:
      combined_expr = ops.prim(combine, (a, b), elt)
      # Note: any child buffers (a_buf, b_buf) remain live until consumed at a materialized ancestor.
      return mask, combined_expr, frozenset(keep), (a_buf, b_buf)

    scope = ir.Scope("loop", fn.scope)
    active = (*keep, *contracted)
    new = {i: ir.Var("coord", ops.I) for i in active}
    subst = {indexes[i].uid: v for i, v in new.items()}
    product = ops.prim(combine, (subst_expr(a, subst), subst_expr(b, subst)), elt)
    body: list[ir.Stmt] = []
    if contracted:
      acc, other, result = (ir.Var(n, elt) for n in ("acc", "other", "fold"))
      cloner = Cloner({fold.a.uid: acc, fold.b.uid: other})
      comb_block = cloner.block(fold.combine)
      combined = cloner.expr(fold.combined)
      step = ir.Fold(result, product, acc, other, comb_block, combined, fold.init, fold.op, fold.empty)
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
    for release_buf in _flatten_bufs(a_buf, b_buf):
      emitted.append(ir.Release(release_buf))
    return mask, ir.Load(buf, row_major_index(tuple(indexes[i] for i in keep), shape)), frozenset(keep), buf

  emit(tree)
  return emitted


def _flatten_bufs(*items):
  out = []
  for item in items:
    if item is None:
      continue
    if isinstance(item, tuple):
      out.extend(_flatten_bufs(*item))
    else:
      out.append(item)
  return out


def _emit_semimodule_plan(fn, eq: _SemimoduleEq):
  """Plan and emit a structured multi-field semimodule contraction.

  Scalar factors contract in the scalar semiring; once the structured payload
  hyperedge enters, all ``p`` fields are contracted and stored together in one
  fused multi-field ``IndexMap`` / ``IndexReduce``.
  """
  m, red, stores, folds, combine = eq.m, eq.red, eq.stores, eq.folds, eq.combine
  p = len(folds)
  elt = folds[0].result.type
  indexes = list(m.index + red.index)
  dims = list(m.shape + red.shape)
  axes_by_var = {v.uid: i for i, v in enumerate(indexes)}

  scalar_axes = [_expr_axes(t, axes_by_var) for t in eq.shared_factors]
  scalar_factors, scalar_axes = _group_same_scope_factors(eq.shared_factors, scalar_axes, combine, elt)
  payload_axes = frozenset().union(*(_expr_axes(pf, axes_by_var) for pf in eq.payload_fields))

  all_axes = [*scalar_axes, payload_axes]
  if frozenset().union(*all_axes) != frozenset(range(len(indexes))):
    return None
  # Payload hyperedge has width = p fields (weighted by field count in roofline cost model).
  widths = (*(1 for _ in scalar_axes), p)
  output = tuple(range(len(m.index)))
  tree = _plan(fn, all_axes, dims, output, None, widths=widths)
  if tree is None:
    return None

  payload_leaf = len(scalar_factors)
  emitted: list[ir.Stmt] = []
  network = Network(tuple(all_axes), frozenset(output), widths=widths)

  def emit(t: Tree):
    if isinstance(t, int):
      if t == payload_leaf:
        return 1 << t, tuple(eq.payload_fields), payload_axes, True, None
      return 1 << t, (scalar_factors[t],), scalar_axes[t], False, None

    lm, a_fields, ax, a_vec, a_buf = emit(t[0])
    rm, b_fields, bx, b_vec, b_buf = emit(t[1])
    mask = lm | rm
    root = t is tree
    is_vec = a_vec or b_vec
    keep = tuple(sorted(network.boundary(mask)))
    contracted = tuple(sorted((ax | bx).difference(keep)))

    def combine_pair(af, bf):
      if a_vec and not b_vec:
        return tuple(ops.prim(combine, (x, bf[0]), elt) for x in af)
      if b_vec and not a_vec:
        return tuple(ops.prim(combine, (af[0], y), elt) for y in bf)
      return tuple(ops.prim(combine, (x, y), elt) for x, y in zip(af, bf, strict=True))

    if not contracted and not root:
      return mask, combine_pair(a_fields, b_fields), frozenset(keep), is_vec, (a_buf, b_buf)

    scope = ir.Scope("loop", fn.scope)
    active = (*keep, *contracted)
    new = {i: ir.Var("coord", ops.I) for i in active}
    subst = {indexes[i].uid: v for i, v in new.items()}
    a_sub = tuple(subst_expr(e, subst) for e in a_fields)
    b_sub = tuple(subst_expr(e, subst) for e in b_fields)
    products = combine_pair(a_sub, b_sub)

    body: list[ir.Stmt] = []
    if contracted:
      step_folds = []
      results = []
      for idx_f, prod_expr in enumerate(products):
        ref_fold = folds[idx_f] if is_vec else folds[0]
        acc, other, result = (ir.Var(n, elt) for n in ("acc", "other", "fold"))
        combined = subst_expr(ref_fold.combined, {ref_fold.a.uid: acc, ref_fold.b.uid: other})
        step_folds.append(
          ir.Fold(result, prod_expr, acc, other, [], combined, ref_fold.init, ref_fold.op, ref_fold.empty)
        )
        results.append(result)
      body.append(
        ir.IndexReduce(
          tuple(dims[i] for i in contracted),
          tuple(new[i] for i in contracted),
          [],
          step_folds,
          ir.Scope("loop", scope),
          scope,
          loc=red.loc,
        )
      )
      products = tuple(results)

    shape = tuple(dims[i] for i in keep)
    indices = tuple(new[i] for i in keep)
    out_idx = row_major_index(indices, shape)
    read_idx = row_major_index(tuple(indexes[i] for i in keep), shape)

    if root:
      for st, val in zip(stores, products, strict=True):
        body.append(ir.Store(st.buf, out_idx, val))
      body.append(ir.ReleaseScope(scope))
      emitted.append(ir.IndexMap(shape, indices, body, scope, loc=m.loc))
      for rbuf in _flatten_bufs(a_buf, b_buf):
        emitted.append(ir.Release(rbuf))
      return mask, (), frozenset(keep), is_vec, None

    bufs = []
    loads = []
    for val in products:
      buf = ir.Var("factor", BufType(elt))
      emitted.append(ir.Alloc(buf, ops.iprod(shape), False))
      fn.scope.owned.append(buf)
      body.append(ir.Store(buf, out_idx, val))
      bufs.append(buf)
      loads.append(ir.Load(buf, read_idx))
    body.append(ir.ReleaseScope(scope))
    emitted.append(ir.IndexMap(shape, indices, body, scope, loc=m.loc))
    for rbuf in _flatten_bufs(a_buf, b_buf):
      emitted.append(ir.Release(rbuf))
    return mask, tuple(loads), frozenset(keep), is_vec, tuple(bufs)

  emit(tree)
  return emitted


def _emit_carried_plan(fn, eq: _CarriedEq):
  """Eliminate non-witness axes from a carried-witness network before the final carried reduction."""
  m, red, stores, fold, combine = eq.m, eq.red, eq.stores, eq.fold, eq.combine
  elt = fold.result.type
  indexes = list(m.index + red.index)
  dims = list(m.shape + red.shape)
  axes_by_var = {v.uid: i for i, v in enumerate(indexes)}
  free_axes = frozenset(range(len(m.index)))
  keep_for_final = free_axes | eq.witness_axes

  # Partition factors into those mentioning any eliminable (non-witness) reduction axis vs. the rest.
  eliminable_axes = frozenset(range(len(m.index), len(indexes))) - eq.witness_axes
  if not eliminable_axes:
    return None
  sub_factors = []
  outer_factors = []
  for t in eq.terms:
    ax = _expr_axes(t, axes_by_var)
    if ax & eliminable_axes:
      sub_factors.append((t, ax))
    else:
      outer_factors.append(t)
  if not sub_factors or not outer_factors:
    return None

  sub_union = frozenset().union(*(ax for _, ax in sub_factors))
  sub_keep = tuple(sorted(sub_union & keep_for_final))
  sub_contract = tuple(sorted(sub_union - keep_for_final))
  if not sub_contract:
    return None

  # Check profitability via the shape samples: pre-eliminating must strictly reduce work.
  if any(not (isinstance(d, ir.Const) or (isinstance(d, ir.Var) and d.uid in fn.dim_samples)) for d in dims):
    return None
  sizes = tuple(int(d.value) if isinstance(d, ir.Const) else fn.dim_samples[d.uid] for d in dims)
  if 0 in sizes:
    return None
  full_work = prod(sizes)
  sub_work = prod(sizes[i] for i in sub_union)
  final_axes = frozenset(keep_for_final)
  final_work = prod(sizes[i] for i in final_axes)
  if sub_work + final_work >= full_work:
    return None

  # Emit the sub-network elimination (which itself may have >=3 factors and be planned recursively via _plan).
  emitted: list[ir.Stmt] = []
  sub_buf = ir.Var("factor", BufType(elt))
  sub_shape = tuple(dims[i] for i in sub_keep)
  fn.scope.owned.append(sub_buf)
  emitted.append(ir.Alloc(sub_buf, ops.iprod(sub_shape), False))

  sub_scope = ir.Scope("loop", fn.scope)
  sub_active = (*sub_keep, *sub_contract)
  sub_new = {i: ir.Var("coord", ops.I) for i in sub_active}
  sub_subst = {indexes[i].uid: v for i, v in sub_new.items()}
  sub_exprs = [subst_expr(t, sub_subst) for t, _ in sub_factors]
  sub_prod = sub_exprs[0]
  for nxt in sub_exprs[1:]:
    sub_prod = ops.prim(combine, (sub_prod, nxt), elt)
  acc, other, result = (ir.Var(n, elt) for n in ("acc", "other", "fold"))
  combined = subst_expr(fold.combined, {fold.a.uid: acc, fold.b.uid: other})
  sub_fold = ir.Fold(result, sub_prod, acc, other, [], combined, fold.init, fold.op, fold.empty)
  sub_red = ir.IndexReduce(
    tuple(dims[i] for i in sub_contract),
    tuple(sub_new[i] for i in sub_contract),
    [],
    [sub_fold],
    ir.Scope("loop", sub_scope),
    sub_scope,
    loc=red.loc,
  )
  sub_indices = tuple(sub_new[i] for i in sub_keep)
  sub_map = ir.IndexMap(
    sub_shape,
    sub_indices,
    [sub_red, ir.Store(sub_buf, row_major_index(sub_indices, sub_shape), result), ir.ReleaseScope(sub_scope)],
    sub_scope,
    loc=m.loc,
  )
  # If sub_factors has >= 3 factors, recursively apply GVE to sub_map!
  if len(sub_factors) >= 3:
    sub_planned = _emit_plan(
      fn,
      sub_map,
      sub_red,
      sub_map.body[1],
      combine,
      [t for t, _ in sub_factors],
      [indexes[i] for i in sub_active],
      [dims[i] for i in sub_active],
      None,
    )
    if sub_planned is not None:
      emitted.extend(sub_planned)
    else:
      emitted.append(sub_map)
  else:
    emitted.append(sub_map)

  # Now rebuild the outer carried reduction over only the remaining witness reduction axes!
  rem_red_axes = tuple(sorted(eq.witness_axes - free_axes))
  fin_scope = ir.Scope("loop", fn.scope)
  fin_active = (*range(len(m.index)), *rem_red_axes)
  fin_new = {i: ir.Var("coord", ops.I) for i in fin_active}
  fin_subst = {indexes[i].uid: v for i, v in fin_new.items()}
  sub_load = ir.Load(sub_buf, row_major_index(tuple(fin_new[i] for i in sub_keep), sub_shape))
  fin_prod = sub_load
  for t in outer_factors:
    fin_prod = ops.prim(combine, (subst_expr(t, fin_subst), fin_prod), elt)
  defs = _collect_local_defs(m, red, stores) or {}
  new_carries = []
  carry_map = {}
  for c in fold.carries:
    c_acc = ir.Var(c.a.name, c.a.type)
    c_other = ir.Var(c.b.name, c.b.type)
    c_res = ir.Var(c.result.name, c.result.type)
    c_val = subst_expr(_inline_pure_defs(c.value, defs), fin_subst)
    new_carries.append((c, c_acc, c_other, c_res, c_val))
    carry_map[c.result.uid] = c_res
  f_acc = ir.Var(fold.a.name, elt)
  f_other = ir.Var(fold.b.name, elt)
  f_res = ir.Var(fold.result.name, elt)
  c_subst_base = {fold.a.uid: f_acc, fold.b.uid: f_other}
  for c, ca, cb, _, _ in new_carries:
    c_subst_base[c.a.uid] = ca
    c_subst_base[c.b.uid] = cb
  ir_carries = [
    ir.Carry(c_res, c_val, c_acc, c_other, subst_expr(c.combined, c_subst_base))
    for c, c_acc, c_other, c_res, c_val in new_carries
  ]
  fin_fold = ir.Fold(
    f_res,
    fin_prod,
    f_acc,
    f_other,
    [],
    subst_expr(fold.combined, c_subst_base),
    fold.init,
    fold.op,
    fold.empty,
    carries=ir_carries,
  )
  fin_red = ir.IndexReduce(
    tuple(dims[i] for i in rem_red_axes),
    tuple(fin_new[i] for i in rem_red_axes),
    [],
    [fin_fold],
    ir.Scope("loop", fin_scope),
    fin_scope,
    loc=red.loc,
  )
  fin_indices = tuple(fin_new[i] for i in range(len(m.index)))
  fin_idx_expr = row_major_index(fin_indices, m.shape)
  val_map = {fold.result.uid: f_res, **carry_map}
  fin_body: list[ir.Stmt] = [fin_red]
  for st in stores:
    fin_body.append(ir.Store(st.buf, fin_idx_expr, val_map[st.value.uid]))
  fin_body.append(ir.ReleaseScope(fin_scope))
  emitted.append(ir.IndexMap(m.shape, fin_indices, fin_body, fin_scope, loc=m.loc))
  emitted.append(ir.Release(sub_buf))
  return emitted


# ---------------------------------------------------------------------------
# BLAS chain region planner
# ---------------------------------------------------------------------------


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


def _reference_counts(fn: ir.Function) -> Counter[int]:
  uses: Counter[int] = Counter()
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


def _blas_regions(fn: ir.Function, facts: IndexFacts, uses: Counter[int]) -> None:
  """Recover indexed factors from effect-free regions of the CPU BLAS ABI."""
  replacement: dict[int, list[ir.Stmt]] = {}
  removed: set[int] = set()
  retired: set[int] = set()
  producers: dict[int, LibraryProduct] = {}
  alloc: dict[int, int] = {}

  def flush():
    handled: set[int] = set()
    for root in reversed(list(producers.values())):
      if root.position in handled:
        continue
      leaves: list[MatrixView] = []
      operations: list[LibraryProduct] = []

      def visit(view: MatrixView):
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
      code: list[ir.Stmt] = []

      def emit(t: Tree) -> MatrixView:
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
    if isinstance(s, (ir.Check, ir.Assign, ir.Comment, ir.Incref)) and all(
      not isinstance(v, (ir.Load, ir.RtCall)) for expr in ir.stmt_exprs(s) for v in ir.walk_expr(expr)
    ):
      continue
    flush()
  flush()
  if replacement:
    fn.body = [part for pos, s in enumerate(fn.body) if pos not in removed for part in replacement.get(pos, [s])]
    fn.scope.owned = [v for v in fn.scope.owned if v.uid not in retired]


# ---------------------------------------------------------------------------
# Index-operator region planner (scalar chains, multi-factor nests, semimodules, carries)
# ---------------------------------------------------------------------------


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


def _group_sibling_semimodules(
  equations: dict[int, tuple[int, tuple]],
  facts: IndexFacts,
) -> list[tuple[list[int], _SemimoduleEq]]:
  """Group sibling single-fold equations over the same domain that share scalar factors.

  Handles tuple/record-returning reductions such as
  ``(sum(w * px), sum(w * py), sum(w * pz))`` before ``sibling fusion`` runs,
  unifying them into one multi-field semimodule plan so the shared scalar
  network is planned and contracted once rather than ``p`` times.
  """
  # Bucket by (combine, fold_op, elt_name, map_rank, red_rank).
  buckets: dict[tuple, list[tuple[int, tuple]]] = {}
  for pos, eq in equations.values():
    m, red, store, combine, terms = eq
    if len(terms) < 3:
      continue
    fold = red.folds[0]
    sig = (combine, fold.op, fold.result.type.name, len(m.shape), len(red.shape))
    buckets.setdefault(sig, []).append((pos, eq))

  groups: list[tuple[list[int], _SemimoduleEq]] = []
  for items in buckets.values():
    if len(items) < 2:
      continue
    items.sort(key=lambda x: x[0])
    used: set[int] = set()
    for i, (pos0, eq0) in enumerate(items):
      if pos0 in used:
        continue
      m0, red0, st0, combine0, terms0 = eq0
      group_pos = [pos0]
      group_eqs = [eq0]
      # Canonicalize all equations onto m0.index + red0.index for factor matching.
      target_idx = list(m0.index + red0.index)
      canon_terms = [terms0]
      for pos1, eq1 in items[i + 1 :]:
        if pos1 in used:
          continue
        m1, red1, st1, _, terms1 = eq1
        if all(facts.same_expr(a, b) for a, b in zip(m0.shape, m1.shape, strict=True)) and all(
          facts.same_expr(a, b) for a, b in zip(red0.shape, red1.shape, strict=True)
        ):
          subst = {v.uid: w for v, w in zip(m1.index + red1.index, target_idx, strict=True)}
          group_pos.append(pos1)
          group_eqs.append(eq1)
          canon_terms.append([subst_expr(t, subst) for t in terms1])
      if len(group_eqs) < 2:
        continue
      key_lists = [[_expr_key(t) for t in ts] for ts in canon_terms]
      common = Counter(key_lists[0])
      for kl in key_lists[1:]:
        common &= Counter(kl)
      if sum(common.values()) < 2:
        continue
      shared_factors: list[ir.Expr] = []
      rem0 = Counter(common)
      for t, k in zip(canon_terms[0], key_lists[0], strict=True):
        if rem0[k] > 0:
          shared_factors.append(t)
          rem0[k] -= 1
      elt = red0.folds[0].result.type
      payload_fields: list[ir.Expr] = []
      ok = True
      for ts, kl in zip(canon_terms, key_lists, strict=True):
        rem = Counter(common)
        priv = []
        for t, k in zip(ts, kl, strict=True):
          if rem[k] > 0:
            rem[k] -= 1
          else:
            priv.append(t)
        if not priv:
          ok = False
          break
        acc = priv[0]
        for nxt in priv[1:]:
          acc = ops.prim(combine0, (acc, nxt), elt)
        payload_fields.append(acc)
      if not ok:
        continue
      stores = [e[2] for e in group_eqs]
      folds = [e[1].folds[0] for e in group_eqs]
      used.update(group_pos)
      groups.append((group_pos, _SemimoduleEq(m0, red0, stores, folds, combine0, shared_factors, payload_fields)))
  return groups


def _index_regions(fn: ir.Function, facts: IndexFacts, uses: Counter[int]) -> None:
  equations: dict[int, tuple[int, tuple]] = {}
  semimodules: list[tuple[int, _SemimoduleEq]] = []
  carried: list[tuple[int, _CarriedEq]] = []
  allocated: dict[int, int] = {}
  replace: dict[int, list[ir.Stmt]] = {}
  retired: set[int] = set()

  def flush():
    handled: set[int] = set()
    # First: unify sibling single-fold equations sharing a scalar factor network into one multi-field semimodule.
    for positions, seq in _group_sibling_semimodules(equations, facts):
      if any(p in handled or p in replace for p in positions):
        continue
      # Only unify if none of the sibling outputs are consumed by another equation in this region.
      if any(
        st.buf.uid in equations
        and any(
          isinstance(v, ir.Var) and v.uid == st.buf.uid
          for p2, (_, _, _, _, ts2) in equations.values()
          if p2 not in positions
          for t2 in ts2
          for v in ir.walk_expr(t2)
        )
        for st in seq.stores
      ):
        continue
      code = _emit_semimodule_plan(fn, seq)
      if code is not None:
        handled.update(positions)
        replace[positions[-1]] = code
        for p in positions[:-1]:
          replace[p] = []

    for pos, eq in reversed(list(equations.values())):
      if pos in handled:
        continue
      m, red, store, combine, terms = eq
      fold = red.folds[0]
      indexes = list(m.index + red.index)
      dims = list(m.shape + red.shape)
      factors: list[ir.Expr] = []
      consumed: list[tuple[int, int]] = []

      def visit(term: ir.Expr):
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

    for pos, seq in semimodules:
      if pos in handled or pos in replace:
        continue
      code = _emit_semimodule_plan(fn, seq)
      if code is not None:
        replace[pos] = code

    for pos, ceq in carried:
      if pos in handled or pos in replace:
        continue
      code = _emit_carried_plan(fn, ceq)
      if code is not None:
        replace[pos] = code

    equations.clear()
    semimodules.clear()
    carried.clear()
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
      seq = _semimodule_equation(s, facts, allocated)
      if seq is not None:
        semimodules.append((pos, seq))
        continue
      ceq = _carried_equation(s, facts, allocated)
      if ceq is not None:
        carried.append((pos, ceq))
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
    if isinstance(s, (ir.Check, ir.Assign, ir.Comment, ir.Incref)) and all(
      not isinstance(v, (ir.Load, ir.RtCall)) for expr in ir.stmt_exprs(s) for v in ir.walk_expr(expr)
    ):
      continue
    flush()
  flush()
  if replace:
    fn.body = [part for pos, s in enumerate(fn.body) for part in replace.get(pos, [s])]
    fn.scope.owned = [v for v in fn.scope.owned if v.uid not in retired]


def plan_index_networks(fn: ir.Function, options) -> None:
  if not options.fusion:
    return
  # Fast bail-out when the function has neither reductions nor BLAS gemm calls.
  has_reduce = False
  has_gemm = False
  for s in ir.walk_stmts(fn.body):
    if isinstance(s, ir.IndexReduce):
      has_reduce = True
    elif isinstance(s, ir.Assign) and isinstance(s.value, ir.RtCall) and s.value.name == "gemm":
      has_gemm = True
    if has_reduce and has_gemm:
      break
  if not has_reduce and not (options.blas and has_gemm):
    return
  facts = IndexFacts.from_function(fn)
  uses = _reference_counts(fn)
  if has_reduce:
    _index_regions(fn, facts, uses)
  if options.blas and has_gemm:
    _blas_regions(fn, facts, uses)
