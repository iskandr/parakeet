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
from .algebraic_properties import (
  BinaryOpSpec,
  SemiringLaw,
  analyze_combiner_ir,
  binary_ops_equivalent_ir,
  extract_binary_combine_candidates_ir,
  folds_equivalent_ir,
  infer_semiring_ir,
  is_associative_primitive,
)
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
      entry = fn.dim_facts[extent.uid]
      if len(entry) != 3:
        return None
      leaf, axis, _ = entry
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


def _score_only_fold(fold: ir.Fold) -> ir.Fold | None:
  """Extract the carry-free primary score fold by live-slicing ``fold.combine``.

  Returns ``None`` if the primary score update depends on any carried variable.
  """
  carry_uids = {v.uid for c in fold.carries for v in (c.a, c.b)}
  if not fold.combine:
    if any(isinstance(v, ir.Var) and v.uid in carry_uids for v in ir.walk_expr(fold.combined)):
      return None
    return ir.Fold(
      fold.result, fold.value, fold.a, fold.b, [], fold.combined, fold.init, fold.op, fold.empty, carries=[]
    )
  live: set[int] = {v.uid for v in ir.walk_expr(fold.combined) if isinstance(v, ir.Var)}
  if live & carry_uids:
    return None
  sliced: list[ir.Stmt] = []
  for st in reversed(fold.combine):
    defs_in_st = {v.uid for sub in ir.walk_stmts([st]) for v in ir.stmt_defs(sub)}
    if defs_in_st & live:
      sliced.append(st)
      for sub in ir.walk_stmts([st]):
        for ex in ir.stmt_exprs(sub):
          for v in ir.walk_expr(ex):
            if isinstance(v, ir.Var):
              live.add(v.uid)
  if live & carry_uids:
    return None
  sliced.reverse()
  return ir.Fold(
    fold.result, fold.value, fold.a, fold.b, sliced, fold.combined, fold.init, fold.op, fold.empty, carries=[]
  )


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


CombineOp = str | BinaryOpSpec


def _apply_combine(
  combine: CombineOp,
  a: ir.Expr,
  b: ir.Expr,
  elt: ScalarType,
  out_stmts: list[ir.Stmt] | None = None,
) -> ir.Expr:
  if isinstance(combine, str):
    return ops.prim(combine, (a, b), elt)
  return combine.apply(a, b, elt, out_stmts)


def _combine_ops_equivalent(c1: CombineOp, c2: CombineOp, elt: ScalarType) -> bool:
  if isinstance(c1, str) and isinstance(c2, str):
    return c1 == c2
  s1 = BinaryOpSpec.from_prim(c1, elt) if isinstance(c1, str) else c1
  s2 = BinaryOpSpec.from_prim(c2, elt) if isinstance(c2, str) else c2
  return binary_ops_equivalent_ir(s1, s2, elt)


def _combine_sig_tag(combine: CombineOp) -> str:
  if isinstance(combine, str):
    return combine
  return combine.prim_op or "custom"


def _flatten_custom_terms(
  expr: ir.Expr,
  spec: BinaryOpSpec,
  axes_by_var: dict[int, int],
  elt: ScalarType,
  depth: int = 0,
) -> list[ir.Expr]:
  if depth > 16:
    return [expr]
  for a_e, b_e, cand_spec in extract_binary_combine_candidates_ir(expr, elt, axes_by_var=axes_by_var):
    if binary_ops_equivalent_ir(spec, cand_spec, elt):
      return [
        *_flatten_custom_terms(a_e, spec, axes_by_var, elt, depth + 1),
        *_flatten_custom_terms(b_e, spec, axes_by_var, elt, depth + 1),
      ]
  return [expr]


def _extract_equation_combine(
  fold: ir.Fold,
  value: ir.Expr,
  axes_by_var: dict[int, int],
  elt: ScalarType,
) -> tuple[SemiringLaw, BinaryOpSpec, list[ir.Expr]] | None:
  """Extract proved distributive associative/commutative ``(semiring, mul_spec, terms)`` from ``value``."""
  if not is_pure_expr(value) or value.type is not elt:
    return None
  # Fast path for standard primitive associative combine root
  if isinstance(value, ir.Prim) and len(value.args) == 2 and is_associative_primitive(value.op, elt):
    prim_spec = BinaryOpSpec.from_prim(value.op, elt)
    sr = infer_semiring_ir(
      fold,
      elt=elt,
      combine_expr=prim_spec.expr,
      lhs_var=prim_spec.lhs_var,
      rhs_var=prim_spec.rhs_var,
    )
    if sr is not None and sr.left_distributive and sr.right_distributive and sr.mul_associative and sr.mul_commutative:
      return sr, prim_spec, list(_terms(value, value.op))

  # General complete-expression path (custom polynomial / mixed-operator mul payloads)
  for a_e, b_e, cand_spec in extract_binary_combine_candidates_ir(value, elt, axes_by_var=axes_by_var):
    sr = infer_semiring_ir(
      fold,
      elt=elt,
      combine_expr=cand_spec.expr,
      lhs_var=cand_spec.lhs_var,
      rhs_var=cand_spec.rhs_var,
      body_stmts=cand_spec.body_stmts,
    )
    if sr is not None and sr.left_distributive and sr.right_distributive and sr.mul_associative and sr.mul_commutative:
      terms = [
        *_flatten_custom_terms(a_e, cand_spec, axes_by_var, elt),
        *_flatten_custom_terms(b_e, cand_spec, axes_by_var, elt),
      ]
      return sr, cand_spec, terms
  return None


def _collapse_invariant_factors(
  factors: list[ir.Expr],
  axes: list[Axes],
  combine: CombineOp,
  elt: ScalarType,
) -> tuple[list[ir.Expr], list[Axes]]:
  """Attach 0-axis constant/loop-invariant terms (e.g. ``+ 0.5`` or ``* c``) onto an existing
  non-empty factor so GVE sees clean hyperedges over the active index axes."""
  inv_exprs: list[ir.Expr] = []
  active_f: list[ir.Expr] = []
  active_a: list[Axes] = []
  for f, ax in zip(factors, axes, strict=True):
    if not ax:
      inv_exprs.append(f)
    else:
      active_f.append(f)
      active_a.append(ax)
  if not inv_exprs or not active_f:
    return factors, axes
  # Attach invariant terms to the smallest-scope active factor so extra scalar ops run as few times as possible
  best_idx = min(range(len(active_a)), key=lambda i: (len(active_a[i]), i))
  acc = active_f[best_idx]
  for inv in inv_exprs:
    acc = _apply_combine(combine, acc, inv, elt)
  active_f[best_idx] = acc
  return active_f, active_a


def _group_same_scope_factors(
  factors: list[ir.Expr],
  axes: list[Axes],
  combine: CombineOp,
  elt: ScalarType,
) -> tuple[list[ir.Expr], list[Axes]]:
  """Merge scalar factors that share the exact same axis support into one hyperedge.

  Shrinks the hypergraph before DP and prevents redundant temporary buffers
  when several terms live on identical coordinates (e.g. ``f(A[i,j]) * g(B[i,j])``).
  """
  factors, axes = _collapse_invariant_factors(factors, axes, combine, elt)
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
      acc = _apply_combine(combine, acc, nxt, elt)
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
  if value.type is not fold.result.type:
    return None
  axes_by_var = {v.uid: i for i, v in enumerate(m.index + red.index)}
  extracted = _extract_equation_combine(fold, value, axes_by_var, value.type)
  if extracted is None:
    return None
  sr, combine, terms = extracted
  if not _init_matches_neutral(fold.init, sr.add_identity):
    return None
  if any(
    term.type is not value.type
    or not is_pure_expr(term)
    or any(isinstance(v, ir.Var) and v is store.buf for v in ir.walk_expr(term))
    for term in terms
  ):
    return None
  # Collapse 0-axis invariant terms (e.g. `+ 0.5` in shifted_add or `* c` in scaled_mul)
  # onto an active factor so cross-statement hypergraph lifting sees clean factor arities.
  raw_axes = [_expr_axes(t, axes_by_var) for t in terms]
  terms, _ = _collapse_invariant_factors(terms, raw_axes, combine, value.type)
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
  combine: CombineOp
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
    if st is None or fold.carries:
      return None
    ordered_stores.append(st)

  defs = _collect_local_defs(m, red, stores)
  if defs is None:
    return None

  base_fold = red.folds[0]
  elt = base_fold.result.type
  if any(f.result.type is not elt or not folds_equivalent_ir(f, base_fold, elt)[0] for f in red.folds[1:]):
    return None
  axes_by_var = {v.uid: i for i, v in enumerate(m.index + red.index)}
  val0 = _inline_pure_defs(base_fold.value, defs)
  extracted0 = _extract_equation_combine(base_fold, val0, axes_by_var, elt)
  if extracted0 is None:
    return None
  sr, combine, terms0 = extracted0
  if any(not _init_matches_neutral(f.init, sr.add_identity) for f in red.folds):
    return None

  out_bufs = {st.buf.uid for st in ordered_stores}
  term_lists: list[list[ir.Expr]] = []
  for idx_f, f in enumerate(red.folds):
    if idx_f == 0:
      ts = terms0
    else:
      v = _inline_pure_defs(f.value, defs)
      ext = _extract_equation_combine(f, v, axes_by_var, elt)
      if ext is None or not _combine_ops_equivalent(ext[1], combine, elt):
        return None
      ts = ext[2]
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
      acc = _apply_combine(combine, acc, nxt, elt)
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
  score_fold: ir.Fold
  combine: CombineOp
  terms: list[ir.Expr]
  witness_axes: Axes  # reduction axes referenced by carries (must stay in the final carried reduction)


def _carried_equation(m: ir.IndexMap, facts: IndexFacts, allocated: dict[int, int]) -> _CarriedEq | None:
  """Recognize a carried witness fold whose coupled combiner is proven associative
  and idempotent (selective) over a distributive score semiring."""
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
  if not fold.carries:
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
  if value.type is not fold.result.type:
    return None

  # Prove the coupled carried combiner is associative and idempotent, and that the primary
  # score field is an independent control field (never depends on carried witness values).
  left_vars = [fold.a, *(c.a for c in fold.carries)]
  right_vars = [fold.b, *(c.b for c in fold.carries)]
  out_exprs = [fold.combined, *(c.combined for c in fold.carries)]
  leaf_paths = ("score", *(f"carry_{i}" for i in range(len(fold.carries))))
  laws = analyze_combiner_ir(fold.combine, left_vars, right_vars, out_exprs, leaf_paths=leaf_paths)
  if not laws or any(not (law.associative and law.idempotent) for law in laws):
    return None
  score_law = next((law for law in laws if "score" in law.leaf_paths), None)
  if score_law is None or (len(score_law.leaf_paths) > 1 and "score" not in score_law.control_paths):
    return None
  score_fold = _score_only_fold(fold)
  if score_fold is None:
    return None
  indexes = list(m.index + red.index)
  axes_by_var = {v.uid: i for i, v in enumerate(indexes)}
  extracted = _extract_equation_combine(score_fold, value, axes_by_var, value.type)
  if extracted is None:
    return None
  sr, combine, terms = extracted
  if not _init_matches_neutral(fold.init, sr.add_identity):
    return None
  out_bufs = {st.buf.uid for st in stores}
  if len(terms) < 3:
    return None
  if any(
    t.type is not value.type
    or not is_pure_expr(t)
    or any(isinstance(x, ir.Var) and x.uid in out_bufs for x in ir.walk_expr(t))
    for t in terms
  ):
    return None

  witness_axes: set[int] = set()
  for carry in fold.carries:
    cval = _inline_pure_defs(carry.value, defs)
    witness_axes.update(_expr_axes(cval, axes_by_var))
  # Witness axes must be a strict subset of reduction axes so at least one non-witness axis can be eliminated.
  red_axis_set = set(range(len(m.index), len(indexes)))
  if not (witness_axes & red_axis_set) or red_axis_set <= witness_axes:
    return None
  return _CarriedEq(m, red, stores, fold, score_fold, combine, terms, frozenset(witness_axes))


# ---------------------------------------------------------------------------
# Emitters (scalar, multi-field semimodule, and carried witness)
# ---------------------------------------------------------------------------


def _clone_fold_spec(
  fold: ir.Fold,
  result: ir.Var,
  val: ir.Expr,
  init: ir.Expr | None,
  empty: ir.ErrorInfo | None,
) -> ir.Fold:
  elt = fold.result.type
  acc, other = ir.Var("acc", elt), ir.Var("other", elt)
  cloner = Cloner({fold.a.uid: acc, fold.b.uid: other})
  comb_block = cloner.block(fold.combine)
  combined = cloner.expr(fold.combined)
  return ir.Fold(result, val, acc, other, comb_block, combined, init, fold.op, empty)


def _eval_dim_sizes(fn: ir.Function, dims: list[ir.Expr]) -> tuple[int, ...] | None:
  observed: list[int] = []
  for extent in dims:
    if isinstance(extent, ir.Const):
      observed.append(int(extent.value))
    elif isinstance(extent, ir.Var) and extent.uid in fn.dim_samples:
      observed.append(int(fn.dim_samples[extent.uid]))
    else:
      return None
  return tuple(observed)


def _original_tree_cost(network: Network, sizes: tuple[int, ...], original: Tree) -> tuple[int, int]:
  def rec(t: Tree) -> tuple[int, int, int, Axes, int]:
    if isinstance(t, int):
      return 1 << t, 0, 0, network.factors[t], network.factor_width(t)
    lm, lc, lp, la, lw = rec(t[0])
    rm, rc, rp, ra, rw = rec(t[1])
    mask = lm | rm
    keep = network.boundary(mask)
    out_w = max(lw, rw)
    step_cost, temp_vol = _step_score(la, ra, keep, lw, rw, out_w, sizes, mask == (1 << len(network.factors)) - 1)
    return mask, lc + rc + step_cost, max(lp, rp, temp_vol), keep, out_w

  _, c, p, _, _ = rec(original)
  return c, p


def plan_and_emit_unified(
  fn: ir.Function,
  out_shape: tuple[ir.Expr, ...],
  out_index: tuple[ir.Var, ...],
  red_shape: tuple[ir.Expr, ...],
  red_index: tuple[ir.Var, ...],
  fold: ir.Fold,
  combine: CombineOp,
  factors: list[ir.Expr],
  original: Tree | None,
  out_target: ir.Var,
  loc: object,
  *,
  epilogue=None,
  pre_checks: list[ir.Stmt] | tuple[ir.Stmt, ...] = (),
  unary_buf_names: tuple[str, ...] | None = None,
) -> list[ir.Stmt] | None:
  """Plan and emit a general distributive contraction network (2+ factors, arbitrary rank,
  0D scalar or N-D array output, primitive or custom ``fold.combine``).

  Combines:
  1. **Unary private-axis pre-elimination** (eliminating reduction axes private to one factor,
     handling 2-tensor marginals such as ``(A @ B).sum(0|1|None)``, ``min_plus.min(1)``,
     ``bottleneck.min(1)``, ``or_and.any(1)``, etc. as well as multi-tensor networks).
  2. **Binary GVE DP tree planning** (for 3+ factors, choosing minimum roofline-weighted work +
     traffic + peak footprint tree).
  3. **Exact empty-axis & empty-output guards** (preserving ``0 * inf`` / ``(-inf) + (+inf)``
     and empty-reduction ``ValueError`` semantics).
  """
  elt = fold.result.type
  indexes = list(out_index + red_index)
  dims = list(out_shape + red_shape)
  axes_by_var = {v.uid: i for i, v in enumerate(indexes)}
  raw_axes = [_expr_axes(term, axes_by_var) for term in factors]
  if original is None:
    factors, axes = _group_same_scope_factors(list(factors), raw_axes, combine, elt)
  else:
    factors = list(factors)
    axes = list(raw_axes)
  if not factors or frozenset().union(*axes) != frozenset(range(len(indexes))):
    return None

  output = tuple(range(len(out_index)))
  output_set = frozenset(output)
  sizes = _eval_dim_sizes(fn, dims)

  # Phase A: Check for unary private reduction axes on individual factors
  unary_plans: list[tuple[int, tuple[int, ...], tuple[int, ...]]] = []
  for idx_f, ax in enumerate(axes):
    other_axes = output_set.union(*(axes[j] for j in range(len(axes)) if j != idx_f))
    priv = ax - other_axes
    if priv:
      keep_e = tuple(sorted(ax - priv))
      elim_e = tuple(sorted(priv))
      unary_plans.append((idx_f, keep_e, elim_e))

  phase_a_profitable = False
  if unary_plans:
    if sizes is not None and 0 not in sizes:
      # Compare total work after unary pre-elimination against original work
      unary_work = sum(prod(sizes[a] for a in axes[e]) for e, _, _ in unary_plans)
      reduced_axes = list(axes)
      for e, keep_e, _ in unary_plans:
        reduced_axes[e] = frozenset(keep_e)
      rem_union = frozenset().union(*reduced_axes)
      rem_work = prod(sizes[a] for a in rem_union)
      if original is not None:
        orig_net = Network(tuple(axes), output_set)
        orig_c, _ = _original_tree_cost(orig_net, sizes, original)
        # Convert unary + rem_work into the same work-scaled metric (traffic-inclusive conservative check)
        new_work_scaled = (unary_work + rem_work) * _TRAFFIC_DEN
        # Strict work improvement (or equal work when eliminating a larger intermediate)
        orig_flat_work = orig_c
        phase_a_profitable = new_work_scaled < orig_flat_work
      else:
        flat_work = prod(sizes)
        phase_a_profitable = (unary_work + rem_work) < flat_work
    elif len(factors) == 2:
      # Symbolic / observed-zero case for 2-factor marginal pushdown (e.g. M=0 empty tests):
      # asymptotically O(MK + NK) < O(MNK) unless eliminated or remaining axes are constant 1.
      phase_a_profitable = all(
        not all(isinstance(dims[a], ir.Const) and int(dims[a].value) == 1 for a in elim_e)
        for _, _, elim_e in unary_plans
      )

  core_stmts: list[ir.Stmt] = []
  unary_temp_bufs: list[ir.Var] = []
  phase_a_fired = False

  if phase_a_profitable:
    phase_a_fired = True
    for e, keep_e, elim_e in unary_plans:
      keep_shape = tuple(dims[a] for a in keep_e)
      elim_shape = tuple(dims[a] for a in elim_e)
      if not keep_e:
        # Scalar pre-reduction over elim_e
        e_new = {a: ir.Var("coord", ops.I) for a in elim_e}
        e_subst = {indexes[a].uid: v for a, v in e_new.items()}
        u_res = ir.Var("marg_s", elt)
        u_fold = _clone_fold_spec(fold, u_res, subst_expr(factors[e], e_subst), fold.init, fold.empty)
        core_stmts.append(
          ir.IndexReduce(
            elim_shape,
            tuple(e_new[a] for a in elim_e),
            [],
            [u_fold],
            ir.Scope("loop", fn.scope),
            fn.scope,
            loc=loc,
          )
        )
        factors[e] = u_res
        axes[e] = frozenset()
      else:
        buf_name = unary_buf_names[e] if (unary_buf_names and e < len(unary_buf_names)) else "factor"
        u_buf = ir.Var(buf_name, BufType(elt))
        fn.scope.owned.append(u_buf)
        unary_temp_bufs.append(u_buf)
        core_stmts.append(ir.Alloc(u_buf, ops.iprod(keep_shape), False))
        u_scope = ir.Scope("loop", fn.scope)
        active_e = (*keep_e, *elim_e)
        e_new = {a: ir.Var("coord", ops.I) for a in active_e}
        e_subst = {indexes[a].uid: v for a, v in e_new.items()}
        u_res = ir.Var("fold", elt)
        u_fold = _clone_fold_spec(fold, u_res, subst_expr(factors[e], e_subst), fold.init, fold.empty)
        k_indices = tuple(e_new[a] for a in keep_e)
        core_stmts.append(
          ir.IndexMap(
            keep_shape,
            k_indices,
            [
              ir.IndexReduce(
                elim_shape,
                tuple(e_new[a] for a in elim_e),
                [],
                [u_fold],
                ir.Scope("loop", u_scope),
                u_scope,
                loc=loc,
              ),
              ir.Store(u_buf, row_major_index(k_indices, keep_shape), u_res),
              ir.ReleaseScope(u_scope),
            ],
            u_scope,
            loc=loc,
          )
        )
        factors[e] = ir.Load(u_buf, row_major_index(tuple(indexes[a] for a in keep_e), keep_shape))
        axes[e] = frozenset(keep_e)

  # Empty-axis guard expression for Phase A unary pre-elimination with neutral init:
  # Using inline `select(any_red_dim_zero, init, val)` on the root store keeps all
  # IndexMaps top-level in `fn.body` (enabling downstream fusion & monoidal tiling)
  # while remaining 100% immune to `0.0 * inf = nan` when an eliminated axis is empty.
  all_red_dims = tuple(dims[i] for i in range(len(out_index), len(indexes)))
  root_empty_cond: ir.Expr | None = None
  if phase_a_fired and fold.init is not None:
    zero_checks = [ops.cmp("eq", d, ops.ZERO) for d in all_red_dims if not (isinstance(d, ir.Const) and d.value > 0)]
    if zero_checks:
      root_empty_cond = zero_checks[0]
      for zc in zero_checks[1:]:
        root_empty_cond = ops.prim("or", (root_empty_cond, zc), root_empty_cond.type)

  # Helper to emit the final root output (either IndexMap + Store for N-D or top-level IndexReduce/Assign for 0D)
  def _emit_root_combine(
    root_expr: ir.Expr,
    contracted: tuple[int, ...],
    keep: tuple[int, ...],
    child_bufs,
  ) -> None:
    def _finalize_val(v: ir.Expr) -> ir.Expr:
      if root_empty_cond is not None and fold.init is not None:
        v = ops.prim("select", (root_empty_cond, fold.init, v), elt)
      if epilogue is not None:
        v = epilogue(v)
      return v

    if not keep:
      # 0D scalar output (top-level IndexReduce or direct Assign)
      if contracted:
        c_new = {i: ir.Var("coord", ops.I) for i in contracted}
        c_subst = {indexes[i].uid: v for i, v in c_new.items()}
        c_val = subst_expr(root_expr, c_subst)
        need_post = epilogue is not None or root_empty_cond is not None
        raw_res = ir.Var("tot_raw", elt) if need_post else out_target
        r_fold = _clone_fold_spec(fold, raw_res, c_val, fold.init, fold.empty)
        core_stmts.append(
          ir.IndexReduce(
            tuple(dims[i] for i in contracted),
            tuple(c_new[i] for i in contracted),
            [],
            [r_fold],
            ir.Scope("loop", fn.scope),
            fn.scope,
            True,
            loc=loc,
          )
        )
        if need_post:
          core_stmts.append(ir.Assign(out_target, _finalize_val(raw_res)))
      else:
        core_stmts.append(ir.Assign(out_target, _finalize_val(root_expr)))
      for rbuf in _flatten_bufs(child_bufs):
        core_stmts.append(ir.Release(rbuf))
      return

    # N-D array output (IndexMap -> optional IndexReduce -> Store)
    scope = ir.Scope("loop", fn.scope)
    active = (*keep, *contracted)
    new = {i: ir.Var("coord", ops.I) for i in active}
    subst = {indexes[i].uid: v for i, v in new.items()}
    prod_val = subst_expr(root_expr, subst)
    body: list[ir.Stmt] = []
    if contracted:
      result = ir.Var("fold", elt)
      step = _clone_fold_spec(fold, result, prod_val, fold.init, fold.empty)
      body.append(
        ir.IndexReduce(
          tuple(dims[i] for i in contracted),
          tuple(new[i] for i in contracted),
          [],
          [step],
          ir.Scope("loop", scope),
          scope,
          loc=loc,
        )
      )
      prod_val = result
    prod_val = _finalize_val(prod_val)
    shape = tuple(dims[i] for i in keep)
    indices = tuple(new[i] for i in keep)
    body.extend([ir.Store(out_target, row_major_index(indices, shape), prod_val), ir.ReleaseScope(scope)])
    core_stmts.append(ir.IndexMap(shape, indices, body, scope, loc=loc))
    for rbuf in _flatten_bufs(child_bufs):
      core_stmts.append(ir.Release(rbuf))

  # Phase B: Binary GVE DP for 3+ factors, or direct remaining contraction when Phase A fired
  # Collapse any newly-empty scalar factors from Phase A onto remaining factors before DP
  rem_factors, rem_axes = _collapse_invariant_factors(factors, axes, combine, elt)

  tree: Tree | None = None
  if len(rem_factors) >= 3:
    tree = _plan(fn, rem_axes, dims, output, None if phase_a_fired else original)

  if tree is not None:
    network = Network(tuple(rem_axes), output_set)

    def emit(t: Tree):
      if isinstance(t, int):
        return 1 << t, rem_factors[t], rem_axes[t], None
      left_mask, a, ax, a_buf = emit(t[0])
      right_mask, b, bx, b_buf = emit(t[1])
      mask = left_mask | right_mask
      root = t is tree
      keep = tuple(sorted(network.boundary(mask)))
      contracted = tuple(sorted((ax | bx).difference(keep)))
      if not contracted and not root:
        combined_expr = _apply_combine(combine, a, b, elt)
        return mask, combined_expr, frozenset(keep), (a_buf, b_buf)
      if root:
        _emit_root_combine(_apply_combine(combine, a, b, elt), contracted, keep, (a_buf, b_buf))
        return mask, None, frozenset(keep), None

      scope = ir.Scope("loop", fn.scope)
      active = (*keep, *contracted)
      new = {i: ir.Var("coord", ops.I) for i in active}
      subst = {indexes[i].uid: v for i, v in new.items()}
      red_body: list[ir.Stmt] = []
      product = _apply_combine(
        combine, subst_expr(a, subst), subst_expr(b, subst), elt, red_body if contracted else None
      )
      body: list[ir.Stmt] = []
      if contracted:
        result = ir.Var("fold", elt)
        step = _clone_fold_spec(fold, result, product, fold.init, fold.empty)
        body.append(
          ir.IndexReduce(
            tuple(dims[i] for i in contracted),
            tuple(new[i] for i in contracted),
            red_body,
            [step],
            ir.Scope("loop", scope),
            scope,
            loc=loc,
          )
        )
        product = result
      if not keep:
        # Scalar intermediate (contracted everything, 0 kept axes)
        s_var = ir.Var("factor_s", elt)
        if contracted:
          s_body: list[ir.Stmt] = []
          s_val = _apply_combine(combine, subst_expr(a, subst), subst_expr(b, subst), elt, s_body)
          step_s = _clone_fold_spec(fold, s_var, s_val, fold.init, fold.empty)
          core_stmts.append(
            ir.IndexReduce(
              tuple(dims[i] for i in contracted),
              tuple(new[i] for i in contracted),
              s_body,
              [step_s],
              ir.Scope("loop", fn.scope),
              fn.scope,
              loc=loc,
            )
          )
        else:
          core_stmts.append(ir.Assign(s_var, product))
        for release_buf in _flatten_bufs(a_buf, b_buf):
          core_stmts.append(ir.Release(release_buf))
        return mask, s_var, frozenset(), None

      shape = tuple(dims[i] for i in keep)
      indices = tuple(new[i] for i in keep)
      buf = ir.Var("factor", BufType(elt))
      core_stmts.append(ir.Alloc(buf, ops.iprod(shape), False))
      fn.scope.owned.append(buf)
      body.extend([ir.Store(buf, row_major_index(indices, shape), product), ir.ReleaseScope(scope)])
      core_stmts.append(ir.IndexMap(shape, indices, body, scope, loc=loc))
      for release_buf in _flatten_bufs(a_buf, b_buf):
        core_stmts.append(ir.Release(release_buf))
      return mask, ir.Load(buf, row_major_index(tuple(indexes[i] for i in keep), shape)), frozenset(keep), buf

    emit(tree)
  elif phase_a_fired:
    # Emit direct final contraction over remaining reduction axes
    combined_all = rem_factors[0]
    for nxt in rem_factors[1:]:
      combined_all = _apply_combine(combine, combined_all, nxt, elt)
    rem_red = tuple(sorted(frozenset().union(*rem_axes) - output_set))
    _emit_root_combine(combined_all, rem_red, output, None)
  else:
    return None

  for ubuf in unary_temp_bufs:
    core_stmts.append(ir.Release(ubuf))

  # Phase C: Empty-output soundness guard (for init=None reductions with ValueError on empty)
  final_stmts: list[ir.Stmt] = list(pre_checks)
  if fold.init is None and out_shape and not all(isinstance(d, ir.Const) and d.value > 0 for d in out_shape):
    # Guard by prod(out_shape) > 0 so an empty output domain never spuriously raises on an empty reduction axis.
    final_stmts.append(ir.If(ops.cmp("gt", ops.iprod(out_shape), ops.ZERO), core_stmts, []))
  else:
    final_stmts.extend(core_stmts)
  return final_stmts


def _emit_plan(fn, m, red, store, combine, factors, indexes, dims, original):
  fold = red.folds[0]
  out_rank = len(m.index)
  return plan_and_emit_unified(
    fn,
    tuple(dims[:out_rank]),
    tuple(indexes[:out_rank]),
    tuple(dims[out_rank:]),
    tuple(indexes[out_rank:]),
    fold,
    combine,
    factors,
    original,
    store.buf,
    m.loc,
  )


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
        return tuple(_apply_combine(combine, x, bf[0], elt) for x in af)
      if b_vec and not a_vec:
        return tuple(_apply_combine(combine, af[0], y, elt) for y in bf)
      return tuple(_apply_combine(combine, x, y, elt) for x, y in zip(af, bf, strict=True))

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
        result = ir.Var("fold", elt)
        step_folds.append(_clone_fold_spec(ref_fold, result, prod_expr, ref_fold.init, ref_fold.empty))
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
    sub_prod = _apply_combine(combine, sub_prod, nxt, elt)
  result = ir.Var("fold", elt)
  sub_fold = _clone_fold_spec(eq.score_fold, result, sub_prod, fold.init, fold.empty)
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
    fin_prod = _apply_combine(combine, subst_expr(t, fin_subst), fin_prod, elt)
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
  fin_cloner = Cloner(c_subst_base)
  fin_combine = fin_cloner.block(fold.combine)
  ir_carries = [
    ir.Carry(c_res, c_val, c_acc, c_other, fin_cloner.expr(c.combined))
    for c, c_acc, c_other, c_res, c_val in new_carries
  ]
  fin_fold = ir.Fold(
    f_res,
    fin_prod,
    f_acc,
    f_other,
    fin_combine,
    fin_cloner.expr(fold.combined),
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


def _is_pure_region_stmt(s: ir.Stmt) -> bool:
  """True for effect-free bookkeeping / check statements that may sit inside a contraction region."""
  if isinstance(s, (ir.Check, ir.Assign, ir.Comment, ir.Incref)):
    return all(not isinstance(v, (ir.Load, ir.RtCall)) for expr in ir.stmt_exprs(s) for v in ir.walk_expr(expr))
  if isinstance(s, ir.If) and not s.orelse:
    if any(isinstance(v, (ir.Load, ir.RtCall)) for v in ir.walk_expr(s.cond)):
      return False
    return all(_is_pure_region_stmt(sub) for sub in s.then)
  return False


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
    if _is_pure_region_stmt(s):
      continue
    flush()
  flush()
  if replacement:
    fn.body = [part for pos, s in enumerate(fn.body) if pos not in removed for part in replacement.get(pos, [s])]
    fn.scope.owned = [v for v in fn.scope.owned if v.uid not in retired]
    return True
  return False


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
  # Bucket by (combine_tag, elt_name, map_rank, red_rank); exact combiner & combine-op equivalence checked pairwise.
  buckets: dict[tuple, list[tuple[int, tuple]]] = {}
  for pos, eq in equations.values():
    m, red, store, combine, terms = eq
    if len(terms) < 3:
      continue
    fold = red.folds[0]
    sig = (_combine_sig_tag(combine), fold.result.type.name, len(m.shape), len(red.shape))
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
        m1, red1, st1, combine1, terms1 = eq1
        if (
          _combine_ops_equivalent(combine0, combine1, red0.folds[0].result.type)
          and folds_equivalent_ir(red0.folds[0], red1.folds[0], red0.folds[0].result.type)[0]
          and all(facts.same_expr(a, b) for a, b in zip(m0.shape, m1.shape, strict=True))
          and all(facts.same_expr(a, b) for a, b in zip(red0.shape, red1.shape, strict=True))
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
          acc = _apply_combine(combine0, acc, nxt, elt)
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
            and _combine_ops_equivalent(pc, combine, fold.result.type)
            and len(pt) == 2
            and ps.value.type is fold.result.type
            and folds_equivalent_ir(pr.folds[0], fold, fold.result.type)[0]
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
          if len(red.index) < 2:
            continue
          # Single-statement 2-factor multi-axis reduction (e.g. flattened nested reduction):
          # allow unary private-axis elimination via plan_and_emit_unified!
          original = None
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
    if _is_pure_region_stmt(s):
      continue
    flush()
  flush()
  if replace:
    fn.body = [part for pos, s in enumerate(fn.body) for part in replace.get(pos, [s])]
    fn.scope.owned = [v for v in fn.scope.owned if v.uid not in retired]
    return True
  return False


def plan_index_networks(fn: ir.Function, options, ctx=None) -> None:
  fn._blas_enabled = bool(getattr(options, "blas", False))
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
  facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  uses = ctx.def_use.reference_counts() if ctx is not None else _reference_counts(fn)
  changed = False
  if has_reduce and _index_regions(fn, facts, uses):
    changed = True
    if ctx is not None:
      ctx.notify_block_changed()
      if options.blas and has_gemm:
        facts = ctx.fork_index_facts()
        uses = ctx.def_use.reference_counts()
  if options.blas and has_gemm and _blas_regions(fn, facts, uses):
    changed = True
    if ctx is not None:
      ctx.notify_block_changed()
  _ = changed
