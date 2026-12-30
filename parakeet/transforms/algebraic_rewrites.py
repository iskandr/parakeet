"""Algebraic rewrites powered by :mod:`parakeet.transforms.algebraic_graph`.

Applies cross-statement algebraic identities directly on Parakeet's ``Index*``
operator IR before loop lowering:

* **Contraction-marginal pushdown:** ``Y = A @ B; Y.sum(axis=0)`` -> ``A.sum(axis=0) @ B``,
  ``Y.sum(axis=1)`` -> ``A @ B.sum(axis=1)``, and ``Y.sum()`` -> ``A.sum(0) @ B.sum(1)``
  (reducing :math:`O(MNK)` to :math:`O(MK + NK)` across statement and helper boundaries).
* **Contraction-scan pushdown:** ``Y = A @ B; np.cumsum(Y, axis=0)`` ->
  ``np.cumsum(A, axis=0) @ B`` (and symmetrically for ``axis=1``).
* **Terminal scan elimination:** ``s = scan(⊕, x); s[-1]`` -> ``reduce(⊕, x)``
  (eliminates the :math:`O(N)` scan output buffer and turns a 2-pass scan into a
  single-pass reduction).
* **Equal total-reduction deduplication:** ``a = X.sum(0); b = X.sum(1); a.sum(), b.sum()``
  reuses the first total scalar instead of reducing twice.
* **Single-pass dual-marginal fusion:** ``a = f(i, j).sum(0); b = f(i, j).sum(1)``
  fuses both reductions into one cache-friendly row-major strip-tiled pass that
  evaluates ``f(i, j)`` once per element instead of twice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..ndtypes import Bool, BufType, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import Cloner, subst_expr
from ..syntax.ops import ONE, ZERO, I, cmp, iadd, idiv, imin, imul, isub
from .algebraic_properties import (
  CoupledGroupLaw,
  Exactness,
  HomomorphismLaw,
  _analyze_associative_fold,
  _infer_homomorphism_from_folds,
  analyze_combiner_ir,
  folds_equivalent_ir,
  infer_homomorphism_ir,
)
from .analysis import IndexFacts, is_lossless_int_cast, is_pure_expr
from .analysis_context import current_analysis_context
from .index_network import (
  _apply_combine,
  _collapse_invariant_factors,
  _combine_ops_equivalent,
  _combine_sig_tag,
  _coordinates,
  _expr_axes,
  _extract_equation_combine,
  _init_matches_neutral,
  plan_and_emit_unified,
)
from .lowering import row_major_index

DUAL_MARGINAL_STRIP = 64


def _resolve(e: ir.Expr, defs: dict[int, ir.Expr]) -> ir.Expr:
  seen: set[int] = set()
  while isinstance(e, ir.Var) and e.uid in defs and e.uid not in seen:
    seen.add(e.uid)
    e = defs[e.uid]
  return e


def _inline_local(e: ir.Expr, defs: dict[int, ir.Expr], seen: frozenset[int] = frozenset()) -> ir.Expr:
  if isinstance(e, ir.Var):
    if e.uid in defs and e.uid not in seen:
      return _inline_local(defs[e.uid], defs, seen | {e.uid})
    return e
  if isinstance(e, ir.Const):
    return e
  if isinstance(e, ir.Cast):
    inner = _inline_local(e.arg, defs, seen)
    if inner.type.strong is e.type.strong and inner.type.kind in ("i", "u"):
      return inner
    return ir.Cast(inner, e.type)
  if isinstance(e, ir.Prim):
    return ir.Prim(e.op, tuple(_inline_local(a, defs, seen) for a in e.args), e.type)
  if isinstance(e, ir.Load):
    return ir.Load(e.buf, _inline_local(e.index, defs, seen))
  return e


def _expr_uses_uids(e: ir.Expr, uids: set[int]) -> bool:
  return any(isinstance(v, ir.Var) and v.uid in uids for v in ir.walk_expr(e))


def _expr_free_uids(e: ir.Expr, bound: set[int]) -> set[int]:
  return {v.uid for v in ir.walk_expr(e) if isinstance(v, ir.Var) and v.uid not in bound}


def _is_exact_identity(expr: ir.Expr | None, op: str) -> bool:
  """True iff ``expr`` is None or a constant equal to the exact algebraic identity of ``op``."""
  if expr is None:
    return True
  if not isinstance(expr, ir.Const):
    return False
  v = expr.value
  if op == "add":
    return not isinstance(v, bool) and v == 0
  if op == "mul":
    return not isinstance(v, bool) and v == 1
  if op == "max":
    if isinstance(v, bool):
      return v is False
    if isinstance(v, (float, np.floating)):
      return math.isinf(float(v)) and float(v) < 0
    if isinstance(v, int):
      t = expr.type
      if getattr(t, "kind", "") == "u":
        return v == 0
      if getattr(t, "kind", "") == "i":
        return v == -(1 << (t.itemsize * 8 - 1))
    return False
  if op == "min":
    if isinstance(v, bool):
      return v is True
    if isinstance(v, (float, np.floating)):
      return math.isinf(float(v)) and float(v) > 0
    if isinstance(v, int):
      t = expr.type
      if getattr(t, "kind", "") == "u":
        return v == (1 << (t.itemsize * 8)) - 1
      if getattr(t, "kind", "") == "i":
        return v == (1 << (t.itemsize * 8 - 1)) - 1
    return False
  return False


def _stmts_mutate_any(fn: ir.Function, stmts: list[ir.Stmt], tracked_uids: set[int]) -> bool:
  """Conservatively True if any statement in ``stmts`` may mutate a buffer or variable in ``tracked_uids``."""
  if not stmts or not tracked_uids:
    return False
  alias_uids = set(tracked_uids)
  # Non-disjoint ArrayParams may alias one another at runtime; track writes to any of them if one is tracked
  non_disjoint_params = {p.buf.uid for p in fn.params if isinstance(p, ir.ArrayParam) and not p.disjoint}
  if alias_uids & non_disjoint_params:
    alias_uids |= non_disjoint_params

  for st in ir.walk_stmts(stmts):
    if isinstance(st, ir.Assign):
      if st.var.uid in alias_uids:
        return True
      if isinstance(st.var.type, BufType) and _expr_uses_uids(st.value, alias_uids):
        alias_uids.add(st.var.uid)
    elif isinstance(st, ir.Store):
      if isinstance(st.buf, ir.Var) and st.buf.uid in alias_uids:
        return True
    elif isinstance(st, ir.Release):
      if st.var.uid in alias_uids:
        return True
    elif isinstance(st, ir.IndexScatter):
      if any(isinstance(u.buf, ir.Var) and u.buf.uid in alias_uids for u in st.updates):
        return True
    elif isinstance(st, ir.IndexFilter):
      if st.out.uid in alias_uids or st.count.uid in alias_uids:
        return True
    elif isinstance(st, ir.IndexExpand):
      if any(buf.uid in alias_uids for buf, _ in st.values):
        return True
    elif isinstance(st, ir.IndexWavefront):
      if any(r.uid in alias_uids for r in st.results):
        return True
    elif isinstance(st, ir.IndexTile):
      if any(stage.buf.uid in alias_uids for stage in st.stages):
        return True
    elif isinstance(st, ir.CallSub):
      if any(v.uid in alias_uids for v in st.outs):
        return True
      if any(_expr_uses_uids(a, alias_uids) for a in st.args):
        return True
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.RtCall) and not x.pure:
          if any(_expr_uses_uids(a, alias_uids) for a in x.args):
            return True
  return False


def _live_buf_uses(fn: ir.Function, ignore_stmt_indices: set[int]) -> set[int]:
  """Return all buffer Var UIDs read/returned/stored outside ``ignore_stmt_indices``."""
  used: set[int] = set()
  for r in fn.results:
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      used.add(r.buf.uid)
    elif isinstance(r, ir.Expr):
      for v in ir.walk_expr(r):
        if isinstance(v, ir.Var):
          used.add(v.uid)
  for idx, s in enumerate(fn.body):
    if idx in ignore_stmt_indices:
      continue
    if isinstance(s, (ir.Alloc, ir.Release)):
      continue
    for sub in ir.walk_stmts([s]):
      for e in ir.stmt_exprs(sub):
        for v in ir.walk_expr(e):
          if isinstance(v, ir.Var):
            used.add(v.uid)
  return used


def _drop_dead_alloc(fn: ir.Function, buf_uid: int) -> None:
  fn.body = [
    s
    for s in fn.body
    if not (
      (isinstance(s, ir.Alloc) and s.var.uid == buf_uid)
      or (isinstance(s, ir.Release) and s.var.uid == buf_uid)
      or (isinstance(s, ir.Incref) and isinstance(s.buf, ir.Var) and s.buf.uid == buf_uid)
    )
  ]
  fn.scope.owned = [v for v in fn.scope.owned if v.uid != buf_uid]


# ---------------------------------------------------------------------------
# 1. General cross-monoid homomorphism pushdown, nested-reduce flattening,
#    and cross-statement multi-tensor GVE pushdown (zero hardcoded operators)
# ---------------------------------------------------------------------------


def _make_prim_fold(op: str, elt: ScalarType) -> ir.Fold:
  a, b, r = ir.Var("ha", elt), ir.Var("hb", elt), ir.Var("hr", elt)
  return ir.Fold(r, a, a, b, [], ops.prim(op, (a, b), elt), None, op, None)


def _clone_fold_with_value(
  template: ir.Fold,
  res: ir.Var,
  val: ir.Expr,
  init: ir.Expr | None,
  empty: ir.ErrorInfo | None,
) -> ir.Fold:
  elt = template.result.type
  a, b = ir.Var("acc", elt), ir.Var("x", elt)
  cloner = Cloner({template.a.uid: a, template.b.uid: b})
  return ir.Fold(
    res, val, a, b, cloner.block(template.combine), cloner.expr(template.combined), init, template.op, empty
  )


def _collect_producer_folds(fn: ir.Function) -> dict[int, ir.Fold]:
  """Map buffer UID -> single scalar Fold for IndexMap(IndexReduce) producers in ``fn.body``."""
  out: dict[int, ir.Fold] = {}
  for s in fn.body:
    if not isinstance(s, ir.IndexMap) or s.ordered or s.scope.owned:
      continue
    stores = [t for t in s.body if isinstance(t, ir.Store)]
    reds = [t for t in s.body if isinstance(t, ir.IndexReduce)]
    if len(stores) != 1 or len(reds) != 1:
      continue
    st, red = stores[0], reds[0]
    if not isinstance(st.buf, ir.Var) or st.atomic or len(red.folds) != 1 or red.folds[0].carries:
      continue
    if st.value is red.folds[0].result:
      out[st.buf.uid] = red.folds[0]
  return out


def _extract_unary_hom_wrapper(val: ir.Expr) -> tuple[ir.Expr, ir.Var, ir.Expr] | None:
  """Extract ``(f_expr, y_var, inner_expr)`` from a unary wrapper such as ``-x``, ``not x``,
  ``exp(x)``, ``exp2(x)``, or ``1.0 / x``."""
  if isinstance(val, ir.Prim):
    if len(val.args) == 1 and val.op in ("neg", "not", "exp", "exp2"):
      arg = val.args[0]
      if is_pure_expr(arg):
        y = ir.Var("h_y", arg.type)
        return ops.prim(val.op, (y,), val.type), y, arg
    if (
      val.op == "div"
      and len(val.args) == 2
      and isinstance(val.args[0], ir.Const)
      and not isinstance(val.args[0].value, bool)
      and val.args[0].value == 1
      and is_pure_expr(val.args[1])
    ):
      arg = val.args[1]
      y = ir.Var("h_y", arg.type)
      return ops.prim("div", (val.args[0], y), val.type), y, arg
  return None


def _ir_hom_needs_nonempty_guard(f_expr: ir.Expr, y_var: ir.Var, elt: ScalarType) -> bool:
  """True if applying ``f_expr`` to a floating-point monoid identity on an
  empty reduction could yield ``NaN`` (e.g. ``0.0 * inf`` or ``-inf + inf``)."""
  if elt.kind != "f":
    return False
  for n in ir.walk_expr(f_expr):
    if isinstance(n, ir.Var):
      if n.uid != y_var.uid:
        return True
    elif isinstance(n, ir.Const):
      if isinstance(n.value, float) and not math.isfinite(n.value):
        return True
    elif isinstance(n, ir.Prim) and n.op in ("div", "mod", "fmod", "pow"):
      return True
  return False


@dataclass(frozen=True)
class HomomorphismRewriteCheck:
  """Outcome of checking a proposed reduction homomorphism rewrite (#849 / #862 PR 2)."""

  status: str  # "proven" | "refuted" | "unknown"
  reason: str = ""

  @property
  def ok(self) -> bool:
    return self.status == "proven"


@dataclass(frozen=True)
class HomomorphismRewriteCandidate:
  """Structured candidate pairing original IR, reused laws, and proposed replacement."""

  original: ir.IndexReduce
  fold_out: ir.Fold
  fold_in: ir.Fold
  f_expr: ir.Expr
  y_var: ir.Var
  inner_expr: ir.Expr
  is_producer_guided: bool
  src_law: CoupledGroupLaw
  dst_law: CoupledGroupLaw
  hom: HomomorphismLaw
  proposed_reduce: ir.IndexReduce
  proposed_post: ir.Assign
  needs_nonempty_guard: bool
  analysis_epoch: int | None = None


def _expr_alpha_equal(a: ir.Expr, b: ir.Expr, var_map: dict[int, int]) -> bool:
  """Exact ordered structural IR expression equality under explicit variable renaming."""
  if type(a) is not type(b) or a.type is not b.type:
    return False
  if isinstance(a, ir.Const):
    if type(a.value) is not type(b.value):
      return False
    if isinstance(a.value, float) and math.isnan(a.value):
      return isinstance(b.value, float) and math.isnan(b.value)
    return a.value == b.value
  if isinstance(a, ir.Var):
    mapped = var_map.get(a.uid, a.uid)
    return mapped == b.uid
  if isinstance(a, ir.Prim):
    return (
      a.op == b.op
      and len(a.args) == len(b.args)
      and all(_expr_alpha_equal(x, y, var_map) for x, y in zip(a.args, b.args))
    )
  if isinstance(a, ir.Cast):
    return _expr_alpha_equal(a.arg, b.arg, var_map)
  if isinstance(a, ir.Load):
    return _expr_alpha_equal(a.buf, b.buf, var_map) and _expr_alpha_equal(a.index, b.index, var_map)
  return False


def _fold_combiner_alpha_equal(expected: ir.Fold, actual: ir.Fold) -> bool:
  """Verify ``actual`` has the exact same combiner body and operand order as ``expected``."""
  if expected.a.type is not actual.a.type or expected.b.type is not actual.b.type:
    return False
  if expected.combined.type is not actual.combined.type:
    return False
  if len(expected.combine) != len(actual.combine):
    return False
  var_map = {expected.a.uid: actual.a.uid, expected.b.uid: actual.b.uid}
  for es, ac in zip(expected.combine, actual.combine):
    if isinstance(es, ir.Assign) and isinstance(ac, ir.Assign):
      if es.var.type is not ac.var.type or not _expr_alpha_equal(es.value, ac.value, var_map):
        return False
      var_map[es.var.uid] = ac.var.uid
    elif isinstance(es, ir.Comment) and isinstance(ac, ir.Comment):
      continue
    else:
      return False
  return _expr_alpha_equal(expected.combined, actual.combined, var_map)


def _stmt_exported_def_uids(st: ir.Stmt) -> set[int]:
  """Variable uids defined by ``st`` that are visible to subsequent statements in its block."""
  if isinstance(st, (ir.Assign, ir.Alloc, ir.ForRange)):
    return {st.var.uid}
  if isinstance(st, ir.IndexReduce):
    out: set[int] = set()
    for f in st.folds:
      out.add(f.result.uid)
      for c in f.carries:
        out.add(c.result.uid)
    return out
  return {v.uid for v in ir.stmt_defs(st)}


def _stmt_free_var_uids(st: ir.Stmt) -> set[int]:
  """Variable uids referenced inside ``st`` that are not defined within ``st`` itself."""
  used: set[int] = set()
  internal_defs: set[int] = set()
  for sub in ir.walk_stmts([st]):
    for v in ir.stmt_defs(sub):
      internal_defs.add(v.uid)
    for e in ir.stmt_exprs(sub):
      for n in ir.walk_expr(e):
        if isinstance(n, ir.Var):
          used.add(n.uid)
  return used - internal_defs


def _stmt_is_pure_and_nonfailing(st: ir.Stmt) -> bool:
  """True iff discarding ``st`` is provably free of observable effects or runtime errors (#887, #889)."""
  for sub in ir.walk_stmts([st]):
    if isinstance(sub, ir.Comment):
      continue
    if isinstance(sub, ir.Assign):
      if not is_pure_expr(sub.value):
        return False
      continue
    if isinstance(sub, ir.IndexReduce):
      if sub.scope.owned or sub.pre:
        return False
      if any(f.empty is not None for f in sub.folds):
        return False
      if not all(is_pure_expr(e) for e in ir.stmt_exprs(sub)):
        return False
      continue
    if isinstance(sub, ir.If):
      if not is_pure_expr(sub.cond):
        return False
      continue
    return False
  return True


def check_homomorphism_rewrite(
  cand: HomomorphismRewriteCandidate,
  *,
  fast_math: bool,
) -> HomomorphismRewriteCheck:
  """Check rewrite legality against the original region, reused laws, and proposed IR.

  Consumes already-inferred ``src_law``, ``dst_law``, and ``hom`` with zero
  additional law-cache lookups. Catches stale epochs, disallowed exactness modes,
  swapped combiner operands, mutated initializers, mismatched result/input
  bindings, dropped dependencies or observable errors, introduced checks/effects,
  or invalid empty-reduction guards before any IR mutation occurs (#849, #887, #889).
  """
  ctx = current_analysis_context()
  if cand.analysis_epoch is not None and ctx is not None and ctx.mutation_epoch != cand.analysis_epoch:
    return HomomorphismRewriteCheck("unknown", "analysis context mutation epoch changed")

  red = cand.original
  fold_out = cand.fold_out
  fold_in = cand.fold_in
  prop_red = cand.proposed_reduce
  prop_post = cand.proposed_post

  if red.where is not None or red.pre or red.scope.owned or len(red.folds) != 1 or red.folds[0] is not fold_out:
    return HomomorphismRewriteCheck("refuted", "original reduction is not eligible")
  if fold_out.carries or fold_in.carries:
    return HomomorphismRewriteCheck("refuted", "coupled carries are not eligible for scalar homomorphism rewrite")
  if not cand.src_law.associative or not cand.dst_law.associative:
    return HomomorphismRewriteCheck("refuted", "source and destination combiners must be associative")
  if not is_pure_expr(cand.f_expr) or not is_pure_expr(cand.inner_expr):
    return HomomorphismRewriteCheck("refuted", "homomorphism expression and input must be pure")

  # Exactness soundness gating
  exactness = cand.hom.exactness
  if exactness == Exactness.APPROX:
    return HomomorphismRewriteCheck("refuted", "approximate homomorphism law is not permitted")
  if exactness == Exactness.FP_RESCALED and not fast_math:
    return HomomorphismRewriteCheck("refuted", "FP_RESCALED homomorphism requires fast_math=True")
  if exactness == Exactness.FP_REASSOC and not cand.is_producer_guided:
    return HomomorphismRewriteCheck("refuted", "FP_REASSOC homomorphism requires producer-guided match")

  # Proposed reduction shape, index, guard, pre/scope, and fold structural bindings
  if len(prop_red.shape) != len(red.shape) or any(
    not _expr_alpha_equal(a, b, {}) for a, b in zip(red.shape, prop_red.shape)
  ):
    return HomomorphismRewriteCheck("refuted", "proposed reduction shape differs from original")
  if len(prop_red.index) != len(red.index) or any(a.uid != b.uid for a, b in zip(red.index, prop_red.index)):
    return HomomorphismRewriteCheck("refuted", "proposed reduction index differs from original")
  if prop_red.where is not red.where or len(prop_red.folds) != 1:
    return HomomorphismRewriteCheck("refuted", "proposed reduction fold/guard mismatch")
  if prop_red.pre:
    return HomomorphismRewriteCheck("refuted", "proposed reduction introduces pre statements")
  if prop_red.scope.owned:
    return HomomorphismRewriteCheck("refuted", "proposed reduction introduces owned allocations")

  # Verify proposed body preserves original effects/dependencies and introduces no new failures (#887, #889)
  orig_by_id = {id(st): idx for idx, st in enumerate(red.body)}
  orig_body_def_uids = {uid for st in red.body for uid in _stmt_exported_def_uids(st)}
  retained_orig_indices: list[int] = []
  defined_so_far: set[int] = set()
  for st in prop_red.body:
    orig_idx = orig_by_id.get(id(st))
    if orig_idx is not None:
      if retained_orig_indices and orig_idx <= retained_orig_indices[-1]:
        return HomomorphismRewriteCheck("refuted", "proposed reduction body reorders or duplicates original statements")
      retained_orig_indices.append(orig_idx)
    elif isinstance(st, ir.Assign):
      if not is_pure_expr(st.value):
        return HomomorphismRewriteCheck("refuted", "proposed reduction body introduces impure assignment")
      if st.var.uid in orig_body_def_uids or st.var.uid in defined_so_far:
        return HomomorphismRewriteCheck("refuted", "proposed reduction body redefines existing local variable")
    elif isinstance(st, ir.Comment):
      continue
    else:
      return HomomorphismRewriteCheck("refuted", "proposed reduction body introduces non-pure or failing statement")
    if (_stmt_free_var_uids(st) & orig_body_def_uids) - defined_so_far:
      return HomomorphismRewriteCheck("refuted", "proposed reduction drops or reorders required local definition")
    defined_so_far |= _stmt_exported_def_uids(st)

  retained_set = set(retained_orig_indices)
  for idx, st in enumerate(red.body):
    if idx not in retained_set and not _stmt_is_pure_and_nonfailing(st):
      return HomomorphismRewriteCheck("refuted", "proposed reduction discards statement that may fail or have effects")

  prop_fold = prop_red.folds[0]
  if prop_fold.carries:
    return HomomorphismRewriteCheck("refuted", "proposed fold unexpectedly introduces carries")
  prop_val_uids = {v.uid for v in ir.walk_expr(prop_fold.value) if isinstance(v, ir.Var)}
  if (prop_val_uids & orig_body_def_uids) - defined_so_far:
    return HomomorphismRewriteCheck("refuted", "proposed fold input references dropped local definition")
  elt_in = cand.inner_expr.type
  elt_out = fold_out.result.type
  if prop_fold.result.type is not elt_in or prop_fold.value.type is not elt_in:
    return HomomorphismRewriteCheck("refuted", "proposed fold type disagrees with inner expression type")
  if prop_post.var is not fold_out.result or prop_post.var.type is not elt_out:
    return HomomorphismRewriteCheck("refuted", "post-assignment does not bind original reduction result")

  # Verify proposed fold input resolves to the exact inner_expr
  prop_defs = {st.var.uid: st.value for st in prop_red.body if isinstance(st, ir.Assign)}
  resolved_in = _resolve(prop_fold.value, prop_defs)
  if not _expr_alpha_equal(cand.inner_expr, resolved_in, {}):
    return HomomorphismRewriteCheck("refuted", "proposed reduction input does not match inner expression")

  # Verify proposed fold combiner and operand order match fold_in exactly
  if not _fold_combiner_alpha_equal(fold_in, prop_fold):
    return HomomorphismRewriteCheck("refuted", "proposed combiner body or operand order does not match source fold")

  # Empty-axis and initializer soundness
  if fold_out.init is None:
    if prop_fold.init is not None or prop_fold.empty != fold_out.empty:
      return HomomorphismRewriteCheck("refuted", "non-initialized reduction changed empty behavior")
  else:
    out_id = cand.dst_law.identity[0] if cand.dst_law.identity else None
    if not _init_matches_neutral(fold_out.init, out_id):
      return HomomorphismRewriteCheck("refuted", "destination initializer does not match destination identity")
    if not cand.hom.preserves_identity or cand.src_law.identity is None:
      return HomomorphismRewriteCheck("refuted", "homomorphism does not preserve monoid identity")
    if prop_fold.init is None or not _init_matches_neutral(prop_fold.init, cand.src_law.identity[0]):
      return HomomorphismRewriteCheck("refuted", "proposed initializer does not match source monoid identity")
    if prop_fold.empty is not None:
      return HomomorphismRewriteCheck("refuted", "initialized proposed fold must not carry empty handler")

  # Post-assignment expression and nonempty-guard check
  expected_post_val = subst_expr(cand.f_expr, {cand.y_var.uid: prop_fold.result})
  statically_nonempty = all(isinstance(d, ir.Const) and d.value > 0 for d in red.shape)
  requires_guard = cand.needs_nonempty_guard and fold_out.init is not None and not statically_nonempty
  if requires_guard:
    expected_non_empty = ops.cmp("gt", ops.iprod(red.shape), ops.ZERO)
    if (
      not isinstance(prop_post.value, ir.Prim)
      or prop_post.value.op != "select"
      or len(prop_post.value.args) != 3
      or not _expr_alpha_equal(expected_non_empty, prop_post.value.args[0], {})
      or not _expr_alpha_equal(expected_post_val, prop_post.value.args[1], {})
      or not _expr_alpha_equal(fold_out.init, prop_post.value.args[2], {})
    ):
      return HomomorphismRewriteCheck("refuted", "missing or invalid empty-reduction guard on post-assignment")
  else:
    if not _expr_alpha_equal(expected_post_val, prop_post.value, {}):
      return HomomorphismRewriteCheck("refuted", "post-assignment expression does not match f(proposed_result)")

  return HomomorphismRewriteCheck("proven")


def _build_homomorphism_candidate(
  red: ir.IndexReduce,
  fold_out: ir.Fold,
  fold_in: ir.Fold,
  f_expr: ir.Expr,
  y_var: ir.Var,
  inner_expr: ir.Expr,
  is_prod_guided: bool,
  in_law: CoupledGroupLaw,
  out_law: CoupledGroupLaw,
  hom: HomomorphismLaw,
  new_init: ir.Expr | None,
  new_empty: str | None,
  needs_nonempty_guard: bool,
) -> HomomorphismRewriteCandidate:
  elt_in = inner_expr.type
  res_in = ir.Var("hom_red", elt_in)
  inner_var = ir.Var("hom_x", elt_in)
  # Preserve full ordered backward transitive dependency chain for retained statements (#887).
  needed_uids = {v.uid for v in ir.walk_expr(inner_expr) if isinstance(v, ir.Var)}
  keep_indices: set[int] = set()
  for idx in range(len(red.body) - 1, -1, -1):
    st = red.body[idx]
    if isinstance(st, ir.Comment):
      keep_indices.add(idx)
      continue
    if _stmt_exported_def_uids(st) & needed_uids:
      keep_indices.add(idx)
      needed_uids |= _stmt_free_var_uids(st)
  new_body: list[ir.Stmt] = [st for idx, st in enumerate(red.body) if idx in keep_indices]
  new_body.append(ir.Assign(inner_var, inner_expr))
  new_fold = _clone_fold_with_value(fold_in, res_in, inner_var, new_init, new_empty)
  new_red = ir.IndexReduce(
    red.shape,
    red.index,
    new_body,
    [new_fold],
    red.scope,
    red.home,
    red.parallel,
    red.loc,
    red.pre,
    red.where,
    red.schedule,
  )
  post_val = subst_expr(f_expr, {y_var.uid: res_in})
  if needs_nonempty_guard and fold_out.init is not None:
    if not all(isinstance(d, ir.Const) and d.value > 0 for d in red.shape):
      non_empty = ops.cmp("gt", ops.iprod(red.shape), ops.ZERO)
      post_val = ops.select(non_empty, post_val, fold_out.init)
  post_assign = ir.Assign(fold_out.result, post_val)
  ctx = current_analysis_context()
  return HomomorphismRewriteCandidate(
    original=red,
    fold_out=fold_out,
    fold_in=fold_in,
    f_expr=f_expr,
    y_var=y_var,
    inner_expr=inner_expr,
    is_producer_guided=is_prod_guided,
    src_law=in_law,
    dst_law=out_law,
    hom=hom,
    proposed_reduce=new_red,
    proposed_post=post_assign,
    needs_nonempty_guard=needs_nonempty_guard,
    analysis_epoch=ctx.mutation_epoch if ctx is not None else None,
  )


def _rewrite_reduce_homomorphism(
  red: ir.IndexReduce,
  enclosing_defs: dict[int, ir.Expr],
  producer_folds: dict[int, ir.Fold],
  fast_math: bool,
) -> tuple[ir.IndexReduce, ir.Assign] | None:
  """If ``red`` computes ``⊕_out f(inner)`` and ``f`` is proven homomorphic from a
  cheaper/producer-matching monoid ``⊕_in`` to ``⊕_out`` (respecting exactness & empty-axis
  soundness), rewrite to ``⊕_in inner`` followed by ``res_out = f(res_in)``."""
  if red.where is not None or red.pre or red.scope.owned or len(red.folds) != 1:
    return None
  fold_out = red.folds[0]
  if fold_out.carries:
    return None

  # Collect pure defs and any single nested IndexReduce inside red.body
  local_defs = dict(enclosing_defs)
  nested_folds: dict[int, ir.Fold] = {}
  for st in red.body:
    if isinstance(st, ir.Assign):
      if not is_pure_expr(st.value):
        return None
      local_defs[st.var.uid] = st.value
    elif isinstance(st, ir.IndexReduce) and len(st.folds) == 1 and not st.folds[0].carries:
      nested_folds[st.folds[0].result.uid] = st.folds[0]
    elif not isinstance(st, ir.Comment):
      return None

  val = _inline_local(fold_out.value, local_defs)
  wrapped = _extract_unary_hom_wrapper(val)
  if wrapped is None:
    return None
  f_expr, y_var, inner_expr = wrapped
  elt_in = inner_expr.type
  elt_out = fold_out.result.type

  # Build candidate inner monoids: producer-guided first (zero hardcoding!), then exact / fast_math standalone duals
  candidates: list[tuple[ir.Fold, bool]] = []  # (fold_in, is_producer_guided)
  if isinstance(inner_expr, ir.Load) and isinstance(inner_expr.buf, ir.Var) and inner_expr.buf.uid in producer_folds:
    candidates.append((producer_folds[inner_expr.buf.uid], True))
  elif isinstance(inner_expr, ir.Var) and inner_expr.uid in nested_folds:
    candidates.append((nested_folds[inner_expr.uid], True))

  # Standalone exact/cost-reducing candidate duals (only ops that strictly reduce per-element work or flip to dual)
  if isinstance(f_expr, ir.Prim):
    if f_expr.op in ("exp", "exp2") and fast_math:
      candidates.append((_make_prim_fold("add", elt_in), False))
    elif f_expr.op == "neg" and elt_in.kind == "f":
      for cand_op in ("min", "max"):
        if fold_out.op != cand_op:
          candidates.append((_make_prim_fold(cand_op, elt_in), False))
    elif f_expr.op == "not" and elt_in is Bool:
      for cand_op in ("or", "and"):
        if fold_out.op != cand_op:
          candidates.append((_make_prim_fold(cand_op, elt_in), False))

  if not candidates:
    return None
  dst = _analyze_associative_fold(fold_out)
  if dst is None:
    return None
  _, out_law = dst

  for fold_in, is_prod_guided in candidates:
    if fold_in.result.type is not elt_in:
      continue
    src = _analyze_associative_fold(fold_in)
    if src is None:
      continue
    _, in_law = src
    hom = _infer_homomorphism_from_folds(f_expr, y_var, src, dst, elt_in, elt_out)
    if hom is None:
      continue
    if hom.exactness == Exactness.APPROX:
      continue
    if hom.exactness == Exactness.FP_RESCALED and not fast_math:
      continue
    if hom.exactness == Exactness.FP_REASSOC and not is_prod_guided:
      continue

    needs_nonempty_guard = False
    if fold_out.init is None:
      new_init: ir.Expr | None = None
      new_empty = fold_out.empty
    else:
      out_id = out_law.identity[0] if out_law.identity else None
      if not _init_matches_neutral(fold_out.init, out_id):
        continue
      if not hom.preserves_identity or in_law.identity is None:
        continue
      needs_nonempty_guard = _ir_hom_needs_nonempty_guard(f_expr, y_var, elt_out)
      if needs_nonempty_guard and red.where is not None:
        continue
      new_init = ir.Const(in_law.identity[0], elt_in)
      new_empty = None

    cand = _build_homomorphism_candidate(
      red,
      fold_out,
      fold_in,
      f_expr,
      y_var,
      inner_expr,
      is_prod_guided,
      in_law,
      out_law,
      hom,
      new_init,
      new_empty,
      needs_nonempty_guard,
    )
    if check_homomorphism_rewrite(cand, fast_math=fast_math).ok:
      return cand.proposed_reduce, cand.proposed_post
  return None


def _push_homomorphisms(fn: ir.Function, options) -> bool:
  """Push proven unary homomorphisms out of reductions: ``⊕_out f(x) -> f(⊕_in x)``."""
  fast_math = bool(getattr(options, "fast_math", False))
  producer_folds = _collect_producer_folds(fn)

  for idx, s in enumerate(fn.body):
    if isinstance(s, ir.IndexReduce):
      res = _rewrite_reduce_homomorphism(s, {}, producer_folds, fast_math)
      if res is not None:
        new_red, post_assign = res
        fn.body[idx : idx + 1] = [new_red, post_assign]
        return True
    elif isinstance(s, ir.IndexMap) and not s.ordered and not s.scope.owned:
      m_defs = {t.var.uid: t.value for t in s.body if isinstance(t, ir.Assign) and is_pure_expr(t.value)}
      for r_idx, sub in enumerate(s.body):
        if isinstance(sub, ir.IndexReduce):
          res = _rewrite_reduce_homomorphism(sub, m_defs, producer_folds, fast_math)
          if res is not None:
            new_red, post_assign = res
            s.body[r_idx : r_idx + 1] = [new_red, post_assign]
            return True
  return False


def _try_flatten_reduce(red: ir.IndexReduce) -> ir.IndexReduce | None:
  """Flatten a nested ``IndexReduce(⊕_1)`` inside ``IndexReduce(⊕_2)`` when ``⊕_1 ≡ ⊕_2``
  and the outer body is proven homomorphic/distributive over ``⊕_1``."""
  if red.where is not None or red.pre or red.scope.owned or len(red.folds) != 1:
    return None
  fold_out = red.folds[0]
  if fold_out.carries:
    return None

  inner_pos: int | None = None
  for k, st in enumerate(red.body):
    if isinstance(st, ir.IndexReduce):
      if inner_pos is not None:
        return None
      inner_pos = k
    elif isinstance(st, ir.Assign):
      if not is_pure_expr(st.value):
        return None
    elif not isinstance(st, (ir.Comment, ir.ReleaseScope)):
      return None
  if inner_pos is None:
    return None

  inner = red.body[inner_pos]
  assert isinstance(inner, ir.IndexReduce)
  if inner.where is not None or inner.pre or inner.scope.owned or len(inner.folds) != 1:
    return None
  fold_in = inner.folds[0]
  if fold_in.carries:
    return None

  # Rectangular nesting check: inner.shape must not depend on outer reduction indices
  outer_idx_uids = {v.uid for v in red.index}
  if any(_expr_uses_uids(d, outer_idx_uids) for d in inner.shape):
    return None

  elt = fold_out.result.type
  equiv, monoid_law = folds_equivalent_ir(fold_in, fold_out, elt)
  if not equiv or monoid_law is None:
    return None

  # Build outer expression in terms of r_in = fold_in.result
  r_in = fold_in.result
  outer_defs = {st.var.uid: st.value for st in red.body if isinstance(st, ir.Assign)}
  val_out = _inline_local(fold_out.value, outer_defs)
  if not _expr_uses_uids(val_out, {r_in.uid}):
    return None

  hom = infer_homomorphism_ir(val_out, r_in, fold_in, fold_out, elt, elt)
  if hom is None:
    return None

  # Empty-axis / neutral init soundness:
  # - Both init is None (both raise ValueError on empty): flattened product shape raises identically.
  # - Both neutral init and hom.preserves_identity: flattened product shape returns neutral init identically.
  id_val = monoid_law.identity[0] if monoid_law.identity else None
  if not (_init_matches_neutral(fold_in.init, id_val) and _init_matches_neutral(fold_out.init, id_val)):
    return None
  if (fold_in.init is None) != (fold_out.init is None):
    return None
  if fold_in.init is not None and not hom.preserves_identity:
    return None

  # Flatten inner into outer!
  new_body: list[ir.Stmt] = []
  for k, st in enumerate(red.body):
    if k == inner_pos:
      for ist in inner.body:
        if not isinstance(ist, ir.ReleaseScope):
          new_body.append(ist)
      new_body.append(ir.Assign(r_in, fold_in.value))
    else:
      new_body.append(st)

  return ir.IndexReduce(
    (*red.shape, *inner.shape),
    (*red.index, *inner.index),
    new_body,
    [fold_out],
    red.scope,
    red.home,
    red.parallel,
    red.loc,
    red.pre,
    red.where,
    red.schedule,
  )


def _flatten_nested_reduces(fn: ir.Function) -> bool:
  """Flatten nested distributive ``IndexReduce`` pairs into unified multi-axis hypergraphs."""
  for idx, s in enumerate(fn.body):
    if isinstance(s, ir.IndexReduce):
      flat = _try_flatten_reduce(s)
      if flat is not None:
        fn.body[idx] = flat
        return True
    elif isinstance(s, ir.IndexMap) and not s.ordered and not s.scope.owned:
      for r_idx, sub in enumerate(s.body):
        if isinstance(sub, ir.IndexReduce):
          flat = _try_flatten_reduce(sub)
          if flat is not None:
            s.body[r_idx] = flat
            return True
  return False


@dataclass
class _ReductionProducer:
  stmt_idx: int
  out_buf: ir.Var
  shape: tuple[ir.Expr, ...]
  index: tuple[ir.Var, ...]
  red_shape: tuple[ir.Expr, ...]
  red_index: tuple[ir.Var, ...]
  fold: ir.Fold
  val_expr: ir.Expr
  epilogue_expr: ir.Expr | None  # optional pure post-reduction epilogue on fold.result (not yet pushed)
  loc: object


def _match_reduction_producer(
  stmt_idx: int,
  s: ir.Stmt,
  allocated: set[int],
  facts: IndexFacts,
) -> _ReductionProducer | None:
  """Match any rank >= 1 ``S[coords] = ep(⊕_r body(coords, r))`` into a freshly allocated buffer."""
  if not isinstance(s, ir.IndexMap) or s.ordered or not s.shape or s.scope.owned:
    return None
  stores = [t for t in s.body if isinstance(t, ir.Store)]
  reds = [t for t in s.body if isinstance(t, ir.IndexReduce)]
  if len(stores) != 1 or len(reds) != 1:
    return None
  st, red = stores[0], reds[0]
  if not isinstance(st.buf, ir.Var) or st.buf.uid not in allocated or st.atomic:
    return None
  if not red.shape or len(red.folds) != 1 or red.where is not None or red.pre or red.scope.owned:
    return None
  fold = red.folds[0]
  if fold.carries:
    return None
  if not facts.same_expr(st.index, row_major_index(s.index, s.shape)):
    return None
  red_pos = s.body.index(red)
  pre_defs: dict[int, ir.Expr] = {}
  post_defs: dict[int, ir.Expr] = {}
  for k, t in enumerate(s.body):
    if isinstance(t, ir.Assign):
      if t.var.uid in pre_defs or t.var.uid in post_defs or not is_pure_expr(t.value):
        return None
      if k < red_pos:
        pre_defs[t.var.uid] = t.value
      else:
        post_defs[t.var.uid] = t.value
    elif t is not red and t is not st and not isinstance(t, (ir.Comment, ir.ReleaseScope)):
      return None
  red_defs = dict(pre_defs)
  for t in red.body:
    if isinstance(t, ir.Assign):
      if t.var.uid in red_defs or not is_pure_expr(t.value):
        return None
      red_defs[t.var.uid] = t.value
    elif not isinstance(t, (ir.Comment, ir.ReleaseScope)):
      return None
  val = _inline_local(fold.value, red_defs)
  if not is_pure_expr(val) or _expr_uses_uids(val, {st.buf.uid}):
    return None

  # Handle post-reduction epilogue on the producer store:
  # - Same-monoid homomorphism (e.g. `lse_k(A+B) + w[j,m]`): push inside `val` immediately.
  # - Otherwise keep as `epilogue_expr` (e.g. `neg(min_k(X+Y))`) so cross-monoid consumers
  #   like `max_j S[i,j]` can prove `ep: (min)->(max)` and pull `ep` out to the final store!
  epilogue_expr: ir.Expr | None = None
  if st.value is not fold.result:
    ep = _inline_local(st.value, {**pre_defs, **post_defs})
    if (
      not is_pure_expr(ep)
      or not _expr_uses_uids(ep, {fold.result.uid})
      or _expr_uses_uids(ep, {st.buf.uid, *(v.uid for v in red.index)})
    ):
      return None
    elt = fold.result.type
    ep_hom = infer_homomorphism_ir(ep, fold.result, fold, fold, elt, ep.type) if ep.type is elt else None
    if ep_hom is not None and (fold.init is None or ep_hom.preserves_identity):
      val = subst_expr(ep, {fold.result.uid: val})
    elif not _expr_uses_uids(ep, {v.uid for v in s.index}):
      # Index-independent unary post-epilogue (candidate cross-monoid homomorphism!)
      epilogue_expr = ep
    else:
      return None

  return _ReductionProducer(
    stmt_idx=stmt_idx,
    out_buf=st.buf,
    shape=s.shape,
    index=s.index,
    red_shape=red.shape,
    red_index=red.index,
    fold=fold,
    val_expr=val,
    epilogue_expr=epilogue_expr,
    loc=s.loc,
  )


@dataclass
class _ReductionConsumer:
  stmt_idx: int
  out_target: ir.Var  # BufType var if out_shape non-empty, else scalar result var
  out_shape: tuple[ir.Expr, ...]
  out_index: tuple[ir.Var, ...]
  red_shape: tuple[ir.Expr, ...]
  red_index: tuple[ir.Var, ...]
  fold: ir.Fold
  val_expr: ir.Expr
  epilogue_expr: ir.Expr | None  # optional pure expression in terms of fold.result
  loc: object


def _match_any_reduction_consumer(
  stmt_idx: int,
  s: ir.Stmt,
  facts: IndexFacts,
) -> _ReductionConsumer | None:
  """Match any ``IndexMap(IndexReduce)`` (with optional pure post-reduction epilogue) or
  top-level ``IndexReduce`` that may consume upstream reduction buffers."""
  if isinstance(s, ir.IndexMap) and not s.ordered and not s.scope.owned:
    stores = [t for t in s.body if isinstance(t, ir.Store)]
    reds = [t for t in s.body if isinstance(t, ir.IndexReduce)]
    if len(stores) != 1 or len(reds) != 1:
      return None
    st, red = stores[0], reds[0]
    if not isinstance(st.buf, ir.Var) or st.atomic:
      return None
    if not red.shape or len(red.folds) != 1 or red.where is not None or red.pre or red.scope.owned:
      return None
    fold = red.folds[0]
    if fold.carries:
      return None
    if not facts.same_expr(st.index, row_major_index(s.index, s.shape)):
      return None

    red_pos = s.body.index(red)
    pre_defs: dict[int, ir.Expr] = {}
    post_defs: dict[int, ir.Expr] = {}
    for k, t in enumerate(s.body):
      if isinstance(t, ir.Assign):
        if not is_pure_expr(t.value):
          return None
        if k < red_pos:
          pre_defs[t.var.uid] = t.value
        else:
          post_defs[t.var.uid] = t.value
      elif t is not red and t is not st and not isinstance(t, (ir.Comment, ir.ReleaseScope)):
        return None
    red_defs = dict(pre_defs)
    for t in red.body:
      if isinstance(t, ir.Assign):
        if not is_pure_expr(t.value):
          return None
        red_defs[t.var.uid] = t.value
      elif not isinstance(t, (ir.Comment, ir.ReleaseScope)):
        return None
    val = _inline_local(fold.value, red_defs)
    if not is_pure_expr(val) or _expr_uses_uids(val, {st.buf.uid}):
      return None

    epilogue_expr: ir.Expr | None = None
    if st.value is not fold.result:
      ep = _inline_local(st.value, {**pre_defs, **post_defs})
      if (
        not is_pure_expr(ep)
        or not _expr_uses_uids(ep, {fold.result.uid})
        or _expr_uses_uids(ep, {st.buf.uid, *(v.uid for v in red.index), *(v.uid for v in s.index)})
      ):
        return None
      epilogue_expr = ep

    return _ReductionConsumer(
      stmt_idx=stmt_idx,
      out_target=st.buf,
      out_shape=s.shape,
      out_index=s.index,
      red_shape=red.shape,
      red_index=red.index,
      fold=fold,
      val_expr=val,
      epilogue_expr=epilogue_expr,
      loc=s.loc,
    )

  if (
    isinstance(s, ir.IndexReduce)
    and s.shape
    and len(s.folds) == 1
    and s.where is None
    and not s.pre
    and not s.scope.owned
  ):
    fold = s.folds[0]
    if fold.carries:
      return None
    defs: dict[int, ir.Expr] = {}
    for t in s.body:
      if isinstance(t, ir.Assign):
        if not is_pure_expr(t.value):
          return None
        defs[t.var.uid] = t.value
      elif not isinstance(t, (ir.Comment, ir.ReleaseScope)):
        return None
    val = _inline_local(fold.value, defs)
    if not is_pure_expr(val):
      return None
    return _ReductionConsumer(
      stmt_idx=stmt_idx,
      out_target=fold.result,
      out_shape=(),
      out_index=(),
      red_shape=s.shape,
      red_index=s.index,
      fold=fold,
      val_expr=val,
      epilogue_expr=None,
      loc=s.loc,
    )
  return None


def _replace_buf_loads(expr: ir.Expr, buf_uid: int, replacement: ir.Expr) -> ir.Expr:
  if isinstance(expr, ir.Load) and isinstance(expr.buf, ir.Var) and expr.buf.uid == buf_uid:
    return replacement
  if isinstance(expr, ir.Prim):
    return ops.prim(expr.op, tuple(_replace_buf_loads(a, buf_uid, replacement) for a in expr.args), expr.type)
  if isinstance(expr, ir.Cast):
    return ir.Cast(_replace_buf_loads(expr.arg, buf_uid, replacement), expr.type)
  if isinstance(expr, ir.Load):
    return ir.Load(expr.buf, _replace_buf_loads(expr.index, buf_uid, replacement))
  return expr


def _build_left_tree(indices: list[int]):
  tree: object = indices[0]
  for idx in indices[1:]:
    tree = (tree, idx)
  return tree


def _count_buf_loads(expr: ir.Expr, buf_uid: int) -> int:
  return sum(
    1
    for node in ir.walk_expr(expr)
    if isinstance(node, ir.Load) and isinstance(node.buf, ir.Var) and node.buf.uid == buf_uid
  )


def _push_general_contractions(fn: ir.Function, options=None, ctx=None) -> bool:
  """General cross-statement multi-tensor pushdown & GVE lifting.

  Walks root consumers in reverse and recursively pulls in arbitrarily deep chains of
  single-use upstream reduction producers into ONE unified hypergraph before calling
  GVE planning (so 2-tensor marginals, cross-monoid homomorphisms like ``(-min_plus).max(1)``,
  3-tensor mixed-rank custom ``lse``, and 5-tensor chains are all globally optimized through
  a single zero-hardcoded-operator mechanism).
  """
  fast_math = bool(getattr(options, "fast_math", False))
  facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  allocated = _allocated_bufs(fn)

  producers: dict[int, _ReductionProducer] = {}
  for idx, s in enumerate(fn.body):
    p = _match_reduction_producer(idx, s, allocated, facts)
    if p is not None and p.out_buf.uid not in producers:
      producers[p.out_buf.uid] = p
  if not producers:
    return False

  # Walk root consumers in reverse order so multi-step chains (e.g. A @ B @ C @ D @ v)
  # are collected from the final consumer into one global GVE tree!
  for c_idx in range(len(fn.body) - 1, -1, -1):
    cons = _match_any_reduction_consumer(c_idx, fn.body[c_idx], facts)
    if cons is None:
      continue
    elt = cons.fold.result.type
    # Quick skip if consumer expression references no known producer buffer
    if not any(
      isinstance(node, ir.Load) and isinstance(node.buf, ir.Var) and node.buf.uid in producers
      for node in ir.walk_expr(cons.val_expr)
    ):
      continue

    c_laws = analyze_combiner_ir(cons.fold.combine, [cons.fold.a], [cons.fold.b], [cons.fold.combined])
    if len(c_laws) != 1 or not (c_laws[0].associative and c_laws[0].commutative):
      continue
    monoid_law = c_laws[0]
    id_val = monoid_law.identity[0] if monoid_law.identity else None
    if not _init_matches_neutral(cons.fold.init, id_val):
      continue

    all_indexes: list[ir.Var] = list(cons.out_index + cons.red_index)
    all_dims: list[ir.Expr] = list(cons.out_shape + cons.red_shape)
    factors: list[ir.Expr] = []
    consumed: list[tuple[int, int]] = []  # (prod_stmt_idx, prod_buf_uid)
    consumed_uids: set[int] = set()
    pre_checks: list[ir.Stmt] = []
    combine_box: list[str | None] = [None]
    # Track effective monoid fold and any cross-monoid epilogue pulled from a producer store
    active_fold_box: list[ir.Fold] = [cons.fold]
    active_elt_box: list[ScalarType] = [elt]
    cross_epilogue_box: list[tuple[ir.Expr, int] | None] = [None]

    def _can_inline_producer(
      prod: _ReductionProducer, term: ir.Load, consumer_stmt_idx: int, parent_expr: ir.Expr
    ) -> bool:
      if prod.stmt_idx >= consumer_stmt_idx or prod.out_buf.uid in consumed_uids:
        return False
      if _count_buf_loads(parent_expr, prod.out_buf.uid) != 1:
        return False
      ignore = {c_idx, prod.stmt_idx, *(pi for pi, _ in consumed)}
      if prod.out_buf.uid in _live_buf_uses(fn, ignore):
        return False
      # Check no intervening mutation between prod and consumer_stmt_idx
      prod_bound = {v.uid for v in (*prod.index, *prod.red_index)}
      prod_reads = _expr_free_uids(prod.val_expr, prod_bound) | {prod.out_buf.uid}
      for d in (*prod.shape, *prod.red_shape):
        prod_reads |= _expr_free_uids(d, prod_bound)
      if _stmts_mutate_any(fn, fn.body[prod.stmt_idx + 1 : consumer_stmt_idx], prod_reads):
        return False

      # Case 1: Cross-monoid producer epilogue (e.g. S = -min_plus(X, Y); S.max(axis=1))
      # Only allowed when consumer is a direct 1-factor marginal Load(S, ...) and no other producer was consumed yet.
      if prod.epilogue_expr is not None:
        if consumed or parent_expr is not term:
          return False
        p_elt = prod.fold.result.type
        p_laws = analyze_combiner_ir(prod.fold.combine, [prod.fold.a], [prod.fold.b], [prod.fold.combined])
        if len(p_laws) != 1 or not (p_laws[0].associative and p_laws[0].commutative):
          return False
        p_id = p_laws[0].identity[0] if p_laws[0].identity else None
        if not _init_matches_neutral(prod.fold.init, p_id):
          return False
        hom_cross = infer_homomorphism_ir(prod.epilogue_expr, prod.fold.result, prod.fold, cons.fold, p_elt, elt)
        if hom_cross is None:
          return False
        if hom_cross.exactness == Exactness.APPROX or (hom_cross.exactness == Exactness.FP_RESCALED and not fast_math):
          return False
        if cons.fold.init is not None and not (hom_cross.preserves_identity and p_id is not None):
          return False
        if prod.fold.empty is None and cons.fold.empty is not None:
          return False
        return True

      # Case 2: Standard equivalent commutative monoid producer
      cur_fold = active_fold_box[0]
      cur_elt = active_elt_box[0]
      if prod.fold.result.type is not cur_elt:
        return False
      equiv, cur_law = folds_equivalent_ir(prod.fold, cur_fold, cur_elt)
      if not equiv or cur_law is None:
        return False
      cur_id = cur_law.identity[0] if cur_law.identity else None
      x_var = ir.Var("s_val", cur_elt)
      f_expr = _replace_buf_loads(parent_expr, prod.out_buf.uid, x_var)
      hom = infer_homomorphism_ir(f_expr, x_var, prod.fold, cur_fold, cur_elt, cur_elt)
      if hom is None:
        return False
      if not _init_matches_neutral(prod.fold.init, cur_id):
        return False
      if prod.fold.init is not None and not hom.preserves_identity:
        return False
      if prod.fold.empty is None and cur_fold.empty is not None:
        return False
      return True

    def visit_term(term: ir.Expr, consumer_stmt_idx: int, parent_expr: ir.Expr):
      if isinstance(term, ir.Load) and isinstance(term.buf, ir.Var) and term.buf.uid in producers:
        prod = producers[term.buf.uid]
        if len(consumed) < 31 and _can_inline_producer(prod, term, consumer_stmt_idx, parent_expr):
          coords = _coordinates(term.index, prod.shape, all_indexes, all_dims, facts)
          if coords is not None:
            pr_new = tuple(ir.Var("pk", I) for _ in prod.red_index)
            p_subst = {v.uid: w for v, w in zip(prod.index, coords, strict=True)}
            for old_r, new_r in zip(prod.red_index, pr_new, strict=True):
              p_subst[old_r.uid] = new_r
            p_val_sub = subst_expr(prod.val_expr, p_subst)
            target_fold = prod.fold if prod.epilogue_expr is not None else active_fold_box[0]
            target_elt = prod.fold.result.type if prod.epilogue_expr is not None else active_elt_box[0]
            cand_indexes = [*all_indexes, *pr_new]
            cand_axes_map = {v.uid: i for i, v in enumerate(cand_indexes)}
            p_extracted = _extract_equation_combine(target_fold, p_val_sub, cand_axes_map, target_elt)
            if p_extracted is not None:
              _, cand_comb, raw_p_terms = p_extracted
              if combine_box[0] is None:
                combine_box[0] = cand_comb
              if _combine_ops_equivalent(combine_box[0], cand_comb, target_elt):
                if all(t.type is target_elt and is_pure_expr(t) for t in raw_p_terms):
                  raw_p_axes = [_expr_axes(t, cand_axes_map) for t in raw_p_terms]
                  p_terms, _ = _collapse_invariant_factors(raw_p_terms, raw_p_axes, cand_comb, target_elt)
                  if len(p_terms) >= 2:
                    if prod.epilogue_expr is not None:
                      # Switch unified reduction into producer's monoid and lift producer epilogue to root!
                      p_laws = analyze_combiner_ir(
                        prod.fold.combine, [prod.fold.a], [prod.fold.b], [prod.fold.combined]
                      )
                      p_id = p_laws[0].identity[0] if p_laws[0].identity else None
                      new_init = None if cons.fold.init is None else ir.Const(p_id, target_elt)
                      new_empty = cons.fold.empty if cons.fold.init is None else None
                      active_fold_box[0] = _clone_fold_with_value(
                        prod.fold, ir.Var("cross_r", target_elt), prod.fold.value, new_init, new_empty
                      )
                      active_elt_box[0] = target_elt
                      cross_epilogue_box[0] = (prod.epilogue_expr, prod.fold.result.uid)
                    consumed.append((prod.stmt_idx, prod.out_buf.uid))
                    consumed_uids.add(prod.out_buf.uid)
                    if prod.fold.empty is not None and active_fold_box[0].empty is None:
                      pre_checks.append(
                        ir.If(
                          cmp("gt", ops.iprod(prod.shape), ZERO),
                          [ir.Check(cmp("gt", ops.iprod(prod.red_shape), ZERO), prod.fold.empty, ())],
                          [],
                        )
                      )
                    all_indexes.extend(pr_new)
                    all_dims.extend(prod.red_shape)
                    sub_trees = [visit_term(pt, prod.stmt_idx, p_val_sub) for pt in p_terms]
                    return _build_left_tree(sub_trees)
      factors.append(term)
      return len(factors) - 1

    # Dispatch based on whether consumer body is a direct Load (marginal) or a distributive combine expression
    if isinstance(cons.val_expr, ir.Load):
      orig_tree = visit_term(cons.val_expr, c_idx, cons.val_expr)
    else:
      c_axes_map = {v.uid: i for i, v in enumerate(all_indexes)}
      c_extracted = _extract_equation_combine(cons.fold, cons.val_expr, c_axes_map, elt)
      if c_extracted is None:
        continue
      _, c_op, raw_c_terms = c_extracted
      combine_box[0] = c_op
      if any(t.type is not elt or not is_pure_expr(t) for t in raw_c_terms):
        continue
      raw_c_axes = [_expr_axes(t, c_axes_map) for t in raw_c_terms]
      inv_c = [t for t, ax in zip(raw_c_terms, raw_c_axes, strict=True) if not ax]
      act_c = [t for t, ax in zip(raw_c_terms, raw_c_axes, strict=True) if ax]
      if not act_c:
        continue
      if inv_c:
        non_prod = [
          i
          for i, t in enumerate(act_c)
          if not (isinstance(t, ir.Load) and isinstance(t.buf, ir.Var) and t.buf.uid in producers)
        ]
        target_i = non_prod[0] if non_prod else 0
        for ic in inv_c:
          act_c[target_i] = _apply_combine(c_op, act_c[target_i], ic, elt)
      c_subtrees = [visit_term(t, c_idx, cons.val_expr) for t in act_c]
      orig_tree = _build_left_tree(c_subtrees)

    combine = combine_box[0]
    if not consumed or combine is None:
      continue

    # Defer pure 2D/batched (+, *) matmul-into-matmul chains (e.g. A @ B @ C or DeepSeek MLA
    # Q @ (C_kv @ W_uk)^T -> softmax -> P @ (C_kv @ W_uv)) to `index_network` and Law 3
    # `reassociate` so runtime-cost-guarded MLA absorption composes with Law 1 FlashAttention.
    if (
      active_fold_box[0].op == "add"
      and not active_fold_box[0].combine
      and _combine_sig_tag(combine) == "mul"
      and cross_epilogue_box[0] is None
      and len(factors) >= 3
      and len(cons.out_shape) >= 2
      and len(cons.red_shape) == 1
      and all(len(producers[uid].shape) >= 2 and len(producers[uid].red_shape) == 1 for _, uid in consumed)
    ):
      continue

    epilogue_fn = None
    cross_ep = cross_epilogue_box[0]
    if cross_ep is not None and cons.epilogue_expr is not None:
      ce_t, ce_u = cross_ep
      ep_t, ep_u = cons.epilogue_expr, cons.fold.result.uid

      def epilogue_fn(r, _ct=ce_t, _cu=ce_u, _et=ep_t, _eu=ep_u):
        return subst_expr(_et, {_eu: subst_expr(_ct, {_cu: r})})
    elif cross_ep is not None:
      ce_t, ce_u = cross_ep

      def epilogue_fn(r, _ct=ce_t, _cu=ce_u):
        return subst_expr(_ct, {_cu: r})
    elif cons.epilogue_expr is not None:
      ep_t, ep_u = cons.epilogue_expr, cons.fold.result.uid

      def epilogue_fn(r, _et=ep_t, _eu=ep_u):
        return subst_expr(_et, {_eu: r})

    out_rank = len(cons.out_index)
    unary_names = ("marg_a", "marg_b") if len(factors) == 2 else None
    new_stmts = plan_and_emit_unified(
      fn,
      tuple(all_dims[:out_rank]),
      tuple(all_indexes[:out_rank]),
      tuple(all_dims[out_rank:]),
      tuple(all_indexes[out_rank:]),
      active_fold_box[0],
      combine,
      factors,
      orig_tree,
      cons.out_target,
      cons.loc,
      epilogue=epilogue_fn,
      pre_checks=pre_checks,
      unary_buf_names=unary_names,
    )
    if new_stmts is None:
      continue

    # Splice: replace consumer c_idx with new_stmts and remove all consumed producers + their dead allocs
    fn.body[c_idx : c_idx + 1] = new_stmts
    for p_idx, _ in sorted(consumed, key=lambda x: x[0], reverse=True):
      del fn.body[p_idx]
    for _, buf_uid in consumed:
      _drop_dead_alloc(fn, buf_uid)
    return True
  return False


# ---------------------------------------------------------------------------
# 2. Cross-statement contraction-scan pushdown: cumsum(A @ B, axis=0|1)
# ---------------------------------------------------------------------------


@dataclass
class _MatMul2D:
  stmt_idx: int
  out_buf: ir.Var
  m_dim: ir.Expr
  n_dim: ir.Expr
  k_dim: ir.Expr
  i_var: ir.Var
  j_var: ir.Var
  k_var: ir.Var
  a_expr: ir.Expr  # pure expression depending on (i_var, k_var), independent of j_var
  b_expr: ir.Expr  # pure expression depending on (j_var, k_var), independent of i_var
  elt: ScalarType
  init: ir.Expr
  loc: object


def _match_2d_matmul(stmt_idx: int, s: ir.Stmt, allocated: set[int], facts: IndexFacts) -> _MatMul2D | None:
  """Match ``Y[i, j] = sum_k a_expr(i, k) * b_expr(j, k)`` into a freshly allocated 2D buffer."""
  if not isinstance(s, ir.IndexMap) or s.ordered or len(s.shape) != 2 or s.scope.owned:
    return None
  stores = [t for t in s.body if isinstance(t, ir.Store)]
  reds = [t for t in s.body if isinstance(t, ir.IndexReduce)]
  if len(stores) != 1 or len(reds) != 1:
    return None
  st, red = stores[0], reds[0]
  if not isinstance(st.buf, ir.Var) or st.buf.uid not in allocated or st.atomic:
    return None
  if len(red.shape) != 1 or len(red.folds) != 1 or red.where is not None or red.pre or red.scope.owned:
    return None
  f = red.folds[0]
  if f.op != "add" or f.combine or f.carries or st.value is not f.result:
    return None
  if f.init is None or not isinstance(f.init, ir.Const) or f.init.value != 0:
    return None
  if not facts.same_expr(st.index, row_major_index(s.index, s.shape)):
    return None
  defs = {t.var.uid: t.value for t in [*s.body, *red.body] if isinstance(t, ir.Assign)}
  if any(not is_pure_expr(v) for v in defs.values()):
    return None
  val = _inline_local(f.value, defs)
  if not isinstance(val, ir.Prim) or val.op != "mul" or len(val.args) != 2:
    return None
  lhs, rhs = val.args
  i_var, j_var = s.index
  k_var = red.index[0]
  if not (is_pure_expr(lhs) and is_pure_expr(rhs)):
    return None
  if not _expr_uses_uids(lhs, {j_var.uid}) and not _expr_uses_uids(rhs, {i_var.uid}):
    a_expr, b_expr = lhs, rhs
  elif not _expr_uses_uids(rhs, {j_var.uid}) and not _expr_uses_uids(lhs, {i_var.uid}):
    a_expr, b_expr = rhs, lhs
  else:
    return None
  if _expr_uses_uids(a_expr, {st.buf.uid}) or _expr_uses_uids(b_expr, {st.buf.uid}):
    return None
  return _MatMul2D(
    stmt_idx=stmt_idx,
    out_buf=st.buf,
    m_dim=s.shape[0],
    n_dim=s.shape[1],
    k_dim=red.shape[0],
    i_var=i_var,
    j_var=j_var,
    k_var=k_var,
    a_expr=a_expr,
    b_expr=b_expr,
    elt=f.result.type,
    init=f.init,
    loc=s.loc,
  )


def _make_add_fold(val: ir.Expr, elt: ScalarType, init: ir.Expr) -> tuple[ir.Var, ir.Fold]:
  acc, other, res = ir.Var("acc", elt), ir.Var("x", elt), ir.Var("red", elt)
  return res, ir.Fold(res, val, acc, other, [], ops.prim("add", (acc, other), elt), init, "add", None)


def _allocated_bufs(fn: ir.Function) -> set[int]:
  return {s.var.uid for s in fn.body if isinstance(s, ir.Alloc)}


def _match_2d_buf_cumsum(
  s: ir.Stmt,
  src_buf: ir.Var,
  m_dim: ir.Expr,
  n_dim: ir.Expr,
  facts: IndexFacts,
) -> tuple[str, ir.Var] | None:
  """Match ``out = np.cumsum(Y, axis=0)`` or ``axis=1`` on a 2D buffer ``Y``."""
  if not isinstance(s, ir.IndexMap) or s.ordered or len(s.shape) != 1 or s.scope.owned:
    return None
  scans = [t for t in s.body if isinstance(t, ir.IndexScan)]
  if len(scans) != 1 or len([t for t in s.body if isinstance(t, ir.Store)]) != 0:
    return None
  sc = scans[0]
  f = sc.fold
  if f.op != "add" or f.combine or f.carries or f.init is not None:
    return None
  sc_stores = [t for t in sc.emit if isinstance(t, ir.Store)]
  if len(sc_stores) != 1 or not isinstance(sc_stores[0].buf, ir.Var) or sc_stores[0].value is not f.result:
    return None
  st = sc_stores[0]
  defs = {t.var.uid: t.value for t in [*s.body, *sc.body] if isinstance(t, ir.Assign)}
  fv = _inline_local(f.value, defs)
  if not isinstance(fv, ir.Load) or not isinstance(fv.buf, ir.Var) or fv.buf.uid != src_buf.uid:
    return None
  # axis=0: map over j in N, scan over i in M
  if (
    facts.same_expr(s.shape[0], n_dim)
    and facts.same_expr(sc.n, m_dim)
    and facts.same_expr(fv.index, row_major_index((sc.index, s.index[0]), (m_dim, n_dim)))
    and facts.same_expr(st.index, row_major_index((sc.index, s.index[0]), (m_dim, n_dim)))
  ):
    return ("axis0", st.buf)
  # axis=1: map over i in M, scan over j in N
  if (
    facts.same_expr(s.shape[0], m_dim)
    and facts.same_expr(sc.n, n_dim)
    and facts.same_expr(fv.index, row_major_index((s.index[0], sc.index), (m_dim, n_dim)))
    and facts.same_expr(st.index, row_major_index((s.index[0], sc.index), (m_dim, n_dim)))
  ):
    return ("axis1", st.buf)
  return None


def _push_contraction_scans(fn: ir.Function) -> bool:
  """Rewrite ``Y = A @ B; cumsum(Y, axis=0)`` -> ``cumsum(A, axis=0) @ B`` (and ``axis=1``)."""
  facts = IndexFacts()
  for s in fn.body:
    facts.record_stmt(s)
  allocated = _allocated_bufs(fn)

  for idx, s in enumerate(fn.body):
    mm = _match_2d_matmul(idx, s, allocated, facts)
    if mm is None:
      continue
    for c_idx in range(idx + 1, len(fn.body)):
      matched = _match_2d_buf_cumsum(fn.body[c_idx], mm.out_buf, mm.m_dim, mm.n_dim, facts)
      if matched is None:
        continue
      live_elsewhere = _live_buf_uses(fn, {idx, c_idx})
      if mm.out_buf.uid in live_elsewhere:
        break
      mm_bound = {mm.i_var.uid, mm.j_var.uid, mm.k_var.uid}
      mm_reads = (
        _expr_free_uids(mm.a_expr, mm_bound)
        | _expr_free_uids(mm.b_expr, mm_bound)
        | _expr_free_uids(mm.m_dim, mm_bound)
        | _expr_free_uids(mm.n_dim, mm_bound)
        | _expr_free_uids(mm.k_dim, mm_bound)
        | {mm.out_buf.uid}
      )
      if _stmts_mutate_any(fn, fn.body[idx + 1 : c_idx], mm_reads):
        continue
      kind, out_buf = matched
      elt = mm.elt
      zero = ir.Const(0.0 if elt.kind == "f" else 0, elt)
      new_stmts: list[ir.Stmt] = []

      if kind == "axis0":
        # A_cum[i, k] = cumsum_i(a_expr(i, k))  (M x K)
        # out[i, j] = sum_k A_cum[i, k] * b_expr(j, k)
        a_cum = ir.Var("scan_a", BufType(elt))
        fn.scope.owned.append(a_cum)
        new_stmts.append(ir.Alloc(a_cum, imul(mm.m_dim, mm.k_dim), False))
        s1 = ir.Scope("loop", fn.scope)
        k1, i1 = ir.Var("k", I), ir.Var("i", I)
        a_sub = subst_expr(mm.a_expr, {mm.i_var.uid: i1, mm.k_var.uid: k1})
        acc, other, run = ir.Var("acc", elt), ir.Var("x", elt), ir.Var("run", elt)
        sfold = ir.Fold(run, a_sub, acc, other, [], ops.prim("add", (acc, other), elt), None, "add", None)
        sc_idx = row_major_index((i1, k1), (mm.m_dim, mm.k_dim))
        new_stmts.append(
          ir.IndexMap(
            (mm.k_dim,),
            (k1,),
            [
              ir.IndexScan(
                mm.m_dim, i1, [], sfold, [ir.Store(a_cum, sc_idx, run)], ir.Scope("loop", s1), False, mm.loc
              ),
              ir.ReleaseScope(s1),
            ],
            s1,
            loc=mm.loc,
          )
        )
        s2 = ir.Scope("loop", fn.scope)
        i2, j2, k2 = ir.Var("i", I), ir.Var("j", I), ir.Var("k", I)
        b_sub = subst_expr(mm.b_expr, {mm.j_var.uid: j2, mm.k_var.uid: k2})
        prod = ops.prim("mul", (ir.Load(a_cum, row_major_index((i2, k2), (mm.m_dim, mm.k_dim))), b_sub), elt)
        o_res, o_fold = _make_add_fold(prod, elt, zero)
        new_stmts.append(
          ir.IndexMap(
            (mm.m_dim, mm.n_dim),
            (i2, j2),
            [
              ir.IndexReduce((mm.k_dim,), (k2,), [], [o_fold], ir.Scope("loop", s2), s2, loc=mm.loc),
              ir.Store(out_buf, row_major_index((i2, j2), (mm.m_dim, mm.n_dim)), o_res),
              ir.ReleaseScope(s2),
            ],
            s2,
            loc=mm.loc,
          )
        )
        new_stmts.append(ir.Release(a_cum))
      else:  # kind == "axis1"
        # B_cum[k, j] = cumsum_j(b_expr(j, k))  (K x N)
        # out[i, j] = sum_k a_expr(i, k) * B_cum[k, j]
        b_cum = ir.Var("scan_b", BufType(elt))
        fn.scope.owned.append(b_cum)
        new_stmts.append(ir.Alloc(b_cum, imul(mm.k_dim, mm.n_dim), False))
        s1 = ir.Scope("loop", fn.scope)
        k1, j1 = ir.Var("k", I), ir.Var("j", I)
        b_sub = subst_expr(mm.b_expr, {mm.j_var.uid: j1, mm.k_var.uid: k1})
        acc, other, run = ir.Var("acc", elt), ir.Var("x", elt), ir.Var("run", elt)
        sfold = ir.Fold(run, b_sub, acc, other, [], ops.prim("add", (acc, other), elt), None, "add", None)
        sc_idx = row_major_index((k1, j1), (mm.k_dim, mm.n_dim))
        new_stmts.append(
          ir.IndexMap(
            (mm.k_dim,),
            (k1,),
            [
              ir.IndexScan(
                mm.n_dim, j1, [], sfold, [ir.Store(b_cum, sc_idx, run)], ir.Scope("loop", s1), False, mm.loc
              ),
              ir.ReleaseScope(s1),
            ],
            s1,
            loc=mm.loc,
          )
        )
        s2 = ir.Scope("loop", fn.scope)
        i2, j2, k2 = ir.Var("i", I), ir.Var("j", I), ir.Var("k", I)
        a_sub = subst_expr(mm.a_expr, {mm.i_var.uid: i2, mm.k_var.uid: k2})
        prod = ops.prim("mul", (a_sub, ir.Load(b_cum, row_major_index((k2, j2), (mm.k_dim, mm.n_dim)))), elt)
        o_res, o_fold = _make_add_fold(prod, elt, zero)
        new_stmts.append(
          ir.IndexMap(
            (mm.m_dim, mm.n_dim),
            (i2, j2),
            [
              ir.IndexReduce((mm.k_dim,), (k2,), [], [o_fold], ir.Scope("loop", s2), s2, loc=mm.loc),
              ir.Store(out_buf, row_major_index((i2, j2), (mm.m_dim, mm.n_dim)), o_res),
              ir.ReleaseScope(s2),
            ],
            s2,
            loc=mm.loc,
          )
        )
        new_stmts.append(ir.Release(b_cum))

      fn.body[c_idx : c_idx + 1] = new_stmts
      del fn.body[idx]
      _drop_dead_alloc(fn, mm.out_buf.uid)
      return True
  return False


# ---------------------------------------------------------------------------
# 3. Terminal scan elimination: scan(⊕, x)[-1] -> reduce(⊕, x)
# ---------------------------------------------------------------------------


def _is_last_index(idx_expr: ir.Expr, n_expr: ir.Expr, defs: dict[int, ir.Expr], facts: IndexFacts) -> bool:
  """True if ``idx_expr`` statically evaluates to ``n_expr - 1`` (handling negative-index wrap ``select``)."""
  e = _inline_local(idx_expr, defs)
  while isinstance(e, ir.Cast) and is_lossless_int_cast(e.arg.type, e.type):
    e = e.arg
  # Unwrap negative-index wrapper `select(lt(i, 0), add(i, n), i)`
  if isinstance(e, ir.Prim) and e.op == "select" and len(e.args) == 3:
    cond, t_br, f_br = e.args
    if isinstance(cond, ir.Prim) and cond.op == "lt" and ops.is_const(cond.args[1], 0):
      # Case A: literal `-1` -> `t_br = add(-1, n)` == `n - 1`
      if ops.is_const(cond.args[0], -1) and facts.same_expr(t_br, isub(n_expr, ONE)):
        return True
      # Case B: `i = n - 1` -> `select(lt(n - 1, 0), add(n - 1, n), n - 1)`
      if (
        facts.same_expr(f_br, isub(n_expr, ONE))
        and facts.same_expr(cond.args[0], f_br)
        and facts.same_expr(t_br, iadd(f_br, n_expr))
      ):
        return True
  return facts.same_expr(e, isub(n_expr, ONE))


def _eliminate_terminal_scan(fn: ir.Function) -> bool:
  """Replace ``s = scan(⊕, x); s[-1]`` (when ``s`` has no other uses) with an O(1)-memory ``IndexReduce``."""
  facts = IndexFacts()
  defs: dict[int, ir.Expr] = {}
  for s in fn.body:
    facts.record_stmt(s)
    if isinstance(s, ir.Assign):
      defs[s.var.uid] = s.value
  allocated = _allocated_bufs(fn)

  for idx, s in enumerate(fn.body):
    if not isinstance(s, ir.IndexScan) or s.scope.owned:
      continue
    f = s.fold
    if f.op is None or f.carries:
      continue
    stores = [t for t in s.emit if isinstance(t, ir.Store)]
    if len(stores) != 1 or not isinstance(stores[0].buf, ir.Var) or stores[0].buf.uid not in allocated:
      continue
    st = stores[0]
    if st.value is not f.result or not facts.same_expr(st.index, s.index):
      continue
    buf = st.buf
    # Find single Assign reading Load(buf, n - 1) and ensure buf is dead everywhere else
    reader_idx: int | None = None
    for j in range(idx + 1, len(fn.body)):
      st_j = fn.body[j]
      if isinstance(st_j, ir.Assign) and isinstance(st_j.value, ir.Load):
        if isinstance(st_j.value.buf, ir.Var) and st_j.value.buf.uid == buf.uid:
          if _is_last_index(st_j.value.index, s.n, defs, facts):
            reader_idx = j
            break
    if reader_idx is None:
      continue
    live_elsewhere = _live_buf_uses(fn, {idx, reader_idx})
    if buf.uid in live_elsewhere:
      continue

    # Verify no intervening statement between scan and reader mutates any scan input
    scan_bound = {s.index.uid, f.a.uid, f.b.uid, f.result.uid}
    for sub_s in ir.walk_stmts(s.body + f.combine):
      for dv in ir.stmt_defs(sub_s):
        scan_bound.add(dv.uid)
    scan_reads: set[int] = {buf.uid} | _expr_free_uids(s.n, scan_bound) | _expr_free_uids(f.value, scan_bound)
    if f.init is not None:
      scan_reads |= _expr_free_uids(f.init, scan_bound)
    scan_reads |= _expr_free_uids(f.combined, scan_bound)
    for sub_s in ir.walk_stmts(s.body + f.combine):
      for e in ir.stmt_exprs(sub_s):
        scan_reads |= _expr_free_uids(e, scan_bound)
    if _stmts_mutate_any(fn, fn.body[idx + 1 : reader_idx], scan_reads):
      continue

    read_stmt = fn.body[reader_idx]
    assert isinstance(read_stmt, ir.Assign)
    # Build direct IndexReduce writing into read_stmt.var
    new_fold = ir.Fold(
      read_stmt.var,
      f.value,
      f.a,
      f.b,
      f.combine,
      f.combined,
      f.init,
      f.op,
      ir.ErrorInfo("IndexError", "index out of bounds on empty scan", s.loc) if f.init is None else None,
      [],
    )
    red = ir.IndexReduce((s.n,), (s.index,), s.body, [new_fold], s.scope, fn.scope, s.parallel, s.loc)
    fn.body[reader_idx] = red
    del fn.body[idx]
    _drop_dead_alloc(fn, buf.uid)
    return True
  return False


# ---------------------------------------------------------------------------
# 4. Equal total-reduction deduplication (a = X.sum(0), b = X.sum(1), a.sum() == b.sum())
# ---------------------------------------------------------------------------


def _deduplicate_equal_total_reductions(fn: ir.Function) -> bool:
  """Deduplicate scalar totals of dual marginals over the same 2D buffer."""
  facts = IndexFacts()
  for s in fn.body:
    facts.record_stmt(s)

  # Track 2D buffer layouts: uid -> (m_dim, n_dim, offset_expr, row_stride_expr, col_stride_expr)
  buf_2d_info: dict[int, tuple[ir.Expr, ir.Expr, ir.Expr, ir.Expr, ir.Expr]] = {}
  for p in fn.params:
    if isinstance(p, ir.ArrayParam) and len(p.shape) == 2:
      if p.strides is None:
        buf_2d_info[p.buf.uid] = (p.shape[0], p.shape[1], p.offset, p.shape[1], ONE)
      elif p.stride_axes is not None and len(p.stride_axes) == len(p.strides):
        by_ax = dict(zip(p.stride_axes, p.strides))
        buf_2d_info[p.buf.uid] = (p.shape[0], p.shape[1], p.offset, by_ax.get(0, ONE), by_ax.get(1, ONE))
      elif len(p.strides) == 2:
        buf_2d_info[p.buf.uid] = (p.shape[0], p.shape[1], p.offset, p.strides[0], p.strides[1])
  for s in fn.body:
    if isinstance(s, ir.IndexMap) and not s.ordered and len(s.shape) == 2:
      for sub in s.body:
        if (
          isinstance(sub, ir.Store)
          and isinstance(sub.buf, ir.Var)
          and not sub.atomic
          and facts.same_expr(sub.index, row_major_index(s.index, s.shape))
        ):
          buf_2d_info[sub.buf.uid] = (s.shape[0], s.shape[1], ZERO, s.shape[1], ONE)

  def _idx_2d(info: tuple[ir.Expr, ir.Expr, ir.Expr, ir.Expr, ir.Expr], i_e: ir.Expr, j_e: ir.Expr) -> ir.Expr:
    _, _, off, s0, s1 = info
    return iadd(off, iadd(imul(i_e, s0), imul(j_e, s1)))

  # Track 1D add-marginals: buf_uid -> (stmt_idx, src_buf_uid, m_dim, n_dim, axis_elim)
  marginals: dict[int, tuple[int, int, ir.Expr, ir.Expr, int]] = {}
  for m_idx, s in enumerate(fn.body):
    if not isinstance(s, ir.IndexMap) or s.ordered or len(s.shape) != 1 or s.scope.owned:
      continue
    stores = [t for t in s.body if isinstance(t, ir.Store)]
    reds = [t for t in s.body if isinstance(t, ir.IndexReduce)]
    if len(stores) != 1 or len(reds) != 1:
      continue
    st, red = stores[0], reds[0]
    if not isinstance(st.buf, ir.Var) or st.atomic or len(red.shape) != 1 or len(red.folds) != 1:
      continue
    if red.where is not None or red.pre or red.scope.owned:
      continue
    if not facts.same_expr(st.index, s.index[0]):
      continue
    f = red.folds[0]
    if f.op != "add" or f.combine or f.carries or st.value is not f.result:
      continue
    if not _is_exact_identity(f.init, "add"):
      continue
    defs = {t.var.uid: t.value for t in [*s.body, *red.body] if isinstance(t, ir.Assign)}
    fv = _inline_local(f.value, defs)
    if not isinstance(fv, ir.Load) or not isinstance(fv.buf, ir.Var) or fv.buf.uid not in buf_2d_info:
      continue
    info = buf_2d_info[fv.buf.uid]
    m_d, n_d = info[0], info[1]
    if (
      facts.same_expr(s.shape[0], n_d)
      and facts.same_expr(red.shape[0], m_d)
      and facts.same_expr(fv.index, _idx_2d(info, red.index[0], s.index[0]))
    ):
      marginals[st.buf.uid] = (m_idx, fv.buf.uid, m_d, n_d, 0)
    elif (
      facts.same_expr(s.shape[0], m_d)
      and facts.same_expr(red.shape[0], n_d)
      and facts.same_expr(fv.index, _idx_2d(info, s.index[0], red.index[0]))
    ):
      marginals[st.buf.uid] = (m_idx, fv.buf.uid, m_d, n_d, 1)

  if len(marginals) < 2:
    return False

  # Find top-level 1D sum reductions over these marginals
  # src_2d_buf_uid -> (first_marg_idx, first_total_idx, first_total_var, outer_init_val)
  seen_total: dict[int, tuple[int, int, ir.Var, object]] = {}
  for idx, s in enumerate(fn.body):
    if not isinstance(s, ir.IndexReduce) or len(s.shape) != 1 or len(s.folds) != 1 or s.where is not None or s.pre:
      continue
    f = s.folds[0]
    if f.op != "add" or f.combine or f.carries:
      continue
    if f.init is not None and not isinstance(f.init, ir.Const):
      continue
    outer_init_val = 0 if f.init is None else f.init.value
    defs = {t.var.uid: t.value for t in s.body if isinstance(t, ir.Assign)}
    fv = _inline_local(f.value, defs)
    if not isinstance(fv, ir.Load) or not isinstance(fv.buf, ir.Var) or fv.buf.uid not in marginals:
      continue
    if not facts.same_expr(fv.index, s.index[0]):
      continue
    marg_idx, src_uid, m_d, n_d, ax = marginals[fv.buf.uid]
    if marg_idx >= idx:
      continue
    expected_len = n_d if ax == 0 else m_d
    if not facts.same_expr(s.shape[0], expected_len):
      continue
    # Ensure the marginal buffer wasn't mutated between its creation and this total reduction
    if _stmts_mutate_any(fn, fn.body[marg_idx + 1 : idx], {fv.buf.uid}):
      continue
    prev = seen_total.get(src_uid)
    if prev is not None:
      prev_marg_idx, prev_total_idx, prev_var, prev_init_val = prev
      lo_m, hi_m = min(prev_marg_idx, marg_idx), max(prev_marg_idx, marg_idx)
      if (
        prev_var.type is f.result.type
        and prev_init_val == outer_init_val
        and not _stmts_mutate_any(fn, fn.body[lo_m + 1 : hi_m], {src_uid})
        and not _stmts_mutate_any(fn, fn.body[prev_total_idx + 1 : idx], {prev_var.uid})
      ):
        fn.body[idx] = ir.Assign(f.result, prev_var)
        return True
    seen_total[src_uid] = (marg_idx, idx, f.result, outer_init_val)
  return False


# ---------------------------------------------------------------------------
# 5. Single-pass dual-marginal fusion: a = f(i, j).sum(0), b = f(i, j).sum(1)
# ---------------------------------------------------------------------------


@dataclass
class _Marginal2D:
  stmt_idx: int
  out_buf: ir.Var
  outer_var: ir.Var
  inner_var: ir.Var
  outer_dim: ir.Expr
  inner_dim: ir.Expr
  val_expr: ir.Expr
  op: str
  init: ir.Expr
  elt: ScalarType
  loc: object


def _match_general_marginal(stmt_idx: int, s: ir.Stmt, facts: IndexFacts) -> _Marginal2D | None:
  if not isinstance(s, ir.IndexMap) or s.ordered or len(s.shape) != 1 or s.scope.owned:
    return None
  stores = [t for t in s.body if isinstance(t, ir.Store)]
  reds = [t for t in s.body if isinstance(t, ir.IndexReduce)]
  if len(stores) != 1 or len(reds) != 1:
    return None
  st, red = stores[0], reds[0]
  if not isinstance(st.buf, ir.Var) or st.atomic or len(red.shape) != 1 or len(red.folds) != 1:
    return None
  if red.where is not None or red.pre or red.scope.owned:
    return None
  f = red.folds[0]
  if f.op not in ("add", "max", "min", "mul") or f.combine or f.carries or st.value is not f.result:
    return None
  if f.init is None or not _is_exact_identity(f.init, f.op):
    return None
  if not facts.same_expr(st.index, s.index[0]):
    return None
  defs = {t.var.uid: t.value for t in [*s.body, *red.body] if isinstance(t, ir.Assign)}
  if any(not is_pure_expr(v) for v in defs.values()):
    return None
  val = _inline_local(f.value, defs)
  if not is_pure_expr(val):
    return None
  return _Marginal2D(
    stmt_idx=stmt_idx,
    out_buf=st.buf,
    outer_var=s.index[0],
    inner_var=red.index[0],
    outer_dim=s.shape[0],
    inner_dim=red.shape[0],
    val_expr=val,
    op=f.op,
    init=f.init,
    elt=f.result.type,
    loc=s.loc,
  )


def _fuse_dual_marginals(fn: ir.Function) -> bool:
  """Fuse dual 2D marginals ``a[j] = op_i f(i, j)`` and ``b[i] = op_j f(i, j)`` into one row-major strip pass."""
  facts = IndexFacts()
  for s in fn.body:
    facts.record_stmt(s)

  cands: list[_Marginal2D] = []
  for idx, s in enumerate(fn.body):
    m = _match_general_marginal(idx, s, facts)
    if m is not None:
      cands.append(m)
  if len(cands) < 2:
    return False

  for a_i in range(len(cands)):
    m0 = cands[a_i]
    for b_i in range(a_i + 1, len(cands)):
      m1 = cands[b_i]
      if m0.op != m1.op or m0.elt is not m1.elt or m0.init.value != m1.init.value:
        continue
      # Dual dimensions: m0 has (outer=N, inner=M) and m1 has (outer=M, inner=N)
      if not (facts.same_expr(m0.outer_dim, m1.inner_dim) and facts.same_expr(m0.inner_dim, m1.outer_dim)):
        continue
      # Check m0 and m1 are independent (neither reads the other's output buffer)
      if _expr_uses_uids(m0.val_expr, {m1.out_buf.uid}) or _expr_uses_uids(m1.val_expr, {m0.out_buf.uid}):
        continue
      # Check no statement strictly between m0 and m1 writes to any var read by m1 or reads m0.out_buf
      intervening = fn.body[m0.stmt_idx + 1 : m1.stmt_idx]
      m1_reads = {v.uid for v in ir.walk_expr(m1.val_expr) if isinstance(v, ir.Var)}
      blocked = False
      for mid in intervening:
        if isinstance(mid, (ir.Alloc, ir.Assign, ir.Incref, ir.Comment, ir.Check)):
          if isinstance(mid, ir.Assign) and (mid.var.uid in m1_reads or _expr_uses_uids(mid.value, {m0.out_buf.uid})):
            blocked = True
            break
          continue
        blocked = True
        break
      if blocked:
        continue

      # Verify canonical equivalence: m0.val_expr(i=m0.inner, j=m0.outer) == m1.val_expr(i=m1.outer, j=m1.inner)
      test_i, test_j = ir.Var("ti", I), ir.Var("tj", I)
      e0 = subst_expr(m0.val_expr, {m0.inner_var.uid: test_i, m0.outer_var.uid: test_j})
      e1 = subst_expr(m1.val_expr, {m1.outer_var.uid: test_i, m1.inner_var.uid: test_j})
      if not facts.same_expr(e0, e1):
        continue

      # Decide which is row-major (m_row has unit-stride inner var j; m_col reduces over i)
      # Prefer m1 as row-major if its inner var is not multiplied by a stride
      m_dim = m1.outer_dim  # M (rows)
      n_dim = m1.inner_dim  # N (cols)
      col_out = m0.out_buf  # shape (N,)
      row_out = m1.out_buf  # shape (M,)
      elt = m0.elt
      op = m0.op
      init_c = m0.init
      strip_c = ir.Const(DUAL_MARGINAL_STRIP, I)

      # T_M = (M + B - 1) // B
      nstrips = ir.Var("nstrips", I)
      part_a = ir.Var("dual_part", BufType(elt))
      fn.scope.owned.append(part_a)

      # Non-empty M > 0 path:
      # Pass 1: parallel IndexMap over t in nstrips:
      #   init part_a[t, j] = init_c
      #   for i in [t*B, min(M, t*B + B)):
      #     row_acc = init_c
      #     for j in [0, N):
      #       v = f(i, j)
      #       row_acc = op(row_acc, v)
      #       part_a[t*N + j] = op(part_a[t*N + j], v)
      #     row_out[i] = row_acc
      s1 = ir.Scope("loop", fn.scope)
      t_var = ir.Var("strip", I)
      i0 = ir.Var("i0", I)
      i1 = ir.Var("i1", I)
      base_p = ir.Var("pbase", I)
      j_init = ir.Var("ji", I)
      i_var = ir.Var("di", I)
      j_var = ir.Var("dj", I)
      row_acc = ir.Var("racc", elt)
      val_v = ir.Var("dval", elt)
      f_ij = subst_expr(e1, {test_i.uid: i_var, test_j.uid: j_var})
      p_pos = iadd(base_p, j_var)

      init_loop = ir.ForRange(
        j_init,
        ZERO,
        n_dim,
        ONE,
        [ir.Store(part_a, iadd(base_p, j_init), init_c)],
        ir.Scope("loop", s1),
      )
      j_loop = ir.ForRange(
        j_var,
        ZERO,
        n_dim,
        ONE,
        [
          ir.Assign(val_v, f_ij),
          ir.Assign(row_acc, ops.prim(op, (row_acc, val_v), elt)),
          ir.Store(part_a, p_pos, ops.prim(op, (ir.Load(part_a, p_pos), val_v), elt)),
        ],
        ir.Scope("loop", s1),
      )
      i_loop = ir.ForRange(
        i_var,
        i0,
        i1,
        ONE,
        [ir.Assign(row_acc, init_c), j_loop, ir.Store(row_out, i_var, row_acc)],
        ir.Scope("loop", s1),
      )
      pass1 = ir.IndexMap(
        (nstrips,),
        (t_var,),
        [
          ir.Assign(i0, imul(t_var, strip_c)),
          ir.Assign(i1, imin(m_dim, iadd(i0, strip_c))),
          ir.Assign(base_p, imul(t_var, n_dim)),
          init_loop,
          i_loop,
          ir.ReleaseScope(s1),
        ],
        s1,
        loc=m1.loc,
      )

      # Pass 2: col_out[j] = reduce_t(op, part_a[t*N + j])
      s2 = ir.Scope("loop", fn.scope)
      j2, t2 = ir.Var("j", I), ir.Var("t", I)
      c_acc, c_x, c_res = ir.Var("acc", elt), ir.Var("x", elt), ir.Var("red", elt)
      c_fold = ir.Fold(
        c_res,
        ir.Load(part_a, iadd(imul(t2, n_dim), j2)),
        c_acc,
        c_x,
        [],
        ops.prim(op, (c_acc, c_x), elt),
        init_c,
        op,
        None,
      )
      pass2 = ir.IndexMap(
        (n_dim,),
        (j2,),
        [
          ir.IndexReduce((nstrips,), (t2,), [], [c_fold], ir.Scope("loop", s2), s2, loc=m0.loc),
          ir.Store(col_out, j2, c_res),
          ir.ReleaseScope(s2),
        ],
        s2,
        loc=m0.loc,
      )

      # Empty M == 0 fallback: col_out[j] = init_c
      s_empty = ir.Scope("loop", fn.scope)
      je = ir.Var("je", I)
      empty_fill = ir.IndexMap(
        (n_dim,),
        (je,),
        [ir.Store(col_out, je, init_c), ir.ReleaseScope(s_empty)],
        s_empty,
        loc=m0.loc,
      )

      fused_stmts: list[ir.Stmt] = [
        ir.Assign(nstrips, idiv(isub(iadd(m_dim, strip_c), ONE), strip_c)),
        ir.If(
          cmp("gt", m_dim, ZERO),
          [ir.Alloc(part_a, imul(nstrips, n_dim), False), pass1, pass2, ir.Release(part_a)],
          [empty_fill],
        ),
      ]
      # Replace m1 with fused_stmts and delete m0 (keeping intervening Alloc(row_out) before fused_stmts!)
      fn.body[m1.stmt_idx : m1.stmt_idx + 1] = fused_stmts
      del fn.body[m0.stmt_idx]
      return True
  return False


# ---------------------------------------------------------------------------
# Entry point for pipeline.py
# ---------------------------------------------------------------------------


def rewrite_algebraic_graph(fn: ir.Function, options, ctx=None) -> None:
  """Run cross-statement algebraic rewrites to a fixed point."""
  from .algebraic_graph import RecurrenceExpr, ReduceExpr
  from .analysis_context import snapshot_block

  if not getattr(options, "fusion", True):
    return
  is_gpu = bool(getattr(getattr(options, "target", None), "is_gpu", False))

  def _run_step(step_fn) -> bool:
    snap = snapshot_block(fn.body) if ctx is not None else None
    did_change = step_fn()
    if did_change and ctx is not None and snap is not None:
      ctx.notify_block_diff(snap)
    return did_change

  for _ in range(8):
    changed = False
    g = ctx.algebraic_graph if ctx is not None else None
    has_recur = True if g is None else any(isinstance(n, RecurrenceExpr) for n in g.nodes.values())
    n_reduces = 2 if g is None else sum(1 for n in g.nodes.values() if isinstance(n, ReduceExpr))

    if _run_step(lambda: _push_homomorphisms(fn, options)):
      changed = True
    if _run_step(lambda: _flatten_nested_reduces(fn)):
      changed = True
    if _run_step(lambda: _push_general_contractions(fn, options, ctx=ctx)):
      changed = True
    if has_recur and _run_step(lambda: _push_contraction_scans(fn)):
      changed = True
    if has_recur and _run_step(lambda: _eliminate_terminal_scan(fn)):
      changed = True
    if n_reduces >= 2 and _run_step(lambda: _deduplicate_equal_total_reductions(fn)):
      changed = True
    # Strip-based 2D dual-marginal fusion improves CPU L2 reuse, whereas GPU
    # native reductions already saturate all SMs at full 2D parallelism.
    if not is_gpu and n_reduces >= 2 and _run_step(lambda: _fuse_dual_marginals(fn)):
      changed = True
    if not changed:
      break
