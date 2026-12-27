"""Core algebraic operator graph (``AlgebraicGraph``) lifted from Parakeet's ``Index*`` IR.

Provides a unified, finite, non-recursive representation of numerical programs
aligned 1-to-1 with Parakeet's core index operators:

* :class:`InputNode` — external scalar or tensor parameter leaf
* :class:`CoordNode` — first-class index coordinate (``arange``, ``imap(\\i. i**2)``, masks)
* :class:`MapExpr` — independent functor over rectangular or segmented axes
* :class:`ReduceExpr` — associative contraction / marginal over eliminated axes
* :class:`ScatterExpr` — indexed / grouped contraction into destination buckets
* :class:`ExpandExpr` — 1-to-K ragged domain expansion (``IndexFilter`` is the 0/1 case)
* :class:`RecurrenceExpr` — causal dependence over any acyclic offset cone
  (unifying 1D ``IndexScan``, order-k IIR, and multi-D ``IndexWavefront``)
* :class:`CondExpr` / :class:`LoopExpr` / :class:`OpaqueOp` — structured control
  flow, iterative loops, and explicit semantic boundaries

Cross-statement and cross-output algebraic relations (:class:`SharedInputs`,
:class:`EqualReduction`, :class:`Normalized`, :class:`Separable`) are derived
forward across the DAG so optimization passes and
:func:`parakeet.inspect_algebraic_properties` share a single source of truth.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from ..syntax import ir
from .algebraic_properties import (
  CoupledGroupLaw,
  SemiringLaw,
  analyze_combiner_ir,
  fold_canonical_key,
  folds_equivalent_ir,
  infer_fold_sign_fields,
  infer_reduction_semiring_ir,
)

# ---------------------------------------------------------------------------
# Axes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Extent:
  """Rectangular index axis of symbolic or constant length."""

  size: str


@dataclass(frozen=True)
class SegmentedAxis:
  """Variable-length inner axis bounded by a monotone offset array (RaggedArray / CSR)."""

  parent: str
  offsets: str


Axis = Extent | SegmentedAxis


# ---------------------------------------------------------------------------
# Core AlgExpr nodes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InputNode:
  """External scalar or tensor parameter leaf in an :class:`AlgebraicGraph`."""

  node_id: str
  path: str
  axes: tuple[Axis, ...]
  dtype: str


@dataclass(frozen=True)
class CoordNode:
  """Index-only coordinate reference (zero array inputs, e.g. ``imap(lambda i: i**2, (N,))``)."""

  axis_name: str
  extent: str


@dataclass(frozen=True)
class MapExpr:
  """Independent coordinate-indexed map over rectangular or segmented axes."""

  node_id: str
  axes: tuple[Axis, ...]
  sources: tuple[str, ...]
  uses_coords: bool
  ordered: bool
  dtype: str
  linear_in: tuple[str, ...] = ()
  separable_op: str | None = None


@dataclass(frozen=True)
class ReduceExpr:
  """Associative contraction or marginal reduction over eliminated axes."""

  node_id: str
  elim_axes: tuple[Axis, ...]
  kept_axes: tuple[Axis, ...]
  sources: tuple[str, ...]
  direct_sources: tuple[str, ...]
  op: str | None
  law: CoupledGroupLaw | None
  semiring: SemiringLaw | None
  uses_coords: bool
  has_where: bool
  seeded: bool
  dtype: str
  eliminated_source_axes: tuple[tuple[str, tuple[int, ...]], ...] = ()


@dataclass(frozen=True)
class ScatterExpr:
  """Indexed or grouped accumulation folding source values into destination buckets."""

  node_id: str
  src_axes: tuple[Axis, ...]
  dst_size: str
  target_sources: tuple[str, ...]
  value_sources: tuple[str, ...]
  ops: tuple[str, ...]
  has_where: bool


@dataclass(frozen=True)
class ExpandExpr:
  """1-to-K ragged expansion (``IndexFilter`` is the ``is_filter=True`` 0/1 case)."""

  node_id: str
  src_axis: Axis
  count_sources: tuple[str, ...]
  emit_sources: tuple[str, ...]
  is_filter: bool


@dataclass(frozen=True)
class RecurrenceExpr:
  """Causal dependence over an acyclic offset cone (unifies 1D ``IndexScan`` and multi-D ``IndexWavefront``)."""

  node_id: str
  causal_axes: tuple[Axis, ...]
  kept_axes: tuple[Axis, ...]
  offsets: tuple[tuple[int, ...], ...]
  sources: tuple[str, ...]
  law: CoupledGroupLaw | None
  op: str | None
  has_track_max: bool
  dtype: str


@dataclass(frozen=True)
class CondExpr:
  """Structured conditional branch (``If``) merging ``then_nodes`` and ``else_nodes``."""

  node_id: str
  cond_sources: tuple[str, ...]
  then_nodes: tuple[str, ...]
  else_nodes: tuple[str, ...]


@dataclass(frozen=True)
class LoopExpr:
  """Structured iterative loop (``for`` or ``while``) carrying explicit state dependencies."""

  node_id: str
  kind: str  # "for" | "while"
  state_sources: tuple[str, ...]
  body_nodes: tuple[str, ...]


@dataclass(frozen=True)
class OpaqueOp:
  """Explicit semantic boundary for an operation whose internal algebra is opaque."""

  node_id: str
  name: str
  sources: tuple[str, ...]
  pure: bool


AlgExpr = (
  InputNode
  | CoordNode
  | MapExpr
  | ReduceExpr
  | ScatterExpr
  | ExpandExpr
  | RecurrenceExpr
  | CondExpr
  | LoopExpr
  | OpaqueOp
)
"""Union of all node types that can appear in an :class:`AlgebraicGraph`."""


# ---------------------------------------------------------------------------
# Cross-statement & cross-output AlgebraicRelations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SharedInputs:
  """Two or more nodes sharing common input leaves or intermediate producers."""

  nodes: tuple[str, ...]
  shared_sources: tuple[str, ...]


@dataclass(frozen=True)
class EqualReduction:
  """Two reductions proven equivalent to the same underlying multi-axis reduction."""

  nodes: tuple[str, ...]
  root_source: str
  op: str
  elim_axes: tuple[int, ...]


@dataclass(frozen=True)
class Normalized:
  """Derived tensor whose reduction along ``axis`` under ``op`` equals ``constant``."""

  target: str
  source: str
  op: str
  axis: int
  constant: float


@dataclass(frozen=True)
class Separable:
  """Tensor expression factoring across disjoint axis subsets via ``combine_op``."""

  target: str
  combine_op: str
  factor_sources: tuple[str, ...]


AlgebraicRelation = SharedInputs | EqualReduction | Normalized | Separable
"""Union of cross-statement and cross-output algebraic relations inferred across an :class:`AlgebraicGraph`."""


@dataclass(frozen=True)
class AlgebraicGraph:
  """Core algebraic DAG lifted from an IR function."""

  nodes: dict[str, AlgExpr]
  outputs: tuple[str, ...]
  relations: tuple[AlgebraicRelation, ...] = ()

  def format(self) -> str:
    lines = ["AlgebraicGraph:"]
    for nid, node in self.nodes.items():
      if isinstance(node, InputNode):
        continue
      lines.append(f"  {nid}: {_fmt_node(node)}")
    if self.relations:
      lines.append("  relations:")
      for rel in self.relations:
        lines.append(f"    {_fmt_relation(rel)}")
    return "\n".join(lines)

  def __str__(self) -> str:
    return self.format()


def _fmt_node(node: AlgExpr) -> str:
  if isinstance(node, MapExpr):
    extra = f" coords={node.uses_coords}" if node.uses_coords else ""
    if node.separable_op:
      extra += f" separable={node.separable_op}"
    return f"MapExpr(rank={len(node.axes)}, sources={node.sources}{extra})"
  if isinstance(node, ReduceExpr):
    law_s = node.law.kind if node.law else (node.op or "opaque")
    sr_s = f" semiring=({node.semiring.add_op},{node.semiring.mul_op})" if node.semiring else ""
    c_s = " index_only=True" if (node.uses_coords and not node.sources) else ""
    return (
      f"ReduceExpr(elim={len(node.elim_axes)}, kept={len(node.kept_axes)}, "
      f"law={law_s}, sources={node.sources}{sr_s}{c_s})"
    )
  if isinstance(node, RecurrenceExpr):
    law_s = node.law.kind if node.law else (node.op or "opaque")
    return (
      f"RecurrenceExpr(causal={len(node.causal_axes)}, kept={len(node.kept_axes)}, "
      f"offsets={node.offsets}, law={law_s}, sources={node.sources})"
    )
  if isinstance(node, ScatterExpr):
    return f"ScatterExpr(ops={node.ops}, targets={node.target_sources}, values={node.value_sources})"
  if isinstance(node, ExpandExpr):
    kind = "filter" if node.is_filter else "expand"
    return f"ExpandExpr({kind}, count_sources={node.count_sources}, emit_sources={node.emit_sources})"
  if isinstance(node, CondExpr):
    return f"CondExpr(cond={node.cond_sources})"
  if isinstance(node, LoopExpr):
    return f"LoopExpr({node.kind}, sources={node.state_sources})"
  if isinstance(node, OpaqueOp):
    return f"OpaqueOp({node.name}, pure={node.pure}, sources={node.sources})"
  return repr(node)


def _fmt_relation(rel: AlgebraicRelation) -> str:
  if isinstance(rel, SharedInputs):
    return f"SharedInputs(nodes={rel.nodes}, shared={rel.shared_sources})"
  if isinstance(rel, EqualReduction):
    return f"EqualReduction(nodes={rel.nodes}, root={rel.root_source}, op={rel.op}, elim_axes={rel.elim_axes})"
  if isinstance(rel, Normalized):
    return f"Normalized(target={rel.target}, {rel.op}(axis={rel.axis}) == {rel.constant})"
  if isinstance(rel, Separable):
    return f"Separable(target={rel.target}, op={rel.combine_op}, factors={rel.factor_sources})"
  return repr(rel)


# ---------------------------------------------------------------------------
# IR -> AlgebraicGraph lifter
# ---------------------------------------------------------------------------


def _extent_str(e: ir.Expr) -> str:
  if isinstance(e, ir.Const):
    return str(e.value)
  if isinstance(e, ir.Var):
    return e.name
  return "expr"


def _analyze_fold_law(fold: ir.Fold, body: list[ir.Stmt] | tuple[ir.Stmt, ...] = ()) -> CoupledGroupLaw | None:
  left_vars = [fold.a, *(c.a for c in fold.carries)]
  right_vars = [fold.b, *(c.b for c in fold.carries)]
  outs = [fold.combined, *(c.combined for c in fold.carries)]
  vals = [fold.value, *(c.value for c in fold.carries)]
  inits = [fold.init, *(c.init for c in fold.carries)]
  pos_f, nn_f = infer_fold_sign_fields(vals, body, inits)
  laws = analyze_combiner_ir(fold.combine, left_vars, right_vars, outs, positive_fields=pos_f, nonneg_fields=nn_f)
  return laws[0] if len(laws) == 1 else None


def _is_comm_assoc_fold(fold: ir.Fold, law: CoupledGroupLaw | None) -> bool:
  return law is not None and law.associative and law.commutative


def _folds_match_for_marginal(fold_1: ir.Fold, fold_2: ir.Fold) -> bool:
  if fold_1.result.type is not fold_2.result.type:
    return False
  if fold_1.carries or fold_2.carries:
    if len(fold_1.carries) != len(fold_2.carries):
      return False
    return fold_canonical_key(fold_1) == fold_canonical_key(fold_2)
  equiv, _ = folds_equivalent_ir(fold_1, fold_2, fold_1.result.type)
  return equiv


_MarginalSig = tuple[str, str, tuple[int, ...], ir.Fold]


def _extract_nd_axis_coords(expr: ir.Expr, coord_uids: set[int], rank: int) -> dict[int, set[int]]:
  """Map each axis ``0..rank-1`` of a row-major ``Load`` index to the coordinate uids addressing it.

  Handles both flat strided sums ``(((i_0*s_0) + i_1*s_1) + ... + i_{R-1})`` emitted by
  ``Elaborator.index_expr`` and nested Horner expressions ``((i_0*d_1 + i_1)*d_2 + i_2)``.
  """
  if rank <= 0:
    return {}
  if rank == 1:
    uids = {v.uid for v in ir.walk_expr(expr) if isinstance(v, ir.Var) and v.uid in coord_uids}
    return {0: uids} if uids else {}

  # Collect ordered coordinate groups left-to-right across add/mul nesting
  ordered: list[tuple[set[int], bool]] = []  # (coord_uids_in_term, is_strided)

  def _walk(e: ir.Expr, strided: bool) -> None:
    if isinstance(e, ir.Var):
      if e.uid in coord_uids:
        ordered.append(({e.uid}, strided))
      return
    if isinstance(e, ir.Prim):
      if e.op == "add":
        for a in e.args:
          _walk(a, strided)
        return
      if e.op == "mul":
        # Check for nested Horner form `(inner_sum) * stride`
        lhs, rhs = e.args[0], e.args[1]
        if isinstance(lhs, ir.Prim) and lhs.op == "add":
          _walk(lhs, True)
          _walk(rhs, True)
          return
        if isinstance(rhs, ir.Prim) and rhs.op == "add":
          _walk(rhs, True)
          _walk(lhs, True)
          return
        uids = {v.uid for v in ir.walk_expr(e) if isinstance(v, ir.Var) and v.uid in coord_uids}
        if uids:
          ordered.append((uids, True))
        return
    uids = {v.uid for v in ir.walk_expr(e) if isinstance(v, ir.Var) and v.uid in coord_uids}
    if uids:
      ordered.append((uids, strided))

  _walk(expr, False)
  axis_map: dict[int, set[int]] = defaultdict(set)
  if len(ordered) == rank:
    for ax, (uids, _) in enumerate(ordered):
      axis_map[ax].update(uids)
  elif rank == 2:
    # Partial rank-2 access (e.g. one axis fixed to a constant): strided -> axis 0, unstrided -> axis 1
    for uids, is_strided in ordered:
      axis_map[0 if is_strided else 1].update(uids)
  else:
    # Partial higher-rank access: assign trailing unstrided term to axis rank-1, strided terms left-to-right
    strided_terms = [u for u, s in ordered if s]
    unit_terms = [u for u, s in ordered if not s]
    for ax, uids in enumerate(strided_terms):
      if ax < rank - 1:
        axis_map[ax].update(uids)
    for uids in unit_terms:
      axis_map[rank - 1].update(uids)
  return axis_map


def _detect_eliminated_source_axes(
  red_indices: tuple[ir.Var, ...],
  map_indices: tuple[ir.Var, ...],
  body_stmts: list[ir.Stmt],
  fold_exprs: list[ir.Expr],
  uid_to_direct: dict[int, str],
  param_rank: dict[str, int],
) -> tuple[tuple[str, tuple[int, ...]], ...]:
  """Determine which source-array axes are contracted by ``red_indices`` for arbitrary rank."""
  red_uids = {v.uid for v in red_indices}
  map_uids = {v.uid for v in map_indices}
  all_exprs = list(fold_exprs)
  for s in ir.walk_stmts(body_stmts):
    all_exprs.extend(ir.stmt_exprs(s))

  by_source: dict[str, set[int]] = defaultdict(set)
  for expr in all_exprs:
    for sub in ir.walk_expr(expr):
      if isinstance(sub, ir.Load) and isinstance(sub.buf, ir.Var) and sub.buf.uid in uid_to_direct:
        src_name = uid_to_direct[sub.buf.uid]
        rank = param_rank.get(src_name, 0)
        if rank <= 0:
          continue
        axis_map = _extract_nd_axis_coords(sub.index, red_uids | map_uids, rank)
        for ax, uids in axis_map.items():
          if uids & red_uids:
            by_source[src_name].add(ax)
  return tuple((k, tuple(sorted(v))) for k, v in sorted(by_source.items()) if v)


@dataclass
class _StmtLiftRecord:
  """Cached lifting delta for a single top-level statement in ``fn.body``."""

  stmt_id: int
  stmt: ir.Stmt
  counter_start: int
  counter_end: int
  emitted_nodes: dict[str, AlgExpr]
  uid_to_node: dict[int, str]
  uid_to_inputs: dict[int, set[str]]
  node_rank: dict[str, int]
  marginal_of: dict[str, _MarginalSig]
  local_relations: list[AlgebraicRelation]
  buf_div_norm: list[tuple[str, str, str]]
  buf_exp_sub_lse: list[tuple[str, str, str]]
  sub_stmt_ids: set[int]
  read_uids: set[int]
  def_uids: set[int]


def _stmt_rw_uids(stmt: ir.Stmt) -> tuple[set[int], set[int], set[int]]:
  """Return ``(sub_stmt_ids, read_uids, def_uids)`` across ``stmt``'s subtree."""
  sub_ids: set[int] = set()
  reads: set[int] = set()
  defs: set[int] = set()
  for sub in ir.walk_stmts([stmt]):
    sub_ids.add(id(sub))
    for v in ir.stmt_defs(sub):
      defs.add(v.uid)
    if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
      defs.add(sub.buf.uid)
    elif isinstance(sub, ir.IndexScatter):
      for u in sub.updates:
        if isinstance(u.buf, ir.Var):
          defs.add(u.buf.uid)
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Var):
          reads.add(x.uid)
  return sub_ids, reads, defs


def _lift_top_stmt(
  top_stmt: ir.Stmt,
  *,
  nodes: dict[str, AlgExpr],
  uid_to_node: dict[int, str],
  uid_to_inputs: dict[int, set[str]],
  node_rank: dict[str, int],
  marginal_of: dict[str, _MarginalSig],
  output_paths_by_uid: dict[int, str],
  counter: list[int],
) -> _StmtLiftRecord:
  """Lift a single top-level statement, mutating the running maps and returning its delta record."""
  c_start = counter[0]
  rec_nodes: dict[str, AlgExpr] = {}
  rec_uid_to_node: dict[int, str] = {}
  rec_uid_to_inputs: dict[int, set[str]] = {}
  rec_node_rank: dict[str, int] = {}
  rec_marginal_of: dict[str, _MarginalSig] = {}
  rec_relations: list[AlgebraicRelation] = []
  rec_div_norm: list[tuple[str, str, str]] = []
  rec_exp_sub_lse: list[tuple[str, str, str]] = []

  def set_node(nid: str, expr: AlgExpr) -> None:
    nodes[nid] = expr
    rec_nodes[nid] = expr

  def set_uid_node(uid: int, nid: str) -> None:
    uid_to_node[uid] = nid
    rec_uid_to_node[uid] = nid

  def set_uid_inputs(uid: int, ins: set[str]) -> None:
    uid_to_inputs[uid] = ins
    rec_uid_to_inputs[uid] = ins

  def set_rank(nid: str, r: int) -> None:
    node_rank[nid] = r
    rec_node_rank[nid] = r

  def set_marginal(nid: str, sig: _MarginalSig) -> None:
    marginal_of[nid] = sig
    rec_marginal_of[nid] = sig

  def record_marginal(
    nid: str,
    f: ir.Fold,
    law: CoupledGroupLaw | None,
    elim_src: tuple[tuple[str, tuple[int, ...]], ...],
    has_where: bool,
  ) -> None:
    if has_where or len(elim_src) != 1 or not _is_comm_assoc_fold(f, law):
      return
    assert law is not None
    op_label = law.canonical_op or f.op or "custom"
    src_id, src_axes = elim_src[0]
    if src_id in marginal_of:
      root_id, root_op, root_elim, root_fold = marginal_of[src_id]
      if _folds_match_for_marginal(root_fold, f):
        root_r = node_rank.get(root_id, 0)
        kept_orig = [ax for ax in range(root_r) if ax not in root_elim]
        added = tuple(kept_orig[a] for a in src_axes if a < len(kept_orig))
        set_marginal(nid, (root_id, root_op, tuple(sorted(set(root_elim) | set(added))), root_fold))
        return
    set_marginal(nid, (src_id, op_label, src_axes, f))

  def fresh_id(prefix: str, uid: int | None = None) -> str:
    if uid is not None and uid in output_paths_by_uid:
      return output_paths_by_uid[uid]
    counter[0] += 1
    return f"{prefix}_{counter[0]}"

  def _expr_sources(e: ir.Expr) -> tuple[set[str], set[str]]:
    """Return ``(transitive_inputs, direct_node_ids)`` referenced by ``e``."""
    trans: set[str] = set()
    direct: set[str] = set()
    for v in ir.walk_expr(e):
      if isinstance(v, ir.Var):
        if v.uid in uid_to_inputs:
          trans.update(uid_to_inputs[v.uid])
        if v.uid in uid_to_node:
          direct.add(uid_to_node[v.uid])
    return trans, direct

  def _block_sources(stmts: list[ir.Stmt]) -> tuple[set[str], set[str]]:
    trans: set[str] = set()
    direct: set[str] = set()
    for s in ir.walk_stmts(stmts):
      for e in ir.stmt_exprs(s):
        t, d = _expr_sources(e)
        trans.update(t)
        direct.update(d)
    return trans, direct

  def _uses_coord_arith(exprs: list[ir.Expr], coord_uids: set[int]) -> bool:
    """True when coordinate vars appear outside ``Load.index`` (e.g. ``i ** 2``, ``j <= i``)."""
    for e in exprs:
      if _expr_uses_coord_value(e, coord_uids):
        return True
    return False

  def _expr_uses_coord_value(e: ir.Expr, coord_uids: set[int]) -> bool:
    if isinstance(e, ir.Var):
      return e.uid in coord_uids
    if isinstance(e, ir.Load):
      # Using coords solely to index a buffer is standard array access, not index-only arithmetic
      return False
    if isinstance(e, ir.Cast):
      return _expr_uses_coord_value(e.arg, coord_uids)
    if isinstance(e, ir.Prim):
      return any(_expr_uses_coord_value(a, coord_uids) for a in e.args)
    return False

  def _walk_top(stmts: list[ir.Stmt]) -> list[str]:
    emitted_ids: list[str] = []
    for s in stmts:
      if isinstance(s, ir.Assign):
        if isinstance(s.value, ir.RtCall):
          trans, direct = _expr_sources(s.value)
          nid = fresh_id(f"rt_{s.value.name}", s.var.uid)
          set_node(nid, OpaqueOp(nid, s.value.name, tuple(sorted(trans)), pure=s.value.pure))
          set_uid_node(s.var.uid, nid)
          set_uid_inputs(s.var.uid, trans)
          emitted_ids.append(nid)
        else:
          trans, direct = _expr_sources(s.value)
          set_uid_inputs(s.var.uid, trans)
          if isinstance(s.value, ir.Var) and s.value.uid in uid_to_node:
            set_uid_node(s.var.uid, uid_to_node[s.value.uid])
      elif isinstance(s, ir.IndexReduce):
        # Top-level scalar reduction
        f = s.folds[0]
        trans, direct = _block_sources(s.body)
        for ex in (f.value, *(cy.value for cy in f.carries)):
          t, d = _expr_sources(ex)
          trans.update(t)
          direct.update(d)
        coord_uids = {v.uid for v in s.index}
        body_assigns = [st.value for st in ir.walk_stmts(s.body) if isinstance(st, ir.Assign)]
        uses_coords = _uses_coord_arith([*body_assigns, f.value], coord_uids)
        law = _analyze_fold_law(f, s.body)
        # Check semiring inside reduction using complete pairwise expression
        local_defs = {st.var.uid: st.value for st in s.body if isinstance(st, ir.Assign)}
        sr = infer_reduction_semiring_ir(f, f.value, local_defs, f.result.type, coord_vars=s.index)
        elim_src = _detect_eliminated_source_axes(s.index, (), s.body, [f.value], uid_to_node, node_rank)
        nid = fresh_id("reduce", f.result.uid)
        set_node(
          nid,
          ReduceExpr(
            node_id=nid,
            elim_axes=tuple(Extent(_extent_str(d)) for d in s.shape),
            kept_axes=(),
            sources=tuple(sorted(trans)),
            direct_sources=tuple(sorted(direct)),
            op=f.op,
            law=law,
            semiring=sr,
            uses_coords=uses_coords,
            has_where=s.where is not None,
            seeded=f.init is not None,
            dtype=str(f.result.type),
            eliminated_source_axes=elim_src,
          ),
        )
        set_uid_node(f.result.uid, nid)
        set_uid_inputs(f.result.uid, trans)
        set_rank(nid, 0)
        for cy in f.carries:
          set_uid_node(cy.result.uid, nid)
          set_uid_inputs(cy.result.uid, trans)
        # Track chained marginal provenance: e.g. a.sum() where a = X.sum(axis=0) -> X.sum(axis=(0, 1))!
        record_marginal(nid, f, law, elim_src, s.where is not None)
        emitted_ids.append(nid)

      elif isinstance(s, ir.IndexMap):
        stores = [sub for sub in s.body if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var)]
        reds = [sub for sub in s.body if isinstance(sub, ir.IndexReduce)]
        scans = [sub for sub in s.body if isinstance(sub, ir.IndexScan)]
        trans, direct = _block_sources(s.body)
        # Drop output buffers themselves from sources
        out_uids = {st.buf.uid for st in stores}
        direct = {d for d in direct if d not in {uid_to_node.get(u) for u in out_uids}}
        coord_uids = {v.uid for v in s.index}

        if len(reds) == 1 and len(stores) == 1:
          red = reds[0]
          st = stores[0]
          f = red.folds[0]
          local_defs = {t.var.uid: t.value for t in [*s.body, *red.body] if isinstance(t, ir.Assign)}
          st_val = st.value
          while isinstance(st_val, ir.Var) and st_val.uid in local_defs:
            st_val = local_defs[st_val.uid]
          # Detect fused epilogue over an inner IndexReduce (e.g. `(Q @ K.T) + bias` or `M / M.sum(axis=1)[:, None]`)
          if not (isinstance(st_val, ir.Var) and st_val.uid == f.result.uid):
            law = _analyze_fold_law(f, red.body)
            r_coord_uids = coord_uids | {v.uid for v in red.index}
            body_assigns = [t.value for t in ir.walk_stmts(red.body) if isinstance(t, ir.Assign)]
            red_uses_coords = _uses_coord_arith([*body_assigns, f.value], r_coord_uids)
            sr = infer_reduction_semiring_ir(f, f.value, local_defs, f.result.type, coord_vars=(*s.index, *red.index))
            r_trans, r_direct = _block_sources([*red.body, ir.Assign(f.result, f.value)])
            r_direct = {d for d in r_direct if d not in {uid_to_node.get(u) for u in out_uids}}
            elim_src = _detect_eliminated_source_axes(red.index, s.index, red.body, [f.value], uid_to_node, node_rank)
            red_nid = fresh_id("reduce", f.result.uid)
            set_node(
              red_nid,
              ReduceExpr(
                node_id=red_nid,
                elim_axes=tuple(Extent(_extent_str(d)) for d in red.shape),
                kept_axes=tuple(Extent(_extent_str(d)) for d in s.shape),
                sources=tuple(sorted(r_trans)),
                direct_sources=tuple(sorted(r_direct)),
                op=f.op,
                law=law,
                semiring=sr,
                uses_coords=red_uses_coords,
                has_where=red.where is not None,
                seeded=f.init is not None,
                dtype=str(f.result.type),
                eliminated_source_axes=elim_src,
              ),
            )
            set_uid_node(f.result.uid, red_nid)
            set_uid_inputs(f.result.uid, r_trans)
            set_rank(red_nid, len(s.shape))
            record_marginal(red_nid, f, law, elim_src, red.where is not None)
            emitted_ids.append(red_nid)

            nid = fresh_id("map", st.buf.uid)
            uses_coords = _uses_coord_arith([st_val], coord_uids)
            set_node(
              nid,
              MapExpr(
                node_id=nid,
                axes=tuple(Extent(_extent_str(d)) for d in s.shape),
                sources=tuple(sorted(trans)),
                uses_coords=uses_coords,
                ordered=s.ordered,
                dtype=str(st.buf.type.elt),
              ),
            )
            set_uid_node(st.buf.uid, nid)
            set_uid_inputs(st.buf.uid, trans)
            set_rank(nid, len(s.shape))
            if (
              len(elim_src) == 1
              and f.op == "add"
              and len(elim_src[0][1]) == 1
              and isinstance(st_val, ir.Prim)
              and st_val.op == "div"
              and len(st_val.args) == 2
            ):
              n_arg, d_arg = st_val.args
              while isinstance(n_arg, ir.Var) and n_arg.uid in local_defs:
                n_arg = local_defs[n_arg.uid]
              while isinstance(d_arg, ir.Var) and d_arg.uid in local_defs:
                d_arg = local_defs[d_arg.uid]
              if (
                isinstance(n_arg, ir.Load)
                and isinstance(n_arg.buf, ir.Var)
                and uid_to_node.get(n_arg.buf.uid) == elim_src[0][0]
                and isinstance(d_arg, ir.Var)
                and d_arg.uid == f.result.uid
              ):
                rec_relations.append(Normalized(nid, elim_src[0][0], "add", elim_src[0][1][0], 1.0))
            emitted_ids.append(nid)
            continue
          law = _analyze_fold_law(f, red.body)
          r_coord_uids = coord_uids | {v.uid for v in red.index}
          body_assigns = [t.value for t in ir.walk_stmts(red.body) if isinstance(t, ir.Assign)]
          uses_coords = _uses_coord_arith([*body_assigns, f.value], r_coord_uids)
          sr = infer_reduction_semiring_ir(f, f.value, local_defs, f.result.type, coord_vars=(*s.index, *red.index))
          elim_src = _detect_eliminated_source_axes(red.index, s.index, red.body, [f.value], uid_to_node, node_rank)
          nid = fresh_id("reduce", st.buf.uid)
          set_node(
            nid,
            ReduceExpr(
              node_id=nid,
              elim_axes=tuple(Extent(_extent_str(d)) for d in red.shape),
              kept_axes=tuple(Extent(_extent_str(d)) for d in s.shape),
              sources=tuple(sorted(trans)),
              direct_sources=tuple(sorted(direct)),
              op=f.op,
              law=law,
              semiring=sr,
              uses_coords=uses_coords,
              has_where=red.where is not None,
              seeded=f.init is not None,
              dtype=str(st.buf.type.elt),
              eliminated_source_axes=elim_src,
            ),
          )
          set_uid_node(st.buf.uid, nid)
          set_uid_inputs(st.buf.uid, trans)
          set_rank(nid, len(s.shape))
          record_marginal(nid, f, law, elim_src, red.where is not None)
          emitted_ids.append(nid)

        elif len(scans) == 1 and len(stores) == 0:
          # IndexMap wrapping an IndexScan (e.g. axis-scan like cumsum(X, axis=0))
          sc = scans[0]
          sc_stores = [t for t in sc.emit if isinstance(t, ir.Store) and isinstance(t.buf, ir.Var)]
          law = _analyze_fold_law(sc.fold, sc.body)
          out_uid = sc_stores[0].buf.uid if sc_stores else sc.fold.result.uid
          nid = fresh_id("recurrence", out_uid)
          set_node(
            nid,
            RecurrenceExpr(
              node_id=nid,
              causal_axes=(Extent(_extent_str(sc.n)),),
              kept_axes=tuple(Extent(_extent_str(d)) for d in s.shape),
              offsets=((-1,),),
              sources=tuple(sorted(trans)),
              law=law,
              op=sc.fold.op,
              has_track_max=False,
              dtype=str(sc.fold.result.type),
            ),
          )
          for st in sc_stores:
            set_uid_node(st.buf.uid, nid)
            set_uid_inputs(st.buf.uid, trans)
            set_rank(nid, len(s.shape) + 1)
          emitted_ids.append(nid)

        else:
          # General MapExpr (possibly multi-output, possibly separable or normalizing)
          local_defs = {t.var.uid: t.value for t in s.body if isinstance(t, ir.Assign)}
          for st in stores:
            nid = fresh_id("map", st.buf.uid)
            val = st.value
            while isinstance(val, ir.Var) and val.uid in local_defs:
              val = local_defs[val.uid]
            uses_coords = _uses_coord_arith([val, *(local_defs.values())], coord_uids)
            sep_op, sep_factors = _detect_separable_2d(val, local_defs, s.index, uid_to_node)
            set_node(
              nid,
              MapExpr(
                node_id=nid,
                axes=tuple(Extent(_extent_str(d)) for d in s.shape),
                sources=tuple(sorted(trans)),
                uses_coords=uses_coords,
                ordered=s.ordered,
                dtype=str(st.buf.type.elt),
                separable_op=sep_op,
              ),
            )
            set_uid_node(st.buf.uid, nid)
            set_uid_inputs(st.buf.uid, trans)
            set_rank(nid, len(s.shape))
            if sep_op is not None and len(sep_factors) == 2:
              rec_relations.append(Separable(nid, sep_op, sep_factors))
            # Check normalization pattern: X / b[:, None] or exp(S - lse[:, None])
            _record_normalization_candidate(val, local_defs, uid_to_node, nid, rec_div_norm, rec_exp_sub_lse)
            emitted_ids.append(nid)

      elif isinstance(s, ir.IndexScan):
        trans, _ = _block_sources([*s.body, *s.emit])
        sc_stores = [t for t in s.emit if isinstance(t, ir.Store) and isinstance(t.buf, ir.Var)]
        law = _analyze_fold_law(s.fold, s.body)
        out_uid = sc_stores[0].buf.uid if sc_stores else s.fold.result.uid
        nid = fresh_id("recurrence", out_uid)
        set_node(
          nid,
          RecurrenceExpr(
            node_id=nid,
            causal_axes=(Extent(_extent_str(s.n)),),
            kept_axes=(),
            offsets=((-1,),),
            sources=tuple(sorted(trans)),
            law=law,
            op=s.fold.op,
            has_track_max=False,
            dtype=str(s.fold.result.type),
          ),
        )
        for st in sc_stores:
          set_uid_node(st.buf.uid, nid)
          set_uid_inputs(st.buf.uid, trans)
          set_rank(nid, 1)
        emitted_ids.append(nid)

      elif isinstance(s, ir.IndexWavefront):
        trans, _ = _block_sources(s.body)
        out_uid = s.results[0].uid if s.results else None
        nid = fresh_id("recurrence", out_uid)
        set_node(
          nid,
          RecurrenceExpr(
            node_id=nid,
            causal_axes=tuple(Extent(_extent_str(d)) for d in s.shape),
            kept_axes=(),
            offsets=tuple(s.offsets),
            sources=tuple(sorted(trans)),
            law=None,
            op="wavefront",
            has_track_max=bool(s.track_max),
            dtype=str(s.results[0].type) if s.results else "unknown",
          ),
        )
        for r in s.results:
          set_uid_node(r.uid, nid)
          set_uid_inputs(r.uid, trans)
        emitted_ids.append(nid)

      elif isinstance(s, ir.IndexScatter):
        trans, _ = _block_sources(s.body)
        t_src, _ = _expr_sources(s.target)
        t_src = set(t_src)
        v_src = set(trans)
        for u in s.updates:
          ut, _ = _expr_sources(u.value)
          v_src.update(ut)
          if u.target is not None:
            utt, _ = _expr_sources(u.target)
            t_src.update(utt)
        out_uid = s.updates[0].buf.uid if s.updates and isinstance(s.updates[0].buf, ir.Var) else None
        nid = fresh_id("scatter", out_uid)
        set_node(
          nid,
          ScatterExpr(
            node_id=nid,
            src_axes=tuple(Extent(_extent_str(d)) for d in s.shape),
            dst_size=_extent_str(s.dest_size),
            target_sources=tuple(sorted(t_src)),
            value_sources=tuple(sorted(v_src)),
            ops=tuple(u.op for u in s.updates),
            has_where=s.where is not None,
          ),
        )
        for u in s.updates:
          if isinstance(u.buf, ir.Var):
            set_uid_node(u.buf.uid, nid)
            set_uid_inputs(u.buf.uid, v_src | t_src)
        emitted_ids.append(nid)

      elif isinstance(s, ir.IndexFilter):
        trans, _ = _block_sources(s.body)
        kt, _ = _expr_sources(s.keep)
        trans.update(kt)
        nid = fresh_id("expand", s.out.uid)
        set_node(
          nid,
          ExpandExpr(
            node_id=nid,
            src_axis=Extent(_extent_str(s.n)),
            count_sources=tuple(sorted(kt)),
            emit_sources=tuple(sorted(trans)),
            is_filter=True,
          ),
        )
        set_uid_node(s.out.uid, nid)
        set_uid_inputs(s.out.uid, trans)
        set_rank(nid, 1)
        emitted_ids.append(nid)

      elif isinstance(s, ir.IndexExpand):
        ct, _ = _block_sources(s.count_body)
        et, _ = _block_sources(s.emit_body)
        out_uid = s.values[0][0].uid if s.values else s.offsets.uid
        nid = fresh_id("expand", out_uid)
        set_node(
          nid,
          ExpandExpr(
            node_id=nid,
            src_axis=Extent(_extent_str(s.n)),
            count_sources=tuple(sorted(ct)),
            emit_sources=tuple(sorted(et)),
            is_filter=False,
          ),
        )
        for buf, _ in s.values:
          set_uid_node(buf.uid, nid)
          set_uid_inputs(buf.uid, ct | et)
        set_uid_node(s.offsets.uid, nid)
        set_uid_inputs(s.offsets.uid, ct)
        emitted_ids.append(nid)

      elif isinstance(s, ir.CallSub):
        trans = set()
        for a in s.args:
          at, _ = _expr_sources(a)
          trans.update(at)
        out_uid = s.outs[0].uid if s.outs else None
        nid = fresh_id(f"sub_{s.sub_idx}", out_uid)
        set_node(
          nid,
          OpaqueOp(
            node_id=nid,
            name=f"sub_{s.sub_idx}",
            sources=tuple(sorted(trans)),
            pure=True,
          ),
        )
        for v in s.outs:
          set_uid_node(v.uid, nid)
          set_uid_inputs(v.uid, trans)
        emitted_ids.append(nid)

      elif isinstance(s, ir.If):
        ct, _ = _expr_sources(s.cond)
        t_ids = _walk_top(s.then)
        e_ids = _walk_top(s.orelse)
        if t_ids or e_ids:
          nid = fresh_id("cond")
          set_node(nid, CondExpr(nid, tuple(sorted(ct)), tuple(t_ids), tuple(e_ids)))
          emitted_ids.append(nid)

      elif isinstance(s, (ir.ForRange, ir.While)):
        trans, _ = _block_sources(s.body)
        b_ids = _walk_top(s.body)
        nid = fresh_id("loop")
        set_node(
          nid, LoopExpr(nid, "for" if isinstance(s, ir.ForRange) else "while", tuple(sorted(trans)), tuple(b_ids))
        )
        emitted_ids.append(nid)

    return emitted_ids

  _walk_top([top_stmt])
  sub_ids, reads, defs = _stmt_rw_uids(top_stmt)
  return _StmtLiftRecord(
    stmt_id=id(top_stmt),
    stmt=top_stmt,
    counter_start=c_start,
    counter_end=counter[0],
    emitted_nodes=rec_nodes,
    uid_to_node=rec_uid_to_node,
    uid_to_inputs=rec_uid_to_inputs,
    node_rank=rec_node_rank,
    marginal_of=rec_marginal_of,
    local_relations=rec_relations,
    buf_div_norm=rec_div_norm,
    buf_exp_sub_lse=rec_exp_sub_lse,
    sub_stmt_ids=sub_ids,
    read_uids=reads,
    def_uids=defs,
  )


class AlgebraicGraphState:
  """Incrementally patchable lifting state backing :class:`AlgebraicGraph`.

  Maintains per-statement lifting records so expression/bounds edits in one
  connected component only re-lift that component's statements while preserving
  clean components' :class:`AlgExpr` nodes untouched.
  """

  def __init__(
    self,
    fn: ir.Function,
    input_leaves: list[tuple[str, Any, int]],
    output_paths_by_uid: dict[int, str],
  ) -> None:
    self.fn = fn
    self.input_leaves = input_leaves
    self.output_paths_by_uid = output_paths_by_uid
    self.input_nodes: dict[str, AlgExpr] = {}
    self.input_uid_to_node: dict[int, str] = {}
    self.input_uid_to_inputs: dict[int, set[str]] = {}
    self.input_node_rank: dict[str, int] = {}
    for path, p, _ in input_leaves:
      if isinstance(p, ir.ArrayParam):
        axes = tuple(Extent(_extent_str(d)) for d in p.shape)
        self.input_nodes[path] = InputNode(path, path, axes, str(p.buf.type.elt))
        self.input_uid_to_node[p.buf.uid] = path
        self.input_uid_to_inputs[p.buf.uid] = {path}
        self.input_node_rank[path] = len(p.shape)
        for d in p.shape:
          self.input_uid_to_inputs[d.uid] = {path}
      elif isinstance(p, ir.Var):
        self.input_nodes[path] = InputNode(path, path, (), str(p.type))
        self.input_uid_to_node[p.uid] = path
        self.input_uid_to_inputs[p.uid] = {path}
        self.input_node_rank[path] = 0
    self.records: list[_StmtLiftRecord] = []
    self.sub_stmt_to_top: dict[int, int] = {}
    self.node_to_top_stmt: dict[str, int] = {}
    self._uid_to_node: dict[int, str] = {}
    self._nodes: dict[str, AlgExpr] = {}
    self._marginal_of: dict[str, _MarginalSig] = {}

  @classmethod
  def build(
    cls,
    fn: ir.Function,
    input_leaves: list[tuple[str, Any, int]],
    output_paths_by_uid: dict[int, str],
  ) -> AlgebraicGraphState:
    state = cls(fn, input_leaves, output_paths_by_uid)
    nodes = dict(state.input_nodes)
    uid_to_node = dict(state.input_uid_to_node)
    uid_to_inputs = {k: set(v) for k, v in state.input_uid_to_inputs.items()}
    node_rank = dict(state.input_node_rank)
    marginal_of: dict[str, _MarginalSig] = {}
    counter = [0]
    for s in fn.body:
      rec = _lift_top_stmt(
        s,
        nodes=nodes,
        uid_to_node=uid_to_node,
        uid_to_inputs=uid_to_inputs,
        node_rank=node_rank,
        marginal_of=marginal_of,
        output_paths_by_uid=output_paths_by_uid,
        counter=counter,
      )
      state.records.append(rec)
    state._nodes = nodes
    state._uid_to_node = uid_to_node
    state._marginal_of = marginal_of
    state._rebuild_stmt_indexes()
    return state

  def _rebuild_stmt_indexes(self) -> None:
    sub_map: dict[int, int] = {}
    node_map: dict[str, int] = {}
    for rec in self.records:
      for sid in rec.sub_stmt_ids:
        sub_map[sid] = rec.stmt_id
      for nid in rec.emitted_nodes:
        node_map[nid] = rec.stmt_id
    self.sub_stmt_to_top = sub_map
    self.node_to_top_stmt = node_map

  def relift_stmts(self, dirty_top_stmt_ids: set[int]) -> tuple[bool, int]:
    """Incrementally re-lift only the statements in ``dirty_top_stmt_ids`` (plus
    any downstream top-level statements reading values they define).

    Returns ``(ok, num_relifted)``. Returns ``(False, 0)`` if the top-level
    statement sequence changed or a statement's fresh-ID counter span shifted
    (signaling the caller to perform a full rebuild).
    """
    body = self.fn.body
    if len(self.records) != len(body) or any(rec.stmt_id != id(s) for rec, s in zip(self.records, body)):
      return False, 0

    # Expand dirty set forward along top-level dataflow edges only (never across disconnected components)
    expanded_dirty = set(dirty_top_stmt_ids)
    dirty_def_uids: set[int] = set()
    for rec in self.records:
      if rec.stmt_id in expanded_dirty:
        dirty_def_uids.update(rec.def_uids)
        # Also include any newly-defined uids if the statement was mutated
        _, _, cur_defs = _stmt_rw_uids(rec.stmt)
        dirty_def_uids.update(cur_defs)
      elif rec.read_uids & dirty_def_uids:
        expanded_dirty.add(rec.stmt_id)
        dirty_def_uids.update(rec.def_uids)

    nodes = dict(self.input_nodes)
    uid_to_node = dict(self.input_uid_to_node)
    uid_to_inputs = {k: set(v) for k, v in self.input_uid_to_inputs.items()}
    node_rank = dict(self.input_node_rank)
    marginal_of: dict[str, _MarginalSig] = {}
    new_records: list[_StmtLiftRecord] = []
    relifted = 0

    for rec in self.records:
      if rec.stmt_id not in expanded_dirty:
        # Clean statement: reuse cached AlgExpr nodes and metadata untouched!
        nodes.update(rec.emitted_nodes)
        uid_to_node.update(rec.uid_to_node)
        for u, ins in rec.uid_to_inputs.items():
          uid_to_inputs[u] = set(ins)
        node_rank.update(rec.node_rank)
        marginal_of.update(rec.marginal_of)
        new_records.append(rec)
      else:
        c = [rec.counter_start]
        updated = _lift_top_stmt(
          rec.stmt,
          nodes=nodes,
          uid_to_node=uid_to_node,
          uid_to_inputs=uid_to_inputs,
          node_rank=node_rank,
          marginal_of=marginal_of,
          output_paths_by_uid=self.output_paths_by_uid,
          counter=c,
        )
        if updated.counter_end != rec.counter_end:
          return False, 0
        new_records.append(updated)
        relifted += 1

    self.records = new_records
    self._nodes = nodes
    self._uid_to_node = uid_to_node
    self._marginal_of = marginal_of
    self._rebuild_stmt_indexes()
    return True, relifted

  def to_graph(self) -> AlgebraicGraph:
    """Assemble the canonical :class:`AlgebraicGraph` from current lifting records."""
    nodes = self._nodes
    uid_to_node = self._uid_to_node
    marginal_of = self._marginal_of
    relations: list[AlgebraicRelation] = []
    buf_div_norm: list[tuple[str, str, str]] = []
    buf_exp_sub_lse: list[tuple[str, str, str]] = []
    for rec in self.records:
      if rec.local_relations:
        relations.extend(rec.local_relations)
      if rec.buf_div_norm:
        buf_div_norm.extend(rec.buf_div_norm)
      if rec.buf_exp_sub_lse:
        buf_exp_sub_lse.extend(rec.buf_exp_sub_lse)

    # Resolve output node IDs
    out_ids: list[str] = []
    for r in self.fn.results:
      uid = (
        r.buf.uid
        if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var)
        else (r.uid if isinstance(r, ir.Var) else -1)
      )
      if uid in uid_to_node:
        out_ids.append(uid_to_node[uid])

    # Derive cross-node AlgebraicRelations
    # 1. SharedInputs among ReduceExpr / RecurrenceExpr / ScatterExpr compute nodes
    compute_nodes = [
      (nid, n)
      for nid, n in nodes.items()
      if isinstance(n, (ReduceExpr, RecurrenceExpr, ScatterExpr)) and getattr(n, "sources", ())
    ]
    if len(compute_nodes) >= 2:
      for i in range(len(compute_nodes)):
        ni, node_i = compute_nodes[i]
        si = set(node_i.sources)
        for j in range(i + 1, len(compute_nodes)):
          nj, node_j = compute_nodes[j]
          shared = sorted(si & set(node_j.sources))
          if shared:
            relations.append(SharedInputs((ni, nj), tuple(shared)))

    # 2. EqualReduction (e.g. a = X.sum(0), b = X.sum(1), a.sum() == b.sum() == X.sum((0, 1)))
    # Partition by (root_id, elim_axes) and equate only proven-equivalent commutative monoids.
    by_root_elim: dict[tuple[str, tuple[int, ...]], list[tuple[str, str, ir.Fold]]] = defaultdict(list)
    for nid, (root_id, op, elim, fold) in marginal_of.items():
      by_root_elim[(root_id, elim)].append((nid, op, fold))
    for (root_id, elim), entries in by_root_elim.items():
      if len(entries) < 2:
        continue
      classes: list[tuple[str, ir.Fold, list[str]]] = []
      for nid, op, fold in entries:
        matched = False
        for _rep_op, rep_fold, group in classes:
          if _folds_match_for_marginal(rep_fold, fold):
            group.append(nid)
            matched = True
            break
        if not matched:
          classes.append((op, fold, [nid]))
      for rep_op, _, nids in classes:
        if len(nids) >= 2:
          relations.append(EqualReduction(tuple(nids), root_id, rep_op, elim))

    # 3. Normalized invariants: P = X / b[:, None] (where b = X.sum(axis)) or exp(S - lse[:, None])
    for out_n, numer_n, denom_n in buf_div_norm:
      if denom_n in marginal_of:
        root_id, op, elim, _fold = marginal_of[denom_n]
        if root_id == numer_n and op == "add" and len(elim) == 1:
          relations.append(Normalized(out_n, numer_n, "add", elim[0], 1.0))
    for out_n, scores_n, lse_n in buf_exp_sub_lse:
      if lse_n in marginal_of:
        root_id, op, elim, _fold = marginal_of[lse_n]
        lse_node = nodes.get(lse_n)
        is_lse = (
          isinstance(lse_node, ReduceExpr) and lse_node.law is not None and lse_node.law.canonical_op == "logaddexp"
        )
        if root_id == scores_n and is_lse and len(elim) == 1:
          relations.append(Normalized(out_n, scores_n, "add", elim[0], 1.0))

    return AlgebraicGraph(nodes=dict(nodes), outputs=tuple(out_ids), relations=tuple(relations))


def lift_algebraic_graph(
  fn: ir.Function,
  input_leaves: list[tuple[str, Any, int]],
  output_paths_by_uid: dict[int, str],
) -> AlgebraicGraph:
  """Lift an elaborated ``ir.Function`` into its canonical :class:`AlgebraicGraph`."""
  return AlgebraicGraphState.build(fn, input_leaves, output_paths_by_uid).to_graph()


def _detect_separable_2d(
  val: ir.Expr,
  defs: dict[int, ir.Expr],
  map_indices: tuple[ir.Var, ...],
  uid_to_node: dict[int, str],
) -> tuple[str | None, tuple[str, ...]]:
  """Detect 2D separable outer product/sum ``u[i] * v[j]`` or ``u[i] + v[j]``."""
  if len(map_indices) != 2 or not isinstance(val, ir.Prim) or val.op not in ("mul", "add") or len(val.args) != 2:
    return None, ()

  def resolve(e: ir.Expr) -> ir.Expr:
    seen: set[int] = set()
    while isinstance(e, ir.Var) and e.uid in defs and e.uid not in seen:
      seen.add(e.uid)
      e = defs[e.uid]
    return e

  a, b = resolve(val.args[0]), resolve(val.args[1])
  if not (isinstance(a, ir.Load) and isinstance(b, ir.Load)):
    return None, ()
  if not (isinstance(a.buf, ir.Var) and isinstance(b.buf, ir.Var)):
    return None, ()
  if a.buf.uid not in uid_to_node or b.buf.uid not in uid_to_node:
    return None, ()
  i0, i1 = map_indices[0].uid, map_indices[1].uid
  a_coords = {v.uid for v in ir.walk_expr(a.index) if isinstance(v, ir.Var) and v.uid in (i0, i1)}
  b_coords = {v.uid for v in ir.walk_expr(b.index) if isinstance(v, ir.Var) and v.uid in (i0, i1)}
  if len(a_coords) == 1 and len(b_coords) == 1 and a_coords != b_coords:
    return val.op, (uid_to_node[a.buf.uid], uid_to_node[b.buf.uid])
  return None, ()


def _record_normalization_candidate(
  val: ir.Expr,
  defs: dict[int, ir.Expr],
  uid_to_node: dict[int, str],
  out_nid: str,
  div_out: list[tuple[str, str, str]],
  exp_out: list[tuple[str, str, str]],
) -> None:
  def resolve(e: ir.Expr) -> ir.Expr:
    seen: set[int] = set()
    while isinstance(e, ir.Var) and e.uid in defs and e.uid not in seen:
      seen.add(e.uid)
      e = defs[e.uid]
    return e

  v = resolve(val)
  if isinstance(v, ir.Prim) and v.op == "div" and len(v.args) == 2:
    num, den = resolve(v.args[0]), resolve(v.args[1])
    if (
      isinstance(num, ir.Load)
      and isinstance(den, ir.Load)
      and isinstance(num.buf, ir.Var)
      and isinstance(den.buf, ir.Var)
      and num.buf.uid in uid_to_node
      and den.buf.uid in uid_to_node
    ):
      div_out.append((out_nid, uid_to_node[num.buf.uid], uid_to_node[den.buf.uid]))
  elif isinstance(v, ir.Prim) and v.op == "exp" and len(v.args) == 1:
    inner = resolve(v.args[0])
    if isinstance(inner, ir.Prim) and inner.op == "sub" and len(inner.args) == 2:
      lhs, rhs = resolve(inner.args[0]), resolve(inner.args[1])
      if (
        isinstance(lhs, ir.Load)
        and isinstance(rhs, ir.Load)
        and isinstance(lhs.buf, ir.Var)
        and isinstance(rhs.buf, ir.Var)
        and lhs.buf.uid in uid_to_node
        and rhs.buf.uid in uid_to_node
      ):
        exp_out.append((out_nid, uid_to_node[lhs.buf.uid], uid_to_node[rhs.buf.uid]))
