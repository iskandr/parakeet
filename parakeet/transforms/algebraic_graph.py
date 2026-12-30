"""Core data-parallel operator graph (``AlgebraicGraph``) lifted from Parakeet's ``Index*`` IR.

Provides a unified, finite, hierarchical representation of numerical programs
aligned 1-to-1 with Parakeet's core index operators:

* :class:`InputNode` — external scalar or tensor parameter leaf
* :class:`CoordNode` — first-class index coordinate (``arange``, ``imap(\\i. i**2)``, masks)
* :class:`MapExpr` — independent functor over rectangular or segmented axes
* :class:`ReduceExpr` — associative contraction / marginal over eliminated axes
* :class:`ScatterExpr` — indexed / grouped contraction into destination buckets
* :class:`ExpandExpr` — 1-to-K ragged domain expansion (``IndexFilter`` is the 0/1 case)
* :class:`RecurrenceExpr` — causal dependence over any acyclic offset cone
  (unifying 1D ``IndexScan``, order-k IIR, and multi-D ``IndexWavefront``)
* :class:`CallNode` — hierarchical subfunction call (``CallSub``) with
  :class:`BoundaryProfile` and sound boundary-peeling classification
* :class:`CondExpr` / :class:`LoopExpr` / :class:`OpaqueOp` — structured control
  flow, iterative loops, and explicit semantic boundaries

Cross-statement and cross-output relations (:class:`SharedInputs`,
:class:`EqualReduction`, :class:`Normalized`, :class:`Separable`) are
maintained incrementally in ``O(deg)`` on :class:`AlgebraicGraphState` so
optimization passes and :func:`parakeet.inspect_algebraic_properties` share a
single source of truth.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from ..syntax import ir
from .algebraic_properties import (
  AlgebraicSignature,
  CoupledGroupLaw,
  SemiringLaw,
  _probe_unary_homomorphisms,
  analyze_combiner_ir,
  analyze_function_algebraic_signature,
  fold_canonical_key,
  folds_equivalent_ir,
  infer_fold_sign_fields,
  infer_reduction_semiring_ir,
)
from .live_fields import analyze_live_fields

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


@dataclass(frozen=True)
class StreamedAxis:
  """Unbounded outer axis delivered in variable-length chunks ``n_c`` until EOF (#765)."""

  chunk_extent: str = "n_c"
  rewindable: bool = True
  name: str = "stream"


Axis = Extent | SegmentedAxis | StreamedAxis


# ---------------------------------------------------------------------------
# Hierarchical boundary profile & action classification
# ---------------------------------------------------------------------------


class BoundaryAction(StrEnum):
  """Sound optimization action classified at a :class:`CallNode` boundary."""

  INERT = "inert"
  PEEL_ENTRY = "peel_entry"
  PEEL_EXIT = "peel_exit"
  INLINE_CANCEL = "inline_cancel"


@dataclass(frozen=True)
class FrontierPort:
  """Boundary descriptor for one formal parameter (entry) or return value (exit) of a subfunction."""

  index: int
  name: str
  direction: str  # "entry" | "exit"
  role: str  # "map" | "reduce" | "contraction" | "normalized" | "separable" | "scatter" | "recurrence" | "expand" | "mutated" | "call" | "passthrough" | "unused" | "opaque"
  node_ids: tuple[str, ...] = ()
  node_kinds: tuple[str, ...] = ()
  pure: bool = True
  fusible: bool = False
  single_use: bool = False
  peelable: bool = False
  mutated: bool = False
  is_normalized: bool = False
  is_separable: bool = False
  has_semiring: bool = False
  combiner_laws: tuple[CoupledGroupLaw, ...] = ()
  semiring_laws: tuple[SemiringLaw, ...] = ()
  homomorphisms: tuple[tuple[str, str], ...] = ()
  live: bool = True
  live_fields: frozenset[int | str] = frozenset()


@dataclass(frozen=True)
class BoundaryProfile:
  """Inter-procedural boundary summary for a reusable subfunction subgraph ``G_S``."""

  entry_frontier: tuple[FrontierPort, ...]
  exit_frontier: tuple[FrontierPort, ...]
  algebraic_signature: AlgebraicSignature
  live_fields: dict[int, frozenset[int | str]]
  name: str = ""

  @property
  def live_param_indices(self) -> frozenset[int]:
    return frozenset(idx for idx, fields in self.live_fields.items() if fields)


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
  direct_sources: tuple[str, ...] = ()
  homomorphisms: tuple[tuple[str, str], ...] = ()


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
  direct_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExpandExpr:
  """1-to-K ragged expansion (``IndexFilter`` is the ``is_filter=True`` 0/1 case)."""

  node_id: str
  src_axis: Axis
  count_sources: tuple[str, ...]
  emit_sources: tuple[str, ...]
  is_filter: bool
  direct_sources: tuple[str, ...] = ()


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
  direct_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class CallNode:
  """Hierarchical subfunction call (``CallSub``) exposing its :class:`BoundaryProfile`."""

  node_id: str
  sub_idx: int
  name: str
  sources: tuple[str, ...]
  direct_sources: tuple[str, ...] = ()
  arg_sources: tuple[tuple[str, ...], ...] = ()
  direct_arg_nodes: tuple[str | None, ...] = ()
  out_count: int = 0
  pure: bool = True
  profile: BoundaryProfile | None = None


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
  | CallNode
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
  """Core data-parallel DAG lifted from an IR function."""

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
  if isinstance(node, CallNode):
    return f"CallNode({node.name}, sub_idx={node.sub_idx}, pure={node.pure}, sources={node.sources})"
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
# Unary map homomorphism probing (cached by alpha-canonical expression shape)
# ---------------------------------------------------------------------------

_UNARY_HOM_CACHE: dict[object, tuple[tuple[str, str], ...]] = {}


def _canonical_unary_expr_key(expr: ir.Expr, x_uid: int) -> object | None:
  if isinstance(expr, ir.Var):
    return ("x", expr.type.strong.name) if expr.uid == x_uid else None
  if isinstance(expr, ir.Const):
    v = expr.value
    if isinstance(v, float) and v == 0.0:
      import math

      v = "neg0" if math.copysign(1.0, v) < 0 else "pos0"
    return ("c", expr.type.strong.name, type(v).__name__, v)
  if isinstance(expr, ir.Cast):
    inner = _canonical_unary_expr_key(expr.arg, x_uid)
    return None if inner is None else ("cast", expr.type.strong.name, inner)
  if isinstance(expr, ir.Prim):
    args = tuple(_canonical_unary_expr_key(a, x_uid) for a in expr.args)
    if any(a is None for a in args):
      return None
    return ("p", expr.op, expr.type.strong.name, args)
  return None


def _inline_unary_load_expr(
  val: ir.Expr,
  local_defs: dict[int, ir.Expr],
) -> tuple[ir.Expr, ir.Var] | None:
  """If ``val`` is a pure unary scalar expression over a single ``Load`` (with optional scalar constants),
  return ``(expr_in_x, x_var)``; otherwise ``None``."""
  loads: list[ir.Load] = []
  x_var_holder: list[ir.Var] = []
  seen_uids: set[int] = set()

  def _walk(e: ir.Expr) -> ir.Expr | None:
    if isinstance(e, ir.Var):
      if e.uid in local_defs and e.uid not in seen_uids:
        seen_uids.add(e.uid)
        res = _walk(local_defs[e.uid])
        seen_uids.discard(e.uid)
        return res
      return None
    if isinstance(e, ir.Const):
      return e
    if isinstance(e, ir.Load):
      if not loads:
        loads.append(e)
        xv = ir.Var("hx", e.type.strong)
        x_var_holder.append(xv)
        return xv
      # Allow repeated loads of the exact same buffer and index (e.g. x * x)
      first = loads[0]
      if (
        isinstance(e.buf, ir.Var)
        and isinstance(first.buf, ir.Var)
        and e.buf.uid == first.buf.uid
        and ir.same(e.index, first.index)
      ):
        return x_var_holder[0]
      return None
    if isinstance(e, ir.Cast):
      inner = _walk(e.arg)
      return None if inner is None else ir.Cast(inner, e.type)
    if isinstance(e, ir.Prim):
      args = []
      for a in e.args:
        na = _walk(a)
        if na is None:
          return None
        args.append(na)
      return ir.Prim(e.op, tuple(args), e.type)
    return None

  out_expr = _walk(val)
  if out_expr is None or not x_var_holder:
    return None
  return out_expr, x_var_holder[0]


def _probe_unary_expr_homomorphisms(expr_in_x: ir.Expr, x_var: ir.Var) -> tuple[tuple[str, str], ...]:
  if isinstance(expr_in_x, ir.Var) and expr_in_x.uid == x_var.uid:
    return ()
  key = _canonical_unary_expr_key(expr_in_x, x_var.uid)
  if key is not None and key in _UNARY_HOM_CACHE:
    return _UNARY_HOM_CACHE[key]
  laws = _probe_unary_homomorphisms(expr_in_x, x_var, [], fast_math=False)
  pairs = tuple(sorted({(h.in_op, h.out_op) for h in laws}))
  if key is not None:
    _UNARY_HOM_CACHE[key] = pairs
  return pairs


def _infer_map_homomorphisms(val: ir.Expr, local_defs: dict[int, ir.Expr]) -> tuple[tuple[str, str], ...]:
  """Infer monoid homomorphism pairs ``(in_op, out_op)`` for a map expression via general IR analysis."""
  extracted = _inline_unary_load_expr(val, local_defs)
  if extracted is not None:
    expr_in_x, x_var = extracted
    return _probe_unary_expr_homomorphisms(expr_in_x, x_var)
  # Multi-load expression (e.g. `log(a) + log(b)`): probe direct unary wrappers around Load nodes.
  found: set[tuple[str, str]] = set()

  def _resolve(e: ir.Expr, seen: frozenset[int] = frozenset()) -> ir.Expr:
    while isinstance(e, ir.Var) and e.uid in local_defs and e.uid not in seen:
      seen = seen | {e.uid}
      e = local_defs[e.uid]
    return e

  def _scan(e: ir.Expr, seen: frozenset[int] = frozenset()) -> None:
    e = _resolve(e, seen)
    if isinstance(e, ir.Prim):
      if len(e.args) == 1:
        inner = _resolve(e.args[0], seen)
        if isinstance(inner, ir.Load):
          xv = ir.Var("hx", inner.type)
          found.update(_probe_unary_expr_homomorphisms(ir.Prim(e.op, (xv,), e.type), xv))
          return
      for a in e.args:
        _scan(a, seen)
    elif isinstance(e, ir.Cast):
      _scan(e.arg, seen)

  _scan(val)
  return tuple(sorted(found))


# ---------------------------------------------------------------------------
# IR -> AlgebraicGraph lifter helpers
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

  ordered: list[tuple[set[int], bool]] = []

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
    for uids, is_strided in ordered:
      axis_map[0 if is_strided else 1].update(uids)
  else:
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
  uid_to_direct: Any,
  param_rank: Any,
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
      if isinstance(sub, ir.Load) and isinstance(sub.buf, ir.Var):
        src_name = uid_to_direct.get(sub.buf.uid)
        if src_name is None:
          continue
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
  emitted_nodes: dict[str, AlgExpr]
  uid_to_node: dict[int, str]
  uid_to_inputs: dict[int, frozenset[str]]
  node_rank: dict[str, int]
  marginal_of: dict[str, _MarginalSig]
  local_relations: tuple[AlgebraicRelation, ...]
  buf_div_norm: tuple[tuple[str, str, str], ...]
  buf_exp_sub_lse: tuple[tuple[str, str, str], ...]
  sub_stmt_ids: frozenset[int]
  read_uids: frozenset[int]
  def_uids: frozenset[int]


def _stmt_rw_uids(stmt: ir.Stmt) -> tuple[frozenset[int], frozenset[int], frozenset[int]]:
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
    elif isinstance(sub, ir.CallSub):
      for v in sub.outs:
        defs.add(v.uid)
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Var):
          reads.add(x.uid)
  return frozenset(sub_ids), frozenset(reads), frozenset(defs)


def _deterministic_node_id(
  prefix: str,
  uid: int | None,
  stmt_obj: ir.Stmt,
  output_paths_by_uid: dict[int, str],
  used_in_stmt: set[str],
) -> str:
  """Generate a deterministic node ID independent of surrounding statement order.

  Output buffers/vars keep their canonical output path (e.g. ``"out_0"``).
  Internal nodes anchor to ``(prefix, uid, id(stmt_obj))`` so inserting,
  deleting, or fusing unrelated statements never shifts node IDs of clean
  statements and always matches a fresh ``lift_algebraic_graph()`` rebuild.
  """
  if uid is not None and uid in output_paths_by_uid:
    return output_paths_by_uid[uid]
  stag = f"{id(stmt_obj):x}"
  base = f"{prefix}_u{uid}_{stag}" if uid is not None else f"{prefix}_s{stag}"
  if base not in used_in_stmt:
    used_in_stmt.add(base)
    return base
  k = 1
  while f"{base}_{k}" in used_in_stmt:
    k += 1
  nid = f"{base}_{k}"
  used_in_stmt.add(nid)
  return nid


class _LayeredLookup:
  """Lightweight two-layer mapping over a read-only base lookup + local statement writes."""

  __slots__ = ("_base", "_local")

  def __init__(self, base: Any) -> None:
    self._base = base
    self._local: dict[Any, Any] = {}

  def get(self, key: Any, default: Any = None) -> Any:
    if key in self._local:
      return self._local[key]
    return self._base.get(key, default)

  def __contains__(self, key: Any) -> bool:
    return key in self._local or key in self._base

  def __getitem__(self, key: Any) -> Any:
    if key in self._local:
      return self._local[key]
    return self._base[key]

  def __setitem__(self, key: Any, val: Any) -> None:
    self._local[key] = val


def _lift_top_stmt(
  top_stmt: ir.Stmt,
  *,
  fn: ir.Function,
  nodes_view: Any,
  uid_to_node_view: Any,
  uid_to_inputs_view: Any,
  node_rank_view: Any,
  marginal_of_view: Any,
  output_paths_by_uid: dict[int, str],
  sub_profiles: dict[int, BoundaryProfile],
  active_sub_ids: set[int] | None = None,
) -> _StmtLiftRecord:
  """Lift a single top-level statement against the pre-statement environment view."""
  nodes = _LayeredLookup(nodes_view)
  uid_to_node = _LayeredLookup(uid_to_node_view)
  uid_to_inputs = _LayeredLookup(uid_to_inputs_view)
  node_rank = _LayeredLookup(node_rank_view)
  marginal_of = _LayeredLookup(marginal_of_view)

  rec_nodes: dict[str, AlgExpr] = {}
  rec_uid_to_node: dict[int, str] = {}
  rec_uid_to_inputs: dict[int, frozenset[str]] = {}
  rec_node_rank: dict[str, int] = {}
  rec_marginal_of: dict[str, _MarginalSig] = {}
  rec_relations: list[AlgebraicRelation] = []
  rec_div_norm: list[tuple[str, str, str]] = []
  rec_exp_sub_lse: list[tuple[str, str, str]] = []
  used_in_stmt: set[str] = set()

  def set_node(nid: str, expr: AlgExpr) -> None:
    nodes[nid] = expr
    rec_nodes[nid] = expr

  def set_uid_node(uid: int, nid: str) -> None:
    uid_to_node[uid] = nid
    rec_uid_to_node[uid] = nid

  def set_uid_inputs(uid: int, ins: set[str] | frozenset[str]) -> None:
    fs = frozenset(ins)
    uid_to_inputs[uid] = fs
    rec_uid_to_inputs[uid] = fs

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
    src_marg = marginal_of.get(src_id)
    if src_marg is not None:
      root_id, root_op, root_elim, root_fold = src_marg
      if _folds_match_for_marginal(root_fold, f):
        root_r = node_rank.get(root_id, 0)
        kept_orig = [ax for ax in range(root_r) if ax not in root_elim]
        added = tuple(kept_orig[a] for a in src_axes if a < len(kept_orig))
        set_marginal(nid, (root_id, root_op, tuple(sorted(set(root_elim) | set(added))), root_fold))
        return
    set_marginal(nid, (src_id, op_label, src_axes, f))

  def fresh_id(prefix: str, uid: int | None, stmt_obj: ir.Stmt) -> str:
    return _deterministic_node_id(prefix, uid, stmt_obj, output_paths_by_uid, used_in_stmt)

  def _expr_sources(e: ir.Expr) -> tuple[set[str], set[str]]:
    trans: set[str] = set()
    direct: set[str] = set()
    for v in ir.walk_expr(e):
      if isinstance(v, ir.Var):
        ins = uid_to_inputs.get(v.uid)
        if ins is not None:
          trans.update(ins)
        dn = uid_to_node.get(v.uid)
        if dn is not None:
          direct.add(dn)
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
    for e in exprs:
      if _expr_uses_coord_value(e, coord_uids):
        return True
    return False

  def _expr_uses_coord_value(e: ir.Expr, coord_uids: set[int]) -> bool:
    if isinstance(e, ir.Var):
      return e.uid in coord_uids
    if isinstance(e, ir.Load):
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
          trans, _direct = _expr_sources(s.value)
          nid = fresh_id(f"rt_{s.value.name}", s.var.uid, s)
          set_node(nid, OpaqueOp(nid, s.value.name, tuple(sorted(trans)), pure=s.value.pure))
          set_uid_node(s.var.uid, nid)
          set_uid_inputs(s.var.uid, trans)
          emitted_ids.append(nid)
        else:
          trans, _direct = _expr_sources(s.value)
          set_uid_inputs(s.var.uid, trans)
          if isinstance(s.value, ir.Var):
            src_nid = uid_to_node.get(s.value.uid)
            if src_nid is not None:
              set_uid_node(s.var.uid, src_nid)
      elif isinstance(s, ir.IndexReduce):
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
        local_defs = {st.var.uid: st.value for st in s.body if isinstance(st, ir.Assign)}
        sr = infer_reduction_semiring_ir(f, f.value, local_defs, f.result.type, coord_vars=s.index)
        elim_src = _detect_eliminated_source_axes(s.index, (), s.body, [f.value], uid_to_node, node_rank)
        nid = fresh_id("reduce", f.result.uid, s)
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
        record_marginal(nid, f, law, elim_src, s.where is not None)
        emitted_ids.append(nid)

      elif isinstance(s, ir.IndexMap):
        stores = [sub for sub in s.body if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var)]
        reds = [sub for sub in s.body if isinstance(sub, ir.IndexReduce)]
        scans = [sub for sub in s.body if isinstance(sub, ir.IndexScan)]
        trans, direct = _block_sources(s.body)
        out_uids = {st.buf.uid for st in stores}
        out_nids = {uid_to_node.get(u) for u in out_uids}
        direct = {d for d in direct if d not in out_nids}
        coord_uids = {v.uid for v in s.index}

        if len(reds) == 1 and len(stores) == 1:
          red = reds[0]
          st = stores[0]
          f = red.folds[0]
          local_defs = {t.var.uid: t.value for t in [*s.body, *red.body] if isinstance(t, ir.Assign)}
          st_val = st.value
          while isinstance(st_val, ir.Var) and st_val.uid in local_defs:
            st_val = local_defs[st_val.uid]
          if not (isinstance(st_val, ir.Var) and st_val.uid == f.result.uid):
            law = _analyze_fold_law(f, red.body)
            r_coord_uids = coord_uids | {v.uid for v in red.index}
            body_assigns = [t.value for t in ir.walk_stmts(red.body) if isinstance(t, ir.Assign)]
            red_uses_coords = _uses_coord_arith([*body_assigns, f.value], r_coord_uids)
            sr = infer_reduction_semiring_ir(f, f.value, local_defs, f.result.type, coord_vars=(*s.index, *red.index))
            r_trans, r_direct = _block_sources([*red.body, ir.Assign(f.result, f.value)])
            r_direct = {d for d in r_direct if d not in out_nids}
            elim_src = _detect_eliminated_source_axes(red.index, s.index, red.body, [f.value], uid_to_node, node_rank)
            red_nid = fresh_id("reduce", f.result.uid, red)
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

            nid = fresh_id("map", st.buf.uid, s)
            uses_coords = _uses_coord_arith([st_val], coord_uids)
            map_direct = set(direct)
            map_direct.add(red_nid)
            set_node(
              nid,
              MapExpr(
                node_id=nid,
                axes=tuple(Extent(_extent_str(d)) for d in s.shape),
                sources=tuple(sorted(trans)),
                uses_coords=uses_coords,
                ordered=s.ordered,
                dtype=str(st.buf.type.elt),
                direct_sources=tuple(sorted(map_direct)),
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
          nid = fresh_id("reduce", st.buf.uid, s)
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
          sc = scans[0]
          sc_stores = [t for t in sc.emit if isinstance(t, ir.Store) and isinstance(t.buf, ir.Var)]
          law = _analyze_fold_law(sc.fold, sc.body)
          out_uid = sc_stores[0].buf.uid if sc_stores else sc.fold.result.uid
          sc_out_nids = {uid_to_node.get(st.buf.uid) for st in sc_stores}
          sc_direct = {d for d in direct if d not in sc_out_nids}
          nid = fresh_id("recurrence", out_uid, s)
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
              direct_sources=tuple(sorted(sc_direct)),
            ),
          )
          for st in sc_stores:
            set_uid_node(st.buf.uid, nid)
            set_uid_inputs(st.buf.uid, trans)
            set_rank(nid, len(s.shape) + 1)
          emitted_ids.append(nid)

        else:
          local_defs = {t.var.uid: t.value for t in s.body if isinstance(t, ir.Assign)}
          consumes_call = any(isinstance(nodes.get(d), CallNode) for d in direct)
          for st in stores:
            nid = fresh_id("map", st.buf.uid, s)
            val = st.value
            while isinstance(val, ir.Var) and val.uid in local_defs:
              val = local_defs[val.uid]
            uses_coords = _uses_coord_arith([val, *(local_defs.values())], coord_uids)
            sep_op, sep_factors = _detect_separable_2d(val, local_defs, s.index, uid_to_node)
            homs = _infer_map_homomorphisms(val, local_defs) if consumes_call else ()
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
                direct_sources=tuple(sorted(direct)),
                homomorphisms=homs,
              ),
            )
            set_uid_node(st.buf.uid, nid)
            set_uid_inputs(st.buf.uid, trans)
            set_rank(nid, len(s.shape))
            if sep_op is not None and len(sep_factors) == 2:
              rec_relations.append(Separable(nid, sep_op, sep_factors))
            _record_normalization_candidate(val, local_defs, uid_to_node, nid, rec_div_norm, rec_exp_sub_lse)
            emitted_ids.append(nid)

      elif isinstance(s, ir.IndexScan):
        trans, direct = _block_sources([*s.body, *s.emit])
        sc_stores = [t for t in s.emit if isinstance(t, ir.Store) and isinstance(t.buf, ir.Var)]
        out_nids = {uid_to_node.get(st.buf.uid) for st in sc_stores}
        direct = {d for d in direct if d not in out_nids}
        law = _analyze_fold_law(s.fold, s.body)
        out_uid = sc_stores[0].buf.uid if sc_stores else s.fold.result.uid
        nid = fresh_id("recurrence", out_uid, s)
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
            direct_sources=tuple(sorted(direct)),
          ),
        )
        for st in sc_stores:
          set_uid_node(st.buf.uid, nid)
          set_uid_inputs(st.buf.uid, trans)
          set_rank(nid, 1)
        emitted_ids.append(nid)

      elif isinstance(s, ir.IndexWavefront):
        trans, direct = _block_sources(s.body)
        out_uid = s.results[0].uid if s.results else None
        nid = fresh_id("recurrence", out_uid, s)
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
            direct_sources=tuple(sorted(direct)),
          ),
        )
        for r in s.results:
          set_uid_node(r.uid, nid)
          set_uid_inputs(r.uid, trans)
        emitted_ids.append(nid)

      elif isinstance(s, ir.IndexScatter):
        trans, direct = _block_sources(s.body)
        t_src, t_dir = _expr_sources(s.target)
        t_src = set(t_src)
        v_src = set(trans)
        all_dir = set(direct) | set(t_dir)
        for u in s.updates:
          ut, ud = _expr_sources(u.value)
          v_src.update(ut)
          all_dir.update(ud)
          if u.target is not None:
            utt, utd = _expr_sources(u.target)
            t_src.update(utt)
            all_dir.update(utd)
        out_nids = {uid_to_node.get(u.buf.uid) for u in s.updates if isinstance(u.buf, ir.Var)}
        all_dir = {d for d in all_dir if d not in out_nids}
        out_uid = s.updates[0].buf.uid if s.updates and isinstance(s.updates[0].buf, ir.Var) else None
        nid = fresh_id("scatter", out_uid, s)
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
            direct_sources=tuple(sorted(all_dir)),
          ),
        )
        for u in s.updates:
          if isinstance(u.buf, ir.Var):
            set_uid_node(u.buf.uid, nid)
            set_uid_inputs(u.buf.uid, v_src | t_src)
        emitted_ids.append(nid)

      elif isinstance(s, ir.IndexFilter):
        trans, direct = _block_sources(s.body)
        kt, kd = _expr_sources(s.keep)
        trans.update(kt)
        direct.update(kd)
        nid = fresh_id("expand", s.out.uid, s)
        set_node(
          nid,
          ExpandExpr(
            node_id=nid,
            src_axis=Extent(_extent_str(s.n)),
            count_sources=tuple(sorted(kt)),
            emit_sources=tuple(sorted(trans)),
            is_filter=True,
            direct_sources=tuple(sorted(direct)),
          ),
        )
        set_uid_node(s.out.uid, nid)
        set_uid_inputs(s.out.uid, trans)
        set_rank(nid, 1)
        emitted_ids.append(nid)

      elif isinstance(s, ir.IndexExpand):
        ct, cd = _block_sources(s.count_body)
        et, ed = _block_sources(s.emit_body)
        out_uid = s.values[0][0].uid if s.values else s.offsets.uid
        nid = fresh_id("expand", out_uid, s)
        set_node(
          nid,
          ExpandExpr(
            node_id=nid,
            src_axis=Extent(_extent_str(s.n)),
            count_sources=tuple(sorted(ct)),
            emit_sources=tuple(sorted(et)),
            is_filter=False,
            direct_sources=tuple(sorted(cd | ed)),
          ),
        )
        for buf, _ in s.values:
          set_uid_node(buf.uid, nid)
          set_uid_inputs(buf.uid, ct | et)
        set_uid_node(s.offsets.uid, nid)
        set_uid_inputs(s.offsets.uid, ct)
        emitted_ids.append(nid)

      elif isinstance(s, ir.CallSub):
        trans: set[str] = set()
        direct: set[str] = set()
        arg_srcs: list[tuple[str, ...]] = []
        direct_args: list[str | None] = []
        for a in s.args:
          at, ad = _expr_sources(a)
          trans.update(at)
          direct.update(ad)
          arg_srcs.append(tuple(sorted(at)))
          if isinstance(a, ir.Var):
            direct_args.append(uid_to_node.get(a.uid))
          elif len(ad) == 1:
            direct_args.append(next(iter(ad)))
          else:
            direct_args.append(None)

        sub_profile: BoundaryProfile | None = None
        sub_name = f"sub_{s.sub_idx}"
        pure = True
        if 0 <= s.sub_idx < len(fn.subfunctions):
          sub_fn = fn.subfunctions[s.sub_idx]
          if sub_fn.name:
            sub_name = sub_fn.name
          guard = active_sub_ids if active_sub_ids is not None else set()
          if id(sub_fn) not in guard:
            sub_profile = sub_profiles.get(s.sub_idx)
            if sub_profile is None:
              sub_profile = compute_boundary_profile(sub_fn, _active_sub_ids=guard | {id(sub_fn)})
              sub_profiles[s.sub_idx] = sub_profile
            pure = sub_profile.algebraic_signature.pure

        out_uid = s.outs[0].uid if s.outs else None
        nid = fresh_id(f"sub_{s.sub_idx}", out_uid, s)
        set_node(
          nid,
          CallNode(
            node_id=nid,
            sub_idx=s.sub_idx,
            name=sub_name,
            sources=tuple(sorted(trans)),
            direct_sources=tuple(sorted(direct)),
            arg_sources=tuple(arg_srcs),
            direct_arg_nodes=tuple(direct_args),
            out_count=len(s.outs),
            pure=pure,
            profile=sub_profile,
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
          nid = fresh_id("cond", None, s)
          set_node(nid, CondExpr(nid, tuple(sorted(ct)), tuple(t_ids), tuple(e_ids)))
          emitted_ids.append(nid)

      elif isinstance(s, (ir.ForRange, ir.While)):
        trans, _ = _block_sources(s.body)
        b_ids = _walk_top(s.body)
        loop_uid = s.var.uid if isinstance(s, ir.ForRange) else None
        nid = fresh_id("loop", loop_uid, s)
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
    emitted_nodes=rec_nodes,
    uid_to_node=rec_uid_to_node,
    uid_to_inputs=rec_uid_to_inputs,
    node_rank=rec_node_rank,
    marginal_of=rec_marginal_of,
    local_relations=tuple(rec_relations),
    buf_div_norm=tuple(rec_div_norm),
    buf_exp_sub_lse=tuple(rec_exp_sub_lse),
    sub_stmt_ids=sub_ids,
    read_uids=reads,
    def_uids=defs,
  )


def _result_uids(fn: ir.Function) -> tuple[int, ...]:
  out: list[int] = []
  for r in fn.results:
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      out.append(r.buf.uid)
    elif isinstance(r, ir.Var):
      out.append(r.uid)
    else:
      out.append(-1)
  return tuple(out)


class _ScopedOwnerView:
  """Read-only view resolving a map at statement position ``pos_limit`` in ``O(1)`` common case."""

  __slots__ = ("_active", "_owners", "_pos_map", "_records_by_id", "_input_map", "_attr", "_pos_limit")

  def __init__(
    self,
    active: dict[Any, Any],
    owners: dict[Any, list[int]],
    pos_map: dict[int, int],
    records_by_id: dict[int, _StmtLiftRecord],
    input_map: dict[Any, Any],
    attr: str,
    pos_limit: int,
  ) -> None:
    self._active = active
    self._owners = owners
    self._pos_map = pos_map
    self._records_by_id = records_by_id
    self._input_map = input_map
    self._attr = attr
    self._pos_limit = pos_limit

  def get(self, key: Any, default: Any = None) -> Any:
    own = self._owners.get(key)
    if own is None:
      return self._input_map.get(key, default)
    if len(own) == 1:
      sid = own[0]
      if sid == -1:
        return self._input_map.get(key, default)
      if self._pos_map.get(sid, -1) < self._pos_limit:
        return self._active.get(key, default)
      return self._input_map.get(key, default)
    best_sid: int | None = None
    best_pos = -2
    for sid in own:
      p = -1 if sid == -1 else self._pos_map.get(sid, -2)
      if p < self._pos_limit and p > best_pos:
        best_pos = p
        best_sid = sid
    if best_sid is None:
      return default
    if best_sid == -1:
      return self._input_map.get(key, default)
    rec = self._records_by_id.get(best_sid)
    if rec is None:
      return default
    return getattr(rec, self._attr).get(key, default)

  def __contains__(self, key: Any) -> bool:
    return self.get(key, _SENTINEL) is not _SENTINEL

  def __getitem__(self, key: Any) -> Any:
    val = self.get(key, _SENTINEL)
    if val is _SENTINEL:
      raise KeyError(key)
    return val


_SENTINEL = object()


class AlgebraicGraphState:
  """True ``O(deg)`` incrementally patchable lifting state backing :class:`AlgebraicGraph`.

  Supports in-place statement insertions, deletions, replacements, and fusions
  without shifting node IDs of untouched statements or recomputing global
  ``O(N^2)`` cross-node relations from scratch.
  """

  def __init__(
    self,
    fn: ir.Function,
    input_leaves: list[tuple[str, Any, int]],
    output_paths_by_uid: dict[int, str],
    *,
    _active_sub_ids: set[int] | None = None,
  ) -> None:
    self.fn = fn
    self.input_leaves = input_leaves
    self.output_paths_by_uid = dict(output_paths_by_uid)
    self._out_uids: tuple[int, ...] = _result_uids(fn)
    self._active_sub_ids: set[int] = set(_active_sub_ids) if _active_sub_ids else set()
    self._sub_profiles: dict[int, BoundaryProfile] = {}
    self._sub_fingerprints: dict[int, tuple] = {
      si: _subfunction_fingerprint(sf) for si, sf in enumerate(fn.subfunctions)
    }

    self.input_nodes: dict[str, AlgExpr] = {}
    self.input_uid_to_node: dict[int, str] = {}
    self.input_uid_to_inputs: dict[int, frozenset[str]] = {}
    self.input_node_rank: dict[str, int] = {}
    for path, p, _ in input_leaves:
      if isinstance(p, ir.ArrayParam):
        axes = tuple(Extent(_extent_str(d)) for d in p.shape)
        self.input_nodes[path] = InputNode(path, path, axes, str(p.buf.type.elt))
        self.input_uid_to_node[p.buf.uid] = path
        self.input_uid_to_inputs[p.buf.uid] = frozenset({path})
        self.input_node_rank[path] = len(p.shape)
        for d in p.shape:
          self.input_uid_to_inputs[d.uid] = frozenset({path})
      elif isinstance(p, ir.Var):
        self.input_nodes[path] = InputNode(path, path, (), str(p.type))
        self.input_uid_to_node[p.uid] = path
        self.input_uid_to_inputs[p.uid] = frozenset({path})
        self.input_node_rank[path] = 0

    self.records: list[_StmtLiftRecord] = []
    self._records_by_id: dict[int, _StmtLiftRecord] = {}
    self.sub_stmt_to_top: dict[int, int] = {}
    self.node_to_top_stmt: dict[str, int] = {}

    # Live value maps + per-key owner stacks (-1 denotes input leaf).
    self._nodes: dict[str, AlgExpr] = dict(self.input_nodes)
    self._uid_to_node: dict[int, str] = dict(self.input_uid_to_node)
    self._uid_to_inputs: dict[int, frozenset[str]] = dict(self.input_uid_to_inputs)
    self._node_rank: dict[str, int] = dict(self.input_node_rank)
    self._marginal_of: dict[str, _MarginalSig] = {}

    self._node_owners: dict[str, list[int]] = {k: [-1] for k in self.input_nodes}
    self._uid_node_owners: dict[int, list[int]] = {k: [-1] for k in self.input_uid_to_node}
    self._uid_inputs_owners: dict[int, list[int]] = {k: [-1] for k in self.input_uid_to_inputs}
    self._rank_owners: dict[str, list[int]] = {k: [-1] for k in self.input_node_rank}
    self._marginal_owners: dict[str, list[int]] = {}

    # Def-use statement dependency maps for O(deg) dirty propagation.
    self._uid_readers: dict[int, set[int]] = defaultdict(set)
    self._uid_definers: dict[int, set[int]] = defaultdict(set)

    # Incremental cross-node relation indices.
    # 1. SharedInputs: source -> {compute_nid}, canonical (a, b) -> shared_sources
    self._source_to_compute: dict[str, set[str]] = defaultdict(set)
    self._shared_pairs: dict[tuple[str, str], tuple[str, ...]] = {}
    # 2. EqualReduction: (root_id, elim_axes) -> {nid}, bucket -> cached tuple[EqualReduction, ...]
    self._marginal_buckets: dict[tuple[str, tuple[int, ...]], set[str]] = defaultdict(set)
    self._equal_reduction_rels: dict[tuple[str, tuple[int, ...]], tuple[EqualReduction, ...]] = {}
    # 3. Normalized: per-stmt div/exp candidates + reverse denom/lse indices
    self._div_norm_by_stmt: dict[int, tuple[tuple[str, str, str], ...]] = {}
    self._div_norm_by_denom: dict[str, set[int]] = defaultdict(set)
    self._exp_lse_by_stmt: dict[int, tuple[tuple[str, str, str], ...]] = {}
    self._exp_lse_by_lse: dict[str, set[int]] = defaultdict(set)
    self._cross_norm_by_stmt: dict[int, tuple[Normalized, ...]] = {}
    self._local_norm_by_stmt: dict[int, tuple[Normalized, ...]] = {}
    # 4. Separable: per-stmt local Separable relations
    self._separable_by_stmt: dict[int, tuple[Separable, ...]] = {}

    self._cached_graph: AlgebraicGraph | None = None

  @classmethod
  def build(
    cls,
    fn: ir.Function,
    input_leaves: list[tuple[str, Any, int]],
    output_paths_by_uid: dict[int, str],
    *,
    _active_sub_ids: set[int] | None = None,
  ) -> AlgebraicGraphState:
    state = cls(fn, input_leaves, output_paths_by_uid, _active_sub_ids=_active_sub_ids)
    pos_map = {id(s): i for i, s in enumerate(fn.body)}
    for s in fn.body:
      rec = _lift_top_stmt(
        s,
        fn=fn,
        nodes_view=state._nodes,
        uid_to_node_view=state._uid_to_node,
        uid_to_inputs_view=state._uid_to_inputs,
        node_rank_view=state._node_rank,
        marginal_of_view=state._marginal_of,
        output_paths_by_uid=state.output_paths_by_uid,
        sub_profiles=state._sub_profiles,
        active_sub_ids=state._active_sub_ids,
      )
      state.records.append(rec)
      state._register_record(rec, pos_map)
    return state

  # ------------------------------------------------------------------
  # Incremental relation index maintenance (O(deg) per node/stmt)
  # ------------------------------------------------------------------

  @staticmethod
  def _is_shared_compute_node(node: AlgExpr | None) -> bool:
    return isinstance(node, (ReduceExpr, RecurrenceExpr, ScatterExpr)) and bool(getattr(node, "sources", ()))

  def _unindex_compute_node(self, nid: str, old_node: AlgExpr | None) -> None:
    if not self._is_shared_compute_node(old_node):
      return
    old_sources = getattr(old_node, "sources", ())
    peers: set[str] = set()
    for src in old_sources:
      bucket = self._source_to_compute.get(src)
      if bucket is not None:
        bucket.discard(nid)
        peers.update(bucket)
        if not bucket:
          del self._source_to_compute[src]
    for other in peers:
      pair = (nid, other) if nid < other else (other, nid)
      self._shared_pairs.pop(pair, None)

  def _index_compute_node(self, nid: str, new_node: AlgExpr | None) -> None:
    if not self._is_shared_compute_node(new_node):
      return
    new_sources = getattr(new_node, "sources", ())
    new_set = set(new_sources)
    peers: set[str] = set()
    for src in new_sources:
      bucket = self._source_to_compute.get(src)
      if bucket:
        peers.update(bucket)
    peers.discard(nid)
    for other in peers:
      other_node = self._nodes.get(other)
      if other_node is None:
        continue
      shared = tuple(sorted(new_set & set(getattr(other_node, "sources", ()))))
      if shared:
        pair = (nid, other) if nid < other else (other, nid)
        self._shared_pairs[pair] = shared
    for src in new_sources:
      self._source_to_compute[src].add(nid)

  def _recompute_equal_bucket(self, bucket_key: tuple[str, tuple[int, ...]]) -> None:
    nids = self._marginal_buckets.get(bucket_key)
    if not nids or len(nids) < 2:
      self._equal_reduction_rels.pop(bucket_key, None)
      if nids is not None and not nids:
        del self._marginal_buckets[bucket_key]
      return
    root_id, elim = bucket_key
    classes: list[tuple[str, ir.Fold, list[str]]] = []
    for nid in sorted(nids):
      sig = self._marginal_of.get(nid)
      if sig is None:
        continue
      _r, op, _e, fold = sig
      matched = False
      for _rep_op, rep_fold, group in classes:
        if _folds_match_for_marginal(rep_fold, fold):
          group.append(nid)
          matched = True
          break
      if not matched:
        classes.append((op, fold, [nid]))
    rels = tuple(EqualReduction(tuple(group), root_id, rep_op, elim) for rep_op, _, group in classes if len(group) >= 2)
    if rels:
      self._equal_reduction_rels[bucket_key] = rels
    else:
      self._equal_reduction_rels.pop(bucket_key, None)

  def _unindex_marginal(self, nid: str, old_sig: _MarginalSig | None) -> None:
    if old_sig is None:
      return
    bkey = (old_sig[0], old_sig[2])
    bucket = self._marginal_buckets.get(bkey)
    if bucket is not None:
      bucket.discard(nid)
      self._recompute_equal_bucket(bkey)

  def _index_marginal(self, nid: str, new_sig: _MarginalSig | None) -> None:
    if new_sig is None:
      return
    bkey = (new_sig[0], new_sig[2])
    self._marginal_buckets[bkey].add(nid)
    self._recompute_equal_bucket(bkey)

  def _recompute_stmt_cross_norm(self, sid: int) -> None:
    rels: list[Normalized] = []
    for out_n, numer_n, denom_n in self._div_norm_by_stmt.get(sid, ()):
      sig = self._marginal_of.get(denom_n)
      if sig is not None:
        root_id, op, elim, _fold = sig
        if root_id == numer_n and op == "add" and len(elim) == 1:
          rels.append(Normalized(out_n, numer_n, "add", elim[0], 1.0))
    for out_n, scores_n, lse_n in self._exp_lse_by_stmt.get(sid, ()):
      sig = self._marginal_of.get(lse_n)
      if sig is not None:
        root_id, _op, elim, _fold = sig
        lse_node = self._nodes.get(lse_n)
        is_lse = (
          isinstance(lse_node, ReduceExpr) and lse_node.law is not None and lse_node.law.canonical_op == "logaddexp"
        )
        if root_id == scores_n and is_lse and len(elim) == 1:
          rels.append(Normalized(out_n, scores_n, "add", elim[0], 1.0))
    if rels:
      self._cross_norm_by_stmt[sid] = tuple(rels)
    else:
      self._cross_norm_by_stmt.pop(sid, None)

  def _refresh_norm_dependents(self, nid: str) -> None:
    dep_sids = set(self._div_norm_by_denom.get(nid, ())) | set(self._exp_lse_by_lse.get(nid, ()))
    for dsid in dep_sids:
      self._recompute_stmt_cross_norm(dsid)

  # ------------------------------------------------------------------
  # Owner-stack helpers for register / unregister
  # ------------------------------------------------------------------

  def _add_owner(
    self,
    owners: dict[Any, list[int]],
    active: dict[Any, Any],
    key: Any,
    sid: int,
    pos_map: dict[int, int],
    rec_attr: str,
    input_map: dict[Any, Any],
  ) -> tuple[Any, Any]:
    """Add ``sid`` as an owner of ``key``; return ``(old_active, new_active)``."""
    old_val = active.get(key)
    olist = owners.get(key)
    if olist is None:
      owners[key] = [sid]
    else:
      if sid not in olist:
        olist.append(sid)
      if len(olist) > 1:
        olist.sort(key=lambda x: -1 if x == -1 else pos_map.get(x, -2))
    top_sid = owners[key][-1]
    new_val = input_map.get(key) if top_sid == -1 else getattr(self._records_by_id[top_sid], rec_attr)[key]
    active[key] = new_val
    return old_val, new_val

  def _remove_owner(
    self,
    owners: dict[Any, list[int]],
    active: dict[Any, Any],
    key: Any,
    sid: int,
    rec_attr: str,
    input_map: dict[Any, Any],
  ) -> tuple[Any, Any]:
    """Remove ``sid`` from ``owners[key]``; return ``(old_active, new_active_or_None)``."""
    old_val = active.get(key)
    olist = owners.get(key)
    if olist is None:
      return old_val, old_val
    try:
      olist.remove(sid)
    except ValueError:
      return old_val, old_val
    if not olist:
      del owners[key]
      active.pop(key, None)
      return old_val, None
    top_sid = olist[-1]
    new_val = input_map.get(key) if top_sid == -1 else getattr(self._records_by_id[top_sid], rec_attr)[key]
    active[key] = new_val
    return old_val, new_val

  def _register_record(self, rec: _StmtLiftRecord, pos_map: dict[int, int]) -> None:
    sid = rec.stmt_id
    self._records_by_id[sid] = rec
    for sub_sid in rec.sub_stmt_ids:
      self.sub_stmt_to_top[sub_sid] = sid
    for u in rec.read_uids:
      self._uid_readers[u].add(sid)
    all_defs = rec.def_uids | set(rec.uid_to_node) | set(rec.uid_to_inputs)
    for u in all_defs:
      self._uid_definers[u].add(sid)

    changed_nids_for_norm: set[str] = set()
    for nid in rec.emitted_nodes:
      old_n, new_n = self._add_owner(
        self._node_owners, self._nodes, nid, sid, pos_map, "emitted_nodes", self.input_nodes
      )
      top_sid = self._node_owners[nid][-1]
      if top_sid != -1:
        self.node_to_top_stmt[nid] = top_sid
      if old_n != new_n:
        self._unindex_compute_node(nid, old_n)
        self._index_compute_node(nid, new_n)
        changed_nids_for_norm.add(nid)

    for u in rec.uid_to_node:
      self._add_owner(self._uid_node_owners, self._uid_to_node, u, sid, pos_map, "uid_to_node", self.input_uid_to_node)
    for u in rec.uid_to_inputs:
      self._add_owner(
        self._uid_inputs_owners, self._uid_to_inputs, u, sid, pos_map, "uid_to_inputs", self.input_uid_to_inputs
      )
    for nid in rec.node_rank:
      self._add_owner(self._rank_owners, self._node_rank, nid, sid, pos_map, "node_rank", self.input_node_rank)
    for nid in rec.marginal_of:
      old_m, new_m = self._add_owner(self._marginal_owners, self._marginal_of, nid, sid, pos_map, "marginal_of", {})
      if old_m != new_m:
        self._unindex_marginal(nid, old_m)
        self._index_marginal(nid, new_m)
        changed_nids_for_norm.add(nid)

    # Local Separable & Normalized relations
    seps = tuple(r for r in rec.local_relations if isinstance(r, Separable))
    lnorms = tuple(r for r in rec.local_relations if isinstance(r, Normalized))
    if seps:
      self._separable_by_stmt[sid] = seps
    if lnorms:
      self._local_norm_by_stmt[sid] = lnorms

    if rec.buf_div_norm:
      self._div_norm_by_stmt[sid] = rec.buf_div_norm
      for _out_n, _num_n, denom_n in rec.buf_div_norm:
        self._div_norm_by_denom[denom_n].add(sid)
    if rec.buf_exp_sub_lse:
      self._exp_lse_by_stmt[sid] = rec.buf_exp_sub_lse
      for _out_n, _sc_n, lse_n in rec.buf_exp_sub_lse:
        self._exp_lse_by_lse[lse_n].add(sid)
    if rec.buf_div_norm or rec.buf_exp_sub_lse:
      self._recompute_stmt_cross_norm(sid)

    for nid in changed_nids_for_norm:
      self._refresh_norm_dependents(nid)

    self._cached_graph = None

  def _unregister_record(self, rec: _StmtLiftRecord) -> None:
    sid = rec.stmt_id
    for sub_sid in rec.sub_stmt_ids:
      if self.sub_stmt_to_top.get(sub_sid) == sid:
        del self.sub_stmt_to_top[sub_sid]
    for u in rec.read_uids:
      rset = self._uid_readers.get(u)
      if rset is not None:
        rset.discard(sid)
        if not rset:
          del self._uid_readers[u]
    all_defs = rec.def_uids | set(rec.uid_to_node) | set(rec.uid_to_inputs)
    for u in all_defs:
      dset = self._uid_definers.get(u)
      if dset is not None:
        dset.discard(sid)
        if not dset:
          del self._uid_definers[u]

    self._separable_by_stmt.pop(sid, None)
    self._local_norm_by_stmt.pop(sid, None)
    self._cross_norm_by_stmt.pop(sid, None)
    old_div = self._div_norm_by_stmt.pop(sid, ())
    for _out_n, _num_n, denom_n in old_div:
      ds = self._div_norm_by_denom.get(denom_n)
      if ds is not None:
        ds.discard(sid)
        if not ds:
          del self._div_norm_by_denom[denom_n]
    old_exp = self._exp_lse_by_stmt.pop(sid, ())
    for _out_n, _sc_n, lse_n in old_exp:
      ls = self._exp_lse_by_lse.get(lse_n)
      if ls is not None:
        ls.discard(sid)
        if not ls:
          del self._exp_lse_by_lse[lse_n]

    changed_nids_for_norm: set[str] = set()
    for nid in rec.marginal_of:
      old_m, new_m = self._remove_owner(self._marginal_owners, self._marginal_of, nid, sid, "marginal_of", {})
      if old_m != new_m:
        self._unindex_marginal(nid, old_m)
        self._index_marginal(nid, new_m)
        changed_nids_for_norm.add(nid)
    for nid in rec.node_rank:
      self._remove_owner(self._rank_owners, self._node_rank, nid, sid, "node_rank", self.input_node_rank)
    for u in rec.uid_to_inputs:
      self._remove_owner(
        self._uid_inputs_owners, self._uid_to_inputs, u, sid, "uid_to_inputs", self.input_uid_to_inputs
      )
    for u in rec.uid_to_node:
      self._remove_owner(self._uid_node_owners, self._uid_to_node, u, sid, "uid_to_node", self.input_uid_to_node)
    for nid in rec.emitted_nodes:
      old_n, new_n = self._remove_owner(self._node_owners, self._nodes, nid, sid, "emitted_nodes", self.input_nodes)
      olist = self._node_owners.get(nid)
      if not olist or olist[-1] == -1:
        self.node_to_top_stmt.pop(nid, None)
      else:
        self.node_to_top_stmt[nid] = olist[-1]
      if old_n != new_n:
        self._unindex_compute_node(nid, old_n)
        self._index_compute_node(nid, new_n)
        changed_nids_for_norm.add(nid)

    self._records_by_id.pop(sid, None)
    for nid in changed_nids_for_norm:
      self._refresh_norm_dependents(nid)

    self._cached_graph = None

  # ------------------------------------------------------------------
  # True O(deg) incremental patching for insert/delete/replace/fusion
  # ------------------------------------------------------------------

  def patch_stmts(
    self,
    *,
    removed: list[ir.Stmt] | tuple[ir.Stmt, ...] = (),
    added: list[ir.Stmt] | tuple[ir.Stmt, ...] = (),
    modified: list[ir.Stmt] | tuple[ir.Stmt, ...] = (),
    dirty_top_stmt_ids: set[int] | None = None,
  ) -> tuple[bool, int]:
    """Incrementally patch the graph state for statement insertions, deletions,
    replacements, fusions, and in-place expression edits in ``O(deg)``.

    Returns ``(ok, num_relifted)``. Untouched statements keep their exact
    cached :class:`AlgExpr` objects without being re-lifted.
    """
    if _result_uids(self.fn) != self._out_uids:
      return False, 0

    body = self.fn.body
    pos_map = {id(s): i for i, s in enumerate(body)}
    body_id_set = set(pos_map)
    stmt_by_id = {id(s): s for s in body}

    removed_top: set[int] = set()
    added_top: set[int] = set()
    modified_top: set[int] = set(dirty_top_stmt_ids or ())

    removed_ids = {id(s) for s in removed}
    added_ids = {id(s) for s in added}

    for s in removed:
      sid = id(s)
      if sid in self._records_by_id:
        if sid not in body_id_set:
          removed_top.add(sid)
        else:
          modified_top.add(sid)
      else:
        top_sid = self.sub_stmt_to_top.get(sid)
        if top_sid is not None:
          if top_sid in body_id_set:
            modified_top.add(top_sid)
          else:
            removed_top.add(top_sid)
        elif sid in added_ids and sid not in body_id_set:
          # Transient add-then-remove before graph refresh.
          continue

    for s in added:
      sid = id(s)
      if sid in body_id_set:
        if sid not in self._records_by_id:
          added_top.add(sid)
        else:
          modified_top.add(sid)
      elif sid in removed_ids:
        continue
      else:
        # Nested statement added inside a top-level statement; verify owner was marked modified.
        owner_found = False
        for m in modified:
          msid = id(m)
          if msid in body_id_set:
            owner_found = True
            modified_top.add(msid)
        if not owner_found:
          return False, 0

    for s in modified:
      sid = id(s)
      if sid in body_id_set:
        if sid in self._records_by_id:
          modified_top.add(sid)
        else:
          added_top.add(sid)
      else:
        top_sid = self.sub_stmt_to_top.get(sid)
        if top_sid is not None:
          if top_sid in body_id_set:
            modified_top.add(top_sid)
          elif top_sid in self._records_by_id:
            removed_top.add(top_sid)
        elif sid in removed_ids:
          continue
        else:
          return False, 0

    existing_top = set(self._records_by_id)
    # Detect edited/replaced subfunctions and invalidate stale cached BoundaryProfiles (#795).
    # Also mark every caller CallSub invoking a modified subfunction dirty so multiple callers
    # refresh consistently even when only one (or none) was explicitly listed in `modified`.
    stale_sub_indices: set[int] = set()
    cur_subs = self.fn.subfunctions
    cur_sub_fps: dict[int, tuple] = {}
    for si, sf in enumerate(cur_subs):
      fp = _subfunction_fingerprint(sf)
      cur_sub_fps[si] = fp
      if self._sub_fingerprints.get(si) != fp:
        stale_sub_indices.add(si)
    for si in set(self._sub_fingerprints) - set(cur_sub_fps):
      stale_sub_indices.add(si)
    for sid in modified_top | added_top:
      st_m = stmt_by_id.get(sid)
      if isinstance(st_m, ir.CallSub):
        stale_sub_indices.add(st_m.sub_idx)
    if stale_sub_indices:
      for si in stale_sub_indices:
        self._sub_profiles.pop(si, None)
      for s in body:
        if isinstance(s, ir.CallSub) and s.sub_idx in stale_sub_indices and id(s) in existing_top:
          modified_top.add(id(s))
    self._sub_fingerprints = cur_sub_fps

    # Reconcile any top-level body splices not explicitly listed (e.g. removed Alloc/Release).
    removed_top |= existing_top - body_id_set
    added_top |= body_id_set - existing_top
    modified_top &= existing_top & body_id_set
    modified_top -= removed_top
    added_top -= existing_top

    if not (removed_top or added_top or modified_top):
      # Check if statement order changed without adds/removes/mods
      if len(self.records) == len(body) and all(rec.stmt_id == id(s) for rec, s in zip(self.records, body)):
        return True, 0
      # Reordering existing statements: re-sync records order cleanly via full rebuild if needed.
      return False, 0

    # Collect seed UIDs whose definitions/values may have changed.
    changed_uids: set[int] = set()
    for sid in removed_top:
      rec = self._records_by_id.get(sid)
      if rec is not None:
        changed_uids.update(rec.def_uids)
        changed_uids.update(rec.uid_to_node)
        changed_uids.update(rec.uid_to_inputs)
    for sid in modified_top:
      rec = self._records_by_id.get(sid)
      if rec is not None:
        changed_uids.update(rec.def_uids)
        changed_uids.update(rec.uid_to_node)
        changed_uids.update(rec.uid_to_inputs)
      _, _, cur_defs = _stmt_rw_uids(stmt_by_id[sid])
      changed_uids.update(cur_defs)
    for sid in added_top:
      _, _, cur_defs = _stmt_rw_uids(stmt_by_id[sid])
      changed_uids.update(cur_defs)

    # Propagate forward in O(deg) along def-use edges (_uid_readers / _uid_definers).
    worklist = list(changed_uids)
    visited_uids = set(changed_uids)
    affected_existing: set[int] = set(modified_top)
    while worklist:
      u = worklist.pop()
      for consumer_sid in self._uid_readers.get(u, ()):
        if consumer_sid in removed_top or consumer_sid in affected_existing or consumer_sid not in body_id_set:
          continue
        affected_existing.add(consumer_sid)
        crec = self._records_by_id.get(consumer_sid)
        if crec is not None:
          for du in crec.def_uids | set(crec.uid_to_node) | set(crec.uid_to_inputs):
            if du not in visited_uids:
              visited_uids.add(du)
              worklist.append(du)

    # Unregister removed and affected existing records first (in O(deg)).
    for sid in removed_top | affected_existing:
      rec = self._records_by_id.get(sid)
      if rec is not None:
        self._unregister_record(rec)

    # Re-lift ONLY added + affected existing statements in exact fn.body order!
    to_lift = sorted(added_top | affected_existing, key=lambda sid: pos_map[sid])
    for sid in to_lift:
      stmt = stmt_by_id[sid]
      pos = pos_map[sid]
      rec = _lift_top_stmt(
        stmt,
        fn=self.fn,
        nodes_view=_ScopedOwnerView(
          self._nodes, self._node_owners, pos_map, self._records_by_id, self.input_nodes, "emitted_nodes", pos
        ),
        uid_to_node_view=_ScopedOwnerView(
          self._uid_to_node,
          self._uid_node_owners,
          pos_map,
          self._records_by_id,
          self.input_uid_to_node,
          "uid_to_node",
          pos,
        ),
        uid_to_inputs_view=_ScopedOwnerView(
          self._uid_to_inputs,
          self._uid_inputs_owners,
          pos_map,
          self._records_by_id,
          self.input_uid_to_inputs,
          "uid_to_inputs",
          pos,
        ),
        node_rank_view=_ScopedOwnerView(
          self._node_rank, self._rank_owners, pos_map, self._records_by_id, self.input_node_rank, "node_rank", pos
        ),
        marginal_of_view=_ScopedOwnerView(
          self._marginal_of, self._marginal_owners, pos_map, self._records_by_id, {}, "marginal_of", pos
        ),
        output_paths_by_uid=self.output_paths_by_uid,
        sub_profiles=self._sub_profiles,
        active_sub_ids=self._active_sub_ids,
      )
      self._register_record(rec, pos_map)

    self.records = [self._records_by_id[id(s)] for s in body]
    self._cached_graph = None
    return True, len(to_lift)

  def relift_stmts(self, dirty_top_stmt_ids: set[int]) -> tuple[bool, int]:
    """Incrementally re-lift only the statements in ``dirty_top_stmt_ids`` (plus
    any downstream top-level statements reading values they define)."""
    return self.patch_stmts(dirty_top_stmt_ids=dirty_top_stmt_ids)

  def to_graph(self) -> AlgebraicGraph:
    """Assemble the canonical :class:`AlgebraicGraph` from incrementally maintained indices."""
    if self._cached_graph is not None:
      return self._cached_graph

    out_ids: list[str] = []
    for r in self.fn.results:
      uid = (
        r.buf.uid
        if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var)
        else (r.uid if isinstance(r, ir.Var) else -1)
      )
      nid = self._uid_to_node.get(uid)
      if nid is not None:
        out_ids.append(nid)

    # Assemble canonical, deterministically ordered relations directly from incremental indices.
    separables = sorted(
      (r for rels in self._separable_by_stmt.values() for r in rels),
      key=lambda r: (r.target, r.combine_op, r.factor_sources),
    )
    shared_rels = [SharedInputs(pair, srcs) for pair, srcs in sorted(self._shared_pairs.items())]
    equal_rels = sorted(
      (r for rels in self._equal_reduction_rels.values() for r in rels),
      key=lambda r: (r.root_source, r.elim_axes, r.nodes),
    )
    norm_set: dict[tuple[str, str, str, int, float], Normalized] = {}
    for rels in self._local_norm_by_stmt.values():
      for r in rels:
        norm_set[(r.target, r.source, r.op, r.axis, r.constant)] = r
    for rels in self._cross_norm_by_stmt.values():
      for r in rels:
        norm_set[(r.target, r.source, r.op, r.axis, r.constant)] = r
    norm_rels = [norm_set[k] for k in sorted(norm_set)]

    relations: tuple[AlgebraicRelation, ...] = tuple([*separables, *shared_rels, *equal_rels, *norm_rels])
    # Deterministic node ordering: inputs first, then active statement nodes in fn.body order.
    ordered_nodes: dict[str, AlgExpr] = {}
    for k in self.input_nodes:
      if k in self._nodes:
        ordered_nodes[k] = self._nodes[k]
    for rec in self.records:
      for k in rec.emitted_nodes:
        if k in self._nodes:
          ordered_nodes[k] = self._nodes[k]

    graph = AlgebraicGraph(nodes=ordered_nodes, outputs=tuple(out_ids), relations=relations)
    self._cached_graph = graph
    return graph


def lift_algebraic_graph(
  fn: ir.Function,
  input_leaves: list[tuple[str, Any, int]],
  output_paths_by_uid: dict[int, str],
) -> AlgebraicGraph:
  """Lift an elaborated ``ir.Function`` into its canonical :class:`AlgebraicGraph`."""
  return AlgebraicGraphState.build(fn, input_leaves, output_paths_by_uid).to_graph()


# ---------------------------------------------------------------------------
# Hierarchical BoundaryProfile & BoundaryAction classification
# ---------------------------------------------------------------------------


def _expr_fingerprint(e: ir.Expr) -> tuple:
  if isinstance(e, ir.Var):
    return ("V", e.uid, str(e.type))
  if isinstance(e, ir.Const):
    return ("C", e.value, str(e.type))
  if isinstance(e, ir.Prim):
    return ("P", e.op, str(e.type), tuple(_expr_fingerprint(a) for a in e.args))
  if isinstance(e, ir.Cast):
    return ("K", str(e.type), _expr_fingerprint(e.arg))
  if isinstance(e, ir.Load):
    return ("L", e.buf.uid if isinstance(e.buf, ir.Var) else None, _expr_fingerprint(e.index))
  if isinstance(e, ir.RtCall):
    return ("R", e.name, e.pure, tuple(_expr_fingerprint(a) for a in e.args))
  return (type(e).__name__, id(e))


def _subfunction_fingerprint(sub_fn: ir.Function, _seen: frozenset[int] = frozenset()) -> tuple:
  """Compact structural fingerprint of ``sub_fn`` to detect callee mutations across incremental patches."""
  if id(sub_fn) in _seen:
    return ("cycle", id(sub_fn))
  seen2 = _seen | {id(sub_fn)}
  stmt_sigs: list[tuple] = []
  for st in ir.walk_stmts(sub_fn.body):
    if isinstance(st, ir.CallSub):
      stmt_sigs.append(("CallSub", id(st), st.sub_idx, len(st.args), len(st.outs)))
    elif isinstance(st, ir.Store):
      stmt_sigs.append(
        ("Store", id(st), st.buf.uid if isinstance(st.buf, ir.Var) else None, _expr_fingerprint(st.value))
      )
    elif isinstance(st, ir.Assign):
      stmt_sigs.append(("Assign", id(st), st.var.uid, _expr_fingerprint(st.value)))
    elif isinstance(st, ir.IndexReduce):
      stmt_sigs.append(
        (
          "IndexReduce",
          id(st),
          tuple((f.op, _expr_fingerprint(f.value), _expr_fingerprint(f.combined)) for f in st.folds),
        )
      )
    elif isinstance(st, ir.IndexScatter):
      stmt_sigs.append(("IndexScatter", id(st), tuple(u.op for u in st.updates)))
    else:
      stmt_sigs.append((type(st).__name__, id(st)))
  res_sigs = tuple(
    ("A", r.buf.uid if isinstance(r.buf, ir.Var) else None) if isinstance(r, ir.ArrayResult) else _expr_fingerprint(r)
    for r in sub_fn.results
  )
  nested_sigs = tuple(_subfunction_fingerprint(ns, seen2) for ns in sub_fn.subfunctions)
  return (id(sub_fn), sub_fn.name, len(sub_fn.params), tuple(stmt_sigs), res_sigs, nested_sigs)


def _default_graph_io(fn: ir.Function) -> tuple[list[tuple[str, Any, int]], dict[int, str]]:
  input_leaves: list[tuple[str, Any, int]] = []
  for idx, p in enumerate(fn.params):
    if isinstance(p, ir.ArrayParam):
      name = p.buf.name or f"arg_{idx}"
      input_leaves.append((f"{name}#{p.buf.uid}", p, idx))
    elif isinstance(p, ir.Var):
      name = p.name or f"arg_{idx}"
      input_leaves.append((f"{name}#{p.uid}", p, idx))
  output_paths_by_uid: dict[int, str] = {}
  for idx, r in enumerate(fn.results):
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      output_paths_by_uid.setdefault(r.buf.uid, f"out_{idx}")
    elif isinstance(r, ir.Var):
      output_paths_by_uid.setdefault(r.uid, f"out_{idx}")
  return input_leaves, output_paths_by_uid


def _direct_inputs_of(node: AlgExpr) -> tuple[str, ...]:
  if isinstance(node, ReduceExpr):
    return node.direct_sources or node.sources
  if isinstance(node, MapExpr):
    return node.direct_sources or node.sources
  if isinstance(node, RecurrenceExpr):
    return node.direct_sources or node.sources
  if isinstance(node, ScatterExpr):
    return node.direct_sources or tuple(sorted(set(node.target_sources) | set(node.value_sources)))
  if isinstance(node, ExpandExpr):
    return node.direct_sources or tuple(sorted(set(node.count_sources) | set(node.emit_sources)))
  if isinstance(node, CallNode):
    return node.direct_sources or node.sources
  if isinstance(node, CondExpr):
    return node.cond_sources
  if isinstance(node, LoopExpr):
    return node.state_sources
  if isinstance(node, OpaqueOp):
    return node.sources
  return ()


def _find_exit_map_homomorphisms(sub_fn: ir.Function, out_uid: int) -> tuple[tuple[str, str], ...]:
  """Find the producing ``IndexMap`` for ``out_uid`` and probe its unary monoid homomorphisms."""
  for s in reversed(sub_fn.body):
    if isinstance(s, ir.IndexMap) and not s.ordered:
      reds = [t for t in s.body if isinstance(t, ir.IndexReduce)]
      local_defs = {t.var.uid: t.value for t in s.body if isinstance(t, ir.Assign)}
      for st in s.body:
        if isinstance(st, ir.Store) and isinstance(st.buf, ir.Var) and st.buf.uid == out_uid:
          val = st.value
          while isinstance(val, ir.Var) and val.uid in local_defs:
            val = local_defs[val.uid]
          if not reds:
            return _infer_map_homomorphisms(val, local_defs)
          # Fused epilogue after IndexReduce (e.g. `exp(x @ w)`): probe unary wrapper around fold result var!
          red_res_vars = {f.result.uid: f.result for r in reds for f in r.folds}
          if isinstance(val, ir.Prim) and len(val.args) == 1:
            inner = val.args[0]
            while isinstance(inner, ir.Var) and inner.uid in local_defs:
              inner = local_defs[inner.uid]
            if isinstance(inner, ir.Var) and inner.uid in red_res_vars:
              xv = ir.Var("hx", inner.type)
              return _probe_unary_expr_homomorphisms(ir.Prim(val.op, (xv,), val.type), xv)
          return ()
  return ()


def compute_boundary_profile(
  sub_fn: ir.Function,
  graph: AlgebraicGraph | None = None,
  *,
  _active_sub_ids: set[int] | None = None,
) -> BoundaryProfile:
  """Compute the hierarchical :class:`BoundaryProfile` for ``sub_fn``.

  Computes:
  * ``entry_frontier``: per-parameter entry consumer classification, mutability,
    fusibility, inferred combiner/semiring witnesses, and live fields.
  * ``exit_frontier``: per-return-value producer node kind, normalization /
    separability / homomorphism / combiner witnesses, and single-use peelability.
  * ``algebraic_signature``: post-specialization purity, mutation, and operator laws.
  * ``live_fields``: inter-procedural live field set per parameter.
  """
  active = set(_active_sub_ids) if _active_sub_ids else {id(sub_fn)}
  if graph is None:
    leaves, out_paths = _default_graph_io(sub_fn)
    graph = AlgebraicGraphState.build(sub_fn, leaves, out_paths, _active_sub_ids=active).to_graph()
  else:
    leaves, _ = _default_graph_io(sub_fn)

  sig = analyze_function_algebraic_signature(sub_fn)
  live_info = analyze_live_fields(sub_fn)
  live_map: dict[int, frozenset[int | str]] = {
    idx: (frozenset({0}) if idx in live_info.live_params else frozenset()) for idx in range(len(sub_fn.params))
  }

  # Build direct consumer map over graph nodes.
  consumers_of: dict[str, list[AlgExpr]] = defaultdict(list)
  for node in graph.nodes.values():
    if isinstance(node, (InputNode, CoordNode)):
      continue
    for src in _direct_inputs_of(node):
      consumers_of[src].append(node)

  normalized_targets = {r.target for r in graph.relations if isinstance(r, Normalized)}
  separable_targets = {r.target for r in graph.relations if isinstance(r, Separable)}

  # Count buffer reads in sub_fn.body to determine single-use peelability of exit outputs.
  buf_read_counts: dict[int, int] = defaultdict(int)
  for st in ir.walk_stmts(sub_fn.body):
    if isinstance(st, (ir.Alloc, ir.Release, ir.ReleaseScope, ir.Incref, ir.Comment)):
      continue
    if isinstance(st, ir.Store):
      for ex in (st.index, st.value):
        for v in ir.walk_expr(ex):
          if isinstance(v, ir.Var):
            buf_read_counts[v.uid] += 1
    else:
      for ex in ir.stmt_exprs(st):
        for v in ir.walk_expr(ex):
          if isinstance(v, ir.Var):
            buf_read_counts[v.uid] += 1

  # Match each formal parameter to its input node ID in `graph`.
  input_nodes_by_idx: dict[int, str] = {}
  if len(leaves) == len(sub_fn.params):
    for path, _p, idx in leaves:
      if path in graph.nodes:
        input_nodes_by_idx[idx] = path
  if len(input_nodes_by_idx) < len(sub_fn.params):
    # Caller supplied a custom `graph` whose InputNode paths may use friendly names.
    in_nids = [nid for nid, n in graph.nodes.items() if isinstance(n, InputNode)]
    for idx, p in enumerate(sub_fn.params):
      if idx in input_nodes_by_idx:
        continue
      pname = p.buf.name if isinstance(p, ir.ArrayParam) else p.name
      if pname in graph.nodes:
        input_nodes_by_idx[idx] = pname
      elif idx < len(in_nids):
        input_nodes_by_idx[idx] = in_nids[idx]

  # 1. Build EntryFrontier
  entry_ports: list[FrontierPort] = []
  res_uids = set(_result_uids(sub_fn))
  for idx, p in enumerate(sub_fn.params):
    pname = p.buf.name if isinstance(p, ir.ArrayParam) else p.name
    p_uid = p.buf.uid if isinstance(p, ir.ArrayParam) else p.uid
    in_nid = input_nodes_by_idx.get(idx)
    mutated = idx in live_info.written_buf_params or (isinstance(p, ir.ArrayParam) and bool(p.writes))
    is_live = idx in live_info.live_params
    lfields = live_map[idx]
    cons = consumers_of.get(in_nid, []) if in_nid is not None else []
    c_ids = tuple(c.node_id for c in cons)
    c_kinds = tuple(type(c).__name__ for c in cons)
    comb_laws = tuple(c.law for c in cons if isinstance(c, (ReduceExpr, RecurrenceExpr)) and c.law is not None)
    sr_laws = tuple(c.semiring for c in cons if isinstance(c, ReduceExpr) and c.semiring is not None)

    if mutated:
      role = "mutated"
      fusible = False
      peelable = False
      pure = False
    elif not is_live and not cons:
      role = "unused"
      fusible = False
      peelable = False
      pure = True
    elif not cons and p_uid in res_uids:
      role = "passthrough"
      fusible = True
      peelable = False
      pure = sig.pure
    elif cons and all(isinstance(c, MapExpr) and not c.ordered for c in cons):
      role = "map"
      fusible = sig.pure
      peelable = sig.pure and len(cons) == 1
      pure = sig.pure
    elif any(isinstance(c, ReduceExpr) for c in cons):
      role = "contraction" if sr_laws else "reduce"
      fusible = sig.pure
      peelable = False
      pure = sig.pure
    elif any(isinstance(c, ScatterExpr) for c in cons):
      role = "scatter"
      fusible = sig.pure
      peelable = False
      pure = sig.pure
    elif any(isinstance(c, RecurrenceExpr) for c in cons):
      role = "recurrence"
      fusible = sig.pure
      peelable = False
      pure = sig.pure
    elif any(isinstance(c, ExpandExpr) for c in cons):
      role = "expand"
      fusible = sig.pure
      peelable = False
      pure = sig.pure
    elif any(isinstance(c, CallNode) for c in cons):
      role = "call"
      nested_fusible = any(
        c.profile is not None and any(ep.fusible for ep in c.profile.entry_frontier)
        for c in cons
        if isinstance(c, CallNode)
      )
      fusible = sig.pure and nested_fusible
      peelable = False
      pure = sig.pure
    else:
      role = "opaque"
      fusible = False
      peelable = False
      pure = sig.pure

    entry_ports.append(
      FrontierPort(
        index=idx,
        name=pname,
        direction="entry",
        role=role,
        node_ids=c_ids,
        node_kinds=c_kinds,
        pure=pure,
        fusible=fusible,
        single_use=(len(cons) == 1),
        peelable=peelable,
        mutated=mutated,
        has_semiring=bool(sr_laws),
        combiner_laws=comb_laws,
        semiring_laws=sr_laws,
        live=is_live,
        live_fields=lfields,
      )
    )

  # 2. Build ExitFrontier
  exit_ports: list[FrontierPort] = []
  for k, r in enumerate(sub_fn.results):
    r_uid = (
      r.buf.uid
      if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var)
      else (r.uid if isinstance(r, ir.Var) else -1)
    )
    r_name = (
      r.buf.name
      if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var)
      else (r.name if isinstance(r, ir.Var) else f"out_{k}")
    )
    out_nid = graph.outputs[k] if k < len(graph.outputs) else None
    prod = graph.nodes.get(out_nid) if out_nid is not None else None

    is_norm = out_nid in normalized_targets if out_nid is not None else False
    is_sep = (out_nid in separable_targets if out_nid is not None else False) or (
      isinstance(prod, MapExpr) and prod.separable_op is not None
    )
    # Single-use inside sub_fn: no internal statements read r_uid (and no other graph node consumes out_nid).
    internal_reads = buf_read_counts.get(r_uid, 0) if r_uid >= 0 else 0
    graph_consumers = consumers_of.get(out_nid, []) if out_nid is not None else []
    single_use = (internal_reads == 0) and (len(graph_consumers) == 0)

    comb_laws: tuple[CoupledGroupLaw, ...] = ()
    sr_laws: tuple[SemiringLaw, ...] = ()
    homs: tuple[tuple[str, str], ...] = ()
    peelable = False
    fusible = False

    if isinstance(prod, InputNode):
      role = "passthrough"
      fusible = sig.pure
    elif isinstance(prod, MapExpr):
      role = "normalized" if is_norm else ("separable" if is_sep else "map")
      fusible = sig.pure and not prod.ordered
      peelable = sig.pure and not prod.ordered and single_use and not is_norm
      if r_uid >= 0:
        homs = prod.homomorphisms or _find_exit_map_homomorphisms(sub_fn, r_uid)
    elif isinstance(prod, ReduceExpr):
      role = "normalized" if is_norm else ("contraction" if prod.semiring is not None else "reduce")
      fusible = sig.pure
      if prod.law is not None:
        comb_laws = (prod.law,)
      if prod.semiring is not None:
        sr_laws = (prod.semiring,)
    elif isinstance(prod, RecurrenceExpr):
      role = "recurrence"
      fusible = sig.pure
      if prod.law is not None:
        comb_laws = (prod.law,)
    elif isinstance(prod, ScatterExpr):
      role = "scatter"
      fusible = False
    elif isinstance(prod, ExpandExpr):
      role = "expand"
      fusible = sig.pure
    elif isinstance(prod, CallNode):
      role = "call"
      fusible = sig.pure and prod.pure
    else:
      role = "opaque"
      fusible = False

    exit_ports.append(
      FrontierPort(
        index=k,
        name=r_name,
        direction="exit",
        role=role,
        node_ids=(out_nid,) if out_nid is not None else (),
        node_kinds=(type(prod).__name__,) if prod is not None else (),
        pure=sig.pure,
        fusible=fusible,
        single_use=single_use,
        peelable=peelable,
        is_normalized=is_norm,
        is_separable=is_sep,
        has_semiring=bool(sr_laws),
        combiner_laws=comb_laws,
        semiring_laws=sr_laws,
        homomorphisms=homs,
        live=True,
      )
    )

  return BoundaryProfile(
    entry_frontier=tuple(entry_ports),
    exit_frontier=tuple(exit_ports),
    algebraic_signature=sig,
    live_fields=live_map,
    name=sub_fn.name,
  )


def _has_cross_monoid_hom(homs: tuple[tuple[str, str], ...]) -> list[tuple[str, str]]:
  return [(a, b) for a, b in homs if a != b]


def _laws_compatible_monoid(law_a: CoupledGroupLaw | None, law_b: CoupledGroupLaw | None) -> bool:
  if law_a is None or law_b is None:
    return False
  if not (law_a.associative and law_a.commutative and law_b.associative and law_b.commutative):
    return False
  if law_a.canonical_op is not None and law_b.canonical_op is not None:
    return law_a.canonical_op == law_b.canonical_op
  return law_a.kind == law_b.kind


def classify_call_boundary(
  caller_graph: AlgebraicGraph,
  call_node: CallNode,
  sub_profile: BoundaryProfile,
) -> BoundaryAction:
  """Classify a :class:`CallNode` boundary against the finite rewrite axiom set.

  Evaluates ``(caller_producer, EntryFrontier)`` and ``(ExitFrontier, caller_consumer)``
  against:
  * Functor & map-reduce fusion (``Map ∘ Map``, ``Reduce ∘ Map``, ``Expand{0,1} → Reduce``)
  * ``Normalized``, ``EqualReduction``, ``SharedInputs``, ``Separable``
  * Inferred ``SemiringLaw`` and ``HomomorphismLaw`` witnesses

  Returns one of :class:`BoundaryAction`: ``"inline_cancel"``, ``"peel_exit"``,
  ``"peel_entry"``, or ``"inert"``.
  """
  if not sub_profile.algebraic_signature.pure or not call_node.pure:
    return BoundaryAction.INERT

  # Collect direct caller consumers of call_node.
  caller_consumers: list[AlgExpr] = []
  for node in caller_graph.nodes.values():
    if isinstance(node, (InputNode, CoordNode)) or node.node_id == call_node.node_id:
      continue
    if call_node.node_id in _direct_inputs_of(node):
      caller_consumers.append(node)

  # Map caller argument positions to their direct producer nodes (excluding raw InputNodes).
  entry_pairs: list[tuple[AlgExpr, FrontierPort]] = []
  for ep in sub_profile.entry_frontier:
    if ep.index < len(call_node.direct_arg_nodes):
      prod_nid = call_node.direct_arg_nodes[ep.index]
      if prod_nid is not None:
        prod = caller_graph.nodes.get(prod_nid)
        if prod is not None and not isinstance(prod, InputNode):
          entry_pairs.append((prod, ep))

  caller_separable = {r.target for r in caller_graph.relations if isinstance(r, Separable)}
  caller_normalized = {r.target for r in caller_graph.relations if isinstance(r, Normalized)}

  # 1. Check INLINE_CANCEL (deep cross-boundary algebraic cancellation, homomorphism pushdown,
  #    Normalized/Separable/Semiring/EqualReduction cross-boundary laws).
  for xp in sub_profile.exit_frontier:
    xp_cross_homs = _has_cross_monoid_hom(xp.homomorphisms)
    for cons in caller_consumers:
      # 1a. Normalized exit (e.g. softmax / row-normalized) into Map/Reduce (log(softmax), sum==1, FlashAttention P@V)
      if xp.is_normalized:
        if isinstance(cons, ReduceExpr):
          return BoundaryAction.INLINE_CANCEL
        if isinstance(cons, MapExpr) and _has_cross_monoid_hom(cons.homomorphisms):
          return BoundaryAction.INLINE_CANCEL
      # 1b. Separable exit into Reduce (rank-1 contraction factoring)
      if xp.is_separable and isinstance(cons, ReduceExpr):
        return BoundaryAction.INLINE_CANCEL
      # 1c. Dual homomorphism cancellation across Map -> Map (e.g. exp: add->mul into log: mul->add, neg/not involutions)
      if xp_cross_homs and isinstance(cons, MapExpr) and cons.homomorphisms:
        cons_hom_set = set(cons.homomorphisms)
        if any((out_op, in_op) in cons_hom_set for in_op, out_op in xp_cross_homs):
          return BoundaryAction.INLINE_CANCEL
      # 1d. Homomorphism pushdown across Map -> Reduce (e.g. prod(exp(x)) -> exp(sum(x)))
      if xp_cross_homs and isinstance(cons, ReduceExpr) and cons.law is not None and cons.law.canonical_op is not None:
        if any(out_op == cons.law.canonical_op for _in_op, out_op in xp_cross_homs):
          return BoundaryAction.INLINE_CANCEL
      # 1e. SemiringLaw contraction pushdown / reassociation across Reduce -> Reduce (e.g. (A@B).sum(), (A@B)@C)
      if xp.has_semiring and isinstance(cons, ReduceExpr):
        if cons.semiring is not None or (cons.law is not None and cons.law.associative and cons.law.commutative):
          return BoundaryAction.INLINE_CANCEL
      # 1f. EqualReduction / associative monoid flattening across Reduce -> Reduce
      if xp.combiner_laws and isinstance(cons, ReduceExpr) and cons.law is not None:
        if any(_laws_compatible_monoid(xlaw, cons.law) for xlaw in xp.combiner_laws):
          return BoundaryAction.INLINE_CANCEL
      # 1g. Reduce exit feeding homomorphic Map consumer (homomorphism pushdown out of reduce)
      if xp.combiner_laws and isinstance(cons, MapExpr) and cons.homomorphisms:
        for xlaw in xp.combiner_laws:
          if xlaw.canonical_op is not None and any(
            in_op == xlaw.canonical_op and in_op != out_op for in_op, out_op in cons.homomorphisms
          ):
            return BoundaryAction.INLINE_CANCEL

  for prod, ep in entry_pairs:
    if ep.mutated:
      continue
    # Caller Normalized / Separable / Semiring Reduce feeding entry Reduce/Contraction
    if ep.role in ("reduce", "contraction"):
      if prod.node_id in caller_normalized or prod.node_id in caller_separable:
        return BoundaryAction.INLINE_CANCEL
      if isinstance(prod, ReduceExpr):
        if prod.semiring is not None and (
          ep.has_semiring or any(lw.associative and lw.commutative for lw in ep.combiner_laws)
        ):
          return BoundaryAction.INLINE_CANCEL
        if prod.law is not None and any(_laws_compatible_monoid(prod.law, elaw) for elaw in ep.combiner_laws):
          return BoundaryAction.INLINE_CANCEL

  # 2. Check PEEL_EXIT (lightweight single-use exit Map skin feeding fusible caller consumer or next CallNode).
  for xp in sub_profile.exit_frontier:
    if not xp.peelable:
      continue
    for cons in caller_consumers:
      if isinstance(cons, MapExpr) and not cons.ordered:
        return BoundaryAction.PEEL_EXIT
      if isinstance(cons, (ReduceExpr, ScatterExpr, ExpandExpr, RecurrenceExpr)):
        return BoundaryAction.PEEL_EXIT
      if isinstance(cons, CallNode) and cons.profile is not None:
        if any(ep.fusible for ep in cons.profile.entry_frontier):
          return BoundaryAction.PEEL_EXIT

  # 3. Check PEEL_ENTRY (caller Map / Filter producer feeding fusible entry Map / Reduce / Contraction / Scatter).
  for prod, ep in entry_pairs:
    if not ep.fusible or ep.mutated:
      continue
    if isinstance(prod, MapExpr) and not prod.ordered:
      if ep.role in ("map", "reduce", "contraction", "scatter", "expand", "recurrence"):
        return BoundaryAction.PEEL_ENTRY
    if isinstance(prod, ExpandExpr) and prod.is_filter and ep.role in ("reduce", "contraction"):
      return BoundaryAction.PEEL_ENTRY

  # Also check SharedInputs: caller has a sibling Map/Reduce sharing sources with a peelable exit/entry skin.
  call_src_set = set(call_node.sources)
  if call_src_set:
    has_peelable_exit = any(xp.peelable for xp in sub_profile.exit_frontier)
    has_peelable_entry = any(ep.peelable for ep in sub_profile.entry_frontier)
    if has_peelable_exit or has_peelable_entry:
      for rel in caller_graph.relations:
        if isinstance(rel, SharedInputs) and call_node.node_id in rel.nodes:
          return BoundaryAction.PEEL_EXIT if has_peelable_exit else BoundaryAction.PEEL_ENTRY

  return BoundaryAction.INERT


def _detect_separable_2d(
  val: ir.Expr,
  defs: dict[int, ir.Expr],
  map_indices: tuple[ir.Var, ...],
  uid_to_node: Any,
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
  na = uid_to_node.get(a.buf.uid)
  nb = uid_to_node.get(b.buf.uid)
  if na is None or nb is None:
    return None, ()
  i0, i1 = map_indices[0].uid, map_indices[1].uid
  a_coords = {v.uid for v in ir.walk_expr(a.index) if isinstance(v, ir.Var) and v.uid in (i0, i1)}
  b_coords = {v.uid for v in ir.walk_expr(b.index) if isinstance(v, ir.Var) and v.uid in (i0, i1)}
  if len(a_coords) == 1 and len(b_coords) == 1 and a_coords != b_coords:
    return val.op, (na, nb)
  return None, ()


def _record_normalization_candidate(
  val: ir.Expr,
  defs: dict[int, ir.Expr],
  uid_to_node: Any,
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
    ):
      nn = uid_to_node.get(num.buf.uid)
      dn = uid_to_node.get(den.buf.uid)
      if nn is not None and dn is not None:
        div_out.append((out_nid, nn, dn))
  elif isinstance(v, ir.Prim) and v.op == "exp" and len(v.args) == 1:
    inner = resolve(v.args[0])
    if isinstance(inner, ir.Prim) and inner.op == "sub" and len(inner.args) == 2:
      lhs, rhs = resolve(inner.args[0]), resolve(inner.args[1])
      if (
        isinstance(lhs, ir.Load)
        and isinstance(rhs, ir.Load)
        and isinstance(lhs.buf, ir.Var)
        and isinstance(rhs.buf, ir.Var)
      ):
        ln = uid_to_node.get(lhs.buf.uid)
        rn = uid_to_node.get(rhs.buf.uid)
        if ln is not None and rn is not None:
          exp_out.append((out_nid, ln, rn))
