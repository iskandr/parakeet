"""Data-parallel streaming analysis, predicate pushdown, and algebraic StreamPlan execution (#765).

Classifies arbitrary ``@par.jit`` / IR functions operating over a
:class:`~parakeet.transforms.algebraic_graph.StreamedAxis` purely from
Parakeet's general :class:`~parakeet.transforms.algebraic_graph.AlgebraicGraph`
and inferred :class:`~parakeet.transforms.algebraic_properties.CoupledGroupLaw`
witness lattice (never a fixed aggregation allowlist), decomposing streaming
programs into ``(init, update_chunk, merge_states, finalize)`` plans:

* **Chunk-local streaming** (``Map`` / ``Expand`` / ``Filter``): ``O(chunk)`` RAM/VRAM.
* **Associative monoid reductions, folds & scatters** (``Reduce`` / ``Scatter``
  with ``Assoc`` / ``CommAssoc`` / ``CommAssocIdemp`` / ``RescaledMonoid`` /
  ``WitnessedMonoid`` / ``Semiring``): ``O(1)`` GPU-resident state (or VRAM-watermarked
  spillable ``GroupMap`` for dynamic-key grouped aggregations).
* **Associative prefix scans** (``Recur`` with associative combiner): GPU-resident
  running carry ``carry <- carry (+) chunk_scan(chunk_c)``.
* **Multi-pass vs. non-streamable static checks**: detects 2-pass statistics-then-map
  queries (e.g. z-score) requiring ``source.rewind()`` (raising
  :class:`NonRewindableStreamError` on one-shot pipes) and statically diagnoses
  globally blocking ops (e.g. global ``sort`` or arbitrary cross-chunk gather) via
  :class:`NonStreamableError`.
* **Unified column projection & conservative row-group predicate pushdown**:
  reuses :mod:`parakeet.transforms.live_fields` when available (and IR buffer
  reachability otherwise) to skip unread Parquet/Arrow columns and extracts
  conservative min/max :class:`PredicateClause` filters.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ..syntax import ir
from .algebraic_graph import (
  AlgebraicGraph,
  ExpandExpr,
  InputNode,
  MapExpr,
  OpaqueOp,
  RecurrenceExpr,
  ReduceExpr,
  ScatterExpr,
  StreamedAxis,
  lift_algebraic_graph,
)
from .algebraic_properties import CoupledGroupLaw

StreamMode = Literal[
  "chunk_local",
  "monoid_reduce",
  "prefix_scan",
  "two_pass",
  "external_spill",
  "non_streamable",
]


class NonStreamableError(ValueError):
  """Raised statically when an operation cannot stream over a :class:`StreamedAxis`."""

  def __init__(self, message: str, *, blocking_ops: Sequence[str] = ()) -> None:
    super().__init__(message)
    self.blocking_ops = tuple(blocking_ops)


class NonRewindableStreamError(ValueError):
  """Raised statically when a multi-pass query targets a non-rewindable stream source."""

  def __init__(self, message: str, *, required_passes: int = 2, pass1_nodes: Sequence[str] = ()) -> None:
    super().__init__(message)
    self.required_passes = required_passes
    self.pass1_nodes = tuple(pass1_nodes)


@dataclass(frozen=True)
class PredicateClause:
  """Conservative row-group min/max pruning predicate extracted from entry filter IR.

  Always evaluated conservatively against Parquet/Arrow row-group statistics:
  ``may_match_stats(min_val, max_val)`` returns ``False`` ONLY when it is
  mathematically impossible for any row in ``[min_val, max_val]`` to satisfy
  the clause.  The exact full predicate still executes inside the compiled kernel.
  """

  column: str
  op: Literal["eq", "ne", "lt", "le", "gt", "ge"]
  value: int | float

  def may_match_stats(self, min_val: int | float | None, max_val: int | float | None) -> bool:
    """Return ``False`` if a row group with ``[min_val, max_val]`` can be safely skipped."""
    if min_val is None or max_val is None:
      return True
    v = self.value
    if self.op == "eq":
      return min_val <= v <= max_val
    if self.op == "ne":
      return not (min_val == v and max_val == v)
    if self.op == "gt":
      return max_val > v
    if self.op == "ge":
      return max_val >= v
    if self.op == "lt":
      return min_val < v
    if self.op == "le":
      return min_val <= v
    return True


@dataclass(frozen=True)
class StreamStageSpec:
  """One decomposed streaming operator stage in a :class:`StreamPlan`."""

  node_id: str
  kind: Literal["map", "filter", "reduce", "scatter", "scan"]
  witness: str  # "ChunkLocal" | "Assoc" | "CommAssoc" | "CommAssocIdemp" | "RescaledMonoid" | "WitnessedArg" | "Semiring" | "Seq"
  uses_global_offset: bool = False
  dynamic_group_map: bool = False
  state_kind: str = "fixed"  # "none" | "fixed" | "carry" | "group_map"
  combiner_op: str | None = None


@dataclass(frozen=True)
class StreamPlan:
  """Analyzed data-parallel streaming plan over a :class:`StreamedAxis`."""

  mode: StreamMode
  num_passes: int
  stream_axis: StreamedAxis
  stages: tuple[StreamStageSpec, ...]
  live_columns: tuple[str, ...]
  predicate_clauses: tuple[PredicateClause, ...]
  blocking_ops: tuple[str, ...]
  streamed_params: tuple[str, ...]
  pass1_nodes: tuple[str, ...] = ()
  graph: AlgebraicGraph | None = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Witness Classification & IR Inspection Helpers (Zero Hardcoded Allowlists)
# ---------------------------------------------------------------------------


def _witness_label(
  law: CoupledGroupLaw | None, *, semiring: Any = None, fallback_op: str | None = None
) -> tuple[str, bool, bool]:
  """Return ``(witness_name, is_streamable, uses_global_offset)`` from an inferred law."""
  if law is not None:
    if law.kind == "rescaled_monoid" and law.associative:
      return ("RescaledMonoid", True, False)
    if law.kind == "witnessed_monoid" and law.associative:
      return ("WitnessedArg", True, True)
    if law.associative and law.commutative and law.idempotent:
      return ("CommAssocIdemp", True, False)
    if law.associative and law.commutative:
      return ("CommAssoc", True, False)
    if law.associative:
      return ("Assoc", True, False)
    return ("Seq", False, False)
  if semiring is not None:
    return ("Semiring", True, False)
  if fallback_op in ("argmax", "argmin"):
    return ("WitnessedArg", True, True)
  return ("Seq", False, False)


def _extract_param_buf_names(fn: ir.Function, column_names: Sequence[str] | None = None) -> dict[int, str]:
  """Map each input array buffer UID in ``fn.params`` to its logical column/parameter name."""
  buf_to_col: dict[int, str] = {}
  arr_idx = 0
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      if column_names is not None and arr_idx < len(column_names):
        col = str(column_names[arr_idx])
      else:
        col = p.buf.name.rsplit("_", 1)[0] if "_" in p.buf.name else p.buf.name
      buf_to_col[p.buf.uid] = col
      arr_idx += 1
  return buf_to_col


def _compute_live_columns(fn: ir.Function, buf_to_col: dict[int, str]) -> tuple[str, ...]:
  """Compute live input columns via unified inter-procedural ``LiveFields`` (#762 -> #765)."""
  # Prefer Phase 2A's unified inter-procedural LiveFields pass directly (handles CallSub + shape-only params)
  try:
    from .live_fields import analyze_live_fields  # type: ignore[import-not-found]

    info = analyze_live_fields(fn)
    ordered_lf: list[str] = []
    seen_lf: set[str] = set()
    for p_idx, p in enumerate(fn.params):
      if isinstance(p, ir.ArrayParam) and p.buf.uid in buf_to_col and info.is_buf_live(p_idx):
        col = buf_to_col[p.buf.uid]
        if col not in seen_lf:
          ordered_lf.append(col)
          seen_lf.add(col)
    return tuple(ordered_lf)
  except ImportError:
    pass

  # Direct IR reachability fallback when LiveFields module is absent
  used_uids: set[int] = set()

  def _scan_fn(f: ir.Function) -> None:
    for st in ir.walk_stmts(f.body):
      for ex in ir.stmt_exprs(st):
        for node in ir.walk_expr(ex):
          if isinstance(node, ir.Load) and isinstance(node.buf, ir.Var):
            used_uids.add(node.buf.uid)
          elif isinstance(node, ir.Var) and node.uid in buf_to_col:
            used_uids.add(node.uid)
      if isinstance(st, ir.Store) and isinstance(st.buf, ir.Var):
        used_uids.add(st.buf.uid)
      elif isinstance(st, ir.CallSub):
        for a in st.args:
          if isinstance(a, ir.Var) and a.uid in buf_to_col:
            used_uids.add(a.uid)
    for r in f.results:
      rb = r.buf if isinstance(r, ir.ArrayResult) else r
      if isinstance(rb, ir.Var) and rb.uid in buf_to_col:
        used_uids.add(rb.uid)

  _scan_fn(fn)
  ordered: list[str] = []
  seen: set[str] = set()
  for uid, col in buf_to_col.items():
    if uid in used_uids and col not in seen:
      ordered.append(col)
      seen.add(col)
  return tuple(ordered)


_FLIP_CMP: dict[str, Literal["eq", "ne", "lt", "le", "gt", "ge"]] = {
  "eq": "eq",
  "ne": "ne",
  "lt": "gt",
  "le": "ge",
  "gt": "lt",
  "ge": "le",
}


def _extract_predicate_clauses(fn: ir.Function, buf_to_col: dict[int, str]) -> tuple[PredicateClause, ...]:
  """Extract conservative ``col <cmp> const`` clauses from entry filter / where IR."""
  clauses: list[PredicateClause] = []
  seen: set[PredicateClause] = set()

  def _const_num(e: ir.Expr) -> int | float | None:
    if isinstance(e, ir.Cast):
      return _const_num(e.arg)
    if isinstance(e, ir.Const) and isinstance(e.value, (int, float)) and not isinstance(e.value, bool):
      return e.value
    return None

  def _col_load(e: ir.Expr, env: dict[int, ir.Expr]) -> str | None:
    if isinstance(e, ir.Cast):
      return _col_load(e.arg, env)
    if isinstance(e, ir.Var) and e.uid in env:
      return _col_load(env[e.uid], env)
    if isinstance(e, ir.Load) and isinstance(e.buf, ir.Var) and e.buf.uid in buf_to_col:
      return buf_to_col[e.buf.uid]
    return None

  def _visit_cond(cond: ir.Expr, env: dict[int, ir.Expr]) -> None:
    if isinstance(cond, ir.Var) and cond.uid in env:
      _visit_cond(env[cond.uid], env)
      return
    if isinstance(cond, ir.Prim):
      if cond.op in ("and", "bitand") and len(cond.args) == 2:
        _visit_cond(cond.args[0], env)
        _visit_cond(cond.args[1], env)
        return
      if cond.op in _FLIP_CMP and len(cond.args) == 2:
        lhs, rhs = cond.args
        c_lhs = _col_load(lhs, env)
        v_rhs = _const_num(rhs)
        if c_lhs is not None and v_rhs is not None:
          cl = PredicateClause(c_lhs, cond.op, v_rhs)  # type: ignore[arg-type]
          if cl not in seen:
            seen.add(cl)
            clauses.append(cl)
          return
        c_rhs = _col_load(rhs, env)
        v_lhs = _const_num(lhs)
        if c_rhs is not None and v_lhs is not None:
          cl = PredicateClause(c_rhs, _FLIP_CMP[cond.op], v_lhs)
          if cl not in seen:
            seen.add(cl)
            clauses.append(cl)

  for st in ir.walk_stmts(fn.body):
    local_env: dict[int, ir.Expr] = {}
    if isinstance(st, ir.IndexFilter):
      for b in st.body:
        if isinstance(b, ir.Assign):
          local_env[b.var.uid] = b.value
      _visit_cond(st.keep, local_env)
    elif isinstance(st, ir.IndexReduce) and st.where is not None:
      for b in st.body:
        if isinstance(b, ir.Assign):
          local_env[b.var.uid] = b.value
      _visit_cond(st.where, local_env)
    elif isinstance(st, ir.IndexMap):
      for b in st.body:
        if isinstance(b, ir.Assign):
          local_env[b.var.uid] = b.value
        elif (
          isinstance(b, ir.Store) and isinstance(b.value, ir.Prim) and b.value.op == "select" and len(b.value.args) == 3
        ):
          _visit_cond(b.value.args[0], local_env)
  return tuple(clauses)


def _index_stmt_combiner_laws(fn: ir.Function) -> dict[str, list[CoupledGroupLaw | None]]:
  """Analyze user-defined ``ir.Fold`` / ``ir.ScatterUpdate`` combiners via :func:`analyze_combiner_ir`."""
  from .algebraic_graph import _analyze_fold_law

  by_stmt_kind: dict[str, list[CoupledGroupLaw | None]] = {"reduce": [], "scatter": [], "scan": []}
  for st in ir.walk_stmts(fn.body):
    if isinstance(st, ir.IndexReduce):
      for f in st.folds:
        by_stmt_kind["reduce"].append(_analyze_fold_law(f, st.body))
    elif isinstance(st, ir.IndexScatter):
      for u in st.updates:
        if u.fold is not None:
          by_stmt_kind["scatter"].append(_analyze_fold_law(u.fold, st.body))
        elif u.associative:
          by_stmt_kind["scatter"].append(
            CoupledGroupLaw(
              leaf_paths=(u.buf.name,),
              kind="monoid",
              associative=bool(u.associative),
              commutative=bool(u.commutative),
              idempotent=u.op in ("min", "max", "bitand", "bitor"),
              canonical_op=u.op,
              proof_method="scatter_update_inferred",
            )
          )
        else:
          by_stmt_kind["scatter"].append(None)
    elif isinstance(st, ir.IndexScan):
      by_stmt_kind["scan"].append(_analyze_fold_law(st.fold, st.body))
  return by_stmt_kind


def _all_stmt_exprs(st: ir.Stmt) -> list[ir.Expr]:
  out: list[ir.Expr] = []
  for sub in ir.walk_stmts([st]):
    out.extend(ir.stmt_exprs(sub))
  return out


def _detect_cross_chunk_gather(fn: ir.Function, streamed_buf_uids: set[int]) -> list[str]:
  """Detect indirect/random indexing into a streamed buffer (e.g. ``x[idx[i]]``).

  Excludes monotone compacted index arrays produced by an in-function
  :class:`~parakeet.syntax.ir.IndexFilter`, which are strictly chunk-local.
  """
  filter_out_uids: set[int] = set()
  for st in ir.walk_stmts(fn.body):
    if isinstance(st, ir.IndexFilter) and isinstance(st.out, ir.Var):
      filter_out_uids.add(st.out.uid)

  def _is_nonfilter_load(e: ir.Expr) -> bool:
    return isinstance(e, ir.Load) and not (isinstance(e.buf, ir.Var) and e.buf.uid in filter_out_uids)

  blocking: list[str] = []
  for st in ir.walk_stmts(fn.body):
    if isinstance(st, ir.IndexMap):
      # Transitively track variables derived from any non-filter array Load inside this map body
      indirect_uids: set[int] = set()
      for b in ir.walk_stmts(st.body):
        if isinstance(b, ir.Assign):
          has_load = any(_is_nonfilter_load(x) for x in ir.walk_expr(b.value))
          uses_ind = any(isinstance(x, ir.Var) and x.uid in indirect_uids for x in ir.walk_expr(b.value))
          if has_load or uses_ind:
            indirect_uids.add(b.var.uid)
      for ex in _all_stmt_exprs(st):
        for node in ir.walk_expr(ex):
          if isinstance(node, ir.Load) and isinstance(node.buf, ir.Var) and node.buf.uid in streamed_buf_uids:
            if any(
              _is_nonfilter_load(sub) or (isinstance(sub, ir.Var) and sub.uid in indirect_uids)
              for sub in ir.walk_expr(node.index)
            ):
              blocking.append(f"cross_chunk_gather({node.buf.name})")
  return blocking


def _detect_two_pass_deps(fn: ir.Function, streamed_buf_uids: set[int]) -> list[str]:
  """Detect operators that read both a streamed input buffer and a scalar derived from an earlier streamed reduction."""
  reduced_uids: dict[int, str] = {}
  pass1_sources: list[str] = []

  def _expr_uses_bufs(exprs: Sequence[ir.Expr], target_uids: set[int]) -> bool:
    for ex in exprs:
      for node in ir.walk_expr(ex):
        if isinstance(node, ir.Load) and isinstance(node.buf, ir.Var) and node.buf.uid in target_uids:
          return True
    return False

  def _expr_reduced_deps(exprs: Sequence[ir.Expr]) -> list[str]:
    found: list[str] = []
    for ex in exprs:
      for node in ir.walk_expr(ex):
        if isinstance(node, ir.Var) and node.uid in reduced_uids:
          found.append(reduced_uids[node.uid])
    return found

  for st in fn.body:
    if isinstance(st, ir.Assign):
      deps = _expr_reduced_deps([st.value])
      if deps:
        reduced_uids[st.var.uid] = deps[0]
    elif isinstance(st, ir.IndexReduce):
      all_exprs = _all_stmt_exprs(st)
      reads_stream = _expr_uses_bufs(all_exprs, streamed_buf_uids)
      deps = _expr_reduced_deps(all_exprs)
      if reads_stream and deps:
        pass1_sources.extend(deps)
      if reads_stream:
        for f in st.folds:
          reduced_uids[f.result.uid] = f.result.name
          for c in f.carries:
            reduced_uids[c.result.uid] = c.result.name
    elif isinstance(st, (ir.IndexMap, ir.IndexFilter, ir.IndexExpand)):
      all_exprs = _all_stmt_exprs(st)
      if _expr_uses_bufs(all_exprs, streamed_buf_uids):
        deps = _expr_reduced_deps(all_exprs)
        if deps:
          pass1_sources.extend(deps)
  return list(dict.fromkeys(pass1_sources))


def _resolve_operator_ir(fn_or_spec: Any) -> ir.Function:
  """Accept either a pre-lowering ``ir.Function`` or a compiled :class:`Specialization`."""
  if isinstance(fn_or_spec, ir.Function):
    return fn_or_spec
  # If passed a Specialization, re-elaborate pre-lowering operator IR when available
  alg_src = getattr(fn_or_spec, "_algebra_source", None)
  if alg_src is not None:
    from ..frontend.elab import Elaborator, ElabState, Restart

    py_fn, names, options, leaf_shapes = alg_src
    state = ElabState()
    while True:
      try:
        elab = Elaborator(py_fn, (names, *fn_or_spec.keys), state, options, leaf_shapes=leaf_shapes).run()
        return elab.function
      except Restart:
        state.restarts += 1
        if state.restarts > 500:
          raise
  fn = getattr(fn_or_spec, "function", None)
  if isinstance(fn, ir.Function):
    return fn
  raise TypeError(f"analyze_stream_plan expects an ir.Function or Specialization, got {type(fn_or_spec).__name__}")


def _lift_function_graph(fn: ir.Function, column_names: Sequence[str] | None = None) -> AlgebraicGraph:
  input_leaves: list[tuple[str, Any, int]] = []
  arr_idx = 0
  for idx, p in enumerate(fn.params):
    if isinstance(p, ir.ArrayParam):
      if column_names is not None and arr_idx < len(column_names):
        pname = str(column_names[arr_idx])
      else:
        pname = p.buf.name.rsplit("_", 1)[0] if "_" in p.buf.name else p.buf.name
      arr_idx += 1
      input_leaves.append((pname, p, idx))
    elif isinstance(p, ir.Var):
      pname = p.name.rsplit("_", 1)[0] if "_" in p.name else p.name
      input_leaves.append((pname, p, idx))
  out_paths_by_uid: dict[int, str] = {}
  for idx, r in enumerate(fn.results):
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      out_paths_by_uid[r.buf.uid] = f"out_{idx}"
    elif isinstance(r, ir.Var):
      out_paths_by_uid[r.uid] = f"out_{idx}"
  return lift_algebraic_graph(fn, input_leaves, out_paths_by_uid)


def analyze_stream_plan(
  fn: ir.Function | Any,
  *,
  streamed_param_names: Sequence[str] | None = None,
  column_names: Sequence[str] | None = None,
  rewindable: bool = True,
  allow_external_spill: bool = False,
  raise_on_error: bool = True,
) -> StreamPlan:
  """Classify ``fn`` over a :class:`StreamedAxis` into an algebraic :class:`StreamPlan`.

  Infers associativity, commutativity, idempotence, rescaled monoids, witnessed
  ``argmax``/``argmin``, and semirings strictly from :class:`AlgebraicGraph` and
  :func:`analyze_combiner_ir` (never a hardcoded operator allowlist).
  """
  fn = _resolve_operator_ir(fn)
  graph = _lift_function_graph(fn, column_names=column_names)
  buf_to_col = _extract_param_buf_names(fn, column_names=column_names)
  live_cols = _compute_live_columns(fn, buf_to_col)
  pred_clauses = _extract_predicate_clauses(fn, buf_to_col)
  stream_axis = StreamedAxis(chunk_extent="n_c", rewindable=rewindable)

  # Identify streamed InputNodes
  input_nodes = [n for n in graph.nodes.values() if isinstance(n, InputNode)]
  if streamed_param_names is not None:
    wanted = set(streamed_param_names)
    streamed_inputs = [
      n for n in input_nodes if n.path in wanted or n.node_id in wanted or n.path.rsplit("_", 1)[0] in wanted
    ]
  else:
    streamed_inputs = [n for n in input_nodes if len(n.axes) >= 1]
  streamed_param_ids = tuple(n.path for n in streamed_inputs)

  # Map streamed buffer UIDs for cross-chunk gather detection
  streamed_buf_uids: set[int] = set()
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      base_n = p.buf.name.rsplit("_", 1)[0] if "_" in p.buf.name else p.buf.name
      if not streamed_param_names or p.buf.name in streamed_param_names or base_n in streamed_param_names:
        streamed_buf_uids.add(p.buf.uid)

  # Forward dataflow sets over graph.nodes:
  # - row_streamed: nodes still indexed by the StreamedAxis (per-row outputs)
  # - reduced_from_stream: compact scalar/state nodes produced by eliminating the StreamedAxis
  row_streamed: set[str] = {n.node_id for n in streamed_inputs}
  reduced_from_stream: set[str] = set()
  stages: list[StreamStageSpec] = []
  blocking_ops: list[str] = _detect_cross_chunk_gather(fn, streamed_buf_uids)
  pass1_nodes: list[str] = _detect_two_pass_deps(fn, streamed_buf_uids)
  needs_two_pass = bool(pass1_nodes)
  needs_spill = False
  has_scan = False
  has_reduce = False

  # Inspect scatter / scan combiners directly via analyze_combiner_ir as backup witness source
  ir_laws = _index_stmt_combiner_laws(fn)
  scatter_law_idx = 0
  scan_law_idx = 0

  for nid, node in graph.nodes.items():
    if isinstance(node, InputNode):
      continue

    if isinstance(node, MapExpr):
      srcs = set(node.sources)
      uses_rows = bool(srcs & row_streamed)
      uses_red = bool(srcs & reduced_from_stream)
      if uses_rows and uses_red:
        needs_two_pass = True
        pass1_nodes.extend(sorted(srcs & reduced_from_stream))
        row_streamed.add(nid)
        stages.append(StreamStageSpec(nid, "map", "ChunkLocal", state_kind="none"))
      elif uses_rows:
        row_streamed.add(nid)
        stages.append(StreamStageSpec(nid, "map", "ChunkLocal", state_kind="none"))
      elif uses_red:
        reduced_from_stream.add(nid)
      continue

    if isinstance(node, ExpandExpr):
      srcs = set(node.count_sources) | set(node.emit_sources)
      uses_rows = bool(srcs & row_streamed)
      uses_red = bool(srcs & reduced_from_stream)
      if uses_rows and uses_red:
        needs_two_pass = True
        pass1_nodes.extend(sorted(srcs & reduced_from_stream))
      if uses_rows:
        row_streamed.add(nid)
        stages.append(StreamStageSpec(nid, "filter" if node.is_filter else "map", "ChunkLocal", state_kind="none"))
      continue

    if isinstance(node, ReduceExpr):
      srcs = set(node.sources) | set(node.direct_sources)
      if srcs & row_streamed:
        witness, ok, uses_goff = _witness_label(node.law, semiring=node.semiring, fallback_op=node.op)
        if not ok:
          blocking_ops.append(f"non_associative_reduce({nid}, op={node.op})")
        else:
          has_reduce = True
          reduced_from_stream.add(nid)
          stages.append(
            StreamStageSpec(
              nid,
              "reduce",
              witness,
              uses_global_offset=uses_goff,
              state_kind="fixed",
              combiner_op=node.op,
            )
          )
      elif srcs & reduced_from_stream:
        reduced_from_stream.add(nid)
      continue

    if isinstance(node, ScatterExpr):
      srcs = set(node.target_sources) | set(node.value_sources)
      if srcs & row_streamed:
        # Infer scatter combiner associativity from IR (zero hardcoded allowlists)
        law = ir_laws["scatter"][scatter_law_idx] if scatter_law_idx < len(ir_laws["scatter"]) else None
        scatter_law_idx += 1
        witness, ok, uses_goff = _witness_label(law)
        if not ok:
          blocking_ops.append(f"non_associative_scatter({nid})")
        else:
          has_reduce = True
          reduced_from_stream.add(nid)
          is_dyn = not node.dst_size.isdigit() or int(node.dst_size) > 65536
          if is_dyn and allow_external_spill:
            needs_spill = True
          stages.append(
            StreamStageSpec(
              nid,
              "scatter",
              witness,
              uses_global_offset=uses_goff,
              dynamic_group_map=is_dyn,
              state_kind="group_map" if is_dyn else "fixed",
              combiner_op=node.ops[0] if node.ops else None,
            )
          )
      continue

    if isinstance(node, RecurrenceExpr):
      srcs = set(node.sources)
      if srcs & row_streamed:
        law = node.law
        if law is None and scan_law_idx < len(ir_laws["scan"]):
          law = ir_laws["scan"][scan_law_idx]
        scan_law_idx += 1
        witness, ok, _ = _witness_label(law)
        if not ok:
          blocking_ops.append(f"non_associative_recurrence({nid}, op={node.op})")
        else:
          has_scan = True
          row_streamed.add(nid)
          stages.append(
            StreamStageSpec(
              nid,
              "scan",
              witness,
              state_kind="carry",
              combiner_op=node.op,
            )
          )
      continue

    if isinstance(node, OpaqueOp):
      if set(node.sources) & row_streamed:
        blocking_ops.append(f"opaque_blocking_op({nid}: {node.name})")
      continue

  # Check raw IR for globally blocking sorts/argsorts on streamed arrays even if lowered outside OpaqueOp
  for st in ir.walk_stmts(fn.body):
    if isinstance(st, ir.RtCall):
      rname = str(getattr(st, "name", "") or "")
      if any(tok in rname.lower() for tok in ("sort", "argsort", "median", "quantile", "partition")):
        blocking_ops.append(f"global_blocking_rtcall({rname})")

  # Deduplicate blocking_ops preserving order
  blocking_uniq = tuple(dict.fromkeys(blocking_ops))
  pass1_uniq = tuple(dict.fromkeys(pass1_nodes))

  if blocking_uniq:
    plan = StreamPlan(
      mode="non_streamable",
      num_passes=0,
      stream_axis=stream_axis,
      stages=tuple(stages),
      live_columns=live_cols,
      predicate_clauses=pred_clauses,
      blocking_ops=blocking_uniq,
      streamed_params=streamed_param_ids,
      pass1_nodes=pass1_uniq,
      graph=graph,
    )
    if raise_on_error:
      raise NonStreamableError(
        f"Cannot stream function `{fn.name}` over StreamedAxis due to globally blocking op(s): "
        + ", ".join(blocking_uniq),
        blocking_ops=blocking_uniq,
      )
    return plan

  if needs_two_pass:
    if not rewindable and raise_on_error:
      raise NonRewindableStreamError(
        f"Query `{fn.name}` requires 2 passes over the StreamedAxis (Pass 1 reductions: "
        f"{', '.join(pass1_uniq)}), but the stream source is non-rewindable; "
        "use a rewindable Parquet/Arrow source or materialize explicitly.",
        required_passes=2,
        pass1_nodes=pass1_uniq,
      )
    mode: StreamMode = "two_pass"
    num_passes = 2
  elif needs_spill:
    mode = "external_spill"
    num_passes = 1
  elif has_scan:
    mode = "prefix_scan"
    num_passes = 1
  elif has_reduce:
    mode = "monoid_reduce"
    num_passes = 1
  else:
    mode = "chunk_local"
    num_passes = 1

  return StreamPlan(
    mode=mode,
    num_passes=num_passes,
    stream_axis=stream_axis,
    stages=tuple(stages),
    live_columns=live_cols,
    predicate_clauses=pred_clauses,
    blocking_ops=(),
    streamed_params=streamed_param_ids,
    pass1_nodes=pass1_uniq,
    graph=graph,
  )


# ---------------------------------------------------------------------------
# General Algebraic (init, update_chunk, merge_states, finalize) Combiners
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamingCombiner:
  """General user-defined streaming monoid ``(init, update_chunk, merge_states, finalize)``."""

  init: Callable[[], Any]
  update_chunk: Callable[[Any, Any, int], Any]
  merge_states: Callable[[Any, Any], Any]
  finalize: Callable[[Any], Any] = lambda s: s


def welford_combiner(col: str | None = None) -> StreamingCombiner:
  """Exact parallel associative Welford ``(count, mean, M2)`` variance/mean combiner."""

  def _init() -> tuple[int, float, float]:
    return (0, 0.0, 0.0)

  def _merge(a: tuple[int, float, float], b: tuple[int, float, float]) -> tuple[int, float, float]:
    na, ma, m2a = a
    nb, mb, m2b = b
    if na == 0:
      return b
    if nb == 0:
      return a
    n = na + nb
    delta = mb - ma
    mean = ma + delta * (nb / n)
    m2 = m2a + m2b + delta * delta * (na * nb / n)
    return (n, mean, m2)

  def _update(state: tuple[int, float, float], chunk: Any, _global_off: int) -> tuple[int, float, float]:
    arr = np.asarray(chunk[col] if col is not None else chunk, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
      return state
    mu = float(np.mean(arr))
    m2 = float(np.sum((arr - mu) ** 2))
    return _merge(state, (n, mu, m2))

  def _finalize(state: tuple[int, float, float]) -> tuple[float, float]:
    n, mean, m2 = state
    return (mean, m2 / n if n > 0 else 0.0)

  return StreamingCombiner(_init, _update, _merge, _finalize)


def logsumexp_combiner(col: str | None = None) -> StreamingCombiner:
  """Rescaled-monoid streaming ``logsumexp`` combiner ``(max_val, scaled_sum)``."""

  def _init() -> tuple[float, float]:
    return (-np.inf, 0.0)

  def _merge(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    ma, sa = a
    mb, sb = b
    if sa == 0.0:
      return b
    if sb == 0.0:
      return a
    m = ma if ma >= mb else mb
    return (m, sa * float(np.exp(ma - m)) + sb * float(np.exp(mb - m)))

  def _update(state: tuple[float, float], chunk: Any, _global_off: int) -> tuple[float, float]:
    arr = np.asarray(chunk[col] if col is not None else chunk, dtype=np.float64)
    if arr.size == 0:
      return state
    cm = float(np.max(arr))
    cs = float(np.sum(np.exp(arr - cm)))
    return _merge(state, (cm, cs))

  def _finalize(state: tuple[float, float]) -> float:
    m, s = state
    return float(m + np.log(s)) if s > 0.0 else float(-np.inf)

  return StreamingCombiner(_init, _update, _merge, _finalize)


def global_argmax_combiner(col: str | None = None) -> StreamingCombiner:
  """Exact global ``argmax`` witnessed monoid tracking ``(best_val, global_row_offset + local_idx)``."""

  def _init() -> tuple[float, int]:
    return (-np.inf, -1)

  def _merge(a: tuple[float, int], b: tuple[float, int]) -> tuple[float, int]:
    if a[1] < 0:
      return b
    if b[1] < 0:
      return a
    if b[0] > a[0] or (b[0] == a[0] and b[1] < a[1]):
      return b
    return a

  def _update(state: tuple[float, int], chunk: Any, global_off: int) -> tuple[float, int]:
    arr = np.asarray(chunk[col] if col is not None else chunk, dtype=np.float64)
    if arr.size == 0:
      return state
    local_i = int(np.argmax(arr))
    return _merge(state, (float(arr[local_i]), int(global_off) + local_i))

  return StreamingCombiner(_init, _update, _merge, lambda s: s)


def topk_combiner(k: int, col: str | None = None) -> StreamingCombiner:
  """Bounded Top-K associative combiner keeping at most ``k`` largest ``(val, global_idx)`` entries."""

  def _init() -> tuple[np.ndarray, np.ndarray]:
    return (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64))

  def _merge(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    vals = np.concatenate([a[0], b[0]])
    idxs = np.concatenate([a[1], b[1]])
    if vals.size <= k:
      order = np.lexsort((idxs, -vals))
      return (vals[order], idxs[order])
    order = np.lexsort((idxs, -vals))[:k]
    return (vals[order], idxs[order])

  def _update(state: tuple[np.ndarray, np.ndarray], chunk: Any, global_off: int) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(chunk[col] if col is not None else chunk, dtype=np.float64)
    n = arr.size
    if n == 0:
      return state
    idxs = np.arange(global_off, global_off + n, dtype=np.int64)
    if n > k:
      part = np.argpartition(-arr, k - 1)[:k]
      arr = arr[part]
      idxs = idxs[part]
    return _merge(state, (arr, idxs))

  return StreamingCombiner(_init, _update, _merge, lambda s: s)


def gram_matrix_combiner(x_cols: Sequence[str] | None = None, y_col: str | None = None) -> StreamingCombiner:
  """Out-of-core ``X.T @ X`` (and optional ``X.T @ y``) semiring combiner in ``O(d^2)`` memory."""

  def _init() -> Any:
    return None

  def _merge(a: Any, b: Any) -> Any:
    if a is None:
      return b
    if b is None:
      return a
    if y_col is not None:
      return (a[0] + b[0], a[1] + b[1])
    return a + b

  def _update(state: Any, chunk: Any, _global_off: int) -> Any:
    if x_cols is not None:
      x = np.column_stack([np.asarray(chunk[c], dtype=np.float64) for c in x_cols])
    else:
      x = np.asarray(chunk, dtype=np.float64)
    if x.shape[0] == 0:
      return state
    xtx = x.T @ x
    if y_col is not None:
      y = np.asarray(chunk[y_col], dtype=np.float64)
      cur = (xtx, x.T @ y)
    else:
      cur = xtx
    return _merge(state, cur)

  return StreamingCombiner(_init, _update, _merge, lambda s: s)


def stream_reduce(
  source: Iterable[Any],
  combiner: StreamingCombiner,
  *,
  engine: Any = None,
) -> Any:
  """Execute an associative :class:`StreamingCombiner` across ``source`` via 3-stage overlap."""
  from ..runtime.engine import get_execution_engine

  eng = engine if engine is not None else get_execution_engine()
  state, _stats = eng.run_streaming_3stage(
    source,
    init_state=combiner.init,
    update_chunk=combiner.update_chunk,
    merge_states=combiner.merge_states,
  )
  return combiner.finalize(state)


def stream_prefix_scan(
  source: Iterable[Any],
  *,
  chunk_scan: Callable[[Any], Any],
  apply_carry: Callable[[Any, Any], Any],
  extract_carry: Callable[[Any], Any],
) -> list[Any]:
  """Stream an associative prefix scan (``carry <- carry (+) chunk_scan(chunk_c)``)."""
  outputs: list[Any] = []
  carry: Any = None
  for item in source:
    chunk = item[0] if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], int) else item
    scanned = chunk_scan(chunk)
    if carry is not None:
      scanned = apply_carry(carry, scanned)
    if len(scanned) > 0:
      carry = extract_carry(scanned)
    outputs.append(scanned)
  return outputs


def stream_two_pass(
  source: Any,
  *,
  pass1_combiner: StreamingCombiner,
  pass2_chunk_map: Callable[[Any, Any, int], Any],
  engine: Any = None,
) -> list[Any]:
  """Execute an explicit 2-pass streaming query (e.g. z-score) requiring ``source.rewind()``."""
  if not getattr(source, "rewindable", False):
    raise NonRewindableStreamError(
      "Two-pass streaming query requires a rewindable stream source, but `source.rewindable` is False.",
      required_passes=2,
    )
  global_stats = stream_reduce(source, pass1_combiner, engine=engine)
  source.rewind()
  outputs: list[Any] = []
  for item in source:
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], int):
      chunk, goff = item
    else:
      chunk, goff = item, 0
    outputs.append(pass2_chunk_map(chunk, global_stats, goff))
  return outputs


__all__ = [
  "NonRewindableStreamError",
  "NonStreamableError",
  "PredicateClause",
  "StreamMode",
  "StreamPlan",
  "StreamStageSpec",
  "StreamingCombiner",
  "analyze_stream_plan",
  "global_argmax_combiner",
  "gram_matrix_combiner",
  "logsumexp_combiner",
  "stream_prefix_scan",
  "stream_reduce",
  "stream_two_pass",
  "topk_combiner",
  "welford_combiner",
]
