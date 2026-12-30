"""Data-parallel streaming analysis, predicate pushdown, and StreamPlan execution (#765).

Classifies arbitrary ``@par.jit`` / IR functions operating over a
:class:`~parakeet.transforms.algebraic_graph.StreamedAxis` purely from
Parakeet's general :class:`~parakeet.transforms.algebraic_graph.AlgebraicGraph`
and inferred :class:`~parakeet.transforms.algebraic_properties.CoupledGroupLaw`
witness lattice (never a fixed aggregation allowlist), decomposing streaming
programs into ``(init, update_chunk, merge_states, finalize)`` plans:

* **Chunk-local streaming** (``Map`` / ``Expand`` / ``Filter`` / inner-axis
  ``Reduce`` & ``Recur``): ``O(chunk)`` RAM/VRAM.
* **Associative monoid reductions, folds & scatters** (``Reduce`` / ``Scatter``
  eliminating the streamed axis with ``Assoc`` / ``CommAssoc`` / ``CommAssocIdemp`` /
  ``RescaledMonoid`` / ``WitnessedMonoid`` / ``Semiring``): ``O(1)`` GPU-resident
  state (or VRAM-watermarked spillable ``GroupMap`` for dynamic-key grouped aggregations).
* **Associative prefix scans** (``Recur`` with causal streamed axis and associative
  combiner): GPU-resident running carry ``carry <- carry (+) chunk_scan(chunk_c)``.
* **Multi-pass vs. non-streamable static checks**: detects 2-pass statistics-then-map
  queries (e.g. z-score) requiring ``source.rewind()`` (raising
  :class:`NonRewindableStreamError` on one-shot pipes) and statically diagnoses
  globally blocking ops (e.g. global ``sort``, cross-chunk gather, reversed/strided/shifted
  views, or fixed-row scalar loads) via :class:`NonStreamableError`.
* **Unified column projection & conservative row-group predicate pushdown**:
  uses :mod:`parakeet.transforms.live_fields` to skip unread Parquet/Arrow columns
  and extracts conservative min/max :class:`PredicateClause` filters proven
  necessary for every observable output and effect.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from ..ndtypes import BufType, ScalarType
from ..syntax import ir
from .algebraic_graph import (
  AlgebraicGraph,
  CallNode,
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
from .live_fields import analyze_live_fields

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

  def may_match_stats(
    self,
    min_val: int | float | None,
    max_val: int | float | None,
    *,
    has_nan: bool | None = None,
  ) -> bool:
    """Return ``False`` only if a row group with ``[min_val, max_val]`` cannot match.

    For floating-point inequality (``op == "ne"``), a NaN element always
    satisfies ``x != v``, so the group is pruned only when ``has_nan is False``
    (or exact integer bounds prove no NaNs are possible when ``has_nan is None``).
    """
    if min_val is None or max_val is None:
      return True
    v = self.value
    if (
      (isinstance(min_val, float) and math.isnan(min_val))
      or (isinstance(max_val, float) and math.isnan(max_val))
      or (isinstance(v, float) and math.isnan(v))
    ):
      return True
    if min_val > max_val:
      return True
    if self.op == "eq":
      return min_val <= v <= max_val
    if self.op == "ne":
      if has_nan is False:
        return not (min_val == v and max_val == v)
      return True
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
class StreamPassSpec:
  """One scheduled traversal pass over the :class:`StreamedAxis` (#845)."""

  pass_index: int
  kind: Literal["count", "reduce", "emit"]
  node_ids: tuple[str, ...] = ()
  has_checks_after: bool = False
  counts_rows: bool = False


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
  uses_global_extent: bool = False
  uses_global_positions: bool = False
  has_global_checks: bool = False
  passes: tuple[StreamPassSpec, ...] = ()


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
  """Compute live input columns via unified inter-procedural ``LiveFields`` plus metadata references."""
  info = analyze_live_fields(fn)
  used_uids: set[int] = set()
  for st in ir.walk_stmts(fn.body):
    for ex in ir.stmt_exprs(st):
      for node in ir.walk_expr(ex):
        if isinstance(node, ir.Var):
          used_uids.add(node.uid)
  for r in fn.results:
    if isinstance(r, ir.Var):
      used_uids.add(r.uid)
    elif isinstance(r, ir.ArrayResult):
      for ex in (r.offset, *r.shape, *r.strides):
        for node in ir.walk_expr(ex):
          if isinstance(node, ir.Var):
            used_uids.add(node.uid)
  ordered_lf: list[str] = []
  seen_lf: set[str] = set()
  for p_idx, p in enumerate(fn.params):
    if isinstance(p, ir.ArrayParam) and p.buf.uid in buf_to_col:
      meta_live = any(isinstance(d, ir.Var) and d.uid in used_uids for d in p.shape) or (
        isinstance(p.offset, ir.Var) and p.offset.uid in used_uids
      )
      if p.strides is not None:
        meta_live = meta_live or any(isinstance(s, ir.Var) and s.uid in used_uids for s in p.strides)
      if info.is_buf_live(p_idx) or meta_live:
        col = buf_to_col[p.buf.uid]
        if col not in seen_lf:
          ordered_lf.append(col)
          seen_lf.add(col)
  return tuple(ordered_lf)


_FLIP_CMP: dict[str, Literal["eq", "ne", "lt", "le", "gt", "ge"]] = {
  "eq": "eq",
  "ne": "ne",
  "lt": "gt",
  "le": "ge",
  "gt": "lt",
  "ge": "le",
}

_FLOAT_SIG_BITS: dict[str, int] = {
  "bfloat16": 8,
  "float16": 11,
  "float32": 24,
  "float64": 53,
}

_LOSSLESS_FLOAT_WIDEN: frozenset[tuple[str, str]] = frozenset(
  {
    ("float16", "float32"),
    ("float16", "float64"),
    ("bfloat16", "float32"),
    ("bfloat16", "float64"),
    ("float32", "float64"),
  }
)


def _is_lossless_order_preserving_cast(src_type: Any, dst_type: Any) -> bool:
  """Return True iff casting ``src_type -> dst_type`` is strictly lossless and order-preserving
  over the entire domain of ``src_type``."""
  if not isinstance(src_type, ScalarType) or not isinstance(dst_type, ScalarType):
    return False
  s = src_type.strong
  d = dst_type.strong
  if s.name == d.name:
    return True
  if s.kind == "i" and d.kind == "i":
    return d.bits >= s.bits
  if s.kind == "u" and d.kind == "u":
    return d.bits >= s.bits
  if s.kind == "u" and d.kind == "i":
    return d.bits > s.bits
  if s.kind == "f" and d.kind == "f":
    return (s.name, d.name) in _LOSSLESS_FLOAT_WIDEN
  if s.kind in ("i", "u") and d.kind == "f":
    sig_bits = _FLOAT_SIG_BITS.get(d.name)
    if sig_bits is None:
      return False
    req_bits = s.bits if s.kind == "u" else (s.bits - 1)
    return req_bits <= sig_bits
  return False


def _eval_const_num(e: ir.Expr) -> int | float | None:
  """Evaluate a numeric IR constant expression preserving exact int/float value."""
  if isinstance(e, ir.Const):
    if isinstance(e.value, bool):
      return None
    if isinstance(e.value, int):
      return int(e.value)
    if isinstance(e.value, float):
      return None if math.isnan(e.value) else float(e.value)
    return None
  if isinstance(e, ir.Cast):
    inner = _eval_const_num(e.arg)
    if inner is None:
      return None
    if not isinstance(e.type, ScalarType):
      return None
    dst = e.type.strong
    if _is_lossless_order_preserving_cast(e.arg.type, dst):
      return float(inner) if dst.kind == "f" else int(inner)
    # Narrowing/cross-kind cast on a constant: evaluate exact cast value if representable without wrap.
    try:
      if dst.kind == "f":
        val = float(np.dtype(dst.name).type(inner))
        return None if math.isnan(val) else val
      if dst.kind in ("i", "u") and isinstance(inner, int):
        info = np.iinfo(np.dtype(dst.name))
        if int(info.min) <= inner <= int(info.max):
          return int(inner)
    except Exception:  # noqa: BLE001
      return None
    return None
  return None


def _meet_guards(
  a: frozenset[PredicateClause] | None,
  b: frozenset[PredicateClause] | None,
) -> frozenset[PredicateClause] | None:
  """Lattice meet over row-group guards (``None`` = independent of stream; ``frozenset`` = required clauses)."""
  if a is None:
    return b
  if b is None:
    return a
  return a & b


def _extract_predicate_clauses(
  fn: ir.Function,
  buf_to_col: dict[int, str],
  streamed_buf_uids: set[int] | None = None,
) -> tuple[PredicateClause, ...]:
  """Extract conservative ``col <cmp> const`` clauses proven necessary for EVERY observable output and effect.

  Never extracts clauses from conditional value expressions (``IndexMap`` ``select`` /
  ``np.where``), only propagates comparisons across strictly lossless order-preserving
  casts, and intersects the guard sets across every observable output and effect.
  """
  if streamed_buf_uids is None:
    streamed_buf_uids = set(buf_to_col.keys())

  streamed_len_uids: set[int] = set()
  streamed_off_uids: set[int] = set()
  param_buf_uids: set[int] = set()
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      param_buf_uids.add(p.buf.uid)
      if p.buf.uid in streamed_buf_uids:
        if isinstance(p.offset, ir.Var):
          streamed_off_uids.add(p.offset.uid)
        if p.shape and isinstance(p.shape[0], ir.Var):
          streamed_len_uids.add(p.shape[0].uid)

  # Map each Var/buffer UID -> guard lattice value:
  #   None: does not depend on streamed rows
  #   frozenset[PredicateClause]: depends only on streamed rows satisfying ALL clauses in the set
  #   frozenset(): depends on unguarded streamed rows
  var_guard: dict[int, frozenset[PredicateClause] | None] = {}
  for uid in streamed_buf_uids:
    var_guard[uid] = frozenset()
  for uid in streamed_len_uids:
    var_guard[uid] = frozenset()

  # Track IndexFilter outputs: idx_buf_uid -> (count_uid, filter_clauses)
  filter_info: dict[int, tuple[int, frozenset[PredicateClause]]] = {}
  # Track 1D elementwise bool map expressions so unfused mask arrays still resolve cleanly
  buf_elem_expr: dict[int, tuple[ir.Var, ir.Expr, dict[int, ir.Expr]]] = {}
  # Preserve deterministic first-seen order of clauses
  clause_order: list[PredicateClause] = []
  clause_seen: set[PredicateClause] = set()

  def _record_clause(cl: PredicateClause) -> PredicateClause:
    if cl not in clause_seen:
      clause_seen.add(cl)
      clause_order.append(cl)
    return cl

  def _col_load_at(e: ir.Expr, env: dict[int, ir.Expr], target_idx_uid: int | None) -> str | None:
    if isinstance(e, ir.Cast):
      if not _is_lossless_order_preserving_cast(e.arg.type, e.type):
        return None
      return _col_load_at(e.arg, env, target_idx_uid)
    if isinstance(e, ir.Var) and e.uid in env:
      return _col_load_at(env[e.uid], env, target_idx_uid)
    if isinstance(e, ir.Load) and isinstance(e.buf, ir.Var) and e.buf.uid in buf_to_col:
      if target_idx_uid is not None:
        # Verify the load reads the current row index directly (not a constant/shifted row)
        if not _expr_uses_var(e.index, target_idx_uid, env):
          return None
      return buf_to_col[e.buf.uid]
    return None

  def _expr_uses_var(e: ir.Expr, target_uid: int, env: dict[int, ir.Expr], _seen: frozenset[int] = frozenset()) -> bool:
    if isinstance(e, ir.Var):
      if e.uid == target_uid:
        return True
      if e.uid in env and e.uid not in _seen:
        return _expr_uses_var(env[e.uid], target_uid, env, _seen | {e.uid})
      return False
    if isinstance(e, ir.Cast):
      return _expr_uses_var(e.arg, target_uid, env, _seen)
    if isinstance(e, ir.Prim):
      return any(_expr_uses_var(a, target_uid, env, _seen) for a in e.args)
    return False

  def _extract_conjuncts(
    cond: ir.Expr, env: dict[int, ir.Expr], target_idx_uid: int | None, _depth: int = 0
  ) -> frozenset[PredicateClause]:
    if _depth > 16:
      return frozenset()
    if isinstance(cond, ir.Var) and cond.uid in env:
      return _extract_conjuncts(env[cond.uid], env, target_idx_uid, _depth + 1)
    if isinstance(cond, ir.Load) and isinstance(cond.buf, ir.Var) and cond.buf.uid in buf_elem_expr:
      m_idx, m_expr, m_env = buf_elem_expr[cond.buf.uid]
      if target_idx_uid is None or _expr_uses_var(cond.index, target_idx_uid, env):
        return _extract_conjuncts(m_expr, m_env, m_idx.uid, _depth + 1)
      return frozenset()
    if isinstance(cond, ir.Prim):
      if cond.op in ("and", "bitand") and len(cond.args) == 2:
        return _extract_conjuncts(cond.args[0], env, target_idx_uid, _depth + 1) | _extract_conjuncts(
          cond.args[1], env, target_idx_uid, _depth + 1
        )
      if cond.op in _FLIP_CMP and len(cond.args) == 2:
        lhs, rhs = cond.args
        c_lhs = _col_load_at(lhs, env, target_idx_uid)
        v_rhs = _eval_const_num(rhs)
        if c_lhs is not None and v_rhs is not None:
          return frozenset({_record_clause(PredicateClause(c_lhs, cond.op, v_rhs))})  # type: ignore[arg-type]
        c_rhs = _col_load_at(rhs, env, target_idx_uid)
        v_lhs = _eval_const_num(lhs)
        if c_rhs is not None and v_lhs is not None:
          return frozenset({_record_clause(PredicateClause(c_rhs, _FLIP_CMP[cond.op], v_lhs))})
    return frozenset()

  def _is_filter_indexed(
    index_expr: ir.Expr,
    local_env: dict[int, ir.Expr],
    loop_idx_uids: set[int],
    matching_filter_uids: dict[int, frozenset[PredicateClause]],
  ) -> frozenset[PredicateClause] | None:
    """If ``index_expr`` addresses axis 0 through a matching ``IndexFilter`` index buffer,
    return that filter's guard clauses; otherwise ``None``."""
    found: list[frozenset[PredicateClause]] = []

    def _walk(e: ir.Expr, seen: frozenset[int]) -> None:
      if isinstance(e, ir.Var):
        if e.uid in local_env and e.uid not in seen:
          _walk(local_env[e.uid], seen | {e.uid})
        return
      if isinstance(e, ir.Cast):
        _walk(e.arg, seen)
        return
      if isinstance(e, ir.Load) and isinstance(e.buf, ir.Var) and e.buf.uid in matching_filter_uids:
        if any(_expr_uses_var(e.index, lu, local_env) for lu in loop_idx_uids):
          found.append(matching_filter_uids[e.buf.uid])
        return
      if isinstance(e, ir.Prim):
        for a in e.args:
          _walk(a, seen)

    _walk(index_expr, frozenset())
    if not found:
      return None
    acc: frozenset[PredicateClause] | None = None
    for g in found:
      acc = _meet_guards(acc, g)
    return acc

  def _expr_guard(
    expr: ir.Expr,
    local_env: dict[int, ir.Expr],
    loop_idx_uids: set[int],
    matching_filter_uids: dict[int, frozenset[PredicateClause]],
    *,
    where_guard: frozenset[PredicateClause] | None = None,
  ) -> frozenset[PredicateClause] | None:
    g: frozenset[PredicateClause] | None = None
    for node in ir.walk_expr(expr):
      if isinstance(node, ir.Load) and isinstance(node.buf, ir.Var):
        buid = node.buf.uid
        if buid in streamed_buf_uids:
          fg = _is_filter_indexed(node.index, local_env, loop_idx_uids, matching_filter_uids)
          if fg is not None:
            g = _meet_guards(g, fg)
          elif where_guard is not None:
            g = _meet_guards(g, where_guard)
          else:
            g = _meet_guards(g, frozenset())
        elif buid in filter_info:
          g = _meet_guards(g, filter_info[buid][1])
        else:
          g = _meet_guards(g, var_guard.get(buid))
      elif isinstance(node, ir.Var):
        if node.uid in streamed_off_uids or node.uid in streamed_buf_uids or node.uid in loop_idx_uids:
          continue
        if node.uid in var_guard:
          g = _meet_guards(g, var_guard[node.uid])
    return g

  def _matching_filters_for_shape(shape_exprs: Sequence[ir.Expr]) -> dict[int, frozenset[PredicateClause]]:
    shape_uids = {d.uid for d in shape_exprs if isinstance(d, ir.Var)}
    return {f_buf_uid: f_clauses for f_buf_uid, (cnt_uid, f_clauses) in filter_info.items() if cnt_uid in shape_uids}

  observable_guards: list[frozenset[PredicateClause] | None] = []

  def _process_stmts(stmts: Sequence[ir.Stmt]) -> None:
    for st in stmts:
      if isinstance(st, ir.Assign):
        if isinstance(st.value, ir.RtCall) and not st.value.pure:
          observable_guards.append(frozenset())
        g = _expr_guard(st.value, {}, set(), {})
        var_guard[st.var.uid] = g
        continue

      if isinstance(st, ir.IndexFilter):
        local_env: dict[int, ir.Expr] = {}
        for b in st.body:
          if isinstance(b, ir.Assign):
            local_env[b.var.uid] = b.value
        base_g = var_guard.get(st.n.uid) if isinstance(st.n, ir.Var) else None
        clauses = _extract_conjuncts(st.keep, local_env, st.index.uid)
        combined = (base_g if base_g is not None else frozenset()) | clauses
        if isinstance(st.out, ir.Var):
          filter_info[st.out.uid] = (st.count.uid, combined)
          var_guard[st.out.uid] = combined
        var_guard[st.count.uid] = combined
        continue

      if isinstance(st, ir.IndexReduce):
        local_env = {b.var.uid: b.value for b in st.body if isinstance(b, ir.Assign)}
        loop_uids = {v.uid for v in st.index}
        mf = _matching_filters_for_shape(st.shape)
        wg: frozenset[PredicateClause] | None = None
        if st.where is not None and len(st.index) == 1:
          wc = _extract_conjuncts(st.where, local_env, st.index[0].uid)
          if wc:
            wg = wc
        # Shape guard: if reducing over filtered nnz, inherits filter guard; if over unguarded n0 without where, unguarded
        g: frozenset[PredicateClause] | None = None
        for d in st.shape:
          if isinstance(d, ir.Var) and d.uid in var_guard:
            if d.uid in streamed_len_uids and wg is not None:
              g = _meet_guards(g, wg)
            else:
              g = _meet_guards(g, var_guard[d.uid])
        for b in ir.walk_stmts(st.body):
          for ex in ir.stmt_exprs(b):
            g = _meet_guards(g, _expr_guard(ex, local_env, loop_uids, mf, where_guard=wg))
        for f in st.folds:
          g = _meet_guards(g, _expr_guard(f.value, local_env, loop_uids, mf, where_guard=wg))
          var_guard[f.result.uid] = g
          for c in f.carries:
            g = _meet_guards(g, _expr_guard(c.value, local_env, loop_uids, mf, where_guard=wg))
            var_guard[c.result.uid] = g
        continue

      if isinstance(st, ir.IndexMap):
        local_env = {b.var.uid: b.value for b in st.body if isinstance(b, ir.Assign)}
        loop_uids = {v.uid for v in st.index}
        mf = _matching_filters_for_shape(st.shape)
        # First handle nested IndexReduce or IndexScan inside IndexMap
        stmt_g: frozenset[PredicateClause] | None = None
        for d in st.shape:
          if isinstance(d, ir.Var) and d.uid in var_guard:
            stmt_g = _meet_guards(stmt_g, var_guard[d.uid])
        for b in st.body:
          if isinstance(b, ir.IndexReduce):
            r_env = {**local_env, **{rb.var.uid: rb.value for rb in b.body if isinstance(rb, ir.Assign)}}
            r_loops = loop_uids | {v.uid for v in b.index}
            r_mf = {**mf, **_matching_filters_for_shape(b.shape)}
            r_wg: frozenset[PredicateClause] | None = None
            if b.where is not None and len(b.index) == 1:
              wc = _extract_conjuncts(b.where, r_env, b.index[0].uid)
              if wc:
                r_wg = wc
            rg = stmt_g
            for rb in ir.walk_stmts(b.body):
              for ex in ir.stmt_exprs(rb):
                rg = _meet_guards(rg, _expr_guard(ex, r_env, r_loops, r_mf, where_guard=r_wg))
            for f in b.folds:
              rg = _meet_guards(rg, _expr_guard(f.value, r_env, r_loops, r_mf, where_guard=r_wg))
              var_guard[f.result.uid] = rg
              for c in f.carries:
                var_guard[c.result.uid] = rg
          elif isinstance(b, ir.IndexScan):
            s_env = {**local_env, **{sb.var.uid: sb.value for sb in b.body if isinstance(sb, ir.Assign)}}
            s_loops = loop_uids | {b.index.uid}
            sg = stmt_g
            for sb in ir.walk_stmts([*b.body, *b.emit]):
              for ex in ir.stmt_exprs(sb):
                sg = _meet_guards(sg, _expr_guard(ex, s_env, s_loops, mf))
            for em in b.emit:
              if isinstance(em, ir.Store) and isinstance(em.buf, ir.Var):
                var_guard[em.buf.uid] = _meet_guards(var_guard.get(em.buf.uid), sg)
                if em.buf.uid in param_buf_uids:
                  observable_guards.append(sg)
          elif isinstance(b, ir.Store) and isinstance(b.buf, ir.Var):
            sg = _meet_guards(stmt_g, _expr_guard(b.value, local_env, loop_uids, mf))
            sg = _meet_guards(sg, _expr_guard(b.index, local_env, loop_uids, mf))
            for assign_b in st.body:
              if isinstance(assign_b, ir.Assign):
                sg = _meet_guards(sg, _expr_guard(assign_b.value, local_env, loop_uids, mf))
            var_guard[b.buf.uid] = _meet_guards(var_guard.get(b.buf.uid), sg)
            if b.buf.uid in param_buf_uids:
              observable_guards.append(sg)
            if len(st.index) == 1 and isinstance(b.index, ir.Var) and b.index.uid == st.index[0].uid:
              buf_elem_expr[b.buf.uid] = (st.index[0], b.value, local_env)
          elif isinstance(b, ir.Check):
            cg = _meet_guards(stmt_g, _expr_guard(b.cond, local_env, loop_uids, mf))
            for a in b.args:
              cg = _meet_guards(cg, _expr_guard(a, local_env, loop_uids, mf))
            observable_guards.append(cg)
        continue

      if isinstance(st, ir.IndexScan):
        local_env = {b.var.uid: b.value for b in st.body if isinstance(b, ir.Assign)}
        loop_uids = {st.index.uid}
        mf = _matching_filters_for_shape((st.n,))
        sg = var_guard.get(st.n.uid) if isinstance(st.n, ir.Var) else None
        for sub in ir.walk_stmts([*st.body, *st.emit]):
          for ex in ir.stmt_exprs(sub):
            sg = _meet_guards(sg, _expr_guard(ex, local_env, loop_uids, mf))
        for em in st.emit:
          if isinstance(em, ir.Store) and isinstance(em.buf, ir.Var):
            var_guard[em.buf.uid] = _meet_guards(var_guard.get(em.buf.uid), sg)
            if em.buf.uid in param_buf_uids:
              observable_guards.append(sg)
        continue

      if isinstance(st, ir.IndexScatter):
        local_env = {b.var.uid: b.value for b in st.body if isinstance(b, ir.Assign)}
        loop_uids = {v.uid for v in st.index}
        mf = _matching_filters_for_shape(st.shape)
        wg = None
        if st.where is not None and len(st.index) == 1:
          wc = _extract_conjuncts(st.where, local_env, st.index[0].uid)
          if wc:
            wg = wc
        sg: frozenset[PredicateClause] | None = None
        for d in st.shape:
          if isinstance(d, ir.Var) and d.uid in var_guard:
            sg = _meet_guards(sg, wg if (d.uid in streamed_len_uids and wg is not None) else var_guard[d.uid])
        for sub in ir.walk_stmts([st]):
          for ex in ir.stmt_exprs(sub):
            sg = _meet_guards(sg, _expr_guard(ex, local_env, loop_uids, mf, where_guard=wg))
        for u in st.updates:
          if isinstance(u.buf, ir.Var):
            var_guard[u.buf.uid] = _meet_guards(var_guard.get(u.buf.uid), sg)
            if u.buf.uid in param_buf_uids:
              observable_guards.append(sg)
        continue

      if isinstance(st, ir.IndexExpand):
        mf = _matching_filters_for_shape((st.n,))
        eg = var_guard.get(st.n.uid) if isinstance(st.n, ir.Var) else None
        for sub in ir.walk_stmts([st]):
          for ex in ir.stmt_exprs(sub):
            eg = _meet_guards(eg, _expr_guard(ex, {}, {st.index.uid}, mf))
        for buf, _ in st.values:
          var_guard[buf.uid] = _meet_guards(var_guard.get(buf.uid), eg)
        var_guard[st.offsets.uid] = _meet_guards(var_guard.get(st.offsets.uid), eg)
        continue

      if isinstance(st, ir.CallSub):
        cg: frozenset[PredicateClause] | None = None
        for a in st.args:
          if isinstance(a, ir.Var) and a.uid in streamed_buf_uids:
            cg = _meet_guards(cg, frozenset())
          else:
            cg = _meet_guards(cg, _expr_guard(a, {}, set(), {}))
        for out_v in st.outs:
          var_guard[out_v.uid] = cg
        continue

      if isinstance(st, ir.Check):
        if _is_stream_shape_tautology(st.cond, streamed_len_uids, {}):
          continue
        cg = _expr_guard(st.cond, {}, set(), {})
        for a in st.args:
          cg = _meet_guards(cg, _expr_guard(a, {}, set(), {}))
        observable_guards.append(cg)
        continue

      if isinstance(st, ir.Store) and isinstance(st.buf, ir.Var):
        sg = _meet_guards(_expr_guard(st.value, {}, set(), {}), _expr_guard(st.index, {}, set(), {}))
        var_guard[st.buf.uid] = _meet_guards(var_guard.get(st.buf.uid), sg)
        if st.buf.uid in param_buf_uids:
          observable_guards.append(sg)
        continue

      if isinstance(st, ir.If):
        _process_stmts(st.then)
        _process_stmts(st.orelse)
        continue

      if isinstance(st, (ir.ForRange, ir.While)):
        _process_stmts(st.body)
        continue

  _process_stmts(fn.body)

  for r in fn.results:
    if isinstance(r, ir.ArrayResult):
      rg: frozenset[PredicateClause] | None = var_guard.get(r.buf.uid) if isinstance(r.buf, ir.Var) else None
      for d in r.shape:
        if isinstance(d, ir.Var) and d.uid in var_guard:
          rg = _meet_guards(rg, var_guard[d.uid])
      observable_guards.append(rg)
    elif isinstance(r, ir.Var):
      observable_guards.append(var_guard.get(r.uid))

  final_guard: frozenset[PredicateClause] | None = None
  for g in observable_guards:
    final_guard = _meet_guards(final_guard, g)

  if not final_guard:
    return ()
  return tuple(cl for cl in clause_order if cl in final_guard)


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


# ---------------------------------------------------------------------------
# Exact Symbolic Polynomial Address Analysis for Stream Locality (#778, #803)
# ---------------------------------------------------------------------------

_Poly = dict[tuple[tuple[Any, ...], ...], int]
_POLY_ZERO: _Poly = {}
_POLY_ONE: _Poly = {(): 1}


def _poly_const(c: int) -> _Poly:
  return {} if c == 0 else {(): int(c)}


def _poly_atom(atom: tuple[Any, ...]) -> _Poly:
  return {(atom,): 1}


def _poly_add(a: _Poly, b: _Poly, sign: int = 1) -> _Poly:
  out = dict(a)
  for k, v in b.items():
    nv = out.get(k, 0) + sign * v
    if nv == 0:
      out.pop(k, None)
    else:
      out[k] = nv
  return out


def _poly_mul(a: _Poly, b: _Poly) -> _Poly:
  if not a or not b:
    return {}
  out: _Poly = {}
  for ka, va in a.items():
    for kb, vb in b.items():
      k = tuple(sorted(ka + kb))
      nv = out.get(k, 0) + va * vb
      if nv == 0:
        out.pop(k, None)
      else:
        out[k] = nv
  return out


def _poly_prod(polys: Sequence[_Poly]) -> _Poly:
  acc = _POLY_ONE
  for p in polys:
    acc = _poly_mul(acc, p)
  return acc


def _expr_to_poly(
  expr: ir.Expr,
  defs: dict[int, ir.Expr],
  stop_uids: set[int],
  valid_filters: dict[int, tuple[int, _Poly]],
  active_loops: dict[int, _Poly],
  streamed_len_uids: set[int] | None = None,
  _depth: int = 0,
  _seen: frozenset[int] = frozenset(),
  unit_dim_uids: set[int] | None = None,
) -> _Poly:
  """Normalize an integer index expression into a canonical multivariate polynomial."""
  if _depth > 24:
    return _poly_atom(("opaque", id(expr)))
  if isinstance(expr, ir.Const):
    if isinstance(expr.value, bool):
      return _poly_const(int(expr.value))
    if isinstance(expr.value, int):
      return _poly_const(int(expr.value))
    return _poly_atom(("opaque_const", repr(expr.value)))
  if isinstance(expr, ir.Cast):
    if isinstance(expr.type, ScalarType) and expr.type.kind in "iu":
      return _expr_to_poly(
        expr.arg, defs, stop_uids, valid_filters, active_loops, streamed_len_uids, _depth + 1, _seen, unit_dim_uids
      )
    return _poly_atom(("opaque_cast", id(expr)))
  if isinstance(expr, ir.Var):
    if unit_dim_uids and expr.uid in unit_dim_uids:
      return _POLY_ONE
    if streamed_len_uids and expr.uid in streamed_len_uids:
      return _poly_atom(("stream_n0",))
    if expr.uid not in stop_uids and expr.uid in defs and expr.uid not in _seen:
      return _expr_to_poly(
        defs[expr.uid],
        defs,
        stop_uids,
        valid_filters,
        active_loops,
        streamed_len_uids,
        _depth + 1,
        _seen | {expr.uid},
        unit_dim_uids,
      )
    return _poly_atom(("v", expr.uid))
  if isinstance(expr, ir.Load):
    if isinstance(expr.buf, ir.Var) and expr.buf.uid in valid_filters:
      nnz_uid, _src_ext = valid_filters[expr.buf.uid]
      idx_p = _expr_to_poly(
        expr.index, defs, stop_uids, valid_filters, active_loops, streamed_len_uids, _depth + 1, _seen, unit_dim_uids
      )
      if len(idx_p) == 1:
        (mon, coeff) = next(iter(idx_p.items()))
        if coeff == 1 and len(mon) == 1 and mon[0][0] == "v":
          lv_uid = mon[0][1]
          lv_ext = active_loops.get(lv_uid)
          if lv_ext is not None and lv_ext == _poly_atom(("v", nnz_uid)):
            return _poly_atom(("filt", expr.buf.uid, lv_uid))
    return _poly_atom(("opaque_load", id(expr)))
  if isinstance(expr, ir.Prim):
    if expr.op == "add" and len(expr.args) == 2:
      return _poly_add(
        _expr_to_poly(
          expr.args[0],
          defs,
          stop_uids,
          valid_filters,
          active_loops,
          streamed_len_uids,
          _depth + 1,
          _seen,
          unit_dim_uids,
        ),
        _expr_to_poly(
          expr.args[1],
          defs,
          stop_uids,
          valid_filters,
          active_loops,
          streamed_len_uids,
          _depth + 1,
          _seen,
          unit_dim_uids,
        ),
        1,
      )
    if expr.op == "sub" and len(expr.args) == 2:
      return _poly_add(
        _expr_to_poly(
          expr.args[0],
          defs,
          stop_uids,
          valid_filters,
          active_loops,
          streamed_len_uids,
          _depth + 1,
          _seen,
          unit_dim_uids,
        ),
        _expr_to_poly(
          expr.args[1],
          defs,
          stop_uids,
          valid_filters,
          active_loops,
          streamed_len_uids,
          _depth + 1,
          _seen,
          unit_dim_uids,
        ),
        -1,
      )
    if expr.op == "neg" and len(expr.args) == 1:
      return _poly_add(
        _POLY_ZERO,
        _expr_to_poly(
          expr.args[0],
          defs,
          stop_uids,
          valid_filters,
          active_loops,
          streamed_len_uids,
          _depth + 1,
          _seen,
          unit_dim_uids,
        ),
        -1,
      )
    if expr.op == "mul" and len(expr.args) == 2:
      return _poly_mul(
        _expr_to_poly(
          expr.args[0],
          defs,
          stop_uids,
          valid_filters,
          active_loops,
          streamed_len_uids,
          _depth + 1,
          _seen,
          unit_dim_uids,
        ),
        _expr_to_poly(
          expr.args[1],
          defs,
          stop_uids,
          valid_filters,
          active_loops,
          streamed_len_uids,
          _depth + 1,
          _seen,
          unit_dim_uids,
        ),
      )
    # Non-linear / clamping primitives (min, max, floordiv, select, mod, etc.) stay opaque
    return _poly_atom(("opaque_prim", expr.op, id(expr)))
  return _poly_atom(("opaque", id(expr)))


def _expr_has_nonfilter_load(
  expr: ir.Expr,
  defs: dict[int, ir.Expr],
  valid_filters: dict[int, tuple[int, _Poly]],
  _seen: frozenset[int] = frozenset(),
) -> bool:
  """Return True if ``expr`` transitively depends on any array ``Load`` other than a valid ``IndexFilter`` index."""
  if isinstance(expr, ir.Load):
    if isinstance(expr.buf, ir.Var) and expr.buf.uid in valid_filters:
      return _expr_has_nonfilter_load(expr.index, defs, valid_filters, _seen)
    return True
  if isinstance(expr, ir.Var):
    if expr.uid in defs and expr.uid not in _seen:
      return _expr_has_nonfilter_load(defs[expr.uid], defs, valid_filters, _seen | {expr.uid})
    return False
  if isinstance(expr, ir.Cast):
    return _expr_has_nonfilter_load(expr.arg, defs, valid_filters, _seen)
  if isinstance(expr, ir.Prim):
    return any(_expr_has_nonfilter_load(a, defs, valid_filters, _seen) for a in expr.args)
  return False


@dataclass(frozen=True)
class _StreamBufMeta:
  """Symbolic axis-0 layout metadata for a streamed buffer inside an ``ir.Function``."""

  buf_uid: int
  name: str
  base_offset: _Poly
  axis0_extent: _Poly
  axis0_stride: _Poly
  rank: int


def _poly_has_opaque_load(p: _Poly) -> bool:
  return any(atom[0] == "opaque_load" for mon in p for atom in mon)


def _check_streamed_load(
  buf_name: str,
  meta: _StreamBufMeta,
  idx_poly: _Poly,
  active_loops: dict[int, _Poly],
  valid_filters: dict[int, tuple[int, _Poly]],
) -> tuple[str | None, tuple[Any, ...] | None]:
  """Verify a ``Load`` into streamed buffer ``meta`` accesses axis 0 locally with unit stride and zero shift.

  Returns ``(error_msg_or_None, streamed_coord_atom_or_None)``.
  """
  if _poly_has_opaque_load(idx_poly):
    return f"cross_chunk_gather({buf_name})", None

  # Identify which atoms in idx_poly correspond to active loop vars or valid filter loads
  streamed_coords_found: set[tuple[Any, ...]] = set()
  inner_loop_atoms: set[tuple[Any, ...]] = set()
  for mon in idx_poly:
    for atom in mon:
      if atom[0] == "filt":
        f_buf_uid = atom[1]
        if f_buf_uid in valid_filters and valid_filters[f_buf_uid][1] == meta.axis0_extent:
          streamed_coords_found.add(atom)
        else:
          return f"non_local_stream_access({buf_name})", None
      elif atom[0] == "v" and atom[1] in active_loops:
        lv_uid = atom[1]
        lv_ext = active_loops[lv_uid]
        if lv_ext == meta.axis0_extent:
          streamed_coords_found.add(atom)
        else:
          inner_loop_atoms.add(atom)

  if not streamed_coords_found:
    if not active_loops:
      return f"fixed_row_access({buf_name})", None
    return f"non_local_stream_access({buf_name})", None

  # Pick the streamed coordinate matching meta.axis0_stride (handles square matrices where inner dim != uid)
  matched_coord: tuple[Any, ...] | None = None
  for coord in sorted(streamed_coords_found):
    coeff_poly: _Poly = {}
    ok_linear = True
    for mon, c in idx_poly.items():
      cnt = mon.count(coord)
      if cnt > 1:
        ok_linear = False
        break
      if cnt == 1:
        rem = list(mon)
        rem.remove(coord)
        rem_t = tuple(rem)
        # Coefficient must not depend on any active loop variable
        if any(a in streamed_coords_found or a in inner_loop_atoms for a in rem_t):
          ok_linear = False
          break
        coeff_poly[rem_t] = coeff_poly.get(rem_t, 0) + c
        if coeff_poly[rem_t] == 0:
          del coeff_poly[rem_t]
    if ok_linear and coeff_poly == meta.axis0_stride:
      if matched_coord is not None:
        return f"cross_chunk_cartesian({buf_name})", None
      matched_coord = coord

  if matched_coord is None:
    return f"non_local_stream_stride_or_extent({buf_name})", None

  # Remaining terms without matched_coord:
  # - Terms involving inner_loop_atoms are allowed only when meta.rank > 1
  # - Constant/base terms (no active loop atoms at all) must equal meta.base_offset exactly
  base_poly: _Poly = {}
  for mon, c in idx_poly.items():
    if matched_coord in mon:
      continue
    if any(a in streamed_coords_found for a in mon):
      return f"cross_chunk_cartesian({buf_name})", None
    if any(a in inner_loop_atoms for a in mon):
      if meta.rank <= 1:
        return f"non_local_stream_access({buf_name})", None
      continue
    base_poly[mon] = base_poly.get(mon, 0) + c
    if base_poly[mon] == 0:
      del base_poly[mon]

  if base_poly != meta.base_offset:
    return f"non_local_stream_offset({buf_name})", None

  return None, matched_coord


def _extract_store_stream_meta(
  buf: ir.Var,
  store_idx_poly: _Poly,
  active_loops: dict[int, _Poly],
  valid_filters: dict[int, tuple[int, _Poly]],
  streamed_extents: set[tuple[tuple[tuple[Any, ...], ...], int]],
  streamed_loop_coords: set[tuple[Any, ...]],
) -> _StreamBufMeta | None:
  """Infer :class:`_StreamBufMeta` for a newly written intermediate buffer if it preserves a streamed axis."""
  # Check which active loop var corresponds to a streamed coordinate (either original extent or filter nnz)
  cand_coords: list[tuple[tuple[Any, ...], _Poly]] = []
  filter_nnz_keys = {tuple(sorted(_poly_atom(("v", nnz_u)).items())) for nnz_u, _ in valid_filters.values()}
  for lv_uid, lv_ext in active_loops.items():
    atom = ("v", lv_uid)
    lv_key = tuple(sorted(lv_ext.items()))
    if atom in streamed_loop_coords or lv_key in streamed_extents or lv_key in filter_nnz_keys:
      cand_coords.append((atom, lv_ext))
  # Also handle stores indexed directly by a filter loop var
  for atom in streamed_loop_coords:
    if atom[0] == "filt":
      lv_uid = atom[2]
      if lv_uid in active_loops:
        lv_atom = ("v", lv_uid)
        if not any(c[0] == lv_atom for c in cand_coords):
          cand_coords.append((lv_atom, active_loops[lv_uid]))

  for coord, ext_poly in cand_coords:
    coeff_poly: _Poly = {}
    ok = True
    for mon, c in store_idx_poly.items():
      cnt = mon.count(coord)
      if cnt > 1:
        ok = False
        break
      if cnt == 1:
        rem = list(mon)
        rem.remove(coord)
        rem_t = tuple(rem)
        coeff_poly[rem_t] = coeff_poly.get(rem_t, 0) + c
        if coeff_poly[rem_t] == 0:
          del coeff_poly[rem_t]
    if ok and coeff_poly:
      rank = max(1, len(active_loops))
      return _StreamBufMeta(
        buf_uid=buf.uid,
        name=buf.name,
        base_offset=_POLY_ZERO,
        axis0_extent=ext_poly,
        axis0_stride=coeff_poly,
        rank=rank,
      )
  return None


def _extract_array_unit_flags_from_keys(keys: Any) -> list[tuple[bool, ...]]:
  """Extract per-ArrayParam unit-dimension flags from ``Specialization.keys`` in leaf order (#847)."""
  flags: list[tuple[bool, ...]] = []

  def _walk(k: Any) -> None:
    if not isinstance(k, tuple) or not k:
      return
    tag = k[0]
    if tag == "a" and len(k) >= 5 and isinstance(k[4], tuple):
      flags.append(tuple(bool(b) for b in k[4]))
      return
    if tag == "t":
      for sub in k[1:]:
        _walk(sub)
      return
    if tag == "rec" and len(k) >= 3:
      _walk(k[2])
      return
    # Top-level (arg_keys_tuple, cell_keys_tuple)
    if not isinstance(tag, str):
      for sub in k:
        _walk(sub)

  _walk(keys)
  return flags


def _collect_unit_dim_uids(
  fn: ir.Function,
  array_unit_flags: Sequence[tuple[bool, ...]] | None = None,
  extra_unit_dim_uids: set[int] | None = None,
) -> set[int]:
  """Identify trailing-axis dimension UIDs statically known to equal 1 (axis >= 1 only)."""
  unit_uids: set[int] = set(extra_unit_dim_uids) if extra_unit_dim_uids else set()
  dim_facts = getattr(fn, "dim_facts", None) or {}
  arr_idx = 0
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      uflags = array_unit_flags[arr_idx] if (array_unit_flags is not None and arr_idx < len(array_unit_flags)) else None
      arr_idx += 1
      for ax in range(1, len(p.shape)):
        d = p.shape[ax]
        if not isinstance(d, ir.Var):
          continue
        if uflags is not None and ax < len(uflags) and uflags[ax]:
          unit_uids.add(d.uid)
          continue
        df = dim_facts.get(d.uid)
        if df is not None and len(df) >= 3:
          info = df[2]
          if getattr(info, "lo", None) == 1 and getattr(info, "hi", None) == 1:
            unit_uids.add(d.uid)
  return unit_uids


def _build_initial_stream_buf_meta(
  fn: ir.Function,
  streamed_buf_uids: set[int],
  callee_meta: dict[int, _StreamBufMeta] | None = None,
  unit_dim_uids: set[int] | None = None,
) -> tuple[dict[int, _StreamBufMeta], set[int], set[int]]:
  """Build initial ``(buf_uid -> _StreamBufMeta, stop_uids, streamed_len_uids)`` for ``fn.params``."""
  meta: dict[int, _StreamBufMeta] = {}
  stop_uids: set[int] = set()
  streamed_len_uids: set[int] = set()
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      stop_uids.add(p.buf.uid)
      if isinstance(p.offset, ir.Var):
        stop_uids.add(p.offset.uid)
      for d in p.shape:
        if isinstance(d, ir.Var):
          stop_uids.add(d.uid)
      if p.strides is not None:
        for st in p.strides:
          if isinstance(st, ir.Var):
            stop_uids.add(st.uid)
      if p.buf.uid in streamed_buf_uids and len(p.shape) >= 1 and isinstance(p.shape[0], ir.Var):
        streamed_len_uids.add(p.shape[0].uid)
    elif isinstance(p, ir.Var):
      stop_uids.add(p.uid)

  for p in fn.params:
    if isinstance(p, ir.ArrayParam) and p.buf.uid in streamed_buf_uids and len(p.shape) >= 1:
      off_p = _expr_to_poly(p.offset, {}, stop_uids, {}, {}, streamed_len_uids, unit_dim_uids=unit_dim_uids)
      ext_p = _expr_to_poly(p.shape[0], {}, stop_uids, {}, {}, streamed_len_uids, unit_dim_uids=unit_dim_uids)
      if p.strides is not None and len(p.strides) >= 1:
        str_p = _expr_to_poly(p.strides[0], {}, stop_uids, {}, {}, streamed_len_uids, unit_dim_uids=unit_dim_uids)
      else:
        tail_polys = [
          _expr_to_poly(d, {}, stop_uids, {}, {}, streamed_len_uids, unit_dim_uids=unit_dim_uids) for d in p.shape[1:]
        ]
        str_p = _poly_prod(tail_polys) if tail_polys else _POLY_ONE
      meta[p.buf.uid] = _StreamBufMeta(
        buf_uid=p.buf.uid,
        name=p.buf.name,
        base_offset=off_p,
        axis0_extent=ext_p,
        axis0_stride=str_p,
        rank=len(p.shape),
      )
  if callee_meta:
    for buid, m in callee_meta.items():
      meta[buid] = m
      stop_uids.add(buid)
      # If callee extent is a single parameter var, also normalize it to the streamed extent
      if len(m.axis0_extent) == 1:
        (mon, c) = next(iter(m.axis0_extent.items()))
        if c == 1 and len(mon) == 1 and mon[0][0] == "v":
          streamed_len_uids.add(mon[0][1])
  return meta, stop_uids, streamed_len_uids


def _analyze_ir_stream_locality_and_axes(
  fn: ir.Function,
  initial_meta: dict[int, _StreamBufMeta],
  stop_uids: set[int],
  streamed_len_uids: set[int],
  unit_dim_uids: set[int] | None = None,
) -> tuple[list[str], dict[int, bool], dict[int, bool], dict[int, _StreamBufMeta]]:
  """Validate all streamed-buffer accesses & views (#778) and detect IR-level streamed-axis elimination/causality (#803).

  Returns ``(blocking_ops, reduce_eliminates_stream, scan_causal_is_stream, final_buf_meta)``.
  ``reduce_eliminates_stream`` maps ``id(IndexReduce)`` (and output buf/result UIDs) -> bool.
  ``scan_causal_is_stream`` maps ``id(IndexScan/IndexWavefront)`` (and output buf/result UIDs) -> bool.
  """
  blocking: list[str] = []
  # Normalize initial_meta extents with streamed_len_uids (for callee_meta flat-Var params too)
  buf_meta: dict[int, _StreamBufMeta] = {}
  for buid, m in initial_meta.items():
    ext_p = m.axis0_extent
    if len(ext_p) == 1:
      (mon, c) = next(iter(ext_p.items()))
      if c == 1 and len(mon) == 1 and mon[0][0] == "v" and mon[0][1] in streamed_len_uids:
        ext_p = _poly_atom(("stream_n0",))
    buf_meta[buid] = _StreamBufMeta(m.buf_uid, m.name, m.base_offset, ext_p, m.axis0_stride, m.rank)
  defs: dict[int, ir.Expr] = {}
  valid_filters: dict[int, tuple[int, _Poly]] = {}
  reduce_elim_stream: dict[int, bool] = {}
  scan_causal_stream: dict[int, bool] = {}

  def _to_poly(e: ir.Expr, local_defs: dict[int, ir.Expr], loops: dict[int, _Poly]) -> _Poly:
    return _expr_to_poly(e, local_defs, stop_uids, valid_filters, loops, streamed_len_uids, unit_dim_uids=unit_dim_uids)

  streamed_extents: set[tuple[tuple[tuple[Any, ...], ...], int]] = {
    tuple(sorted(m.axis0_extent.items())) for m in buf_meta.values()
  }

  def _check_expr_loads(
    expr: ir.Expr,
    local_defs: dict[int, ir.Expr],
    active_loops: dict[int, _Poly],
    stmt_stream_coords: set[tuple[Any, ...]],
  ) -> None:
    for node in ir.walk_expr(expr):
      if isinstance(node, ir.Load) and isinstance(node.buf, ir.Var) and node.buf.uid in buf_meta:
        m = buf_meta[node.buf.uid]
        if _expr_has_nonfilter_load(node.index, local_defs, valid_filters):
          blocking.append(f"cross_chunk_gather({node.buf.name})")
          continue
        idx_p = _to_poly(node.index, local_defs, active_loops)
        err, coord = _check_streamed_load(node.buf.name, m, idx_p, active_loops, valid_filters)
        if err is not None:
          blocking.append(err)
        elif coord is not None:
          stmt_stream_coords.add(coord)

  def _walk_stmts(
    stmts: Sequence[ir.Stmt],
    cur_defs: dict[int, ir.Expr],
    active_loops: dict[int, _Poly],
    outer_stream_coords: set[tuple[Any, ...]] | None = None,
  ) -> None:
    for st in stmts:
      if isinstance(st, ir.Assign):
        cur_defs[st.var.uid] = st.value
        # Record loads inside Assign (bare top-level Load(streamed_buf, const) gets flagged!)
        sc = outer_stream_coords if outer_stream_coords is not None else set()
        _check_expr_loads(st.value, cur_defs, active_loops, sc)
        if isinstance(st.value, ir.Var) and st.value.uid in buf_meta and isinstance(st.var.type, BufType):
          buf_meta[st.var.uid] = buf_meta[st.value.uid]
        continue

      if isinstance(st, ir.IndexFilter):
        n_poly = _to_poly(st.n, cur_defs, active_loops)
        n_key = tuple(sorted(n_poly.items()))
        sub_loops = {**active_loops, st.index.uid: n_poly}
        sub_defs = dict(cur_defs)
        stmt_sc: set[tuple[Any, ...]] = set()
        _walk_stmts(st.body, sub_defs, sub_loops, stmt_sc)
        _check_expr_loads(st.keep, sub_defs, sub_loops, stmt_sc)
        filter_nnz_keys = {tuple(sorted(_poly_atom(("v", nnz_u)).items())) for nnz_u, _ in valid_filters.values()}
        if n_key in streamed_extents or n_key in filter_nnz_keys:
          if isinstance(st.out, ir.Var):
            valid_filters[st.out.uid] = (st.count.uid, n_poly)
            stop_uids.add(st.count.uid)
        continue

      if isinstance(st, ir.IndexMap):
        sub_loops = dict(active_loops)
        for v, d in zip(st.index, st.shape):
          sub_loops[v.uid] = _to_poly(d, cur_defs, active_loops)
          stop_uids.add(v.uid)
        sub_defs = dict(cur_defs)
        stmt_sc: set[tuple[Any, ...]] = set()
        _walk_stmts(st.body, sub_defs, sub_loops, stmt_sc)
        # Reject Cartesian cross-chunk pairing: two distinct streamed loop variables in one statement
        distinct_lv = {c[2] if c[0] == "filt" else c[1] for c in stmt_sc}
        if len(distinct_lv) > 1:
          blocking.append(f"cross_chunk_cartesian({fn.name})")
        # Propagate streamed buffer layout metadata to outputs written by this IndexMap
        for b in st.body:
          if isinstance(b, ir.Store) and isinstance(b.buf, ir.Var):
            if stmt_sc:
              st_idx_p = _to_poly(b.index, sub_defs, sub_loops)
              out_m = _extract_store_stream_meta(b.buf, st_idx_p, sub_loops, valid_filters, streamed_extents, stmt_sc)
              if out_m is not None:
                buf_meta[b.buf.uid] = out_m
                streamed_extents.add(tuple(sorted(out_m.axis0_extent.items())))
        continue

      if isinstance(st, ir.IndexReduce):
        red_loop_uids: set[int] = set()
        sub_loops = dict(active_loops)
        for v, d in zip(st.index, st.shape):
          sub_loops[v.uid] = _to_poly(d, cur_defs, active_loops)
          stop_uids.add(v.uid)
          red_loop_uids.add(v.uid)
        sub_defs = dict(cur_defs)
        stmt_sc: set[tuple[Any, ...]] = set()
        _walk_stmts(st.body, sub_defs, sub_loops, stmt_sc)
        if st.where is not None:
          _check_expr_loads(st.where, sub_defs, sub_loops, stmt_sc)
        for f in st.folds:
          _check_expr_loads(f.value, sub_defs, sub_loops, stmt_sc)
          for cy in f.carries:
            _check_expr_loads(cy.value, sub_defs, sub_loops, stmt_sc)
        if outer_stream_coords is not None:
          outer_stream_coords.update(stmt_sc)
        distinct_lv = {c[2] if c[0] == "filt" else c[1] for c in stmt_sc}
        if len(distinct_lv) > 1:
          blocking.append(f"cross_chunk_cartesian({fn.name})")
        # Determine whether any eliminated reduction loop var is a streamed coordinate!
        elim_stream = any(lv in red_loop_uids for lv in distinct_lv)
        reduce_elim_stream[id(st)] = elim_stream
        for f in st.folds:
          reduce_elim_stream[f.result.uid] = elim_stream
          for cy in f.carries:
            reduce_elim_stream[cy.result.uid] = elim_stream
        continue

      if isinstance(st, ir.IndexScan):
        n_poly = _to_poly(st.n, cur_defs, active_loops)
        sub_loops = {**active_loops, st.index.uid: n_poly}
        stop_uids.add(st.index.uid)
        sub_defs = dict(cur_defs)
        stmt_sc: set[tuple[Any, ...]] = set()
        _walk_stmts(st.body, sub_defs, sub_loops, stmt_sc)
        _check_expr_loads(st.fold.value, sub_defs, sub_loops, stmt_sc)
        for cy in st.fold.carries:
          _check_expr_loads(cy.value, sub_defs, sub_loops, stmt_sc)
        for em in st.emit:
          for ex in ir.stmt_exprs(em):
            _check_expr_loads(ex, sub_defs, sub_loops, stmt_sc)
        if outer_stream_coords is not None:
          outer_stream_coords.update(stmt_sc)
        distinct_lv = {c[2] if c[0] == "filt" else c[1] for c in stmt_sc}
        if len(distinct_lv) > 1:
          blocking.append(f"cross_chunk_cartesian({fn.name})")
        causal_stream = st.index.uid in distinct_lv
        scan_causal_stream[id(st)] = causal_stream
        scan_causal_stream[st.fold.result.uid] = causal_stream
        for em in st.emit:
          if isinstance(em, ir.Store) and isinstance(em.buf, ir.Var):
            scan_causal_stream[em.buf.uid] = causal_stream
            if stmt_sc:
              st_idx_p = _to_poly(em.index, sub_defs, sub_loops)
              out_m = _extract_store_stream_meta(em.buf, st_idx_p, sub_loops, valid_filters, streamed_extents, stmt_sc)
              if out_m is not None:
                buf_meta[em.buf.uid] = out_m
                streamed_extents.add(tuple(sorted(out_m.axis0_extent.items())))
        continue

      if isinstance(st, ir.IndexWavefront):
        sub_loops = dict(active_loops)
        wf_loop_uids: set[int] = set()
        for v, d in zip(st.coords, st.shape):
          sub_loops[v.uid] = _to_poly(d, cur_defs, active_loops)
          stop_uids.add(v.uid)
          wf_loop_uids.add(v.uid)
        sub_defs = dict(cur_defs)
        stmt_sc = set()
        _walk_stmts(st.body, sub_defs, sub_loops, stmt_sc)
        distinct_lv = {c[2] if c[0] == "filt" else c[1] for c in stmt_sc}
        causal_stream = any(lv in wf_loop_uids for lv in distinct_lv)
        scan_causal_stream[id(st)] = causal_stream
        for r in st.results:
          scan_causal_stream[r.uid] = causal_stream
        continue

      if isinstance(st, ir.IndexScatter):
        sub_loops = dict(active_loops)
        for v, d in zip(st.index, st.shape):
          sub_loops[v.uid] = _to_poly(d, cur_defs, active_loops)
          stop_uids.add(v.uid)
        sub_defs = dict(cur_defs)
        stmt_sc = set()
        _walk_stmts(st.body, sub_defs, sub_loops, stmt_sc)
        _check_expr_loads(st.target, sub_defs, sub_loops, stmt_sc)
        if st.where is not None:
          _check_expr_loads(st.where, sub_defs, sub_loops, stmt_sc)
        for u in st.updates:
          _check_expr_loads(u.value, sub_defs, sub_loops, stmt_sc)
          if u.target is not None:
            _check_expr_loads(u.target, sub_defs, sub_loops, stmt_sc)
        distinct_lv = {c[2] if c[0] == "filt" else c[1] for c in stmt_sc}
        if len(distinct_lv) > 1:
          blocking.append(f"cross_chunk_cartesian({fn.name})")
        continue

      if isinstance(st, ir.IndexExpand):
        n_poly = _to_poly(st.n, cur_defs, active_loops)
        sub_loops = {**active_loops, st.index.uid: n_poly}
        stop_uids.add(st.index.uid)
        sub_defs = dict(cur_defs)
        stmt_sc = set()
        _walk_stmts(st.count_body, sub_defs, sub_loops, stmt_sc)
        _walk_stmts(st.emit_body, sub_defs, sub_loops, stmt_sc)
        continue

      if isinstance(st, ir.Store):
        sc = outer_stream_coords if outer_stream_coords is not None else set()
        _check_expr_loads(st.index, cur_defs, active_loops, sc)
        _check_expr_loads(st.value, cur_defs, active_loops, sc)
        continue

      if isinstance(st, ir.If):
        sc = outer_stream_coords if outer_stream_coords is not None else set()
        _check_expr_loads(st.cond, cur_defs, active_loops, sc)
        _walk_stmts(st.then, dict(cur_defs), active_loops, outer_stream_coords)
        _walk_stmts(st.orelse, dict(cur_defs), active_loops, outer_stream_coords)
        continue

      if isinstance(st, ir.ForRange):
        sc = outer_stream_coords if outer_stream_coords is not None else set()
        _check_expr_loads(st.start, cur_defs, active_loops, sc)
        _check_expr_loads(st.stop, cur_defs, active_loops, sc)
        _check_expr_loads(st.step, cur_defs, active_loops, sc)
        _walk_stmts(st.body, dict(cur_defs), active_loops, outer_stream_coords)
        continue

      if isinstance(st, ir.While):
        sc = outer_stream_coords if outer_stream_coords is not None else set()
        _check_expr_loads(st.cond, cur_defs, active_loops, sc)
        _walk_stmts(st.body, dict(cur_defs), active_loops, outer_stream_coords)
        continue

      # Any remaining statement expressions (Check, Return, etc.)
      sc = outer_stream_coords if outer_stream_coords is not None else set()
      for ex in ir.stmt_exprs(st):
        _check_expr_loads(ex, cur_defs, active_loops, sc)

  _walk_stmts(fn.body, defs, {})

  # Verify every direct ArrayResult view of a streamed buffer preserves axis-0 extent, stride, and local offset (#778, #847)
  for r in fn.results:
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var) and r.buf.uid in buf_meta:
      m = buf_meta[r.buf.uid]
      if len(r.shape) < 1 or len(r.strides) < 1:
        blocking.append(f"non_local_stream_view({r.buf.name}: rank0)")
        continue
      r_off = _to_poly(r.offset, defs, {})
      r_ext = _to_poly(r.shape[0], defs, {})
      r_str = _to_poly(r.strides[0], defs, {})
      off_ok = r_off == m.base_offset
      if not off_ok and m.rank > 1 and r_ext == m.axis0_extent and r_str == m.axis0_stride:
        # Inner-axis column slice on rank > 1 (e.g. t["x"][:, 1] on 2D or 3D) shifts offset strictly within one row.
        delta = _poly_add(r_off, m.base_offset, -1)
        dim_facts = getattr(fn, "dim_facts", None) or {}

        def _poly_bounds(p: _Poly) -> tuple[int, int] | None:
          lo_tot = 0
          hi_tot = 0
          for mon, coeff in p.items():
            m_lo = 1
            m_hi = 1
            for atom in mon:
              if atom[0] == "v":
                df = dim_facts.get(atom[1])
                info = df[2] if (df is not None and len(df) >= 3) else None
                a_lo = getattr(info, "lo", None)
                a_hi = getattr(info, "hi", None)
                if not isinstance(a_lo, int) or not isinstance(a_hi, int) or a_lo < 0 or a_hi < a_lo:
                  return None
                m_lo *= a_lo
                m_hi *= a_hi
              else:
                return None
            if coeff >= 0:
              lo_tot += coeff * m_lo
              hi_tot += coeff * m_hi
            else:
              lo_tot += coeff * m_hi
              hi_tot += coeff * m_lo
          return (lo_tot, hi_tot)

        d_b = _poly_bounds(delta)
        s_b = _poly_bounds(m.axis0_stride)
        if d_b is not None and s_b is not None and d_b[0] >= 0 and d_b[1] < s_b[0]:
          off_ok = True
      if not off_ok or r_ext != m.axis0_extent or r_str != m.axis0_stride:
        blocking.append(f"non_local_stream_view({r.buf.name})")

  return blocking, reduce_elim_stream, scan_causal_stream, buf_meta


def _is_stream_shape_tautology(
  expr: ir.Expr,
  streamed_len_uids: set[int],
  defs: dict[int, ir.Expr],
  _depth: int = 0,
) -> bool:
  """Return True if ``expr`` is identically True whenever all ``streamed_len_uids`` share one length ``N``.

  Distinguishes compiler-emitted input broadcast/mask shape-equality checks (e.g. ``x_n0 == y_n0``
  or ``x_n0 == 0 or x_n0 == y_n0``) from user assertions that constrain the value of ``N`` (#824).
  """
  if _depth > 16 or not streamed_len_uids:
    return False
  if isinstance(expr, ir.Const):
    return bool(expr.value) is True
  if isinstance(expr, ir.Var):
    if expr.uid in defs:
      return _is_stream_shape_tautology(defs[expr.uid], streamed_len_uids, defs, _depth + 1)
    return False
  if isinstance(expr, ir.Cast):
    return _is_stream_shape_tautology(expr.arg, streamed_len_uids, defs, _depth + 1)
  if isinstance(expr, ir.Prim):
    if expr.op == "eq" and len(expr.args) == 2:
      a_p = _expr_to_poly(expr.args[0], defs, set(), {}, {}, streamed_len_uids)
      b_p = _expr_to_poly(expr.args[1], defs, set(), {}, {}, streamed_len_uids)
      return a_p == b_p and any(atom == ("stream_n0",) for mon in a_p for atom in mon)
    if expr.op in ("or", "bitor") and len(expr.args) == 2:
      return _is_stream_shape_tautology(
        expr.args[0], streamed_len_uids, defs, _depth + 1
      ) or _is_stream_shape_tautology(expr.args[1], streamed_len_uids, defs, _depth + 1)
    if expr.op in ("and", "bitand") and len(expr.args) == 2:
      return _is_stream_shape_tautology(
        expr.args[0], streamed_len_uids, defs, _depth + 1
      ) and _is_stream_shape_tautology(expr.args[1], streamed_len_uids, defs, _depth + 1)
  return False


def _expr_uses_uids_in_data(
  expr: ir.Expr,
  target_uids: set[int],
  *,
  filter_out_buf_uids: set[int] | None = None,
) -> bool:
  """Return True if ``expr`` consumes any UID in ``target_uids`` (or loads a filter index buffer) as DATA,
  ignoring index expressions inside ``Load(other_buf, index)`` buffer addressing (#822, #823)."""
  if isinstance(expr, ir.Var):
    return expr.uid in target_uids
  if isinstance(expr, ir.Const):
    return False
  if isinstance(expr, ir.Cast):
    return _expr_uses_uids_in_data(expr.arg, target_uids, filter_out_buf_uids=filter_out_buf_uids)
  if isinstance(expr, ir.Load):
    if filter_out_buf_uids and isinstance(expr.buf, ir.Var) and expr.buf.uid in filter_out_buf_uids:
      return True
    # Addressing into a data buffer is buffer indexing, NOT an escaping data value.
    return False
  if isinstance(expr, ir.Prim):
    return any(_expr_uses_uids_in_data(a, target_uids, filter_out_buf_uids=filter_out_buf_uids) for a in expr.args)
  if isinstance(expr, ir.RtCall):
    return any(_expr_uses_uids_in_data(a, target_uids, filter_out_buf_uids=filter_out_buf_uids) for a in expr.args)
  return False


def _expr_all_var_uids(expr: ir.Expr) -> set[int]:
  return {n.uid for n in ir.walk_expr(expr) if isinstance(n, ir.Var)}


def _analyze_extent_position_and_checks(
  fn: ir.Function,
  streamed_buf_uids: set[int],
  buf_meta: dict[int, _StreamBufMeta],
  streamed_len_uids: set[int],
  reduce_elim_stream: dict[int, bool],
  stop_uids: set[int],
  unit_dim_uids: set[int] | None = None,
) -> tuple[bool, bool, bool, bool, bool, set[int]]:
  """Analyze whole-input extent dependencies (#822), observable global positions (#823),
  and global runtime checks (#824).

  Returns ``(uses_global_extent, extent_in_row_stage, extent_scalar_only,
             uses_global_positions, has_global_checks, filter_count_data_uids)``.
  """
  streamed_extents: set[tuple[tuple[tuple[Any, ...], ...], int]] = {
    tuple(sorted(m.axis0_extent.items())) for m in buf_meta.values()
  }
  valid_filters: dict[int, tuple[int, _Poly]] = {}
  streamed_filter_out_bufs: set[int] = set()
  filter_count_uids: set[int] = set()

  # Taint sets
  extent_tainted: set[int] = set(streamed_len_uids)
  filter_extent_tainted: dict[int, set[int]] = {}  # var_uid -> set of filter count_uids it depends on
  reduced_uids: set[int] = set()

  uses_global_extent = False
  extent_in_row_stage = False
  extent_in_scalar = False
  uses_global_positions = False
  has_global_checks = False
  filter_count_data_uids: set[int] = set()

  def _is_extent_poly(expr: ir.Expr, defs: dict[int, ir.Expr], loops: dict[int, _Poly]) -> bool:
    p = _expr_to_poly(expr, defs, stop_uids, valid_filters, loops, streamed_len_uids, unit_dim_uids=unit_dim_uids)
    key = tuple(sorted(p.items()))
    if key in streamed_extents:
      return True
    fkeys = {tuple(sorted(_poly_atom(("v", nnz_u)).items())) for nnz_u, _ in valid_filters.values()}
    return key in fkeys

  def _record_extent_data(expr: ir.Expr, *, in_row_stage: bool) -> None:
    nonlocal uses_global_extent, extent_in_row_stage, extent_in_scalar
    if _expr_uses_uids_in_data(expr, extent_tainted):
      uses_global_extent = True
      if in_row_stage:
        extent_in_row_stage = True
      else:
        extent_in_scalar = True
      for n in ir.walk_expr(expr):
        if isinstance(n, ir.Var) and n.uid in filter_extent_tainted:
          filter_count_data_uids.update(filter_extent_tainted[n.uid])

  def _walk(
    stmts: Sequence[ir.Stmt],
    defs: dict[int, ir.Expr],
    loops: dict[int, _Poly],
    pos_tainted: set[int],
    in_stream_loop: bool,
  ) -> None:
    nonlocal uses_global_positions, has_global_checks
    for st in stmts:
      if isinstance(st, ir.Assign):
        defs[st.var.uid] = st.value
        if _expr_uses_uids_in_data(st.value, extent_tainted):
          extent_tainted.add(st.var.uid)
          fdeps: set[int] = set()
          for n in ir.walk_expr(st.value):
            if isinstance(n, ir.Var) and n.uid in filter_extent_tainted:
              fdeps.update(filter_extent_tainted[n.uid])
          if fdeps:
            filter_extent_tainted[st.var.uid] = fdeps
        if _expr_uses_uids_in_data(st.value, reduced_uids):
          reduced_uids.add(st.var.uid)
        if _expr_uses_uids_in_data(st.value, pos_tainted, filter_out_buf_uids=streamed_filter_out_bufs):
          pos_tainted.add(st.var.uid)
        continue

      if isinstance(st, ir.Check):
        if not in_stream_loop and _is_stream_shape_tautology(st.cond, streamed_len_uids, defs):
          continue
        _record_extent_data(st.cond, in_row_stage=in_stream_loop)
        for a in st.args:
          _record_extent_data(a, in_row_stage=in_stream_loop)
        if _expr_uses_uids_in_data(st.cond, pos_tainted, filter_out_buf_uids=streamed_filter_out_bufs) or any(
          _expr_uses_uids_in_data(a, pos_tainted, filter_out_buf_uids=streamed_filter_out_bufs) for a in st.args
        ):
          uses_global_positions = True
        if not in_stream_loop:
          chk_uids = _expr_all_var_uids(st.cond)
          for a in st.args:
            chk_uids.update(_expr_all_var_uids(a))
          if (chk_uids & reduced_uids) or (chk_uids & extent_tainted):
            has_global_checks = True
        continue

      if isinstance(st, ir.Store):
        _record_extent_data(st.value, in_row_stage=True)
        if _expr_uses_uids_in_data(st.value, pos_tainted, filter_out_buf_uids=streamed_filter_out_bufs):
          uses_global_positions = True
        continue

      if isinstance(st, ir.IndexFilter):
        n_is_stream = _is_extent_poly(st.n, defs, loops)
        n_poly = _expr_to_poly(
          st.n, defs, stop_uids, valid_filters, loops, streamed_len_uids, unit_dim_uids=unit_dim_uids
        )
        sub_loops = {**loops, st.index.uid: n_poly}
        sub_defs = dict(defs)
        sub_pos = set(pos_tainted)
        if n_is_stream:
          sub_pos.add(st.index.uid)
        _walk(st.body, sub_defs, sub_loops, sub_pos, in_stream_loop or n_is_stream)
        _record_extent_data(st.keep, in_row_stage=True)
        if _expr_uses_uids_in_data(st.keep, sub_pos, filter_out_buf_uids=streamed_filter_out_bufs):
          uses_global_positions = True
        if n_is_stream:
          if isinstance(st.out, ir.Var):
            valid_filters[st.out.uid] = (st.count.uid, n_poly)
            streamed_filter_out_bufs.add(st.out.uid)
          filter_count_uids.add(st.count.uid)
          extent_tainted.add(st.count.uid)
          filter_extent_tainted[st.count.uid] = {st.count.uid}
        continue

      if isinstance(st, ir.IndexMap):
        sub_loops = dict(loops)
        sub_pos = set(pos_tainted)
        any_stream_dim = in_stream_loop
        for v, d in zip(st.index, st.shape):
          dp = _expr_to_poly(d, defs, stop_uids, valid_filters, loops, streamed_len_uids, unit_dim_uids=unit_dim_uids)
          sub_loops[v.uid] = dp
          if _is_extent_poly(d, defs, loops):
            any_stream_dim = True
            sub_pos.add(v.uid)
        _walk(st.body, dict(defs), sub_loops, sub_pos, any_stream_dim)
        continue

      if isinstance(st, ir.IndexReduce):
        sub_loops = dict(loops)
        sub_pos = set(pos_tainted)
        any_stream_dim = in_stream_loop
        for v, d in zip(st.index, st.shape):
          dp = _expr_to_poly(d, defs, stop_uids, valid_filters, loops, streamed_len_uids, unit_dim_uids=unit_dim_uids)
          sub_loops[v.uid] = dp
          if _is_extent_poly(d, defs, loops):
            any_stream_dim = True
            sub_pos.add(v.uid)
        sub_defs = dict(defs)
        _walk(st.body, sub_defs, sub_loops, sub_pos, any_stream_dim)
        if st.where is not None:
          _record_extent_data(st.where, in_row_stage=True)
          if _expr_uses_uids_in_data(st.where, sub_pos, filter_out_buf_uids=streamed_filter_out_bufs):
            uses_global_positions = True
        for f in st.folds:
          _record_extent_data(f.value, in_row_stage=True)
          if _expr_uses_uids_in_data(f.value, sub_pos, filter_out_buf_uids=streamed_filter_out_bufs):
            uses_global_positions = True
          if f.init is not None:
            _record_extent_data(f.init, in_row_stage=True)
          for cy in f.carries:
            _record_extent_data(cy.value, in_row_stage=True)
            if _expr_uses_uids_in_data(cy.value, sub_pos, filter_out_buf_uids=streamed_filter_out_bufs):
              uses_global_positions = True
            if cy.init is not None:
              _record_extent_data(cy.init, in_row_stage=True)
        if reduce_elim_stream.get(id(st), False):
          for f in st.folds:
            reduced_uids.add(f.result.uid)
            for cy in f.carries:
              reduced_uids.add(cy.result.uid)
        continue

      if isinstance(st, ir.IndexScan):
        n_is_stream = _is_extent_poly(st.n, defs, loops)
        n_poly = _expr_to_poly(
          st.n, defs, stop_uids, valid_filters, loops, streamed_len_uids, unit_dim_uids=unit_dim_uids
        )
        sub_loops = {**loops, st.index.uid: n_poly}
        sub_pos = set(pos_tainted)
        if n_is_stream:
          sub_pos.add(st.index.uid)
        sub_defs = dict(defs)
        _walk(st.body, sub_defs, sub_loops, sub_pos, in_stream_loop or n_is_stream)
        _record_extent_data(st.fold.value, in_row_stage=True)
        if _expr_uses_uids_in_data(st.fold.value, sub_pos, filter_out_buf_uids=streamed_filter_out_bufs):
          uses_global_positions = True
        _walk(st.emit, sub_defs, sub_loops, sub_pos, in_stream_loop or n_is_stream)
        continue

      if isinstance(st, ir.IndexScatter):
        sub_loops = dict(loops)
        sub_pos = set(pos_tainted)
        any_stream_dim = in_stream_loop
        for v, d in zip(st.index, st.shape):
          dp = _expr_to_poly(d, defs, stop_uids, valid_filters, loops, streamed_len_uids, unit_dim_uids=unit_dim_uids)
          sub_loops[v.uid] = dp
          if _is_extent_poly(d, defs, loops):
            any_stream_dim = True
            sub_pos.add(v.uid)
        sub_defs = dict(defs)
        _walk(st.body, sub_defs, sub_loops, sub_pos, any_stream_dim)
        _record_extent_data(st.target, in_row_stage=True)
        if _expr_uses_uids_in_data(st.target, sub_pos, filter_out_buf_uids=streamed_filter_out_bufs):
          uses_global_positions = True
        if st.where is not None:
          _record_extent_data(st.where, in_row_stage=True)
          if _expr_uses_uids_in_data(st.where, sub_pos, filter_out_buf_uids=streamed_filter_out_bufs):
            uses_global_positions = True
        for u in st.updates:
          _record_extent_data(u.value, in_row_stage=True)
          if _expr_uses_uids_in_data(u.value, sub_pos, filter_out_buf_uids=streamed_filter_out_bufs):
            uses_global_positions = True
        continue

      if isinstance(st, ir.IndexExpand):
        n_is_stream = _is_extent_poly(st.n, defs, loops)
        n_poly = _expr_to_poly(
          st.n, defs, stop_uids, valid_filters, loops, streamed_len_uids, unit_dim_uids=unit_dim_uids
        )
        sub_loops = {**loops, st.index.uid: n_poly}
        sub_pos = set(pos_tainted)
        if n_is_stream:
          sub_pos.add(st.index.uid)
        sub_defs = dict(defs)
        _walk(st.count_body, sub_defs, sub_loops, sub_pos, in_stream_loop or n_is_stream)
        _walk(st.emit_body, sub_defs, sub_loops, sub_pos, in_stream_loop or n_is_stream)
        continue

      if isinstance(st, ir.If):
        _record_extent_data(st.cond, in_row_stage=in_stream_loop)
        if _expr_uses_uids_in_data(st.cond, pos_tainted, filter_out_buf_uids=streamed_filter_out_bufs):
          uses_global_positions = True
        _walk(st.then, dict(defs), loops, set(pos_tainted), in_stream_loop)
        _walk(st.orelse, dict(defs), loops, set(pos_tainted), in_stream_loop)
        continue

      if isinstance(st, ir.ForRange):
        for ex in (st.start, st.stop, st.step):
          _record_extent_data(ex, in_row_stage=True)
        _walk(st.body, dict(defs), loops, set(pos_tainted), in_stream_loop)
        continue

      if isinstance(st, ir.While):
        _record_extent_data(st.cond, in_row_stage=in_stream_loop)
        _walk(st.body, dict(defs), loops, set(pos_tainted), in_stream_loop)
        continue

  _walk(fn.body, {}, {}, set(), False)

  # Check observable fn.results for escaping filter index buffers (#823) or scalar extents (#822)
  for r in fn.results:
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var) and r.buf.uid in streamed_filter_out_bufs:
      uses_global_positions = True
    elif isinstance(r, ir.Var):
      if r.uid in extent_tainted:
        uses_global_extent = True
        extent_in_scalar = True
        if r.uid in filter_extent_tainted:
          filter_count_data_uids.update(filter_extent_tainted[r.uid])

  extent_scalar_only = uses_global_extent and extent_in_scalar and not extent_in_row_stage
  return (
    uses_global_extent,
    extent_in_row_stage,
    extent_scalar_only,
    uses_global_positions,
    has_global_checks,
    filter_count_data_uids,
  )


def _build_pass_schedule(
  fn: ir.Function,
  streamed_buf_uids: set[int],
  streamed_len_uids: set[int],
  reduce_elim_stream: dict[int, bool],
  filter_count_data_uids: set[int],
  *,
  needs_two_pass_hint: bool,
  has_scan: bool,
  has_reduce: bool,
) -> tuple[StreamPassSpec, ...]:
  """Build one explicit dependency-ordered pass schedule over the StreamedAxis (#845, #822, #824)."""
  # Each pass entry: [kind, node_ids_list, has_checks_after, counts_rows]
  passes: list[list[Any]] = []
  var_ready_pass: dict[int, int] = {}
  extent_dep_uids: set[int] = set(streamed_len_uids)
  scalar_defs: dict[int, ir.Expr] = {}
  last_check_pass = -1
  emit_pass_idx: int | None = None
  result_buf_uids: set[int] = {
    r.buf.uid for r in fn.results if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var)
  }

  def _ensure_count_pass() -> int:
    if not passes:
      passes.append(["count", ["count_rows"], False, True])
      return 0
    passes[0][3] = True
    return 0

  def _expr_dep_pass(
    exprs: Sequence[ir.Expr],
    *,
    ignore_uids: set[int] = frozenset(),
    materialize_extent: bool = True,
  ) -> int:
    dep = -1
    for ex in exprs:
      for n in ir.walk_expr(ex):
        if isinstance(n, ir.Var):
          if n.uid in ignore_uids:
            continue
          if n.uid in var_ready_pass:
            dep = max(dep, var_ready_pass[n.uid])
          elif materialize_extent and n.uid in extent_dep_uids:
            dep = max(dep, _ensure_count_pass())
    return dep

  def _stmt_data_exprs(st: ir.Stmt) -> list[ir.Expr]:
    out: list[ir.Expr] = []
    for sub in ir.walk_stmts([st]):
      if isinstance(sub, ir.Assign):
        out.append(sub.value)
      elif isinstance(sub, ir.Store):
        out.append(sub.value)
      elif isinstance(sub, ir.Check):
        out.append(sub.cond)
        out.extend(sub.args)
      elif isinstance(sub, ir.IndexFilter):
        out.append(sub.keep)
      elif isinstance(sub, ir.IndexReduce):
        if sub.where is not None:
          out.append(sub.where)
        for f in sub.folds:
          out.append(f.value)
          if f.init is not None:
            out.append(f.init)
          for cy in f.carries:
            out.append(cy.value)
            if cy.init is not None:
              out.append(cy.init)
      elif isinstance(sub, ir.IndexScan):
        out.append(sub.fold.value)
        if sub.fold.init is not None:
          out.append(sub.fold.init)
      elif isinstance(sub, ir.IndexScatter):
        out.append(sub.target)
        if sub.where is not None:
          out.append(sub.where)
        for u in sub.updates:
          out.append(u.value)
    return out

  def _find_or_add_reduce_pass(min_pass: int, kind: str, node_id: str) -> int:
    # Group compatible independent folds into the earliest existing non-emit pass >= min_pass
    for idx in range(min_pass, len(passes)):
      if passes[idx][0] in ("count", "reduce"):
        if kind == "reduce":
          passes[idx][0] = "reduce"
        passes[idx][1].append(node_id)
        if idx == 0:
          passes[idx][3] = True
        return idx
    while len(passes) < min_pass:
      passes.append(["count", ["count_rows"], False, len(passes) == 0])
    p_idx = len(passes)
    passes.append([kind, [node_id], False, p_idx == 0])
    return p_idx

  filter_dep_pass: dict[int, int] = {}
  buf_dep_pass: dict[int, int] = {}
  emitted_buf_uids: set[int] = set()

  def _expr_buf_dep(exprs: Sequence[ir.Expr]) -> int:
    dep = -1
    for ex in exprs:
      for n in ir.walk_expr(ex):
        if isinstance(n, ir.Load) and isinstance(n.buf, ir.Var) and n.buf.uid in buf_dep_pass:
          dep = max(dep, buf_dep_pass[n.buf.uid])
    return dep

  for st in fn.body:
    if isinstance(st, (ir.Comment, ir.Alloc, ir.Incref, ir.Release, ir.ReleaseScope)):
      continue

    if isinstance(st, ir.Assign):
      scalar_defs[st.var.uid] = st.value
      # Propagate extent & reduction dependencies lazily without prematurely creating a count pass
      # for dead or address-only metadata assigns (e.g. `stride_5 = mul(n1, n0)`).
      if _expr_uses_uids_in_data(st.value, extent_dep_uids):
        extent_dep_uids.add(st.var.uid)
      dep = _expr_dep_pass([st.value], materialize_extent=False)
      if dep >= 0:
        var_ready_pass[st.var.uid] = dep
      continue

    if isinstance(st, ir.Check):
      if _is_stream_shape_tautology(st.cond, streamed_len_uids, scalar_defs):
        continue
      dep = max(_expr_dep_pass([st.cond, *st.args], materialize_extent=True), last_check_pass)
      if dep >= 0:
        passes[dep][2] = True
        last_check_pass = max(last_check_pass, dep)
      continue

    if isinstance(st, ir.IndexReduce) and reduce_elim_stream.get(id(st), False):
      loop_uids = {v.uid for v in st.index}
      d_exprs = _stmt_data_exprs(st)
      dep = max(
        _expr_dep_pass(d_exprs, ignore_uids=loop_uids, materialize_extent=True),
        _expr_buf_dep(d_exprs),
      )
      for d in st.shape:
        if isinstance(d, ir.Var) and d.uid in filter_dep_pass:
          dep = max(dep, filter_dep_pass[d.uid])
      can_fail = any(isinstance(sub, ir.Check) for sub in ir.walk_stmts(st.body)) or any(
        f.init is None and f.empty is not None for f in st.folds
      )
      if can_fail:
        dep = max(dep, last_check_pass)
      p_idx = _find_or_add_reduce_pass(dep + 1, "reduce", st.folds[0].result.name if st.folds else "reduce")
      if can_fail:
        passes[p_idx][2] = True
        last_check_pass = max(last_check_pass, p_idx)
      for f in st.folds:
        var_ready_pass[f.result.uid] = p_idx
        for cy in f.carries:
          var_ready_pass[cy.result.uid] = p_idx
      continue

    if isinstance(st, ir.IndexFilter):
      d_exprs = _stmt_data_exprs(st)
      has_inner_chk = any(isinstance(sub, ir.Check) for sub in ir.walk_stmts(st.body))
      dep = max(
        _expr_dep_pass(d_exprs, ignore_uids={st.index.uid}, materialize_extent=True),
        _expr_buf_dep(d_exprs),
      )
      if has_inner_chk:
        dep = max(dep, last_check_pass)
      filter_dep_pass[st.count.uid] = dep
      if isinstance(st.out, ir.Var):
        buf_dep_pass[st.out.uid] = dep
      if st.count.uid in filter_count_data_uids:
        p_idx = _find_or_add_reduce_pass(dep + 1, "count", st.count.name)
        var_ready_pass[st.count.uid] = p_idx
        if has_inner_chk:
          passes[p_idx][2] = True
          last_check_pass = max(last_check_pass, p_idx)
      elif isinstance(st.out, ir.Var) and st.out.uid in result_buf_uids:
        # Filter output buffer itself escapes directly as a query result (e.g. np.nonzero)
        min_emit = max(dep + 1, last_check_pass + 1)
        if emit_pass_idx is not None and emit_pass_idx >= min_emit:
          passes[emit_pass_idx][1].append(st.out.name)
          e_idx = emit_pass_idx
        else:
          while len(passes) < min_emit:
            passes.append(["count", ["count_rows"], False, len(passes) == 0])
          emit_pass_idx = len(passes)
          passes.append(["emit", [st.out.name], False, emit_pass_idx == 0])
          e_idx = emit_pass_idx
        emitted_buf_uids.add(st.out.uid)
        if has_inner_chk:
          passes[e_idx][2] = True
          last_check_pass = max(last_check_pass, e_idx)
      continue

    if isinstance(st, (ir.IndexMap, ir.IndexScan, ir.IndexExpand)):
      loop_uids = (
        {v.uid for v in st.index}
        if isinstance(st, ir.IndexMap)
        else ({st.index.uid} if isinstance(st, (ir.IndexScan, ir.IndexExpand)) else set())
      )
      d_exprs = _stmt_data_exprs(st)
      has_inner_chk = any(isinstance(sub, ir.Check) for sub in ir.walk_stmts([st]))
      dep = max(
        _expr_dep_pass(d_exprs, ignore_uids=loop_uids, materialize_extent=True),
        _expr_buf_dep(d_exprs),
      )
      if has_inner_chk:
        dep = max(dep, last_check_pass)
      if isinstance(st, ir.IndexMap):
        for d in st.shape:
          if isinstance(d, ir.Var) and d.uid in filter_dep_pass:
            dep = max(dep, filter_dep_pass[d.uid])
      written_bufs: set[int] = set()
      if isinstance(st, ir.IndexMap):
        for b in ir.walk_stmts(st.body):
          if isinstance(b, ir.Store) and isinstance(b.buf, ir.Var):
            written_bufs.add(b.buf.uid)
      elif isinstance(st, ir.IndexScan):
        for b in st.emit:
          if isinstance(b, ir.Store) and isinstance(b.buf, ir.Var):
            written_bufs.add(b.buf.uid)
      elif isinstance(st, ir.IndexExpand):
        for buf, _ in st.values:
          written_bufs.add(buf.uid)
        written_bufs.add(st.offsets.uid)
      for buid in written_bufs:
        buf_dep_pass[buid] = dep
      if written_bufs and not (written_bufs & result_buf_uids):
        # Purely intermediate chunk-local buffer (e.g. `rows_then_sum`): executes in its consumer's pass.
        continue
      min_emit = max(dep + 1, last_check_pass + 1)
      if emit_pass_idx is not None and emit_pass_idx >= min_emit:
        passes[emit_pass_idx][1].append(type(st).__name__)
        e_idx = emit_pass_idx
      else:
        while len(passes) < min_emit:
          passes.append(["count", ["count_rows"], False, len(passes) == 0])
        emit_pass_idx = len(passes)
        passes.append(["emit", [type(st).__name__], False, emit_pass_idx == 0])
        e_idx = emit_pass_idx
      emitted_buf_uids.update(written_bufs)
      if has_inner_chk:
        passes[e_idx][2] = True
        last_check_pass = max(last_check_pass, e_idx)
      continue

    if isinstance(st, ir.IndexScatter):
      loop_uids = {v.uid for v in st.index}
      d_exprs = _stmt_data_exprs(st)
      dep = max(
        _expr_dep_pass(d_exprs, ignore_uids=loop_uids, materialize_extent=True),
        _expr_buf_dep(d_exprs),
      )
      p_idx = _find_or_add_reduce_pass(dep + 1, "reduce", "scatter")
      for u in st.updates:
        if isinstance(u.buf, ir.Var):
          var_ready_pass[u.buf.uid] = p_idx
      continue

  # Check scalar fn.results for global extent dependency (e.g. `return t["x"].shape[0]`)
  for r in fn.results:
    if isinstance(r, ir.Var):
      _expr_dep_pass([r], materialize_extent=True)

  # Ensure direct returned streamed input columns (with no map) also have an emit pass (#881)
  for r in fn.results:
    if (
      isinstance(r, ir.ArrayResult)
      and isinstance(r.buf, ir.Var)
      and r.buf.uid in streamed_buf_uids
      and r.buf.uid not in emitted_buf_uids
    ):
      min_emit = max(0, last_check_pass + 1)
      if emit_pass_idx is not None and emit_pass_idx >= min_emit:
        passes[emit_pass_idx][1].append(r.buf.name)
      elif min_emit == 0 and passes and passes[0][0] == "count" and passes[0][1] == ["count_rows"]:
        passes[0][0] = "emit"
        passes[0][1].append(r.buf.name)
        emit_pass_idx = 0
      else:
        while len(passes) < min_emit:
          passes.append(["count", ["count_rows"], False, len(passes) == 0])
        emit_pass_idx = len(passes)
        passes.append(["emit", [r.buf.name], False, emit_pass_idx == 0])
      emitted_buf_uids.add(r.buf.uid)

  if not passes:
    kind: Literal["count", "reduce", "emit"] = "reduce" if has_reduce else "emit"
    passes.append([kind, [], False, True])

  # If inter-procedural / graph analysis flagged two-pass but top-level body was modularized via CallSub:
  if needs_two_pass_hint and len(passes) < 2:
    passes.append(["emit", ["call_emit"], False, False])

  return tuple(
    StreamPassSpec(
      pass_index=idx,
      kind=p[0],
      node_ids=tuple(dict.fromkeys(p[1])),
      has_checks_after=bool(p[2]),
      counts_rows=bool(p[3]),
    )
    for idx, p in enumerate(passes)
  )


def _detect_two_pass_deps(
  fn: ir.Function,
  streamed_buf_uids: set[int],
  reduce_elim_stream: dict[int, bool] | None = None,
) -> list[str]:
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
      elim_stream = reduce_elim_stream.get(id(st), True) if reduce_elim_stream is not None else True
      deps = _expr_reduced_deps(all_exprs)
      if reads_stream and deps:
        pass1_sources.extend(deps)
      if reads_stream and elim_stream:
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


def _map_poly_uids(poly: _Poly, uid_map: dict[int, _Poly]) -> _Poly | None:
  """Translate a caller polynomial into callee parameter UIDs via ``uid_map``."""
  out: _Poly = {}
  for mon, coeff in poly.items():
    term_p = _poly_const(coeff)
    for atom in mon:
      if atom[0] == "v":
        mapped = uid_map.get(atom[1])
        if mapped is None:
          return None
        term_p = _poly_mul(term_p, mapped)
      else:
        return None
    out = _poly_add(out, term_p, 1)
  return out


def _build_callee_stream_meta(
  call_stmt: ir.CallSub,
  sub_fn: ir.Function,
  caller_buf_meta: dict[int, _StreamBufMeta],
  caller_defs: dict[int, ir.Expr],
  caller_stop_uids: set[int],
  caller_streamed_len_uids: set[int],
) -> tuple[dict[int, _StreamBufMeta], list[str]]:
  """Map caller streamed buffers passed through ``call_stmt.args`` to ``sub_fn.params``."""
  callee_meta: dict[int, _StreamBufMeta] = {}
  violations: list[str] = []

  # Handle both flat-Var CallSub ABI (modular subfunctions) and ArrayParam CallSub ABI
  if len(call_stmt.args) == len(sub_fn.params):
    caller_poly_to_callee: dict[tuple[tuple[tuple[Any, ...], ...], int], _Poly] = {}
    uid_to_callee: dict[int, _Poly] = {}
    for arg, sp in zip(call_stmt.args, sub_fn.params):
      if isinstance(sp, ir.Var) and not isinstance(sp.type, BufType):
        arg_p = _expr_to_poly(arg, caller_defs, caller_stop_uids, {}, {}, caller_streamed_len_uids)
        callee_p = _poly_atom(("v", sp.uid))
        caller_poly_to_callee[tuple(sorted(arg_p.items()))] = callee_p
        if isinstance(arg, ir.Var):
          uid_to_callee[arg.uid] = callee_p

    for arg, sp in zip(call_stmt.args, sub_fn.params):
      if isinstance(arg, ir.Var) and arg.uid in caller_buf_meta:
        cm = caller_buf_meta[arg.uid]
        if isinstance(sp, ir.ArrayParam):
          sp_stops = {sp.buf.uid}
          if isinstance(sp.offset, ir.Var):
            sp_stops.add(sp.offset.uid)
          for d in sp.shape:
            if isinstance(d, ir.Var):
              sp_stops.add(d.uid)
          if sp.strides is not None:
            for st in sp.strides:
              if isinstance(st, ir.Var):
                sp_stops.add(st.uid)
          off_p = _expr_to_poly(sp.offset, {}, sp_stops, {}, {})
          ext_p = _expr_to_poly(sp.shape[0], {}, sp_stops, {}, {}) if sp.shape else _POLY_ONE
          str_p = (
            _expr_to_poly(sp.strides[0], {}, sp_stops, {}, {})
            if sp.strides
            else (
              _poly_prod([_expr_to_poly(d, {}, sp_stops, {}, {}) for d in sp.shape[1:]])
              if len(sp.shape) > 1
              else _POLY_ONE
            )
          )
          callee_meta[sp.buf.uid] = _StreamBufMeta(sp.buf.uid, sp.buf.name, off_p, ext_p, str_p, len(sp.shape))
        elif isinstance(sp, ir.Var) and isinstance(sp.type, BufType):
          off_k = tuple(sorted(cm.base_offset.items()))
          ext_k = tuple(sorted(cm.axis0_extent.items()))
          str_k = tuple(sorted(cm.axis0_stride.items()))
          off_c = caller_poly_to_callee.get(off_k) or _map_poly_uids(cm.base_offset, uid_to_callee)
          ext_c = caller_poly_to_callee.get(ext_k) or _map_poly_uids(cm.axis0_extent, uid_to_callee)
          str_c = caller_poly_to_callee.get(str_k) or _map_poly_uids(cm.axis0_stride, uid_to_callee)
          if off_c is None or ext_c is None or str_c is None:
            violations.append(f"non_local_stream_call_arg({sub_fn.name}, {cm.name})")
          else:
            callee_meta[sp.uid] = _StreamBufMeta(sp.uid, sp.name, off_c, ext_c, str_c, cm.rank)
  else:
    # Packed ArrayParam CallSub ABI
    pos = 0
    for sp in sub_fn.params:
      if pos >= len(call_stmt.args):
        break
      if isinstance(sp, ir.ArrayParam):
        buf_a = call_stmt.args[pos]
        pos += 1
        n_meta = 1 + len(sp.shape) + (len(sp.strides) if sp.strides is not None else 0)
        meta_args = call_stmt.args[pos : pos + n_meta]
        pos += n_meta
        if isinstance(buf_a, ir.Var) and buf_a.uid in caller_buf_meta:
          cm = caller_buf_meta[buf_a.uid]
          if len(meta_args) >= 2:
            a_off = _expr_to_poly(meta_args[0], caller_defs, caller_stop_uids, {}, {}, caller_streamed_len_uids)
            a_ext = _expr_to_poly(meta_args[1], caller_defs, caller_stop_uids, {}, {}, caller_streamed_len_uids)
            if a_off != cm.base_offset or a_ext != cm.axis0_extent:
              violations.append(f"non_local_stream_call_arg({sub_fn.name}, {cm.name})")
              continue
          sp_stops = {sp.buf.uid}
          if isinstance(sp.offset, ir.Var):
            sp_stops.add(sp.offset.uid)
          for d in sp.shape:
            if isinstance(d, ir.Var):
              sp_stops.add(d.uid)
          if sp.strides is not None:
            for st in sp.strides:
              if isinstance(st, ir.Var):
                sp_stops.add(st.uid)
          off_p = _expr_to_poly(sp.offset, {}, sp_stops, {}, {})
          ext_p = _expr_to_poly(sp.shape[0], {}, sp_stops, {}, {}) if sp.shape else _POLY_ONE
          str_p = (
            _expr_to_poly(sp.strides[0], {}, sp_stops, {}, {})
            if sp.strides
            else (
              _poly_prod([_expr_to_poly(d, {}, sp_stops, {}, {}) for d in sp.shape[1:]])
              if len(sp.shape) > 1
              else _POLY_ONE
            )
          )
          callee_meta[sp.buf.uid] = _StreamBufMeta(sp.buf.uid, sp.buf.name, off_p, ext_p, str_p, len(sp.shape))
      else:
        pos += 1
  return callee_meta, violations


def _build_ir_stmt_maps(
  fn: ir.Function,
) -> tuple[
  list[ir.IndexReduce],
  list[ir.IndexScan | ir.IndexWavefront],
  list[ir.CallSub],
  dict[int, ir.Expr],
]:
  """Collect ordered IR reductions, recurrences, CallSubs, and top-level SSA Assign defs."""
  reduces: list[ir.IndexReduce] = []
  scans: list[ir.IndexScan | ir.IndexWavefront] = []
  calls: list[ir.CallSub] = []
  top_defs: dict[int, ir.Expr] = {}
  for st in fn.body:
    if isinstance(st, ir.Assign):
      top_defs[st.var.uid] = st.value
    elif isinstance(st, ir.IndexReduce):
      reduces.append(st)
    elif isinstance(st, ir.IndexMap):
      reds = [b for b in st.body if isinstance(b, ir.IndexReduce)]
      scs = [b for b in st.body if isinstance(b, ir.IndexScan)]
      if len(reds) == 1:
        reduces.append(reds[0])
      elif len(scs) == 1:
        scans.append(scs[0])
    elif isinstance(st, (ir.IndexScan, ir.IndexWavefront)):
      scans.append(st)
    elif isinstance(st, ir.CallSub):
      calls.append(st)
  return reduces, scans, calls, top_defs


def _analyze_fn_stream_plan(
  fn: ir.Function,
  *,
  streamed_param_names: Sequence[str] | None = None,
  column_names: Sequence[str] | None = None,
  rewindable: bool = True,
  allow_external_spill: bool = False,
  raise_on_error: bool = True,
  _callee_streamed_meta: dict[int, _StreamBufMeta] | None = None,
  _active_sub_ids: frozenset[int] = frozenset(),
  _array_unit_flags: Sequence[tuple[bool, ...]] | None = None,
  _extra_unit_dim_uids: set[int] | None = None,
) -> tuple[StreamPlan, tuple[str, ...]]:
  """Internal stream-plan analyzer returning ``(plan, result_roles)`` where each result role is
  ``'row_streamed'``, ``'reduced'``, or ``'independent'``."""
  graph = _lift_function_graph(fn, column_names=column_names)
  buf_to_col = _extract_param_buf_names(fn, column_names=column_names)
  live_cols = _compute_live_columns(fn, buf_to_col)
  stream_axis = StreamedAxis(chunk_extent="n_c", rewindable=rewindable)

  # Identify streamed InputNodes and streamed buffer UIDs
  input_nodes = [n for n in graph.nodes.values() if isinstance(n, InputNode)]
  streamed_buf_uids: set[int] = set()
  if _callee_streamed_meta is not None:
    streamed_buf_uids = set(_callee_streamed_meta.keys())
    # Match flat-Var or ArrayParam InputNodes corresponding to streamed callee buffers
    param_idx_to_streamed: set[int] = set()
    for idx, p in enumerate(fn.params):
      puid = p.buf.uid if isinstance(p, ir.ArrayParam) else p.uid
      if puid in streamed_buf_uids:
        param_idx_to_streamed.add(idx)
    streamed_inputs: list[InputNode] = []
    for idx, p in enumerate(fn.params):
      if idx not in param_idx_to_streamed:
        continue
      raw_n = p.buf.name if isinstance(p, ir.ArrayParam) else p.name
      base_n = raw_n.rsplit("_", 1)[0] if "_" in raw_n else raw_n
      for n in input_nodes:
        if n.path == base_n or n.node_id == base_n or n.path == raw_n:
          if n not in streamed_inputs:
            streamed_inputs.append(n)
  else:
    if streamed_param_names is not None:
      wanted = set(streamed_param_names)
      streamed_inputs = [
        n for n in input_nodes if n.path in wanted or n.node_id in wanted or n.path.rsplit("_", 1)[0] in wanted
      ]
    else:
      streamed_inputs = [n for n in input_nodes if len(n.axes) >= 1]
    for p in fn.params:
      if isinstance(p, ir.ArrayParam):
        base_n = p.buf.name.rsplit("_", 1)[0] if "_" in p.buf.name else p.buf.name
        col_n = buf_to_col.get(p.buf.uid, base_n)
        if (
          not streamed_param_names
          or p.buf.name in streamed_param_names
          or base_n in streamed_param_names
          or col_n in streamed_param_names
        ):
          streamed_buf_uids.add(p.buf.uid)

  streamed_param_ids = tuple(n.path for n in streamed_inputs)
  pred_clauses = _extract_predicate_clauses(fn, buf_to_col, streamed_buf_uids)

  # Exact IR stream-locality check (#778), dense unit-dim handling (#847), and IR reduction/scan axis mapping (#803)
  unit_dim_uids = _collect_unit_dim_uids(fn, _array_unit_flags, _extra_unit_dim_uids)
  init_meta, stop_uids, streamed_len_uids = _build_initial_stream_buf_meta(
    fn, streamed_buf_uids, _callee_streamed_meta, unit_dim_uids=unit_dim_uids
  )
  locality_blocking, reduce_elim_stream, scan_causal_stream, buf_meta = _analyze_ir_stream_locality_and_axes(
    fn, init_meta, stop_uids, streamed_len_uids, unit_dim_uids=unit_dim_uids
  )
  (
    uses_global_extent,
    extent_in_row_stage,
    extent_scalar_only,
    uses_global_positions,
    has_global_checks,
    filter_count_data_uids,
  ) = _analyze_extent_position_and_checks(
    fn,
    streamed_buf_uids,
    buf_meta,
    streamed_len_uids,
    reduce_elim_stream,
    stop_uids,
    unit_dim_uids=unit_dim_uids,
  )
  ir_reduces, ir_scans, ir_calls, top_defs = _build_ir_stmt_maps(fn)

  # Forward dataflow sets over graph.nodes:
  # - row_streamed: nodes still indexed by the StreamedAxis (per-row outputs)
  # - node_streamed_axis: maps each row_streamed node_id -> which axis is the StreamedAxis (default 0)
  # - reduced_from_stream: compact scalar/state nodes produced by eliminating the StreamedAxis
  row_streamed: set[str] = {n.node_id for n in streamed_inputs}
  node_streamed_axis: dict[str, int] = {n.node_id: 0 for n in streamed_inputs}
  reduced_from_stream: set[str] = set()
  stages: list[StreamStageSpec] = []
  blocking_ops: list[str] = list(locality_blocking)
  pass1_nodes: list[str] = _detect_two_pass_deps(fn, streamed_buf_uids, reduce_elim_stream)
  needs_two_pass = bool(pass1_nodes)
  needs_spill = False
  has_scan = False
  has_reduce = False

  ir_laws = _index_stmt_combiner_laws(fn)
  scatter_law_idx = 0
  scan_law_idx = 0
  reduce_ir_idx = 0
  scan_ir_idx = 0
  call_ir_idx = 0

  for nid, node in graph.nodes.items():
    if isinstance(node, InputNode):
      continue

    if isinstance(node, MapExpr):
      direct = set(node.direct_sources) if node.direct_sources else set(node.sources)
      all_srcs = set(node.sources) | direct
      # Distinguish direct row-streamed vs reduced dependencies (a Map consuming ONLY a row-wise ReduceExpr stays row_streamed!)
      uses_rows = bool((direct & row_streamed) or (not node.direct_sources and (all_srcs & row_streamed)))
      uses_red = bool((direct & reduced_from_stream) or (all_srcs & reduced_from_stream))
      if uses_rows and uses_red:
        needs_two_pass = True
        pass1_nodes.extend(sorted((direct | all_srcs) & reduced_from_stream))
        row_streamed.add(nid)
        node_streamed_axis[nid] = 0
        stages.append(StreamStageSpec(nid, "map", "ChunkLocal", state_kind="none"))
      elif uses_rows:
        row_streamed.add(nid)
        node_streamed_axis[nid] = 0
        stages.append(StreamStageSpec(nid, "map", "ChunkLocal", state_kind="none"))
      elif uses_red:
        reduced_from_stream.add(nid)
      continue

    if isinstance(node, ExpandExpr):
      srcs = set(node.count_sources) | set(node.emit_sources) | set(node.direct_sources)
      uses_rows = bool(srcs & row_streamed)
      uses_red = bool(srcs & reduced_from_stream)
      if uses_rows and uses_red:
        needs_two_pass = True
        pass1_nodes.extend(sorted(srcs & reduced_from_stream))
      if uses_rows:
        row_streamed.add(nid)
        node_streamed_axis[nid] = 0
        stages.append(StreamStageSpec(nid, "filter" if node.is_filter else "map", "ChunkLocal", state_kind="none"))
      continue

    if isinstance(node, ReduceExpr):
      ir_red = ir_reduces[reduce_ir_idx] if reduce_ir_idx < len(ir_reduces) else None
      reduce_ir_idx += 1
      direct = set(node.direct_sources) if node.direct_sources else set(node.sources)
      all_srcs = set(node.sources) | direct
      uses_rows = bool(all_srcs & row_streamed)
      uses_red = bool(all_srcs & reduced_from_stream)
      if uses_rows:
        # Determine whether this ReduceExpr actually eliminates the streamed axis (#803, #847).
        # Exact polynomial IR analysis (`reduce_elim_stream`) is authoritative over heuristic axis matching.
        eliminates_stream: bool | None = None
        if ir_red is not None and id(ir_red) in reduce_elim_stream:
          eliminates_stream = reduce_elim_stream[id(ir_red)]
        elif node.eliminated_source_axes:
          eliminates_stream = any(
            src_id in row_streamed and node_streamed_axis.get(src_id, 0) in elim_axes
            for src_id, elim_axes in node.eliminated_source_axes
          )
        if eliminates_stream is None:
          eliminates_stream = True

        if not eliminates_stream:
          # Row-wise / inner-axis reduction: completely chunk-local!
          if uses_red:
            needs_two_pass = True
            pass1_nodes.extend(sorted(all_srcs & reduced_from_stream))
          row_streamed.add(nid)
          # Compute resulting streamed axis after eliminating non-streamed axes
          new_ax = 0
          for src_id, elim_axes in node.eliminated_source_axes:
            if src_id in row_streamed:
              sax = node_streamed_axis.get(src_id, 0)
              new_ax = sax - sum(1 for a in elim_axes if a < sax)
              break
          node_streamed_axis[nid] = max(0, new_ax)
          stages.append(
            StreamStageSpec(
              nid,
              "reduce",
              "ChunkLocal",
              state_kind="none",
              combiner_op=node.op,
            )
          )
          continue

        if uses_red:
          needs_two_pass = True
          pass1_nodes.extend(sorted(all_srcs & reduced_from_stream))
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
      elif uses_red:
        reduced_from_stream.add(nid)
      continue

    if isinstance(node, ScatterExpr):
      srcs = set(node.target_sources) | set(node.value_sources)
      if srcs & row_streamed:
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
      ir_sc = ir_scans[scan_ir_idx] if scan_ir_idx < len(ir_scans) else None
      scan_ir_idx += 1
      srcs = set(node.sources) | set(node.direct_sources)
      if srcs & row_streamed:
        law = node.law
        if law is None and scan_law_idx < len(ir_laws["scan"]):
          law = ir_laws["scan"][scan_law_idx]
        scan_law_idx += 1

        # Determine whether the causal axis of this RecurrenceExpr is the streamed axis (#803)
        causal_is_stream: bool | None = None
        if ir_sc is not None and id(ir_sc) in scan_causal_stream:
          causal_is_stream = scan_causal_stream[id(ir_sc)]
        if causal_is_stream is None:
          causal_is_stream = True

        if not causal_is_stream:
          # Inner-axis (row-wise) scan: completely chunk-local!
          if srcs & reduced_from_stream:
            needs_two_pass = True
            pass1_nodes.extend(sorted(srcs & reduced_from_stream))
          row_streamed.add(nid)
          node_streamed_axis[nid] = 0
          stages.append(
            StreamStageSpec(
              nid,
              "scan",
              "ChunkLocal",
              state_kind="none",
              combiner_op=node.op,
            )
          )
          continue

        witness, ok, _ = _witness_label(law)
        if not ok:
          blocking_ops.append(f"non_associative_recurrence({nid}, op={node.op})")
        else:
          has_scan = True
          row_streamed.add(nid)
          node_streamed_axis[nid] = 0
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

    if isinstance(node, CallNode):
      call_st = ir_calls[call_ir_idx] if call_ir_idx < len(ir_calls) else None
      call_ir_idx += 1
      srcs = set(node.sources) | set(node.direct_sources)
      uses_rows = bool(srcs & row_streamed)
      uses_red = bool(srcs & reduced_from_stream)
      if not uses_rows:
        if uses_red:
          reduced_from_stream.add(nid)
        continue
      if uses_red:
        needs_two_pass = True
        pass1_nodes.extend(sorted(srcs & reduced_from_stream))
      if not (0 <= node.sub_idx < len(fn.subfunctions)):
        blocking_ops.append(f"opaque_call({nid}: {node.name})")
        continue
      sub_fn = fn.subfunctions[node.sub_idx]
      if id(sub_fn) in _active_sub_ids:
        blocking_ops.append(f"recursive_call({nid}: {node.name})")
        continue
      callee_meta: dict[int, _StreamBufMeta] = {}
      call_viols: list[str] = []
      if call_st is not None:
        callee_meta, call_viols = _build_callee_stream_meta(
          call_st, sub_fn, buf_meta, top_defs, stop_uids, streamed_len_uids
        )
      if call_viols:
        blocking_ops.extend(call_viols)
        continue
      if not callee_meta:
        blocking_ops.append(f"unmapped_stream_call({nid}: {node.name})")
        continue
      sub_plan, sub_roles = _analyze_fn_stream_plan(
        sub_fn,
        rewindable=rewindable,
        allow_external_spill=allow_external_spill,
        raise_on_error=False,
        _callee_streamed_meta=callee_meta,
        _active_sub_ids=_active_sub_ids | {id(fn), id(sub_fn)},
      )
      if sub_plan.blocking_ops:
        blocking_ops.extend(f"{node.name}:{b}" for b in sub_plan.blocking_ops)
      for st_spec in sub_plan.stages:
        stages.append(
          StreamStageSpec(
            f"{nid}.{st_spec.node_id}",
            st_spec.kind,
            st_spec.witness,
            uses_global_offset=st_spec.uses_global_offset,
            dynamic_group_map=st_spec.dynamic_group_map,
            state_kind=st_spec.state_kind,
            combiner_op=st_spec.combiner_op,
          )
        )
      if sub_plan.mode == "two_pass":
        needs_two_pass = True
        pass1_nodes.extend(f"{nid}.{p}" for p in sub_plan.pass1_nodes)
      if sub_plan.uses_global_extent:
        uses_global_extent = True
      if sub_plan.uses_global_positions:
        uses_global_positions = True
      if sub_plan.has_global_checks:
        has_global_checks = True
      if sub_plan.mode == "external_spill":
        needs_spill = True
      if sub_plan.mode in ("monoid_reduce", "two_pass", "external_spill") or any(
        s.kind in ("reduce", "scatter") and s.state_kind != "none" for s in sub_plan.stages
      ):
        has_reduce = True
      if sub_plan.mode == "prefix_scan" or any(s.kind == "scan" and s.state_kind == "carry" for s in sub_plan.stages):
        has_scan = True
      if any(r == "row_streamed" for r in sub_roles):
        row_streamed.add(nid)
        node_streamed_axis[nid] = 0
      elif any(r == "reduced" for r in sub_roles) or has_reduce:
        reduced_from_stream.add(nid)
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

  # Compute result roles for inter-procedural CallNode propagation
  result_roles: list[str] = []
  for idx, r in enumerate(fn.results):
    out_id = f"out_{idx}"
    if out_id in row_streamed:
      result_roles.append("row_streamed")
    elif out_id in reduced_from_stream:
      result_roles.append("reduced")
    elif isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var) and r.buf.uid in buf_meta:
      result_roles.append("row_streamed")
    else:
      result_roles.append("independent")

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
      uses_global_extent=uses_global_extent,
      uses_global_positions=uses_global_positions,
      has_global_checks=has_global_checks,
      passes=(),
    )
    if raise_on_error:
      raise NonStreamableError(
        f"Cannot stream function `{fn.name}` over StreamedAxis due to globally blocking op(s): "
        + ", ".join(blocking_uniq),
        blocking_ops=blocking_uniq,
      )
    return plan, tuple(result_roles)

  if extent_in_row_stage:
    needs_two_pass = True
    pass1_nodes.append("count_rows")
    pass1_uniq = tuple(dict.fromkeys(pass1_nodes))

  scheduled_passes = _build_pass_schedule(
    fn,
    streamed_buf_uids,
    streamed_len_uids,
    reduce_elim_stream,
    filter_count_data_uids,
    needs_two_pass_hint=needs_two_pass,
    has_scan=has_scan,
    has_reduce=has_reduce or extent_scalar_only,
  )
  num_passes = max(1, len(scheduled_passes))
  if num_passes >= 2:
    needs_two_pass = True

  if needs_two_pass:
    if not rewindable and raise_on_error:
      raise NonRewindableStreamError(
        f"Query `{fn.name}` requires {num_passes} passes over the StreamedAxis (Pass 1 dependencies: "
        f"{', '.join(pass1_uniq) or 'count_rows'}), but the stream source is non-rewindable; "
        "use a rewindable Parquet/Arrow source or materialize explicitly.",
        required_passes=num_passes,
        pass1_nodes=pass1_uniq,
      )
    mode: StreamMode = "two_pass"
  elif needs_spill:
    mode = "external_spill"
    num_passes = 1
  elif has_scan:
    mode = "prefix_scan"
    num_passes = 1
  elif has_reduce or extent_scalar_only:
    mode = "monoid_reduce"
    num_passes = 1
  else:
    mode = "chunk_local"
    num_passes = 1

  plan = StreamPlan(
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
    uses_global_extent=uses_global_extent,
    uses_global_positions=uses_global_positions,
    has_global_checks=has_global_checks,
    passes=scheduled_passes,
  )
  return plan, tuple(result_roles)


def analyze_stream_plan(
  fn: ir.Function | Any,
  *,
  streamed_param_names: Sequence[str] | None = None,
  column_names: Sequence[str] | None = None,
  rewindable: bool = True,
  allow_external_spill: bool = False,
  raise_on_error: bool = True,
  unit_dim_uids: set[int] | None = None,
) -> StreamPlan:
  """Classify ``fn`` over a :class:`StreamedAxis` into a data-parallel :class:`StreamPlan`.

  Infers associativity, commutativity, idempotence, rescaled monoids, witnessed
  ``argmax``/``argmin``, and semirings strictly from :class:`AlgebraicGraph` and
  :func:`analyze_combiner_ir` (never a hardcoded operator allowlist).
  """
  ir_fn = _resolve_operator_ir(fn)
  keys = getattr(fn, "keys", None)
  array_unit_flags = _extract_array_unit_flags_from_keys(keys) if keys is not None else None
  plan, _roles = _analyze_fn_stream_plan(
    ir_fn,
    streamed_param_names=streamed_param_names,
    column_names=column_names,
    rewindable=rewindable,
    allow_external_spill=allow_external_spill,
    raise_on_error=raise_on_error,
    _array_unit_flags=array_unit_flags,
    _extra_unit_dim_uids=unit_dim_uids,
  )
  return plan


# ---------------------------------------------------------------------------
# General Data-Parallel (init, update_chunk, merge_states, finalize) Combiners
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
  """Rescaled-monoid streaming ``logsumexp`` combiner ``(max_val, scaled_sum)``.

  Exact across arbitrary chunk splits for finite values, ``-inf``, ``+inf``,
  ``NaN``, and empty chunks (matching ``np.logaddexp.reduce``).
  """

  def _init() -> tuple[float, float]:
    return (-np.inf, 0.0)

  def _merge(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    ma, sa = a
    mb, sb = b
    if math.isnan(ma) or math.isnan(sa) or math.isnan(mb) or math.isnan(sb):
      return (float("nan"), float("nan"))
    if ma == np.inf or mb == np.inf:
      return (float("inf"), 1.0)
    if sa == 0.0:
      return b
    if sb == 0.0:
      return a
    if ma >= mb:
      return (ma, sa + sb * math.exp(mb - ma))
    return (mb, sb + sa * math.exp(ma - mb))

  def _update(state: tuple[float, float], chunk: Any, _global_off: int) -> tuple[float, float]:
    arr = np.asarray(chunk[col] if col is not None else chunk, dtype=np.float64)
    if arr.size == 0:
      return state
    if bool(np.any(np.isnan(arr))):
      return (float("nan"), float("nan"))
    cm = float(np.max(arr))
    if cm == -np.inf:
      return state
    if cm == np.inf:
      return _merge(state, (float("inf"), 1.0))
    cs = float(np.sum(np.exp(arr - cm)))
    return _merge(state, (cm, cs))

  def _finalize(state: tuple[float, float]) -> float:
    m, s = state
    if math.isnan(m) or math.isnan(s):
      return float("nan")
    if m == np.inf:
      return float("inf")
    if s <= 0.0 or m == -np.inf:
      return float("-inf")
    return float(m + math.log(s))

  return StreamingCombiner(_init, _update, _merge, _finalize)


def _is_scalar_nan(val: Any) -> bool:
  return isinstance(val, (float, np.floating)) and math.isnan(float(val))


def _native_scalar(arr: np.ndarray, idx: int) -> Any:
  if arr.dtype.kind in "iu":
    return int(arr[idx])
  if arr.dtype.kind == "f":
    return float(arr[idx])
  if arr.dtype.kind == "b":
    return bool(arr[idx])
  return arr[idx].item()


def _flat_element_offset(
  arr: np.ndarray,
  global_row_offset: int,
  expected_tail: tuple[int, ...] | None,
) -> tuple[int, tuple[int, ...]]:
  """Convert a leading-axis row offset into a C-order flattened element offset (#842).

  Validates that every chunk has rank >= 1 and shares the same fixed trailing shape.
  """
  if arr.ndim < 1:
    raise ValueError(f"streaming witness combiner expects arrays with rank >= 1, got shape {arr.shape}")
  tail = tuple(int(d) for d in arr.shape[1:])
  if expected_tail is not None and tail != expected_tail:
    raise ValueError(f"inconsistent trailing shape across streaming chunks: expected {expected_tail}, got {tail}")
  row_stride = int(math.prod(tail)) if tail else 1
  return int(global_row_offset) * row_stride, tail


def global_argmax_combiner(col: str | None = None) -> StreamingCombiner:
  """Exact global ``argmax`` witnessed monoid tracking ``(best_val, flat_element_offset + local_idx)``.

  Preserves exact native integer precision (including 64-bit ``int64`` / ``uint64``),
  converts row offsets to C-order flattened element offsets for multi-dimensional chunks (#842),
  and matches ``np.argmax`` NaN and lowest-index tie-breaking semantics across all splits.
  """

  def _init() -> tuple[Any, int, tuple[int, ...] | None]:
    return (-np.inf, -1, None)

  def _merge(
    a: tuple[Any, int, tuple[int, ...] | None],
    b: tuple[Any, int, tuple[int, ...] | None],
  ) -> tuple[Any, int, tuple[int, ...] | None]:
    if a[2] is not None and b[2] is not None and a[2] != b[2]:
      raise ValueError(f"inconsistent trailing shape across streaming chunks: expected {a[2]}, got {b[2]}")
    tail = a[2] if a[2] is not None else b[2]
    if a[1] < 0:
      return (b[0], b[1], tail)
    if b[1] < 0:
      return (a[0], a[1], tail)
    a_nan = _is_scalar_nan(a[0])
    b_nan = _is_scalar_nan(b[0])
    if a_nan and b_nan:
      return (b[0], b[1], tail) if b[1] < a[1] else (a[0], a[1], tail)
    if b_nan:
      return (b[0], b[1], tail)
    if a_nan:
      return (a[0], a[1], tail)
    if b[0] > a[0] or (b[0] == a[0] and b[1] < a[1]):
      return (b[0], b[1], tail)
    return (a[0], a[1], tail)

  def _update(
    state: tuple[Any, int, tuple[int, ...] | None], chunk: Any, global_off: int
  ) -> tuple[Any, int, tuple[int, ...] | None]:
    arr = np.asarray(chunk[col] if col is not None else chunk)
    flat_base, tail = _flat_element_offset(arr, global_off, state[2])
    if arr.size == 0:
      return (state[0], state[1], tail)
    flat = arr.ravel(order="C")
    local_i = int(np.argmax(flat))
    return _merge(state, (_native_scalar(flat, local_i), flat_base + local_i, tail))

  return StreamingCombiner(_init, _update, _merge, lambda s: (s[0], s[1]))


def _descending_order_key(vals: np.ndarray) -> np.ndarray:
  """Map non-NaN numeric values to a strictly order-reversing sort key with zero integer overflow,
  independent of storage byte order (#843)."""
  native_vals = vals.astype(vals.dtype.newbyteorder("="), copy=False)
  kind = native_vals.dtype.kind
  if kind == "f":
    return -native_vals
  if kind == "u":
    return ~native_vals
  if kind == "i":
    udt = np.dtype(f"=u{native_vals.dtype.itemsize}")
    sign_bit = udt.type(1 << (native_vals.dtype.itemsize * 8 - 1))
    return ~(native_vals.view(udt) ^ sign_bit)
  if kind == "b":
    return ~native_vals
  return -native_vals


def _select_topk_exact(vals: np.ndarray, idxs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
  """Select up to ``k`` largest ``(val, idx)`` entries breaking ties by smallest ``idx`` (NaNs last)."""
  n = vals.size
  if k <= 0 or n == 0:
    return (np.empty(0, dtype=vals.dtype), np.empty(0, dtype=np.int64))

  if vals.dtype.kind == "f":
    nan_mask = np.isnan(vals)
    if bool(np.any(nan_mask)):
      fin_vals = vals[~nan_mask]
      fin_idxs = idxs[~nan_mask]
      nan_vals = vals[nan_mask]
      nan_idxs = idxs[nan_mask]
      out_vals, out_idxs = _select_topk_exact(fin_vals, fin_idxs, k)
      rem = k - out_vals.size
      if rem > 0 and nan_vals.size > 0:
        n_ord = np.argsort(nan_idxs, kind="mergesort")[:rem]
        out_vals = np.concatenate([out_vals, nan_vals[n_ord]])
        out_idxs = np.concatenate([out_idxs, nan_idxs[n_ord]])
      return (out_vals, out_idxs)

  dkey = _descending_order_key(vals)
  if n <= k:
    order = np.lexsort((idxs, dkey))
    return (vals[order], idxs[order])

  # Partition by descending key, then break boundary ties deterministically by smallest global index
  thresh = np.partition(dkey, k - 1)[k - 1]
  strictly_better = dkey < thresh
  n_better = int(np.sum(strictly_better))
  if n_better >= k:
    b_vals = vals[strictly_better]
    b_idxs = idxs[strictly_better]
    b_dkey = dkey[strictly_better]
    order = np.lexsort((b_idxs, b_dkey))[:k]
    return (b_vals[order], b_idxs[order])

  need_ties = k - n_better
  tie_mask = dkey == thresh
  t_vals = vals[tie_mask]
  t_idxs = idxs[tie_mask]
  if t_idxs.size > need_ties:
    t_ord = np.argsort(t_idxs, kind="mergesort")[:need_ties]
    t_vals = t_vals[t_ord]
    t_idxs = t_idxs[t_ord]
  if n_better == 0:
    t_ord = np.argsort(t_idxs, kind="mergesort")
    return (t_vals[t_ord], t_idxs[t_ord])
  comb_vals = np.concatenate([vals[strictly_better], t_vals])
  comb_idxs = np.concatenate([idxs[strictly_better], t_idxs])
  comb_dkey = _descending_order_key(comb_vals)
  order = np.lexsort((comb_idxs, comb_dkey))
  return (comb_vals[order], comb_idxs[order])


def topk_combiner(k: int, col: str | None = None) -> StreamingCombiner:
  """Bounded Top-K associative combiner keeping at most ``k`` largest ``(val, global_flat_idx)`` entries.

  Preserves exact native integer precision (including ``int64``, ``int64.min``, and
  ``uint64``), handles arbitrary byte order (#843) and multi-dimensional chunks (#842),
  and produces split-invariant results with deterministic lowest-index tie breaking for
  finite values, ``±inf``, ``NaN``, and empty chunks.
  """
  k_int = max(0, int(k))

  def _init() -> tuple[np.ndarray | None, np.ndarray, tuple[int, ...] | None]:
    return (None, np.empty(0, dtype=np.int64), None)

  def _merge(
    a: tuple[np.ndarray | None, np.ndarray, tuple[int, ...] | None],
    b: tuple[np.ndarray | None, np.ndarray, tuple[int, ...] | None],
  ) -> tuple[np.ndarray | None, np.ndarray, tuple[int, ...] | None]:
    if a[2] is not None and b[2] is not None and a[2] != b[2]:
      raise ValueError(f"inconsistent trailing shape across streaming chunks: expected {a[2]}, got {b[2]}")
    tail = a[2] if a[2] is not None else b[2]
    if a[0] is None:
      return (b[0], b[1], tail)
    if b[0] is None:
      return (a[0], a[1], tail)
    vals = np.concatenate([a[0], b[0]])
    idxs = np.concatenate([a[1], b[1]])
    m_vals, m_idxs = _select_topk_exact(vals, idxs, k_int)
    return (m_vals, m_idxs, tail)

  def _update(
    state: tuple[np.ndarray | None, np.ndarray, tuple[int, ...] | None], chunk: Any, global_off: int
  ) -> tuple[np.ndarray | None, np.ndarray, tuple[int, ...] | None]:
    arr = np.asarray(chunk[col] if col is not None else chunk)
    flat_base, tail = _flat_element_offset(arr, global_off, state[2])
    flat = arr.ravel(order="C")
    n = flat.size
    if n == 0:
      if state[0] is None:
        return (np.empty(0, dtype=flat.dtype), np.empty(0, dtype=np.int64), tail)
      return (state[0], state[1], tail)
    idxs = np.arange(flat_base, flat_base + n, dtype=np.int64)
    local_vals, local_idxs = _select_topk_exact(flat, idxs, k_int)
    return _merge(state, (local_vals, local_idxs, tail))

  def _finalize(state: tuple[np.ndarray | None, np.ndarray, tuple[int, ...] | None]) -> tuple[np.ndarray, np.ndarray]:
    if state[0] is None:
      return (np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64))
    return (state[0], state[1])

  return StreamingCombiner(_init, _update, _merge, _finalize)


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
  "StreamPassSpec",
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
