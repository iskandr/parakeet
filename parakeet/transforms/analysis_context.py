"""Shared incremental :class:`AnalysisContext` and mandatory incremental-vs-fresh verifier.

Maintains lazily-computed, incrementally updated middle-end analyses for a
single :class:`~parakeet.syntax.ir.Function` across optimization passes:

* :class:`DefUseInfo` — variable/buffer defs, uses, exact reference counts, and
  per-statement indexing for O(|stmt|) single-statement expression updates.
* :class:`~parakeet.transforms.analysis.IndexFacts` — scoped affine equalities,
  bounds, and shape-lattice divisibility facts (copy-on-write forkable).
* :class:`~parakeet.transforms.analysis.BufferInfo` — local allocations, root
  aliases, escapes, store counts, and reader counts.
* ``algebraic_laws`` — structural cache mapping alpha-canonical combiner IR keys
  to proven :class:`~parakeet.transforms.algebraic_properties.CoupledGroupLaw`
  tuples (survives block/statement edits and ``invalidate_all()``).
* :class:`~parakeet.transforms.algebraic_graph.AlgebraicGraph` — lifted operator
  DAG with connected-component dirty tracking.

When ``options.verify=True`` or ``PARAKEET_VERIFY_ANALYSIS=1``,
:meth:`AnalysisContext.verify_against_fresh` recomputes every currently
populated clean cache from scratch via :meth:`AnalysisContext.fresh` and raises
:class:`~parakeet.errors.InternalError` with a diagnostic diff on any
divergence.
"""

from __future__ import annotations

import contextlib
import contextvars
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

from ..errors import InternalError
from ..syntax import ir
from .algebraic_graph import (
  AlgebraicGraph,
  AlgebraicGraphState,
  CallNode,
  CondExpr,
  ExpandExpr,
  LoopExpr,
  MapExpr,
  OpaqueOp,
  RecurrenceExpr,
  ReduceExpr,
  ScatterExpr,
)
from .algebraic_properties import (
  _ACTIVE_LAW_CACHE,
  CoupledGroupLaw,
  analyze_combiner_ir,
  combiner_canonical_key,
  fold_canonical_key,
  infer_fold_sign_fields,
)
from .analysis import BufferInfo, IndexFacts

# Active AnalysisContext inside pipeline.run (so subfunctions can share the
# structural algebraic_laws cache without changing pipeline.run's signature).
_ACTIVE_CONTEXT: contextvars.ContextVar[AnalysisContext | None] = contextvars.ContextVar(
  "parakeet_active_analysis_context", default=None
)


def current_analysis_context() -> AnalysisContext | None:
  """Return the currently active :class:`AnalysisContext`, if any."""
  return _ACTIVE_CONTEXT.get()


# ---------------------------------------------------------------------------
# Helpers for walking expressions & results
# ---------------------------------------------------------------------------


def _count_expr_vars(e: Any, out: dict[int, int]) -> None:
  if isinstance(e, ir.Expr):
    for x in ir.walk_expr(e):
      if isinstance(x, ir.Var):
        out[x.uid] = out.get(x.uid, 0) + 1
  elif isinstance(e, (tuple, list)):
    for item in e:
      _count_expr_vars(item, out)


def _param_uids_of(fn: ir.Function) -> set[int]:
  out: set[int] = set()
  for p in fn.params:
    if isinstance(p, ir.Var):
      out.add(p.uid)
    elif isinstance(p, ir.ArrayParam):
      out.add(p.buf.uid)
      if isinstance(p.offset, ir.Var):
        out.add(p.offset.uid)
      for d in p.shape:
        if isinstance(d, ir.Var):
          out.add(d.uid)
      if p.strides is not None:
        for st in p.strides:
          if isinstance(st, ir.Var):
            out.add(st.uid)
  return out


def _result_use_counts_of(fn: ir.Function) -> dict[int, int]:
  counts: dict[int, int] = {}
  for r in fn.results:
    if isinstance(r, ir.Expr):
      _count_expr_vars(r, counts)
    else:
      for name in getattr(type(r), "__dataclass_fields__", ()):
        _count_expr_vars(getattr(r, name), counts)
  return counts


def _stmt_direct_uses(s: ir.Stmt) -> dict[int, int]:
  counts: dict[int, int] = {}
  for e in ir.stmt_exprs(s):
    _count_expr_vars(e, counts)
  return counts


def _stmt_buffer_readers(s: ir.Stmt) -> dict[int, int]:
  """Variable reads contributed directly by ``s`` to ``BufferInfo.readers``."""
  counts: dict[int, int] = {}
  if isinstance(s, ir.Store):
    _count_expr_vars(s.index, counts)
    _count_expr_vars(s.value, counts)
  elif isinstance(s, ir.IndexScatter):
    for e in (
      *s.shape,
      s.dest_size,
      s.target,
      *(u.value for u in s.updates),
      *(u.target for u in s.updates if u.target is not None),
      *(() if s.where is None else (s.where,)),
    ):
      _count_expr_vars(e, counts)
  elif isinstance(s, ir.IndexExpand):
    _count_expr_vars(s.n, counts)
    _count_expr_vars(s.count, counts)
    for _, val in s.values:
      _count_expr_vars(val, counts)
  elif isinstance(s, ir.CallSub):
    _count_expr_vars(s.args, counts)
  else:
    for e in ir.stmt_exprs(s):
      _count_expr_vars(e, counts)
  return counts


def _stmt_affects_index_facts(s: ir.Stmt) -> bool:
  """True if changing/adding/removing ``s`` could affect :class:`IndexFacts`."""
  if isinstance(s, ir.Assign):
    return not isinstance(s.var.type, ir.BufType) and s.var.type.kind in "iu"
  if isinstance(s, (ir.Check, ir.CallSub)):
    return True
  if isinstance(s, ir.If) and not s.orelse and s.then and all(isinstance(t, ir.Check) for t in s.then):
    return True
  if isinstance(
    s,
    (
      ir.ForRange,
      ir.While,
      ir.IndexMap,
      ir.IndexReduce,
      ir.IndexScan,
      ir.IndexFilter,
      ir.IndexExpand,
      ir.IndexScatter,
      ir.IndexWavefront,
      ir.IndexTile,
    ),
  ):
    return True
  return False


def _stmt_deep_sig(subs: list[ir.Stmt]) -> tuple:
  """Compact structural fingerprint of a top-level statement's subtree for exact delta detection."""
  sig: list[object] = []
  for sub in subs:
    ex_ids = tuple(id(e) for e in ir.stmt_exprs(sub))
    if isinstance(sub, ir.IndexReduce):
      extra: object = tuple(
        (id(f.value), id(f.combined), id(f.init), f.op, len(f.carries), *(id(c.value) for c in f.carries))
        for f in sub.folds
      )
    elif isinstance(sub, ir.IndexScatter):
      extra = tuple((u.buf.uid, id(u.value), u.op, id(u.target), id(u.fold)) for u in sub.updates)
    elif isinstance(sub, ir.IndexScan):
      extra = (id(sub.fold.value), id(sub.fold.combined), id(sub.fold.init), sub.fold.op, len(sub.fold.carries))
    elif isinstance(sub, ir.IndexMap):
      extra = (sub.ordered, sub.parallel, len(sub.shape))
    elif isinstance(sub, ir.Store):
      extra = (sub.buf.uid, sub.atomic, id(sub.atomic_fold))
    elif isinstance(sub, ir.Alloc):
      extra = (sub.var.uid, sub.zero, sub.stack)
    elif isinstance(sub, ir.CallSub):
      extra = (sub.sub_idx, tuple(v.uid for v in sub.outs))
    elif isinstance(sub, ir.IndexExpand):
      extra = tuple((b.uid, id(v)) for b, v in sub.values)
    else:
      extra = None
    sig.append((id(sub), ex_ids, extra))
  return tuple(sig)


def snapshot_block(body: list[ir.Stmt]) -> tuple[list[ir.Stmt], dict[int, list[ir.Stmt]], dict[int, tuple]]:
  """Snapshot ``body`` before an in-place pass so :meth:`AnalysisContext.notify_block_diff`
  can emit an exact ``(removed, added, modified)`` incremental delta."""
  top = list(body)
  sub_by_top: dict[int, list[ir.Stmt]] = {}
  sigs: dict[int, tuple] = {}
  for s in top:
    subs = list(ir.walk_stmts([s]))
    sid = id(s)
    sub_by_top[sid] = subs
    sigs[sid] = _stmt_deep_sig(subs)
  return top, sub_by_top, sigs


def _subtree_affects_index_facts(stmt: ir.Stmt) -> bool:
  return any(_stmt_affects_index_facts(sub) for sub in ir.walk_stmts([stmt]))


# ---------------------------------------------------------------------------
# DefUseInfo: incrementally maintained variable/buffer def-use map
# ---------------------------------------------------------------------------


@dataclass
class DefUseInfo:
  """Function-wide variable and buffer def-use index with O(|stmt|) updates."""

  param_uids: set[int] = field(default_factory=set)
  defs: dict[int, list[ir.Stmt]] = field(default_factory=dict)
  uses: dict[int, list[ir.Stmt]] = field(default_factory=dict)
  use_counts: dict[int, int] = field(default_factory=dict)
  result_use_counts: dict[int, int] = field(default_factory=dict)
  release_counts: dict[int, int] = field(default_factory=dict)
  stmt_defs_map: dict[int, tuple[int, ...]] = field(default_factory=dict)
  stmt_use_counts: dict[int, dict[int, int]] = field(default_factory=dict)
  stmt_by_id: dict[int, ir.Stmt] = field(default_factory=dict)

  @classmethod
  def build(cls, fn: ir.Function) -> DefUseInfo:
    info = cls(param_uids=_param_uids_of(fn))
    for s in ir.walk_stmts(fn.body):
      info.index_stmt(s)
    res_counts = _result_use_counts_of(fn)
    info.result_use_counts = res_counts
    for uid, cnt in res_counts.items():
      info.use_counts[uid] = info.use_counts.get(uid, 0) + cnt
    return info

  def remove_stmt(self, stmt: ir.Stmt) -> None:
    """Remove a single statement (not its sub-blocks) from the def-use index."""
    sid = id(stmt)
    old_stmt = self.stmt_by_id.pop(sid, None)
    if old_stmt is None:
      return
    old_defs = self.stmt_defs_map.pop(sid, ())
    for uid in old_defs:
      dlist = self.defs.get(uid)
      if dlist is not None:
        try:
          dlist.remove(old_stmt)
        except ValueError:
          pass
        if not dlist:
          del self.defs[uid]
    if isinstance(old_stmt, ir.Release):
      ruid = old_stmt.var.uid
      nc = self.release_counts.get(ruid, 0) - 1
      if nc > 0:
        self.release_counts[ruid] = nc
      else:
        self.release_counts.pop(ruid, None)
    old_uses = self.stmt_use_counts.pop(sid, None)
    if old_uses:
      for uid, cnt in old_uses.items():
        ulist = self.uses.get(uid)
        if ulist is not None:
          try:
            ulist.remove(old_stmt)
          except ValueError:
            pass
          if not ulist:
            del self.uses[uid]
        nc = self.use_counts.get(uid, 0) - cnt
        if nc > 0:
          self.use_counts[uid] = nc
        else:
          self.use_counts.pop(uid, None)

  def index_stmt(self, stmt: ir.Stmt) -> None:
    """Insert or re-index a single statement (not its sub-blocks)."""
    sid = id(stmt)
    if sid in self.stmt_by_id:
      self.remove_stmt(stmt)
    self.stmt_by_id[sid] = stmt
    d_uids = tuple(v.uid for v in ir.stmt_defs(stmt))
    self.stmt_defs_map[sid] = d_uids
    for uid in d_uids:
      self.defs.setdefault(uid, []).append(stmt)
    if isinstance(stmt, ir.Release):
      ruid = stmt.var.uid
      self.release_counts[ruid] = self.release_counts.get(ruid, 0) + 1
    u_counts = _stmt_direct_uses(stmt)
    self.stmt_use_counts[sid] = u_counts
    for uid, cnt in u_counts.items():
      self.uses.setdefault(uid, []).append(stmt)
      self.use_counts[uid] = self.use_counts.get(uid, 0) + cnt

  def reindex_subtree(self, stmt: ir.Stmt) -> None:
    """Re-index ``stmt`` and every nested statement inside it."""
    for sub in ir.walk_stmts([stmt]):
      self.index_stmt(sub)

  def remove_subtree(self, stmt: ir.Stmt) -> None:
    """Remove ``stmt`` and every nested statement inside it."""
    for sub in ir.walk_stmts([stmt]):
      self.remove_stmt(sub)

  def add_subtree(self, stmt: ir.Stmt) -> None:
    """Insert ``stmt`` and every nested statement inside it."""
    for sub in ir.walk_stmts([stmt]):
      self.index_stmt(sub)

  def refresh_results(self, fn: ir.Function) -> None:
    """Re-sync ``fn.results`` uses in ``use_counts``."""
    for uid, cnt in self.result_use_counts.items():
      nc = self.use_counts.get(uid, 0) - cnt
      if nc > 0:
        self.use_counts[uid] = nc
      else:
        self.use_counts.pop(uid, None)
    new_res = _result_use_counts_of(fn)
    self.result_use_counts = new_res
    for uid, cnt in new_res.items():
      self.use_counts[uid] = self.use_counts.get(uid, 0) + cnt

  def live_vars(self) -> set[int]:
    """Every variable UID read by any statement or result of the function."""
    return {uid for uid, cnt in self.use_counts.items() if cnt > 0}

  def reference_counts(self) -> Counter[int]:
    """Total read + explicit ``Release`` counts per variable UID."""
    out: Counter[int] = Counter({uid: cnt for uid, cnt in self.use_counts.items() if cnt > 0})
    for uid, cnt in self.release_counts.items():
      if cnt > 0:
        out[uid] += cnt
    return out

  def def_stmts(self, uid: int) -> list[ir.Stmt]:
    return self.defs.get(uid, [])

  def use_stmts(self, uid: int) -> list[ir.Stmt]:
    return self.uses.get(uid, [])

  def def_count(self, uid: int) -> int:
    return len(self.defs.get(uid, ()))

  def use_count(self, uid: int) -> int:
    return self.use_counts.get(uid, 0)


# ---------------------------------------------------------------------------
# Default AlgebraicGraph IO extraction & connected-component indexing
# ---------------------------------------------------------------------------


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


def _graph_adjacency(graph: AlgebraicGraph) -> dict[str, set[str]]:
  """Build undirected adjacency over node IDs for connected-component dirtying."""
  adj: dict[str, set[str]] = {nid: set() for nid in graph.nodes}

  def _link(u: str, vs: Iterable[str]) -> None:
    for v in vs:
      if v in adj:
        adj[u].add(v)
        adj[v].add(u)

  for nid, node in graph.nodes.items():
    if isinstance(node, MapExpr):
      _link(nid, node.sources)
      _link(nid, node.direct_sources)
    elif isinstance(node, ReduceExpr):
      _link(nid, node.sources)
      _link(nid, node.direct_sources)
    elif isinstance(node, RecurrenceExpr):
      _link(nid, node.sources)
      _link(nid, node.direct_sources)
    elif isinstance(node, ScatterExpr):
      _link(nid, node.target_sources)
      _link(nid, node.value_sources)
      _link(nid, node.direct_sources)
    elif isinstance(node, ExpandExpr):
      _link(nid, node.count_sources)
      _link(nid, node.emit_sources)
      _link(nid, node.direct_sources)
    elif isinstance(node, CallNode):
      _link(nid, node.sources)
      _link(nid, node.direct_sources)
    elif isinstance(node, CondExpr):
      _link(nid, node.cond_sources)
      _link(nid, node.then_nodes)
      _link(nid, node.else_nodes)
    elif isinstance(node, LoopExpr):
      _link(nid, node.state_sources)
      _link(nid, node.body_nodes)
    elif isinstance(node, OpaqueOp):
      _link(nid, node.sources)
  return adj


def _connected_component(adj: dict[str, set[str]], seeds: Iterable[str]) -> set[str]:
  visited: set[str] = set()
  stack = [s for s in seeds if s in adj]
  while stack:
    cur = stack.pop()
    if cur in visited:
      continue
    visited.add(cur)
    for nxt in adj.get(cur, ()):
      if nxt not in visited:
        stack.append(nxt)
  return visited


# ---------------------------------------------------------------------------
# Structural equivalence comparators for verify_against_fresh
# ---------------------------------------------------------------------------


def _nonzero_dict(d: dict[int, int]) -> dict[int, int]:
  return {k: v for k, v in d.items() if v != 0}


def _diff_def_use(cached: DefUseInfo, fresh: DefUseInfo) -> str | None:
  parts: list[str] = []
  if cached.param_uids != fresh.param_uids:
    parts.append(f"param_uids cached={sorted(cached.param_uids)} fresh={sorted(fresh.param_uids)}")
  c_res = _nonzero_dict(cached.result_use_counts)
  f_res = _nonzero_dict(fresh.result_use_counts)
  if c_res != f_res:
    parts.append(f"result_use_counts cached={c_res} fresh={f_res}")
  c_uc = _nonzero_dict(cached.use_counts)
  f_uc = _nonzero_dict(fresh.use_counts)
  if c_uc != f_uc:
    diff_keys = sorted(set(c_uc) ^ set(f_uc) | {k for k in set(c_uc) & set(f_uc) if c_uc[k] != f_uc[k]})
    sample = [(k, c_uc.get(k, 0), f_uc.get(k, 0)) for k in diff_keys[:8]]
    parts.append(f"use_counts mismatch (uid, cached, fresh)={sample}")
  c_rel = _nonzero_dict(cached.release_counts)
  f_rel = _nonzero_dict(fresh.release_counts)
  if c_rel != f_rel:
    parts.append(f"release_counts cached={c_rel} fresh={f_rel}")
  c_sids = set(cached.stmt_defs_map)
  f_sids = set(fresh.stmt_defs_map)
  if c_sids != f_sids:
    parts.append(f"indexed stmt set differs (extra={len(c_sids - f_sids)}, missing={len(f_sids - c_sids)})")
  else:
    for sid in c_sids:
      if cached.stmt_defs_map[sid] != fresh.stmt_defs_map[sid]:
        parts.append(f"stmt {sid} defs cached={cached.stmt_defs_map[sid]} fresh={fresh.stmt_defs_map[sid]}")
        break
      if _nonzero_dict(cached.stmt_use_counts[sid]) != _nonzero_dict(fresh.stmt_use_counts[sid]):
        parts.append(
          f"stmt {sid} uses cached={_nonzero_dict(cached.stmt_use_counts[sid])} "
          f"fresh={_nonzero_dict(fresh.stmt_use_counts[sid])}"
        )
        break
  c_defs = {u: Counter(id(s) for s in sl) for u, sl in cached.defs.items() if sl}
  f_defs = {u: Counter(id(s) for s in sl) for u, sl in fresh.defs.items() if sl}
  if c_defs != f_defs:
    diff_u = sorted(set(c_defs) ^ set(f_defs) | {u for u in set(c_defs) & set(f_defs) if c_defs[u] != f_defs[u]})
    parts.append(f"defs map differs for uids={diff_u[:8]}")
  c_uses = {u: Counter(id(s) for s in sl) for u, sl in cached.uses.items() if sl}
  f_uses = {u: Counter(id(s) for s in sl) for u, sl in fresh.uses.items() if sl}
  if c_uses != f_uses:
    diff_u = sorted(set(c_uses) ^ set(f_uses) | {u for u in set(c_uses) & set(f_uses) if c_uses[u] != f_uses[u]})
    parts.append(f"uses map differs for uids={diff_u[:8]}")
  return "; ".join(parts) if parts else None


def _diff_index_facts(cached: IndexFacts, fresh: IndexFacts) -> str | None:
  parts: list[str] = []
  c_def_keys = set(cached.defs)
  f_def_keys = set(fresh.defs)
  if c_def_keys != f_def_keys:
    parts.append(f"defs keys extra={sorted(c_def_keys - f_def_keys)[:8]} missing={sorted(f_def_keys - c_def_keys)[:8]}")
  else:
    for uid in sorted(c_def_keys):
      if not ir.same(cached.defs[uid], fresh.defs[uid]):
        parts.append(f"defs[{uid}] cached={ir.fmt_expr(cached.defs[uid])} fresh={ir.fmt_expr(fresh.defs[uid])}")
        break
  c_b_keys = set(cached.bounds)
  f_b_keys = set(fresh.bounds)
  if c_b_keys != f_b_keys:
    parts.append(f"bounds keys extra={sorted(c_b_keys - f_b_keys)[:8]} missing={sorted(f_b_keys - c_b_keys)[:8]}")
  else:
    for uid in sorted(c_b_keys):
      if not ir.same(cached.bounds[uid], fresh.bounds[uid]):
        parts.append(f"bounds[{uid}] cached={ir.fmt_expr(cached.bounds[uid])} fresh={ir.fmt_expr(fresh.bounds[uid])}")
        break
  if len(cached.guarded_eqs) != len(fresh.guarded_eqs):
    parts.append(f"guarded_eqs len cached={len(cached.guarded_eqs)} fresh={len(fresh.guarded_eqs)}")
  else:
    for idx, ((gd_a, l_a, r_a), (gd_b, l_b, r_b)) in enumerate(zip(cached.guarded_eqs, fresh.guarded_eqs)):
      if gd_a != gd_b or not ir.same(l_a, l_b) or not ir.same(r_a, r_b):
        parts.append(f"guarded_eqs[{idx}] mismatch")
        break
  if cached.expr_eqs != fresh.expr_eqs:
    parts.append(f"expr_eqs len cached={len(cached.expr_eqs)} fresh={len(fresh.expr_eqs)}")
  if cached.dim_facts != fresh.dim_facts:
    parts.append(f"dim_facts keys cached={sorted(cached.dim_facts)} fresh={sorted(fresh.dim_facts)}")
  return "; ".join(parts) if parts else None


def _diff_buffer_info(cached: BufferInfo, fresh: BufferInfo) -> str | None:
  parts: list[str] = []
  for attr in ("local_allocs", "root_alloc", "possible_roots", "readonly_params", "disjoint_params", "escapes"):
    cv = getattr(cached, attr)
    fv = getattr(fresh, attr)
    if cv != fv:
      parts.append(f"{attr} cached={cv} fresh={fv}")
  for attr in ("store_counts", "readers"):
    cv = _nonzero_dict(getattr(cached, attr))
    fv = _nonzero_dict(getattr(fresh, attr))
    if cv != fv:
      diff_k = sorted(set(cv) ^ set(fv) | {k for k in set(cv) & set(fv) if cv[k] != fv[k]})
      sample = [(k, cv.get(k, 0), fv.get(k, 0)) for k in diff_k[:8]]
      parts.append(f"{attr} mismatch (uid, cached, fresh)={sample}")
  return "; ".join(parts) if parts else None


def _diff_algebraic_graph(cached: AlgebraicGraph, fresh: AlgebraicGraph) -> str | None:
  if cached == fresh:
    return None
  parts: list[str] = []
  ck = set(cached.nodes)
  fk = set(fresh.nodes)
  if ck != fk:
    parts.append(f"node keys extra={sorted(ck - fk)[:8]} missing={sorted(fk - ck)[:8]}")
  else:
    for nid in sorted(ck):
      if cached.nodes[nid] != fresh.nodes[nid]:
        parts.append(f"node {nid!r} cached={cached.nodes[nid]!r} fresh={fresh.nodes[nid]!r}")
        break
  if cached.outputs != fresh.outputs:
    parts.append(f"outputs cached={cached.outputs} fresh={fresh.outputs}")
  if cached.relations != fresh.relations:
    parts.append(f"relations len cached={len(cached.relations)} fresh={len(fresh.relations)}")
  return "; ".join(parts) if parts else "graphs differ"


# ---------------------------------------------------------------------------
# AnalysisContext
# ---------------------------------------------------------------------------


class AnalysisContext:
  """Shared lazily-computed, incrementally maintained analysis cache for ``fn``.

  Invalidation contract (Wave 6 Spec Section 4):

  * :meth:`notify_expr_changed` — re-indexes ``def_use`` for ``stmt`` only,
    incrementally updates ``buffer_info`` reader counts where sound, marks
    affected ``algebraic_graph`` connected components dirty, and keeps
    ``index_facts`` and ``algebraic_laws`` unless bounds/integer-facts changed.
  * :meth:`notify_block_changed` — updates/invalidates ``def_use``,
    ``buffer_info``, ``index_facts`` (if fact-bearing statements changed), and
    marks affected ``algebraic_graph`` components dirty while keeping
    ``algebraic_laws``.
  * :meth:`notify_bounds_changed` — invalidates ``index_facts`` (and marks
    ``algebraic_graph`` dirty) while keeping ``algebraic_laws``.
  * :meth:`notify_buffer_changed` — invalidates ``buffer_info`` and ``def_use``
    (and marks ``algebraic_graph`` dirty) while keeping ``algebraic_laws``.
  * :meth:`invalidate_all` — clears all function-scoped caches while preserving
    the structural ``algebraic_laws`` cache.
  * :meth:`clear_all` — clears every cache including ``algebraic_laws``.
  """

  def __init__(
    self,
    fn: ir.Function,
    *,
    algebraic_laws: dict[object, tuple[CoupledGroupLaw, ...]] | None = None,
  ) -> None:
    self.fn: ir.Function = fn
    self._def_use: DefUseInfo | None = None
    self._index_facts: IndexFacts | None = None
    self._buffer_info: BufferInfo | None = None
    self._buffer_stmt_readers: dict[int, dict[int, int]] | None = None
    self._buffer_stmt_store_buf: dict[int, int] | None = None
    self._algebraic_graph: AlgebraicGraph | None = None
    self._graph_state: AlgebraicGraphState | None = None
    self._graph_dirty: bool = False
    self._graph_full_dirty: bool = False
    self._dirty_graph_nodes: set[str] = set()
    self._dirty_top_stmt_ids: set[int] = set()
    self._pending_removed_stmts: list[ir.Stmt] = []
    self._pending_added_stmts: list[ir.Stmt] = []
    self._pending_modified_stmts: list[ir.Stmt] = []
    self._graph_adj: dict[str, set[str]] = {}
    self.mutation_epoch: int = 0
    self.algebraic_laws: dict[object, tuple[CoupledGroupLaw, ...]] = {} if algebraic_laws is None else algebraic_laws
    self.stats: dict[str, int] = {
      "def_use_builds": 0,
      "def_use_hits": 0,
      "def_use_incremental_updates": 0,
      "index_facts_builds": 0,
      "index_facts_hits": 0,
      "buffer_info_builds": 0,
      "buffer_info_hits": 0,
      "buffer_info_incremental_updates": 0,
      "algebraic_graph_builds": 0,
      "algebraic_graph_hits": 0,
      "graph_full_rebuilds": 0,
      "graph_incremental_updates": 0,
      "graph_stmts_relifted": 0,
      "incremental_patches": 0,
      "full_rebuilds": 0,
      "law_cache_hits": 0,
      "law_cache_misses": 0,
      "verifications": 0,
    }

  @classmethod
  def fresh(cls, fn: ir.Function, *, populate: Iterable[str] = ()) -> AnalysisContext:
    """Create a brand-new :class:`AnalysisContext` with empty caches and
    optionally compute the requested analyses from scratch."""
    ctx = cls(fn)
    with ctx.activate():
      for name in populate:
        if name == "def_use":
          _ = ctx.def_use
        elif name == "index_facts":
          _ = ctx.index_facts
        elif name == "buffer_info":
          _ = ctx.buffer_info
        elif name == "algebraic_graph":
          _ = ctx.algebraic_graph
        else:
          raise ValueError(f"unknown analysis cache name {name!r}")
    return ctx

  @contextlib.contextmanager
  def activate(self) -> Iterator[AnalysisContext]:
    """Bind this context as the active analysis context & law cache."""
    tok_ctx = _ACTIVE_CONTEXT.set(self)
    tok_law = _ACTIVE_LAW_CACHE.set((self.algebraic_laws, self.stats))
    try:
      yield self
    finally:
      _ACTIVE_LAW_CACHE.reset(tok_law)
      _ACTIVE_CONTEXT.reset(tok_ctx)

  # ------------------------------------------------------------------
  # Lazy cached analysis accessors
  # ------------------------------------------------------------------

  @property
  def def_use(self) -> DefUseInfo:
    if self._def_use is None:
      self._def_use = DefUseInfo.build(self.fn)
      self.stats["def_use_builds"] += 1
    else:
      self.stats["def_use_hits"] += 1
    return self._def_use

  @property
  def index_facts(self) -> IndexFacts:
    if self._index_facts is None:
      self._index_facts = IndexFacts.from_function(self.fn)
      self.stats["index_facts_builds"] += 1
    else:
      self.stats["index_facts_hits"] += 1
    return self._index_facts

  def fork_index_facts(self) -> IndexFacts:
    """Return an O(1) copy-on-write fork of the cached :class:`IndexFacts`."""
    return self.index_facts.fork()

  @property
  def buffer_info(self) -> BufferInfo:
    if self._buffer_info is None:
      self._buffer_info = BufferInfo.analyze(self.fn)
      readers_map: dict[int, dict[int, int]] = {}
      store_buf_map: dict[int, int] = {}
      for s in ir.walk_stmts(self.fn.body):
        sid = id(s)
        readers_map[sid] = _stmt_buffer_readers(s)
        if isinstance(s, ir.Store):
          store_buf_map[sid] = s.buf.uid
      self._buffer_stmt_readers = readers_map
      self._buffer_stmt_store_buf = store_buf_map
      self.stats["buffer_info_builds"] += 1
    else:
      self.stats["buffer_info_hits"] += 1
    return self._buffer_info

  @property
  def algebraic_graph(self) -> AlgebraicGraph:
    if self._algebraic_graph is not None and not self._graph_dirty:
      self.stats["algebraic_graph_hits"] += 1
      return self._algebraic_graph

    has_pending_patch = bool(
      self._dirty_top_stmt_ids
      or self._pending_removed_stmts
      or self._pending_added_stmts
      or self._pending_modified_stmts
    )
    if (
      self._algebraic_graph is not None
      and self._graph_dirty
      and not self._graph_full_dirty
      and self._graph_state is not None
      and has_pending_patch
    ):
      with self.activate():
        ok, num_relifted = self._graph_state.patch_stmts(
          removed=self._pending_removed_stmts,
          added=self._pending_added_stmts,
          modified=self._pending_modified_stmts,
          dirty_top_stmt_ids=self._dirty_top_stmt_ids,
        )
      if ok:
        graph = self._graph_state.to_graph()
        self._algebraic_graph = graph
        self._graph_dirty = False
        self._dirty_graph_nodes.clear()
        self._dirty_top_stmt_ids.clear()
        self._pending_removed_stmts.clear()
        self._pending_added_stmts.clear()
        self._pending_modified_stmts.clear()
        self._graph_adj = _graph_adjacency(graph)
        self.stats["graph_incremental_updates"] += 1
        self.stats["incremental_patches"] += 1
        self.stats["graph_stmts_relifted"] += num_relifted
        return graph

    input_leaves, out_paths = _default_graph_io(self.fn)
    with self.activate():
      state = AlgebraicGraphState.build(self.fn, input_leaves, out_paths)
    graph = state.to_graph()
    self._graph_state = state
    self._algebraic_graph = graph
    self._graph_dirty = False
    self._graph_full_dirty = False
    self._dirty_graph_nodes.clear()
    self._dirty_top_stmt_ids.clear()
    self._pending_removed_stmts.clear()
    self._pending_added_stmts.clear()
    self._pending_modified_stmts.clear()
    self._graph_adj = _graph_adjacency(graph)
    self.stats["algebraic_graph_builds"] += 1
    self.stats["graph_full_rebuilds"] += 1
    self.stats["full_rebuilds"] += 1
    return graph

  @property
  def dirty_graph_nodes(self) -> frozenset[str]:
    """Node IDs in the cached :class:`AlgebraicGraph` currently flagged dirty."""
    return frozenset(self._dirty_graph_nodes)

  def has_cached(self, name: str) -> bool:
    """True if cache ``name`` is currently populated and clean."""
    if name == "def_use":
      return self._def_use is not None
    if name == "index_facts":
      return self._index_facts is not None
    if name == "buffer_info":
      return self._buffer_info is not None
    if name == "algebraic_graph":
      return self._algebraic_graph is not None and not self._graph_dirty
    if name == "algebraic_laws":
      return bool(self.algebraic_laws)
    raise ValueError(f"unknown analysis cache name {name!r}")

  def _mark_graph_dirty_full(self) -> None:
    if self._algebraic_graph is None:
      return
    self._graph_dirty = True
    self._graph_full_dirty = True
    self._dirty_top_stmt_ids.clear()
    self._pending_removed_stmts.clear()
    self._pending_added_stmts.clear()
    self._pending_modified_stmts.clear()
    self._dirty_graph_nodes.update(self._algebraic_graph.nodes.keys())

  def _mark_graph_dirty_delta(
    self,
    removed: list[ir.Stmt],
    added: list[ir.Stmt],
    modified: list[ir.Stmt],
  ) -> None:
    if self._algebraic_graph is None:
      return
    if self._graph_state is None or self._graph_full_dirty:
      self._mark_graph_dirty_full()
      return
    self._graph_dirty = True
    if removed:
      self._pending_removed_stmts.extend(removed)
    if added:
      self._pending_added_stmts.extend(added)
    if modified:
      self._pending_modified_stmts.extend(modified)
    # Flag connected-component graph nodes for any touched statements already in the state.
    seed_nodes: set[str] = set()
    for st in (*removed, *modified):
      top_sid = self._graph_state.sub_stmt_to_top.get(id(st))
      if top_sid is not None:
        rec = self._graph_state._records_by_id.get(top_sid)
        if rec is not None:
          seed_nodes.update(rec.emitted_nodes.keys())
    if seed_nodes:
      self._dirty_graph_nodes.update(_connected_component(self._graph_adj, seed_nodes))

  def _mark_graph_dirty_for_stmts(self, stmts: Iterable[ir.Stmt] | None) -> None:
    if self._algebraic_graph is None:
      return
    if stmts is None or self._graph_state is None or self._graph_full_dirty:
      self._mark_graph_dirty_full()
      return

    stmts_list = list(stmts)
    if not stmts_list:
      return

    top_sids: set[int] = set()
    for st in stmts_list:
      top_sid = self._graph_state.sub_stmt_to_top.get(id(st))
      if top_sid is None:
        self._mark_graph_dirty_full()
        return
      top_sids.add(top_sid)

    # Propagate forward along top-level dataflow edges to find emitted graph nodes
    # belonging to the affected component(s), leaving disconnected components clean.
    dirty_def_uids: set[int] = set()
    affected_top_sids = set(top_sids)
    seed_nodes: set[str] = set()
    for rec in self._graph_state.records:
      if rec.stmt_id in affected_top_sids:
        dirty_def_uids.update(rec.def_uids)
        seed_nodes.update(rec.emitted_nodes.keys())
      elif rec.read_uids & dirty_def_uids:
        affected_top_sids.add(rec.stmt_id)
        dirty_def_uids.update(rec.def_uids)
        seed_nodes.update(rec.emitted_nodes.keys())

    comp_nodes = _connected_component(self._graph_adj, seed_nodes) if seed_nodes else set()
    for nid in comp_nodes:
      owner_sid = self._graph_state.node_to_top_stmt.get(nid)
      if owner_sid is not None:
        affected_top_sids.add(owner_sid)

    self._graph_dirty = True
    self._dirty_top_stmt_ids.update(affected_top_sids)
    self._dirty_graph_nodes.update(comp_nodes)

  def _update_buffer_readers_for_stmt(self, stmt: ir.Stmt) -> None:
    """Incrementally update ``_buffer_info.readers`` for ``stmt``'s subtree,
    or invalidate ``_buffer_info`` if any sub-statement affects allocations,
    escapes, aliases, or store targets."""
    if self._buffer_info is None:
      return
    if self._buffer_stmt_readers is None or self._buffer_stmt_store_buf is None:
      self._buffer_info = None
      self._buffer_stmt_readers = None
      self._buffer_stmt_store_buf = None
      return

    subs = list(ir.walk_stmts([stmt]))
    for sub in subs:
      sid = id(sub)
      if sid not in self._buffer_stmt_readers:
        self._buffer_info = None
        self._buffer_stmt_readers = None
        self._buffer_stmt_store_buf = None
        return
      if isinstance(sub, (ir.Alloc, ir.Incref, ir.CallSub, ir.IndexExpand, ir.IndexScatter)):
        self._buffer_info = None
        self._buffer_stmt_readers = None
        self._buffer_stmt_store_buf = None
        return
      if isinstance(sub, ir.Assign) and isinstance(sub.var.type, ir.BufType):
        self._buffer_info = None
        self._buffer_stmt_readers = None
        self._buffer_stmt_store_buf = None
        return
      if isinstance(sub, ir.Store) and self._buffer_stmt_store_buf.get(sid) != sub.buf.uid:
        self._buffer_info = None
        self._buffer_stmt_readers = None
        self._buffer_stmt_store_buf = None
        return

    readers = self._buffer_info.readers
    for sub in subs:
      sid = id(sub)
      old_r = self._buffer_stmt_readers[sid]
      new_r = _stmt_buffer_readers(sub)
      if old_r == new_r:
        continue
      for uid, cnt in old_r.items():
        nc = readers.get(uid, 0) - cnt
        if nc > 0:
          readers[uid] = nc
        else:
          readers.pop(uid, None)
      for uid, cnt in new_r.items():
        readers[uid] = readers.get(uid, 0) + cnt
      self._buffer_stmt_readers[sid] = new_r
    self.stats["buffer_info_incremental_updates"] += 1

  # ------------------------------------------------------------------
  # Structural algebraic law helpers
  # ------------------------------------------------------------------

  def analyze_combiner(
    self,
    block: list[ir.Stmt],
    left_vars: list[ir.Var],
    right_vars: list[ir.Var],
    out_exprs: list[ir.Expr],
    *,
    leaf_paths: tuple[str, ...] | None = None,
    pointwise_axes: tuple[int, ...] = (),
    core_axes: tuple[int, ...] = (),
    positive_fields: frozenset[int] = frozenset(),
    nonneg_fields: frozenset[int] = frozenset(),
  ) -> tuple[CoupledGroupLaw, ...]:
    """Analyze a binary combiner IR using this context's structural law cache."""
    with self.activate():
      return analyze_combiner_ir(
        block,
        left_vars,
        right_vars,
        out_exprs,
        leaf_paths=leaf_paths,
        pointwise_axes=pointwise_axes,
        core_axes=core_axes,
        positive_fields=positive_fields,
        nonneg_fields=nonneg_fields,
      )

  def analyze_fold(self, fold: ir.Fold, body: list[ir.Stmt] | tuple[ir.Stmt, ...] = ()) -> tuple[CoupledGroupLaw, ...]:
    """Analyze an :class:`~parakeet.syntax.ir.Fold` (plus carries) with structural caching."""
    left_vars = [fold.a, *(c.a for c in fold.carries)]
    right_vars = [fold.b, *(c.b for c in fold.carries)]
    out_exprs = [fold.combined, *(c.combined for c in fold.carries)]
    vals = [fold.value, *(c.value for c in fold.carries)]
    inits = [fold.init, *(c.init for c in fold.carries)]
    pos_f, nn_f = infer_fold_sign_fields(vals, body, inits)
    return self.analyze_combiner(
      fold.combine, left_vars, right_vars, out_exprs, positive_fields=pos_f, nonneg_fields=nn_f
    )

  # ------------------------------------------------------------------
  # Explicit Invalidation API (Wave 6 Spec Section 4)
  # ------------------------------------------------------------------

  def notify_expr_changed(self, stmt: ir.Stmt) -> None:
    """Notify that an expression inside ``stmt`` was replaced in place.

    * Re-indexes ``def_use`` for ``stmt`` only (O(|stmt|)).
    * Incrementally updates ``buffer_info.readers`` for simple scalar/store/op
      expression edits, invalidating ``buffer_info`` otherwise.
    * Keeps ``index_facts`` unless ``stmt`` defines/checks integer facts or
      bounds.
    * Marks only the affected ``algebraic_graph`` connected component dirty
      for incremental per-component re-lifting.
    * Always preserves ``algebraic_laws``.
    """
    self.mutation_epoch += 1
    if self._def_use is not None:
      self._def_use.reindex_subtree(stmt)
      self.stats["def_use_incremental_updates"] += 1

    if self._index_facts is not None and _subtree_affects_index_facts(stmt):
      self._index_facts = None

    self._update_buffer_readers_for_stmt(stmt)

    if not isinstance(stmt, (ir.Comment, ir.Release, ir.ReleaseScope)):
      self._mark_graph_dirty_for_stmts((stmt,))

  def notify_block_changed(
    self,
    stmts: Iterable[ir.Stmt] | None = None,
    *,
    removed: Iterable[ir.Stmt] = (),
    added: Iterable[ir.Stmt] = (),
    modified: Iterable[ir.Stmt] = (),
  ) -> None:
    """Notify that statements were inserted, deleted, fused, or outlined.

    When explicit ``removed`` / ``added`` / ``modified`` iterables are supplied,
    ``def_use`` is updated incrementally in O(|delta|) and ``index_facts`` is
    retained whenever none of the touched statements carry integer facts or
    bounds. Always preserves the structural ``algebraic_laws`` cache.
    """
    self.mutation_epoch += 1
    removed_list = list(removed)
    added_list = list(added)
    modified_list = list(modified)
    has_delta = bool(removed_list or added_list or modified_list)

    if has_delta:
      if self._def_use is not None:
        for s in removed_list:
          self._def_use.remove_subtree(s)
        for s in added_list:
          self._def_use.add_subtree(s)
        for s in modified_list:
          self._def_use.reindex_subtree(s)
        self._def_use.refresh_results(self.fn)
        self.stats["def_use_incremental_updates"] += 1
      all_delta = [*removed_list, *added_list, *modified_list]
      if self._index_facts is not None and any(_subtree_affects_index_facts(s) for s in all_delta):
        self._index_facts = None
      self._buffer_info = None
      self._buffer_stmt_readers = None
      self._buffer_stmt_store_buf = None
      if removed_list or added_list:
        self._mark_graph_dirty_delta(removed_list, added_list, modified_list)
      else:
        self._mark_graph_dirty_for_stmts(modified_list)
      return

    self._def_use = None
    self._index_facts = None
    self._buffer_info = None
    self._buffer_stmt_readers = None
    self._buffer_stmt_store_buf = None
    self._mark_graph_dirty_full()

  def notify_block_diff(
    self,
    snapshot: tuple[list[ir.Stmt], dict[int, list[ir.Stmt]], dict[int, tuple]],
  ) -> bool:
    """Compare ``self.fn.body`` against ``snapshot`` from :func:`snapshot_block` and
    apply an exact incremental ``(removed, added, modified)`` update to ``def_use``,
    ``index_facts``, and ``algebraic_graph``. Returns ``True`` if any change occurred."""
    before_top, before_sub_by_top, before_sigs = snapshot
    after_body = self.fn.body
    after_top_ids = {id(s) for s in after_body}
    before_top_ids = {id(s) for s in before_top}

    removed_top = [s for s in before_top if id(s) not in after_top_ids]
    added_top = [s for s in after_body if id(s) not in before_top_ids]
    modified_top: list[ir.Stmt] = []
    after_sub_ids: set[int] = set()
    for s in after_body:
      subs = list(ir.walk_stmts([s]))
      for sub in subs:
        after_sub_ids.add(id(sub))
      sid = id(s)
      if sid in before_top_ids and _stmt_deep_sig(subs) != before_sigs[sid]:
        modified_top.append(s)

    order_changed = (
      not removed_top
      and not added_top
      and not modified_top
      and [id(s) for s in before_top] != [id(s) for s in after_body]
    )
    if not (removed_top or added_top or modified_top or order_changed):
      return False

    if order_changed:
      self.notify_block_changed()
      return True

    # Collect every sub-statement that disappeared from removed/modified top-level statements
    # so DefUseInfo removes stale nested statements cleanly even if a pass mutated .body in place.
    removed_subs: list[ir.Stmt] = []
    seen_rem: set[int] = set()
    for s in (*removed_top, *modified_top):
      for old_sub in before_sub_by_top.get(id(s), ()):
        osid = id(old_sub)
        if osid not in after_sub_ids and osid not in seen_rem:
          seen_rem.add(osid)
          removed_subs.append(old_sub)

    self.mutation_epoch += 1
    if self._def_use is not None:
      for old_sub in removed_subs:
        self._def_use.remove_stmt(old_sub)
      for s in added_top:
        self._def_use.add_subtree(s)
      for s in modified_top:
        self._def_use.reindex_subtree(s)
      self._def_use.refresh_results(self.fn)
      self.stats["def_use_incremental_updates"] += 1

    if self._index_facts is not None and (
      any(_stmt_affects_index_facts(st) for st in removed_subs)
      or any(_subtree_affects_index_facts(s) for s in (*added_top, *modified_top))
    ):
      self._index_facts = None

    self._buffer_info = None
    self._buffer_stmt_readers = None
    self._buffer_stmt_store_buf = None

    if removed_top or added_top:
      self._mark_graph_dirty_delta(removed_top, added_top, modified_top)
    else:
      self._mark_graph_dirty_for_stmts(modified_top)
    return True

  def notify_bounds_changed(self, stmt: ir.Stmt | None = None) -> None:
    """Notify that loop bounds, shapes, or hoisted ``Check``s changed.

    * When ``stmt`` is provided, re-indexes ``stmt`` in ``def_use`` and
      incrementally updates ``buffer_info.readers`` (invalidating
      ``buffer_info`` only if unsafe), invalidates ``index_facts``, and marks
      the affected ``algebraic_graph`` connected component dirty.
    * When ``stmt`` is ``None``, invalidates ``index_facts``, ``def_use``, and
      ``buffer_info`` and marks ``algebraic_graph`` full-dirty.
    * Always preserves ``algebraic_laws``.
    """
    self.mutation_epoch += 1
    self._index_facts = None
    if stmt is None:
      self._def_use = None
      self._buffer_info = None
      self._buffer_stmt_readers = None
      self._buffer_stmt_store_buf = None
      self._mark_graph_dirty_full()
      return

    if self._def_use is not None:
      self._def_use.reindex_subtree(stmt)
      self.stats["def_use_incremental_updates"] += 1
    self._update_buffer_readers_for_stmt(stmt)
    self._mark_graph_dirty_for_stmts((stmt,))

  def notify_buffer_changed(self) -> None:
    """Notify that buffer allocations, aliases, or stores changed.

    Invalidates ``buffer_info`` and ``def_use`` (and marks ``algebraic_graph``
    dirty) while keeping ``algebraic_laws``.
    """
    self.mutation_epoch += 1
    self._buffer_info = None
    self._buffer_stmt_readers = None
    self._buffer_stmt_store_buf = None
    self._def_use = None
    self._mark_graph_dirty_full()

  def invalidate_all(self) -> None:
    """Clear all function-scoped caches while preserving ``algebraic_laws``."""
    self.mutation_epoch += 1
    self._def_use = None
    self._index_facts = None
    self._buffer_info = None
    self._buffer_stmt_readers = None
    self._buffer_stmt_store_buf = None
    self._algebraic_graph = None
    self._graph_state = None
    self._graph_dirty = False
    self._graph_full_dirty = False
    self._dirty_graph_nodes.clear()
    self._dirty_top_stmt_ids.clear()
    self._pending_removed_stmts.clear()
    self._pending_added_stmts.clear()
    self._pending_modified_stmts.clear()
    self._graph_adj.clear()

  def clear_all(self) -> None:
    """Clear every cache including the structural ``algebraic_laws`` cache."""
    self.invalidate_all()
    self.algebraic_laws.clear()

  # ------------------------------------------------------------------
  # Mandatory Incremental-vs-Fresh Verifier
  # ------------------------------------------------------------------

  def verify_against_fresh(
    self,
    fn: ir.Function | None = None,
    *,
    after_pass: str | None = None,
  ) -> None:
    """Recompute every currently populated clean cache from scratch and assert
    exact structural equivalence with the incrementally maintained caches.

    Raises :class:`~parakeet.errors.InternalError` with a detailed diagnostic
    diff naming every diverged cache and the offending pass.
    """
    target_fn = self.fn if fn is None else fn
    self.stats["verifications"] += 1

    populated: list[str] = []
    if self._def_use is not None:
      populated.append("def_use")
    if self._index_facts is not None:
      populated.append("index_facts")
    if self._buffer_info is not None:
      populated.append("buffer_info")
    if self._algebraic_graph is not None and not self._graph_dirty:
      populated.append("algebraic_graph")

    if not populated:
      return

    fresh_ctx = AnalysisContext.fresh(target_fn, populate=populated)
    diffs: list[str] = []

    if self._def_use is not None:
      d = _diff_def_use(self._def_use, fresh_ctx._def_use)  # type: ignore[arg-type]
      if d is not None:
        diffs.append(f"def_use: {d}")

    if self._index_facts is not None:
      d = _diff_index_facts(self._index_facts, fresh_ctx._index_facts)  # type: ignore[arg-type]
      if d is not None:
        diffs.append(f"index_facts: {d}")

    if self._buffer_info is not None:
      d = _diff_buffer_info(self._buffer_info, fresh_ctx._buffer_info)  # type: ignore[arg-type]
      if d is not None:
        diffs.append(f"buffer_info: {d}")

    if self._algebraic_graph is not None and not self._graph_dirty:
      d = _diff_algebraic_graph(self._algebraic_graph, fresh_ctx._algebraic_graph)  # type: ignore[arg-type]
      if d is not None:
        diffs.append(f"algebraic_graph: {d}")

    if diffs:
      where = f" after pass {after_pass!r}" if after_pass else ""
      fn_name = getattr(target_fn, "name", "<fn>")
      raise InternalError(
        f"AnalysisContext divergence in {fn_name}{where} ({len(diffs)} cache(s) diverged):\n"
        + "\n".join(f"  - {item}" for item in diffs)
      )


__all__ = [
  "AnalysisContext",
  "DefUseInfo",
  "combiner_canonical_key",
  "current_analysis_context",
  "fold_canonical_key",
  "snapshot_block",
]
