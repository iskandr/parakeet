"""Inter-procedural boundary peeling across modular ``CallSub`` boundaries.

Uses :class:`~parakeet.transforms.algebraic_graph.BoundaryProfile` and
:func:`~parakeet.transforms.algebraic_graph.classify_call_boundary` to resolve
the phase-ordering tension between modular compilation (``O(1)`` compile time
in model depth ``L``) and cross-boundary fusion / algebraic cancellation:

* **Inert boundaries** stay untouched and outlined.
* **Peelable exit/entry ``IndexMap`` skins** (such as a trailing ``+ residual``
  feeding a downstream ``LayerNorm`` or adjacent layer's entry ``Map``) are
  peeled into the caller while the heavy interior remains outlined.
* **Cancelling boundaries** (such as ``log(exp(...))``, ``Normalized -> Reduce``,
  or inferred homomorphism/semiring pushdowns) selectively inline at that call
  site so downstream algebraic rewrites and vertical fusion cancel them.
"""

from __future__ import annotations

from ..ndtypes import BufType
from ..syntax import clone, ir
from .algebraic_graph import (
  AlgExpr,
  BoundaryAction,
  CallNode,
  ExpandExpr,
  MapExpr,
  RecurrenceExpr,
  ReduceExpr,
  ScatterExpr,
  SharedInputs,
  classify_call_boundary,
  compute_boundary_profile,
  lift_algebraic_graph,
)
from .analysis import is_pure_expr
from .outline import _build_outline_summary, _reparent_sub_scopes

_HEAVY_INNER_STMTS = (
  ir.IndexReduce,
  ir.IndexScan,
  ir.IndexFilter,
  ir.IndexExpand,
  ir.IndexScatter,
  ir.IndexWavefront,
  ir.ForRange,
  ir.While,
  ir.ParLoop,
  ir.CallSub,
)


def _is_lightweight_pure_map(s: ir.Stmt) -> bool:
  if not isinstance(s, ir.IndexMap) or s.ordered or s.scope.owned:
    return False
  for inner in ir.walk_stmts(s.body):
    if isinstance(inner, _HEAVY_INNER_STMTS):
      return False
    if isinstance(inner, ir.Assign) and isinstance(inner.value, ir.RtCall) and not inner.value.pure:
      return False
  return True


def _map_written_buf_uids(m: ir.IndexMap) -> set[int]:
  out: set[int] = set()
  for inner in ir.walk_stmts(m.body):
    if isinstance(inner, ir.Store) and isinstance(inner.buf, ir.Var):
      out.add(inner.buf.uid)
  return out


def _stmt_read_vars(s: ir.Stmt) -> list[ir.Var]:
  """Return ordered unique ``ir.Var``s read by ``s`` outside its own local definitions."""
  local_defs: set[int] = set()
  for sub in ir.walk_stmts([s]):
    for dv in ir.stmt_defs(sub):
      local_defs.add(dv.uid)
  if isinstance(s, ir.IndexMap):
    for iv in s.index:
      local_defs.add(iv.uid)
  reads: list[ir.Var] = []
  seen: set[int] = set()
  for sub in ir.walk_stmts([s]):
    for e in ir.stmt_exprs(sub):
      for n in ir.walk_expr(e):
        if isinstance(n, ir.Var) and n.uid not in local_defs and n.uid not in seen:
          seen.add(n.uid)
          reads.append(n)
  return reads


def _stmt_mentions_uid(s: ir.Stmt, uid: int) -> bool:
  for sub in ir.walk_stmts([s]):
    for dv in ir.stmt_defs(sub):
      if dv.uid == uid:
        return True
    for e in ir.stmt_exprs(sub):
      for n in ir.walk_expr(e):
        if isinstance(n, ir.Var) and n.uid == uid:
          return True
    if isinstance(sub, ir.Store) and sub.buf.uid == uid:
      return True
    if isinstance(sub, ir.IndexScatter) and any(u.buf.uid == uid for u in sub.updates):
      return True
    if isinstance(sub, ir.Incref) and isinstance(sub.buf, ir.Var) and sub.buf.uid == uid:
      return True
    if isinstance(sub, ir.Release) and sub.var.uid == uid:
      return True
  return False


def _direct_inputs_of_node(node: AlgExpr) -> tuple[str, ...]:
  if isinstance(node, CallNode):
    return tuple(d for d in node.direct_arg_nodes if d is not None)
  return getattr(node, "direct_sources", ())


def _sub_is_unlowered(sub_fn: ir.Function) -> bool:
  if getattr(sub_fn, "_lowered", False):
    return False
  return not any(isinstance(st, ir.ParLoop) for st in ir.walk_stmts(sub_fn.body))


def _inline_callsub(
  fn: ir.Function,
  s: ir.CallSub,
  sub_fn: ir.Function,
) -> list[ir.Stmt] | None:
  """Inline ``sub_fn`` cleanly at CallSub site ``s``, binding local results directly to ``s.outs``."""
  if not _sub_is_unlowered(sub_fn):
    return None
  if len(s.args) != len(sub_fn.params) or len(s.outs) != len(sub_fn.results):
    return None
  if sum(1 for _ in ir.walk_stmts(sub_fn.body)) > 200:
    return None

  param_uids = {p.uid for p in sub_fn.params if isinstance(p, ir.Var)}
  local_def_counts: dict[int, int] = {}
  for st in ir.walk_stmts(sub_fn.body):
    for dv in ir.stmt_defs(st):
      local_def_counts[dv.uid] = local_def_counts.get(dv.uid, 0) + 1
  res_uid_counts: dict[int, int] = {}
  for r in sub_fn.results:
    if isinstance(r, ir.Var):
      res_uid_counts[r.uid] = res_uid_counts.get(r.uid, 0) + 1

  subst: dict[int, ir.Expr] = {p.uid: a for p, a in zip(sub_fn.params, s.args) if isinstance(p, ir.Var)}
  cloner = clone.Cloner(subst=subst, home=fn.scope)
  cloner.scopes[id(sub_fn.scope)] = fn.scope

  # Bind singly-defined local results directly to caller's s.outs vars to avoid alias Assigns!
  direct_bound: set[int] = set()
  for k, (sub_r, call_o) in enumerate(zip(sub_fn.results, s.outs)):
    if (
      isinstance(sub_r, ir.Var)
      and sub_r.uid not in param_uids
      and local_def_counts.get(sub_r.uid, 0) == 1
      and res_uid_counts.get(sub_r.uid, 0) == 1
      and sub_r.type == call_o.type
    ):
      cloner.m[sub_r.uid] = call_o
      direct_bound.add(k)

  inlined = cloner.block(sub_fn.body)
  _reparent_sub_scopes(inlined, cloner, sub_fn.scope, fn.scope)

  owned_uids = {v.uid for v in fn.scope.owned}
  for ov in sub_fn.scope.owned:
    mv = cloner.var(ov)
    if mv.uid not in owned_uids:
      fn.scope.owned.append(mv)
      owned_uids.add(mv.uid)

  for k, (sub_r, call_o) in enumerate(zip(sub_fn.results, s.outs)):
    if k not in direct_bound:
      mapped_r = cloner.expr(sub_r)
      if isinstance(call_o.type, BufType):
        inlined.append(ir.Incref(mapped_r))
      inlined.append(ir.Assign(call_o, mapped_r))
  return inlined


def _find_peelable_exit_map(sub_fn: ir.Function, out_k: int) -> tuple[int, int, list[ir.Var]] | None:
  """Locate ``(alloc_idx, map_idx, extra_outs)`` for peeling exit port ``out_k`` out of ``sub_fn``."""
  if not _sub_is_unlowered(sub_fn) or len(sub_fn.body) <= 2:
    return None
  r_out = sub_fn.results[out_k]
  if not (isinstance(r_out, ir.Var) and isinstance(r_out.type, BufType)):
    return None
  # Ensure r_out is not also returned at another result index
  if sum(1 for r in sub_fn.results if isinstance(r, ir.Var) and r.uid == r_out.uid) != 1:
    return None

  alloc_idx: int | None = None
  map_idx: int | None = None
  for i, st in enumerate(sub_fn.body):
    if isinstance(st, ir.Alloc) and st.var.uid == r_out.uid and not st.stack:
      if alloc_idx is not None:
        return None
      alloc_idx = i
    elif isinstance(st, ir.IndexMap) and r_out.uid in _map_written_buf_uids(st):
      if map_idx is not None:
        return None
      map_idx = i

  if alloc_idx is None or map_idx is None or alloc_idx >= map_idx:
    return None
  m_stmt = sub_fn.body[map_idx]
  assert isinstance(m_stmt, ir.IndexMap)
  if not _is_lightweight_pure_map(m_stmt):
    return None
  if _map_written_buf_uids(m_stmt) != {r_out.uid}:
    return None

  # r_out must not be read or written by any other statement in sub_fn.body
  for i, st in enumerate(sub_fn.body):
    if i in (alloc_idx, map_idx):
      continue
    if _stmt_mentions_uid(st, r_out.uid):
      return None

  # Collect variables needed by alloc_stmt and m_stmt
  param_uids = {p.uid for p in sub_fn.params if isinstance(p, ir.Var)}
  other_res_uids = {r.uid for j, r in enumerate(sub_fn.results) if j != out_k and isinstance(r, ir.Var)}
  owned_uids = {v.uid for v in sub_fn.scope.owned}
  def_idx: dict[int, int] = {}
  buf_written_after: set[int] = set()
  for i, st in enumerate(sub_fn.body):
    for sub in ir.walk_stmts([st]):
      for dv in ir.stmt_defs(sub):
        def_idx.setdefault(dv.uid, i)
      if i > map_idx:
        if isinstance(sub, ir.Store):
          buf_written_after.add(sub.buf.uid)
        elif isinstance(sub, ir.IndexScatter):
          buf_written_after.update(u.buf.uid for u in sub.updates)

  needed: list[ir.Var] = []
  seen_n: set[int] = {r_out.uid}
  for v in (*_stmt_read_vars(sub_fn.body[alloc_idx]), *_stmt_read_vars(m_stmt)):
    if v.uid not in seen_n:
      seen_n.add(v.uid)
      needed.append(v)

  extra_scalars: list[ir.Var] = []
  extra_bufs: list[ir.Var] = []
  for v in needed:
    if isinstance(v.type, BufType) and v.uid in buf_written_after:
      return None
    if v.uid in param_uids or v.uid in other_res_uids:
      continue
    dpos = def_idx.get(v.uid)
    if dpos is None or dpos >= map_idx:
      return None
    if isinstance(v.type, BufType):
      if v.uid not in owned_uids:
        return None
      extra_bufs.append(v)
    else:
      extra_scalars.append(v)

  # Ensure peeling leaves real interior statements (not an empty subfunction)
  if len(sub_fn.body) - 2 == 0:
    return None
  return alloc_idx, map_idx, [*extra_scalars, *extra_bufs]


def _build_exit_peeled_sub(
  sub_fn: ir.Function,
  out_k: int,
  alloc_idx: int,
  map_idx: int,
  extra_outs: list[ir.Var],
  new_idx: int,
) -> ir.Function:
  """Clone ``sub_fn`` with ``alloc_idx`` & ``map_idx`` removed and ``extra_outs`` appended to results."""
  sub_scope = ir.Scope("function")
  new_params = [ir.Var(p.name, p.type) for p in sub_fn.params if isinstance(p, ir.Var)]
  subst: dict[int, ir.Expr] = {p.uid: np for p, np in zip(sub_fn.params, new_params) if isinstance(p, ir.Var)}
  cloner = clone.Cloner(subst=subst, home=sub_scope)
  cloner.scopes[id(sub_fn.scope)] = sub_scope

  kept_stmts = [st for i, st in enumerate(sub_fn.body) if i not in (alloc_idx, map_idx)]
  new_body = cloner.block(kept_stmts)
  _reparent_sub_scopes(new_body, cloner, sub_fn.scope, sub_scope)

  raw_results = [r for j, r in enumerate(sub_fn.results) if j != out_k] + list(extra_outs)
  new_results = [cloner.var(r) for r in raw_results if isinstance(r, ir.Var)]
  extra_buf_uids = {v.uid for v in extra_outs if isinstance(v.type, BufType)}
  sub_scope.owned = [cloner.var(v) for v in sub_fn.scope.owned if v.uid not in extra_buf_uids]

  dim_samples: dict[int, int] = {}
  dim_facts: dict[int, tuple] = {}
  for p, np in zip(sub_fn.params, new_params):
    if isinstance(p, ir.Var):
      if p.uid in sub_fn.dim_samples:
        dim_samples[np.uid] = sub_fn.dim_samples[p.uid]
      if p.uid in sub_fn.dim_facts:
        dim_facts[np.uid] = sub_fn.dim_facts[p.uid]
  disjoint_vars = {
    np.uid for p, np in zip(sub_fn.params, new_params) if isinstance(p, ir.Var) and p.uid in sub_fn.disjoint_var_params
  }

  peeled = ir.Function(
    name=f"{sub_fn.name}_peelx_{new_idx}",
    params=new_params,
    body=new_body,
    results=new_results,
    scope=sub_scope,
    loc=sub_fn.loc,
    dim_facts=dim_facts,
    dim_samples=dim_samples,
    order_guards=list(sub_fn.order_guards),
    dim_guards=set(sub_fn.dim_guards),
    disjoint_var_params=disjoint_vars,
  )
  peeled._is_subfunction = True  # type: ignore[attr-defined]
  peeled._outline_summary = _build_outline_summary(peeled)  # type: ignore[attr-defined]
  return peeled


def _find_peelable_entry_map(sub_fn: ir.Function, param_idx: int) -> tuple[list[int], int, int, ir.Var] | None:
  """Locate ``(pre_assign_indices, alloc_idx, map_idx, mid_buf)`` for peeling entry param ``param_idx``."""
  if not _sub_is_unlowered(sub_fn) or len(sub_fn.body) <= 2:
    return None
  p_in = sub_fn.params[param_idx]
  if not (isinstance(p_in, ir.Var) and isinstance(p_in.type, BufType)):
    return None

  param_uids = {p.uid for p in sub_fn.params if isinstance(p, ir.Var)}
  owned_uids = {v.uid for v in sub_fn.scope.owned}
  res_uids = {r.uid for r in sub_fn.results if isinstance(r, ir.Var)}

  # Locate the unique IndexMap consuming p_in
  map_idx: int | None = None
  for i, st in enumerate(sub_fn.body):
    if _stmt_mentions_uid(st, p_in.uid):
      if isinstance(st, ir.IndexMap) and map_idx is None:
        map_idx = i
      else:
        return None
  if map_idx is None:
    return None
  m_stmt = sub_fn.body[map_idx]
  assert isinstance(m_stmt, ir.IndexMap)
  if not _is_lightweight_pure_map(m_stmt):
    return None
  written = _map_written_buf_uids(m_stmt)
  if len(written) != 1:
    return None
  mid_uid = next(iter(written))
  if mid_uid not in owned_uids or mid_uid in res_uids:
    return None

  # Locate the Alloc for mid_uid before map_idx
  alloc_idx: int | None = None
  mid_buf: ir.Var | None = None
  for i in range(map_idx):
    st = sub_fn.body[i]
    if isinstance(st, ir.Alloc) and st.var.uid == mid_uid and not st.stack:
      alloc_idx = i
      mid_buf = st.var
      break
  if alloc_idx is None or mid_buf is None:
    return None

  # Collect pure scalar Assign dependencies before map_idx that depend only on sub_fn.params
  assign_by_uid: dict[int, tuple[int, ir.Assign]] = {}
  for i in range(map_idx):
    st = sub_fn.body[i]
    if isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType) and is_pure_expr(st.value):
      assign_by_uid[st.var.uid] = (i, st)

  pre_assign_indices: set[int] = set()
  worklist = [v for v in (*_stmt_read_vars(sub_fn.body[alloc_idx]), *_stmt_read_vars(m_stmt)) if v.uid != mid_uid]
  visited: set[int] = {mid_uid}
  while worklist:
    v = worklist.pop()
    if v.uid in visited or v.uid in param_uids:
      continue
    visited.add(v.uid)
    hit = assign_by_uid.get(v.uid)
    if hit is None:
      return None
    a_idx, a_stmt = hit
    pre_assign_indices.add(a_idx)
    for dep in _stmt_read_vars(a_stmt):
      if dep.uid not in visited:
        worklist.append(dep)

  # Ensure mid_buf is never overwritten after map_idx (read-only inside sub_peeled!)
  for st in sub_fn.body[map_idx + 1 :]:
    for sub in ir.walk_stmts([st]):
      if isinstance(sub, ir.Store) and sub.buf.uid == mid_uid:
        return None
      if isinstance(sub, ir.IndexScatter) and any(u.buf.uid == mid_uid for u in sub.updates):
        return None

  if len(sub_fn.body) - 2 <= 0:
    return None
  return sorted(pre_assign_indices), alloc_idx, map_idx, mid_buf


def _build_entry_peeled_sub(
  sub_fn: ir.Function,
  alloc_idx: int,
  map_idx: int,
  mid_buf: ir.Var,
  new_idx: int,
) -> ir.Function:
  """Clone ``sub_fn`` with ``alloc_idx`` & ``map_idx`` removed and ``mid_buf`` added as a parameter."""
  sub_scope = ir.Scope("function")
  new_params = [ir.Var(p.name, p.type) for p in sub_fn.params if isinstance(p, ir.Var)]
  p_mid = ir.Var(f"pe_{mid_buf.name}", mid_buf.type)
  new_params.append(p_mid)
  subst: dict[int, ir.Expr] = {p.uid: np for p, np in zip(sub_fn.params, new_params) if isinstance(p, ir.Var)}
  subst[mid_buf.uid] = p_mid

  cloner = clone.Cloner(subst=subst, home=sub_scope)
  cloner.scopes[id(sub_fn.scope)] = sub_scope
  kept_stmts = [st for i, st in enumerate(sub_fn.body) if i not in (alloc_idx, map_idx)]
  new_body = cloner.block(kept_stmts)
  _reparent_sub_scopes(new_body, cloner, sub_fn.scope, sub_scope)

  new_results = [cloner.var(r) for r in sub_fn.results if isinstance(r, ir.Var)]
  sub_scope.owned = [cloner.var(v) for v in sub_fn.scope.owned if v.uid != mid_buf.uid]

  dim_samples: dict[int, int] = {}
  dim_facts: dict[int, tuple] = {}
  for p, np in zip(sub_fn.params, new_params):
    if isinstance(p, ir.Var):
      if p.uid in sub_fn.dim_samples:
        dim_samples[np.uid] = sub_fn.dim_samples[p.uid]
      if p.uid in sub_fn.dim_facts:
        dim_facts[np.uid] = sub_fn.dim_facts[p.uid]
  disjoint_vars = {
    np.uid for p, np in zip(sub_fn.params, new_params) if isinstance(p, ir.Var) and p.uid in sub_fn.disjoint_var_params
  }
  disjoint_vars.add(p_mid.uid)

  peeled = ir.Function(
    name=f"{sub_fn.name}_peele_{new_idx}",
    params=new_params,
    body=new_body,
    results=new_results,
    scope=sub_scope,
    loc=sub_fn.loc,
    dim_facts=dim_facts,
    dim_samples=dim_samples,
    order_guards=list(sub_fn.order_guards),
    dim_guards=set(sub_fn.dim_guards),
    disjoint_var_params=disjoint_vars,
  )
  peeled._is_subfunction = True  # type: ignore[attr-defined]
  peeled._outline_summary = _build_outline_summary(peeled)  # type: ignore[attr-defined]
  return peeled


def _compact_unused_subfunctions(fn: ir.Function) -> None:
  """Drop unreferenced subfunctions from ``fn.subfunctions`` and compact ``CallSub.sub_idx``."""
  if not fn.subfunctions:
    return
  used: set[int] = set()
  work = [fn.body]
  while work:
    blk = work.pop()
    for st in ir.walk_stmts(blk):
      if isinstance(st, ir.CallSub) and 0 <= st.sub_idx < len(fn.subfunctions):
        if st.sub_idx not in used:
          used.add(st.sub_idx)
          work.append(fn.subfunctions[st.sub_idx].body)
  if len(used) == len(fn.subfunctions):
    return
  remap: dict[int, int] = {}
  new_subs: list[ir.Function] = []
  for old_i, sub in enumerate(fn.subfunctions):
    if old_i in used:
      remap[old_i] = len(new_subs)
      new_subs.append(sub)
  for blk in (fn.body, *(sub.body for sub in new_subs)):
    for st in ir.walk_stmts(blk):
      if isinstance(st, ir.CallSub) and st.sub_idx in remap:
        st.sub_idx = remap[st.sub_idx]
  fn.subfunctions = new_subs


def _inline_single_call_compact_modular_subs(fn: ir.Function) -> bool:
  """Inline compact single-call modular subfunctions (e.g. distinct static ops in GroupBy.agg).

  When a loop/frame calls a helper with distinct static specializations so a modular subfunction
  is only ever invoked ONCE, keeping a small (<= 45-stmt) subfunction outlined provides zero
  code-sharing benefit while severing sibling/vertical fusion (e.g. multi-target scatter fusion).
  """
  if not fn.subfunctions:
    return False
  call_counts: dict[int, int] = {}
  for blk in (fn.body, *(sf.body for sf in fn.subfunctions)):
    for st in ir.walk_stmts(blk):
      if isinstance(st, ir.CallSub):
        call_counts[st.sub_idx] = call_counts.get(st.sub_idx, 0) + 1

  changed = False
  new_body: list[ir.Stmt] = []
  for st in fn.body:
    if isinstance(st, ir.CallSub) and 0 <= st.sub_idx < len(fn.subfunctions):
      sub_fn = fn.subfunctions[st.sub_idx]
      if (
        call_counts.get(st.sub_idx, 0) == 1
        and sub_fn.name.startswith("mod_")
        and _sub_is_unlowered(sub_fn)
        and sum(1 for _ in ir.walk_stmts(sub_fn.body)) <= 45
      ):
        inlined = _inline_callsub(fn, st, sub_fn)
        if inlined is not None:
          new_body.extend(inlined)
          changed = True
          continue
    new_body.append(st)
  if changed:
    fn.body = new_body
    _compact_unused_subfunctions(fn)
  return changed


def peel_call_boundaries(fn: ir.Function, options, ctx=None) -> bool:
  """Inspect every ``CallSub`` via :func:`classify_call_boundary` and peel/inline non-inert edges."""
  if not fn.subfunctions or not getattr(options, "fusion", True):
    return False
  if getattr(fn, "_is_subfunction", False):
    return False

  any_changed = False
  if _inline_single_call_compact_modular_subs(fn):
    if ctx is not None:
      ctx.notify_block_changed()
    any_changed = True
    if not fn.subfunctions:
      return True

  for _round in range(2):
    top_calls = [(i, s) for i, s in enumerate(fn.body) if isinstance(s, ir.CallSub)]
    if not top_calls:
      break

    if ctx is not None:
      graph = ctx.algebraic_graph
    else:
      leaves = [(f"p_{i}", p, 0) for i, p in enumerate(fn.params)]
      graph = lift_algebraic_graph(fn, leaves, {})

    call_nodes = [n for n in graph.nodes.values() if isinstance(n, CallNode)]
    if len(call_nodes) != len(top_calls):
      break

    # Pre-index caller consumers & SharedInputs membership for fusion-partner validation
    consumers_of: dict[str, list[AlgExpr]] = {}
    for node in graph.nodes.values():
      for src in _direct_inputs_of_node(node):
        consumers_of.setdefault(src, []).append(node)
    # Only count SharedInputs against a non-CallNode sibling (two CallSub layers sharing a causal
    # mask should stay outlined unless they have a genuine peelable entry/exit fusion partner).
    shared_with_non_call: set[str] = set()
    for rel in graph.relations:
      if isinstance(rel, SharedInputs):
        non_call_nids = [
          nid
          for nid in rel.nodes
          if isinstance(graph.nodes.get(nid), (MapExpr, ReduceExpr, ScatterExpr, ExpandExpr, RecurrenceExpr))
        ]
        if non_call_nids:
          shared_with_non_call.update(rel.nodes)

    # Pre-index which top-level non-CallSub statements read each buffer uid (for exact multi-output
    # port attribution so a saved residual port never falsely triggers INLINE_CANCEL for port 0!).
    buf_non_call_readers: dict[int, list[ir.Stmt]] = {}
    for st_b in fn.body:
      if isinstance(st_b, ir.CallSub):
        continue
      for rv in _stmt_read_vars(st_b):
        if isinstance(rv.type, BufType):
          buf_non_call_readers.setdefault(rv.uid, []).append(st_b)

    profile_cache: dict[int, object] = {}
    calls_by_sub: dict[int, list[tuple[int, ir.CallSub]]] = {}
    for stmt_idx, s in top_calls:
      calls_by_sub.setdefault(s.sub_idx, []).append((stmt_idx, s))

    replacements: dict[int, list[ir.Stmt]] = {}
    # Collect per-subfunction peel candidates so we avoid splitting large multi-call subfunctions
    # into duplicate compiled copies and uniformly peel zero-extra-buffer skins across all call sites.
    exit_candidates: dict[int, tuple[int, list[int]]] = {}  # sub_idx -> (out_k, [stmt_idx, ...])
    entry_candidates: dict[int, tuple[int, list[int]]] = {}  # sub_idx -> (param_idx, [stmt_idx, ...])

    for (stmt_idx, s), cnode in zip(top_calls, call_nodes):
      if not (0 <= s.sub_idx < len(fn.subfunctions)):
        continue
      sub_fn = fn.subfunctions[s.sub_idx]
      if not _sub_is_unlowered(sub_fn):
        continue
      profile = cnode.profile
      if profile is None:
        if s.sub_idx not in profile_cache:
          profile_cache[s.sub_idx] = compute_boundary_profile(sub_fn)
        profile = profile_cache[s.sub_idx]  # type: ignore[assignment]

      action = classify_call_boundary(graph, cnode, profile)  # type: ignore[arg-type]
      if action is BoundaryAction.INERT:
        continue

      # For multi-output subfunctions (e.g. modular AD forward subfunctions returning primal + saved
      # residuals), restrict exit-port classification to ports actually read by non-CallSub caller ops!
      if len(s.outs) > 1 and action is BoundaryAction.INLINE_CANCEL:
        active_exit_ports = [
          xp
          for xp in profile.exit_frontier  # type: ignore[union-attr]
          if xp.index < len(s.outs) and buf_non_call_readers.get(s.outs[xp.index].uid)
        ]
        # Re-check whether any actively consumed port truly cancels (vs a peelable Map port)
        active_cancels = any(
          xp.is_normalized
          or xp.is_separable
          or xp.has_semiring
          or bool(xp.combiner_laws)
          or any(a != b for a, b in xp.homomorphisms)
          for xp in active_exit_ports
        )
        if not active_cancels:
          if any(xp.peelable for xp in active_exit_ports):
            action = BoundaryAction.PEEL_EXIT
          else:
            action = BoundaryAction.PEEL_ENTRY

      if action is BoundaryAction.INLINE_CANCEL:
        inlined = _inline_callsub(fn, s, sub_fn)
        if inlined is not None:
          replacements[stmt_idx] = inlined
        continue

      if action is BoundaryAction.PEEL_EXIT:
        # Never un-outline post-hoc outlined blocks, large multi-output backward subfunctions
        # (e.g. modular AD bwd with 10+ gradient outputs), or subfunctions already exit-peeled.
        if not sub_fn.name.startswith("mod_") or "_peelx_" in sub_fn.name or len(sub_fn.results) > 3:
          action = BoundaryAction.PEEL_ENTRY
        else:
          # Gate exit peeling on a genuine fusion partner (caller op, peelable next-CallNode entry, or non-call SharedInputs)
          cons_list = consumers_of.get(cnode.node_id, [])
          has_partner = cnode.node_id in shared_with_non_call or any(
            (
              isinstance(c, (MapExpr, ReduceExpr, ScatterExpr, ExpandExpr, RecurrenceExpr))
              and not (isinstance(c, MapExpr) and c.ordered)
            )
            or (
              isinstance(c, CallNode)
              and c.profile is not None
              and any(
                ep.peelable and ep.index < len(c.direct_arg_nodes) and c.direct_arg_nodes[ep.index] == cnode.node_id
                for ep in c.profile.entry_frontier
              )
            )
            for c in cons_list
          )
          if not has_partner:
            # Fall through to check peelable entry if exit has no direct fusion partner
            action = BoundaryAction.PEEL_ENTRY
          else:
            picked_exit = False
            for xp in profile.exit_frontier:  # type: ignore[union-attr]
              if not xp.peelable:
                continue
              # When multi-output, only peel an exit port actually consumed by a caller op or peelable CallNode
              if len(s.outs) > 1 and xp.index < len(s.outs):
                out_uid = s.outs[xp.index].uid
                if not buf_non_call_readers.get(out_uid) and not any(
                  isinstance(c, CallNode)
                  and c.profile is not None
                  and any(
                    ep.peelable and ep.index < len(c.direct_arg_nodes) and c.direct_arg_nodes[ep.index] == cnode.node_id
                    for ep in c.profile.entry_frontier
                  )
                  for c in cons_list
                ):
                  continue
              if _find_peelable_exit_map(sub_fn, xp.index) is None:
                continue
              prev = exit_candidates.get(s.sub_idx)
              if prev is None:
                exit_candidates[s.sub_idx] = (xp.index, [stmt_idx])
              elif prev[0] == xp.index:
                prev[1].append(stmt_idx)
              picked_exit = True
              break
            if picked_exit:
              continue
            # Exit Map was fused into a reduction/matmul (not separately peelable): try entry skin!
            action = BoundaryAction.PEEL_ENTRY

      if action is BoundaryAction.PEEL_ENTRY:
        if not sub_fn.name.startswith("mod_") or "_peele_" in sub_fn.name:
          continue
        for ep in profile.entry_frontier:  # type: ignore[union-attr]
          if not ep.peelable or ep.mutated or ep.index >= len(cnode.direct_arg_nodes):
            continue
          prod_nid = cnode.direct_arg_nodes[ep.index]
          if prod_nid is None:
            continue
          prod = graph.nodes.get(prod_nid)
          if not (
            (isinstance(prod, MapExpr) and not prod.ordered) or (isinstance(prod, ExpandExpr) and prod.is_filter)
          ):
            continue
          if _find_peelable_entry_map(sub_fn, ep.index) is None:
            continue
          prev_e = entry_candidates.get(s.sub_idx)
          if prev_e is None:
            entry_candidates[s.sub_idx] = (ep.index, [stmt_idx])
          elif prev_e[0] == ep.index:
            prev_e[1].append(stmt_idx)
          break

    # Apply exit peels (uniformly across all sites when zero net extra buffers, avoiding duplication)
    for sub_idx, (out_k, want_sites) in exit_candidates.items():
      sub_fn = fn.subfunctions[sub_idx]
      found = _find_peelable_exit_map(sub_fn, out_k)
      if found is None:
        continue
      a_idx, m_idx, extra_outs = found
      n_extra_bufs = sum(1 for v in extra_outs if isinstance(v.type, BufType))
      all_sites = [(si, cs) for si, cs in calls_by_sub.get(sub_idx, ()) if si not in replacements]
      want_set = {si for si in want_sites if si not in replacements}
      if not want_set:
        continue
      if len(all_sites) > 1 and len(want_set) < len(all_sites):
        if n_extra_bufs <= 1:
          # Zero net extra output buffers: peel uniformly across all sites to avoid duplicating sub_fn.
          target_sites = all_sites
        elif len(sub_fn.body) > 40:
          # Do not clone a large multi-call subfunction to peel a multi-buffer exit at a subset of sites.
          continue
        else:
          target_sites = [(si, cs) for si, cs in all_sites if si in want_set]
      else:
        target_sites = [(si, cs) for si, cs in all_sites if si in want_set]

      peeled_idx = len(fn.subfunctions)
      peeled_sub = _build_exit_peeled_sub(sub_fn, out_k, a_idx, m_idx, extra_outs, peeled_idx)
      fn.subfunctions.append(peeled_sub)

      for stmt_idx, s in target_sites:
        extra_call_outs: list[ir.Var] = []
        for ev in extra_outs:
          cov = ir.Var(f"px_{ev.name}", ev.type)
          extra_call_outs.append(cov)
          if isinstance(cov.type, BufType):
            fn.scope.owned.append(cov)
        new_outs = tuple(o for j, o in enumerate(s.outs) if j != out_k) + tuple(extra_call_outs)

        subst: dict[int, ir.Expr] = {p.uid: a for p, a in zip(sub_fn.params, s.args) if isinstance(p, ir.Var)}
        for j, (sr, co) in enumerate(zip(sub_fn.results, s.outs)):
          if j != out_k and isinstance(sr, ir.Var):
            subst[sr.uid] = co
        for ev, cov in zip(extra_outs, extra_call_outs):
          subst[ev.uid] = cov

        r_out = sub_fn.results[out_k]
        assert isinstance(r_out, ir.Var)
        cloner = clone.Cloner(subst=subst, home=fn.scope)
        cloner.scopes[id(sub_fn.scope)] = fn.scope
        cloner.m[r_out.uid] = s.outs[out_k]
        peeled_tail = cloner.block([sub_fn.body[a_idx], sub_fn.body[m_idx]])
        _reparent_sub_scopes(peeled_tail, cloner, sub_fn.scope, fn.scope)

        replacements[stmt_idx] = [
          ir.CallSub(peeled_idx, s.args, new_outs, s.slot_base),
          *peeled_tail,
        ]

    # Apply entry peels (uniformly across remaining sites to avoid duplicating sub_fn)
    for sub_idx, (param_idx, want_sites) in entry_candidates.items():
      sub_fn = fn.subfunctions[sub_idx]
      found_e = _find_peelable_entry_map(sub_fn, param_idx)
      if found_e is None:
        continue
      pre_idxs, a_idx, m_idx, mid_buf = found_e
      all_sites = [(si, cs) for si, cs in calls_by_sub.get(sub_idx, ()) if si not in replacements]
      want_set = {si for si in want_sites if si not in replacements}
      if not want_set:
        continue
      target_sites = all_sites if len(all_sites) > 1 else [(si, cs) for si, cs in all_sites if si in want_set]

      peeled_idx = len(fn.subfunctions)
      peeled_sub = _build_entry_peeled_sub(sub_fn, a_idx, m_idx, mid_buf, peeled_idx)
      fn.subfunctions.append(peeled_sub)

      for stmt_idx, s in target_sites:
        mid_caller = ir.Var(f"pe_{mid_buf.name}", mid_buf.type)
        fn.scope.owned.append(mid_caller)
        subst_e: dict[int, ir.Expr] = {p.uid: a for p, a in zip(sub_fn.params, s.args) if isinstance(p, ir.Var)}
        cloner_e = clone.Cloner(subst=subst_e, home=fn.scope)
        cloner_e.scopes[id(sub_fn.scope)] = fn.scope
        cloner_e.m[mid_buf.uid] = mid_caller
        peel_stmts_src = [*(sub_fn.body[pi] for pi in pre_idxs), sub_fn.body[a_idx], sub_fn.body[m_idx]]
        peeled_head = cloner_e.block(peel_stmts_src)
        _reparent_sub_scopes(peeled_head, cloner_e, sub_fn.scope, fn.scope)

        replacements[stmt_idx] = [
          *peeled_head,
          ir.CallSub(peeled_idx, (*s.args, mid_caller), s.outs, s.slot_base),
        ]

    if not replacements:
      break

    new_body: list[ir.Stmt] = []
    for i, st in enumerate(fn.body):
      rep = replacements.get(i)
      if rep is not None:
        new_body.extend(rep)
      else:
        new_body.append(st)
    fn.body = new_body
    _compact_unused_subfunctions(fn)
    if ctx is not None:
      ctx.notify_block_changed()
    any_changed = True

  return any_changed


__all__ = ["peel_call_boundaries"]
