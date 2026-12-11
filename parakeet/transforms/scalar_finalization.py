"""Schedule scalar tensor writes and their final reductions on CUDA."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from ..ndtypes import BufType
from ..syntax import ir
from .algebraic_properties import infer_fold_identity, is_associative_fold
from .tiling import analyze_fold_monoid


class _FinalBody(list):
  """Kernel body list for :class:`Finalization` that routes top-level
  ``ir.Release`` statements (e.g. carried-partial scratch buffers) into
  ``Finalization.releases`` so they execute on the host after the 1-thread
  finalization kernel."""

  def __init__(self, releases: list, items=()) -> None:
    super().__init__()
    self._releases = releases
    self.extend(items)

  def append(self, item) -> None:
    if isinstance(item, ir.Release):
      self._releases.append(item)
    else:
      super().append(item)

  def extend(self, items) -> None:
    for item in items:
      self.append(item)


@dataclass
class Finalization:
  body: list = field(default_factory=list)
  releases: list = field(default_factory=list)

  def __post_init__(self) -> None:
    if not isinstance(self.body, _FinalBody):
      self.body = _FinalBody(self.releases, self.body)


def _is_pure_scalar_expr(expr: ir.Expr) -> bool:
  return all(
    isinstance(x, (ir.Const, ir.Var, ir.Cast, ir.Prim)) and not isinstance(x.type, BufType) for x in ir.walk_expr(expr)
  )


def _is_finalizable_reduce(s: ir.IndexReduce, definitions: Counter) -> bool:
  """True when ``s`` is a parallel associative reduction whose partial-combine
  finalization can run entirely inside a 1-thread CUDA kernel without host syncs."""
  if not s.parallel or not s.folds:
    return False
  if not all(is_associative_fold(f, s.body)[0] for f in s.folds):
    return False
  if s.where is not None and not all(
    not f.carries and is_associative_fold(f, s.body)[0] and infer_fold_identity(f, s.body) is not None for f in s.folds
  ):
    return False
  seeded = s.folds[0].init is not None
  if seeded:
    for f in s.folds:
      if f.init is None or f.carries or not _is_pure_scalar_expr(f.init):
        return False
      if any(definitions[v.uid] > 1 for v in ir.walk_expr(f.init) if isinstance(v, ir.Var)):
        return False
  else:
    if s.where is not None:
      return False
    if any(f.init is not None for f in s.folds):
      return False
    if not any(f.empty is not None for f in s.folds):
      return False
  for f in s.folds:
    info = analyze_fold_monoid(f)
    if not info.associative:
      return False
    if f.combine or f.carries:
      for st in ir.walk_stmts(f.combine):
        if not isinstance(st, (ir.Assign, ir.If, ir.Comment)):
          return False
        if isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
          return False
        if not all(_is_pure_scalar_expr(e) for e in ir.stmt_exprs(st)):
          return False
      if not _is_pure_scalar_expr(f.combined):
        return False
      if any(not _is_pure_scalar_expr(cy.combined) for cy in f.carries):
        return False
  return True


def plan_scalar_results(fn):
  """Find device-backed scalar expressions that feed a singleton array store."""
  outputs = {
    r.buf.uid for r in fn.results if isinstance(r, ir.ArrayResult) and not r.shape and isinstance(r.buf, ir.Var)
  }
  # The scalar adjoint of a tensor operation may live in an internal singleton
  # rather than a function result. Its producer and consumers share device storage.
  outputs.update(
    s.var.uid for s in fn.body if isinstance(s, ir.Alloc) and isinstance(s.count, ir.Const) and s.count.value == 1
  )
  if not outputs:
    return {}
  definitions = Counter()
  consumers = defaultdict(set)

  def record_uses(expressions, consumer):
    for e in expressions:
      for v in ir.walk_expr(e):
        if isinstance(v, ir.Var):
          consumers[v.uid].add(id(consumer))

  for s in ir.walk_stmts(fn.body):
    definitions.update(v.uid for v in ir.stmt_defs(s))
    record_uses(ir.stmt_exprs(s), s)
  for r in fn.results:
    record_uses((r.buf, r.offset, *r.shape, *r.strides) if isinstance(r, ir.ArrayResult) else (r,), r)

  locations = {}
  sources = {}
  for s in fn.body:
    if isinstance(s, ir.Assign) and not isinstance(s.var.type, BufType):
      if _is_pure_scalar_expr(s.value):
        sources[s.var.uid] = s
    elif isinstance(s, ir.IndexReduce) and _is_finalizable_reduce(s, definitions):
      for f in s.folds:
        sources[f.result.uid] = s
        for cy in f.carries:
          sources[cy.result.uid] = s
    elif (
      isinstance(s, ir.Store)
      and not s.atomic
      and s.buf.uid in outputs
      and isinstance(s.index, ir.Const)
      and s.index.value == 0
    ):
      if any(isinstance(node, ir.Load) for node in ir.walk_expr(s.value)) and all(
        isinstance(node, (ir.Const, ir.Var, ir.Load, ir.Cast, ir.Prim)) for node in ir.walk_expr(s.value)
      ):
        locations[id(s)] = Finalization()
        continue
      producers = {}
      work = [s.value]
      has_fold = False
      while work:
        value = work.pop()
        if not all(isinstance(x, (ir.Var, ir.Const, ir.Cast, ir.Prim)) for x in ir.walk_expr(value)):
          break
        refs = [v.uid for v in ir.walk_expr(value) if isinstance(v, ir.Var)]
        if any(definitions[uid] > 1 for uid in refs):
          break
        for uid in refs:
          if uid not in producers and uid in sources:
            source = producers[uid] = sources[uid]
            if isinstance(source, ir.Assign):
              work.append(source.value)
            else:
              for f in source.folds:
                producers[f.result.uid] = source
                for cy in f.carries:
                  producers[cy.result.uid] = source
              has_fold = True
      else:
        selected = {id(s), *(id(p) for p in producers.values())}
        readers = {id(s), *(id(p) for p in producers.values() if isinstance(p, ir.Assign))}
        if has_fold and all(consumers[uid] <= readers for uid in producers) and selected.isdisjoint(locations):
          final = Finalization()
          locations.update(dict.fromkeys(selected, final))
  return locations


_PURE_HOST_RTCALLS = frozenset({"num_chunks", "num_threads", "rng_key"})


def _expr_is_pure_host(expr: ir.Expr) -> bool:
  for x in ir.walk_expr(expr):
    if isinstance(x, ir.RtCall) and not x.pure and x.name not in _PURE_HOST_RTCALLS:
      return False
  return True


def _all_stmt_defs(stmt: ir.Stmt) -> set[int]:
  out: set[int] = set()
  for sub in ir.walk_stmts([stmt]):
    for v in ir.stmt_defs(sub):
      out.add(v.uid)
  return out


def _all_stmt_uses(stmt: ir.Stmt) -> set[int]:
  out: set[int] = set()
  for sub in ir.walk_stmts([stmt]):
    if isinstance(sub, ir.Store):
      out.add(sub.buf.uid)
    elif isinstance(sub, ir.Release):
      out.add(sub.var.uid)
    elif isinstance(sub, ir.Incref):
      out.add(sub.buf.uid)
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Var):
          out.add(x.uid)
  return out


def _stmt_buf_writes(stmt: ir.Stmt) -> set[int] | None:
  """Return buffer UIDs potentially written by ``stmt``, or None if conservatively unknown."""
  writes: set[int] = set()
  for sub in ir.walk_stmts([stmt]):
    if isinstance(sub, ir.Store):
      writes.add(sub.buf.uid)
    elif isinstance(sub, ir.Alloc):
      writes.add(sub.var.uid)
    elif isinstance(sub, ir.CallSub):
      for arg in sub.args:
        if isinstance(arg, ir.Var) and isinstance(arg.type, BufType):
          writes.add(arg.uid)
    else:
      for e in ir.stmt_exprs(sub):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.RtCall) and not x.pure and x.name not in _PURE_HOST_RTCALLS:
            return None
  return writes


def _stmt_has_gpu_launch(stmt: ir.Stmt) -> bool:
  return any(isinstance(sub, (ir.ParLoop, ir.CallSub)) for sub in ir.walk_stmts([stmt]))


def _pure_host_read_info(stmt: ir.Stmt) -> tuple[set[int], set[int]] | None:
  """If ``stmt`` is a pure host statement reading one or more buffers without side
  effects, return ``(read_buf_uids, mutated_outer_scalar_uids)``; else None."""
  if isinstance(stmt, ir.Assign):
    if isinstance(stmt.var.type, BufType) or not _expr_is_pure_host(stmt.value):
      return None
    bufs = {x.buf.uid for x in ir.walk_expr(stmt.value) if isinstance(x, ir.Load)}
    if not bufs:
      return None
    return bufs, set()
  if isinstance(stmt, ir.ForRange):
    bufs: set[int] = set()
    loop_vars: set[int] = set()
    assigned_vars: set[int] = set()
    used_vars: set[int] = set()
    for sub in ir.walk_stmts([stmt]):
      if isinstance(sub, ir.ForRange):
        loop_vars.add(sub.var.uid)
      elif isinstance(sub, ir.Assign):
        if isinstance(sub.var.type, BufType):
          return None
        assigned_vars.add(sub.var.uid)
      elif isinstance(sub, ir.ReleaseScope):
        if sub.scope.owned:
          return None
      elif not isinstance(sub, (ir.If, ir.Comment)):
        return None
      for e in ir.stmt_exprs(sub):
        if not _expr_is_pure_host(e):
          return None
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Load):
            bufs.add(x.buf.uid)
          elif isinstance(x, ir.Var) and not isinstance(x.type, BufType):
            used_vars.add(x.uid)
    if not bufs:
      return None
    return bufs, (assigned_vars - loop_vars) & used_vars
  return None


def _is_small_host_alloc(alloc: ir.Alloc, pure_assigns: dict[int, ir.Expr]) -> bool:
  c = alloc.count
  if isinstance(c, ir.Const) and isinstance(c.value, int) and c.value <= 4096:
    return True
  if isinstance(c, ir.Var):
    rhs = pure_assigns.get(c.uid)
    if isinstance(rhs, ir.RtCall) and rhs.name in ("num_chunks", "num_threads"):
      return True
  return False


def sink_deferred_host_reads(fn: ir.Function) -> bool:
  """Sink pure host buffer-read reductions/loads past independent GPU launches.

  On GPU backends, a host ``ForRange`` or ``Assign`` that loads from a device
  buffer (such as combining reduction ``partials`` for a returned scalar loss)
  emits ``PARAKEET_DEV_SYNC_READ``, forcing a mid-step stream synchronization
  and splitting CUDA Graphs into multiple segments.  When the resulting scalar
  values are not consumed until later (or only by ``fn.results``), sinking the
  host read, its pure scalar post-processing, and any small-buffer ``Release``
  past independent ``ParLoop`` / ``CallSub`` statements removes the mid-step
  synchronization barrier with identical semantics.
  """
  body = fn.body
  if not any(_stmt_has_gpu_launch(s) for s in body):
    return False

  from .analysis import BufferInfo

  binfo = BufferInfo.analyze(fn)
  returned_bufs = {r.buf.uid for r in fn.results if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var)}
  sunk_ids: set[int] = set()
  changed = False

  while True:
    moved = False
    n = len(body)
    def_counts: Counter[int] = Counter()
    alloc_by_uid: dict[int, ir.Alloc] = {}
    pure_assigns: dict[int, ir.Expr] = {}
    for st in body:
      for uid in _all_stmt_defs(st):
        def_counts[uid] += 1
      if isinstance(st, ir.Alloc):
        alloc_by_uid[st.var.uid] = st
      elif isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType) and _expr_is_pure_host(st.value):
        pure_assigns[st.var.uid] = st.value

    for i in range(n):
      seed = body[i]
      if id(seed) in sunk_ids:
        continue
      info = _pure_host_read_info(seed)
      if info is None:
        continue
      read_bufs, mutated_scalars = info

      # Pull in clean preceding scalar initializers for accumulators mutated by seed
      # (including unseeded reduction seeds such as ``acc = partials[0]``).
      init_indices: set[int] = set()
      init_ok = True
      for v_uid in mutated_scalars:
        init_idx = -1
        for j in range(i - 1, -1, -1):
          st_j = body[j]
          if v_uid in _all_stmt_defs(st_j):
            if (
              isinstance(st_j, ir.Assign)
              and st_j.var.uid == v_uid
              and not isinstance(st_j.var.type, BufType)
              and _expr_is_pure_host(st_j.value)
            ):
              init_idx = j
            break
          if v_uid in _all_stmt_uses(st_j):
            init_idx = -1
            break
        if init_idx < 0:
          init_ok = False
          break
        # Ensure nothing in (init_idx, i) modifies inputs of the initializer or any buffer it reads.
        init_reads = _all_stmt_uses(body[init_idx])
        init_load_bufs = {x.buf.uid for x in ir.walk_expr(body[init_idx].value) if isinstance(x, ir.Load)}
        for m in range(init_idx + 1, i):
          if _all_stmt_defs(body[m]) & init_reads:
            init_ok = False
            break
          if v_uid in _all_stmt_defs(body[m]) or v_uid in _all_stmt_uses(body[m]):
            init_ok = False
            break
          if init_load_bufs:
            mw = _stmt_buf_writes(body[m])
            if mw is None or (mw and binfo.may_alias(init_load_bufs, mw)):
              init_ok = False
              break
        if not init_ok:
          break
        read_bufs |= init_load_bufs
        init_indices.add(init_idx)
      if not init_ok:
        continue

      # Pull in Release(b) for small temporary buffers (e.g. reduction partials) if
      # b has no other references after seed.
      release_indices: set[int] = set()
      max_target = n
      buf_ok = True
      for b_uid in read_bufs:
        rel_idx = -1
        later_ref = False
        for k in range(i + 1, n):
          st_k = body[k]
          if isinstance(st_k, ir.Release) and st_k.var.uid == b_uid:
            if rel_idx < 0:
              rel_idx = k
            else:
              later_ref = True
              break
          elif b_uid in _all_stmt_uses(st_k) or b_uid in _all_stmt_defs(st_k):
            later_ref = True
            break
        if rel_idx >= 0:
          alloc_st = alloc_by_uid.get(b_uid)
          other_bufs = set(alloc_by_uid) - {b_uid}
          if (
            later_ref
            or b_uid in returned_bufs
            or alloc_st is None
            or not _is_small_host_alloc(alloc_st, pure_assigns)
            or (other_bufs and binfo.may_alias({b_uid}, other_bufs))
          ):
            max_target = min(max_target, rel_idx)
          else:
            release_indices.add(rel_idx)
      if not buf_ok:
        continue

      cluster_indices: set[int] = {i, *init_indices, *release_indices}
      cluster_defs: set[int] = set()
      cluster_ext_reads: set[int] = set()
      for idx in sorted(cluster_indices):
        st_c = body[idx]
        st_u = _all_stmt_uses(st_c)
        cluster_ext_reads |= st_u - cluster_defs
        cluster_defs |= _all_stmt_defs(st_c)

      # Ensure no statement between any init_idx and i reads a def from init_indices.
      if init_indices:
        init_defs = set().union(*(_all_stmt_defs(body[j]) for j in init_indices))
        min_init = min(init_indices)
        if any(
          (_all_stmt_uses(body[m]) & init_defs) or (_all_stmt_defs(body[m]) & init_defs)
          for m in range(min_init + 1, i)
          if m not in init_indices
        ):
          continue

      target_pos = max_target
      for k in range(i + 1, max_target):
        if k in cluster_indices:
          continue
        st_k = body[k]
        st_u = _all_stmt_uses(st_k)
        st_d = _all_stmt_defs(st_k)
        st_w = _stmt_buf_writes(st_k)

        # Anti/output dependence on cluster inputs or outputs.
        if st_d & (cluster_ext_reads | cluster_defs):
          target_pos = k
          break
        if st_w is None or (st_w and binfo.may_alias(read_bufs, st_w)):
          target_pos = k
          break
        if isinstance(st_k, ir.ReleaseScope) and any(v.uid in read_bufs for v in st_k.scope.owned):
          target_pos = k
          break
        if isinstance(st_k, ir.Release) and st_k.var.uid in read_bufs:
          target_pos = k
          break

        # Flow dependence: absorb pure single-def scalar post-processing, else stop.
        if st_u & cluster_defs:
          if (
            isinstance(st_k, ir.Assign)
            and not isinstance(st_k.var.type, BufType)
            and _is_pure_scalar_expr(st_k.value)
            and st_k.var.uid not in cluster_ext_reads
            and def_counts[st_k.var.uid] == 1
          ):
            cluster_indices.add(k)
            cluster_ext_reads |= st_u - cluster_defs
            cluster_defs.add(st_k.var.uid)
          else:
            target_pos = k
            break

      # Only sink when moving past at least one GPU launch statement.
      passed_launch = any(_stmt_has_gpu_launch(body[k]) for k in range(i + 1, target_pos) if k not in cluster_indices)
      if not passed_launch:
        continue

      # Never drop a Release past its own scope or leave dangling references.
      sunk_stmts = [body[idx] for idx in sorted(cluster_indices)]
      new_body: list[ir.Stmt] = []
      for k in range(n):
        if k == target_pos:
          new_body.extend(sunk_stmts)
        if k not in cluster_indices:
          new_body.append(body[k])
      if target_pos == n:
        new_body.extend(sunk_stmts)
      body[:] = new_body
      sunk_ids.add(id(seed))
      changed = True
      moved = True
      break
    if not moved:
      break
  return changed
