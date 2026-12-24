"""Horizontal chunk-range-clipped coalescing of independent CPU ``ParLoop``s.

When a CPU function executes a sequence of independent pure map ``ParLoop``s
(for example, per-parameter Adam / SGD optimizer updates across dozens of model
leaves, or multi-output independent projections), each ``ParLoop`` normally pays
a full thread-pool wakeup and barrier synchronization across all CPU cores.

This pass merges contiguous runs of mutually independent, pure, non-aliasing
CPU ``ParLoop(kind="map")`` statements into a single coalesced ``ParLoop`` over
the sum of their element counts ``T = sum(total_k)``. Inside the merged worker,
each sub-loop clips the worker's chunk ``[start, stop)`` against its disjoint
offset interval ``[off_k, off_{k+1})`` **outside** its inner loop:

.. code-block:: c

    if (start < off_k1 && stop > off_k) {
      start_k = max(start, off_k) - off_k;
      stop_k  = min(stop, off_k1) - off_k;
      /* untouched original inner loop body (full SIMD vectorization) */
    }

Soundness invariants:
1. CPU-only (skipped when ``target.is_gpu``; GPU uses ``_batch_maps_block``).
2. Only pure ``kind == "map"`` ``ParLoop``s with no tiled/reduction plans, no
   ``chunk`` index dependency, no ``Check`` / ``Alloc`` / ``RtCall`` / nested
   ``ParLoop`` in their body, and empty ``scope.owned``.
3. Strict non-aliasing & data-dependence check: every buffer written by a
   batched ``ParLoop`` must be a fresh local ``Alloc`` or ``ArrayParam(disjoint=True)``,
   with zero read-after-write, write-after-read, or write-after-write overlaps
   between any two loops in the batch.
4. Intervening pure scalar ``Assign``s and ``Alloc``s hoist before the batch
   only when their inputs are available; intervening ``Release``s sink after
   the batch only when no later hoisted statement uses the released buffer.
"""

from __future__ import annotations

from ..ndtypes import Bool, BufType, Int64
from ..syntax import ir
from ..syntax.ir import (
  Alloc,
  ArrayParam,
  Assign,
  Check,
  Comment,
  Const,
  Expr,
  ForRange,
  If,
  Incref,
  Load,
  ParLoop,
  Prim,
  Release,
  ReleaseScope,
  RtCall,
  Scope,
  Store,
  Var,
  While,
)
from ..syntax.ops import ZERO, iadd, imax, imin, isub

MAX_COALESCED_LOOPS = 16
MAX_COALESCED_BUFS = 80


def _expr_vars(e: Expr) -> set[int]:
  return {x.uid for x in ir.walk_expr(e) if isinstance(x, Var)}


def _is_pure_hoistable_assign(s: Assign) -> bool:
  """True when ``s.value`` has no memory loads and no side effects."""
  for x in ir.walk_expr(s.value):
    if isinstance(x, Load):
      return False
    if isinstance(x, RtCall) and x.name != "num_chunks" and not x.pure:
      return False
  return True


def _analyze_map_parloop(
  pl: ParLoop,
  local_allocs: set[int],
  disjoint_params: set[int],
) -> tuple[set[int], set[int], set[int], set[int]] | None:
  """Return ``(read_bufs, write_bufs, defined_var_uids, used_var_uids)`` if ``pl``
  is eligible for CPU horizontal coalescing, else ``None``."""
  if pl.kind != "map":
    return None
  if (
    pl.shared_tile is not None
    or pl.monoidal_tile is not None
    or pl.warp_reduce is not None
    or pl.column_reduce is not None
    or pl.block_resident is not None
    or pl.chained_scan is not None
    or pl.block_reduce is not None
    or pl.block_filter is not None
    or pl.block_scatter is not None
    or pl.single_thread_blas
  ):
    return None
  if pl.scope.owned:
    return None

  read_bufs: set[int] = set()
  write_bufs: set[int] = set()
  defined_uids: set[int] = {pl.start.uid, pl.stop.uid, pl.chunk.uid}
  used_uids: set[int] = set()

  for st in ir.walk_stmts(pl.body):
    if isinstance(st, (Check, Alloc, Release, ParLoop, ir.IndexMap, ir.IndexReduce, ir.IndexScan, ir.IndexFilter)):
      return None
    if isinstance(st, Store):
      if st.atomic is not None:
        return None
      write_bufs.add(st.buf.uid)
    elif isinstance(st, Assign):
      defined_uids.add(st.var.uid)
    elif isinstance(st, ForRange):
      defined_uids.add(st.var.uid)
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, RtCall) and not x.pure:
          return None
        if isinstance(x, Load):
          read_bufs.add(x.buf.uid)
        elif isinstance(x, Var):
          if x.uid == pl.chunk.uid:
            return None
          used_uids.add(x.uid)

  if not write_bufs:
    return None
  # Strict non-aliasing guard: every written buffer must be a fresh local Alloc
  # or an explicitly disjoint ArrayParam.
  for w_uid in write_bufs:
    if w_uid not in local_allocs and w_uid not in disjoint_params:
      return None

  return read_bufs, write_bufs, defined_uids, used_uids


def _flat_weight(pl: ParLoop) -> int:
  """Only a constant weight can be carried across a combined flat loop."""
  return max(1, int(pl.work.value)) if isinstance(pl.work, Const) else 1


def _build_coalesced_parloop(batch: list[ParLoop]) -> list:
  """Build prefix offset assignments + one coalesced ``ParLoop`` for ``batch``."""
  out: list = []
  offs: list[Expr] = [ZERO]
  cur_off: Expr = ZERO
  for pl in batch:
    t_nonneg = imax(pl.total, ZERO)
    nxt = Var("coal_off", Int64)
    out.append(Assign(nxt, iadd(cur_off, t_nonneg)))
    offs.append(nxt)
    cur_off = nxt

  total_v = cur_off
  nchunks_v = Var("coal_nchunks", Int64)
  out.append(Assign(nchunks_v, RtCall("num_chunks", (total_v, Const(False, Bool)), Int64)))

  chunk_v = Var("coal_chunk", Int64)
  start_v = Var("coal_start", Int64)
  stop_v = Var("coal_stop", Int64)
  scope = Scope("par")

  body: list = []
  for k, pl in enumerate(batch):
    off_lo = offs[k]
    off_hi = offs[k + 1]
    cond = Prim(
      "and",
      (
        Prim("lt", (start_v, off_hi), Bool),
        Prim("gt", (stop_v, off_lo), Bool),
      ),
      Bool,
    )
    sub_body = [st for st in pl.body if not isinstance(st, ReleaseScope)]
    then_blk: list = [
      Assign(pl.start, isub(imax(start_v, off_lo), off_lo) if off_lo is not ZERO else start_v),
      Assign(pl.stop, isub(imin(stop_v, off_hi), off_lo) if off_lo is not ZERO else imin(stop_v, off_hi)),
      *sub_body,
    ]
    body.append(If(cond, then_blk, []))

  body.append(ReleaseScope(scope))
  heavy = any(pl.heavy for pl in batch)
  weight = 1 if heavy else _flat_weight(batch[0])
  out.append(
    ParLoop(
      total=total_v,
      nchunks=nchunks_v,
      chunk=chunk_v,
      start=start_v,
      stop=stop_v,
      body=body,
      scope=scope,
      kind="map",
      loc=batch[0].loc,
      heavy=heavy,
      work=Const(weight, Int64) if weight > 1 else None,
    )
  )
  return out


def _coalesce_block(
  stmts: list,
  local_allocs: set[int],
  disjoint_params: set[int],
) -> list:
  # First recurse into nested control-flow blocks (keeping local_allocs scoped).
  for s in stmts:
    if isinstance(s, Alloc):
      local_allocs.add(s.var.uid)
    elif isinstance(s, If):
      s.then[:] = _coalesce_block(s.then, set(local_allocs), disjoint_params)
      s.orelse[:] = _coalesce_block(s.orelse, set(local_allocs), disjoint_params)
    elif isinstance(s, (ForRange, While)):
      s.body[:] = _coalesce_block(s.body, set(local_allocs), disjoint_params)

  out: list = []
  n = len(stmts)
  i = 0
  while i < n:
    s = stmts[i]
    if not isinstance(s, ParLoop):
      out.append(s)
      i += 1
      continue

    info0 = _analyze_map_parloop(s, local_allocs, disjoint_params)
    if info0 is None:
      out.append(s)
      i += 1
      continue

    r0, w0, def0, use0 = info0
    batch: list[ParLoop] = [s]
    batch_reads: set[int] = set(r0)
    batch_writes: set[int] = set(w0)
    batch_bufs: set[int] = set(r0) | set(w0)
    batch_defs: set[int] = set(def0)
    batch_uses: set[int] = set(use0) | _expr_vars(s.total)
    pre_stmts: list = []
    post_stmts: list = []
    released_uids: set[int] = set()
    # Track pending intervening statements after the last accepted ParLoop so we
    # never speculatively hoist statements past the end of the batch.
    pending_pre: list = []
    pending_post: list = []
    pending_released: set[int] = set()
    pending_allocs: set[int] = set()
    pending_scalar_defs: set[int] = set()

    j = i + 1
    last_accepted = i
    while j < n and len(batch) < MAX_COALESCED_LOOPS:
      cand = stmts[j]
      if isinstance(cand, Comment):
        pending_pre.append(cand)
        j += 1
        continue
      if isinstance(cand, Release):
        # Can sink Release after the batch unless it frees a buffer allocated in pending_pre
        # or written by the batch.
        if cand.var.uid in pending_allocs or cand.var.uid in batch_writes:
          break
        pending_post.append(cand)
        pending_released.add(cand.var.uid)
        j += 1
        continue
      if isinstance(cand, Incref):
        # Can sink Incref after the batch unless the buffer was already queued for Release.
        if cand.buf.uid in released_uids or cand.buf.uid in pending_released:
          break
        pending_post.append(cand)
        j += 1
        continue
      if isinstance(cand, Alloc):
        if _expr_vars(cand.count) & (batch_defs | released_uids | pending_released):
          break
        pending_pre.append(cand)
        pending_allocs.add(cand.var.uid)
        j += 1
        continue
      if isinstance(cand, Assign):
        if not _is_pure_hoistable_assign(cand):
          break
        if isinstance(cand.var.type, BufType):
          break
        rhs_vs = _expr_vars(cand.value)
        if rhs_vs & (batch_defs | released_uids | pending_released):
          break
        if cand.var.uid in batch_defs or cand.var.uid in batch_uses or cand.var.uid in pending_scalar_defs:
          break
        pending_pre.append(cand)
        pending_scalar_defs.add(cand.var.uid)
        j += 1
        continue
      if isinstance(cand, ParLoop):
        # The merged schedule divides iterations evenly. Mixing nested
        # loops with flat maps can leave just one worker with most of the
        # work even when the batch contains many more cheap iterations.
        if cand.heavy != s.heavy or (not s.heavy and _flat_weight(cand) != _flat_weight(s)):
          break
        c_info = _analyze_map_parloop(cand, local_allocs | pending_allocs, disjoint_params)
        if c_info is None:
          break
        cr, cw, cdef, cuse = c_info
        # Check strict independence (no RAW, WAR, WAW) and no var-UID collision or released-buf use.
        if (batch_writes & cr) or (batch_writes & cw) or (batch_reads & cw):
          break
        if (cr | cw) & (released_uids | pending_released):
          break
        if cdef & batch_defs:
          break
        if (cuse | _expr_vars(cand.total)) & batch_defs:
          break
        if len(batch_bufs | cr | cw) > MAX_COALESCED_BUFS:
          break
        # Commit pending intervening statements and accept cand into batch!
        pre_stmts.extend(pending_pre)
        post_stmts.extend(pending_post)
        released_uids |= pending_released
        pending_pre.clear()
        pending_post.clear()
        pending_released.clear()
        pending_allocs.clear()
        pending_scalar_defs.clear()

        batch.append(cand)
        batch_reads |= cr
        batch_writes |= cw
        batch_bufs |= cr | cw
        batch_defs |= cdef
        batch_uses |= cuse | _expr_vars(cand.total)
        last_accepted = j
        j += 1
        continue
      # Any other statement (Store, If, ForRange, While, Check, etc.) ends the batch.
      break

    if len(batch) >= 2:
      out.extend(pre_stmts)
      out.extend(_build_coalesced_parloop(batch))
      out.extend(post_stmts)
      i = last_accepted + 1
    else:
      out.append(s)
      i += 1
  return out


def coalesce_cpu_parloops(fn: ir.Function, target=None) -> None:
  """Coalesce adjacent independent CPU map ``ParLoop``s into shared thread-pool launches."""
  if target is not None and getattr(target, "is_gpu", False):
    return
  local_allocs: set[int] = set()
  disjoint_params: set[int] = set()
  for p in fn.params:
    if isinstance(p, ArrayParam) and p.disjoint:
      disjoint_params.add(p.buf.uid)
  fn.body[:] = _coalesce_block(fn.body, local_allocs, disjoint_params)
  for sub in fn.subfunctions:
    coalesce_cpu_parloops(sub, target=target)
