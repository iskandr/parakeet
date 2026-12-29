"""Fusion rules that are passes over the operator statements.

*vertical fusion* (thesis Fig. 6.1, at the operator level)::

    Map -> Map       epilogue fusion (e.g. ``np.tanh(a @ b + c)`` into a tile)
    Map -> Filter    predicate fusion (no intermediate boolean mask array)
    Scan -> Map      ``Map(g, Scan(f, +, e, X)) => Scan(f, +, g o e, X)``
    Map -> Reduce    producer map fused directly into reduction

*filter fusion* (thesis Fig. 6.1)::

    Filter -> Filter   ``Filter(q, Filter(p, X)) => Filter(p and q, X)``
    Filter -> Reduce   ``Reduce(g, +, Filter(f, p, X)) => FilterReduce``

*sibling fusion* (thesis Fig. 6.3, horizontal fusion)::

    Reduce + Reduce    adjacent reductions over the same index space share one loop
    Map + Map          adjacent independent maps over the same shape share one loop
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace

from ..ndtypes import Bool
from ..syntax import ir, ops
from ..syntax.clone import Cloner, defined
from ..syntax.ir import Assign, Const, Expr, IndexFilter, IndexMap, IndexReduce, IndexScan, IndexScatter, Var
from .algebraic_properties import (
  CoupledGroupLaw,
  analyze_combiner_ir,
  infer_fold_identity,
  infer_homomorphism_ir,
  is_associative_fold,
)
from .analysis import (
  _EXPENSIVE_PRIMS,
  CHEAP_FUSE_COST,
  BufferInfo,
  IndexFacts,
  buffer_accesses,
  expr_cost,
  is_pure_expr,
  op_cost,
)
from .normalize import split_invariant_map, squeeze_unit_map
from .simplify import drop_buffers, has_effects

_FOLD_LAW_CACHE: dict[object, tuple[CoupledGroupLaw, ...]] = {}
_FOLD_CACHE_LIMIT = 2048


def resolved(e: Expr, defs: dict[int, Expr], budget: int = 20) -> Expr:
  """``e`` with single-assignment integer variables replaced by their definitions
  and trivial additive/multiplicative identities folded."""
  return IndexFacts(defs).resolve(e, budget)


def key(e: Expr) -> object:
  """Structural identity of an expression."""
  if isinstance(e, Var):
    return ("v", e.uid)
  if isinstance(e, Const):
    return ("c", e.value, e.type)
  if isinstance(e, ir.Prim):
    return ("p", e.op, tuple(key(a) for a in e.args))
  if isinstance(e, ir.Cast):
    return ("t", e.type, key(e.arg))
  return ("?", id(e))


def same_shape(a: tuple[Expr, ...], b: tuple[Expr, ...], defs: dict[int, Expr] | IndexFacts) -> bool:
  facts = defs if isinstance(defs, IndexFacts) else IndexFacts(defs)
  return facts.same_shape(a, b)


def record_check_equality(s: ir.Stmt, defs: dict[int, Expr] | IndexFacts) -> None:
  """Record proven scalar integer equalities from ``check (a == b)``."""
  if isinstance(defs, IndexFacts):
    defs.record_stmt(s)
    return
  facts = IndexFacts(defs)
  facts.record_stmt(s)
  defs.update(facts.defs)


def uses(stmts: list, uids: set[int]) -> bool:
  if not uids:
    return False
  var_t = Var
  const_t = Const
  prim_t = ir.Prim
  rtcall_t = ir.RtCall
  load_t = ir.Load
  cast_t = ir.Cast
  store_t = ir.Store
  null_t = ir.Null
  for s in ir.walk_stmts(stmts):
    for e in ir.stmt_exprs(s):
      t = type(e)
      if t is var_t:
        if e.uid in uids:  # type: ignore[union-attr]
          return True
        continue
      if t is const_t or t is null_t:
        continue
      stack = [e]
      pop = stack.pop
      extend = stack.extend
      append = stack.append
      while stack:
        cur = pop()
        ct = type(cur)
        if ct is var_t:
          if cur.uid in uids:  # type: ignore[union-attr]
            return True
        elif ct is prim_t or ct is rtcall_t:
          extend(cur.args)  # type: ignore[union-attr]
        elif ct is load_t:
          if cur.buf.uid in uids:  # type: ignore[union-attr]
            return True
          append(cur.index)  # type: ignore[union-attr]
        elif ct is cast_t:
          append(cur.arg)  # type: ignore[union-attr]
        elif ct is not const_t and ct is not null_t:
          ch = ir.children(cur)
          if ch:
            extend(ch)
    if type(s) is store_t and s.buf.uid in uids:  # type: ignore[union-attr]
      return True
  return False


def _stmt_used_uids(stmt: ir.Stmt) -> frozenset[int]:
  """Exact set of ``Var.uid``s checked by :func:`uses` for a single statement."""
  var_t = Var
  const_t = Const
  prim_t = ir.Prim
  rtcall_t = ir.RtCall
  load_t = ir.Load
  cast_t = ir.Cast
  store_t = ir.Store
  null_t = ir.Null
  out: set[int] = set()
  add = out.add
  for s in ir.walk_stmts([stmt]):
    for e in ir.stmt_exprs(s):
      t = type(e)
      if t is var_t:
        add(e.uid)  # type: ignore[union-attr]
        continue
      if t is const_t or t is null_t:
        continue
      stack = [e]
      pop = stack.pop
      extend = stack.extend
      append = stack.append
      while stack:
        cur = pop()
        ct = type(cur)
        if ct is var_t:
          add(cur.uid)  # type: ignore[union-attr]
        elif ct is prim_t or ct is rtcall_t:
          extend(cur.args)  # type: ignore[union-attr]
        elif ct is load_t:
          add(cur.buf.uid)  # type: ignore[union-attr]
          append(cur.index)  # type: ignore[union-attr]
        elif ct is cast_t:
          append(cur.arg)  # type: ignore[union-attr]
        elif ct is not const_t and ct is not null_t:
          ch = ir.children(cur)
          if ch:
            extend(ch)
    if type(s) is store_t:
      add(s.buf.uid)  # type: ignore[union-attr]
  return frozenset(out)


def pure(e: Expr) -> bool:
  return is_pure_expr(e)


def buffers_may_alias(first: set[int], second: set[int], local_allocs: set[int] | BufferInfo) -> bool:
  """True if any buffer in ``first`` could alias a buffer in ``second``."""
  if isinstance(local_allocs, BufferInfo):
    return local_allocs.may_alias(first, second)
  if not first or not second:
    return False
  if not first.isdisjoint(second):
    return True
  if len(first) <= len(second):
    return not (first <= local_allocs or second <= local_allocs)
  return not (second <= local_allocs or first <= local_allocs)


def function_buffer_info(fn: ir.Function) -> tuple[set[int], dict[int, int]]:
  """Return ``(local_allocs, store_counts)`` across ``fn``."""
  info = BufferInfo.analyze(fn)
  return info.local_allocs, info.store_counts


def count_readers(fn: ir.Function) -> dict[int, int]:
  """Number of non-store reads of every variable across ``fn``."""
  return BufferInfo.analyze(fn).readers


def count_reads_in(stmts: list, var: Var) -> int:
  """Count non-store reads of ``var`` anywhere inside ``stmts``."""
  count = 0
  for s in ir.walk_stmts(stmts):
    exprs = (s.index, s.value) if isinstance(s, ir.Store) else ir.stmt_exprs(s)
    for e in exprs:
      for x in ir.walk_expr(e):
        if x is var:
          count += 1
  return count


# ---------------------------------------------------------------------------
# vertical fusion (Map->Map, Map->Filter, Scan->Map, Map->Reduce)
# ---------------------------------------------------------------------------


def local_int_defs(block: list, base: dict[int, Expr]) -> dict[int, Expr]:
  """Extend ``base`` with single-assignment integer definitions local to ``block``."""
  out = dict(base)
  for s in block:
    if isinstance(s, Assign) and not isinstance(s.var.type, ir.BufType) and s.var.type.kind in "iu":
      out[s.var.uid] = s.value
  return out


class InlineBufferLoad(Cloner):
  """Clone a consumer body, replacing every ``Load(buf, idx)`` at the
  producer's store index with ``value`` (rejecting any other use of ``buf``)."""

  def __init__(
    self,
    subst: dict[int, Expr],
    buf: Var,
    expected_index_key,
    value: Var,
    defs: dict[int, Expr] | IndexFacts,
    *,
    allow_same_index_store: bool = False,
  ):
    super().__init__(subst)
    self.buf = buf
    self.expected_index_key = expected_index_key
    self.value = value
    self.facts = defs if isinstance(defs, IndexFacts) else IndexFacts(defs)
    self.allow_same_index_store = allow_same_index_store
    self._stored = False
    self.ok = True
    self.replaced = 0

  def stmt(self, s: ir.Stmt) -> ir.Stmt:
    if self.allow_same_index_store and isinstance(s, ir.Store) and s.buf is self.buf and s.atomic is None:
      idx = self.expr(s.index)
      val = self.expr(s.value)
      if self.facts.expr_key(idx) == self.expected_index_key:
        self._stored = True
        return ir.Store(s.buf, idx, val, s.atomic, s.atomic_fold)
      self.ok = False
      return s
    return super().stmt(s)

  def expr(self, e: Expr) -> Expr:
    if isinstance(e, ir.Load) and e.buf is self.buf:
      if self._stored:
        self.ok = False
        return e
      idx = self.expr(e.index)
      if self.facts.expr_key(idx) == self.expected_index_key:
        self.replaced += 1
        return ir.Cast(self.value, e.type) if e.type is not self.value.type else self.value
      self.ok = False
      return e
    if isinstance(e, Var) and e is self.buf:
      self.ok = False
      return e
    if isinstance(e, ir.Prim):
      return ir.Prim(e.op, tuple(self.expr(a) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ir.Cast(self.expr(e.arg), e.type)
    if isinstance(e, ir.Load):
      return ir.Load(e.buf, self.expr(e.index))
    if isinstance(e, ir.RtCall):
      return ir.RtCall(e.name, tuple(self.expr(a) for a in e.args), e.type, e.pure)
    return super().expr(e)


class _FoldCloner(Cloner):
  """Cloner that constant-folds primitive ops (e.g. ``select(0 == 0, a, b) -> a``)."""

  def expr(self, e: Expr) -> Expr:
    if isinstance(e, Var):
      return self.m.get(e.uid, e)
    if isinstance(e, (Const, ir.Null)):
      return e
    if isinstance(e, ir.Prim):
      if e.op == "select" and len(e.args) == 3:
        cond = self.expr(e.args[0])
        if isinstance(cond, Const):
          branch = self.expr(e.args[1] if cond.value else e.args[2])
          return ops.retype(branch, e.type) if branch.type.name == e.type.name else branch
        return ops.prim("select", (cond, self.expr(e.args[1]), self.expr(e.args[2])), e.type)
      args = tuple(self.expr(a) for a in e.args)
      return ops.prim(e.op, args, e.type)
    if isinstance(e, ir.Cast):
      arg = self.expr(e.arg)
      return ops.cast(arg, e.type) if isinstance(arg, Const) else (e if arg is e.arg else ir.Cast(arg, e.type))
    if isinstance(e, ir.Load):
      buf, index = self.expr(e.buf), self.expr(e.index)
      return e if buf is e.buf and index is e.index else ir.Load(buf, index)  # type: ignore[arg-type]
    if isinstance(e, ir.RtCall):
      args = tuple(self.expr(a) for a in e.args)
      return e if all(x is y for x, y in zip(args, e.args)) else ir.RtCall(e.name, args, e.type, e.pure)
    return e


class AffineInlineBufferLoad(Cloner):
  """Clone a consumer body, replacing every ``Load(buf, idx)`` whose flat index
  decomposes via :meth:`IndexFacts.decompose_row_major` into provably in-bounds
  producer coordinates ``(c_0, ..., c_{d-1})`` by cloning the producer's body at
  those coordinates.

  Subsumes exact elementwise fusion, transpose fusion (``cos(b) -> b.T``),
  shifted slice/stencil fusion (``y[1:] - y[:-1]``), and broadcast reads."""

  def __init__(
    self,
    producer: IndexMap,
    prefix: list[ir.Stmt],
    value: Expr,
    buf: Var,
    facts: IndexFacts,
    subst: dict[int, Expr] | None = None,
  ):
    super().__init__(subst or {})
    self.producer = producer
    self.prefix = prefix
    self.value = value
    self.buf = buf
    self.facts = facts
    self.pending: list[ir.Stmt] = []
    self.ok = True
    self.replaced = 0
    self.coord_keys: set[tuple] = set()

  def _inline_at(self, coords: tuple[Expr, ...], want_type) -> Expr:
    self.coord_keys.add(tuple(self.facts.expr_key(c) for c in coords))
    cl_cls = _FoldCloner if any(isinstance(c, Const) for c in coords) else Cloner
    cl = cl_cls({p.uid: c for p, c in zip(self.producer.index, coords)})
    for v in defined(self.prefix).values():
      cl.var(v)
    inlined_prefix = [cl.stmt(t) for t in self.prefix]
    inlined_val = cl.expr(self.value)
    elem = Var("v", self.buf.type.elt)
    self.pending.extend(inlined_prefix)
    self.pending.append(Assign(elem, inlined_val))
    self.replaced += 1
    return ir.Cast(elem, want_type) if want_type is not elem.type else elem

  def expr(self, e: Expr) -> Expr:
    if isinstance(e, ir.Load) and e.buf is self.buf:
      idx = self.expr(e.index)
      coords = self.facts.decompose_row_major(idx, self.producer.shape, require_bounds=True)
      if coords is None:
        self.ok = False
        return e
      return self._inline_at(coords, e.type)
    if isinstance(e, Var) and e is self.buf:
      self.ok = False
      return e
    if isinstance(e, ir.Prim):
      return ir.Prim(e.op, tuple(self.expr(a) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ir.Cast(self.expr(e.arg), e.type)
    if isinstance(e, ir.Load):
      return ir.Load(e.buf, self.expr(e.index))
    if isinstance(e, ir.RtCall):
      return ir.RtCall(e.name, tuple(self.expr(a) for a in e.args), e.type, e.pure)
    return super().expr(e)

  def _at(self, dest, rewrite, *args):
    """Emit producer statements in the block where the rewritten expression executes."""
    outer, self.pending = self.pending, dest
    try:
      return rewrite(*args)
    finally:
      self.pending = outer

  def _fold(self, f, body, outer):
    combine = self.block(f.combine)
    return replace(
      f,
      result=self.var(f.result),
      a=self.var(f.a),
      b=self.var(f.b),
      value=self._at(body, self.expr, f.value),
      combine=combine,
      combined=self._at(combine, self.expr, f.combined),
      init=None if f.init is None else self._at(outer, self.expr, f.init),
      carries=[
        replace(
          c,
          result=self.var(c.result),
          a=self.var(c.a),
          b=self.var(c.b),
          value=self._at(body, self.expr, c.value),
          combined=self._at(combine, self.expr, c.combined),
        )
        for c in f.carries
      ],
    )

  def block(self, stmts: list) -> list:
    out: list = []
    saved_facts = self.facts
    self.facts = saved_facts.fork()
    for s in stmts:
      if isinstance(s, (IndexMap, IndexReduce)):
        shape = tuple(self._at(out, self.expr, d) for d in s.shape)
        parent = self.facts
        self.facts = parent.fork()
        for v, d in zip(s.index, s.shape):
          self.facts.bind_index(v, d)
        index = tuple(self.var(v) for v in s.index)
        if isinstance(s, IndexReduce):
          pre = self.block(s.pre)
          where = None if s.where is None else self._at(pre, self.expr, s.where)
          body = self.block(s.body)
          folds = [self._fold(f, body, out) for f in s.folds]
          ns = replace(
            s, shape=shape, index=index, pre=pre, where=where, body=body, folds=folds, scope=self.scope(s.scope)
          )
        else:
          ns = replace(s, shape=shape, index=index, body=self.block(s.body), scope=self.scope(s.scope))
        self.facts = parent
      elif isinstance(s, ir.If):
        ns = ir.If(self._at(out, self.expr, s.cond), self.block(s.then), self.block(s.orelse))
      elif isinstance(s, (ir.ForRange, ir.While, ir.ParLoop)):
        header = self._at(out, self.stmt, replace(s, body=[]))
        ns = replace(header, body=self.block(s.body))
      elif ir.sub_blocks(s) and uses([s], {self.buf.uid}):
        # Each operator defines where its result expressions execute. An operator
        # without an insertion rule must retain the producer buffer.
        self.ok = False
        ns = s
      else:
        ns = self._at(out, self.stmt, s)
      self.facts.record_stmt(ns)
      out.append(ns)
    self.facts = saved_facts
    return out


def _has_unit_stride_axis(expr: Expr, var: Var) -> bool:
  """True iff ``expr`` is an additive expression containing ``var`` once with unit stride ``+1``."""
  count = 0
  stack: list[Expr] = [expr]
  while stack:
    cur = stack.pop()
    if isinstance(cur, Var):
      if cur.uid == var.uid:
        count += 1
      continue
    if isinstance(cur, ir.Prim) and cur.op == "add" and len(cur.args) == 2:
      stack.append(cur.args[0])
      stack.append(cur.args[1])
      continue
    if any(isinstance(x, Var) and x.uid == var.uid for x in ir.walk_expr(cur)):
      return False
  return count == 1


def _is_row_major_store(store_index: Expr, producer: IndexMap, facts: IndexFacts) -> bool:
  """True if ``store_index`` equals ``row_major(producer.index, producer.shape)``."""
  if not producer.index:
    return False
  acc: Expr = producer.index[0]
  for idx_v, dim in zip(producer.index[1:], producer.shape[1:]):
    acc = ops.iadd(ops.imul(acc, dim), idx_v)
  return facts.same_expr(store_index, acc)


def _affine_fusion_profitable(
  producer: IndexMap,
  consumer_shape: tuple[Expr, ...],
  prefix: list[ir.Stmt],
  value: Expr,
  total_consumer_reads: int,
  facts: IndexFacts,
) -> bool:
  """True if inlining ``producer`` via affine reindexing will not duplicate expensive work."""
  # Same total element count (e.g. transpose (K, N) -> (N, K)) or sub-slice of same rank with 1 read:
  # each producer element runs at most once, so any cost is profitable!
  if total_consumer_reads == 1:
    if facts.same_expr(ops.iprod(producer.shape), ops.iprod(consumer_shape)):
      return True
    if len(producer.shape) == len(consumer_shape):
      # Check if every consumer dim <= producer dim (e.g. slice y[1:])
      all_le = True
      for cd, pd in zip(consumer_shape, producer.shape):
        diff = facts.affine(pd).add(facts.affine(cd), -1).is_const()
        if diff is None or diff < 0:
          all_le = False
          break
      if all_le:
        return True
  # Otherwise (broadcast or multi-load stencil), only fuse cheap, loop-free producers
  if any(isinstance(t, (ir.Check, *ir.OPERATORS, ir.ForRange, ir.While)) for t in ir.walk_stmts(prefix)):
    return False
  return op_cost(prefix) + expr_cost(value) <= CHEAP_FUSE_COST


def match_single_output_map(
  s: ir.Stmt, defs: dict[int, Expr] | IndexFacts, allocs: set[int], store_counts: dict[int, int]
):
  """Match an ``IndexMap`` that writes a freshly allocated buffer once at the
  end of its body.

  Returns ``(prefix, buf, store_index, index_key, value)`` or ``None``."""
  if not isinstance(s, IndexMap) or s.ordered or s.scope.owned:
    return None
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  if not body or not isinstance(body[-1], ir.Store):
    return None
  store = body[-1]
  buf = store.buf
  if buf.uid not in allocs or store_counts.get(buf.uid, 0) != 1:
    return None
  prefix = body[:-1]
  if uses(prefix, {buf.uid}):
    return None
  if any(isinstance(t, (ir.Store, ir.IndexScatter)) for t in ir.walk_stmts(prefix)):
    return None
  facts = defs.fork() if isinstance(defs, IndexFacts) else IndexFacts(defs)
  for t in prefix:
    facts.record_stmt(t)
  return prefix, buf, store.index, facts.expr_key(store.index), store.value


def match_single_output_scan(
  s: ir.Stmt, defs: dict[int, Expr] | IndexFacts, allocs: set[int], store_counts: dict[int, int]
):
  """Match an ``IndexScan`` whose ``emit`` block writes a freshly allocated
  buffer once at its end.

  Returns ``(emit_prefix, buf, index_key, value)`` or ``None``."""
  if not isinstance(s, IndexScan) or s.scope.owned or s.fold.carries:
    return None
  emit = [t for t in s.emit if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  if not emit or not isinstance(emit[-1], ir.Store):
    return None
  store = emit[-1]
  buf = store.buf
  if buf.uid not in allocs or store_counts.get(buf.uid, 0) != 1:
    return None
  emit_prefix = emit[:-1]
  if uses(s.body + emit_prefix, {buf.uid}):
    return None
  if any(isinstance(t, (ir.Store, ir.IndexScatter)) for t in ir.walk_stmts(emit_prefix)):
    return None
  facts = defs.fork() if isinstance(defs, IndexFacts) else IndexFacts(defs)
  for t in s.body + emit_prefix:
    facts.record_stmt(t)
  return emit_prefix, buf, facts.expr_key(store.index), store.value


def fuse_vertical_pair(
  producer: ir.Stmt,
  consumer: ir.Stmt,
  readers: dict[int, int],
  defs: dict[int, Expr] | IndexFacts,
  allocs: set[int] | BufferInfo,
  store_counts: dict[int, int],
  options,
  allow_partial: bool = False,
):
  """Try to vertically fuse ``producer`` into ``consumer``.

  Returns ``(fused_stmt, eliminated_buf_uid)`` or ``None``."""
  facts = defs if isinstance(defs, IndexFacts) else IndexFacts(defs)
  binfo = allocs if isinstance(allocs, BufferInfo) else None
  alloc_set = binfo.local_allocs if binfo is not None else allocs

  # ---- Map -> Map / Filter / Reduce -----------------------------------------
  map_match = match_single_output_map(producer, facts, alloc_set, store_counts)
  if map_match is not None:
    assert isinstance(producer, IndexMap)
    prefix, buf, store_index, index_key, value = map_match
    if binfo is not None and buf.uid in binfo.escapes:
      return None
    consumer_reads = count_reads_in([consumer], buf)
    if consumer_reads == 0:
      return None
    if not allow_partial and readers.get(buf.uid, 0) != consumer_reads:
      return None
    producer_reads, _ = buffer_accesses([producer])
    _, consumer_writes = buffer_accesses([consumer])
    if buffers_may_alias(producer_reads, consumer_writes, allocs):
      return None

    if isinstance(consumer, IndexMap) and not consumer.ordered:
      # Fast path: exact same-shape Map -> Map (computes producer once per iteration
      # and reuses ``elem`` across any number of loads at that same index, e.g. layer_norm)
      if not allow_partial and facts.same_shape(producer.shape, consumer.shape):
        elem = Var("v", buf.type.elt)
        consumer_body = [t for t in consumer.body if not (isinstance(t, ir.ReleaseScope) and t.scope is consumer.scope)]
        c_facts = facts.fork()
        for t in consumer_body:
          c_facts.record_stmt(t)
        subst = {v.uid: u for v, u in zip(consumer.index, producer.index)}
        rewriter = InlineBufferLoad(subst, buf, index_key, elem, c_facts)
        new_consumer_body = rewriter.block(consumer_body)
        if rewriter.ok and rewriter.replaced == consumer_reads:
          producer.body[:] = prefix + [Assign(elem, value)] + new_consumer_body + [ir.ReleaseScope(producer.scope)]
          producer.scope.owned.extend(rewriter.scope(consumer.scope).owned)
          producer.parallel = producer.parallel and consumer.parallel
          return producer, buf.uid

      # Reshape-transparent epilogue fusion: producer writes row-major (e.g. matmul (B*T, N))
      # and consumer maps over a reshaped layout of the same total size (e.g. (B, T, N)).
      if (
        not allow_partial
        and not contains_reduce(consumer)
        and _is_row_major_store(store_index, producer, facts)
        and facts.same_expr(ops.iprod(producer.shape), ops.iprod(consumer.shape))
        and consumer.index
      ):
        elem = Var("v", buf.type.elt)
        consumer_body = [t for t in consumer.body if not (isinstance(t, ir.ReleaseScope) and t.scope is consumer.scope)]
        c_facts = facts.fork()
        for t in consumer_body:
          c_facts.record_stmt(t)
        c_row: Expr = consumer.index[0]
        for idx_v, dim in zip(consumer.index[1:], consumer.shape[1:]):
          c_row = ops.iadd(ops.imul(c_row, dim), idx_v)
        c_expected_key = c_facts.expr_key(c_row)
        rewriter = InlineBufferLoad(
          {v.uid: v for v in defined([consumer]).values()}, buf, c_expected_key, elem, c_facts
        )
        # First verify every Load of buf is at row-major consumer index and rewrite to elem
        replaced_body = rewriter.block(consumer_body)
        if rewriter.ok and rewriter.replaced == consumer_reads:
          # Map producer.index -> consumer.index, sharing any identical trailing dimensions
          p_rank, c_rank = len(producer.shape), len(consumer.shape)
          tail = 0
          while tail < min(p_rank, c_rank) and facts.same_expr(
            producer.shape[p_rank - 1 - tail], consumer.shape[c_rank - 1 - tail]
          ):
            tail += 1
          p_lead = p_rank - tail
          c_lead = c_rank - tail
          c_subst: dict[int, Expr] = {}
          for t_i in range(tail):
            c_subst[consumer.index[c_rank - 1 - t_i].uid] = producer.index[p_rank - 1 - t_i]
          unravel_stmts: list[ir.Stmt] = []
          if c_lead > 0:
            if p_lead == 0:
              flat_lead: Expr = Const(0, ops.I)
            else:
              flat_lead = producer.index[0]
              for idx_v, dim in zip(producer.index[1:p_lead], producer.shape[1:p_lead]):
                flat_lead = ops.iadd(ops.imul(flat_lead, dim), idx_v)
            rem = flat_lead
            if c_lead == 1:
              cv = Var(consumer.index[0].name, consumer.index[0].type)
              unravel_stmts.append(Assign(cv, rem))
              c_subst[consumer.index[0].uid] = cv
            else:
              c_strides: list[Expr] = [Const(1, ops.I)] * c_lead
              for k_i in range(c_lead - 2, -1, -1):
                c_strides[k_i] = ops.imul(c_strides[k_i + 1], consumer.shape[k_i + 1])
              for k_i in range(c_lead - 1):
                qv = Var(consumer.index[k_i].name, consumer.index[k_i].type)
                rv = Var("rem", ops.I)
                unravel_stmts.append(Assign(qv, ops.idiv(rem, c_strides[k_i])))
                unravel_stmts.append(Assign(rv, ops.isub(rem, ops.imul(qv, c_strides[k_i]))))
                c_subst[consumer.index[k_i].uid] = qv
                rem = rv
              last_v = Var(consumer.index[c_lead - 1].name, consumer.index[c_lead - 1].type)
              unravel_stmts.append(Assign(last_v, rem))
              c_subst[consumer.index[c_lead - 1].uid] = last_v
          cl = Cloner(c_subst)
          final_consumer_body = [cl.stmt(t) for t in replaced_body]
          producer.body[:] = (
            prefix + [Assign(elem, value)] + unravel_stmts + final_consumer_body + [ir.ReleaseScope(producer.scope)]
          )
          producer.scope.owned.extend(cl.scope(rewriter.scope(consumer.scope)).owned)
          producer.parallel = producer.parallel and consumer.parallel
          return producer, buf.uid

      # Generalized affine Map -> Map: transpose, shifted slice/stencil, broadcast, multi-load.
      # Never inline into a contraction reduction (which would multiply execution count and undo
      # layout copies like ``bt = b.T.copy()``), EXCEPT allow inlining a single-reader producer
      # into a non-contraction map-of-reduce whose combined index space matches ``producer.shape``
      # (each element is read exactly once, e.g. ``g * gain * x_hat`` into LayerNorm backward sum).
      nested_buf_read = any(
        count_reads_in([t], buf) > 0
        for t in consumer.body
        if isinstance(
          t, (IndexReduce, IndexMap, IndexFilter, ir.IndexExpand, IndexScan, IndexScatter, ir.ForRange, ir.While)
        )
      )
      allow_noncontraction_reduce = False
      if nested_buf_read and not (options.tiling and any(isinstance(t, IndexReduce) for t in ir.walk_stmts(prefix))):
        single_reader_ok = (not allow_partial) and readers.get(buf.uid, 0) == consumer_reads == 1
        cheap_partial_ok = (
          allow_partial
          and consumer_reads == 1
          and not any(isinstance(t, (ir.Check, *ir.OPERATORS, ir.ForRange, ir.While)) for t in ir.walk_stmts(prefix))
          and op_cost(prefix) + expr_cost(value) <= CHEAP_FUSE_COST
        )
        if single_reader_ok or cheap_partial_ok:
          sr = _split_single_reduce_map(consumer)
          if sr is not None:
            _, c_red, _ = sr
            if not _looks_like_contraction(consumer, c_red) and facts.same_expr(
              ops.iprod(producer.shape), ops.iprod((*consumer.shape, *c_red.shape))
            ):
              allow_noncontraction_reduce = True
            elif (
              single_reader_ok
              and not prefix
              and isinstance(value, ir.Load)
              and producer.index
              and _has_unit_stride_axis(value.index, producer.index[-1])
            ):
              # Pure zero-compute unit-stride view (e.g. contiguous sliding-window patch slice
              # into a contraction): preserves unit-stride inner loads without undoing transposes
              # like ``b.T.copy()`` and eliminates the intermediate copy buffer entirely.
              allow_noncontraction_reduce = True
      profitable = allow_noncontraction_reduce or _affine_fusion_profitable(
        producer, consumer.shape, prefix, value, readers.get(buf.uid, consumer_reads), facts
      )
      distinct_reads_only = False
      if (
        not profitable
        and not allow_partial
        and 1 < consumer_reads <= 4
        and readers.get(buf.uid, 0) == consumer_reads
        and not any(isinstance(t, (ir.Check, *ir.OPERATORS, ir.ForRange, ir.While)) for t in ir.walk_stmts(prefix))
        and facts.same_expr(
          ops.iprod(producer.shape), ops.imul(ops.iprod(consumer.shape), Const(consumer_reads, ops.I))
        )
      ):
        profitable = True
        distinct_reads_only = True
      if (
        (not nested_buf_read or allow_noncontraction_reduce)
        and not any(isinstance(t, ir.Check) for t in ir.walk_stmts(prefix))
        and _is_row_major_store(store_index, producer, facts)
        and profitable
      ):
        c_facts = facts.fork()
        c_facts.activate_nonempty(consumer.shape)
        for v, d in zip(consumer.index, consumer.shape):
          c_facts.bind_index(v, d)
        consumer_body = [t for t in consumer.body if not (isinstance(t, ir.ReleaseScope) and t.scope is consumer.scope)]
        subst = {v.uid: v for v in defined([consumer]).values()}
        aff = AffineInlineBufferLoad(producer, prefix, value, buf, c_facts, subst)
        new_body = aff.block(consumer_body)
        if (
          aff.ok
          and aff.replaced == consumer_reads
          and (not distinct_reads_only or len(aff.coord_keys) == consumer_reads)
        ):
          consumer.body[:] = new_body + [ir.ReleaseScope(consumer.scope)]
          return consumer, buf.uid

    if (
      isinstance(consumer, IndexFilter) and len(producer.shape) == 1 and facts.same_shape(producer.shape, (consumer.n,))
    ):
      # Map -> Filter: only inline straight-line predicates (filter runs its body twice)
      if not all(isinstance(t, (Assign, ir.Check, ir.Comment)) for t in prefix):
        return None
      elem = Var("v", buf.type.elt)
      inliner = Cloner({producer.index[0].uid: consumer.index})
      inlined_prefix = inliner.block(prefix)
      inlined_value = inliner.expr(value)
      p_facts = facts.fork()
      for t in inlined_prefix:
        p_facts.record_stmt(t)
      expected_key = p_facts.expr_key(inliner.expr(store_index))
      c_facts = facts.fork()
      for t in consumer.body:
        c_facts.record_stmt(t)
      rewriter = InlineBufferLoad(
        {v.uid: v for v in defined([consumer]).values()}, buf, expected_key, elem, c_facts.defs
      )
      new_consumer_body = [rewriter.stmt(t) for t in consumer.body]
      new_keep = rewriter.expr(consumer.keep)
      if not rewriter.ok or rewriter.replaced != consumer_reads:
        return None
      consumer.body[:] = inlined_prefix + [Assign(elem, inlined_value)] + new_consumer_body
      consumer.keep = new_keep
      return consumer, buf.uid

    if isinstance(consumer, IndexReduce) and consumer.where is None:
      # Map -> Reduce: keep matmul-shaped maps intact when tiling is enabled
      if options.tiling and any(isinstance(t, IndexReduce) for t in ir.walk_stmts(prefix)):
        return None
      if not allow_partial and facts.same_shape(producer.shape, consumer.shape):
        elem = Var("v", buf.type.elt)
        inliner = Cloner({u.uid: v for u, v in zip(producer.index, consumer.index)})
        inlined_prefix = inliner.block(prefix)
        inlined_value = inliner.expr(value)
        p_facts = facts.fork()
        for t in inlined_prefix:
          p_facts.record_stmt(t)
        expected_key = p_facts.expr_key(inliner.expr(store_index))
        c_facts = facts.fork()
        for t in consumer.body:
          c_facts.record_stmt(t)
        rewriter = InlineBufferLoad({v.uid: v for v in defined([consumer]).values()}, buf, expected_key, elem, c_facts)
        new_consumer_body = [rewriter.stmt(t) for t in consumer.body]
        new_folds = [rewriter.fold(f) for f in consumer.folds]
        if rewriter.ok and rewriter.replaced == consumer_reads:
          consumer.body[:] = inlined_prefix + [Assign(elem, inlined_value)] + new_consumer_body
          consumer.folds[:] = new_folds
          return consumer, buf.uid
      elif (
        not any(isinstance(t, ir.Check) for t in ir.walk_stmts(prefix))
        and _is_row_major_store(store_index, producer, facts)
        and _affine_fusion_profitable(
          producer, consumer.shape, prefix, value, readers.get(buf.uid, consumer_reads), facts
        )
      ):
        c_facts = facts.fork()
        c_facts.activate_nonempty(consumer.shape)
        for v, d in zip(consumer.index, consumer.shape):
          c_facts.bind_index(v, d)
        subst = {v.uid: v for v in defined([consumer]).values()}
        aff = AffineInlineBufferLoad(producer, prefix, value, buf, c_facts, subst)
        new_body = aff.block(consumer.body)
        init_prefix = []
        new_folds = [aff._fold(f, new_body, init_prefix) for f in consumer.folds]
        if aff.ok and not init_prefix and aff.replaced == consumer_reads:
          consumer.body[:] = new_body
          consumer.folds[:] = new_folds
          return consumer, buf.uid

    if (
      isinstance(consumer, IndexScatter)
      and facts.same_shape(producer.shape, consumer.shape)
      and not any(isinstance(t, (IndexReduce, IndexMap, ir.ForRange, ir.While)) for t in ir.walk_stmts(prefix))
    ):
      # Map -> Scatter: fuse producer elementwise map directly into IndexScatter
      # (never fuse contractions/reductions into a Scatter, which destroys BLAS GEMM & GPU shared tiling!)
      elem = Var("v", buf.type.elt)
      inliner = Cloner({u.uid: v for u, v in zip(producer.index, consumer.index)})
      inlined_prefix = inliner.block(prefix)
      inlined_value = inliner.expr(value)
      p_facts = facts.fork()
      for t in inlined_prefix:
        p_facts.record_stmt(t)
      expected_key = p_facts.expr_key(inliner.expr(store_index))
      c_facts = facts.fork()
      for t in consumer.body:
        c_facts.record_stmt(t)
      rewriter = InlineBufferLoad({v.uid: v for v in defined([consumer]).values()}, buf, expected_key, elem, c_facts)
      new_body = [rewriter.stmt(t) for t in consumer.body]
      new_target = rewriter.expr(consumer.target)
      new_updates = [
        ir.ScatterUpdate(
          u.buf,
          rewriter.expr(u.value),
          u.op,
          u.fold,
          u.associative,
          u.commutative,
          None if u.target is None else rewriter.expr(u.target),
        )
        for u in consumer.updates
      ]
      new_where = None if consumer.where is None else rewriter.expr(consumer.where)
      if rewriter.ok and rewriter.replaced == consumer_reads:
        inlined_stmts = inlined_prefix + [Assign(elem, inlined_value)]
        # When the inlined producer prefix has no checks, place it right before
        # the first consumer statement that reads ``elem`` so leading consumer
        # bounds checks stay at the top of the scatter body (and hoist cleanly in LICM).
        if not any(isinstance(t, ir.Check) for t in ir.walk_stmts(inlined_prefix)):
          insert_at = len(new_body)
          for bi, bst in enumerate(new_body):
            if uses([bst], {elem.uid}):
              insert_at = bi
              break
          consumer.body[:] = new_body[:insert_at] + inlined_stmts + new_body[insert_at:]
        else:
          consumer.body[:] = inlined_stmts + new_body
        consumer.target = new_target
        consumer.updates = new_updates
        consumer.where = new_where
        return consumer, buf.uid

  # ---- Scan -> Map ----------------------------------------------------------
  scan_match = match_single_output_scan(producer, facts, alloc_set, store_counts)
  if scan_match is not None and isinstance(consumer, IndexMap) and not consumer.ordered and len(consumer.shape) == 1:
    assert isinstance(producer, IndexScan)
    if not facts.same_shape((producer.n,), consumer.shape):
      return None
    emit_prefix, buf, index_key, value = scan_match
    if binfo is not None and buf.uid in binfo.escapes:
      return None
    consumer_reads = count_reads_in([consumer], buf)
    if consumer_reads == 0 or readers.get(buf.uid, 0) != consumer_reads:
      return None
    producer_reads, _ = buffer_accesses([producer])
    _, consumer_writes = buffer_accesses([consumer])
    if buffers_may_alias(producer_reads, consumer_writes, allocs):
      return None
    elem = Var("v", buf.type.elt)
    consumer_body = [t for t in consumer.body if not (isinstance(t, ir.ReleaseScope) and t.scope is consumer.scope)]
    c_facts = facts.fork()
    for t in consumer_body:
      c_facts.record_stmt(t)
    rewriter = InlineBufferLoad({consumer.index[0].uid: producer.index}, buf, index_key, elem, c_facts)
    new_consumer_body = rewriter.block(consumer_body)
    if not rewriter.ok or rewriter.replaced != consumer_reads:
      return None
    producer.emit[:] = emit_prefix + [Assign(elem, value)] + new_consumer_body
    producer.scope.owned.extend(rewriter.scope(consumer.scope).owned)
    return producer, buf.uid

  return None


def combine_nested_map(outer: IndexMap, defs: dict[int, Expr] | IndexFacts) -> IndexMap | None:
  """``CombineNestedMaps`` (thesis Fig. 6.2): flatten ``IndexMap(S1, i -> IndexMap(S2, j -> body))``
  into ``IndexMap(S1 ++ S2, (i, j) -> body)`` when ``S2`` does not depend on ``i``."""
  if outer.scope.owned:
    return None
  body = [t for t in outer.body if not (isinstance(t, ir.ReleaseScope) and t.scope is outer.scope)]
  if not body or not isinstance(body[-1], IndexMap):
    return None
  inner = body[-1]
  prefix = body[:-1]
  if outer.ordered != inner.ordered:
    return None
  if not all(
    isinstance(t, (Assign, ir.Comment))
    and (not isinstance(t, Assign) or (not isinstance(t.var.type, ir.BufType) and pure(t.value)))
    for t in prefix
  ):
    return None
  outer_locals = set(defined(prefix)) | {v.uid for v in outer.index}
  facts = defs.fork() if isinstance(defs, IndexFacts) else IndexFacts(defs)
  for t in prefix:
    facts.record_stmt(t)
  lifted_shape = [facts.lift_outside(d, outer_locals) for d in inner.shape]
  if any(d is None for d in lifted_shape):
    return None
  inner_body = [t for t in inner.body if not (isinstance(t, ir.ReleaseScope) and t.scope is inner.scope)]
  outer.scope.owned.extend(inner.scope.owned)
  return IndexMap(
    outer.shape + tuple(lifted_shape),  # type: ignore[arg-type]
    outer.index + inner.index,
    prefix + inner_body + [ir.ReleaseScope(outer.scope)],
    outer.scope,
    outer.ordered,
    outer.parallel or inner.parallel,
    outer.loc,
  )


def _is_hoistable_check_stmt(t: ir.Stmt, blocked_uids: set[int]) -> bool:
  if isinstance(t, ir.Check):
    return pure(t.cond) and all(pure(a) for a in t.args) and not uses([t], blocked_uids)
  if isinstance(t, ir.If) and not t.orelse and t.then and all(isinstance(x, ir.Check) for x in t.then):
    return (
      pure(t.cond)
      and all(pure(x.cond) and all(pure(a) for a in x.args) for x in t.then)
      and not uses([t], blocked_uids)
    )
  return False


def _try_fuse_multi_consumers(
  producer: IndexMap,
  rest: list[ir.Stmt],
  binfo: BufferInfo,
  facts: IndexFacts,
  options,
) -> tuple[list[ir.Stmt], int, int] | None:
  """If ``producer`` is a cheap, pure, non-escaping single-output map read by
  several adjacent consumers in ``rest``, fuse it into every consumer and
  eliminate its temporary buffer.

  Returns ``(replacement_stmts, consumed_count, dead_buf_uid)`` or ``None``."""
  map_match = match_single_output_map(producer, facts, binfo.local_allocs, binfo.store_counts)
  if map_match is None:
    return None
  prefix, buf, store_index, _, value = map_match
  if buf.uid in binfo.escapes or binfo.readers.get(buf.uid, 0) <= 1:
    return None
  if any(isinstance(t, (ir.Check, *ir.OPERATORS, ir.ForRange, ir.While)) for t in ir.walk_stmts(prefix)):
    return None
  if op_cost(prefix) + expr_cost(value) > CHEAP_FUSE_COST:
    return None
  if not _is_row_major_store(store_index, producer, facts):
    return None

  total_reads = binfo.readers.get(buf.uid, 0)
  producer_reads, _ = buffer_accesses([producer])
  producer_defs = set(defined([producer]))
  found_reads = 0
  replaced: list[ir.Stmt] = []
  step_facts = facts.fork()
  j = 0
  while j < len(rest) and found_reads < total_reads:
    t = rest[j]
    j += 1
    if isinstance(t, (IndexMap, IndexReduce, IndexFilter, IndexScatter)) and count_reads_in([t], buf) > 0:
      c_reads = count_reads_in([t], buf)
      # Clone consumer before attempting partial fusion so failed multi-consumer attempts never mutate IR
      t_copy = Cloner({v.uid: v for v in defined([t]).values()}).stmt(t)
      res = fuse_vertical_pair(
        producer, t_copy, binfo.readers, step_facts, binfo, binfo.store_counts, options, allow_partial=True
      )
      if res is None:
        return None
      fused, _ = res
      replaced.append(fused)
      found_reads += c_reads
      _, w = buffer_accesses([fused])
      if binfo.may_alias(producer_reads, w):
        if found_reads < total_reads:
          return None
      continue
    if uses([t], {buf.uid} | producer_defs) or uses([producer], set(defined([t]))):
      return None
    _, w = buffer_accesses([t])
    if binfo.may_alias(producer_reads, w):
      return None
    step_facts.record_stmt(t)
    replaced.append(t)
  if found_reads != total_reads:
    return None
  return replaced, j, buf.uid


def vertical_block(
  block: list,
  binfo: BufferInfo,
  facts: IndexFacts,
  gone: set[int],
  options,
) -> tuple[list, bool]:
  """Walk ``block`` flattening nested maps and fusing adjacent producer-consumer
  operators (including affine transpose/slice/stencil and cheap multi-consumer fusion)."""
  changed = False
  local_facts = facts.fork()
  normalized: list = []
  for s in block:
    local_facts.record_stmt(s)
    sub_facts = local_facts.fork()
    if isinstance(s, (IndexMap, IndexReduce)):
      sub_facts.activate_nonempty(s.shape)
    for b in ir.sub_blocks(s):
      b[:], inner = vertical_block(b, binfo, sub_facts, gone, options)
      changed |= inner
    if isinstance(s, IndexMap):
      squeezed = squeeze_unit_map(s)
      if squeezed is not None:
        s = squeezed
        changed = True
      split_out = split_invariant_map(s)
      if split_out is not None:
        normalized.extend(split_out)
        changed = True
        continue
      flat = combine_nested_map(s, local_facts)
      if flat is not None:
        s = flat
        changed = True
    normalized.append(s)
  block = normalized
  out: list = []
  pair_facts = facts.fork()
  k = 0
  while k < len(block):
    s = block[k]
    k += 1
    pair_facts.record_stmt(s)
    if not isinstance(s, (IndexMap, IndexScan)):
      out.append(s)
      continue
    # Step over hoistable statements (allocs, pure scalar assigns, comments,
    # and pure checks / guarded checks when s cannot raise and only writes fresh buffers)
    j = k
    between: list = []
    producer_defs = set(defined([s]))
    producer_reads, producer_writes = buffer_accesses([s])
    producer_cannot_raise = producer_writes <= binfo.local_allocs and not any(
      isinstance(x, ir.Check) or (isinstance(x, IndexReduce) and any(f.empty is not None for f in x.folds))
      for x in ir.walk_stmts([s])
    )
    step_facts = pair_facts.fork()
    while j < len(block):
      t = block[j]
      if isinstance(t, ir.Comment):
        between.append(t)
      elif isinstance(t, ir.Alloc) and not uses([t], producer_defs | producer_writes):
        between.append(t)
      elif producer_cannot_raise and _is_hoistable_check_stmt(t, producer_defs | producer_writes):
        step_facts.record_stmt(t)
        between.append(t)
      elif (
        isinstance(t, Assign)
        and not isinstance(t.var.type, ir.BufType)
        and pure(t.value)
        and not uses([t], producer_defs | producer_writes)
        and not uses([s], {t.var.uid})
      ):
        step_facts.record_stmt(t)
        between.append(t)
      elif (
        producer_cannot_raise
        and isinstance(t, ir.If)
        and not uses([t], producer_defs | producer_writes)
        and not uses([s], set(defined([t])))
        and not any(isinstance(x, (ir.Break, ir.Continue)) for x in ir.walk_stmts([t]))
        and not binfo.may_alias(producer_reads, buffer_accesses([t])[1])
      ):
        step_facts.record_stmt(t)
        between.append(t)
      else:
        break
      j += 1
    nxt = block[j] if j < len(block) else None
    if nxt is not None and isinstance(nxt, (IndexMap, IndexFilter, IndexReduce, IndexScatter)):
      res = fuse_vertical_pair(s, nxt, binfo.readers, step_facts, binfo, binfo.store_counts, options)
      if res is not None:
        fused, dead_buf = res
        out.extend(between)
        pair_facts = step_facts
        out.append(fused)
        gone.add(dead_buf)
        k = j + 1
        changed = True
        continue
    if isinstance(s, IndexMap):
      # Bounded lookahead for single-consumer producers separated from their sole
      # consumer by independent operators (e.g. matmul backward emits dX, then dW,
      # then activation/residual consumer of dX). Sink ``s`` down to its sole consumer
      # and fuse them when nothing in between aliases ``s``'s reads or writes.
      m_s = match_single_output_map(s, pair_facts, binfo.local_allocs, binfo.store_counts)
      if m_s is not None:
        _, s_buf, _, _, _ = m_s
        if s_buf.uid not in binfo.escapes and binfo.readers.get(s_buf.uid, 0) >= 1 and producer_cannot_raise:
          total_r = binfo.readers[s_buf.uid]
          scan_facts = pair_facts.fork()
          scan_defs: set[int] = set()
          scan_writes: set[int] = set()
          limit = min(len(block), k + 40)
          found_sink = False
          for m in range(k, limit):
            t = block[m]
            c_reads = count_reads_in([t], s_buf)
            if c_reads > 0:
              if (
                c_reads == total_r
                and isinstance(t, (IndexMap, IndexFilter, IndexReduce, IndexScatter))
                and not uses([s], scan_defs)
                and not binfo.may_alias(producer_reads, scan_writes)
              ):
                res = fuse_vertical_pair(s, t, binfo.readers, scan_facts, binfo, binfo.store_counts, options)
                if res is not None:
                  fused, dead_buf = res
                  block[m] = fused
                  gone.add(dead_buf)
                  changed = True
                  found_sink = True
              break
            if uses([t], producer_defs | producer_writes) or uses([s], set(defined([t]))):
              break
            _, tw = buffer_accesses([t])
            if binfo.may_alias(producer_reads, tw):
              break
            scan_defs |= set(defined([t]))
            scan_writes |= tw
            scan_facts.record_stmt(t)
          if found_sink:
            continue
      multi = _try_fuse_multi_consumers(s, block[k:], binfo, pair_facts, options)
      if multi is not None:
        repl, consumed, dead_buf = multi
        out.extend(repl)
        gone.add(dead_buf)
        k += consumed
        changed = True
        continue
    out.append(s)
  return out, changed


def _unroll_small_const_reduces(block: list, *, in_nonunit_map: bool = False) -> bool:
  """Unroll small constant-extent ``IndexReduce`` statements (``2 <= prod(shape) <= 4``,
  pure straight-line scalar body, no ``where``/``pre``/``empty``/``carries``) nested
  inside a non-unit ``IndexMap`` into straight-line scalar code with constant folding."""
  changed = False
  for st in block:
    child_nonunit = in_nonunit_map or (
      isinstance(st, IndexMap) and not (st.shape and all(isinstance(d, Const) and d.value <= 1 for d in st.shape))
    )
    for sub in ir.sub_blocks(st):
      if _unroll_small_const_reduces(sub, in_nonunit_map=child_nonunit):
        changed = True
  if not in_nonunit_map:
    return changed
  out: list = []
  for st in block:
    if (
      isinstance(st, IndexReduce)
      and st.shape
      and all(isinstance(d, Const) and not isinstance(d.value, bool) and 1 <= int(d.value) <= 4 for d in st.shape)
      and 2 <= math.prod(int(d.value) for d in st.shape) <= 4
      and st.where is None
      and not st.pre
      and not st.scope.owned
      and st.folds
      and len(st.body) <= 16
      and all(isinstance(bs, (Assign, ir.Comment, ir.ReleaseScope)) for bs in st.body)
      and all(
        f.empty is None
        and not f.carries
        and len(f.combine) <= 8
        and all(isinstance(cs, (Assign, ir.Comment)) for cs in f.combine)
        for f in st.folds
      )
    ):
      coords_list = list(itertools.product(*(range(int(d.value)) for d in st.shape)))
      total = len(coords_list)
      accs: list[Expr | None] = [None] * len(st.folds)
      for step, k_vals in enumerate(coords_list):
        subst: dict[int, Expr] = {idx.uid: Const(k, idx.type) for idx, k in zip(st.index, k_vals, strict=True)}
        cl = _FoldCloner(subst)
        for v in defined(st.body).values():
          cl.var(v)
        for bs in st.body:
          if isinstance(bs, ir.ReleaseScope) and bs.scope is st.scope:
            continue
          out.append(cl.stmt(bs))
        for fi, f in enumerate(st.folds):
          val_c = cl.expr(f.value)
          if step == 0 and f.init is None:
            accs[fi] = val_c
          else:
            lhs = f.init if step == 0 else accs[fi]
            assert lhs is not None
            c_cl = _FoldCloner({f.a.uid: lhs, f.b.uid: val_c})
            for v in defined(f.combine).values():
              c_cl.var(v)
            for cs in f.combine:
              out.append(c_cl.stmt(cs))
            res_expr = c_cl.expr(f.combined)
            if res_expr.type is not f.result.type and res_expr.type.name == f.result.type.name:
              res_expr = ops.retype(res_expr, f.result.type)
            if step < total - 1:
              tmp = Var(f"{f.result.name.rsplit('_', 1)[0]}_u", f.result.type)
              out.append(Assign(tmp, res_expr))
              accs[fi] = tmp
            else:
              accs[fi] = res_expr
      for fi, f in enumerate(st.folds):
        acc = accs[fi]
        assert acc is not None
        if acc.type is not f.result.type and acc.type.name == f.result.type.name:
          acc = ops.retype(acc, f.result.type)
        out.append(Assign(f.result, acc))
      changed = True
    else:
      out.append(st)
  if changed:
    block[:] = out
  return changed


def fuse_vertical(fn: ir.Function, options, ctx=None) -> None:
  """Vertical fusion across operator statements: CombineNestedMaps, affine
  Map->Map (including epilogues, transposes, stencils, and cheap multi-consumer
  fusion), Map->Filter, Scan->Map, and Map->Reduce."""
  from .analysis_context import snapshot_block

  if not options.fusion:
    return
  snap0 = snapshot_block(fn.body) if ctx is not None else None
  if _unroll_small_const_reduces(fn.body):
    if ctx is not None and snap0 is not None:
      ctx.notify_block_diff(snap0)
  for _ in range(4):
    gone: set[int] = set()
    binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    snap = snapshot_block(fn.body) if ctx is not None else None
    fn.body[:], changed = vertical_block(fn.body, binfo, facts, gone, options)
    had_gone = bool(gone)
    if gone:
      drop_buffers(fn, gone, drop_allocs=True)
    if (changed or had_gone) and ctx is not None and snap is not None:
      ctx.notify_block_diff(snap)
    if not changed:
      break


# ---------------------------------------------------------------------------
# Filter-Filter and FilterReduce
# ---------------------------------------------------------------------------


def strip(e: Expr) -> Expr:
  while isinstance(e, ir.Cast):
    e = e.arg
  return e


class Survivors(Cloner):
  """Rewrites a consumer of a filter's output into terms of the filter's own
  index: ``idx[k]`` is ``i``, and ``i`` is known to be in ``[0, n)``."""

  def __init__(self, f: IndexFilter, consumer_stmts: list, k_var: Var, defs: dict[int, Expr]):
    super().__init__({v.uid: v for v in defined(consumer_stmts).values()})
    self.f, self.k, self.defs = f, k_var, defs
    self.inrange: set[int] = {f.index.uid}  # variables equal to the filter's index
    self.ok = True

  def is_survivor_index(self, e: Expr) -> bool:
    """True if ``e`` is ``self.k`` or ``self.k * select(f.count == 1, 0, 1)``
    (which equals ``self.k`` for every ``0 <= self.k < f.count``)."""
    if e is self.k:
      return True
    r = resolved(e, self.defs)
    if r is self.k:
      return True
    if isinstance(r, ir.Prim) and r.op == "mul" and len(r.args) == 2:
      a, b = r.args
      if b is self.k:
        a, b = b, a
      if a is self.k and isinstance(b, ir.Prim) and b.op == "select" and len(b.args) == 3:
        cond, t_val, f_val = b.args
        if (
          isinstance(cond, ir.Prim)
          and cond.op == "eq"
          and len(cond.args) == 2
          and (
            (cond.args[0] is self.f.count and isinstance(cond.args[1], Const) and cond.args[1].value == 1)
            or (cond.args[1] is self.f.count and isinstance(cond.args[0], Const) and cond.args[0].value == 1)
          )
          and isinstance(t_val, Const)
          and t_val.value == 0
          and isinstance(f_val, Const)
          and f_val.value == 1
        ):
          return True
    return False

  def expr(self, e: Expr) -> Expr:
    if isinstance(e, ir.Load) and e.buf is self.f.out:
      if not self.is_survivor_index(e.index):
        self.ok = False
      return ir.Cast(self.f.index, e.type) if e.type is not self.f.index.type else self.f.index
    if isinstance(e, Var):
      if e is self.k or e is self.f.out:
        self.ok = False  # the position among the survivors is not known any more
      return e
    if isinstance(e, ir.Prim):
      args = tuple(self.expr(a) for a in e.args)
      if e.op == "select" and self.is_negative_test(args[0], args[2]):
        return args[2]  # wrapping a negative index: this one is not
      return ir.Prim(e.op, args, e.type)
    if isinstance(e, ir.Cast):
      return ir.Cast(self.expr(e.arg), e.type)
    if isinstance(e, ir.Load):
      return ir.Load(e.buf, self.expr(e.index))
    if isinstance(e, ir.RtCall):
      return ir.RtCall(e.name, tuple(self.expr(a) for a in e.args), e.type, e.pure)
    return e

  def known(self, e: Expr) -> bool:
    e = strip(e)
    return isinstance(e, Var) and e.uid in self.inrange

  def is_negative_test(self, c: Expr, otherwise: Expr) -> bool:
    return (
      isinstance(c, ir.Prim)
      and c.op == "lt"
      and self.known(c.args[0])
      and isinstance(c.args[1], Const)
      and c.args[1].value == 0
      and self.known(otherwise)
    )

  def proven(self, c: Expr) -> bool:
    """Is ``c`` the bounds check ``0 <= i < n`` of the filter's own index?"""
    if not (isinstance(c, ir.Prim) and c.op == "and"):
      return False
    lo, hi = c.args
    return (
      isinstance(lo, ir.Prim) and lo.op == "ge" and self.known(lo.args[0])
      and isinstance(hi, ir.Prim) and hi.op == "lt" and self.known(hi.args[0])
      and key(resolved(hi.args[1], self.defs)) == key(resolved(self.f.n, self.defs))
    )  # fmt: skip

  def body(self, block: list) -> list:
    out: list = []
    for s in block:
      t = self.stmt(s)
      if isinstance(t, Assign) and self.known(t.value):
        self.inrange.add(t.var.uid)
      if isinstance(t, ir.Check) and self.proven(t.cond):
        continue
      out.append(t)
    return out


class CollapseFilterChain(Cloner):
  """After fusing ``first`` into ``second`` so ``second.out`` holds original
  indices in ``[0, first.n)`` directly, rewrite remaining consumers so
  ``first.out[norm(second.out[m])]`` collapses to ``second.out[m]``."""

  def __init__(self, first: IndexFilter, second: IndexFilter, rest: list, defs: dict[int, Expr]):
    super().__init__({v.uid: v for v in defined(rest).values()})
    self.first, self.second, self.defs = first, second, defs
    self.from_second: set[int] = set()  # variables holding a value loaded from second.out
    self.ok = True

  def is_second_index(self, e: Expr) -> bool:
    e = strip(e)
    return isinstance(e, Var) and e.uid in self.from_second

  def is_second_load(self, e: Expr) -> bool:
    e = strip(e)
    return isinstance(e, ir.Load) and e.buf is self.second.out

  def is_negative_wrap(self, c: Expr, otherwise: Expr) -> bool:
    return (
      isinstance(c, ir.Prim)
      and c.op == "lt"
      and self.is_second_index(c.args[0])
      and isinstance(c.args[1], Const)
      and c.args[1].value == 0
      and self.is_second_index(otherwise)
    )

  def is_first_count_check(self, c: Expr) -> bool:
    if not (isinstance(c, ir.Prim) and c.op == "and"):
      return False
    lo, hi = c.args
    return (
      isinstance(lo, ir.Prim) and lo.op == "ge" and self.is_second_index(lo.args[0])
      and isinstance(hi, ir.Prim) and hi.op == "lt" and self.is_second_index(hi.args[0])
      and key(resolved(hi.args[1], self.defs)) == key(resolved(self.first.count, self.defs))
    )  # fmt: skip

  def expr(self, e: Expr) -> Expr:
    if isinstance(e, ir.Load) and e.buf is self.first.out:
      idx = self.expr(e.index)
      if self.is_second_index(idx):
        return ir.Cast(idx, e.type) if e.type is not idx.type else idx
      self.ok = False
      return e
    if isinstance(e, Var) and (e is self.first.out or e is self.first.count):
      self.ok = False
      return e
    if isinstance(e, ir.Prim):
      if e.op == "select" and self.is_negative_wrap(e.args[0], e.args[2]):
        return self.expr(e.args[2])
      return ir.Prim(e.op, tuple(self.expr(a) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ir.Cast(self.expr(e.arg), e.type)
    if isinstance(e, ir.Load):
      return ir.Load(e.buf, self.expr(e.index))
    if isinstance(e, ir.RtCall):
      return ir.RtCall(e.name, tuple(self.expr(a) for a in e.args), e.type, e.pure)
    return super().expr(e)

  def rewrite_block(self, block: list) -> list:
    """Rewrite ``block`` in place of the removed intermediate filter buffer."""
    out: list = []
    for s in block:
      if isinstance(s, ir.Check) and self.is_first_count_check(s.cond):
        continue
      if isinstance(s, Assign):
        rhs = self.expr(s.value)
        if self.is_second_load(s.value) or self.is_second_index(rhs):
          self.from_second.add(s.var.uid)
        out.append(Assign(self.var(s.var), rhs))
        continue
      if isinstance(s, ir.If):
        out.append(ir.If(self.expr(s.cond), self.rewrite_block(s.then), self.rewrite_block(s.orelse)))
        continue
      if isinstance(s, IndexMap):
        out.append(
          IndexMap(
            tuple(self.expr(d) for d in s.shape),
            tuple(self.var(v) for v in s.index),
            self.rewrite_block(s.body),
            self.scope(s.scope),
            s.ordered,
            s.parallel,
            s.loc,
          )
        )
        continue
      if isinstance(s, IndexReduce):
        out.append(
          IndexReduce(
            tuple(self.expr(d) for d in s.shape),
            tuple(self.var(v) for v in s.index),
            self.rewrite_block(s.body),
            [self.fold(f) for f in s.folds],
            self.scope(s.scope),
            self.home or s.home,
            s.parallel,
            s.loc,
            self.rewrite_block(s.pre),
            None if s.where is None else self.expr(s.where),
          )
        )
        continue
      if isinstance(s, IndexFilter):
        out.append(
          IndexFilter(
            self.expr(s.n),
            self.var(s.index),
            self.rewrite_block(s.body),
            self.expr(s.keep),
            self.var(s.out),
            self.var(s.count),
            self.scope(s.scope),
            s.parallel,
            s.loc,
          )
        )
        continue
      if isinstance(s, IndexScan):
        out.append(
          IndexScan(
            self.expr(s.n),
            self.var(s.index),
            self.rewrite_block(s.body),
            self.fold(s.fold),
            self.rewrite_block(s.emit),
            self.scope(s.scope),
            s.parallel,
            s.loc,
          )
        )
        continue
      if isinstance(s, ir.ReleaseScope):
        out.append(s)
        continue
      out.append(self.stmt(s))
    return out

  def scope(self, sc: ir.Scope) -> ir.Scope:
    return sc


def filter_filter(first: IndexFilter, second: IndexFilter, rest: list, readers: dict[int, int], defs: dict[int, Expr]):
  """``Filter(q, Filter(p, X)) => Filter(p and q, X)`` with short-circuiting."""
  if second.n is not first.count:
    return None
  # All reads of first.out and first.count in the whole function must be inside second + rest
  out_reads_here = count_reads_in([second] + rest, first.out)
  count_reads_here = count_reads_in([second] + rest, first.count)
  if readers.get(first.out.uid, 0) != out_reads_here or readers.get(first.count.uid, 0) != count_reads_here:
    return None
  # second's own body cannot depend on first.count
  if uses(second.body, {first.count.uid}) or uses([Assign(second.count, second.keep)], {first.count.uid}):
    return None
  survivors = Survivors(first, [second], second.index, defs)
  second_body = survivors.body(second.body)
  second_keep = survivors.expr(second.keep)
  if not survivors.ok:
    return None
  collapser = CollapseFilterChain(first, second, rest, defs)
  new_rest = collapser.rewrite_block(rest)
  if not collapser.ok:
    return None
  keep_both = Var("keep", Bool)
  fused_body = list(first.body) + [
    Assign(keep_both, Const(False, Bool)),
    ir.If(first.keep, second_body + [Assign(keep_both, second_keep)], []),
  ]
  scope = survivors.scope(second.scope)
  scope.owned.extend(first.scope.owned)
  fused = IndexFilter(
    first.n,
    first.index,
    fused_body,
    keep_both,
    second.out,
    second.count,
    scope,
    first.parallel and second.parallel,
    second.loc,
  )
  return fused, new_rest


def filter_signature(f: IndexFilter, defs: dict[int, Expr]):
  """Structural alpha-invariant key for a pure ``IndexFilter`` (or ``None`` if effectful)."""
  if f.scope.owned or has_effects(f.body):
    return None
  local_idx: dict[int, int] = {f.index.uid: 0}

  def ek(e: Expr):
    if isinstance(e, Var):
      if e.uid in local_idx:
        return ("loc", local_idx[e.uid], e.type)
      return ("var", e.uid)
    if isinstance(e, Const):
      return ("c", e.value, e.type)
    if isinstance(e, ir.Load):
      return ("ld", e.buf.uid, ek(e.index))
    if isinstance(e, ir.Prim):
      return ("p", e.op, e.type, tuple(ek(a) for a in e.args))
    if isinstance(e, ir.Cast):
      return ("t", e.type, ek(e.arg))
    if isinstance(e, ir.RtCall):
      return ("rt", e.name, e.pure, e.type, tuple(ek(a) for a in e.args))
    return ("?", id(e))

  body_keys = []
  for st in f.body:
    if isinstance(st, ir.Comment):
      continue
    if isinstance(st, Assign) and not isinstance(st.var.type, ir.BufType) and pure(st.value):
      vk = ek(st.value)
      slot = local_idx[st.var.uid] = len(local_idx)
      body_keys.append(("assign", slot, st.var.type, vk))
    elif isinstance(st, ir.ReleaseScope) and st.scope is f.scope:
      continue
    else:
      return None
  return (key(resolved(f.n, defs)), tuple(body_keys), ek(f.keep))


def _is_trivial_self_broadcast_check(s: ir.Stmt) -> bool:
  """True for ``check ((x == x) or ...)`` left after deduplicating identical filters."""
  if not isinstance(s, ir.Check):
    return False
  c = s.cond
  while isinstance(c, ir.Prim) and c.op == "or" and len(c.args) == 2:
    if isinstance(c.args[0], ir.Prim) and c.args[0].op == "eq" and key(c.args[0].args[0]) == key(c.args[0].args[1]):
      return True
    c = c.args[1]
  return isinstance(c, ir.Prim) and c.op == "eq" and key(c.args[0]) == key(c.args[1])


class _FoldIdenticalSelect(Cloner):
  """Substitute ``subst`` in-place within the same block and fold ``select(cond, x, x) -> x``."""

  def scope(self, sc: ir.Scope) -> ir.Scope:
    return sc

  def stmt(self, s: ir.Stmt) -> ir.Stmt:
    if isinstance(s, ir.ReleaseScope):
      return s
    return super().stmt(s)

  def expr(self, e: Expr) -> Expr:
    out = super().expr(e)
    if isinstance(out, ir.Prim) and out.op == "select" and len(out.args) == 3 and key(out.args[1]) == key(out.args[2]):
      return out.args[1]
    return out


def dedup_filters(
  block: list, readers: dict[int, int], defs: dict[int, Expr], allocs: set[int], gone: set[int]
) -> tuple[list, bool]:
  """Eliminate duplicate pure ``IndexFilter``s with identical predicates (e.g.
  ``mask = x > 0; np.sum(x[mask] * w[mask])``) so downstream ``FilterReduce``
  sees a single filter."""
  changed = False
  local_defs = dict(defs)
  seen: dict[object, tuple[IndexFilter, set[int]]] = {}
  out: list = []
  k = 0
  while k < len(block):
    s = block[k]
    k += 1
    record_check_equality(s, local_defs)
    if isinstance(s, IndexFilter):
      sig = filter_signature(s, local_defs)
      rest = block[k:]
      can_dedup = (
        sig is not None
        and sig in seen
        and readers.get(s.out.uid, 0) == count_reads_in(rest, s.out)
        and readers.get(s.count.uid, 0) == count_reads_in(rest, s.count)
        and not any(isinstance(t, ir.Incref) and t.buf is s.out for t in ir.walk_stmts(rest))
      )
      if can_dedup:
        prev, _ = seen[sig]
        # Replace s.out -> prev.out and s.count -> prev.count in the rest of block
        subst = {s.out.uid: prev.out, s.count.uid: prev.count}
        rew = _FoldIdenticalSelect(subst)
        for v in defined(rest).values():
          rew.m[v.uid] = v
        new_rest = []
        for t in rest:
          nt = rew.stmt(t)
          if _is_trivial_self_broadcast_check(nt):
            continue
          new_rest.append(nt)
        gone.add(s.out.uid)
        out.extend(new_rest)
        return out, True
      if sig is not None:
        reads, _ = buffer_accesses(s.body)
        seen[sig] = (s, reads)
      out.append(s)
      continue
    # Invalidate cached filters if this statement may write to any buffer they read
    _, writes = buffer_accesses([s])
    if writes:
      for sig in [sg for sg, (_, reads) in seen.items() if buffers_may_alias(reads, writes, allocs)]:
        del seen[sig]
    out.append(s)
  return out, changed


def filter_reduce(
  f: IndexFilter,
  r: IndexReduce,
  readers: dict[int, int],
  defs: dict[int, Expr],
  dead_count_reads: int = 0,
):
  """Fuse an ``IndexFilter`` followed by an ``IndexReduce`` over its survivors
  into one guarded ``IndexReduce`` with no intermediate index array."""
  if len(r.shape) != 1 or r.where is not None:
    return None
  all_seeded = all(g.init is not None for g in r.folds)
  all_unseeded = all(g.init is None for g in r.folds)
  if not (all_seeded or all_unseeded):
    return None
  if resolved(r.shape[0], defs) is not f.count:
    return None
  # f.count is only computed at the end of the fused loop, so r's body/inits cannot read it
  if uses(r.body, {f.count.uid}) or any(
    uses([Assign(g.result, g.init)], {f.count.uid}) for g in r.folds if g.init is not None
  ):
    return None
  rewriter = Survivors(f, [r], r.index[0], defs)
  body = rewriter.body(r.body)
  folds = [rewriter.fold(g) for g in r.folds]
  if not rewriter.ok:
    return None
  # nothing but this reduction may have looked at the kept indices
  inside = count_reads_in([r], f.out)
  if readers.get(f.out.uid, 0) != inside:
    return None
  remaining_count_reads = readers.get(f.count.uid, 0) - dead_count_reads
  if remaining_count_reads > 1:  # someone else wants to know how many survived
    if not all_seeded:
      return None
    a, b = Var("acc", f.count.type), Var("x", f.count.type)
    folds.append(
      ir.Fold(
        f.count, Const(1, f.count.type), a, b, [], ir.Prim("add", (a, b), f.count.type), Const(0, f.count.type), "add"
      )
    )
  parallel = f.parallel and r.parallel and all(_fold_is_associative(g) for g in folds)
  scope = rewriter.scope(r.scope)
  scope.owned.extend(f.scope.owned)
  return IndexReduce((f.n,), (f.index,), body, folds, scope, r.home, parallel, r.loc, list(f.body), f.keep)


def filter_block(
  block: list, readers: dict[int, int], defs: dict[int, Expr], allocs: set[int], gone: set[int]
) -> tuple[list, bool]:
  """Walk ``block`` deduplicating identical filters and collapsing
  ``Filter->Filter`` and ``Filter->Reduce`` pairs."""
  changed = False
  local_defs = dict(defs)
  for s in block:
    record_check_equality(s, local_defs)
    for b in ir.sub_blocks(s):
      b[:], inner = filter_block(b, readers, local_defs, allocs, gone)
      changed |= inner
  block, deduped = dedup_filters(block, readers, defs, allocs, gone)
  if deduped:
    return block, True
  out: list = []
  walk_defs = dict(defs)
  k = 0
  while k < len(block):
    s = block[k]
    k += 1
    record_check_equality(s, walk_defs)
    if not isinstance(s, IndexFilter):
      out.append(s)
      continue
    nxt = block[k] if k < len(block) else None
    if isinstance(nxt, IndexFilter):
      res = filter_filter(s, nxt, block[k + 1 :], readers, walk_defs)
      if res is not None:
        fused, new_rest = res
        out.append(fused)
        out.extend(new_rest)
        gone.add(s.out.uid)
        return out, True
    # Step over pure checks/comments/scalar assigns between IndexFilter and IndexReduce
    j = k
    hoist: list = []
    bridge_assigns: list[Assign] = []
    step_defs = dict(walk_defs)
    while j < len(block):
      t = block[j]
      if isinstance(t, ir.Comment):
        hoist.append(t)
      elif (
        isinstance(t, ir.Check)
        and pure(t.cond)
        and all(pure(a) for a in t.args)
        and not uses([t], {s.out.uid, s.count.uid})
      ):
        record_check_equality(t, step_defs)
        hoist.append(t)
      elif (
        isinstance(t, Assign)
        and not isinstance(t.var.type, ir.BufType)
        and pure(t.value)
        and not uses([t], {s.out.uid})
      ):
        if uses([t], {s.count.uid}):
          bridge_assigns.append(t)
        else:
          hoist.append(t)
        if t.var.type.kind in "iu":
          step_defs[t.var.uid] = t.value
      else:
        break
      j += 1
    nxt = block[j] if j < len(block) else None
    if isinstance(nxt, IndexReduce):
      # Bridge assigns (e.g. dim = nnz, bmul = select(nnz == 1, 0, 1)) that are only read
      # by nxt (and eliminated by Survivors) do not keep s.count alive!
      rest_after = block[j + 1 :]
      dead_bridges = [a for a in bridge_assigns if count_reads_in(rest_after, a.var) == 0]
      dead_count_reads = (
        sum(count_reads_in([a], s.count) for a in dead_bridges) if len(dead_bridges) == len(bridge_assigns) else 0
      )
      # Also account for r.shape[0] being an alias (e.g. dim_15) rather than s.count directly
      if len(dead_bridges) == len(bridge_assigns) and nxt.shape and nxt.shape[0] is not s.count:
        dead_count_reads = max(dead_count_reads - 1, 0)
      fused = filter_reduce(s, nxt, readers, step_defs, dead_count_reads=dead_count_reads)
      if fused is not None:
        out.extend(hoist)
        walk_defs = step_defs
        # Keep any bridge assigns still referenced after nxt
        if len(dead_bridges) < len(bridge_assigns):
          out.append(fused)
          out.extend(a for a in bridge_assigns if a not in dead_bridges)
        else:
          out.append(fused)
        gone.add(s.out.uid)
        k = j + 1
        changed = True
        continue
    out.append(s)
  return out, changed


def fuse_filters(fn: ir.Function, options, ctx=None) -> None:
  """Filter deduplication, Filter-Filter, and FilterReduce fusion."""
  from .analysis_context import snapshot_block

  if not options.fusion:
    return
  for _ in range(4):
    gone: set[int] = set()
    binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    snap = snapshot_block(fn.body) if ctx is not None else None
    fn.body[:], changed = filter_block(fn.body, binfo.readers, facts.defs, binfo.local_allocs, gone)
    had_gone = bool(gone)
    if gone:
      drop_buffers(fn, gone, drop_allocs=True)
    if (changed or had_gone) and ctx is not None and snap is not None:
      ctx.notify_block_diff(snap)
    if not changed:
      break


# ---------------------------------------------------------------------------
# sibling fusion (horizontal fusion of reductions and maps)
# ---------------------------------------------------------------------------


def _combiner_struct_expr(e: Expr, vmap: dict[int, object]) -> object:
  if isinstance(e, Var):
    return vmap.get(e.uid, ("F", e.uid, e.type.strong.name))
  if isinstance(e, Const):
    val = e.value
    if isinstance(val, float) and math.isnan(val):
      return ("C", "nan", e.type.strong.name)
    return ("C", val, e.type.strong.name)
  if isinstance(e, ir.Cast):
    return ("Cast", e.type.strong.name, _combiner_struct_expr(e.arg, vmap))
  if isinstance(e, ir.Prim):
    return ("P", e.op, e.type.strong.name, tuple(_combiner_struct_expr(a, vmap) for a in e.args))
  return ("O", type(e).__name__, id(e))


def _combiner_struct_block(stmts: list[ir.Stmt], vmap: dict[int, object], nxt: list[int]) -> tuple:
  items: list[object] = []
  for st in stmts:
    if isinstance(st, Assign):
      rhs = _combiner_struct_expr(st.value, vmap)
      slot = vmap.get(st.var.uid)
      if slot is None:
        slot = ("T", nxt[0], st.var.type.strong.name)
        nxt[0] += 1
        vmap[st.var.uid] = slot
      items.append(("A", slot, rhs))
    elif isinstance(st, ir.If):
      items.append(
        (
          "I",
          _combiner_struct_expr(st.cond, vmap),
          _combiner_struct_block(st.then, vmap, nxt),
          _combiner_struct_block(st.orelse, vmap, nxt),
        )
      )
    elif isinstance(st, (ir.Comment, ir.ReleaseScope)):
      continue
    else:
      items.append(("X", type(st).__name__))
  return tuple(items)


def _combiner_struct_key(
  block: list[ir.Stmt],
  left_vars: list[Var],
  right_vars: list[Var],
  out_exprs: list[Expr],
) -> object:
  vmap: dict[int, object] = {}
  for i, v in enumerate(left_vars):
    vmap[v.uid] = ("L", i, v.type.strong.name)
  for i, v in enumerate(right_vars):
    vmap[v.uid] = ("R", i, v.type.strong.name)
  nxt = [0]
  return (
    tuple(v.type.strong.name for v in left_vars),
    _combiner_struct_block(block, vmap, nxt),
    tuple(_combiner_struct_expr(e, vmap) for e in out_exprs),
  )


def _analyze_combiner_cached(
  block: list[ir.Stmt],
  left_vars: list[Var],
  right_vars: list[Var],
  out_exprs: list[Expr],
) -> tuple[CoupledGroupLaw, ...]:
  ck = _combiner_struct_key(block, left_vars, right_vars, out_exprs)
  hit = _FOLD_LAW_CACHE.get(ck)
  if hit is not None:
    return hit
  return analyze_combiner_ir(block, left_vars, right_vars, out_exprs)


def _fold_is_associative(f: ir.Fold) -> bool:
  """Certify whether ``f`` (primitive or coupled ``Fold`` + ``Carry``) is associative."""
  left_vars = [f.a, *(c.a for c in f.carries)]
  right_vars = [f.b, *(c.b for c in f.carries)]
  outs = [f.combined, *(c.combined for c in f.carries)]
  ck = _combiner_struct_key(f.combine, left_vars, right_vars, outs)
  hit = _FOLD_LAW_CACHE.get(ck)
  if hit is not None:
    return bool(hit) and all(law.associative for law in hit)
  ok, _ = is_associative_fold(f)
  return ok


def _fold_init_is_exact_identity(f: ir.Fold) -> bool:
  """True if ``f`` has no carries and ``f.init`` equals its proven monoid identity."""
  if f.carries or not isinstance(f.init, Const):
    return False
  id_proof = infer_fold_identity(f)
  if id_proof is None:
    return False
  ident_val = id_proof.value
  ev = f.init.value
  if isinstance(ev, float) and isinstance(ident_val, float):
    if math.isnan(ev) or math.isnan(ident_val):
      return False
    return ev == ident_val
  return ev == ident_val


def simd_op(r: IndexReduce) -> str | None:
  """The operation a backend may vectorise the fold by, if there is one."""
  op = r.folds[0].op
  return op if op in ("add", "mul") and all(f.op == op and not f.combine for f in r.folds) else None


def compatible(a: IndexReduce, b: IndexReduce, defs: dict[int, Expr] | IndexFacts) -> bool:
  """True if two ``IndexReduce`` statements can safely share one loop.

  Allows mixing compatible associative siblings such as ``(add, max)`` or
  ``(sum, max, min)`` while preserving parallelism and empty-input semantics.
  """
  if len(a.shape) != len(b.shape) or a.parallel != b.parallel or a.where is not None or b.where is not None:
    return False
  if has_effects(a.body) or has_effects(b.body):
    return False
  if not same_shape(a.shape, b.shape, defs):
    return False
  # Preserve parallel eligibility: do not merge an associative reduction with a non-associative one
  a_assoc = all(_fold_is_associative(f) for f in a.folds)
  b_assoc = all(_fold_is_associative(f) for f in b.folds)
  if a_assoc != b_assoc:
    return False
  a_seeded = a.folds[0].init is not None
  b_seeded = b.folds[0].init is not None
  if a_seeded != b_seeded:
    # Seeded (e.g. sum with init=0.0) + unseeded (e.g. max with empty=ValueError) can fuse
    # into one unseeded pass iff every seeded fold starts from its exact algebraic identity
    # and the unseeded side already raises on empty input.
    seeded_r, unseeded_r = (a, b) if a_seeded else (b, a)
    if not any(f.empty is not None for f in unseeded_r.folds):
      return False
    if not all(_fold_init_is_exact_identity(f) for f in seeded_r.folds):
      return False
  return True


def absorb(a: IndexReduce, b: IndexReduce) -> None:
  """Move the folds of ``b`` into ``a``."""
  cloner = Cloner({v.uid: v for v in defined([b]).values()})  # same names...
  cloner.m.update({v.uid: i for v, i in zip(b.index, a.index)})  # ...but the index of ``a``
  a.body.extend(cloner.stmt(t) for t in b.body)
  cloned_folds = [cloner.fold(f) for f in b.folds]
  a_seeded = a.folds[0].init is not None
  b_seeded = cloned_folds[0].init is not None
  if a_seeded != b_seeded:
    # Normalize all folds to unseeded (lowering requires all folds to agree on init is None)
    for f in a.folds:
      f.init = None
    for f in cloned_folds:
      f.init = None
  a.folds.extend(cloned_folds)
  a.scope.owned.extend(cloner.scope(b.scope).owned)


def _resolve_local_expr(e: Expr, local_assigns: dict[int, Expr], budget: int = 12) -> Expr:
  """Inline single-assignment local variables within a reduction body."""
  if isinstance(e, Var) and e.uid in local_assigns and budget > 0:
    return _resolve_local_expr(local_assigns[e.uid], local_assigns, budget - 1)
  if isinstance(e, ir.Prim):
    return ir.Prim(e.op, tuple(_resolve_local_expr(a, local_assigns, budget - 1) for a in e.args), e.type)
  if isinstance(e, ir.Cast):
    return ir.Cast(_resolve_local_expr(e.arg, local_assigns, budget - 1), e.type)
  if isinstance(e, ir.Load):
    return ir.Load(e.buf, _resolve_local_expr(e.index, local_assigns, budget - 1))
  return e


def _alpha_expr_key(
  e: Expr,
  idx_slots: dict[int, object],
  facts: IndexFacts,
  red_keys: dict[int, object] | None = None,
) -> object:
  """Alpha-invariant key for comparing two reduction bodies' value expressions."""
  if isinstance(e, Var):
    if e.uid in idx_slots:
      return ("idx", idx_slots[e.uid], e.type)
    if red_keys is not None and e.uid in red_keys:
      return red_keys[e.uid]
    if not isinstance(e.type, ir.BufType) and e.type.kind in "iu":
      return ("iv", facts.expr_key(e))
    return ("v", e.uid)
  if isinstance(e, Const):
    return ("c", e.value, e.type)
  if isinstance(e, ir.Load):
    return ("ld", e.buf.uid, _alpha_expr_key(e.index, idx_slots, facts, red_keys))
  if isinstance(e, ir.Prim):
    return ("p", e.op, e.type, tuple(_alpha_expr_key(a, idx_slots, facts, red_keys) for a in e.args))
  if isinstance(e, ir.Cast):
    return ("t", e.type, _alpha_expr_key(e.arg, idx_slots, facts, red_keys))
  if isinstance(e, ir.RtCall):
    return ("rt", e.name, e.pure, e.type, tuple(_alpha_expr_key(a, idx_slots, facts, red_keys) for a in e.args))
  return ("?", id(e))


def _collect_inner_reduce_keys(
  body: list[ir.Stmt],
  idx_slots: dict[int, object],
  facts: IndexFacts,
  depth: int = 0,
) -> dict[int, object]:
  """Build alpha-invariant keys for pure nested single-fold ``IndexReduce`` results in ``body``."""
  keys: dict[int, object] = {}
  for st in body:
    if (
      isinstance(st, IndexReduce)
      and st.where is None
      and len(st.folds) == 1
      and not st.folds[0].combine
      and not st.folds[0].carries
      and not has_effects(st.body)
      and not st.scope.owned
    ):
      f = st.folds[0]
      inner_slots: dict[int, object] = {**idx_slots, **{v.uid: ("inner", depth, k) for k, v in enumerate(st.index)}}
      inner_keys = {**keys, **_collect_inner_reduce_keys(st.body, inner_slots, facts, depth + 1)}
      r_locals = {sub.var.uid: sub.value for sub in st.body if isinstance(sub, Assign)}
      r_val = _resolve_local_expr(f.value, r_locals)
      init_k = None if f.init is None else _alpha_expr_key(f.init, idx_slots, facts, keys)
      keys[f.result.uid] = (
        "inner_red",
        tuple(facts.expr_key(d) for d in st.shape),
        f.op,
        f.result.type,
        init_k,
        _alpha_expr_key(r_val, inner_slots, facts, inner_keys),
      )
  return keys


def _expr_uses_uid(e: Expr, uid: int) -> bool:
  return any(isinstance(x, Var) and x.uid == uid for x in ir.walk_expr(e))


def _match_weighted_factor(v: Expr, m_uid: int) -> tuple[Expr | None, Expr]:
  """Split ``w * core(m)`` or ``core(m) * w`` into ``(w, core)`` where ``w`` is independent of ``m_uid``."""
  if isinstance(v, ir.Prim) and v.op == "mul" and len(v.args) == 2:
    lhs, rhs = v.args
    l_uses = _expr_uses_uid(lhs, m_uid)
    r_uses = _expr_uses_uid(rhs, m_uid)
    if r_uses and not l_uses:
      return lhs, rhs
    if l_uses and not r_uses:
      return rhs, lhs
  return None, v


def _match_power_of_ratio(expr: Expr, m_uid: int) -> tuple[Expr, float | Expr, bool] | None:
  """Match ``(y / m) ** p`` or ``(y / m) * (y / m)`` returning ``(y, p_val_or_expr, is_even_int)``."""
  # Case 1: (y / m) * (y / m)
  if isinstance(expr, ir.Prim) and expr.op == "mul" and len(expr.args) == 2:
    a0, a1 = expr.args
    if (
      isinstance(a0, ir.Prim)
      and a0.op == "div"
      and len(a0.args) == 2
      and isinstance(a0.args[1], Var)
      and a0.args[1].uid == m_uid
      and isinstance(a1, ir.Prim)
      and a1.op == "div"
      and len(a1.args) == 2
      and isinstance(a1.args[1], Var)
      and a1.args[1].uid == m_uid
      and ir.same(a0.args[0], a1.args[0])
    ):
      return a0.args[0], 2.0, True
  # Case 2: pow(y / m, p)
  if isinstance(expr, ir.Prim) and expr.op == "pow" and len(expr.args) == 2:
    base, exp_e = expr.args
    if (
      isinstance(base, ir.Prim)
      and base.op == "div"
      and len(base.args) == 2
      and isinstance(base.args[1], Var)
      and base.args[1].uid == m_uid
      and not _expr_uses_uid(exp_e, m_uid)
    ):
      if isinstance(exp_e, Const) and not isinstance(exp_e.value, bool):
        pv = float(exp_e.value)
        if math.isfinite(pv) and pv > 0.0:
          is_even = pv == int(pv) and int(pv) % 2 == 0
          return base.args[0], pv, is_even
  return None


def _match_div_by_total(
  e: Expr, sum_uid: int, total_expr: Expr, facts: IndexFacts, scalar_defs: dict[int, Expr] | None = None
) -> bool:
  """True if ``e`` equals ``sum_uid / cast(total_expr, t)``."""
  if isinstance(e, ir.Prim) and e.op == "div" and len(e.args) == 2:
    num, den = e.args
    if isinstance(num, Var) and num.uid == sum_uid:
      den_u = den.arg if isinstance(den, ir.Cast) else den
      if facts.same_expr(den_u, total_expr):
        return True
      for dmap in (scalar_defs, facts.defs):
        if dmap is not None and isinstance(den, Var) and den.uid in dmap:
          dv = dmap[den.uid]
          dv_u = dv.arg if isinstance(dv, ir.Cast) else dv
          if facts.same_expr(dv_u, total_expr):
            return True
  return False


def _match_centered_sq(
  expr: Expr,
  sum_uid: int,
  total_expr: Expr,
  facts: IndexFacts,
  local_defs: dict[int, Expr],
  scalar_defs: dict[int, Expr] | None = None,
) -> Expr | None:
  """Match ``(x - mu) * (x - mu)`` or ``pow(x - mu, 2)`` where ``mu == sum_uid / total_expr``."""

  def _extract_x_minus_mu(sub_e: Expr) -> Expr | None:
    if not (isinstance(sub_e, ir.Prim) and sub_e.op == "sub" and len(sub_e.args) == 2):
      return None
    lhs, rhs = sub_e.args
    rhs_r = _resolve_local_expr(rhs, local_defs)
    if _match_div_by_total(rhs_r, sum_uid, total_expr, facts, scalar_defs):
      return lhs
    lhs_r = _resolve_local_expr(lhs, local_defs)
    if _match_div_by_total(lhs_r, sum_uid, total_expr, facts, scalar_defs):
      return rhs
    return None

  if isinstance(expr, ir.Prim) and expr.op == "mul" and len(expr.args) == 2:
    x0 = _extract_x_minus_mu(expr.args[0])
    x1 = _extract_x_minus_mu(expr.args[1])
    if x0 is not None and x1 is not None and ir.same(x0, x1):
      return x0
  if isinstance(expr, ir.Prim) and expr.op == "pow" and len(expr.args) == 2:
    base, exp_e = expr.args
    if isinstance(exp_e, Const) and not isinstance(exp_e.value, bool) and float(exp_e.value) == 2.0:
      return _extract_x_minus_mu(base)
  return None


def _pow_expr(u: Expr, p: float, t) -> Expr:
  if p == 1.0:
    return u
  if p == 2.0:
    return ops.prim("mul", (u, u), t)
  if p == 3.0:
    return ops.prim("mul", (ops.prim("mul", (u, u), t), u), t)
  return ops.prim("pow", (u, Const(p, t)), t)


def _is_provably_nonneg(expr: Expr, idx_slots: dict[int, int], facts: IndexFacts) -> bool:
  """Return True iff ``expr`` is provably ``>= 0`` (or NaN) for all inputs.

  Guards against signed two's-complement wraparound (e.g. ``int32(50000) * int32(50000)``
  or ``abs(INT32_MIN)`` wrapping negative before widening to float).
  """
  t = expr.type
  if getattr(t, "kind", None) == "u" or t is Bool:
    return True
  if isinstance(expr, Const):
    v = expr.value
    if isinstance(v, bool):
      return True
    if isinstance(v, (int, float)):
      fv = float(v)
      return not math.isnan(fv) and (fv > 0.0 or (fv == 0.0 and math.copysign(1.0, fv) > 0.0))
    return False
  if isinstance(expr, ir.Cast):
    # Only propagate nonnegativity into float or unsigned targets; narrowing into a
    # signed integer can overflow negative.
    if getattr(t, "kind", None) not in ("f", "u"):
      return False
    return _is_provably_nonneg(expr.arg, idx_slots, facts)
  if isinstance(expr, ir.Prim):
    op = expr.op
    args = expr.args
    nonwrapping = getattr(t, "kind", None) in ("f", "u")
    if op in ("sqrt", "exp", "exp2") and len(args) == 1:
      return nonwrapping
    if op == "abs" and len(args) == 1:
      # Signed int abs(INT_MIN) wraps negative in two's complement.
      return nonwrapping and getattr(args[0].type, "kind", None) in ("f", "u")
    if op == "mul" and len(args) == 2:
      if not nonwrapping:
        return False
      if _alpha_expr_key(args[0], idx_slots, facts) == _alpha_expr_key(args[1], idx_slots, facts):
        return True
      return _is_provably_nonneg(args[0], idx_slots, facts) and _is_provably_nonneg(args[1], idx_slots, facts)
    if op == "pow" and len(args) == 2:
      if not nonwrapping:
        return False
      if isinstance(args[1], Const) and not isinstance(args[1].value, bool):
        pv = float(args[1].value)
        if math.isfinite(pv) and pv == int(pv) and int(pv) % 2 == 0 and pv > 0.0:
          return True
      return _is_provably_nonneg(args[0], idx_slots, facts)
    if op == "add" and len(args) == 2:
      return (
        nonwrapping
        and _is_provably_nonneg(args[0], idx_slots, facts)
        and _is_provably_nonneg(args[1], idx_slots, facts)
      )
    if op == "min" and len(args) == 2:
      return _is_provably_nonneg(args[0], idx_slots, facts) and _is_provably_nonneg(args[1], idx_slots, facts)
    if op == "max" and len(args) == 2:
      return _is_provably_nonneg(args[0], idx_slots, facts) or _is_provably_nonneg(args[1], idx_slots, facts)
    if op == "select" and len(args) == 3:
      return _is_provably_nonneg(args[1], idx_slots, facts) and _is_provably_nonneg(args[2], idx_slots, facts)
  return False


def _is_weight_overflow_safe(w_expr: Expr | None, fast_math: bool) -> bool:
  """Return True iff single-pass weighted rescaled accumulation cannot spuriously
  overflow before rescaling to the global maximum.

  Unweighted rescaled terms live in ``[0, 1]`` and are safe under default options.
  Arbitrary runtime weight arrays (e.g. ``[1e308, 1e308, 1.0]``) can overflow a
  local partial sum before rescaling by the global maximum and therefore require
  ``fast_math=True`` (unless ``w_expr`` is a constant with ``|w| <= 1``).
  """
  if w_expr is None or fast_math:
    return True
  if isinstance(w_expr, Const) and not isinstance(w_expr.value, bool):
    fv = float(w_expr.value)
    return math.isfinite(fv) and abs(fv) <= 1.0
  return False


def _prove_neg_min_max_hom(t) -> bool:
  """Prove ``neg`` is a homomorphism ``(min) -> (max)`` via ``infer_homomorphism_ir``."""
  ax, bx = Var("ha", t), Var("hb", t)
  ay, by = Var("hc", t), Var("hd", t)
  f_min = ir.Fold(Var("rmin", t), ax, ax, bx, [], ops.prim("min", (ax, bx), t), op="min")
  f_max = ir.Fold(Var("rmax", t), ay, ay, by, [], ops.prim("max", (ay, by), t), op="max")
  xv = Var("hx", t)
  hom = infer_homomorphism_ir(ops.prim("neg", (xv,), t), xv, f_min, f_max, t, t)
  return hom is not None


def fuse_two_pass_monoid(
  a: IndexReduce,
  b: IndexReduce,
  facts: IndexFacts,
  between: list[ir.Stmt] | tuple[ir.Stmt, ...] = (),
  scalar_defs: dict[int, Expr] | None = None,
  *,
  fast_math: bool = False,
) -> list[ir.Stmt] | None:
  """General 2-pass-to-1-pass rescaled / semidirect monoid fusion certified via
  :mod:`parakeet.transforms.algebraic_properties`.

  Fuses:
  - Online LSE: ``m = max(x)`` + ``s = sum(exp(x - m))``
  - Weighted LSE: ``m = max(x)`` + ``s = sum(w * exp(x - m))``
  - Softmin (unweighted & weighted): ``m = min(x)`` + ``s = sum([w *] exp(m - x))``
  - Rescaled Lp-norm: ``m = max(|x|)`` + ``s = sum([w *] (|x| / m) ** p)``
  - 2-pass variance / centered sum-of-squares: ``s = sum(x); mu = s / N; m2 = sum((x - mu)^2)``
    into Chan's single-pass parallel Welford monoid ``(count, mean, m2)``.
  """
  if len(a.folds) != 1 or len(b.folds) != 1:
    return None
  if a.where is not None or b.where is not None or a.parallel != b.parallel:
    return None
  if len(a.shape) != len(b.shape) or not facts.same_shape(a.shape, b.shape):
    return None
  if has_effects(a.body) or has_effects(b.body) or a.scope.owned or b.scope.owned:
    return None
  f1, f2 = a.folds[0], b.folds[0]
  if f1.combine or f1.carries or f2.combine or f2.carries:
    return None
  if f1.a.type.kind != "f" or f2.a.type is not f1.a.type:
    return None
  if f2.op != "add" or not (isinstance(f2.init, Const) and f2.init.value == 0.0):
    return None

  t = f1.a.type
  a_locals = {st.var.uid: st.value for st in a.body if isinstance(st, Assign)}
  b_locals = {st.var.uid: st.value for st in b.body if isinstance(st, Assign)}
  between_locals = {st.var.uid: st.value for st in between if isinstance(st, Assign)}
  b_all_locals = {**between_locals, **b_locals}
  between_pure_scalar = all(
    isinstance(st, Assign) and not isinstance(st.var.type, ir.BufType) and pure(st.value) for st in between
  )
  between_uids = set(between_locals)
  v1 = _resolve_local_expr(f1.value, a_locals)
  v2 = _resolve_local_expr(f2.value, b_locals)
  v2_all = _resolve_local_expr(f2.value, b_all_locals) if between else v2
  idx_a: dict[int, object] = {v.uid: k for k, v in enumerate(a.index)}
  idx_b: dict[int, object] = {v.uid: k for k, v in enumerate(b.index)}
  a_red_keys = _collect_inner_reduce_keys(a.body, idx_a, facts)
  b_red_keys = _collect_inner_reduce_keys(b.body, idx_b, facts)
  b_red_uids = set(b_red_keys)

  def _expr_uses_any(expr: Expr | None, uids: set[int]) -> bool:
    if expr is None or not uids:
      return False
    return any(isinstance(x, Var) and x.uid in uids for x in ir.walk_expr(expr))

  def _clone_weight(w_expr: Expr | None) -> tuple[list[ir.Stmt], Expr]:
    if w_expr is None:
      return [], Const(1.0, t)
    cl = Cloner({v.uid: u for v, u in zip(b.index, a.index, strict=True)})
    wv = Var("w_val", t)
    return [Assign(wv, ops.cast(cl.expr(w_expr), t))], wv

  # --- Case 1: Exponential rescaled monoid (online LSE, weighted LSE, softmin) ---
  if between_pure_scalar and f1.op in ("max", "min") and f1.init is None:
    w_expr, core = _match_weighted_factor(v2_all, f1.result.uid)
    if (
      _is_weight_overflow_safe(w_expr, fast_math)
      and not _expr_uses_any(w_expr, between_uids | b_red_uids)
      and isinstance(core, ir.Prim)
      and core.op == "exp"
      and len(core.args) == 1
    ):
      sub_e = core.args[0]
      if isinstance(sub_e, ir.Prim) and sub_e.op == "sub" and len(sub_e.args) == 2:
        lhs_s, rhs_s = sub_e.args
        is_max = f1.op == "max"
        x2 = lhs_s if (is_max and rhs_s is f1.result) else (rhs_s if (not is_max and lhs_s is f1.result) else None)
        if (
          x2 is not None
          and not _expr_uses_any(x2, between_uids)
          and _alpha_expr_key(v1, idx_a, facts, a_red_keys) == _alpha_expr_key(x2, idx_b, facts, b_red_keys)
        ):
          ma, mb = Var("ma", t), Var("mb", t)
          sa, sb = Var("sa", t), Var("sb", t)
          mnew = Var("mnew", t)
          comb_stmts: list[ir.Stmt] = [Assign(mnew, ops.prim(f1.op, (ma, mb), t))]
          da = ops.prim("sub", (ma, mnew), t) if is_max else ops.prim("sub", (mnew, ma), t)
          db = ops.prim("sub", (mb, mnew), t) if is_max else ops.prim("sub", (mnew, mb), t)
          scale_a = ops.prim("mul", (sa, ops.prim("exp", (da,), t)), t)
          scale_b = ops.prim("mul", (sb, ops.prim("exp", (db,), t)), t)
          snew = ops.prim("add", (scale_a, scale_b), t)
          laws = _analyze_combiner_cached(comb_stmts, [ma, sa], [mb, sb], [mnew, snew])
          certified = len(laws) == 1 and laws[0].associative and laws[0].kind == "rescaled_monoid"
          dlaws: tuple[CoupledGroupLaw, ...] = ()
          if not certified and not is_max:
            # Certify softmin via order-reversing isomorphism `neg: (min) -> (max)` + dual max-LSE law
            dma, dmb = Var("dma", t), Var("dmb", t)
            dsa, dsb = Var("dsa", t), Var("dsb", t)
            dmnew = Var("dmnew", t)
            dsnew = ops.prim(
              "add",
              (
                ops.prim("mul", (dsa, ops.prim("exp", (ops.prim("sub", (dma, dmnew), t),), t)), t),
                ops.prim("mul", (dsb, ops.prim("exp", (ops.prim("sub", (dmb, dmnew), t),), t)), t),
              ),
              t,
            )
            dlaws = _analyze_combiner_cached(
              [Assign(dmnew, ops.prim("max", (dma, dmb), t))], [dma, dsa], [dmb, dsb], [dmnew, dsnew]
            )
            certified = (
              len(dlaws) == 1
              and dlaws[0].associative
              and dlaws[0].kind == "rescaled_monoid"
              and _prove_neg_min_max_hom(t)
            )
          if certified:
            # Guard +/-inf extreme merges (e.g. (-inf, -inf) -> (-inf, 0.0)) so a masked
            # prefix or all-(-inf) parallel chunk never computes (-inf - -inf = NaN) and
            # poisons later finite merges, while still matching two-pass NaN on all-inf input.
            ext_c = Const(-math.inf if is_max else math.inf, t)
            neg_inf_c = Const(-math.inf, t)
            both_ext = Var("mext", Bool)
            g_comb_stmts: list[ir.Stmt] = [
              Assign(mnew, ops.prim(f1.op, (ma, mb), t)),
              Assign(both_ext, ops.cmp("eq", mnew, ext_c)),
            ]
            g_da = ops.select(both_ext, neg_inf_c, da)
            g_db = ops.select(both_ext, neg_inf_c, db)
            g_snew = ops.prim(
              "add",
              (
                ops.prim("mul", (sa, ops.prim("exp", (g_da,), t)), t),
                ops.prim("mul", (sb, ops.prim("exp", (g_db,), t)), t),
              ),
              t,
            )
            cert_laws = laws if (len(laws) == 1 and laws[0].associative) else dlaws
            _FOLD_LAW_CACHE[_combiner_struct_key(g_comb_stmts, [ma, sa], [mb, sb], [mnew, g_snew])] = cert_laws
            extra_body, w_val = _clone_weight(w_expr)
            s_raw = Var("lse_s_raw", t)
            carry = ir.Carry(s_raw, w_val, sa, sb, g_snew)
            op_tag = "online_lse" if (is_max and w_expr is None) else "structured"
            fused_fold = ir.Fold(
              result=f1.result,
              value=f1.value,
              a=ma,
              b=mb,
              combine=g_comb_stmts,
              combined=mnew,
              init=None,
              op=op_tag,
              empty=f1.empty,
              carries=[carry],
            )
            bad_ext = ops.prim(
              "or",
              (ops.prim("isinf", (f1.result,), Bool), ops.cmp("ne", f1.result, f1.result)),
              Bool,
            )
            nan_fix = Assign(
              f2.result,
              ops.select(bad_ext, Const(math.nan, t), s_raw),
            )
            return [
              IndexReduce(a.shape, a.index, [*a.body, *extra_body], [fused_fold], a.scope, a.home, a.parallel, a.loc),
              nan_fix,
            ]

  # --- Case 2: Rescaled Lp-norm: m = max(|x|) + s = sum([w *] (|x| / m) ** p) ---
  if between_pure_scalar and f1.op == "max" and f1.init is None:
    w_expr, core = _match_weighted_factor(v2_all, f1.result.uid)
    lp_hit = (
      _match_power_of_ratio(core, f1.result.uid)
      if _is_weight_overflow_safe(w_expr, fast_math) and not _expr_uses_any(w_expr, between_uids | b_red_uids)
      else None
    )
    if lp_hit is not None:
      y2, p_val, is_even = lp_hit
      assert isinstance(p_val, float)
      if (p_val < 1.0 and not fast_math) or _expr_uses_any(y2, between_uids):
        lp_hit = None
    if lp_hit is not None:
      y2, p_val, is_even = lp_hit
      assert isinstance(p_val, float)
      v1_matches = _alpha_expr_key(v1, idx_a, facts, a_red_keys) == _alpha_expr_key(y2, idx_b, facts, b_red_keys)
      if not v1_matches and is_even and isinstance(v1, ir.Prim) and v1.op == "abs" and len(v1.args) == 1:
        v1_matches = _alpha_expr_key(v1.args[0], idx_a, facts, a_red_keys) == _alpha_expr_key(
          y2, idx_b, facts, b_red_keys
        )
      if v1_matches and _is_provably_nonneg(v1, idx_a, facts):
        ma, mb = Var("ma", t), Var("mb", t)
        sa, sb = Var("sa", t), Var("sb", t)
        mnew = Var("mnew", t)
        is_zero = Var("mzero", Bool)
        safe_m = Var("msafe", t)
        zero_c = Const(0.0, t)
        one_c = Const(1.0, t)
        # Prove rational rescaled monoid associativity on integer p (or p=2 prototype for general positive p)
        proof_p = p_val if p_val in (1.0, 2.0, 3.0) else 2.0
        p_ma, p_mb = Var("pma", t), Var("pmb", t)
        p_sa, p_sb = Var("psa", t), Var("psb", t)
        p_mnew = Var("pmnew", t)
        p_ra = _pow_expr(ops.prim("div", (p_ma, p_mnew), t), proof_p, t)
        p_rb = _pow_expr(ops.prim("div", (p_mb, p_mnew), t), proof_p, t)
        p_snew = ops.prim("add", (ops.prim("mul", (p_sa, p_ra), t), ops.prim("mul", (p_sb, p_rb), t)), t)
        laws = _analyze_combiner_cached(
          [Assign(p_mnew, ops.prim("max", (p_ma, p_mb), t))], [p_ma, p_sa], [p_mb, p_sb], [p_mnew, p_snew]
        )
        if len(laws) == 1 and laws[0].associative:
          comb_stmts = [
            Assign(mnew, ops.prim("max", (ma, mb), t)),
            Assign(is_zero, ops.cmp("eq", mnew, zero_c)),
            Assign(safe_m, ops.select(is_zero, one_c, mnew)),
          ]
          ra = _pow_expr(ops.prim("div", (ma, safe_m), t), p_val, t)
          rb = _pow_expr(ops.prim("div", (mb, safe_m), t), p_val, t)
          # Note: when is_zero holds (ma == mb == 0), safe_m == 1 so ra == rb == 0,
          # keeping sa * 0.0 + sb * 0.0 so IEEE NaN (e.g. from inf * 0.0 or NaN * 0.0)
          # propagates cleanly across both scalar steps and parallel chunk merges.
          snew = ops.prim("add", (ops.prim("mul", (sa, ra), t), ops.prim("mul", (sb, rb), t)), t)
          _FOLD_LAW_CACHE[_combiner_struct_key(comb_stmts, [ma, sa], [mb, sb], [mnew, snew])] = laws
          extra_body, w_val = _clone_weight(w_expr)
          zero_elem = zero_c if w_expr is None else ops.prim("mul", (w_val, zero_c), t)
          elem_s = ops.select(ops.cmp("eq", f1.value, zero_c), zero_elem, w_val)
          s_raw = Var("lp_s_raw", t)
          carry = ir.Carry(s_raw, elem_s, sa, sb, snew)
          fused_fold = ir.Fold(
            result=f1.result,
            value=f1.value,
            a=ma,
            b=mb,
            combine=comb_stmts,
            combined=mnew,
            init=None,
            op="structured",
            empty=f1.empty,
            carries=[carry],
          )
          bad_m = ops.prim(
            "or",
            (
              ops.prim("or", (ops.cmp("eq", f1.result, zero_c), ops.prim("isinf", (f1.result,), Bool)), Bool),
              ops.cmp("ne", f1.result, f1.result),
            ),
            Bool,
          )
          nan_fix = Assign(f2.result, ops.select(bad_m, Const(math.nan, t), s_raw))
          return [
            IndexReduce(a.shape, a.index, [*a.body, *extra_body], [fused_fold], a.scope, a.home, a.parallel, a.loc),
            nan_fix,
          ]

  # --- Case 3: 2-pass variance / centered sum-of-squares -> single-pass Welford (count, mean, m2) ---
  # Gated on fast_math=True because Welford changes finite/infinite overflow semantics relative to
  # two-pass sum(x)/N (e.g. [1e308, 1e308] overflows sum to +inf in NumPy -> var=+inf, whereas
  # single-pass Welford yields finite mean=1e308 and var=0.0).
  if fast_math and f1.op == "add" and isinstance(f1.init, Const) and f1.init.value == 0.0:
    total_expr = ops.iprod(a.shape)
    x2 = _match_centered_sq(v2, f1.result.uid, total_expr, facts, b_all_locals, scalar_defs)
    if x2 is not None and _alpha_expr_key(v1, idx_a, facts) == _alpha_expr_key(x2, idx_b, facts):
      na, ma, m2a = Var("wna", t), Var("wma", t), Var("wm2a", t)
      nb, mb, m2b = Var("wnb", t), Var("wmb", t), Var("wm2b", t)
      nnew = Var("wnnew", t)
      delta = Var("wdelta", t)
      mnew = ops.prim("add", (ma, ops.prim("div", (ops.prim("mul", (delta, nb), t), nnew), t)), t)
      m2_term = ops.prim(
        "div",
        (ops.prim("mul", (ops.prim("mul", (delta, delta), t), ops.prim("mul", (na, nb), t)), t), nnew),
        t,
      )
      m2new = ops.prim("add", (ops.prim("add", (m2a, m2b), t), m2_term), t)
      comb_stmts = [
        Assign(nnew, ops.prim("add", (na, nb), t)),
        Assign(delta, ops.prim("sub", (mb, ma), t)),
      ]
      laws = _analyze_combiner_cached(comb_stmts, [na, ma, m2a], [nb, mb, m2b], [nnew, mnew, m2new])
      if len(laws) == 1 and laws[0].associative:
        n_res = Var("wf_n", t)
        m_res = Var("wf_mean", t)
        zero_c = Const(0.0, t)
        one_c = Const(1.0, t)
        # Use weighted mean ma * (na / nnew) + mb * (nb / nnew) so opposite-sign finite
        # operands (e.g. [1e308, -1e308]) never overflow mb - ma before scaling even under
        # -ffast-math, and non-finite means (+/-inf, NaN) combine cleanly without inf - inf.
        # Leaf m2 = x - x propagates NaN on NaN / +/-inf (even on singletons).
        m_weighted = ops.prim(
          "add",
          (
            ops.prim("mul", (ma, ops.prim("div", (na, nnew), t)), t),
            ops.prim("mul", (mb, ops.prim("div", (nb, nnew), t)), t),
          ),
          t,
        )
        _FOLD_LAW_CACHE[_combiner_struct_key(comb_stmts, [na, ma, m2a], [nb, mb, m2b], [nnew, m_weighted, m2new])] = (
          laws
        )
        wf_body = list(a.body)
        if isinstance(f1.value, Var):
          x_val: Expr = f1.value
        else:
          x_val = Var("wf_x", t)
          wf_body.append(Assign(x_val, f1.value))
        m2_leaf = ops.prim("sub", (x_val, x_val), t)
        wf_fold = ir.Fold(
          result=n_res,
          value=one_c,
          a=na,
          b=nb,
          combine=comb_stmts,
          combined=nnew,
          init=None,
          op="structured",
          carries=[
            ir.Carry(m_res, x_val, ma, mb, m_weighted),
            ir.Carry(f2.result, m2_leaf, m2a, m2b, m2new),
          ],
        )
        wf_red = IndexReduce(a.shape, a.index, wf_body, [wf_fold], a.scope, a.home, a.parallel, a.loc)
        return [
          ir.If(
            ops.cmp("gt", total_expr, ops.ZERO),
            [wf_red, Assign(f1.result, ops.prim("mul", (n_res, m_res), t))],
            [Assign(f1.result, zero_c), Assign(f2.result, zero_c)],
          )
        ]

  return None


def fuse_online_logsumexp(a: IndexReduce, b: IndexReduce, facts: IndexFacts) -> IndexReduce | None:
  """Fuse 2-pass rescaled reductions (online LSE, weighted LSE, softmin, rescaled Lp-norm)
  into a single-pass associative monoidal :class:`IndexReduce`."""
  res = fuse_two_pass_monoid(a, b, facts)
  if res is not None and len(res) == 1 and isinstance(res[0], IndexReduce):
    return res[0]
  return None


def contains_reduce(s: IndexMap) -> bool:
  """True if ``s`` wraps an ``IndexReduce`` (e.g. a matmul or row-reduction)."""
  return any(isinstance(t, IndexReduce) for t in ir.walk_stmts(s.body))


def _split_single_reduce_map(s: IndexMap) -> tuple[list[ir.Stmt], IndexReduce, list[ir.Stmt]] | None:
  """Return ``(pre, red, post)`` if ``s`` has a single top-level ``IndexReduce`` and no other nested loops."""
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  red_pos = [idx for idx, t in enumerate(body) if isinstance(t, IndexReduce)]
  if len(red_pos) != 1:
    return None
  pos = red_pos[0]
  pre, red, post = body[:pos], body[pos], body[pos + 1 :]
  assert isinstance(red, IndexReduce)
  if any(
    isinstance(t, (IndexMap, IndexReduce, ir.ForRange, ir.While))
    for t in (*ir.walk_stmts(pre), *ir.walk_stmts(post), *ir.walk_stmts(red.body))
  ):
    return None
  return pre, red, post


def _looks_like_contraction(m: IndexMap, red: IndexReduce) -> bool:
  """True if a 2D+ ``IndexMap(IndexReduce)`` has separable row/col loads (like matmul/allpairs/einsum)."""
  if len(m.shape) < 2 or len(red.shape) != 1:
    return False
  row_uid = m.index[-2].uid
  col_uid = m.index[-1].uid
  has_row_only = False
  has_col_only = False
  for s in ir.walk_stmts([*m.body]):
    for e in ir.stmt_exprs(s):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load):
          uids = {v.uid for v in ir.walk_expr(x.index) if isinstance(v, Var)}
          if row_uid in uids and col_uid not in uids:
            has_row_only = True
          elif col_uid in uids and row_uid not in uids:
            has_col_only = True
  return has_row_only and has_col_only


def fuse_reduce_maps(a: IndexMap, b: IndexMap, facts: IndexFacts, allocs: set[int] | BufferInfo) -> bool:
  """Sibling-fuse two independent non-contraction ``IndexMap(IndexReduce)`` statements
  over the same outer and inner shapes (e.g. LayerNorm backward ``d_bias`` + ``d_gain``
  or ``g_mean`` + ``gx_mean``)."""
  if a.ordered != b.ordered or a.parallel != b.parallel or not facts.same_shape(a.shape, b.shape):
    return False
  sa = _split_single_reduce_map(a)
  sb = _split_single_reduce_map(b)
  if sa is None or sb is None:
    return False
  a_pre, a_red, a_post = sa
  b_pre, b_red, b_post = sb
  # Leave 2D+ contractions (matmul/einsum/allpairs) untouched for tiling
  if _looks_like_contraction(a, a_red) or _looks_like_contraction(b, b_red):
    return False
  a_reads, a_writes = buffer_accesses(a.body)
  b_reads, b_writes = buffer_accesses(b.body)
  local_allocs = allocs.local_allocs if isinstance(allocs, BufferInfo) else allocs
  if buffers_may_alias(a_writes, b_reads | b_writes, allocs) or buffers_may_alias(b_writes, a_reads | a_writes, allocs):
    # Keep the write-through producer substitution for temporary arrays. When
    # caller-owned state changes, same-lane dependences preserve per-element
    # program order and need no global barrier between the traversals.
    if (a_writes | b_writes) <= local_allocs or not _lane_local_conflicts(a, b, facts, allocs):
      return False
  if any(isinstance(t, ir.Check) for t in ir.walk_stmts(b.body)) and any(u not in local_allocs for u in a_writes):
    return False
  if any(isinstance(t, (ir.Store, ir.IndexScatter)) for t in (*ir.walk_stmts(a_pre), *ir.walk_stmts(b_pre))):
    return False
  cloner = Cloner({v.uid: v for v in defined([b]).values()})
  cloner.m.update({v.uid: i for v, i in zip(b.index, a.index)})
  b_pre_c = [cloner.stmt(t) for t in b_pre]
  b_red_c = cloner.stmt(b_red)
  assert isinstance(b_red_c, IndexReduce)
  b_post_c = [cloner.stmt(t) for t in b_post]
  sub_facts = facts.fork()
  for t in (*a_pre, *b_pre_c):
    sub_facts.record_stmt(t)
  if not compatible(a_red, b_red_c, sub_facts):
    return False
  absorb(a_red, b_red_c)
  a.body[:] = a_pre + b_pre_c + [a_red] + a_post + b_post_c + [ir.ReleaseScope(a.scope)]
  a.scope.owned.extend(cloner.scope(b.scope).owned)
  return True


def _lane_accesses(m, facts):
  """Map reads/writes to a unit-stride row-major lane plus an invariant base."""
  if not m.parallel or m.ordered or m.scope.owned or not m.shape:
    return None
  local = facts.fork()
  linear = m.index[0]
  for idx, dim in zip(m.index[1:], m.shape[1:]):
    linear = ops.iadd(ops.imul(linear, dim), idx)
  lane = local.affine(linear)
  locals_ = set(defined(m.body)) | {i.uid for i in m.index}
  accesses = []
  for stmt in m.body:
    if isinstance(stmt, ir.ReleaseScope) and stmt.scope is m.scope:
      continue
    if not isinstance(stmt, (Assign, ir.Store)) or isinstance(stmt, Assign) and isinstance(stmt.var.type, ir.BufType):
      return None
    if isinstance(stmt, Assign):
      local.record_stmt(stmt)
    for expr in ir.stmt_exprs(stmt):
      for node in ir.walk_expr(expr):
        if isinstance(node, ir.RtCall) and not node.pure:
          return None
        if isinstance(node, ir.Load):
          accesses.append((node.buf.uid, False, local.affine(node.index).add(lane, -1)))
    if isinstance(stmt, ir.Store):
      accesses.append((stmt.buf.uid, True, local.affine(stmt.index).add(lane, -1)))
  return [
    (uid, write, base if all(f[0] == "v" and f[1] not in locals_ for mon, _ in base.terms for f in mon) else None)
    for uid, write, base in accesses
  ]


def _lane_local_conflicts(a, b, facts, allocs):
  left, right = _lane_accesses(a, facts), _lane_accesses(b, facts)
  if left is None or right is None:
    return False
  for u, write_u, base_u in left:
    for v, write_v, base_v in right:
      if (write_u or write_v) and buffers_may_alias({u}, {v}, allocs):
        if u != v or base_u is None or base_u != base_v:
          return False
  return True


def compatible_maps(
  a: IndexMap,
  b: IndexMap,
  defs: dict[int, Expr] | IndexFacts,
  allocs: set[int] | BufferInfo,
  *,
  a_acc: tuple[set[int], set[int]] | None = None,
  b_acc: tuple[set[int], set[int]] | None = None,
  shape_checked: bool = False,
) -> bool:
  """True if two ``IndexMap`` statements over the same shape are independent
  and safe to merge into one loop."""
  facts = defs if isinstance(defs, IndexFacts) else IndexFacts(defs)
  if not shape_checked:
    if a.ordered != b.ordered or a.parallel != b.parallel or not facts.same_iteration_shape(a.shape, b.shape):
      return False
    # Leave matmul-shaped maps untouched so tiling / interchange still recognise them
    if contains_reduce(a) or contains_reduce(b):
      return False
  a_reads, a_writes = buffer_accesses(a.body) if a_acc is None else a_acc
  b_reads, b_writes = buffer_accesses(b.body) if b_acc is None else b_acc
  local_allocs = allocs.local_allocs if isinstance(allocs, BufferInfo) else allocs
  if buffers_may_alias(a_writes, b_reads | b_writes, allocs) or buffers_may_alias(b_writes, a_reads | a_writes, allocs):
    # Keep the write-through producer substitution for temporary arrays. When
    # caller-owned state changes, same-lane dependences preserve per-element
    # program order and need no global barrier between the traversals.
    if (a_writes | b_writes) <= local_allocs or not _lane_local_conflicts(a, b, facts, allocs):
      return False
  # Preserve exact state on exception: do not hoist a check past a write to an input array
  if any(isinstance(t, ir.Check) for t in ir.walk_stmts(b.body)) and any(u not in local_allocs for u in a_writes):
    return False
  return True


def absorb_map(a: IndexMap, b: IndexMap) -> None:
  """Merge ``b``'s body into ``a`` over ``a.index``."""
  a_body = [t for t in a.body if not (isinstance(t, ir.ReleaseScope) and t.scope is a.scope)]
  b_body = [t for t in b.body if not (isinstance(t, ir.ReleaseScope) and t.scope is b.scope)]
  cloner = Cloner({v.uid: v for v in defined([b]).values()})
  cloner.m.update({v.uid: i for v, i in zip(b.index, a.index)})
  a.body[:] = a_body + [cloner.stmt(t) for t in b_body] + [ir.ReleaseScope(a.scope)]
  a.scope.owned.extend(cloner.scope(b.scope).owned)


def fuse_write_through_map(
  a: IndexMap,
  b: IndexMap,
  facts: IndexFacts,
  allocs: set[int] | BufferInfo,
  *,
  a_acc: tuple[set[int], set[int]] | None = None,
  b_acc: tuple[set[int], set[int]] | None = None,
  shape_checked: bool = False,
  allow_reduce_a: bool = False,
) -> bool:
  """Merge dependent same-shape ``IndexMap`` ``b`` into ``a`` when ``b`` reads
  local buffers written by ``a`` at the exact same index (e.g. Adam's
  ``mn, vn -> pn`` or saved forward activations).  Keeps ``a``'s stores
  (write-through) while passing the computed values directly in registers to ``b``."""
  if not shape_checked:
    if a.ordered != b.ordered or a.parallel != b.parallel or not facts.same_iteration_shape(a.shape, b.shape):
      return False
    if (not allow_reduce_a and contains_reduce(a)) or contains_reduce(b):
      return False
  a_reads, a_writes = buffer_accesses(a.body) if a_acc is None else a_acc
  b_reads, b_writes = buffer_accesses(b.body) if b_acc is None else b_acc
  # b must not overwrite anything a reads or writes
  if buffers_may_alias(b_writes, a_reads | a_writes, allocs):
    return False
  local_allocs = allocs.local_allocs if isinstance(allocs, BufferInfo) else allocs
  shared_uids = a_writes & b_reads
  if not shared_uids or not (shared_uids <= local_allocs):
    return False
  # Every buffer in a_writes that may alias b_reads must be in shared_uids (all local)
  if buffers_may_alias(a_writes - shared_uids, b_reads, allocs):
    return False
  if any(isinstance(t, ir.Check) for t in ir.walk_stmts(b.body)) and any(u not in local_allocs for u in a_writes):
    return False
  # Each shared buffer must have exactly one top-level Store in a.body (no nested writes)
  a_body = [t for t in a.body if not (isinstance(t, ir.ReleaseScope) and t.scope is a.scope)]
  store_pos: dict[int, int] = {}
  store_stmts: dict[int, ir.Store] = {}
  for idx, t in enumerate(a_body):
    if isinstance(t, ir.Store) and t.buf.uid in shared_uids:
      if t.buf.uid in store_pos:
        return False
      store_pos[t.buf.uid] = idx
      store_stmts[t.buf.uid] = t
    else:
      _, inner_w = buffer_accesses([t])
      if inner_w & shared_uids:
        return False
  if set(store_pos) != shared_uids:
    return False
  # Build facts for a.body and clone b.body onto a.index
  a_facts = facts.fork()
  for t in a_body:
    a_facts.record_stmt(t)
  b_body = [t for t in b.body if not (isinstance(t, ir.ReleaseScope) and t.scope is b.scope)]
  cloner = Cloner({v.uid: v for v in defined([b]).values()})
  cloner.m.update({v.uid: i for v, i in zip(b.index, a.index)})
  b_cloned = [cloner.stmt(t) for t in b_body]
  b_facts = a_facts.fork()
  for t in b_cloned:
    b_facts.record_stmt(t)
  # Replace every Load of each shared buffer in b_cloned with a fresh scalar Var holding a's stored value
  repl_vars: dict[int, Var] = {}
  cur_b = b_cloned
  for uid in sorted(shared_uids):
    st = store_stmts[uid]
    v = Var("wt", st.buf.type.elt)
    expected_key = a_facts.expr_key(st.index)
    n_reads = count_reads_in(cur_b, st.buf)
    rew = InlineBufferLoad({x.uid: x for x in defined(cur_b).values()}, st.buf, expected_key, v, b_facts)
    nxt_b = [rew.stmt(t) for t in cur_b]
    if not rew.ok or rew.replaced != n_reads:
      return False
    cur_b = nxt_b
    repl_vars[uid] = v
  # Commit: rewrite each shared Store(buf, idx, val) in a_body to Assign(v, val); Store(buf, idx, v)
  new_a: list[ir.Stmt] = []
  for t in a_body:
    if isinstance(t, ir.Store) and t.buf.uid in repl_vars:
      v = repl_vars[t.buf.uid]
      new_a.append(Assign(v, t.value))
      new_a.append(ir.Store(t.buf, t.index, v))
    else:
      new_a.append(t)
  a.body[:] = new_a + cur_b + [ir.ReleaseScope(a.scope)]
  a.scope.owned.extend(cloner.scope(b.scope).owned)
  return True


def _same_scatter_combiner(u1: ir.ScatterUpdate, u2: ir.ScatterUpdate) -> bool:
  """True when two associative, commutative updates use the exact same combiner."""
  if u1.op != u2.op or u1.op in ("assign", "fold_carry"):
    return False
  if not (u1.associative and u1.commutative and u2.associative and u2.commutative):
    return False
  if u1.op != "fold":
    return True
  f1, f2 = u1.fold, u2.fold
  if f1 is None or f2 is None or f1.carries or f2.carries:
    return False
  if (f1.init is None) != (f2.init is None):
    return False
  if f1.init is not None and not ir.same(f1.init, f2.init):
    return False
  # Alpha-equivalence check on scalar combiner body (a, b) -> combined
  cl = Cloner({f2.a.uid: f1.a, f2.b.uid: f1.b})
  if len(f1.combine) != len(f2.combine):
    return False
  for s1, s2 in zip(f1.combine, f2.combine, strict=True):
    if isinstance(s1, Assign) and isinstance(s2, Assign) and ir.same(s1.value, cl.expr(s2.value)):
      cl.m[s2.var.uid] = s1.var
    else:
      return False
  return ir.same(f1.combined, cl.expr(f2.combined))


def _fuse_keyed_updates(a: IndexScatter, b: IndexScatter, facts: IndexFacts, allocs) -> bool:
  """Merge compatible same-shape ``IndexScatter`` statements, sharing common
  prefix computations/checks and (when destination buffers overlap) sharing a
  single privatized/SMEM accumulation buffer for matching associative,
  commutative combiners."""
  if a.scope.owned or b.scope.owned or a.parallel != b.parallel or (a.where is None) != (b.where is None):
    return False
  if not facts.same_shape(a.shape, b.shape) or not facts.same_expr(a.dest_size, b.dest_size):
    return False
  ra, wa = buffer_accesses([a])
  rb, wb = buffer_accesses([b])
  local = allocs.local_allocs if isinstance(allocs, BufferInfo) else allocs
  if not (wa | wb) <= local:
    return False
  # Reads in a/b must not alias buffers written by the other (ignoring the
  # implicit read-modify-write of a scatter's own destination buffers).
  ra_pure = ra - wa
  rb_pure = rb - wb
  if buffers_may_alias(wa, rb_pure, allocs) or buffers_may_alias(wb, ra_pure, allocs):
    return False
  shared_dst = wa & wb
  if shared_dst:
    # Overlapping destination buffers require every update to each shared buffer
    # to be associative, commutative, and use the exact same combiner.
    for uid in shared_dst:
      ua = [u for u in a.updates if u.buf.uid == uid]
      ub = [u for u in b.updates if u.buf.uid == uid]
      if not ua or not ub:
        return False
      ref = ua[0]
      if not all(_same_scatter_combiner(ref, u) for u in (*ua, *ub)):
        return False
  # Distinct destination buffers written by a and b must not alias each other.
  if buffers_may_alias(wa - shared_dst, wb - shared_dst, allocs):
    return False
  if any(
    not isinstance(t, (ir.Check, Assign)) or not all(pure(e) for e in ir.stmt_exprs(t)) for t in (*a.body, *b.body)
  ):
    return False
  if not all(pure(u.value) and (u.target is None or pure(u.target)) for u in (*a.updates, *b.updates)):
    return False

  def _same_expr(ex: Expr, ey: Expr) -> bool:
    if ir.same(ex, ey):
      return True
    return facts.same_expr(ex, ey)

  cl = Cloner({y.uid: x for x, y in zip(a.index, b.index)})
  common = 0
  for x, y in zip(a.body, b.body):
    if isinstance(x, Assign) and isinstance(y, Assign) and _same_expr(x.value, cl.expr(y.value)):
      cl.m[y.var.uid] = x.var
    elif isinstance(x, ir.Check) and isinstance(y, ir.Check) and (x.err.exc, x.err.fmt) == (y.err.exc, y.err.fmt):
      if (
        not _same_expr(x.cond, cl.expr(y.cond))
        or len(x.args) != len(y.args)
        or not all(_same_expr(ex, cl.expr(ey)) for ex, ey in zip(x.args, y.args))
      ):
        return False
    else:
      break
    common += 1
  if (a.where is not None and not _same_expr(a.where, cl.expr(b.where))) or any(
    isinstance(t, ir.Check) for t in (*a.body[common:], *b.body[common:])
  ):
    return False
  b_target_c = cl.expr(b.target)
  same_target = _same_expr(a.target, b_target_c)
  # Only merge scatters with different targets when they actually share a
  # destination buffer (so they share one privatized/SMEM histogram); merging
  # disjoint destination buffers with different targets (such as attention dQ
  # and dK) gives no privatization savings and blocks contraction inversion.
  if not same_target and not shared_dst:
    return False
  # If targets differ and there are coupled fold_carry updates in b, keep separate
  # unless all updates in a and b are simple single-channel updates.
  if not same_target and any(u.op == "fold_carry" or (u.fold is not None and u.fold.carries) for u in b.updates):
    return False
  a.body.extend(cl.block(b.body[common:]))
  for u in b.updates:
    ut_c = b_target_c if u.target is None else cl.expr(u.target)
    u_tgt = None if _same_expr(a.target, ut_c) else ut_c
    a.updates.append(
      ir.ScatterUpdate(
        u.buf,
        cl.expr(u.value),
        u.op,
        None if u.fold is None else cl.fold(u.fold),
        u.associative,
        u.commutative,
        u_tgt,
      )
    )
  return True


def _scatter_siblings(block, k, s, facts, allocs, out):
  """Cross only pure scalar defs, shape checks, fresh destinations, and pure
  constant-fill maps initializing those fresh destinations (e.g. identity fills
  for ``mul``/``min``/``max`` scatter-reduces). On a shape error, reproduce
  earlier per-index checks before raising the later error."""
  step_facts = facts.fork()
  while k < len(block):
    j = k
    fresh_seen: set[int] = set()
    while j < len(block):
      st = block[j]
      if isinstance(st, ir.Alloc):
        if any(isinstance(x, (ir.Load, ir.RtCall)) for e in ir.stmt_exprs(st) for x in ir.walk_expr(e)):
          break
        fresh_seen.add(st.var.uid)
        j += 1
        continue
      if isinstance(st, ir.Check) or (
        isinstance(st, Assign) and not isinstance(st.var.type, ir.BufType) and pure(st.value)
      ):
        if any(isinstance(x, (ir.Load, ir.RtCall)) for e in ir.stmt_exprs(st) for x in ir.walk_expr(e)):
          break
        j += 1
        continue
      if isinstance(st, IndexMap) and not st.scope.owned:
        rm, wm = buffer_accesses([st])
        if (
          not rm
          and wm
          and wm <= fresh_seen
          and not any(isinstance(x, (ir.Load, ir.RtCall)) for e in ir.stmt_exprs(st) for x in ir.walk_expr(e))
          and all(isinstance(t, ir.ReleaseScope) or (isinstance(t, ir.Store) and pure(t.value)) for t in st.body)
        ):
          j += 1
          continue
      break
    if j == len(block) or not isinstance(block[j], IndexScatter):
      break
    nxt = block[j]
    fresh = {t.var.uid for t in block[k:j] if isinstance(t, ir.Alloc)}
    if fresh - {u.buf.uid for u in nxt.updates} or uses([s], fresh):
      break
    for t in block[k:j]:
      step_facts.record_stmt(t)
    # Keep only the prefix through the last bounds check for the cold error path.
    last = max((i + 1 for i, t in enumerate(s.body) if isinstance(t, ir.Check)), default=0)
    validation = s.body[:last]
    if not _fuse_keyed_updates(s, nxt, step_facts, allocs):
      break
    for t in block[k:j]:
      if validation and isinstance(t, ir.Check):
        cl = Cloner()
        indices = tuple(cl.var(v) for v in s.index)
        check_map = IndexMap(s.shape, indices, cl.block(validation), cl.scope(s.scope), parallel=False)
        out.append(ir.If(ops.lnot(t.cond), [check_map, t], []))
      else:
        out.append(t)
    k = j + 1
  return k


def fuse_block(
  block: list,
  defs: dict[int, Expr] | IndexFacts,
  allocs: set[int] | BufferInfo,
  max_bufs: int = 20,
  *,
  allow_two_pass: bool = True,
  fast_math: bool = False,
  allow_reduce_write_through: bool = False,
) -> list:
  """Walk ``block`` merging adjacent compatible reductions and maps."""
  facts = defs.fork() if isinstance(defs, IndexFacts) else IndexFacts(defs)
  for s in block:
    facts.record_stmt(s)
    subs = ir.sub_blocks(s)
    if subs:
      sub_facts = facts.fork()
      if isinstance(s, (IndexMap, IndexReduce)):
        sub_facts.activate_nonempty(s.shape)
      for b in subs:
        b[:] = fuse_block(
          b,
          sub_facts,
          allocs,
          max_bufs=max_bufs,
          allow_two_pass=allow_two_pass,
          fast_math=fast_math,
          allow_reduce_write_through=allow_reduce_write_through,
        )
  out: list = []
  walk_facts = defs.fork() if isinstance(defs, IndexFacts) else IndexFacts(defs)
  local_allocs = allocs.local_allocs if isinstance(allocs, BufferInfo) else allocs
  block_allocs = {st.var.uid for st in block if isinstance(st, ir.Alloc)}
  # Per-block immutable statement caches (invalidated for ``s`` whenever ``s`` mutates).
  uses_cache: dict[int, frozenset[int]] = {}
  defs_cache: dict[int, frozenset[int]] = {}
  map_acc_cache: dict[int, tuple[set[int], set[int]]] = {}
  map_red_cache: dict[int, bool] = {}
  check_pure_cache: dict[int, bool] = {}
  alloc_var_uids_cache: dict[int, tuple[int, ...]] = {}
  prod_expr_cache: dict[int, Expr] = {}
  shape_key_cache: dict[int, tuple[int, tuple[object, ...]]] = {}
  walk_epoch = 0

  def _cached_uses(st: ir.Stmt) -> frozenset[int]:
    sid = id(st)
    u = uses_cache.get(sid)
    if u is None:
      u = _stmt_used_uids(st)
      uses_cache[sid] = u
    return u

  def _cached_defs(st: ir.Stmt) -> frozenset[int]:
    sid = id(st)
    d = defs_cache.get(sid)
    if d is None:
      d = frozenset(defined([st]))
      defs_cache[sid] = d
    return d

  def _cached_map_acc(m: IndexMap) -> tuple[set[int], set[int]]:
    sid = id(m)
    acc = map_acc_cache.get(sid)
    if acc is None:
      acc = buffer_accesses(m.body)
      map_acc_cache[sid] = acc
    return acc

  def _cached_has_red(m: IndexMap) -> bool:
    sid = id(m)
    r = map_red_cache.get(sid)
    if r is None:
      r = contains_reduce(m)
      map_red_cache[sid] = r
    return r

  def _cached_check_pure(c: ir.Check) -> bool:
    sid = id(c)
    r = check_pure_cache.get(sid)
    if r is None:
      r = not any(isinstance(x, (ir.Load, ir.RtCall)) for e in ir.stmt_exprs(c) for x in ir.walk_expr(e))
      check_pure_cache[sid] = r
    return r

  def _cached_alloc_count_uids(a: ir.Alloc) -> tuple[int, ...]:
    sid = id(a)
    r = alloc_var_uids_cache.get(sid)
    if r is None:
      r = tuple(x.uid for x in ir.walk_expr(a.count) if isinstance(x, Var))
      alloc_var_uids_cache[sid] = r
    return r

  def _cached_prod_expr(m: IndexMap) -> Expr:
    sid = id(m)
    p = prod_expr_cache.get(sid)
    if p is None:
      p = ops.iprod(m.shape)
      prod_expr_cache[sid] = p
    return p

  def _cached_shape_keys(m: IndexMap, cur_facts: IndexFacts, cur_epoch: int) -> tuple[object, ...]:
    sid = id(m)
    entry = shape_key_cache.get(sid)
    if entry is not None and entry[0] == cur_epoch:
      return entry[1]
    keys = tuple(cur_facts.canon_key(d) for d in m.shape)
    shape_key_cache[sid] = (cur_epoch, keys)
    return keys

  def _invalidate_map(m: IndexMap) -> None:
    sid = id(m)
    uses_cache.pop(sid, None)
    defs_cache.pop(sid, None)
    map_acc_cache.pop(sid, None)
    map_red_cache.pop(sid, None)

  # Track variables defined more than once in this block so single-assignment
  # scalar Assigns never invalidate cached shape keys for other maps.
  seen_assigns: set[int] = set()
  redef_uids: set[int] = set()
  for st in block:
    if isinstance(st, Assign):
      u = st.var.uid
      if u in seen_assigns:
        redef_uids.add(u)
      else:
        seen_assigns.add(u)

  k = 0
  while k < len(block):
    s = block[k]
    k += 1
    if isinstance(s, ir.Check) or (isinstance(s, Assign) and s.var.uid in redef_uids):
      walk_epoch += 1
    walk_facts.record_stmt(s)
    if isinstance(s, IndexScatter):
      k = _scatter_siblings(block, k, s, walk_facts, allocs, out)
    if isinstance(s, IndexReduce):
      # ``s`` may sink past independent scalar definitions (hoisted before ``s``)
      # and step past pure scalar post-processing of its own results (sunk after ``s``)
      # to fuse with an independent sibling reduction or a 2-pass rescaled/semidirect monoid.
      sunk: list = []
      sunk_defs: set[int] = {v.uid for f in s.folds for v in (f.result, *(c.result for c in f.carries))}
      replaced_stmts: list[ir.Stmt] | None = None
      while True:
        hoist: list = []
        sink_more: list = []
        sink_more_defs = set(sunk_defs)
        step_facts = walk_facts.fork()
        j = k
        while j < len(block):
          t = block[j]
          if isinstance(t, ir.Comment):
            hoist.append(t)
          elif isinstance(t, Assign) and not isinstance(t.var.type, ir.BufType) and pure(t.value):
            if uses([t], sink_more_defs):
              sink_more.append(t)
              sink_more_defs.add(t.var.uid)
            else:
              step_facts.record_stmt(t)
              hoist.append(t)
          elif (
            isinstance(t, ir.Check)
            and not uses([t], sink_more_defs)
            and not has_effects(s.body)
            and not any(isinstance(x, (ir.Load, ir.RtCall)) for e in ir.stmt_exprs(t) for x in ir.walk_expr(e))
          ):
            step_facts.record_stmt(t)
            hoist.append(t)
          else:
            break
          j += 1
        nxt = block[j] if j < len(block) else None
        if isinstance(nxt, IndexReduce):
          if not uses([nxt], sink_more_defs) and compatible(s, nxt, step_facts):
            out.extend(hoist)
            walk_facts = step_facts
            sunk.extend(sink_more)
            sunk_defs = sink_more_defs | {v.uid for f in nxt.folds for v in (f.result, *(c.result for c in f.carries))}
            absorb(s, nxt)
            k = j + 1
            continue
          # General 2-pass-to-1-pass rescaled / semidirect monoid fusion
          # (online LSE, weighted LSE, softmin, rescaled Lp-norm, 2-pass variance -> Welford)
          if allow_two_pass:
            scalar_ctx = {
              st.var.uid: st.value
              for st in (*out, *hoist, *sink_more)
              if isinstance(st, Assign) and not isinstance(st.var.type, ir.BufType)
            }
            fused = fuse_two_pass_monoid(
              s, nxt, step_facts, between=sink_more, scalar_defs=scalar_ctx, fast_math=fast_math
            )
          else:
            fused = None
          if fused is not None:
            out.extend(hoist)
            walk_facts = step_facts
            sunk.extend(sink_more)
            k = j + 1
            if isinstance(fused[0], IndexReduce) and all(
              isinstance(st, Assign) and not isinstance(st.var.type, ir.BufType) for st in fused[1:]
            ):
              s = fused[0]
              sunk = [*fused[1:], *sunk]
              sunk_defs = (
                sunk_defs
                | {v.uid for f in s.folds for v in (f.result, *(c.result for c in f.carries))}
                | {st.var.uid for st in fused[1:] if isinstance(st, Assign)}
              )
              continue
            replaced_stmts = fused
            break
        break
      if replaced_stmts is not None:
        out.extend(replaced_stmts)
      else:
        out.append(s)
      out.extend(sunk)
      continue
    if isinstance(s, IndexMap):
      sunk = []
      while True:
        a_reads, a_writes = _cached_map_acc(s)
        map_outputs = set(_cached_defs(s)) | a_writes
        hoist = []
        sink_more = []
        step_facts = walk_facts.fork()
        step_changed = False
        j = k
        while j < len(block):
          t = block[j]
          if isinstance(t, ir.Comment):
            hoist.append(t)
          elif isinstance(t, ir.Incref):
            sink_more.append(t)
          elif isinstance(t, ir.Alloc) and _cached_uses(t).isdisjoint(map_outputs):
            hoist.append(t)
          elif (
            isinstance(t, ir.Check)
            and _cached_uses(t).isdisjoint(map_outputs)
            and (a_writes <= local_allocs)
            and not any(isinstance(x, (ir.Load, ir.RtCall)) for e in ir.stmt_exprs(t) for x in ir.walk_expr(e))
          ):
            step_facts.record_stmt(t)
            step_changed = True
            hoist.append(t)
          elif (
            isinstance(t, Assign)
            and not isinstance(t.var.type, ir.BufType)
            and pure(t.value)
            and _cached_uses(t).isdisjoint(map_outputs)
          ):
            step_facts.record_stmt(t)
            step_changed = True
            hoist.append(t)
          else:
            break
          j += 1
        nxt = block[j] if j < len(block) else None
        if isinstance(nxt, IndexMap):
          nxt_r, nxt_w = _cached_map_acc(nxt)
          if len(a_reads | a_writes | nxt_r | nxt_w) <= max_bufs:
            s_has_red = _cached_has_red(s)
            nxt_has_red = _cached_has_red(nxt)
            if (
              not s_has_red
              and not nxt_has_red
              and s.ordered == nxt.ordered
              and s.parallel == nxt.parallel
              and len(s.shape) == len(nxt.shape)
              and step_facts.same_iteration_shape(s.shape, nxt.shape)
            ):
              if compatible_maps(
                s, nxt, step_facts, allocs, a_acc=(a_reads, a_writes), b_acc=(nxt_r, nxt_w), shape_checked=True
              ):
                out.extend(hoist)
                walk_facts = step_facts
                if step_changed:
                  walk_epoch += 1
                sunk.extend(sink_more)
                absorb_map(s, nxt)
                _invalidate_map(s)
                k = j + 1
                continue
              if fuse_write_through_map(
                s, nxt, step_facts, allocs, a_acc=(a_reads, a_writes), b_acc=(nxt_r, nxt_w), shape_checked=True
              ):
                out.extend(hoist)
                walk_facts = step_facts
                if step_changed:
                  walk_epoch += 1
                sunk.extend(sink_more)
                _invalidate_map(s)
                k = j + 1
                continue
            if (
              allow_reduce_write_through
              and s_has_red
              and not nxt_has_red
              and nxt_w
              and nxt_w <= block_allocs
              and s.ordered == nxt.ordered
              and s.parallel == nxt.parallel
              and len(s.shape) == len(nxt.shape)
              and step_facts.same_iteration_shape(s.shape, nxt.shape)
            ):
              sr = _split_single_reduce_map(s)
              if (
                sr is not None
                and not _looks_like_contraction(s, sr[1])
                and fuse_write_through_map(
                  s,
                  nxt,
                  step_facts,
                  allocs,
                  a_acc=(a_reads, a_writes),
                  b_acc=(nxt_r, nxt_w),
                  shape_checked=True,
                  allow_reduce_a=True,
                )
              ):
                out.extend(hoist)
                walk_facts = step_facts
                if step_changed:
                  walk_epoch += 1
                sunk.extend(sink_more)
                _invalidate_map(s)
                k = j + 1
                continue
            if fuse_reduce_maps(s, nxt, step_facts, allocs):
              out.extend(hoist)
              walk_facts = step_facts
              if step_changed:
                walk_epoch += 1
              sunk.extend(sink_more)
              _invalidate_map(s)
              k = j + 1
              continue
        # Bounded lookahead: pull later independent same-shape maps (e.g. Adam's pn/mn/vn
        # or Q/K/V backward transposes separated by matmuls) into s while keeping buffers <= max_bufs.
        if not _cached_has_red(s) and not s.ordered:
          merged_ahead = False
          s_bufs = a_reads | a_writes
          if len(s_bufs) < max_bufs:
            def_defs: set[int] = set()
            def_reads: set[int] = set()
            def_writes: set[int] = set()
            hoist_assign_idx: dict[int, int] = {}
            alloc_idx_by_uid: dict[int, tuple[int, list[int]]] = {}
            hoist_checks: list[int] = []
            passed_effectful_map = False
            scan_facts = walk_facts.fork()
            scan_epoch = walk_epoch
            s_rank = len(s.shape)
            s_par = s.parallel
            s_shape_keys = _cached_shape_keys(s, scan_facts, scan_epoch)
            s_prod_key: object = None
            s_prod_epoch = -1
            limit = min(len(block), k + 2400)
            for m in range(k, limit):
              t = block[m]
              tt = type(t)
              if tt is ir.Comment:
                continue
              if tt is ir.Alloc:
                need_assigns = [hoist_assign_idx[u] for u in _cached_alloc_count_uids(t) if u in hoist_assign_idx]
                needed_uids = {block[idx].var.uid for idx in need_assigns} if need_assigns else ()
                t_u = _cached_uses(t)
                if not needed_uids:
                  ok_alloc = t_u.isdisjoint(def_defs) and t_u.isdisjoint(def_writes) and t_u.isdisjoint(map_outputs)
                else:
                  ok_alloc = t_u.isdisjoint((def_defs - needed_uids) | def_writes | map_outputs)
                if ok_alloc:
                  alloc_idx_by_uid[t.var.uid] = (m, need_assigns)
                def_defs.add(t.var.uid)
                continue
              if tt is Assign and not isinstance(t.var.type, ir.BufType) and pure(t.value):
                if t.var.type.kind in "iu":
                  if t.var.uid in redef_uids or t.var.uid in scan_facts.defs:
                    scan_epoch += 1
                    scan_facts.record_stmt(t)
                    s_shape_keys = _cached_shape_keys(s, scan_facts, scan_epoch)
                  else:
                    scan_facts.record_stmt(t)
                t_u = _cached_uses(t)
                if t_u.isdisjoint(def_defs) and t_u.isdisjoint(def_writes) and t_u.isdisjoint(map_outputs):
                  hoist_assign_idx[t.var.uid] = m
                def_defs.add(t.var.uid)
                continue
              if tt is ir.Incref:
                continue
              if (
                tt is ir.Check
                and not passed_effectful_map
                and (a_writes <= local_allocs)
                and _cached_check_pure(t)
                and _cached_uses(t).isdisjoint(def_defs)
                and _cached_uses(t).isdisjoint(def_writes)
                and _cached_uses(t).isdisjoint(map_outputs)
              ):
                prev_eqs = len(scan_facts.expr_eqs)
                prev_defs = len(scan_facts.defs)
                scan_facts.record_stmt(t)
                if len(scan_facts.expr_eqs) != prev_eqs or len(scan_facts.defs) != prev_defs:
                  scan_epoch += 1
                  s_shape_keys = _cached_shape_keys(s, scan_facts, scan_epoch)
                hoist_checks.append(m)
                continue
              if tt is IndexMap and not t.ordered:
                tr, tw = _cached_map_acc(t)
                if not _cached_has_red(t):
                  if t.parallel == s_par and len(t.shape) == s_rank and len(s_bufs | tr | tw) <= max_bufs:
                    # Fast O(1) cached canonical shape filter (compute iprod lazily only on 1-axis diff).
                    t_shape_keys = _cached_shape_keys(t, scan_facts, scan_epoch)
                    if t_shape_keys == s_shape_keys:
                      shape_ok = True
                    elif s_rank >= 2 and sum(x != y for x, y in zip(s_shape_keys, t_shape_keys)) == 1:
                      if s_prod_epoch != scan_epoch:
                        s_prod_key = scan_facts.canon_key(_cached_prod_expr(s))
                        s_prod_epoch = scan_epoch
                      shape_ok = scan_facts.canon_key(_cached_prod_expr(t)) == s_prod_key
                    else:
                      shape_ok = False
                    if shape_ok:
                      hoist_indices: set[int] = set(hoist_checks)
                      hoisted_uids: set[int] = set()
                      for u in tw:
                        if u in alloc_idx_by_uid:
                          a_idx, dep_assigns = alloc_idx_by_uid[u]
                          hoist_indices.add(a_idx)
                          hoisted_uids.add(u)
                          for da in dep_assigns:
                            hoist_indices.add(da)
                            hoisted_uids.add(block[da].var.uid)
                      rem_defs = def_defs - hoisted_uids
                      # Do not pull a single-consumer temp map (e.g. LayerNorm inv_std) across
                      # a reduction away from its sole consumer row-pipeline.
                      is_single_temp = (
                        passed_effectful_map
                        and isinstance(allocs, BufferInfo)
                        and len(tw) == 1
                        and allocs.readers.get(next(iter(tw)), 0) == 1
                        and next(iter(tw)) not in allocs.escapes
                      )
                      if (
                        not is_single_temp
                        and _cached_uses(t).isdisjoint(rem_defs)
                        and not buffers_may_alias(tr, def_writes, allocs)
                        and not buffers_may_alias(tw, def_reads | def_writes, allocs)
                      ):
                        is_compat = compatible_maps(
                          s, t, scan_facts, allocs, a_acc=(a_reads, a_writes), b_acc=(tr, tw), shape_checked=True
                        )
                        if is_compat or fuse_write_through_map(
                          s, t, scan_facts, allocs, a_acc=(a_reads, a_writes), b_acc=(tr, tw), shape_checked=True
                        ):
                          if is_compat:
                            absorb_map(s, t)
                          _invalidate_map(s)
                          if any(isinstance(block[idx], (Assign, ir.Check)) for idx in hoist_indices):
                            walk_epoch += 1
                          for idx in sorted(hoist_indices):
                            out.append(block[idx])
                          for idx in sorted({m, *hoist_indices}, reverse=True):
                            block.pop(idx)
                          merged_ahead = True
                          break
                else:
                  if any(isinstance(x, ir.Check) for x in ir.walk_stmts(t.body)) or not (tw <= local_allocs):
                    break
                  passed_effectful_map = True
                def_defs |= _cached_defs(t)
                def_reads |= tr
                def_writes |= tw
                continue
              break
          if merged_ahead:
            continue
        break
      out.append(s)
      out.extend(sunk)
      continue
    out.append(s)
  return out


# ---------------------------------------------------------------------------
# Disjoint-union horizontal batching of independent pure GPU maps (e.g. Adam)
# ---------------------------------------------------------------------------


def _flatten_contiguous_map(m: IndexMap, flat_var: Var, facts: IndexFacts) -> list[ir.Stmt] | None:
  """If ``m`` is a pure, loop-free, check-free ``IndexMap`` whose body only uses
  ``m.index`` through its row-major flat offset, return its body rewritten in
  terms of 1-D ``flat_var`` (zero integer divisions/modulos)."""
  if m.ordered or not m.parallel or m.scope.owned or not m.shape:
    return None
  body = [t for t in m.body if not (isinstance(t, ir.ReleaseScope) and t.scope is m.scope)]
  if not body:
    return None
  if any(
    isinstance(t, (ir.Check, ir.Alloc, ir.Release, ir.Incref, *ir.OPERATORS, ir.ForRange, ir.While))
    for t in ir.walk_stmts(body)
  ):
    return None
  if any(
    isinstance(node, ir.RtCall) and not node.pure
    for stmt in ir.walk_stmts(body)
    for expr in ir.stmt_exprs(stmt)
    for node in ir.walk_expr(expr)
  ):
    return None
  if len(m.shape) == 1:
    cl = Cloner({m.index[0].uid: flat_var})
    for v in defined(body).values():
      cl.var(v)
    return [cl.stmt(t) for t in body]

  # ND contiguous map: match ``base_offset + row_major(m.index, m.shape)`` and rewrite
  # to ``base_offset + flat_var`` (handling array view offsets like ``params_off + i * N + j``).
  rm: Expr = m.index[0]
  for iv, d in zip(m.index[1:], m.shape[1:]):
    rm = ops.iadd(ops.imul(rm, d), iv)
  m_facts = facts.fork()
  for t in body:
    m_facts.record_stmt(t)
  rm_aff = m_facts.affine(rm)
  idx_uids = {v.uid for v in m.index}
  local_int_uids = {
    t.var.uid
    for t in body
    if isinstance(t, Assign) and not isinstance(t.var.type, ir.BufType) and t.var.type.kind in "iu"
  }
  forbidden_uids = idx_uids | local_int_uids

  def _as_flat_plus_inv(e: Expr) -> Expr | None:
    if isinstance(e.type, ir.BufType) or e.type.kind not in "iu":
      return None
    diff = m_facts.affine(e).add(rm_aff, -1)
    # Every factor in diff must be loop-invariant (no m.index or local int vars)
    for mon, _ in diff.terms:
      for fac in mon:
        if fac[0] == "v" and fac[1] in forbidden_uids:
          return None
        if fac[0] == "o":
          return None
    base_e = m_facts._rebuild_expr(diff)
    if base_e is None:
      return None
    if isinstance(base_e, Const) and base_e.value == 0:
      res: Expr = flat_var
    else:
      res = ops.iadd(base_e, flat_var)
    return ir.Cast(res, e.type) if e.type is not res.type else res

  class _FlatRewriter(Cloner):
    def expr(self, e: Expr) -> Expr:
      if not isinstance(e.type, ir.BufType) and e.type.kind in "iu":
        if any(isinstance(x, Var) and x.uid in idx_uids for x in ir.walk_expr(e)):
          rep = _as_flat_plus_inv(e)
          if rep is not None:
            return rep
      if isinstance(e, ir.Prim):
        return ir.Prim(e.op, tuple(self.expr(a) for a in e.args), e.type)
      if isinstance(e, ir.Cast):
        return ir.Cast(self.expr(e.arg), e.type)
      if isinstance(e, ir.Load):
        return ir.Load(e.buf, self.expr(e.index))
      if isinstance(e, ir.RtCall):
        return ir.RtCall(e.name, tuple(self.expr(a) for a in e.args), e.type, e.pure)
      return super().expr(e)

  rew = _FlatRewriter({})
  for v in defined(body).values():
    rew.var(v)
  new_body: list[ir.Stmt] = []
  dropped_uids: set[int] = set()
  for t in body:
    if isinstance(t, Assign) and not isinstance(t.var.type, ir.BufType) and t.var.type.kind in "iu":
      rep = _as_flat_plus_inv(t.value)
      if rep is not None:
        rew.m[t.var.uid] = rep
        continue
      if any(isinstance(x, Var) and x.uid in idx_uids for x in ir.walk_expr(t.value)):
        dropped_uids.add(rew.var(t.var).uid)
        dropped_uids.add(t.var.uid)
        continue
    new_body.append(rew.stmt(t))
  if uses(new_body, idx_uids | dropped_uids):
    return None
  return new_body


def _shape_equality(check):
  return (
    isinstance(check, ir.Check)
    and isinstance(check.cond, ir.Prim)
    and check.cond.op == "eq"
    and all(isinstance(e, (Var, Const)) and e.type.kind in "iu" for e in check.cond.args)
  )


def _batch_maps_block(block: list, facts: IndexFacts, binfo: BufferInfo, max_maps: int = 8, max_bufs: int = 64) -> list:
  """Horizontally batch independent pure contiguous GPU ``IndexMap``s of
  arbitrary shapes into one flat disjoint-union ``IndexMap`` using a balanced
  binary dispatch tree on the flat thread index."""
  local_facts = facts.fork()
  for s in block:
    local_facts.record_stmt(s)
    sub_facts = local_facts.fork()
    for b in ir.sub_blocks(s):
      b[:] = _batch_maps_block(b, sub_facts, binfo, max_maps=max_maps, max_bufs=max_bufs)

  out: list = []
  walk_facts = facts.fork()
  k = 0
  while k < len(block):
    s = block[k]
    k += 1
    walk_facts.record_stmt(s)
    if not isinstance(s, IndexMap) or s.ordered or not s.parallel or s.scope.owned:
      out.append(s)
      continue
    probe_v = Var("tid", ops.I)
    if _flatten_contiguous_map(s, probe_v, walk_facts) is None:
      out.append(s)
      continue
    group_start = k - 1
    guarded = False
    s_reads, s_writes = buffer_accesses(s.body)
    group: list[IndexMap] = [s]
    group_bufs: set[int] = s_reads | s_writes
    group_writes: set[int] = set(s_writes)
    group_defs: set[int] = set(defined([s]))
    hoisted_stmts: list[ir.Stmt] = []
    sunk_stmts: list[ir.Stmt] = []

    while len(group) < max_maps and len(group_bufs) < max_bufs and k < len(block):
      # Step over hoistable statements (allocs, pure scalar assigns, comments, increfs, checks)
      j = k
      step_hoist: list[ir.Stmt] = []
      step_sink: list[ir.Stmt] = []
      step_facts = walk_facts.fork()
      blocked = group_defs | group_writes
      needs_guard = False
      while j < len(block):
        t = block[j]
        if isinstance(t, ir.Comment):
          step_hoist.append(t)
        elif isinstance(t, ir.Incref):
          step_sink.append(t)
        elif isinstance(t, ir.Alloc) and not uses([t], blocked):
          step_hoist.append(t)
        elif (
          isinstance(t, ir.Check)
          and not uses([t], blocked)
          and (group_writes <= binfo.local_allocs)
          and not any(isinstance(x, (ir.Load, ir.RtCall)) for e in ir.stmt_exprs(t) for x in ir.walk_expr(e))
        ):
          step_facts.record_stmt(t)
          step_hoist.append(t)
        elif _shape_equality(t) and not uses([t], blocked):
          # In the normal case equality guards are immutable shape comparisons.
          # A failed guard must still observe every earlier external mutation.
          needs_guard = True
          step_facts.record_stmt(t)
          step_hoist.append(t)
        elif (
          isinstance(t, Assign) and not isinstance(t.var.type, ir.BufType) and pure(t.value) and not uses([t], blocked)
        ):
          step_facts.record_stmt(t)
          step_hoist.append(t)
        else:
          break
        j += 1
      nxt = block[j] if j < len(block) else None
      if not isinstance(nxt, IndexMap) or nxt.ordered or not nxt.parallel or nxt.scope.owned:
        break
      nr, nw = buffer_accesses(nxt.body)
      if len(group_bufs | nr | nw) > max_bufs:
        break
      if buffers_may_alias(group_writes, nr | nw, binfo) or buffers_may_alias(nw, group_bufs, binfo):
        break
      if _flatten_contiguous_map(nxt, probe_v, step_facts) is None:
        break
      if guarded or needs_guard:
        if (
          sunk_stmts
          or step_sink
          or any(not isinstance(v, (ir.Check, ir.Comment)) for v in (*hoisted_stmts, *step_hoist))
        ):
          break
        if any(isinstance(v, ir.Check) and not _shape_equality(v) for v in (*hoisted_stmts, *step_hoist)):
          break
        guarded = True
      hoisted_stmts.extend(step_hoist)
      sunk_stmts.extend(step_sink)
      walk_facts = step_facts
      group.append(nxt)
      group_bufs |= nr | nw
      group_writes |= nw
      group_defs |= set(defined([nxt]))
      k = j + 1

    if len(group) == 1:
      out.append(s)
      continue

    # Emit hoisted allocations/scalars, prefix-sum offsets, and balanced binary dispatch map
    fast_start = len(out)
    if not guarded:
      out.extend(hoisted_stmts)
    offs: list[Var] = []
    cur_off: Expr = Const(0, ops.I)
    for gi, gm in enumerate(group):
      sz = ops.iprod(gm.shape)
      nv = Var(f"boff_{gi}", ops.I)
      cur_off = sz if gi == 0 else ops.iadd(cur_off, sz)
      out.append(Assign(nv, cur_off))
      offs.append(nv)
    total_v = offs[-1]
    tid = Var("btid", ops.I)

    def _emit_tree(lo: int, hi: int) -> list[ir.Stmt]:
      if lo + 1 == hi:
        loc_v = Var(f"bloc_{lo}", ops.I)
        loc_expr: Expr = tid if lo == 0 else ops.isub(tid, offs[lo - 1])
        flat_b = _flatten_contiguous_map(group[lo], loc_v, walk_facts)
        assert flat_b is not None
        return [Assign(loc_v, loc_expr), *flat_b]
      mid = (lo + hi) // 2
      cond = ops.cmp("lt", tid, offs[mid - 1])
      return [ir.If(cond, _emit_tree(lo, mid), _emit_tree(mid, hi))]

    b_scope = ir.Scope("loop")
    b_body = _emit_tree(0, len(group)) + [ir.ReleaseScope(b_scope)]
    out.append(IndexMap((total_v,), (tid,), b_body, b_scope, False, True, group[0].loc))
    if guarded:
      cond = Const(True, Bool)
      for check in hoisted_stmts:
        if isinstance(check, ir.Check):
          cond = ops.land(cond, check.cond)
      out[fast_start:] = [ir.If(cond, out[fast_start:], block[group_start:k])]
    out.extend(sunk_stmts)
  return out


def _fn_stmt_sig(fn: ir.Function) -> tuple[tuple[int, int], ...]:
  return tuple(
    (
      id(s),
      len(s.folds) if isinstance(s, IndexReduce) else (len(s.updates) if isinstance(s, IndexScatter) else 0),
    )
    for s in ir.walk_stmts(fn.body)
  )


def fuse_siblings(fn: ir.Function, options, ctx=None) -> None:
  """Sibling fusion of adjacent reductions and independent maps."""
  from .analysis_context import snapshot_block

  if not options.fusion:
    return
  target = getattr(options, "target", None)
  max_bufs = 96 if (target is not None and target.kind == "cuda") else 20
  scatters_before = sum(1 for s in ir.walk_stmts(fn.body) if isinstance(s, IndexScatter))
  snap = snapshot_block(fn.body) if ctx is not None else None
  binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
  facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
  fn.body[:] = fuse_block(
    fn.body, facts, binfo, max_bufs=max_bufs, fast_math=bool(getattr(options, "fast_math", False))
  )
  if ctx is not None and snap is not None:
    ctx.notify_block_diff(snap)
  scatters_after = sum(1 for s in ir.walk_stmts(fn.body) if isinstance(s, IndexScatter))
  if scatters_after < scatters_before:
    # Merging adjacent scatters can reduce a producer buffer's reader count to 1
    # (e.g. edge gradients read by both source and target scatters); fuse it now.
    fuse_vertical(fn, options, ctx=ctx)
  if target is not None and target.kind == "cuda":
    snap2 = snapshot_block(fn.body) if ctx is not None else None
    binfo2 = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    facts2 = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    fn.body[:] = _batch_maps_block(fn.body, facts2, binfo2, max_maps=12, max_bufs=96)
    if ctx is not None and snap2 is not None:
      ctx.notify_block_diff(snap2)


# ---------------------------------------------------------------------------
# Multi-stage row-pipeline fusion (LayerNorm fwd/bwd, RMSNorm, Softmax)
# ---------------------------------------------------------------------------


def _row_major_expr(index: tuple[Var, ...], shape: tuple[Expr, ...]) -> Expr:
  acc: Expr = index[0]
  for iv, d in zip(index[1:], shape[1:]):
    acc = ops.iadd(ops.imul(acc, d), iv)
  return acc


def _is_pure_row_stmt(t: ir.Stmt) -> bool:
  if isinstance(t, (Assign, ir.Comment)):
    return True
  if isinstance(t, ir.If):
    return all(isinstance(sub, (Assign, ir.If, ir.Comment, ir.ReleaseScope)) for sub in ir.walk_stmts([t]))
  return False


def _static_shape_prod(shape: tuple[Expr, ...]) -> int | None:
  p = 1
  for d in shape:
    if not isinstance(d, Const) or not isinstance(d.value, int):
      return None
    p *= d.value
  return p


def _cpu_row_pipeline_locality_ok(outer_shape: tuple[Expr, ...], k_shape: tuple[Expr, ...]) -> bool:
  """Keep CPU L1-row prologue fusion from serializing tiny-outer / huge-inner maps
  or blowing past L2 cache per core."""
  k_prod = _static_shape_prod(k_shape)
  if k_prod is not None and k_prod > 65536:
    return False
  o_prod = _static_shape_prod(outer_shape)
  if o_prod is not None and o_prod < 8 and (k_prod is None or k_prod > 4096):
    return False
  return True


def _match_row_pipeline(
  s: IndexMap, facts: IndexFacts, *, allow_serial: bool = False, allow_leading_map: bool = False
) -> tuple[tuple[Expr, ...], bool] | None:
  """If ``s`` is a non-contraction ``IndexMap(S)`` with 1+ sequential associative
  ``IndexReduce(K_shape)`` stages (1D or multi-axis, primitive or coupled ``Fold``+``Carry``)
  and an optional trailing ``IndexMap(K_shape)`` epilogue, return ``(K_shape, has_epilogue)``."""
  if not isinstance(s, IndexMap) or (not allow_serial and not s.parallel) or s.ordered or s.scope.owned:
    return None
  if getattr(s, "monoidal", None) is not None:
    return None
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  if not body:
    return None
  has_ep = False
  ep_shape: tuple[Expr, ...] | None = None
  if isinstance(body[-1], IndexMap):
    ep = body[-1]
    if ep.ordered or ep.scope.owned or not ep.shape:
      return None
    if any(isinstance(t, (IndexMap, IndexReduce, ir.Check, ir.ForRange, ir.While)) for t in ir.walk_stmts(ep.body)):
      return None
    has_ep = True
    ep_shape = ep.shape
    body = body[:-1]

  red_pos = [i for i, t in enumerate(body) if isinstance(t, IndexReduce)]
  if not red_pos:
    return None
  lfacts = facts.fork()
  for t in body:
    lfacts.record_stmt(t)
  k_shape: tuple[Expr, ...] | None = None
  prev = 0
  for idx_i, pos in enumerate(red_pos):
    red = body[pos]
    assert isinstance(red, IndexReduce)
    if red.scope.owned or red.where is not None or not red.shape or not red.folds:
      return None
    if not all(_fold_is_associative(f) for f in red.folds):
      return None
    if _looks_like_contraction(s, red):
      return None
    if k_shape is None:
      k_shape = red.shape
    elif not lfacts.same_shape(k_shape, red.shape):
      return None
    before = body[prev:pos] if idx_i == 0 else []
    nxt_p = red_pos[idx_i + 1] if idx_i + 1 < len(red_pos) else len(body)
    after = body[pos + 1 : nxt_p]
    prev = nxt_p
    for bt in before:
      if allow_leading_map and isinstance(bt, IndexMap):
        if (
          bt.ordered
          or bt.parallel
          or bt.scope.owned
          or not bt.shape
          or not lfacts.same_shape(bt.shape, k_shape)
          or any(
            isinstance(x, (IndexMap, IndexReduce, ir.Check, ir.ForRange, ir.While)) for x in ir.walk_stmts(bt.body)
          )
        ):
          return None
      else:
        if not _is_pure_row_stmt(bt) or any(isinstance(x, (ir.Store, ir.IndexScatter)) for x in ir.walk_stmts([bt])):
          return None
    if not all(_is_pure_row_stmt(t) for t in red.body):
      return None
    for at in after:
      if allow_leading_map and isinstance(at, IndexMap):
        if (
          at.ordered
          or at.parallel
          or at.scope.owned
          or not at.shape
          or not lfacts.same_shape(at.shape, k_shape)
          or any(
            isinstance(x, (IndexMap, IndexReduce, ir.Check, ir.ForRange, ir.While)) for x in ir.walk_stmts(at.body)
          )
        ):
          return None
      elif any(isinstance(t, (IndexMap, IndexReduce, ir.Check, ir.ForRange, ir.While)) for t in ir.walk_stmts([at])):
        return None
  assert k_shape is not None
  if has_ep and ep_shape is not None and not lfacts.same_shape(k_shape, ep_shape):
    return None
  return k_shape, has_ep


def _row_leading_map_bufs(
  s: IndexMap, k_shape: tuple[Expr, ...], facts: IndexFacts, local_allocs: set[int]
) -> dict[int, Var]:
  """Return ``{buf.uid: buf}`` for local buffers written row-locally by leading
  ``IndexMap(k_shape)`` prologues before the first ``IndexReduce`` in ``s.body``."""
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  leading: dict[int, Var] = {}
  other_writes: set[int] = set()
  seen_reduce = False
  for t in body:
    if isinstance(t, IndexReduce):
      seen_reduce = True
    if not seen_reduce and isinstance(t, IndexMap) and not t.ordered and not t.parallel and not t.scope.owned:
      if facts.same_shape(t.shape, k_shape):
        m_body = [st for st in t.body if not (isinstance(st, ir.ReleaseScope) and st.scope is t.scope)]
        m_stores = [st for st in m_body if isinstance(st, ir.Store)]
        if len(m_stores) == 1 and m_stores[0].atomic is None and m_stores[0].buf.uid in local_allocs:
          st = m_stores[0]
          m_facts = facts.fork()
          for sub in m_body:
            m_facts.record_stmt(sub)
          exp_idx = _row_major_expr((*s.index, *t.index), (*s.shape, *k_shape))
          if m_facts.same_expr(st.index, exp_idx):
            leading[st.buf.uid] = st.buf
            continue
    _, tw = buffer_accesses([t])
    other_writes |= tw
  for u in other_writes:
    leading.pop(u, None)
  return leading


def _row_local_stores(s: IndexMap, facts: IndexFacts, local_allocs: set[int]) -> dict[int, ir.Store] | None:
  """Return ``{buf.uid: store_stmt}`` for every top-level row-major local store in ``s.body``."""
  if not s.index:
    return None
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  lfacts = facts.fork()
  for t in body:
    lfacts.record_stmt(t)
  rm_key = lfacts.expr_key(_row_major_expr(s.index, s.shape))
  stores: dict[int, ir.Store] = {}
  bad: set[int] = set()
  for t in body:
    if isinstance(t, ir.Store) and t.atomic is None and t.buf.uid in local_allocs:
      if lfacts.expr_key(t.index) == rm_key and t.buf.uid not in stores and t.buf.uid not in bad:
        stores[t.buf.uid] = t
      else:
        stores.pop(t.buf.uid, None)
        bad.add(t.buf.uid)
    else:
      _, iw = buffer_accesses([t])
      for u in iw:
        stores.pop(u, None)
        bad.add(u)
  return stores


def _rewrite_row_loads_in_stmts(
  stmts: list[ir.Stmt],
  shared_stores: dict[int, ir.Store],
  expected_idx_key: object,
  facts: IndexFacts,
  *,
  overwritten_uids: set[int] = frozenset(),
) -> tuple[list[ir.Stmt], dict[int, Var], dict[int, int]] | None:
  """Replace every ``Load(buf, expected_idx)`` for ``buf`` in ``shared_stores``
  with a fresh scalar ``Var``.  Returns ``(new_stmts, scalar_vars, replaced_counts)``
  or ``None`` if any shared buffer is loaded at a non-matching index."""
  cur = stmts
  repl_vars: dict[int, Var] = {}
  repl_counts: dict[int, int] = {}
  for uid in sorted(shared_stores):
    st = shared_stores[uid]
    n_reads = count_reads_in(cur, st.buf)
    if n_reads == 0:
      continue
    v = Var("rp", st.buf.type.elt)
    c_facts = facts.fork()
    for t in cur:
      c_facts.record_stmt(t)
    rew = InlineBufferLoad(
      {x.uid: x for x in defined(cur).values()},
      st.buf,
      expected_idx_key,
      v,
      c_facts,
      allow_same_index_store=(uid in overwritten_uids),
    )
    nxt = rew.block(cur)
    if not rew.ok or rew.replaced != n_reads:
      return None
    cur = nxt
    repl_vars[uid] = v
    repl_counts[uid] = n_reads
  return cur, repl_vars, repl_counts


def _unroll_unit_reduces(block: list, *, in_nonunit_map: bool = False) -> bool:
  """Unroll trivial single-element ``IndexReduce`` statements (every dim == 1,
  no ``where``/``pre``/``empty``/``carries``) nested inside a non-unit
  ``IndexMap`` into plain scalar assignments so keepdims-1 adjoint reductions
  never block row-pipeline fusion, without demoting standalone/unit GPU maps
  to the host."""
  changed = False
  for st in block:
    child_nonunit = in_nonunit_map or (
      isinstance(st, IndexMap) and not (st.shape and all(isinstance(d, Const) and d.value <= 1 for d in st.shape))
    )
    for sub in ir.sub_blocks(st):
      if _unroll_unit_reduces(sub, in_nonunit_map=child_nonunit):
        changed = True
  if not in_nonunit_map:
    return changed
  out: list = []
  for st in block:
    if (
      isinstance(st, IndexReduce)
      and st.shape
      and all(isinstance(d, Const) and d.value == 1 for d in st.shape)
      and st.where is None
      and not st.pre
      and not st.scope.owned
      and st.folds
      and all(f.empty is None and not f.carries and not f.combine for f in st.folds)
    ):
      subst: dict[int, Expr] = {idx.uid: Const(0, idx.type) for idx in st.index}
      cl = Cloner(subst)
      for v in defined(st.body).values():
        cl.var(v)
      for bs in st.body:
        if isinstance(bs, ir.ReleaseScope) and bs.scope is st.scope:
          continue
        out.append(cl.stmt(bs))
      for f in st.folds:
        val_c = cl.expr(f.value)
        if f.init is None or (
          (f.op == "add" and isinstance(f.init, Const) and f.init.value == 0)
          or (f.op == "mul" and isinstance(f.init, Const) and f.init.value == 1)
        ):
          out.append(Assign(f.result, val_c))
        else:
          comb_c = Cloner({f.a.uid: f.init, f.b.uid: val_c}).expr(f.combined)
          out.append(Assign(f.result, comb_c))
      changed = True
    else:
      out.append(st)
  if changed:
    block[:] = out
  return changed


def _commit_row_stores(
  body: list[ir.Stmt],
  repl_vars: dict[int, Var],
  repl_counts: dict[int, int],
  binfo: BufferInfo,
  gone: set[int],
  overwritten_uids: set[int] = frozenset(),
) -> list[ir.Stmt]:
  """Rewrite each shared ``Store(buf, idx, val)`` in ``body`` into
  ``Assign(v, val)`` plus a write-through ``Store`` only if external readers remain
  and the buffer is not unconditionally overwritten by the fused consumer."""
  out: list[ir.Stmt] = []
  for t in body:
    if isinstance(t, ir.Store) and t.buf.uid in repl_vars:
      uid = t.buf.uid
      v = repl_vars[uid]
      out.append(Assign(v, t.value))
      if uid in overwritten_uids:
        continue
      remaining = binfo.readers.get(uid, 0) - repl_counts.get(uid, 0)
      if remaining > 0 or uid in binfo.escapes:
        out.append(ir.Store(t.buf, t.index, v))
      elif binfo.store_counts.get(uid, 0) == 1:
        gone.add(uid)
    elif isinstance(t, ir.Store) and t.buf.uid in overwritten_uids:
      continue
    else:
      out.append(t)
  return out


def _match_epilogue_row_pipeline(
  s: IndexMap,
  facts: IndexFacts,
  binfo: BufferInfo,
) -> tuple[tuple[Expr, ...], Expr | None, list[ir.Stmt], list[ir.Stmt], Var, tuple[Var, ...], Expr, IndexMap] | None:
  """Match a row-pipeline ``IndexMap(S)`` (optionally wrapped in ``If(K > 0)``)
  whose trailing epilogue ``IndexMap(K)`` writes a single local non-escaping
  row-major buffer ``tmp_buf`` of shape ``(*S, *K)`` (e.g. softmax's
  ``e = exp(x - max(x))``).

  Returns ``(k_shape, guard_cond, stage_stmts, ep_pre, tmp_buf, ep_index, ep_val, ep_map)``."""
  if not isinstance(s, IndexMap) or s.ordered or s.scope.owned:
    return None
  if getattr(s, "monoidal", None) is not None or not s.index:
    return None
  raw_body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  if not raw_body:
    return None
  guard_cond: Expr | None = None
  if len(raw_body) == 1 and isinstance(raw_body[0], ir.If) and not raw_body[0].orelse:
    guard_cond = raw_body[0].cond
    body = [t for t in raw_body[0].then if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  else:
    body = raw_body
  if len(body) < 2 or not isinstance(body[-1], IndexMap):
    return None
  ep = body[-1]
  if ep.ordered or ep.scope.owned or not ep.shape or not ep.index:
    return None
  if any(isinstance(t, (IndexMap, IndexReduce, ir.Check, ir.ForRange, ir.While)) for t in ir.walk_stmts(ep.body)):
    return None
  stage_stmts = body[:-1]
  red_pos = [i for i, t in enumerate(stage_stmts) if isinstance(t, IndexReduce)]
  if not red_pos:
    return None
  lfacts = facts.fork()
  for t in stage_stmts:
    lfacts.record_stmt(t)
  k_shape = ep.shape
  if guard_cond is not None:
    if not (
      isinstance(guard_cond, ir.Prim)
      and guard_cond.op == "gt"
      and len(guard_cond.args) == 2
      and isinstance(guard_cond.args[1], Const)
      and guard_cond.args[1].value == 0
      and lfacts.same_expr(guard_cond.args[0], ops.iprod(k_shape))
    ):
      return None
  prev = 0
  for idx_i, pos in enumerate(red_pos):
    red = stage_stmts[pos]
    assert isinstance(red, IndexReduce)
    if red.scope.owned or red.where is not None or not red.shape or not red.folds:
      return None
    if not all(_fold_is_associative(f) for f in red.folds):
      return None
    if _looks_like_contraction(s, red):
      return None
    if not lfacts.same_shape(k_shape, red.shape):
      return None
    before = stage_stmts[prev:pos] if idx_i == 0 else []
    nxt_p = red_pos[idx_i + 1] if idx_i + 1 < len(red_pos) else len(stage_stmts)
    after = stage_stmts[pos + 1 : nxt_p]
    prev = nxt_p
    if not all(_is_pure_row_stmt(t) for t in (*before, *red.body)):
      return None
    if any(isinstance(t, (IndexMap, IndexReduce, ir.Check, ir.ForRange, ir.While)) for t in ir.walk_stmts(after)):
      return None
    if any(isinstance(t, (ir.Store, ir.IndexScatter)) for t in ir.walk_stmts(before)):
      return None
  # Validate epilogue writes a single local non-escaping row-major buffer tmp_buf
  ep_body = [t for t in ep.body if not (isinstance(t, ir.ReleaseScope) and t.scope is ep.scope)]
  ep_stores = [t for t in ep_body if isinstance(t, ir.Store)]
  if len(ep_stores) != 1 or not isinstance(ep_body[-1], ir.Store):
    return None
  ep_pre = ep_body[:-1]
  if not all(isinstance(t, (Assign, ir.Comment)) for t in ep_pre):
    return None
  st = ep_stores[0]
  if (
    st.atomic is not None
    or st.buf.uid not in binfo.local_allocs
    or st.buf.uid in binfo.escapes
    or binfo.store_counts.get(st.buf.uid, 0) != 1
  ):
    return None
  ep_facts = lfacts.fork()
  for t in ep_pre:
    ep_facts.record_stmt(t)
  expected_idx = _row_major_expr((*s.index, *ep.index), (*s.shape, *k_shape))
  if not ep_facts.same_expr(st.index, expected_idx):
    return None
  return k_shape, guard_cond, stage_stmts, ep_pre, st.buf, ep.index, st.value, ep


def _all_inner_loads_match(
  stmts: list[ir.Stmt],
  outer_index: tuple[Var, ...],
  outer_shape: tuple[Expr, ...],
  k_shape: tuple[Expr, ...],
  target_buf: Var,
  facts: IndexFacts,
) -> bool:
  """Return True if every ``Load(target_buf, idx)`` in ``stmts`` lives inside an
  ``IndexReduce(k_shape)`` or ``IndexMap(k_shape)`` at exact row-major
  ``(*outer_index, *inner_index)``."""
  for t in stmts:
    if isinstance(t, (IndexReduce, IndexMap)):
      if not facts.same_shape(t.shape, k_shape):
        if count_reads_in([t], target_buf) > 0:
          return False
        continue
      sub_facts = facts.fork()
      for sub_t in t.body:
        sub_facts.record_stmt(sub_t)
      exp_idx = _row_major_expr((*outer_index, *t.index), (*outer_shape, *k_shape))
      for sub_t in ir.walk_stmts(t.body):
        for e in ir.stmt_exprs(sub_t):
          for x in ir.walk_expr(e):
            if isinstance(x, ir.Load) and x.buf.uid == target_buf.uid:
              if not sub_facts.same_expr(x.index, exp_idx):
                return False
      if isinstance(t, IndexReduce):
        for fld in t.folds:
          for e in (fld.value, *(c.value for c in fld.carries)):
            for x in ir.walk_expr(e):
              if isinstance(x, ir.Load) and x.buf.uid == target_buf.uid:
                if not sub_facts.same_expr(x.index, exp_idx):
                  return False
    else:
      if count_reads_in([t], target_buf) > 0:
        return False
  return True


def _inline_epilogue_into_row_pipeline(
  nxt_stmts: list[ir.Stmt],
  outer_index: tuple[Var, ...],
  outer_shape: tuple[Expr, ...],
  k_shape: tuple[Expr, ...],
  tmp_buf: Var,
  ep_pre: list[ir.Stmt],
  ep_index: tuple[Var, ...],
  ep_val: Expr,
  facts: IndexFacts,
) -> list[ir.Stmt] | None:
  """Replace every ``Load(tmp_buf, row_major(*outer_index, *inner_index))``
  inside each ``IndexReduce(k_shape)`` and trailing ``IndexMap(k_shape)`` of
  ``nxt_stmts`` with the cloned epilogue computation ``ep_pre + [Assign(v, ep_val)]``."""
  out: list[ir.Stmt] = []
  for t in nxt_stmts:
    n_reads = count_reads_in([t], tmp_buf)
    if n_reads == 0:
      out.append(t)
      continue
    if not isinstance(t, (IndexReduce, IndexMap)) or not facts.same_shape(t.shape, k_shape):
      return None
    sub_facts = facts.fork()
    for sub_t in t.body:
      sub_facts.record_stmt(sub_t)
    exp_key = sub_facts.expr_key(_row_major_expr((*outer_index, *t.index), (*outer_shape, *k_shape)))
    pv = Var("rpe", tmp_buf.type.elt)
    rew = InlineBufferLoad({x.uid: x for x in defined([t]).values()}, tmp_buf, exp_key, pv, sub_facts)
    if isinstance(t, IndexReduce):
      new_body = rew.block(t.body)
      new_folds = [rew.fold(f) for f in t.folds]
      if not rew.ok or rew.replaced != n_reads:
        return None
      cl = Cloner({u.uid: v for u, v in zip(ep_index, t.index)})
      for v in defined(ep_pre).values():
        cl.var(v)
      inlined = [cl.stmt(st) for st in ep_pre] + [Assign(pv, cl.expr(ep_val))]
      t.body[:] = inlined + new_body
      t.folds[:] = new_folds
      out.append(t)
    else:
      inner_body = [st for st in t.body if not (isinstance(st, ir.ReleaseScope) and st.scope is t.scope)]
      new_body = rew.block(inner_body)
      if not rew.ok or rew.replaced != n_reads:
        return None
      cl = Cloner({u.uid: v for u, v in zip(ep_index, t.index)})
      for v in defined(ep_pre).values():
        cl.var(v)
      inlined = [cl.stmt(st) for st in ep_pre] + [Assign(pv, cl.expr(ep_val))]
      t.body[:] = inlined + new_body + [ir.ReleaseScope(t.scope)]
      out.append(t)
  return out


def _row_pipeline_block(
  block: list, binfo: BufferInfo, facts: IndexFacts, gone: set[int], *, is_gpu: bool = False
) -> tuple[list, bool]:
  """Fuse sequential row reductions + trailing row epilogues + single-consumer
  row prologues into single multi-stage row-pipeline ``IndexMap``s."""
  changed = False
  local_facts = facts.fork()
  for s in block:
    local_facts.record_stmt(s)
    sub_facts = local_facts.fork()
    if isinstance(s, (IndexMap, IndexReduce)):
      sub_facts.activate_nonempty(s.shape)
    for b in ir.sub_blocks(s):
      b[:], inner = _row_pipeline_block(b, binfo, sub_facts, gone, is_gpu=is_gpu)
      changed |= inner

  out: list = []
  walk_facts = facts.fork()
  k = 0
  while k < len(block):
    s = block[k]
    k += 1
    walk_facts.record_stmt(s)
    if not isinstance(s, IndexMap):
      out.append(s)
      continue

    rp_s = _match_row_pipeline(s, walk_facts, allow_leading_map=not is_gpu)
    if rp_s is not None:
      k_shape, has_ep = rp_s
      k_rank = len(k_shape)
      if not has_ep:
        # Step over hoistable statements to inspect the immediately following operator
        s_reads, s_writes = buffer_accesses(s.body)
        s_defs = set(defined([s]))
        hoist: list = []
        step_facts = walk_facts.fork()
        j = k
        while j < len(block):
          t = block[j]
          if isinstance(t, ir.Comment):
            hoist.append(t)
          elif isinstance(t, ir.Alloc) and not uses([t], s_defs | s_writes):
            hoist.append(t)
          elif (
            isinstance(t, Assign)
            and not isinstance(t.var.type, ir.BufType)
            and pure(t.value)
            and not uses([t], s_defs | s_writes)
          ):
            step_facts.record_stmt(t)
            hoist.append(t)
          elif (
            isinstance(t, ir.Check)
            and (s_writes <= binfo.local_allocs)
            and not uses([t], s_defs | s_writes)
            and not any(isinstance(x, (ir.Load, ir.RtCall)) for e in ir.stmt_exprs(t) for x in ir.walk_expr(e))
          ):
            step_facts.record_stmt(t)
            hoist.append(t)
          else:
            break
          j += 1
        nxt = block[j] if j < len(block) else None
        if isinstance(nxt, IndexMap) and not nxt.ordered and nxt.parallel and not nxt.scope.owned:
          stores_s = _row_local_stores(s, step_facts, binfo.local_allocs) or {}
          lead_s = _row_leading_map_bufs(s, k_shape, step_facts, binfo.local_allocs) if not is_gpu else {}
          stores_nxt = (
            _row_local_stores(nxt, step_facts, binfo.local_allocs) or {}
            if step_facts.same_shape(s.shape, nxt.shape)
            else {}
          )
          nxt_r, nxt_w = buffer_accesses(nxt.body)
          shared_uids = set(stores_s) & nxt_r
          lead_shared = set(lead_s) & nxt_r
          overlap_w = (nxt_w & set(stores_s)) & set(stores_nxt)
          if (
            shared_uids
            and not buffers_may_alias(nxt_w - overlap_w, s_reads | s_writes, binfo)
            and not buffers_may_alias(s_writes - shared_uids - lead_shared - overlap_w, nxt_r, binfo)
            and not any(isinstance(t, ir.Check) for t in ir.walk_stmts(nxt.body))
          ):
            # Rule B: Row-Pipeline(S; K...) + Row-Pipeline(S; K...) -> Multi-stage Row-Pipeline(S; K...)
            rp_nxt = _match_row_pipeline(nxt, step_facts, allow_leading_map=not is_gpu)
            if (
              rp_nxt is not None
              and step_facts.same_shape(s.shape, nxt.shape)
              and step_facts.same_shape(k_shape, rp_nxt[0])
            ):
              nxt_body = [t for t in nxt.body if not (isinstance(t, ir.ReleaseScope) and t.scope is nxt.scope)]
              if all(
                _all_inner_loads_match(nxt_body, nxt.index, nxt.shape, k_shape, lead_s[u], step_facts)
                for u in lead_shared
              ):
                cl = Cloner({v.uid: u for v, u in zip(nxt.index, s.index)}, home=s.scope)
                for v in defined(nxt_body).values():
                  cl.var(v)
                nxt_cloned = [cl.stmt(t) for t in nxt_body]
                rm_key = step_facts.expr_key(_row_major_expr(s.index, s.shape))
                rew_res = _rewrite_row_loads_in_stmts(
                  nxt_cloned, {u: stores_s[u] for u in shared_uids}, rm_key, step_facts, overwritten_uids=overlap_w
                )
                if rew_res is not None:
                  nxt_rew, repl_vars, repl_counts = rew_res
                  s_body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
                  new_s_body = _commit_row_stores(
                    s_body, repl_vars, repl_counts, binfo, gone, overwritten_uids=overlap_w
                  )
                  s.body[:] = new_s_body + nxt_rew + [ir.ReleaseScope(s.scope)]
                  out.extend(hoist)
                  walk_facts = step_facts
                  out.append(s)
                  k = j + 1
                  changed = True
                  continue

            # Rule B2: Row-Pipeline(S; K...) + Pure Map(S) -> fuse scalar row post-processing into Row-Pipeline
            if (
              not lead_shared
              and not contains_reduce(nxt)
              and step_facts.same_shape(s.shape, nxt.shape)
              and not any(
                isinstance(t, (IndexMap, IndexReduce, ir.Check, ir.ForRange, ir.While)) for t in ir.walk_stmts(nxt.body)
              )
            ):
              nxt_body = [t for t in nxt.body if not (isinstance(t, ir.ReleaseScope) and t.scope is nxt.scope)]
              cl = Cloner({v.uid: u for v, u in zip(nxt.index, s.index)}, home=s.scope)
              for v in defined(nxt_body).values():
                cl.var(v)
              nxt_cloned = [cl.stmt(t) for t in nxt_body]
              rm_key = step_facts.expr_key(_row_major_expr(s.index, s.shape))
              rew_res = _rewrite_row_loads_in_stmts(
                nxt_cloned, {u: stores_s[u] for u in shared_uids}, rm_key, step_facts, overwritten_uids=overlap_w
              )
              if rew_res is not None:
                nxt_rew, repl_vars, repl_counts = rew_res
                # Only fuse a trailing pure Map(S) when it eliminates or overwrites at
                # least one intermediate row buffer (preserving escaping recurrence-state
                # steps followed by a history copy for chunkwise_scan).
                eliminates_buf = any(
                  u in overlap_w or (u not in binfo.escapes and binfo.readers.get(u, 0) <= repl_counts.get(u, 0))
                  for u in repl_vars
                )
                if eliminates_buf:
                  s_body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
                  new_s_body = _commit_row_stores(
                    s_body, repl_vars, repl_counts, binfo, gone, overwritten_uids=overlap_w
                  )
                  s.body[:] = new_s_body + nxt_rew + [ir.ReleaseScope(s.scope)]
                  out.extend(hoist)
                  walk_facts = step_facts
                  out.append(s)
                  k = j + 1
                  changed = True
                  continue

            # Rule C: Row-Pipeline(S; K...) + Pure Map(*S, *K...) -> Row-Pipeline(S; K...) with trailing epilogue
            if (
              not overlap_w
              and not contains_reduce(nxt)
              and len(nxt.shape) == len(s.shape) + k_rank
              and step_facts.same_shape(nxt.shape[: len(s.shape)], s.shape)
              and step_facts.same_shape(nxt.shape[len(s.shape) :], k_shape)
              and not any(
                isinstance(t, (IndexMap, IndexReduce, ir.Check, ir.ForRange, ir.While)) for t in ir.walk_stmts(nxt.body)
              )
            ):
              nxt_body = [t for t in nxt.body if not (isinstance(t, ir.ReleaseScope) and t.scope is nxt.scope)]
              lead_ok = True
              if lead_shared:
                n_facts = step_facts.fork()
                for st in nxt_body:
                  n_facts.record_stmt(st)
                exp_nxt_idx = _row_major_expr(nxt.index, nxt.shape)
                for st in ir.walk_stmts(nxt_body):
                  for e in ir.stmt_exprs(st):
                    for x in ir.walk_expr(e):
                      if (
                        isinstance(x, ir.Load)
                        and x.buf.uid in lead_shared
                        and not n_facts.same_expr(x.index, exp_nxt_idx)
                      ):
                        lead_ok = False
              if lead_ok:
                ep_vars = tuple(Var(v.name, v.type) for v in nxt.index[len(s.shape) :])
                subst: dict[int, Expr] = {v.uid: u for v, u in zip(nxt.index[: len(s.shape)], s.index)}
                for v, ev in zip(nxt.index[len(s.shape) :], ep_vars):
                  subst[v.uid] = ev
                cl = Cloner(subst)
                for v in defined(nxt_body).values():
                  cl.var(v)
                ep_cloned = [cl.stmt(t) for t in nxt_body]
                rm_key = step_facts.expr_key(_row_major_expr(s.index, s.shape))
                rew_res = _rewrite_row_loads_in_stmts(
                  ep_cloned, {u: stores_s[u] for u in shared_uids}, rm_key, step_facts
                )
                if rew_res is not None:
                  ep_rew, repl_vars, repl_counts = rew_res
                  s_body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
                  new_s_body = _commit_row_stores(s_body, repl_vars, repl_counts, binfo, gone)
                  ep_scope = ir.Scope("loop")
                  ep_map = IndexMap(
                    k_shape, ep_vars, ep_rew + [ir.ReleaseScope(ep_scope)], ep_scope, False, False, nxt.loc
                  )
                  s.body[:] = new_s_body + [ep_map, ir.ReleaseScope(s.scope)]
                  out.extend(hoist)
                  walk_facts = step_facts
                  out.append(s)
                  k = j + 1
                  changed = True
                  continue

      # Rule C-sib (CPU L1 sibling fusion): Row-Pipeline(S; K...) + independent Pure Map(*S, *K...)
      # sharing input buffers (e.g. returned residual r = x + a after inlined LayerNorm(x + a)).
      if not is_gpu and _cpu_row_pipeline_locality_ok(s.shape, k_shape):
        s_reads, s_writes = buffer_accesses(s.body)
        s_defs = set(defined([s]))
        hoist = []
        step_facts = walk_facts.fork()
        j = k
        while j < len(block):
          t = block[j]
          if isinstance(t, ir.Comment):
            hoist.append(t)
          elif isinstance(t, ir.Alloc) and not uses([t], s_defs | s_writes):
            hoist.append(t)
          elif (
            isinstance(t, Assign)
            and not isinstance(t.var.type, ir.BufType)
            and pure(t.value)
            and not uses([t], s_defs | s_writes)
          ):
            step_facts.record_stmt(t)
            hoist.append(t)
          elif (
            isinstance(t, ir.Check)
            and (s_writes <= binfo.local_allocs)
            and not uses([t], s_defs | s_writes)
            and not any(isinstance(x, (ir.Load, ir.RtCall)) for e in ir.stmt_exprs(t) for x in ir.walk_expr(e))
          ):
            step_facts.record_stmt(t)
            hoist.append(t)
          else:
            break
          j += 1
        nxt = block[j] if j < len(block) else None
        if (
          isinstance(nxt, IndexMap)
          and not nxt.ordered
          and nxt.parallel
          and not nxt.scope.owned
          and not contains_reduce(nxt)
          and len(nxt.shape) == len(s.shape) + k_rank
          and step_facts.same_shape(nxt.shape[: len(s.shape)], s.shape)
          and step_facts.same_shape(nxt.shape[len(s.shape) :], k_shape)
          and not any(
            isinstance(t, (IndexMap, IndexReduce, ir.Check, ir.ForRange, ir.While)) for t in ir.walk_stmts(nxt.body)
          )
        ):
          nxt_r, nxt_w = buffer_accesses(nxt.body)
          if (
            (s_reads & nxt_r)
            and not buffers_may_alias(nxt_w, s_reads | s_writes, binfo)
            and not buffers_may_alias(s_writes, nxt_r, binfo)
          ):
            nxt_body = [t for t in nxt.body if not (isinstance(t, ir.ReleaseScope) and t.scope is nxt.scope)]
            ep_vars = tuple(Var(v.name, v.type) for v in nxt.index[len(s.shape) :])
            subst_sib: dict[int, Expr] = {v.uid: u for v, u in zip(nxt.index[: len(s.shape)], s.index)}
            for v, ev in zip(nxt.index[len(s.shape) :], ep_vars):
              subst_sib[v.uid] = ev
            ep_scope = ir.Scope("loop")
            cl = Cloner(subst_sib, home=ep_scope)
            for v in defined(nxt_body).values():
              cl.var(v)
            ep_cloned = [cl.stmt(t) for t in nxt_body]
            s_body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
            ep_map = IndexMap(
              k_shape, ep_vars, ep_cloned + [ir.ReleaseScope(ep_scope)], ep_scope, False, False, nxt.loc
            )
            s.body[:] = s_body + [ep_map, ir.ReleaseScope(s.scope)]
            out.extend(hoist)
            walk_facts = step_facts
            out.append(s)
            k = j + 1
            changed = True
            continue

    # Rule E: Epilogue Row-Pipeline(S; K...) writing dead (*S, *K...) buffer -> Consumer Row-Pipeline(S; K...)
    # (e.g. 2D softmax: [max + exp(x-m)->e] + [sum(e) + e/s->out] -> single row loop eliminating 256 MiB e!)
    ep_s = _match_epilogue_row_pipeline(s, walk_facts, binfo)
    if ep_s is not None:
      ek_shape, guard_cond, stage_stmts, ep_pre, tmp_buf, ep_idx, ep_val, s_ep = ep_s
      total_r = binfo.readers.get(tmp_buf.uid, 0)
      if total_r >= 1:
        s_reads, s_writes = buffer_accesses(s.body)
        s_defs = set(defined([s]))
        hoist = []
        step_facts = walk_facts.fork()
        j = k
        while j < len(block):
          t = block[j]
          if isinstance(t, ir.Comment):
            hoist.append(t)
          elif isinstance(t, ir.Alloc) and not uses([t], s_defs | s_writes):
            hoist.append(t)
          elif (
            isinstance(t, Assign)
            and not isinstance(t.var.type, ir.BufType)
            and pure(t.value)
            and not uses([t], s_defs | s_writes)
          ):
            step_facts.record_stmt(t)
            hoist.append(t)
          elif (
            isinstance(t, ir.Check)
            and (s_writes <= binfo.local_allocs)
            and not uses([t], s_defs | s_writes)
            and not any(isinstance(x, (ir.Load, ir.RtCall)) for e in ir.stmt_exprs(t) for x in ir.walk_expr(e))
          ):
            step_facts.record_stmt(t)
            hoist.append(t)
          else:
            break
          j += 1
        nxt = block[j] if j < len(block) else None
        if (
          isinstance(nxt, IndexMap)
          and not nxt.ordered
          and nxt.parallel == s.parallel
          and not nxt.scope.owned
          and count_reads_in([nxt], tmp_buf) == total_r
          and step_facts.same_shape(s.shape, nxt.shape)
        ):
          rp_nxt = _match_row_pipeline(nxt, step_facts, allow_serial=not nxt.parallel)
          nxt_r, nxt_w = buffer_accesses(nxt.body)
          if (
            rp_nxt is not None
            and step_facts.same_shape(ek_shape, rp_nxt[0])
            and not buffers_may_alias(nxt_w, s_reads | (s_writes - {tmp_buf.uid}), binfo)
            and not buffers_may_alias(s_writes - {tmp_buf.uid}, nxt_r, binfo)
            and not any(isinstance(t, ir.Check) for t in ir.walk_stmts(nxt.body))
          ):
            nxt_body = [t for t in nxt.body if not (isinstance(t, ir.ReleaseScope) and t.scope is nxt.scope)]
            nxt_has_ep = rp_nxt[1]
            nxt_non_ep = nxt_body[:-1] if nxt_has_ep else nxt_body
            guard_proven = guard_cond is None or any(
              isinstance(st, ir.Check)
              and isinstance(st.cond, ir.Prim)
              and st.cond.op == "gt"
              and len(st.cond.args) == 2
              and isinstance(st.cond.args[1], Const)
              and st.cond.args[1].value == 0
              and step_facts.same_expr(st.cond.args[0], guard_cond.args[0])
              for st in (*out, *hoist)
            )
            nxt_only_ep_writes = not any(isinstance(t, (ir.Store, ir.IndexScatter)) for t in ir.walk_stmts(nxt_non_ep))
            if guard_proven or nxt_only_ep_writes:
              if _all_inner_loads_match(nxt_body, nxt.index, nxt.shape, ek_shape, tmp_buf, step_facts):
                # Mode 1 (CPU fast path): reuse nxt's local same-dtype/same-shape output buffer in-place
                # so expensive ops like exp(x - m) are computed once per element with L1/L2 row locality!
                out_reuse_buf: Var | None = None
                if not is_gpu and nxt_has_ep:
                  nxt_ep = nxt_body[-1]
                  assert isinstance(nxt_ep, IndexMap)
                  nep_body = [
                    t for t in nxt_ep.body if not (isinstance(t, ir.ReleaseScope) and t.scope is nxt_ep.scope)
                  ]
                  nep_stores = [t for t in nep_body if isinstance(t, ir.Store)]
                  if len(nep_stores) == 1 and nep_stores[0].atomic is None:
                    ost = nep_stores[0]
                    obuf = ost.buf
                    nep_facts = step_facts.fork()
                    for t in nep_body:
                      nep_facts.record_stmt(t)
                    exp_out_idx = _row_major_expr((*nxt.index, *nxt_ep.index), (*nxt.shape, *ek_shape))
                    if (
                      obuf.uid in binfo.local_allocs
                      and obuf.type.elt is tmp_buf.type.elt
                      and binfo.store_counts.get(obuf.uid, 0) == 1
                      and obuf.uid not in (s_reads | s_writes | nxt_r)
                      and nep_facts.same_expr(ost.index, exp_out_idx)
                    ):
                      out_reuse_buf = obuf

                fused_inner: list[ir.Stmt] | None = None
                if out_reuse_buf is not None:
                  cl_ep = Cloner({tmp_buf.uid: out_reuse_buf} | {v.uid: v for v in defined([s_ep]).values()})
                  rewritten_ep = cl_ep.stmt(s_ep)
                  cl_nxt = Cloner(
                    {v.uid: u for v, u in zip(nxt.index, s.index)} | {tmp_buf.uid: out_reuse_buf},
                    home=s.scope,
                  )
                  for v in defined(nxt_body).values():
                    cl_nxt.var(v)
                  nxt_cloned = [cl_nxt.stmt(t) for t in nxt_body]
                  fused_inner = [*stage_stmts, rewritten_ep, *nxt_cloned]
                else:
                  # Mode 2 (GPU WarpRowReducePlan & general path): inline epilogue expr into nxt
                  cl_nxt = Cloner({v.uid: u for v, u in zip(nxt.index, s.index)}, home=s.scope)
                  for v in defined(nxt_body).values():
                    cl_nxt.var(v)
                  nxt_cloned = [cl_nxt.stmt(t) for t in nxt_body]
                  inlined_nxt = _inline_epilogue_into_row_pipeline(
                    nxt_cloned, s.index, s.shape, ek_shape, tmp_buf, ep_pre, ep_idx, ep_val, step_facts
                  )
                  if inlined_nxt is not None:
                    fused_inner = [*stage_stmts, *inlined_nxt]

                if fused_inner is not None:
                  if guard_cond is not None and not guard_proven:
                    s.body[:] = [ir.If(guard_cond, fused_inner, []), ir.ReleaseScope(s.scope)]
                  else:
                    s.body[:] = [*fused_inner, ir.ReleaseScope(s.scope)]
                  gone.add(tmp_buf.uid)
                  out.extend(hoist)
                  walk_facts = step_facts
                  out.append(s)
                  k = j + 1
                  changed = True
                  continue

    # Case 2: Pure single-output Map -> downstream Row-Pipeline (Rule A: (S)->(S;K...), Rule D: (*S,*K...)->(S;K...))
    m_s = match_single_output_map(s, walk_facts, binfo.local_allocs, binfo.store_counts)
    if (
      m_s is not None
      and not contains_reduce(s)
      and not any(isinstance(t, (ir.Check, *ir.OPERATORS, ir.ForRange, ir.While)) for t in ir.walk_stmts(m_s[0]))
    ):
      prefix, s_buf, store_index, _, s_val = m_s
      total_r = binfo.readers.get(s_buf.uid, 0)
      can_drop_buf = s_buf.uid not in binfo.escapes
      if (can_drop_buf or not is_gpu) and total_r >= 1 and _is_row_major_store(store_index, s, walk_facts):
        s_reads, s_writes = buffer_accesses([s])
        s_defs = set(defined([s]))
        scan_facts = walk_facts.fork()
        scan_defs: set[int] = set()
        scan_reads: set[int] = set()
        scan_writes: set[int] = set()
        limit = min(len(block), k + 64)
        fused_into_rp = False
        for m in range(k, limit):
          t = block[m]
          c_reads = count_reads_in([t], s_buf)
          if c_reads > 0:
            t_reads, t_writes = buffer_accesses([t])
            if (
              isinstance(t, IndexMap)
              and not uses([s], scan_defs)
              and not binfo.may_alias(s_reads, scan_writes)
              and not binfo.may_alias(s_reads, t_writes)
              and not binfo.may_alias(s_writes, scan_reads | scan_writes)
            ):
              rp_t = _match_row_pipeline(t, scan_facts, allow_leading_map=not is_gpu)
              if rp_t is not None:
                tk_shape, _ = rp_t
                # Rule A: Pure row map (S) -> Row-Pipeline (S; K...) (e.g. inv_std -> LN bwd)
                if can_drop_buf and c_reads == total_r and scan_facts.same_shape(s.shape, t.shape):
                  t_body = [st for st in t.body if not (isinstance(st, ir.ReleaseScope) and st.scope is t.scope)]
                  rm_key = scan_facts.expr_key(_row_major_expr(t.index, t.shape))
                  pv = Var("rpre", s_buf.type.elt)
                  rew = InlineBufferLoad({x.uid: x for x in defined(t_body).values()}, s_buf, rm_key, pv, scan_facts)
                  new_t_body = rew.block(t_body)
                  if rew.ok and rew.replaced == total_r:
                    cl = Cloner({u.uid: v for u, v in zip(s.index, t.index)})
                    for v in defined(prefix).values():
                      cl.var(v)
                    inlined_pre = [cl.stmt(st) for st in prefix] + [Assign(pv, cl.expr(s_val))]
                    t.body[:] = inlined_pre + new_t_body + [ir.ReleaseScope(t.scope)]
                    gone.add(s_buf.uid)
                    changed = True
                    fused_into_rp = True
                # Rule D: Cheap arithmetic (*S, *K...) map -> Row-Pipeline (S; K...)
                elif (
                  can_drop_buf
                  and c_reads == total_r
                  and len(s.shape) == len(t.shape) + len(tk_shape)
                  and scan_facts.same_shape(s.shape[: len(t.shape)], t.shape)
                  and scan_facts.same_shape(s.shape[len(t.shape) :], tk_shape)
                  and op_cost(prefix) + expr_cost(s_val) <= 32
                  and not any(
                    isinstance(x, ir.Prim) and x.op in _EXPENSIVE_PRIMS
                    for st in (*prefix, Assign(s_buf, s_val))
                    for e in ir.stmt_exprs(st)
                    for x in ir.walk_expr(e)
                  )
                ):
                  t_facts = scan_facts.fork()
                  t_facts.activate_nonempty(t.shape)
                  for v, d in zip(t.index, t.shape):
                    t_facts.bind_index(v, d)
                  t_body = [st for st in t.body if not (isinstance(st, ir.ReleaseScope) and st.scope is t.scope)]
                  aff = AffineInlineBufferLoad(
                    s, prefix, s_val, s_buf, t_facts, {x.uid: x for x in defined(t_body).values()}
                  )
                  new_t_body = aff.block(t_body)
                  if aff.ok and aff.replaced == total_r:
                    t.body[:] = new_t_body + [ir.ReleaseScope(t.scope)]
                    gone.add(s_buf.uid)
                    changed = True
                    fused_into_rp = True
                # Rule D-wt (CPU L1-row write-through prologue): when s_buf has external readers,
                # escapes, or contains expensive ops (sqrt/div/exp/tanh), compute row i of s_buf
                # inside t's parallel row loop right before t reduces/consumes row i out of L1.
                if (
                  not fused_into_rp
                  and not is_gpu
                  and s.parallel
                  and t.parallel
                  and s_buf.uid not in t_writes
                  and not binfo.may_alias(s_writes, t_writes)
                  and not any(isinstance(st, ir.Check) for st in ir.walk_stmts(t.body))
                  and _cpu_row_pipeline_locality_ok(t.shape, tk_shape)
                ):
                  tk_rank = len(tk_shape)
                  exact_outer = (
                    len(s.shape) == len(t.shape) + tk_rank
                    and scan_facts.same_shape(s.shape[: len(t.shape)], t.shape)
                    and scan_facts.same_shape(s.shape[len(t.shape) :], tk_shape)
                  )
                  flat_outer = (
                    not exact_outer
                    and len(s.shape) == 1 + tk_rank
                    and scan_facts.same_expr(s.shape[0], ops.iprod(t.shape))
                    and scan_facts.same_shape(s.shape[1:], tk_shape)
                  )
                  if exact_outer or flat_outer:
                    t_body = [st for st in t.body if not (isinstance(st, ir.ReleaseScope) and st.scope is t.scope)]
                    if _all_inner_loads_match(t_body, t.index, t.shape, tk_shape, s_buf, scan_facts):
                      pre_vars = tuple(Var(v.name, v.type) for v in s.index[-tk_rank:])
                      if exact_outer:
                        subst: dict[int, Expr] = {v.uid: u for v, u in zip(s.index[: len(t.shape)], t.index)}
                      else:
                        subst = {s.index[0].uid: _row_major_expr(t.index, t.shape)}
                      for v, pv in zip(s.index[-tk_rank:], pre_vars):
                        subst[v.uid] = pv
                      pre_scope = ir.Scope("loop")
                      cl = Cloner(subst, home=pre_scope)
                      for v in defined(prefix).values():
                        cl.var(v)
                      pre_body = [cl.stmt(st) for st in prefix]
                      pre_body.append(ir.Store(s_buf, cl.expr(store_index), cl.expr(s_val)))
                      pre_body.append(ir.ReleaseScope(pre_scope))
                      pre_map = IndexMap(tk_shape, pre_vars, pre_body, pre_scope, False, False, s.loc)
                      t.body[:] = [pre_map, *t_body, ir.ReleaseScope(t.scope)]
                      changed = True
                      fused_into_rp = True
            break
          if isinstance(t, ir.ReleaseScope) or (isinstance(t, ir.Release) and t.var.uid in s_reads):
            break
          if uses([t], s_defs | s_writes) or uses([s], set(defined([t]))):
            break
          tr, tw = buffer_accesses([t])
          if binfo.may_alias(s_reads, tw) or binfo.may_alias(s_writes, tr | tw):
            break
          scan_defs |= set(defined([t]))
          scan_reads |= tr
          scan_writes |= tw
          scan_facts.record_stmt(t)
        if fused_into_rp:
          continue

    out.append(s)
  return out, changed


def _row_major_flat(coords: tuple[Expr, ...], shape: tuple[Expr, ...]) -> Expr:
  if not coords:
    return ops.ZERO
  acc: Expr = coords[0]
  for c, d in zip(coords[1:], shape[1:]):
    acc = ops.iadd(ops.imul(acc, d), c)
  return acc


def _replace_buf_loads(e: Expr, buf_uid: int, replacement: Var) -> Expr:
  if isinstance(e, ir.Load):
    if e.buf.uid == buf_uid:
      return replacement
    return ir.Load(e.buf, _replace_buf_loads(e.index, buf_uid, replacement))
  if isinstance(e, ir.Prim):
    return ir.Prim(e.op, tuple(_replace_buf_loads(a, buf_uid, replacement) for a in e.args), e.type)
  if isinstance(e, ir.Cast):
    return ir.Cast(_replace_buf_loads(e.arg, buf_uid, replacement), e.type)
  return e


def _count_buf_loads(stmts: list[ir.Stmt], buf_uid: int) -> int:
  n = 0
  for s in ir.walk_stmts(stmts):
    for e in ir.stmt_exprs(s):
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Load) and x.buf.uid == buf_uid:
          n += 1
  return n


def _try_fuse_small_axis_reduction_pair(
  prod: IndexMap,
  cons: IndexMap,
  binfo: BufferInfo,
  facts: IndexFacts,
  owner: ir.Scope,
  hoist: list[ir.Stmt] = (),
) -> tuple[IndexMap, int] | None:
  """Fuse ``prod: IndexMap(*outer, N)`` writing ``pbuf`` into ``cons: IndexMap(*outer, D)``
  containing ``IndexReduce(N)`` when ``D`` is a small static constant (``1 <= D <= 8``) and
  every load of ``pbuf`` in ``cons`` is ``d``-invariant (at ``(*outer, j)``).

  Scalarizing ``d in 0..D-1`` into ``D`` parallel folds inside one ``IndexReduce(N)`` evaluates
  ``prod`` exactly once per ``(*outer, j)`` with zero redundant FLOPs and eliminates the
  ``O(*outer * N)`` intermediate buffer ``pbuf`` (e.g. N-body ``nbody_numpy`` & ``nbody_comp``)."""
  if prod.ordered or prod.scope.owned or len(prod.shape) < 2:
    return None
  if cons.ordered or cons.scope.owned or len(cons.shape) != len(prod.shape):
    return None
  if not facts.same_shape(cons.shape[:-1], prod.shape[:-1]):
    return None

  # Inside cons (which only executes when every outer dim > 0), any hoisted
  # Check(or(eq(outer_dim, 0), inner)) guarantees `inner` holds!
  inner_facts = facts.fork()
  outer_dims = cons.shape[:-1]
  for hs in hoist:
    if isinstance(hs, ir.Check) and isinstance(hs.cond, ir.Prim) and hs.cond.op == "or" and len(hs.cond.args) == 2:
      lhs, rhs = hs.cond.args
      for guard_e, implied_e in ((lhs, rhs), (rhs, lhs)):
        if (
          isinstance(guard_e, ir.Prim)
          and guard_e.op == "eq"
          and len(guard_e.args) == 2
          and (
            (
              isinstance(guard_e.args[1], Const)
              and guard_e.args[1].value == 0
              and any(inner_facts.same_expr(guard_e.args[0], od) for od in outer_dims)
            )
            or (
              isinstance(guard_e.args[0], Const)
              and guard_e.args[0].value == 0
              and any(inner_facts.same_expr(guard_e.args[1], od) for od in outer_dims)
            )
          )
        ):
          inner_facts.record_stmt(ir.Check(implied_e, hs.err, hs.args))
          break

  d_info, d_deps = inner_facts.dim_info(cons.shape[-1])
  if d_info.exact is None or not (1 <= d_info.exact <= 8):
    return None
  d_const = d_info.exact

  # Inspect producer body: pure assigns / simple 1D IndexReduces ending in single Store(pbuf, row_major, p_val)
  p_body = [t for t in prod.body if not isinstance(t, (ir.Comment, ir.ReleaseScope))]
  if not p_body or not isinstance(p_body[-1], ir.Store):
    return None
  p_store = p_body[-1]
  if p_store.atomic is not None:
    return None
  pbuf = p_store.buf
  if pbuf.uid not in binfo.local_allocs or pbuf.uid in binfo.escapes or binfo.store_counts.get(pbuf.uid) != 1:
    return None
  p_prefix = p_body[:-1]
  for t in p_prefix:
    if isinstance(t, Assign):
      if isinstance(t.var.type, ir.BufType) or not is_pure_expr(t.value):
        return None
    elif isinstance(t, IndexReduce):
      if len(t.shape) != 1 or t.where is not None or t.pre or t.scope.owned or len(t.folds) != 1:
        return None
      pf = t.folds[0]
      if (
        pf.carries
        or pf.init is None
        or pf.combined is None
        or not is_pure_expr(pf.init)
        or not is_pure_expr(pf.value)
        or not is_pure_expr(pf.combined)
        or any(
          not (
            isinstance(cb, (ir.Comment, ir.ReleaseScope))
            or (isinstance(cb, Assign) and not isinstance(cb.var.type, ir.BufType) and is_pure_expr(cb.value))
          )
          for cb in pf.combine
        )
      ):
        return None
      for rb in t.body:
        if isinstance(rb, (ir.Comment, ir.ReleaseScope)):
          continue
        if not (isinstance(rb, Assign) and not isinstance(rb.var.type, ir.BufType) and is_pure_expr(rb.value)):
          return None
    else:
      return None
  if not is_pure_expr(p_store.value):
    return None
  p_facts = facts.fork()
  for t in p_prefix:
    if isinstance(t, Assign):
      p_facts.record_stmt(t)
  if not p_facts.same_expr(p_store.index, _row_major_flat(prod.index, prod.shape)):
    return None

  # Inspect consumer body: before (pure assigns), ONE simple IndexReduce(N), after (pure assigns + 1 Store)
  c_body = [t for t in cons.body if not isinstance(t, (ir.Comment, ir.ReleaseScope))]
  red_idxs = [idx for idx, t in enumerate(c_body) if isinstance(t, IndexReduce)]
  if len(red_idxs) != 1:
    return None
  r_pos = red_idxs[0]
  c_before = c_body[:r_pos]
  c_red = c_body[r_pos]
  assert isinstance(c_red, IndexReduce)
  c_after = c_body[r_pos + 1 :]
  if (
    len(c_red.shape) != 1
    or not inner_facts.same_expr(c_red.shape[0], prod.shape[-1])
    or c_red.where is not None
    or c_red.pre
    or c_red.scope.owned
    or len(c_red.folds) != 1
  ):
    return None
  c_fold = c_red.folds[0]
  if (
    c_fold.init is None
    or c_fold.combined is None
    or not is_pure_expr(c_fold.init)
    or not is_pure_expr(c_fold.value)
    or not is_pure_expr(c_fold.combined)
    or any(
      not (
        isinstance(cb, (ir.Comment, ir.ReleaseScope))
        or (isinstance(cb, Assign) and not isinstance(cb.var.type, ir.BufType) and is_pure_expr(cb.value))
      )
      for cb in c_fold.combine
    )
    or any(
      cy.init is None
      or cy.combined is None
      or not is_pure_expr(cy.init)
      or not is_pure_expr(cy.value)
      or not is_pure_expr(cy.combined)
      for cy in c_fold.carries
    )
  ):
    return None
  if any(
    not (isinstance(t, Assign) and not isinstance(t.var.type, ir.BufType) and is_pure_expr(t.value)) for t in c_before
  ):
    return None
  if any(
    not (
      isinstance(t, (ir.Comment, ir.ReleaseScope))
      or (isinstance(t, Assign) and not isinstance(t.var.type, ir.BufType) and is_pure_expr(t.value))
    )
    for t in c_red.body
  ):
    return None
  c_stores = [t for t in c_after if isinstance(t, ir.Store)]
  if len(c_stores) != 1 or c_stores[0].atomic is not None:
    return None
  if any(
    not (
      isinstance(t, ir.Store)
      or (isinstance(t, Assign) and not isinstance(t.var.type, ir.BufType) and is_pure_expr(t.value))
    )
    for t in c_after
  ):
    return None
  out_buf = c_stores[0].buf
  if out_buf.uid == pbuf.uid or binfo.may_alias({pbuf.uid}, {out_buf.uid}):
    return None
  p_reads, _ = buffer_accesses(prod.body)
  if binfo.may_alias(p_reads, {out_buf.uid}):
    return None

  # Verify ALL loads of pbuf in the entire function happen inside c_red at (*outer, j)
  if _count_buf_loads(c_before + c_after, pbuf.uid) != 0:
    return None
  if any(isinstance(x, ir.Load) and x.buf.uid == pbuf.uid for x in ir.walk_expr(c_fold.init)):
    return None
  if any(isinstance(x, ir.Load) and x.buf.uid == pbuf.uid for cy in c_fold.carries for x in ir.walk_expr(cy.init)):
    return None
  if any(
    isinstance(x, ir.Load) and x.buf.uid == pbuf.uid
    for st_c in c_fold.combine
    for e_c in ir.stmt_exprs(st_c)
    for x in ir.walk_expr(e_c)
  ) or any(
    isinstance(x, ir.Load) and x.buf.uid == pbuf.uid
    for ex_c in (c_fold.combined, *(cy.combined for cy in c_fold.carries))
    for x in ir.walk_expr(ex_c)
  ):
    return None
  red_loads = _count_buf_loads([c_red], pbuf.uid)
  if red_loads == 0 or binfo.readers.get(pbuf.uid, 0) != red_loads:
    return None
  c_facts = facts.fork()
  for t in c_before:
    c_facts.record_stmt(t)
  for t in c_red.body:
    if isinstance(t, Assign):
      c_facts.record_stmt(t)
  expected_p_idx = _row_major_flat((*cons.index[:-1], c_red.index[0]), prod.shape)
  for s_walk in ir.walk_stmts([c_red]):
    for e_walk in ir.stmt_exprs(s_walk):
      for x in ir.walk_expr(e_walk):
        if isinstance(x, ir.Load) and x.buf.uid == pbuf.uid:
          if not c_facts.same_expr(x.index, expected_p_idx):
            return None

  # Commit dimension guard for D_dim == d_const
  facts.commit_dim_guards(d_deps)

  outer_shape = cons.shape[:-1]
  outer_index = tuple(Var(v.name, v.type) for v in cons.index[:-1])
  d_var = cons.index[-1]
  j_var = Var(c_red.index[0].name, c_red.index[0].type)

  new_map_scope = ir.Scope("loop", owner)
  new_red_scope = ir.Scope("loop", new_map_scope)
  new_map_body: list[ir.Stmt] = []
  new_red_body: list[ir.Stmt] = []

  # 1. Clone producer computation once inside new_red_body (unrolling small constant inner reductions)
  p_subst: dict[int, Expr] = {v.uid: o for v, o in zip(prod.index, (*outer_index, j_var))}
  p_cl = Cloner(p_subst, home=new_red_scope)
  for t in p_prefix:
    if isinstance(t, Assign):
      p_cl.var(t.var)
      new_red_body.append(p_cl.stmt(t))
    elif isinstance(t, IndexReduce):
      k_info, k_deps = facts.dim_info(t.shape[0])
      if k_info.exact is not None and 1 <= k_info.exact <= 8:
        facts.commit_dim_guards(k_deps)
        pf = t.folds[0]
        acc_v: Expr = p_cl.expr(pf.init)
        k_var = t.index[0]
        for k_i in range(k_info.exact):
          k_cl = Cloner({**p_cl.m, k_var.uid: Const(k_i, ops.I)}, home=new_red_scope)
          for rb in t.body:
            if isinstance(rb, Assign):
              k_cl.var(rb.var)
              new_red_body.append(k_cl.stmt(rb))
          term_e = k_cl.expr(pf.value)
          if k_i == 0 and _fold_init_is_exact_identity(pf):
            acc_v = term_e
          elif not pf.combine and pf.op in ops.ALL_OPS:
            acc_v = ops.prim(pf.op, (acc_v, term_e), pf.a.type)
          else:
            cb_cl = Cloner({pf.a.uid: acc_v, pf.b.uid: term_e}, home=new_red_scope)
            for cb in pf.combine:
              if isinstance(cb, Assign):
                cb_cl.var(cb.var)
                new_red_body.append(cb_cl.stmt(cb))
            assert pf.combined is not None
            acc_v = cb_cl.expr(pf.combined)
        res_v = p_cl.var(pf.result)
        new_red_body.append(Assign(res_v, acc_v))
      else:
        for v in defined([t]).values():
          p_cl.var(v)
        cloned_r = p_cl.stmt(t)
        assert isinstance(cloned_r, IndexReduce)
        cloned_r.home = new_red_scope
        cloned_r.scope.parent = new_red_scope
        new_red_body.append(cloned_r)

  p_val_var = Var("pfused", pbuf.type.elt)
  new_red_body.append(Assign(p_val_var, p_cl.expr(p_store.value)))

  # 2. For each d in 0..d_const-1, emit before, red.body (with Load(pbuf) -> p_val_var), fold_d, after
  new_folds: list[ir.Fold] = []
  after_stmts: list[ir.Stmt] = []
  for d_i in range(d_const):
    c_subst: dict[int, Expr] = {
      **{v.uid: o for v, o in zip(cons.index[:-1], outer_index)},
      d_var.uid: Const(d_i, ops.I),
      c_red.index[0].uid: j_var,
    }
    c_cl = Cloner(c_subst, home=new_map_scope)
    for t in c_before:
      assert isinstance(t, Assign)
      c_cl.var(t.var)
      new_map_body.append(c_cl.stmt(t))
    for t in c_red.body:
      if isinstance(t, Assign):
        nv = c_cl.var(t.var)
        new_red_body.append(Assign(nv, _replace_buf_loads(c_cl.expr(t.value), pbuf.uid, p_val_var)))
    cloned_fold = c_cl.fold(c_fold)
    cloned_fold.value = _replace_buf_loads(cloned_fold.value, pbuf.uid, p_val_var)
    for cy in cloned_fold.carries:
      cy.value = _replace_buf_loads(cy.value, pbuf.uid, p_val_var)
    new_folds.append(cloned_fold)
    for t in c_after:
      if isinstance(t, Assign):
        c_cl.var(t.var)
        after_stmts.append(c_cl.stmt(t))
      elif isinstance(t, ir.Store):
        after_stmts.append(c_cl.stmt(t))

  new_red = IndexReduce(
    shape=c_red.shape,
    index=(j_var,),
    body=new_red_body,
    folds=new_folds,
    scope=new_red_scope,
    home=new_map_scope,
    parallel=False,
    loc=c_red.loc,
  )
  new_map_body.append(new_red)
  new_map_body.extend(after_stmts)
  new_map_body.append(ir.ReleaseScope(new_map_scope))
  new_map = IndexMap(
    shape=outer_shape,
    index=outer_index,
    body=new_map_body,
    scope=new_map_scope,
    ordered=False,
    parallel=cons.parallel,
    loc=cons.loc,
  )
  return new_map, pbuf.uid


def _small_axis_reduce_block(
  block: list[ir.Stmt],
  binfo: BufferInfo,
  facts: IndexFacts,
  gone: set[int],
  owner: ir.Scope,
) -> tuple[list[ir.Stmt], bool]:
  changed = False
  for s in block:
    sub_owner = getattr(s, "scope", owner)
    for sub in ir.sub_blocks(s):
      sub[:], c = _small_axis_reduce_block(sub, binfo, facts.fork(), gone, sub_owner)
      changed |= c
  out: list[ir.Stmt] = []
  walk_facts = facts.fork()
  i = 0
  n = len(block)
  while i < n:
    s = block[i]
    if isinstance(s, IndexMap) and not s.ordered and not s.scope.owned and len(s.shape) >= 2:
      p_body = [t for t in s.body if not isinstance(t, (ir.Comment, ir.ReleaseScope))]
      pbuf = p_body[-1].buf if (p_body and isinstance(p_body[-1], ir.Store) and p_body[-1].atomic is None) else None
      if (
        pbuf is not None
        and pbuf.uid in binfo.local_allocs
        and pbuf.uid not in binfo.escapes
        and binfo.store_counts.get(pbuf.uid) == 1
      ):
        p_reads, _ = buffer_accesses(s.body)
        # Scan forward past independent statements to find the unique consumer IndexMap
        hoist: list[ir.Stmt] = []
        scan_facts = walk_facts.fork()
        j = i + 1
        fused_done = False
        while j < n:
          sj = block[j]
          if isinstance(sj, IndexMap) and _count_buf_loads([sj], pbuf.uid) > 0:
            res = _try_fuse_small_axis_reduction_pair(s, sj, binfo, scan_facts, owner, hoist)
            if res is not None:
              fused_map, dead_uid = res
              out.extend(hoist)
              out.append(fused_map)
              gone.add(dead_uid)
              walk_facts = scan_facts
              i = j + 1
              changed = True
              fused_done = True
            break
          # Stop if sj reads/writes pbuf or writes anything read by prod
          sj_r, sj_w = buffer_accesses([sj])
          if pbuf.uid in sj_r or pbuf.uid in sj_w or binfo.may_alias(p_reads, sj_w):
            break
          if isinstance(sj, (Assign, ir.Alloc, ir.Check, ir.Comment)):
            hoist.append(sj)
            scan_facts.record_stmt(sj)
            j += 1
          else:
            break
        if fused_done:
          continue
    out.append(s)
    walk_facts.record_stmt(s)
    i += 1
  return out, changed


def fuse_row_pipelines(fn: ir.Function, options, ctx=None) -> None:
  """Fuse sequential 1-D row reductions and their trailing row epilogues /
  leading row prologues (LayerNorm fwd/bwd, RMSNorm, Softmax) into single
  multi-stage row-pipeline ``IndexMap``s.  Runs after ``monoidal tiling`` so
  FlashAttention and fused Cross-Entropy are matched first."""
  from .analysis_context import snapshot_block

  if not options.fusion:
    return
  # First, fuse producer IndexMaps into small-constant-axis consumer reductions
  # (e.g. pairwise N-body r2(N, N) -> force(N, 3)) across CPU and GPU.
  for _ in range(4):
    gone_sa: set[int] = set()
    binfo_sa = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    facts_sa = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    snap_sa = snapshot_block(fn.body) if ctx is not None else None
    fn.body[:], c_sa = _small_axis_reduce_block(fn.body, binfo_sa, facts_sa, gone_sa, fn.scope)
    had_gone_sa = bool(gone_sa)
    if gone_sa:
      drop_buffers(fn, gone_sa, drop_allocs=True)
    if (c_sa or had_gone_sa) and ctx is not None and snap_sa is not None:
      ctx.notify_block_diff(snap_sa)
    if not c_sa:
      break
  target = getattr(options, "target", None)
  if target is not None and target.kind == "metal":
    return
  is_gpu = bool(target is not None and getattr(target, "is_gpu", False))
  any_changed = False
  snap_u = snapshot_block(fn.body) if ctx is not None else None
  if _unroll_unit_reduces(fn.body):
    any_changed = True
    if ctx is not None and snap_u is not None:
      ctx.notify_block_diff(snap_u)
  for _ in range(6):
    gone: set[int] = set()
    binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    snap_rp = snapshot_block(fn.body) if ctx is not None else None
    fn.body[:], changed = _row_pipeline_block(fn.body, binfo, facts, gone, is_gpu=is_gpu)
    had_gone = bool(gone)
    if gone:
      drop_buffers(fn, gone, drop_allocs=True)
    if (changed or had_gone) and ctx is not None and snap_rp is not None:
      ctx.notify_block_diff(snap_rp)
    if not changed:
      break
    any_changed = True
  has_reduce_wt_cand = not any_changed and any(
    isinstance(st, IndexMap) and contains_reduce(st) for st in ir.walk_stmts(fn.body)
  )
  if any_changed or has_reduce_wt_cand:
    # One sibling cleanup pass merges adjacent reductions newly unblocked (e.g. LN1 d_b1 + d_g1)
    # and write-through fuses saved row-reduction outputs into trailing same-shape elementwise maps.
    # Keep CUDA warp-reduce row pipelines in multi-stage primitive form so WarpRowReducePlan matches.
    is_cuda = target is not None and target.kind == "cuda"
    max_bufs = 96 if is_cuda else 20
    snap_wt = snapshot_block(fn.body) if ctx is not None else None
    binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    fn.body[:] = fuse_block(
      fn.body,
      facts,
      binfo,
      max_bufs=max_bufs,
      allow_two_pass=not is_cuda,
      fast_math=bool(getattr(options, "fast_math", False)),
      allow_reduce_write_through=True,
    )
    if ctx is not None and snap_wt is not None:
      ctx.notify_block_diff(snap_wt)


__all__ = [
  "AffineInlineBufferLoad",
  "CollapseFilterChain",
  "InlineBufferLoad",
  "Survivors",
  "absorb",
  "absorb_map",
  "buffer_accesses",
  "buffers_may_alias",
  "combine_nested_map",
  "compatible",
  "compatible_maps",
  "dedup_filters",
  "filter_filter",
  "filter_reduce",
  "filter_signature",
  "fuse_filters",
  "fuse_online_logsumexp",
  "fuse_row_pipelines",
  "fuse_siblings",
  "fuse_two_pass_monoid",
  "fuse_vertical",
  "fuse_vertical_pair",
  "record_check_equality",
  "split_invariant_map",
  "squeeze_unit_map",
]
