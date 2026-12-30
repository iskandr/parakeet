"""Array machinery of the frontend: views, broadcasting, fusion and loops.

Everything here is mixed into :class:`parakeet.frontend.elab.Elaborator`.  The central
idea is that array expressions are *delayed*: ``np.tanh(x * a) + b`` builds a
function from index to element, and a loop is only emitted when something
consumes the array (a store, a reduction, the function's return).  A delayed
array that turns out to be used in a way that would duplicate work or observe
a later mutation triggers a restart in which it is evaluated eagerly.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from ..errors import InternalError, StaticValueError, TypeInferenceError, UnsupportedError
from ..ndtypes import Bool, BufType, Int64, ScalarType
from ..syntax import ops
from ..syntax.ir import (
  Alloc,
  Assign,
  Break,
  Cast,
  Check,
  Const,
  ErrorInfo,
  Expr,
  ForRange,
  If,
  IndexFilter,
  IndexMap,
  IndexReduce,
  IndexScan,
  IndexScatter,
  Load,
  ParLoop,
  ReleaseScope,
  RtCall,
  Scope,
  Store,
  Var,
  While,
  same,
)
from ..syntax.ops import ONE, ZERO, I, cmp, iadd, idiv, imax, imin, imod, imul, iprod, isub, land, lor
from ..syntax.values import CHEAP_COST, INF_COST, ArrayVal, Root, describe


class Restart(Exception):
  """Abort the current elaboration and start over with updated assumptions."""


class LiveRoots:
  """Root set of a merge target; grows while the function is elaborated."""

  __slots__ = ("known", "consulted", "hint_key")

  def __init__(self, known, hint_key):
    self.known: set[Root] = set(known)
    self.consulted = False
    self.hint_key = hint_key


class _GatherCheck:
  """Deferred bounds check for a fused integer-array gather.

  If the gather is consumed unconditionally over its full index domain (e.g.
  ``wte[tokens] + wpe``), the consumer's loop already executes every bounds
  check and nothing extra is emitted. Otherwise (e.g. ``x[idx][0]``,
  ``x[idx][:1]``, or ``x[idx].shape``), the check is flushed as a lightweight
  index-only loop before the block exits or before any index array is mutated.
  """

  __slots__ = (
    "ishape",
    "specs",
    "roots",
    "block",
    "if_depth",
    "loop_stack_depth",
    "satisfied",
    "guard_dims",
    "satisfied_blocks",
  )

  def __init__(self, ishape, specs, roots, block, if_depth: int, loop_stack_depth: int):
    self.ishape = ishape
    self.specs = specs  # list of (idx_arr, dim, axis)
    self.roots = roots
    self.block = block
    self.if_depth = if_depth
    self.loop_stack_depth = loop_stack_depth
    self.satisfied = False
    self.guard_dims: tuple[Expr, ...] = ()
    self.satisfied_blocks: set[int] = set()


class ArrayMixin:
  # attributes provided by Elaborator
  block: list
  scope: Scope
  loop_depth: int
  par_depth: int
  state: Any
  options: Any
  tape: Any  # the autodiff tape recording array operators, if any

  # ------------------------------------------------------------------ roots

  def get_roots(self, arr: ArrayVal):
    r = arr.roots
    if isinstance(r, LiveRoots):
      r.consulted = True
      return frozenset(r.known)
    return r

  @staticmethod
  def union_roots(*sets):
    out: set = set()
    for s in sets:
      if s is None:
        return None
      out |= s
    return frozenset(out)

  @staticmethod
  def may_alias(a, b) -> bool:
    if a is None or b is None:
      return True
    if not a or not b:
      return False
    if a & b:
      return True
    # two different inputs may overlap in the caller's memory
    external_a = [r for r in a if r.scope is None]
    external_b = [r for r in b if r.scope is None]
    return bool(external_a and external_b) and any(
      r.param is None or not r.param.disjoint for r in (*external_a, *external_b)
    )

  def record_store(self, arr: ArrayVal) -> None:
    self._flush_gather_checks_for(arr)
    roots = self.get_roots(arr)
    for tbl_name in ("_nonzero_upper", "_perm_upper"):
      tbl = getattr(self, tbl_name, None)
      if tbl:
        for uid in [u for u, entry in tbl.items() if self.may_alias(entry[1], roots)]:
          tbl.pop(uid, None)
    fresh = getattr(self, "_fresh_bufs", None)
    if fresh and self.journal is None:
      for uid in [u for u, entry in fresh.items() if self.may_alias(entry[2], roots)]:
        fresh.pop(uid, None)
    if roots and self.frozen_posting_roots.intersection(roots):
      raise self.error(UnsupportedError, "mutating an aliased defaultdict bucket is unsupported")
    self.stores.append(roots)
    if roots is None:
      self.writes_unknown = True
    else:
      for r in roots:
        if r.param is not None and not r.param.writes:
          if self._write_journal is not None:
            self._write_journal.append(r.param)
          r.param.writes = True

  # --------------------------------------------------------------- creation

  def c_strides(self, shape: Sequence[Expr]) -> tuple[Expr, ...]:
    strides: list[Expr] = []
    acc: Expr = ONE
    for dim in reversed(shape):
      strides.append(acc)
      acc = self.tmp(imul(acc, dim), "stride")
    return tuple(reversed(strides))

  def check_dims(self, shape: Sequence[Expr]) -> tuple[Expr, ...]:
    out = []
    for d in shape:
      d = self.tmp(d, "dim")
      if isinstance(d, Const):
        if d.value < 0:
          raise self.error(StaticValueError, "negative dimensions are not allowed")
      elif not self.is_nonneg(d):
        self.check(cmp("ge", d, 0), "ValueError", "negative dimensions are not allowed")
        self.nonneg.add(d.uid)
      out.append(d)
    return tuple(out)

  def alloc_array(
    self, elt: ScalarType, shape: Sequence[Expr], zero: bool = False, label: str = "arr", alloc: bool = True
  ) -> ArrayVal:
    shape = self.check_dims(shape)
    buf = Var(label, BufType(elt))
    if alloc:
      self.emit(Alloc(buf, self.tmp(iprod(shape), "count"), zero))
    self.scope.owned.append(buf)
    root = Root(self.scope, label)
    arr = ArrayVal(
            elt, shape, buf=buf, offset=ZERO, strides=self.c_strides(shape),
            roots=frozenset({root}), contig=True,
        )  # fmt: skip
    arr.inj = True
    if alloc:
      self.ssa_emitter.record_alloc(buf, elt, shape, zero)
    self.ssa_emitter.record_array(arr)
    return arr

  def delayed(
    self,
    elt: ScalarType,
    shape: Sequence[Expr],
    fn: Callable[[tuple[Expr, ...]], Expr],
    roots=frozenset(),
    cost: int = 1,
    reads: tuple[ArrayVal, ...] | None = None,
    origin: Any = None,
  ) -> ArrayVal:
    arr = ArrayVal(elt, tuple(shape), fn=fn, roots=roots, cost=min(cost, INF_COST), reads=reads)
    arr.depth = self.loop_depth
    arr.epoch = len(self.stores)
    arr.block = self.block
    arr.origin = origin if origin is not None else (self.node_stack[-1] if self.node_stack else None)
    if not self.options.fusion or (arr.origin is not None and id(arr.origin) in self.state.strict):
      return self.as_concrete(arr)
    return arr

  def scalar_to_array(self, x: Expr) -> ArrayVal:
    x = self.tmp(x)
    return self.delayed(x.type, (), lambda idx: x, cost=0)

  # ---------------------------------------------------------------- elements

  def index_expr(self, arr: ArrayVal, idx: Sequence[Expr]) -> Expr:
    pos = arr.offset
    for i, s in zip(idx, arr.strides):
      pos = iadd(pos, imul(i, s))
    return pos

  def elem(self, arr: ArrayVal, idx: Sequence[Expr]) -> Expr:
    """Element of ``arr`` at a full index (no bounds checks, no bookkeeping)."""
    if arr.buf is not None:
      if self.journal is None:
        fresh = getattr(self, "_fresh_bufs", None)
        if fresh:
          fresh.pop(arr.buf.uid, None)
      load = Load(arr.buf, self.index_expr(arr, idx))
      self.ssa_emitter.record_load(load, arr, tuple(idx), flat=False)
      return load
    return arr.fn(tuple(idx))

  def flat_elem(self, arr: ArrayVal, offset: Expr) -> Expr:
    """Read a C-order logical offset when the producer has a flat access path."""
    if arr.buf is not None and arr.contig:
      if self.journal is None:
        fresh = getattr(self, "_fresh_bufs", None)
        if fresh:
          fresh.pop(arr.buf.uid, None)
      load = Load(arr.buf, iadd(arr.offset, offset))
      self.ssa_emitter.record_load(load, arr, (offset,), flat=True)
      return load
    return arr.flat_fn(offset)

  # ------------------------------------------------------------- consumption

  def conflict(self, arr: ArrayVal, why: str = "", *, defer: bool = False) -> None:
    origin = arr.origin
    if origin is None:
      raise InternalError(f"delayed array without origin cannot be made eager ({why})")
    key = id(origin)
    self.state.keep.append(origin)
    deferred_keys = getattr(self, "_deferred_keys", None)
    already_deferred = deferred_keys is not None and key in deferred_keys
    if not already_deferred:
      if key in self.state.synthetic_origins:
        # Synthetic origins (e.g. backward tape nodes) never pass through elab.eval(),
        # so adding them only to state.eager would guarantee a wasted restart before
        # promoting to state.strict. Promote straight to strict.
        if key not in self.state.strict:
          self.state.eager.add(key)
          self.state.strict.add(key)
        else:
          raise InternalError(f"could not resolve evaluation order of an array expression ({why})")
      elif key not in self.state.eager:
        self.state.eager.add(key)
      elif key not in self.state.strict:
        self.state.strict.add(key)
      else:
        raise InternalError(f"could not resolve evaluation order of an array expression ({why})")
    if defer and getattr(self, "_deferred_count", 0) < 512:
      self._deferred_restart = why
      if not already_deferred:
        self._deferred_count = getattr(self, "_deferred_count", 0) + 1
        if deferred_keys is not None:
          deferred_keys.add(key)
      return
    raise Restart(why)

  def check_fresh(self, arr: ArrayVal) -> None:
    if arr.epoch < len(self.stores):
      roots = arr.roots
      for written in self.stores[arr.epoch :]:
        if self.may_alias(roots, written):
          self.conflict(
            arr,
            "an array it reads was modified before it was evaluated",
            defer=self.journal is None,
          )
          break
      arr.epoch = len(self.stores)

  def _defer_multiuse_conflict(self, arr: ArrayVal, why: str) -> None:
    """Batch multi-use conflicts across an entire elaboration pass when safe.

    For bounded-cost delayed arrays, defers the restart directly. For expensive
    (``cost > 64`` / ``INF_COST``) delayed arrays outside speculative rollbacks,
    marks the origin eager/strict, sets ``_deferred_restart``, and replaces
    ``arr`` in-place with a zero-cost concrete discovery placeholder so the
    throwaway discovery pass finishes in O(1) passes instead of O(layers) restarts.
    """
    if self.journal is None and getattr(self, "_deferred_count", 0) < 512:
      if arr.cost <= 64 and arr.uses <= 8:
        self.conflict(arr, why, defer=True)
        return
      if arr.origin is not None:
        self.conflict(arr, why, defer=True)
        dummy_buf = Var("_disc", BufType(arr.elt))
        arr.buf = dummy_buf
        arr.offset = ZERO
        arr.strides = self.c_strides(arr.shape)
        arr.fn = None
        arr.flat_fn = None
        arr.cost = 0
        arr.roots = frozenset({Root(self.scope, "_disc")})
        arr.contig = True
        return
    self.conflict(arr, why, defer=False)

  def _can_absorb_fresh_producer(self, arr: ArrayVal) -> bool:
    """True when ``arr`` combines >= 2 distinct arrays including an unread, same-shape
    contiguous local producer from the current IR block.

    Materializing such a multi-use expression lets middle-end vertical fusion fold it
    directly into the producer (eliminating the intermediate buffer and reducing total
    DRAM traffic from 5N to 4N, while preserving single-residual GEMM epilogue fusion
    in downstream layers) instead of duplicating ``producer + other`` into every user.
    """
    if (
      self.journal is not None
      or arr.buf is not None
      or arr.reads is None
      or len(arr.reads) < 2
      or not isinstance(arr.roots, frozenset)
      or len(arr.roots) < 2
    ):
      return False
    fresh = getattr(self, "_fresh_bufs", None)
    if not fresh:
      return False
    cur_depth = self.loop_depth
    cur_block = self.block
    for r in arr.reads:
      if r.buf is None:
        continue
      entry = fresh.get(r.buf.uid)
      if (
        entry is not None
        and entry[0] == cur_depth
        and entry[1] is cur_block
        and r.contig
        and same(r.offset, ZERO)
        and r.rank == arr.rank
        and all(self.dim_equal(a, b) for a, b in zip(r.shape, arr.shape))
      ):
        return True
    return False

  def _is_expensive_delayed(self, arr: ArrayVal) -> bool:
    return arr.buf is None and (
      arr.cost > CHEAP_COST
      or (arr.reads is not None and len(arr.reads) > 3)
      or (isinstance(arr.roots, frozenset) and len(arr.roots) > 3)
      or arr.absorbs_fresh
      or self._can_absorb_fresh_producer(arr)
    )

  def consume(self, arr: ArrayVal) -> None:
    """Note that the whole of ``arr`` is about to be evaluated once."""
    if arr.buf is not None:
      return
    self.check_fresh(arr)
    if self.loop_depth > arr.depth:
      self._defer_multiuse_conflict(arr, "evaluated inside a loop")
    if arr.uses == 0 and self._can_absorb_fresh_producer(arr):
      arr.absorbs_fresh = True
    if self.journal is not None:
      self.journal.append((arr, arr.uses))
    arr.uses += 1
    if arr.uses > 1 and self._is_expensive_delayed(arr):
      self._defer_multiuse_conflict(arr, "evaluated more than once")

  def as_concrete(self, arr: ArrayVal) -> ArrayVal:
    if arr.buf is not None:
      return arr
    return self.materialize(arr)

  def materialize(self, arr: ArrayVal, label: str = "arr") -> ArrayVal:
    """Evaluate ``arr`` into a freshly allocated C-contiguous array."""
    self.consume(arr)
    out = self.alloc_array(arr.elt, arr.shape, label=label)
    self.fill(out, arr)
    if self.journal is None and self.block and isinstance(self.block[-1], IndexMap):
      fresh = getattr(self, "_fresh_bufs", None)
      if fresh is not None:
        fresh[out.buf.uid] = (self.loop_depth, self.block, out.roots)
    return out

  def fill(self, dest: ArrayVal, src, parallel: bool = True) -> None:
    """``dest[...] = src`` where shapes already agree (or ``src`` is a scalar)."""
    elt = dest.elt
    if isinstance(src, ArrayVal):

      def body(idx):
        st = Store(dest.buf, self.index_expr(dest, idx), ops.cast(self.elem(src, idx), elt))
        self.ssa_emitter.record_store(st, dest, tuple(idx))
        self.emit(st)

      if not dest.shape and parallel and src.buf is None and self.can_parallel((ONE,)):
        # If evaluating a lazy 0-d array emits deferred reductions/loops (e.g. a reshaped
        # (1,) reduction), wrap them in a 1-element IndexMap so GPU backends execute both
        # forward and split-VJP backward completely on device with zero host round-trips.
        # Plain scalar stores (e.g. np.asarray(scalar_expr)) splice directly so
        # scalar_finalization fuses them with upstream IndexReduces on device.
        tmp_blk: list = []
        tmp_scope = self.new_scope("loop")
        with self.in_block(tmp_blk, tmp_scope, loop=True, par=True):
          body(())
          self.emit(ReleaseScope(tmp_scope))
        if any(isinstance(st, (IndexMap, IndexReduce, IndexScan, IndexScatter, ForRange)) for st in tmp_blk):
          self.emit(IndexMap((ONE,), (Var("i", I),), tmp_blk, tmp_scope, False, True, self.loc()))
          return
        self.scope.owned.extend(tmp_scope.owned)
        for st in tmp_blk:
          if not isinstance(st, ReleaseScope):
            self.emit(st)
        return
    else:
      value = self.tmp(ops.cast(src, elt))

      def body(idx):
        st = Store(dest.buf, self.index_expr(dest, idx), value)
        self.ssa_emitter.record_store(st, dest, tuple(idx))
        self.emit(st)

    self.loop_nest(dest.shape, body, parallel=parallel)

  def _delayed_view_root(self, arr: ArrayVal) -> ArrayVal:
    cur = arr
    while cur.delayed_view_parent is not None and cur.delayed_view_parent.buf is None:
      cur = cur.delayed_view_parent
    return cur

  def _conflict_delayed_view_root(self, root_d: ArrayVal, why: str) -> None:
    """Force a delayed view root to materialize eagerly on restart.

    If ``root_d`` was created within the currently active AST node (e.g. inside
    a library helper that also constructs a view before returning), promote its
    origin directly to ``strict`` so ``root_d`` materializes before the view is
    built.
    """
    if root_d.origin is not None and self.node_stack and root_d.origin is self.node_stack[-1]:
      key = id(root_d.origin)
      self.state.keep.append(root_d.origin)
      self.state.eager.add(key)
      self.state.strict.add(key)
      raise Restart(why)
    self.conflict(root_d, why)

  def force_inplace(self, arr: ArrayVal) -> None:
    """Turn a delayed array into a concrete one *in place* (for mutation)."""
    if arr.buf is not None:
      return
    root_d = self._delayed_view_root(arr)
    if root_d is not arr:
      self._conflict_delayed_view_root(root_d, "view of delayed array mutated")
    if arr.uses > 0 and arr.origin is not None:
      self.conflict(arr, "mutated after delayed use")
    if self.block is not arr.block:
      self.conflict(arr, "mutated after a branch")
    out = self.materialize(arr)
    arr.flat_fn = None
    arr.buf, arr.offset, arr.strides = out.buf, out.offset, out.strides
    arr.shape, arr.roots, arr.contig, arr.fn, arr.reads = out.shape, out.roots, True, None, None
    arr.inj = True
    arr.ssa_val = out.ssa_val
    arr.view_parent = None
    arr.view_spec = None
    arr.delayed_view_parent = None

  # ------------------------------------------------------------------- loops

  def new_scope(self, kind: str) -> Scope:
    return Scope(kind, self.scope)

  def for_range(
    self,
    start,
    stop,
    body: Callable[[Var], None],
    step=ONE,
    simd: bool = False,
    name: str = "i",
    reduction: tuple | None = None,
  ) -> None:
    var = Var(name, I)
    if self.is_nonneg(start) and isinstance(step, Const) and step.value > 0:
      self.nonneg.add(var.uid)
    if isinstance(step, Const) and step.value > 0:
      self.upper[var.uid] = stop
    blk: list = []
    scope = self.new_scope("loop")
    with self.in_block(blk, scope, loop=True):
      body(var)
      self.emit(ReleaseScope(scope))
    self.emit(ForRange(var, ops._i(start), ops._i(stop), ops._i(step), blk, scope, simd, reduction))

  def can_parallel(self, shape: Sequence[Expr]) -> bool:
    """Whether an elaborated operator is eligible for top-level parallelism.

    Tiny-shape thresholding and nested-operator conflict resolution are handled
    by the target-aware :mod:`parakeet.transforms.schedule` pass right before
    lowering rather than prematurely during elaboration.
    """
    return bool(self.options.parallel and self.par_depth == 0)

  def loop_nest(self, shape: Sequence[Expr], body: Callable[[tuple[Expr, ...]], None], parallel: bool = True) -> None:
    """Run ``body(idx)`` for every index of ``shape``: an ``IndexMap`` whose
    iterations are independent (``parallel=False``: in index order)."""
    if not shape:
      body(())
      return
    self.index_map(shape, body, ordered=not parallel)

  def seq_nest(self, shape: Sequence[Expr], body) -> None:
    """``body(idx)`` for every index of ``shape``, in order."""
    if not shape:
      body(())
      return
    self.index_map(shape, body, ordered=True)

  def index_map(self, shape: Sequence[Expr], body: Callable[[tuple[Expr, ...]], None], ordered: bool = False) -> None:
    """Emit an :class:`~parakeet.syntax.ir.IndexMap` whose body is what
    ``body(idx)`` elaborates to.  Which loops it becomes is decided later, by
    the passes in :mod:`parakeet.transforms`."""
    shape = tuple(self.tmp(d, "n") for d in shape)
    index = tuple(Var("i", I) for _ in shape)
    for v, d in zip(index, shape):
      self.nonneg.add(v.uid)
      self.upper[v.uid] = d
    threads = not ordered and self.can_parallel(shape)
    blk: list = []
    scope = self.new_scope("loop")
    with self.in_block(blk, scope, loop=True, par=threads, full_axes=tuple(zip(index, shape))):
      body(index)
      self.emit(ReleaseScope(scope))
    self.emit(IndexMap(shape, index, blk, scope, ordered, threads, self.loc()))

  def par_loop(
    self,
    total: Expr,
    body: Callable[[Var, Var, Var], None],
    kind: str = "map",
    nchunks: Expr | None = None,
    base_depth: int = 1,
    work: Expr | None = None,
  ) -> Expr:
    """Emit a chunked parallel loop over ``[0, total)``.

    ``base_depth`` is the loop nesting the chunk iteration itself needs;
    anything deeper means each element is expensive ("heavy"), which lets
    the runtime use threads even for few elements."""
    from ..transforms.lowering import depth as loop_depth

    if nchunks is None:
      nchunks = self.tmp(RtCall("num_chunks", (total, Const(kind == "reduce", Bool)), I), "nchunks")
      self.nonneg.add(nchunks.uid)
    chunk, start, stop = Var("chunk", I), Var("start", I), Var("stop", I)
    for v in (chunk, start, stop):
      self.nonneg.add(v.uid)
    blk: list = []
    scope = self.new_scope("par")
    with self.in_block(blk, scope, loop=True, par=True):
      body(chunk, start, stop)
      self.emit(ReleaseScope(scope))
    heavy = loop_depth(blk) > base_depth
    if kind != "map":
      work = None  # the chunks of a fold are tied to its partial results: size alone decides
    self.emit(ParLoop(total, nchunks, chunk, start, stop, blk, scope, kind, self.loc(), heavy, work))
    return nchunks

  def unravel(self, flat: Expr, shape: Sequence[Expr]) -> tuple[Expr, ...]:
    """Index tuple of flat position ``flat`` in a C-ordered ``shape``."""
    idx: list[Expr] = []
    rest = flat
    for k in range(len(shape) - 1, 0, -1):
      dim = shape[k]
      q = self.tmp(idiv(rest, dim), "q")
      idx.append(self.tmp(isub(rest, imul(q, dim)), "i"))
      rest = q
    idx.append(rest)
    out = tuple(reversed(idx))
    for v in out:
      if isinstance(v, Var):
        self.nonneg.add(v.uid)
    return out

  def chunk_iter(self, shape: Sequence[Expr], start: Expr, stop: Expr, body, reduction: tuple | None = None) -> None:
    """Visit flat positions ``[start, stop)`` of ``shape`` in order."""
    if len(shape) == 1:

      def flat_body(i: Var) -> None:
        self.upper[i.uid] = shape[0]
        body((i,))

      self.for_range(start, stop, flat_body, simd=True, reduction=reduction)
      return
    inner = shape[-1]
    flat = Var("flat", I)
    self.mutables.add(flat.uid)
    self.nonneg.add(flat.uid)
    self.emit(Assign(flat, start))
    blk: list = []
    scope = self.new_scope("loop")
    with self.in_block(blk, scope, loop=True):
      self.emit(If(cmp("ge", flat, stop), [Break()], []))
      row = self.tmp(idiv(flat, inner), "row")
      j0 = self.tmp(isub(flat, imul(row, inner)), "j0")
      j1 = self.tmp(imin(inner, iadd(j0, isub(stop, flat))), "j1")
      self.nonneg.update((row.uid, j0.uid))
      outer = self.unravel(row, shape[:-1])
      for v, dim in zip(outer, shape[:-1]):
        if isinstance(v, Var):
          self.upper[v.uid] = dim

      def inner_body(j: Var) -> None:
        self.upper[j.uid] = inner
        body(outer + (j,))

      self.for_range(j0, j1, inner_body, simd=True, name="j", reduction=reduction)
      self.emit(Assign(flat, iadd(flat, isub(j1, j0))))
      self.emit(ReleaseScope(scope))
    self.emit(While(blk, scope))

  # ------------------------------------------------------------------- facts

  def _find(self, uid: int) -> int:
    parent = self.facts
    root = uid
    while parent.get(root, root) != root:
      root = parent[root]
    return root

  def _dim_atom(self, e: Expr, _depth: int = 0) -> tuple:
    if isinstance(e, Const) and not isinstance(e.value, bool):
      return ("c", int(e.value))
    if isinstance(e, Var):
      r = self._find(e.uid)
      if _depth < 6:
        d = self.pure_defs.get(e.uid) or self.pure_defs.get(r)
        if isinstance(d, ops.Prim) and len(d.args) == 2 and d.op in ("add", "sub", "max", "min"):
          a0, a1 = d.args
          if d.op == "sub" and isinstance(a1, Const) and not isinstance(a1.value, bool):
            k0, k1 = self._dim_atom(a0, _depth + 1), ("c", -int(a1.value))
            return ("add", tuple(sorted((k0, k1), key=repr)))
          k0, k1 = self._dim_atom(a0, _depth + 1), self._dim_atom(a1, _depth + 1)
          if d.op in ("add", "max", "min"):
            return (d.op, tuple(sorted((k0, k1), key=repr)))
          return (d.op, (k0, k1))
      return ("v", r)
    if _depth < 6 and isinstance(e, ops.Prim) and len(e.args) == 2 and e.op in ("add", "sub", "max", "min"):
      a0, a1 = e.args
      if e.op == "sub" and isinstance(a1, Const) and not isinstance(a1.value, bool):
        k0, k1 = self._dim_atom(a0, _depth + 1), ("c", -int(a1.value))
        return ("add", tuple(sorted((k0, k1), key=repr)))
      k0, k1 = self._dim_atom(a0, _depth + 1), self._dim_atom(a1, _depth + 1)
      if e.op in ("add", "max", "min"):
        return (e.op, tuple(sorted((k0, k1), key=repr)))
      return (e.op, (k0, k1))
    return ("e", id(e))

  def _bcast_leaf_set(self, e: Expr) -> frozenset | None:
    if isinstance(e, Var):
      r = self._find(e.uid)
      hit = self.bcast_leaves.get(e.uid) or self.bcast_leaves.get(r)
      if hit is not None:
        return hit
      return frozenset((self._dim_atom(e),))
    return None

  def dim_equal(self, a: Expr, b: Expr) -> bool:
    if same(a, b):
      return True
    if isinstance(a, Var) and isinstance(b, Var):
      ra, rb = self._find(a.uid), self._find(b.uid)
      if ra == rb:
        return True
      la = self.bcast_leaves.get(a.uid) or self.bcast_leaves.get(ra)
      lb = self.bcast_leaves.get(b.uid) or self.bcast_leaves.get(rb)
      if la is not None and lb is not None and la == lb:
        return True
      if (a.uid in self.pure_defs or ra in self.pure_defs) and (b.uid in self.pure_defs or rb in self.pure_defs):
        return self._dim_atom(a) == self._dim_atom(b)
    return False

  def assume_equal(self, a: Expr, b: Expr) -> None:
    if isinstance(a, Var) and isinstance(b, Var):
      ra, rb = self._find(a.uid), self._find(b.uid)
      if ra != rb:
        self.facts[ra] = rb
      if a.uid in self.not_one or b.uid in self.not_one:
        self.not_one.update((a.uid, b.uid))

  def is_not_one(self, e: Expr, _depth: int = 0) -> bool:
    if isinstance(e, Const):
      return e.value != 1
    if isinstance(e, Var):
      if e.uid in self.not_one:
        return True
      if _depth < 6 and e.uid in self.pure_defs:
        return self.is_not_one(self.pure_defs[e.uid], _depth + 1)
      return False
    if _depth < 6 and isinstance(e, ops.Prim):
      if e.op == "min" and len(e.args) == 2:
        return all(self.is_not_one(a, _depth + 1) and self.is_nonneg(a) for a in e.args)
      if e.op == "max" and len(e.args) == 2:
        a, b = e.args
        if isinstance(b, Const) and b.value == 0:
          return self.is_not_one(a, _depth + 1)
        if isinstance(a, Const) and a.value == 0:
          return self.is_not_one(b, _depth + 1)
      if e.op == "sub" and len(e.args) == 2 and isinstance(e.args[1], Const) and e.args[1].value == 0:
        return self.is_not_one(e.args[0], _depth + 1)
      if e.op == "add" and len(e.args) == 2:
        a, b = e.args
        if isinstance(b, Const) and b.value == 0:
          return self.is_not_one(a, _depth + 1)
        if isinstance(a, Const) and a.value == 0:
          return self.is_not_one(b, _depth + 1)
      if e.op == "select" and len(e.args) == 3:
        return self.is_not_one(e.args[1], _depth + 1) and self.is_not_one(e.args[2], _depth + 1)
    return False

  def is_nonneg(self, e, _depth: int = 0) -> bool:
    if isinstance(e, int):
      return e >= 0
    if isinstance(e, Const):
      return e.value >= 0
    if isinstance(e, Var):
      return e.uid in self.nonneg
    if _depth < 6 and isinstance(e, ops.Prim):
      if e.op in ("add", "mul", "min", "floordiv", "mod") and e.type.kind in "iu":
        if e.op == "min":
          return all(self.is_nonneg(a, _depth + 1) for a in e.args)
        return all(self.is_nonneg(a, _depth + 1) for a in e.args)
      if e.op == "max":
        return any(self.is_nonneg(a, _depth + 1) for a in e.args)
      if e.op == "select":
        return self.is_nonneg(e.args[1], _depth + 1) and self.is_nonneg(e.args[2], _depth + 1)
    if isinstance(e, ops.Cast) and _depth < 6:
      return e.type.kind in "iu" and e.arg.type.kind in "iub" and self.is_nonneg(e.arg, _depth + 1)
    return False

  def proven_less(self, i: Expr, dim: Expr) -> bool:
    """Is ``i < dim`` known from the loop structure?"""
    if isinstance(i, Const) and isinstance(dim, Const):
      return i.value < dim.value
    if isinstance(i, Var):
      bound = self.upper.get(i.uid)
      if bound is not None:
        if self.dim_equal(bound, dim):
          return True
        if isinstance(bound, ops.Prim) and bound.op == "min":
          return any(self.dim_equal(a, dim) for a in bound.args)
    return False

  # ------------------------------------------------------------------- views

  def remap(self, arr: ArrayVal, shape: Sequence[Expr], mapping, consumed: bool = False) -> ArrayVal:
    """General strided view.

    ``mapping[k] = (j, start, step)`` says that source dimension ``k`` is
    indexed by ``start + idx[j] * step`` (or just ``start`` if ``j`` is None).
    """
    shape = tuple(shape)
    arr = self.settle(arr)
    if arr.buf is not None:
      offset = arr.offset
      strides: list[Expr] = [ZERO] * len(shape)
      for (j, start, step), s in zip(mapping, arr.strides):
        offset = iadd(offset, imul(start, s))
        if j is not None:
          strides[j] = iadd(strides[j], imul(step, s))
      out = ArrayVal(
                arr.elt, shape, buf=arr.buf, offset=self.tmp(offset, "off"),
                strides=tuple(self.tmp(s, "stride") for s in strides), roots=arr.roots,
            )  # fmt: skip
      base = arr if arr.contig else arr.base
      if base is not None:
        if (
          len(shape) == base.rank
          and same(out.offset, base.offset)
          and all(a is b for a, b in zip(out.strides, base.strides))
          and all(a is b for a, b in zip(out.shape, base.shape))
        ):
          return base  # e.g. the transpose of a transpose
        out.base = base
      used = [j for j, _, _ in mapping if j is not None]
      non_unit = [k for k, d in enumerate(shape) if not (isinstance(d, Const) and d.value <= 1)]
      out.inj = (
        arr.inj
        and len(used) == len(set(used))
        and all(k in used for k in non_unit)
        and all(isinstance(step, Const) and step.value != 0 for j, _, step in mapping if j is not None)
      )
      out.view_parent = arr
      out.view_spec = ("remap", tuple(mapping))
      out.readonly = arr.readonly
      return out
    if not consumed:
      self.check_fresh(arr)
      if self.loop_depth > arr.depth:
        self._defer_multiuse_conflict(arr, "sliced inside a loop")
        if arr.buf is not None:
          return self.remap(arr, shape, mapping, consumed=True)
      if arr.uses == 0 and self._can_absorb_fresh_producer(arr):
        arr.absorbs_fresh = True
      if self.journal is not None:
        self.journal.append((arr, arr.uses))
      arr.uses += 1
      if arr.uses > 1 and self._is_expensive_delayed(arr):
        self._defer_multiuse_conflict(arr, "used more than once")
        if arr.buf is not None:
          return self.remap(arr, shape, mapping, consumed=True)
    src = arr.fn
    mapping = [(j, self.tmp(start), self.tmp(step)) for j, start, step in mapping]

    def fn(idx):
      return src(tuple(start if j is None else iadd(start, imul(idx[j], step)) for j, start, step in mapping))

    out = self.delayed(arr.elt, shape, fn, roots=arr.roots, cost=arr.cost, origin=arr.origin)
    if out.buf is None:
      out.epoch = arr.epoch
      out.delayed_view_parent = arr
      base_strides = arr.logical_strides if arr.logical_strides is not None else self.c_strides(arr.shape)
      lstrides: list[Expr] = [ZERO] * len(shape)
      for (j, _start, step), s in zip(mapping, base_strides):
        if j is not None:
          lstrides[j] = iadd(lstrides[j], imul(step, s))
      out.logical_strides = tuple(lstrides)
      out.readonly = arr.readonly
    return out

  def settle(self, arr: ArrayVal) -> ArrayVal:
    return arr

  def axis_view(self, arr: ArrayVal, axis: int, i: Expr, consumed: bool = False):
    """``arr`` with ``axis`` fixed at ``i``: a scalar for 1-d arrays, else a view."""
    if arr.rank == 1:
      return self.tmp(self.elem(arr, (i,)), "x")
    mapping = []
    for k in range(arr.rank):
      if k < axis:
        mapping.append((k, ZERO, ONE))
      elif k == axis:
        mapping.append((None, i, ZERO))
      else:
        mapping.append((k - 1, ZERO, ONE))
    return self.remap(arr, arr.shape[:axis] + arr.shape[axis + 1 :], mapping, consumed)

  def transpose(self, arr: ArrayVal, perm: Sequence[int] | None = None) -> ArrayVal:
    if perm is None:
      perm = tuple(reversed(range(arr.rank)))
    if sorted(perm) != list(range(arr.rank)):
      raise self.error(StaticValueError, f"axes {tuple(perm)} don't match array of rank {arr.rank}")
    if tuple(perm) == tuple(range(arr.rank)):
      return arr
    if getattr(self, "_ssa_ad_ctx", None) is not None and arr.buf is None and arr.cost > 2 and arr.rank >= 3:
      arr = self.as_concrete(arr)
    mapping: list = [None] * arr.rank
    for j, k in enumerate(perm):
      mapping[k] = (j, ZERO, ONE)
    return self.remap(arr, tuple(arr.shape[k] for k in perm), mapping)

  def expand_dims(self, arr: ArrayVal, positions: Sequence[int]) -> ArrayVal:
    rank = arr.rank + len(positions)
    positions = sorted(p % rank for p in positions)
    shape: list[Expr] = []
    mapping = []
    for j in range(rank):
      if j in positions:
        shape.append(ONE)
      else:
        mapping.append((j, ZERO, ONE))
        shape.append(arr.shape[len(mapping) - 1])
    return self.remap(arr, shape, mapping)

  def flat_view(self, arr: ArrayVal) -> ArrayVal:
    """1-d C-order view of ``arr`` (copying only if it is strided)."""
    return self.reshape(arr, (self.tmp(iprod(arr.shape), "size"),), checked=True)

  def reshape_view_strides(self, arr: ArrayVal, shape: tuple[Expr, ...], src_strides: tuple[Expr, ...] | None = None):
    """Prove that a reshaped block of adjacent axes has an affine address.

    Unchanged leading and trailing dimensions may have arbitrary strides.
    Within the block, increasing the last logical index must advance by a
    constant physical stride, including across each old axis boundary.
    """
    strides_in = arr.strides if src_strides is None else src_strides
    left = 0
    while left < min(arr.rank, len(shape)) and self.dim_equal(arr.shape[left], shape[left]):
      left += 1
    old_end, new_end = arr.rank, len(shape)
    while min(old_end, new_end) > left and self.dim_equal(arr.shape[old_end - 1], shape[new_end - 1]):
      old_end -= 1
      new_end -= 1
    step, expected = ONE, None
    for axis in reversed(range(left, old_end)):
      dim = arr.shape[axis]
      if isinstance(dim, Const) and dim.value == 1:
        continue
      stride = strides_in[axis]
      if expected is None:
        step = stride
      else:
        actual = self.pure_defs.get(stride.uid, stride) if isinstance(stride, Var) else stride
        if not self.dim_equal(stride, expected) and not same(actual, expected):
          return None
      expected = imul(stride, dim)
    middle = self.c_strides(shape[left:new_end])
    return (*strides_in[:left], *(self.tmp(imul(s, step), "stride") for s in middle), *strides_in[old_end:])

  def _check_view_compatible(self, arr: ArrayVal, shape: tuple[Expr, ...], src_strides: tuple[Expr, ...]) -> None:
    """Emit a runtime check enforcing PyTorch-style contiguous-subspace view compatibility."""
    left = 0
    while left < min(arr.rank, len(shape)) and self.dim_equal(arr.shape[left], shape[left]):
      left += 1
    old_end, new_end = arr.rank, len(shape)
    while min(old_end, new_end) > left and self.dim_equal(arr.shape[old_end - 1], shape[new_end - 1]):
      old_end -= 1
      new_end -= 1
    expected: Expr | None = None
    compat: Expr = ops.TRUE
    for axis in reversed(range(left, old_end)):
      dim = arr.shape[axis]
      if isinstance(dim, Const) and dim.value == 1:
        continue
      stride = src_strides[axis]
      if expected is None:
        expected = imul(stride, dim)
      else:
        if isinstance(dim, Const):
          axis_ok = cmp("eq", stride, expected)
          expected = imul(stride, dim)
        else:
          is_one_d = cmp("eq", dim, 1)
          axis_ok = ops.lor(is_one_d, cmp("eq", stride, expected))
          expected = ops.select(is_one_d, expected, imul(stride, dim))
        compat = ops.land(compat, axis_ok)
    if len(shape) == arr.rank:
      same_shape: Expr = ops.TRUE
      for d1, d2 in zip(arr.shape, shape):
        same_shape = ops.land(same_shape, cmp("eq", d1, d2))
      compat = ops.lor(same_shape, compat)
    self.check(
      compat,
      "RuntimeError",
      "view size is not compatible with input tensor's size and stride "
      "(at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.",
    )

  def reshape(
    self, arr: ArrayVal, shape: Sequence[Expr], checked: bool = False, require_view: bool = False
  ) -> ArrayVal:
    shape = list(shape)
    arr = self.settle(arr)
    # A delayed array with cost >= INF_COST embeds an un-evaluated inner reduction.
    # Merging or splitting non-unit axes wraps its indices in flat div/mod arithmetic,
    # hiding axis-invariance from reduction hoisting (turning O(N*C) into O(N*C^2)).
    # Materializing before reshape preserves reduction hoisting and yields a zero-copy view.
    if (
      arr.buf is None
      and arr.cost >= INF_COST
      and not require_view
      and self.journal is None
      and self._deferred_restart is None
      and arr.depth == self.loop_depth
      and arr.epoch == len(self.stores)
    ):
      old_nu = [d for d in arr.shape if not is_one(d)]
      new_nu = [d for d in shape if not is_one(d)]
      if (
        len(old_nu) != len(new_nu)
        or any(isinstance(d, Const) and d.value == -1 for d in new_nu)
        or not all(self.dim_equal(a, b) for a, b in zip(old_nu, new_nu))
      ):
        arr = self.as_concrete(arr)
    unknown = [k for k, d in enumerate(shape) if isinstance(d, Const) and d.value == -1]
    size = self.tmp(iprod(arr.shape), "size")
    if len(unknown) > 1:
      raise self.error(StaticValueError, "can only specify one unknown dimension")
    if unknown:
      known_dims = [d for k, d in enumerate(shape) if k != unknown[0]]
      known = self.tmp(iprod(known_dims), "known")
      self.check(
                land(cmp("gt", known, 0), cmp("eq", imod(size, imax(known, 1)), 0)),
                "ValueError", "cannot reshape array of size {0} into the requested shape", size,
            )  # fmt: skip
      # When every known dimension matches a distinct factor of arr.shape (e.g.
      # (B, T, C).reshape((-1, C))), the inferred axis is the exact product of
      # the remaining factors rather than an opaque floor-division by C.
      rem_factors = list(arr.shape)
      matched_all = True
      for kd in known_dims:
        hit = next((idx for idx, ad in enumerate(rem_factors) if self.dim_equal(ad, kd)), None)
        if (
          hit is None
          and isinstance(kd, Const)
          and isinstance(kd.value, int)
          and kd.value > 1
          and self.options.shape_specialization
        ):
          # When reshaping against a compile-time constant (e.g. `logits.reshape(-1, self.vocab)`)
          # that matches a dynamic parameter axis at runtime, specialize that axis into the cache key
          # so the reshape remains a zero-divmod view and enables Cut Cross-Entropy / BLAS fusion.
          cand = [
            ad
            for ad in rem_factors
            if isinstance(ad, Var) and ad.uid in self.param_origin and self.dim_samples.get(ad.uid) == kd.value
          ]
          if len(cand) == 1:
            self.require_static(cand[0], "reshape dimension")
        if hit is None:
          matched_all = False
          break
        rem_factors.pop(hit)
      if matched_all:
        shape[unknown[0]] = self.tmp(iprod(rem_factors), "dim")
      else:
        shape[unknown[0]] = self.tmp(idiv(size, imax(known, 1)), "dim")
      self.nonneg.add(shape[unknown[0]].uid) if isinstance(shape[unknown[0]], Var) else None
    elif not checked:
      shape = list(self.check_dims(shape))
      new_size = iprod(shape)
      if not same(new_size, size):
        self.check(
                    cmp("eq", new_size, size), "ValueError",
                    "cannot reshape array of size {0} into a shape of size {1}", size, new_size,
                )  # fmt: skip
    shape_t = tuple(self.tmp(d, "dim") for d in shape)
    if len(shape_t) == arr.rank and all(self.dim_equal(a, b) for a, b in zip(shape_t, arr.shape)):
      return arr
    if arr.buf is not None:
      strides = self.c_strides(shape_t) if arr.contig else self.reshape_view_strides(arr, shape_t)
      if strides is not None:
        out = ArrayVal(
          arr.elt, shape_t, buf=arr.buf, offset=arr.offset, strides=strides, roots=arr.roots, contig=arr.contig
        )
        out.inj = arr.inj
        out.view_parent = arr
        out.view_spec = ("reshape", tuple(arr.shape), shape_t)
        out.readonly = arr.readonly
        return out
      if require_view:
        self._check_view_compatible(arr, shape_t, arr.strides)
    delayed_view_strides = None
    is_delayed_view = False
    if arr.buf is None:
      if arr.logical_strides is None:
        is_delayed_view = True
      else:
        delayed_view_strides = self.reshape_view_strides(arr, shape_t, src_strides=arr.logical_strides)
        is_delayed_view = delayed_view_strides is not None
        if require_view and not is_delayed_view:
          self._check_view_compatible(arr, shape_t, arr.logical_strides)
    # general case: index arithmetic over the source (copies when stored into)
    self.consume(arr)
    src_shape = arr.shape
    flat_access = arr.flat_fn is not None
    new_strides = self.c_strides(shape_t)

    def fn(idx):
      flat: Expr = ZERO
      for i, s in zip(idx, new_strides):
        flat = iadd(flat, imul(i, s))
      flat = self.tmp(flat, "flat")
      if flat_access:
        return self.flat_elem(arr, flat)
      return self.elem(arr, self.unravel(flat, src_shape)) if src_shape else self.elem(arr, ())

    out = self.delayed(
      arr.elt,
      shape_t,
      fn,
      roots=self.get_roots(arr),
      cost=arr.cost + (0 if flat_access else 2 * arr.rank),
      origin=arr.origin,
    )
    if out.buf is None:
      if flat_access:
        out.flat_fn = lambda offset: self.flat_elem(arr, offset)
      if is_delayed_view:
        out.delayed_view_parent = arr
        out.logical_strides = delayed_view_strides
    return out

  # ------------------------------------------------------------ broadcasting

  def broadcast_dim(self, a: Expr, b: Expr, what: str = "operands") -> Expr:
    if self.dim_equal(a, b):
      return a
    if isinstance(a, Const) and a.value == 1:
      return b
    if isinstance(b, Const) and b.value == 1:
      return a
    if isinstance(a, Const) and isinstance(b, Const):
      raise self.error(
        TypeInferenceError,
        f"{what} could not be broadcast together: dimensions {a.value} and {b.value} differ",
      )
    msg = what + " could not be broadcast together: dimensions {0} and {1} differ"
    if self.is_not_one(a) and self.is_not_one(b):
      self.check(cmp("eq", a, b), "ValueError", msg, a, b)
      self.assume_equal(a, b)
      return a
    la = self._bcast_leaf_set(a)
    lb = self._bcast_leaf_set(b)
    if la is not None and lb is not None:
      merged = la | lb
      if merged == la:
        return a
      if merged == lb:
        return b
      hit = self.bcast_by_leaves.get(merged)
      if hit is not None:
        res_v, blk_id = hit
        if blk_id == id(self.block) or blk_id in self._enclosing_blocks:
          return res_v
    ok = lor(cmp("eq", a, b), lor(cmp("eq", a, 1), cmp("eq", b, 1)))
    self.check(ok, "ValueError", msg, a, b)
    if isinstance(a, Const) and not isinstance(a.value, bool) and a.value != 1:
      return a
    if isinstance(b, Const) and not isinstance(b.value, bool) and b.value != 1:
      return b
    res = self.tmp(ops.select(cmp("eq", a, 1), b, a), "dim")
    if isinstance(res, Var):
      if self.is_nonneg(a) and self.is_nonneg(b):
        self.nonneg.add(res.uid)
      if la is not None and lb is not None:
        merged = la | lb
        self.bcast_leaves[res.uid] = merged
        self.bcast_by_leaves[merged] = (res, id(self.block))
    return res

  def broadcast_shapes(self, shapes: Sequence[Sequence[Expr]], what: str = "operands") -> tuple[Expr, ...]:
    rank = max(len(s) for s in shapes)
    out: list[Expr] = []
    for d in range(rank):
      dim: Expr | None = None
      for s in shapes:
        k = d - (rank - len(s))
        if k < 0:
          continue
        dim = s[k] if dim is None else self.broadcast_dim(dim, s[k], what)
      out.append(dim)  # type: ignore[arg-type]
    return tuple(out)

  def broadcast_to(
    self, arr: ArrayVal, shape: Sequence[Expr], consumed: bool = False, check: bool = False, what: str = ""
  ) -> ArrayVal:
    """View ``arr`` as ``shape`` (dims already known compatible unless ``check``)."""
    shape = tuple(shape)
    lead = len(shape) - arr.rank
    if lead < 0:
      raise self.error(
        TypeInferenceError,
        f"cannot broadcast a {arr.rank}-dimensional array to {len(shape)} dimensions {what}".rstrip(),
      )
    mapping = []
    identity = lead == 0
    expanded = any(not (isinstance(shape[k], Const) and shape[k].value == 1) for k in range(lead))
    for k, d in enumerate(arr.shape):
      r = shape[k + lead]
      if self.dim_equal(d, r):
        mapping.append((k + lead, ZERO, ONE))
        continue
      identity = False
      if isinstance(d, Const) and d.value == 1:
        if not (isinstance(r, Const) and r.value == 1):
          expanded = True
        mapping.append((None, ZERO, ZERO))
        continue
      if check:
        if isinstance(d, Const) and isinstance(r, Const):
          raise self.error(
            TypeInferenceError,
            f"could not broadcast array with dimension {d.value} to dimension {r.value} {what}".rstrip(),
          )
        self.check(
                    lor(cmp("eq", d, r), cmp("eq", d, 1)), "ValueError",
                    "could not broadcast input array with dimension {0} to dimension {1} " + what, d, r,
                )  # fmt: skip
      if self.is_not_one(d):
        self.assume_equal(d, r)
        mapping.append((k + lead, ZERO, ONE))
      else:
        mult = self.tmp(ops.select(cmp("eq", d, 1), ZERO, ONE), "bmul")
        mapping.append((k + lead, ZERO, mult))
    if identity:
      return arr
    # Materialize expensive delayed expressions (e.g. transcendental chains like
    # ``exp(-r2) / sqrt(r2)``) before expanding them across a broadcast axis so
    # each element is evaluated once instead of once per broadcast slice (and
    # reverse-mode AD can reuse the materialized value without recomputing it).
    if expanded and arr.buf is None and 4 <= arr.cost < INF_COST and self.journal is None and self.par_depth == 0:
      if not consumed:
        self.consume(arr)
      mat = self.alloc_array(arr.elt, arr.shape, label="bcast")
      self.fill(mat, arr)
      arr = mat
      consumed = True
    return self.remap(arr, shape, mapping, consumed=consumed)

  def elementwise(self, args: Sequence[Any], fn: Callable[..., Expr], elt: ScalarType, cost: int = 1) -> ArrayVal:
    """Delayed array computing ``fn(*elements)`` over the broadcast of ``args``.

    ``args`` mixes arrays and scalar expressions; scalars are passed through.
    """
    return self.elementwise_plain(args, fn, elt, cost)

  def elementwise_plain(self, args: Sequence[Any], fn: Callable[..., Expr], elt: ScalarType, cost: int = 1) -> ArrayVal:
    arrays = [a for a in args if isinstance(a, ArrayVal)]
    shape = self.broadcast_shapes([a.shape for a in arrays])
    adapted: list[Any] = []
    total_cost = cost
    roots: Any = frozenset()
    reads: list[ArrayVal] | None = []
    for a in args:
      if isinstance(a, ArrayVal):
        self.consume(a)
        b = self.broadcast_to(a, shape, consumed=True)
        adapted.append(b)
        total_cost += b.cost
        roots = self.union_roots(roots, self.get_roots(b))
        if reads is not None:
          if b.buf is not None:
            reads.append(b)
          elif b.reads is not None and b is a:
            reads.extend(b.reads)
          else:
            reads = None
      else:
        adapted.append(self.tmp(a))

    def at(idx):
      return fn(*[self.elem(a, idx) if isinstance(a, ArrayVal) else a for a in adapted])

    out = self.delayed(elt, shape, at, roots=roots, cost=total_cost, reads=None if reads is None else tuple(reads))
    if out.buf is None and all(a.contig or a.flat_fn is not None for a in adapted if isinstance(a, ArrayVal)):
      # Broadcast and strided views retain their coordinate accessors. For a
      # contiguous pointwise expression every leaf has the same logical offset.
      out.flat_fn = lambda offset: fn(*[self.flat_elem(a, offset) if isinstance(a, ArrayVal) else a for a in adapted])
    return out

  def cast_array(self, arr: ArrayVal, elt: ScalarType) -> ArrayVal:
    elt = elt.strong
    if arr.elt is elt:
      return arr
    return self.elementwise([arr], lambda x: ops.cast(x, elt), elt, cost=0)

  # ---------------------------------------------------------------- indexing

  def index_error(self, axis: int):
    return ("IndexError", f"index {{0}} is out of bounds for axis {axis} with size {{1}}")

  def normalize_index(self, i: Expr, dim: Expr, axis: int = 0) -> Expr:
    """Wrap a possibly negative index and bounds-check it."""
    t = i.type
    if not isinstance(t, ScalarType) or t.kind not in "iu":
      raise self.error(
        TypeInferenceError,
        f"only integers, slices, `...`, None and integer or boolean arrays are valid indices (got {describe(i)})",
      )
    src = i.arg if (isinstance(i, Cast) and i.type is I and isinstance(i.arg.type, ScalarType)) else i
    st = src.type
    if isinstance(st, ScalarType) and st.kind == "b":
      unsigned_upper: int | None = 1
    elif isinstance(st, ScalarType) and st.kind == "u" and st.bits < 64:
      unsigned_upper = (1 << st.bits) - 1
    else:
      unsigned_upper = None
    i = ops.cast(i, I)
    exc, msg = self.index_error(axis)
    if isinstance(i, Const):
      if isinstance(dim, Const):
        if not -dim.value <= i.value < dim.value:
          raise self.error(
            StaticValueError,
            f"index {i.value} is out of bounds for axis {axis} with size {dim.value}",
          )
        return Const(i.value % dim.value, I)
      if i.value < 0:
        if self.options.bounds_check:
          self.check(cmp("ge", dim, -i.value), exc, msg, i, dim)
        return self.tmp(iadd(dim, i), "i")
      if self.options.bounds_check:
        self.check(cmp("lt", i, dim), exc, msg, i, dim)
      return i
    i = self.tmp(i, "i")
    if unsigned_upper is not None and isinstance(i, Var):
      self.nonneg.add(i.uid)
    if self.is_nonneg(i):
      in_bounds = (unsigned_upper is not None and isinstance(dim, Const) and dim.value > unsigned_upper) or (
        self.proven_less(i, dim)
      )
      if self.options.bounds_check and not in_bounds:
        self.check(cmp("lt", i, dim), exc, msg, i, dim)
      return i
    wrapped = self.tmp(ops.select(cmp("lt", i, 0), iadd(i, dim), i), "i")
    if self.options.bounds_check:
      self.check(land(cmp("ge", wrapped, 0), cmp("lt", wrapped, dim)), exc, msg, i, dim)
    if isinstance(wrapped, Var):
      self.nonneg.add(wrapped.uid)
    return wrapped

  def _slice_bound(self, v, dim: Expr, lo, hi_is_dim: bool) -> Expr:
    """Clamp a slice bound the way ``slice.indices`` does (positive step:
    into [0, dim]; negative step: into [-1, dim - 1])."""
    v = ops.cast(self.as_index(v, "slice bounds"), I)
    if isinstance(v, Const):
      if v.value >= 0:
        return imin(v, dim) if hi_is_dim else imin(v, isub(dim, 1))
      w = iadd(dim, v)
      return imax(w, lo)
    v = self.tmp(v)
    if self.is_nonneg(v):
      return imin(v, dim) if hi_is_dim else imin(v, isub(dim, 1))
    w = ops.select(cmp("lt", v, 0), iadd(v, dim), v)
    hi = dim if hi_is_dim else isub(dim, 1)
    return imin(imax(w, lo), hi)

  def slice_params(self, sl: slice, dim: Expr) -> tuple[Expr, Expr, Expr]:
    """``(start, step, length)`` of ``sl`` applied to a dimension of size ``dim``."""
    step = ONE if sl.step is None else ops.cast(self.as_index(sl.step, "slice step"), I)
    if isinstance(step, Const):
      if step.value == 0:
        raise self.error(StaticValueError, "slice step cannot be zero")
      if step.value > 0:
        start = ZERO if sl.start is None else self._slice_bound(sl.start, dim, ZERO, True)
        stop = dim if sl.stop is None else self._slice_bound(sl.stop, dim, ZERO, True)
        if sl.start is None and sl.stop is None and step.value == 1:
          return ZERO, ONE, dim
        if (
          step.value == 1
          and sl.stop is None
          and isinstance(start, ops.Prim)
          and start.op == "min"
          and len(start.args) == 2
          and isinstance(start.args[0], Const)
          and not isinstance(start.args[0].value, bool)
          and start.args[0].value >= 0
          and same(start.args[1], dim)
          and self.is_nonneg(dim)
        ):
          # Canonicalize ``x[k:]`` length to ``max(dim - k, 0)``, matching ``x[:-k]``.
          k_off = int(start.args[0].value)
          length = dim if k_off == 0 else imax(iadd(dim, Const(-k_off, I)), ZERO)
        else:
          dist = self.tmp(isub(stop, start), "dist")
          if step.value == 1:
            length = dist if sl.start is None else imax(dist, 0)
          else:
            length = ops.select(cmp("gt", dist, ZERO), iadd(idiv(isub(dist, ONE), step), ONE), ZERO)
        length = self.tmp(length, "len")
      else:
        neg = Const(-1, I)
        start = isub(dim, 1) if sl.start is None else self._slice_bound(sl.start, dim, neg, False)
        if sl.start is None and sl.stop is None and step.value == -1:
          return self.tmp(start, "start"), step, dim
        stop = neg if sl.stop is None else self._slice_bound(sl.stop, dim, neg, False)
        dist = self.tmp(isub(start, stop), "dist")
        mag = Const(-step.value, I)
        length = self.tmp(ops.select(cmp("gt", dist, ZERO), iadd(idiv(isub(dist, ONE), mag), ONE), ZERO), "len")
      if isinstance(length, Var):
        self.nonneg.add(length.uid)
      return self.tmp(start, "start"), step, length
    # step sign only known at run time
    step = self.tmp(step, "step")
    self.check(cmp("ne", step, 0), "ValueError", "slice step cannot be zero")
    pos = cmp("gt", step, 0)
    neg1 = Const(-1, I)
    if sl.start is None:
      start = ops.select(pos, ZERO, isub(dim, 1))
    else:
      start = ops.select(
        pos, self._slice_bound(sl.start, dim, ZERO, True), self._slice_bound(sl.start, dim, neg1, False)
      )
    if sl.stop is None:
      stop = ops.select(pos, dim, neg1)
    else:
      stop = ops.select(pos, self._slice_bound(sl.stop, dim, ZERO, True), self._slice_bound(sl.stop, dim, neg1, False))
    start, stop = self.tmp(start, "start"), self.tmp(stop, "stop")
    mag = self.tmp(ops.select(pos, step, isub(0, step)), "mag")
    dist = self.tmp(ops.select(pos, isub(stop, start), isub(start, stop)), "dist")
    length = self.tmp(ops.select(cmp("gt", dist, ZERO), iadd(idiv(isub(dist, ONE), mag), ONE), ZERO), "len")
    if isinstance(length, Var):
      self.nonneg.add(length.uid)
    return start, step, length

  def _expand_index(self, arr: ArrayVal, index) -> list:
    items = list(index) if isinstance(index, tuple) else [index]
    n_real = sum(1 for it in items if it is not None and it is not Ellipsis and not self._is_mask(it))
    n_real += sum(it.rank for it in items if self._is_mask(it))
    if sum(1 for it in items if it is Ellipsis) > 1:
      raise self.error(StaticValueError, "an index can only have a single ellipsis ('...')")
    if n_real > arr.rank:
      raise self.error(
        StaticValueError,
        f"too many indices for array: array is {arr.rank}-dimensional, but {n_real} were indexed",
      )
    fill = [slice(None)] * (arr.rank - n_real)
    if Ellipsis in [it for it in items if it is Ellipsis]:
      k = next(i for i, it in enumerate(items) if it is Ellipsis)
      items[k : k + 1] = fill
    else:
      items += fill
    return items

  @staticmethod
  def _is_mask(it) -> bool:
    return isinstance(it, ArrayVal) and it.elt.kind == "b"

  def _basic_plan(self, arr: ArrayVal, items: list):
    shape: list[Expr] = []
    mapping = []
    k = 0  # source dimension
    for it in items:
      if it is None:
        shape.append(ONE)
        continue
      dim = arr.shape[k]
      if isinstance(it, slice):
        start, step, length = self.slice_params(it, dim)
        mapping.append((len(shape), start, step))
        shape.append(length)
      else:
        mapping.append((None, self.normalize_index(self.as_index(it, "indices"), dim, k), ZERO))
      k += 1
    return shape, mapping

  def _ellipsis_separates_advanced(self, index) -> bool:
    """True when an explicit ``...`` sits between two advanced-index items."""
    raw = list(index) if isinstance(index, tuple) else [index]
    ell_pos = next((i for i, it in enumerate(raw) if it is Ellipsis), None)
    if ell_pos is None:
      return False

    def _is_adv(it) -> bool:
      return not isinstance(it, slice) and it is not None and it is not Ellipsis

    return any(_is_adv(it) for it in raw[:ell_pos]) and any(_is_adv(it) for it in raw[ell_pos + 1 :])

  def getitem(self, arr: ArrayVal, index):
    had_ellipsis = index is Ellipsis or (isinstance(index, tuple) and any(it is Ellipsis for it in index))
    ellipsis_sep = self._ellipsis_separates_advanced(index)
    items = self._expand_index(arr, index)
    had_0d_int_array = any(isinstance(it, ArrayVal) and it.rank == 0 and it.elt.kind in "iu" for it in items)
    items = [
      self.elem(it, ()) if isinstance(it, ArrayVal) and it.rank == 0 and it.elt.kind != "b" else it for it in items
    ]
    if any(isinstance(it, ArrayVal) for it in items):
      shape, src_index, base = self._fancy_plan(arr, items, ellipsis_separated=ellipsis_sep)
      # Indirect gathers incur random memory accesses + bounds checks; under AD, reusing a
      # lazy gather duplicates its Scatter backward passes, so mark its cost above CHEAP_COST
      # (single-use gathers like CCE `logits[i, tgt[i]]` stay lazy; multi-use gathers like
      # `wte[tokens]` materialize once on reuse!).
      cost = base.cost + (CHEAP_COST + 1 if getattr(self, "_ssa_ad_ctx", None) is not None else 2)
      index_roots = [self.get_roots(it) for it in items if isinstance(it, ArrayVal)]
      return self.delayed(
                arr.elt, shape, lambda idx: self.elem(base, src_index(idx)),
                roots=self.union_roots(self.get_roots(base), *index_roots), cost=cost,
            )  # fmt: skip
    shape, mapping = self._basic_plan(arr, items)
    if not shape and not had_ellipsis and all(j is None for j, _, _ in mapping) and arr.rank > 0:
      idx = tuple(start for _, start, _ in mapping)
      if arr.buf is None:
        self.check_fresh(arr)
        if self.loop_depth > arr.depth:
          # A second delayed operand may be indexed later in this loop.
          # Discover its origin before restarting, using the same bounds and
          # speculative-rollback rules as repeated whole-array consumption.
          self._defer_multiuse_conflict(arr, "indexed inside a loop")
      return self.tmp(self.elem(arr, idx), "x")
    if arr.rank == 0 and not shape and not had_ellipsis:
      return self.tmp(self.elem(arr, ()), "x")
    if (
      len(shape) == arr.rank
      and all(j == k and is_zero(start) and is_one(step) for k, (j, start, step) in enumerate(mapping))
      and all(a is b for a, b in zip(shape, arr.shape))
    ):
      out = arr  # x[:], x[...]: same view
    else:
      out = self.remap(arr, shape, mapping)
    if had_0d_int_array:
      # Indexing with a 0-d integer ndarray is advanced indexing in NumPy and
      # always returns a copy rather than a view aliasing ``arr``.
      self.consume(out)
      return self.delayed(
        out.elt,
        out.shape,
        lambda idx, _r=out: self.elem(_r, idx),
        roots=self.get_roots(out),
        cost=out.cost,
      )
    return out

  def setitem(self, arr: ArrayVal, index, value) -> None:
    if arr.readonly:
      raise self.error(StaticValueError, "assignment destination is read-only")
    self.force_inplace(arr)
    ellipsis_sep = self._ellipsis_separates_advanced(index)
    self._flush_gather_checks_for(arr)
    items = self._expand_index(arr, index)
    items = [
      self.elem(it, ()) if isinstance(it, ArrayVal) and it.rank == 0 and it.elt.kind != "b" else it for it in items
    ]
    if any(isinstance(it, ArrayVal) for it in items):
      shape, src_index, base = self._fancy_plan(arr, items, for_store=True, ellipsis_separated=ellipsis_sep)
      if isinstance(value, ArrayVal):
        value = self.broadcast_to(self.as_concrete(value), shape, check=True, what="in indexed assignment")
      else:
        value = self.tmp(ops.cast(self.as_scalar(value, "assigned value"), arr.elt))
      self.record_store(arr)

      def body(idx):
        v = self.elem(value, idx) if isinstance(value, ArrayVal) else value
        dst_idx = tuple(src_index(idx))
        st = Store(base.buf, self.index_expr(base, dst_idx), ops.cast(v, arr.elt))
        self.ssa_emitter.record_store(st, base, dst_idx)
        self.emit(st)

      self.loop_nest(shape, body, parallel=False)
      return
    shape, mapping = self._basic_plan(arr, items)
    if not shape and (arr.rank == 0 or all(j is None for j, _, _ in mapping)):
      idx = tuple(start for _, start, _ in mapping)
      if isinstance(value, ArrayVal):
        if value.rank != 0:
          raise self.error(
            TypeInferenceError,
            f"cannot assign {describe(value)} to a single element (setting an array element with a sequence)",
          )
        value = self.elem(value, ())
      v = ops.cast(self.as_scalar(value, "assigned value"), arr.elt)
      pos = self.tmp(self.index_expr(arr, idx), "pos")
      st = Store(arr.buf, pos, v)
      self.ssa_emitter.record_store(st, arr, tuple(idx))
      self.emit(st)
      self.record_store(arr)
      return
    dest = self.remap(arr, shape, mapping)
    self.store_array(dest, value)

  def safe_inplace(self, dest: ArrayVal, src: ArrayVal) -> bool:
    """True if evaluating ``src`` element by element while writing ``dest``
    is safe: every array it reads either cannot alias ``dest`` or is the
    very same view."""
    droots = self.get_roots(dest)
    if not self.may_alias(self.get_roots(src), droots):
      return True
    reads = (src,) if src.buf is not None else src.reads
    if reads is None:
      return False
    for r in reads:
      if not self.may_alias(self.get_roots(r), droots):
        continue
      identical = (
                r.buf is dest.buf and r.rank == dest.rank and same(r.offset, dest.offset)
                and all(same(a, b) for a, b in zip(r.strides, dest.strides))
            )  # fmt: skip
      if not identical:
        return False
    return True

  def _same_view(self, a: ArrayVal, b: ArrayVal) -> bool:
    return (
      a.buf is b.buf
      and a.rank == b.rank
      and same(a.offset, b.offset)
      and all(same(x, y) for x, y in zip(a.strides, b.strides))
    )

  def _strip_leading_ones(self, dest: ArrayVal, value: ArrayVal) -> ArrayVal:
    if value.rank > dest.rank:
      # NumPy allows leading length-1 dimensions on the right-hand side
      lead = value.rank - dest.rank
      for d in value.shape[:lead]:
        if isinstance(d, Const) and d.value != 1:
          raise self.error(
            TypeInferenceError,
            f"could not broadcast {describe(value)} into a {dest.rank}-dimensional destination",
          )
        self.check(cmp("eq", d, 1), "ValueError", "could not broadcast input array into the destination shape")
      value = self.remap(
        value,
        value.shape[lead:],
        [(None, ZERO, ZERO)] * lead + [(k, ZERO, ONE) for k in range(dest.rank)],
      )
    return value

  def _safe_complex_rhs(self, re_dest: ArrayVal, im_dest: ArrayVal, src: ArrayVal) -> bool:
    """True if evaluating ``src`` element-by-element while writing both
    ``re_dest`` and ``im_dest`` in one fused loop is free of cross-index
    aliasing."""
    rroots = self.get_roots(re_dest)
    iroots = self.get_roots(im_dest)
    sroots = self.get_roots(src)
    alias_re = self.may_alias(sroots, rroots)
    alias_im = self.may_alias(sroots, iroots)
    if not alias_re and not alias_im:
      return True
    reads = (src,) if src.buf is not None else src.reads
    if reads is None:
      return False
    for r in reads:
      a_re = self.may_alias(self.get_roots(r), rroots)
      a_im = self.may_alias(self.get_roots(r), iroots)
      if not a_re and not a_im:
        continue
      if a_re and not self._same_view(r, re_dest):
        return False
      if a_im and not self._same_view(r, im_dest):
        return False
    return True

  def store_array(self, dest: ArrayVal, value) -> None:
    """``dest[...] = value`` with NumPy broadcasting and overlap semantics."""
    self.store_array_plain(dest, value)

  def store_array_plain(self, dest: ArrayVal, value) -> None:
    if dest.readonly:
      raise self.error(StaticValueError, "assignment destination is read-only")
    self._flush_gather_checks_for(dest)
    if isinstance(value, ArrayVal):
      value = self._strip_leading_ones(dest, value)
      if not self.safe_inplace(dest, value):
        value = self.materialize(value, "tmp")
      else:
        self.consume(value)
      value = self.broadcast_to(value, dest.shape, consumed=True, check=True, what="in assignment")
    else:
      value = self.as_scalar(value, "assigned value")
    self.fill(dest, value)
    self.record_store(dest)

  def store_complex_array(self, re_dest: ArrayVal, im_dest: ArrayVal, re_val, im_val) -> None:
    """Store ``(re_val, im_val)`` into ``(re_dest, im_dest)`` atomically.

    Evaluates both real and imaginary elements before writing either component
    (in a single fused loop when aliasing permits, or after materializing any
    cross-index-aliasing RHS component).
    """
    if re_dest.readonly or im_dest.readonly:
      raise self.error(StaticValueError, "assignment destination is read-only")
    self._flush_gather_checks_for(re_dest)
    self._flush_gather_checks_for(im_dest)
    dests_disjoint = not self.may_alias(self.get_roots(re_dest), self.get_roots(im_dest))
    can_fuse_pair = dests_disjoint and re_dest.inj and im_dest.inj

    if isinstance(re_val, ArrayVal):
      re_val = self._strip_leading_ones(re_dest, re_val)
      if not can_fuse_pair or not self._safe_complex_rhs(re_dest, im_dest, re_val):
        re_val = self.materialize(re_val, "tmp")
      else:
        self.consume(re_val)
      re_val = self.broadcast_to(re_val, re_dest.shape, consumed=True, check=True, what="in assignment")
    else:
      re_val = self.tmp(ops.cast(self.as_scalar(re_val, "assigned value"), re_dest.elt))

    if isinstance(im_val, ArrayVal):
      im_val = self._strip_leading_ones(im_dest, im_val)
      if not can_fuse_pair or not self._safe_complex_rhs(re_dest, im_dest, im_val):
        im_val = self.materialize(im_val, "tmp")
      else:
        self.consume(im_val)
      im_val = self.broadcast_to(im_val, im_dest.shape, consumed=True, check=True, what="in assignment")
    else:
      im_val = self.tmp(ops.cast(self.as_scalar(im_val, "assigned value"), im_dest.elt))

    if not dests_disjoint:
      self.fill(re_dest, re_val)
      self.record_store(re_dest)
      self.fill(im_dest, im_val)
      self.record_store(im_dest)
      return

    re_elt, im_elt = re_dest.elt, im_dest.elt

    def body(idx):
      rv = self.tmp(ops.cast(self.elem(re_val, idx), re_elt)) if isinstance(re_val, ArrayVal) else re_val
      iv = self.tmp(ops.cast(self.elem(im_val, idx), im_elt)) if isinstance(im_val, ArrayVal) else im_val
      st_re = Store(re_dest.buf, self.index_expr(re_dest, idx), rv)
      self.ssa_emitter.record_store(st_re, re_dest, tuple(idx))
      self.emit(st_re)
      st_im = Store(im_dest.buf, self.index_expr(im_dest, idx), iv)
      self.ssa_emitter.record_store(st_im, im_dest, tuple(idx))
      self.emit(st_im)

    self.loop_nest(re_dest.shape, body, parallel=True)
    self.record_store(re_dest)
    self.record_store(im_dest)

  def setitem_complex(self, re_arr: ArrayVal, im_arr: ArrayVal, index, re_val, im_val) -> None:
    """Indexed assignment ``z[index] = (re_val, im_val)`` reading both parts
    before mutating either component."""
    if re_arr.readonly or im_arr.readonly:
      raise self.error(StaticValueError, "assignment destination is read-only")
    self.force_inplace(re_arr)
    self.force_inplace(im_arr)
    self._flush_gather_checks_for(re_arr)
    self._flush_gather_checks_for(im_arr)
    items = self._expand_index(re_arr, index)
    items = [
      self.elem(it, ()) if isinstance(it, ArrayVal) and it.rank == 0 and it.elt.kind != "b" else it for it in items
    ]
    if any(isinstance(it, ArrayVal) for it in items):
      # Materialize any RHS component that could alias either destination
      # before either array is mutated.
      if isinstance(re_val, ArrayVal):
        if re_val.buf is None or self.may_alias(self.get_roots(re_val), self.get_roots(im_arr)):
          re_val = self.materialize(re_val, "tmp")
      if isinstance(im_val, ArrayVal):
        if im_val.buf is None or self.may_alias(self.get_roots(im_val), self.get_roots(re_arr)):
          im_val = self.materialize(im_val, "tmp")
      self.setitem(re_arr, index, re_val)
      self.setitem(im_arr, index, im_val)
      return
    shape, mapping = self._basic_plan(re_arr, items)
    if not shape and (re_arr.rank == 0 or all(j is None for j, _, _ in mapping)):
      idx = tuple(start for _, start, _ in mapping)
      if isinstance(re_val, ArrayVal):
        if re_val.rank != 0:
          raise self.error(
            TypeInferenceError,
            f"cannot assign {describe(re_val)} to a single element (setting an array element with a sequence)",
          )
        re_val = self.elem(re_val, ())
      if isinstance(im_val, ArrayVal):
        if im_val.rank != 0:
          raise self.error(
            TypeInferenceError,
            f"cannot assign {describe(im_val)} to a single element (setting an array element with a sequence)",
          )
        im_val = self.elem(im_val, ())
      rv = self.tmp(ops.cast(self.as_scalar(re_val, "assigned value"), re_arr.elt))
      iv = self.tmp(ops.cast(self.as_scalar(im_val, "assigned value"), im_arr.elt))
      pos_re = self.tmp(self.index_expr(re_arr, idx), "pos")
      pos_im = self.tmp(self.index_expr(im_arr, idx), "pos")
      st_re = Store(re_arr.buf, pos_re, rv)
      self.ssa_emitter.record_store(st_re, re_arr, tuple(idx))
      self.emit(st_re)
      st_im = Store(im_arr.buf, pos_im, iv)
      self.ssa_emitter.record_store(st_im, im_arr, tuple(idx))
      self.emit(st_im)
      self.record_store(re_arr)
      self.record_store(im_arr)
      return
    re_dest = self.remap(re_arr, shape, mapping)
    im_dest = self.remap(im_arr, shape, mapping)
    self.store_complex_array(re_dest, im_dest, re_val, im_val)

  def _emit_gather_check_loop(self, rec: _GatherCheck) -> None:
    def check_body(sub):
      for idx_arr, dim, axis in rec.specs:
        self.normalize_index(self.elem(idx_arr, sub), dim, axis)

    self.loop_nest(rec.ishape, check_body, parallel=True)

  def _emit_gather_check(self, rec: _GatherCheck) -> None:
    if rec.satisfied:
      if not rec.guard_dims:
        return
      any_zero = ops.FALSE
      for d in rec.guard_dims:
        any_zero = ops.lor(any_zero, cmp("eq", d, 0))
      then_blk: list = []
      with self.in_block(then_blk):
        self._emit_gather_check_loop(rec)
      self.emit(If(any_zero, then_blk, []))
      return
    self._emit_gather_check_loop(rec)

  def _flush_gather_checks_for(self, arr: ArrayVal) -> None:
    """Flush any pending gather bounds checks whose index arrays may alias ``arr``."""
    pending = getattr(self, "_pending_gather_checks", None)
    if not pending:
      return
    droots = self.get_roots(arr)
    cur_blk_id = id(self.block)
    remaining: list[_GatherCheck] = []
    to_flush: list[_GatherCheck] = []
    for rec in pending:
      if (
        not (rec.satisfied and not rec.guard_dims)
        and cur_blk_id not in rec.satisfied_blocks
        and self.may_alias(rec.roots, droots)
      ):
        to_flush.append(rec)
        # If the check belongs to an outer block (we are in an inner branch),
        # keep it pending for sibling paths; otherwise mark it satisfied.
        if rec.block is not self.block:
          remaining.append(rec)
      else:
        remaining.append(rec)
    if not to_flush:
      return
    self._pending_gather_checks = remaining
    for rec in to_flush:
      self._emit_gather_check(rec)
      if rec.block is self.block:
        rec.satisfied = True
        rec.guard_dims = ()
      else:
        rec.satisfied_blocks.add(cur_blk_id)

  def _flush_gather_checks_list(self, recs: list[_GatherCheck], blk: list) -> None:
    """Flush any still-unsatisfied gather checks in ``recs`` into ``blk``."""
    blk_id = id(blk)
    unsatisfied = [
      rec for rec in recs if not (rec.satisfied and not rec.guard_dims) and blk_id not in rec.satisfied_blocks
    ]
    if not unsatisfied:
      return
    trailing = blk.pop() if blk and isinstance(blk[-1], ReleaseScope) else None
    saved_block = self.block
    self.block = blk
    try:
      for rec in unsatisfied:
        self._emit_gather_check(rec)
        rec.satisfied = True
        rec.guard_dims = ()
    finally:
      self.block = saved_block
      if trailing is not None:
        blk.append(trailing)

  def _flush_gather_checks_in_block(self, blk: list) -> None:
    """Flush pending gather checks created in ``blk`` before ``blk`` exits."""
    pending = getattr(self, "_pending_gather_checks", None)
    if not pending:
      return
    mine = [rec for rec in pending if rec.block is blk]
    if not mine:
      return
    self._pending_gather_checks = [rec for rec in pending if rec.block is not blk]
    self._flush_gather_checks_list(mine, blk)

  def _flush_gather_checks_on_exit(self, *, min_loop_stack_depth: int = 0) -> None:
    """Flush unsatisfied checks visible from ``self.block`` before an early
    ``return`` / ``break`` / ``continue`` without retiring outer-block checks
    needed by sibling control-flow paths."""
    pending = getattr(self, "_pending_gather_checks", None)
    if not pending:
      return
    cur_blk_id = id(self.block)
    to_emit: list[_GatherCheck] = []
    for rec in pending:
      if rec.loop_stack_depth < min_loop_stack_depth:
        continue
      if not (rec.satisfied and not rec.guard_dims) and cur_blk_id not in rec.satisfied_blocks:
        to_emit.append(rec)
    for rec in to_emit:
      self._emit_gather_check(rec)
      rec.satisfied_blocks.add(cur_blk_id)

  def _mark_gather_check_used(self, rec: _GatherCheck, sub: tuple[Expr, ...]) -> None:
    if self.journal is not None:
      return
    active_loops = self._loop_entry_stack[rec.loop_stack_depth :]
    if any(entry is None for entry in active_loops):
      return
    all_axes = [ax for entry in active_loops for ax in entry]
    var_to_dim = {v.uid: d for v, d in all_axes}
    used_uids: set[int] = set()
    for s_d, dim_d in zip(sub, rec.ishape):
      if isinstance(dim_d, Const) and dim_d.value == 1:
        if isinstance(s_d, Var) and s_d.uid in var_to_dim:
          used_uids.add(s_d.uid)
        continue
      if not isinstance(s_d, Var) or s_d.uid not in var_to_dim or s_d.uid in used_uids:
        return
      if not self.dim_equal(var_to_dim[s_d.uid], dim_d):
        return
      used_uids.add(s_d.uid)
    other_dims = tuple(d for v, d in all_axes if v.uid not in used_uids and not (isinstance(d, Const) and d.value > 0))
    if len(self.if_stack) == rec.if_depth:
      if not rec.satisfied or not other_dims:
        rec.satisfied = True
        rec.guard_dims = other_dims
    elif not other_dims:
      rec.satisfied_blocks.add(id(self.block))

  def _fancy_plan(self, arr: ArrayVal, items: list, for_store: bool = False, ellipsis_separated: bool = False):
    """Plan integer-array / boolean-mask indexing.

    Returns ``(result_shape, src_index, base)`` where ``src_index(idx)`` maps
    a result index to a full index into the view ``base``.
    """
    # boolean masks -> integer index arrays
    expanded: list = []
    expanded_from_mask: list[bool] = []
    k = 0
    full_mask = False
    for it in items:
      if self._is_mask(it):
        if it.rank == 1:
          dim = arr.shape[k]
          if not self.dim_equal(it.shape[0], dim):
            self.check(
                            lor(cmp("eq", it.shape[0], ZERO), cmp("eq", it.shape[0], dim)), "IndexError",
                            f"boolean index did not match indexed array along axis {k}; "
                            "size of axis is {1} but size of boolean index is {0}", it.shape[0], dim,
                        )  # fmt: skip
          expanded.append(self.nonzero1d(it))
          expanded_from_mask.append(True)
          k += 1
        elif it.rank == arr.rank and len([x for x in items if x is not None]) == 1:
          for a, b in zip(it.shape, arr.shape):
            if not self.dim_equal(a, b):
              self.check(
                lor(cmp("eq", a, ZERO), cmp("eq", a, b)),
                "IndexError",
                "boolean index did not match indexed array; dimension is {1} but corresponding boolean dimension is {0}",
                a,
                b,
              )
          full_mask = True
          expanded.append(self.nonzero1d(self.flat_view(it)))
          expanded_from_mask.append(True)
          k += it.rank
        else:
          raise self.error(
            UnsupportedError,
            f"boolean mask of rank {it.rank} indexing an array of rank {arr.rank}; "
            "masks must be 1-d or have the same shape as the array",
          )
      else:
        expanded.append(it)
        expanded_from_mask.append(False)
        if it is not None:
          k += 1
    if full_mask:
      if for_store and not (arr.buf is not None and arr.contig):
        # element positions via explicit unravelling of the flat index
        mask_pos = next(i for i, it in enumerate(expanded) if isinstance(it, ArrayVal))
        idx_arr = expanded[mask_pos]
        shape_src = arr.shape
        out_shape = tuple(ONE if it is None else idx_arr.shape[0] for it in expanded)

        def src_full(idx):
          flat = self.tmp(self.elem(idx_arr, (idx[mask_pos],)), "flat")
          return self.unravel(flat, shape_src)

        return out_shape, src_full, arr
      arr = self.flat_view(arr)
      items = expanded
      items_from_mask = expanded_from_mask
    else:
      items = expanded
      items_from_mask = expanded_from_mask
    arr_pos = [i for i, it in enumerate(items) if isinstance(it, ArrayVal)]
    first, last = arr_pos[0], arr_pos[-1]
    if arr_pos != list(range(first, last + 1)):
      raise self.error(
        UnsupportedError,
        "index arrays separated by slices or scalars are not supported; index in two steps instead",
      )
    for it in items:
      if isinstance(it, ArrayVal) and it.elt.kind not in "iu":
        raise self.error(
          TypeInferenceError, f"arrays used as indices must be of integer or boolean type (got {it.elt.name})"
        )

    def is_slice(it) -> bool:
      return isinstance(it, slice) or it is None

    # NumPy: when a scalar index is separated from the index arrays by a
    # slice, or an explicit ellipsis sits between advanced indices, the indexed
    # dimensions move to the front of the result
    scalar_pos = [i for i, it in enumerate(items) if not is_slice(it) and not isinstance(it, ArrayVal)]
    separated = ellipsis_separated or any(
      any(is_slice(items[k]) for k in range(min(i, first) + 1, max(i, last))) for i in scalar_pos
    )
    basic_items = [slice(None) if isinstance(it, ArrayVal) else it for it in items]
    base_shape, mapping = self._basic_plan(arr, basic_items)
    base = self.remap(arr, base_shape, mapping)
    q = sum(1 for it in items[:first] if isinstance(it, slice) or it is None)
    index_arrays = [items[i] for i in arr_pos]
    index_from_mask = [items_from_mask[i] for i in arr_pos]
    n = len(index_arrays)
    ishape = self.broadcast_shapes([a.shape for a in index_arrays], "index arrays")
    index_arrays = [self.broadcast_to(self.as_concrete(a) if a.cost > CHEAP_COST else a, ishape) for a in index_arrays]
    for a in index_arrays:
      self.consume(a)
    r = len(ishape)
    dims = base.shape[q : q + n]
    if base.buf is None:
      if base.cost > CHEAP_COST:
        base = self.as_concrete(base)
      self.consume(base)
    front = separated and q > 0

    gather_check: _GatherCheck | None = None
    proven_in_bounds = [False] * n
    if not for_store:
      nonzero_upper = getattr(self, "_nonzero_upper", {})
      perm_upper = getattr(self, "_perm_upper", {})
      check_specs = []
      for m, a in enumerate(index_arrays):
        if index_from_mask[m]:
          proven_in_bounds[m] = True
          continue
        if a.buf is not None:
          if a.buf.uid in nonzero_upper:
            nz_n, _, nz_depth = nonzero_upper[a.buf.uid]
            if nz_depth == self.loop_depth and self.dim_equal(nz_n, dims[m]):
              proven_in_bounds[m] = True
              continue
          if a.buf.uid in perm_upper:
            p_n, _, p_depth = perm_upper[a.buf.uid]
            if p_depth == self.loop_depth:
              if self.dim_equal(p_n, dims[m]):
                proven_in_bounds[m] = True
                continue
              if a.rank == 1 and a.contig and is_zero(a.offset) and self.dim_equal(a.shape[0], p_n):
                # Full permutation of 0..p_n-1 is in-bounds iff p_n == 0 or p_n <= dims[m].
                if self.options.bounds_check:
                  self.check(
                    ops.lor(cmp("eq", p_n, ZERO), cmp("le", p_n, dims[m])),
                    "IndexError",
                    f"index {{0}} is out of bounds for axis {q + m} with size {{1}}",
                    isub(p_n, ONE),
                    dims[m],
                  )
                proven_in_bounds[m] = True
                continue
        if self.options.bounds_check:
          check_specs.append((a, dims[m], q + m))
      if check_specs:
        check_roots = self.union_roots(*(self.get_roots(a) for a, _, _ in check_specs))
        gather_check = _GatherCheck(
          tuple(ishape),
          check_specs,
          check_roots,
          self.block,
          len(self.if_stack),
          len(self._loop_entry_stack),
        )
        self._pending_gather_checks.append(gather_check)

    def _still_proven(m: int, a: ArrayVal) -> bool:
      if not proven_in_bounds[m]:
        return False
      if index_from_mask[m]:
        return True
      if a.buf is None:
        return False
      return a.buf.uid in getattr(self, "_nonzero_upper", {}) or a.buf.uid in getattr(self, "_perm_upper", {})

    def pick(sub):
      if gather_check is not None:
        self._mark_gather_check_used(gather_check, tuple(sub))
      out_idx = []
      for m, a in enumerate(index_arrays):
        raw_i = self.elem(a, sub)
        if _still_proven(m, a):
          vi = self.tmp(ops.cast(raw_i, I), "i")
          if isinstance(vi, Var):
            self.nonneg.add(vi.uid)
          out_idx.append(vi)
        else:
          out_idx.append(self.normalize_index(raw_i, dims[m], q + m))
      return tuple(out_idx)

    if front:
      shape = tuple(ishape) + tuple(base.shape[:q]) + tuple(base.shape[q + n :])

      def src_index(idx):
        return tuple(idx[r : r + q]) + pick(idx[:r]) + tuple(idx[r + q :])

    else:
      shape = tuple(base.shape[:q]) + tuple(ishape) + tuple(base.shape[q + n :])

      def src_index(idx):
        return tuple(idx[:q]) + pick(idx[q : q + r]) + tuple(idx[q + r :])

    return shape, src_index, base

  def nonzero1d(self, mask: ArrayVal) -> ArrayVal:
    """Positions of the true elements of a 1-d boolean array (int64 array):
    an :class:`~parakeet.syntax.ir.IndexFilter`."""
    mask = self.as_concrete(mask) if mask.cost > CHEAP_COST else mask
    self.consume(mask)
    n = self.tmp(mask.shape[0], "n")
    index = Var("i", I)
    self.nonneg.add(index.uid)
    self.upper[index.uid] = n
    threads = self.can_parallel((n,))
    blk: list = []
    scope = self.new_scope("loop")
    with self.in_block(blk, scope, loop=True, par=threads, full_axes=((index, n),)):
      keep = self.tmp(ops.cast(self.elem(mask, (index,)), Bool), "keep")
    count = Var("nnz", I)
    self.nonneg.add(count.uid)
    out = self.alloc_array(Int64, (count,), label="idx", alloc=False)  # the statement allocates it
    self._nonzero_upper[out.buf.uid] = (n, self.get_roots(out), self.loop_depth)
    self.emit(IndexFilter(n, index, blk, keep, out.buf, count, scope, threads, self.loc()))
    return out

  # ------------------------------------------------------------------ checks

  def check(self, cond: Expr, exc: str, fmt: str, *args: Expr) -> None:
    if isinstance(cond, Const):
      if cond.value:
        return
    self.emit(Check(cond, ErrorInfo(exc, fmt, self.loc()), tuple(ops._i(a) for a in args)))


def is_zero(e: Expr) -> bool:
  return isinstance(e, Const) and e.value == 0


def is_one(e: Expr) -> bool:
  return isinstance(e, Const) and e.value == 1
