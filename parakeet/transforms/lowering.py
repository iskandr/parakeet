"""LowerAdverbs: turn the operator statements into loops.

``IndexMap`` becomes a chunked parallel loop (or a plain loop nest), and
``IndexReduce`` a fold per chunk whose partial results are combined
afterwards.  This is the last pass; everything after it is the loop IR the
backends print.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..ndtypes import CUDA_ATOMIC_ADD_TYPES, Bool, BufType, Float32, Int32, Int64, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import Cloner, defined, subst_expr
from ..syntax.ir import (
  Alloc,
  Assign,
  Break,
  Const,
  Expr,
  Fold,
  ForRange,
  If,
  IndexReduce,
  Load,
  ParLoop,
  RtCall,
  Scope,
  Store,
  Var,
  WarpRowReducePlan,
  WarpRowStage,
  While,
)
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, idiv, imax, imin, imul, iprod, isub


class Loops:
  """Builds loops into a block (no types to infer, no facts to track: that
  was all done when the operator bodies were elaborated)."""

  def __init__(self, block: list, defs: dict[int, Expr] | None = None, owner: Scope | None = None):
    self.block = block
    self.defs = defs if defs is not None else {}
    self.owner = owner  # the scope that releases what is allocated into this block

  def emit(self, s) -> None:
    self.block.append(s)

  def tmp(self, e, name: str = "t") -> Expr:
    if isinstance(e, int):
      return Const(e, I)
    if isinstance(e, (Const, Var)):
      return e
    v = Var(name, e.type)
    self.block.append(Assign(v, e))
    self.defs[v.uid] = e
    return v

  def sub(self, block: list, owner: Scope | None = None) -> Loops:
    return Loops(block, self.defs, owner or self.owner)

  def unravel(self, flat: Expr, shape, into=None) -> tuple[Expr, ...]:
    """Index tuple of flat position ``flat``; with ``into``, assigned to those variables."""
    if isinstance(flat, Const) and not isinstance(flat.value, bool) and flat.value == 0:
      out: tuple[Expr, ...] = (ZERO,) * len(shape)
      if into is None:
        return out
      for v, e in zip(into, out):
        self.emit(Assign(v, e))
      return tuple(into)
    idx: list[Expr] = []
    rest = flat
    for k in range(len(shape) - 1, 0, -1):
      q = self.tmp(idiv(rest, shape[k]), "q")
      idx.append(isub(rest, imul(q, shape[k])))
      rest = q
    idx.append(rest)
    out = tuple(reversed(idx))
    if into is None:
      return tuple(self.tmp(e, "i") for e in out)
    for v, e in zip(into, out):
      self.emit(Assign(v, e))
    return tuple(into)

  def chunk(
    self,
    shape,
    index: tuple[Var, ...],
    start: Expr,
    stop: Expr,
    body: list,
    scope: Scope,
    reduction=None,
    simd: bool = True,
    *,
    cpu_fast: bool = False,
  ):
    """Run ``body`` for the flat positions ``[start, stop)`` in order, with
    ``index`` bound to each position's index."""
    if len(shape) == 1:
      self.emit(ForRange(index[0], start, stop, ONE, body, scope, simd, reduction))
      return
    inner = shape[-1]
    if cpu_fast:
      # Compute initial (row, j0) with a single integer division per chunk
      # instead of dividing on every row inside the while loop.
      row = Var("row", I)
      j0 = Var("j0", I)
      rem = Var("rem", I)
      blk: list = []
      lp = self.sub(blk)
      lp.emit(If(cmp("le", rem, ZERO), [Break()], []))
      j1 = lp.tmp(imin(inner, iadd(j0, rem)), "j1")
      lp.unravel(row, shape[:-1], into=index[:-1])
      lp.emit(ForRange(index[-1], j0, j1, ONE, body, scope, simd, reduction))
      lp.emit(Assign(rem, isub(rem, isub(j1, j0))))
      lp.emit(Assign(row, iadd(row, ONE)))
      lp.emit(Assign(j0, ZERO))
      guard_blk: list = [
        Assign(row, idiv(start, inner)),
        Assign(j0, isub(start, imul(row, inner))),
        Assign(rem, isub(stop, start)),
        While(blk, Scope("loop")),
      ]
      self.emit(If(ops.land(cmp("lt", start, stop), cmp("gt", inner, ZERO)), guard_blk, []))
      return
    flat = Var("flat", I)
    self.emit(Assign(flat, start))
    blk = []
    lp = self.sub(blk)
    lp.emit(If(cmp("ge", flat, stop), [Break()], []))
    row = lp.tmp(idiv(flat, inner), "row")
    j0 = lp.tmp(isub(flat, imul(row, inner)), "j0")
    j1 = lp.tmp(imin(inner, iadd(j0, isub(stop, flat))), "j1")
    lp.unravel(row, shape[:-1], into=index[:-1])
    lp.emit(ForRange(index[-1], j0, j1, ONE, body, scope, simd, reduction))
    lp.emit(Assign(flat, iadd(flat, isub(j1, j0))))
    self.emit(While(blk, Scope("loop")))

  def nest(self, shape, index: tuple[Var, ...], body: list, scope: Scope, reduction=None, simd: bool = True) -> None:
    """Plain loops over ``shape`` in index order."""
    blk, sc = body, scope
    for k in range(len(shape) - 1, -1, -1):
      last = k == len(shape) - 1
      loop = ForRange(index[k], ZERO, shape[k], ONE, blk, sc, last and simd, reduction if last else None)
      blk, sc = [loop], Scope("loop")
    self.block.extend(blk)

  def parallel(
    self,
    total: Expr,
    body,
    kind: str = "map",
    nchunks: Expr | None = None,
    loc=None,
    work=None,
    heavy=None,
    shared_tile=None,
    monoidal_tile=None,
    warp_reduce=None,
    column_reduce=None,
    block_resident=None,
    chained_scan=None,
    block_reduce=None,
    block_filter=None,
    block_scatter=None,
    single_thread_blas: bool = False,
    split_slice_rows: int = 0,
  ):
    """A chunked parallel loop; ``body(loops, chunk, start, stop)`` fills one chunk."""
    if nchunks is None:
      nchunks = self.tmp(RtCall("num_chunks", (total, Const(kind == "reduce", Bool)), I), "nchunks")
    chunk, start, stop = Var("chunk", I), Var("start", I), Var("stop", I)
    blk: list = []
    scope = Scope("par")
    body(self.sub(blk, scope), chunk, start, stop)
    blk.append(ir.ReleaseScope(scope))
    if heavy is None:
      heavy = depth(blk) > 1
    self.emit(
      ParLoop(
        total,
        nchunks,
        chunk,
        start,
        stop,
        blk,
        scope,
        kind,
        loc,
        heavy,
        work if (kind == "map" or heavy) else None,
        shared_tile=shared_tile,
        monoidal_tile=monoidal_tile,
        warp_reduce=warp_reduce,
        column_reduce=column_reduce,
        block_resident=block_resident,
        chained_scan=chained_scan,
        block_reduce=block_reduce,
        block_filter=block_filter,
        block_scatter=block_scatter,
        single_thread_blas=single_thread_blas,
        split_slice_rows=split_slice_rows,
      )
    )
    return nchunks


def depth(block: list) -> int:
  """Loop nesting of a block (operator statements count as the loops they become)."""
  best = 0
  for s in block:
    inner = max((depth(b) for b in ir.sub_blocks(s)), default=0)
    if isinstance(s, (ForRange, While)):
      inner += 1
    elif isinstance(s, (ir.IndexMap, ir.IndexReduce, ir.IndexScatter)):
      inner += len(s.shape)
    elif isinstance(s, ir.IndexTile):
      inner += sum(1 for d in s.tile_shape if d is not None)
    elif isinstance(s, (ir.IndexFilter, ir.IndexExpand, ir.IndexScan)):
      inner += 1
    elif isinstance(s, ir.IndexWavefront):
      inner += len(s.shape)
    best = max(best, inner)
  return best


def outer_expr(defs: dict[int, Expr], e: Expr, inner: set[int], budget: int = 40) -> Expr | None:
  """``e`` rewritten without the variables in ``inner``, by substituting
  their (pure) definitions; None if that is not possible."""
  if isinstance(e, Const):
    return e
  if isinstance(e, Var):
    if e.uid not in inner:
      return e
    d = defs.get(e.uid)
    if d is None or budget <= 0:
      return None
    return outer_expr(defs, d, inner, budget - 1)
  if isinstance(e, ir.Prim):
    args = [outer_expr(defs, a, inner, budget - 1) for a in e.args]
    if any(a is None for a in args):
      return None
    return ops.prim(e.op, tuple(args), e.type)  # type: ignore[arg-type]
  if isinstance(e, ir.Cast):
    a = outer_expr(defs, e.arg, inner, budget - 1)
    return None if a is None else cast(a, e.type)
  return None


def _partition_span(loop: ForRange, defs: dict[int, Expr], inner: set[int], axis: Var, count: Expr) -> Expr | None:
  """Estimate a row's length from a partition's flat size and row count.

  Recognize a loop over a slice delimited by consecutive offsets. Use the
  mean only for scheduling this loop, never to evaluate other expressions
  involving the length. Offset reads and bounds checks stay in the loop.
  """
  from .analysis import IndexFacts

  def definition(e: Expr) -> Expr:
    return defs.get(e.uid, e) if isinstance(e, Var) else e

  def zero(e: Expr) -> bool:
    return isinstance(e, Const) and e.value == 0

  # Both range(n) and range(k, n + k) visit n elements; range(0, n + c) visits n + c.
  size = definition(loop.stop)
  extra: Expr | None = None
  if zero(loop.start):
    if isinstance(size, ir.Prim) and size.op == "add":
      a0, a1 = size.args
      if isinstance(a1, Const) and not isinstance(a1.value, bool) and a1.value >= 0:
        size, extra = definition(a0), a1
      elif isinstance(a0, Const) and not isinstance(a0.value, bool) and a0.value >= 0:
        size, extra = definition(a1), a0
  else:
    if not (isinstance(size, ir.Prim) and size.op == "add" and isinstance(loop.start, Const)):
      return None
    n, k = size.args
    if not isinstance(k, Const) or k.value != loop.start.value:
      return None
    size = definition(n)
  while isinstance(size, ir.Prim) and size.op == "max" and zero(size.args[1]):
    size = definition(size.args[0])
  if (
    isinstance(size, ir.Prim)
    and size.op == "sub"
    and isinstance(size.args[1], Const)
    and not isinstance(size.args[1].value, bool)
  ):
    lhs = definition(size.args[0])
    if (
      isinstance(lhs, ir.Prim)
      and lhs.op == "add"
      and isinstance(lhs.args[1], Const)
      and not isinstance(lhs.args[1].value, bool)
      and lhs.args[1].value == size.args[1].value
    ):
      size = definition(lhs.args[0])
      while isinstance(size, ir.Prim) and size.op == "max" and zero(size.args[1]):
        size = definition(size.args[0])
  if not (isinstance(size, ir.Prim) and size.op == "sub" and size.type == I):
    return None
  end, start = size.args
  if not (isinstance(start, ir.Prim) and isinstance(end, ir.Prim) and start.op == end.op == "min"):
    return None
  limit = start.args[1]
  if end.args[1] is not limit or limit.type != I or not isinstance(limit, (Var, Const)):
    return None
  if isinstance(limit, Var) and limit.uid in inner:
    return None

  def offset(e: Expr) -> Load | None:
    # Peel the lower clamp and negative-index normalization of a slice.
    if isinstance(e, ir.Prim) and e.op == "max" and zero(e.args[1]):
      e = e.args[0]
    if isinstance(e, ir.Prim) and e.op == "select":
      e = e.args[2]
    e = definition(e)
    if isinstance(e, ir.Cast):
      e = e.arg
    return e if isinstance(e, Load) else None

  a, b = offset(start.args[0]), offset(end.args[0])
  if a is None or b is None or a.buf is not b.buf:
    return None
  facts = IndexFacts()
  stride = facts.stride_of(a.index, axis)
  if stride is None or not facts.same_expr(stride, ONE) or not facts.same_expr(b.index, iadd(a.index, ONE)):
    return None
  mean = idiv(limit, imax(count, ONE))
  return mean if extra is None else iadd(mean, extra)


def _scalar_op_weight(stmts: list, *, non_simd_loop: bool = False) -> int:
  """Approximate compute weight of expensive scalar ops (transcendentals, and checked
  or scattered non-SIMD inner-loop memory updates) in straight-line statements."""
  from .analysis import _EXPENSIVE_PRIMS

  weight = 0
  for s in stmts:
    if isinstance(s, ir.Check):
      if non_simd_loop:
        weight += 2
      continue
    if isinstance(s, Assign):
      exprs: tuple[Expr, ...] = (s.value,)
    elif isinstance(s, Store):
      if non_simd_loop:
        weight += 4
      exprs = (s.value,)
    else:
      continue
    for e in exprs:
      for x in ir.walk_expr(e):
        if isinstance(x, ir.Prim) and x.op in _EXPENSIVE_PRIMS:
          weight += 12
  return weight


def _work_info(
  defs: dict[int, Expr],
  block: list,
  bound: tuple[Var, ...] = (),
  extent_bounds: dict[int, Expr] | None = None,
  *,
  partition_count: Expr | None = None,
) -> tuple[Expr, bool]:
  """Return ``(est, uniform_known)`` for one iteration of ``block``.

  ``est`` is a pre-loop estimate expression (not referencing ``bound`` or anything
  defined inside ``block``). ``uniform_known`` is ``True`` only when every nested
  loop inside ``block`` has statically bounded, non-skewed trip counts (no ``While``,
  data-dependent CSR/ragged spans, triangular bounds, or conditional loops); when
  ``False``, CPU chunking uses dynamic ``nthreads * 4`` scheduling instead of
  work-proportional static chunking.
  """
  base_defs = {**defs, **extent_bounds} if extent_bounds else defs
  inner = {v.uid for s in ir.walk_stmts(block) for v in ir.stmt_defs(s)} | {v.uid for v in bound}
  if extent_bounds:
    inner |= extent_bounds.keys()
  uniform = True

  def known(e: Expr, cur_defs: dict[int, Expr], cur_inner: set[int]) -> Expr:
    nonlocal uniform
    out = outer_expr(cur_defs, e, cur_inner)
    if out is not None:
      return imax(out, 1)
    # Recognize tile-tail extents ``min(tile_cap, dim - offset)`` bounded by ``tile_cap``.
    val = cur_defs.get(e.uid, e) if isinstance(e, Var) else e
    if isinstance(val, ir.Prim) and val.op == "min" and len(val.args) == 2:
      for a in val.args:
        out_a = outer_expr(cur_defs, a, cur_inner)
        if out_a is not None:
          return imax(out_a, 1)
    # Recognize triangular/suffix spans ``max(N - start, 0)`` or ``N - start`` -> average ``N // 2``.
    tri = val
    if isinstance(tri, ir.Prim) and tri.op == "max" and len(tri.args) == 2:
      a0, a1 = tri.args
      if isinstance(a1, Const) and not isinstance(a1.value, bool) and a1.value == 0:
        tri = a0
      elif isinstance(a0, Const) and not isinstance(a0.value, bool) and a0.value == 0:
        tri = a1
    tri = cur_defs.get(tri.uid, tri) if isinstance(tri, Var) else tri
    if isinstance(tri, ir.Prim) and tri.op == "sub" and len(tri.args) == 2:
      out_lhs = outer_expr(cur_defs, tri.args[0], cur_inner)
      if out_lhs is not None:
        return imax(idiv(out_lhs, Const(2, I)), ONE)
    uniform = False
    return Const(8, I)

  def _nonneg_max(a: Expr, b: Expr) -> Expr:
    if a is ZERO or (isinstance(a, Const) and a.value == 0):
      return b
    if b is ZERO or (isinstance(b, Const) and b.value == 0):
      return a
    return imax(a, b)

  def _add_cost(a: Expr, b: Expr) -> Expr:
    if a is ZERO or (isinstance(a, Const) and a.value == 0):
      return b
    if b is ZERO or (isinstance(b, Const) and b.value == 0):
      return a
    return iadd(a, b)

  def cost(
    stmts: list,
    tile_caps: dict[int, Expr] | None = None,
    cur_defs: dict[int, Expr] = base_defs,
    cur_inner: set[int] = inner,
    non_simd_loop: bool = False,
  ) -> Expr:
    nonlocal uniform
    caps = tile_caps or {}
    total: Expr = ZERO
    scalar_w = _scalar_op_weight(stmts, non_simd_loop=non_simd_loop)
    if scalar_w > 0:
      total = Const(scalar_w, I)
    for s in stmts:
      if isinstance(s, ForRange):
        span = isub(s.stop, s.start)
        step_v = s.step.value if isinstance(s.step, Const) and not isinstance(s.step.value, bool) else 1
        body_non_simd = not s.simd
        if step_v > 1:
          outer_span = outer_expr(cur_defs, span, cur_inner)
          n_tiles = known(idiv(iadd(span, Const(step_v - 1, I)), s.step), cur_defs, cur_inner)
          inner_caps = dict(caps)
          if outer_span is not None:
            inner_caps[step_v] = imin(Const(step_v, I), outer_span)
          w = imul(n_tiles, _nonneg_max(cost(s.body, inner_caps, cur_defs, cur_inner, body_non_simd), ONE))
        else:
          k_span = outer_expr(cur_defs, span, cur_inner)
          if k_span is None and caps:
            # Recognize tile tail length ``blen = min(B, stop - b0)`` inside a B-stepped loop.
            stop_def = cur_defs.get(s.stop.uid, s.stop) if isinstance(s.stop, Var) else s.stop
            if isinstance(stop_def, ir.Prim) and stop_def.op == "min" and len(stop_def.args) == 2:
              for a in stop_def.args:
                if isinstance(a, Const) and not isinstance(a.value, bool) and int(a.value) in caps:
                  k_span = caps[int(a.value)]
                  break
          if k_span is None and partition_count is not None and len(bound) == 1:
            k_span = _partition_span(s, cur_defs, cur_inner, bound[0], partition_count)
          span_est = imax(k_span, ONE) if k_span is not None else known(span, cur_defs, cur_inner)
          body_c = cost(s.body, caps, cur_defs, cur_inner, body_non_simd)
          w = (
            span_est
            if (body_c is ZERO or (isinstance(body_c, Const) and body_c.value <= 1))
            else imul(span_est, body_c)
          )
      elif isinstance(s, While):
        uniform = False
        w = imul(Const(8, I), _nonneg_max(cost(s.body, caps, cur_defs, cur_inner), ONE))
      elif isinstance(s, If):
        w = _nonneg_max(cost(s.then, caps, cur_defs, cur_inner), cost(s.orelse, caps, cur_defs, cur_inner))
      elif isinstance(s, (ir.IndexMap, ir.IndexReduce, ir.IndexScatter)):
        w = imul(known(iprod(s.shape), cur_defs, cur_inner), _nonneg_max(cost(s.body, caps, cur_defs, cur_inner), ONE))
      elif isinstance(s, ir.IndexTile):
        # Compute tile count per tiled axis and propagate each tile's extent bound into s.body.
        tile_counts: list[Expr] = []
        child_defs = dict(cur_defs)
        child_inner = set(cur_inner) | {v.uid for v in s.origin}
        for d, b, e in zip(s.shape, s.tile_shape, s.extent):
          d_est = known(d, cur_defs, cur_inner)
          if b is None:
            child_defs[e.uid] = d_est
          elif isinstance(b, Const) and b.value == 1:
            tile_counts.append(d_est)
            child_defs[e.uid] = ONE
          else:
            b_est = known(b, cur_defs, cur_inner)
            tile_counts.append(imax(idiv(isub(iadd(d_est, b_est), 1), b_est), ONE))
            child_defs[e.uid] = imin(b_est, d_est)
          child_inner.add(e.uid)
        n_tiles = iprod(tile_counts) if tile_counts else ONE
        w = imul(n_tiles, _nonneg_max(cost(s.body, caps, child_defs, child_inner), ONE))
      elif isinstance(s, (ir.IndexFilter, ir.IndexScan)):
        w = imul(known(s.n, cur_defs, cur_inner), _nonneg_max(cost(s.body, caps, cur_defs, cur_inner), ONE))
      elif isinstance(s, ir.IndexExpand):
        uniform = False
        w = imul(
          known(s.n, cur_defs, cur_inner),
          _nonneg_max(
            _add_cost(cost(s.count_body, caps, cur_defs, cur_inner), cost(s.emit_body, caps, cur_defs, cur_inner)), ONE
          ),
        )
      elif isinstance(s, ir.IndexWavefront):
        dims = [known(d, cur_defs, cur_inner) for d in s.shape]
        if s.band is not None:
          dims[-1] = imin(dims[-1], imul(Const(2, I), known(s.band, cur_defs, cur_inner)))
        w = imul(iprod(dims), _nonneg_max(cost(s.body, caps, cur_defs, cur_inner), ONE))
      elif isinstance(s, ParLoop):
        w = cost(s.body, caps, cur_defs, cur_inner)
      else:
        continue
      total = _add_cost(total, w)
    return total

  return imax(cost(block), 1), uniform


def work(
  defs: dict[int, Expr],
  block: list,
  bound: tuple[Var, ...] = (),
  extent_bounds: dict[int, Expr] | None = None,
  *,
  partition_count: Expr | None = None,
) -> Expr:
  """Roughly how many inner iterations one run of ``block`` costs, as an
  expression that can be evaluated before the block's loop starts (so not in
  terms of ``bound``, the loop's own variables, or anything the block defines)."""
  return _work_info(defs, block, bound, extent_bounds, partition_count=partition_count)[0]


def pure_defs(fn_body: list) -> dict[int, Expr]:
  """Definitions of the integer variables that are assigned exactly once."""
  count: dict[int, int] = {}
  value: dict[int, Expr] = {}
  for s in ir.walk_stmts(fn_body):
    for v in ir.stmt_defs(s):
      count[v.uid] = count.get(v.uid, 0) + 1
    if isinstance(s, Assign) and not isinstance(s.var.type, BufType) and s.var.type.kind in "iu":
      value[s.var.uid] = s.value
  return {uid: e for uid, e in value.items() if count[uid] == 1}


# ---------------------------------------------------------------------------
# IndexMap
# ---------------------------------------------------------------------------


def _is_parallel(s) -> bool:
  sched = getattr(s, "schedule", None)
  if sched is not None:
    return sched.is_parallel
  return bool(getattr(s, "parallel", False))


PAR_REDUCE_MIN_WORK = 2048  # minimum CPU reduction items before heap partials + thread dispatch
PAR_HEAVY_MIN_WORK = 32768  # minimum total*inner_work for heavy CPU loops before thread dispatch
PAR_NESTED_MAP_MIN_WORK = 4096  # minimum CPU map items inside a sequential loop before ParLoop


def _cpu_par_guard(lp: Loops, total: Expr, heavy: bool, est: Expr | None, min_flat: int) -> Expr | None:
  """Runtime guard for CPU parallel dispatch.

  Returns ``None`` if statically guaranteed large enough for parallel execution,
  ``Const(False, Bool)`` if statically too small, or a runtime boolean ``Expr``.
  """
  tot_const = int(total.value) if isinstance(total, Const) else None
  if tot_const is None and isinstance(total, Var):
    defn = lp.defs.get(total.uid)
    if isinstance(defn, Const):
      tot_const = int(defn.value)
  if not heavy:
    if tot_const is not None:
      return None if tot_const >= min_flat else Const(False, Bool)
    return cmp("ge", total, Const(min_flat, I))
  assert est is not None
  est_const = int(est.value) if isinstance(est, Const) else None
  if est_const is None and isinstance(est, Var):
    defn = lp.defs.get(est.uid)
    if isinstance(defn, Const):
      est_const = int(defn.value)
  if tot_const is not None and est_const is not None:
    if tot_const > 1 and tot_const * max(est_const, 1) >= PAR_HEAVY_MIN_WORK:
      return None
    return Const(False, Bool)
  cap = Const(PAR_HEAVY_MIN_WORK, I)
  scaled = imul(imin(total, cap), imin(est, cap))
  return ops.land(cmp("gt", total, ONE), cmp("ge", scaled, cap))


def _decode_row_outer_coords(
  tlp: Loops,
  row: Var,
  outer_dims: tuple[Var, ...],
  outer_vars: tuple[Var, ...],
) -> dict[int, Expr]:
  """Map ``row`` in ``[0, prod(outer_dims))`` to ``outer_vars`` with zero div/mod in the 2-D case.

  Soundness: the enclosing tile loop only executes when ``prod(outer_dims) > 0``, so every
  ``outer_dims[m]`` is strictly positive whenever division runs.
  """
  if len(outer_vars) == 1:
    return {outer_vars[0].uid: row}
  rem: Expr = row
  decoded: list[Expr | None] = [None] * len(outer_vars)
  for m in range(len(outer_vars) - 1, 0, -1):
    dm = outer_dims[m]
    q = tlp.tmp(idiv(rem, dm), f"ro_q{m}")
    r = tlp.tmp(isub(rem, imul(q, dm)), f"ro_r{m}")
    decoded[m] = r
    rem = q
  decoded[0] = rem
  return {v.uid: d for v, d in zip(outer_vars, decoded) if d is not None}


def _try_cpu_row_outer_reduce_map(
  lp: Loops,
  s: ir.IndexMap,
  *,
  target=None,
) -> bool:
  """Interchange an N-D (rank >= 2) CPU parallel ``IndexMap((*outer, K), (*outer_idx, j))``
  containing an inner 1-D ``IndexReduce`` whose bounds and prefix loads/checks are
  ``j``-invariant while its inner loads stride contiguously along ``j`` (e.g. 2-D/batched
  CSR SpMM, GNN message passing, and arbitrary user-defined fold combiners over sparse/ragged
  neighbor lists).

  For each flattened outer coordinate and L1-resident column tile ``[j0, j0 + JB)``, hoists
  ``j``-invariant loads and bounds checks out of the ``j`` loop and executes ``p`` outside
  ``j`` into a stack-allocated tile buffer ``acc[JB]``. Preserves exact per-lane ``p``
  evaluation order (bit-for-bit identical floating-point results for arbitrary non-associative
  combiners) while exposing unit-stride SIMD over ``j`` and leaving GPU lowering untouched.
  """
  is_cpu = target is None or not target.is_gpu
  if (
    not is_cpu
    or s.ordered
    or not _is_parallel(s)
    or len(s.shape) < 2
    or s.warp_reduce is not None
    or s.column_reduce is not None
    or s.block_resident is not None
    or s.scope.owned
  ):
    return False

  outer_vars = s.index[:-1]
  j_var = s.index[-1]
  j_uid = j_var.uid

  # Split s.body into pre_stmts, one 1-D IndexReduce, and post_stmts.
  pre_stmts: list = []
  post_stmts: list = []
  red: ir.IndexReduce | None = None
  for st in s.body:
    if isinstance(st, ir.Comment) or (isinstance(st, ir.ReleaseScope) and not st.scope.owned):
      continue
    if isinstance(st, ir.IndexReduce):
      if red is not None:
        return False
      red = st
    elif red is None:
      pre_stmts.append(st)
    else:
      post_stmts.append(st)

  if (
    red is None
    or len(red.shape) != 1
    or red.where is not None
    or red.pre
    or red.scope.owned
    or red.parallel
    or not red.folds
  ):
    return False

  def _mentions_any(e: Expr, uids: set[int]) -> bool:
    return any(isinstance(x, Var) and x.uid in uids for x in ir.walk_expr(e))

  def _stmt_mentions_any(st, uids: set[int]) -> bool:
    return any(_mentions_any(e, uids) for e in ir.stmt_exprs(st))

  # Reject nested adverbs, loops, allocations, or side effects in pre_stmts / fold combiners.
  for st in pre_stmts:
    if not isinstance(st, (Assign, ir.Check)):
      return False
    if isinstance(st, Assign) and isinstance(st.var.type, BufType):
      return False
    if _stmt_mentions_any(st, {j_uid}):
      return False

  if _mentions_any(red.shape[0], {j_uid}):
    return False

  for f in red.folds:
    if f.init is None or f.empty is not None or isinstance(f.a.type, BufType) or _mentions_any(f.init, {j_uid}):
      return False
    for cy in f.carries:
      if cy.init is None or isinstance(cy.a.type, BufType) or _mentions_any(cy.init, {j_uid}):
        return False
    for cst in ir.walk_stmts(f.combine):
      if isinstance(
        cst,
        (
          Alloc,
          Store,
          ParLoop,
          ir.IndexMap,
          ir.IndexReduce,
          ir.IndexScatter,
          ir.IndexTile,
          ir.IndexFilter,
          ir.IndexExpand,
          ir.IndexScan,
          ir.IndexWavefront,
          ir.CallSub,
        ),
      ):
        return False
      if _stmt_mentions_any(cst, {j_uid, red.index[0].uid}):
        return False
    if _mentions_any(f.combined, {j_uid, red.index[0].uid}):
      return False
    for cy in f.carries:
      if _mentions_any(cy.combined, {j_uid, red.index[0].uid}):
        return False

  # Partition red.body into j-invariant prefix statements (hoisted outside j) and
  # j-varying pure statements (run inside SIMD j loop).
  j_dep: set[int] = {j_uid}
  inv_body: list = []
  var_body: list = []
  inv_has_load_or_check = False
  for st in red.body:
    if isinstance(st, ir.Comment) or (isinstance(st, ir.ReleaseScope) and not st.scope.owned):
      continue
    if _stmt_mentions_any(st, j_dep):
      if not isinstance(st, Assign) or isinstance(st.var.type, BufType):
        return False
      if any(isinstance(x, RtCall) and not x.pure for x in ir.walk_expr(st.value)):
        return False
      j_dep.add(st.var.uid)
      var_body.append(st)
    else:
      if not isinstance(st, (Assign, ir.Check)):
        return False
      if isinstance(st, Assign):
        if isinstance(st.var.type, BufType) or st.var.uid in j_dep:
          return False
        if any(isinstance(x, Load) for x in ir.walk_expr(st.value)):
          inv_has_load_or_check = True
      else:
        inv_has_load_or_check = True
      inv_body.append(st)

  if not inv_has_load_or_check:
    return False

  # Verify inner j-varying loads use unit-stride +1 in j (contiguous SIMD) and not strided j * stride.
  def _is_nonunit_j_mul(e: Expr) -> bool:
    if isinstance(e, ir.Prim) and e.op == "mul" and len(e.args) == 2:
      a, b = e.args
      a_j = _mentions_any(a, j_dep)
      b_j = _mentions_any(b, j_dep)
      if a_j and not (isinstance(b, Const) and not isinstance(b.value, bool) and b.value in (1, -1)):
        return True
      if b_j and not (isinstance(a, Const) and not isinstance(a.value, bool) and a.value in (1, -1)):
        return True
    return False

  has_unit_j_load = False
  for expr in (
    *(st.value for st in var_body),
    *(f.value for f in red.folds),
    *(cy.value for f in red.folds for cy in f.carries),
  ):
    for x in ir.walk_expr(expr):
      if isinstance(x, Load) and _mentions_any(x.index, j_dep):
        if any(_is_nonunit_j_mul(y) for y in ir.walk_expr(x.index)):
          return False
        has_unit_j_load = True
  if not has_unit_j_load:
    return False

  # Validate post_stmts and verify written buffers are disjoint from read buffers.
  post_write_bufs: set[int] = set()
  for st in post_stmts:
    if isinstance(st, Assign):
      if isinstance(st.var.type, BufType):
        return False
    elif isinstance(st, Store):
      if st.atomic is not None or st.atomic_fold is not None:
        return False
      post_write_bufs.add(st.buf.uid)
    elif isinstance(st, ir.Check):
      pass
    else:
      return False
  if not post_write_bufs:
    return False

  read_bufs: set[int] = set()
  for blk in (pre_stmts, red.body, post_stmts):
    for st in blk:
      for e in ir.stmt_exprs(st):
        for x in ir.walk_expr(e):
          if isinstance(x, Load):
            read_bufs.add(x.buf.uid)
  for f in red.folds:
    for e in (f.init, f.value, f.combined, *(cy.init for cy in f.carries), *(cy.value for cy in f.carries)):
      if e is not None:
        for x in ir.walk_expr(e):
          if isinstance(x, Load):
            read_bufs.add(x.buf.uid)
  if post_write_bufs & read_bufs:
    return False

  # Emit L1-tiled row-outer parallel loop: parallelize across (prod(outer), n_jtiles).
  outer_dims = tuple(lp.tmp(d, f"od{m}") for m, d in enumerate(s.shape[:-1]))
  n_dim = outer_dims[0] if len(outer_dims) == 1 else lp.tmp(iprod(outer_dims), "on")
  k_dim = lp.tmp(s.shape[-1], "k")
  max_bits = max((t.bits for f in red.folds for t in (f.a.type, *(cy.a.type for cy in f.carries))), default=32)
  jb = 64 if max_bits > 32 else 128
  jb_c = Const(jb, I)
  raw_njt = idiv(iadd(k_dim, Const(jb - 1, I)), jb_c)
  n_jtiles = lp.tmp(ops.select(cmp("gt", k_dim, ZERO), raw_njt, ZERO), "njt")
  total_tiles = lp.tmp(imul(n_dim, n_jtiles), "ntiles")

  def _emit_chunk(inner: Loops, chunk: Var, start: Var, stop: Var) -> None:
    acc_bufs: list[tuple[Var, list[Var]]] = []
    for fi, f in enumerate(red.folds):
      ab = Var(f"ro_acc{fi}", BufType(f.a.type.strong))
      inner.emit(Alloc(ab, jb_c, zero=False, stack=True))
      pbs: list[Var] = []
      for ci, cy in enumerate(f.carries):
        pb = Var(f"ro_pacc{fi}_{ci}", BufType(cy.a.type.strong))
        inner.emit(Alloc(pb, jb_c, zero=False, stack=True))
        pbs.append(pb)
      acc_bufs.append((ab, pbs))

    tile_v = Var("ro_tile", I)
    tile_blk: list = []
    tlp = inner.sub(tile_blk)
    row = Var("ro_i", I)
    j0 = Var("ro_j0", I)
    jlen = Var("ro_jlen", I)
    one_tile_blk = [
      Assign(row, tile_v),
      Assign(j0, ZERO),
      Assign(jlen, k_dim),
    ]
    multi_tile_blk: list = []
    mlp = tlp.sub(multi_tile_blk)
    r_m = mlp.tmp(idiv(tile_v, n_jtiles), "ro_rm")
    jt_m = mlp.tmp(isub(tile_v, imul(r_m, n_jtiles)), "ro_jt")
    j0_m = mlp.tmp(imul(jt_m, jb_c), "ro_j0m")
    mlp.emit(Assign(row, r_m))
    mlp.emit(Assign(j0, j0_m))
    mlp.emit(Assign(jlen, imin(jb_c, isub(k_dim, j0_m))))
    tlp.emit(If(cmp("eq", n_jtiles, ONE), one_tile_blk, multi_tile_blk))

    outer_subst = _decode_row_outer_coords(tlp, row, outer_dims, outer_vars)
    pre_c = Cloner(outer_subst, home=inner.owner)
    tile_blk.extend(pre_c.block(pre_stmts))
    red_n = tlp.tmp(pre_c.expr(red.shape[0]), "ro_n")

    # 1. Initialize stack tile accumulators to fold initial values.
    l_init = Var("ro_li", I)
    init_blk: list = []
    for f, (ab, pbs) in zip(red.folds, acc_bufs):
      assert f.init is not None
      init_blk.append(Store(ab, l_init, cast(pre_c.expr(f.init), f.a.type.strong)))
      for cy, pb in zip(f.carries, pbs):
        assert cy.init is not None
        init_blk.append(Store(pb, l_init, cast(pre_c.expr(cy.init), cy.a.type.strong)))
    tlp.emit(ForRange(l_init, ZERO, jlen, ONE, init_blk, Scope("loop"), simd=True))

    # 2. Reduction loop p outside contiguous SIMD column loop l in [0, jlen).
    p_var = Var(red.index[0].name, I)
    p_blk: list = []
    plp = tlp.sub(p_blk)
    inv_c = Cloner({**pre_c.m, red.index[0].uid: p_var}, home=inner.owner)
    p_blk.extend(inv_c.block(inv_body))

    l_var = Var("ro_l", I)
    simd_blk: list = []
    slp = plp.sub(simd_blk)
    j_cur = slp.tmp(iadd(j0, l_var), "ro_j")
    var_c = Cloner({**inv_c.m, j_var.uid: j_cur}, home=inner.owner)
    simd_blk.extend(var_c.block(var_body))
    for f, (ab, pbs) in zip(red.folds, acc_bufs):
      cur_acc = Var("ro_a", f.a.type)
      slp.emit(Assign(cur_acc, cast(Load(ab, l_var), f.a.type)))
      cur_paccs: list[Var] = []
      for cy, pb in zip(f.carries, pbs):
        pa = Var("ro_pa", cy.a.type)
        slp.emit(Assign(pa, cast(Load(pb, l_var), cy.a.type)))
        cur_paccs.append(pa)
      cur_val = cast(var_c.expr(f.value), f.a.type)
      cur_pxs = [cast(var_c.expr(cy.value), cy.a.type) for cy in f.carries]
      # Substitute pre_c bindings into f.combine/f.combined if any were captured.
      subst: dict[int, Expr] = {
        **pre_c.m,
        f.a.uid: cur_acc,
        f.b.uid: cur_val if not f.combine else slp.tmp(cur_val, "x"),
      }
      for cy, pa, px in zip(f.carries, cur_paccs, cur_pxs):
        subst[cy.a.uid] = pa
        subst[cy.b.uid] = px if not f.combine else slp.tmp(px, "px")
      fc = Cloner(subst, home=inner.owner)
      simd_blk.extend(fc.block(f.combine))
      dests = [cur_acc, *cur_paccs]
      vals = [fc.expr(f.combined), *(fc.expr(cy.combined) for cy in f.carries)]
      if f.carries:
        saved = [Var("ro_nxt", v.type) for v in vals]
        simd_blk.extend(Assign(tmp, v) for tmp, v in zip(saved, vals))
        vals = saved
      simd_blk.extend(Assign(dst, val) for dst, val in zip(dests, vals))
      slp.emit(Store(ab, l_var, cast(cur_acc, f.a.type.strong)))
      for cy, pb, pa in zip(f.carries, pbs, cur_paccs):
        slp.emit(Store(pb, l_var, cast(pa, cy.a.type.strong)))
    plp.emit(ForRange(l_var, ZERO, jlen, ONE, simd_blk, Scope("loop"), simd=True))
    tlp.emit(ForRange(p_var, ZERO, red_n, ONE, p_blk, Scope("loop"), simd=False))

    # 3. Epilogue loop over [0, jlen) writing final outputs.
    l_post = Var("ro_lp", I)
    post_blk: list = []
    polp = tlp.sub(post_blk)
    j_post = polp.tmp(iadd(j0, l_post), "ro_jp")
    res_map: dict[int, Expr] = {}
    for f, (ab, pbs) in zip(red.folds, acc_bufs):
      rv = Var("ro_res", f.result.type)
      polp.emit(Assign(rv, cast(Load(ab, l_post), f.result.type)))
      res_map[f.result.uid] = rv
      for cy, pb in zip(f.carries, pbs):
        prv = Var("ro_pres", cy.result.type)
        polp.emit(Assign(prv, cast(Load(pb, l_post), cy.result.type)))
        res_map[cy.result.uid] = prv
    post_c = Cloner({**pre_c.m, j_var.uid: j_post, **res_map}, home=inner.owner)
    post_blk.extend(post_c.block(post_stmts))
    tlp.emit(ForRange(l_post, ZERO, jlen, ONE, post_blk, Scope("loop"), simd=True))

    inner.emit(ForRange(tile_v, start, stop, ONE, tile_blk, Scope("loop"), simd=False))

  lp.parallel(total_tiles, _emit_chunk, loc=s.loc, heavy=True, work=None)
  return True


def _try_cpu_row_outer_loop_map(
  lp: Loops,
  s: ir.IndexMap,
  *,
  target=None,
) -> bool:
  """Interchange an N-D (rank >= 2) CPU parallel ``IndexMap((*outer, K), (*outer_idx, j))``
  containing one or more sequential ``ForRange`` / 1-D ``IndexMap`` loops (and optional
  ``j``-invariant ``If`` / ``Check`` statements) whose bounds are ``j``-invariant while inner
  loads/stores stride contiguously along ``j``.

  Applies generally to 2-D and higher-rank segmented normalization, ``segmented_scan``,
  ``segmented_reduce``, batched ragged kernels, and arbitrary user-defined ``par.imap``
  nests: hoists ``j``-invariant setup and bounds checks outside ``j`` and strip-mines ``j``
  into L1-resident stack tiles ``[j0, j0 + JB)`` with unit-stride SIMD inner loops while
  leaving GPU lowering untouched.
  """
  is_cpu = target is None or not target.is_gpu
  if (
    not is_cpu
    or s.ordered
    or not _is_parallel(s)
    or len(s.shape) < 2
    or s.warp_reduce is not None
    or s.column_reduce is not None
    or s.block_resident is not None
    or s.scope.owned
  ):
    return False

  outer_vars = s.index[:-1]
  j_var = s.index[-1]
  j_uid = j_var.uid

  def _mentions_any(e: Expr, uids: set[int]) -> bool:
    return any(isinstance(x, Var) and x.uid in uids for x in ir.walk_expr(e))

  def _stmt_mentions_any(st, uids: set[int]) -> bool:
    return any(_mentions_any(e, uids) for e in ir.stmt_exprs(st))

  def _is_nonunit_j_mul(e: Expr, j_set: set[int]) -> bool:
    if isinstance(e, ir.Prim) and e.op == "mul" and len(e.args) == 2:
      a, b = e.args
      a_j = _mentions_any(a, j_set)
      b_j = _mentions_any(b, j_set)
      if a_j and not (isinstance(b, Const) and not isinstance(b.value, bool) and b.value in (1, -1)):
        return True
      if b_j and not (isinstance(a, Const) and not isinstance(a.value, bool) and a.value in (1, -1)):
        return True
    return False

  # 1. Split leading j-invariant prelude from main statements.
  # Never move a reassigned variable (e.g. loop accumulator `acc = init`) into pre_stmts.
  cleaned_body = [
    st for st in s.body if not (isinstance(st, ir.Comment) or (isinstance(st, ir.ReleaseScope) and not st.scope.owned))
  ]
  body_assign_counts: dict[int, int] = {}
  for st in ir.walk_stmts(cleaned_body):
    if isinstance(st, Assign):
      body_assign_counts[st.var.uid] = body_assign_counts.get(st.var.uid, 0) + 1
  pre_stmts: list = []
  main_stmts: list = []
  in_pre = True
  for st in cleaned_body:
    if in_pre and isinstance(st, (Assign, ir.Check)):
      if isinstance(st, Assign) and isinstance(st.var.type, BufType):
        return False
      if (not isinstance(st, Assign) or body_assign_counts.get(st.var.uid, 0) == 1) and not _stmt_mentions_any(
        st, {j_uid}
      ):
        pre_stmts.append(st)
        continue
    in_pre = False
    main_stmts.append(st)

  if not main_stmts:
    return False

  # 2. Validate structure of main_stmts and compute exact j-dependent variable set.
  has_for = False
  all_assigns: list[Assign] = []
  var_types: dict[int, ScalarType] = {}
  var_names: dict[int, str] = {}
  written_bufs: set[int] = set()
  inv_read_bufs: set[int] = set()

  for st in pre_stmts:
    for e in ir.stmt_exprs(st):
      for x in ir.walk_expr(e):
        if isinstance(x, Load):
          inv_read_bufs.add(x.buf.uid)

  def _validate_stmts(stmts: list) -> bool:
    nonlocal has_for
    for st in stmts:
      if isinstance(st, ir.Comment) or (isinstance(st, ir.ReleaseScope) and not st.scope.owned):
        continue
      if isinstance(st, Assign):
        if isinstance(st.var.type, BufType):
          return False
        if any(isinstance(x, RtCall) and not x.pure for x in ir.walk_expr(st.value)):
          return False
        all_assigns.append(st)
        var_types[st.var.uid] = st.var.type
        var_names[st.var.uid] = st.var.name
      elif isinstance(st, Store):
        if st.atomic is not None or st.atomic_fold is not None:
          return False
        if any(isinstance(x, RtCall) and not x.pure for x in ir.walk_expr(st.value)):
          return False
        written_bufs.add(st.buf.uid)
      elif isinstance(st, ForRange):
        if st.scope.owned:
          return False
        has_for = True
        if not _validate_stmts(st.body):
          return False
      elif isinstance(st, ir.IndexMap):
        if (
          st.parallel
          or st.scope.owned
          or len(st.shape) != 1
          or st.warp_reduce is not None
          or st.column_reduce is not None
          or st.block_resident is not None
        ):
          return False
        has_for = True
        if not _validate_stmts(st.body):
          return False
      elif isinstance(st, If):
        if not _validate_stmts(st.then) or not _validate_stmts(st.orelse):
          return False
      elif isinstance(st, ir.Check):
        pass
      else:
        return False
    return True

  if not _validate_stmts(main_stmts) or not has_for or not written_bufs:
    return False

  j_dep: set[int] = {j_uid}
  changed = True
  while changed:
    changed = False
    for ast in all_assigns:
      if ast.var.uid not in j_dep and _mentions_any(ast.value, j_dep):
        j_dep.add(ast.var.uid)
        changed = True

  # Reject mutable j-invariant scalars inside main_stmts so non-j_dep assigns stay SSA.
  if any(ast.var.uid not in j_dep and body_assign_counts.get(ast.var.uid, 0) > 1 for ast in all_assigns):
    return False

  ssa_assign_defs: dict[int, Expr] = {
    ast.var.uid: ast.value for ast in all_assigns if body_assign_counts.get(ast.var.uid, 0) == 1
  }

  def _j_affine_coeff(e: Expr, depth: int = 0) -> int | None:
    """If ``e`` is a pure load-free affine function ``c * j + j_inv`` with ``c in (-1, 0, 1)``,
    return ``c``; otherwise return ``None``. Expands single-def SSA index temporaries."""
    if depth > 8:
      return None
    if isinstance(e, Const):
      return 0
    if isinstance(e, Var):
      if e.uid == j_uid:
        return 1
      if e.uid not in j_dep:
        return 0
      rhs = ssa_assign_defs.get(e.uid)
      if rhs is None:
        return None
      return _j_affine_coeff(rhs, depth + 1)
    if isinstance(e, ir.Cast):
      return _j_affine_coeff(e.arg, depth + 1)
    if isinstance(e, ir.Prim):
      if e.op == "neg" and len(e.args) == 1:
        c = _j_affine_coeff(e.args[0], depth + 1)
        return None if c is None else -c
      if e.op == "add" and len(e.args) == 2:
        ca = _j_affine_coeff(e.args[0], depth + 1)
        cb = _j_affine_coeff(e.args[1], depth + 1)
        if ca is None or cb is None or abs(ca + cb) > 1:
          return None
        return ca + cb
      if e.op == "sub" and len(e.args) == 2:
        ca = _j_affine_coeff(e.args[0], depth + 1)
        cb = _j_affine_coeff(e.args[1], depth + 1)
        if ca is None or cb is None or abs(ca - cb) > 1:
          return None
        return ca - cb
      if e.op == "mul" and len(e.args) == 2:
        a, b = e.args
        ca = _j_affine_coeff(a, depth + 1)
        cb = _j_affine_coeff(b, depth + 1)
        if ca == 0 and cb == 0:
          return 0
        if ca in (1, -1) and isinstance(b, Const) and not isinstance(b.value, bool) and b.value in (1, -1):
          return ca * int(b.value)
        if cb in (1, -1) and isinstance(a, Const) and not isinstance(a.value, bool) and a.value in (1, -1):
          return cb * int(a.value)
        return None
    # Any other expression (Load, div, mod, select, etc.): valid only if completely j-invariant & load-free
    if not _mentions_any(e, j_dep) and not any(isinstance(y, Load) for y in ir.walk_expr(e)):
      return 0
    return None

  load_dep_vars: set[int] = set()
  inv_assigns = [st for st in pre_stmts if isinstance(st, Assign)] + [
    ast for ast in all_assigns if ast.var.uid not in j_dep
  ]
  changed = True
  while changed:
    changed = False
    for ast in inv_assigns:
      if ast.var.uid not in load_dep_vars and (
        any(isinstance(x, Load) for x in ir.walk_expr(ast.value)) or _mentions_any(ast.value, load_dep_vars)
      ):
        load_dep_vars.add(ast.var.uid)
        changed = True

  has_unit_j_in_for = False
  has_inner_store = False
  has_load_dep_bounds = False

  def _check_invariants_and_strides(stmts: list, in_for: bool) -> bool:
    nonlocal has_unit_j_in_for, has_inner_store, has_load_dep_bounds
    for st in stmts:
      if isinstance(st, ir.Comment) or (isinstance(st, ir.ReleaseScope) and not st.scope.owned):
        continue
      if isinstance(st, Assign):
        is_inv_assign = st.var.uid not in j_dep
        for x in ir.walk_expr(st.value):
          if isinstance(x, Load):
            if is_inv_assign:
              inv_read_bufs.add(x.buf.uid)
            elif _mentions_any(x.index, j_dep):
              if _j_affine_coeff(x.index) not in (1, -1) and any(
                _is_nonunit_j_mul(y, j_dep) for y in ir.walk_expr(x.index)
              ):
                return False
              if in_for:
                has_unit_j_in_for = True
            elif x.buf.uid in written_bufs:
              return False
      elif isinstance(st, Store):
        if _j_affine_coeff(st.index) not in (1, -1):
          return False
        if in_for:
          has_unit_j_in_for = True
          has_inner_store = True
        for x in ir.walk_expr(st.value):
          if isinstance(x, Load):
            if _mentions_any(x.index, j_dep):
              if _j_affine_coeff(x.index) not in (1, -1) and any(
                _is_nonunit_j_mul(y, j_dep) for y in ir.walk_expr(x.index)
              ):
                return False
              if in_for:
                has_unit_j_in_for = True
            elif x.buf.uid in written_bufs:
              return False
      elif isinstance(st, ForRange):
        for bnd in (st.start, st.stop, st.step):
          if _mentions_any(bnd, j_dep):
            return False
          if _mentions_any(bnd, load_dep_vars):
            has_load_dep_bounds = True
          for x in ir.walk_expr(bnd):
            if isinstance(x, Load):
              inv_read_bufs.add(x.buf.uid)
              has_load_dep_bounds = True
        if not _check_invariants_and_strides(st.body, True):
          return False
      elif isinstance(st, ir.IndexMap):
        ext = st.shape[0]
        if _mentions_any(ext, j_dep):
          return False
        if _mentions_any(ext, load_dep_vars):
          has_load_dep_bounds = True
        for x in ir.walk_expr(ext):
          if isinstance(x, Load):
            inv_read_bufs.add(x.buf.uid)
            has_load_dep_bounds = True
        if not _check_invariants_and_strides(st.body, True):
          return False
      elif isinstance(st, If):
        if _mentions_any(st.cond, j_dep):
          return False
        for x in ir.walk_expr(st.cond):
          if isinstance(x, Load):
            inv_read_bufs.add(x.buf.uid)
        if not _check_invariants_and_strides(st.then, in_for):
          return False
        if not _check_invariants_and_strides(st.orelse, in_for):
          return False
      elif isinstance(st, ir.Check):
        if _stmt_mentions_any(st, j_dep):
          return False
        for e in ir.stmt_exprs(st):
          for x in ir.walk_expr(e):
            if isinstance(x, Load):
              inv_read_bufs.add(x.buf.uid)
    return True

  if not _check_invariants_and_strides(main_stmts, False) or not has_unit_j_in_for:
    return False
  # Defer fixed-radius stencils (no inner Store and no data-dependent/ragged loop bounds
  # such as segment offsets) to HostEmitter's clamp-splitting outer vector strip-mining.
  if not has_inner_store and not has_load_dep_bounds:
    return False
  if written_bufs & inv_read_bufs:
    return False

  # 3. Identify cross-segment / loop-carried j-dependent variables needing stack tile buffers.
  seg_counter = 0
  def_segs: dict[int, set[int]] = {}
  use_segs: dict[int, set[int]] = {}
  assign_counts: dict[int, int] = {}
  loop_carried: set[int] = set()

  def _analyze_liveness(stmts: list, in_for: bool) -> None:
    nonlocal seg_counter
    cur_seg: int | None = None
    seen_def_in_cur: set[int] = set()

    for st in stmts:
      if isinstance(st, ir.Comment) or (isinstance(st, ir.ReleaseScope) and not st.scope.owned):
        continue
      if isinstance(st, (ForRange, ir.IndexMap, If)):
        cur_seg = None
        seen_def_in_cur = set()
        if isinstance(st, (ForRange, ir.IndexMap)):
          _analyze_liveness(st.body, True)
        else:
          _analyze_liveness(st.then, in_for)
          _analyze_liveness(st.orelse, in_for)
      else:
        if isinstance(st, ir.Check) or (isinstance(st, Assign) and st.var.uid not in j_dep):
          cur_seg = None
          seen_def_in_cur = set()
          continue
        if cur_seg is None:
          seg_counter += 1
          cur_seg = seg_counter
          seen_def_in_cur = set()
        for e in ir.stmt_exprs(st):
          for x in ir.walk_expr(e):
            if isinstance(x, Var) and x.uid in j_dep and x.uid != j_uid:
              use_segs.setdefault(x.uid, set()).add(cur_seg)
              if in_for and x.uid not in seen_def_in_cur:
                loop_carried.add(x.uid)
        if isinstance(st, Assign) and st.var.uid in j_dep:
          uid = st.var.uid
          def_segs.setdefault(uid, set()).add(cur_seg)
          assign_counts[uid] = assign_counts.get(uid, 0) + 1
          seen_def_in_cur.add(uid)

  _analyze_liveness(main_stmts, False)
  expanded_uids: list[int] = []
  for uid in sorted(def_segs):
    dsegs = def_segs[uid]
    usegs = use_segs.get(uid, set())
    if uid in loop_carried or assign_counts.get(uid, 0) > 1 or len(dsegs) > 1 or bool(usegs - dsegs):
      expanded_uids.append(uid)

  if len(expanded_uids) > 16:
    return False
  expanded_set = set(expanded_uids)

  # 4. Emit L1-tiled row-outer parallel loop: parallelize across (prod(outer), n_jtiles).
  outer_dims = tuple(lp.tmp(d, f"od{m}") for m, d in enumerate(s.shape[:-1]))
  n_dim = outer_dims[0] if len(outer_dims) == 1 else lp.tmp(iprod(outer_dims), "on")
  k_dim = lp.tmp(s.shape[-1], "k")
  max_bits = max((var_types[uid].bits for uid in expanded_uids), default=32)
  jb = 64 if max_bits <= 32 else 32
  jb_c = Const(jb, I)
  raw_njt = idiv(iadd(k_dim, Const(jb - 1, I)), jb_c)
  n_jtiles = lp.tmp(ops.select(cmp("gt", k_dim, ZERO), raw_njt, ZERO), "njt")
  total_tiles = lp.tmp(imul(n_dim, n_jtiles), "ntiles")

  def _emit_chunk(inner: Loops, chunk: Var, start: Var, stop: Var) -> None:
    tile_bufs: dict[int, Var] = {}
    for idx_u, uid in enumerate(expanded_uids):
      tb = Var(f"rl_{var_names[uid]}_{idx_u}", BufType(var_types[uid].strong))
      inner.emit(Alloc(tb, jb_c, zero=False, stack=True))
      tile_bufs[uid] = tb

    tile_v = Var("rl_tile", I)
    tile_blk: list = []
    tlp = inner.sub(tile_blk)
    row = Var("rl_i", I)
    j0 = Var("rl_j0", I)
    jlen = Var("rl_jlen", I)
    one_tile_blk = [
      Assign(row, tile_v),
      Assign(j0, ZERO),
      Assign(jlen, k_dim),
    ]
    multi_tile_blk: list = []
    mlp = tlp.sub(multi_tile_blk)
    r_m = mlp.tmp(idiv(tile_v, n_jtiles), "rl_rm")
    jt_m = mlp.tmp(isub(tile_v, imul(r_m, n_jtiles)), "rl_jt")
    j0_m = mlp.tmp(imul(jt_m, jb_c), "rl_j0m")
    mlp.emit(Assign(row, r_m))
    mlp.emit(Assign(j0, j0_m))
    mlp.emit(Assign(jlen, imin(jb_c, isub(k_dim, j0_m))))
    tlp.emit(If(cmp("eq", n_jtiles, ONE), one_tile_blk, multi_tile_blk))

    outer_subst = _decode_row_outer_coords(tlp, row, outer_dims, outer_vars)
    pre_c = Cloner(outer_subst, home=inner.owner)
    tile_blk.extend(pre_c.block(pre_stmts))

    def _emit_segment(dst_blk: list, run: list, inv_subst: dict[int, Expr]) -> None:
      if not run:
        return
      need_load: list[int] = []
      need_load_set: set[int] = set()
      written_in_run: list[int] = []
      written_set: set[int] = set()
      for st in run:
        for e in ir.stmt_exprs(st):
          for x in ir.walk_expr(e):
            if isinstance(x, Var) and x.uid in expanded_set and x.uid not in written_set and x.uid not in need_load_set:
              need_load_set.add(x.uid)
              need_load.append(x.uid)
        if isinstance(st, Assign) and st.var.uid in expanded_set and st.var.uid not in written_set:
          written_set.add(st.var.uid)
          written_in_run.append(st.var.uid)

      l_var = Var("rl_l", I)
      simd_blk: list = []
      slp = inner.sub(simd_blk)
      j_cur = slp.tmp(iadd(j0, l_var), "rl_j")
      seg_subst: dict[int, Expr] = {**inv_subst, j_uid: j_cur}
      local_exp_vars: dict[int, Var] = {}
      for uid in need_load:
        lv = Var(f"rl_v_{var_names[uid]}", var_types[uid])
        slp.emit(Assign(lv, cast(Load(tile_bufs[uid], l_var), var_types[uid])))
        local_exp_vars[uid] = lv
        seg_subst[uid] = lv
      for uid in written_in_run:
        if uid not in local_exp_vars:
          lv = Var(f"rl_v_{var_names[uid]}", var_types[uid])
          local_exp_vars[uid] = lv
          seg_subst[uid] = lv
      seg_c = Cloner(seg_subst, home=inner.owner)
      for st in run:
        if isinstance(st, Assign) and st.var.uid in local_exp_vars:
          simd_blk.append(Assign(local_exp_vars[st.var.uid], seg_c.expr(st.value)))
        elif isinstance(st, Assign):
          nv = Var(st.var.name, st.var.type)
          simd_blk.append(Assign(nv, seg_c.expr(st.value)))
          seg_c.m[st.var.uid] = nv
        else:
          simd_blk.append(seg_c.stmt(st))
      for uid in written_in_run:
        slp.emit(Store(tile_bufs[uid], l_var, cast(local_exp_vars[uid], var_types[uid].strong)))
      dst_blk.append(ForRange(l_var, ZERO, jlen, ONE, simd_blk, Scope("loop"), simd=True))

    def _emit_block(dst_blk: list, stmts: list, inv_subst: dict[int, Expr]) -> None:
      cur_inv = dict(inv_subst)
      run: list = []
      for st in stmts:
        if isinstance(st, ir.Comment) or (isinstance(st, ir.ReleaseScope) and not st.scope.owned):
          continue
        if isinstance(st, ir.Check):
          _emit_segment(dst_blk, run, cur_inv)
          run.clear()
          c_inv = Cloner(cur_inv, home=inner.owner)
          dst_blk.append(c_inv.stmt(st))
        elif isinstance(st, Assign) and st.var.uid not in j_dep:
          _emit_segment(dst_blk, run, cur_inv)
          run.clear()
          c_inv = Cloner(cur_inv, home=inner.owner)
          nv = Var(st.var.name, st.var.type)
          dst_blk.append(Assign(nv, c_inv.expr(st.value)))
          cur_inv[st.var.uid] = nv
        elif isinstance(st, ForRange):
          _emit_segment(dst_blk, run, cur_inv)
          run.clear()
          c_inv = Cloner(cur_inv, home=inner.owner)
          kv = Var(st.var.name, st.var.type)
          body_inv = {**cur_inv, st.var.uid: kv}
          f_blk: list = []
          _emit_block(f_blk, st.body, body_inv)
          dst_blk.append(
            ForRange(
              kv, c_inv.expr(st.start), c_inv.expr(st.stop), c_inv.expr(st.step), f_blk, Scope("loop"), simd=False
            )
          )
        elif isinstance(st, ir.IndexMap):
          _emit_segment(dst_blk, run, cur_inv)
          run.clear()
          c_inv = Cloner(cur_inv, home=inner.owner)
          kv = Var(st.index[0].name, st.index[0].type)
          body_inv = {**cur_inv, st.index[0].uid: kv}
          f_blk = []
          _emit_block(f_blk, st.body, body_inv)
          dst_blk.append(ForRange(kv, ZERO, c_inv.expr(st.shape[0]), ONE, f_blk, Scope("loop"), simd=False))
        elif isinstance(st, If):
          _emit_segment(dst_blk, run, cur_inv)
          run.clear()
          c_inv = Cloner(cur_inv, home=inner.owner)
          t_blk: list = []
          e_blk: list = []
          _emit_block(t_blk, st.then, cur_inv)
          _emit_block(e_blk, st.orelse, cur_inv)
          dst_blk.append(If(c_inv.expr(st.cond), t_blk, e_blk))
        else:
          run.append(st)
      _emit_segment(dst_blk, run, cur_inv)

    _emit_block(tile_blk, main_stmts, pre_c.m)
    inner.emit(ForRange(tile_v, start, stop, ONE, tile_blk, Scope("loop"), simd=False))

  lp.parallel(total_tiles, _emit_chunk, loc=s.loc, heavy=True, work=None)
  return True


def lower_map(
  lp: Loops,
  s: ir.IndexMap,
  *,
  target=None,
  in_seq_loop: bool = False,
  inner_work: Expr | None = None,
  inner_work_uniform: bool = True,
) -> None:
  shape = tuple(lp.tmp(d, "n") for d in s.shape)
  if s.ordered or not _is_parallel(s):
    simd = True
    if s.ordered:
      simd = False
    elif s.schedule is not None and s.schedule.axes:
      simd = s.schedule.axes[-1] == ir.AxisBinding.SIMD
    lp.nest(shape, s.index, s.body, s.scope, simd=simd)
    return
  total = lp.tmp(iprod(shape), "total")
  nesting = depth(s.body)
  heavy = nesting > 0
  is_cpu = target is None or not target.is_gpu
  uniform_work = inner_work_uniform
  if heavy and inner_work is None:
    count = total if is_cpu and nesting > 1 else None
    inner_work, uniform_work = _work_info(lp.defs, s.body, s.index, partition_count=count)
  need_guard = is_cpu and in_seq_loop and s.warp_reduce is None and s.column_reduce is None and len(s.body) <= 24
  est_guard = lp.tmp(inner_work, "work") if heavy and inner_work is not None and (uniform_work or need_guard) else None
  est = est_guard if uniform_work else None
  cpu_row_chunk = (
    is_cpu
    and len(shape) == 2
    and isinstance(shape[1], Const)
    and not isinstance(shape[1].value, bool)
    and 1 <= int(shape[1].value) <= 16
    and s.warp_reduce is None
    and s.column_reduce is None
    and s.block_resident is None
    and s.split_slice_rows == 0
  )

  def _emit_map_chunk(inner, chunk, start, stop):
    if cpu_row_chunk:
      inner.emit(
        ForRange(
          s.index[0],
          start,
          stop,
          ONE,
          [ForRange(s.index[1], ZERO, shape[1], ONE, s.body, s.scope, simd=True)],
          Scope("loop"),
          simd=False,
        )
      )
    else:
      inner.chunk(shape, s.index, start, stop, s.body, s.scope, cpu_fast=is_cpu)

  if need_guard:
    guard = _cpu_par_guard(lp, total, heavy, est_guard, PAR_NESTED_MAP_MIN_WORK)
    if isinstance(guard, Const) and not guard.value:
      lp.nest(shape, s.index, s.body, s.scope, simd=True)
      return
    if guard is not None:
      par_blk: list = []
      seq_blk: list = []
      par_sub = lp.sub(par_blk)
      par_nchunks = (
        par_sub.tmp(RtCall("num_chunks", (total, Const(False, Bool)), I), "nchunks") if cpu_row_chunk else None
      )
      par_sub.parallel(
        shape[0] if cpu_row_chunk else total,
        _emit_map_chunk,
        nchunks=par_nchunks,
        loc=s.loc,
        work=est,
        heavy=heavy,
      )
      cl = Cloner(home=lp.owner)
      seq_idx = tuple(cl.var(v) for v in s.index)
      seq_body = cl.block(s.body)
      seq_scope = cl.scope(s.scope)
      lp.sub(seq_blk).nest(shape, seq_idx, seq_body, seq_scope, simd=True)
      lp.emit(If(guard, par_blk, seq_blk))
      return
  if is_cpu and not heavy:
    # op_cost charges twelve units for an expensive scalar operation.
    # At eight such operations per element, allow eight times as many
    # workers for a short map. Larger maps still stop at the thread limit.
    # Unknown control flow keeps the ordinary flat-map grain.
    from .analysis import LOOP_COST, op_cost

    scalar_cost = op_cost(s.body)
    if 8 * 12 <= scalar_cost < LOOP_COST:
      est = Const(8, I)
  map_nchunks = lp.tmp(RtCall("num_chunks", (total, Const(False, Bool)), I), "nchunks") if cpu_row_chunk else None
  lp.parallel(
    shape[0] if cpu_row_chunk else total,
    _emit_map_chunk,
    nchunks=map_nchunks,
    loc=s.loc, work=est, heavy=heavy, warp_reduce=s.warp_reduce, column_reduce=s.column_reduce,
    block_resident=s.block_resident, split_slice_rows=s.split_slice_rows,
  )  # fmt: skip


# ---------------------------------------------------------------------------
# IndexReduce
# ---------------------------------------------------------------------------


def emit_online_lse_1exp_step(
  lp: Loops,
  f: ir.Fold,
  acc: Var,
  x: Expr,
  p_accs: list[Var],
  p_xs: list[Expr],
) -> bool:
  """Emit an exact branchless 1-exp combine step when ``f`` is symbolically proven to be
  ``online_lse``. Returns True if emitted, False otherwise."""
  if not (
    len(f.carries) == 1
    and len(p_accs) == 1
    and len(p_xs) == 1
    and f.a.type.name in ("float32", "float64")
    and f.carries[0].a.type.name == f.a.type.name
    and f.op in ("online_lse", "structured", None)
  ):
    return False
  from ..ssa.autodiff import _fold_mentions_inf, _is_online_lse_fold

  if not _is_online_lse_fold(f):
    return False
  t = f.a.type.strong
  cy = f.carries[0]
  guarded = _fold_mentions_inf(f, cy)
  bx = lp.tmp(cast(x, t), "lse_bx")
  raw_px = p_xs[0]
  if isinstance(raw_px, ir.Cast) and isinstance(raw_px.arg, Const):
    raw_px = raw_px.arg
  unit_bs = isinstance(raw_px, Const) and not isinstance(raw_px.value, bool) and float(raw_px.value) == 1.0
  bs = Const(1.0, t) if unit_bs else lp.tmp(cast(p_xs[0], t), "lse_bs")
  mnew = lp.tmp(ops.prim("max", (acc, bx), t), "mnew")
  gt = lp.tmp(ops.prim("gt", (bx, acc), Bool), "lse_gt")
  mlo = lp.tmp(ops.select(gt, acc, bx), "lse_mlo")
  raw_diff = ops.prim("add", (ops.prim("sub", (mlo, mnew), t), ops.prim("sub", (mnew, mnew), t)), t)
  if guarded:
    neginf = Const(float("-inf"), t)
    mext = lp.tmp(ops.prim("eq", (mnew, neginf), Bool), "mext")
    e = lp.tmp(ops.prim("exp", (ops.select(mext, neginf, raw_diff),), t), "lse_e")
    zero_t = Const(0.0, t)
    comb = (
      ops.select(
        gt,
        ops.prim("add", (ops.prim("mul", (p_accs[0], e), t), Const(1.0, t)), t),
        ops.prim("add", (p_accs[0], e), t),
      )
      if unit_bs
      else ops.select(
        gt,
        ops.prim("add", (ops.prim("mul", (p_accs[0], e), t), bs), t),
        ops.prim("add", (p_accs[0], ops.prim("mul", (bs, e), t)), t),
      )
    )
    z_guard = (
      ops.prim("mul", (p_accs[0], zero_t), t)
      if unit_bs
      else ops.prim("add", (ops.prim("mul", (p_accs[0], zero_t), t), ops.prim("mul", (bs, zero_t), t)), t)
    )
    snew = lp.tmp(ops.select(mext, z_guard, comb), "lse_sn")
  else:
    e = lp.tmp(ops.prim("exp", (raw_diff,), t), "lse_e")
    snew = lp.tmp(
      ops.select(
        gt,
        ops.prim("add", (ops.prim("mul", (p_accs[0], e), t), Const(1.0, t)), t),
        ops.prim("add", (p_accs[0], e), t),
      )
      if unit_bs
      else ops.select(
        gt,
        ops.prim("add", (ops.prim("mul", (p_accs[0], e), t), bs), t),
        ops.prim("add", (p_accs[0], ops.prim("mul", (bs, e), t)), t),
      ),
      "lse_sn",
    )
  lp.emit(Assign(acc, mnew))
  lp.emit(Assign(p_accs[0], snew))
  return True


def step(
  lp: Loops,
  f: ir.Fold,
  acc: Var,
  x: Expr,
  scratch: Scope,
  p_accs: list[Var] = (),  # type: ignore[assignment]
  p_xs: list[Expr] = (),  # type: ignore[assignment]
) -> None:
  """Fold ``x`` (and any carried states ``p_xs``) into ``acc`` (and ``p_accs``)."""
  if emit_online_lse_1exp_step(lp, f, acc, x, p_accs, p_xs):
    return
  subst: dict[int, Expr] = {f.a.uid: acc, f.b.uid: x if not f.combine else lp.tmp(x, "x")}
  for c, pa, px in zip(f.carries, p_accs, p_xs):
    subst[c.a.uid] = pa
    subst[c.b.uid] = px if not f.combine else lp.tmp(px, "px")
  c = Cloner(subst)
  lp.block.extend(c.block(f.combine))
  destinations = [acc, *p_accs]
  values = [c.expr(f.combined), *(c.expr(cy.combined) for cy in f.carries)]
  if f.carries:
    # Tuple assignment must also snapshot bare accumulator variables (e.g. swaps).
    saved = [Var("next", v.type) for v in values]
    lp.block.extend(Assign(tmp, v) for tmp, v in zip(saved, values))
    values = saved
  lp.block.extend(Assign(dst, val) for dst, val in zip(destinations, values))
  lp.owner.owned.extend(c.scope(scratch).owned)  # this copy's buffers go with its surroundings


def first(lp: Loops, s: ir.IndexReduce, at: tuple[Expr, ...], accs: list[Var], p_accs: list[list[Var]]) -> None:
  """Start every accumulator (and its carried states) from the value at index ``at``."""
  c = Cloner({v.uid: e for v, e in zip(s.index, at)})
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  lp.block.extend(c.block(body))
  for f, acc, pas in zip(s.folds, accs, p_accs):
    lp.emit(Assign(acc, cast(c.expr(f.value), acc.type)))
    for cy, pa in zip(f.carries, pas):
      lp.emit(Assign(pa, cast(c.expr(cy.value), pa.type)))
  if s.scope.owned:
    lp.owner.owned.extend(c.scope(s.scope).owned)  # what the copy allocated is released with its surroundings


def identity(op: str | None, t) -> Const | None:
  """The value that changes nothing when folded with ``op``, if there is one."""
  import numpy as np

  kind = t.kind
  if op in ("add", "or", "bitor", "bitxor"):
    return Const(False if kind == "b" else 0, t)
  if op in ("mul", "and"):
    return Const(True if kind == "b" else 1, t)
  if op == "bitand" and kind in "biu":
    return Const(True, t) if kind == "b" else Const(int(np.array(-1).astype(t.strong.name)), t)
  if op in ("min", "max"):
    top = op == "min"
    if kind == "f":
      return Const(float("inf") if top else float("-inf"), t)
    if kind == "b":
      return Const(top, t)
    if kind in "iu":
      info = np.iinfo(t.strong.name)
      return Const(int(info.max if top else info.min), t)
  return None


def hint(s: ir.IndexReduce, accs: list[Var]):
  """Tell backends the loop is a fold that may be vectorised."""
  if s.where is not None:
    return None
  op = s.folds[0].op
  if not all(f.op == op and not f.combine and not f.carries for f in s.folds):
    return None
  if op in ("add", "mul"):
    return (op, list(accs))
  if op in ("or", "and", "bor", "band", "bxor") and all(f.a.type.kind in "biu" for f in s.folds):
    return (op, list(accs))
  if op in ("min", "max") and all(f.a.type.kind in "iu" for f in s.folds):
    return (op, list(accs))
  return None


_CPU_ONLINE_LSE_BLOCK = 256


def _cpu_chunked_online_lse_info(s: ir.IndexReduce, target) -> tuple[bool, bool]:
  """Return ``(eligible, guarded_neginf)`` for CPU L1-chunked 2-pass SIMD ``online_lse`` lowering.

  Recognizes any single-fold, single-carry, unfiltered float32/float64 ``IndexReduce``
  whose combiner is symbolically proven by ``_is_online_lse_fold`` to implement the
  exact unit-temperature ``online_lse`` monoid (covering both compiler-fused unit/weighted
  log-sum-exp and arbitrary user-defined ``par.reduce`` online LSE combiners).
  """
  if target is not None and getattr(target, "is_gpu", False):
    return False, False
  if s.where is not None or not s.shape or len(s.folds) != 1:
    return False, False
  f = s.folds[0]
  if len(f.carries) != 1:
    return False, False
  cy = f.carries[0]
  if f.a.type.name not in ("float32", "float64") or cy.a.type.name not in ("float32", "float64"):
    return False, False
  if f.op not in ("online_lse", "structured", None):
    return False, False
  from ..ssa.autodiff import _fold_mentions_inf, _is_online_lse_fold

  if not _is_online_lse_fold(f):
    return False, False
  return True, _fold_mentions_inf(f, cy)


def _emit_cpu_chunked_online_lse(
  dst_lp: Loops,
  red_s: ir.IndexReduce,
  red_body: list,
  red_scratch: list[Scope],
  shape: tuple[Expr, ...],
  start: Expr,
  stop: Expr,
  acc: Var,
  pacc: Var,
  *,
  seeded_acc: bool,
  guarded_neginf: bool,
) -> None:
  """Lower an ``online_lse`` reduction range ``[start, stop)`` into L1-chunked
  2-pass SIMD blocks (B = 256) using stack-allocated scratch buffers.

  Each block evaluates ``red_body`` exactly once (Pass 1) to populate stack buffer(s)
  and find the exact IEEE NaN-propagating block maximum ``m_blk``, then computes
  ``s_blk = sum_k w_k * exp(x_k - m_blk)`` in a flat auto-vectorizable SIMD reduction
  loop (Pass 2, 1 vectorized ``exp``/element instead of 2 serial ``exp``s), merging
  into ``(acc, pacc)`` via the fold's own combiner once per 256 elements.
  """
  f = red_s.folds[0]
  cy = f.carries[0]
  sc = red_scratch[0]
  t = f.a.type
  ct = cy.a.type
  unit_weight = isinstance(cy.value, Const) and not isinstance(cy.value.value, bool) and float(cy.value.value) == 1.0

  if not seeded_acc:
    dst_lp.emit(Assign(acc, Const(float("-inf"), t)))
    dst_lp.emit(Assign(pacc, Const(0.0, ct)))

  x_buf = Var("lse_x", BufType(t.strong))
  dst_lp.emit(Alloc(x_buf, Const(_CPU_ONLINE_LSE_BLOCK, I), zero=False, stack=True))
  w_buf: Var | None = None
  if not unit_weight:
    w_buf = Var("lse_w", BufType(ct.strong))
    dst_lp.emit(Alloc(w_buf, Const(_CPU_ONLINE_LSE_BLOCK, I), zero=False, stack=True))

  b0 = Var("lse_b0", I)
  block_body: list = []
  blp = dst_lp.sub(block_body)
  blen = blp.tmp(imin(Const(_CPU_ONLINE_LSE_BLOCK, I), isub(stop, b0)), "lse_blen")

  # Pass 1a: evaluate body once per element into stack buffer(s) (pure vectorizable map,
  # free of any loop-carried reduction dependency).
  k_var = Var("lse_k", I)
  xv = Var("lse_xv", t)
  if len(shape) == 1:
    p1_body: list = [Assign(red_s.index[0], iadd(b0, k_var)), *red_body]
    p1_body.append(Assign(xv, cast(f.value, t)))
    p1_body.append(Store(x_buf, k_var, cast(xv, t.strong)))
    if w_buf is not None:
      p1_body.append(Store(w_buf, k_var, cast(cy.value, ct.strong)))
    p1_body.append(ir.ReleaseScope(red_s.scope))
    blp.emit(ForRange(k_var, ZERO, blen, ONE, p1_body, red_s.scope, simd=True))
  else:
    b1 = blp.tmp(iadd(b0, blen), "lse_b1")
    blp.emit(Assign(k_var, ZERO))
    p1_body = list(red_body)
    p1_body.append(Assign(xv, cast(f.value, t)))
    p1_body.append(Store(x_buf, k_var, cast(xv, t.strong)))
    if w_buf is not None:
      p1_body.append(Store(w_buf, k_var, cast(cy.value, ct.strong)))
    p1_body.append(Assign(k_var, iadd(k_var, ONE)))
    p1_body.append(ir.ReleaseScope(red_s.scope))
    blp.chunk(shape, red_s.index, b0, b1, p1_body, red_s.scope, simd=False)

  # Pass 1b: SIMD multi-lane exact IEEE NaN-propagating block maximum over L1-resident x_buf.
  m_blk = Var("lse_m", t)
  bmax_fn = "block_max_f32" if t.name == "float32" else "block_max_f64"
  blp.emit(Assign(m_blk, RtCall(bmax_fn, (x_buf, blen), t, pure=True)))

  # Pass 2: SIMD exp-sum over the L1-resident block buffer.
  s_blk = Var("lse_s", ct)
  k2 = Var("lse_k2", I)
  x_ld = cast(Load(x_buf, k2), t)
  shifted = ops.prim("sub", (x_ld, m_blk), t)
  if w_buf is None and t.name == "float32":
    exp_term: Expr = cast(RtCall("simd_expf_nonpos", (shifted,), t, pure=True), ct)
  else:
    exp_term = cast(ops.prim("exp", (shifted,), t), ct)
  add_term = ops.prim("mul", (cast(Load(w_buf, k2), ct), exp_term), ct) if w_buf is not None else exp_term
  p2_loop = ForRange(
    k2,
    ZERO,
    blen,
    ONE,
    [Assign(s_blk, ops.prim("add", (s_blk, add_term), ct))],
    Scope("loop"),
    simd=True,
    reduction=("add", [s_blk]),
  )
  p2_normal = [Assign(s_blk, Const(0.0, ct)), p2_loop]

  if guarded_neginf:
    if w_buf is not None:
      k_z = Var("lse_kz", I)
      zero_loop = ForRange(
        k_z,
        ZERO,
        blen,
        ONE,
        [
          Assign(
            s_blk,
            ops.prim("add", (s_blk, ops.prim("mul", (cast(Load(w_buf, k_z), ct), Const(0.0, ct)), ct)), ct),
          )
        ],
        Scope("loop"),
        simd=True,
        reduction=("add", [s_blk]),
      )
      neginf_blk: list = [Assign(s_blk, Const(0.0, ct)), zero_loop]
    else:
      neginf_blk = [Assign(s_blk, Const(0.0, ct))]
    p2_multi: list = [If(cmp("eq", m_blk, Const(float("-inf"), t)), neginf_blk, p2_normal)]
  else:
    p2_multi = p2_normal

  one_elem_val: Expr = Const(1.0, ct) if w_buf is None else cast(Load(w_buf, ZERO), ct)
  blp.emit(If(cmp("eq", blen, ONE), [Assign(s_blk, one_elem_val)], p2_multi))

  # Merge block summary (m_blk, s_blk) into running (acc, pacc) via the fold's combiner.
  merge_blk: list = []
  step(blp.sub(merge_blk), f, acc, m_blk, sc, [pacc], [s_blk])
  if seeded_acc:
    block_body.extend(merge_blk)
  else:
    blp.emit(If(cmp("eq", b0, start), [Assign(acc, m_blk), Assign(pacc, s_blk)], merge_blk))

  dst_lp.emit(ForRange(b0, start, stop, Const(_CPU_ONLINE_LSE_BLOCK, I), block_body, Scope("loop"), simd=False))


def lower_reduce(lp: Loops, s: ir.IndexReduce, scratch: list[Scope], final=None, *, target=None) -> None:
  shape = tuple(lp.tmp(d, "n") for d in s.shape)
  total = lp.tmp(iprod(shape), "total")
  folds = s.folds
  seeded = folds[0].init is not None  # all folds of one statement agree on this
  accs = [Var("acc", f.a.type) for f in folds]
  p_accs = [[Var("pacc", cy.a.type) for cy in f.carries] for f in folds]
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]

  def steps(
    inner: Loops,
    targets: list[Var],
    p_targets: list[list[Var]],
    *,
    red_s: ir.IndexReduce = s,
    red_body: list = body,
    red_folds: list = folds,
    red_scratch: list[Scope] = scratch,
  ) -> list:
    blk = list(red_body)
    sub = inner.sub(blk, red_s.scope)
    for f, acc, pas, sc in zip(red_folds, targets, p_targets, red_scratch):
      step(sub, f, acc, f.value, sc, pas, [cy.value for cy in f.carries])
    if red_s.where is not None:  # FilterReduce: the element counts only where the predicate holds
      blk = [*red_s.pre, If(red_s.where, blk, [])]
    blk.append(ir.ReleaseScope(red_s.scope))
    return blk

  def check_not_empty(dst_lp: Loops) -> None:
    for f in folds:
      if f.empty is not None:
        dst_lp.emit(ir.Check(cmp("gt", total, 0), f.empty))
        return

  chunked_lse, lse_guarded_neginf = _cpu_chunked_online_lse_info(s, target)

  def emit_serial(
    dst_lp: Loops, red_s: ir.IndexReduce, red_body: list, red_scratch: list[Scope], check_empty: bool
  ) -> None:
    red_folds = red_s.folds
    if chunked_lse:
      if seeded:
        for f, acc, pas in zip(red_folds, accs, p_accs):
          dst_lp.emit(Assign(acc, cast(f.init, acc.type)))
          for cy, pa in zip(f.carries, pas):
            if cy.init is not None:
              dst_lp.emit(Assign(pa, cast(cy.init, pa.type)))
      elif check_empty:
        check_not_empty(dst_lp)
      _emit_cpu_chunked_online_lse(
        dst_lp,
        red_s,
        red_body,
        red_scratch,
        shape,
        ZERO,
        total,
        accs[0],
        p_accs[0][0],
        seeded_acc=seeded,
        guarded_neginf=lse_guarded_neginf,
      )
      return
    if seeded:
      for f, acc, pas in zip(red_folds, accs, p_accs):
        dst_lp.emit(Assign(acc, cast(f.init, acc.type)))
        for cy, pa in zip(f.carries, pas):
          if cy.init is not None:
            dst_lp.emit(Assign(pa, cast(cy.init, pa.type)))
      dst_lp.nest(
        shape,
        red_s.index,
        steps(dst_lp, accs, p_accs, red_s=red_s, red_body=red_body, red_folds=red_folds, red_scratch=red_scratch),
        red_s.scope,
        hint(red_s, accs),
      )
    elif red_s.where is not None:
      # Unseeded filtered reduction: element 0 may be masked out, so seed on the first
      # active element (where red_s.where is True) using a has_val guard.
      has_val = Var("has_val", Bool)
      dst_lp.emit(Assign(has_val, Const(False, Bool)))
      for acc, pas in zip(accs, p_accs):
        dst_lp.emit(Assign(acc, Const(False if acc.type is Bool else 0, acc.type)))
        for pa in pas:
          dst_lp.emit(Assign(pa, Const(False if pa.type is Bool else 0, pa.type)))
      blk = list(red_body)
      then_step: list = []
      sub_step = dst_lp.sub(then_step, red_s.scope)
      for f, acc, pas, sc in zip(red_folds, accs, p_accs, red_scratch):
        step(sub_step, f, acc, f.value, sc, pas, [cy.value for cy in f.carries])
      else_seed: list = []
      for f, acc, pas in zip(red_folds, accs, p_accs):
        else_seed.append(Assign(acc, cast(f.value, acc.type)))
        for cy, pa in zip(f.carries, pas):
          else_seed.append(Assign(pa, cast(cy.value, pa.type)))
      else_seed.append(Assign(has_val, Const(True, Bool)))
      blk.append(If(has_val, then_step, else_seed))
      wrapped = [*red_s.pre, If(red_s.where, blk, []), ir.ReleaseScope(red_s.scope)]
      dst_lp.nest(shape, red_s.index, wrapped, red_s.scope)
      if check_empty:
        for f in red_folds:
          if f.empty is not None:
            dst_lp.emit(ir.Check(has_val, f.empty))
            break
    else:
      if check_empty:
        check_not_empty(dst_lp)
      first(dst_lp, red_s, dst_lp.unravel(ZERO, shape), accs, p_accs)
      if shape:
        dst_lp.chunk(
          shape,
          red_s.index,
          ONE,
          total,
          steps(dst_lp, accs, p_accs, red_s=red_s, red_body=red_body, red_folds=red_folds, red_scratch=red_scratch),
          red_s.scope,
          hint(red_s, accs),
        )

  def _fold_is_parallel_assoc(f: ir.Fold) -> bool:
    if f.op is not None:
      return True
    from .algebraic_properties import is_associative_fold

    ok, _ = is_associative_fold(f)
    return ok

  def _where_identity_const(f: ir.Fold) -> Const | None:
    if f.carries or f.combine or f.op in ("min", "max"):
      return None
    return identity(f.op, f.a.type)

  def _can_gpu_block_reduce() -> bool:
    if target is None or getattr(target, "kind", None) != "cuda":
      return False
    if any(
      isinstance(
        st,
        (
          ParLoop,
          Alloc,
          Store,
          ir.IndexMap,
          ir.IndexReduce,
          ir.IndexScan,
          ir.IndexFilter,
          ir.IndexExpand,
          ir.IndexScatter,
        ),
      )
      for st in ir.walk_stmts([*s.pre, *body])
    ):
      return False
    for f in folds:
      if any(
        isinstance(
          st,
          (
            ParLoop,
            Alloc,
            Store,
            ir.Check,
            ir.IndexMap,
            ir.IndexReduce,
            ir.IndexScan,
            ir.IndexFilter,
            ir.IndexExpand,
            ir.IndexScatter,
          ),
        )
        for st in ir.walk_stmts(f.combine)
      ):
        return False
      for t in (f.a.type.strong, *(cy.a.type.strong for cy in f.carries)):
        if isinstance(t, BufType) or t.itemsize > 8:
          return False
    return True

  use_gpu_block_reduce = _can_gpu_block_reduce()
  where_id_consts = [_where_identity_const(f) for f in folds] if (s.where is not None and seeded) else []
  use_has_partials = s.where is not None and (
    use_gpu_block_reduce or not seeded or any(c is None for c in where_id_consts)
  )

  def emit_parallel(dst_lp: Loops, heavy_flag: bool, check_empty: bool) -> None:
    if use_gpu_block_reduce:
      total_pos = dst_lp.tmp(imax(total, ZERO), "br_tot")
      nchunks = dst_lp.tmp(
        imin(Const(256, I), ops.prim("floordiv", (iadd(total_pos, Const(255, I)), Const(256, I)), I)),
        "br_nblocks",
      )
    else:
      nchunks = dst_lp.tmp(RtCall("num_chunks", (total, Const(True, Bool)), I), "nchunks")
    partials = []
    p_partials: list[list[Var]] = []
    for f in folds:
      buf = Var("partials", BufType(f.a.type.strong))
      dst_lp.emit(Alloc(buf, nchunks))
      lp.owner.owned.append(buf)  # for the error path; released below as soon as they are combined
      partials.append(buf)
      pbufs: list[Var] = []
      for cy in f.carries:
        pbuf = Var("p_partials", BufType(cy.a.type.strong))
        dst_lp.emit(Alloc(pbuf, nchunks))
        lp.owner.owned.append(pbuf)
        pbufs.append(pbuf)
      p_partials.append(pbufs)
    has_partials: Var | None = None
    if use_has_partials:
      has_partials = Var("has_partials", BufType(Bool))
      dst_lp.emit(Alloc(has_partials, nchunks))
      lp.owner.owned.append(has_partials)

    block_reduce_plan: ir.BlockReducePlan | None = None
    if use_gpu_block_reduce:
      br_cl = Cloner(home=lp.owner)
      br_idx = tuple(br_cl.var(v) for v in s.index)
      br_pre = br_cl.block(s.pre)
      br_where = None if s.where is None else br_cl.expr(s.where)
      br_body = br_cl.block(body)
      br_folds = tuple(br_cl.fold(f) for f in folds)
      block_reduce_plan = ir.BlockReducePlan(
        shape=shape,
        total=total,
        nblocks=nchunks,
        index=br_idx,
        pre=br_pre,
        where=br_where,
        body=br_body,
        folds=br_folds,
        partials=tuple(partials),
        p_partials=tuple(tuple(pbs) for pbs in p_partials),
        has_partials=has_partials,
        threads=256,
      )

    def chunk_body(inner: Loops, chunk, start, stop):
      local = [Var("acc", f.a.type) for f in folds]
      p_local = [[Var("pacc", cy.a.type) for cy in f.carries] for f in folds]
      if s.where is None:
        if chunked_lse:
          _emit_cpu_chunked_online_lse(
            inner,
            s,
            body,
            scratch,
            shape,
            start,
            stop,
            local[0],
            p_local[0][0],
            seeded_acc=False,
            guarded_neginf=lse_guarded_neginf,
          )
        else:
          first(inner, s, inner.unravel(start, shape), local, p_local)
          inner.chunk(shape, s.index, iadd(start, 1), stop, steps(inner, local, p_local), s.scope, hint(s, local))
      elif not use_has_partials:  # seeded filtered fold with proven safe identity
        for acc, id_c in zip(local, where_id_consts):
          assert id_c is not None
          inner.emit(Assign(acc, id_c))
        inner.chunk(shape, s.index, start, stop, steps(inner, local, p_local), s.scope)
      else:
        # General filtered parallel chunk: tracks whether any element matched ``s.where``
        # so arbitrary associative combiners (seeded or unseeded, scalar or multi-field,
        # with or without an identity) preserve exact sequential semantics.
        local_has = Var("has_val", Bool)
        inner.emit(Assign(local_has, Const(False, Bool)))
        for acc, pas in zip(local, p_local):
          inner.emit(Assign(acc, Const(False if acc.type is Bool else 0, acc.type)))
          for pa in pas:
            inner.emit(Assign(pa, Const(False if pa.type is Bool else 0, pa.type)))
        blk = list(body)
        then_step: list = []
        sub_step = inner.sub(then_step, s.scope)
        for f, acc, pas, sc in zip(folds, local, p_local, scratch):
          step(sub_step, f, acc, f.value, sc, pas, [cy.value for cy in f.carries])
        else_seed: list = []
        for f, acc, pas in zip(folds, local, p_local):
          else_seed.append(Assign(acc, cast(f.value, acc.type)))
          for cy, pa in zip(f.carries, pas):
            else_seed.append(Assign(pa, cast(cy.value, pa.type)))
        else_seed.append(Assign(local_has, Const(True, Bool)))
        blk.append(If(local_has, then_step, else_seed))
        wrapped = [*s.pre, If(s.where, blk, []), ir.ReleaseScope(s.scope)]
        inner.chunk(shape, s.index, start, stop, wrapped, s.scope)
        assert has_partials is not None
        inner.emit(Store(has_partials, chunk, local_has))
      for f, buf, acc, pbufs, pas in zip(folds, partials, local, p_partials, p_local):
        inner.emit(Store(buf, chunk, cast(acc, f.a.type.strong)))
        for cy, pbuf, pa in zip(f.carries, pbufs, pas):
          inner.emit(Store(pbuf, chunk, cast(pa, cy.a.type.strong)))

    dst_lp.parallel(
      total, chunk_body, kind="reduce", nchunks=nchunks, loc=s.loc, heavy=heavy_flag, block_reduce=block_reduce_plan
    )

    def combine_partials(c: Expr) -> list:
      blk: list = []
      sub = dst_lp.sub(blk)
      for f, buf, acc, pbufs, pas, sc in zip(folds, partials, accs, p_partials, p_accs, scratch):
        loaded = cast(Load(buf, c), acc.type)
        if f.op is None or f.carries or f.combine or f.op == "structured":
          p_loaded = [cast(Load(pbuf, c), pa.type) for pbuf, pa in zip(pbufs, pas)]
          step(sub, f, acc, loaded, sc, pas, p_loaded)
        else:
          blk.append(Assign(acc, cast(ops.prim(f.op, (acc, loaded), acc.type), acc.type)))
      return blk

    def assign_partials(c: Expr) -> list:
      blk: list = []
      for buf, acc, pbufs, pas in zip(partials, accs, p_partials, p_accs):
        blk.append(Assign(acc, cast(Load(buf, c), acc.type)))
        for pbuf, pa in zip(pbufs, pas):
          blk.append(Assign(pa, cast(Load(pbuf, c), pa.type)))
      return blk

    comb_lp = dst_lp.sub(final.body) if final is not None else dst_lp
    c = Var("c", I)
    if use_has_partials:
      assert has_partials is not None
      if seeded:
        for f, acc, pas in zip(folds, accs, p_accs):
          comb_lp.emit(Assign(acc, cast(f.init, acc.type)))
          for cy, pa in zip(f.carries, pas):
            if cy.init is not None:
              comb_lp.emit(Assign(pa, cast(cy.init, pa.type)))
        comb_lp.emit(
          ForRange(c, ZERO, nchunks, ONE, [If(Load(has_partials, c), combine_partials(c), [])], Scope("loop"))
        )
      else:
        any_has = Var("has_val", Bool)
        comb_lp.emit(Assign(any_has, Const(False, Bool)))
        for acc, pas in zip(accs, p_accs):
          comb_lp.emit(Assign(acc, Const(False if acc.type is Bool else 0, acc.type)))
          for pa in pas:
            comb_lp.emit(Assign(pa, Const(False if pa.type is Bool else 0, pa.type)))
        merge_chunk = [
          If(
            any_has,
            combine_partials(c),
            [*assign_partials(c), Assign(any_has, Const(True, Bool))],
          )
        ]
        comb_lp.emit(ForRange(c, ZERO, nchunks, ONE, [If(Load(has_partials, c), merge_chunk, [])], Scope("loop")))
        if check_empty:
          for f in folds:
            if f.empty is not None:
              comb_lp.emit(ir.Check(any_has, f.empty))
              break
    elif seeded:
      for f, acc, pas in zip(folds, accs, p_accs):
        comb_lp.emit(Assign(acc, cast(f.init, acc.type)))
        for cy, pa in zip(f.carries, pas):
          if cy.init is not None:
            comb_lp.emit(Assign(pa, cast(cy.init, pa.type)))
      comb_lp.emit(ForRange(c, ZERO, nchunks, ONE, combine_partials(c), Scope("loop")))
    else:
      if check_empty:
        check_not_empty(comb_lp)
      for buf, acc, pbufs, pas in zip(partials, accs, p_partials, p_accs):
        comb_lp.emit(Assign(acc, cast(Load(buf, ZERO), acc.type)))
        for pbuf, pa in zip(pbufs, pas):
          comb_lp.emit(Assign(pa, cast(Load(pbuf, ZERO), pa.type)))
      comb_lp.emit(ForRange(c, ONE, nchunks, ONE, combine_partials(c), Scope("loop")))
    for buf in partials:
      (final.releases if final is not None else comb_lp.block).append(ir.Release(buf))
    for pbufs in p_partials:
      for pbuf in pbufs:
        (final.releases if final is not None else comb_lp.block).append(ir.Release(pbuf))
    if has_partials is not None:
      (final.releases if final is not None else comb_lp.block).append(ir.Release(has_partials))

  used_final = False
  if _is_parallel(s) and all(_fold_is_parallel_assoc(f) for f in folds):
    heavy_flag = depth(body) > 0
    is_cpu = target is None or not target.is_gpu
    if is_cpu and final is None:
      est = lp.tmp(work(lp.defs, body, s.index), "work") if heavy_flag else None
      guard = _cpu_par_guard(lp, total, heavy_flag, est, PAR_REDUCE_MIN_WORK)
      if isinstance(guard, Const) and not guard.value:
        emit_serial(lp, s, body, scratch, check_empty=True)
      elif guard is not None:
        if not seeded and s.where is None:
          check_not_empty(lp)
        branch_check_empty = s.where is not None
        par_blk: list = []
        seq_blk: list = []
        emit_parallel(lp.sub(par_blk), heavy_flag, check_empty=branch_check_empty)
        cl = Cloner(home=lp.owner)
        seq_idx = tuple(cl.var(v) for v in s.index)
        seq_pre = cl.block(s.pre)
        seq_where = None if s.where is None else cl.expr(s.where)
        seq_body = cl.block(body)
        seq_scope = cl.scope(s.scope)
        seq_folds = [cl.fold(f) for f in folds]
        s_seq = ir.IndexReduce(
          s.shape, seq_idx, seq_body, seq_folds, seq_scope, lp.owner, False, s.loc, seq_pre, seq_where
        )
        emit_serial(lp.sub(seq_blk), s_seq, seq_body, [cl.scope(sc) for sc in scratch], check_empty=branch_check_empty)
        lp.emit(If(guard, par_blk, seq_blk))
      else:
        emit_parallel(lp, heavy_flag, check_empty=True)
    else:
      emit_parallel(lp, heavy_flag, check_empty=True)
      used_final = final is not None
  else:
    emit_serial(lp, s, body, scratch, check_empty=True)
  res_lp = lp.sub(final.body) if used_final and final is not None else lp
  for f, acc, pas in zip(folds, accs, p_accs):
    res_lp.emit(Assign(f.result, acc))
    for cy, pa in zip(f.carries, pas):
      res_lp.emit(Assign(cy.result, pa))


# ---------------------------------------------------------------------------
# IndexFilter
# ---------------------------------------------------------------------------


def lower_filter(lp: Loops, s: ir.IndexFilter, target=None) -> None:
  """Compaction: count, allocate, write.  In parallel: count the survivors
  of every chunk, turn the counts into where each chunk writes, then let
  every chunk write."""
  n = lp.tmp(s.n, "n")

  def counting(inner: Loops, start: Expr, stop: Expr, count: Var) -> None:
    c = Cloner()  # the body runs in both passes
    i = c.var(s.index)
    blk = c.block(s.body)
    blk.append(Assign(count, iadd(count, cast(c.expr(s.keep), I))))
    blk.append(ir.ReleaseScope(c.scope(s.scope)))
    inner.emit(Assign(count, ZERO))
    inner.emit(ForRange(i, start, stop, ONE, blk, c.scope(s.scope), True, ("add", [count])))

  def writing(inner: Loops, start: Expr, stop: Expr, pos: Var) -> None:
    blk = list(s.body)
    blk.append(If(s.keep, [Store(s.out, pos, cast(s.index, s.out.type.elt)), Assign(pos, iadd(pos, 1))], []))
    blk.append(ir.ReleaseScope(s.scope))
    inner.emit(ForRange(s.index, start, stop, ONE, blk, s.scope))

  if not _is_parallel(s):
    count = Var("count", I)
    counting(lp, ZERO, n, count)
    lp.emit(Assign(s.count, count))
    lp.emit(Alloc(s.out, s.count))
    pos = Var("pos", I)
    lp.emit(Assign(pos, ZERO))
    writing(lp, ZERO, n, pos)
    return

  use_gpu_block_filter = (
    target is not None
    and getattr(target, "kind", None) == "cuda"
    and not any(
      isinstance(
        st,
        (
          ParLoop,
          Alloc,
          Store,
          ir.IndexMap,
          ir.IndexReduce,
          ir.IndexScan,
          ir.IndexFilter,
          ir.IndexExpand,
          ir.IndexScatter,
        ),
      )
      for st in ir.walk_stmts(s.body)
    )
  )
  bf_tile = 2048
  if use_gpu_block_filter:
    n_pos = lp.tmp(imax(n, ZERO), "bf_n")
    nchunks = lp.tmp(ops.prim("floordiv", (iadd(n_pos, Const(bf_tile - 1, I)), Const(bf_tile, I)), I), "nchunks")
  else:
    nchunks = lp.tmp(RtCall("num_chunks", (n, Const(True, Bool)), I), "nchunks")
  starts = Var("starts", BufType(I))
  lp.emit(Alloc(starts, nchunks))
  lp.owner.owned.append(starts)  # for the error path; released below

  def count_chunk(inner: Loops, chunk, start, stop):
    count = Var("count", I)
    if use_gpu_block_filter:
      bst = inner.tmp(imul(chunk, Const(bf_tile, I)), "bf_st")
      bsp = inner.tmp(imin(iadd(bst, Const(bf_tile, I)), n), "bf_sp")
      counting(inner, bst, bsp, count)
    else:
      counting(inner, start, stop, count)
    inner.emit(Store(starts, chunk, count))

  count_bf_plan: ir.BlockFilterPlan | None = None
  if use_gpu_block_filter:
    cf_cl = Cloner(home=lp.owner)
    cf_idx = cf_cl.var(s.index)
    cf_body = cf_cl.block(s.body)
    cf_keep = cf_cl.expr(s.keep)
    count_bf_plan = ir.BlockFilterPlan(
      mode="count",
      n=n_pos,
      index=cf_idx,
      body=cf_body,
      keep=cf_keep,
      starts=starts,
      out=None,
      tile_items=bf_tile,
      threads=256,
    )

  # neither loop is a map as far as backends are concerned: a chunk is a unit
  lp.parallel(n, count_chunk, kind="reduce", nchunks=nchunks, loc=s.loc, block_filter=count_bf_plan)
  running, c, here = Var("nnz", I), Var("c", I), Var("count", I)
  lp.emit(Assign(running, ZERO))
  shift = [Assign(here, Load(starts, c)), Store(starts, c, running), Assign(running, iadd(running, here))]
  lp.emit(ForRange(c, ZERO, nchunks, ONE, shift, Scope("loop")))
  lp.emit(Assign(s.count, running))
  lp.emit(Alloc(s.out, s.count))

  def write_chunk(inner: Loops, chunk, start, stop):
    pos = Var("pos", I)
    inner.emit(Assign(pos, Load(starts, chunk)))
    if use_gpu_block_filter:
      bst = inner.tmp(imul(chunk, Const(bf_tile, I)), "bf_wst")
      bsp = inner.tmp(imin(iadd(bst, Const(bf_tile, I)), n), "bf_wsp")
      writing(inner, bst, bsp, pos)
    else:
      writing(inner, start, stop, pos)

  write_bf_plan: ir.BlockFilterPlan | None = None
  if use_gpu_block_filter:
    wf_cl = Cloner(home=lp.owner)
    wf_idx = wf_cl.var(s.index)
    wf_body = wf_cl.block(s.body)
    wf_keep = wf_cl.expr(s.keep)
    write_bf_plan = ir.BlockFilterPlan(
      mode="write",
      n=n_pos,
      index=wf_idx,
      body=wf_body,
      keep=wf_keep,
      starts=starts,
      out=s.out,
      tile_items=bf_tile,
      threads=256,
    )

  write_blk: list = []
  lp.sub(write_blk).parallel(n, write_chunk, kind="reduce", nchunks=nchunks, loc=s.loc, block_filter=write_bf_plan)
  lp.emit(If(cmp("gt", s.count, ZERO), write_blk, []))
  lp.emit(ir.Release(starts))


# ---------------------------------------------------------------------------
# IndexExpand (1-to-K flatmap / ragged compaction)
# ---------------------------------------------------------------------------


def lower_expand(lp: Loops, s: ir.IndexExpand, target=None) -> None:
  """Two-pass 1-to-K ragged compaction:
  1. Compute ``count[i]`` into ``offsets[i + 1]`` in parallel.
  2. In-place parallel inclusive prefix sum on ``offsets[1..n]`` -> CSR offsets + ``total``.
  3. Allocate output buffers to ``total`` and emit ``k in [0, count[i])`` in parallel.
  When ``s.values`` is empty (count-only DCE), step 3 is skipped completely."""
  n = lp.tmp(s.n, "n")
  n1 = lp.tmp(iadd(n, ONE), "n1")
  lp.emit(Alloc(s.offsets, n1, zero=True))

  # Pass 1: count[i] -> offsets[i + 1]
  def count_range(inner: Loops, start: Expr, stop: Expr) -> None:
    blk = list(s.count_body)
    blk.append(Store(s.offsets, iadd(s.index, ONE), cast(s.count, Int64)))
    blk.append(ir.ReleaseScope(s.count_scope))
    inner.emit(ForRange(s.index, start, stop, ONE, blk, s.count_scope, True))

  if not _is_parallel(s):
    count_range(lp, ZERO, n)
    # Serial in-place inclusive scan of offsets[1..n]
    run = Var("run", Int64)
    lp.emit(Assign(run, Const(0, Int64)))
    ci = Var("ci", I)
    sblk = [
      Assign(run, ops.prim("add", (run, Load(s.offsets, ci)), Int64)),
      Store(s.offsets, ci, run),
    ]
    lp.emit(ForRange(ci, ONE, n1, ONE, sblk, Scope("loop")))
  else:
    w_count, u_count = _work_info(lp.defs, s.count_body, (s.index,))
    lp.parallel(n, lambda inner, _c, st, sp: count_range(inner, st, sp), loc=s.loc, work=w_count if u_count else None)

    # Parallel in-place inclusive scan on offsets[1..n]
    is_gpu = target is not None and target.is_gpu
    nchunks = lp.tmp(RtCall("num_chunks", (n, Const(True, Bool)), I), "nchunks")
    carries = Var("carries", BufType(Int64))
    lp.emit(Alloc(carries, nchunks))
    lp.owner.owned.append(carries)

    def sum_chunk(inner: Loops, chunk: Var, st: Expr, sp: Expr) -> None:
      acc = Var("acc", Int64)
      i = Var("i", I)
      inner.emit(Assign(acc, Const(0, Int64)))
      blk = [Assign(acc, ops.prim("add", (acc, Load(s.offsets, iadd(i, ONE))), Int64))]
      inner.emit(ForRange(i, st, sp, ONE, blk, Scope("loop")))
      inner.emit(Store(carries, chunk, acc))

    lp.parallel(n, sum_chunk, kind="reduce", nchunks=nchunks, loc=s.loc)

    def scan_carries(inner: Loops) -> None:
      run = Var("run", Int64)
      c = Var("c", I)
      cur = Var("cur", Int64)
      inner.emit(Assign(run, Const(0, Int64)))
      cblk = [
        Assign(cur, Load(carries, c)),
        Store(carries, c, run),
        Assign(run, ops.prim("add", (run, cur), Int64)),
      ]
      inner.emit(ForRange(c, ZERO, nchunks, ONE, cblk, Scope("loop")))

    if is_gpu:
      lp.parallel(nchunks, lambda inner, _c, _st, _sp: scan_carries(inner), kind="reduce", nchunks=ONE, loc=s.loc)
    else:
      scan_carries(lp)

    def add_chunk(inner: Loops, chunk: Var, st: Expr, sp: Expr) -> None:
      run = Var("run", Int64)
      i = Var("i", I)
      inner.emit(Assign(run, Load(carries, chunk)))
      blk = [
        Assign(run, ops.prim("add", (run, Load(s.offsets, iadd(i, ONE))), Int64)),
        Store(s.offsets, iadd(i, ONE), run),
      ]
      inner.emit(ForRange(i, st, sp, ONE, blk, Scope("loop")))

    lp.parallel(n, add_chunk, kind="reduce", nchunks=nchunks, loc=s.loc)
    lp.emit(ir.Release(carries))

  lp.emit(Assign(s.total, cast(Load(s.offsets, n), I)))

  # Pass 2: emit values (skipped when count-only DCE cleared s.values)
  if not s.values:
    return
  for buf, _ in s.values:
    lp.emit(Alloc(buf, s.total))

  def emit_range(inner: Loops, start: Expr, stop: Expr) -> None:
    ei = Var("ei", I)
    base = Var("base", I)
    end = Var("end", I)
    cnt = Var("cnt", I)
    cl = Cloner({s.index.uid: ei})
    k = cl.var(s.emit_index)
    eblk = cl.block(s.emit_body)
    for buf, val in s.values:
      eblk.append(Store(buf, iadd(base, k), cl.expr(val)))
    eblk.append(ir.ReleaseScope(cl.scope(s.emit_scope)))
    outer_blk = [
      Assign(base, cast(Load(s.offsets, ei), I)),
      Assign(end, cast(Load(s.offsets, iadd(ei, ONE)), I)),
      Assign(cnt, isub(end, base)),
      ForRange(k, ZERO, cnt, ONE, eblk, cl.scope(s.emit_scope)),
    ]
    inner.emit(ForRange(ei, start, stop, ONE, outer_blk, Scope("loop")))

  if not _is_parallel(s):
    emit_range(lp, ZERO, n)
  else:
    # Variable-length ragged emit: use dynamic scheduling (cost = 0) to balance skewed rows.
    lp.parallel(n, lambda inner, _c, st, sp: emit_range(inner, st, sp), loc=s.loc, heavy=True, work=None)


# ---------------------------------------------------------------------------
# IndexScan
# ---------------------------------------------------------------------------


GPU_SINGLE_SCAN_MAX = 2048  # max elements for a 1-launch GPU scan without carries round-trip


def _can_lower_chained_scan(s: ir.IndexScan, target) -> tuple[int, int] | None:
  """Return ``(threads, tile_items)`` if ``s`` can lower to a single-pass CUDA
  decoupled look-back scan kernel, else ``None``."""
  if target is None or getattr(target, "kind", None) != "cuda":
    return None
  if s.scope.owned:
    return None
  f = s.fold
  field_types = [f.a.type.strong, *(cy.a.type.strong for cy in f.carries)]
  if len(field_types) > 8:
    return None
  if any(not isinstance(t, ScalarType) or t.bits > 64 for t in field_types):
    return None
  disallowed = (Alloc, ParLoop, ir.CallSub, While, *ir.OPERATORS)
  for blk in (s.body, f.combine, s.emit):
    for st in ir.walk_stmts(blk):
      if isinstance(st, disallowed):
        return None
      if isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
        return None
  if any(isinstance(st, (Store, ir.Check)) for st in ir.walk_stmts(f.combine)):
    return None
  # Coalesced emit executes after SMEM transpose and cannot read locals defined in s.body.
  body_defs = set(defined(s.body))
  if body_defs:
    emit_used = {
      x.uid for st in ir.walk_stmts(s.emit) for e in ir.stmt_exprs(st) for x in ir.walk_expr(e) if isinstance(x, Var)
    }
    if body_defs & emit_used:
      return None
  # Check SMEM budget (<= 32 KiB for tile buffer across all state fields)
  threads = 256
  row_bytes = sum(max(1, t.bits // 8) for t in field_types)
  for ipt in (4, 2, 1):
    tile_items = threads * ipt
    if tile_items * row_bytes <= 32768:
      return threads, tile_items
  return None


def lower_scan(lp: Loops, s: ir.IndexScan, scratch: Scope, target=None) -> None:
  """A loop that carries the accumulator; when the combiner is associative,
  two parallel passes instead: fold every chunk, turn the chunk totals into
  each chunk's starting value, then scan the chunks.

  On GPU targets, small scans (``n <= GPU_SINGLE_SCAN_MAX``) run in a single
  1-chunk device kernel with zero ``carries`` buffer or host sync, and larger
  scans prefix ``carries`` in a 1-chunk device kernel so no intermediate
  host-device round-trip occurs."""
  f = s.fold
  n = lp.tmp(s.n, "n")
  seeded = f.init is not None
  strong = f.a.type.strong
  p_strongs = [cy.a.type.strong for cy in f.carries]

  def value_at(
    inner: Loops,
    at: Expr,
    acc: Var,
    pas: list[Var],
    emit: bool,
    join: Expr | None = None,
    p_join: list[Expr] | None = None,
    unless: Expr | None = None,
  ):
    """``(acc, *pas)`` = the value at ``at`` (folded onto ``(join, *p_join)`` if given,
    except where ``unless`` holds), from a copy of the body."""
    c = Cloner({s.index.uid: at})
    result = c.var(f.result)
    p_results = [c.var(cy.result) for cy in f.carries]
    inner.block.extend(c.block(s.body))
    x = inner.tmp(c.expr(f.value), "x")
    pxs = [inner.tmp(c.expr(cy.value), "px") for cy in f.carries]
    if join is None:
      inner.emit(Assign(acc, cast(x, acc.type)))
      for pa, px in zip(pas, pxs, strict=True):
        inner.emit(Assign(pa, cast(px, pa.type)))
    else:
      assert p_join is not None
      joined: list = [Assign(acc, join), *(Assign(pa, pj) for pa, pj in zip(pas, p_join, strict=True))]
      step(inner.sub(joined), f, acc, x, scratch, pas, pxs)
      if unless is None:
        inner.block.extend(joined)
      else:
        direct: list = [
          Assign(acc, cast(x, acc.type)),
          *(Assign(pa, cast(px, pa.type)) for pa, px in zip(pas, pxs, strict=True)),
        ]
        inner.block.append(If(unless, direct, joined))
    if emit:
      inner.emit(Assign(result, acc))
      for pr, pa in zip(p_results, pas, strict=True):
        inner.emit(Assign(pr, pa))
      inner.block.extend(c.stmt(t) for t in s.emit)
    inner.owner.owned.extend(c.scope(s.scope).owned)

  def rest(inner: Loops, start: Expr, stop: Expr, acc: Var, pas: list[Var], emit: bool, fresh: bool) -> None:
    """Fold (and with ``emit``, emit) the indices ``[start, stop)`` onto ``(acc, *pas)``."""
    c = Cloner() if fresh else None
    index = s.index if c is None else c.var(s.index)
    scope = s.scope if c is None else c.scope(s.scope)
    blk = list(s.body) if c is None else c.block(s.body)
    val = f.value if c is None else c.expr(f.value)
    pvals = [cy.value if c is None else c.expr(cy.value) for cy in f.carries]
    step(inner.sub(blk, scope), f, acc, val, scratch, pas, pvals)
    if emit:
      result = f.result if c is None else c.var(f.result)
      p_results = [cy.result if c is None else c.var(cy.result) for cy in f.carries]
      blk.append(Assign(result, acc))
      for pr, pa in zip(p_results, pas, strict=True):
        blk.append(Assign(pr, pa))
      blk.extend(s.emit if c is None else [c.stmt(t) for t in s.emit])
    blk.append(ir.ReleaseScope(scope))
    inner.emit(ForRange(index, start, stop, ONE, blk, scope))

  if not _is_parallel(s):
    acc = Var("acc", f.a.type)
    pas = [Var("pacc", cy.a.type) for cy in f.carries]
    if seeded:
      lp.emit(Assign(acc, cast(f.init, acc.type)))
      for cy, pa in zip(f.carries, pas, strict=True):
        lp.emit(Assign(pa, cast(cy.init, pa.type)))
      rest(lp, ZERO, n, acc, pas, True, False)
    else:
      head: list = []
      value_at(lp.sub(head), ZERO, acc, pas, True)
      lp.emit(If(cmp("gt", n, 0), head, []))
      rest(lp, ONE, n, acc, pas, True, False)
    return

  if target is not None and target.is_gpu:
    cs_cfg = _can_lower_chained_scan(s, target)
    if cs_cfg is not None:
      cs_threads, cs_tile_items = cs_cfg
      field_types = [strong, *p_strongs]
      cs_blk: list = []
      cslp = lp.sub(cs_blk)
      tile_c = Const(cs_tile_items, I)
      num_tiles = cslp.tmp(idiv(iadd(n, Const(cs_tile_items - 1, I)), tile_c), "cs_ntiles")
      status_buf = Var("cs_status", BufType(Int32))
      cslp.emit(Alloc(status_buf, iadd(num_tiles, ONE), zero=True))
      lp.owner.owned.append(status_buf)
      agg_bufs: list[Var] = []
      prefix_bufs: list[Var] = []
      for ft in field_types:
        ab = Var("cs_agg", BufType(ft))
        pb = Var("cs_pfx", BufType(ft))
        cslp.emit(Alloc(ab, num_tiles, zero=False))
        cslp.emit(Alloc(pb, num_tiles, zero=False))
        lp.owner.owned.extend([ab, pb])
        agg_bufs.append(ab)
        prefix_bufs.append(pb)

      def fallback_scan(inner: Loops, _chunk, start, stop):
        acc = Var("acc", f.a.type)
        pas = [Var("pacc", cy.a.type) for cy in f.carries]
        if seeded:
          inner.emit(Assign(acc, cast(f.init, acc.type)))
          for cy, pa in zip(f.carries, pas, strict=True):
            inner.emit(Assign(pa, cast(cy.init, pa.type)))
          rest(inner, start, stop, acc, pas, True, True)
        else:
          value_at(inner, start, acc, pas, True)
          rest(inner, iadd(start, 1), stop, acc, pas, True, True)

      cs_plan = ir.ChainedScanPlan(
        n=n,
        index=s.index,
        body=list(s.body),
        fold=f,
        emit=list(s.emit),
        status_buf=status_buf,
        agg_bufs=tuple(agg_bufs),
        prefix_bufs=tuple(prefix_bufs),
        tile_items=cs_tile_items,
        threads=cs_threads,
      )
      cslp.parallel(
        n,
        fallback_scan,
        kind="reduce",
        nchunks=ONE,
        loc=s.loc,
        heavy=depth(s.body) > 0,
        chained_scan=cs_plan,
      )
      cslp.emit(ir.Release(status_buf))
      for ab, pb in zip(agg_bufs, prefix_bufs, strict=True):
        cslp.emit(ir.Release(ab))
        cslp.emit(ir.Release(pb))
      lp.emit(If(cmp("gt", n, ZERO), cs_blk, []))
      return

    single_blk: list = []

    def single_scan(inner: Loops, _chunk, start, stop):
      acc = Var("acc", f.a.type)
      pas = [Var("pacc", cy.a.type) for cy in f.carries]
      if seeded:
        inner.emit(Assign(acc, cast(f.init, acc.type)))
        for cy, pa in zip(f.carries, pas, strict=True):
          inner.emit(Assign(pa, cast(cy.init, pa.type)))
        rest(inner, start, stop, acc, pas, True, True)
      else:
        value_at(inner, start, acc, pas, True)
        rest(inner, iadd(start, 1), stop, acc, pas, True, True)

    single_run: list = []
    lp.sub(single_run).parallel(n, single_scan, kind="reduce", nchunks=ONE, loc=s.loc, heavy=depth(s.body) > 0)
    single_blk.append(If(cmp("gt", n, ZERO), single_run, []))

    multi_blk: list = []
    mlp = lp.sub(multi_blk)
    nchunks = mlp.tmp(RtCall("num_chunks", (n, Const(True, Bool)), I), "nchunks")
    carries = Var("carries", BufType(strong))
    mlp.emit(Alloc(carries, nchunks))
    lp.owner.owned.append(carries)
    p_carries: list[Var] = []
    for ps in p_strongs:
      pc = Var("p_carries", BufType(ps))
      mlp.emit(Alloc(pc, nchunks))
      lp.owner.owned.append(pc)
      p_carries.append(pc)

    def fold_chunk(inner: Loops, chunk, start, stop):
      acc = Var("acc", f.a.type)
      pas = [Var("pacc", cy.a.type) for cy in f.carries]
      value_at(inner, start, acc, pas, False)
      rest(inner, iadd(start, 1), stop, acc, pas, False, True)
      inner.emit(Store(carries, chunk, cast(acc, strong)))
      for pc, pa, ps in zip(p_carries, pas, p_strongs, strict=True):
        inner.emit(Store(pc, chunk, cast(pa, ps)))

    mlp.parallel(n, fold_chunk, kind="reduce", nchunks=nchunks, loc=s.loc)

    def prefix_carries(inner: Loops, _chunk, start, stop):
      carry, c, total_v = Var("carry", f.a.type), Var("c", I), Var("total", f.a.type)
      p_carry = [Var("pcarry", cy.a.type) for cy in f.carries]
      p_total = [Var("ptotal", cy.a.type) for cy in f.carries]
      shift: list = [Assign(total_v, cast(Load(carries, c), total_v.type)), Store(carries, c, cast(carry, strong))]
      for pc, pt, pcv, ps in zip(p_carries, p_total, p_carry, p_strongs, strict=True):
        shift.append(Assign(pt, cast(Load(pc, c), pt.type)))
        shift.append(Store(pc, c, cast(pcv, ps)))
      step(inner.sub(shift), f, carry, total_v, scratch, p_carry, p_total)
      if seeded:
        inner.emit(Assign(carry, cast(f.init, carry.type)))
        for cy, pcv in zip(f.carries, p_carry, strict=True):
          inner.emit(Assign(pcv, cast(cy.init, pcv.type)))
        inner.emit(ForRange(c, start, stop, ONE, shift, Scope("loop")))
      else:
        inner.emit(Assign(carry, cast(Load(carries, start), carry.type)))
        for pc, pcv in zip(p_carries, p_carry, strict=True):
          inner.emit(Assign(pcv, cast(Load(pc, start), pcv.type)))
        inner.emit(ForRange(c, iadd(start, 1), stop, ONE, shift, Scope("loop")))

    prefix_run: list = []
    mlp.sub(prefix_run).parallel(nchunks, prefix_carries, kind="reduce", nchunks=ONE, loc=s.loc)
    mlp.emit(If(cmp("gt", nchunks, ZERO), prefix_run, []))

    def scan_chunk(inner: Loops, chunk, start, stop):
      acc = Var("acc", f.a.type)
      pas = [Var("pacc", cy.a.type) for cy in f.carries]
      before = cast(Load(carries, chunk), acc.type)
      p_before = [cast(Load(pc, chunk), pa.type) for pc, pa in zip(p_carries, pas, strict=True)]
      value_at(
        inner, start, acc, pas, True, join=before, p_join=p_before, unless=None if seeded else cmp("eq", chunk, 0)
      )
      rest(inner, iadd(start, 1), stop, acc, pas, True, False)

    mlp.parallel(n, scan_chunk, kind="reduce", nchunks=nchunks, loc=s.loc)
    mlp.emit(ir.Release(carries))
    for pc in p_carries:
      mlp.emit(ir.Release(pc))
    lp.emit(If(cmp("le", n, Const(GPU_SINGLE_SCAN_MAX, I)), single_blk, multi_blk))
    return

  nchunks = lp.tmp(RtCall("num_chunks", (n, Const(True, Bool)), I), "nchunks")
  carries = Var("carries", BufType(strong))
  lp.emit(Alloc(carries, nchunks))
  lp.owner.owned.append(carries)  # for the error path; released below
  p_carries = []
  for ps in p_strongs:
    pc = Var("p_carries", BufType(ps))
    lp.emit(Alloc(pc, nchunks))
    lp.owner.owned.append(pc)
    p_carries.append(pc)

  def fold_chunk(inner: Loops, chunk, start, stop):
    acc = Var("acc", f.a.type)
    pas = [Var("pacc", cy.a.type) for cy in f.carries]
    value_at(inner, start, acc, pas, False)
    rest(inner, iadd(start, 1), stop, acc, pas, False, True)
    inner.emit(Store(carries, chunk, cast(acc, strong)))
    for pc, pa, ps in zip(p_carries, pas, p_strongs, strict=True):
      inner.emit(Store(pc, chunk, cast(pa, ps)))

  # neither loop is a map as far as backends are concerned: a chunk is a unit
  lp.parallel(n, fold_chunk, kind="reduce", nchunks=nchunks, loc=s.loc)
  # carries[c] becomes the fold of everything before chunk c
  carry, c, total = Var("carry", f.a.type), Var("c", I), Var("total", f.a.type)
  p_carry = [Var("pcarry", cy.a.type) for cy in f.carries]
  p_total = [Var("ptotal", cy.a.type) for cy in f.carries]
  shift: list = [Assign(total, cast(Load(carries, c), total.type)), Store(carries, c, cast(carry, strong))]
  for pc, pt, pcv, ps in zip(p_carries, p_total, p_carry, p_strongs, strict=True):
    shift.append(Assign(pt, cast(Load(pc, c), pt.type)))
    shift.append(Store(pc, c, cast(pcv, ps)))
  step(lp.sub(shift), f, carry, total, scratch, p_carry, p_total)
  if seeded:
    lp.emit(Assign(carry, cast(f.init, carry.type)))
    for cy, pcv in zip(f.carries, p_carry, strict=True):
      lp.emit(Assign(pcv, cast(cy.init, pcv.type)))
    lp.emit(ForRange(c, ZERO, nchunks, ONE, shift, Scope("loop")))
  else:
    some: list = [Assign(carry, cast(Load(carries, ZERO), carry.type))]
    for pc, pcv in zip(p_carries, p_carry, strict=True):
      some.append(Assign(pcv, cast(Load(pc, ZERO), pcv.type)))
    some.append(ForRange(c, ONE, nchunks, ONE, shift, Scope("loop")))
    lp.emit(If(cmp("gt", nchunks, 0), some, []))

  def scan_chunk(inner: Loops, chunk, start, stop):
    acc = Var("acc", f.a.type)
    pas = [Var("pacc", cy.a.type) for cy in f.carries]
    before = cast(Load(carries, chunk), acc.type)
    p_before = [cast(Load(pc, chunk), pa.type) for pc, pa in zip(p_carries, pas, strict=True)]
    # without an init the first chunk has nothing before it
    value_at(inner, start, acc, pas, True, join=before, p_join=p_before, unless=None if seeded else cmp("eq", chunk, 0))
    rest(inner, iadd(start, 1), stop, acc, pas, True, False)

  lp.parallel(n, scan_chunk, kind="reduce", nchunks=nchunks, loc=s.loc)
  lp.emit(ir.Release(carries))
  for pc in p_carries:
    lp.emit(ir.Release(pc))


# ---------------------------------------------------------------------------
# IndexWavefront (2D / banded anti-diagonal semiring DP)
# ---------------------------------------------------------------------------


def lower_stencil(lp: Loops, s: ir.IndexWavefront) -> None:
  """Visit independent cells by hyperplane and recycle expired planes."""
  lags = tuple(sum(a * b for a, b in zip(s.normal, d)) for d in s.offsets)
  pivot = min((i for i, h in enumerate(s.normal) if h), key=lambda i: abs(s.normal[i]))
  others = tuple(i for i in range(len(s.shape)) if i != pivot)
  for result, boundary in zip(s.results, s.initial):
    lp.emit(Assign(result, boundary))
  nonempty = cmp("gt", s.shape[0], ZERO)
  for dim in s.shape[1:]:
    nonempty = ops.land(nonempty, cmp("gt", dim, ZERO))
  live = lp.sub([])
  tail = tuple(s.shape[i] for i in others)
  width = live.tmp(iprod(tail), "plane_width")
  lo = hi = ZERO
  for weight, extent in zip(s.normal, s.shape):
    contribution = imul(Const(weight, I), isub(extent, ONE))
    if weight < 0:
      lo = iadd(lo, contribution)
    else:
      hi = iadd(hi, contribution)
  first_plane = live.tmp(lo, "first_plane")
  span = live.tmp(iadd(isub(hi, first_plane), ONE), "plane_count")
  slots = live.tmp(imin(Const(1 + max(lags), I), span), "ring_depth")
  capacity = live.tmp(imul(slots, width), "ring_size")
  rings = [Var("wf_ring", BufType(v.type)) for v in s.results]
  for ring in rings:
    live.emit(Alloc(ring, iadd(capacity, ONE)))
    lp.owner.owned.append(ring)
  plane = Var("plane", I)
  step = live.sub([])

  def plane_base(lag):
    return step.tmp(imul(ops.imod(isub(plane, Const(lag, I)), slots), width), "plane_base")

  bases = {lag: plane_base(lag) for lag in sorted({0, *lags})}
  first = s.coords[pivot]
  axes = tuple(s.coords[i] for i in others)
  lane = row_major_index(axes, tail)
  numerator = iadd(plane, first_plane)
  for i in others:
    numerator = isub(numerator, imul(Const(s.normal[i], I), s.coords[i]))
  coefficient = Const(s.normal[pivot], I)
  first_value = idiv(numerator, coefficient) if coefficient.value != 1 else numerator
  cell = step.sub([], s.scope)
  for delta, lag, fields, boundary in zip(s.offsets, lags, s.predecessors, s.boundaries):
    inside = Const(True, Bool)
    for coord, dim, distance in zip(s.coords, s.shape, delta):
      if distance > 0:
        inside = ops.land(inside, cmp("ge", coord, Const(distance, I)))
      elif distance < 0:
        inside = ops.land(inside, cmp("lt", coord, iadd(dim, Const(distance, I))))
    displacement = row_major_index(tuple(Const(delta[i], I) for i in others), tail)
    at = iadd(bases[lag], isub(lane, displacement))
    cell.emit(
      If(
        inside,
        [Assign(v, Load(r, at)) for v, r in zip(fields, rings)],
        [Assign(v, e) for v, e in zip(fields, boundary)],
      )
    )
  cell.block.extend(s.body)
  for ring, value in zip(rings, s.next_vals):
    cell.emit(Store(ring, iadd(bases[0], lane), value))
  # A signed normal can visit the requested corner before the last plane.
  corner = cmp("eq", s.coords[0], isub(s.shape[0], ONE))
  for c, dim in zip(s.coords[1:], s.shape[1:]):
    corner = ops.land(corner, cmp("eq", c, isub(dim, ONE)))
  cell.emit(If(corner, [Store(r, capacity, v) for r, v in zip(rings, s.next_vals)], []))
  valid = ops.land(cmp("ge", first, ZERO), cmp("lt", first, s.shape[pivot]))
  if abs(coefficient.value) != 1:
    valid = ops.land(valid, cmp("eq", imul(first, coefficient), numerator))
  body = [Assign(first, first_value), If(valid, cell.block, [])]
  lower_map(step, ir.IndexMap(tail, axes, body, s.scope, parallel=True, loc=s.loc))
  live.emit(ForRange(plane, ZERO, span, ONE, step.block, Scope("loop", lp.owner)))
  final = capacity
  for result, ring in zip(s.results, rings):
    live.emit(Assign(result, Load(ring, final)))
    live.emit(ir.Release(ring))
  lp.emit(If(nonempty, live.block, []))


def lower_wavefront(lp: Loops, s: ir.IndexWavefront, target=None, *, tiling: bool = True) -> None:
  """Lower an ``IndexWavefront`` via macro-tile hyperplane blocking when legal,
  falling back to unblocked anti-diagonal / hyperplane lowering otherwise."""
  from .wavefront_blocking import lower_blocked_wavefront

  if lower_blocked_wavefront(lp, s, target=target, tiling=tiling):
    return
  if not s.legacy_edges:
    lower_stencil(lp, s)
    return
  m = lp.tmp(s.shape[0], "wf_m")
  n = lp.tmp(s.shape[1], "wf_n")
  k_fields = len(s.results)
  band = lp.tmp(s.band, "wf_band") if s.band is not None else None

  # Default outputs when m == 0 or n == 0
  for rvar, ic in zip(s.results, s.initial):
    lp.emit(Assign(rvar, cast(ic, rvar.type)))
  if s.track_max and s.max_val is not None:
    lp.emit(Assign(s.max_val, cast(s.initial[0], s.max_val.type)))
    lp.emit(Assign(s.best_i, Const(-1, s.best_i.type)))
    lp.emit(Assign(s.best_j, Const(-1, s.best_j.type)))

  ring_size = lp.tmp(imul(Const(3, I), imax(m, ONE)), "wf_rsz")
  rings = [Var(f"wf_r{f}", BufType(rvar.type.strong)) for f, rvar in enumerate(s.results)]
  for rb in rings:
    lp.emit(Alloc(rb, ring_size))
    lp.owner.owned.append(rb)

  non_empty_blk: list = []
  ne = lp.sub(non_empty_blk)
  num_diags = ne.tmp(isub(iadd(m, n), ONE), "wf_ndiag")
  d = Var("wf_d", I)
  d_body: list = []
  db = ne.sub(d_body)
  cur_slot = db.tmp(ops.imod(d, Const(3, I)), "wf_cs")
  prev1_slot = db.tmp(ops.imod(iadd(d, Const(2, I)), Const(3, I)), "wf_p1")
  prev2_slot = db.tmp(ops.imod(iadd(d, ONE), Const(3, I)), "wf_p2")
  cur_base = db.tmp(imul(cur_slot, m), "wf_cb")
  p1_base = db.tmp(imul(prev1_slot, m), "wf_p1b")
  p2_base = db.tmp(imul(prev2_slot, m), "wf_p2b")

  i_lo = imax(ZERO, isub(d, isub(n, ONE)))
  i_hi = imin(isub(m, ONE), d)
  if band is not None:
    i_lo = imax(i_lo, idiv(iadd(isub(d, band), ONE), Const(2, I)))
    i_hi = imin(i_hi, idiv(iadd(d, band), Const(2, I)))
  i_lo_v = db.tmp(i_lo, "wf_ilo")
  i_hi_v = db.tmp(iadd(i_hi, ONE), "wf_ihi")

  inner_blk: list = []
  ib = db.sub(inner_blk)
  iv = s.coords[0]
  jv = s.coords[1]
  ib.emit(Assign(jv, isub(d, iv)))

  has_top = cmp("gt", iv, ZERO)
  has_left = cmp("gt", jv, ZERO)
  if band is not None:
    has_top = ops.land(has_top, cmp("le", isub(jv, isub(iv, ONE)), band))
    has_left = ops.land(has_left, cmp("le", isub(iv, isub(jv, ONE)), band))
  has_top_v = ib.tmp(has_top, "wf_ht")
  has_left_v = ib.tmp(has_left, "wf_hl")
  has_diag_v = ib.tmp(ops.land(cmp("gt", iv, ZERO), cmp("gt", jv, ZERO)), "wf_hd")
  safe_im1 = ib.tmp(imax(isub(iv, ONE), ZERO), "wf_im1")

  for f in range(k_fields):
    rb = rings[f]
    ft = s.results[f].type.strong
    top_load = Load(rb, iadd(p1_base, safe_im1))
    left_load = Load(rb, iadd(p1_base, iv))
    diag_load = Load(rb, iadd(p2_base, safe_im1))
    diag_fallback = ops.select(
      cmp("gt", jv, ZERO),
      cast(s.boundaries[0][f], ft),
      ops.select(cmp("gt", iv, ZERO), cast(s.boundaries[1][f], ft), cast(s.initial[f], ft)),
    )
    ib.emit(Assign(s.predecessors[0][f], ops.select(has_top_v, top_load, cast(s.boundaries[0][f], ft))))
    ib.emit(Assign(s.predecessors[1][f], ops.select(has_left_v, left_load, cast(s.boundaries[1][f], ft))))
    ib.emit(Assign(s.predecessors[2][f], ops.select(has_diag_v, diag_load, diag_fallback)))

  inner_blk.extend(s.body)
  for f in range(k_fields):
    val_f = ib.tmp(cast(s.next_vals[f], s.results[f].type.strong), f"wf_nv{f}")
    ib.emit(Store(rings[f], iadd(cur_base, iv), val_f))
    if f == 0 and s.track_max and s.max_val is not None:
      better = cmp("gt", val_f, s.max_val)
      ib.emit(
        If(
          better,
          [
            Assign(s.max_val, val_f),
            Assign(s.best_i, cast(iv, s.best_i.type)),
            Assign(s.best_j, cast(jv, s.best_j.type)),
          ],
          [],
        )
      )
  inner_blk.append(ir.ReleaseScope(s.scope))

  db.emit(ForRange(iv, i_lo_v, i_hi_v, ONE, inner_blk, s.scope, simd=not s.track_max))
  ne.emit(ForRange(d, ZERO, num_diags, ONE, d_body, Scope("loop")))

  # Read final cell (m - 1, n - 1) on anti-diagonal (m + n - 2) if in band
  last_d = ne.tmp(isub(num_diags, ONE), "wf_ld")
  last_base = ne.tmp(imul(ops.imod(last_d, Const(3, I)), m), "wf_lb")
  last_pos = ne.tmp(iadd(last_base, isub(m, ONE)), "wf_lp")
  read_last = [Assign(rvar, cast(Load(rings[f], last_pos), rvar.type)) for f, rvar in enumerate(s.results)]
  if s.band is not None:
    ne.emit(If(cmp("le", imax(isub(m, n), isub(n, m)), s.band), read_last, []))
  else:
    ne.block.extend(read_last)

  lp.emit(If(ops.land(cmp("gt", m, ZERO), cmp("gt", n, ZERO)), non_empty_blk, []))
  for rb in rings:
    lp.emit(ir.Release(rb))


# ---------------------------------------------------------------------------
# IndexTile
# ---------------------------------------------------------------------------


def row_major_index(index: tuple[Expr, ...], shape: tuple[Expr, ...]) -> Expr:
  """Flat row-major offset of ``index`` inside ``shape``."""
  if not index:
    return ZERO
  acc = index[0]
  for i, d in zip(index[1:], shape[1:]):
    acc = iadd(imul(acc, d), i)
  return acc


def emit_tile_stage(lp: Loops, st: ir.TileStage, defs: dict[int, Expr], owner: Scope, target=None) -> None:
  """Fill a tile-local staged buffer ``st.buf`` over ``st.shape``."""
  shape = tuple(lp.tmp(d, "sn") for d in st.shape)
  count = lp.tmp(iprod(shape), "scount")
  lp.emit(Alloc(st.buf, count))
  owner.owned.append(st.buf)
  body = lower_block(list(st.body), defs, st.scope, target)
  body.append(Store(st.buf, row_major_index(st.index, shape), cast(st.value, st.buf.type.elt)))
  body.append(ir.ReleaseScope(st.scope))
  lp.nest(shape, st.index, body, st.scope)


def jam_register_tile(lp: Loops, s: ir.IndexTile, defs: dict[int, Expr], owner: Scope, target=None) -> bool:
  """Lower a compile-time ``level="register"`` N-D micro-tile whose body is
  ``before; IndexReduce; after`` by jamming all ``prod(tile_shape)`` copies of
  the inner reduction into one multi-fold ``IndexReduce`` (generalized N-D
  register blocking)."""
  import itertools

  from ..syntax.clone import defined

  if s.stages or s.scope.owned:
    return False
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  # Body must be an inner IndexMap over ``s.extent`` whose body is before; IndexReduce; after
  if len(body) != 1 or not isinstance(body[0], ir.IndexMap) or body[0].ordered or body[0].scope.owned:
    return False
  imap = body[0]
  if len(imap.shape) != len(s.shape):
    return False
  factors: list[int] = []
  for b in s.tile_shape:
    if b is None:
      factors.append(1)
    elif isinstance(b, Const) and b.value >= 1:
      factors.append(int(b.value))
    else:
      return False
  if all(f == 1 for f in factors):
    return False
  ibody = [t for t in imap.body if not (isinstance(t, ir.ReleaseScope) and t.scope is imap.scope)]
  where = [k for k, t in enumerate(ibody) if isinstance(t, ir.IndexReduce)]
  if len(where) != 1:
    return False
  red = ibody[where[0]]
  if red.where is not None:
    return False
  before, after = ibody[: where[0]], ibody[where[0] + 1 :]
  if any(isinstance(t, ir.Store) for t in before):
    return False

  # Reduction extent must not depend on the jammed element coordinates; hoist
  # the rewritten outer expression so it never references vars defined in `before`.
  elem_vars = {v.uid for v in (*s.origin, *s.extent, *imap.index)} | set(defined(before))
  outer_red_raw = [outer_expr(defs, d, elem_vars) for d in red.shape]
  if any(d is None for d in outer_red_raw):
    return False
  outer_red_shape = tuple(lp.tmp(d, "rnk") for d in outer_red_raw)  # type: ignore[arg-type]

  shape = tuple(lp.tmp(d, "rn") for d in s.shape)

  def emit_single(inner: Loops, coords: tuple[Expr, ...]) -> None:
    # Single element at global-within-tile ``coords``: origin = coords, extent = 1, imap.index = 0
    subst: dict[int, Expr] = {}
    for o, e, v, c in zip(s.origin, s.extent, imap.index, coords):
      subst[o.uid] = c
      subst[e.uid] = ONE
      subst[v.uid] = ZERO
    cl = Cloner(subst)
    inner.block.extend(lower_block(cl.block(before + [red] + after), defs, owner, target))

  def emit_jammed(inner: Loops, base_coords: tuple[Expr, ...], block_sizes: tuple[int, ...]) -> None:
    """Jam all ``prod(block_sizes)`` elements starting at ``base_coords`` into one IndexReduce."""
    k_index = tuple(Var("k", I) for _ in red.index)
    r_scope = Scope("loop")
    r_body: list = []
    r_folds: list = []
    tails: list[list] = []
    local_defs = defined(before + [red] + after).values()
    offsets = list(itertools.product(*(range(b) for b in block_sizes)))
    for off in offsets:
      subst: dict[int, Expr] = {}
      for o, e, v, bc, d in zip(s.origin, s.extent, imap.index, base_coords, off):
        subst[o.uid] = iadd(bc, d) if d else bc
        subst[e.uid] = ONE
        subst[v.uid] = ZERO
      for kv, nk in zip(red.index, k_index):
        subst[kv.uid] = nk
      cl = Cloner(subst)
      for v in local_defs:
        cl.var(v)
      inner.block.extend(lower_block([cl.stmt(t) for t in before], defs, owner, target))
      r_body.extend(cl.stmt(t) for t in red.body)
      r_folds.extend(cl.fold(f) for f in red.folds)
      r_scope.owned.extend(cl.scope(red.scope).owned)
      tails.append([cl.stmt(t) for t in after])
    fused = ir.IndexReduce(outer_red_shape, k_index, r_body, r_folds, r_scope, red.home, False, red.loc)
    inner.block.extend(lower_block([fused], defs, owner, target))
    for tail in tails:
      inner.block.extend(lower_block(tail, defs, owner, target))

  # Partition the N-D box ``shape`` into disjoint hyper-rectangles: each axis k
  # with factor f > 1 splits into [0, full_k) (step f, block size f) and
  # [full_k, shape[k]) (step 1, block size 1). Every leaf with prod(block_sizes) > 1
  # jams its full sub-block (including partial remainder faces along full prefix axes).
  fulls = [lp.tmp(imul(idiv(d, f), f), "jam_end") if f > 1 else d for d, f in zip(shape, factors)]

  def recurse(
    inner: Loops,
    axis: int,
    coords: tuple[Expr, ...],
    block_sizes: tuple[int, ...],
    all_full: bool,
  ) -> None:
    if axis == len(shape):
      if any(b > 1 for b in block_sizes):
        emit_jammed(inner, coords, block_sizes)
      else:
        emit_single(inner, coords)
      return
    f = factors[axis]
    if f == 1 or not all_full:
      v = Var("i", I)
      blk: list = []
      sc = Scope("loop")
      recurse(inner.sub(blk, sc), axis + 1, (*coords, v), (*block_sizes, 1), all_full)
      inner.emit(ForRange(v, ZERO, shape[axis], ONE, blk, sc))
      return
    # Full micro-tile range [0, fulls[axis]) with step f
    v_full = Var("i", I)
    blk_full: list = []
    sc_full = Scope("loop")
    recurse(inner.sub(blk_full, sc_full), axis + 1, (*coords, v_full), (*block_sizes, f), True)
    inner.emit(ForRange(v_full, ZERO, fulls[axis], Const(f, I), blk_full, sc_full))
    # Remainder [fulls[axis], shape[axis]) with step 1
    v_rem = Var("i", I)
    blk_rem: list = []
    sc_rem = Scope("loop")
    recurse(inner.sub(blk_rem, sc_rem), axis + 1, (*coords, v_rem), (*block_sizes, 1), False)
    inner.emit(ForRange(v_rem, fulls[axis], shape[axis], ONE, blk_rem, sc_rem))

  recurse(lp, 0, (), (), True)
  return True


def _vendor_const_int(expr: Expr) -> int | None:
  return int(expr.value) if isinstance(expr, Const) and isinstance(expr.value, int) else None


def _vendor_const_batch(dims: tuple[Expr, ...]) -> int | None:
  if not dims:
    return 1
  prod = 1
  for d in dims:
    v = _vendor_const_int(d)
    if v is None:
      return None
    prod *= v
  return prod


def _inline_stage_expr(
  stage: ir.TileStage,
  args: tuple[Expr, ...],
  out_stmts: list,
  batch_map: dict[int, Expr] | None = None,
) -> Expr:
  """Clone ``stage`` body + value substituting ``stage.index -> args`` and optional ``batch_map``."""
  subst: dict[int, Expr] = {} if batch_map is None else dict(batch_map)
  for iv, arg in zip(stage.index, args, strict=True):
    subst[iv.uid] = arg
  cl = Cloner(subst)
  for v in defined(stage.body).values():
    cl.var(v)
  for st in stage.body:
    out_stmts.append(cl.stmt(st))
  return cl.expr(stage.value)


def _stride_proven_valid(ld: Expr, cols: Expr) -> bool:
  """True when leading dimension ``ld`` is statically known ``>= cols`` and non-negative."""
  if ir.same(ld, cols):
    return True
  if isinstance(ld, Const) and isinstance(ld.value, int) and ld.value > 0:
    if isinstance(cols, Const) and isinstance(cols.value, int):
      return ld.value >= cols.value
  if isinstance(ld, ir.Prim) and ld.op == "mul" and len(ld.args) == 2:
    a, b = ld.args
    if ir.same(a, cols) and isinstance(b, Const) and isinstance(b.value, int) and b.value >= 1:
      return True
    if ir.same(b, cols) and isinstance(a, Const) and isinstance(a.value, int) and a.value >= 1:
      return True
  return False


def _cpu_stride_guard(mats: list[tuple[Expr, Expr, Expr]]) -> Expr | None:
  """Return a runtime guard ensuring every ``(ld, rows, cols)`` satisfies BLAS/micro-GEMM
  stride requirements, or ``None`` when all matrices are already statically proven valid."""
  checks: list[Expr] = []
  for ld, rows, cols in mats:
    if _stride_proven_valid(ld, cols):
      continue
    ok = ops.lor(
      cmp("le", cols, ZERO),
      ops.lor(cmp("le", rows, ONE), ops.land(cmp("gt", ld, ZERO), cmp("ge", ld, cols))),
    )
    checks.append(ok)
  if not checks:
    return None
  cond = checks[0]
  for c in checks[1:]:
    cond = ops.land(cond, c)
  return cond


def _cpu_mat_elem(buf: Expr, h_off: Expr, row: Expr, col: Expr, ld: Expr, trans: int) -> Expr:
  """Load logical ``(row, col)`` element of a dense 2D matrix slice ``(buf, h_off, ld, trans)``.

  ``trans == 0`` means row-major ``(rows, cols)`` (``h_off + row * ld + col``);
  ``trans == 1`` means col-major ``(cols, rows)`` (``h_off + col * ld + row``).
  """
  if trans == 0:
    idx = iadd(iadd(h_off, imul(row, ld)), col)
  else:
    idx = iadd(iadd(h_off, imul(col, ld)), row)
  return Load(buf, idx)  # type: ignore[arg-type]


def _emit_cpu_norm2_buf(
  wl: Loops,
  owner: Scope,
  buf: Expr,
  off: Expr,
  b_strides: tuple[Expr, ...],
  ld: Expr,
  trans: int,
  b_dims: tuple[Expr, ...],
  b_total: Expr,
  rows_dim: Expr,
  k_dim: Expr,
  elt: ScalarType,
  tag: str,
  loc,
) -> Var:
  """Precompute row squared norms ``||X[b, r, :]||^2`` into a contiguous ``b_total * rows_dim`` buffer."""
  nbatch = len(b_dims)
  total_rows = wl.tmp(imul(b_total, rows_dim) if nbatch else rows_dim, f"{tag}_n2_tot")
  norm_buf = Var(f"{tag}_norm2", BufType(elt))
  wl.emit(Alloc(norm_buf, total_rows, zero=False))
  owner.owned.append(norm_buf)
  zero_c = Const(0.0, elt)

  def norm_chunk(inner: Loops, _ch, start: Expr, stop: Expr) -> None:
    idx = Var(f"{tag}_ni", I)
    body: list = []
    nl = inner.sub(body, inner.owner)
    if nbatch == 0:
      r_idx: Expr = idx
      h_off: Expr = off
    else:
      b_flat = nl.tmp(idiv(idx, rows_dim), f"{tag}_nbf")
      r_idx = nl.tmp(isub(idx, imul(b_flat, rows_dim)), f"{tag}_nr")
      rem_e: Expr = b_flat
      h_e: Expr = off
      for bi in range(nbatch - 1, -1, -1):
        if bi == 0:
          bv = rem_e
        else:
          qv = nl.tmp(idiv(rem_e, b_dims[bi]), f"{tag}_nbq{bi}")
          bv = nl.tmp(isub(rem_e, imul(qv, b_dims[bi])), f"{tag}_nbr{bi}")
          rem_e = qv
        bs = b_strides[bi]
        if not (isinstance(bs, Const) and bs.value == 0):
          h_e = iadd(h_e, imul(bv, bs))
      h_off = nl.tmp(h_e, f"{tag}_nho")
    acc = Var(f"{tag}_nacc", elt)
    kk = Var(f"{tag}_nkk", I)
    v_tmp = Var(f"{tag}_nv", elt)
    body.append(Assign(acc, zero_c))
    body.append(
      ForRange(
        kk,
        ZERO,
        k_dim,
        ONE,
        [
          Assign(v_tmp, _cpu_mat_elem(buf, h_off, r_idx, kk, ld, trans)),
          Assign(acc, ops.prim("add", (acc, ops.prim("mul", (v_tmp, v_tmp), elt)), elt)),
        ],
        Scope("loop"),
        simd=True,
        reduction=("add", [acc]),
      )
    )
    body.append(Store(norm_buf, idx, acc))
    inner.emit(ForRange(idx, start, stop, ONE, body, Scope("loop")))

  wl.parallel(total_rows, norm_chunk, loc=loc)
  return norm_buf


def _emit_cpu_norm2_strip(
  out_stmts: list,
  norm_buf: Var,
  buf: Expr,
  h_off: Expr,
  r0: Expr,
  count: Expr,
  ld: Expr,
  trans: int,
  k_dim: Expr,
  elt: ScalarType,
  tag: str,
) -> None:
  """Fill a small O(1) strip ``norm_buf[0..count]`` with row squared norms for ``r0 .. r0 + count``."""
  zero_c = Const(0.0, elt)
  ri = Var(f"{tag}_sr", I)
  gr = Var(f"{tag}_sgr", I)
  acc = Var(f"{tag}_sacc", elt)
  kk = Var(f"{tag}_skk", I)
  v_tmp = Var(f"{tag}_sv", elt)
  out_stmts.append(
    ForRange(
      ri,
      ZERO,
      count,
      ONE,
      [
        Assign(gr, iadd(r0, ri)),
        Assign(acc, zero_c),
        ForRange(
          kk,
          ZERO,
          k_dim,
          ONE,
          [
            Assign(v_tmp, _cpu_mat_elem(buf, h_off, gr, kk, ld, trans)),
            Assign(acc, ops.prim("add", (acc, ops.prim("mul", (v_tmp, v_tmp), elt)), elt)),
          ],
          Scope("loop"),
          simd=True,
          reduction=("add", [acc]),
        ),
        Store(norm_buf, ri, acc),
      ],
      Scope("loop"),
    )
  )


def _emit_cpu_sqdist_row_fixup(
  out_stmts: list,
  elt: ScalarType,
  s_tile: Var,
  row_off: Expr,
  nj: Expr,
  q2_val: Expr,
  k_norm2: Var,
  k_norm2_base: Expr,
  bad_mask: Var,
  q_buf: Expr,
  q_h_v: Expr,
  gi: Expr,
  q_ld: Expr,
  q_ta: int,
  k_buf: Expr,
  k_h_v: Expr,
  j0: Expr,
  k_ld: Expr,
  k_tb: int,
  k_dim: Expr,
  tag: str,
) -> None:
  """Convert ``s_tile[row_off .. row_off + nj]`` in-place from ``Q[i] . K[j]`` into
  ``||Q[i] - K[j]||^2`` using ``||Q[i]||^2 + ||K[j]||^2 - 2 (Q[i] . K[j])``, with a
  branchless precision/finiteness guard that refines any near-cancelling or non-finite pair
  directly via ``sum_k (Q[i, k] - K[j, k])^2``."""
  zero_c = Const(0.0, elt)
  two_c = Const(2.0, elt)
  tol_c = Const(0.02 if elt.name == "float32" else 1e-5, elt)
  q2_s = Var(f"{tag}_q2", elt)
  bad_cnt = Var(f"{tag}_bcnt", I)
  jj = Var(f"{tag}_sqj", I)
  dot_v = Var(f"{tag}_dot", elt)
  k2_v = Var(f"{tag}_k2", elt)
  sum_n2 = Var(f"{tag}_sn2", elt)
  d2_v = Var(f"{tag}_d2", elt)
  is_bad = Var(f"{tag}_bad", Bool)

  out_stmts.append(Assign(q2_s, q2_val))
  out_stmts.append(Assign(bad_cnt, ZERO))
  out_stmts.append(
    ForRange(
      jj,
      ZERO,
      nj,
      ONE,
      [
        Assign(dot_v, Load(s_tile, iadd(row_off, jj))),
        Assign(k2_v, Load(k_norm2, iadd(k_norm2_base, jj))),
        Assign(sum_n2, ops.prim("add", (q2_s, k2_v), elt)),
        Assign(d2_v, ops.prim("sub", (sum_n2, ops.prim("mul", (two_c, dot_v), elt)), elt)),
        Assign(
          is_bad,
          ops.lnot(
            ops.prim(
              "or",
              (
                cmp("gt", d2_v, ops.prim("mul", (tol_c, sum_n2), elt)),
                ops.prim("and", (cmp("eq", sum_n2, zero_c), cmp("eq", dot_v, zero_c)), Bool),
              ),
              Bool,
            )
          ),
        ),
        Store(bad_mask, jj, is_bad),
        Assign(bad_cnt, iadd(bad_cnt, ops.cast(is_bad, I))),
        Store(s_tile, iadd(row_off, jj), d2_v),
      ],
      Scope("loop"),
      simd=True,
      reduction=("add", [bad_cnt]),
    )
  )

  jj_f = Var(f"{tag}_sqjf", I)
  gj_f = Var(f"{tag}_sqgj", I)
  kk_f = Var(f"{tag}_sqkk", I)
  acc_f = Var(f"{tag}_sqacc", elt)
  diff_f = Var(f"{tag}_sqdf", elt)
  q_trans = q_ta
  k_trans = 1 - k_tb
  out_stmts.append(
    If(
      cmp("gt", bad_cnt, ZERO),
      [
        ForRange(
          jj_f,
          ZERO,
          nj,
          ONE,
          [
            If(
              Load(bad_mask, jj_f),
              [
                Assign(gj_f, iadd(j0, jj_f)),
                Assign(acc_f, zero_c),
                ForRange(
                  kk_f,
                  ZERO,
                  k_dim,
                  ONE,
                  [
                    Assign(
                      diff_f,
                      ops.prim(
                        "sub",
                        (
                          _cpu_mat_elem(q_buf, q_h_v, gi, kk_f, q_ld, q_trans),
                          _cpu_mat_elem(k_buf, k_h_v, gj_f, kk_f, k_ld, k_trans),
                        ),
                        elt,
                      ),
                    ),
                    Assign(acc_f, ops.prim("add", (acc_f, ops.prim("mul", (diff_f, diff_f), elt)), elt)),
                  ],
                  Scope("loop"),
                  simd=True,
                  reduction=("add", [acc_f]),
                ),
                Store(s_tile, iadd(row_off, jj_f), acc_f),
              ],
              [],
            )
          ],
          Scope("loop"),
        )
      ],
      [],
    )
  )


def _lower_cpu_blas_monoid_lse(lp: Loops, s: ir.IndexTile, defs: dict[int, Expr], owner: Scope) -> bool:
  """Lower a CPU ``monoid_lse`` :class:`~parakeet.syntax.ir.IndexTile` into a single
  outer ``ParLoop`` over row tiles running L2-resident ``@gemm_acc`` (or compiled
  ``@micro_gemm_acc`` when ``blas=False``) for ``dot`` or exact-guarded ``sqdist``
  contractions, arbitrary ``bias`` / ``score_post`` stages, online log-sum-exp, and
  optional O(1) target gather."""
  plan = s.monoidal_tile
  if (
    plan is None
    or plan.kind != "monoid_lse"
    or plan.score_op not in ("dot", "sqdist")
    or ("_cpu_blas" not in plan.aux_exprs and "_cpu_tiled" not in plan.aux_exprs)
  ):
    return False
  from ..backends.vendor_libs import VendorCandidate, VendorLibRegistry, VendorOpKind

  want_blas = "_cpu_blas" in plan.aux_exprs
  decision = VendorLibRegistry.default().decide(
    "cpu",
    VendorCandidate(
      kind=VendorOpKind.GEMM,
      dtype=plan.elt.name,
      m=_vendor_const_int(plan.m_dim),
      n=_vendor_const_int(plan.n_dim),
      k=_vendor_const_int(plan.k_dim),
      in_parallel_region=True,
    ),
  )
  use_blas = bool(want_blas and decision.use_vendor)
  gemm_op = "gemm_acc" if use_blas else "micro_gemm_acc"
  aux = plan.aux_exprs
  elt = plan.elt
  dbl = Const(1 if elt.name == "float64" else 0, I)
  a_buf = aux["_a_buf"]
  a_off = aux["_a_off"]
  lda = aux["_lda"]
  ta = int(aux["_ta"].value)  # type: ignore[union-attr]
  b_buf = aux["_b_buf"]
  b_off = aux["_b_off"]
  ldb = aux["_ldb"]
  tb = int(aux["_tb"].value)  # type: ignore[union-attr]
  is_sqdist = plan.score_op == "sqdist"
  bias_st = plan.stages.get("bias")
  post_st = plan.stages.get("score_post")

  # Extract target-index prefix (statements before `lm_acc = -inf`)
  tgt_stmts: list = []
  tgt_var: Var | None = None
  for st in s.body:
    if (
      isinstance(st, Assign)
      and isinstance(st.value, Const)
      and isinstance(st.value.value, float)
      and st.value.value == float("-inf")
    ):
      break
    tgt_stmts.append(st)
  if tgt_stmts:
    last_st = tgt_stmts[-1]
    if not isinstance(last_st, Assign):
      return False
    tgt_var = last_st.var

  m_dim = lp.tmp(plan.m_dim, "cm")
  n_dim = lp.tmp(plan.n_dim, "cn")
  k_dim = lp.tmp(plan.k_dim, "ck")
  stride_guard = _cpu_stride_guard(
    [
      (lda, k_dim if ta else m_dim, m_dim if ta else k_dim),
      (ldb, n_dim if tb else k_dim, k_dim if tb else n_dim),
    ]
  )
  bm_big = Const(128 if elt.name == "float32" else 64, I)
  bn_const = Const(256, I)
  zero_c = Const(0.0, elt)
  one_c = Const(1.0, elt)
  neg_inf_c = Const(float("-inf"), elt)
  scale_e = None if plan.score_scale is None else ops.cast(plan.score_scale, elt)

  def _scaled(val: Expr) -> Expr:
    return val if scale_e is None else ops.prim("mul", (val, scale_e), elt)

  work_blk: list = []
  wl = lp.sub(work_blk, owner)
  bm_small = wl.tmp(imax(ONE, idiv(iadd(m_dim, Const(15, I)), Const(16, I))), "cbm_sm")
  bm_const: Expr = wl.tmp(
    ops.select(
      cmp("le", m_dim, Const(256, I)),
      bm_small,
      ops.select(cmp("le", m_dim, Const(4096, I)), Const(64, I), bm_big),
    ),
    "cbm_blk",
  )
  bm_v = wl.tmp(imin(bm_const, m_dim), "cbm")
  bn_v = wl.tmp(imin(bn_const, n_dim), "cbn")
  tile_sz = wl.tmp(imul(bm_v, bn_v), "ctile_n")
  m_tiles = wl.tmp(idiv(isub(iadd(m_dim, bm_const), ONE), bm_const), "cmtiles")

  a_norm2: Var | None = None
  b_norm2: Var | None = None
  if is_sqdist:
    a_norm2 = _emit_cpu_norm2_buf(wl, owner, a_buf, a_off, (), lda, ta, (), ONE, m_dim, k_dim, elt, "ca", s.loc)
    b_norm2 = _emit_cpu_norm2_buf(wl, owner, b_buf, b_off, (), ldb, 1 - tb, (), ONE, n_dim, k_dim, elt, "cb", s.loc)

  def tile_chunk(inner: Loops, _ch, start: Expr, stop: Expr) -> None:
    s_tile = Var("cs_tile", BufType(elt))
    m_loc = Var("cm_loc", BufType(elt))
    l_loc = Var("cl_loc", BufType(elt))
    inner.emit(Alloc(s_tile, tile_sz, zero=False))
    inner.emit(Alloc(m_loc, bm_v, zero=False))
    inner.emit(Alloc(l_loc, bm_v, zero=False))
    inner.owner.owned.extend((s_tile, m_loc, l_loc))
    bad_mask: Var | None = None
    if is_sqdist:
      bad_mask = Var("cbad_m", BufType(Bool))
      inner.emit(Alloc(bad_mask, bn_v, zero=False))
      inner.owner.owned.append(bad_mask)
    p_loc: Var | None = None
    tgt_loc: Var | None = None
    if tgt_var is not None:
      p_loc = Var("cp_loc", BufType(elt))
      tgt_loc = Var("ctgt_loc", BufType(I))
      inner.emit(Alloc(p_loc, bm_v, zero=False))
      inner.emit(Alloc(tgt_loc, bm_v, zero=False))
      inner.owner.owned.extend((p_loc, tgt_loc))

    t_idx = Var("ctidx", I)
    t_blk: list = []
    tl = inner.sub(t_blk, inner.owner)
    i0 = tl.tmp(imul(t_idx, bm_const), "ci0")
    mi = tl.tmp(imin(bm_const, isub(m_dim, i0)), "cmi")
    a_tile_off = tl.tmp(iadd(a_off, i0 if ta else imul(i0, lda)), "ca_off")

    if tgt_var is not None and p_loc is not None and tgt_loc is not None:
      orig_i = s.origin[-1]
      ii_t = Var("cii", I)
      gi_t = Var("cgi", I)
      cl = Cloner({orig_i.uid: gi_t})
      for v in defined(tgt_stmts).values():
        cl.var(v)
      t_init_body: list = [Assign(gi_t, iadd(i0, ii_t))]
      t_init_body.extend(cl.stmt(st) for st in tgt_stmts)
      t_init_body.append(Store(tgt_loc, ii_t, cl.expr(tgt_var)))
      t_init_body.append(Store(p_loc, ii_t, zero_c))
      tl.emit(ForRange(ii_t, ZERO, mi, ONE, t_init_body, Scope("loop")))

    j0 = Var("cj0", I)
    j_blk: list = []
    jl = tl.sub(j_blk, inner.owner)
    nj = jl.tmp(imin(bn_const, isub(n_dim, j0)), "cnj")
    b_tile_off = jl.tmp(iadd(b_off, imul(j0, ldb) if tb else j0), "cb_off")
    jl.tmp(
      RtCall(
        gemm_op,
        (
          dbl,
          s_tile,
          ZERO,
          nj,
          ZERO,
          a_buf,
          a_tile_off,
          lda,
          Const(ta, I),
          b_buf,
          b_tile_off,
          ldb,
          Const(tb, I),
          mi,
          nj,
          k_dim,
        ),
        I,
      ),
      "cblas",
    )

    ii = Var("cri", I)
    gi = Var("crgi", I)
    row_off = Var("crow_off", I)
    tmax = Var("ctmax", elt)
    tsum = Var("ctsum", elt)
    jj1 = Var("cjj1", I)
    jj2 = Var("cjj2", I)
    s_val1 = Var("csv1", elt)
    s_cur2 = Var("csc2", elt)
    row_body: list = [Assign(gi, iadd(i0, ii)), Assign(row_off, imul(ii, nj))]
    if is_sqdist:
      assert a_norm2 is not None and b_norm2 is not None and bad_mask is not None
      _emit_cpu_sqdist_row_fixup(
        row_body,
        elt,
        s_tile,
        row_off,
        nj,
        Load(a_norm2, gi),
        b_norm2,
        j0,
        bad_mask,
        a_buf,
        a_off,
        gi,
        lda,
        ta,
        b_buf,
        b_off,
        j0,
        ldb,
        tb,
        k_dim,
        "clse",
      )
    p1_blk: list = []
    sv: Expr = _scaled(Load(s_tile, iadd(row_off, jj1)))
    if bias_st is not None:
      bv = _inline_stage_expr(bias_st, (gi, iadd(j0, jj1)), p1_blk)
      sv = ops.prim("add", (sv, ops.cast(bv, elt)), elt)
    if post_st is not None:
      sv = _inline_stage_expr(post_st, (sv, gi, iadd(j0, jj1)), p1_blk)
    p1_blk.append(Assign(s_val1, sv))
    if scale_e is not None or bias_st is not None or post_st is not None:
      p1_blk.append(Store(s_tile, iadd(row_off, jj1), s_val1))
    p1_blk.append(Assign(tmax, ops.prim("max", (tmax, s_val1), elt)))
    row_body.extend(
      [
        Assign(tmax, neg_inf_c),
        ForRange(jj1, ZERO, nj, ONE, p1_blk, Scope("loop"), simd=True, reduction=("max", [tmax])),
        Assign(tsum, zero_c),
        ForRange(
          jj2,
          ZERO,
          nj,
          ONE,
          [
            Assign(s_cur2, Load(s_tile, iadd(row_off, jj2))),
            Assign(
              tsum,
              ops.prim(
                "add",
                (
                  tsum,
                  ops.select(
                    cmp("eq", s_cur2, neg_inf_c),
                    zero_c,
                    ops.prim("exp", (ops.prim("sub", (s_cur2, tmax), elt),), elt),
                  ),
                ),
                elt,
              ),
            ),
          ],
          Scope("loop"),
          simd=True,
          reduction=("add", [tsum]),
        ),
      ]
    )
    m_old = Var("cm_old", elt)
    m_new = Var("cm_new", elt)
    s_old_sc = Var("cs_osc", elt)
    s_new_sc = Var("cs_nsc", elt)
    l_new = Var("cl_new", elt)
    then_b: list = [Store(m_loc, ii, tmax), Store(l_loc, ii, tsum)]
    else_b: list = [
      Assign(m_old, Load(m_loc, ii)),
      Assign(m_new, ops.prim("max", (m_old, tmax), elt)),
      Assign(
        s_old_sc,
        ops.select(
          cmp("eq", m_old, m_new),
          one_c,
          ops.select(
            cmp("eq", m_new, neg_inf_c),
            zero_c,
            ops.prim("exp", (ops.prim("sub", (m_old, m_new), elt),), elt),
          ),
        ),
      ),
      Assign(
        s_new_sc,
        ops.select(
          cmp("eq", tmax, m_new),
          one_c,
          ops.select(
            cmp("eq", m_new, neg_inf_c),
            zero_c,
            ops.prim("exp", (ops.prim("sub", (tmax, m_new), elt),), elt),
          ),
        ),
      ),
      Assign(
        l_new,
        ops.prim(
          "add",
          (ops.prim("mul", (Load(l_loc, ii), s_old_sc), elt), ops.prim("mul", (tsum, s_new_sc), elt)),
          elt,
        ),
      ),
      Store(m_loc, ii, m_new),
      Store(l_loc, ii, l_new),
    ]
    row_body.append(If(cmp("eq", j0, ZERO), then_b, else_b))
    if tgt_loc is not None and p_loc is not None:
      tv = Var("ctv", I)
      row_body.append(Assign(tv, Load(tgt_loc, ii)))
      row_body.append(
        If(
          ops.land(cmp("ge", tv, j0), cmp("lt", tv, iadd(j0, nj))),
          [Store(p_loc, ii, Load(s_tile, iadd(row_off, isub(tv, j0))))],
          [],
        )
      )
    jl.emit(ForRange(ii, ZERO, mi, ONE, row_body, Scope("loop")))
    tl.emit(ForRange(j0, ZERO, n_dim, bn_const, j_blk, Scope("loop")))

    fi = Var("cfi", I)
    fgi = Var("cfgi", I)
    mv = Var("cfmv", elt)
    lv = Var("cflv", elt)
    lse = Var("cflse", elt)
    f_body: list = [
      Assign(fgi, iadd(i0, fi)),
      Assign(mv, Load(m_loc, fi)),
      Assign(lv, Load(l_loc, fi)),
      Assign(lse, ops.prim("add", (mv, ops.prim("log", (lv,), elt)), elt)),
    ]
    if "m" in plan.out_bufs:
      f_body.append(Store(plan.out_bufs["m"], fgi, mv))
    if "l" in plan.out_bufs:
      f_body.append(Store(plan.out_bufs["l"], fgi, lv))
    if "out" in plan.out_bufs and p_loc is not None:
      f_body.append(Store(plan.out_bufs["out"], fgi, ops.prim("sub", (Load(p_loc, fi), lse), elt)))
    elif "lse_sub_picked" in plan.out_bufs and p_loc is not None:
      f_body.append(Store(plan.out_bufs["lse_sub_picked"], fgi, ops.prim("sub", (lse, Load(p_loc, fi)), elt)))
    elif "picked_sub_m" in plan.out_bufs and p_loc is not None:
      f_body.append(Store(plan.out_bufs["picked_sub_m"], fgi, ops.prim("sub", (Load(p_loc, fi), mv), elt)))
    elif "lse" in plan.out_bufs:
      f_body.append(Store(plan.out_bufs["lse"], fgi, lse))
    tl.emit(ForRange(fi, ZERO, mi, ONE, f_body, Scope("loop"), simd=True))
    inner.emit(ForRange(t_idx, start, stop, ONE, t_blk, Scope("loop")))

  cpu_plan = (
    replace(plan, aux_exprs={k: v for k, v in plan.aux_exprs.items() if k != "target_index"})
    if "target_index" in plan.aux_exprs
    else plan
  )
  wl.parallel(m_tiles, tile_chunk, loc=s.loc, heavy=True, monoidal_tile=cpu_plan, single_thread_blas=use_blas)
  if a_norm2 is not None:
    wl.emit(ir.Release(a_norm2))
  if b_norm2 is not None:
    wl.emit(ir.Release(b_norm2))
  nonempty = ops.land(cmp("gt", m_dim, ZERO), cmp("gt", n_dim, ZERO))
  if stride_guard is None:
    lp.emit(If(nonempty, work_blk, []))
  else:
    fb_blk: list = []
    lower_tile(lp.sub(fb_blk, owner), replace(s, monoidal_tile=None), defs, owner)
    lp.emit(If(stride_guard, [If(nonempty, work_blk, [])], fb_blk))
  return True


def _lower_cpu_blas_cce_bwd(lp: Loops, s: ir.IndexTile, owner: Scope) -> bool:
  """Lower a CPU ``cce_bwd`` :class:`~parakeet.syntax.ir.IndexTile` into bounded-memory
  chunked ``@gemm`` / ``@gemm_acc`` calls (``BM x BN`` scratch tile, <= 8 MiB) paired with
  parallel SIMD probability + O(1) target gradient updates."""
  plan = s.monoidal_tile
  if plan is None or plan.kind != "cce_bwd" or "_cpu_blas" not in plan.aux_exprs:
    return False
  from ..backends.vendor_libs import VendorCandidate, VendorLibRegistry, VendorOpKind

  decision = VendorLibRegistry.default().decide(
    "cpu",
    VendorCandidate(
      kind=VendorOpKind.GEMM,
      dtype=plan.elt.name,
      m=_vendor_const_int(plan.m_dim),
      n=_vendor_const_int(plan.n_dim),
      k=_vendor_const_int(plan.k_dim),
      in_parallel_region=False,
    ),
  )
  if not decision.use_vendor:
    return False
  aux = plan.aux_exprs
  elt = plan.elt
  dbl = Const(1 if elt.name == "float64" else 0, I)
  a_buf = aux["_a_buf"]
  a_off = aux["_a_off"]
  lda = aux["_lda"]
  ta = int(aux["_ta"].value)  # type: ignore[union-attr]
  b_buf = aux["_b_buf"]
  b_off = aux["_b_off"]
  ldb = aux["_ldb"]
  tb = int(aux["_tb"].value)  # type: ignore[union-attr]

  m_buf = aux["m_buf"]
  m_off = aux["m_offset"]
  l_buf = aux["l_buf"]
  l_off = aux["l_offset"]
  g_buf = aux["g_buf"]
  g_off = aux["g_offset"]
  tgt_buf = aux["target_buf"]
  tgt_off = aux["target_offset"]
  dh_buf = plan.out_bufs.get("dh")
  dw_buf = plan.out_bufs.get("dw")
  if dh_buf is None and dw_buf is None:
    return False

  m_dim = lp.tmp(plan.m_dim, "cbm_n")
  n_dim = lp.tmp(plan.n_dim, "cbn_n")
  k_dim = lp.tmp(plan.k_dim, "cbk_n")
  bm_const = Const(1024 if elt.name == "float32" else 512, I)
  bn_const = Const(2048, I)

  work_blk: list = []
  wl = lp.sub(work_blk, owner)
  bm_v = wl.tmp(imin(bm_const, m_dim), "cbbm")
  bn_v = wl.tmp(imin(bn_const, n_dim), "cbbn")
  tile_sz = wl.tmp(imul(bm_v, bn_v), "cbtile_n")
  s_tile = Var("cbs_tile", ir.BufType(elt))
  wl.emit(Alloc(s_tile, tile_sz, zero=False))
  owner.owned.append(s_tile)

  i0 = Var("cbi0", I)
  i_blk: list = []
  il = wl.sub(i_blk, owner)
  mi = il.tmp(imin(bm_const, isub(m_dim, i0)), "cbmi")
  a_tile_off = il.tmp(iadd(a_off, i0 if ta else imul(i0, lda)), "cba_off")

  j0 = Var("cbj0", I)
  j_blk: list = []
  jl = il.sub(j_blk, owner)
  nj = jl.tmp(imin(bn_const, isub(n_dim, j0)), "cbnj")
  b_tile_off = jl.tmp(iadd(b_off, imul(j0, ldb) if tb else j0), "cbb_off")

  # 1. Recompute logit tile: s_tile[mi, nj] = H_tile @ W_tile
  jl.tmp(
    RtCall(
      "gemm",
      (dbl, s_tile, ZERO, a_buf, a_tile_off, lda, Const(ta, I), b_buf, b_tile_off, ldb, Const(tb, I), mi, nj, k_dim),
      I,
    ),
    "cbblas_fwd",
  )

  # 2. In-place dLogits[r, c] = g_i * (1_{j0+c == tgt_i} - exp(s_tile[r, c] - m_i) / l_i)
  def dlog_chunk(inner: Loops, _ch, start: Expr, stop: Expr) -> None:
    ii = Var("cbri", I)
    gi = Var("cbgi", I)
    row_off = Var("cbroff", I)
    mv = Var("cbmv", elt)
    gv = Var("cbgv", elt)
    ngl = Var("cbngl", elt)
    traw = Var("cbtr", I)
    ti = Var("cbti", I)
    jj = Var("cbjj", I)
    row_body: list = [
      Assign(gi, iadd(i0, ii)),
      Assign(row_off, imul(ii, nj)),
      Assign(mv, Load(m_buf, iadd(m_off, gi))),
      Assign(gv, Load(g_buf, iadd(g_off, gi))),
      Assign(ngl, ops.prim("neg", (ops.prim("div", (gv, Load(l_buf, iadd(l_off, gi))), elt),), elt)),
      ForRange(
        jj,
        ZERO,
        nj,
        ONE,
        [
          Store(
            s_tile,
            iadd(row_off, jj),
            ops.prim(
              "mul", (ngl, ops.prim("exp", (ops.prim("sub", (Load(s_tile, iadd(row_off, jj)), mv), elt),), elt)), elt
            ),
          )
        ],
        Scope("loop"),
        simd=True,
      ),
      Assign(traw, ops.cast(Load(tgt_buf, iadd(tgt_off, gi)), I)),
      Assign(ti, ops.select(cmp("lt", traw, ZERO), iadd(traw, n_dim), traw)),
      If(
        ops.land(cmp("ge", ti, j0), cmp("lt", ti, iadd(j0, nj))),
        [
          Store(
            s_tile,
            iadd(row_off, isub(ti, j0)),
            ops.prim("add", (Load(s_tile, iadd(row_off, isub(ti, j0))), gv), elt),
          )
        ],
        [],
      ),
    ]
    inner.emit(ForRange(ii, start, stop, ONE, row_body, Scope("loop")))

  jl.parallel(mi, dlog_chunk, loc=s.loc, heavy=True, monoidal_tile=plan)

  # 3. Accumulate dH[i0:i0+mi, :] += dLogits @ W_tile^T
  if dh_buf is not None:
    dh_off = jl.tmp(imul(i0, k_dim), "cbdh_off")
    jl.tmp(
      RtCall(
        "gemm_acc",
        (
          dbl,
          dh_buf,
          dh_off,
          k_dim,
          ONE,
          s_tile,
          ZERO,
          nj,
          ZERO,
          b_buf,
          b_tile_off,
          ldb,
          Const(1 - tb, I),
          mi,
          k_dim,
          nj,
        ),
        I,
      ),
      "cbblas_dh",
    )

  # 4. Accumulate dW[:, j0:j0+nj] += H_tile^T @ dLogits
  if dw_buf is not None:
    jl.tmp(
      RtCall(
        "gemm_acc",
        (
          dbl,
          dw_buf,
          j0,
          n_dim,
          ONE,
          a_buf,
          a_tile_off,
          lda,
          Const(1 - ta, I),
          s_tile,
          ZERO,
          nj,
          ZERO,
          k_dim,
          nj,
          mi,
        ),
        I,
      ),
      "cbblas_dw",
    )

  il.emit(ForRange(j0, ZERO, n_dim, bn_const, j_blk, Scope("loop")))
  wl.emit(ForRange(i0, ZERO, m_dim, bm_const, i_blk, Scope("loop")))
  wl.emit(ir.Release(s_tile))
  lp.emit(If(ops.land(cmp("gt", m_dim, ZERO), cmp("gt", n_dim, ZERO)), work_blk, []))
  return True


def _lower_cpu_blas_flash_monoid(lp: Loops, s: ir.IndexTile, defs: dict[int, Expr], owner: Scope) -> bool:
  """Lower a CPU ``flash_monoid`` :class:`~parakeet.syntax.ir.IndexTile` into a single
  outer ``ParLoop`` over ``(*batch, query_tile)`` running single-threaded L2-resident
  ``@gemm_acc`` / ``@micro_gemm_acc`` tiles (``dot`` or exact-guarded ``sqdist``, optional
  ``bias`` / ``score_post``, Law 5 affine tile-interval mask pruning, and paired load balancing)."""
  plan = s.monoidal_tile
  if (
    plan is None
    or plan.kind != "flash_monoid"
    or plan.score_op not in ("dot", "sqdist")
    or "direct_weight" in plan.aux_exprs
    or ("_cpu_blas" not in plan.aux_exprs and "_cpu_tiled" not in plan.aux_exprs)
  ):
    return False
  from ..backends.vendor_libs import VendorCandidate, VendorLibRegistry, VendorOpKind

  want_blas = "_cpu_blas" in plan.aux_exprs
  decision = VendorLibRegistry.default().decide(
    "cpu",
    VendorCandidate(
      kind=VendorOpKind.BATCHED_GEMM if plan.batch_shape else VendorOpKind.GEMM,
      dtype=plan.elt.name,
      m=_vendor_const_int(plan.m_dim),
      n=_vendor_const_int(plan.n_dim),
      k=_vendor_const_int(plan.k_dim),
      batch=_vendor_const_batch(plan.batch_shape),
      in_parallel_region=True,
    ),
  )
  use_blas = bool(want_blas and decision.use_vendor)
  gemm_op = "gemm_acc" if use_blas else "micro_gemm_acc"
  from .analysis import IndexFacts, TileInterval, tile_predicate_guards

  aux = plan.aux_exprs
  elt = plan.elt
  dbl = Const(1 if elt.name == "float64" else 0, I)
  q_buf = aux["_q_buf"]
  q_off = aux["_q_off"]
  q_ld = aux["_q_ld"]
  q_ta = int(aux["_q_ta"].value)  # type: ignore[union-attr]
  k_buf = aux["_k_buf"]
  k_off = aux["_k_off"]
  k_ld = aux["_k_ld"]
  k_tb = int(aux["_k_tb"].value)  # type: ignore[union-attr]
  v_buf = aux["_v_buf"]
  v_off = aux["_v_off"]
  v_ld = aux["_v_ld"]
  v_tb = int(aux["_v_tb"].value)  # type: ignore[union-attr]
  o_buf = plan.out_bufs["o"]
  nbatch = len(plan.batch_shape)
  q_bs = tuple(aux[f"_q_bs_{bi}"] for bi in range(nbatch))
  k_bs = tuple(aux[f"_k_bs_{bi}"] for bi in range(nbatch))
  v_bs = tuple(aux[f"_v_bs_{bi}"] for bi in range(nbatch))
  is_sqdist = plan.score_op == "sqdist"
  bias_st = plan.stages.get("bias")
  post_st = plan.stages.get("score_post")

  m_dim = lp.tmp(plan.m_dim, "fm")
  n_dim = lp.tmp(plan.n_dim, "fn")
  k_dim = lp.tmp(plan.k_dim, "fk")
  assert plan.d_dim is not None
  d_dim = lp.tmp(plan.d_dim, "fd")
  b_dims = tuple(lp.tmp(d, f"fb{bi}") for bi, d in enumerate(plan.batch_shape))
  stride_guard = _cpu_stride_guard(
    [
      (q_ld, k_dim if q_ta else m_dim, m_dim if q_ta else k_dim),
      (k_ld, n_dim if k_tb else k_dim, k_dim if k_tb else n_dim),
      (v_ld, d_dim if v_tb else n_dim, n_dim if v_tb else d_dim),
    ]
  )
  has_buf_mask = plan.mask_buf is not None and plan.mask_index is not None and plan.mask_index_vars is not None
  has_expr_mask = plan.mask_cond is not None and plan.mask_index_vars is not None
  is_masked = (has_buf_mask or has_expr_mask) and plan.mask_fill is not None
  bm_big = Const(128 if elt.name == "float32" else 64, I)
  bn_big = Const(256, I)
  zero_c = Const(0.0, elt)
  one_c = Const(1.0, elt)
  neg_inf_c = Const(float("-inf"), elt)
  scale_e = None if plan.score_scale is None else ops.cast(plan.score_scale, elt)
  fill_e = None if plan.mask_fill is None else ops.cast(plan.mask_fill, elt)
  is_neg_inf_fill = isinstance(plan.mask_fill, Const) and float(plan.mask_fill.value) == float("-inf")
  skip_eps = Const(105.0 if elt.name == "float32" else 750.0, elt)

  def _scaled(val: Expr) -> Expr:
    return val if scale_e is None else ops.prim("mul", (val, scale_e), elt)

  work_blk: list = []
  wl = lp.sub(work_blk, owner)
  b_total: Expr = ONE
  for bi, bd in enumerate(b_dims):
    b_total = wl.tmp(imul(b_total, bd), f"fbtot{bi}")
  # Use 64x64 tiles for short masked sequences (N <= 512, e.g. T=64..256) so triangular
  # masks skip ~40% of tiles, and scale up to 128x256 for long sequences (N > 512, e.g. T=4096)
  # so OpenBLAS/Accelerate GEMMs run at full throughput while still skipping ~47% of tiles.
  if is_masked:
    bm_const: Expr = wl.tmp(ops.select(cmp("le", n_dim, Const(512, I)), Const(64, I), bm_big), "fbm_blk")
    bn_const: Expr = wl.tmp(ops.select(cmp("le", n_dim, Const(512, I)), Const(64, I), bn_big), "fbn_blk")
  elif elt.name == "float32":
    total_q_rows = wl.tmp(imul(b_total, m_dim), "fqrows")
    bm_const = wl.tmp(ops.select(cmp("le", total_q_rows, Const(4096, I)), Const(64, I), bm_big), "fbm_blk")
    bn_const = bn_big
  else:
    bm_const = bm_big
    bn_const = bn_big
  bm_v = wl.tmp(imin(bm_const, m_dim), "fbm")
  bn_v = wl.tmp(imin(bn_const, n_dim), "fbn")
  s_tile_sz = wl.tmp(imul(bm_v, bn_v), "fstile_n")
  m_tiles = wl.tmp(idiv(isub(iadd(m_dim, bm_const), ONE), bm_const), "fmtiles")
  total_tiles = wl.tmp(imul(b_total, m_tiles), "fttiles")

  q_norm2: Var | None = None
  k_norm2: Var | None = None
  if is_sqdist:
    q_norm2 = _emit_cpu_norm2_buf(
      wl, owner, q_buf, q_off, q_bs, q_ld, q_ta, b_dims, b_total, m_dim, k_dim, elt, "fq", s.loc
    )
    k_norm2 = _emit_cpu_norm2_buf(
      wl, owner, k_buf, k_off, k_bs, k_ld, 1 - k_tb, b_dims, b_total, n_dim, k_dim, elt, "fk", s.loc
    )

  # Under IEEE-754 (fast_math=False), skipping a masked-out P_tile @ V_tile drops
  # 0.0 * NaN / 0.0 * inf contributions if V has non-finite entries in that head.
  # Pre-check per-head V finiteness once (O(B*H*N*D) integer bitmask scan, <0.5ms)
  # and only enable Law 5 tile pruning on heads proven all-finite.
  has_mask_prune = is_masked
  v_fin_scalar: Var | None = None
  v_fin_buf: Var | None = None
  if has_mask_prune:
    if nbatch == 0:
      v_fin_scalar = wl.tmp(
        RtCall("mat_all_finite", (dbl, v_buf, v_off, v_ld, Const(v_tb, I), n_dim, d_dim), I),
        "fvfin",
      )
    else:
      v_fin_buf = Var("fvfin_buf", ir.BufType(I))
      wl.emit(Alloc(v_fin_buf, b_total, zero=False))
      owner.owned.append(v_fin_buf)

      def check_v_chunk(inner: Loops, _ch, start: Expr, stop: Expr) -> None:
        bf_v = Var("fvbf", I)
        vb_blk: list = []
        vbl = inner.sub(vb_blk, inner.owner)
        v_h_e = v_off
        rem_v: Expr = bf_v
        for bi in range(nbatch - 1, -1, -1):
          if bi == 0:
            bv_e = rem_v
          else:
            q_vv = vbl.tmp(idiv(rem_v, b_dims[bi]), f"fvbq{bi}")
            bv_e = vbl.tmp(isub(rem_v, imul(q_vv, b_dims[bi])), f"fvbr{bi}")
            rem_v = q_vv
          vs = v_bs[bi]
          if not (isinstance(vs, Const) and vs.value == 0):
            v_h_e = iadd(v_h_e, imul(bv_e, vs))
        v_ho = vbl.tmp(v_h_e, "fvhoff_chk")
        v_ok = vbl.tmp(
          RtCall("mat_all_finite", (dbl, v_buf, v_ho, v_ld, Const(v_tb, I), n_dim, d_dim), I),
          "fvok",
        )
        assert v_fin_buf is not None
        vbl.emit(Store(v_fin_buf, bf_v, v_ok))
        inner.emit(ForRange(bf_v, start, stop, ONE, vb_blk, Scope("loop")))

      wl.parallel(b_total, check_v_chunk, loc=s.loc, heavy=True)

  def tile_chunk(inner: Loops, _ch, start: Expr, stop: Expr) -> None:
    s_tile = Var("fs_tile", ir.BufType(elt))
    m_loc = Var("fm_loc", ir.BufType(elt))
    l_loc = Var("fl_loc", ir.BufType(elt))
    inner.emit(Alloc(s_tile, s_tile_sz, zero=False))
    inner.emit(Alloc(m_loc, bm_v, zero=False))
    inner.emit(Alloc(l_loc, bm_v, zero=False))
    inner.owner.owned.extend((s_tile, m_loc, l_loc))
    bad_mask: Var | None = None
    if is_sqdist:
      bad_mask = Var("fbad_m", BufType(Bool))
      inner.emit(Alloc(bad_mask, bn_v, zero=False))
      inner.owner.owned.append(bad_mask)

    t_idx = Var("ftidx", I)
    t_blk: list = []
    tl = inner.sub(t_blk, inner.owner)
    if nbatch == 0:
      b_flat: Expr = ZERO
      i_tile: Expr = t_idx
    else:
      b_flat = tl.tmp(idiv(t_idx, m_tiles), "fbflat")
      i_tile = tl.tmp(isub(t_idx, imul(b_flat, m_tiles)), "fitile")
    # Paired bijection on i_tile: (0, m_tiles-1, 1, m_tiles-2, ...) balances triangular causal work.
    half_t = tl.tmp(idiv(i_tile, Const(2, I)), "fhalf")
    p_tile = tl.tmp(
      ops.select(cmp("eq", isub(i_tile, imul(half_t, Const(2, I))), ZERO), half_t, isub(isub(m_tiles, ONE), half_t)),
      "fptile",
    )
    b_vars = tuple(Var(f"fbv{bi}", I) for bi in range(nbatch))
    if nbatch > 0:
      rem_e: Expr = b_flat
      for bi in range(nbatch - 1, -1, -1):
        if bi == 0:
          tl.emit(Assign(b_vars[bi], rem_e))
        else:
          q_v = tl.tmp(idiv(rem_e, b_dims[bi]), f"fbq{bi}")
          tl.emit(Assign(b_vars[bi], isub(rem_e, imul(q_v, b_dims[bi]))))
          rem_e = q_v

    q_h_off = q_off
    k_h_off = k_off
    v_h_off = v_off
    for bv, qs, ks, vs in zip(b_vars, q_bs, k_bs, v_bs):
      if not (isinstance(qs, Const) and qs.value == 0):
        q_h_off = iadd(q_h_off, imul(bv, qs))
      if not (isinstance(ks, Const) and ks.value == 0):
        k_h_off = iadd(k_h_off, imul(bv, ks))
      if not (isinstance(vs, Const) and vs.value == 0):
        v_h_off = iadd(v_h_off, imul(bv, vs))
    q_h_v = tl.tmp(q_h_off, "fq_hoff")
    k_h_v = tl.tmp(k_h_off, "fk_hoff")
    v_h_v = tl.tmp(v_h_off, "fv_hoff")
    row_base_head = tl.tmp(imul(b_flat, m_dim), "fr_head")
    k_row_base_head: Expr = ZERO if nbatch == 0 else tl.tmp(imul(b_flat, n_dim), "fkr_head")
    has_o_layout = "o_out_rs" in aux
    if has_o_layout:
      o_h_off_e: Expr = aux.get("o_out_off", ZERO)
      for bi, bv in enumerate(b_vars):
        obs = aux.get(f"o_out_bs_{bi}", ZERO)
        if not (isinstance(obs, Const) and obs.value == 0):
          o_h_off_e = iadd(o_h_off_e, imul(bv, obs))
      o_h_v = tl.tmp(o_h_off_e, "fo_hoff")
      o_r_stride = aux["o_out_rs"]
    else:
      o_h_v = tl.tmp(imul(row_base_head, d_dim), "fo_hoff")
      o_r_stride = d_dim

    i0 = tl.tmp(imul(p_tile, bm_const), "fi0")
    mi = tl.tmp(imin(bm_const, isub(m_dim, i0)), "fmi")
    q_tile_off = tl.tmp(iadd(q_h_v, i0 if q_ta else imul(i0, q_ld)), "fq_toff")
    o_tile_off = tl.tmp(iadd(o_h_v, imul(i0, o_r_stride)), "fo_toff")
    has_seen = Var("fseen", I)
    tl.emit(Assign(has_seen, ZERO))
    v_is_fin: Expr | None = None
    if v_fin_scalar is not None:
      v_is_fin = v_fin_scalar
    elif v_fin_buf is not None:
      v_is_fin = tl.tmp(Load(v_fin_buf, b_flat), "fvfin_h")

    j0 = Var("fj0", I)
    j_blk: list = []
    jl = tl.sub(j_blk, inner.owner)
    nj = jl.tmp(imin(bn_const, isub(n_dim, j0)), "fnj")

    tile_false_e: Expr | None = None
    tile_true_e: Expr | None = None
    if has_expr_mask and fill_e is not None and plan.mask_index_vars is not None and plan.mask_cond is not None:
      i_m, j_m = plan.mask_index_vars
      b_sub = {a.uid: b for a, b in zip(plan.batch_index, b_vars)}
      cond_b = Cloner(b_sub).expr(plan.mask_cond)
      iv_map = {
        i_m.uid: TileInterval(i0, isub(iadd(i0, mi), ONE)),
        j_m.uid: TileInterval(j0, isub(iadd(j0, nj), ONE)),
      }
      af_e, at_e = tile_predicate_guards(cond_b, iv_map, IndexFacts())
      if not (isinstance(af_e, Const) and not af_e.value):
        tile_false_e = af_e
      if not (isinstance(at_e, Const) and not at_e.value):
        tile_true_e = at_e
    elif (
      has_buf_mask
      and fill_e is not None
      and plan.mask_index_vars is not None
      and plan.mask_buf is not None
      and plan.mask_index is not None
    ):
      i_m, j_m = plan.mask_index_vars
      m_any_t = Var("fm_any_t", I)
      m_any_f = Var("fm_any_f", I)
      mr = Var("fmr", I)
      mc = Var("fmc", I)
      m_sub_tile = {a.uid: b for a, b in zip(plan.batch_index, b_vars)}
      m_sub_tile[i_m.uid] = iadd(i0, mr)
      m_sub_tile[j_m.uid] = iadd(j0, mc)
      m_bit = Load(plan.mask_buf, Cloner(m_sub_tile).expr(plan.mask_index))
      jl.emit(Assign(m_any_t, ZERO))
      jl.emit(Assign(m_any_f, ZERO))
      jl.emit(
        ForRange(
          mr,
          ZERO,
          mi,
          ONE,
          [
            ForRange(
              mc,
              ZERO,
              nj,
              ONE,
              [
                Assign(m_any_t, ops.select(m_bit, ONE, m_any_t)),
                Assign(m_any_f, ops.select(m_bit, m_any_f, ONE)),
              ],
              Scope("loop"),
              simd=True,
            )
          ],
          Scope("loop"),
        )
      )
      tile_false_e = cmp("eq", m_any_t, ZERO)
      tile_true_e = cmp("eq", m_any_f, ZERO)

    do_blk: list = []
    dl = jl.sub(do_blk, inner.owner)
    k_tile_off = dl.tmp(iadd(k_h_v, imul(j0, k_ld) if k_tb else j0), "fk_toff")
    v_tile_off = dl.tmp(iadd(v_h_v, j0 if v_tb else imul(j0, v_ld)), "fv_toff")

    # 1. S_tile[mi, nj] = Q_tile[mi, K] @ K_tile[nj, K].T (BLAS or compiled micro-GEMM)
    dl.tmp(
      RtCall(
        gemm_op,
        (
          dbl,
          s_tile,
          ZERO,
          nj,
          ZERO,
          q_buf,
          q_tile_off,
          q_ld,
          Const(q_ta, I),
          k_buf,
          k_tile_off,
          k_ld,
          Const(k_tb, I),
          mi,
          nj,
          k_dim,
        ),
        I,
      ),
      "fblas_qk",
    )

    # 2. Inline SIMD online softmax over S_tile in-place (S_tile -> P_tile) + rescale O[i0:i0+mi, :]
    tile_all_true_v: Var | None = None
    if tile_true_e is not None:
      tile_all_true_v = dl.tmp(tile_true_e, "fat")

    ii = Var("fsi", I)
    gi = Var("fsgi", I)
    row_off = Var("fsrow", I)
    o_row = Var("fsorow", I)
    tmax = Var("ftmax", elt)
    tsum = Var("ftsum", elt)
    m_old = Var("fm_old", elt)
    m_new = Var("fm_new", elt)
    alpha = Var("falpha", elt)
    l_old = Var("fl_old", elt)
    l_new = Var("fl_new", elt)
    inv_l_new = Var("finv_ln", elt)
    o_scale = Var("fo_sc", elt)
    jj1 = Var("fjj1", I)
    jj1_u = Var("fjj1u", I)
    jj2 = Var("fjj2", I)
    jj3 = Var("fjj3", I)
    dd = Var("fdd", I)
    s_val1 = Var("fsv1", elt)
    s_val1_u = Var("fsv1u", elt)
    p_val = Var("fpv", elt)
    s_cur2 = Var("fsc2", elt)

    b_stage_map = {a.uid: b for a, b in zip(plan.batch_index, b_vars)}

    def _emit_score_eval(jj_v: Var, target_v: Var, *, apply_mask: bool) -> list:
      stmts: list = []
      sv = _scaled(Load(s_tile, iadd(row_off, jj_v)))
      if bias_st is not None:
        bv = _inline_stage_expr(bias_st, (gi, iadd(j0, jj_v)), stmts, b_stage_map)
        sv = ops.prim("add", (sv, ops.cast(bv, elt)), elt)
      if post_st is not None:
        sv = _inline_stage_expr(post_st, (sv, gi, iadd(j0, jj_v)), stmts, b_stage_map)
      if apply_mask and is_masked and fill_e is not None and plan.mask_index_vars is not None:
        i_m, j_m = plan.mask_index_vars
        m_sub = dict(b_stage_map)
        m_sub[i_m.uid] = gi
        m_sub[j_m.uid] = iadd(j0, jj_v)
        if plan.mask_buf is not None and plan.mask_index is not None:
          cond_e: Expr = Load(plan.mask_buf, Cloner(m_sub).expr(plan.mask_index))
        else:
          assert plan.mask_cond is not None
          cond_e = Cloner(m_sub).expr(plan.mask_cond)
        sv = ops.select(cond_e, sv, fill_e)
      stmts.append(Assign(target_v, sv))
      stmts.append(Store(s_tile, iadd(row_off, jj_v), target_v))
      stmts.append(Assign(tmax, ops.prim("max", (tmax, target_v), elt)))
      return stmts

    unmasked_pass1 = ForRange(
      jj1_u,
      ZERO,
      nj,
      ONE,
      _emit_score_eval(jj1_u, s_val1_u, apply_mask=False),
      Scope("loop"),
      simd=True,
      reduction=("max", [tmax]),
    )
    masked_pass1 = ForRange(
      jj1,
      ZERO,
      nj,
      ONE,
      _emit_score_eval(jj1, s_val1, apply_mask=True),
      Scope("loop"),
      simd=True,
      reduction=("max", [tmax]),
    )
    pass1_stmt = (
      If(tile_all_true_v, [unmasked_pass1], [masked_pass1])
      if tile_all_true_v is not None
      else (unmasked_pass1 if not is_masked else masked_pass1)
    )

    row_body: list = [
      Assign(gi, iadd(i0, ii)),
      Assign(row_off, imul(ii, nj)),
      Assign(o_row, iadd(o_h_v, imul(gi, o_r_stride))),
    ]
    if is_sqdist:
      assert q_norm2 is not None and k_norm2 is not None and bad_mask is not None
      _emit_cpu_sqdist_row_fixup(
        row_body,
        elt,
        s_tile,
        row_off,
        nj,
        Load(q_norm2, iadd(row_base_head, gi)),
        k_norm2,
        iadd(k_row_base_head, j0),
        bad_mask,
        q_buf,
        q_h_v,
        gi,
        q_ld,
        q_ta,
        k_buf,
        k_h_v,
        j0,
        k_ld,
        k_tb,
        k_dim,
        "ffl",
      )
    row_body.extend(
      [
        Assign(tmax, neg_inf_c),
        pass1_stmt,
      ]
    )
    row_body.extend(
      [
        If(
          cmp("eq", has_seen, ZERO),
          [Assign(m_new, tmax), Assign(alpha, zero_c)],
          [
            Assign(m_old, Load(m_loc, ii)),
            Assign(m_new, ops.prim("max", (m_old, tmax), elt)),
            Assign(
              alpha,
              ops.select(
                cmp("eq", m_old, m_new),
                one_c,
                ops.prim("exp", (ops.prim("sub", (m_old, m_new), elt),), elt),
              ),
            ),
          ],
        ),
        Assign(tsum, zero_c),
        ForRange(
          jj2,
          ZERO,
          nj,
          ONE,
          [
            Assign(s_cur2, Load(s_tile, iadd(row_off, jj2))),
            Assign(
              p_val,
              ops.select(
                cmp("eq", s_cur2, neg_inf_c),
                zero_c,
                ops.prim("exp", (ops.prim("sub", (s_cur2, m_new), elt),), elt),
              ),
            ),
            Store(s_tile, iadd(row_off, jj2), p_val),
            Assign(tsum, ops.prim("add", (tsum, p_val), elt)),
          ],
          Scope("loop"),
          simd=True,
          reduction=("add", [tsum]),
        ),
        Store(m_loc, ii, m_new),
        If(
          cmp("eq", has_seen, ZERO),
          [
            Assign(l_new, tsum),
            Assign(o_scale, zero_c),
          ],
          [
            Assign(l_old, Load(l_loc, ii)),
            Assign(l_new, ops.prim("add", (ops.prim("mul", (l_old, alpha), elt), tsum), elt)),
            Assign(
              o_scale,
              ops.select(
                cmp("eq", l_new, zero_c),
                zero_c,
                ops.prim("div", (ops.prim("mul", (l_old, alpha), elt), l_new), elt),
              ),
            ),
          ],
        ),
        Store(l_loc, ii, l_new),
        # Keep O running-normalized (P_tile /= l_new, O *= (l_old * alpha) / l_new) so
        # convex averages of large finite V values (e.g. 2e38) never overflow intermediate sums.
        Assign(
          inv_l_new,
          ops.select(cmp("eq", l_new, zero_c), zero_c, ops.prim("div", (one_c, l_new), elt)),
        ),
        If(
          cmp("ne", inv_l_new, one_c),
          [
            ForRange(
              jj3,
              ZERO,
              nj,
              ONE,
              [Store(s_tile, iadd(row_off, jj3), ops.prim("mul", (Load(s_tile, iadd(row_off, jj3)), inv_l_new), elt))],
              Scope("loop"),
              simd=True,
            )
          ],
          [],
        ),
        If(
          ops.land(cmp("ne", has_seen, ZERO), cmp("ne", o_scale, one_c)),
          [
            ForRange(
              dd,
              ZERO,
              d_dim,
              ONE,
              [Store(o_buf, iadd(o_row, dd), ops.prim("mul", (Load(o_buf, iadd(o_row, dd)), o_scale), elt))],
              Scope("loop"),
              simd=True,
            )
          ],
          [],
        ),
      ]
    )
    dl.emit(ForRange(ii, ZERO, mi, ONE, row_body, Scope("loop")))

    # 3. Accumulate P_tile[mi, nj] @ V_tile[nj, D] directly into O[i0:i0+mi, 0:D]
    #    (beta = 0 on first active tile, beta = 1 on subsequent tiles -> zero o_tmp buffer/copy!)
    dl.tmp(
      RtCall(
        gemm_op,
        (
          dbl,
          o_buf,
          o_tile_off,
          o_r_stride,
          has_seen,
          s_tile,
          ZERO,
          nj,
          ZERO,
          v_buf,
          v_tile_off,
          v_ld,
          Const(v_tb, I),
          mi,
          d_dim,
          nj,
        ),
        I,
      ),
      "fblas_pv",
    )
    dl.emit(Assign(has_seen, ONE))

    if tile_false_e is None:
      jl.block.extend(do_blk)
    elif is_neg_inf_fill:
      skip_guard = tile_false_e if v_is_fin is None else ops.land(cmp("ne", v_is_fin, ZERO), tile_false_e)
      jl.emit(If(ops.lnot(skip_guard), do_blk, []))
    else:
      assert fill_e is not None
      skip_v = Var("fskip", I)
      rr = Var("fsr", I)
      thresh = ops.prim("add", (fill_e, skip_eps), elt)
      jl.emit(Assign(skip_v, ZERO))
      cond_skip = ops.land(cmp("ne", has_seen, ZERO), tile_false_e)
      if v_is_fin is not None:
        cond_skip = ops.land(cmp("ne", v_is_fin, ZERO), cond_skip)
      jl.emit(
        If(
          cond_skip,
          [
            Assign(skip_v, ONE),
            ForRange(
              rr,
              ZERO,
              mi,
              ONE,
              [
                If(
                  ops.lnot(ops.land(cmp("gt", Load(l_loc, rr), zero_c), cmp("gt", Load(m_loc, rr), thresh))),
                  [Assign(skip_v, ZERO)],
                  [],
                )
              ],
              Scope("loop"),
            ),
          ],
          [],
        )
      )
      jl.emit(If(cmp("eq", skip_v, ZERO), do_blk, []))

    tl.emit(ForRange(j0, ZERO, n_dim, bn_const, j_blk, Scope("loop")))

    if tile_false_e is not None and is_neg_inf_fill:
      iiz = Var("ffiz", I)
      ddz = Var("ffdz", I)
      oz_row = Var("ffozr", I)
      tl.emit(
        If(
          cmp("eq", has_seen, ZERO),
          [
            ForRange(
              iiz,
              ZERO,
              mi,
              ONE,
              [
                Store(m_loc, iiz, neg_inf_c),
                Store(l_loc, iiz, zero_c),
                Assign(oz_row, iadd(o_h_v, imul(iadd(i0, iiz), o_r_stride))),
                ForRange(
                  ddz,
                  ZERO,
                  d_dim,
                  ONE,
                  [Store(o_buf, iadd(oz_row, ddz), zero_c)],
                  Scope("loop"),
                  simd=True,
                ),
              ],
              Scope("loop"),
            )
          ],
          [],
        )
      )

    # 4. Finalize inline: O is already running-normalized for every row with l > 0;
    #    apply 1/0 = inf -> 0*inf = NaN only for completely-masked rows (l == 0),
    #    and emit optional m / l / lse outputs.
    fi = Var("ffi", I)
    r_flat = Var("ffrf", I)
    fo_row = Var("fforow", I)
    mv = Var("ffm", elt)
    lv = Var("ffl", elt)
    inv_l = Var("ffinvl", elt)
    fdd = Var("ffdd", I)
    f_body: list = [
      Assign(r_flat, iadd(row_base_head, iadd(i0, fi))),
      Assign(lv, Load(l_loc, fi)),
      If(
        cmp("eq", lv, zero_c),
        [
          Assign(fo_row, iadd(o_h_v, imul(iadd(i0, fi), o_r_stride))),
          Assign(inv_l, ops.prim("div", (one_c, lv), elt)),
          ForRange(
            fdd,
            ZERO,
            d_dim,
            ONE,
            [Store(o_buf, iadd(fo_row, fdd), ops.prim("mul", (Load(o_buf, iadd(fo_row, fdd)), inv_l), elt))],
            Scope("loop"),
            simd=True,
          ),
        ],
        [],
      ),
    ]
    if "m" in plan.out_bufs or "lse" in plan.out_bufs:
      f_body.append(Assign(mv, Load(m_loc, fi)))
    if "m" in plan.out_bufs:
      f_body.append(Store(plan.out_bufs["m"], r_flat, mv))
    if "l" in plan.out_bufs:
      f_body.append(Store(plan.out_bufs["l"], r_flat, lv))
    if "lse" in plan.out_bufs:
      f_body.append(Store(plan.out_bufs["lse"], r_flat, ops.prim("add", (mv, ops.prim("log", (lv,), elt)), elt)))
    tl.emit(ForRange(fi, ZERO, mi, ONE, f_body, Scope("loop")))

    inner.emit(ForRange(t_idx, start, stop, ONE, t_blk, Scope("loop")))

  wl.parallel(total_tiles, tile_chunk, loc=s.loc, heavy=True, monoidal_tile=plan, single_thread_blas=use_blas)
  if q_norm2 is not None:
    wl.emit(ir.Release(q_norm2))
  if k_norm2 is not None:
    wl.emit(ir.Release(k_norm2))
  if v_fin_buf is not None:
    wl.emit(ir.Release(v_fin_buf))
  cond: Expr = ops.land(cmp("gt", m_dim, ZERO), ops.land(cmp("gt", n_dim, ZERO), cmp("gt", d_dim, ZERO)))
  for bd in b_dims:
    cond = ops.land(cond, cmp("gt", bd, ZERO))
  if stride_guard is None:
    lp.emit(If(cond, work_blk, []))
  else:
    fb_blk: list = []
    lower_tile(lp.sub(fb_blk, owner), replace(s, monoidal_tile=None), defs, owner)
    lp.emit(If(stride_guard, [If(cond, work_blk, [])], fb_blk))
  return True


def _lower_cpu_tiled_flash_bwd(lp: Loops, s: ir.IndexTile, owner: Scope) -> bool:
  """Lower a CPU ``flash_monoid_bwd`` :class:`~parakeet.syntax.ir.IndexTile` into a single
  outer ``ParLoop`` over ``batch`` running L1-resident ``(BM=64, BN=64)`` tiled contractions
  (via ``@gemm_acc`` when BLAS is enabled or compiled ``@micro_gemm_acc`` when ``blas=False``)
  with 2D mask-tile pruning and zero atomics."""
  plan = s.monoidal_tile
  if plan is None or plan.kind != "flash_monoid_bwd" or "_cpu_tiled" not in plan.aux_exprs:
    return False
  from ..backends.vendor_libs import VendorCandidate, VendorLibRegistry, VendorOpKind
  from .analysis import IndexFacts, TileInterval, tile_predicate_guards

  aux = plan.aux_exprs
  want_blas = "_cpu_blas" in aux
  decision = VendorLibRegistry.default().decide(
    "cpu",
    VendorCandidate(
      kind=VendorOpKind.BATCHED_GEMM if plan.batch_shape else VendorOpKind.GEMM,
      dtype=plan.elt.name,
      m=_vendor_const_int(plan.m_dim),
      n=_vendor_const_int(plan.n_dim),
      k=_vendor_const_int(plan.k_dim),
      batch=_vendor_const_batch(plan.batch_shape),
      in_parallel_region=True,
    ),
  )
  use_blas = bool(want_blas and decision.use_vendor)
  gemm_op = "gemm_acc" if use_blas else "micro_gemm_acc"

  elt = plan.elt
  dbl = Const(1 if elt.name == "float64" else 0, I)
  nbatch = len(plan.batch_shape)
  m_dim = lp.tmp(plan.m_dim, "fbm_d")
  n_dim = lp.tmp(plan.n_dim, "fbn_d")
  k_dim = lp.tmp(plan.k_dim, "fbk_d")
  assert plan.d_dim is not None
  d_dim = lp.tmp(plan.d_dim, "fbd_d")
  b_dims = tuple(lp.tmp(d, f"fbb{bi}") for bi, d in enumerate(plan.batch_shape))

  q_buf, q_off, q_ld, q_t = aux["_q_buf"], aux["_q_off"], aux["_q_ld"], int(aux["_q_t"].value)  # type: ignore[union-attr]
  k_buf, k_off, k_ld, k_t = aux["_k_buf"], aux["_k_off"], aux["_k_ld"], int(aux["_k_t"].value)  # type: ignore[union-attr]
  v_buf, v_off, v_ld, v_t = aux["_v_buf"], aux["_v_off"], aux["_v_ld"], int(aux["_v_t"].value)  # type: ignore[union-attr]
  do_buf, do_off, do_ld, do_t = aux["_do_buf"], aux["_do_off"], aux["_do_ld"], int(aux["_do_t"].value)  # type: ignore[union-attr]
  q_bs = tuple(aux[f"_q_bs_{bi}"] for bi in range(nbatch))
  k_bs = tuple(aux[f"_k_bs_{bi}"] for bi in range(nbatch))
  v_bs = tuple(aux[f"_v_bs_{bi}"] for bi in range(nbatch))
  do_bs = tuple(aux[f"_do_bs_{bi}"] for bi in range(nbatch))

  m_buf = aux["m_buf"]
  l_buf = aux["l_buf"]
  d_buf = aux["d_buf"]
  dq_buf = plan.out_bufs.get("dq")
  dk_buf = plan.out_bufs.get("dk")
  dv_buf = plan.out_bufs.get("dv")

  def _out_desc(kind: str, rows_d: Expr, cols_d: Expr) -> tuple[Expr, tuple[Expr, ...], Expr, int]:
    if f"{kind}_out_rs" in aux:
      off_e = aux[f"{kind}_out_off"]
      bs_t = tuple(aux[f"{kind}_out_bs_{bi}"] for bi in range(nbatch))
      rs_e = aux[f"{kind}_out_rs"]
      acc_v = int(aux[f"{kind}_out_accum"].value)  # type: ignore[union-attr]
      return off_e, bs_t, rs_e, acc_v
    # Default contiguous 4D/3D layout (*batch, rows_d, cols_d)
    b_strides: list[Expr] = []
    stride_acc: Expr = imul(rows_d, cols_d)
    for bi in range(nbatch - 1, -1, -1):
      b_strides.append(stride_acc)
      if bi > 0:
        stride_acc = imul(stride_acc, b_dims[bi])
    b_strides.reverse()
    return ZERO, tuple(b_strides), cols_d, 0

  dq_desc = _out_desc("dq", m_dim, k_dim) if dq_buf is not None else None
  dk_desc = _out_desc("dk", n_dim, k_dim) if dk_buf is not None else None
  dv_desc = _out_desc("dv", n_dim, d_dim) if dv_buf is not None else None

  bm_val = 64
  bn_val = 64
  bm_const = Const(bm_val, I)
  bn_const = Const(bn_val, I)
  zero_c = Const(0.0, elt)
  scale_e = None if plan.score_scale is None else ops.cast(plan.score_scale, elt)
  fill_e = None if plan.mask_fill is None else ops.cast(plan.mask_fill, elt)
  has_buf_mask = plan.mask_buf is not None and plan.mask_index is not None and plan.mask_index_vars is not None
  has_expr_mask = plan.mask_cond is not None and plan.mask_index_vars is not None
  is_masked = (has_buf_mask or has_expr_mask) and fill_e is not None
  is_neg_inf_fill = isinstance(plan.mask_fill, Const) and float(plan.mask_fill.value) == float("-inf")
  skip_eps = Const(105.0 if elt.name == "float32" else 750.0, elt)

  work_blk: list = []
  wl = lp.sub(work_blk, owner)
  bm_v = wl.tmp(imin(bm_const, m_dim), "fbbm")
  bn_v = wl.tmp(imin(bn_const, n_dim), "fbbn")
  tile_sz = wl.tmp(imul(bm_v, bn_v), "fbtile_n")
  b_total: Expr = ONE
  for bi, bd in enumerate(b_dims):
    b_total = wl.tmp(imul(b_total, bd), f"fbbtot{bi}")

  def _head_off(base_off: Expr, b_vars: tuple[Var, ...], b_strides: tuple[Expr, ...]) -> Expr:
    off = base_off
    for bv, bs in zip(b_vars, b_strides):
      if not (isinstance(bs, Const) and bs.value == 0):
        off = iadd(off, imul(bv, bs))
    return off

  def head_chunk(inner: Loops, _ch, start: Expr, stop: Expr) -> None:
    p_tile = Var("fbp_tile", ir.BufType(elt))
    ds_tile = Var("fbds_tile", ir.BufType(elt))
    inner.emit(Alloc(p_tile, tile_sz, zero=False))
    inner.emit(Alloc(ds_tile, tile_sz, zero=False))
    inner.owner.owned.extend((p_tile, ds_tile))

    b_flat = Var("fbbflat", I)
    h_blk: list = []
    hl = inner.sub(h_blk, inner.owner)
    b_vars = tuple(Var(f"fbbv{bi}", I) for bi in range(nbatch))
    if nbatch > 0:
      rem_e: Expr = b_flat
      for bi in range(nbatch - 1, -1, -1):
        if bi == 0:
          hl.emit(Assign(b_vars[bi], rem_e))
        else:
          qv = hl.tmp(idiv(rem_e, b_dims[bi]), f"fbbq{bi}")
          hl.emit(Assign(b_vars[bi], isub(rem_e, imul(qv, b_dims[bi]))))
          rem_e = qv

    q_h = hl.tmp(_head_off(q_off, b_vars, q_bs), "fbq_h")
    k_h = hl.tmp(_head_off(k_off, b_vars, k_bs), "fbk_h")
    v_h = hl.tmp(_head_off(v_off, b_vars, v_bs), "fbv_h")
    do_h = hl.tmp(_head_off(do_off, b_vars, do_bs), "fbdo_h")
    dq_h = hl.tmp(_head_off(dq_desc[0], b_vars, dq_desc[1]), "fbdq_h") if dq_desc is not None else ZERO
    dk_h = hl.tmp(_head_off(dk_desc[0], b_vars, dk_desc[1]), "fbdk_h") if dk_desc is not None else ZERO
    dv_h = hl.tmp(_head_off(dv_desc[0], b_vars, dv_desc[1]), "fbdv_h") if dv_desc is not None else ZERO
    row_base_head = hl.tmp(imul(b_flat, m_dim), "fbr_head")

    # Zero non-accumulating outputs for this head before tiling
    for buf_v, desc, rows_d, cols_d, h_off, tag in (
      (dq_buf, dq_desc, m_dim, k_dim, dq_h, "dq"),
      (dk_buf, dk_desc, n_dim, k_dim, dk_h, "dk"),
      (dv_buf, dv_desc, n_dim, d_dim, dv_h, "dv"),
    ):
      if buf_v is not None and desc is not None and desc[3] == 0:
        zr = Var(f"fbzr_{tag}", I)
        zc = Var(f"fbzc_{tag}", I)
        zrb = Var(f"fbzrb_{tag}", I)
        hl.emit(
          ForRange(
            zr,
            ZERO,
            rows_d,
            ONE,
            [
              Assign(zrb, iadd(h_off, imul(zr, desc[2]))),
              ForRange(zc, ZERO, cols_d, ONE, [Store(buf_v, iadd(zrb, zc), zero_c)], Scope("loop"), simd=True),
            ],
            Scope("loop"),
          )
        )

    j0 = Var("fbj0", I)
    j_blk: list = []
    jl = hl.sub(j_blk, inner.owner)
    nj = jl.tmp(imin(bn_const, isub(n_dim, j0)), "fbnj")
    k_t_off = jl.tmp(iadd(k_h, j0 if k_t else imul(j0, k_ld)), "fbk_t")
    v_t_off = jl.tmp(iadd(v_h, j0 if v_t else imul(j0, v_ld)), "fbv_t")
    dk_t_off = jl.tmp(iadd(dk_h, imul(j0, dk_desc[2])), "fbdk_t") if dk_desc is not None else ZERO
    dv_t_off = jl.tmp(iadd(dv_h, imul(j0, dv_desc[2])), "fbdv_t") if dv_desc is not None else ZERO

    i0 = Var("fbi0", I)
    i_blk: list = []
    il = jl.sub(i_blk, inner.owner)
    mi = il.tmp(imin(bm_const, isub(m_dim, i0)), "fbmi")

    tile_false_e: Expr | None = None
    tile_true_e: Expr | None = None
    if has_expr_mask and fill_e is not None and plan.mask_index_vars is not None and plan.mask_cond is not None:
      i_m, j_m = plan.mask_index_vars
      b_sub = {a.uid: b for a, b in zip(plan.batch_index, b_vars)}
      cond_b = Cloner(b_sub).expr(plan.mask_cond)
      iv_map = {
        i_m.uid: TileInterval(i0, isub(iadd(i0, mi), ONE)),
        j_m.uid: TileInterval(j0, isub(iadd(j0, nj), ONE)),
      }
      af_e, at_e = tile_predicate_guards(cond_b, iv_map, IndexFacts())
      if not (isinstance(af_e, Const) and not af_e.value):
        tile_false_e = af_e
      if not (isinstance(at_e, Const) and not at_e.value):
        tile_true_e = at_e
    elif (
      has_buf_mask
      and fill_e is not None
      and plan.mask_index_vars is not None
      and plan.mask_buf is not None
      and plan.mask_index is not None
    ):
      i_m, j_m = plan.mask_index_vars
      m_any_t = Var("fbm_any_t", I)
      m_any_f = Var("fbm_any_f", I)
      mr = Var("fbmr", I)
      mc = Var("fbmc", I)
      m_sub_tile = {a.uid: b for a, b in zip(plan.batch_index, b_vars)}
      m_sub_tile[i_m.uid] = iadd(i0, mr)
      m_sub_tile[j_m.uid] = iadd(j0, mc)
      m_bit = Load(plan.mask_buf, Cloner(m_sub_tile).expr(plan.mask_index))
      il.emit(Assign(m_any_t, ZERO))
      il.emit(Assign(m_any_f, ZERO))
      il.emit(
        ForRange(
          mr,
          ZERO,
          mi,
          ONE,
          [
            ForRange(
              mc,
              ZERO,
              nj,
              ONE,
              [
                Assign(m_any_t, ops.select(m_bit, ONE, m_any_t)),
                Assign(m_any_f, ops.select(m_bit, m_any_f, ONE)),
              ],
              Scope("loop"),
              simd=True,
            )
          ],
          Scope("loop"),
        )
      )
      tile_false_e = cmp("eq", m_any_t, ZERO)
      tile_true_e = cmp("eq", m_any_f, ZERO)

    do_blk: list = []
    dl = il.sub(do_blk, inner.owner)
    q_t_off = dl.tmp(iadd(q_h, i0 if q_t else imul(i0, q_ld)), "fbq_t")
    do_t_off = dl.tmp(iadd(do_h, i0 if do_t else imul(i0, do_ld)), "fbdo_t")
    dq_t_off = dl.tmp(iadd(dq_h, imul(i0, dq_desc[2])), "fbdq_t") if dq_desc is not None else ZERO

    # 1. P_tile[mi, nj] = Q[i0..i0+mi, K] @ K[j0..j0+nj, K]^T
    dl.tmp(
      RtCall(
        gemm_op,
        (
          dbl,
          p_tile,
          ZERO,
          nj,
          ZERO,
          q_buf,
          q_t_off,
          q_ld,
          Const(q_t, I),
          k_buf,
          k_t_off,
          k_ld,
          Const(1 - k_t, I),
          mi,
          nj,
          k_dim,
        ),
        I,
      ),
      "fbg_qk",
    )
    # 2. dS_tile[mi, nj] = dO[i0..i0+mi, D] @ V[j0..j0+nj, D]^T
    dl.tmp(
      RtCall(
        gemm_op,
        (
          dbl,
          ds_tile,
          ZERO,
          nj,
          ZERO,
          do_buf,
          do_t_off,
          do_ld,
          Const(do_t, I),
          v_buf,
          v_t_off,
          v_ld,
          Const(1 - v_t, I),
          mi,
          nj,
          d_dim,
        ),
        I,
      ),
      "fbg_dov",
    )

    # 3. Vectorized in-place P_tile = exp((mask ? S*scale : fill) - m_i) / l_i
    #    and dS_tile = (mask ? P * (dP - D_i) * scale : 0)
    tile_all_true_v: Var | None = dl.tmp(tile_true_e, "fbat") if tile_true_e is not None else None
    rr = Var("fbrr", I)
    cc_u = Var("fbccu", I)
    cc_m = Var("fbccm", I)
    gi = Var("fbgi", I)
    r_flat = Var("fbrf", I)
    row_off = Var("fbroff", I)
    mi_v = Var("fbmv", elt)
    inv_li_v = Var("fbinvl", elt)
    di_v = Var("fbdv", elt)
    s_raw = Var("fbsraw", elt)
    p_v = Var("fbpv", elt)
    dp_v = Var("fbdpv", elt)
    ds_v = Var("fbdsv", elt)
    one_c = Const(1.0, elt)

    def _emit_ew_loop(cc_v: Var, masked: bool) -> ForRange:
      pos = iadd(row_off, cc_v)
      sv: Expr = Load(p_tile, pos)
      if scale_e is not None:
        sv = ops.prim("mul", (sv, scale_e), elt)
      ew_body: list = []
      if masked and is_masked and fill_e is not None and plan.mask_index_vars is not None:
        i_m, j_m = plan.mask_index_vars
        m_sub = {a.uid: b for a, b in zip(plan.batch_index, b_vars)}
        m_sub[i_m.uid] = gi
        m_sub[j_m.uid] = iadd(j0, cc_v)
        if plan.mask_buf is not None and plan.mask_index is not None:
          mc_e: Expr = Load(plan.mask_buf, Cloner(m_sub).expr(plan.mask_index))
        else:
          assert plan.mask_cond is not None
          mc_e = Cloner(m_sub).expr(plan.mask_cond)
        mc_v = Var("fbmcv", Bool)
        ew_body.append(Assign(mc_v, mc_e))
        ew_body.append(Assign(s_raw, ops.select(mc_v, sv, fill_e)))
        ew_body.append(
          Assign(p_v, ops.prim("mul", (ops.prim("exp", (ops.prim("sub", (s_raw, mi_v), elt),), elt), inv_li_v), elt))
        )
        ew_body.append(Store(p_tile, pos, p_v))
        ew_body.append(Assign(dp_v, Load(ds_tile, pos)))
        ds_e: Expr = ops.prim("mul", (p_v, ops.prim("sub", (dp_v, di_v), elt)), elt)
        ds_e = ops.select(mc_v, ds_e, zero_c)
        if scale_e is not None:
          ds_e = ops.prim("mul", (ds_e, scale_e), elt)
        ew_body.append(Assign(ds_v, ds_e))
        ew_body.append(Store(ds_tile, pos, ds_v))
      else:
        ew_body.append(Assign(s_raw, sv))
        ew_body.append(
          Assign(p_v, ops.prim("mul", (ops.prim("exp", (ops.prim("sub", (s_raw, mi_v), elt),), elt), inv_li_v), elt))
        )
        ew_body.append(Store(p_tile, pos, p_v))
        ew_body.append(Assign(dp_v, Load(ds_tile, pos)))
        ds_e = ops.prim("mul", (p_v, ops.prim("sub", (dp_v, di_v), elt)), elt)
        if scale_e is not None:
          ds_e = ops.prim("mul", (ds_e, scale_e), elt)
        ew_body.append(Assign(ds_v, ds_e))
        ew_body.append(Store(ds_tile, pos, ds_v))
      return ForRange(cc_v, ZERO, nj, ONE, ew_body, Scope("loop"), simd=True)

    unmasked_ew = _emit_ew_loop(cc_u, masked=False)
    masked_ew = _emit_ew_loop(cc_m, masked=True)
    ew_stmt = (
      If(tile_all_true_v, [unmasked_ew], [masked_ew])
      if tile_all_true_v is not None
      else (unmasked_ew if not is_masked else masked_ew)
    )
    dl.emit(
      ForRange(
        rr,
        ZERO,
        mi,
        ONE,
        [
          Assign(gi, iadd(i0, rr)),
          Assign(r_flat, iadd(row_base_head, gi)),
          Assign(row_off, imul(rr, nj)),
          Assign(mi_v, Load(m_buf, r_flat)),
          Assign(inv_li_v, ops.prim("div", (one_c, Load(l_buf, r_flat)), elt)),
          Assign(di_v, Load(d_buf, r_flat)),
          ew_stmt,
        ],
        Scope("loop"),
      )
    )

    # 4. dV[j0..j0+nj, D] += P_tile^T @ dO[i0..i0+mi, D]
    if dv_buf is not None and dv_desc is not None:
      dl.tmp(
        RtCall(
          gemm_op,
          (
            dbl,
            dv_buf,
            dv_t_off,
            dv_desc[2],
            ONE,
            p_tile,
            ZERO,
            nj,
            ONE,
            do_buf,
            do_t_off,
            do_ld,
            Const(do_t, I),
            nj,
            d_dim,
            mi,
          ),
          I,
        ),
        "fbg_dv",
      )
    # 5. dK[j0..j0+nj, K] += dS_tile^T @ Q[i0..i0+mi, K]
    if dk_buf is not None and dk_desc is not None:
      dl.tmp(
        RtCall(
          gemm_op,
          (
            dbl,
            dk_buf,
            dk_t_off,
            dk_desc[2],
            ONE,
            ds_tile,
            ZERO,
            nj,
            ONE,
            q_buf,
            q_t_off,
            q_ld,
            Const(q_t, I),
            nj,
            k_dim,
            mi,
          ),
          I,
        ),
        "fbg_dk",
      )
    # 6. dQ[i0..i0+mi, K] += dS_tile @ K[j0..j0+nj, K]
    if dq_buf is not None and dq_desc is not None:
      dl.tmp(
        RtCall(
          gemm_op,
          (
            dbl,
            dq_buf,
            dq_t_off,
            dq_desc[2],
            ONE,
            ds_tile,
            ZERO,
            nj,
            ZERO,
            k_buf,
            k_t_off,
            k_ld,
            Const(k_t, I),
            mi,
            k_dim,
            nj,
          ),
          I,
        ),
        "fbg_dq",
      )

    if tile_false_e is None:
      il.block.extend(do_blk)
    elif is_neg_inf_fill:
      # Guard -inf tile pruning with per-head finiteness of Q, K, V, dO to preserve IEEE 0 * NaN semantics
      fin_ok = il.tmp(
        ops.land(
          ops.land(
            cmp("ne", RtCall("mat_all_finite", (dbl, q_buf, q_h, q_ld, Const(q_t, I), m_dim, k_dim), I), ZERO),
            cmp("ne", RtCall("mat_all_finite", (dbl, k_buf, k_h, k_ld, Const(k_t, I), n_dim, k_dim), I), ZERO),
          ),
          ops.land(
            cmp("ne", RtCall("mat_all_finite", (dbl, v_buf, v_h, v_ld, Const(v_t, I), n_dim, d_dim), I), ZERO),
            cmp("ne", RtCall("mat_all_finite", (dbl, do_buf, do_h, do_ld, Const(do_t, I), m_dim, d_dim), I), ZERO),
          ),
        ),
        "fbfin_ok",
      )
      il.emit(If(ops.lnot(ops.land(fin_ok, tile_false_e)), do_blk, []))
    else:
      assert fill_e is not None
      skip_v = Var("fbskip", I)
      sr = Var("fbsr", I)
      thresh = ops.prim("add", (fill_e, skip_eps), elt)
      il.emit(Assign(skip_v, ZERO))
      il.emit(
        If(
          tile_false_e,
          [
            Assign(
              skip_v,
              ops.select(
                ops.land(
                  ops.land(
                    cmp("ne", RtCall("mat_all_finite", (dbl, q_buf, q_h, q_ld, Const(q_t, I), m_dim, k_dim), I), ZERO),
                    cmp("ne", RtCall("mat_all_finite", (dbl, k_buf, k_h, k_ld, Const(k_t, I), n_dim, k_dim), I), ZERO),
                  ),
                  ops.land(
                    cmp("ne", RtCall("mat_all_finite", (dbl, v_buf, v_h, v_ld, Const(v_t, I), n_dim, d_dim), I), ZERO),
                    cmp(
                      "ne", RtCall("mat_all_finite", (dbl, do_buf, do_h, do_ld, Const(do_t, I), m_dim, d_dim), I), ZERO
                    ),
                  ),
                ),
                ONE,
                ZERO,
              ),
            ),
            ForRange(
              sr,
              ZERO,
              mi,
              ONE,
              [
                If(
                  ops.lnot(cmp("gt", Load(m_buf, iadd(row_base_head, iadd(i0, sr))), thresh)),
                  [Assign(skip_v, ZERO)],
                  [],
                )
              ],
              Scope("loop"),
            ),
          ],
          [],
        )
      )
      il.emit(If(cmp("eq", skip_v, ZERO), do_blk, []))

    jl.emit(ForRange(i0, ZERO, m_dim, bm_const, i_blk, Scope("loop")))
    hl.emit(ForRange(j0, ZERO, n_dim, bn_const, j_blk, Scope("loop")))
    inner.emit(ForRange(b_flat, start, stop, ONE, h_blk, Scope("loop")))

  wl.parallel(b_total, head_chunk, loc=s.loc, heavy=True, monoidal_tile=plan, single_thread_blas=use_blas)
  cond: Expr = ops.land(cmp("gt", m_dim, ZERO), ops.land(cmp("gt", n_dim, ZERO), cmp("gt", d_dim, ZERO)))
  for bd in b_dims:
    cond = ops.land(cond, cmp("gt", bd, ZERO))
  lp.emit(If(cond, work_blk, []))
  return True


def _lower_cpu_tiled_pairwise_gemm(lp: Loops, s: ir.IndexTile, defs: dict[int, Expr], owner: Scope) -> bool:
  """Lower a CPU ``pairwise_gemm`` :class:`~parakeet.syntax.ir.IndexTile` using chunk-hoisted
  O(1) scratch buffers and single-threaded ``@gemm_acc`` / ``@micro_gemm_acc`` tiles (with exact
  ``sqdist`` refinement) feeding the tile's arbitrary associative row fold."""
  plan = s.monoidal_tile
  if plan is None or plan.kind != "pairwise_gemm" or "_cpu_tiled" not in plan.aux_exprs:
    return False
  from ..backends.vendor_libs import VendorCandidate, VendorLibRegistry, VendorOpKind

  aux = plan.aux_exprs
  want_blas = "_cpu_blas" in aux
  decision = VendorLibRegistry.default().decide(
    "cpu",
    VendorCandidate(
      kind=VendorOpKind.BATCHED_GEMM if plan.batch_shape else VendorOpKind.GEMM,
      dtype=plan.elt.name,
      m=_vendor_const_int(plan.m_dim),
      n=_vendor_const_int(plan.n_dim),
      k=_vendor_const_int(plan.k_dim),
      batch=_vendor_const_batch(plan.batch_shape),
      in_parallel_region=_is_parallel(s),
    ),
  )
  use_blas = bool(want_blas and decision.use_vendor)
  gemm_op = "gemm_acc" if use_blas else "micro_gemm_acc"

  elt = plan.elt
  dbl = Const(1 if elt.name == "float64" else 0, I)
  bm = int(aux["_bm"].value)  # type: ignore[union-attr]
  bn = int(aux["_bn"].value)  # type: ignore[union-attr]
  scores = aux["_scores_buf"]
  q_buf = aux["_q_buf"]
  q_off = aux["_q_off"]
  q_ld = aux["_q_ld"]
  q_ta = int(aux["_q_ta"].value)  # type: ignore[union-attr]
  k_buf = aux["_k_buf"]
  k_off = aux["_k_off"]
  k_ld = aux["_k_ld"]
  k_tb = int(aux["_k_tb"].value)  # type: ignore[union-attr]
  nbatch = len(plan.batch_shape)
  q_bs = tuple(aux[f"_q_bs_{bi}"] for bi in range(nbatch))
  k_bs = tuple(aux[f"_k_bs_{bi}"] for bi in range(nbatch))
  is_sqdist = plan.score_op == "sqdist"
  post_st = plan.stages.get("score_post")
  k_dim = lp.tmp(plan.k_dim, "pwk")

  # Locate the ordered ref-tile IndexMap and its inner register-level IndexTile
  ref_map_idx: int | None = None
  for idx_st, st in enumerate(s.body):
    if isinstance(st, ir.IndexMap) and st.ordered and not st.parallel and len(st.shape) == 1:
      ref_map_idx = idx_st
      break
  if ref_map_idx is None:
    return False
  ref_map = s.body[ref_map_idx]
  assert isinstance(ref_map, ir.IndexMap)
  reg_idx: int | None = None
  for ridx, rst in enumerate(ref_map.body):
    if isinstance(rst, ir.IndexTile) and rst.level == "register":
      reg_idx = ridx
      break
  if reg_idx is None or reg_idx < 2:
    return False
  off_st, wid_st = ref_map.body[0], ref_map.body[1]
  if not (isinstance(off_st, Assign) and isinstance(wid_st, Assign)):
    return False
  ref_offset_v = off_st.var
  ref_width_v = wid_st.var

  # Hoist constant-size zero=False scratch allocs (scores, row_summary) to chunk level
  owned_uids = {v.uid for v in s.scope.owned}
  hoisted_allocs: list[Alloc] = []
  hoisted_uids: set[int] = set()
  for st in s.body:
    if isinstance(st, Alloc) and st.var.uid in owned_uids and not st.zero and isinstance(st.count, Const):
      hoisted_allocs.append(st)
      hoisted_uids.add(st.var.uid)

  shape = tuple(lp.tmp(d, "tn") for d in s.shape)
  tile_sizes = tuple(None if b is None else lp.tmp(b, "tile") for b in s.tile_shape)
  tiled_axes = [k for k, b in enumerate(tile_sizes) if b is not None]
  if not tiled_axes:
    return False

  def _emit_tile_count(dim: Expr, b: Expr) -> Expr:
    if isinstance(b, Const) and not isinstance(b.value, bool):
      if b.value == 1:
        return dim
      if b.value > 1:
        return lp.tmp(idiv(isub(iadd(dim, b), ONE), b), "ntiles")
    if isinstance(b, Var) and isinstance(dim, Var) and b.uid == dim.uid:
      return lp.tmp(ops.select(cmp("gt", dim, ZERO), ONE, ZERO), "ntiles")
    return lp.tmp(ops.select(cmp("gt", b, ZERO), idiv(isub(iadd(dim, b), ONE), b), ZERO), "ntiles")

  ntiles = tuple(_emit_tile_count(shape[k], tile_sizes[k]) for k in tiled_axes)  # type: ignore[arg-type]

  b_origins = s.origin[:-1]
  base_v = s.origin[-1]
  height_v = s.extent[-1]
  b_stage_map = {a.uid: b for a, b in zip(plan.batch_index, b_origins)}

  def emit_hoisted_setup(chunk_lp: Loops) -> tuple[Var | None, Var | None, Var | None, list[Var]]:
    chunk_vars: list[Var] = []
    for al in hoisted_allocs:
      chunk_lp.emit(Alloc(al.var, al.count, zero=False))
      chunk_lp.owner.owned.append(al.var)
      chunk_vars.append(al.var)
    q_n2: Var | None = None
    k_n2: Var | None = None
    b_msk: Var | None = None
    if is_sqdist:
      q_n2 = Var("pw_qn2", BufType(elt))
      k_n2 = Var("pw_kn2", BufType(elt))
      b_msk = Var("pw_bmsk", BufType(Bool))
      chunk_lp.emit(Alloc(q_n2, Const(bm, I), zero=False))
      chunk_lp.emit(Alloc(k_n2, Const(bn, I), zero=False))
      chunk_lp.emit(Alloc(b_msk, Const(bn, I), zero=False))
      chunk_lp.owner.owned.extend((q_n2, k_n2, b_msk))
      chunk_vars.extend((q_n2, k_n2, b_msk))
    return q_n2, k_n2, b_msk, chunk_vars

  def emit_tile_body(
    inner: Loops,
    tile_indices: tuple[Expr, ...],
    q_n2: Var | None,
    k_n2: Var | None,
    b_msk: Var | None,
  ) -> None:
    ti_iter = iter(tile_indices)
    for o, e, dim, b in zip(s.origin, s.extent, shape, tile_sizes):
      if b is None:
        inner.emit(Assign(o, ZERO))
        inner.emit(Assign(e, dim))
      else:
        t_idx = next(ti_iter)
        if isinstance(b, Const) and b.value == 1:
          inner.emit(Assign(o, t_idx))
          inner.emit(Assign(e, ONE))
        else:
          orig = inner.tmp(imul(t_idx, b), "t0")
          inner.emit(Assign(o, orig))
          inner.emit(Assign(e, imin(b, isub(dim, orig))))

    tile_scope = Scope("loop", inner.owner)
    tile_scope.owned = [v for v in s.scope.owned if v.uid not in hoisted_uids]

    q_h_e: Expr = q_off
    k_h_e: Expr = k_off
    for bv, qs, ks in zip(b_origins, q_bs, k_bs):
      if not (isinstance(qs, Const) and qs.value == 0):
        q_h_e = iadd(q_h_e, imul(bv, qs))
      if not (isinstance(ks, Const) and ks.value == 0):
        k_h_e = iadd(k_h_e, imul(bv, ks))
    q_h_v = inner.tmp(q_h_e, "pwq_h")
    k_h_v = inner.tmp(k_h_e, "pwk_h")
    q_tile_off = inner.tmp(iadd(q_h_v, base_v if q_ta else imul(base_v, q_ld)), "pwq_toff")

    # Emit statements before ref_map (checks, seeded init), skipping hoisted allocs
    pre_stmts = [st for st in s.body[:ref_map_idx] if not (isinstance(st, Alloc) and st.var.uid in hoisted_uids)]
    inner.block.extend(lower_block(pre_stmts, defs, tile_scope))

    if is_sqdist:
      assert q_n2 is not None
      _emit_cpu_norm2_strip(inner.block, q_n2, q_buf, q_h_v, base_v, height_v, q_ld, q_ta, k_dim, elt, "pwq")

    # Lower ordered ref_map replacing the inner register IndexTile with tiled GEMM + sqdist fixup
    ref_blocks = inner.tmp(ref_map.shape[0], "pw_nblk")
    ref_tile_v = ref_map.index[0]
    ref_loop_blk: list = []
    rl = inner.sub(ref_loop_blk, tile_scope)
    rl.block.extend(lower_block(list(ref_map.body[:reg_idx]), defs, tile_scope))
    k_tile_off = rl.tmp(iadd(k_h_v, imul(ref_offset_v, k_ld) if k_tb else ref_offset_v), "pwk_toff")
    rl.tmp(
      RtCall(
        gemm_op,
        (
          dbl,
          scores,
          ZERO,
          Const(bn, I),
          ZERO,
          q_buf,
          q_tile_off,
          q_ld,
          Const(q_ta, I),
          k_buf,
          k_tile_off,
          k_ld,
          Const(k_tb, I),
          height_v,
          ref_width_v,
          k_dim,
        ),
        I,
      ),
      "pwblas",
    )
    if is_sqdist:
      assert q_n2 is not None and k_n2 is not None and b_msk is not None
      _emit_cpu_norm2_strip(rl.block, k_n2, k_buf, k_h_v, ref_offset_v, ref_width_v, k_ld, 1 - k_tb, k_dim, elt, "pwk")
      rf_r = Var("pwrf", I)
      rf_body: list = []
      _emit_cpu_sqdist_row_fixup(
        rf_body,
        elt,
        scores,
        imul(rf_r, Const(bn, I)),
        ref_width_v,
        Load(q_n2, rf_r),
        k_n2,
        ZERO,
        b_msk,
        q_buf,
        q_h_v,
        iadd(base_v, rf_r),
        q_ld,
        q_ta,
        k_buf,
        k_h_v,
        ref_offset_v,
        k_ld,
        k_tb,
        k_dim,
        "pw",
      )
      rl.emit(ForRange(rf_r, ZERO, height_v, ONE, rf_body, Scope("loop")))
    if post_st is not None:
      sp_r = Var("pwsp_r", I)
      sp_j = Var("pwsp_j", I)
      sp_pos = iadd(imul(sp_r, Const(bn, I)), sp_j)
      sp_j_blk: list = []
      sp_val = _inline_stage_expr(
        post_st, (Load(scores, sp_pos), iadd(base_v, sp_r), iadd(ref_offset_v, sp_j)), sp_j_blk, b_stage_map
      )
      sp_j_blk.append(Store(scores, sp_pos, sp_val))
      rl.emit(
        ForRange(
          sp_r,
          ZERO,
          height_v,
          ONE,
          [ForRange(sp_j, ZERO, ref_width_v, ONE, sp_j_blk, Scope("loop"), simd=True)],
          Scope("loop"),
        )
      )
    rl.block.extend(lower_block(list(ref_map.body[reg_idx + 1 :]), defs, tile_scope))
    inner.emit(ForRange(ref_tile_v, ZERO, ref_blocks, ONE, ref_loop_blk, Scope("loop")))

    # Emit statements after ref_map (final output writes)
    post_stmts = [st for st in s.body[ref_map_idx + 1 :] if not (isinstance(st, Alloc) and st.var.uid in hoisted_uids)]
    inner.block.extend(lower_block(post_stmts, defs, tile_scope))
    inner.emit(ir.ReleaseScope(tile_scope))

  if not _is_parallel(s):
    q_n2, k_n2, b_msk, chunk_vars = emit_hoisted_setup(lp)
    t_vars = tuple(Var("t", I) for _ in tiled_axes)
    inner_blk: list = []
    emit_tile_body(lp.sub(inner_blk, owner), t_vars, q_n2, k_n2, b_msk)
    lp.nest(ntiles, t_vars, inner_blk, Scope("loop"))
    for v in chunk_vars:
      lp.emit(ir.Release(v))
    return True

  total_tiles = lp.tmp(iprod(ntiles), "total_tiles")

  def chunk_body(inner: Loops, _chunk, start: Expr, stop: Expr) -> None:
    q_n2, k_n2, b_msk, _chunk_vars = emit_hoisted_setup(inner)
    flat = Var("tile", I)
    one_blk: list = []
    one_lp = inner.sub(one_blk, inner.owner)
    t_coords = (flat,) if len(ntiles) == 1 else one_lp.unravel(flat, ntiles)
    emit_tile_body(one_lp, t_coords, q_n2, k_n2, b_msk)
    inner.emit(ForRange(flat, start, stop, ONE, one_blk, Scope("loop")))

  work_blk: list = []
  lp.sub(work_blk, owner).parallel(
    total_tiles,
    chunk_body,
    loc=s.loc,
    heavy=True,
    single_thread_blas=use_blas,
  )
  lp.emit(If(cmp("gt", total_tiles, 0), work_blk, []))
  return True


def lower_tile(lp: Loops, s: ir.IndexTile, defs: dict[int, Expr], owner: Scope, target=None) -> None:
  """Lower an N-dimensional :class:`~parakeet.syntax.ir.IndexTile` at any level
  (``"cache"``, ``"shared"``, or ``"register"``)."""
  if (target is None or not target.is_gpu) and (
    _lower_cpu_blas_monoid_lse(lp, s, defs, owner)
    or _lower_cpu_blas_cce_bwd(lp, s, owner)
    or _lower_cpu_blas_flash_monoid(lp, s, defs, owner)
    or _lower_cpu_tiled_flash_bwd(lp, s, owner)
    or _lower_cpu_tiled_pairwise_gemm(lp, s, defs, owner)
  ):
    return
  if s.level == "register" and jam_register_tile(lp, s, defs, owner, target):
    return

  shape = tuple(lp.tmp(d, "tn") for d in s.shape)
  tile_sizes = tuple(None if b is None else lp.tmp(b, "tile") for b in s.tile_shape)
  tiled_axes = [k for k, b in enumerate(tile_sizes) if b is not None]

  def emit_tile_body(inner: Loops, tile_indices: tuple[Expr, ...], tile_owner: Scope) -> None:
    ti_iter = iter(tile_indices)
    for o, e, dim, b in zip(s.origin, s.extent, shape, tile_sizes):
      if b is None:
        inner.emit(Assign(o, ZERO))
        inner.emit(Assign(e, dim))
      else:
        t_idx = next(ti_iter)
        if isinstance(b, Const) and b.value == 1:
          inner.emit(Assign(o, t_idx))
          inner.emit(Assign(e, ONE))
        else:
          orig = inner.tmp(imul(t_idx, b), "t0")
          inner.emit(Assign(o, orig))
          inner.emit(Assign(e, imin(b, isub(dim, orig))))
    for st in s.stages:
      emit_tile_stage(inner, st, defs, tile_owner, target)
    inner.block.extend(lower_block(list(s.body), defs, s.scope, target))
    for st in s.stages:
      inner.emit(ir.Release(st.buf))
    inner.emit(ir.ReleaseScope(s.scope))

  if not tiled_axes:
    emit_tile_body(lp, (), owner)
    return

  def _emit_tile_count(dim: Expr, b: Expr) -> Expr:
    if isinstance(b, Const) and not isinstance(b.value, bool):
      if b.value == 1:
        return dim
      if b.value > 1:
        return lp.tmp(idiv(isub(iadd(dim, b), ONE), b), "ntiles")
    if isinstance(b, Var) and isinstance(dim, Var) and b.uid == dim.uid:
      return lp.tmp(ops.select(cmp("gt", dim, ZERO), ONE, ZERO), "ntiles")
    return lp.tmp(ops.select(cmp("gt", b, ZERO), idiv(isub(iadd(dim, b), ONE), b), ZERO), "ntiles")

  ntiles = tuple(_emit_tile_count(shape[k], tile_sizes[k]) for k in tiled_axes)  # type: ignore[arg-type]

  if not _is_parallel(s):
    # Sequential N-D loop nest over tiles
    t_vars = tuple(Var("t", I) for _ in tiled_axes)
    inner_blk: list = []
    emit_tile_body(lp.sub(inner_blk, owner), t_vars, owner)
    lp.nest(ntiles, t_vars, inner_blk, Scope("loop"))
    return

  total_tiles = lp.tmp(iprod(ntiles), "total_tiles")
  heavy = depth(s.body) > 0
  extent_bounds: dict[int, Expr] = {}
  for d, b, e in zip(shape, tile_sizes, s.extent):
    if b is None:
      extent_bounds[e.uid] = d
    elif isinstance(b, Const) and b.value == 1:
      extent_bounds[e.uid] = ONE
    else:
      extent_bounds[e.uid] = imin(b, d)
  if heavy:
    w_tile, u_tile = _work_info(defs, s.body, s.origin, extent_bounds)
    est = lp.tmp(w_tile, "work") if u_tile else None
  else:
    est = None

  def chunk_body(inner: Loops, _chunk, start: Expr, stop: Expr) -> None:
    flat = Var("tile", I)
    one_blk: list = []
    one_lp = inner.sub(one_blk, inner.owner)
    t_coords = (flat,) if len(ntiles) == 1 else one_lp.unravel(flat, ntiles)
    emit_tile_body(one_lp, t_coords, inner.owner)
    inner.emit(ForRange(flat, start, stop, ONE, one_blk, Scope("loop")))

  work_blk: list = []
  lp.sub(work_blk, owner).parallel(
    total_tiles,
    chunk_body,
    loc=s.loc,
    work=est,
    heavy=heavy,
    shared_tile=s.shared_tile,
    monoidal_tile=s.monoidal_tile,
  )
  lp.emit(If(cmp("gt", total_tiles, 0), work_blk, []))


PRIVATIZE_MAX = 65536  # legacy export: small-dest threshold per single update
_OUTLINE_MIN_BUFFERS = 16
PRIVATIZE_MIN_WORK = 4096  # minimum scatter iterations before parallelizing
PRIVATIZE_MAX_BYTES = 24 * 1024 * 1024  # total L2/L3-friendly scratch budget across private thread copies
PRIVATIZE_MIN_OPS_PER_BIN = 4  # require total >= nchunks * dsize * MIN_OPS_PER_BIN to amortize zero+merge


def lower_scatter(lp: Loops, s: ir.IndexScatter, target=None) -> None:
  """Lower an :class:`~parakeet.syntax.ir.IndexScatter` (``ReduceByIndex``).

  Supports both primitive hardware-accelerated ops (``add``, ``min``, ``max``,
  ``mul``, bitwise ops) and arbitrary user-defined :class:`~parakeet.syntax.ir.Fold`
  combiners (``op="fold"``). Associativity and commutativity come from general IR
  analysis (:func:`~parakeet.transforms.algebraic_properties.analyze_combiner_ir`).

  On CUDA targets, associative & commutative scatters lower directly to a single
  parallel loop using hardware atomics or lock-free ``atomicCAS`` loops (including
  custom scalar ``Fold`` combiners) with zero scratch memory. On CPU targets,
  associative & commutative scatters with a proven identity lower to
  thread-privatized parallel merge. Non-associative, non-commutative, or
  order-dependent ``assign`` updates execute deterministically in index order."""
  shape = tuple(lp.tmp(d, "sn") for d in s.shape)
  total = lp.tmp(iprod(shape), "total")

  def _scatter_priv_identities() -> list[Expr | None]:
    out_ids: list[Expr | None] = []
    idx = 0
    while idx < len(s.updates):
      u = s.updates[idx]
      if u.op == "assign":
        out_ids.append(None)
        idx += 1
      elif u.op == "fold":
        if u.fold is None:
          out_ids.append(None)
          idx += 1
        else:
          out_ids.append(u.fold.init)
          for c in u.fold.carries:
            out_ids.append(c.init)
          idx += 1 + len(u.fold.carries)
      else:
        out_ids.append(identity(u.op, u.buf.type.elt))
        idx += 1
    return out_ids

  priv_ids = _scatter_priv_identities()

  # Deduplicate private destination slots when multiple associative/commutative
  # updates accumulate into the same destination buffer (e.g. fused multi-target
  # edge source/target scatters). Coupled fold+fold_carry groups keep distinct slots.
  slot_of_upd: list[int] = []
  unique_slot_indices: list[int] = []
  buf_to_slot: dict[int, int] = {}
  u_i = 0
  while u_i < len(s.updates):
    u = s.updates[u_i]
    if u.op == "fold" and u.fold is not None and u.fold.carries:
      n_grp = 1 + len(u.fold.carries)
      for k_g in range(n_grp):
        slot_of_upd.append(len(unique_slot_indices))
        unique_slot_indices.append(u_i + k_g)
      u_i += n_grp
      continue
    si = buf_to_slot.get(u.buf.uid)
    if si is None:
      si = len(unique_slot_indices)
      buf_to_slot[u.buf.uid] = si
      unique_slot_indices.append(u_i)
    slot_of_upd.append(si)
    u_i += 1
  unique_dests = [s.updates[ri].buf for ri in unique_slot_indices]
  unique_priv_ids = [priv_ids[ri] for ri in unique_slot_indices]
  unique_updates = [s.updates[ri] for ri in unique_slot_indices]
  has_custom_targets = any(u.target is not None for u in s.updates)

  def iteration(cl, slot_dests, base=ZERO, atomic=False, aos_buf: Var | None = None):
    body = cl.block(s.body)
    shared_pos = cl.expr(s.target) if any(u.target is None for u in s.updates) else None
    shared_pos_eff = None if shared_pos is None else (shared_pos if base is ZERO else iadd(base, shared_pos))
    aos_stride = Const(len(s.updates), I) if aos_buf is not None else None
    aos_row: Var | None = None
    if aos_buf is not None:
      assert aos_stride is not None and shared_pos_eff is not None
      aos_row = Var("sc_row", I)
    stores = []
    if aos_row is not None:
      assert aos_stride is not None and shared_pos_eff is not None
      stores.append(Assign(aos_row, imul(shared_pos_eff, aos_stride)))

    def _slot_buf_pos(upd_idx: int) -> tuple[Var, Expr]:
      if aos_buf is not None:
        assert aos_row is not None
        return aos_buf, (aos_row if upd_idx == 0 else iadd(aos_row, Const(upd_idx, I)))
      upd = s.updates[upd_idx]
      if upd.target is None:
        assert shared_pos_eff is not None
        upos = shared_pos_eff
      else:
        raw_t = cl.expr(upd.target)
        upos = raw_t if base is ZERO else iadd(base, raw_t)
      return slot_dests[slot_of_upd[upd_idx]], upos

    idx = 0
    while idx < len(s.updates):
      u = s.updates[idx]
      dst, spos = _slot_buf_pos(idx)
      elt = dst.type.elt
      if u.op == "fold":
        assert u.fold is not None
        n_carries = len(u.fold.carries)
        if n_carries == 0:
          val = cast(cl.expr(u.value), elt)
          if atomic:
            stores.append(Store(dst, spos, val, atomic="fold", atomic_fold=cl.fold(u.fold)))
          else:
            fold_used = {
              x.uid
              for ex in (
                u.fold.combined,
                *(e for st_f in ir.walk_stmts(u.fold.combine) for e in ir.stmt_exprs(st_f)),
              )
              for x in ir.walk_expr(ex)
              if isinstance(x, Var)
            }
            ccl_map: dict[int, Expr] = {}
            if u.fold.a.uid in fold_used:
              cur_v = Var("sc_cur", elt)
              stores.append(Assign(cur_v, Load(dst, spos)))
              ccl_map[u.fold.a.uid] = cur_v
            rhs_v = Var("sc_rhs", elt)
            stores.append(Assign(rhs_v, val))
            ccl_map[u.fold.b.uid] = rhs_v
            ccl = Cloner(ccl_map)
            stores.extend(ccl.block(u.fold.combine))
            stores.append(Store(dst, spos, cast(ccl.expr(u.fold.combined), elt)))
        else:
          assert not atomic
          grp_u = s.updates[idx : idx + 1 + n_carries]
          grp_slots = [_slot_buf_pos(idx + k) for k in range(1 + n_carries)]
          cur_vars: list[Var] = []
          rhs_vars: list[Var] = []
          for k, (uk, (dk, pk)) in enumerate(zip(grp_u, grp_slots, strict=True)):
            kelt = dk.type.elt
            cv = Var(f"sc_cur_{k}", kelt)
            rv = Var(f"sc_rhs_{k}", kelt)
            stores.append(Assign(cv, Load(dk, pk)))
            stores.append(Assign(rv, cast(cl.expr(uk.value), kelt)))
            cur_vars.append(cv)
            rhs_vars.append(rv)
          ccl_map: dict[int, Expr] = {u.fold.a.uid: cur_vars[0], u.fold.b.uid: rhs_vars[0]}
          for k, ck in enumerate(u.fold.carries):
            ccl_map[ck.a.uid] = cur_vars[k + 1]
            ccl_map[ck.b.uid] = rhs_vars[k + 1]
          ccl = Cloner(ccl_map)
          stores.extend(ccl.block(u.fold.combine))
          comb_exprs = [u.fold.combined, *(ck.combined for ck in u.fold.carries)]
          nxt_vars: list[Var] = []
          for k, (ce, (dk, _pk)) in enumerate(zip(comb_exprs, grp_slots, strict=True)):
            nv = Var(f"sc_nxt_{k}", dk.type.elt)
            stores.append(Assign(nv, cast(ccl.expr(ce), dk.type.elt)))
            nxt_vars.append(nv)
          for (dk, pk), nv in zip(grp_slots, nxt_vars, strict=True):
            stores.append(Store(dk, pk, nv))
        idx += 1 + n_carries
        continue
      val = cast(cl.expr(u.value), elt)
      if atomic:
        stores.append(Store(dst, spos, val, atomic=u.op))
      elif u.op == "assign":
        stores.append(Store(dst, spos, val))
      else:
        val = ops.prim(u.op, (Load(dst, spos), val), elt)
        stores.append(Store(dst, spos, val))
      idx += 1
    body.extend(stores if s.where is None else [If(cl.expr(s.where), stores, [])])
    body.append(ir.ReleaseScope(cl.scope(s.scope)))
    return body

  def _atomic_supported(u: ir.ScatterUpdate) -> bool:
    if not (u.associative and u.commutative) or u.op == "assign":
      return False
    ename = u.buf.type.elt.name
    if u.op in ("add", "min", "max", "mul"):
      return ename in CUDA_ATOMIC_ADD_TYPES
    if u.op in ("and", "or", "xor", "bitand", "bitor", "bitxor"):
      return ename in ("int32", "uint32", "int64", "uint64")
    if u.op == "fold" and u.fold is not None and not u.fold.carries:
      if ename not in ("float32", "float64", "int32", "uint32", "int64", "uint64"):
        return False
      from .tiling import analyze_fold_monoid

      info = analyze_fold_monoid(u.fold)
      return info.associative and info.commutative
    return False

  if (
    target is not None
    and target.kind == "cuda"
    and _is_parallel(s)
    and bool(s.updates)
    and all(_atomic_supported(u) for u in s.updates)
  ):
    cl = Cloner()
    indices = tuple(cl.var(v) for v in s.index)
    body = iteration(cl, unique_dests, atomic=True)
    heavy = depth(s.body) > 0
    if heavy:
      w_sc, u_sc = _work_info(lp.defs, s.body, s.index)
      est = lp.tmp(w_sc, "work") if u_sc else None
    else:
      est = None

    block_scatter_plan: ir.BlockScatterPlan | None = None
    _bs_disallowed = (Alloc, ParLoop, ir.CallSub, ir.While, *ir.OPERATORS)
    dest_uids = {u.buf.uid for u in s.updates}

    def _bs_resolve_ident(u: ir.ScatterUpdate, pid: Expr | None) -> Expr | None:
      if u.op == "fold":
        if u.fold is None or u.fold.carries:
          return None
        from .tiling import analyze_fold_monoid

        info = analyze_fold_monoid(u.fold)
        if not (info.associative and info.commutative):
          return None
        elt = u.buf.type.elt
        if info.has_safe_identity and info.primitive_op is not None:
          return identity(info.primitive_op, elt)
        if info.laws and len(info.laws) == 1 and info.laws[0].identity is not None and len(info.laws[0].identity) == 1:
          id_val = info.laws[0].identity[0]
          if isinstance(id_val, (bool, int, float)):
            return Const(id_val, elt)
        return None
      return pid

    def _bs_has_self_read() -> bool:
      exprs: list[Expr] = [
        s.target,
        *(u.value for u in s.updates),
        *(u.target for u in s.updates if u.target is not None),
      ]
      if s.where is not None:
        exprs.append(s.where)
      for st in ir.walk_stmts(s.body):
        exprs.extend(ir.stmt_exprs(st))
      for u in s.updates:
        if u.fold is not None:
          for st in ir.walk_stmts(u.fold.combine):
            exprs.extend(ir.stmt_exprs(st))
      return any(isinstance(e, Load) and e.buf.uid in dest_uids for root in exprs for e in ir.walk_expr(root))

    def _bs_stmts_ok() -> bool:
      if s.scope.owned:
        return False
      blks = [s.body, *(u.fold.combine for u in s.updates if u.fold is not None)]
      for blk in blks:
        for st in ir.walk_stmts(blk):
          if isinstance(st, _bs_disallowed):
            return False
          if isinstance(st, Assign) and isinstance(st.var.type, BufType):
            return False
      return True

    bs_resolved_ids = [_bs_resolve_ident(u, pid) for u, pid in zip(s.updates, priv_ids, strict=True)]
    if all(rid is not None for rid in bs_resolved_ids) and _bs_stmts_ok() and not _bs_has_self_read():
      bs_smem_bytes = 0
      bs_max_bins = 0
      if isinstance(s.dest_size, Const):
        dval = int(s.dest_size.value)
        if dval > 0:
          needed = sum(((dval * u.buf.type.elt.itemsize + 7) // 8) * 8 for u in unique_updates)
          if needed <= 16384:
            bs_smem_bytes = needed
            bs_max_bins = dval
      else:
        slot_bytes = sum(u.buf.type.elt.itemsize for u in unique_updates)
        if slot_bytes > 0:
          mb = (12288 - 8 * len(unique_updates)) // slot_bytes
          if mb >= 1:
            bs_smem_bytes = 12288
            bs_max_bins = mb
      if bs_max_bins >= 1 and bs_smem_bytes > 0:
        bs_dsize = lp.tmp(s.dest_size, "bs_dsize")
        bs_use_smem = lp.tmp(
          ops.prim(
            "and",
            (
              ops.prim(
                "and",
                (cmp("gt", bs_dsize, ZERO), cmp("le", bs_dsize, Const(bs_max_bins, I))),
                Bool,
              ),
              cmp("ge", total, imul(bs_dsize, Const(4, I))),
            ),
            Bool,
          ),
          "bs_use_smem",
        )
        bs_step = lp.tmp(imax(Const(1024, I), imul(bs_dsize, Const(2, I))), "bs_step")
        bs_sblk = lp.tmp(imin(Const(256, I), imax(ONE, idiv(iadd(total, isub(bs_step, ONE)), bs_step))), "bs_sblk")
        bs_gblk = lp.tmp(
          imin(Const(4096, I), imax(ONE, idiv(iadd(total, Const(255, I)), Const(256, I)))),
          "bs_gblk",
        )
        bs_nblocks = lp.tmp(
          ops.prim(
            "select",
            (cmp("gt", total, ZERO), ops.prim("select", (bs_use_smem, bs_sblk, bs_gblk), I), ZERO),
            I,
          ),
          "bs_nblk",
        )
        bcl = Cloner()
        bs_indices = tuple(bcl.var(v) for v in s.index)
        bs_body = bcl.block(s.body)
        bs_where = None if s.where is None else bcl.expr(s.where)
        bs_target = bcl.expr(s.target)
        bs_updates = tuple(
          ir.ScatterUpdate(
            buf=u.buf,
            value=bcl.expr(u.value),
            op=u.op,
            fold=None if u.fold is None else bcl.fold(u.fold),
            associative=u.associative,
            commutative=u.commutative,
            target=None if u.target is None else bcl.expr(u.target),
          )
          for u in s.updates
        )
        bs_idents = tuple(
          bcl.expr(cast(rid, u.buf.type.elt))
          for u, rid in zip(s.updates, bs_resolved_ids, strict=True)
          if rid is not None
        )
        block_scatter_plan = ir.BlockScatterPlan(
          shape=shape,
          total=total,
          nblocks=bs_nblocks,
          index=bs_indices,
          body=bs_body,
          where=bs_where,
          target=bs_target,
          dest_size=bs_dsize,
          updates=bs_updates,
          identities=bs_idents,
          smem_bytes=bs_smem_bytes,
          max_bins=bs_max_bins,
          threads=256,
        )

    lp.parallel(
      total,
      lambda sub, ch, a, b: sub.chunk(shape, indices, a, b, body, cl.scope(s.scope), simd=False),
      loc=s.loc,
      work=est,
      heavy=heavy,
      block_scatter=block_scatter_plan,
    )
    return

  seq = []
  cl = Cloner()
  indices = tuple(cl.var(v) for v in s.index)
  lp.sub(seq).nest(shape, indices, iteration(cl, unique_dests), cl.scope(s.scope), simd=False)
  if not _is_parallel(s) or any(
    (not (u.associative and u.commutative)) or pid is None for u, pid in zip(s.updates, priv_ids, strict=True)
  ):
    lp.block.extend(seq)
    return

  dsize = lp.tmp(s.dest_size, "dsize")
  if target is not None and target.is_gpu:
    # GPU targets (e.g. Metal, or CUDA non-atomic scatters) require device-eligible
    # single-loop ParLoops: zero-initialized SoA buffers + j-outer combine_chunk so each
    # GPU thread owns one destination bin without host fallback.
    can_priv = ops.land(
      cmp("ge", total, Const(PRIVATIZE_MIN_WORK, I)),
      ops.land(cmp("gt", dsize, ZERO), cmp("le", dsize, Const(PRIVATIZE_MAX // len(unique_dests), I))),
    )
    par = []
    sub = lp.sub(par)
    nchunks = sub.tmp(RtCall("num_chunks", (total, Const(True, Bool)), I), "nchunks")
    size = sub.tmp(imul(nchunks, dsize), "priv_n")
    private = [Var("priv", dst.type) for dst in unique_dests]
    for _u, buf, priv_id in zip(unique_updates, private, unique_priv_ids, strict=True):
      assert priv_id is not None
      is_zero_id = isinstance(priv_id, Const) and priv_id.value == 0 and not isinstance(priv_id.value, bool)
      sub.emit(Alloc(buf, size, zero=is_zero_id))
      lp.owner.owned.append(buf)
      if not is_zero_id:
        j = Var("j", I)
        init = Store(buf, j, cast(priv_id, buf.type.elt))
        sub.parallel(
          size, lambda inner, ch, a, b: inner.emit(ForRange(j, a, b, ONE, [init], Scope("loop"), simd=True)), loc=s.loc
        )

    def gpu_scatter_chunk(inner, chunk, start, stop):
      cl_g = Cloner()
      indices_g = tuple(cl_g.var(v) for v in s.index)
      base = inner.tmp(imul(chunk, dsize), "pbase")
      inner.chunk(shape, indices_g, start, stop, iteration(cl_g, private, base), cl_g.scope(s.scope), simd=False)

    sub.parallel(total, gpu_scatter_chunk, kind="reduce", nchunks=nchunks, loc=s.loc, heavy=depth(s.body) > 0)

    def gpu_combine_chunk(inner, chunk, start, stop):
      j, c = Var("j", I), Var("c", I)
      init_s, steps, stores = [], [], []
      idx = 0
      while idx < len(unique_updates):
        u = unique_updates[idx]
        buf = private[idx]
        if u.op == "fold":
          assert u.fold is not None
          n_carries = len(u.fold.carries)
          if n_carries == 0:
            acc = Var("acc", buf.type.elt)
            init_s.append(Assign(acc, Load(u.buf, j)))
            rhs_v = Var("sc_priv", acc.type)
            steps.append(Assign(rhs_v, Load(buf, iadd(imul(c, dsize), j))))
            ccl = Cloner({u.fold.a.uid: acc, u.fold.b.uid: rhs_v})
            steps.extend(ccl.block(u.fold.combine))
            steps.append(Assign(acc, cast(ccl.expr(u.fold.combined), acc.type)))
            stores.append(Store(u.buf, j, acc))
          else:
            grp_u = unique_updates[idx : idx + 1 + n_carries]
            grp_buf = private[idx : idx + 1 + n_carries]
            acc_vars = [Var(f"acc_{k}", pb.type.elt) for k, pb in enumerate(grp_buf)]
            rhs_vars = [Var(f"sc_priv_{k}", pb.type.elt) for k, pb in enumerate(grp_buf)]
            for uk, av in zip(grp_u, acc_vars, strict=True):
              init_s.append(Assign(av, Load(uk.buf, j)))
            for pb, rv in zip(grp_buf, rhs_vars, strict=True):
              steps.append(Assign(rv, Load(pb, iadd(imul(c, dsize), j))))
            ccl_map: dict[int, Expr] = {u.fold.a.uid: acc_vars[0], u.fold.b.uid: rhs_vars[0]}
            for k, ck in enumerate(u.fold.carries):
              ccl_map[ck.a.uid] = acc_vars[k + 1]
              ccl_map[ck.b.uid] = rhs_vars[k + 1]
            ccl = Cloner(ccl_map)
            steps.extend(ccl.block(u.fold.combine))
            comb_exprs = [u.fold.combined, *(ck.combined for ck in u.fold.carries)]
            nxt_vars: list[Var] = []
            for k, (ce, av) in enumerate(zip(comb_exprs, acc_vars, strict=True)):
              nv = Var(f"sc_mrg_{k}", av.type)
              steps.append(Assign(nv, cast(ccl.expr(ce), av.type)))
              nxt_vars.append(nv)
            for av, nv in zip(acc_vars, nxt_vars, strict=True):
              steps.append(Assign(av, nv))
            for uk, av in zip(grp_u, acc_vars, strict=True):
              stores.append(Store(uk.buf, j, av))
          idx += 1 + n_carries
          continue
        acc = Var("acc", buf.type.elt)
        init_s.append(Assign(acc, Load(u.buf, j)))
        steps.append(Assign(acc, ops.prim(u.op, (acc, Load(buf, iadd(imul(c, dsize), j))), acc.type)))
        stores.append(Store(u.buf, j, acc))
        idx += 1
      body = [*init_s, ForRange(c, ZERO, nchunks, ONE, steps, Scope("loop")), *stores]
      inner.emit(ForRange(j, start, stop, ONE, body, Scope("loop"), simd=True))

    sub.parallel(dsize, gpu_combine_chunk, kind="map", loc=s.loc)
    par.extend(ir.Release(buf) for buf in private)
    lp.emit(If(can_priv, par, seq))
    return

  row_bytes = max(sum(dst.type.elt.itemsize for dst in unique_dests), 1)
  max_elems_budget = max(PRIVATIZE_MAX_BYTES // row_bytes, 1)
  # Cap parallel private copies by both memory budget (PRIVATIZE_MAX_BYTES) and
  # amortization ratio (total >= nchunks * dsize) so large-dest scatters parallelize
  # across as many cores as fit in cache without over-allocating on sparse scatters.
  raw_chunks = lp.tmp(RtCall("num_chunks", (total, Const(True, Bool)), I), "raw_chunks")
  safe_dsize = lp.tmp(imax(dsize, ONE), "safe_dsize")
  mem_cap = lp.tmp(idiv(Const(max_elems_budget, I), safe_dsize), "mem_cap")
  work_cap = lp.tmp(idiv(total, imul(safe_dsize, Const(PRIVATIZE_MIN_OPS_PER_BIN, I))), "work_cap")
  nchunks = lp.tmp(imin(raw_chunks, imin(mem_cap, work_cap)), "nchunks")
  can_priv = ops.land(
    cmp("ge", total, Const(PRIVATIZE_MIN_WORK, I)),
    ops.land(cmp("gt", dsize, ZERO), cmp("ge", nchunks, Const(2, I))),
  )
  par = []
  sub = lp.sub(par)
  # When scattering multiple distinct channels of the same dtype to the same target index,
  # pack per-thread private copies in interleaved AoS layout ``priv[(chunk * dsize + pos) * K + k]``
  # so all K channel updates at ``pos`` touch a single cache line instead of K independent misses.
  n_upd = len(unique_dests)
  use_aos = (
    not has_custom_targets
    and len(unique_dests) == len(s.updates)
    and n_upd >= 2
    and all(dst.type.elt == unique_dests[0].type.elt for dst in unique_dests)
    and n_upd * unique_dests[0].type.elt.itemsize <= 128
  )
  aos_buf: Var | None = None
  if use_aos:
    k_const = Const(n_upd, I)
    aos_size = sub.tmp(imul(imul(nchunks, dsize), k_const), "priv_n")
    aos_buf = Var("priv_aos", unique_dests[0].type)
    sub.emit(Alloc(aos_buf, aos_size, zero=False))
    lp.owner.owned.append(aos_buf)
    private = [aos_buf]
  else:
    size = sub.tmp(imul(nchunks, dsize), "priv_n")
    private = [Var("priv", dst.type) for dst in unique_dests]
    for buf in private:
      # Parallel first-touch initialization happens inside each worker's scatter_chunk,
      # keeping pages NUMA-local, L2-warm, and avoiding a single-threaded memset bottleneck.
      sub.emit(Alloc(buf, size, zero=False))
      lp.owner.owned.append(buf)

  cpu_sc_row_chunk = (
    len(shape) == 2
    and isinstance(shape[1], Const)
    and not isinstance(shape[1].value, bool)
    and 1 <= int(shape[1].value) <= 16
  )

  def scatter_chunk(inner, chunk, start, stop):
    cl_c = Cloner()
    indices_c = tuple(cl_c.var(v) for v in s.index)
    base = inner.tmp(imul(chunk, dsize), "pbase")
    if aos_buf is not None:
      k_c = Const(n_upd, I)

      def _same_const(a: Expr | None, b: Expr | None) -> bool:
        if not (isinstance(a, Const) and isinstance(b, Const) and type(a.value) is type(b.value)):
          return False
        if isinstance(a.value, float):
          import math

          return (
            not (math.isnan(a.value) or math.isnan(b.value))
            and a.value == b.value
            and math.copysign(1.0, a.value) == math.copysign(1.0, b.value)
          )
        return a.value == b.value

      same_const_id = all(_same_const(pid, unique_priv_ids[0]) for pid in unique_priv_ids)
      if same_const_id:
        assert unique_priv_ids[0] is not None
        a_lo = inner.tmp(imul(base, k_c), "alo")
        a_hi = inner.tmp(iadd(a_lo, imul(dsize, k_c)), "ahi")
        j_init = Var("j_init", I)
        inner.emit(
          ForRange(
            j_init,
            a_lo,
            a_hi,
            ONE,
            [Store(aos_buf, j_init, cast(unique_priv_ids[0], aos_buf.type.elt))],
            Scope("loop"),
            simd=True,
          )
        )
      else:
        end = inner.tmp(iadd(base, dsize), "pend")
        j_init = Var("j_init", I)
        row_i = Var("row_i", I)
        init_stmts: list = [Assign(row_i, imul(j_init, k_c))]
        for k_i, pid in enumerate(unique_priv_ids):
          assert pid is not None
          slot = row_i if k_i == 0 else iadd(row_i, Const(k_i, I))
          init_stmts.append(Store(aos_buf, slot, cast(pid, aos_buf.type.elt)))
        inner.emit(ForRange(j_init, base, end, ONE, init_stmts, Scope("loop"), simd=True))
      sc_body = iteration(cl_c, unique_dests, base, aos_buf=aos_buf)
    else:
      end = inner.tmp(iadd(base, dsize), "pend")
      for buf, priv_id in zip(private, unique_priv_ids, strict=True):
        assert priv_id is not None
        j_init = Var("j_init", I)
        inner.emit(
          ForRange(
            j_init,
            base,
            end,
            ONE,
            [Store(buf, j_init, cast(priv_id, buf.type.elt))],
            Scope("loop"),
            simd=True,
          )
        )
      sc_body = iteration(cl_c, private, base)
    if cpu_sc_row_chunk:
      inner.emit(
        ForRange(
          indices_c[0],
          start,
          stop,
          ONE,
          [ForRange(indices_c[1], ZERO, shape[1], ONE, sc_body, cl_c.scope(s.scope), simd=False)],
          Scope("loop"),
          simd=False,
        )
      )
    else:
      inner.chunk(shape, indices_c, start, stop, sc_body, cl_c.scope(s.scope), simd=False, cpu_fast=True)

  sub.parallel(
    shape[0] if cpu_sc_row_chunk else total,
    scatter_chunk,
    kind="reduce",
    nchunks=nchunks,
    loc=s.loc,
    heavy=depth(s.body) > 0,
  )

  def combine_chunk(inner, chunk, start, stop):
    j, c = Var("j", I), Var("c", I)
    c_base = Var("c_base", I)
    k_c = Const(n_upd, I)

    def _priv_load(slot_idx: int, row_off: Expr) -> Expr:
      if aos_buf is not None:
        return Load(aos_buf, row_off if slot_idx == 0 else iadd(row_off, Const(slot_idx, I)))
      return Load(private[slot_idx], iadd(c_base, j))

    # Stream one contiguous private chunk at a time (c outer, j inner) so each worker
    # sweeps linear cache lines and vectorizes across j without TLB thrashing.
    j_body: list = []
    row_off: Expr = ZERO
    if aos_buf is not None:
      row_v = Var("m_row", I)
      j_body.append(Assign(row_v, imul(iadd(c_base, j), k_c)))
      row_off = row_v
    idx = 0
    while idx < len(unique_updates):
      u = unique_updates[idx]
      elt = u.buf.type.elt
      if u.op == "fold":
        assert u.fold is not None
        n_carries = len(u.fold.carries)
        if n_carries == 0:
          acc = Var("acc", elt)
          rhs_v = Var("sc_priv", elt)
          j_body.append(Assign(acc, Load(u.buf, j)))
          j_body.append(Assign(rhs_v, _priv_load(idx, row_off)))
          ccl = Cloner({u.fold.a.uid: acc, u.fold.b.uid: rhs_v})
          j_body.extend(ccl.block(u.fold.combine))
          j_body.append(Store(u.buf, j, cast(ccl.expr(u.fold.combined), elt)))
        else:
          grp_u = unique_updates[idx : idx + 1 + n_carries]
          acc_vars = [Var(f"acc_{k}", uk.buf.type.elt) for k, uk in enumerate(grp_u)]
          rhs_vars = [Var(f"sc_priv_{k}", uk.buf.type.elt) for k, uk in enumerate(grp_u)]
          for uk, av in zip(grp_u, acc_vars, strict=True):
            j_body.append(Assign(av, Load(uk.buf, j)))
          for k, rv in enumerate(rhs_vars):
            j_body.append(Assign(rv, _priv_load(idx + k, row_off)))
          ccl_map: dict[int, Expr] = {u.fold.a.uid: acc_vars[0], u.fold.b.uid: rhs_vars[0]}
          for k, ck in enumerate(u.fold.carries):
            ccl_map[ck.a.uid] = acc_vars[k + 1]
            ccl_map[ck.b.uid] = rhs_vars[k + 1]
          ccl = Cloner(ccl_map)
          j_body.extend(ccl.block(u.fold.combine))
          comb_exprs = [u.fold.combined, *(ck.combined for ck in u.fold.carries)]
          nxt_vars: list[Var] = []
          for k, (ce, uk) in enumerate(zip(comb_exprs, grp_u, strict=True)):
            nv = Var(f"sc_mrg_{k}", uk.buf.type.elt)
            j_body.append(Assign(nv, cast(ccl.expr(ce), uk.buf.type.elt)))
            nxt_vars.append(nv)
          for uk, nv in zip(grp_u, nxt_vars, strict=True):
            j_body.append(Store(uk.buf, j, nv))
        idx += 1 + n_carries
        continue
      j_body.append(Store(u.buf, j, ops.prim(u.op, (Load(u.buf, j), _priv_load(idx, row_off)), elt)))
      idx += 1
    c_body: list = [
      Assign(c_base, imul(c, dsize)),
      ForRange(j, start, stop, ONE, j_body, Scope("loop"), simd=True),
    ]
    inner.emit(ForRange(c, ZERO, nchunks, ONE, c_body, Scope("loop"), simd=False))

  combine_work = imul(nchunks, Const(max(len(unique_updates), 1), I))
  sub.parallel(dsize, combine_chunk, kind="map", loc=s.loc, work=combine_work)
  par.extend(ir.Release(buf) for buf in private)
  # Buffer setup and cleanup grow with the owning scope. In small functions
  # the entry itself stays optimized, so an extra worker just adds build cost.
  if len(lp.owner.owned) < _OUTLINE_MIN_BUFFERS:
    lp.emit(If(can_priv, par, seq))
    return

  # The work and memory limits can select the serial path even for large
  # inputs. Keep its loop in a separately optimized worker so that dispatch
  # alone doesn't force full optimization of a large entry function.
  fallback = []
  lp.sub(fallback).parallel(
    total, lambda inner, _chunk, _start, _stop: inner.block.extend(seq), kind="reduce", nchunks=ONE, loc=s.loc
  )
  lp.emit(If(can_priv, par, fallback))


# ---------------------------------------------------------------------------
# CPU BLAS GEMM backend lowering
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _BlasCtx:
  enabled: bool
  binfo: object  # BufferInfo
  facts: object  # IndexFacts
  in_parallel: bool = False
  profile: object | None = None

  def parallel_child(self) -> _BlasCtx:
    if self.in_parallel:
      return self
    return _BlasCtx(self.enabled, self.binfo, self.facts, in_parallel=True, profile=self.profile)


@dataclass(slots=True)
class _GemmSpec:
  out_shape: tuple[Expr, ...]
  out_index: tuple[Var, ...]
  batch_shape: tuple[Expr, ...]
  m_dim: Expr
  n_dim: Expr
  k_dim: Expr
  elt: ScalarType
  a_buf: Var
  a_base: Expr
  a_batch_strides: tuple[Expr, ...]
  lda: Expr
  ta: int
  b_buf: Var
  b_base: Expr
  b_batch_strides: tuple[Expr, ...]
  ldb: Expr
  tb: int
  guard: Expr | None
  fold_result: Var
  before: list
  after: list
  pure_out: tuple[Var, Expr, tuple[Expr, ...]] | None
  loc: object
  parallel: bool
  a_widen_strides: tuple[Expr, Expr] | None = None
  b_widen_strides: tuple[Expr, Expr] | None = None


def _cpu_blas_enabled(fn: ir.Function | None, target, blas: bool | None) -> bool:
  if target is not None and target.is_gpu:
    return False
  from ..config import config

  if not config.vendor_libs:
    return False
  if blas is not None:
    if not blas:
      return False
  else:
    fn_blas = getattr(fn, "_blas_enabled", None) if fn is not None else None
    if fn_blas is not None:
      if not fn_blas:
        return False
    else:
      if not config.blas:
        return False
  from ..backends import blas as _blas

  return _blas.available()


def _resolve_local(e: Expr, local_defs: dict[int, Expr], budget: int = 16) -> Expr:
  while budget > 0 and isinstance(e, Var) and e.uid in local_defs:
    e = local_defs[e.uid]
    budget -= 1
  return e


def _is_index_int64(t) -> bool:
  return isinstance(t, ScalarType) and t.strong is Int64


def _inline_index_expr(e: Expr, defs: dict[int, Expr], inner_uids: set[int], budget: int = 24) -> Expr | None:
  if isinstance(e, Const):
    return e if _is_index_int64(e.type) else None
  if isinstance(e, Var):
    if e.uid in inner_uids and e.uid in defs:
      if budget <= 0:
        return None
      return _inline_index_expr(defs[e.uid], defs, inner_uids, budget - 1)
    return e if _is_index_int64(e.type) else None
  if isinstance(e, ir.Cast):
    if not _is_index_int64(e.type) or not _is_index_int64(e.arg.type):
      return None
    return _inline_index_expr(e.arg, defs, inner_uids, budget - 1)
  if isinstance(e, ir.Prim):
    if not _is_index_int64(e.type) or e.op not in ("add", "sub", "mul", "neg"):
      return None
    args = [_inline_index_expr(a, defs, inner_uids, budget - 1) for a in e.args]
    if any(a is None for a in args):
      return None
    return ops.prim(e.op, tuple(args), I)  # type: ignore[arg-type]
  return None


def _expr_uses_uids(e: Expr, uids: set[int]) -> bool:
  return any(isinstance(x, Var) and x.uid in uids for x in ir.walk_expr(e))


def _decompose_affine_index(
  idx: Expr,
  axes: tuple[Var, ...],
  facts,
  inner_uids: set[int],
) -> tuple[Expr, tuple[Expr, ...]] | None:
  """Decompose index-width affine expression ``idx`` into ``(base, strides)`` over ``axes``."""
  inlined = _inline_index_expr(idx, facts.defs, inner_uids)
  if inlined is None:
    return None
  for x in ir.walk_expr(inlined):
    if isinstance(x, Var):
      facts.note_var(x)
  for v in axes:
    facts.note_var(v)
  strides: list[Expr] = []
  for v in axes:
    sv = facts.stride_of(inlined, v)
    if sv is None:
      return None
    sv = facts.lift_outside(sv, inner_uids)
    if sv is None or _expr_uses_uids(sv, inner_uids):
      return None
    strides.append(sv)
  base = Cloner({v.uid: ZERO for v in axes}).expr(inlined)
  base = facts.lift_outside(base, inner_uids)
  if base is None or _expr_uses_uids(base, inner_uids):
    return None
  # Simplify base by evaluating constant-zero arithmetic if possible via affine check
  recon: Expr = base
  for v, sv in zip(axes, strides, strict=True):
    if not (isinstance(sv, Const) and sv.value == 0):
      recon = iadd(recon, v if (isinstance(sv, Const) and sv.value == 1) else imul(v, sv))
  if not facts.same_expr(inlined, recon):
    return None
  if facts.same_expr(base, ZERO):
    base = ZERO
  return base, tuple(strides)


def _leading_dim_guard(rows: Expr, cols: Expr, ld: Expr, facts) -> tuple[bool, Expr | None]:
  """Verify leading dimension ``ld`` satisfies BLAS precondition ``rows <= 1 or ld >= max(cols, 1)``.

  Returns ``(possible, runtime_guard)`` where ``runtime_guard is None`` means statically proven.
  """
  if facts.same_expr(rows, ONE) or facts.same_expr(ld, cols):
    return True, None
  if isinstance(ld, Const):
    lv = int(ld.value)
    if lv <= 0:
      if isinstance(rows, Const) and int(rows.value) > 1:
        return False, None
      return True, cmp("le", rows, ONE)
    if isinstance(cols, Const):
      cv = int(cols.value)
      if lv >= max(cv, 1):
        return True, None
      if isinstance(rows, Const) and int(rows.value) > 1:
        return False, None
      return True, cmp("le", rows, ONE)
    return True, ops.lor(cmp("le", rows, ONE), cmp("ge", ld, cols))
  return True, ops.lor(cmp("le", rows, ONE), ops.land(cmp("ge", ld, cols), cmp("ge", ld, ONE)))


def _is_pure_epilogue_stmt(s: ir.Stmt) -> bool:
  if isinstance(s, (Assign, Store, ir.Check, ir.Comment)):
    return not any(isinstance(x, RtCall) and not x.pure for e in ir.stmt_exprs(s) for x in ir.walk_expr(e))
  if isinstance(s, If):
    if any(isinstance(x, RtCall) and not x.pure for x in ir.walk_expr(s.cond)):
      return False
    return all(_is_pure_epilogue_stmt(t) for t in s.then) and all(_is_pure_epilogue_stmt(t) for t in s.orelse)
  return False


def _match_gemm_from_parts(
  out_shape: tuple[Expr, ...],
  out_index: tuple[Var, ...],
  k_dim: Expr,
  k_var: Var,
  before: list,
  red_body: list,
  fold_value: Expr,
  fold_result: Var,
  elt: ScalarType,
  after: list,
  loc: object,
  parallel: bool,
  blas_ctx: _BlasCtx,
) -> _GemmSpec | None:
  """Match a dense float32/float64 ``(+, *)`` contraction (1D matvec, 2D GEMM,
  or batched 3D+ GEMM) with optional pure epilogue for CPU BLAS dispatch."""
  if elt.name not in ("float32", "float64") or not out_shape:
    return None
  if any(not isinstance(t, (Assign, ir.Comment)) for t in (*before, *red_body)):
    return None
  if any(
    isinstance(x, RtCall) and not x.pure
    for t in (*before, *red_body)
    for e in ir.stmt_exprs(t)
    for x in ir.walk_expr(e)
  ):
    return None
  if not after or not all(_is_pure_epilogue_stmt(t) for t in after):
    return None

  local_defs: dict[int, Expr] = {}
  for t in (*before, *red_body):
    if isinstance(t, Assign):
      local_defs[t.var.uid] = t.value

  def _unwrap_operand_load(e: Expr) -> tuple[Load, bool] | None:
    if isinstance(e, Load) and e.buf.type.elt is elt:
      return e, False
    if elt.name == "float32" and isinstance(e, ir.Cast) and e.type is elt:
      inner = _resolve_local(e.arg, local_defs)
      if isinstance(inner, Load) and inner.buf.type.elt.low_precision:
        return inner, True
    return None

  val = _resolve_local(fold_value, local_defs)
  if not (isinstance(val, ir.Prim) and val.op == "mul" and len(val.args) == 2):
    return None
  lhs_info = _unwrap_operand_load(_resolve_local(val.args[0], local_defs))
  rhs_info = _unwrap_operand_load(_resolve_local(val.args[1], local_defs))
  if lhs_info is None or rhs_info is None:
    return None
  lhs, lhs_widen = lhs_info
  rhs, rhs_widen = rhs_info

  binfo = blas_ctx.binfo
  sf = blas_ctx.facts.fork()
  for t in (*before, *red_body):
    sf.record_stmt(t)

  inner_uids = {v.uid for v in (*out_index, k_var)} | set(local_defs)
  if lhs.buf.uid in inner_uids or rhs.buf.uid in inner_uids:
    return None
  k_dim_out = sf.lift_outside(k_dim, inner_uids)
  if k_dim_out is None or _expr_uses_uids(k_dim_out, inner_uids):
    return None
  k_dim = k_dim_out
  rank = len(out_shape)
  a_widen_strides: tuple[Expr, Expr] | None = None
  b_widen_strides: tuple[Expr, Expr] | None = None

  if rank == 1:
    # 1D matvec: out[i] = sum_k A[i, k] * v[k] (covers both A @ v and v @ B)
    i_var = out_index[0]
    m_dim = out_shape[0]
    n_dim = ONE
    batch_shape: tuple[Expr, ...] = ()
    axes = (i_var, k_var)
    d1 = _decompose_affine_index(lhs.index, axes, sf, inner_uids)
    d2 = _decompose_affine_index(rhs.index, axes, sf, inner_uids)
    if d1 is None or d2 is None:
      return None
    (base1, (si1, sk1)), (base2, (si2, sk2)) = d1, d2
    i1_zero = sf.same_expr(si1, ZERO)
    i2_zero = sf.same_expr(si2, ZERO)
    if i1_zero and not i2_zero:
      a_load, a_widen, a_base, sa_i, sa_k = rhs, rhs_widen, base2, si2, sk2
      b_load, b_widen, b_base, sb_k = lhs, lhs_widen, base1, sk1
    elif i2_zero and not i1_zero:
      a_load, a_widen, a_base, sa_i, sa_k = lhs, lhs_widen, base1, si1, sk1
      b_load, b_widen, b_base, sb_k = rhs, rhs_widen, base2, sk2
    else:
      return None

    # A(m, k)
    if a_widen:
      a_widen_strides = (sa_i, sa_k)
      if sf.same_expr(sa_k, ONE):
        ta, lda, a_rows, a_cols = 0, k_dim, m_dim, k_dim
      elif sf.same_expr(sa_i, ONE):
        ta, lda, a_rows, a_cols = 1, m_dim, k_dim, m_dim
      else:
        ta, lda, a_rows, a_cols = 0, k_dim, m_dim, k_dim
    elif sf.same_expr(sa_k, ONE):
      ta, lda, a_rows, a_cols = 0, sa_i, m_dim, k_dim
    elif sf.same_expr(sa_i, ONE):
      ta, lda, a_rows, a_cols = 1, sa_k, k_dim, m_dim
    elif sf.same_expr(k_dim, ONE):
      ta, lda, a_rows, a_cols = 0, sa_i, m_dim, ONE
    elif sf.same_expr(m_dim, ONE):
      ta, lda, a_rows, a_cols = 1, sa_k, k_dim, ONE
    else:
      return None
    # v(k) as B(k, 1) with tb=0, ldb=sb_k (or widened contiguous (k, 1))
    if b_widen:
      b_widen_strides = (sb_k, ZERO)
      tb, ldb, b_rows, b_cols = 0, ONE, k_dim, ONE
    else:
      tb, ldb, b_rows, b_cols = 0, sb_k, k_dim, ONE
    a_batch_strides: tuple[Expr, ...] = ()
    b_batch_strides: tuple[Expr, ...] = ()
  else:
    # 2D or batched 3D+ GEMM: out[*batch, i, j] = sum_k A[*batch, i, k] * B[*batch, k, j]
    batch_shape = out_shape[:-2]
    m_dim, n_dim = out_shape[-2], out_shape[-1]
    batch_vars = out_index[:-2]
    i_var, j_var = out_index[-2], out_index[-1]
    axes = (*batch_vars, i_var, j_var, k_var)
    d1 = _decompose_affine_index(lhs.index, axes, sf, inner_uids)
    d2 = _decompose_affine_index(rhs.index, axes, sf, inner_uids)
    if d1 is None or d2 is None:
      return None
    (base1, s1), (base2, s2) = d1, d2
    nb = len(batch_vars)
    b1, si1, sj1, sk1 = s1[:nb], s1[nb], s1[nb + 1], s1[nb + 2]
    b2, si2, sj2, sk2 = s2[:nb], s2[nb], s2[nb + 1], s2[nb + 2]
    # Pick A (independent of j) and B (independent of i)
    if sf.same_expr(sj1, ZERO) and sf.same_expr(si2, ZERO):
      a_load, a_widen, a_base, a_batch_strides, sa_i, sa_k = lhs, lhs_widen, base1, b1, si1, sk1
      b_load, b_widen, b_base, b_batch_strides, sb_k, sb_j = rhs, rhs_widen, base2, b2, sk2, sj2
    elif sf.same_expr(si1, ZERO) and sf.same_expr(sj2, ZERO):
      a_load, a_widen, a_base, a_batch_strides, sa_i, sa_k = rhs, rhs_widen, base2, b2, si2, sk2
      b_load, b_widen, b_base, b_batch_strides, sb_k, sb_j = lhs, lhs_widen, base1, b1, sk1, sj1
    else:
      return None

    # A(m, k)
    if a_widen:
      a_widen_strides = (sa_i, sa_k)
      if sf.same_expr(sa_k, ONE):
        ta, lda, a_rows, a_cols = 0, k_dim, m_dim, k_dim
      elif sf.same_expr(sa_i, ONE):
        ta, lda, a_rows, a_cols = 1, m_dim, k_dim, m_dim
      else:
        ta, lda, a_rows, a_cols = 0, k_dim, m_dim, k_dim
    elif sf.same_expr(sa_k, ONE):
      ta, lda, a_rows, a_cols = 0, sa_i, m_dim, k_dim
    elif sf.same_expr(sa_i, ONE):
      ta, lda, a_rows, a_cols = 1, sa_k, k_dim, m_dim
    elif sf.same_expr(k_dim, ONE):
      ta, lda, a_rows, a_cols = 0, sa_i, m_dim, ONE
    elif sf.same_expr(m_dim, ONE):
      ta, lda, a_rows, a_cols = 1, sa_k, k_dim, ONE
    else:
      return None

    # B(k, n)
    if b_widen:
      b_widen_strides = (sb_k, sb_j)
      if sf.same_expr(sb_j, ONE):
        tb, ldb, b_rows, b_cols = 0, n_dim, k_dim, n_dim
      elif sf.same_expr(sb_k, ONE):
        tb, ldb, b_rows, b_cols = 1, k_dim, n_dim, k_dim
      else:
        tb, ldb, b_rows, b_cols = 0, n_dim, k_dim, n_dim
    elif sf.same_expr(sb_j, ONE):
      tb, ldb, b_rows, b_cols = 0, sb_k, k_dim, n_dim
    elif sf.same_expr(sb_k, ONE):
      tb, ldb, b_rows, b_cols = 1, sb_j, n_dim, k_dim
    elif sf.same_expr(n_dim, ONE):
      tb, ldb, b_rows, b_cols = 0, sb_k, k_dim, ONE
    elif sf.same_expr(k_dim, ONE):
      tb, ldb, b_rows, b_cols = 1, sb_j, n_dim, ONE
    else:
      return None

  ok_a, guard_a = (True, None) if a_widen else _leading_dim_guard(a_rows, a_cols, lda, sf)
  if not ok_a:
    return None
  ok_b, guard_b = (True, None) if b_widen else _leading_dim_guard(b_rows, b_cols, ldb, sf)
  if not ok_b:
    return None
  guard: Expr | None = None
  if guard_a is not None and guard_b is not None:
    guard = ops.land(guard_a, guard_b)
  elif guard_a is not None:
    guard = guard_a
  elif guard_b is not None:
    guard = guard_b

  # Check aliasing: stores in `after` must not alias A or B
  stores_all = [st for st in ir.walk_stmts(after) if isinstance(st, Store)]
  if not stores_all:
    return None
  written_uids = {st.buf.uid for st in stores_all}
  if binfo.may_alias(written_uids, {a_load.buf.uid, b_load.buf.uid}):
    return None

  # Check if `after` is a pure direct store of `fold_result` into row-major output
  pure_out: tuple[Var, Expr, tuple[Expr, ...]] | None = None
  if all(isinstance(t, (Assign, Store, ir.Comment)) for t in after) and len(stores_all) == 1:
    st = stores_all[0]
    after_defs = dict(local_defs)
    for t in after:
      if isinstance(t, Assign):
        after_defs[t.var.uid] = t.value
    if st.atomic is None and st.buf.type.elt is elt and _resolve_local(st.value, after_defs) is fold_result:
      af = sf.fork()
      for t in after:
        if isinstance(t, Assign):
          af.record_stmt(t)
      after_inner = inner_uids | set(after_defs)
      dc = _decompose_affine_index(st.index, out_index, af, after_inner)
      if dc is not None:
        c_base, c_strides = dc
        if rank == 1:
          if af.same_expr(c_strides[0], ONE):
            pure_out = (st.buf, c_base, ())
        else:
          c_ok = af.same_expr(c_strides[-1], ONE) and (af.same_expr(m_dim, ONE) or af.same_expr(c_strides[-2], n_dim))
          if c_ok and (not batch_shape or af.same_expr(st.index, iadd(c_base, row_major_index(out_index, out_shape)))):
            pure_out = (st.buf, c_base, c_strides[:-2])

  from ..backends.vendor_libs import VendorCandidate, VendorLibRegistry, VendorOpKind

  if rank == 1:
    vendor_kind = VendorOpKind.GEMV
  elif batch_shape:
    vendor_kind = VendorOpKind.BATCHED_GEMM
  elif a_load.buf.uid == b_load.buf.uid and ta != tb and sf.same_expr(m_dim, n_dim):
    vendor_kind = VendorOpKind.SYRK
  else:
    vendor_kind = VendorOpKind.GEMM
  decision = VendorLibRegistry.default().decide(
    "cpu",
    VendorCandidate(
      kind=vendor_kind,
      dtype=elt.name,
      m=_vendor_const_int(m_dim),
      n=_vendor_const_int(n_dim),
      k=_vendor_const_int(k_dim),
      batch=_vendor_const_batch(batch_shape),
      trans_a=bool(ta),
      trans_b=bool(tb),
      in_parallel_region=blas_ctx.in_parallel,
    ),
    profile=blas_ctx.profile,  # type: ignore[arg-type]
    enabled=blas_ctx.enabled,
  )
  if not decision.use_vendor:
    return None

  return _GemmSpec(
    out_shape=out_shape,
    out_index=out_index,
    batch_shape=batch_shape,
    m_dim=m_dim,
    n_dim=n_dim,
    k_dim=k_dim,
    elt=elt,
    a_buf=a_load.buf,
    a_base=a_base,
    a_batch_strides=a_batch_strides,
    lda=lda,
    ta=ta,
    b_buf=b_load.buf,
    b_base=b_base,
    b_batch_strides=b_batch_strides,
    ldb=ldb,
    tb=tb,
    guard=guard,
    fold_result=fold_result,
    before=before,
    after=after,
    pure_out=pure_out,
    loc=loc,
    parallel=parallel,
    a_widen_strides=a_widen_strides,
    b_widen_strides=b_widen_strides,
  )


def _match_gemm_index_map(s: ir.IndexMap, blas_ctx: _BlasCtx) -> _GemmSpec | None:
  if s.ordered or s.scope.owned or s.warp_reduce is not None or s.column_reduce is not None:
    return None
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  reds = [i for i, t in enumerate(body) if isinstance(t, ir.IndexReduce)]
  if len(reds) != 1:
    return None
  r_pos = reds[0]
  red = body[r_pos]
  assert isinstance(red, ir.IndexReduce)
  if red.where is not None or red.pre or red.scope.owned or len(red.shape) != 1 or len(red.folds) != 1:
    return None
  fold = red.folds[0]
  if (
    fold.op != "add"
    or fold.combine
    or fold.carries
    or not isinstance(fold.init, Const)
    or float(fold.init.value) != 0.0
  ):
    return None
  return _match_gemm_from_parts(
    s.shape,
    s.index,
    red.shape[0],
    red.index[0],
    body[:r_pos],
    [t for t in red.body if not (isinstance(t, ir.ReleaseScope) and t.scope is red.scope)],
    fold.value,
    fold.result,
    fold.a.type,
    body[r_pos + 1 :],
    s.loc,
    _is_parallel(s),
    blas_ctx,
  )


def _unwrap_cache_tile_map(s: ir.IndexTile) -> ir.IndexMap | None:
  """Reconstruct the original ``IndexMap`` wrapped by ``tiling.tiled``."""
  if s.level != "cache" or s.stages or s.monoidal_tile is not None:
    return None
  c_body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  if len(c_body) != 1 or not isinstance(c_body[0], ir.IndexTile):
    return None
  reg = c_body[0]
  if reg.level != "register" or reg.stages:
    return None
  r_body = [t for t in reg.body if not (isinstance(t, ir.ReleaseScope) and t.scope is reg.scope)]
  if len(r_body) != 1 or not isinstance(r_body[0], ir.IndexMap):
    return None
  emap = r_body[0]
  rank = len(s.shape)
  if len(reg.origin) != rank or len(emap.index) != rank or emap.ordered or emap.scope.owned:
    return None

  new_idx = tuple(Var(f"gi{d}", I) for d in range(rank))
  triples = {(s.origin[d].uid, reg.origin[d].uid, emap.index[d].uid): new_idx[d] for d in range(rank)}
  forbidden = {v.uid for seq in (s.origin, s.extent, reg.origin, reg.extent, emap.index) for v in seq}
  var_map: dict[int, Var] = {}

  def fresh_var(v: Var) -> Var:
    nv = var_map.get(v.uid)
    if nv is None:
      nv = Var(v.name, v.type)
      var_map[v.uid] = nv
    return nv

  def rewrite_expr(e: Expr) -> Expr | None:
    if isinstance(e, Const):
      return e
    if isinstance(e, Var):
      if e.uid in forbidden:
        return None
      return var_map.get(e.uid, e)
    if isinstance(e, ir.Prim):
      if (
        e.op == "add"
        and len(e.args) == 2
        and isinstance(e.args[0], ir.Prim)
        and e.args[0].op == "add"
        and len(e.args[0].args) == 2
        and isinstance(e.args[0].args[0], Var)
        and isinstance(e.args[0].args[1], Var)
        and isinstance(e.args[1], Var)
      ):
        key = (e.args[0].args[0].uid, e.args[0].args[1].uid, e.args[1].uid)
        hit = triples.get(key)
        if hit is not None:
          return hit
      args = [rewrite_expr(a) for a in e.args]
      if any(a is None for a in args):
        return None
      return ir.Prim(e.op, tuple(args), e.type)  # type: ignore[arg-type]
    if isinstance(e, ir.Cast):
      a = rewrite_expr(e.arg)
      return None if a is None else ir.Cast(a, e.type)
    if isinstance(e, Load):
      ix = rewrite_expr(e.index)
      return None if ix is None else Load(var_map.get(e.buf.uid, e.buf), ix)
    if isinstance(e, RtCall):
      args = [rewrite_expr(a) for a in e.args]
      if any(a is None for a in args):
        return None
      return RtCall(e.name, tuple(args), e.type, e.pure)  # type: ignore[arg-type]
    return None

  def rewrite_stmts(stmts: list, src_scope: Scope, dst_scope: Scope) -> list | None:
    out: list = []
    for st in stmts:
      if isinstance(st, ir.ReleaseScope):
        if st.scope is src_scope:
          out.append(ir.ReleaseScope(dst_scope))
        else:
          return None
      elif isinstance(st, ir.Comment):
        out.append(st)
      elif isinstance(st, Assign):
        v = rewrite_expr(st.value)
        if v is None:
          return None
        out.append(Assign(fresh_var(st.var), v))
      elif isinstance(st, Store):
        ix = rewrite_expr(st.index)
        val = rewrite_expr(st.value)
        if ix is None or val is None:
          return None
        out.append(Store(var_map.get(st.buf.uid, st.buf), ix, val, st.atomic))
      elif isinstance(st, ir.Check):
        cond = rewrite_expr(st.cond)
        args = [rewrite_expr(a) for a in st.args]
        if cond is None or any(a is None for a in args):
          return None
        out.append(ir.Check(cond, st.err, tuple(args)))  # type: ignore[arg-type]
      elif isinstance(st, If):
        cond = rewrite_expr(st.cond)
        th = rewrite_stmts(st.then, src_scope, dst_scope)
        el = rewrite_stmts(st.orelse, src_scope, dst_scope)
        if cond is None or th is None or el is None:
          return None
        out.append(If(cond, th, el))
      elif isinstance(st, ir.IndexReduce):
        if st.where is not None or st.pre or st.scope.owned:
          return None
        r_shape = [rewrite_expr(d) for d in st.shape]
        if any(d is None for d in r_shape):
          return None
        r_idx = tuple(fresh_var(v) for v in st.index)
        r_scope = Scope("loop", dst_scope)
        rb = rewrite_stmts(st.body, st.scope, r_scope)
        if rb is None:
          return None
        r_folds = []
        for f in st.folds:
          if f.combine or f.carries:
            return None
          fv = rewrite_expr(f.value)
          fi = None if f.init is None else rewrite_expr(f.init)
          if fv is None or (f.init is not None and fi is None):
            return None
          r_folds.append(ir.Fold(fresh_var(f.result), fv, f.a, f.b, [], f.combined, fi, f.op, f.empty))
        out.append(ir.IndexReduce(tuple(r_shape), r_idx, rb, r_folds, r_scope, dst_scope, loc=st.loc))  # type: ignore[arg-type]
      else:
        return None
    return out

  new_scope = Scope("map")
  new_body = rewrite_stmts(emap.body, emap.scope, new_scope)
  if new_body is None:
    return None
  return ir.IndexMap(s.shape, new_idx, new_body, new_scope, ordered=False, parallel=_is_parallel(s), loc=s.loc)


def _match_gemm_interchanged_if(s: If, defs: dict[int, Expr], blas_ctx: _BlasCtx) -> tuple[_GemmSpec, Var] | None:
  """Recognize an ``If(total > 0, ...)`` emitted by ``tiling.interchanged`` for a
  strided-k matrix product (such as ``A.T @ B``) so CPU BLAS still dispatches it."""
  if s.orelse or not (isinstance(s.cond, ir.Prim) and s.cond.op == "gt" and len(s.cond.args) == 2):
    return None
  total_e, rhs_zero = s.cond.args
  if not (isinstance(rhs_zero, Const) and rhs_zero.value == 0):
    return None
  work_stmts = s.then
  # 1-D interchanged reductions also emit a split-K parallel branch ahead of the
  # tile-parallel ``else`` branch:
  #   [Assign(nchunks, num_chunks), Assign(nchunks_k, num_chunks), If(split_k, ..., else=[Alloc, ParLoop, Release])]
  if (
    len(work_stmts) == 3
    and isinstance(work_stmts[0], Assign)
    and isinstance(work_stmts[0].value, RtCall)
    and work_stmts[0].value.name == "num_chunks"
    and isinstance(work_stmts[1], Assign)
    and isinstance(work_stmts[1].value, RtCall)
    and work_stmts[1].value.name == "num_chunks"
    and isinstance(work_stmts[2], If)
  ):
    orelse_core = [t for t in work_stmts[2].orelse if not isinstance(t, ir.ReleaseScope)]
    if len(orelse_core) == 3:
      work_stmts = [work_stmts[0], *orelse_core]
  # Parallel form: [Assign(nchunks, RtCall("num_chunks", ...)), Alloc(tile_acc, ...), ParLoop(...), Release(tile_acc)]
  # Sequential form: [Alloc(tile_acc, ...), ForRange(tile, ...), Release(tile_acc)]
  parallel = False
  tile_loop: ForRange | None = None
  tile_acc: Var | None = None
  base_var: Var | None = None
  base_assign: Assign | None = None
  acc_alloc: Alloc | None = None
  par_loop: ParLoop | None = None
  if (
    len(work_stmts) == 4
    and isinstance(work_stmts[0], Assign)
    and isinstance(work_stmts[0].value, RtCall)
    and work_stmts[0].value.name == "num_chunks"
    and isinstance(work_stmts[1], Alloc)
    and isinstance(work_stmts[2], ParLoop)
    and isinstance(work_stmts[3], ir.Release)
    and work_stmts[3].var is work_stmts[1].var
  ):
    parallel = True
    acc_alloc = work_stmts[1]
    tile_acc = acc_alloc.var
    par_loop = work_stmts[2]
    pbody = [t for t in par_loop.body if not isinstance(t, ir.ReleaseScope)]
    if len(pbody) == 2 and isinstance(pbody[0], Assign) and isinstance(pbody[1], ForRange):
      base_assign = pbody[0]
      base_var = base_assign.var
      tile_loop = pbody[1]
  elif (
    len(work_stmts) == 3
    and isinstance(work_stmts[0], Alloc)
    and isinstance(work_stmts[1], ForRange)
    and isinstance(work_stmts[2], ir.Release)
    and work_stmts[2].var is work_stmts[0].var
  ):
    acc_alloc = work_stmts[0]
    tile_acc = acc_alloc.var
    tile_loop = work_stmts[1]
    base_var = None
  else:
    return None

  if tile_acc is None or tile_loop is None or acc_alloc is None:
    return None
  elt = tile_acc.type.elt
  if elt.name not in ("float32", "float64"):
    return None

  def _is_zero_one_loop(lp: ForRange) -> bool:
    return isinstance(lp.start, Const) and lp.start.value == 0 and isinstance(lp.step, Const) and lp.step.value == 1

  facts = blas_ctx.facts
  if not (isinstance(tile_loop.step, Const) and tile_loop.step.value == 1):
    return None
  if parallel:
    assert par_loop is not None and base_assign is not None
    if not (
      facts.same_expr(par_loop.total, total_e)
      and par_loop.nchunks is work_stmts[0].var
      and tile_loop.start is par_loop.start
      and tile_loop.stop is par_loop.stop
    ):
      return None
  else:
    if not (
      isinstance(tile_loop.start, Const) and tile_loop.start.value == 0 and facts.same_expr(tile_loop.stop, total_e)
    ):
      return None

  # Extract prefix assigns + 3 ForRange loops (init, k-sweep, epilogue) from tile_loop.body
  tbody = tile_loop.body
  if len(tbody) < 5:
    return None
  init_loop, k_loop, ep_loop = tbody[-3], tbody[-2], tbody[-1]
  prefix = tbody[:-3]
  if not (
    isinstance(init_loop, ForRange)
    and isinstance(k_loop, ForRange)
    and isinstance(ep_loop, ForRange)
    and all(isinstance(t, Assign) for t in prefix)
  ):
    return None
  if not (_is_zero_one_loop(init_loop) and _is_zero_one_loop(k_loop) and _is_zero_one_loop(ep_loop)):
    return None
  if len(k_loop.body) != 1 or not isinstance(k_loop.body[0], ForRange):
    return None
  step_loop = k_loop.body[0]
  if not _is_zero_one_loop(step_loop):
    return None

  def _is_acc_lane_index(idx: Expr, t_var: Var) -> bool:
    expected = iadd(base_var, t_var) if base_var is not None else t_var
    lf = facts.fork()
    lf.note_var(t_var)
    if base_var is not None:
      lf.note_var(base_var)
    for x in ir.walk_expr(idx):
      if isinstance(x, Var):
        lf.note_var(x)
    return lf.same_expr(idx, expected)

  # Verify init_loop zeros tile_acc[base + t_init]
  if len(init_loop.body) != 1 or not isinstance(init_loop.body[0], Store):
    return None
  init_st = init_loop.body[0]
  init_val = init_st.value.arg if isinstance(init_st.value, ir.Cast) else init_st.value
  if (
    init_st.buf is not tile_acc
    or init_st.atomic is not None
    or not _is_acc_lane_index(init_st.index, init_loop.var)
    or not (isinstance(init_val, Const) and float(init_val.value) == 0.0)
  ):
    return None

  # Recover (j0, tile_len, ncols, tile_width, tile_idx, lead_shape, lead_vars) from prefix
  pdefs = dict(defs)
  for t in prefix:
    assert isinstance(t, Assign)
    pdefs[t.var.uid] = t.value
  tile_len_var = init_loop.stop
  if not (isinstance(tile_len_var, Var) and tile_len_var is step_loop.stop and tile_len_var is ep_loop.stop):
    return None
  tlen_def = pdefs.get(tile_len_var.uid)
  if not (isinstance(tlen_def, ir.Prim) and tlen_def.op == "min" and len(tlen_def.args) == 2):
    return None
  tile_width, rem_e = tlen_def.args
  if not (
    isinstance(tile_width, Const)
    and int(tile_width.value) > 0
    and isinstance(rem_e, ir.Prim)
    and rem_e.op == "sub"
    and len(rem_e.args) == 2
  ):
    return None
  ncols, j0_var = rem_e.args
  if not isinstance(j0_var, Var):
    return None
  eff_strides = (tile_width, imin(tile_width, ncols))
  if parallel:
    assert par_loop is not None and base_assign is not None
    if not any(
      facts.same_expr(acc_alloc.count, imul(par_loop.nchunks, w))
      and facts.same_expr(base_assign.value, imul(par_loop.chunk, w))
      for w in eff_strides
    ):
      return None
  elif not any(facts.same_expr(acc_alloc.count, w) for w in eff_strides):
    return None
  j0_def = pdefs.get(j0_var.uid)
  if not (
    isinstance(j0_def, ir.Prim) and j0_def.op == "mul" and len(j0_def.args) == 2 and j0_def.args[1] == tile_width
  ):
    return None
  tile_idx_e = j0_def.args[0]

  tw_val = int(tile_width.value)
  ntiles_expected = idiv(iadd(ncols, Const(tw_val - 1, I)), tile_width)

  lead_shape: tuple[Expr, ...]
  lead_vars: tuple[Var, ...]
  if tile_idx_e is tile_loop.var:
    lead_shape = ()
    lead_vars = ()
    if not facts.same_expr(total_e, ntiles_expected):
      return None
  else:
    # tile_idx = tile_loop.var - row * n_tiles, row = tile_loop.var // n_tiles
    tidx_def = pdefs.get(tile_idx_e.uid) if isinstance(tile_idx_e, Var) else tile_idx_e
    if not (
      isinstance(tidx_def, ir.Prim)
      and tidx_def.op == "sub"
      and tidx_def.args[0] is tile_loop.var
      and isinstance(tidx_def.args[1], ir.Prim)
      and tidx_def.args[1].op == "mul"
    ):
      return None
    row_var, ntiles_var = tidx_def.args[1].args
    if not (isinstance(row_var, Var) and facts.same_expr(ntiles_var, ntiles_expected)):
      return None
    row_def = pdefs.get(row_var.uid)
    if not (
      isinstance(row_def, ir.Prim)
      and row_def.op == "floordiv"
      and row_def.args[0] is tile_loop.var
      and facts.same_expr(row_def.args[1], ntiles_expected)
    ):
      return None
    # Recover `rows` from `total = rows * n_tiles`
    tot_def = pdefs.get(total_e.uid) if isinstance(total_e, Var) else total_e
    if not (isinstance(tot_def, ir.Prim) and tot_def.op == "mul" and len(tot_def.args) == 2):
      return None
    if facts.same_expr(tot_def.args[1], ntiles_expected):
      rows_e = tot_def.args[0]
    elif facts.same_expr(tot_def.args[0], ntiles_expected):
      rows_e = tot_def.args[1]
    else:
      return None
    # Check if row_var was unraveled into multiple lead axes (batched 3D+) or used directly (2D)
    unravel_assigns = [
      t for t in prefix if isinstance(t, Assign) and t.var not in (row_var, tile_idx_e, j0_var, tile_len_var)
    ]
    if not unravel_assigns:
      lead_shape = (rows_e,)
      lead_vars = (row_var,)
    else:
      # Unravel pattern in Loops.unravel: pairs (q = rest // d_k, i_k = rest - q * d_k), then final i_0 = rest
      cur_rest: Expr = row_var
      rev_dims: list[Expr] = []
      rev_vars: list[Var] = []
      pos = 0
      while pos + 1 < len(unravel_assigns):
        q_st, rem_st = unravel_assigns[pos], unravel_assigns[pos + 1]
        if (
          isinstance(q_st.value, ir.Prim)
          and q_st.value.op == "floordiv"
          and q_st.value.args[0] is cur_rest
          and isinstance(rem_st.value, ir.Prim)
          and rem_st.value.op == "sub"
          and rem_st.value.args[0] is cur_rest
          and isinstance(rem_st.value.args[1], ir.Prim)
          and rem_st.value.args[1].op == "mul"
          and rem_st.value.args[1].args[0] is q_st.var
          and facts.same_expr(rem_st.value.args[1].args[1], q_st.value.args[1])
        ):
          rev_dims.append(q_st.value.args[1])
          rev_vars.append(rem_st.var)
          cur_rest = q_st.var
          pos += 2
        else:
          return None
      if pos != len(unravel_assigns) - 1 or unravel_assigns[pos].value is not cur_rest:
        return None
      rev_vars.append(unravel_assigns[pos].var)
      # Recover outermost dimension d_0 from rows_e = iprod(lead_shape)
      tail_prod = iprod(tuple(reversed(rev_dims)))
      # Match rows_e == d_0 * tail_prod (via defs)
      r_def = pdefs.get(rows_e.uid) if isinstance(rows_e, Var) else rows_e
      d0: Expr | None = None
      if isinstance(r_def, ir.Prim) and r_def.op == "mul" and len(r_def.args) == 2:
        if facts.same_expr(r_def.args[1], tail_prod):
          d0 = r_def.args[0]
        elif facts.same_expr(r_def.args[0], tail_prod):
          d0 = r_def.args[1]
      if d0 is None:
        return None
      rev_dims.append(d0)
      lead_shape = tuple(reversed(rev_dims))
      lead_vars = tuple(reversed(rev_vars))

  # Extract step_loop: pure Assigns + final Store(tile_acc, base + t_step, Load(tile_acc, base + t_step) + prod)
  if not step_loop.body or not isinstance(step_loop.body[-1], Store):
    return None
  acc_store = step_loop.body[-1]
  step_assigns = step_loop.body[:-1]
  if (
    acc_store.buf is not tile_acc
    or acc_store.atomic is not None
    or not _is_acc_lane_index(acc_store.index, step_loop.var)
    or any(not isinstance(t, (Assign, ir.Comment)) for t in step_assigns)
  ):
    return None
  upd = acc_store.value.arg if isinstance(acc_store.value, ir.Cast) else acc_store.value
  if not (isinstance(upd, ir.Prim) and upd.op == "add" and len(upd.args) == 2):
    return None
  u0, u1 = upd.args
  u0_raw = u0.arg if isinstance(u0, ir.Cast) else u0
  u1_raw = u1.arg if isinstance(u1, ir.Cast) else u1
  if isinstance(u0_raw, Load) and u0_raw.buf is tile_acc and _is_acc_lane_index(u0_raw.index, step_loop.var):
    prod_expr = u1
  elif isinstance(u1_raw, Load) and u1_raw.buf is tile_acc and _is_acc_lane_index(u1_raw.index, step_loop.var):
    prod_expr = u0
  else:
    return None

  # Extract ep_loop: finds Assign(f_res, Load(tile_acc, base + t_end)) + after
  f_res: Var | None = None
  ep_pos = -1
  for idx_e, st in enumerate(ep_loop.body):
    if isinstance(st, Assign):
      rhs_raw = st.value.arg if isinstance(st.value, ir.Cast) else st.value
      if isinstance(rhs_raw, Load) and rhs_raw.buf is tile_acc and _is_acc_lane_index(rhs_raw.index, ep_loop.var):
        f_res = st.var
        ep_pos = idx_e
        break
  if f_res is None:
    return None
  ep_before = ep_loop.body[:ep_pos]
  ep_after = ep_loop.body[ep_pos + 1 :]
  if any(not isinstance(t, (Assign, ir.Comment)) for t in ep_before):
    return None

  # Replace `j0 + t_step` and `j0 + t_end` with a unified output coordinate `j_var`
  # and fresh vars for every local def (avoiding UID collisions in blas_ctx.facts)
  j_var = Var("gj", I)
  k_new = Var("gk", I)
  lead_new = tuple(Var(v.name, I) for v in lead_vars)
  forbidden_step = {tile_acc.uid, j0_var.uid, step_loop.var.uid, tile_len_var.uid, tile_loop.var.uid}
  forbidden_ep = {tile_acc.uid, j0_var.uid, ep_loop.var.uid, tile_len_var.uid, tile_loop.var.uid}
  if base_var is not None:
    forbidden_step.add(base_var.uid)
    forbidden_ep.add(base_var.uid)

  step_map: dict[int, Var] = {old.uid: new for old, new in zip(lead_vars, lead_new, strict=True)}
  step_map[k_loop.var.uid] = k_new
  ep_map: dict[int, Var] = {old.uid: new for old, new in zip(lead_vars, lead_new, strict=True)}
  f_res_new = Var(f_res.name, f_res.type)
  ep_map[f_res.uid] = f_res_new

  def _subst_j_expr(e: Expr, t_var: Var, forbid: set[int], vmap: dict[int, Var]) -> Expr | None:
    if isinstance(e, Const):
      return e
    if isinstance(e, Var):
      if e.uid in forbid:
        return None
      return vmap.get(e.uid, e)
    if isinstance(e, ir.Prim):
      if (
        e.op == "add"
        and len(e.args) == 2
        and ((e.args[0] is j0_var and e.args[1] is t_var) or (e.args[1] is j0_var and e.args[0] is t_var))
      ):
        return j_var
      args = [_subst_j_expr(a, t_var, forbid, vmap) for a in e.args]
      if any(a is None for a in args):
        return None
      return ir.Prim(e.op, tuple(args), e.type)  # type: ignore[arg-type]
    if isinstance(e, ir.Cast):
      a = _subst_j_expr(e.arg, t_var, forbid, vmap)
      return None if a is None else ir.Cast(a, e.type)
    if isinstance(e, Load):
      if e.buf is tile_acc:
        return None
      ix = _subst_j_expr(e.index, t_var, forbid, vmap)
      return None if ix is None else Load(vmap.get(e.buf.uid, e.buf), ix)
    if isinstance(e, RtCall):
      args = [_subst_j_expr(a, t_var, forbid, vmap) for a in e.args]
      if any(a is None for a in args):
        return None
      return RtCall(e.name, tuple(args), e.type, e.pure)  # type: ignore[arg-type]
    return None

  def _subst_j_stmts(stmts: list, t_var: Var, forbid: set[int], vmap: dict[int, Var]) -> list | None:
    res: list = []
    for st in stmts:
      if isinstance(st, ir.Comment):
        res.append(st)
      elif isinstance(st, Assign):
        v = _subst_j_expr(st.value, t_var, forbid, vmap)
        if v is None:
          return None
        nv = Var(st.var.name, st.var.type)
        vmap[st.var.uid] = nv
        res.append(Assign(nv, v))
      elif isinstance(st, Store):
        if st.buf is tile_acc:
          return None
        ix = _subst_j_expr(st.index, t_var, forbid, vmap)
        val = _subst_j_expr(st.value, t_var, forbid, vmap)
        if ix is None or val is None:
          return None
        res.append(Store(vmap.get(st.buf.uid, st.buf), ix, val, st.atomic))
      elif isinstance(st, ir.Check):
        cond = _subst_j_expr(st.cond, t_var, forbid, vmap)
        args = [_subst_j_expr(a, t_var, forbid, vmap) for a in st.args]
        if cond is None or any(a is None for a in args):
          return None
        res.append(ir.Check(cond, st.err, tuple(args)))  # type: ignore[arg-type]
      elif isinstance(st, If):
        cond = _subst_j_expr(st.cond, t_var, forbid, vmap)
        th = _subst_j_stmts(st.then, t_var, forbid, vmap)
        el = _subst_j_stmts(st.orelse, t_var, forbid, vmap)
        if cond is None or th is None or el is None:
          return None
        res.append(If(cond, th, el))
      else:
        return None
    return res

  red_body = _subst_j_stmts(step_assigns, step_loop.var, forbidden_step, step_map)
  clean_prod = _subst_j_expr(prod_expr, step_loop.var, forbidden_step, step_map)
  clean_before = _subst_j_stmts(ep_before, ep_loop.var, forbidden_ep, ep_map)
  clean_after = _subst_j_stmts(ep_after, ep_loop.var, forbidden_ep, ep_map)
  if red_body is None or clean_prod is None or clean_before is None or clean_after is None:
    return None

  out_shape = (*lead_shape, ncols)
  out_index = (*lead_new, j_var)
  loc = work_stmts[2].loc if parallel else None
  spec = _match_gemm_from_parts(
    out_shape,
    out_index,
    k_loop.stop,
    k_new,
    clean_before,
    red_body,
    clean_prod,
    f_res_new,
    elt,
    clean_after,
    loc,
    parallel,
    blas_ctx,
  )
  if spec is None:
    return None
  return spec, tile_acc


def _row_major_batch_strides(shape: tuple[Expr, ...]) -> tuple[Expr, ...]:
  """Row-major strides for the leading ``len(shape) - 2`` batch axes."""
  if len(shape) <= 2:
    return ()
  strides: list[Expr] = []
  tail = iprod(shape[-2:])
  for d in reversed(shape[:-2]):
    strides.append(tail)
    tail = imul(d, tail)
  strides.reverse()
  return tuple(strides)


def _try_match_gemm_row_pipeline_fusion(
  spec: _GemmSpec,
  s: ir.Stmt,
  block: list,
  idx: int,
  blas_ctx: _BlasCtx,
) -> tuple[ir.IndexMap, tuple[Expr, ...], list, int, bool] | None:
  """If a CPU BLAS GEMM with epilogue ``spec`` is immediately followed (modulo
  hoistable pure scalar/Alloc/Comment stmts) by a row-pipeline ``IndexMap(S)``
  consuming its output strictly row-locally along ``K``, fuse the epilogue as a
  leading row-slice ``IndexMap(K)`` inside the row pipeline to keep each row in L1."""
  if spec.pure_out is not None or not spec.parallel:
    return None
  if any(
    isinstance(st, (ir.IndexMap, ir.IndexReduce, ir.Check, ir.ForRange, ir.While))
    for st in ir.walk_stmts([*spec.before, *spec.after])
  ):
    return None
  top_stores = [st for st in spec.after if isinstance(st, Store)]
  all_stores = [st for st in ir.walk_stmts(spec.after) if isinstance(st, Store)]
  if len(top_stores) != 1 or len(all_stores) != 1:
    return None
  st = top_stores[0]
  if st.atomic is not None:
    return None
  facts = blas_ctx.facts
  binfo = blas_ctx.binfo
  ep_facts = facts.fork()
  for sub_st in (*spec.before, *spec.after):
    ep_facts.record_stmt(sub_st)
  if not ep_facts.same_expr(st.index, row_major_index(spec.out_index, spec.out_shape)):
    return None
  ep_out_buf = st.buf

  from .analysis import buffer_accesses
  from .fusion import (
    _all_inner_loads_match,
    _cpu_row_pipeline_locality_ok,
    _match_row_pipeline,
    count_reads_in,
    pure,
    uses,
  )

  s_reads, s_writes = buffer_accesses([s])
  s_defs = set(defined([s]))
  hoist: list = []
  step_facts = facts.fork()
  j = idx + 1
  while j < len(block):
    t = block[j]
    if isinstance(t, ir.Comment):
      hoist.append(t)
    elif isinstance(t, Alloc) and not uses([t], s_defs | s_writes):
      hoist.append(t)
    elif (
      isinstance(t, Assign)
      and not isinstance(t.var.type, BufType)
      and pure(t.value)
      and not uses([t], s_defs | s_writes)
    ):
      step_facts.record_stmt(t)
      hoist.append(t)
    elif (
      isinstance(t, ir.Check)
      and (s_writes <= binfo.local_allocs)
      and not uses([t], s_defs | s_writes)
      and not any(isinstance(x, (Load, RtCall)) for e in ir.stmt_exprs(t) for x in ir.walk_expr(e))
    ):
      step_facts.record_stmt(t)
      hoist.append(t)
    else:
      break
    j += 1
  if j >= len(block):
    return None
  nxt = block[j]
  if not isinstance(nxt, ir.IndexMap) or nxt.ordered or not nxt.parallel or nxt.scope.owned:
    return None
  if any(isinstance(t, ir.Check) for t in ir.walk_stmts(nxt.body)):
    return None
  rp = _match_row_pipeline(nxt, step_facts, allow_leading_map=True)
  if rp is None:
    return None
  k_shape, _ = rp
  if not _cpu_row_pipeline_locality_ok(nxt.shape, k_shape):
    return None
  if count_reads_in([nxt], ep_out_buf) <= 0:
    return None
  nxt_r, nxt_w = buffer_accesses(nxt.body)
  if ep_out_buf.uid in nxt_w:
    return None
  if binfo.may_alias(s_reads | {ep_out_buf.uid}, nxt_w) or binfo.may_alias(s_writes - {ep_out_buf.uid}, nxt_r):
    return None
  k_rank = len(k_shape)
  exact_outer = (
    len(spec.out_shape) == len(nxt.shape) + k_rank
    and step_facts.same_shape(spec.out_shape[: len(nxt.shape)], nxt.shape)
    and step_facts.same_shape(spec.out_shape[len(nxt.shape) :], k_shape)
  )
  flat_outer = (
    not exact_outer
    and len(spec.out_shape) == 1 + k_rank
    and step_facts.same_expr(spec.out_shape[0], iprod(nxt.shape))
    and step_facts.same_shape(spec.out_shape[1:], k_shape)
  )
  if not (exact_outer or flat_outer):
    return None
  nxt_body = [t for t in nxt.body if not (isinstance(t, ir.ReleaseScope) and t.scope is nxt.scope)]
  if not _all_inner_loads_match(nxt_body, nxt.index, nxt.shape, k_shape, ep_out_buf, step_facts):
    return None
  return nxt, k_shape, hoist, j + 1, exact_outer


def _emit_cpu_blas_gemm(lp: Loops, spec: _GemmSpec, blas_ctx: _BlasCtx, fallback_fn, fused_rp=None) -> None:
  """Emit CPU BLAS ``RtCall("gemm", ...)`` (plus optional vectorized epilogue and
  optional runtime stride guard with loop fallback)."""
  dbl = Const(1 if spec.elt.name == "float64" else 0, I)
  ta_c = Const(spec.ta, I)
  tb_c = Const(spec.tb, I)
  binfo = blas_ctx.binfo
  facts = blas_ctx.facts

  def _emit_widen_2d(
    sub_lp: Loops,
    src_buf: Var,
    src_off: Expr,
    rows: Expr,
    cols: Expr,
    s_row: Expr,
    s_col: Expr,
    dst_buf: Var,
    *,
    parallel: bool | None = None,
  ) -> None:
    wi, wj = Var("wi", I), Var("wj", I)
    wsc = Scope("map", sub_lp.owner)
    r_term: Expr = (
      ZERO
      if (isinstance(s_row, Const) and s_row.value == 0)
      else (wi if (isinstance(s_row, Const) and s_row.value == 1) else imul(wi, s_row))
    )
    c_term: Expr = (
      ZERO
      if (isinstance(s_col, Const) and s_col.value == 0)
      else (wj if (isinstance(s_col, Const) and s_col.value == 1) else imul(wj, s_col))
    )
    src_idx: Expr = src_off
    if r_term is not ZERO:
      src_idx = iadd(src_idx, r_term)
    if c_term is not ZERO:
      src_idx = iadd(src_idx, c_term)
    wbody = [
      Store(dst_buf, iadd(imul(wi, cols), wj), cast(Load(src_buf, src_idx), Float32)),
      ir.ReleaseScope(wsc),
    ]
    use_par = spec.parallel if parallel is None else parallel
    wmap = ir.IndexMap((rows, cols), (wi, wj), wbody, wsc, ordered=False, parallel=use_par, loc=spec.loc)
    lower_map(sub_lp, wmap)

  def emit_gemm_calls(sub: Loops, c_buf: Var, c_base: Expr, c_batch_strides: tuple[Expr, ...]) -> None:
    from ..backends import blas as _blas

    m_v = sub.tmp(spec.m_dim, "gm")
    n_v = sub.tmp(spec.n_dim, "gn")
    k_v = sub.tmp(spec.k_dim, "gk")
    lda_v = sub.tmp(spec.lda, "glda")
    ldb_v = sub.tmp(spec.ldb, "gldb")

    a_batch_invariant = True
    aw_rows = aw_cols = aw_sr = aw_sc = ZERO
    shared_a_tmp: Var | None = None
    if spec.a_widen_strides is not None:
      sa_i, sa_k = spec.a_widen_strides
      if spec.ta == 0:
        aw_rows, aw_cols, aw_sr, aw_sc = m_v, k_v, sa_i, sa_k
      else:
        aw_rows, aw_cols, aw_sr, aw_sc = k_v, m_v, sa_k, sa_i
      a_batch_invariant = (not spec.batch_shape) or all(
        isinstance(st_e, Const) and st_e.value == 0 for st_e in spec.a_batch_strides
      )
      if a_batch_invariant:
        shared_a_tmp = Var("blas_a", BufType(Float32))
        sub.emit(Alloc(shared_a_tmp, sub.tmp(imul(aw_rows, aw_cols), "blas_an"), zero=False))
        sub.owner.owned.append(shared_a_tmp)
        _emit_widen_2d(sub, spec.a_buf, spec.a_base, aw_rows, aw_cols, aw_sr, aw_sc, shared_a_tmp)

    b_batch_invariant = True
    bw_rows = bw_cols = bw_sr = bw_sc = ZERO
    shared_b_tmp: Var | None = None
    if spec.b_widen_strides is not None:
      sb_k, sb_j = spec.b_widen_strides
      if spec.tb == 0:
        bw_rows, bw_cols, bw_sr, bw_sc = k_v, n_v, sb_k, sb_j
      else:
        bw_rows, bw_cols, bw_sr, bw_sc = n_v, k_v, sb_j, sb_k
      b_batch_invariant = (not spec.batch_shape) or all(
        isinstance(st_e, Const) and st_e.value == 0 for st_e in spec.b_batch_strides
      )
      if b_batch_invariant:
        shared_b_tmp = Var("blas_b", BufType(Float32))
        sub.emit(Alloc(shared_b_tmp, sub.tmp(imul(bw_rows, bw_cols), "blas_bn"), zero=False))
        sub.owner.owned.append(shared_b_tmp)
        _emit_widen_2d(sub, spec.b_buf, spec.b_base, bw_rows, bw_cols, bw_sr, bw_sc, shared_b_tmp)

    def one_call(
      inner: Loops,
      b_coords: tuple[Expr, ...],
      a_tmp: Var | None,
      b_tmp: Var | None,
      *,
      in_par_worker: bool = False,
    ) -> None:
      c_off = c_base
      a_off = spec.a_base
      b_off = spec.b_base
      for bv, cs, a_s, b_s in zip(b_coords, c_batch_strides, spec.a_batch_strides, spec.b_batch_strides, strict=True):
        if not (isinstance(cs, Const) and cs.value == 0):
          c_off = iadd(c_off, imul(bv, cs))
        if not (isinstance(a_s, Const) and a_s.value == 0):
          a_off = iadd(a_off, imul(bv, a_s))
        if not (isinstance(b_s, Const) and b_s.value == 0):
          b_off = iadd(b_off, imul(bv, b_s))
      if a_tmp is not None and not a_batch_invariant:
        _emit_widen_2d(
          inner, spec.a_buf, a_off, aw_rows, aw_cols, aw_sr, aw_sc, a_tmp, parallel=False if in_par_worker else None
        )
      if b_tmp is not None and not b_batch_invariant:
        _emit_widen_2d(
          inner, spec.b_buf, b_off, bw_rows, bw_cols, bw_sr, bw_sc, b_tmp, parallel=False if in_par_worker else None
        )
      call_a_buf = a_tmp if a_tmp is not None else spec.a_buf
      call_a_off = ZERO if a_tmp is not None else inner.tmp(a_off, "ga_off")
      call_b_buf = b_tmp if b_tmp is not None else spec.b_buf
      call_b_off = ZERO if b_tmp is not None else inner.tmp(b_off, "gb_off")
      c_off_v = inner.tmp(c_off, "gc_off")
      if in_par_worker:
        acc_args = (
          dbl,
          c_buf,
          c_off_v,
          n_v,
          ZERO,
          call_a_buf,
          call_a_off,
          lda_v,
          ta_c,
          call_b_buf,
          call_b_off,
          ldb_v,
          tb_c,
          m_v,
          n_v,
          k_v,
        )
        inner.tmp(RtCall("gemm_acc", acc_args, I), "blas")
      else:
        args = (
          dbl,
          c_buf,
          c_off_v,
          call_a_buf,
          call_a_off,
          lda_v,
          ta_c,
          call_b_buf,
          call_b_off,
          ldb_v,
          tb_c,
          m_v,
          n_v,
          k_v,
        )
        inner.tmp(RtCall("gemm", args, I), "blas")

    def emit_seq_batched(dst: Loops) -> None:
      seq_a = shared_a_tmp
      if spec.a_widen_strides is not None and not a_batch_invariant:
        seq_a = Var("blas_a", BufType(Float32))
        dst.emit(Alloc(seq_a, dst.tmp(imul(aw_rows, aw_cols), "blas_an"), zero=False))
        dst.owner.owned.append(seq_a)
      seq_b = shared_b_tmp
      if spec.b_widen_strides is not None and not b_batch_invariant:
        seq_b = Var("blas_b", BufType(Float32))
        dst.emit(Alloc(seq_b, dst.tmp(imul(bw_rows, bw_cols), "blas_bn"), zero=False))
        dst.owner.owned.append(seq_b)
      b_vars = tuple(Var("gb", I) for _ in spec.batch_shape)
      b_blk: list = []
      one_call(dst.sub(b_blk), b_vars, seq_a, seq_b, in_par_worker=False)
      dst.nest(spec.batch_shape, b_vars, b_blk, Scope("loop"), simd=False)
      if seq_a is not None and seq_a is not shared_a_tmp:
        dst.emit(ir.Release(seq_a))
      if seq_b is not None and seq_b is not shared_b_tmp:
        dst.emit(ir.Release(seq_b))

    def emit_par_batched(dst: Loops, b_total: Expr) -> None:
      def batch_chunk(inner: Loops, _ch, start: Expr, stop: Expr) -> None:
        chunk_a = shared_a_tmp
        if spec.a_widen_strides is not None and not a_batch_invariant:
          chunk_a = Var("blas_ca", BufType(Float32))
          inner.emit(Alloc(chunk_a, inner.tmp(imul(aw_rows, aw_cols), "blas_can"), zero=False))
          inner.owner.owned.append(chunk_a)
        chunk_b = shared_b_tmp
        if spec.b_widen_strides is not None and not b_batch_invariant:
          chunk_b = Var("blas_cb", BufType(Float32))
          inner.emit(Alloc(chunk_b, inner.tmp(imul(bw_rows, bw_cols), "blas_cbn"), zero=False))
          inner.owner.owned.append(chunk_b)
        b_vars = tuple(Var("gb", I) for _ in spec.batch_shape)
        b_blk: list = []
        b_scope = Scope("loop", inner.owner)
        one_call(inner.sub(b_blk, b_scope), b_vars, chunk_a, chunk_b, in_par_worker=True)
        b_blk.append(ir.ReleaseScope(b_scope))
        inner.chunk(spec.batch_shape, b_vars, start, stop, b_blk, b_scope, simd=False)

      dst.parallel(b_total, batch_chunk, loc=spec.loc, heavy=True, single_thread_blas=True)

    if not spec.batch_shape:
      one_call(sub, (), shared_a_tmp, shared_b_tmp, in_par_worker=False)
    elif spec.parallel and _blas.supports_parallel_single_thread():
      b_total = sub.tmp(iprod(spec.batch_shape), "gbtotal")
      b_const = int(b_total.value) if isinstance(b_total, Const) else None
      if b_const is None and isinstance(b_total, Var):
        b_def = sub.defs.get(b_total.uid)
        if isinstance(b_def, Const):
          b_const = int(b_def.value)
      if b_const is not None:
        if b_const >= 8:
          emit_par_batched(sub, b_total)
        else:
          emit_seq_batched(sub)
      else:
        par_blk: list = []
        seq_blk: list = []
        emit_par_batched(sub.sub(par_blk), b_total)
        emit_seq_batched(sub.sub(seq_blk))
        sub.emit(If(cmp("ge", b_total, Const(8, I)), par_blk, seq_blk))
    else:
      emit_seq_batched(sub)

    if shared_a_tmp is not None:
      sub.emit(ir.Release(shared_a_tmp))
    if shared_b_tmp is not None:
      sub.emit(ir.Release(shared_b_tmp))

  def emit_blas_path(sub: Loops) -> None:
    if spec.pure_out is not None:
      c_buf, c_base, c_batch_strides = spec.pure_out
      emit_gemm_calls(sub, c_buf, c_base, c_batch_strides)
      return

    # GEMM + pure epilogue: write GEMM in-place into out_buf when safe, else a temp buffer
    top_stores = [st for st in spec.after if isinstance(st, Store)]
    all_stores = [st for st in ir.walk_stmts(spec.after) if isinstance(st, Store)]
    ep_reads = {
      x.buf.uid
      for st in ir.walk_stmts([*spec.before, *spec.after])
      for e in ir.stmt_exprs(st)
      for x in ir.walk_expr(e)
      if isinstance(x, Load)
    }
    has_checks = any(isinstance(st, ir.Check) for st in ir.walk_stmts([*spec.before, *spec.after]))
    inplace_buf: Var | None = None
    ep_facts = facts.fork()
    for sub_st in (*spec.before, *spec.after):
      ep_facts.record_stmt(sub_st)
    if len(top_stores) == 1 and len(all_stores) == 1:
      st = top_stores[0]
      if (
        st.atomic is None
        and st.buf.type.elt is spec.elt
        and st.buf.uid not in ep_reads
        and not binfo.may_alias({st.buf.uid}, ep_reads | {spec.a_buf.uid, spec.b_buf.uid})
        and (st.buf.uid in binfo.local_allocs or not has_checks)
        and ep_facts.same_expr(st.index, row_major_index(spec.out_index, spec.out_shape))
      ):
        inplace_buf = st.buf

    if inplace_buf is not None:
      gemm_buf = inplace_buf
      need_temp = False
    else:
      gemm_buf = Var("gemm_tmp", BufType(spec.elt))
      need_temp = True
      sub.emit(Alloc(gemm_buf, sub.tmp(iprod(spec.out_shape), "gemm_n"), zero=False))
      sub.owner.owned.append(gemm_buf)

    emit_gemm_calls(sub, gemm_buf, ZERO, _row_major_batch_strides(spec.out_shape))

    if fused_rp is None:
      # Parallel vectorized epilogue map over out_shape
      ep_index = tuple(Var(v.name, I) for v in spec.out_index)
      ep_scope = Scope("map", sub.owner)
      ep_fold = Var("gemm_val", spec.elt)
      subst: dict[int, Expr] = {old.uid: new for old, new in zip(spec.out_index, ep_index, strict=True)}
      subst[spec.fold_result.uid] = ep_fold
      cl = Cloner(subst, ep_scope)
      before_defs = defined(spec.before)
      after_uses = {
        x.uid
        for st in ir.walk_stmts(spec.after)
        for e in ir.stmt_exprs(st)
        for x in ir.walk_expr(e)
        if isinstance(x, Var)
      }
      ep_body: list = []
      if before_defs.keys() & after_uses:
        for v in before_defs.values():
          cl.var(v)
        ep_body.extend(cl.stmt(st) for st in spec.before)
      ep_body.append(Assign(ep_fold, Load(gemm_buf, row_major_index(ep_index, spec.out_shape))))
      for v in defined(spec.after).values():
        cl.var(v)
      ep_body.extend(cl.stmt(st) for st in spec.after)
      ep_body.append(ir.ReleaseScope(ep_scope))
      ep_map = ir.IndexMap(
        spec.out_shape, ep_index, ep_body, ep_scope, ordered=False, parallel=spec.parallel, loc=spec.loc
      )
      lower_map(sub, ep_map)
    else:
      # Fuse GEMM epilogue as a leading row-slice IndexMap(k_shape) inside the downstream row pipeline
      nxt_rp, k_shape, exact_outer, lower_rp_fn = fused_rp
      k_rank = len(k_shape)
      fused_scope = Scope("map", sub.owner)
      nxt_index = tuple(Var(v.name, v.type) for v in nxt_rp.index)
      nxt_raw = [t for t in nxt_rp.body if not (isinstance(t, ir.ReleaseScope) and t.scope is nxt_rp.scope)]
      cl_nxt = Cloner({old.uid: new for old, new in zip(nxt_rp.index, nxt_index, strict=True)}, fused_scope)
      for v in defined(nxt_raw).values():
        cl_nxt.var(v)
      nxt_cloned = [cl_nxt.stmt(t) for t in nxt_raw]

      ep_k_vars = tuple(Var(v.name, I) for v in spec.out_index[-k_rank:])
      ep_scope = Scope("loop", fused_scope)
      ep_fold = Var("gemm_val", spec.elt)
      if exact_outer:
        subst = {old.uid: new for old, new in zip(spec.out_index[: len(nxt_rp.shape)], nxt_index, strict=True)}
      else:
        subst = {spec.out_index[0].uid: row_major_index(nxt_index, nxt_rp.shape)}
      for old, new in zip(spec.out_index[-k_rank:], ep_k_vars, strict=True):
        subst[old.uid] = new
      subst[spec.fold_result.uid] = ep_fold
      cl_ep = Cloner(subst, ep_scope)
      before_defs = defined(spec.before)
      after_uses = {
        x.uid
        for st in ir.walk_stmts(spec.after)
        for e in ir.stmt_exprs(st)
        for x in ir.walk_expr(e)
        if isinstance(x, Var)
      }
      ep_body = []
      if before_defs.keys() & after_uses:
        for v in before_defs.values():
          cl_ep.var(v)
        ep_body.extend(cl_ep.stmt(st) for st in spec.before)
      ep_body.append(
        Assign(ep_fold, Load(gemm_buf, row_major_index((*nxt_index, *ep_k_vars), (*nxt_rp.shape, *k_shape))))
      )
      for v in defined(spec.after).values():
        cl_ep.var(v)
      ep_body.extend(cl_ep.stmt(st) for st in spec.after)
      ep_body.append(ir.ReleaseScope(ep_scope))
      ep_inner = ir.IndexMap(k_shape, ep_k_vars, ep_body, ep_scope, ordered=False, parallel=False, loc=spec.loc)
      fused_map = ir.IndexMap(
        nxt_rp.shape,
        nxt_index,
        [ep_inner, *nxt_cloned, ir.ReleaseScope(fused_scope)],
        fused_scope,
        ordered=False,
        parallel=nxt_rp.parallel,
        loc=nxt_rp.loc,
      )
      lower_rp_fn(sub, fused_map)

    if need_temp:
      sub.emit(ir.Release(gemm_buf))

  if spec.guard is None:
    emit_blas_path(lp)
  else:
    then_blk: list = []
    else_blk: list = []
    emit_blas_path(lp.sub(then_blk, lp.owner))
    else_lp = lp.sub(else_blk, lp.owner)
    fallback_fn(else_lp)
    if fused_rp is not None:
      fused_rp[3](else_lp, fused_rp[0])
    lp.emit(If(spec.guard, then_blk, else_blk))


# ---------------------------------------------------------------------------
# the pass
# ---------------------------------------------------------------------------


def lower_block(
  block: list,
  defs: dict[int, Expr],
  owner: Scope,
  target=None,
  scalar_results=None,
  *,
  tiling: bool = True,
  blas_ctx: _BlasCtx | None = None,
  in_seq_loop: bool = False,
) -> list:
  """``owner`` is the scope whose release covers buffers allocated in ``block``."""
  out: list = []
  blas_active = blas_ctx is not None and blas_ctx.enabled and not blas_ctx.in_parallel
  par_ctx = blas_ctx.parallel_child() if blas_ctx is not None else None

  def _lower_rp_map(sub_lp: Loops, rp_map: ir.IndexMap) -> None:
    rp_map.body[:] = lower_block(
      rp_map.body, defs, rp_map.scope, target, tiling=tiling, blas_ctx=par_ctx if _is_parallel(rp_map) else blas_ctx
    )
    lower_map(sub_lp, rp_map, target=target, in_seq_loop=in_seq_loop)

  idx = 0
  while idx < len(block):
    s = block[idx]
    idx += 1
    final = scalar_results.get(id(s)) if scalar_results else None
    if final is not None and isinstance(s, Assign):
      final.body.append(s)
      continue
    if final is not None and isinstance(s, Store):
      final.body.append(s)
      Loops(out, defs, owner).parallel(ONE, lambda inner, *_: inner.block.extend(final.body), nchunks=ONE)
      out.extend(final.releases)
      continue
    if isinstance(s, ir.IndexTile):
      if blas_active and blas_ctx is not None:
        unwrapped = _unwrap_cache_tile_map(s)
        spec = _match_gemm_index_map(unwrapped, blas_ctx) if unwrapped is not None else None
        if spec is not None:
          fused_match = _try_match_gemm_row_pipeline_fusion(spec, s, block, idx - 1, blas_ctx)
          fused_rp = None
          if fused_match is not None:
            nxt_rp, k_shape, hoist, next_idx, exact_outer = fused_match
            for hs in hoist:
              if isinstance(hs, Assign):
                defs[hs.var.uid] = hs.value
              out.append(hs)
            idx = next_idx
            fused_rp = (nxt_rp, k_shape, exact_outer, _lower_rp_map)
          _emit_cpu_blas_gemm(
            Loops(out, defs, owner),
            spec,
            blas_ctx,
            lambda fb_lp, tile_s=s: lower_tile(fb_lp, tile_s, defs, owner, target),
            fused_rp=fused_rp,
          )
          continue
      lower_tile(Loops(out, defs, owner), s, defs, owner, target)
      continue
    if isinstance(s, ir.IndexScatter):
      s.body[:] = lower_block(
        s.body, defs, s.scope, target, tiling=tiling, blas_ctx=par_ctx if _is_parallel(s) else blas_ctx
      )
      lower_scatter(Loops(out, defs, owner), s, target)
      continue
    if isinstance(s, ir.IndexReduce):
      child_ctx = par_ctx if _is_parallel(s) else blas_ctx
      s.body[:] = lower_block(s.body, defs, s.scope, target, tiling=tiling, blas_ctx=child_ctx)
      s.pre[:] = lower_block(s.pre, defs, s.scope, target, tiling=tiling, blas_ctx=child_ctx)
      scratch = [Scope("fold") for _ in s.folds]
      for f, sc in zip(s.folds, scratch):
        f.combine[:] = lower_block(f.combine, defs, sc, target, tiling=tiling, blas_ctx=child_ctx)
      lower_reduce(Loops(out, defs, owner), s, scratch, final, target=target)
      continue
    if isinstance(s, ir.IndexMap):
      if blas_active and blas_ctx is not None:
        spec = _match_gemm_index_map(s, blas_ctx)
        if spec is not None:
          fused_match = _try_match_gemm_row_pipeline_fusion(spec, s, block, idx - 1, blas_ctx)
          fused_rp = None
          if fused_match is not None:
            nxt_rp, k_shape, hoist, next_idx, exact_outer = fused_match
            for hs in hoist:
              if isinstance(hs, Assign):
                defs[hs.var.uid] = hs.value
              out.append(hs)
            idx = next_idx
            fused_rp = (nxt_rp, k_shape, exact_outer, _lower_rp_map)

          def _fb_map(fb_lp, map_s=s):
            map_s.body[:] = lower_block(
              map_s.body, defs, map_s.scope, target, tiling=tiling, blas_ctx=par_ctx if _is_parallel(map_s) else None
            )
            lower_map(fb_lp, map_s, target=target, in_seq_loop=in_seq_loop)

          _emit_cpu_blas_gemm(Loops(out, defs, owner), spec, blas_ctx, _fb_map, fused_rp=fused_rp)
          continue
      if _try_cpu_row_outer_reduce_map(Loops(out, defs, owner), s, target=target):
        continue
      if _try_cpu_row_outer_loop_map(Loops(out, defs, owner), s, target=target):
        continue
      # A flattened multidimensional reduction becomes a while loop over
      # row fragments. Preserve the shape product before the generic loop
      # estimator loses both extents and can serialize an expensive map.
      inner_work = None
      inner_work_uniform = True
      if (
        (target is None or not target.is_gpu)
        and _is_parallel(s)
        and not s.ordered
        and any(isinstance(t, ir.IndexReduce) and len(t.shape) > 1 for t in s.body)
      ):
        inner_work, inner_work_uniform = _work_info(defs, s.body, s.index)
      if s.warp_reduce is not None:
        for stg in s.warp_reduce.stages:
          if any(isinstance(b, ir.IndexReduce) for b in stg.reduce.body):
            ser_body = [replace(b, parallel=False) if isinstance(b, ir.IndexReduce) else b for b in stg.reduce.body]
            stg.reduce = replace(
              stg.reduce,
              body=lower_block(ser_body, defs, stg.reduce.scope, target, tiling=False, blas_ctx=None),
            )
      s.body[:] = lower_block(
        s.body, defs, s.scope, target, tiling=tiling, blas_ctx=par_ctx if _is_parallel(s) else blas_ctx
      )
      lower_map(
        Loops(out, defs, owner),
        s,
        target=target,
        in_seq_loop=in_seq_loop,
        inner_work=inner_work,
        inner_work_uniform=inner_work_uniform,
      )
      continue
    if isinstance(s, ir.IndexFilter):
      s.body[:] = lower_block(
        s.body, defs, s.scope, target, tiling=tiling, blas_ctx=par_ctx if _is_parallel(s) else blas_ctx
      )
      lower_filter(Loops(out, defs, owner), s, target=target)
      continue
    if isinstance(s, ir.IndexExpand):
      child_ctx = par_ctx if _is_parallel(s) else blas_ctx
      s.count_body[:] = lower_block(s.count_body, defs, s.count_scope, target, tiling=tiling, blas_ctx=child_ctx)
      s.emit_body[:] = lower_block(s.emit_body, defs, s.emit_scope, target, tiling=tiling, blas_ctx=child_ctx)
      lower_expand(Loops(out, defs, owner), s, target)
      continue
    if isinstance(s, ir.IndexScan):
      child_ctx = par_ctx if _is_parallel(s) else blas_ctx
      s.body[:] = lower_block(s.body, defs, s.scope, target, tiling=tiling, blas_ctx=child_ctx)
      s.emit[:] = lower_block(s.emit, defs, s.scope, target, tiling=tiling, blas_ctx=child_ctx)
      scratch = Scope("fold")
      s.fold.combine[:] = lower_block(s.fold.combine, defs, scratch, target, tiling=tiling, blas_ctx=child_ctx)
      lower_scan(Loops(out, defs, owner), s, scratch, target)
      continue
    if isinstance(s, ir.IndexWavefront):
      s.body[:] = lower_block(
        s.body, defs, s.scope, target, tiling=tiling, blas_ctx=par_ctx if _is_parallel(s) else blas_ctx
      )
      lower_wavefront(Loops(out, defs, owner), s, target=target, tiling=tiling)
      continue
    if isinstance(s, If):
      if blas_active and blas_ctx is not None:
        matched_if = _match_gemm_interchanged_if(s, defs, blas_ctx)
        if matched_if is not None:
          spec, tile_acc = matched_if
          if spec.guard is None:
            owner.owned[:] = [v for v in owner.owned if v is not tile_acc]

          def _fb_if(fb_lp, if_s=s):
            if_s.then[:] = lower_block(
              if_s.then, defs, owner, target, tiling=tiling, blas_ctx=None, in_seq_loop=in_seq_loop
            )
            if_s.orelse[:] = lower_block(
              if_s.orelse, defs, owner, target, tiling=tiling, blas_ctx=None, in_seq_loop=in_seq_loop
            )
            fb_lp.emit(if_s)

          _emit_cpu_blas_gemm(Loops(out, defs, owner), spec, blas_ctx, _fb_if)
          continue
      s.then[:] = lower_block(s.then, defs, owner, target, tiling=tiling, blas_ctx=blas_ctx, in_seq_loop=in_seq_loop)
      s.orelse[:] = lower_block(
        s.orelse, defs, owner, target, tiling=tiling, blas_ctx=blas_ctx, in_seq_loop=in_seq_loop
      )
    elif isinstance(s, ParLoop):
      s.body[:] = lower_block(s.body, defs, s.scope, target, tiling=tiling, blas_ctx=par_ctx, in_seq_loop=False)
    elif isinstance(s, (ForRange, While)):
      s.body[:] = lower_block(
        s.body,
        defs,
        s.scope,
        target,
        scalar_results if isinstance(s, ForRange) else None,
        tiling=tiling,
        blas_ctx=blas_ctx,
        in_seq_loop=True,
      )
    out.append(s)
  return out


def _replace_var_in_expr(e: Expr, old_uid: int, new_var: Var) -> Expr:
  if isinstance(e, Var):
    return new_var if e.uid == old_uid else e
  if isinstance(e, ir.Prim):
    return ir.Prim(e.op, tuple(_replace_var_in_expr(a, old_uid, new_var) for a in e.args), e.type)
  if isinstance(e, ir.Cast):
    return ir.Cast(_replace_var_in_expr(e.arg, old_uid, new_var), e.type)
  if isinstance(e, Load):
    return Load(e.buf, _replace_var_in_expr(e.index, old_uid, new_var))
  if isinstance(e, RtCall):
    return RtCall(e.name, tuple(_replace_var_in_expr(a, old_uid, new_var) for a in e.args), e.type, e.pure)
  return e


def _replace_var_in_block(block: list, old_uid: int, new_var: Var) -> None:
  for idx, s in enumerate(block):
    if isinstance(s, Assign):
      block[idx] = Assign(s.var, _replace_var_in_expr(s.value, old_uid, new_var))
    elif isinstance(s, Store):
      block[idx] = Store(
        s.buf,
        _replace_var_in_expr(s.index, old_uid, new_var),
        _replace_var_in_expr(s.value, old_uid, new_var),
        s.atomic,
      )
    elif isinstance(s, ir.Check):
      block[idx] = ir.Check(
        _replace_var_in_expr(s.cond, old_uid, new_var),
        s.err,
        tuple(_replace_var_in_expr(a, old_uid, new_var) for a in s.args),
      )
    elif isinstance(s, Alloc):
      s.count = _replace_var_in_expr(s.count, old_uid, new_var)
    elif isinstance(s, If):
      s.cond = _replace_var_in_expr(s.cond, old_uid, new_var)
      _replace_var_in_block(s.then, old_uid, new_var)
      _replace_var_in_block(s.orelse, old_uid, new_var)
    elif isinstance(s, ForRange):
      s.start = _replace_var_in_expr(s.start, old_uid, new_var)
      s.stop = _replace_var_in_expr(s.stop, old_uid, new_var)
      s.step = _replace_var_in_expr(s.step, old_uid, new_var)
      _replace_var_in_block(s.body, old_uid, new_var)
    elif isinstance(s, While):
      _replace_var_in_block(s.body, old_uid, new_var)
    elif isinstance(s, ParLoop):
      s.total = _replace_var_in_expr(s.total, old_uid, new_var)
      s.nchunks = _replace_var_in_expr(s.nchunks, old_uid, new_var)
      if s.work is not None:
        s.work = _replace_var_in_expr(s.work, old_uid, new_var)
      _replace_var_in_block(s.body, old_uid, new_var)


def _count_var_in_stmts(stmts: list, uid: int) -> int:
  n = 0
  for s in ir.walk_stmts(stmts):
    for e in ir.stmt_exprs(s):
      for x in ir.walk_expr(e):
        if isinstance(x, Var) and x.uid == uid:
          n += 1
  return n


def sink_gpu_scalar_loads(fn: ir.Function, target=None) -> None:
  """Move host scalar loads ``v = buf[idx]`` into consuming GPU ``ParLoop``s when
  every use of ``v`` is inside those loops and ``buf`` is not mutated in between.

  Prevents unnecessary host-side buffer downloads for scalars like
  ``g_tot = g_left[nbins - 1]`` or ``x - x[-1]``."""
  from .analysis import BufferInfo

  # Fast-skip when no block has both a host scalar Load and a plain (non-coop) ParLoop.
  has_scalar_load = False
  has_plain_parloop = False
  for st in ir.walk_stmts(fn.body):
    if isinstance(st, Assign) and isinstance(st.value, Load) and not isinstance(st.var.type, BufType):
      has_scalar_load = True
    elif (
      isinstance(st, ParLoop)
      and st.shared_tile is None
      and st.monoidal_tile is None
      and st.warp_reduce is None
      and st.column_reduce is None
      and st.block_resident is None
      and st.chained_scan is None
      and st.block_reduce is None
      and st.block_filter is None
      and st.block_scatter is None
    ):
      has_plain_parloop = True
    if has_scalar_load and has_plain_parloop:
      break
  if not (has_scalar_load and has_plain_parloop):
    return

  binfo = BufferInfo.analyze(fn)
  max_bufs = 28 if (target is not None and getattr(target, "name", None) == "metal") else None
  def_count: dict[int, int] = {}
  use_count: dict[int, int] = {}
  for s in ir.walk_stmts(fn.body):
    for v in ir.stmt_defs(s):
      def_count[v.uid] = def_count.get(v.uid, 0) + 1
    for e in ir.stmt_exprs(s):
      for x in ir.walk_expr(e):
        if isinstance(x, Var):
          use_count[x.uid] = use_count.get(x.uid, 0) + 1
  for r in fn.results:
    if isinstance(r, Expr):
      for x in ir.walk_expr(r):
        if isinstance(x, Var):
          use_count[x.uid] = use_count.get(x.uid, 0) + 1
    else:
      for name in getattr(type(r), "__dataclass_fields__", ()):
        val = getattr(r, name)
        if isinstance(val, Expr):
          for x in ir.walk_expr(val):
            if isinstance(x, Var):
              use_count[x.uid] = use_count.get(x.uid, 0) + 1
        elif isinstance(val, (tuple, list)):
          for item in val:
            if isinstance(item, Expr):
              for x in ir.walk_expr(item):
                if isinstance(x, Var):
                  use_count[x.uid] = use_count.get(x.uid, 0) + 1

  def _is_pure_invariant_index(e: Expr) -> bool:
    for x in ir.walk_expr(e):
      if isinstance(x, Load):
        return False
      if isinstance(x, RtCall) and not x.pure:
        return False
      if isinstance(x, Var) and def_count.get(x.uid, 0) > 1:
        return False
    return True

  def _touches_buf_or_impure(st: ir.Stmt, buf_uid: int) -> bool:
    written: set[int] = set()
    for sub in ir.walk_stmts([st]):
      if isinstance(sub, Store):
        written.add(sub.buf.uid)
      elif isinstance(sub, ir.Release):
        written.add(sub.var.uid)
      elif isinstance(sub, Assign) and any(
        isinstance(x, RtCall) and not x.pure and x.name not in ("num_chunks", "num_threads", "rng_key")
        for x in ir.walk_expr(sub.value)
      ):
        return True
    return bool(written) and binfo.may_alias({buf_uid}, written)

  def _loop_buf_uids(pl: ParLoop) -> set[int]:
    uids: set[int] = set()
    for sub in ir.walk_stmts(pl.body):
      if isinstance(sub, Store):
        uids.add(sub.buf.uid)
      for e in ir.stmt_exprs(sub):
        for x in ir.walk_expr(e):
          if isinstance(x, Var) and isinstance(x.type, BufType):
            uids.add(x.uid)
    return uids

  def walk_block(block: list) -> None:
    for s in block:
      for b in ir.sub_blocks(s):
        walk_block(b)
    drop: set[int] = set()
    for i, s in enumerate(block):
      if not (isinstance(s, Assign) and isinstance(s.value, Load) and not isinstance(s.var.type, BufType)):
        continue
      v = s.var
      if def_count.get(v.uid, 0) != 1 or use_count.get(v.uid, 0) <= 0:
        continue
      buf = s.value.buf
      idx_e = s.value.index
      if not _is_pure_invariant_index(idx_e):
        continue
      consumers: list[ParLoop] = []
      covered = 0
      for j in range(i + 1, len(block)):
        nxt = block[j]
        if _touches_buf_or_impure(nxt, buf.uid):
          break
        if (
          isinstance(nxt, ParLoop)
          and nxt.shared_tile is None
          and nxt.monoidal_tile is None
          and nxt.warp_reduce is None
          and nxt.column_reduce is None
          and nxt.block_resident is None
          and nxt.chained_scan is None
          and nxt.block_reduce is None
          and nxt.block_filter is None
          and nxt.block_scatter is None
        ):
          hdr_uses = sum(
            1
            for h in (nxt.total, nxt.nchunks, *(() if nxt.work is None else (nxt.work,)))
            for x in ir.walk_expr(h)
            if isinstance(x, Var) and x.uid == v.uid
          )
          if hdr_uses > 0:
            break
          body_uses = _count_var_in_stmts(nxt.body, v.uid)
          if body_uses > 0:
            consumers.append(nxt)
            covered += body_uses
      if consumers and covered == use_count[v.uid]:
        if max_bufs is not None and any(len(_loop_buf_uids(pl) | {buf.uid}) > max_bufs for pl in consumers):
          continue
        drop.add(i)
        for pl in consumers:
          local_v = Var(v.name, v.type)
          _replace_var_in_block(pl.body, v.uid, local_v)
          pl.body.insert(0, Assign(local_v, Load(buf, idx_e)))
    if drop:
      block[:] = [s for i, s in enumerate(block) if i not in drop]

  walk_block(fn.body)


def _mask_expr_key(e: Expr, mi_uid: int | None = None, mj_uid: int | None = None):
  if isinstance(e, Var):
    if e.uid == mi_uid:
      return ("mi",)
    if e.uid == mj_uid:
      return ("mj",)
    return ("v", e.uid)
  if isinstance(e, Const):
    return ("c", e.type, type(e.value), e.value)
  if isinstance(e, ir.Prim):
    return ("p", e.op, e.type, tuple(_mask_expr_key(a, mi_uid, mj_uid) for a in e.args))
  if isinstance(e, ir.Cast):
    return ("t", e.type, _mask_expr_key(e.arg, mi_uid, mj_uid))
  if isinstance(e, Load):
    return ("l", e.buf.uid, _mask_expr_key(e.index, mi_uid, mj_uid))
  return ("o", id(e))


def _emit_mask_tile_cls_stmts(
  mask_buf: Var,
  mask_index: Expr,
  mask_index_vars: tuple[Var, Var],
  m_dim: Expr,
  n_dim: Expr,
  owner: Scope,
  *,
  use_warp_reduce: bool = True,
) -> tuple[list[ir.Stmt], Var, Var, Var]:
  """Build statements that classify every 32x32 sub-tile of a 2D boolean mask into a
  2-bit bitwise-OR monoid table (``int32_t``): bit 0 = has_true, bit 1 = has_false.
  Values: 0=empty, 1=ALL_TRUE, 2=ALL_FALSE, 3=MIXED.

  On CUDA/Metal, attaches a 1-warp-per-tile :class:`WarpRowReducePlan` (32 coalesced
  lanes per 32x32 tile, Direct PTX compatible) while keeping the scalar fallback body."""
  c31 = Const(31, I)
  c32 = Const(32, I)
  c1024 = Const(1024, I)
  ntm = Var("mcls_ntm", I)
  ntn = Var("mcls_ntn", I)
  ntiles = Var("mcls_ntiles", I)
  cls_buf = Var("mask_cls", BufType(Int32))
  owner.owned.append(cls_buf)

  stmts: list[ir.Stmt] = [
    Assign(ntm, idiv(iadd(m_dim, c31), c32)),
    Assign(ntn, idiv(iadd(n_dim, c31), c32)),
    Assign(ntiles, imul(ntm, ntn)),
    Alloc(cls_buf, ntiles),
  ]

  one32 = Const(1, Int32)
  zero32 = Const(0, Int32)
  two32 = Const(2, Int32)
  mi_v, mj_v = mask_index_vars

  def chunk_body(inner: Loops, _chunk, start: Expr, stop: Expr) -> None:
    tid = Var("mtile", I)
    ti = Var("mti", I)
    tj = Var("mtj", I)
    i0 = Var("mi0", I)
    j0 = Var("mj0", I)
    i_end = Var("mi_end", I)
    j_end = Var("mj_end", I)
    has_t = Var("m_has_t", Int32)
    has_f = Var("m_has_f", Int32)
    mi = Var("m_i", I)
    mj = Var("m_j", I)
    idx_e = subst_expr(mask_index, {mi_v.uid: mi, mj_v.uid: mj})
    load_e = Load(mask_buf, idx_e)
    cond_e: Expr = load_e if load_e.type is Bool else cmp("ne", load_e, Const(0, load_e.type))
    inner_j = ForRange(
      mj,
      j0,
      j_end,
      ONE,
      [
        Assign(has_t, ops.select(cond_e, one32, has_t)),
        Assign(has_f, ops.select(cond_e, has_f, one32)),
      ],
      Scope("loop"),
    )
    inner_i = ForRange(mi, i0, i_end, ONE, [inner_j], Scope("loop"))
    bits_e = ops.prim("add", (has_t, ops.prim("mul", (has_f, two32), Int32)), Int32)
    tile_blk: list[ir.Stmt] = [
      Assign(ti, idiv(tid, ntn)),
      Assign(tj, ops.prim("mod", (tid, ntn), I)),
      Assign(i0, imul(ti, c32)),
      Assign(j0, imul(tj, c32)),
      Assign(i_end, imin(iadd(i0, c32), m_dim)),
      Assign(j_end, imin(iadd(j0, c32), n_dim)),
      Assign(has_t, zero32),
      Assign(has_f, zero32),
      inner_i,
      Store(cls_buf, tid, bits_e),
    ]
    inner.emit(ForRange(tid, start, stop, ONE, tile_blk, Scope("loop")))

  par_blk: list[ir.Stmt] = []
  Loops(par_blk, {}, owner).parallel(ntiles, chunk_body, kind="map")
  if use_warp_reduce:
    w_ti = Var("wmti", I)
    w_tj = Var("wmtj", I)
    w_k = Var("wmk", I)
    w_i0 = Var("wmi0", I)
    w_j0 = Var("wmj0", I)
    w_ie = Var("wmie", I)
    w_je = Var("wmje", I)
    w_area = Var("wmarea", Int32)
    w_mi = Var("wmi", I)
    w_mj = Var("wmj", I)
    w_si = Var("wmsi", I)
    w_sj = Var("wmsj", I)
    w_inb = Var("wminb", Bool)
    w_val = Var("wmval", Int32)
    w_a = Var("wma", Int32)
    w_b = Var("wmb", Int32)
    w_cnt = Var("wmcnt", Int32)
    w_ht = Var("wmht", Int32)
    w_hf = Var("wmhf", Int32)
    w_idx_e = subst_expr(mask_index, {mi_v.uid: w_si, mj_v.uid: w_sj})
    w_load = Load(mask_buf, w_idx_e)
    w_cond: Expr = w_load if w_load.type is Bool else cmp("ne", w_load, Const(0, w_load.type))
    w_before: list[ir.Stmt] = [
      Assign(w_i0, imul(w_ti, c32)),
      Assign(w_j0, imul(w_tj, c32)),
      Assign(w_ie, imin(iadd(w_i0, c32), m_dim)),
      Assign(w_je, imin(iadd(w_j0, c32), n_dim)),
      Assign(w_area, cast(imul(isub(w_ie, w_i0), isub(w_je, w_j0)), Int32)),
    ]
    w_red_body: list[ir.Stmt] = [
      Assign(w_mi, iadd(w_i0, idiv(w_k, c32))),
      Assign(w_mj, iadd(w_j0, ops.prim("mod", (w_k, c32), I))),
      Assign(w_inb, ops.land(cmp("lt", w_mi, m_dim), cmp("lt", w_mj, n_dim))),
      Assign(w_si, imin(w_mi, isub(m_dim, ONE))),
      Assign(w_sj, imin(w_mj, isub(n_dim, ONE))),
      Assign(w_val, ops.select(ops.land(w_inb, w_cond), one32, zero32)),
    ]
    w_fold = Fold(
      result=w_cnt,
      op="add",
      value=w_val,
      init=zero32,
      a=w_a,
      b=w_b,
      combine=[],
      combined=ops.prim("add", (w_a, w_b), Int32),
    )
    w_red = IndexReduce((c1024,), (w_k,), w_red_body, [w_fold], Scope("loop"), owner)
    w_after: list[ir.Stmt] = [
      Assign(w_ht, ops.select(cmp("gt", w_cnt, zero32), one32, zero32)),
      Assign(w_hf, ops.select(cmp("lt", w_cnt, w_area), two32, zero32)),
      Store(cls_buf, iadd(imul(w_ti, ntn), w_tj), ops.prim("add", (w_ht, w_hf), Int32)),
    ]
    w_plan = WarpRowReducePlan(
      shape=(ntm, ntn),
      index=(w_ti, w_tj),
      k_dim=c1024,
      stages=[WarpRowStage(before=w_before, reduce=w_red, after=w_after, broadcast_vars=[])],
      epilogue=None,
    )
    for ps in par_blk:
      if isinstance(ps, ParLoop):
        ps.warp_reduce = w_plan
        break
  stmts.append(If(cmp("gt", ntiles, ZERO), par_blk, []))
  return stmts, cls_buf, ntm, ntn


def attach_mask_tile_cls(fn: ir.Function, target=None) -> bool:
  """Precompute and reuse compact 32x32 2-bit tile-classification tables for 2D
  batch-invariant boolean masks used by GPU ``flash_monoid`` / ``flash_monoid_bwd``
  kernels, enabling zero-load skips of all-false tiles and branchless inner loops
  on all-true tiles for arbitrary user-supplied 2D masks.

  When ``fn`` has outlined subfunctions (``fn.subfunctions``), read-only parameter
  masks used inside subfunctions are hoisted to ``fn`` and passed as extra
  parameters so all repeated layers share a single precomputed table."""
  from .analysis import BufferInfo

  use_warp_reduce = target is None or target.kind in ("cuda", "metal")
  changed = False

  def _find_eligible_plans(stmt: ir.Stmt) -> list[ir.MonoidalTilePlan]:
    """Return eligible MonoidalTilePlans owned directly by ``stmt`` (either a
    ``ParLoop`` or a single-branch tile guard ``If(total_tiles > 0, [..., ParLoop], [])``)."""
    cands: list[ParLoop] = []
    if isinstance(stmt, ParLoop):
      cands.append(stmt)
    elif isinstance(stmt, If) and not stmt.orelse:
      for sub in stmt.then:
        if isinstance(sub, ParLoop):
          cands.append(sub)
    out: list[ir.MonoidalTilePlan] = []
    for pl in cands:
      plan = pl.monoidal_tile
      if plan is None or plan.kind not in ("flash_monoid", "flash_monoid_bwd"):
        continue
      if plan.mask_buf is None or plan.mask_index is None or plan.mask_fill is None or plan.mask_index_vars is None:
        continue
      if plan.tile_false_guard is not None or plan.tile_true_guard is not None:
        continue
      if "j_start" in plan.aux_exprs or "j_end" in plan.aux_exprs or "mask_tile_cls_buf" in plan.aux_exprs:
        continue
      batch_uids = {bv.uid for bv in plan.batch_index}
      if batch_uids and any(isinstance(x, Var) and x.uid in batch_uids for x in ir.walk_expr(plan.mask_index)):
        continue
      out.append(plan)
    return out

  # Fast-skip when neither fn nor any outlined subfunction has an eligible masked MonoidalTilePlan.
  has_any_eligible = any(
    _find_eligible_plans(st) for blk in (fn.body, *(sub.body for sub in fn.subfunctions)) for st in ir.walk_stmts(blk)
  )
  if not has_any_eligible:
    return False

  # Pre-scan subfunctions for written param indices and hoistable read-only mask plans.
  sub_written_params: list[set[int] | None] = []
  # Per subfunction: list of (mask_buf_pidx, mask_index_template, mask_index_vars, m_dim_template, n_dim_template)
  sub_hoisted_reqs: list[list[tuple[int, Expr, tuple[Var, Var], Expr, Expr]]] = []
  for sub in fn.subfunctions:
    param_idx_by_uid = {p.uid: idx for idx, p in enumerate(sub.params)}
    sub_binfo = BufferInfo.analyze(sub)
    written_bufs: set[int] = set()
    unknown_w = False
    for st in ir.walk_stmts(sub.body):
      if isinstance(st, Store):
        written_bufs.add(st.buf.uid)
      elif isinstance(st, ir.Release):
        written_bufs.add(st.var.uid)
      else:
        for e in ir.stmt_exprs(st):
          for x in ir.walk_expr(e):
            if isinstance(x, RtCall) and not x.pure and x.name not in ("num_chunks", "num_threads", "rng_key"):
              unknown_w = True
    if unknown_w:
      sub_written_params.append(None)
    else:
      w_pidx = {
        idx
        for idx, p in enumerate(sub.params)
        if isinstance(p.type, BufType) and sub_binfo.may_alias({p.uid}, written_bufs)
      }
      sub_written_params.append(w_pidx)

    reqs: list[tuple[int, Expr, tuple[Var, Var], Expr, Expr]] = []
    hoist_groups: dict[tuple, tuple[Var, Var, Var]] = {}
    if not unknown_w:
      w_pidx_set = sub_written_params[-1]
      assert w_pidx_set is not None
      for st in ir.walk_stmts(sub.body):
        for plan in _find_eligible_plans(st):
          assert plan.mask_buf is not None and plan.mask_index is not None and plan.mask_index_vars is not None
          mb_pidx = param_idx_by_uid.get(plan.mask_buf.uid)
          if mb_pidx is None or mb_pidx in w_pidx_set:
            continue
          mi_v, mj_v = plan.mask_index_vars
          dep_vars = [
            x
            for expr in (plan.mask_index, plan.m_dim, plan.n_dim)
            for x in ir.walk_expr(expr)
            if isinstance(x, Var) and x.uid not in (mi_v.uid, mj_v.uid)
          ]
          if not all(v.uid in param_idx_by_uid for v in dep_vars):
            continue
          gkey = (
            mb_pidx,
            _mask_expr_key(plan.mask_index, mi_v.uid, mj_v.uid),
            _mask_expr_key(plan.m_dim),
            _mask_expr_key(plan.n_dim),
          )
          triple = hoist_groups.get(gkey)
          if triple is None:
            cls_p = Var("mask_cls_p", BufType(Int32))
            ntm_p = Var("mcls_ntm_p", I)
            ntn_p = Var("mcls_ntn_p", I)
            sub.params.extend((cls_p, ntm_p, ntn_p))
            triple = (cls_p, ntm_p, ntn_p)
            hoist_groups[gkey] = triple
            reqs.append((mb_pidx, plan.mask_index, plan.mask_index_vars, plan.m_dim, plan.n_dim))
          plan.aux_exprs["mask_tile_cls_buf"] = triple[0]
          plan.aux_exprs["mask_tile_cls_ntm"] = triple[1]
          plan.aux_exprs["mask_tile_cls_ntn"] = triple[2]
          changed = True
    sub_hoisted_reqs.append(reqs)
    # Handle any remaining non-param mask plans local to `sub`.
    if _attach_local_mask_tile_cls(sub, use_warp_reduce=use_warp_reduce):
      changed = True

  if _attach_local_mask_tile_cls(
    fn,
    use_warp_reduce=use_warp_reduce,
    sub_written_params=sub_written_params,
    sub_hoisted_reqs=sub_hoisted_reqs,
  ):
    changed = True
  return changed


def _attach_local_mask_tile_cls(
  fn: ir.Function,
  *,
  use_warp_reduce: bool = True,
  sub_written_params: list[set[int] | None] | None = None,
  sub_hoisted_reqs: list[list[tuple[int, Expr, tuple[Var, Var], Expr, Expr]]] | None = None,
) -> bool:
  from .analysis import BufferInfo

  changed = False

  def _find_eligible_plans(stmt: ir.Stmt) -> list[ir.MonoidalTilePlan]:
    cands: list[ParLoop] = []
    if isinstance(stmt, ParLoop):
      cands.append(stmt)
    elif isinstance(stmt, If) and not stmt.orelse:
      for sub in stmt.then:
        if isinstance(sub, ParLoop):
          cands.append(sub)
    out: list[ir.MonoidalTilePlan] = []
    for pl in cands:
      plan = pl.monoidal_tile
      if plan is None or plan.kind not in ("flash_monoid", "flash_monoid_bwd"):
        continue
      if plan.mask_buf is None or plan.mask_index is None or plan.mask_fill is None or plan.mask_index_vars is None:
        continue
      if plan.tile_false_guard is not None or plan.tile_true_guard is not None:
        continue
      if "j_start" in plan.aux_exprs or "j_end" in plan.aux_exprs or "mask_tile_cls_buf" in plan.aux_exprs:
        continue
      batch_uids = {bv.uid for bv in plan.batch_index}
      if batch_uids and any(isinstance(x, Var) and x.uid in batch_uids for x in ir.walk_expr(plan.mask_index)):
        continue
      out.append(plan)
    return out

  has_hoisted = bool(sub_hoisted_reqs and any(sub_hoisted_reqs))
  if not has_hoisted and not any(_find_eligible_plans(st) for st in ir.walk_stmts(fn.body)):
    return False

  binfo = BufferInfo.analyze(fn)

  def _stmt_writes_and_defs(stmt: ir.Stmt) -> tuple[set[int] | None, set[int]]:
    writes: set[int] = set()
    defs_set: set[int] = set()
    unknown_write = False
    for sub in ir.walk_stmts([stmt]):
      for v in ir.stmt_defs(sub):
        defs_set.add(v.uid)
      if isinstance(sub, Store):
        writes.add(sub.buf.uid)
      elif isinstance(sub, ir.Release):
        writes.add(sub.var.uid)
      elif isinstance(sub, ir.CallSub):
        if sub_written_params is not None and sub.sub_idx < len(sub_written_params):
          wp = sub_written_params[sub.sub_idx]
          if wp is None:
            unknown_write = True
          else:
            for pidx in wp:
              if pidx < len(sub.args):
                a = sub.args[pidx]
                if isinstance(a, Var) and isinstance(a.type, BufType):
                  writes.add(a.uid)
        else:
          for a in sub.args:
            if isinstance(a, Var) and isinstance(a.type, BufType):
              writes.add(a.uid)
      else:
        for e in ir.stmt_exprs(sub):
          for x in ir.walk_expr(e):
            if isinstance(x, RtCall) and not x.pure and x.name not in ("num_chunks", "num_threads", "rng_key"):
              unknown_write = True
    return (None if unknown_write else writes), defs_set

  def walk_block(block: list[ir.Stmt], owner: Scope) -> None:
    nonlocal changed
    for st in block:
      if isinstance(st, (ForRange, While)):
        walk_block(st.body, st.scope)
      elif isinstance(st, If):
        if st.orelse or not any(isinstance(sub, ParLoop) and sub.monoidal_tile is not None for sub in st.then):
          walk_block(st.then, owner)
          walk_block(st.orelse, owner)

    active: dict[tuple, list] = {}
    inserts_before: dict[int, list[ir.Stmt]] = {}
    releases_after: dict[int, list[ir.Stmt]] = {}

    def _get_or_emit(
      stmt_idx: int,
      mask_buf: Var,
      mask_index: Expr,
      mask_index_vars: tuple[Var, Var],
      m_dim: Expr,
      n_dim: Expr,
    ) -> list:
      nonlocal changed
      mi_v, mj_v = mask_index_vars
      key = (
        mask_buf.uid,
        _mask_expr_key(mask_index, mi_v.uid, mj_v.uid),
        _mask_expr_key(m_dim),
        _mask_expr_key(n_dim),
      )
      entry = active.get(key)
      if entry is None:
        stmts, cls_buf, ntm, ntn = _emit_mask_tile_cls_stmts(
          mask_buf, mask_index, mask_index_vars, m_dim, n_dim, owner, use_warp_reduce=use_warp_reduce
        )
        dep_uids = {
          x.uid
          for expr in (mask_index, m_dim, n_dim)
          for x in ir.walk_expr(expr)
          if isinstance(x, Var) and x.uid not in (mi_v.uid, mj_v.uid)
        }
        inserts_before.setdefault(stmt_idx, []).extend(stmts)
        entry = [cls_buf, ntm, ntn, mask_buf.uid, dep_uids, stmt_idx]
        active[key] = entry
      else:
        entry[5] = stmt_idx
      changed = True
      return entry

    for i, st in enumerate(block):
      plans = _find_eligible_plans(st)
      for plan in plans:
        assert plan.mask_buf is not None and plan.mask_index is not None and plan.mask_index_vars is not None
        entry = _get_or_emit(i, plan.mask_buf, plan.mask_index, plan.mask_index_vars, plan.m_dim, plan.n_dim)
        plan.aux_exprs["mask_tile_cls_buf"] = entry[0]
        plan.aux_exprs["mask_tile_cls_ntm"] = entry[1]
        plan.aux_exprs["mask_tile_cls_ntn"] = entry[2]

      if isinstance(st, ir.CallSub) and sub_hoisted_reqs is not None and st.sub_idx < len(sub_hoisted_reqs):
        reqs = sub_hoisted_reqs[st.sub_idx]
        if reqs:
          sub_fn = fn.subfunctions[st.sub_idx]
          # Original args correspond to prefix of sub_fn.params before the 3*len(reqs) appended params.
          n_orig = len(st.args)
          pmap = {sub_fn.params[pidx].uid: st.args[pidx] for pidx in range(n_orig)}
          extra_args: list[Expr] = []
          for mb_pidx, m_idx_t, m_ivars, m_dim_t, n_dim_t in reqs:
            caller_mb = st.args[mb_pidx]
            assert isinstance(caller_mb, Var)
            caller_m_idx = subst_expr(m_idx_t, pmap)
            caller_m_dim = subst_expr(m_dim_t, pmap)
            caller_n_dim = subst_expr(n_dim_t, pmap)
            entry = _get_or_emit(i, caller_mb, caller_m_idx, m_ivars, caller_m_dim, caller_n_dim)
            extra_args.extend((entry[0], entry[1], entry[2]))
          st.args = (*st.args, *extra_args)

      if active:
        st_writes, st_defs = _stmt_writes_and_defs(st)
        evict = []
        for key, entry in active.items():
          mask_uid = entry[3]
          dep_uids = entry[4]
          if st_writes is None or (st_writes and binfo.may_alias({mask_uid}, st_writes)) or (st_defs & dep_uids):
            evict.append(key)
        for key in evict:
          entry = active.pop(key)
          releases_after.setdefault(entry[5], []).append(ir.Release(entry[0]))

    for entry in active.values():
      releases_after.setdefault(entry[5], []).append(ir.Release(entry[0]))

    if inserts_before or releases_after:
      new_block: list[ir.Stmt] = []
      for i, st in enumerate(block):
        if i in inserts_before:
          new_block.extend(inserts_before[i])
        new_block.append(st)
        if i in releases_after:
          new_block.extend(releases_after[i])
      block[:] = new_block

  walk_block(fn.body, fn.scope)
  return changed


def lower(
  fn: ir.Function,
  target=None,
  *,
  tiling: bool = True,
  blas: bool | None = None,
  coalesce_parloops: bool = True,
  fast_math: bool = False,
  ctx=None,
) -> None:
  """Replace every operator statement of ``fn`` by loops (and CPU BLAS GEMM when enabled)."""
  from .scalar_finalization import plan_scalar_results, promote_gpu_loop_scalars

  if target is not None and target.kind == "cuda":
    promote_gpu_loop_scalars(fn)
    sinks = plan_scalar_results(fn)
  else:
    sinks = None
  blas_ctx: _BlasCtx | None = None
  if _cpu_blas_enabled(fn, target, blas):
    from .analysis import BufferInfo, IndexFacts
    from .analysis_context import current_analysis_context

    if ctx is None:
      active = current_analysis_context()
      if active is not None and active.fn is fn:
        ctx = active
    binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    facts = ctx.index_facts if ctx is not None else IndexFacts.from_function(fn)
    blas_ctx = _BlasCtx(True, binfo, facts, profile=target)
  fn.body[:] = lower_block(fn.body, pure_defs(fn.body), fn.scope, target, sinks, tiling=tiling, blas_ctx=blas_ctx)
  if target is not None and target.is_gpu:
    if not getattr(fn, "_is_subfunction", False):
      attach_mask_tile_cls(fn, target=target)
    sink_gpu_scalar_loads(fn, target)
    from .scalar_finalization import sink_deferred_host_reads

    sink_deferred_host_reads(fn)
  from .coalesce_cpu_parloops import coalesce_cpu_parloops
  from .index_simplify import simplify_lowered_indices
  from .licm import hoist_for_range_invariants
  from .normalize import elim_dominating_pos_checks

  simplify_lowered_indices(fn)
  elim_dominating_pos_checks(fn)
  hoist_for_range_invariants(fn, target=target, fast_math=fast_math)
  if coalesce_parloops:
    coalesce_cpu_parloops(fn, target=target)


__all__ = [
  "PRIVATIZE_MAX",
  "PRIVATIZE_MIN_WORK",
  "Loops",
  "depth",
  "emit_tile_stage",
  "identity",
  "jam_register_tile",
  "lower",
  "lower_block",
  "lower_scatter",
  "lower_tile",
  "outer_expr",
  "pure_defs",
  "row_major_index",
  "work",
]
