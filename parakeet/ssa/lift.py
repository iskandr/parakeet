"""Lift Parakeet's operator IR (``ir.Function``) into 5-op Value-Level SSA IR.

Lifts:
* ``Alloc + IndexMap`` -> :class:`~parakeet.ssa.ir.Map` (with ``TensorGet`` reads)
* ``IndexReduce`` -> :class:`~parakeet.ssa.ir.Reduce`
* ``IndexScan`` (plus optional output ``Alloc``) -> 1D :class:`~parakeet.ssa.ir.Recur`
  with ``offsets = ((-1,),)``
* ``IndexWavefront`` -> N-D :class:`~parakeet.ssa.ir.Recur` with negative causal offsets
* ``IndexFilter`` -> :class:`~parakeet.ssa.ir.Expand` (``is_filter=True``)
* ``IndexExpand`` -> :class:`~parakeet.ssa.ir.Expand` (``is_filter=False``)
* ``IndexScatter`` and ordered indexed-assignment ``IndexMap`` -> :class:`~parakeet.ssa.ir.Scatter`
  (setting ``ordered=True`` whenever ``op="assign"``)
* Pointwise ``Store`` on tracked buffers -> functional :class:`~parakeet.ssa.ir.SetItem`
* Strided/sliced reads -> :class:`~parakeet.ssa.ir.SliceView` + :class:`~parakeet.ssa.ir.TensorGet`
* ``Check`` / ``Assign`` / ``CallSub`` -> ``ssa.Check`` / ``ssa.Const`` / ``ssa.CallSub``
* Any unlifted exotic statement -> :class:`~parakeet.ssa.ir.LegacyStmt` with
  automatic buffer synchronization so every Parakeet program round-trips safely.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ndtypes import BufType, Int64
from ..syntax import ir, ops
from . import ir as ssa
from .ir import (
  RecurInitRegion,
  SetItem,
  SliceView,
  TensorGet,
  TensorType,
  ssa_stmt_reads,
  walk_ssa_expr,
  walk_ssa_stmts,
)


def _row_major_strides(shape: tuple[ir.Expr, ...]) -> tuple[ir.Expr, ...]:
  if not shape:
    return ()
  strides: list[ir.Expr] = [ops.ONE] * len(shape)
  acc: ir.Expr = ops.ONE
  for k in range(len(shape) - 1, -1, -1):
    strides[k] = acc
    if k > 0:
      acc = ops.imul(acc, shape[k]) if not _is_const(acc, 1) else shape[k]
  return tuple(strides)


def _param_strides(p: ir.ArrayParam) -> tuple[ir.Expr, ...]:
  rank = len(p.shape)
  if p.strides is None:
    return _row_major_strides(p.shape)
  if p.stride_axes is not None and len(p.stride_axes) == len(p.strides):
    by_ax = dict(zip(p.stride_axes, p.strides))
    return tuple(by_ax.get(k, ops.ONE) for k in range(rank))
  if len(p.strides) == rank:
    return tuple(p.strides)
  return _row_major_strides(p.shape)


def _strip_empty_release_scope(stmts: list[ir.Stmt]) -> list[ir.Stmt]:
  return [s for s in stmts if not (isinstance(s, ir.ReleaseScope) and not s.scope.owned)]


def _is_const(e: ir.Expr, val: int) -> bool:
  return isinstance(e, ir.Const) and e.value == val


def _expr_uses_var(e: ir.Expr, uids: set[int]) -> bool:
  t = type(e)
  if t is ir.Const or t is ir.Null:
    return False
  if t is ir.Var:
    return e.uid in uids  # type: ignore[union-attr]
  for n in ir.walk_expr(e):
    if type(n) is ir.Var and n.uid in uids:  # type: ignore[union-attr]
      return True
  return False


def _expr_has_impure_rtcall(e: ir.Expr) -> bool:
  t = type(e)
  if t is ir.Const or t is ir.Var or t is ir.Null:
    return False
  for n in ir.walk_expr(e):
    if type(n) is ir.RtCall and not n.pure:  # type: ignore[union-attr]
      return True
  return False


def _stmt_reads_or_writes_bufs(s: ir.Stmt) -> tuple[set[int], set[int]]:
  """Return ``(read_buf_uids, written_buf_uids)`` touched anywhere inside ``s``."""
  reads: set[int] = set()
  writes: set[int] = set()
  for sub in ir.walk_stmts([s]):
    if isinstance(sub, ir.Store):
      writes.add(sub.buf.uid)
    elif isinstance(sub, ir.IndexScatter):
      for u in sub.updates:
        writes.add(u.buf.uid)
        reads.add(u.buf.uid)
    elif isinstance(sub, ir.IndexExpand):
      writes.add(sub.offsets.uid)
      for b, _ in sub.values:
        writes.add(b.uid)
    elif isinstance(sub, ir.IndexFilter):
      writes.add(sub.out.uid)
    elif isinstance(sub, ir.Alloc):
      writes.add(sub.var.uid)
    elif isinstance(sub, ir.Assign) and isinstance(sub.var.type, BufType):
      writes.add(sub.var.uid)
    elif isinstance(sub, ir.CallSub):
      for a in sub.args:
        for n in ir.walk_expr(a):
          if isinstance(n, ir.Var) and isinstance(n.type, BufType):
            reads.add(n.uid)
            writes.add(n.uid)
      for o in sub.outs:
        if isinstance(o.type, BufType):
          writes.add(o.uid)
    for e in ir.stmt_exprs(sub):
      for n in ir.walk_expr(e):
        if isinstance(n, ir.Load):
          reads.add(n.buf.uid)
        elif isinstance(n, ir.RtCall) and not n.pure:
          for a in n.args:
            for an in ir.walk_expr(a):
              if isinstance(an, ir.Var) and isinstance(an.type, BufType):
                reads.add(an.uid)
                writes.add(an.uid)
        elif isinstance(n, ir.Var) and isinstance(n.type, BufType):
          reads.add(n.uid)
  return reads, writes


def _count_var_defs(fn: ir.Function) -> tuple[dict[int, int], dict[int, ir.Expr], set[int]]:
  """Count how many times each ``ir.Var`` is defined, record single-def Assign RHS,
  and identify scalar vars whose definitions are strictly straight-line top-level Assigns."""
  counts: dict[int, int] = {}
  assigns: dict[int, ir.Expr] = {}
  nested_defs: set[int] = set()
  top_assign_uids: set[int] = set()
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      for v in (p.buf, p.offset, *p.shape, *(p.strides or ())):
        counts[v.uid] = counts.get(v.uid, 0) + 1
    else:
      counts[p.uid] = counts.get(p.uid, 0) + 1
  top_ids = {id(s) for s in fn.body}
  for s in ir.walk_stmts(fn.body):
    is_top_pure_scalar_assign = (
      id(s) in top_ids
      and isinstance(s, ir.Assign)
      and not isinstance(s.var.type, BufType)
      and not _expr_has_impure_rtcall(s.value)
    )
    for v in ir.stmt_defs(s):
      counts[v.uid] = counts.get(v.uid, 0) + 1
      if is_top_pure_scalar_assign:
        top_assign_uids.add(v.uid)
      else:
        nested_defs.add(v.uid)
    if isinstance(s, ir.Assign):
      assigns[s.var.uid] = s.value
  single_assigns = {uid: rhs for uid, rhs in assigns.items() if counts.get(uid, 0) == 1}
  top_only_assigns = top_assign_uids - nested_defs
  return counts, single_assigns, top_only_assigns


@dataclass(slots=True)
class _BufState:
  buf_var: ir.Var
  shape: tuple[ir.Expr, ...]
  offset: ir.Expr
  strides: tuple[ir.Expr, ...]
  current_val: ssa.Val
  writable: bool = False
  is_param: bool = False
  disjoint: bool = True
  dirty_ssa: bool = False
  has_backing_alloc: bool = False


class _Lifter:
  def __init__(self, fn: ir.Function) -> None:
    self.fn = fn
    self.def_counts, self.single_assigns, self.top_only_assigns = _count_var_defs(fn)
    self.buf_states: dict[int, _BufState] = {}
    self._dirty_bufs: set[int] = set()
    self.var_to_ssa: dict[int, ssa.Val] = {}
    self.val_to_ir_var: dict[int, ir.Var] = {}
    self.param_tensors: dict[int, ssa.Val] = {}
    self.legacy_bufs: set[int] = set()
    self._ssa_counter = 0

    # Buffers returned in ArrayResult (used to identify return-time Increfs)
    self.result_buf_uids: set[int] = set()
    for r in fn.results:
      if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
        self.result_buf_uids.add(r.buf.uid)

  def _fresh_ssa(self, base: str, ty) -> ssa.Val:
    return ssa.Val(base, ty)

  def _unwrap_ssa_var(self, e: ir.Expr) -> ir.Expr:
    if isinstance(e, ssa.Val) and e.uid in self.val_to_ir_var:
      return self.val_to_ir_var[e.uid]
    return e

  def _expand_affine_terms(self, e: ir.Expr, stop_uids: set[int], depth: int = 0) -> list[ir.Expr]:
    """Flatten nested ``add`` expressions while expanding single-def scalar aliases."""
    if depth > 12:
      return [e]
    e = self._unwrap_ssa_var(e)
    if isinstance(e, ir.Var) and e.uid not in stop_uids and e.uid in self.single_assigns:
      rhs = self.single_assigns[e.uid]
      # Only expand pure integer affine/add/mul definitions (no Loads/RtCalls)
      if not any(isinstance(n, (ir.Load, ir.RtCall)) for n in ir.walk_expr(rhs)):
        if isinstance(rhs, ir.Prim) and rhs.op in ("add", "mul"):
          return self._expand_affine_terms(rhs, stop_uids, depth + 1)
    if isinstance(e, ir.Prim) and e.op == "add" and len(e.args) == 2:
      return self._expand_affine_terms(e.args[0], stop_uids, depth + 1) + self._expand_affine_terms(
        e.args[1], stop_uids, depth + 1
      )
    return [e]

  def _same_expr(self, a: ir.Expr, b: ir.Expr, depth: int = 0) -> bool:
    a = self._unwrap_ssa_var(a)
    b = self._unwrap_ssa_var(b)
    if ir.same(a, b):
      return True
    if depth > 8:
      return False
    # Compare after stripping single-def scalar aliases recursively (no branching duplication)
    if isinstance(a, ir.Var) and a.uid in self.single_assigns:
      return self._same_expr(self.single_assigns[a.uid], b, depth + 1)
    if isinstance(b, ir.Var) and b.uid in self.single_assigns:
      return self._same_expr(a, self.single_assigns[b.uid], depth + 1)
    if isinstance(a, ir.Prim) and isinstance(b, ir.Prim) and a.op == b.op and len(a.args) == len(b.args):
      if all(self._same_expr(x, y, depth + 1) for x, y in zip(a.args, b.args)):
        return True
      if a.op in ("add", "mul") and len(a.args) == 2:
        if self._same_expr(a.args[0], b.args[1], depth + 1) and self._same_expr(a.args[1], b.args[0], depth + 1):
          return True
    return False

  def _split_mul_factors(self, e: ir.Expr, stop_uids: set[int] | None = None) -> tuple[int, list[ir.Expr]]:
    const_prod = 1
    sym: list[ir.Expr] = []
    for f in self._expand_mul_factors(e, stop_uids=stop_uids):
      if isinstance(f, ir.Const) and isinstance(f.value, int) and not isinstance(f.value, bool):
        const_prod *= int(f.value)
      else:
        sym.append(f)
    return const_prod, sym

  def _same_mul_expr(self, a: ir.Expr, b: ir.Expr) -> bool:
    if self._same_expr(a, b):
      return True
    ac, asym = self._split_mul_factors(a)
    bc, bsym = self._split_mul_factors(b)
    if ac == 0 or bc == 0:
      return ac == 0 and bc == 0
    if ac != bc or len(asym) != len(bsym):
      return False
    rem = list(bsym)
    for af in asym:
      matched = -1
      for idx_r, bf in enumerate(rem):
        if self._same_expr(af, bf):
          matched = idx_r
          break
      if matched < 0:
        return False
      rem.pop(matched)
    return True

  def _strip_offset(self, terms: list[ir.Expr], offset: ir.Expr) -> list[ir.Expr] | None:
    if _is_const(offset, 0):
      return list(terms)
    for i, t in enumerate(terms):
      if self._same_expr(t, offset):
        return terms[:i] + terms[i + 1 :]
    return None

  def _sum_terms(self, terms: list[ir.Expr]) -> ir.Expr:
    if not terms:
      return ops.ZERO
    acc = terms[0]
    for t in terms[1:]:
      acc = ops.iadd(acc, t)
    return acc

  def _extract_stride_factor(
    self, terms: list[ir.Expr], stride: ir.Expr, stop_uids: set[int] | None = None
  ) -> tuple[ir.Expr, list[ir.Expr]] | None:
    """Find a term matching ``c * stride`` or ``stride * c`` and return ``(c, remaining_terms)``."""
    # Pass 1: direct binary product `a * stride` or `stride * b` (handles multi-level stride aliases)
    for i, t in enumerate(terms):
      cand = self._unwrap_ssa_var(t)
      if (
        isinstance(cand, ir.Var)
        and (stop_uids is None or cand.uid not in stop_uids)
        and cand.uid in self.single_assigns
      ):
        rhs = self.single_assigns[cand.uid]
        if isinstance(rhs, ir.Prim) and rhs.op == "mul":
          cand = rhs
      if isinstance(cand, ir.Prim) and cand.op == "mul" and len(cand.args) == 2:
        a, b = cand.args
        if self._same_mul_expr(b, stride):
          return a, terms[:i] + terms[i + 1 :]
        if self._same_mul_expr(a, stride):
          return b, terms[:i] + terms[i + 1 :]
    # Pass 2: general associative multiplicative extraction (e.g. `(c * d1) * d2` vs `stride = d1 * d2`)
    sc, ssym = self._split_mul_factors(stride)
    if sc == 0 or (sc == 1 and not ssym):
      return None
    for i, t in enumerate(terms):
      tc, tsym = self._split_mul_factors(t, stop_uids=stop_uids)
      if tc == 0 or tc % sc != 0 or len(tsym) <= len(ssym):
        continue
      rem_sym = list(tsym)
      ok = True
      for sf in ssym:
        matched = -1
        for idx_r, tf in enumerate(rem_sym):
          if self._same_expr(sf, tf):
            matched = idx_r
            break
        if matched < 0:
          ok = False
          break
        rem_sym.pop(matched)
      if ok and rem_sym:
        rem_const = tc // sc
        factors: list[ir.Expr] = []
        if rem_const != 1:
          factors.append(ir.Const(rem_const, Int64))
        factors.extend(rem_sym)
        acc = factors[0]
        for f in factors[1:]:
          acc = ops.imul(acc, f)
        return acc, terms[:i] + terms[i + 1 :]
    return None

  def _decompose_coords(
    self,
    idx_expr: ir.Expr,
    st: _BufState,
    loop_vars: set[int] | None = None,
  ) -> tuple[ir.Expr, ...] | None:
    """Decompose flat buffer index ``idx_expr`` into N-D coordinates for ``st``, or ``None``."""
    rank = len(st.shape)
    if rank == 0:
      return ()
    stop = set(loop_vars or ())
    if isinstance(st.offset, ir.Var):
      stop.add(st.offset.uid)
    for s in st.strides:
      s_u = self._unwrap_ssa_var(s)
      if isinstance(s_u, ir.Var):
        stop.add(s_u.uid)

    terms = self._expand_affine_terms(idx_expr, stop)
    rem = self._strip_offset(terms, st.offset)
    if rem is None:
      # Fallback: if offset is 0 we already returned; otherwise cannot safely strip offset
      return None
    rem = [t for t in rem if not _is_const(t, 0)]

    if rank == 1:
      stride0 = st.strides[0]
      if _is_const(stride0, 1):
        return (self._sum_terms(rem),)
      found = self._extract_stride_factor(rem, stride0, stop_uids=stop)
      if found is not None and not found[1]:
        return (found[0],)
      if not rem and _is_const(st.shape[0], 1):
        return (ops.ZERO,)
      return None

    # N-D decomposition (rank >= 2): match non-unit strides first (largest stride product first),
    # then unit-stride axes (distinguishing singleton shape==1 axes from non-singleton axes).
    coords: list[ir.Expr | None] = [None] * rank
    unit_axes: list[int] = []
    non_unit_axes: list[int] = []
    for ax in range(rank):
      if _is_const(st.strides[ax], 1):
        unit_axes.append(ax)
      else:
        non_unit_axes.append(ax)
    non_unit_axes.sort(key=lambda ax: len(self._expand_mul_factors(st.strides[ax])), reverse=True)
    cur_rem = list(rem)
    for ax in non_unit_axes:
      found = self._extract_stride_factor(cur_rem, st.strides[ax], stop_uids=stop)
      if found is not None:
        coords[ax], cur_rem = found
      elif _is_const(st.shape[ax], 1):
        coords[ax] = ops.ZERO
      else:
        return None
    nonsingleton_unit = [ax for ax in unit_axes if not _is_const(st.shape[ax], 1)]
    singleton_unit = [ax for ax in unit_axes if _is_const(st.shape[ax], 1)]
    for ax in singleton_unit:
      coords[ax] = ops.ZERO
    if len(nonsingleton_unit) == 1:
      coords[nonsingleton_unit[0]] = self._sum_terms(cur_rem)
    elif len(nonsingleton_unit) == 0:
      if not cur_rem:
        pass
      elif len(singleton_unit) == 1:
        coords[singleton_unit[0]] = self._sum_terms(cur_rem)
      else:
        return None
    else:
      return None
    if any(c is None for c in coords):
      return None
    return tuple(coords)  # type: ignore[arg-type]

  def _check_row_major_index(self, idx_expr: ir.Expr, indices: tuple[ir.Var, ...], shape: tuple[ir.Expr, ...]) -> bool:
    """Return True if ``idx_expr`` equals row-major flat index of ``indices`` in ``shape``."""
    rank = len(shape)
    if len(indices) != rank:
      return False
    strides = _row_major_strides(shape)
    stop = {v.uid for v in indices}
    rem = [t for t in self._expand_affine_terms(idx_expr, stop) if not _is_const(t, 0)]
    if rank == 0:
      return not rem
    order = sorted(
      range(rank),
      key=lambda k: (not _is_const(strides[k], 1), len(self._expand_mul_factors(strides[k]))),
      reverse=True,
    )
    for k in order:
      idx_v = indices[k]
      st_k = strides[k]
      matched_pos = -1
      if _is_const(st_k, 1):
        for pos, t in enumerate(rem):
          t_u = self._unwrap_ssa_var(t)
          if isinstance(t_u, ir.Var) and t_u.uid == idx_v.uid:
            matched_pos = pos
            break
      else:
        for pos, t in enumerate(rem):
          found = self._extract_stride_factor([t], st_k, stop_uids=stop)
          if found is not None:
            c = self._unwrap_ssa_var(found[0])
            if isinstance(c, ir.Var) and c.uid == idx_v.uid:
              matched_pos = pos
              break
      if matched_pos >= 0:
        rem.pop(matched_pos)
      elif not _is_const(shape[k], 1):
        return False
    return not rem

  def _lift_expr(
    self,
    e: ir.Expr,
    *,
    loop_vars: set[int] | None = None,
    hoist_block: list[ssa.Stmt] | None = None,
    loop_shape: tuple[ir.Expr, ...] | None = None,
    loop_indices: tuple[ir.Var, ...] | None = None,
    slice_cache: dict[tuple[int, str], ssa.Val] | None = None,
  ) -> ir.Expr:
    """Rewrite an ``ir.Expr`` replacing tracked ``ir.Load``s with ``TensorGet`` and lifted scalar vars with ``ssa.Val``."""
    t = type(e)
    if t is ir.Const or t is ir.Null or t is ssa.Val:
      return e
    if t is ir.Var:
      sv = self.var_to_ssa.get(e.uid)  # type: ignore[union-attr]
      return sv if sv is not None else e
    if t is ir.Load:
      st = self.buf_states.get(e.buf.uid)  # type: ignore[union-attr]
      if st is not None:
        coords = self._decompose_coords(e.index, st, loop_vars=loop_vars)  # type: ignore[union-attr]
        if coords is not None:
          lifted_coords = tuple(
            self._lift_expr(
              c,
              loop_vars=loop_vars,
              hoist_block=hoist_block,
              loop_shape=loop_shape,
              loop_indices=loop_indices,
              slice_cache=slice_cache,
            )
            for c in coords
          )
          # Detect 1D slice view pattern: coords == (start + idx,) where start is loop-invariant
          if (
            len(lifted_coords) == 1
            and hoist_block is not None
            and loop_indices is not None
            and loop_shape is not None
            and len(loop_indices) == 1
            and type(lifted_coords[0]) is ir.Prim
            and lifted_coords[0].op == "add"  # type: ignore[union-attr]
            and len(lifted_coords[0].args) == 2  # type: ignore[union-attr]
          ):
            a0, a1 = lifted_coords[0].args  # type: ignore[union-attr]
            idx_v = loop_indices[0]
            start_e: ir.Expr | None = None
            if type(a1) is ir.Var and a1.uid == idx_v.uid and not _expr_uses_var(a0, {idx_v.uid}):  # type: ignore[union-attr]
              start_e = a0
            elif type(a0) is ir.Var and a0.uid == idx_v.uid and not _expr_uses_var(a1, {idx_v.uid}):  # type: ignore[union-attr]
              start_e = a1
            if start_e is not None:
              cache_key = (st.current_val.uid, ir.fmt_expr(start_e))
              if slice_cache is not None and cache_key in slice_cache:
                sv = slice_cache[cache_key]
              else:
                len_e = loop_shape[0]
                stop_e = ops.iadd(start_e, len_e)
                sv = self._fresh_ssa(f"{st.buf_var.name}_slice", TensorType(st.current_val.dtype, (len_e,)))
                hoist_block.append(
                  SliceView(
                    result=sv,
                    base=st.current_val,
                    starts=(start_e,),
                    stops=(stop_e,),
                    steps=(ops.ONE,),
                    view_of=st.current_val,
                  )
                )
                if slice_cache is not None:
                  slice_cache[cache_key] = sv
              return TensorGet(sv, (idx_v,))
          return TensorGet(st.current_val, lifted_coords)
      # Fallback: keep ir.Load with lifted index
      new_idx = self._lift_expr(
        e.index,  # type: ignore[union-attr]
        loop_vars=loop_vars,
        hoist_block=hoist_block,
        loop_shape=loop_shape,
        loop_indices=loop_indices,
        slice_cache=slice_cache,
      )
      return e if new_idx is e.index else ir.Load(e.buf, new_idx)  # type: ignore[union-attr]
    if t is ir.Prim:
      old_args = e.args  # type: ignore[union-attr]
      new_args = tuple(
        self._lift_expr(
          a,
          loop_vars=loop_vars,
          hoist_block=hoist_block,
          loop_shape=loop_shape,
          loop_indices=loop_indices,
          slice_cache=slice_cache,
        )
        for a in old_args
      )
      if all(a is b for a, b in zip(new_args, old_args)):
        return e
      return ir.Prim(e.op, new_args, e.type)  # type: ignore[union-attr]
    if t is ir.Cast:
      new_arg = self._lift_expr(
        e.arg,  # type: ignore[union-attr]
        loop_vars=loop_vars,
        hoist_block=hoist_block,
        loop_shape=loop_shape,
        loop_indices=loop_indices,
        slice_cache=slice_cache,
      )
      return e if new_arg is e.arg else ir.Cast(new_arg, e.type)  # type: ignore[union-attr]
    if t is ir.RtCall:
      old_args = e.args  # type: ignore[union-attr]
      new_args = tuple(
        self._lift_expr(
          a,
          loop_vars=loop_vars,
          hoist_block=hoist_block,
          loop_shape=loop_shape,
          loop_indices=loop_indices,
          slice_cache=slice_cache,
        )
        for a in old_args
      )
      if all(a is b for a, b in zip(new_args, old_args)):
        return e
      return ir.RtCall(e.name, new_args, e.type, e.pure)  # type: ignore[union-attr]
    return e

  def _sync_buf(self, buf_uid: int, out: list[ssa.Stmt]) -> None:
    st = self.buf_states.get(buf_uid)
    if st is not None and st.dirty_ssa:
      out.append(
        ssa.BridgeToBuf(
          st.current_val,
          st.buf_var,
          offset=st.offset,
          strides=st.strides,
          define_buf=not st.has_backing_alloc,
        )
      )
      st.dirty_ssa = False
      self._dirty_bufs.discard(buf_uid)
      st.has_backing_alloc = True

  def _rebridge_buf(self, buf_uid: int, out: list[ssa.Stmt]) -> None:
    st = self.buf_states.get(buf_uid)
    if st is not None:
      nv = self._fresh_ssa(f"{st.buf_var.name}_v", TensorType(st.buf_var.type.elt, st.shape))
      out.append(ssa.BridgeFromBuf(nv, st.buf_var, offset=st.offset, strides=st.strides, writable=st.writable))
      st.current_val = nv
      st.dirty_ssa = False
      self._dirty_bufs.discard(buf_uid)

  def _sync_for_expr(self, e: ir.Expr, out: list[ssa.Stmt]) -> None:
    """Ensure every raw buffer reference (``ir.Load`` or ``BufType`` ``ir.Var``) in ``e`` is synced."""
    dirty = self._dirty_bufs
    if not dirty:
      return
    t = type(e)
    if t is ir.Const or t is ir.Null or t is ssa.Val:
      return
    if t is ir.Var:
      if e.uid in dirty:  # type: ignore[union-attr]
        self._sync_buf(e.uid, out)  # type: ignore[union-attr]
      return
    for n in walk_ssa_expr(e):
      nt = type(n)
      if nt is ir.Load:
        if n.buf.uid in dirty:  # type: ignore[union-attr]
          self._sync_buf(n.buf.uid, out)  # type: ignore[union-attr]
          if not dirty:
            return
      elif nt is ir.Var and n.uid in dirty:  # type: ignore[union-attr]
        self._sync_buf(n.uid, out)  # type: ignore[union-attr]
        if not dirty:
          return

  def _sync_for_stmts(self, stmts: list[ssa.Stmt], out: list[ssa.Stmt]) -> None:
    """Ensure every raw buffer reference anywhere inside ``stmts`` (recursively) is synced in ``out``."""
    if not self._dirty_bufs:
      return
    for sub in walk_ssa_stmts(stmts):
      if not self._dirty_bufs:
        return
      if type(sub) is ssa.LegacyStmt:
        reads, writes = _stmt_reads_or_writes_bufs(sub.stmt)  # type: ignore[union-attr]
        for buid in sorted((reads | writes) & self._dirty_bufs):
          self._sync_buf(buid, out)
      else:
        for ex in ssa_stmt_reads(sub):
          self._sync_for_expr(ex, out)
          if not self._dirty_bufs:
            return
        if type(sub) is ssa.Reduce:
          for f in sub.folds:  # type: ignore[union-attr]
            for cst in f.combine:
              reads, writes = _stmt_reads_or_writes_bufs(cst)
              for buid in sorted((reads | writes) & self._dirty_bufs):
                self._sync_buf(buid, out)
        elif type(sub) is ssa.Recur and sub.scan_fold is not None:  # type: ignore[union-attr]
          for cst in sub.scan_fold.combine:  # type: ignore[union-attr]
            reads, writes = _stmt_reads_or_writes_bufs(cst)
            for buid in sorted((reads | writes) & self._dirty_bufs):
              self._sync_buf(buid, out)

  def _expand_mul_factors(self, e: ir.Expr, stop_uids: set[int] | None = None, depth: int = 0) -> list[ir.Expr]:
    if depth > 12:
      return [e]
    e = self._unwrap_ssa_var(e)
    if isinstance(e, ir.Var) and (stop_uids is None or e.uid not in stop_uids) and e.uid in self.single_assigns:
      rhs = self.single_assigns[e.uid]
      if not any(isinstance(n, (ir.Load, ir.RtCall)) for n in ir.walk_expr(rhs)):
        if isinstance(rhs, ir.Prim) and rhs.op == "mul":
          return self._expand_mul_factors(rhs, stop_uids, depth + 1)
        if isinstance(rhs, (ir.Const, ir.Var)):
          return self._expand_mul_factors(rhs, stop_uids, depth + 1)
    if isinstance(e, ir.Prim) and e.op == "mul" and len(e.args) == 2:
      return self._expand_mul_factors(e.args[0], stop_uids, depth + 1) + self._expand_mul_factors(
        e.args[1], stop_uids, depth + 1
      )
    return [e]

  def _alloc_count_matches_shape(self, count: ir.Expr, shape: tuple[ir.Expr, ...]) -> bool:
    """Return True iff ``count`` is provably equal to the flat product of ``shape``."""
    if not shape:
      return _is_const(count, 1)
    c_const = 1
    c_sym: list[ir.Expr] = []
    for f in self._expand_mul_factors(count):
      if isinstance(f, ir.Const) and isinstance(f.value, int) and not isinstance(f.value, bool):
        c_const *= int(f.value)
      else:
        c_sym.append(f)
    s_const = 1
    s_sym: list[ir.Expr] = []
    for d in shape:
      for f in self._expand_mul_factors(d):
        if isinstance(f, ir.Const) and isinstance(f.value, int) and not isinstance(f.value, bool):
          s_const *= int(f.value)
        else:
          s_sym.append(f)
    if c_const == 0 or s_const == 0:
      return c_const == 0 and s_const == 0
    if c_const != s_const or len(c_sym) != len(s_sym):
      return False
    rem = list(s_sym)
    for cf in c_sym:
      matched = -1
      for idx_r, sf in enumerate(rem):
        if self._same_expr(cf, sf):
          matched = idx_r
          break
      if matched < 0:
        return False
      rem.pop(matched)
    return True

  def _lift_fold(
    self,
    f: ir.Fold,
    *,
    loop_vars: set[int],
    hoist_block: list[ssa.Stmt] | None,
    loop_shape: tuple[ir.Expr, ...] | None,
    loop_indices: tuple[ir.Var, ...] | None,
    slice_cache: dict[tuple[int, str], ssa.Val] | None,
  ) -> ir.Fold:
    def lx(expr: ir.Expr) -> ir.Expr:
      return self._lift_expr(
        expr,
        loop_vars=loop_vars,
        hoist_block=hoist_block,
        loop_shape=loop_shape,
        loop_indices=loop_indices,
        slice_cache=slice_cache,
      )

    # Note: fold.combine is pure scalar statements (usually empty or Assign/If over a, b)
    # Keep fold.combine as ir.Stmt (substituting lifted scalar vars if any)
    new_combine = [self._lift_legacy_stmt_exprs(st, loop_vars=loop_vars) for st in f.combine]
    new_carries = [
      ir.Carry(
        result=c.result,
        value=lx(c.value),
        a=c.a,
        b=c.b,
        combined=lx(c.combined),
        init=None if c.init is None else self._lift_expr(c.init),
      )
      for c in f.carries
    ]
    return ir.Fold(
      result=f.result,
      value=lx(f.value),
      a=f.a,
      b=f.b,
      combine=new_combine,
      combined=lx(f.combined),
      init=None if f.init is None else self._lift_expr(f.init),
      op=f.op,
      empty=f.empty,
      carries=new_carries,
    )

  def _lift_legacy_fold_exprs(self, f: ir.Fold, bound: frozenset[int]) -> ir.Fold:
    sx = lambda expr, b=bound: self._subst_scalar_vars(expr, b)  # noqa: E731
    comb_bound = bound | {f.a.uid, f.b.uid, *(c.a.uid for c in f.carries), *(c.b.uid for c in f.carries)}
    new_combine, comb_bound = self._lift_legacy_block_exprs(f.combine, comb_bound)
    new_carries = [
      ir.Carry(
        result=c.result,
        value=sx(c.value),
        a=c.a,
        b=c.b,
        combined=self._subst_scalar_vars(c.combined, comb_bound),
        init=None if c.init is None else sx(c.init),
      )
      for c in f.carries
    ]
    return ir.Fold(
      result=f.result,
      value=sx(f.value),
      a=f.a,
      b=f.b,
      combine=new_combine,
      combined=self._subst_scalar_vars(f.combined, comb_bound),
      init=None if f.init is None else sx(f.init),
      op=f.op,
      empty=f.empty,
      carries=new_carries,
    )

  def _lift_legacy_block_exprs(
    self, stmts: list[ir.Stmt], bound: frozenset[int]
  ) -> tuple[list[ir.Stmt], frozenset[int]]:
    """Scope-aware substitution of lifted scalar ``ssa.Val``s across a legacy ``ir.Stmt`` block."""
    cur_bound = bound
    out: list[ir.Stmt] = []
    for st in stmts:
      new_st, cur_bound = self._lift_legacy_stmt_with_bound(st, cur_bound)
      out.append(new_st)
    return out, cur_bound

  def _lift_legacy_stmt_with_bound(self, s: ir.Stmt, bound: frozenset[int]) -> tuple[ir.Stmt, frozenset[int]]:
    """Scope-aware substitution of lifted scalar ``ssa.Val``s inside any legacy ``ir.Stmt``."""
    sx = lambda expr, b=bound: self._subst_scalar_vars(expr, b)  # noqa: E731
    if isinstance(s, ir.Assign):
      return ir.Assign(s.var, sx(s.value)), bound | {s.var.uid}
    if isinstance(s, ir.Alloc):
      return ir.Alloc(s.var, sx(s.count), s.zero, s.stack), bound | {s.var.uid}
    if isinstance(s, ir.Store):
      return ir.Store(s.buf, sx(s.index), sx(s.value), s.atomic), bound
    if isinstance(s, ir.Incref):
      return ir.Incref(sx(s.buf)), bound
    if isinstance(s, ir.Check):
      return ir.Check(sx(s.cond), s.err, tuple(sx(a) for a in s.args)), bound
    if isinstance(s, ir.CallSub):
      return ir.CallSub(s.sub_idx, tuple(sx(a) for a in s.args), s.outs, s.slot_base), bound | {v.uid for v in s.outs}
    if isinstance(s, ir.If):
      new_then, then_b = self._lift_legacy_block_exprs(s.then, bound)
      new_else, else_b = self._lift_legacy_block_exprs(s.orelse, bound)
      return ir.If(sx(s.cond), new_then, new_else), then_b | else_b
    if isinstance(s, ir.ForRange):
      body_b = bound | {s.var.uid}
      new_body, after_b = self._lift_legacy_block_exprs(s.body, body_b)
      return (
        ir.ForRange(s.var, sx(s.start), sx(s.stop), sx(s.step), new_body, s.scope, s.simd, s.reduction),
        bound | (after_b - {s.var.uid}),
      )
    if isinstance(s, ir.While):
      new_body, after_b = self._lift_legacy_block_exprs(s.body, bound)
      return ir.While(new_body, s.scope), after_b
    if isinstance(s, ir.IndexMap):
      body_b = bound | {v.uid for v in s.index}
      new_body, _ = self._lift_legacy_block_exprs(s.body, body_b)
      return (
        ir.IndexMap(
          tuple(sx(d) for d in s.shape),
          s.index,
          new_body,
          s.scope,
          s.ordered,
          s.parallel,
          s.loc,
          warp_reduce=s.warp_reduce,
          schedule=s.schedule,
          column_reduce=s.column_reduce,
        ),
        bound,
      )
    if isinstance(s, ir.IndexReduce):
      body_b = bound | {v.uid for v in s.index}
      new_pre, body_b = self._lift_legacy_block_exprs(s.pre, body_b)
      new_where = None if s.where is None else self._subst_scalar_vars(s.where, body_b)
      new_body, body_b = self._lift_legacy_block_exprs(s.body, body_b)
      new_folds = [self._lift_legacy_fold_exprs(f, body_b) for f in s.folds]
      out_defs = {f.result.uid for f in s.folds} | {c.result.uid for f in s.folds for c in f.carries}
      return (
        ir.IndexReduce(
          tuple(sx(d) for d in s.shape),
          s.index,
          new_body,
          new_folds,
          s.scope,
          s.home,
          s.parallel,
          s.loc,
          new_pre,
          new_where,
          schedule=s.schedule,
        ),
        bound | out_defs,
      )
    if isinstance(s, ir.IndexScan):
      body_b = bound | {s.index.uid}
      new_body, body_b = self._lift_legacy_block_exprs(s.body, body_b)
      new_fold = self._lift_legacy_fold_exprs(s.fold, body_b)
      emit_b = body_b | {s.fold.result.uid, *(c.result.uid for c in s.fold.carries)}
      new_emit, _ = self._lift_legacy_block_exprs(s.emit, emit_b)
      return (
        ir.IndexScan(sx(s.n), s.index, new_body, new_fold, new_emit, s.scope, s.parallel, s.loc, schedule=s.schedule),
        bound,
      )
    if isinstance(s, ir.IndexFilter):
      body_b = bound | {s.index.uid}
      new_body, body_b = self._lift_legacy_block_exprs(s.body, body_b)
      return (
        ir.IndexFilter(
          sx(s.n),
          s.index,
          new_body,
          self._subst_scalar_vars(s.keep, body_b),
          s.out,
          s.count,
          s.scope,
          s.parallel,
          s.loc,
          schedule=s.schedule,
        ),
        bound | {s.out.uid, s.count.uid},
      )
    if isinstance(s, ir.IndexExpand):
      c_b = bound | {s.index.uid}
      new_cbody, c_b = self._lift_legacy_block_exprs(s.count_body, c_b)
      new_count = self._subst_scalar_vars(s.count, c_b)
      e_b = bound | {s.index.uid, s.emit_index.uid}
      new_ebody, e_b = self._lift_legacy_block_exprs(s.emit_body, e_b)
      new_vals = [(buf, self._subst_scalar_vars(val, e_b)) for buf, val in s.values]
      out_defs = {s.offsets.uid, s.total.uid, *(buf.uid for buf, _ in s.values)}
      return (
        ir.IndexExpand(
          sx(s.n),
          s.index,
          new_cbody,
          new_count,
          s.emit_index,
          new_ebody,
          new_vals,
          s.offsets,
          s.total,
          s.count_scope,
          s.emit_scope,
          s.parallel,
          s.loc,
          schedule=s.schedule,
        ),
        bound | out_defs,
      )
    if isinstance(s, ir.IndexWavefront):
      body_b = bound | {v.uid for v in s.coords} | {v.uid for pg in s.predecessors for v in pg}
      new_body, body_b = self._lift_legacy_block_exprs(s.body, body_b)
      out_defs = {v.uid for v in s.results}
      if s.track_max:
        for v in (s.max_val, s.best_i, s.best_j):
          if v is not None:
            out_defs.add(v.uid)
      return (
        ir.IndexWavefront(
          tuple(sx(d) for d in s.shape),
          s.coords,
          s.offsets,
          s.predecessors,
          tuple(tuple(sx(e) for e in grp) for grp in s.boundaries),
          tuple(sx(e) for e in s.initial),
          new_body,
          tuple(self._subst_scalar_vars(e, body_b) for e in s.next_vals),
          s.results,
          s.scope,
          s.normal,
          s.legacy_edges,
          None if s.band is None else sx(s.band),
          s.track_max,
          s.max_val,
          s.best_i,
          s.best_j,
          s.loc,
        ),
        bound | out_defs,
      )
    if isinstance(s, ir.IndexScatter):
      body_b = bound | {v.uid for v in s.index}
      new_body, body_b = self._lift_legacy_block_exprs(s.body, body_b)
      new_updates = [ir.ScatterUpdate(u.buf, self._subst_scalar_vars(u.value, body_b), u.op) for u in s.updates]
      return (
        ir.IndexScatter(
          tuple(sx(d) for d in s.shape),
          s.index,
          new_body,
          sx(s.dest_size),
          self._subst_scalar_vars(s.target, body_b),
          new_updates,
          s.scope,
          s.parallel,
          s.loc,
          None if s.where is None else self._subst_scalar_vars(s.where, body_b),
          schedule=s.schedule,
        ),
        bound,
      )
    if isinstance(s, ir.ParLoop):
      body_b = bound | {s.chunk.uid, s.start.uid, s.stop.uid}
      new_body, _ = self._lift_legacy_block_exprs(s.body, body_b)
      return (
        ir.ParLoop(
          sx(s.total),
          sx(s.nchunks),
          s.chunk,
          s.start,
          s.stop,
          new_body,
          s.scope,
          s.kind,
          s.loc,
          s.heavy,
          None if s.work is None else sx(s.work),
          s.shared_tile,
          s.monoidal_tile,
          s.warp_reduce,
          s.column_reduce,
        ),
        bound,
      )
    if isinstance(s, ir.IndexTile):
      body_b = bound | {v.uid for v in (*s.origin, *s.extent)}
      new_stages: list[ir.TileStage] = []
      for st in s.stages:
        st_b = body_b | {v.uid for v in st.index}
        new_st_body, st_b = self._lift_legacy_block_exprs(st.body, st_b)
        new_stages.append(
          ir.TileStage(
            st.buf,
            tuple(self._subst_scalar_vars(d, body_b) for d in st.shape),
            st.index,
            new_st_body,
            self._subst_scalar_vars(st.value, st_b),
            st.scope,
          )
        )
        body_b = body_b | {st.buf.uid}
      new_body, _ = self._lift_legacy_block_exprs(s.body, body_b)
      return (
        ir.IndexTile(
          tuple(sx(d) for d in s.shape),
          tuple(None if d is None else sx(d) for d in s.tile_shape),
          s.origin,
          s.extent,
          new_stages,
          new_body,
          s.scope,
          s.level,
          s.parallel,
          s.loc,
          s.shared_tile,
          s.monoidal_tile,
          s.schedule,
        ),
        bound,
      )
    return s, bound

  def _lift_legacy_stmt_exprs(self, s: ir.Stmt, *, loop_vars: set[int] | None = None) -> ir.Stmt:
    """Substitute lifted scalar ``ssa.Val``s inside a legacy ``ir.Stmt`` (keeping buffers untouched)."""
    if not self.var_to_ssa:
      return s
    bound = frozenset(loop_vars or ())
    new_s, _ = self._lift_legacy_stmt_with_bound(s, bound)
    return new_s

  def _subst_scalar_vars(self, e: ir.Expr, bound: frozenset[int] = frozenset()) -> ir.Expr:
    if isinstance(e, (ir.Const, ir.Null, ssa.Val)):
      return e
    if isinstance(e, ir.Var):
      if e.uid not in bound and e.uid in self.var_to_ssa:
        return self.var_to_ssa[e.uid]
      return e
    if isinstance(e, ir.Prim):
      return ir.Prim(e.op, tuple(self._subst_scalar_vars(a, bound) for a in e.args), e.type)
    if isinstance(e, ir.Cast):
      return ir.Cast(self._subst_scalar_vars(e.arg, bound), e.type)
    if isinstance(e, ir.Load):
      return ir.Load(e.buf, self._subst_scalar_vars(e.index, bound))
    if isinstance(e, ir.RtCall):
      return ir.RtCall(e.name, tuple(self._subst_scalar_vars(a, bound) for a in e.args), e.type, e.pure)
    return e

  def _try_match_alloc_map(
    self, block: list[ir.Stmt], idx: int
  ) -> tuple[int, list[ir.Stmt], ir.IndexMap, list[ir.Stmt], ir.Store] | None:
    """Check if ``block[idx]`` is ``Alloc(v)`` immediately followed (modulo pure scalar Assigns)
    by a pure non-ordered ``IndexMap`` writing row-major to ``v``."""
    alloc = block[idx]
    assert isinstance(alloc, ir.Alloc)
    if alloc.zero or alloc.stack:
      return None
    buf_uid = alloc.var.uid
    setup: list[ir.Stmt] = []
    j = idx + 1
    while j < len(block) and isinstance(block[j], ir.Assign):
      assign = block[j]
      assert isinstance(assign, ir.Assign)
      if isinstance(assign.var.type, BufType) or _expr_has_impure_rtcall(assign.value):
        return None
      if _expr_uses_var(assign.value, {buf_uid}):
        return None
      setup.append(assign)
      j += 1
    if j >= len(block) or not isinstance(block[j], ir.IndexMap):
      return None
    mp = block[j]
    eff_body = [
      s for s in mp.body if not (isinstance(s, ir.ReleaseScope) and (not s.scope.owned or s.scope is mp.scope))
    ]
    if mp.ordered or not eff_body:
      return None
    if not self._alloc_count_matches_shape(alloc.count, mp.shape):
      return None
    last = eff_body[-1]
    if not isinstance(last, ir.Store) or last.buf.uid != buf_uid or last.atomic is not None:
      return None
    prefix = eff_body[:-1]
    # Verify prefix only contains pure statements, nested IndexReduce, or strictly local
    # pure Alloc + IndexMap pairs, and never reads buf_uid or runs impure RtCalls.
    p_idx = 0
    while p_idx < len(prefix):
      st = prefix[p_idx]
      if isinstance(st, ir.Alloc):
        inner_m = self._try_match_alloc_map(prefix, p_idx)
        if inner_m is None or st.var.uid == buf_uid or st.var not in mp.scope.owned:
          return None
        inner_end, inner_setup, inner_mp, _, _ = inner_m
        for sub_st in (*inner_setup, inner_mp):
          for ssub in ir.walk_stmts([sub_st]):
            for ex in ir.stmt_exprs(ssub):
              if _expr_uses_var(ex, {buf_uid}) or _expr_has_impure_rtcall(ex):
                return None
        p_idx = inner_end + 1
        continue
      for sub in ir.walk_stmts([st]):
        if isinstance(
          sub,
          (ir.Store, ir.Alloc, ir.IndexScatter, ir.IndexFilter, ir.IndexExpand, ir.IndexScan, ir.CallSub, ir.IndexMap),
        ):
          return None
        for ex in ir.stmt_exprs(sub):
          if _expr_uses_var(ex, {buf_uid}) or _expr_has_impure_rtcall(ex):
            return None
      p_idx += 1
    if _expr_uses_var(last.value, {buf_uid}) or _expr_has_impure_rtcall(last.value):
      return None
    if not self._check_row_major_index(last.index, mp.index, mp.shape):
      return None
    return j, setup, mp, prefix, last

  def _try_match_alloc_scan(
    self, block: list[ir.Stmt], idx: int
  ) -> tuple[int, list[ir.Stmt], ir.IndexScan, ir.Store] | None:
    """Check if ``block[idx]`` is ``Alloc(v)`` paired with an ``IndexScan`` whose emit writes ``v[i] = fold.result``."""
    alloc = block[idx]
    assert isinstance(alloc, ir.Alloc)
    if alloc.zero or alloc.stack:
      return None
    buf_uid = alloc.var.uid
    setup: list[ir.Stmt] = []
    j = idx + 1
    while j < len(block) and isinstance(block[j], ir.Assign):
      assign = block[j]
      assert isinstance(assign, ir.Assign)
      if isinstance(assign.var.type, BufType) or _expr_has_impure_rtcall(assign.value):
        return None
      if _expr_uses_var(assign.value, {buf_uid}):
        return None
      setup.append(assign)
      j += 1
    if j >= len(block) or not isinstance(block[j], ir.IndexScan):
      return None
    sc = block[j]
    if sc.fold.carries:
      return None
    if not self._alloc_count_matches_shape(alloc.count, (sc.n,)):
      return None
    eff_emit = _strip_empty_release_scope(sc.emit)
    if len(eff_emit) != 1 or not isinstance(eff_emit[0], ir.Store):
      return None
    st = eff_emit[0]
    if st.buf.uid != buf_uid or st.atomic is not None:
      return None
    if not (isinstance(st.index, ir.Var) and st.index.uid == sc.index.uid):
      return None
    if not (isinstance(st.value, ir.Var) and st.value.uid == sc.fold.result.uid):
      return None
    return j, setup, sc, st

  def _stmts_use_raw_bufs(self, stmts: list[ssa.Stmt], exprs: tuple[ir.Expr, ...], buf_uids: set[int]) -> bool:
    """Return True if any raw ``ir.Load`` or ``BufType`` ``ir.Var`` in ``stmts``/``exprs`` touches ``buf_uids``."""
    if not buf_uids:
      return False

    def _expr_hits(e: ir.Expr) -> bool:
      for n in walk_ssa_expr(e):
        if isinstance(n, ir.Load) and n.buf.uid in buf_uids:
          return True
        if isinstance(n, ir.Var) and isinstance(n.type, BufType) and n.uid in buf_uids:
          return True
      return False

    for ex in exprs:
      if _expr_hits(ex):
        return True
    for sub in walk_ssa_stmts(stmts):
      if isinstance(sub, ssa.LegacyStmt):
        reads, writes = _stmt_reads_or_writes_bufs(sub.stmt)
        if (reads | writes) & buf_uids:
          return True
      else:
        for ex in ssa_stmt_reads(sub):
          if _expr_hits(ex):
            return True
    return False

  def _lift_alloc_map(
    self,
    alloc: ir.Alloc,
    setup: list[ir.Stmt],
    mp: ir.IndexMap,
    prefix: list[ir.Stmt],
    last_store: ir.Store,
    *,
    outer_loop_vars: set[int] | None = None,
  ) -> tuple[list[ssa.Stmt], ssa.Map, ssa.Val, tuple[ir.Expr, ...]] | None:
    """Lift a matched ``Alloc + setup + IndexMap`` into ``(lifted_setup, ssa.Map, res_val, lifted_shape)``."""
    has_inner_alloc = any(isinstance(st, ir.Alloc) for st in prefix)
    snap = (
      (dict(self.buf_states), set(self._dirty_bufs), dict(self.var_to_ssa), dict(self.val_to_ir_var))
      if has_inner_alloc
      else None
    )
    pre_stmts: list[ssa.Stmt] = []
    for st in setup:
      assert isinstance(st, ir.Assign)
      val = self._lift_expr(st.value, loop_vars=outer_loop_vars)
      if outer_loop_vars is None:
        self._sync_for_expr(val, pre_stmts)
      if self.def_counts.get(st.var.uid, 0) == 1:
        sv = self._fresh_ssa(st.var.name, st.var.type)
        self.var_to_ssa[st.var.uid] = sv
        self.val_to_ir_var[sv.uid] = st.var
        pre_stmts.append(ssa.Const(sv, val, ir_var=st.var))
      else:
        pre_stmts.append(ssa.LegacyStmt(ir.Assign(st.var, val)))
    lvars = set(outer_loop_vars or ()) | {v.uid for v in mp.index}
    lifted_shape = tuple(self._lift_expr(d, loop_vars=outer_loop_vars) for d in mp.shape)
    local_buf_uids: set[int] = set()
    body = self._lift_inner_block(prefix, loop_vars=lvars, local_buf_uids=local_buf_uids)
    yield_val = self._lift_expr(last_store.value, loop_vars=lvars)
    if local_buf_uids:
      for buid in local_buf_uids:
        self.buf_states.pop(buid, None)
      if self._stmts_use_raw_bufs(body, (yield_val,), local_buf_uids):
        assert snap is not None
        self.buf_states, self._dirty_bufs, self.var_to_ssa, self.val_to_ir_var = snap
        return None
    res_ty = TensorType(alloc.var.type.elt, lifted_shape)
    res_val = self._fresh_ssa(alloc.var.name, res_ty)
    self.val_to_ir_var[res_val.uid] = alloc.var
    map_stmt = ssa.Map(
      shape=lifted_shape,
      indices=mp.index,
      body=body,
      results=(res_val,),
      yields=(yield_val,),
      ordered=False,
      parallel=mp.parallel,
      loc=mp.loc,
    )
    if outer_loop_vars is None:
      self._sync_for_stmts([map_stmt], pre_stmts)
    return pre_stmts, map_stmt, res_val, lifted_shape

  def _lift_inner_block(
    self,
    stmts: list[ir.Stmt],
    *,
    loop_vars: set[int],
    hoist_block: list[ssa.Stmt] | None = None,
    loop_shape: tuple[ir.Expr, ...] | None = None,
    loop_indices: tuple[ir.Var, ...] | None = None,
    slice_cache: dict[tuple[int, str], ssa.Val] | None = None,
    local_buf_uids: set[int] | None = None,
  ) -> list[ssa.Stmt]:
    """Lift statements inside an operator body (pure scalar Assigns, Checks, nested IndexReduces, inner pure IndexMaps)."""
    out: list[ssa.Stmt] = []
    idx = 0
    n = len(stmts)
    while idx < n:
      s = stmts[idx]
      if isinstance(s, ir.Alloc) and local_buf_uids is not None:
        inner_m = self._try_match_alloc_map(stmts, idx)
        if inner_m is not None:
          end_idx, setup, mp, prefix, last_store = inner_m
          lifted = self._lift_alloc_map(s, setup, mp, prefix, last_store, outer_loop_vars=loop_vars)
          if lifted is not None:
            pre_stmts, map_stmt, res_val, lifted_shape = lifted
            out.extend(pre_stmts)
            out.append(map_stmt)
            self.buf_states[s.var.uid] = _BufState(
              buf_var=s.var,
              shape=lifted_shape,
              offset=ops.ZERO,
              strides=_row_major_strides(lifted_shape),
              current_val=res_val,
              writable=True,
              is_param=False,
              disjoint=True,
              dirty_ssa=False,
              has_backing_alloc=False,
            )
            local_buf_uids.add(s.var.uid)
            idx = end_idx + 1
            continue
      if isinstance(s, ir.Assign):
        val = self._lift_expr(
          s.value,
          loop_vars=loop_vars,
          hoist_block=hoist_block,
          loop_shape=loop_shape,
          loop_indices=loop_indices,
          slice_cache=slice_cache,
        )
        if (
          not isinstance(s.var.type, BufType)
          and self.def_counts.get(s.var.uid, 0) == 1
          and not _expr_has_impure_rtcall(s.value)
        ):
          sv = self._fresh_ssa(s.var.name, s.var.type)
          self.var_to_ssa[s.var.uid] = sv
          self.val_to_ir_var[sv.uid] = s.var
          out.append(ssa.Const(sv, val, ir_var=s.var))
        else:
          out.append(ssa.LegacyStmt(ir.Assign(s.var, val)))
      elif isinstance(s, ir.Check):
        cond = self._lift_expr(
          s.cond,
          loop_vars=loop_vars,
          hoist_block=hoist_block,
          loop_shape=loop_shape,
          loop_indices=loop_indices,
          slice_cache=slice_cache,
        )
        args = tuple(
          self._lift_expr(
            a,
            loop_vars=loop_vars,
            hoist_block=hoist_block,
            loop_shape=loop_shape,
            loop_indices=loop_indices,
            slice_cache=slice_cache,
          )
          for a in s.args
        )
        out.append(ssa.Check(cond, s.err, args))
      elif isinstance(s, ir.IndexReduce):
        out.extend(self._lift_reduce(s, outer_loop_vars=loop_vars))
      else:
        # Check if any tracked buffer read needs syncing (unlikely in inner body, handled conservatively)
        out.append(ssa.LegacyStmt(self._lift_legacy_stmt_exprs(s, loop_vars=loop_vars)))
      idx += 1
    return out

  def _lift_reduce(self, s: ir.IndexReduce, outer_loop_vars: set[int] | None = None) -> list[ssa.Stmt]:
    hoisted: list[ssa.Stmt] = []
    slice_cache: dict[tuple[int, str], ssa.Val] = {}
    lvars = set(outer_loop_vars or ()) | {v.uid for v in s.index}
    lifted_shape = tuple(self._lift_expr(d, loop_vars=outer_loop_vars) for d in s.shape)

    pre = self._lift_inner_block(
      s.pre,
      loop_vars=lvars,
      hoist_block=hoisted if not outer_loop_vars else None,
      loop_shape=lifted_shape,
      loop_indices=s.index,
      slice_cache=slice_cache,
    )
    where = (
      None
      if s.where is None
      else self._lift_expr(
        s.where,
        loop_vars=lvars,
        hoist_block=hoisted if not outer_loop_vars else None,
        loop_shape=lifted_shape,
        loop_indices=s.index,
        slice_cache=slice_cache,
      )
    )
    body = self._lift_inner_block(
      s.body,
      loop_vars=lvars,
      hoist_block=hoisted if not outer_loop_vars else None,
      loop_shape=lifted_shape,
      loop_indices=s.index,
      slice_cache=slice_cache,
    )
    folds: list[ir.Fold] = []
    results: list[ssa.Val] = []
    for f in s.folds:
      lf = self._lift_fold(
        f,
        loop_vars=lvars,
        hoist_block=hoisted if not outer_loop_vars else None,
        loop_shape=lifted_shape,
        loop_indices=s.index,
        slice_cache=slice_cache,
      )
      folds.append(lf)
      rv = self._fresh_ssa(f.result.name, f.result.type)
      self.var_to_ssa[f.result.uid] = rv
      self.val_to_ir_var[rv.uid] = f.result
      results.append(rv)
      for c in f.carries:
        cv = self._fresh_ssa(c.result.name, c.result.type)
        self.var_to_ssa[c.result.uid] = cv
        self.val_to_ir_var[cv.uid] = c.result
        results.append(cv)

    red = ssa.Reduce(
      shape=lifted_shape,
      indices=s.index,
      folds=tuple(folds),
      body=body,
      results=tuple(results),
      where=where,
      pre=pre,
      parallel=s.parallel,
      loc=s.loc,
    )
    if outer_loop_vars is None:
      sync_prefix: list[ssa.Stmt] = []
      self._sync_for_stmts([*hoisted, red], sync_prefix)
      return [*sync_prefix, *hoisted, red]
    return [*hoisted, red]

  def _lift_block(self, block: list[ir.Stmt]) -> list[ssa.Stmt]:
    out: list[ssa.Stmt] = []
    i = 0
    n = len(block)
    while i < n:
      s = block[i]

      # Skip return-time Incref for tracked result buffers (re-emitted cleanly by bufferize)
      if isinstance(s, ir.Incref) and isinstance(s.buf, ir.Var) and s.buf.uid in self.result_buf_uids:
        if s.buf.uid in self.buf_states:
          i += 1
          continue

      # 1. Alloc + IndexMap -> ssa.Map
      if isinstance(s, ir.Alloc):
        m_map = self._try_match_alloc_map(block, i)
        if m_map is not None:
          end_idx, setup, mp, prefix, last_store = m_map
          lifted = self._lift_alloc_map(s, setup, mp, prefix, last_store, outer_loop_vars=None)
          if lifted is not None:
            pre_stmts, map_stmt, res_val, lifted_shape = lifted
            out.extend(pre_stmts)
            out.append(map_stmt)
            self.buf_states[s.var.uid] = _BufState(
              buf_var=s.var,
              shape=lifted_shape,
              offset=ops.ZERO,
              strides=_row_major_strides(lifted_shape),
              current_val=res_val,
              writable=True,
              is_param=False,
              disjoint=True,
              dirty_ssa=True,
              has_backing_alloc=False,
            )
            self._dirty_bufs.add(s.var.uid)
            i = end_idx + 1
            continue

        # 2. Alloc + IndexScan -> 1D ssa.Recur
        m_scan = self._try_match_alloc_scan(block, i)
        if m_scan is not None:
          end_idx, setup, sc, _ = m_scan
          for st in setup:
            assert isinstance(st, ir.Assign)
            val = self._lift_expr(st.value)
            self._sync_for_expr(val, out)
            if self.def_counts.get(st.var.uid, 0) == 1:
              sv = self._fresh_ssa(st.var.name, st.var.type)
              self.var_to_ssa[st.var.uid] = sv
              self.val_to_ir_var[sv.uid] = st.var
              out.append(ssa.Const(sv, val, ir_var=st.var))
            else:
              out.append(ssa.LegacyStmt(ir.Assign(st.var, val)))
          lvars = {sc.index.uid}
          lifted_n = self._lift_expr(sc.n)
          body = self._lift_inner_block(sc.body, loop_vars=lvars)
          lfold = self._lift_fold(
            sc.fold,
            loop_vars=lvars,
            hoist_block=None,
            loop_shape=None,
            loop_indices=None,
            slice_cache=None,
          )
          res_ty = TensorType(s.var.type.elt, (lifted_n,))
          res_val = self._fresh_ssa(s.var.name, res_ty)
          self.val_to_ir_var[res_val.uid] = s.var
          init_regs = (RecurInitRegion((lfold.init,)),) if lfold.init is not None else ()
          scan_stmt = ssa.Recur(
            shape=(lifted_n,),
            indices=(sc.index,),
            offsets=((-1,),),
            fields=(s.var.type.elt,),
            init_regions=init_regs,
            step_body=body,
            results=(res_val,),
            band=None,
            scan_fold=lfold,
            parallel=sc.parallel,
            loc=sc.loc,
          )
          self._sync_for_stmts([scan_stmt], out)
          out.append(scan_stmt)
          self.buf_states[s.var.uid] = _BufState(
            buf_var=s.var,
            shape=(lifted_n,),
            offset=ops.ZERO,
            strides=(ops.ONE,),
            current_val=res_val,
            writable=True,
            is_param=False,
            disjoint=True,
            dirty_ssa=True,
            has_backing_alloc=False,
          )
          self._dirty_bufs.add(s.var.uid)
          i = end_idx + 1
          continue

        # 3. General Alloc -> ssa.LiteralTensor
        lifted_cnt = self._lift_expr(s.count)
        self._sync_for_expr(lifted_cnt, out)
        res_ty = TensorType(s.var.type.elt, (lifted_cnt,))
        res_val = self._fresh_ssa(s.var.name, res_ty)
        self.val_to_ir_var[res_val.uid] = s.var
        out.append(ssa.LiteralTensor(res_val, zero=s.zero, stack=s.stack, backing_buf=s.var))
        self.buf_states[s.var.uid] = _BufState(
          buf_var=s.var,
          shape=(lifted_cnt,),
          offset=ops.ZERO,
          strides=(ops.ONE,),
          current_val=res_val,
          writable=True,
          is_param=False,
          disjoint=True,
          dirty_ssa=False,
          has_backing_alloc=True,
        )
        i += 1
        continue

      # 4. IndexReduce -> ssa.Reduce
      if isinstance(s, ir.IndexReduce):
        out.extend(self._lift_reduce(s))
        i += 1
        continue

      # 5. IndexFilter -> ssa.Expand(is_filter=True)
      if isinstance(s, ir.IndexFilter):
        lvars = {s.index.uid}
        lifted_n = self._lift_expr(s.n)
        c_body = self._lift_inner_block(s.body, loop_vars=lvars)
        keep_e = self._lift_expr(s.keep, loop_vars=lvars)
        total_val = self._fresh_ssa(s.count.name, s.count.type.strong)
        self.var_to_ssa[s.count.uid] = total_val
        self.val_to_ir_var[total_val.uid] = s.count
        flat_val = self._fresh_ssa(s.out.name, TensorType(s.out.type.elt, (total_val,)))
        self.val_to_ir_var[flat_val.uid] = s.out
        filt_stmt = ssa.Expand(
          shape=(lifted_n,),
          indices=(s.index,),
          count_body=c_body,
          emit_body=[],
          flat_result=flat_val,
          offsets_result=None,
          total_result=total_val,
          count_expr=ir.Cast(keep_e, Int64),
          emit_exprs=(s.index,),
          is_filter=True,
          keep_expr=keep_e,
          parallel=s.parallel,
          loc=s.loc,
        )
        self._sync_for_stmts([filt_stmt], out)
        out.append(filt_stmt)
        self.buf_states[s.out.uid] = _BufState(
          buf_var=s.out,
          shape=(total_val,),
          offset=ops.ZERO,
          strides=(ops.ONE,),
          current_val=flat_val,
          writable=True,
          is_param=False,
          disjoint=True,
          dirty_ssa=True,
          has_backing_alloc=False,
        )
        self._dirty_bufs.add(s.out.uid)
        i += 1
        continue

      # 6. IndexExpand -> ssa.Expand(is_filter=False)
      if isinstance(s, ir.IndexExpand):
        c_vars = {s.index.uid}
        e_vars = {s.index.uid, s.emit_index.uid}
        lifted_n = self._lift_expr(s.n)
        c_body = self._lift_inner_block(s.count_body, loop_vars=c_vars)
        c_expr = self._lift_expr(s.count, loop_vars=c_vars)
        e_body = self._lift_inner_block(s.emit_body, loop_vars=e_vars)
        e_exprs = tuple(self._lift_expr(val, loop_vars=e_vars) for _, val in s.values)
        total_val = self._fresh_ssa(s.total.name, s.total.type.strong)
        self.var_to_ssa[s.total.uid] = total_val
        self.val_to_ir_var[total_val.uid] = s.total
        off_val = self._fresh_ssa(s.offsets.name, TensorType(s.offsets.type.elt, (ops.iadd(lifted_n, ops.ONE),)))
        self.val_to_ir_var[off_val.uid] = s.offsets
        flat_vals: list[ssa.Val] = []
        for buf, _ in s.values:
          fv = self._fresh_ssa(buf.name, TensorType(buf.type.elt, (total_val,)))
          self.val_to_ir_var[fv.uid] = buf
          flat_vals.append(fv)
          self.buf_states[buf.uid] = _BufState(
            buf_var=buf,
            shape=(total_val,),
            offset=ops.ZERO,
            strides=(ops.ONE,),
            current_val=fv,
            writable=True,
            is_param=False,
            disjoint=True,
            dirty_ssa=True,
            has_backing_alloc=False,
          )
          self._dirty_bufs.add(buf.uid)
        self.buf_states[s.offsets.uid] = _BufState(
          buf_var=s.offsets,
          shape=(ops.iadd(lifted_n, ops.ONE),),
          offset=ops.ZERO,
          strides=(ops.ONE,),
          current_val=off_val,
          writable=True,
          is_param=False,
          disjoint=True,
          dirty_ssa=True,
          has_backing_alloc=False,
        )
        self._dirty_bufs.add(s.offsets.uid)
        exp_stmt = ssa.Expand(
          shape=(lifted_n,),
          indices=(s.index,),
          count_body=c_body,
          emit_body=e_body,
          flat_result=tuple(flat_vals),
          offsets_result=off_val,
          total_result=total_val,
          count_expr=c_expr,
          emit_index=s.emit_index,
          emit_exprs=e_exprs,
          is_filter=False,
          parallel=s.parallel,
          loc=s.loc,
        )
        self._sync_for_stmts([exp_stmt], out)
        out.append(exp_stmt)
        i += 1
        continue

      # 7. IndexWavefront -> N-D ssa.Recur (negating offsets to strictly causal vectors!)
      if isinstance(s, ir.IndexWavefront):
        lvars = {v.uid for v in s.coords} | {v.uid for pg in s.predecessors for v in pg}
        lifted_shape = tuple(self._lift_expr(d) for d in s.shape)
        neg_offsets = tuple(tuple(-d for d in delta) for delta in s.offsets)
        fields = tuple(r.type.strong for r in s.results)
        init_regs = tuple(RecurInitRegion(tuple(self._lift_expr(e) for e in b)) for b in s.boundaries)
        initial = tuple(self._lift_expr(e) for e in s.initial)
        step_body = self._lift_inner_block(s.body, loop_vars=lvars)
        next_vals = tuple(self._lift_expr(e, loop_vars=lvars) for e in s.next_vals)
        res_vals: list[ssa.Val] = []
        for r in s.results:
          rv = self._fresh_ssa(r.name, r.type.strong)
          self.var_to_ssa[r.uid] = rv
          self.val_to_ir_var[rv.uid] = r
          res_vals.append(rv)
        max_res = None
        if s.track_max and s.max_val is not None and s.best_i is not None and s.best_j is not None:
          mv = self._fresh_ssa(s.max_val.name, s.max_val.type.strong)
          bi = self._fresh_ssa(s.best_i.name, s.best_i.type.strong)
          bj = self._fresh_ssa(s.best_j.name, s.best_j.type.strong)
          self.var_to_ssa[s.max_val.uid] = mv
          self.val_to_ir_var[mv.uid] = s.max_val
          self.var_to_ssa[s.best_i.uid] = bi
          self.val_to_ir_var[bi.uid] = s.best_i
          self.var_to_ssa[s.best_j.uid] = bj
          self.val_to_ir_var[bj.uid] = s.best_j
          max_res = (mv, bi, bj)
        wf_stmt = ssa.Recur(
          shape=lifted_shape,
          indices=s.coords,
          offsets=neg_offsets,
          fields=fields,
          init_regions=init_regs,
          step_body=step_body,
          results=tuple(res_vals),
          band=None if s.band is None else self._lift_expr(s.band),
          predecessors=s.predecessors,
          next_vals=next_vals,
          initial=initial,
          normal=s.normal,
          legacy_edges=s.legacy_edges,
          track_max=s.track_max,
          max_results=max_res,
          loc=s.loc,
        )
        self._sync_for_stmts([wf_stmt], out)
        out.append(wf_stmt)
        i += 1
        continue

      # 8. IndexScatter -> ssa.Scatter
      if isinstance(s, ir.IndexScatter) and all(u.buf.uid in self.buf_states for u in s.updates):
        scatter_buf_uids = {u.buf.uid for u in s.updates}
        reads_own_dest = any(
          _expr_uses_var(ex, scatter_buf_uids) for sub in ir.walk_stmts(s.body) for ex in ir.stmt_exprs(sub)
        ) or any(
          _expr_uses_var(ex, scatter_buf_uids)
          for ex in (s.target, *(() if s.where is None else (s.where,)), *(u.value for u in s.updates))
        )
        if not reads_own_dest:
          lvars = {v.uid for v in s.index}
          lifted_shape = tuple(self._lift_expr(d) for d in s.shape)
          lifted_dsize = self._lift_expr(s.dest_size)
          body = self._lift_inner_block(s.body, loop_vars=lvars)
          target = self._lift_expr(s.target, loop_vars=lvars)
          where = None if s.where is None else self._lift_expr(s.where, loop_vars=lvars)
          updates: list[ssa.ScatterUpdate] = []
          init_ts: list[ssa.Val] = []
          res_ts: list[ssa.Val] = []
          has_assign = any(u.op == "assign" for u in s.updates)
          ordered = has_assign or (not s.parallel and has_assign)
          for u in s.updates:
            st = self.buf_states[u.buf.uid]
            uval = self._lift_expr(u.value, loop_vars=lvars)
            updates.append(ssa.ScatterUpdate(uval, u.op))
            init_ts.append(st.current_val)
            rt = self._fresh_ssa(f"{u.buf.name}_sc", st.current_val.ty)
            self.val_to_ir_var[rt.uid] = u.buf
            res_ts.append(rt)
          sc_stmt = ssa.Scatter(
            shape=lifted_shape,
            indices=s.index,
            updates=tuple(updates),
            dests=(target,),
            init_tensor=init_ts[0] if len(init_ts) == 1 else tuple(init_ts),
            result=res_ts[0] if len(res_ts) == 1 else tuple(res_ts),
            where=where,
            ordered=ordered,
            body=body,
            dest_size=lifted_dsize,
            parallel=s.parallel and not ordered,
            loc=s.loc,
          )
          self._sync_for_stmts([sc_stmt], out)
          out.append(sc_stmt)
          for u, rt in zip(s.updates, res_ts):
            st = self.buf_states[u.buf.uid]
            st.current_val = rt
            st.dirty_ssa = True
            self._dirty_bufs.add(u.buf.uid)
            if st.is_param and not st.disjoint:
              self._sync_aliasing_params(u.buf.uid, out)
          i += 1
          continue

      # 9. Ordered IndexMap doing indexed assign -> ssa.Scatter(op="assign", ordered=True)
      if isinstance(s, ir.IndexMap) and s.ordered:
        eff_body = _strip_empty_release_scope(s.body)
        if eff_body and isinstance(eff_body[-1], ir.Store):
          last_st = eff_body[-1]
          prefix = eff_body[:-1]
          dest_uid_set = {last_st.buf.uid}
          reads_own_dest = (
            any(_expr_uses_var(ex, dest_uid_set) for sub in ir.walk_stmts(prefix) for ex in ir.stmt_exprs(sub))
            or _expr_uses_var(last_st.index, dest_uid_set)
            or _expr_uses_var(last_st.value, dest_uid_set)
          )
          if (
            not reads_own_dest
            and last_st.atomic is None
            and last_st.buf.uid in self.buf_states
            and len(self.buf_states[last_st.buf.uid].shape) == 1
            and _is_const(self.buf_states[last_st.buf.uid].offset, 0)
            and _is_const(self.buf_states[last_st.buf.uid].strides[0], 1)
            and not any(
              isinstance(sub, (ir.Store, ir.Alloc, ir.IndexScatter, ir.CallSub)) for sub in ir.walk_stmts(prefix)
            )
          ):
            st = self.buf_states[last_st.buf.uid]
            lvars = {v.uid for v in s.index}
            lifted_shape = tuple(self._lift_expr(d) for d in s.shape)
            body = self._lift_inner_block(prefix, loop_vars=lvars)
            target = self._lift_expr(last_st.index, loop_vars=lvars)
            val = self._lift_expr(last_st.value, loop_vars=lvars)
            rt = self._fresh_ssa(f"{last_st.buf.name}_asgn", st.current_val.ty)
            self.val_to_ir_var[rt.uid] = last_st.buf
            asgn_stmt = ssa.Scatter(
              shape=lifted_shape,
              indices=s.index,
              updates=(ssa.ScatterUpdate(val, "assign"),),
              dests=(target,),
              init_tensor=st.current_val,
              result=rt,
              where=None,
              ordered=True,
              body=body,
              dest_size=st.shape[0],
              parallel=False,
              loc=s.loc,
            )
            self._sync_for_stmts([asgn_stmt], out)
            out.append(asgn_stmt)
            st.current_val = rt
            st.dirty_ssa = True
            self._dirty_bufs.add(last_st.buf.uid)
            if st.is_param and not st.disjoint:
              self._sync_aliasing_params(last_st.buf.uid, out)
            i += 1
            continue

      # 10. Top-level pointwise Store -> SetItem
      if isinstance(s, ir.Store) and s.atomic is None and s.buf.uid in self.buf_states:
        st = self.buf_states[s.buf.uid]
        coords = self._decompose_coords(s.index, st)
        if coords is not None:
          lifted_coords = tuple(self._lift_expr(c) for c in coords)
          lifted_val = self._lift_expr(s.value)
          for c in lifted_coords:
            self._sync_for_expr(c, out)
          self._sync_for_expr(lifted_val, out)
          rt = self._fresh_ssa(f"{s.buf.name}_v", st.current_val.ty)
          self.val_to_ir_var[rt.uid] = s.buf
          out.append(SetItem(rt, st.current_val, lifted_coords, lifted_val))
          st.current_val = rt
          st.dirty_ssa = True
          self._dirty_bufs.add(s.buf.uid)
          if st.is_param and not st.disjoint:
            self._sync_aliasing_params(s.buf.uid, out)
          i += 1
          continue

      # 11. Check -> ssa.Check
      if isinstance(s, ir.Check):
        cond = self._lift_expr(s.cond)
        args = tuple(self._lift_expr(a) for a in s.args)
        self._sync_for_expr(cond, out)
        for a in args:
          self._sync_for_expr(a, out)
        out.append(ssa.Check(cond, s.err, args))
        i += 1
        continue

      # 12. Pure scalar Assign (single-def or straight-line top-level SSA rename) -> ssa.Const
      if (
        isinstance(s, ir.Assign)
        and not isinstance(s.var.type, BufType)
        and (self.def_counts.get(s.var.uid, 0) == 1 or s.var.uid in self.top_only_assigns)
        and not _expr_has_impure_rtcall(s.value)
      ):
        val = self._lift_expr(s.value)
        self._sync_for_expr(val, out)
        is_single = self.def_counts.get(s.var.uid, 0) == 1
        sv = self._fresh_ssa(s.var.name, s.var.type)
        self.var_to_ssa[s.var.uid] = sv
        if is_single:
          self.val_to_ir_var[sv.uid] = s.var
        out.append(ssa.Const(sv, val, ir_var=s.var if is_single else None))
        i += 1
        continue

      # 13. CallSub -> ssa.CallSub (syncing any dirty buffer args & re-bridging written buffers)
      if isinstance(s, ir.CallSub):
        reads, writes = _stmt_reads_or_writes_bufs(s)
        for buid in sorted(reads | writes):
          self._sync_buf(buid, out)
        args = tuple(self._subst_scalar_vars(a) for a in s.args)
        ssa_outs: list[ssa.Val] = []
        for ov in s.outs:
          if isinstance(ov.type, BufType):
            sv = self._fresh_ssa(ov.name, ov.type)
            self.legacy_bufs.add(ov.uid)
          else:
            sv = self._fresh_ssa(ov.name, ov.type)
            if self.def_counts.get(ov.uid, 0) == 1:
              self.var_to_ssa[ov.uid] = sv
          self.val_to_ir_var[sv.uid] = ov
          ssa_outs.append(sv)
        out.append(ssa.CallSub(s.sub_idx, args, tuple(ssa_outs), s.slot_base, ir_outs=s.outs))
        for buid in sorted(writes):
          self._rebridge_buf(buid, out)
        i += 1
        continue

      # 14. Fallback: ssa.LegacyStmt with automatic buffer sync & post-write re-bridging
      reads, writes = _stmt_reads_or_writes_bufs(s)
      for buid in sorted(reads | writes):
        self._sync_buf(buid, out)
        self.legacy_bufs.add(buid)
      out.append(ssa.LegacyStmt(self._lift_legacy_stmt_exprs(s)))
      for buid in sorted(writes):
        if buid in self.buf_states:
          self._rebridge_buf(buid, out)
          if self.buf_states[buid].is_param and not self.buf_states[buid].disjoint:
            self._sync_aliasing_params(buid, out)
      i += 1
    return out

  def _sync_aliasing_params(self, written_uid: int, out: list[ssa.Stmt]) -> None:
    """When a non-disjoint ArrayParam is mutated, flush it and re-bridge any other non-disjoint ArrayParams."""
    self._sync_buf(written_uid, out)
    for uid, st in self.buf_states.items():
      if uid != written_uid and st.is_param and not st.disjoint:
        self._rebridge_buf(uid, out)

  def run(self) -> ssa.Function:
    body: list[ssa.Stmt] = []
    params: list[ssa.Val | ir.Var | ir.ArrayParam] = []

    # Bridge every ArrayParam into a typed ssa.Val tensor at function entry
    for p in self.fn.params:
      params.append(p)
      if isinstance(p, ir.ArrayParam):
        strides = _param_strides(p)
        ty = TensorType(p.buf.type.elt, p.shape)
        val = self._fresh_ssa(p.buf.name, ty)
        self.param_tensors[p.buf.uid] = val
        self.val_to_ir_var[val.uid] = p.buf
        body.append(ssa.BridgeFromBuf(val, p.buf, offset=p.offset, strides=strides, writable=p.writes))
        self.buf_states[p.buf.uid] = _BufState(
          buf_var=p.buf,
          shape=p.shape,
          offset=p.offset,
          strides=strides,
          current_val=val,
          writable=p.writes,
          is_param=True,
          disjoint=p.disjoint,
          dirty_ssa=False,
          has_backing_alloc=True,
        )

    body.extend(self._lift_block(self.fn.body))

    # Flush writable ArrayParams back to their caller buffers
    for p in self.fn.params:
      if isinstance(p, ir.ArrayParam) and p.writes:
        self._sync_buf(p.buf.uid, body)

    # Build SSA results
    results: list[ssa.Val | ir.Expr | ir.ArrayResult] = []
    for r in self.fn.results:
      if isinstance(r, ir.ArrayResult):
        lifted_off = self._lift_expr(r.offset)
        lifted_shp = tuple(self._lift_expr(d) for d in r.shape)
        lifted_str = tuple(self._lift_expr(s) for s in r.strides)
        for ex in (lifted_off, *lifted_shp, *lifted_str):
          self._sync_for_expr(ex, body)
        if isinstance(r.buf, ir.Var) and r.buf.uid in self.buf_states:
          st = self.buf_states[r.buf.uid]
          results.append(
            ir.ArrayResult(
              buf=st.current_val,
              offset=lifted_off,
              shape=lifted_shp,
              strides=lifted_str,
              elt=r.elt,
            )
          )
        else:
          lifted_buf = self._subst_scalar_vars(r.buf)
          self._sync_for_expr(lifted_buf, body)
          results.append(
            ir.ArrayResult(
              buf=lifted_buf,
              offset=lifted_off,
              shape=lifted_shp,
              strides=lifted_str,
              elt=r.elt,
            )
          )
      else:
        lifted_r = self._lift_expr(r)
        self._sync_for_expr(lifted_r, body)
        results.append(lifted_r)

    ssa_fn = ssa.Function(
      name=self.fn.name,
      params=params,
      body=body,
      results=results,
      ir_params=list(self.fn.params),
      ir_results=list(self.fn.results),
      param_tensors=self.param_tensors,
      loc=self.fn.loc,
      dim_facts=dict(self.fn.dim_facts),
      dim_samples=dict(self.fn.dim_samples),
      order_guards=list(self.fn.order_guards),
      dim_guards=set(self.fn.dim_guards),
      subfunctions=list(self.fn.subfunctions),
      val_to_ir_var=self.val_to_ir_var,
      legacy_bufs=self.legacy_bufs,
      orig_owned_bufs=frozenset(v.uid for v in self.fn.scope.owned),
    )
    lifted_ops = {"Map": 0, "Reduce": 0, "Recur": 0, "Expand": 0, "Scatter": 0}
    legacy_stmts: dict[str, int] = {}
    bridge_from_buf = 0
    bridge_to_buf = 0
    for st in walk_ssa_stmts(ssa_fn.body):
      if isinstance(st, ssa.Map):
        lifted_ops["Map"] += 1
      elif isinstance(st, ssa.Reduce):
        lifted_ops["Reduce"] += 1
      elif isinstance(st, ssa.Recur):
        lifted_ops["Recur"] += 1
      elif isinstance(st, ssa.Expand):
        lifted_ops["Expand"] += 1
      elif isinstance(st, ssa.Scatter):
        lifted_ops["Scatter"] += 1
      elif isinstance(st, ssa.LegacyStmt):
        cls_name = type(st.stmt).__name__
        legacy_stmts[cls_name] = legacy_stmts.get(cls_name, 0) + 1
      elif isinstance(st, ssa.BridgeFromBuf):
        bridge_from_buf += 1
      elif isinstance(st, ssa.BridgeToBuf):
        bridge_to_buf += 1
    ssa_fn._ssa_lift_stats = {
      "lifted_ops": lifted_ops,
      "legacy_stmts": legacy_stmts,
      "bridge_from_buf": bridge_from_buf,
      "bridge_to_buf": bridge_to_buf,
    }
    return ssa_fn


def lift_ir_to_ssa(fn: ir.Function) -> ssa.Function:
  """Lift an ``ir.Function`` into a verified 5-op :class:`~parakeet.ssa.ir.Function`."""
  return _Lifter(fn).run()


__all__ = ["lift_ir_to_ssa"]
