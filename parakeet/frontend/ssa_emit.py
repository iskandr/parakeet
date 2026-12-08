"""Direct Level-0 5-Op Value SSA emission from the Parakeet frontend.

Instead of emitting flat pointer arithmetic (``Load(buf, off + i*s0 + j*s1)``)
and later reverse-engineering N-D coordinates back out in :mod:`parakeet.ssa.lift`,
:class:`DirectSSAEmitter` captures exact frontend provenance on every concrete
:class:`~parakeet.syntax.values.ArrayVal`, view (``remap`` / ``reshape``),
``Load``, ``Store``, and data-parallel operator during elaboration, and emits a
verified pure 5-op :class:`~parakeet.ssa.ir.Function` directly with zero
``LegacyStmt`` nodes and zero stride reverse-engineering.

Functions containing unsupported imperative constructs (mutable ``defaultdict``
or ``LocalSet`` tables, ``ParLoop``, unstructured ``break``/``continue``,
aliasing writable array parameters, or opaque impure runtime calls) bail out
cleanly with an explicit ``bailout_reason`` so the pipeline falls back safely.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..ndtypes import BufType, Int64, ScalarType
from ..ssa import ir as ssa
from ..ssa.analysis import clone_ssa_block
from ..ssa.ir import (
  RecurInitRegion,
  SetItem,
  SetSlice,
  TensorGet,
  TensorType,
  subst_ssa_expr,
  walk_ssa_expr,
  walk_ssa_stmts,
)
from ..ssa.verify import verify_ssa
from ..syntax import ir, ops
from ..syntax.values import ArrayVal


class _DirectBailout(Exception):
  """Raised internally when a function uses a construct outside direct SSA emission."""

  def __init__(self, reason: str) -> None:
    super().__init__(reason)
    self.reason = reason


def _is_const_int(e: ir.Expr, val: int) -> bool:
  return isinstance(e, ir.Const) and not isinstance(e.value, bool) and int(e.value) == val


def _const_int(e: ir.Expr) -> int | None:
  if isinstance(e, ir.Const) and not isinstance(e.value, bool) and isinstance(e.value, int):
    return int(e.value)
  return None


def _row_major_strides(shape: tuple[ir.Expr, ...]) -> tuple[ir.Expr, ...]:
  if not shape:
    return ()
  strides: list[ir.Expr] = [ops.ONE] * len(shape)
  acc: ir.Expr = ops.ONE
  for k in range(len(shape) - 1, -1, -1):
    strides[k] = acc
    if k > 0:
      acc = ops.imul(acc, shape[k]) if not _is_const_int(acc, 1) else shape[k]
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


def _expr_has_impure_rtcall(e: ir.Expr) -> bool:
  t = type(e)
  if t is ir.Const or t is ir.Var or t is ir.Null:
    return False
  for n in ir.walk_expr(e):
    if type(n) is ir.RtCall and not n.pure:  # type: ignore[union-attr]
      return True
  return False


def _expr_uses_var(e: ir.Expr, uids: set[int]) -> bool:
  if not uids:
    return False
  t = type(e)
  if t is ir.Const or t is ir.Null:
    return False
  if t is ir.Var:
    return e.uid in uids  # type: ignore[union-attr]
  return any(type(n) is ir.Var and n.uid in uids for n in ir.walk_expr(e))  # type: ignore[union-attr]


def _strip_empty_release_scope(stmts: list[ir.Stmt]) -> list[ir.Stmt]:
  return [s for s in stmts if not (isinstance(s, ir.ReleaseScope) and not s.scope.owned)]


def _has_direct_loop_jump(stmts: list[ir.Stmt]) -> bool:
  for st in stmts:
    if isinstance(st, (ir.Break, ir.Continue)):
      return True
    if isinstance(st, ir.If):
      if _has_direct_loop_jump(st.then) or _has_direct_loop_jump(st.orelse):
        return True
  return False


def _affine_coord(start: ir.Expr, idx: ir.Expr, step: ir.Expr) -> ir.Expr:
  if _is_const_int(step, 0):
    return start
  term = idx if _is_const_int(step, 1) else ops.imul(idx, step)
  return term if _is_const_int(start, 0) else ops.iadd(start, term)


def _unravel_flat(flat: ir.Expr, shape: tuple[ir.Expr, ...]) -> tuple[ir.Expr, ...]:
  if not shape:
    return ()
  if len(shape) == 1:
    return (flat,)
  coords_rev: list[ir.Expr] = []
  rem = flat
  for k in range(len(shape) - 1, 0, -1):
    dim = shape[k]
    if _is_const_int(dim, 1):
      coords_rev.append(ops.ZERO)
      continue
    denom = dim if (isinstance(dim, ir.Const) and isinstance(dim.value, int) and dim.value > 0) else ops.imax(dim, 1)
    coords_rev.append(ops.imod(rem, denom))
    rem = ops.idiv(rem, denom)
  coords_rev.append(rem)
  return tuple(reversed(coords_rev))


def _ravel_coords(coords: tuple[ir.Expr, ...], shape: tuple[ir.Expr, ...]) -> ir.Expr:
  if not coords:
    return ops.ZERO
  if len(coords) == 1:
    return coords[0]
  strides = _row_major_strides(shape)
  acc: ir.Expr | None = None
  for c, st in zip(coords, strides):
    if _is_const_int(c, 0):
      continue
    term = c if _is_const_int(st, 1) else ops.imul(c, st)
    acc = term if acc is None else ops.iadd(acc, term)
  return ops.ZERO if acc is None else acc


def _reshape_coords(
  coords: tuple[ir.Expr, ...],
  dst_shape: tuple[ir.Expr, ...],
  src_shape: tuple[ir.Expr, ...],
) -> tuple[ir.Expr, ...]:
  if len(dst_shape) == len(src_shape) and all(ir.same(a, b) for a, b in zip(dst_shape, src_shape)):
    return coords
  flat = _ravel_coords(coords, dst_shape)
  return _unravel_flat(flat, src_shape)


def _resolve_array_coords(
  arr: ArrayVal,
  coords: tuple[ir.Expr, ...],
  *,
  flat: bool = False,
) -> tuple[ArrayVal, tuple[ir.Expr, ...]]:
  """Walk ``arr.view_parent`` to the root concrete :class:`ArrayVal` and compute exact root N-D coordinates."""
  cur = arr
  cur_coords = _unravel_flat(coords[0], cur.shape) if flat else coords
  seen: set[int] = set()
  while cur.view_parent is not None and cur.view_spec is not None:
    if id(cur) in seen:
      raise _DirectBailout("cyclic_view_lineage")
    seen.add(id(cur))
    kind = cur.view_spec[0]
    if kind == "remap":
      mapping = cur.view_spec[1]
      cur_coords = tuple(
        start if j is None else _affine_coord(start, cur_coords[j], step) for j, start, step in mapping
      )
      cur = cur.view_parent
    elif kind == "reshape":
      src_shape, dst_shape = cur.view_spec[1], cur.view_spec[2]
      cur_coords = _reshape_coords(cur_coords, dst_shape, src_shape)
      cur = cur.view_parent
    else:
      raise _DirectBailout(f"unknown_view_spec:{kind}")
  return cur, cur_coords


def _extract_setslice_spec(
  dest: ArrayVal,
) -> tuple[ArrayVal, tuple[ir.Expr, ...], tuple[ir.Expr, ...], tuple[ir.Expr, ...], tuple[int | None, ...]] | None:
  """If ``dest`` is a positive-step monotonic slice view of its root array, return
  ``(root, starts, stops, steps, axis_from_dest)`` where ``axis_from_dest[k]`` is
  the dest axis index feeding root axis ``k`` (or ``None`` if root axis ``k`` is fixed).
  """
  if dest.view_parent is None or dest.view_spec is None:
    return None
  # Compose remap chain onto root (only pure remap chains)
  cur = dest
  chain: list[tuple[ArrayVal, tuple[tuple[int | None, ir.Expr, ir.Expr], ...]]] = []
  while cur.view_parent is not None:
    if cur.view_spec is None or cur.view_spec[0] != "remap":
      return None
    chain.append((cur, cur.view_spec[1]))
    cur = cur.view_parent
  root = cur
  # Compose mappings from root down to dest
  # Start with identity on dest: dim j -> (j, 0, 1)
  if len(chain) == 1:
    _, mapping = chain[0]
  else:
    # Compose iteratively from dest upward to root
    cur_map: list[tuple[int | None, ir.Expr, ir.Expr]] = [(j, ops.ZERO, ops.ONE) for j in range(dest.rank)]
    for _, parent_map in chain:
      new_map: list[tuple[int | None, ir.Expr, ir.Expr]] = []
      for j, p_start, p_step in parent_map:
        if j is None:
          new_map.append((None, p_start, ops.ZERO))
        else:
          dj, c_start, c_step = cur_map[j]
          comb_start = _affine_coord(p_start, c_start, p_step)
          comb_step = ops.ZERO if dj is None else (c_step if _is_const_int(p_step, 1) else ops.imul(c_step, p_step))
          new_map.append((dj, comb_start, comb_step))
      cur_map = new_map
    mapping = tuple(cur_map)

  starts: list[ir.Expr] = []
  stops: list[ir.Expr] = []
  steps: list[ir.Expr] = []
  axis_from_dest: list[int | None] = []
  last_j = -1
  for j, start, step in mapping:
    if j is None:
      starts.append(start)
      stops.append(ops.iadd(start, ops.ONE))
      steps.append(ops.ONE)
      axis_from_dest.append(None)
    else:
      c_step = _const_int(step)
      if c_step is None or c_step <= 0:
        return None
      if j <= last_j:
        return None  # transposed or repeated axis -> use ordered Scatter
      last_j = j
      dim = dest.shape[j]
      span = dim if c_step == 1 else ops.imul(dim, step)
      stop = span if _is_const_int(start, 0) else ops.iadd(start, span)
      starts.append(start)
      stops.append(stop)
      steps.append(step)
      axis_from_dest.append(j)

  # Every dest axis must be mapped to a root axis
  used_dest_axes = {j for j in axis_from_dest if j is not None}
  if len(used_dest_axes) != dest.rank:
    return None
  return root, tuple(starts), tuple(stops), tuple(steps), tuple(axis_from_dest)


@dataclass(slots=True)
class _InlineADRecord:
  start_stmt_id: int
  n_stmts: int
  ad_ssa_fn: ssa.Function
  param_actuals: list[Any]
  out_vals: list[Any]


@dataclass(slots=True)
class _DirectBufState:
  buf_var: ir.Var
  shape: tuple[ir.Expr, ...]
  offset: ir.Expr
  strides: tuple[ir.Expr, ...]
  current_val: ssa.Val
  writable: bool = False
  is_param: bool = False
  disjoint: bool = True
  is_unit_contig: bool = True
  zero_rank_wrapped: bool = False
  alias_of: ir.Var | None = None


class DirectSSAEmitter:
  """Records frontend array/view/load/store provenance and emits verified 5-op Value SSA directly."""

  def __init__(self) -> None:
    self.alloc_meta: dict[int, tuple[ScalarType, tuple[ir.Expr, ...], bool]] = {}
    self.array_meta: dict[int, ArrayVal] = {}
    self.load_meta: dict[int, tuple[ArrayVal, tuple[ir.Expr, ...], bool]] = {}
    self.store_meta: dict[int, tuple[ArrayVal, tuple[ir.Expr, ...]]] = {}
    self.scatter_meta: dict[int, tuple[tuple[ArrayVal, ...], tuple[ir.Expr, ...]]] = {}
    self.target_assign_meta: dict[int, tuple[ArrayVal, ArrayVal]] = {}
    self.inline_ad: dict[int, _InlineADRecord] = {}
    self.bailout_hint: str | None = None

  def record_target_assign(self, stmt: ir.Assign, target: ArrayVal, src: ArrayVal) -> None:
    self.target_assign_meta[id(stmt)] = (target, src)

  def record_array(self, arr: ArrayVal) -> None:
    if arr.buf is not None and arr.view_parent is None:
      self.array_meta[arr.buf.uid] = arr

  def record_alloc(self, buf: ir.Var, elt: ScalarType, shape: tuple[ir.Expr, ...], zero: bool) -> None:
    self.alloc_meta[buf.uid] = (elt.strong, tuple(shape), bool(zero))

  def record_load(
    self,
    load: ir.Load,
    arr: ArrayVal,
    coords: tuple[ir.Expr, ...],
    *,
    flat: bool = False,
  ) -> None:
    self.load_meta[id(load)] = (arr, tuple(coords), flat)

  def record_store(self, store: ir.Store, arr: ArrayVal, coords: tuple[ir.Expr, ...]) -> None:
    self.store_meta[id(store)] = (arr, tuple(coords))

  def record_scatter(
    self,
    stmt: ir.IndexScatter,
    dest_arrays: tuple[ArrayVal, ...],
    dest_coords: tuple[ir.Expr, ...],
  ) -> None:
    self.scatter_meta[id(stmt)] = (tuple(dest_arrays), tuple(dest_coords))

  def record_ad_inline(
    self,
    start_stmt: ir.Stmt,
    n_stmts: int,
    ad_ssa_fn: ssa.Function,
    param_actuals: list[Any],
    out_vals: list[Any],
  ) -> None:
    self.inline_ad[id(start_stmt)] = _InlineADRecord(
      start_stmt_id=id(start_stmt),
      n_stmts=n_stmts,
      ad_ssa_fn=ad_ssa_fn,
      param_actuals=list(param_actuals),
      out_vals=list(out_vals),
    )

  def emit_function(
    self,
    fn: ir.Function,
    *,
    lift_control_flow: bool = True,
    verify: bool = False,
  ) -> tuple[ssa.Function | None, str | None]:
    """Build a verified pure 5-op :class:`~parakeet.ssa.ir.Function` directly from ``fn``.

    Returns ``(ssa_fn, None)`` on success, or ``(None, reason)`` if any construct
    requires fallback.
    """
    if self.bailout_hint is not None:
      return None, self.bailout_hint
    builder = _DirectFunctionBuilder(self, fn, lift_control_flow=lift_control_flow)
    try:
      ssa_fn = builder.run()
    except _DirectBailout as exc:
      return None, exc.reason
    if verify:
      try:
        verify_ssa(ssa_fn, f"direct_ssa_emit({fn.name})", allow_legacy=False)
      except Exception as exc:  # noqa: BLE001
        return None, f"verify_failed:{exc}"
    return ssa_fn, None


def _count_var_defs(fn: ir.Function) -> tuple[dict[int, int], dict[int, ir.Var]]:
  counts: dict[int, int] = {}
  by_uid: dict[int, ir.Var] = {}
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      for v in (p.buf, p.offset, *p.shape, *(p.strides or ())):
        if isinstance(v, ir.Var):
          counts[v.uid] = counts.get(v.uid, 0) + 1
          by_uid[v.uid] = v
    else:
      counts[p.uid] = counts.get(p.uid, 0) + 1
      by_uid[p.uid] = p
  for s in ir.walk_stmts(fn.body):
    for v in ir.stmt_defs(s):
      counts[v.uid] = counts.get(v.uid, 0) + 1
      by_uid[v.uid] = v
  return counts, by_uid


def _find_gc_keep_bufs(fn: ir.Function) -> set[int]:
  """Identify write-only GC retention slots (``keep_*``) used only in Release / LHS of Buf Assign."""
  used: set[int] = set()
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      used.add(p.buf.uid)
    elif isinstance(p, ir.Var) and isinstance(p.type, BufType):
      used.add(p.uid)
  for r in fn.results:
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      used.add(r.buf.uid)
    elif isinstance(r, ir.Expr):
      for n in ir.walk_expr(r):
        if isinstance(n, ir.Var) and isinstance(n.type, BufType):
          used.add(n.uid)
  keep_cands: set[int] = set()
  for st in ir.walk_stmts(fn.body):
    if isinstance(st, ir.Release):
      keep_cands.add(st.var.uid)
    elif isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
      keep_cands.add(st.var.uid)
      for n in ir.walk_expr(st.value):
        if isinstance(n, ir.Var) and isinstance(n.type, BufType):
          used.add(n.uid)
    elif isinstance(st, ir.Alloc):
      used.add(st.var.uid)
    else:
      for e in ir.stmt_exprs(st):
        for n in ir.walk_expr(e):
          if isinstance(n, ir.Var) and isinstance(n.type, BufType):
            used.add(n.uid)
          elif isinstance(n, ir.Load):
            used.add(n.buf.uid)
      if isinstance(st, ir.Store):
        used.add(st.buf.uid)
      elif isinstance(st, ir.Incref) and isinstance(st.buf, ir.Var):
        used.add(st.buf.uid)
      elif isinstance(st, ir.IndexScatter):
        for u in st.updates:
          used.add(u.buf.uid)
      elif isinstance(st, ir.IndexWavefront):
        for fb in st.results:
          if isinstance(fb.type, BufType):
            used.add(fb.uid)
      elif isinstance(st, ir.CallSub):
        for ov in st.outs:
          if isinstance(ov.type, BufType):
            used.add(ov.uid)
  return keep_cands - used


def _find_pure_int_aliases(fn: ir.Function, by_uid: dict[int, ir.Var]) -> set[int]:
  non_self: dict[int, list[ir.Expr | None]] = {}
  for st in ir.walk_stmts(fn.body):
    if isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType):
      if isinstance(st.value, ir.Var) and st.value.uid == st.var.uid:
        continue
      non_self.setdefault(st.var.uid, []).append(st.value)
    else:
      for dv in ir.stmt_defs(st):
        if not isinstance(dv.type, BufType):
          non_self.setdefault(dv.uid, []).append(None)
  param_uids = {p.uid for p in fn.params if isinstance(p, ir.Var)}
  out: set[int] = set()
  for uid, writes in non_self.items():
    if uid in param_uids or len(writes) != 1:
      continue
    rhs = writes[0]
    v = by_uid.get(uid)
    if v is not None and isinstance(v.type, ScalarType) and v.type.kind != "f" and isinstance(rhs, (ir.Var, ir.Const)):
      out.add(uid)
  return out


class _DirectFunctionBuilder:
  def __init__(self, emitter: DirectSSAEmitter, fn: ir.Function, *, lift_control_flow: bool = True) -> None:
    self.emitter = emitter
    self.fn = fn
    self.lift_control_flow = lift_control_flow
    self.def_counts, self.var_by_uid = _count_var_defs(fn)
    self.gc_keep_bufs = _find_gc_keep_bufs(fn)
    self.pure_int_aliases = _find_pure_int_aliases(fn, self.var_by_uid)
    self.ad_hooks: dict[int, tuple] = dict(getattr(fn, "_ssa_ad_hooks", {}) or {})
    self.buf_states: dict[int, _DirectBufState] = {}
    self.var_to_ssa: dict[int, ssa.Val] = {}
    self.var_subst: dict[int, ir.Expr] = {}
    self.val_to_ir_var: dict[int, ir.Var] = {}
    self.param_tensors: dict[int, ssa.Val] = {}
    self.claimed_ir_vars: set[int] = set()
    self.param_layouts: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...]]] = {}
    self.materialized_bufs: set[int] = set()
    self._non_disjoint_params = [p.buf.uid for p in fn.params if isinstance(p, ir.ArrayParam) and not p.disjoint]
    self._has_aliasing_writable_params = len(self._non_disjoint_params) > 1 and any(
      isinstance(p, ir.ArrayParam) and p.writes and not p.disjoint for p in fn.params
    )

  def _fresh_ssa(self, name: str, ty: ssa.ValueType) -> ssa.Val:
    return ssa.Val(name, ty)

  def _emit_const(self, var: ir.Var, val: ir.Expr, out: list[ssa.Stmt]) -> ssa.Val:
    sv = self._fresh_ssa(var.name, var.type)
    self.var_to_ssa[var.uid] = sv
    self.var_by_uid[var.uid] = var
    ir_hint = None
    if self.def_counts.get(var.uid, 0) == 1 and var.uid not in self.claimed_ir_vars:
      self.claimed_ir_vars.add(var.uid)
      self.val_to_ir_var[sv.uid] = var
      ir_hint = var
    out.append(ssa.Const(sv, val, ir_var=ir_hint))
    return sv

  def _snapshot(self):
    buf_snap = {
      uid: _DirectBufState(
        buf_var=st.buf_var,
        shape=st.shape,
        offset=st.offset,
        strides=st.strides,
        current_val=st.current_val,
        writable=st.writable,
        is_param=st.is_param,
        disjoint=st.disjoint,
        is_unit_contig=st.is_unit_contig,
        zero_rank_wrapped=st.zero_rank_wrapped,
        alias_of=st.alias_of,
      )
      for uid, st in self.buf_states.items()
    }
    return (dict(self.var_to_ssa), dict(self.var_subst), buf_snap)

  def _restore(self, snap) -> None:
    v2s, vsub, bsnap = snap
    self.var_to_ssa = v2s
    self.var_subst = vsub
    self.buf_states = bsnap

  def _resolve_store(self, st: ir.Store) -> tuple[ArrayVal | None, _DirectBufState, tuple[ir.Expr, ...]]:
    """Return ``(dest_arr_or_None, root_buf_state, root_coords)`` for ``st`` with zero stride decomposition."""
    if st.atomic is not None:
      raise _DirectBailout("atomic_store")
    meta = self.emitter.store_meta.get(id(st))
    if meta is not None:
      arr, coords = meta
      root_arr, root_coords = _resolve_array_coords(arr, coords, flat=False)
      assert root_arr.buf is not None
      bstate = self.buf_states.get(root_arr.buf.uid)
      if bstate is None:
        raise _DirectBailout("untracked_store_buf")
      if bstate.zero_rank_wrapped and len(root_coords) == 0:
        return arr, bstate, (ops.ZERO,)
      if bstate.current_val.ty.ndim != len(root_coords):  # type: ignore[union-attr]
        raise _DirectBailout("store_rank_mismatch")
      return arr, bstate, root_coords
    bstate = self.buf_states.get(st.buf.uid)
    if bstate is None:
      raise _DirectBailout("untracked_store_buf")
    if bstate.zero_rank_wrapped and _is_const_int(st.index, 0):
      return None, bstate, (ops.ZERO,)
    ty = bstate.current_val.ty
    if isinstance(ty, TensorType):
      if ty.ndim == 0 and _is_const_int(st.index, 0):
        return None, bstate, ()
      if ty.ndim == 1 and bstate.is_unit_contig:
        return None, bstate, (st.index,)
    raise _DirectBailout("untracked_nd_store")

  def _lift_expr(self, e: ir.Expr, *, bound: frozenset[int] = frozenset()) -> ir.Expr:
    t = type(e)
    if t is ir.Const or t is ir.Null or t is ssa.Val:
      return e
    if t is ir.Var:
      assert isinstance(e, ir.Var)
      if e.uid in bound:
        return e
      if e.uid in self.var_subst:
        sub_e = self.var_subst[e.uid]
        if sub_e is e or (isinstance(sub_e, ir.Var) and sub_e.uid == e.uid):
          return e
        return self._lift_expr(sub_e, bound=bound)
      if e.uid in self.var_to_ssa:
        return self.var_to_ssa[e.uid]
      if isinstance(e.type, BufType):
        raise _DirectBailout("raw_buf_var_in_expr")
      return e
    if t is ir.Load:
      assert isinstance(e, ir.Load)
      return self._lift_load(e, bound=bound)
    if t is ir.Prim:
      assert isinstance(e, ir.Prim)
      args = tuple(self._lift_expr(a, bound=bound) for a in e.args)
      return e if all(x is y for x, y in zip(args, e.args)) else ir.Prim(e.op, args, e.type)
    if t is ir.Cast:
      assert isinstance(e, ir.Cast)
      arg = self._lift_expr(e.arg, bound=bound)
      return e if arg is e.arg else ir.Cast(arg, e.type)
    if t is ir.RtCall:
      assert isinstance(e, ir.RtCall)
      if not e.pure:
        raise _DirectBailout(f"impure_rtcall:{e.name}")
      args = tuple(self._lift_expr(a, bound=bound) for a in e.args)
      return e if all(x is y for x, y in zip(args, e.args)) else ir.RtCall(e.name, args, e.type, e.pure)
    if t is TensorGet:
      assert isinstance(e, TensorGet)
      coords = tuple(self._lift_expr(c, bound=bound) for c in e.coords)
      return TensorGet(e.tensor, coords)
    raise _DirectBailout(f"unsupported_expr:{type(e).__name__}")

  def _lift_load(self, load: ir.Load, *, bound: frozenset[int] = frozenset()) -> ir.Expr:
    meta = self.emitter.load_meta.get(id(load))
    if meta is not None:
      arr, coords, is_flat = meta
      root_arr, root_coords = _resolve_array_coords(arr, coords, flat=is_flat)
      assert root_arr.buf is not None
      bstate = self.buf_states.get(root_arr.buf.uid)
      if bstate is None:
        raise _DirectBailout("untracked_load_buf")
      if bstate.zero_rank_wrapped and len(root_coords) == 0:
        return TensorGet(bstate.current_val, (ops.ZERO,))
      lifted_coords = tuple(self._lift_expr(c, bound=bound) for c in root_coords)
      ty = bstate.current_val.ty
      if not isinstance(ty, TensorType) or ty.ndim != len(lifted_coords):
        raise _DirectBailout("load_rank_mismatch")
      return TensorGet(bstate.current_val, lifted_coords)
    # Fallback ONLY for direct 0D/1D unit-contiguous loads (no stride decomposition)
    bstate = self.buf_states.get(load.buf.uid)
    if bstate is not None:
      ty = bstate.current_val.ty
      if isinstance(ty, TensorType):
        if bstate.zero_rank_wrapped and _is_const_int(load.index, 0):
          return TensorGet(bstate.current_val, (ops.ZERO,))
        if ty.ndim == 0 and _is_const_int(load.index, 0):
          return TensorGet(bstate.current_val, ())
        if ty.ndim == 1 and bstate.is_unit_contig:
          return TensorGet(bstate.current_val, (self._lift_expr(load.index, bound=bound),))
    raise _DirectBailout("untracked_load")

  def _lift_fold(self, f: ir.Fold, *, bound: frozenset[int] = frozenset()) -> ir.Fold:
    def lx(expr: ir.Expr) -> ir.Expr:
      return self._lift_expr(expr, bound=bound)

    def _lift_comb_block(stmts: list[ir.Stmt], bvars: frozenset[int]) -> tuple[list[ir.Stmt], frozenset[int]]:
      out: list[ir.Stmt] = []
      cur_b = bvars
      for st in stmts:
        if isinstance(st, ir.Assign):
          if isinstance(st.var.type, BufType):
            raise _DirectBailout("fold_combine_buf_assign")
          out.append(ir.Assign(st.var, self._lift_expr(st.value, bound=cur_b)))
          cur_b = cur_b | {st.var.uid}
        elif isinstance(st, ir.If):
          cond = self._lift_expr(st.cond, bound=cur_b)
          tb, tb_b = _lift_comb_block(st.then, cur_b)
          eb, eb_b = _lift_comb_block(st.orelse, cur_b)
          out.append(ir.If(cond, tb, eb))
          cur_b = tb_b | eb_b
        elif isinstance(st, ir.Check):
          out.append(
            ir.Check(
              self._lift_expr(st.cond, bound=cur_b), st.err, tuple(self._lift_expr(a, bound=cur_b) for a in st.args)
            )
          )
        elif isinstance(st, ir.Comment):
          continue
        elif isinstance(st, ir.ReleaseScope) and not st.scope.owned:
          continue
        else:
          raise _DirectBailout(f"fold_combine_stmt:{type(st).__name__}")
      return out, cur_b

    comb_bound = bound | {f.a.uid, f.b.uid}
    for c in f.carries:
      comb_bound = comb_bound | {c.a.uid, c.b.uid}
    lifted_combine, comb_bound = _lift_comb_block(f.combine, comb_bound)
    lifted_carries = [
      ir.Carry(
        result=c.result,
        value=lx(c.value),
        a=c.a,
        b=c.b,
        combined=self._lift_expr(c.combined, bound=comb_bound),
        init=None if c.init is None else lx(c.init),
      )
      for c in f.carries
    ]
    return ir.Fold(
      result=f.result,
      value=lx(f.value),
      a=f.a,
      b=f.b,
      combine=lifted_combine,
      combined=self._lift_expr(f.combined, bound=comb_bound),
      init=None if f.init is None else lx(f.init),
      op=f.op,
      empty=f.empty,
      carries=lifted_carries,
    )

  def _try_emit_alloc_map(
    self,
    block: list[ir.Stmt],
    idx: int,
    out: list[ssa.Stmt],
    *,
    bound: frozenset[int],
  ) -> int | None:
    """Match ``Alloc+ [pure scalar Assign*] IndexMap`` writing every allocated tensor at ``s.index``."""
    allocs: list[ir.Alloc] = []
    setup: list[ir.Assign] = []
    j = idx
    while j < len(block):
      st = block[j]
      if isinstance(st, ir.Alloc):
        if st.zero or st.stack:
          return None
        allocs.append(st)
        j += 1
      elif isinstance(st, ir.Assign):
        if isinstance(st.var.type, BufType) or _expr_has_impure_rtcall(st.value):
          return None
        if _expr_uses_var(st.value, {a.var.uid for a in allocs}):
          return None
        setup.append(st)
        j += 1
      else:
        break
    if not allocs or j >= len(block) or not isinstance(block[j], ir.IndexMap):
      return None
    mp = block[j]
    alloc_by_uid = {a.var.uid: a for a in allocs}

    # Collect top-level stores targeting the freshly allocated buffers (allowing interleaved scalar Assigns)
    eff_body = _strip_empty_release_scope(mp.body)
    alloc_uids = set(alloc_by_uid)
    head: list[ir.Stmt] = []
    tail_stores: list[ir.Store] = []
    for st in eff_body:
      if isinstance(st, ir.Store) and st.buf.uid in alloc_uids:
        tail_stores.append(st)
      else:
        head.append(st)
    if len(tail_stores) != len(allocs):
      return None
    # Make sure non-store body statements do not read or write any of the allocated buffers
    for hs in ir.walk_stmts(head):
      if isinstance(hs, ir.Store) and hs.buf.uid in alloc_uids:
        return None
      for ex in ir.stmt_exprs(hs):
        if _expr_uses_var(ex, alloc_uids):
          return None
    # Verify every store targets a distinct alloc at exact coordinates `mp.index`
    ordered_allocs: list[ir.Alloc] = []
    ordered_stores: list[ir.Store] = []
    zero_rank_wrapped = False
    seen_out: set[int] = set()
    for st in tail_stores:
      assert isinstance(st, ir.Store)
      if st.atomic is not None or st.buf.uid not in alloc_by_uid or st.buf.uid in seen_out:
        return None
      meta = self.emitter.store_meta.get(id(st))
      am = self.emitter.alloc_meta.get(st.buf.uid)
      if meta is not None:
        dest_arr, coords = meta
        if dest_arr.view_parent is not None:
          return None
        if len(coords) == 0 and len(mp.shape) == 1 and _is_const_int(mp.shape[0], 1):
          zero_rank_wrapped = True
        elif len(coords) != len(mp.index) or not all(
          isinstance(c, ir.Var) and c.uid == iv.uid for c, iv in zip(coords, mp.index)
        ):
          return None
      elif (
        am is not None
        and len(am[1]) == 1
        and len(mp.index) == 1
        and isinstance(st.index, ir.Var)
        and st.index.uid == mp.index[0].uid
      ):
        pass
      elif am is None and len(mp.index) == 1 and isinstance(st.index, ir.Var) and st.index.uid == mp.index[0].uid:
        pass
      else:
        return None
      if am is not None and not zero_rank_wrapped:
        if len(am[1]) != len(mp.shape):
          return None
      seen_out.add(st.buf.uid)
      ordered_allocs.append(alloc_by_uid[st.buf.uid])
      ordered_stores.append(st)

    # Emit setup scalar assigns first
    for s_asgn in setup:
      if s_asgn.var.uid in self.pure_int_aliases:
        self.var_subst[s_asgn.var.uid] = self._lift_expr(s_asgn.value, bound=bound)
      else:
        self._emit_const(s_asgn.var, self._lift_expr(s_asgn.value, bound=bound), out)

    lifted_shape = tuple(self._lift_expr(d, bound=bound) for d in mp.shape)
    inner_bound = bound | {iv.uid for iv in mp.index}
    snap = self._snapshot()
    ssa_body: list[ssa.Stmt] = []
    try:
      self._emit_block(head, ssa_body, bound=inner_bound)
      yields = tuple(self._lift_expr(st.value, bound=inner_bound) for st in ordered_stores)
    finally:
      self._restore(snap)

    res_vals: list[ssa.Val] = []
    for a in ordered_allocs:
      ty = TensorType(a.var.type.elt, lifted_shape)
      rv = self._fresh_ssa(a.var.name, ty)
      res_vals.append(rv)
      self.val_to_ir_var[rv.uid] = a.var
      if (arr_m := self.emitter.array_meta.get(a.var.uid)) is not None:
        arr_m.ssa_val = rv
      self.buf_states[a.var.uid] = _DirectBufState(
        buf_var=a.var,
        shape=lifted_shape,
        offset=ops.ZERO,
        strides=_row_major_strides(lifted_shape),
        current_val=rv,
        writable=True,
        is_param=False,
        disjoint=True,
        is_unit_contig=True,
        zero_rank_wrapped=zero_rank_wrapped,
      )
    out.append(
      ssa.Map(
        shape=lifted_shape,
        indices=mp.index,
        body=ssa_body,
        results=tuple(res_vals),
        yields=yields,
        ordered=mp.ordered,
        parallel=mp.parallel,
        loc=mp.loc,
      )
    )
    return j + 1

  def _try_emit_alloc_scan(
    self,
    block: list[ir.Stmt],
    idx: int,
    out: list[ssa.Stmt],
    *,
    bound: frozenset[int],
  ) -> int | None:
    """Match ``Alloc+ [pure scalar Assign*] IndexScan`` storing each fold/carry output at ``sc.index``."""
    allocs: list[ir.Alloc] = []
    setup: list[ir.Assign] = []
    j = idx
    while j < len(block):
      st = block[j]
      if isinstance(st, ir.Alloc):
        if st.zero or st.stack:
          return None
        allocs.append(st)
        j += 1
      elif isinstance(st, ir.Assign):
        if isinstance(st.var.type, BufType) or _expr_has_impure_rtcall(st.value):
          return None
        if _expr_uses_var(st.value, {a.var.uid for a in allocs}):
          return None
        setup.append(st)
        j += 1
      else:
        break
    if not allocs or j >= len(block) or not isinstance(block[j], ir.IndexScan):
      return None
    sc = block[j]
    expected_vars = [sc.fold.result, *(c.result for c in sc.fold.carries)]
    if len(allocs) != len(expected_vars):
      return None
    eff_emit = _strip_empty_release_scope(sc.emit)
    if len(eff_emit) != len(allocs) or not all(isinstance(st, ir.Store) for st in eff_emit):
      return None
    alloc_by_uid = {a.var.uid: a for a in allocs}
    ordered_allocs: list[ir.Alloc | None] = [None] * len(expected_vars)
    for st in eff_emit:
      assert isinstance(st, ir.Store)
      if st.atomic is not None or st.buf.uid not in alloc_by_uid:
        return None
      if not (isinstance(st.index, ir.Var) and st.index.uid == sc.index.uid):
        return None
      val_v = st.value.arg if isinstance(st.value, ir.Cast) else st.value
      if not isinstance(val_v, ir.Var):
        return None
      matched = -1
      for k, ev in enumerate(expected_vars):
        if val_v.uid == ev.uid and ordered_allocs[k] is None:
          matched = k
          break
      if matched < 0:
        return None
      ordered_allocs[matched] = alloc_by_uid[st.buf.uid]
    if any(x is None for x in ordered_allocs):
      return None

    for s_asgn in setup:
      if s_asgn.var.uid in self.pure_int_aliases:
        self.var_subst[s_asgn.var.uid] = self._lift_expr(s_asgn.value, bound=bound)
      else:
        self._emit_const(s_asgn.var, self._lift_expr(s_asgn.value, bound=bound), out)

    n_expr = self._lift_expr(sc.n, bound=bound)
    inner_bound = bound | {sc.index.uid}
    snap = self._snapshot()
    step_body: list[ssa.Stmt] = []
    try:
      self._emit_block(sc.body, step_body, bound=inner_bound)
      lifted_fold = self._lift_fold(sc.fold, bound=inner_bound)
    finally:
      self._restore(snap)

    fields = tuple([sc.fold.result.type.strong, *(c.result.type.strong for c in sc.fold.carries)])
    inits = tuple(
      [
        lifted_fold.init if lifted_fold.init is not None else ir.Const(0, fields[0]),
        *(c.init if c.init is not None else ir.Const(0, fields[k + 1]) for k, c in enumerate(lifted_fold.carries)),
      ]
    )
    preds = ((lifted_fold.a, *(c.a for c in lifted_fold.carries)),)
    res_vals: list[ssa.Val] = []
    for a, _ft in zip(ordered_allocs, fields):
      assert a is not None
      rv = self._fresh_ssa(a.var.name, TensorType(a.var.type.elt, (n_expr,)))
      res_vals.append(rv)
      self.val_to_ir_var[rv.uid] = a.var
      if (arr_m := self.emitter.array_meta.get(a.var.uid)) is not None:
        arr_m.ssa_val = rv
      self.buf_states[a.var.uid] = _DirectBufState(
        buf_var=a.var,
        shape=(n_expr,),
        offset=ops.ZERO,
        strides=(ops.ONE,),
        current_val=rv,
        writable=True,
        is_param=False,
        disjoint=True,
        is_unit_contig=True,
      )
    out.append(
      ssa.Recur(
        shape=(n_expr,),
        indices=(sc.index,),
        offsets=((-1,),),
        fields=fields,
        init_regions=(RecurInitRegion(inits),),
        step_body=step_body,
        results=tuple(res_vals),
        predecessors=preds,
        next_vals=(),
        initial=inits,
        scan_fold=lifted_fold,
        scan_emit=[],
        parallel=sc.parallel,
        loc=sc.loc,
      )
    )
    return j + 1

  def _emit_standalone_map(self, mp: ir.IndexMap, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    eff_body = _strip_empty_release_scope(mp.body)
    if not eff_body:
      return
    # Collect trailing stores
    tail_count = 0
    for st in reversed(eff_body):
      if isinstance(st, ir.Store):
        tail_count += 1
      else:
        break
    if tail_count == 0:
      raise _DirectBailout("map_without_trailing_stores")
    head = eff_body[:-tail_count]
    stores = eff_body[-tail_count:]
    assert all(isinstance(st, ir.Store) for st in stores)

    lifted_shape = tuple(self._lift_expr(d, bound=bound) for d in mp.shape)
    inner_bound = bound | {iv.uid for iv in mp.index}

    # Case 1: Whole-tensor overwrite(s) at exact mp.index
    if len(stores) >= 1:
      whole_targets: list[tuple[_DirectBufState, ir.Store]] = []
      all_whole = True
      seen_bufs: set[int] = set()
      for st in stores:
        assert isinstance(st, ir.Store)
        dest_arr, bstate, root_coords = self._resolve_store(st)
        if bstate.buf_var.uid in seen_bufs:
          all_whole = False
          break
        if (
          (dest_arr is None or dest_arr.view_parent is None)
          and len(root_coords) == len(mp.index)
          and all(isinstance(c, ir.Var) and c.uid == iv.uid for c, iv in zip(root_coords, mp.index))
        ):
          seen_bufs.add(bstate.buf_var.uid)
          whole_targets.append((bstate, st))
        else:
          all_whole = False
          break
      if all_whole and whole_targets:
        snap = self._snapshot()
        ssa_body: list[ssa.Stmt] = []
        try:
          self._emit_block(head, ssa_body, bound=inner_bound)
          yields = tuple(self._lift_expr(st.value, bound=inner_bound) for _, st in whole_targets)
        finally:
          self._restore(snap)
        res_vals: list[ssa.Val] = []
        for bstate, _ in whole_targets:
          cur_bst = self.buf_states[bstate.buf_var.uid]
          rv = self._fresh_ssa(cur_bst.buf_var.name, TensorType(cur_bst.buf_var.type.elt, lifted_shape))
          res_vals.append(rv)
          cur_bst.current_val = rv
          cur_bst.shape = lifted_shape
          cur_bst.strides = _row_major_strides(lifted_shape)
          cur_bst.is_unit_contig = True
        out.append(
          ssa.Map(
            shape=lifted_shape,
            indices=mp.index,
            body=ssa_body,
            results=tuple(res_vals),
            yields=yields,
            ordered=mp.ordered,
            parallel=mp.parallel,
            loc=mp.loc,
          )
        )
        return

    # Single-store cases: SetSlice or ordered Scatter(op="assign")
    if len(stores) == 1:
      st = stores[0]
      assert isinstance(st, ir.Store)
      dest_arr, bstate, root_coords = self._resolve_store(st)
      # Case 2: Monotonic positive-step slice fill -> ssa.SetSlice
      if (
        dest_arr is not None
        and dest_arr.view_parent is not None
        and (meta := self.emitter.store_meta.get(id(st))) is not None
        and len(meta[1]) == len(mp.index)
        and all(isinstance(c, ir.Var) and c.uid == iv.uid for c, iv in zip(meta[1], mp.index))
      ):
        sl_spec = _extract_setslice_spec(dest_arr)
        if sl_spec is not None:
          _, starts, stops, steps, axis_from_dest = sl_spec
          l_starts = tuple(self._lift_expr(a, bound=bound) for a in starts)
          l_stops = tuple(self._lift_expr(b, bound=bound) for b in stops)
          l_steps = tuple(self._lift_expr(c, bound=bound) for c in steps)
          snap = self._snapshot()
          ssa_body = []
          try:
            self._emit_block(head, ssa_body, bound=inner_bound)
            val_e = self._lift_expr(st.value, bound=inner_bound)
          finally:
            self._restore(snap)
          idx_uids = {iv.uid for iv in mp.index}
          val_is_scalar_inv = not ssa_body and not any(
            isinstance(n, ir.Var) and n.uid in idx_uids for n in walk_ssa_expr(val_e)
          )
          if val_is_scalar_inv and not any(isinstance(n, TensorGet) for n in walk_ssa_expr(val_e)):
            rhs_val: ssa.Val | ir.Expr = val_e
          else:
            # Build an ssa.Map matching base rank (inserting length-1 axes for fixed indices)
            full_shape: list[ir.Expr] = []
            full_indices: list[ir.Var] = []
            for ax_k, dest_ax in enumerate(axis_from_dest):
              if dest_ax is None:
                full_shape.append(ops.ONE)
                full_indices.append(ir.Var(f"sl_f{ax_k}", Int64))
              else:
                full_shape.append(lifted_shape[dest_ax])
                full_indices.append(mp.index[dest_ax])
            rhs_t = self._fresh_ssa(f"{bstate.buf_var.name}_rhs", TensorType(bstate.buf_var.type.elt, full_shape))
            out.append(
              ssa.Map(
                shape=tuple(full_shape),
                indices=tuple(full_indices),
                body=ssa_body,
                results=(rhs_t,),
                yields=(val_e,),
                ordered=mp.ordered,
                parallel=mp.parallel,
                loc=mp.loc,
              )
            )
            rhs_val = rhs_t
          cur_bst = self.buf_states[bstate.buf_var.uid]
          new_val = self._fresh_ssa(cur_bst.buf_var.name, cur_bst.current_val.ty)
          out.append(SetSlice(new_val, cur_bst.current_val, l_starts, l_stops, l_steps, rhs_val))
          cur_bst.current_val = new_val
          return

      # Case 3: Ordered fancy-index / non-monotonic overwrite -> ssa.Scatter(ordered=True, op="assign")
      snap = self._snapshot()
      ssa_body = []
      try:
        self._emit_block(head, ssa_body, bound=inner_bound)
        l_dests = tuple(self._lift_expr(c, bound=inner_bound) for c in root_coords)
        l_val = self._lift_expr(st.value, bound=inner_bound)
      finally:
        self._restore(snap)
      cur_bst = self.buf_states[bstate.buf_var.uid]
      new_val = self._fresh_ssa(cur_bst.buf_var.name, cur_bst.current_val.ty)
      out.append(
        ssa.Scatter(
          shape=lifted_shape,
          indices=mp.index,
          updates=(ssa.ScatterUpdate(l_val, "assign", associative=False, commutative=False),),
          dests=l_dests,
          init_tensor=cur_bst.current_val,
          result=new_val,
          ordered=True,
          body=ssa_body,
          parallel=False,
          loc=mp.loc,
        )
      )
      cur_bst.current_val = new_val
      return

    raise _DirectBailout("complex_standalone_map")

  def _emit_reduce(self, s: ir.IndexReduce, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    lifted_shape = tuple(self._lift_expr(d, bound=bound) for d in s.shape)
    inner_bound = bound | {iv.uid for iv in s.index}
    snap = self._snapshot()
    ssa_pre: list[ssa.Stmt] = []
    ssa_body: list[ssa.Stmt] = []
    try:
      self._emit_block(s.pre, ssa_pre, bound=inner_bound)
      lifted_where = None if s.where is None else self._lift_expr(s.where, bound=inner_bound)
      self._emit_block(s.body, ssa_body, bound=inner_bound)
      lifted_folds = tuple(self._lift_fold(f, bound=inner_bound) for f in s.folds)
    finally:
      self._restore(snap)
    res_vals: list[ssa.Val] = []
    for f in lifted_folds:
      rv = self._fresh_ssa(f.result.name, f.result.type)
      res_vals.append(rv)
      self.var_to_ssa[f.result.uid] = rv
      self.var_by_uid[f.result.uid] = f.result
      if self.def_counts.get(f.result.uid, 0) == 1 and f.result.uid not in self.claimed_ir_vars:
        self.claimed_ir_vars.add(f.result.uid)
        self.val_to_ir_var[rv.uid] = f.result
      for c in f.carries:
        cv = self._fresh_ssa(c.result.name, c.result.type)
        res_vals.append(cv)
        self.var_to_ssa[c.result.uid] = cv
        self.var_by_uid[c.result.uid] = c.result
        if self.def_counts.get(c.result.uid, 0) == 1 and c.result.uid not in self.claimed_ir_vars:
          self.claimed_ir_vars.add(c.result.uid)
          self.val_to_ir_var[cv.uid] = c.result
    out.append(
      ssa.Reduce(
        shape=lifted_shape,
        indices=s.index,
        folds=lifted_folds,
        body=ssa_body,
        results=tuple(res_vals),
        where=lifted_where,
        pre=ssa_pre,
        parallel=s.parallel,
        loc=s.loc,
      )
    )

  def _emit_wavefront(self, s: ir.IndexWavefront, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    lifted_shape = tuple(self._lift_expr(d, bound=bound) for d in s.shape)
    lifted_band = None if s.band is None else self._lift_expr(s.band, bound=bound)
    neg_offsets = tuple(tuple(-int(d) for d in off) for off in s.offsets)
    fields = tuple(r.type.strong for r in s.results)
    init_regions = tuple(
      RecurInitRegion(tuple(self._lift_expr(e, bound=bound) for e in bgroup)) for bgroup in s.boundaries
    )
    lifted_initial = tuple(self._lift_expr(e, bound=bound) for e in s.initial)
    pred_uids = {v.uid for pg in s.predecessors for v in pg}
    inner_bound = bound | {v.uid for v in s.coords} | pred_uids
    snap = self._snapshot()
    step_body: list[ssa.Stmt] = []
    try:
      self._emit_block(s.body, step_body, bound=inner_bound)
      lifted_next = tuple(self._lift_expr(nv, bound=inner_bound) for nv in s.next_vals)
    finally:
      self._restore(snap)
    res_vals: list[ssa.Val] = []
    for r in s.results:
      rv = self._fresh_ssa(r.name, r.type)
      res_vals.append(rv)
      self.var_to_ssa[r.uid] = rv
      self.var_by_uid[r.uid] = r
      if self.def_counts.get(r.uid, 0) == 1 and r.uid not in self.claimed_ir_vars:
        self.claimed_ir_vars.add(r.uid)
        self.val_to_ir_var[rv.uid] = r
    max_res: tuple[ssa.Val, ssa.Val, ssa.Val] | None = None
    if s.track_max and s.max_val is not None and s.best_i is not None and s.best_j is not None:
      mv = self._fresh_ssa(s.max_val.name, s.max_val.type)
      bi = self._fresh_ssa(s.best_i.name, s.best_i.type)
      bj = self._fresh_ssa(s.best_j.name, s.best_j.type)
      for ir_v, sv in ((s.max_val, mv), (s.best_i, bi), (s.best_j, bj)):
        self.var_to_ssa[ir_v.uid] = sv
        self.var_by_uid[ir_v.uid] = ir_v
        if self.def_counts.get(ir_v.uid, 0) == 1 and ir_v.uid not in self.claimed_ir_vars:
          self.claimed_ir_vars.add(ir_v.uid)
          self.val_to_ir_var[sv.uid] = ir_v
      max_res = (mv, bi, bj)
    out.append(
      ssa.Recur(
        shape=lifted_shape,
        indices=s.coords,
        offsets=neg_offsets,
        fields=fields,
        init_regions=init_regions,
        step_body=step_body,
        results=tuple(res_vals),
        band=lifted_band,
        predecessors=s.predecessors,
        next_vals=lifted_next,
        initial=lifted_initial,
        normal=s.normal,
        legacy_edges=s.legacy_edges,
        track_max=s.track_max,
        max_results=max_res,
        parallel=True,
        loc=s.loc,
      )
    )

  def _emit_filter(self, s: ir.IndexFilter, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    n_expr = self._lift_expr(s.n, bound=bound)
    inner_bound = bound | {s.index.uid}
    snap = self._snapshot()
    count_body: list[ssa.Stmt] = []
    try:
      self._emit_block(s.body, count_body, bound=inner_bound)
      lifted_keep = self._lift_expr(s.keep, bound=inner_bound)
    finally:
      self._restore(snap)
    cnt_val = self._fresh_ssa(s.count.name, s.count.type)
    self.var_to_ssa[s.count.uid] = cnt_val
    self.var_by_uid[s.count.uid] = s.count
    if self.def_counts.get(s.count.uid, 0) == 1 and s.count.uid not in self.claimed_ir_vars:
      self.claimed_ir_vars.add(s.count.uid)
      self.val_to_ir_var[cnt_val.uid] = s.count
    out_val = self._fresh_ssa(s.out.name, TensorType(s.out.type.elt, (cnt_val,)))
    self.val_to_ir_var[out_val.uid] = s.out
    if (arr_m := self.emitter.array_meta.get(s.out.uid)) is not None:
      arr_m.ssa_val = out_val
    self.buf_states[s.out.uid] = _DirectBufState(
      buf_var=s.out,
      shape=(cnt_val,),
      offset=ops.ZERO,
      strides=(ops.ONE,),
      current_val=out_val,
      writable=True,
      is_param=False,
      disjoint=True,
      is_unit_contig=True,
    )
    out.append(
      ssa.Expand(
        shape=(n_expr,),
        indices=(s.index,),
        count_body=count_body,
        emit_body=[],
        flat_result=out_val,
        offsets_result=None,
        total_result=cnt_val,
        is_filter=True,
        keep_expr=lifted_keep,
        parallel=s.parallel,
        loc=s.loc,
      )
    )

  def _emit_expand(self, s: ir.IndexExpand, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    n_expr = self._lift_expr(s.n, bound=bound)
    c_bound = bound | {s.index.uid}
    snap = self._snapshot()
    count_body: list[ssa.Stmt] = []
    try:
      self._emit_block(s.count_body, count_body, bound=c_bound)
      lifted_count = self._lift_expr(s.count, bound=c_bound)
    finally:
      self._restore(snap)
    e_bound = c_bound | {s.emit_index.uid}
    snap = self._snapshot()
    emit_body: list[ssa.Stmt] = []
    try:
      self._emit_block(s.emit_body, emit_body, bound=e_bound)
      emit_exprs = tuple(self._lift_expr(val, bound=e_bound) for _, val in s.values)
    finally:
      self._restore(snap)
    tot_val = self._fresh_ssa(s.total.name, s.total.type)
    self.var_to_ssa[s.total.uid] = tot_val
    self.var_by_uid[s.total.uid] = s.total
    if self.def_counts.get(s.total.uid, 0) == 1 and s.total.uid not in self.claimed_ir_vars:
      self.claimed_ir_vars.add(s.total.uid)
      self.val_to_ir_var[tot_val.uid] = s.total
    off_len = ops.iadd(n_expr, ops.ONE)
    off_val = self._fresh_ssa(s.offsets.name, TensorType(Int64, (off_len,)))
    self.val_to_ir_var[off_val.uid] = s.offsets
    self.buf_states[s.offsets.uid] = _DirectBufState(
      buf_var=s.offsets,
      shape=(off_len,),
      offset=ops.ZERO,
      strides=(ops.ONE,),
      current_val=off_val,
      writable=True,
      is_param=False,
      disjoint=True,
      is_unit_contig=True,
    )
    flat_vals: list[ssa.Val] = []
    for buf_v, _ in s.values:
      fv = self._fresh_ssa(buf_v.name, TensorType(buf_v.type.elt, (tot_val,)))
      flat_vals.append(fv)
      self.val_to_ir_var[fv.uid] = buf_v
      self.buf_states[buf_v.uid] = _DirectBufState(
        buf_var=buf_v,
        shape=(tot_val,),
        offset=ops.ZERO,
        strides=(ops.ONE,),
        current_val=fv,
        writable=True,
        is_param=False,
        disjoint=True,
        is_unit_contig=True,
      )
    out.append(
      ssa.Expand(
        shape=(n_expr,),
        indices=(s.index,),
        count_body=count_body,
        emit_body=emit_body,
        flat_result=tuple(flat_vals),
        offsets_result=off_val,
        total_result=tot_val,
        count_expr=lifted_count,
        emit_index=s.emit_index,
        emit_exprs=emit_exprs,
        is_filter=False,
        parallel=s.parallel,
        loc=s.loc,
      )
    )

  def _emit_scatter(self, s: ir.IndexScatter, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    lifted_shape = tuple(self._lift_expr(d, bound=bound) for d in s.shape)
    lifted_dest_size = self._lift_expr(s.dest_size, bound=bound)
    inner_bound = bound | {iv.uid for iv in s.index}

    meta = self.emitter.scatter_meta.get(id(s))
    dst_states: list[_DirectBufState] = []
    if meta is not None:
      dest_arrays, raw_coords = meta
      root_coords: tuple[ir.Expr, ...] | None = None
      for d_arr in dest_arrays:
        r_arr, r_coords = _resolve_array_coords(d_arr, raw_coords, flat=False)
        assert r_arr.buf is not None
        bst = self.buf_states.get(r_arr.buf.uid)
        if bst is None:
          raise _DirectBailout("untracked_scatter_buf")
        dst_states.append(bst)
        if root_coords is None:
          root_coords = r_coords
      assert root_coords is not None
    else:
      for u in s.updates:
        bst = self.buf_states.get(u.buf.uid)
        if bst is None:
          raise _DirectBailout("untracked_scatter_buf")
        if not isinstance(bst.current_val.ty, TensorType) or bst.current_val.ty.ndim != 1 or not bst.is_unit_contig:
          raise _DirectBailout("untracked_nd_scatter")
        dst_states.append(bst)
      root_coords = (s.target,)

    snap = self._snapshot()
    ssa_body: list[ssa.Stmt] = []
    try:
      self._emit_block(s.body, ssa_body, bound=inner_bound)
      l_dests = tuple(self._lift_expr(c, bound=inner_bound) for c in root_coords)
      l_where = None if s.where is None else self._lift_expr(s.where, bound=inner_bound)
      ssa_updates = tuple(
        ssa.ScatterUpdate(
          value=self._lift_expr(u.value, bound=inner_bound),
          op=u.op,
          fold=None if u.fold is None else self._lift_fold(u.fold, bound=inner_bound),
          associative=u.associative,
          commutative=u.commutative,
        )
        for u in s.updates
      )
    finally:
      self._restore(snap)

    cur_states = [self.buf_states[bst.buf_var.uid] for bst in dst_states]
    init_vals = tuple(bst.current_val for bst in cur_states)
    res_vals = tuple(self._fresh_ssa(bst.buf_var.name, bst.current_val.ty) for bst in cur_states)
    for bst, rv in zip(cur_states, res_vals):
      bst.current_val = rv
    has_assign = any(u.op == "assign" for u in ssa_updates)
    ordered = has_assign or not s.parallel
    out.append(
      ssa.Scatter(
        shape=lifted_shape,
        indices=s.index,
        updates=ssa_updates,
        dests=l_dests,
        init_tensor=init_vals[0] if len(init_vals) == 1 else init_vals,
        result=res_vals[0] if len(res_vals) == 1 else res_vals,
        where=l_where,
        ordered=ordered,
        body=ssa_body,
        dest_size=lifted_dest_size,
        parallel=s.parallel and not ordered,
        loc=s.loc,
      )
    )

  def _emit_if(self, s: ir.If, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    if _has_direct_loop_jump(s.then) or _has_direct_loop_jump(s.orelse):
      raise _DirectBailout("if_with_loop_jump")
    cond = self._lift_expr(s.cond, bound=bound)
    snap_before = self._snapshot()
    pre_v2s, _, pre_bufs = snap_before
    pre_buf_vals = {uid: st.current_val for uid, st in pre_bufs.items()}

    then_ssa: list[ssa.Stmt] = []
    self._emit_block(s.then, then_ssa, bound=bound)
    then_v2s = dict(self.var_to_ssa)
    then_buf_vals = {uid: st.current_val for uid, st in self.buf_states.items()}
    then_bufs = dict(self.buf_states)

    self._restore(snap_before)
    else_ssa: list[ssa.Stmt] = []
    self._emit_block(s.orelse, else_ssa, bound=bound)
    else_v2s = dict(self.var_to_ssa)
    else_buf_vals = {uid: st.current_val for uid, st in self.buf_states.items()}

    self._restore(snap_before)

    phis: list[ssa.Phi] = []
    # 1. Scalar vars defined before If (or in both branches) that differ across branches
    cand_scalars = sorted(set(then_v2s) | set(else_v2s))
    for uid in cand_scalars:
      if uid in self.pure_int_aliases:
        continue
      tv = then_v2s.get(uid)
      ev = else_v2s.get(uid)
      pv = pre_v2s.get(uid)
      if tv is pv and ev is pv:
        continue
      if tv is None or ev is None:
        # Defined only in one branch (local to that branch) — skip unless used later
        continue
      if tv is ev:
        self.var_to_ssa[uid] = tv
        continue
      v = self.var_by_uid.get(uid)
      ty = v.type if v is not None else tv.ty
      if isinstance(ty, BufType):
        continue
      res = self._fresh_ssa(v.name if v is not None else "phi", ty)
      phis.append(ssa.Phi(res, tv, ev))
      self.var_to_ssa[uid] = res

    # 2. Tracked buffers modified in either branch (or assigned as target in both branches)
    cand_bufs = sorted(set(then_buf_vals) | set(else_buf_vals))
    for uid in cand_bufs:
      tv = then_buf_vals.get(uid)
      ev = else_buf_vals.get(uid)
      pv = pre_buf_vals.get(uid)
      if tv is pv and ev is pv:
        continue
      if tv is None or ev is None:
        continue
      if tv is ev:
        if uid not in self.buf_states:
          self.buf_states[uid] = then_bufs[uid]
        else:
          self.buf_states[uid].current_val = tv
        continue
      if not (isinstance(tv.ty, TensorType) and isinstance(ev.ty, TensorType)):
        raise _DirectBailout("if_phi_non_tensor_buf")
      if tv.ty.dtype is not ev.ty.dtype or tv.ty.ndim != ev.ty.ndim:
        raise _DirectBailout("if_phi_shape_rank_mismatch")
      if not all(ir.same(a, b) for a, b in zip(tv.ty.shape, ev.ty.shape)):
        raise _DirectBailout("if_phi_dynamic_shape")
      ref_st = self.buf_states.get(uid) or then_bufs[uid]
      res = self._fresh_ssa(ref_st.buf_var.name, tv.ty)
      phis.append(ssa.Phi(res, tv, ev))
      if uid in self.buf_states:
        self.buf_states[uid].current_val = res
      else:
        self.buf_states[uid] = _DirectBufState(
          buf_var=ref_st.buf_var,
          shape=tv.ty.shape,
          offset=ops.ZERO,
          strides=_row_major_strides(tv.ty.shape),
          current_val=res,
          writable=True,
          is_param=False,
          disjoint=True,
          is_unit_contig=True,
        )

    out.append(ssa.If(cond=cond, then=then_ssa, orelse=else_ssa, phis=tuple(phis)))

  def _find_modified_state(self, stmts: list[ir.Stmt]) -> tuple[list[ir.Var], list[int]]:
    """Find scalar vars and tracked buffers defined outside ``stmts`` and modified inside ``stmts``."""
    scalar_uids: list[int] = []
    seen_s: set[int] = set()
    buf_uids: list[int] = []
    seen_b: set[int] = set()

    def _add_s(v: ir.Var) -> None:
      if v.uid not in seen_s and v.uid not in self.pure_int_aliases:
        if v.uid in self.var_to_ssa:
          seen_s.add(v.uid)
          scalar_uids.append(v.uid)

    def _add_b(uid: int) -> None:
      if uid not in seen_b and uid in self.buf_states:
        seen_b.add(uid)
        buf_uids.append(uid)

    for sub in ir.walk_stmts(stmts):
      if isinstance(sub, ir.Store):
        meta = self.emitter.store_meta.get(id(sub))
        if meta is not None:
          root_arr, _ = _resolve_array_coords(meta[0], meta[1], flat=False)
          assert root_arr.buf is not None
          _add_b(root_arr.buf.uid)
        else:
          _add_b(sub.buf.uid)
      elif isinstance(sub, ir.IndexScatter):
        smeta = self.emitter.scatter_meta.get(id(sub))
        if smeta is not None:
          for d_arr in smeta[0]:
            r_arr, _ = _resolve_array_coords(d_arr, smeta[1], flat=False)
            assert r_arr.buf is not None
            _add_b(r_arr.buf.uid)
        else:
          for u in sub.updates:
            _add_b(u.buf.uid)
      elif isinstance(sub, ir.Assign):
        if isinstance(sub.var.type, BufType):
          if sub.var.uid not in self.gc_keep_bufs:
            _add_b(sub.var.uid)
        else:
          _add_s(sub.var)
      else:
        for dv in ir.stmt_defs(sub):
          if isinstance(dv.type, BufType):
            if dv.uid not in self.gc_keep_bufs:
              _add_b(dv.uid)
          else:
            _add_s(dv)

    return [self.var_by_uid[uid] for uid in scalar_uids], buf_uids

  def _emit_for_range(self, s: ir.ForRange, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    if _has_direct_loop_jump(s.body):
      raise _DirectBailout("for_with_loop_jump")
    start = self._lift_expr(s.start, bound=bound)
    stop = self._lift_expr(s.stop, bound=bound)
    step = self._lift_expr(s.step, bound=bound)

    mod_scalars, mod_bufs = self._find_modified_state(s.body)
    carries: list[ssa.LoopCarry] = []
    scalar_carries: list[tuple[int, ssa.LoopCarry]] = []
    buf_carries: list[tuple[int, ssa.LoopCarry]] = []

    snap = self._snapshot()
    for v in mod_scalars:
      init_v = self.var_to_ssa[v.uid]
      ia = self._fresh_ssa(f"{v.name}_iter", v.type)
      res = self._fresh_ssa(f"{v.name}_out", v.type)
      lc = ssa.LoopCarry(init=init_v, iter_arg=ia, next_val=ia, result=res)
      carries.append(lc)
      scalar_carries.append((v.uid, lc))
      self.var_to_ssa[v.uid] = ia
    for buid in mod_bufs:
      bst = self.buf_states[buid]
      init_t = bst.current_val
      ia = self._fresh_ssa(f"{bst.buf_var.name}_iter", init_t.ty)
      res = self._fresh_ssa(f"{bst.buf_var.name}_out", init_t.ty)
      lc = ssa.LoopCarry(init=init_t, iter_arg=ia, next_val=ia, result=res)
      carries.append(lc)
      buf_carries.append((buid, lc))
      bst.current_val = ia

    inner_bound = bound | {s.var.uid}
    body_ssa: list[ssa.Stmt] = []
    try:
      self._emit_block(s.body, body_ssa, bound=inner_bound)
      for uid, lc in scalar_carries:
        lc.next_val = self.var_to_ssa[uid]
      for buid, lc in buf_carries:
        nxt = self.buf_states[buid].current_val
        if not isinstance(nxt.ty, TensorType) or not nxt.ty.same_type(lc.iter_arg.ty):
          raise _DirectBailout("for_carry_shape_changed")
        lc.next_val = nxt
    finally:
      self._restore(snap)

    for uid, lc in scalar_carries:
      self.var_to_ssa[uid] = lc.result
    for buid, lc in buf_carries:
      self.buf_states[buid].current_val = lc.result

    out.append(
      ssa.ForRange(
        var=s.var,
        start=start,
        stop=stop,
        step=step,
        body=body_ssa,
        simd=s.simd,
        reduction=s.reduction,
        scope=None,
        carries=tuple(carries),
      )
    )

  def _emit_while(self, s: ir.While, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    # Match canonical `While([cond_setup..., If(lnot(cond), [ReleaseScope?, Break], []), rest...])`
    eff = _strip_empty_release_scope(s.body)
    cond_ir_stmts: list[ir.Stmt] = []
    cond_expr_ir: ir.Expr | None = None
    body_ir_stmts: list[ir.Stmt] = []
    found_hdr = False
    for idx_w, st in enumerate(eff):
      if isinstance(st, ir.If) and not st.orelse:
        t_eff = _strip_empty_release_scope(st.then)
        if len(t_eff) == 1 and isinstance(t_eff[0], ir.Break):
          cond_ir_stmts = eff[:idx_w]
          cond_expr_ir = ops.lnot(st.cond)
          body_ir_stmts = eff[idx_w + 1 :]
          found_hdr = True
          break
      if _has_direct_loop_jump([st]):
        break
    if not found_hdr or cond_expr_ir is None:
      raise _DirectBailout("while_noncanonical_break")
    if _has_direct_loop_jump(cond_ir_stmts) or _has_direct_loop_jump(body_ir_stmts):
      raise _DirectBailout("while_inner_loop_jump")

    mod_scalars, mod_bufs = self._find_modified_state(s.body)
    carries: list[ssa.LoopCarry] = []
    scalar_carries: list[tuple[int, ssa.LoopCarry]] = []
    buf_carries: list[tuple[int, ssa.LoopCarry]] = []

    snap = self._snapshot()
    for v in mod_scalars:
      init_v = self.var_to_ssa[v.uid]
      ia = self._fresh_ssa(f"{v.name}_witer", v.type)
      res = self._fresh_ssa(f"{v.name}_wout", v.type)
      lc = ssa.LoopCarry(init=init_v, iter_arg=ia, next_val=ia, result=res)
      carries.append(lc)
      scalar_carries.append((v.uid, lc))
      self.var_to_ssa[v.uid] = ia
    for buid in mod_bufs:
      bst = self.buf_states[buid]
      init_t = bst.current_val
      ia = self._fresh_ssa(f"{bst.buf_var.name}_witer", init_t.ty)
      res = self._fresh_ssa(f"{bst.buf_var.name}_wout", init_t.ty)
      lc = ssa.LoopCarry(init=init_t, iter_arg=ia, next_val=ia, result=res)
      carries.append(lc)
      buf_carries.append((buid, lc))
      bst.current_val = ia

    cond_ssa: list[ssa.Stmt] = []
    body_ssa: list[ssa.Stmt] = []
    try:
      self._emit_block(cond_ir_stmts, cond_ssa, bound=bound)
      l_cond = self._lift_expr(cond_expr_ir, bound=bound)
      self._emit_block(body_ir_stmts, body_ssa, bound=bound)
      for uid, lc in scalar_carries:
        lc.next_val = self.var_to_ssa[uid]
      for buid, lc in buf_carries:
        nxt = self.buf_states[buid].current_val
        if not isinstance(nxt.ty, TensorType) or not nxt.ty.same_type(lc.iter_arg.ty):
          raise _DirectBailout("while_carry_shape_changed")
        lc.next_val = nxt
    finally:
      self._restore(snap)

    for uid, lc in scalar_carries:
      self.var_to_ssa[uid] = lc.result
    for buid, lc in buf_carries:
      self.buf_states[buid].current_val = lc.result

    out.append(
      ssa.While(
        body=body_ssa,
        scope=None,
        cond=l_cond,
        cond_body=cond_ssa,
        carries=tuple(carries),
      )
    )

  def _emit_ad_hook_callsub(self, s: ir.CallSub, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    hook = self.ad_hooks.get(s.sub_idx)
    if hook is None:
      raise _DirectBailout("non_hook_callsub")
    sub_fn = self.fn.subfunctions[s.sub_idx]
    kind = hook[0]

    sub_builder = _DirectFunctionBuilder(self.emitter, sub_fn, lift_control_flow=True)
    sub_body: list[ssa.Stmt] = []
    arg_pos = 0
    inputs_ssa: list[ssa.Val | ir.Expr] = []
    for p in sub_fn.params:
      if isinstance(p, ir.ArrayParam):
        buf_arg = s.args[arg_pos]
        arg_pos += 1
        off_arg = self._lift_expr(s.args[arg_pos], bound=bound)
        arg_pos += 1
        shp_args = tuple(self._lift_expr(s.args[arg_pos + k], bound=bound) for k in range(len(p.shape)))
        arg_pos += len(p.shape)
        if p.strides is not None:
          str_args = tuple(self._lift_expr(s.args[arg_pos + k], bound=bound) for k in range(len(p.strides)))
          arg_pos += len(p.strides)
        else:
          str_args = _row_major_strides(shp_args)
        if not (isinstance(buf_arg, ir.Var) and buf_arg.uid in self.buf_states):
          raise _DirectBailout("ad_hook_untracked_buf")
        outer_st = self.buf_states[buf_arg.uid]
        outer_val = outer_st.current_val
        if isinstance(outer_val.ty, TensorType) and len(shp_args) != outer_val.ty.rank:
          # Reshaped rank view passed into Checkpoint/CustomAD: materialize via Map
          r_idxs = tuple(ir.Var(f"rs_{k}", Int64) for k in range(len(shp_args)))
          src_coords = _reshape_coords(r_idxs, shp_args, outer_val.ty.shape)
          r_val = self._fresh_ssa(f"{p.buf.name}_rs", TensorType(outer_val.ty.dtype, shp_args))
          out.append(
            ssa.Map(
              shape=shp_args,
              indices=r_idxs,
              body=[],
              results=(r_val,),
              yields=(TensorGet(outer_val, src_coords),),
              ordered=False,
              parallel=True,
            )
          )
          outer_val = r_val
          off_arg = ops.ZERO
          str_args = _row_major_strides(shp_args)
        inputs_ssa.append(outer_val)
        sub_builder.buf_states[p.buf.uid] = _DirectBufState(
          buf_var=p.buf,
          shape=shp_args,
          offset=off_arg,
          strides=str_args,
          current_val=outer_val,
          writable=False,
          is_param=True,
          disjoint=True,
          is_unit_contig=True,
        )
        if isinstance(off_arg, ssa.Val):
          sub_builder.var_to_ssa[p.offset.uid] = off_arg
        elif not (isinstance(off_arg, ir.Var) and off_arg.uid == p.offset.uid):
          sub_builder.var_subst[p.offset.uid] = off_arg
        for sv, sa in zip(p.shape, shp_args):
          if isinstance(sa, ssa.Val):
            sub_builder.var_to_ssa[sv.uid] = sa
          elif not (isinstance(sa, ir.Var) and sa.uid == sv.uid):
            sub_builder.var_subst[sv.uid] = sa
        if p.strides is not None:
          for sv, sa in zip(p.strides, str_args):
            if isinstance(sa, ssa.Val):
              sub_builder.var_to_ssa[sv.uid] = sa
            elif not (isinstance(sa, ir.Var) and sa.uid == sv.uid):
              sub_builder.var_subst[sv.uid] = sa
      else:
        a_lifted = self._lift_expr(s.args[arg_pos], bound=bound)
        arg_pos += 1
        inputs_ssa.append(a_lifted)
        if isinstance(a_lifted, ssa.Val):
          sub_builder.var_to_ssa[p.uid] = a_lifted
        elif isinstance(p.type, ScalarType) and p.type.kind == "f":
          c_val = sub_builder._fresh_ssa(p.name, p.type.strong)
          sub_body.append(ssa.Const(c_val, a_lifted))
          sub_builder.var_to_ssa[p.uid] = c_val
        elif not (isinstance(a_lifted, ir.Var) and a_lifted.uid == p.uid):
          sub_builder.var_subst[p.uid] = a_lifted

    sub_builder._emit_block(sub_fn.body, sub_body, bound=frozenset())

    inner_def_uids = {v.uid for sub in walk_ssa_stmts(sub_body) for v in ssa.ssa_stmt_defs(sub)}
    inner_var_def_uids = {v.uid for st in ir.walk_stmts(sub_fn.body) for v in ir.stmt_defs(st)}
    exported_dims: dict[int, ssa.Val] = {}
    extra_res_vals: list[ssa.Val] = []
    extra_res_yields: list[ssa.Val | ir.Expr] = []

    def _export_dim(d: ir.Expr) -> ir.Expr:
      if (isinstance(d, ssa.Val) and d.uid in inner_def_uids) or (
        isinstance(d, ir.Var) and d.uid in inner_var_def_uids
      ):
        if d.uid not in exported_dims:
          d_ty = d.ty if isinstance(d, ssa.Val) else d.type.strong
          ev = self._fresh_ssa(f"{d.name}_dim", d_ty)
          exported_dims[d.uid] = ev
          extra_res_vals.append(ev)
          extra_res_yields.append(d)
        return exported_dims[d.uid]
      return d

    yields: list[ssa.Val | ir.Expr] = []
    out_shapes: list[tuple[ir.Expr, ...] | None] = []
    for r in sub_fn.results:
      if isinstance(r, ir.ArrayResult):
        assert isinstance(r.buf, ir.Var)
        r_shape = tuple(_export_dim(sub_builder._lift_expr(d)) for d in r.shape)
        if r.buf.uid not in sub_builder.buf_states:
          raise _DirectBailout("ad_hook_untracked_result_buf")
        yields.append(sub_builder.buf_states[r.buf.uid].current_val)
        out_shapes.append(r_shape)
      else:
        yields.append(sub_builder._lift_expr(r))
        out_shapes.append(None)

    outer_vals: list[ssa.Val] = []
    for ov, y, shp in zip(s.outs, yields, out_shapes):
      if isinstance(ov.type, BufType):
        assert isinstance(y, ssa.Val) and isinstance(y.ty, TensorType) and shp is not None
        rv = self._fresh_ssa(ov.name, TensorType(y.dtype, shp))
        outer_vals.append(rv)
        self.buf_states[ov.uid] = _DirectBufState(
          buf_var=ov,
          shape=shp,
          offset=ops.ZERO,
          strides=_row_major_strides(shp),
          current_val=rv,
          writable=True,
          is_param=False,
          disjoint=True,
          is_unit_contig=True,
        )
      else:
        rv = self._fresh_ssa(ov.name, ov.type.strong)
        outer_vals.append(rv)
        self.var_to_ssa[ov.uid] = rv

    if kind == "checkpoint":
      stmt: ssa.Stmt = ssa.Checkpoint(
        body=sub_body,
        results=tuple([*outer_vals, *extra_res_vals]),
        yields=tuple([*yields, *extra_res_yields]),
      )
    else:
      _, name, n_outputs, n_residuals, vjp_rule, jvp_rule = hook
      stmt = ssa.CustomAD(
        name=name,
        inputs=tuple(inputs_ssa),
        outputs=tuple(outer_vals[:n_outputs]),
        primal_body=sub_body,
        primal_yields=tuple(yields[:n_outputs]),
        residuals=tuple([*outer_vals[n_outputs : n_outputs + n_residuals], *extra_res_vals]),
        residual_yields=tuple([*yields[n_outputs : n_outputs + n_residuals], *extra_res_yields]),
        vjp_rule=vjp_rule,
        jvp_rule=jvp_rule,
      )
    out.append(stmt)

  def _emit_inline_ad(self, rec: _InlineADRecord, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    """Splice a pre-built pure value-level ``ad_ssa_fn`` from ``frontend_ad`` directly into ``out``."""
    ad_fn = rec.ad_ssa_fn
    if len(ad_fn.params) != len(rec.param_actuals):
      raise _DirectBailout("inline_ad_param_mismatch")
    vm: dict[int, ir.Expr] = {}
    sm: dict[int, ir.Expr] = {}
    for bp, actual in zip(ad_fn.params, rec.param_actuals):
      if isinstance(bp, ssa.Val) and bp.is_tensor:
        if not isinstance(actual, ArrayVal) or actual.buf is None:
          raise _DirectBailout("inline_ad_non_array_actual")
        if actual.view_parent is None:
          bst = self.buf_states.get(actual.buf.uid)
          if bst is None:
            raise _DirectBailout("inline_ad_untracked_actual")
          actual_val = bst.current_val
          # Bind shape dims of bp.ty to outer shape dims
          if isinstance(bp.ty, TensorType) and isinstance(actual_val.ty, TensorType):
            if bp.ty.ndim != actual_val.ty.ndim:
              raise _DirectBailout("inline_ad_rank_mismatch")
            for bd, od in zip(bp.ty.shape, actual_val.ty.shape):
              if isinstance(bd, ir.Var) and bd.uid not in vm:
                vm[bd.uid] = od
          sm[bp.uid] = actual_val
        else:
          # Materialize view into exact contiguous tensor matching actual.shape
          l_shp = tuple(self._lift_expr(d, bound=bound) for d in actual.shape)
          m_idxs = tuple(ir.Var(f"ad_in_{k}", Int64) for k in range(len(l_shp)))
          r_arr, r_coords = _resolve_array_coords(actual, m_idxs, flat=False)
          assert r_arr.buf is not None
          bst = self.buf_states.get(r_arr.buf.uid)
          if bst is None:
            raise _DirectBailout("inline_ad_untracked_view")
          ib = bound | {iv.uid for iv in m_idxs}
          l_rc = tuple(self._lift_expr(c, bound=ib) for c in r_coords)
          mv = self._fresh_ssa(f"{bp.name}_view", TensorType(actual.elt, l_shp))
          out.append(
            ssa.Map(
              shape=l_shp,
              indices=m_idxs,
              body=[],
              results=(mv,),
              yields=(TensorGet(bst.current_val, l_rc),),
              ordered=False,
              parallel=True,
            )
          )
          if isinstance(bp.ty, TensorType):
            for bd, od in zip(bp.ty.shape, l_shp):
              if isinstance(bd, ir.Var) and bd.uid not in vm:
                vm[bd.uid] = od
          sm[bp.uid] = mv
      elif isinstance(bp, ssa.Val):
        if not isinstance(actual, ir.Expr):
          raise _DirectBailout("inline_ad_scalar_actual")
        act_e = self._lift_expr(actual, bound=bound)
        if isinstance(act_e, ssa.Val):
          sm[bp.uid] = act_e
        else:
          cv = self._fresh_ssa(f"ad_{bp.name}", bp.ty)
          out.append(ssa.Const(cv, act_e))
          sm[bp.uid] = cv
      elif isinstance(bp, ir.Var):
        if not isinstance(actual, ir.Expr):
          raise _DirectBailout("inline_ad_var_actual")
        vm[bp.uid] = self._lift_expr(actual, bound=bound)
      else:
        raise _DirectBailout("inline_ad_arrayparam")

    # Also bind any ir_params shape vars present on ad_fn
    spliced = clone_ssa_block(ad_fn.body, vm, sm, suffix="_ad")
    out.extend(spliced)

    for r_ssa, out_v in zip(ad_fn.results, rec.out_vals):
      mapped_r = subst_ssa_expr(r_ssa, vm, sm) if isinstance(r_ssa, ir.Expr) else r_ssa
      if isinstance(out_v, ArrayVal) and out_v.buf is not None:
        if not isinstance(mapped_r, ssa.Val) or not isinstance(mapped_r.ty, TensorType):
          raise _DirectBailout("inline_ad_bad_tensor_result")
        shp = mapped_r.ty.shape
        self.buf_states[out_v.buf.uid] = _DirectBufState(
          buf_var=out_v.buf,
          shape=shp,
          offset=ops.ZERO,
          strides=_row_major_strides(shp),
          current_val=mapped_r,
          writable=True,
          is_param=False,
          disjoint=True,
          is_unit_contig=True,
        )
        out_v.ssa_val = mapped_r
      elif isinstance(out_v, ir.Var):
        if isinstance(mapped_r, ssa.Val):
          self.var_to_ssa[out_v.uid] = mapped_r
        elif isinstance(mapped_r, ir.Expr):
          self._emit_const(out_v, mapped_r, out)
        else:
          raise _DirectBailout("inline_ad_bad_scalar_result")
      elif isinstance(out_v, ir.Const):
        continue
      else:
        raise _DirectBailout("inline_ad_compound_scalar_result")

  def _emit_block(self, block: list[ir.Stmt], out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    i = 0
    n = len(block)
    while i < n:
      s = block[i]

      # 0. Pre-built inlined AD SSA fragment from frontend_ad._inline_ad_fn
      if (ad_rec := self.emitter.inline_ad.get(id(s))) is not None:
        self._emit_inline_ad(ad_rec, out, bound=bound)
        i += ad_rec.n_stmts
        continue

      # 1. No-op / GC bookkeeping statements
      if isinstance(s, ir.Comment):
        i += 1
        continue
      if isinstance(s, ir.ReleaseScope):
        i += 1
        continue
      if isinstance(s, ir.Release):
        if s.var.uid in self.gc_keep_bufs or s.var.uid in self.buf_states:
          i += 1
          continue
        raise _DirectBailout("untracked_release")
      if isinstance(s, ir.Incref):
        if isinstance(s.buf, ir.Var) and (s.buf.uid in self.buf_states or s.buf.uid in self.gc_keep_bufs):
          i += 1
          continue
        raise _DirectBailout("untracked_incref")

      # 2. Alloc + Map or Alloc + Scan fusion
      if isinstance(s, ir.Alloc):
        next_i = self._try_emit_alloc_map(block, i, out, bound=bound)
        if next_i is not None:
          i = next_i
          continue
        next_i = self._try_emit_alloc_scan(block, i, out, bound=bound)
        if next_i is not None:
          i = next_i
          continue
        # Standalone Alloc -> ssa.LiteralTensor
        am = self.emitter.alloc_meta.get(s.var.uid)
        if am is not None:
          elt, raw_shape, is_zero = am
          l_shape = tuple(self._lift_expr(d, bound=bound) for d in raw_shape)
        else:
          elt = s.var.type.elt
          l_shape = (self._lift_expr(s.count, bound=bound),)
          is_zero = s.zero
        tv = self._fresh_ssa(s.var.name, TensorType(elt, l_shape))
        self.val_to_ir_var[tv.uid] = s.var
        if (arr_m := self.emitter.array_meta.get(s.var.uid)) is not None:
          arr_m.ssa_val = tv
        self.buf_states[s.var.uid] = _DirectBufState(
          buf_var=s.var,
          shape=l_shape,
          offset=ops.ZERO,
          strides=_row_major_strides(l_shape),
          current_val=tv,
          writable=True,
          is_param=False,
          disjoint=True,
          is_unit_contig=True,
        )
        out.append(ssa.LiteralTensor(tv, zero=bool(s.zero or is_zero), stack=s.stack, backing_buf=s.var))
        i += 1
        continue

      # 3. Standalone IndexMap (whole overwrite, SetSlice, or ordered assign Scatter)
      if isinstance(s, ir.IndexMap):
        self._emit_standalone_map(s, out, bound=bound)
        i += 1
        continue

      # 4. IndexReduce -> ssa.Reduce
      if isinstance(s, ir.IndexReduce):
        self._emit_reduce(s, out, bound=bound)
        i += 1
        continue

      # 5. IndexWavefront -> N-D ssa.Recur
      if isinstance(s, ir.IndexWavefront):
        self._emit_wavefront(s, out, bound=bound)
        i += 1
        continue

      # 6. IndexFilter -> ssa.Expand(is_filter=True)
      if isinstance(s, ir.IndexFilter):
        self._emit_filter(s, out, bound=bound)
        i += 1
        continue

      # 7. IndexExpand -> ssa.Expand(is_filter=False)
      if isinstance(s, ir.IndexExpand):
        self._emit_expand(s, out, bound=bound)
        i += 1
        continue

      # 8. IndexScatter -> ssa.Scatter
      if isinstance(s, ir.IndexScatter):
        self._emit_scatter(s, out, bound=bound)
        i += 1
        continue

      # 9. Pointwise Store -> ssa.SetItem
      if isinstance(s, ir.Store):
        _, bstate, root_coords = self._resolve_store(s)
        l_coords = tuple(self._lift_expr(c, bound=bound) for c in root_coords)
        l_val = self._lift_expr(s.value, bound=bound)
        new_val = self._fresh_ssa(bstate.buf_var.name, bstate.current_val.ty)
        out.append(SetItem(new_val, bstate.current_val, l_coords, l_val))
        bstate.current_val = new_val
        i += 1
        continue

      # 10. Check -> ssa.Check
      if isinstance(s, ir.Check):
        cond = self._lift_expr(s.cond, bound=bound)
        args = tuple(self._lift_expr(a, bound=bound) for a in s.args)
        out.append(ssa.Check(cond, s.err, args))
        i += 1
        continue

      # 11. Structured Control Flow (If / ForRange / While)
      if self.lift_control_flow:
        if isinstance(s, ir.If):
          self._emit_if(s, out, bound=bound)
          i += 1
          continue
        if isinstance(s, ir.ForRange):
          self._emit_for_range(s, out, bound=bound)
          i += 1
          continue
        if isinstance(s, ir.While):
          self._emit_while(s, out, bound=bound)
          i += 1
          continue

      # 12. Assign: StopGrad hooks, GC keep slots, buffer alias targets, pure scalar Const
      if isinstance(s, ir.Assign):
        if isinstance(s.value, ir.RtCall) and s.value.name == "__pk_stop_grad" and len(s.value.args) == 1:
          arg = self._lift_expr(s.value.args[0], bound=bound)
          sv = self._fresh_ssa(s.var.name, s.var.type.strong)
          self.var_to_ssa[s.var.uid] = sv
          self.var_by_uid[s.var.uid] = s.var
          out.append(ssa.StopGrad(sv, arg))
          i += 1
          continue
        if (
          isinstance(s.value, ir.RtCall)
          and s.value.name == "__pk_stop_grad_buf"
          and len(s.value.args) == 1
          and isinstance(s.value.args[0], ir.Var)
          and s.value.args[0].uid in self.buf_states
        ):
          src_st = self.buf_states[s.value.args[0].uid]
          sg_val = self._fresh_ssa(s.var.name, src_st.current_val.ty)
          out.append(ssa.StopGrad(sg_val, src_st.current_val))
          self.buf_states[s.var.uid] = _DirectBufState(
            buf_var=s.var,
            shape=src_st.shape,
            offset=src_st.offset,
            strides=src_st.strides,
            current_val=sg_val,
            writable=False,
            is_param=False,
            disjoint=True,
            is_unit_contig=src_st.is_unit_contig,
          )
          i += 1
          continue
        if isinstance(s.var.type, BufType) and s.var.uid in self.gc_keep_bufs:
          i += 1
          continue
        if (ta := self.emitter.target_assign_meta.get(id(s))) is not None:
          target_arr, src_arr = ta
          if src_arr.view_parent is not None:
            if target_arr.rank == 0:
              raise _DirectBailout("zero_rank_view_target_assign")
            l_shape = tuple(self._lift_expr(d, bound=bound) for d in src_arr.shape)
            m_idxs = tuple(ir.Var(f"mv_{k}", Int64) for k in range(len(l_shape)))
            root_arr, root_coords = _resolve_array_coords(src_arr, m_idxs, flat=False)
            if root_arr.buf is None or root_arr.buf.uid not in self.buf_states:
              raise _DirectBailout("target_assign_untracked_view_root")
            root_val = self.buf_states[root_arr.buf.uid].current_val
            inner_bound = bound | {iv.uid for iv in m_idxs}
            l_coords = tuple(self._lift_expr(c, bound=inner_bound) for c in root_coords)
            mat_v = self._fresh_ssa(f"{s.var.name}_view", TensorType(target_arr.elt.strong, l_shape))
            out.append(
              ssa.Map(
                shape=l_shape,
                indices=m_idxs,
                body=[],
                results=(mat_v,),
                yields=(TensorGet(root_val, l_coords),),
                ordered=False,
                parallel=True,
              )
            )
            rm_strides = _row_major_strides(l_shape)
            existing = self.buf_states.get(s.var.uid)
            if existing is not None:
              existing.current_val = mat_v
            else:
              self.buf_states[s.var.uid] = _DirectBufState(
                buf_var=s.var,
                shape=l_shape,
                offset=ops.ZERO,
                strides=rm_strides,
                current_val=mat_v,
                writable=True,
                is_param=False,
                disjoint=True,
                is_unit_contig=True,
              )
            self.materialized_bufs.add(s.var.uid)
            # Emit contiguous descriptor updates matching the materialized tensor
            n_desc = 1 + 2 * target_arr.rank
            desc_vars = (target_arr.offset, *target_arr.shape, *target_arr.strides)
            desc_vals = (ops.ZERO, *l_shape, *rm_strides)
            if i + n_desc < n and all(
              isinstance(block[i + 1 + k], ir.Assign) and isinstance(dv, ir.Var) and block[i + 1 + k].var.uid == dv.uid
              for k, dv in enumerate(desc_vars)
            ):
              for dv, dval in zip(desc_vars, desc_vals):
                assert isinstance(dv, ir.Var)
                if dv.uid in self.pure_int_aliases:
                  self.var_subst[dv.uid] = dval
                else:
                  self._emit_const(dv, dval, out)
              i += 1 + n_desc
              continue
            i += 1
            continue
          if isinstance(s.value, ir.Var) and s.value.uid in self.materialized_bufs and s.value.uid in self.buf_states:
            src_st = self.buf_states[s.value.uid]
            existing = self.buf_states.get(s.var.uid)
            if existing is not None:
              existing.current_val = src_st.current_val
            else:
              self.buf_states[s.var.uid] = _DirectBufState(
                buf_var=s.var,
                shape=src_st.shape,
                offset=ops.ZERO,
                strides=_row_major_strides(src_st.shape),
                current_val=src_st.current_val,
                writable=True,
                is_param=False,
                disjoint=True,
                is_unit_contig=True,
              )
            self.materialized_bufs.add(s.var.uid)
            n_desc = 1 + 2 * target_arr.rank
            desc_vars = (target_arr.offset, *target_arr.shape, *target_arr.strides)
            rm_strides = _row_major_strides(src_st.shape)
            desc_vals = (ops.ZERO, *src_st.shape, *rm_strides)
            if i + n_desc < n and all(
              isinstance(block[i + 1 + k], ir.Assign) and isinstance(dv, ir.Var) and block[i + 1 + k].var.uid == dv.uid
              for k, dv in enumerate(desc_vars)
            ):
              for dv, dval in zip(desc_vars, desc_vals):
                assert isinstance(dv, ir.Var)
                if dv.uid in self.pure_int_aliases:
                  self.var_subst[dv.uid] = dval
                else:
                  self._emit_const(dv, dval, out)
              i += 1 + n_desc
              continue
            i += 1
            continue
        if isinstance(s.value, ir.Var) and s.value.uid == s.var.uid:
          i += 1
          continue
        if isinstance(s.var.type, BufType) and isinstance(s.value, ir.Null):
          # Initializer of make_target before branch/loop merge; skip descriptor zero-inits
          i += 1
          continue
        if isinstance(s.var.type, BufType) and isinstance(s.value, ir.Var) and s.value.uid in self.buf_states:
          src_st = self.buf_states[s.value.uid]
          existing = self.buf_states.get(s.var.uid)
          if existing is not None:
            existing.current_val = src_st.current_val
          else:
            self.buf_states[s.var.uid] = _DirectBufState(
              buf_var=s.var,
              shape=src_st.shape,
              offset=src_st.offset,
              strides=src_st.strides,
              current_val=src_st.current_val,
              writable=src_st.writable,
              is_param=src_st.is_param,
              disjoint=src_st.disjoint,
              is_unit_contig=src_st.is_unit_contig,
              alias_of=s.value,
            )
          i += 1
          continue
        if isinstance(s.var.type, BufType):
          raise _DirectBailout("untracked_buf_assign")
        if s.var.uid in self.pure_int_aliases:
          self.var_subst[s.var.uid] = self._lift_expr(s.value, bound=bound)
          i += 1
          continue
        if _expr_has_impure_rtcall(s.value):
          raise _DirectBailout(f"impure_assign:{getattr(s.value, 'name', type(s.value).__name__)}")
        val = self._lift_expr(s.value, bound=bound)
        self._emit_const(s.var, val, out)
        i += 1
        continue

      # 13. CallSub -> Checkpoint / CustomAD hooks
      if isinstance(s, ir.CallSub):
        self._emit_ad_hook_callsub(s, out, bound=bound)
        i += 1
        continue

      raise _DirectBailout(f"unsupported_stmt:{type(s).__name__}")

  def run(self) -> ssa.Function:
    if self._has_aliasing_writable_params:
      raise _DirectBailout("aliasing_writable_params")

    body: list[ssa.Stmt] = []
    params: list[ssa.Val | ir.Var | ir.ArrayParam] = []

    for p in self.fn.params:
      params.append(p)
      if isinstance(p, ir.ArrayParam):
        strides = _param_strides(p)
        ty = TensorType(p.buf.type.elt, p.shape)
        val = self._fresh_ssa(p.buf.name, ty)
        self.param_tensors[p.buf.uid] = val
        self.val_to_ir_var[val.uid] = p.buf
        if p.strides is not None:
          self.param_layouts[val.uid] = (p.offset, strides)
        if (arr_m := self.emitter.array_meta.get(p.buf.uid)) is not None:
          arr_m.ssa_val = val
        body.append(ssa.BridgeFromBuf(val, p.buf, offset=p.offset, strides=strides, writable=p.writes))
        is_unit = p.strides is None and _is_const_int(p.offset, 0)
        self.buf_states[p.buf.uid] = _DirectBufState(
          buf_var=p.buf,
          shape=p.shape,
          offset=p.offset,
          strides=strides,
          current_val=val,
          writable=p.writes,
          is_param=True,
          disjoint=p.disjoint,
          is_unit_contig=is_unit,
        )

    self._emit_block(self.fn.body, body, bound=frozenset())

    # Flush mutated writable ArrayParams back to caller buffers
    for p in self.fn.params:
      if isinstance(p, ir.ArrayParam) and p.writes:
        st = self.buf_states[p.buf.uid]
        if st.current_val is not self.param_tensors[p.buf.uid]:
          body.append(ssa.BridgeToBuf(st.current_val, p.buf, offset=st.offset, strides=st.strides))

    # Build SSA results
    results: list[ssa.Val | ir.Expr | ir.ArrayResult] = []
    for r in self.fn.results:
      if isinstance(r, ir.ArrayResult):
        if not isinstance(r.buf, ir.Var) or r.buf.uid not in self.buf_states:
          raise _DirectBailout("untracked_array_result")
        st = self.buf_states[r.buf.uid]
        l_off = self._lift_expr(r.offset)
        l_shp = tuple(self._lift_expr(d) for d in r.shape)
        l_str = tuple(self._lift_expr(se) for se in r.strides)
        results.append(
          ir.ArrayResult(
            buf=st.current_val,
            offset=l_off,
            shape=l_shp,
            strides=l_str,
            elt=r.elt,
          )
        )
      else:
        results.append(self._lift_expr(r))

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
      legacy_bufs=set(),
      orig_owned_bufs=frozenset(v.uid for v in self.fn.scope.owned),
      param_layouts=self.param_layouts,
    )
    op_counts = {"Map": 0, "Reduce": 0, "Recur": 0, "Expand": 0, "Scatter": 0}
    bridge_from = 0
    bridge_to = 0
    for st in walk_ssa_stmts(ssa_fn.body):
      if isinstance(st, ssa.Map):
        op_counts["Map"] += 1
      elif isinstance(st, ssa.Reduce):
        op_counts["Reduce"] += 1
      elif isinstance(st, ssa.Recur):
        op_counts["Recur"] += 1
      elif isinstance(st, ssa.Expand):
        op_counts["Expand"] += 1
      elif isinstance(st, ssa.Scatter):
        op_counts["Scatter"] += 1
      elif isinstance(st, ssa.BridgeFromBuf):
        bridge_from += 1
      elif isinstance(st, ssa.BridgeToBuf):
        bridge_to += 1
    ssa_fn._ssa_direct_emitted = True
    ssa_fn._ssa_lift_stats = {
      "direct_emitted": True,
      "lifted_ops": op_counts,
      "legacy_stmts": {},
      "bridge_from_buf": bridge_from,
      "bridge_to_buf": bridge_to,
    }
    return ssa_fn


__all__ = ["DirectSSAEmitter"]
