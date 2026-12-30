"""Direct Level-0 5-Op Value SSA emission from the Parakeet frontend.

Instead of emitting flat pointer arithmetic (``Load(buf, off + i*s0 + j*s1)``)
and later reverse-engineering N-D coordinates back out, :class:`DirectSSAEmitter`
captures exact frontend provenance on every concrete
:class:`~parakeet.syntax.values.ArrayVal`, view (``remap`` / ``reshape``),
``Load``, ``Store``, and data-parallel operator during elaboration, and emits a
verified 5-op :class:`~parakeet.ssa.ir.Function` directly with zero stride
reverse-engineering.

Pure data-parallel and structured functions emit zero ``LegacyStmt`` nodes
(verified with ``allow_legacy=False``). Irreducible imperative statements
(unstructured ``break``/``continue``, dynamic-shape buffer growth, opaque
impure runtime calls such as ``@argsort``, or aliasing parameter loops) are
isolated locally via ``BridgeToBuf`` + ``LegacyStmt`` + ``BridgeFromBuf``
without losing direct 5-op SSA emission on surrounding data-parallel operators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..ndtypes import Bool, BufType, Int64, ScalarType
from ..ssa import ir as ssa
from ..ssa.analysis import clone_ssa_block
from ..ssa.ir import (
  RecurInitRegion,
  SetItem,
  SetSlice,
  TensorGet,
  TensorType,
  ssa_stmt_defs,
  ssa_stmt_reads,
  ssa_sub_blocks,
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


def _same_dim_expr(a: ir.Expr, b: ir.Expr) -> bool:
  if a is b:
    return True
  if type(a) is not type(b):
    return False
  if isinstance(a, ir.Const):
    return a.value == b.value and a.type.strong is b.type.strong
  if isinstance(a, (ir.Var, ssa.Val)):
    return a.uid == b.uid
  if isinstance(a, ir.Cast):
    return a.type.strong is b.type.strong and _same_dim_expr(a.arg, b.arg)
  if isinstance(a, ir.Prim):
    return a.op == b.op and len(a.args) == len(b.args) and all(_same_dim_expr(x, y) for x, y in zip(a.args, b.args))
  return False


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


def _desugar_while_breaks(
  stmts: list[ir.Stmt], cont_var: ir.Var, *, allow_continue: bool = False
) -> list[ir.Stmt] | None:
  """Rewrite guarded ``Break`` (and optionally ``Continue``) statements inside a loop
  into structured nested ``If``s controlled by ``cont_var``."""

  def _has_own_jump(block: list[ir.Stmt]) -> bool:
    for x in block:
      if isinstance(x, (ir.Break, ir.Continue)):
        return True
      if isinstance(x, ir.If) and (_has_own_jump(x.then) or _has_own_jump(x.orelse)):
        return True
    return False

  def _rewrite(block: list[ir.Stmt], after: list[ir.Stmt], budget: int) -> list[ir.Stmt] | None:
    if budget <= 0:
      return None
    tail = list(after)
    for st in reversed(block):
      if isinstance(st, ir.ReleaseScope) and not st.scope.owned:
        continue
      if isinstance(st, ir.Break):
        tail = [ir.Assign(cont_var, ir.Const(False, Bool))]
        continue
      if isinstance(st, ir.Continue):
        if not allow_continue:
          return None
        tail = []
        continue
      if isinstance(st, ir.If):
        if not _has_own_jump(st.then) and not _has_own_jump(st.orelse):
          tail = [st, *tail]
          continue
        t_new = _rewrite(st.then, tail, budget - 1)
        if t_new is None:
          return None
        e_new = _rewrite(st.orelse, tail, budget - 1)
        if e_new is None:
          return None
        tail = [ir.If(st.cond, t_new, e_new)]
        continue
      if not isinstance(st, (ir.ForRange, ir.While)) and _has_own_jump([st]):
        return None
      tail = [st, *tail]
    return tail

  return _rewrite(stmts, [], 16)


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
  # Strip identical leading/trailing dimensions so they pass through without div/mod.
  pref = 0
  while pref < len(dst_shape) and pref < len(src_shape) and ir.same(dst_shape[pref], src_shape[pref]):
    pref += 1
  suff = 0
  while (
    pref + suff < len(dst_shape)
    and pref + suff < len(src_shape)
    and ir.same(dst_shape[len(dst_shape) - 1 - suff], src_shape[len(src_shape) - 1 - suff])
  ):
    suff += 1
  dst_mid = dst_shape[pref : len(dst_shape) - suff]
  src_mid = src_shape[pref : len(src_shape) - suff]
  coords_mid = coords[pref : len(coords) - suff]
  if not dst_mid and not src_mid:
    return coords
  if len(dst_mid) == 1 and len(src_mid) == 1:
    # Total elements match and prefix/suffix dims match, so the single remaining dim is identical.
    mid_out = (ops.ZERO,) if _is_const_int(src_mid[0], 1) else coords_mid
  else:
    flat = _ravel_coords(coords_mid, dst_mid)
    mid_out = _unravel_flat(flat, src_mid)
  return coords[:pref] + mid_out + (coords[len(coords) - suff :] if suff else ())


def _resolve_array_coords(
  arr: ArrayVal,
  coords: tuple[ir.Expr, ...],
  *,
  flat: bool = False,
) -> tuple[ArrayVal, tuple[ir.Expr, ...]]:
  """Walk ``arr.view_parent`` to the root concrete :class:`ArrayVal` and compute exact root N-D coordinates."""
  cur = arr
  seen: set[int] = set()
  if flat:
    flat_expr = coords[0]
    while cur.view_parent is not None and cur.view_spec is not None and cur.view_spec[0] == "reshape":
      if id(cur) in seen:
        raise _DirectBailout("cyclic_view_lineage")
      seen.add(id(cur))
      cur = cur.view_parent
    cur_coords = _unravel_flat(flat_expr, cur.shape)
  else:
    cur_coords = coords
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
      cur = cur.view_parent
      while cur.view_parent is not None and cur.view_spec is not None and cur.view_spec[0] == "reshape":
        if id(cur) in seen:
          raise _DirectBailout("cyclic_view_lineage")
        seen.add(id(cur))
        src_shape = cur.view_spec[1]
        cur = cur.view_parent
      cur_coords = _reshape_coords(cur_coords, dst_shape, src_shape)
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
  start_stmt: ir.Stmt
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
  origins: frozenset[int] = frozenset()
  _gen: int = 0

  def __post_init__(self) -> None:
    if not self.origins:
      self.origins = frozenset((self.buf_var.uid,))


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
    self._pinned_nodes: list[object] = []
    self.bailout_hint: str | None = None

  def snapshot(self) -> tuple[Any, ...]:
    """Capture mutable metadata state so ``Elaborator.trial()`` can roll it back cleanly."""
    return (
      dict(self.alloc_meta),
      dict(self.array_meta),
      dict(self.load_meta),
      dict(self.store_meta),
      dict(self.scatter_meta),
      dict(self.target_assign_meta),
      dict(self.inline_ad),
      len(self._pinned_nodes),
      self.bailout_hint,
    )

  def restore(self, snap: tuple[Any, ...]) -> None:
    """Restore metadata state captured by :meth:`snapshot`."""
    (
      self.alloc_meta,
      self.array_meta,
      self.load_meta,
      self.store_meta,
      self.scatter_meta,
      self.target_assign_meta,
      self.inline_ad,
      pinned_len,
      self.bailout_hint,
    ) = snap
    del self._pinned_nodes[pinned_len:]

  def record_target_assign(self, stmt: ir.Assign, target: ArrayVal, src: ArrayVal) -> None:
    self._pinned_nodes.append(stmt)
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
    self._pinned_nodes.append(load)
    self.load_meta[id(load)] = (arr, tuple(coords), flat)

  def record_store(self, store: ir.Store, arr: ArrayVal, coords: tuple[ir.Expr, ...]) -> None:
    self._pinned_nodes.append(store)
    self.store_meta[id(store)] = (arr, tuple(coords))

  def record_scatter(
    self,
    stmt: ir.IndexScatter,
    dest_arrays: tuple[ArrayVal, ...],
    dest_coords: tuple[ir.Expr, ...],
  ) -> None:
    self._pinned_nodes.append(stmt)
    self.scatter_meta[id(stmt)] = (tuple(dest_arrays), tuple(dest_coords))

  def record_ad_inline(
    self,
    start_stmt: ir.Stmt,
    n_stmts: int,
    ad_ssa_fn: ssa.Function,
    param_actuals: list[Any],
    out_vals: list[Any],
  ) -> None:
    self._pinned_nodes.append(start_stmt)
    self.inline_ad[id(start_stmt)] = _InlineADRecord(
      start_stmt_id=id(start_stmt),
      start_stmt=start_stmt,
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
    for_ad: bool = False,
  ) -> tuple[ssa.Function | None, str | None]:
    """Build a verified pure 5-op :class:`~parakeet.ssa.ir.Function` directly from ``fn``.

    Returns ``(ssa_fn, None)`` on success, or ``(None, reason)`` if any construct
    requires fallback.
    """
    if self.bailout_hint is not None:
      return None, self.bailout_hint
    builder = _DirectFunctionBuilder(self, fn, lift_control_flow=lift_control_flow, for_ad=for_ad)
    try:
      ssa_fn = builder.run()
    except _DirectBailout as exc:
      return None, exc.reason
    if verify:
      has_legacy = bool((getattr(ssa_fn, "_ssa_lift_stats", None) or {}).get("legacy_stmts"))
      try:
        verify_ssa(ssa_fn, f"direct_ssa_emit({fn.name})", allow_legacy=has_legacy)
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


def _analyze_buf_mutation_and_obs(
  fn: ir.Function,
  emitter: DirectSSAEmitter,
) -> tuple[frozenset[int], dict[int, int], dict[int, int]]:
  """Precompute:
  - ``mutated_bufs``: buffer UIDs that are written by ``Store``, ``IndexScatter``, or ``CallSub``.
  - ``stmt_pos``: sequential preorder index for every ``ir.Stmt`` (by ``id``).
  - ``last_obs``: last statement position where each buffer UID is observed (loaded, stored,
    scattered, passed to ``CallSub``/``RtCall``, or returned/param -> ``1 << 60``).
  """
  mutated: set[int] = set()
  stmt_pos: dict[int, int] = {}
  last_obs: dict[int, int] = {}
  pos = 0

  def _mark_obs(uid: int, p: int) -> None:
    if p > last_obs.get(uid, -1):
      last_obs[uid] = p

  def _scan_expr(e: ir.Expr, p: int) -> None:
    for n in ir.walk_expr(e):
      if isinstance(n, ir.Load):
        _mark_obs(n.buf.uid, p)
      elif isinstance(n, ir.RtCall):
        for a in n.args:
          if isinstance(a, ir.Var) and isinstance(a.type, BufType):
            _mark_obs(a.uid, p)

  def _walk(stmts: list[ir.Stmt], loop_end_override: int | None = None) -> None:
    nonlocal pos
    for st in stmts:
      my_pos = pos
      stmt_pos[id(st)] = my_pos
      pos += 1
      if isinstance(st, (ir.ForRange, ir.While)):
        # Two-pass range: walk children first, then propagate uses inside loop to loop exit pos
        start_pos = pos
        loop_bufs: set[int] = set()

        def _collect_loop(sub_stmts: list[ir.Stmt]) -> None:
          nonlocal pos
          for sub in sub_stmts:
            sp = pos
            stmt_pos[id(sub)] = sp
            pos += 1
            for ex in ir.stmt_exprs(sub):
              for n in ir.walk_expr(ex):
                if isinstance(n, ir.Load):
                  loop_bufs.add(n.buf.uid)
                elif isinstance(n, ir.RtCall):
                  for a in n.args:
                    if isinstance(a, ir.Var) and isinstance(a.type, BufType):
                      loop_bufs.add(a.uid)
            if isinstance(sub, ir.Store):
              mutated.add(sub.buf.uid)
              loop_bufs.add(sub.buf.uid)
              if (sm := emitter.store_meta.get(id(sub))) is not None and sm[0].buf is not None:
                mutated.add(sm[0].buf.uid)
                loop_bufs.add(sm[0].buf.uid)
            elif isinstance(sub, ir.IndexScatter):
              for u in sub.updates:
                mutated.add(u.buf.uid)
                loop_bufs.add(u.buf.uid)
              if (scm := emitter.scatter_meta.get(id(sub))) is not None:
                for da in scm[0]:
                  if da.buf is not None:
                    mutated.add(da.buf.uid)
                    loop_bufs.add(da.buf.uid)
              _collect_loop(sub.body)
            elif isinstance(sub, ir.CallSub):
              for a in sub.args:
                if isinstance(a, ir.Var) and isinstance(a.type, BufType):
                  loop_bufs.add(a.uid)
              for ov in sub.outs:
                if isinstance(ov.type, BufType):
                  mutated.add(ov.uid)
                  loop_bufs.add(ov.uid)
            elif isinstance(sub, ir.If):
              _collect_loop(sub.then)
              _collect_loop(sub.orelse)
            elif isinstance(sub, (ir.ForRange, ir.While, ir.IndexMap, ir.IndexFilter, ir.IndexWavefront)):
              _collect_loop(sub.body)
            elif isinstance(sub, ir.IndexReduce):
              _collect_loop(sub.body)
              for f in sub.folds:
                _collect_loop(f.combine)
            elif isinstance(sub, ir.IndexExpand):
              _collect_loop(sub.count_body)
              _collect_loop(sub.emit_body)

        _collect_loop(st.body)
        end_pos = loop_end_override if loop_end_override is not None else pos
        for ex in ir.stmt_exprs(st):
          _scan_expr(ex, end_pos)
        for uid in loop_bufs:
          _mark_obs(uid, end_pos)
        _ = start_pos
        continue

      eff_p = loop_end_override if loop_end_override is not None else my_pos
      for ex in ir.stmt_exprs(st):
        _scan_expr(ex, eff_p)
      if isinstance(st, ir.Store):
        mutated.add(st.buf.uid)
        _mark_obs(st.buf.uid, eff_p)
        if (sm := emitter.store_meta.get(id(st))) is not None and sm[0].buf is not None:
          mutated.add(sm[0].buf.uid)
          _mark_obs(sm[0].buf.uid, eff_p)
      elif isinstance(st, ir.IndexScatter):
        for u in st.updates:
          mutated.add(u.buf.uid)
          _mark_obs(u.buf.uid, eff_p)
        if (scm := emitter.scatter_meta.get(id(st))) is not None:
          for da in scm[0]:
            if da.buf is not None:
              mutated.add(da.buf.uid)
              _mark_obs(da.buf.uid, eff_p)
        _walk(st.body, loop_end_override)
      elif isinstance(st, ir.CallSub):
        for a in st.args:
          if isinstance(a, ir.Var) and isinstance(a.type, BufType):
            _mark_obs(a.uid, eff_p)
        for ov in st.outs:
          if isinstance(ov.type, BufType):
            mutated.add(ov.uid)
            _mark_obs(ov.uid, eff_p)
      elif isinstance(st, ir.If):
        _walk(st.then, loop_end_override)
        _walk(st.orelse, loop_end_override)
      elif isinstance(st, (ir.IndexMap, ir.IndexFilter, ir.IndexWavefront)):
        _walk(st.body, loop_end_override)
      elif isinstance(st, ir.IndexReduce):
        _walk(st.body, loop_end_override)
        for f in st.folds:
          _walk(f.combine, loop_end_override)
      elif isinstance(st, ir.IndexExpand):
        _walk(st.count_body, loop_end_override)
        _walk(st.emit_body, loop_end_override)

  _walk(fn.body)
  inf_pos = 1 << 60
  for p in fn.params:
    if isinstance(p, ir.ArrayParam):
      last_obs[p.buf.uid] = inf_pos
    elif isinstance(p, ir.Var) and isinstance(p.type, BufType):
      last_obs[p.uid] = inf_pos
  for r in fn.results:
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      last_obs[r.buf.uid] = inf_pos
  return frozenset(mutated), stmt_pos, last_obs


def _find_cond_escaping_scalars(
  fn: ir.Function,
  param_scalars: set[int],
  pure_int_aliases: set[int],
) -> list[ir.Var]:
  """Find non-parameter scalar variables defined only conditionally inside ``If``/``ForRange``/``While``
  blocks and referenced outside their defining branch/loop (e.g. early-return result slots)."""
  result_uids: set[int] = set()
  for r in fn.results:
    r_exprs = (r.offset, *r.shape, *(r.strides or ())) if isinstance(r, ir.ArrayResult) else (r,)
    for re in r_exprs:
      for x in ir.walk_expr(re):
        if isinstance(x, ir.Var) and not isinstance(x.type, BufType):
          result_uids.add(x.uid)

  def _uses_in_stmts(stmts: list[ir.Stmt]) -> set[int]:
    out_u: set[int] = set()
    for st in ir.walk_stmts(stmts):
      for e in ir.stmt_exprs(st):
        for x in ir.walk_expr(e):
          if isinstance(x, ir.Var) and not isinstance(x.type, BufType):
            out_u.add(x.uid)
    return out_u

  def _stmt_scalar_defs(st: ir.Stmt) -> set[int]:
    return {v.uid for v in ir.stmt_defs(st) if not isinstance(v.type, BufType)}

  def _cond_defs_in(stmts: list[ir.Stmt]) -> dict[int, ir.Var]:
    defs: dict[int, ir.Var] = {}
    for st in stmts:
      if isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType):
        defs.setdefault(st.var.uid, st.var)
      elif isinstance(st, ir.If):
        defs.update(_cond_defs_in(st.then))
        defs.update(_cond_defs_in(st.orelse))
      elif isinstance(st, (ir.ForRange, ir.While)):
        defs.update(_cond_defs_in(st.body))
    return defs

  seeds: dict[int, ir.Var] = {}

  def _walk(
    block: list[ir.Stmt],
    must_def: set[int],
    after_uses: set[int],
    *,
    in_loop: bool = False,
  ) -> set[int]:
    n = len(block)
    stmt_uses = [_uses_in_stmts([st]) for st in block]
    suffix_uses: list[set[int]] = [set() for _ in range(n + 1)]
    suffix_uses[n] = set(after_uses)
    for idx in range(n - 1, -1, -1):
      suffix_uses[idx] = suffix_uses[idx + 1] | stmt_uses[idx]
    prefix_uses: set[int] = set()

    cur_md = set(must_def)
    for idx, st in enumerate(block):
      if isinstance(st, ir.If):
        # Statements outside this If that may execute after it (never st itself).
        ext_after = suffix_uses[idx + 1] | (prefix_uses if in_loop else set())
        t_uses = _uses_in_stmts(st.then)
        e_uses = _uses_in_stmts(st.orelse)
        t_md = _walk(st.then, cur_md, ext_after | (e_uses if in_loop else set()), in_loop=in_loop)
        e_md = _walk(st.orelse, cur_md, ext_after | (t_uses if in_loop else set()), in_loop=in_loop)
        both_md = t_md & e_md
        t_esc = ext_after | (e_uses if in_loop else set())
        e_esc = ext_after | (t_uses if in_loop else set())
        for uid, var in _cond_defs_in(st.then).items():
          if uid not in cur_md and uid not in both_md and uid not in pure_int_aliases and uid in t_esc:
            seeds.setdefault(uid, var)
        for uid, var in _cond_defs_in(st.orelse).items():
          if uid not in cur_md and uid not in both_md and uid not in pure_int_aliases and uid in e_esc:
            seeds.setdefault(uid, var)
        cur_md |= both_md
      elif isinstance(st, (ir.ForRange, ir.While)):
        ext_after = suffix_uses[idx + 1] | (prefix_uses if in_loop else set())
        inner_md = cur_md | ({st.var.uid} if isinstance(st, ir.ForRange) else set())
        _walk(st.body, inner_md, ext_after, in_loop=True)
        for uid, var in _cond_defs_in(st.body).items():
          if uid not in inner_md and uid not in pure_int_aliases and uid in ext_after:
            seeds.setdefault(uid, var)
      else:
        cur_md |= _stmt_scalar_defs(st)
      if in_loop:
        prefix_uses |= stmt_uses[idx]
    return cur_md

  _walk(fn.body, set(param_scalars), result_uids, in_loop=False)
  return list(seeds.values())


class _DirectFunctionBuilder:
  def __init__(
    self, emitter: DirectSSAEmitter, fn: ir.Function, *, lift_control_flow: bool = True, for_ad: bool = False
  ) -> None:
    self.emitter = emitter
    self.fn = fn
    self.lift_control_flow = lift_control_flow
    self.for_ad = for_ad
    self.def_counts, self.var_by_uid = _count_var_defs(fn)
    self.gc_keep_bufs = _find_gc_keep_bufs(fn)
    self.pure_int_aliases = _find_pure_int_aliases(fn, self.var_by_uid)
    self.ad_hooks: dict[int, tuple] = dict(getattr(fn, "_ssa_ad_hooks", {}) or {})
    self.subfunctions: list[ir.Function | ssa.Function] = list(fn.subfunctions)
    self._lifted_modular_subs: dict[int, ssa.Function] = {}
    self.buf_states: dict[int, _DirectBufState] = {}
    self.var_to_ssa: dict[int, ssa.Val] = {}
    self.var_subst: dict[int, ir.Expr] = {}
    self.val_to_ir_var: dict[int, ir.Var] = {}
    self.param_tensors: dict[int, ssa.Val] = {}
    self.claimed_ir_vars: set[int] = set()
    self.param_layouts: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...]]] = {}
    self.materialized_bufs: set[int] = set()
    self._all_param_bufs = [p.buf.uid for p in fn.params if isinstance(p, ir.ArrayParam)]
    self._non_disjoint_params = [p.buf.uid for p in fn.params if isinstance(p, ir.ArrayParam) and not p.disjoint]
    self._has_aliasing_writable_params = (
      len(self._all_param_bufs) > 1
      and bool(self._non_disjoint_params)
      and any(isinstance(p, ir.ArrayParam) and p.writes for p in fn.params)
    )
    self.defined_ir_bufs: set[int] = set()
    self.synced_buf_vals: dict[int, ssa.Val] = {}
    self.defined_ir_scalars: set[int] = set()
    self.synced_scalar_vals: dict[int, ssa.Val] = {}
    self.skipped_gc_inits: dict[int, tuple[ir.Assign, bool]] = {}
    self.legacy_bufs: set[int] = set()
    self.legacy_stmt_counts: dict[str, int] = {}
    self._param_true_strides: dict[int, tuple[ir.Expr, ...]] = {}
    self._dim_eq_pairs: list[tuple[ir.Expr, ir.Expr]] = []
    self._const_exprs: dict[int, ir.Expr] = {}
    self._buf_cow_gen: int = 0
    self._mutated_buf_uids, self._stmt_pos, self._buf_last_obs = _analyze_buf_mutation_and_obs(fn, emitter)
    self._cur_stmt_pos: int = 0
    self._aliased_origins: set[int] = set()
    self.legacy_buf_aliases: dict[int, set[int]] = {}

  def _check_aliased_mutation(
    self, w_uid: int, w_origins: frozenset[int] | None = None, *, pos: int | None = None
  ) -> None:
    """Bail out of SSA when mutating a buffer variable that may alias another still-observable
    tracked buffer variable (preventing silent COW write-loss on conditional/view aliases, #670)."""
    if not self._aliased_origins:
      return
    if w_origins is None:
      bst = self.buf_states.get(w_uid)
      if bst is None:
        return
      w_origins = bst.origins
    if not w_origins or not (w_origins & self._aliased_origins):
      return
    cur_p = self._cur_stmt_pos if pos is None else pos
    for other_uid, other_st in self.buf_states.items():
      if other_uid == w_uid or other_uid in self.gc_keep_bufs:
        continue
      if not (w_origins & other_st.origins):
        continue
      if self._buf_last_obs.get(other_uid, -1) >= cur_p:
        raise _DirectBailout("aliased_buf_mutation")

  def _mut_buf(self, uid: int) -> _DirectBufState:
    """Copy-on-write accessor for mutating ``self.buf_states[uid]`` without deep-copying
    all ``_DirectBufState`` records on every ``_snapshot()``."""
    st = self.buf_states[uid]
    if st._gen != self._buf_cow_gen:
      st = _DirectBufState(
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
        origins=st.origins,
        _gen=self._buf_cow_gen,
      )
      self.buf_states[uid] = st
    return st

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
      self.defined_ir_scalars.add(var.uid)
      self.synced_scalar_vals[var.uid] = sv
      ir_hint = var
    out.append(ssa.Const(sv, val, ir_var=ir_hint))
    if isinstance(val, (ir.Var, ssa.Val, ir.Const)):
      self._dim_eq_pairs.append((sv, val))
    elif isinstance(val, ir.Prim):
      self._const_exprs[sv.uid] = val
    return sv

  def _snapshot(self):
    self._buf_cow_gen += 1
    return (
      dict(self.var_to_ssa),
      dict(self.var_subst),
      dict(self.buf_states),
      set(self.claimed_ir_vars),
      dict(self.val_to_ir_var),
      set(self.defined_ir_bufs),
      dict(self.synced_buf_vals),
      set(self.defined_ir_scalars),
      dict(self.synced_scalar_vals),
      dict(self.skipped_gc_inits),
      set(self.legacy_bufs),
      dict(self.legacy_stmt_counts),
      set(self.materialized_bufs),
      set(self._aliased_origins),
      {k: set(v) for k, v in self.legacy_buf_aliases.items()},
    )

  def _restore(self, snap) -> None:
    (
      v2s,
      vsub,
      bsnap,
      claimed,
      v2ir,
      def_bufs,
      sync_bufs,
      def_sc,
      sync_sc,
      skip_gc,
      leg_bufs,
      leg_cnts,
      mat_bufs,
      aliased_orig,
      leg_aliases,
    ) = snap
    self._buf_cow_gen += 1
    self.var_to_ssa = dict(v2s)
    self.var_subst = dict(vsub)
    self.buf_states = dict(bsnap)
    self.claimed_ir_vars = set(claimed)
    self.val_to_ir_var = dict(v2ir)
    self.defined_ir_bufs = set(def_bufs)
    self.synced_buf_vals = dict(sync_bufs)
    self.defined_ir_scalars = set(def_sc)
    self.synced_scalar_vals = dict(sync_sc)
    self.skipped_gc_inits = dict(skip_gc)
    self.legacy_bufs = set(leg_bufs)
    self.legacy_stmt_counts = dict(leg_cnts)
    self.materialized_bufs = set(mat_bufs)
    self._aliased_origins = set(aliased_orig)
    self.legacy_buf_aliases = {k: set(v) for k, v in leg_aliases.items()}

  def _sync_buf(self, uid: int, out: list[ssa.Stmt]) -> None:
    """Ensure concrete ``ir.Var`` buffer ``uid`` holds the latest SSA tensor value."""
    bst = self.buf_states.get(uid)
    if bst is None:
      return
    if uid in self.defined_ir_bufs and self.synced_buf_vals.get(uid) is bst.current_val:
      return
    need_def = uid not in self.defined_ir_bufs
    if (
      need_def
      and bst.alias_of is not None
      and bst.alias_of.uid in self.buf_states
      and bst.current_val is self.buf_states[bst.alias_of.uid].current_val
    ):
      self._sync_buf(bst.alias_of.uid, out)
      out.append(ssa.LegacyStmt(ir.Assign(bst.buf_var, bst.alias_of)))
      self.legacy_buf_aliases.setdefault(uid, set()).add(bst.alias_of.uid)
      self.legacy_buf_aliases.setdefault(bst.alias_of.uid, set()).add(uid)
      self.legacy_stmt_counts["Assign"] = self.legacy_stmt_counts.get("Assign", 0) + 1
      self.defined_ir_bufs.add(uid)
      self.synced_buf_vals[uid] = bst.current_val
      self.legacy_bufs.add(uid)
      return
    strides = self._param_true_strides.get(uid, bst.strides) if bst.is_param else bst.strides
    out.append(
      ssa.BridgeToBuf(
        bst.current_val,
        bst.buf_var,
        offset=bst.offset,
        strides=strides,
        define_buf=need_def,
      )
    )
    self.defined_ir_bufs.add(uid)
    self.synced_buf_vals[uid] = bst.current_val
    self.legacy_bufs.add(uid)

  def _rebridge_buf(self, uid: int, out: list[ssa.Stmt]) -> None:
    """Import concrete ``ir.Var`` buffer ``uid`` into a fresh SSA tensor value after mutation."""
    bst = self.buf_states.get(uid)
    if bst is None:
      return
    strides = self._param_true_strides.get(uid, bst.strides) if bst.is_param else bst.strides
    nv = self._fresh_ssa(bst.buf_var.name, bst.current_val.ty)
    out.append(ssa.BridgeFromBuf(nv, bst.buf_var, offset=bst.offset, strides=strides, writable=bst.writable))
    bst = self._mut_buf(uid)
    bst.current_val = nv
    self.synced_buf_vals[uid] = nv

  def _sync_aliasing_params(self, written_uid: int, out: list[ssa.Stmt]) -> None:
    """When an ArrayParam that may alias another ArrayParam is mutated, flush it and re-bridge potential aliases."""
    if not self._has_aliasing_writable_params or written_uid not in self._all_param_bufs:
      return
    written_nd = written_uid in self._non_disjoint_params
    targets = [
      uid
      for uid in self._all_param_bufs
      if uid != written_uid and uid in self.buf_states and (written_nd or uid in self._non_disjoint_params)
    ]
    if not targets:
      return
    self._sync_buf(written_uid, out)
    for uid in targets:
      self._rebridge_buf(uid, out)

  def _record_check_dim_eqs(self, cond: ir.Expr) -> None:
    if isinstance(cond, ir.Prim) and cond.op == "and" and len(cond.args) == 2:
      self._record_check_dim_eqs(cond.args[0])
      self._record_check_dim_eqs(cond.args[1])
    elif isinstance(cond, ir.Prim) and cond.op == "eq" and len(cond.args) == 2:
      self._dim_eq_pairs.append((cond.args[0], cond.args[1]))

  def _carry_shapes_equiv(
    self,
    ty_a: TensorType,
    ty_b: TensorType,
    scalar_carries: list[tuple[int, ssa.LoopCarry]],
    body_checks: list[tuple[ir.Expr, ir.Expr]],
    body_stmts: list[ssa.Stmt] = (),  # type: ignore[assignment]
  ) -> bool:
    if ty_a.dtype is not ty_b.dtype or ty_a.ndim != ty_b.ndim:
      return False
    if all(ir.same(a, b) for a, b in zip(ty_a.shape, ty_b.shape)):
      return True
    parent: dict[tuple, tuple] = {}

    def _key(e: ir.Expr) -> tuple | None:
      if isinstance(e, ssa.Val):
        return ("ssa", e.uid)
      if isinstance(e, ir.Var):
        return ("var", e.uid)
      if isinstance(e, ir.Const) and not isinstance(e.value, bool) and isinstance(e.value, int):
        return ("int", int(e.value))
      return None

    def _find(k: tuple) -> tuple:
      while parent.get(k, k) != k:
        parent[k] = parent.get(parent[k], parent[k])
        k = parent[k]
      return k

    def _union(e1: ir.Expr, e2: ir.Expr) -> None:
      k1, k2 = _key(e1), _key(e2)
      if k1 is not None and k2 is not None:
        r1, r2 = _find(k1), _find(k2)
        if r1 != r2:
          parent[r1] = r2

    for st in walk_ssa_stmts(body_stmts):
      if isinstance(st, ssa.Const):
        _union(st.result, st.value)
    for e1, e2 in (*self._dim_eq_pairs, *body_checks):
      _union(e1, e2)
    # Also recognize broadcast-output dims `select(eq(a, 1), b, a)` where `a` or `b` matches `iter_arg`
    bcast_base: dict[tuple, list[ir.Expr]] = {}
    for st in walk_ssa_stmts(body_stmts):
      if (
        isinstance(st, ssa.Const)
        and isinstance(st.value, ir.Prim)
        and st.value.op == "select"
        and len(st.value.args) == 3
      ):
        cond_s, then_s, else_s = st.value.args
        if isinstance(cond_s, ir.Prim) and cond_s.op == "eq" and len(cond_s.args) == 2:
          if _is_const_int(cond_s.args[1], 1) or _is_const_int(cond_s.args[0], 1):
            kr = _key(st.result)
            if kr is not None:
              bcast_base.setdefault(kr, []).extend((then_s, else_s))
              bcast_base.setdefault(_find(kr), []).extend((then_s, else_s))

    def _canon_dim(e: ir.Expr, depth: int = 0) -> tuple:
      if depth > 6:
        ke = _key(e)
        return _find(ke) if ke is not None else ("other", id(e))
      ke = _key(e)
      if ke is not None:
        if ke[0] == "ssa" and ke[1] in self._const_exprs:
          return _canon_dim(self._const_exprs[ke[1]], depth + 1)
        rk = _find(ke)
        if rk[0] == "ssa" and rk[1] in self._const_exprs:
          return _canon_dim(self._const_exprs[rk[1]], depth + 1)
        return rk
      if isinstance(e, ir.Prim):
        cargs = tuple(_canon_dim(a, depth + 1) for a in e.args)
        if e.op in ("add", "mul", "min", "max") and len(cargs) == 2:
          cargs = tuple(sorted(cargs, key=repr))
        return ("prim", e.op, cargs)
      if isinstance(e, ir.Cast):
        return ("cast", e.type.name, _canon_dim(e.arg, depth + 1))
      return ("other", id(e))

    # Propagate scalar Phi equivalences across ssa.If branches (e.g. identical broadcast dims in both arms)
    for st in walk_ssa_stmts(body_stmts):
      if isinstance(st, ssa.If):
        for p in st.phis:
          if not p.result.is_tensor:
            if _canon_dim(p.then_val) == _canon_dim(p.else_val):
              _union(p.result, p.then_val)
              kt = _key(p.then_val)
              kr = _key(p.result)
              if kt is not None and kr is not None:
                cands_t = bcast_base.get(kt) or bcast_base.get(_find(kt))
                if cands_t:
                  bcast_base.setdefault(kr, []).extend(cands_t)
                  bcast_base.setdefault(_find(kr), []).extend(cands_t)
    for _, lc in scalar_carries:
      if isinstance(lc.next_val, ir.Expr):
        if ir.same(lc.next_val, lc.iter_arg):
          _union(lc.iter_arg, lc.init)
        elif (k1 := _key(lc.iter_arg)) is not None and (k2 := _key(lc.next_val)) is not None and _find(k1) == _find(k2):
          _union(lc.iter_arg, lc.init)
          _union(lc.next_val, lc.init)
        elif (
          (k1 := _key(lc.iter_arg)) is not None
          and (k2 := _key(lc.next_val)) is not None
          and (k2 in bcast_base or _find(k2) in bcast_base)
        ):
          cands = bcast_base.get(k2) or bcast_base.get(_find(k2), ())
          if any((kb := _key(cand)) is not None and _find(kb) == _find(k1) for cand in cands):
            _union(lc.iter_arg, lc.init)
            _union(lc.next_val, lc.init)

    for d1, d2 in zip(ty_a.shape, ty_b.shape):
      if ir.same(d1, d2):
        continue
      k1, k2 = _key(d1), _key(d2)
      if k1 is not None and k2 is not None and _find(k1) == _find(k2):
        continue
      c2 = _canon_dim(d2)
      if _canon_dim(d1) == c2:
        continue
      if k1 is not None and (k1 in bcast_base or _find(k1) in bcast_base):
        cands = bcast_base.get(k1) or bcast_base.get(_find(k1), ())
        if any(
          ((kb := _key(cand)) is not None and k2 is not None and _find(kb) == _find(k2)) or _canon_dim(cand) == c2
          for cand in cands
        ):
          continue
      return False
    return True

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
    # Make sure non-store body statements do not read/write any of the allocated buffers
    # and never mutate any outer buffer (which self._restore(snap) would drop!).
    head_local_allocs = {hs.var.uid for hs in ir.walk_stmts(head) if isinstance(hs, ir.Alloc)}
    for hs in ir.walk_stmts(head):
      if isinstance(hs, ir.Store) and (hs.buf.uid in alloc_uids or hs.buf.uid not in head_local_allocs):
        return None
      if isinstance(hs, ir.IndexScatter) and any(u.buf.uid not in head_local_allocs for u in hs.updates):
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

    # Emit setup scalar assigns first (speculatively; roll back cleanly on bailout)
    outer_snap = self._snapshot()
    out_mark = len(out)
    try:
      for s_asgn in setup:
        if s_asgn.var.uid in self.pure_int_aliases:
          self.var_subst[s_asgn.var.uid] = self._lift_expr(s_asgn.value, bound=bound)
        else:
          self._emit_const(s_asgn.var, self._lift_expr(s_asgn.value, bound=bound), out)

      lifted_shape = tuple(self._lift_expr(d, bound=bound) for d in mp.shape)
      # Every fused Alloc must match the map's exact shape (never shrink a larger Alloc such as concatenate's output!).
      for a in ordered_allocs:
        am = self.emitter.alloc_meta.get(a.var.uid)
        if zero_rank_wrapped:
          if am is None or len(am[1]) != 0:
            raise _DirectBailout("alloc_map_zero_rank_mismatch")
        elif am is not None:
          alloc_shape = tuple(self._lift_expr(d, bound=bound) for d in am[1])
          if len(alloc_shape) != len(lifted_shape) or not all(
            _same_dim_expr(da, dm) for da, dm in zip(alloc_shape, lifted_shape)
          ):
            raise _DirectBailout("alloc_map_shape_mismatch")
        else:
          alloc_count = self._lift_expr(a.count, bound=bound)
          if len(lifted_shape) != 1 or not _same_dim_expr(alloc_count, lifted_shape[0]):
            raise _DirectBailout("alloc_map_count_mismatch")
      inner_bound = bound | {iv.uid for iv in mp.index}
      snap = self._snapshot()
      ssa_body: list[ssa.Stmt] = []
      try:
        self._emit_block(head, ssa_body, bound=inner_bound)
        yields = tuple(self._lift_expr(st.value, bound=inner_bound) for st in ordered_stores)
      finally:
        self._restore(snap)
    except _DirectBailout:
      del out[out_mark:]
      self._restore(outer_snap)
      return None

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
    """Match ``Alloc+ [pure scalar Assign*] IndexScan`` (1-D) or
    ``Alloc+ [pure scalar Assign*] IndexMap(lead) { [Assign*] IndexScan }`` (N-D axis scan)
    storing each fold/carry output into the allocated result buffers."""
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
    if not allocs or j >= len(block):
      return None

    mp: ir.IndexMap | None = None
    lane_setup: list[ir.Assign] = []
    if isinstance(block[j], ir.IndexScan):
      sc = block[j]
    elif isinstance(block[j], ir.IndexMap):
      mp = block[j]
      if mp.ordered:
        return None
      eff_mp = _strip_empty_release_scope(mp.body)
      if not eff_mp or not isinstance(eff_mp[-1], ir.IndexScan):
        return None
      for st in eff_mp[:-1]:
        if not isinstance(st, ir.Assign) or isinstance(st.var.type, BufType) or _expr_has_impure_rtcall(st.value):
          return None
        lane_setup.append(st)
      sc = eff_mp[-1]
    else:
      return None

    expected_vars = [sc.fold.result, *(c.result for c in sc.fold.carries)]
    if len(allocs) != len(expected_vars):
      return None
    eff_emit = _strip_empty_release_scope(sc.emit)
    if len(eff_emit) != len(allocs) or not all(isinstance(st, ir.Store) for st in eff_emit):
      return None
    alloc_by_uid = {a.var.uid: a for a in allocs}
    ordered_allocs: list[ir.Alloc | None] = [None] * len(expected_vars)
    scan_ax: int | None = None
    rank = 1 if mp is None else len(mp.index) + 1
    for st in eff_emit:
      assert isinstance(st, ir.Store)
      if st.atomic is not None or st.buf.uid not in alloc_by_uid:
        return None
      if mp is None:
        if not (isinstance(st.index, ir.Var) and st.index.uid == sc.index.uid):
          return None
        scan_ax = 0
      else:
        meta = self.emitter.store_meta.get(id(st))
        if meta is None:
          return None
        dest_arr, coords = meta
        if dest_arr.view_parent is not None or len(coords) != rank:
          return None
        ax_hits = [d for d, c in enumerate(coords) if isinstance(c, ir.Var) and c.uid == sc.index.uid]
        if len(ax_hits) != 1:
          return None
        ax_k = ax_hits[0]
        if scan_ax is None:
          scan_ax = ax_k
        elif scan_ax != ax_k:
          return None
        lead_coords = (*coords[:ax_k], *coords[ax_k + 1 :])
        if not all(isinstance(c, ir.Var) and c.uid == iv.uid for c, iv in zip(lead_coords, mp.index, strict=True)):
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
    if any(x is None for x in ordered_allocs) or scan_ax is None:
      return None

    outer_snap = self._snapshot()
    out_mark = len(out)
    try:
      for s_asgn in setup:
        if s_asgn.var.uid in self.pure_int_aliases:
          self.var_subst[s_asgn.var.uid] = self._lift_expr(s_asgn.value, bound=bound)
        else:
          self._emit_const(s_asgn.var, self._lift_expr(s_asgn.value, bound=bound), out)

      n_expr = self._lift_expr(sc.n, bound=bound)
      if mp is None:
        full_shape: tuple[ir.Expr, ...] = (n_expr,)
        full_indices: tuple[ir.Var, ...] = (sc.index,)
      else:
        lead_shape = tuple(self._lift_expr(d, bound=bound) for d in mp.shape)
        full_shape = (*lead_shape[:scan_ax], n_expr, *lead_shape[scan_ax:])
        full_indices = (*mp.index[:scan_ax], sc.index, *mp.index[scan_ax:])

      for a in ordered_allocs:
        assert a is not None
        am = self.emitter.alloc_meta.get(a.var.uid)
        if am is not None:
          alloc_shape = tuple(self._lift_expr(d, bound=bound) for d in am[1])
          if len(alloc_shape) != rank or not all(_same_dim_expr(da, df) for da, df in zip(alloc_shape, full_shape)):
            raise _DirectBailout("alloc_scan_shape_mismatch")
        elif rank != 1 or not _same_dim_expr(self._lift_expr(a.count, bound=bound), n_expr):
          raise _DirectBailout("alloc_scan_count_mismatch")
      inner_bound = bound | {v.uid for v in full_indices}
      snap = self._snapshot()
      step_body: list[ssa.Stmt] = []
      try:
        if lane_setup:
          self._emit_block(lane_setup, step_body, bound=inner_bound)
        self._emit_block(sc.body, step_body, bound=inner_bound)
        lifted_fold = self._lift_fold(sc.fold, bound=inner_bound)
      finally:
        self._restore(snap)
    except _DirectBailout:
      del out[out_mark:]
      self._restore(outer_snap)
      return None

    fields = tuple([sc.fold.result.type.strong, *(c.result.type.strong for c in sc.fold.carries)])
    inits = tuple(
      [
        lifted_fold.init if lifted_fold.init is not None else ir.Const(0, fields[0]),
        *(c.init if c.init is not None else ir.Const(0, fields[k + 1]) for k, c in enumerate(lifted_fold.carries)),
      ]
    )
    preds = ((lifted_fold.a, *(c.a for c in lifted_fold.carries)),)
    res_strides = _row_major_strides(full_shape)
    res_vals: list[ssa.Val] = []
    for a, _ft in zip(ordered_allocs, fields):
      assert a is not None
      rv = self._fresh_ssa(a.var.name, TensorType(a.var.type.elt, full_shape))
      res_vals.append(rv)
      self.val_to_ir_var[rv.uid] = a.var
      if (arr_m := self.emitter.array_meta.get(a.var.uid)) is not None:
        arr_m.ssa_val = rv
      self.buf_states[a.var.uid] = _DirectBufState(
        buf_var=a.var,
        shape=full_shape,
        offset=ops.ZERO,
        strides=res_strides,
        current_val=rv,
        writable=True,
        is_param=False,
        disjoint=True,
        is_unit_contig=True,
      )
    offset_vec = tuple(-1 if d == scan_ax else 0 for d in range(rank))
    normal_vec = None if rank == 1 else tuple(1 if d == scan_ax else 0 for d in range(rank))
    out.append(
      ssa.Recur(
        shape=full_shape,
        indices=full_indices,
        offsets=(offset_vec,),
        fields=fields,
        init_regions=(RecurInitRegion(inits),),
        step_body=step_body,
        results=tuple(res_vals),
        predecessors=preds,
        next_vals=(),
        initial=inits,
        normal=normal_vec,
        scan_fold=lifted_fold,
        scan_emit=[],
        parallel=sc.parallel if mp is None else mp.parallel,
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
      if not any(
        isinstance(st, (ir.Store, ir.IndexScatter, ir.Alloc, ir.IndexFilter, ir.IndexExpand))
        for st in ir.walk_stmts(eff_body)
      ):
        lifted_shape = tuple(self._lift_expr(d, bound=bound) for d in mp.shape)
        inner_bound = bound | {iv.uid for iv in mp.index}
        snap = self._snapshot()
        ssa_body: list[ssa.Stmt] = []
        try:
          self._emit_block(eff_body, ssa_body, bound=inner_bound)
        finally:
          self._restore(snap)
        out.append(
          ssa.Map(
            shape=lifted_shape,
            indices=mp.index,
            body=ssa_body,
            results=(),
            yields=(),
            ordered=mp.ordered,
            parallel=mp.parallel,
            loc=mp.loc,
          )
        )
        return
      # For AD, lift outer IndexMaps whose body writes slices via nested loops/scans/maps
      # (e.g. par.map(lambda row: par.scan(...), M)) into nested ssa.ForRange loops carrying
      # the mutated outer buffers so write-only ForRange AD differentiates them in a single pass.
      if self.for_ad and self.lift_control_flow and mp.shape:
        nested_body: list[ir.Stmt] = list(eff_body)
        for iv, dim in reversed(list(zip(mp.index, mp.shape))):
          nested_body = [ir.ForRange(iv, ops.ZERO, dim, ops.ONE, nested_body, mp.scope)]
        self._emit_for_range(nested_body[0], out, bound=bound)
        return
      raise _DirectBailout("map_without_trailing_stores")
    head = eff_body[:-tail_count]
    stores = eff_body[-tail_count:]
    assert all(isinstance(st, ir.Store) for st in stores)

    # Never silently drop side-effecting writes to outer buffers inside head
    # (self._restore(snap) would discard any updated buf_states!).
    local_alloc_uids = {sub.var.uid for sub in ir.walk_stmts(head) if isinstance(sub, ir.Alloc)}
    for sub in ir.walk_stmts(head):
      if isinstance(sub, ir.Store) and sub.buf.uid not in local_alloc_uids:
        raise _DirectBailout("map_body_mutates_outer_buf")
      if isinstance(sub, ir.IndexScatter) and any(u.buf.uid not in local_alloc_uids for u in sub.updates):
        raise _DirectBailout("map_body_scatters_outer_buf")
      if isinstance(sub, ir.IndexMap) and any(
        isinstance(ms, ir.Store) and ms.buf.uid not in local_alloc_uids for ms in ir.walk_stmts(sub.body)
      ):
        raise _DirectBailout("nested_map_mutates_outer_buf")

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
          and (
            bstate.is_param
            or (
              len(bstate.shape) == len(lifted_shape)
              and all(_same_dim_expr(db, dm) for db, dm in zip(bstate.shape, lifted_shape))
            )
          )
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
          self._check_aliased_mutation(bstate.buf_var.uid)
          cur_bst = self._mut_buf(bstate.buf_var.uid)
          rv = self._fresh_ssa(cur_bst.buf_var.name, TensorType(cur_bst.buf_var.type.elt, lifted_shape))
          res_vals.append(rv)
          cur_bst.current_val = rv
          if not cur_bst.is_param:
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
        for bstate, _ in whole_targets:
          self._sync_aliasing_params(bstate.buf_var.uid, out)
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
          self._check_aliased_mutation(bstate.buf_var.uid)
          cur_bst = self._mut_buf(bstate.buf_var.uid)
          new_val = self._fresh_ssa(cur_bst.buf_var.name, cur_bst.current_val.ty)
          out.append(SetSlice(new_val, cur_bst.current_val, l_starts, l_stops, l_steps, rhs_val))
          cur_bst.current_val = new_val
          self._sync_aliasing_params(cur_bst.buf_var.uid, out)
          return

      # Case 3: Fancy-index / indirect overwrite -> ssa.Scatter(op="assign").
      # Preserve parallelism when the frontend proved destinations are disjoint/bijective
      # (mp.ordered is False and mp.parallel is True, e.g. scatter_permutation).
      snap = self._snapshot()
      ssa_body = []
      try:
        self._emit_block(head, ssa_body, bound=inner_bound)
        l_dests = tuple(self._lift_expr(c, bound=inner_bound) for c in root_coords)
        l_val = self._lift_expr(st.value, bound=inner_bound)
      finally:
        self._restore(snap)
      self._check_aliased_mutation(bstate.buf_var.uid)
      cur_bst = self.buf_states[bstate.buf_var.uid]
      new_val = self._fresh_ssa(cur_bst.buf_var.name, cur_bst.current_val.ty)
      is_injective = not mp.ordered and mp.parallel
      out.append(
        ssa.Scatter(
          shape=lifted_shape,
          indices=mp.index,
          updates=(ssa.ScatterUpdate(l_val, "assign", associative=False, commutative=False),),
          dests=l_dests,
          init_tensor=cur_bst.current_val,
          result=new_val,
          ordered=not is_injective,
          body=ssa_body,
          parallel=is_injective,
          injective=is_injective,
          loc=mp.loc,
        )
      )
      self._mut_buf(cur_bst.buf_var.uid).current_val = new_val
      self._sync_aliasing_params(cur_bst.buf_var.uid, out)
      return

    raise _DirectBailout("complex_standalone_map")

  def _emit_reduce(self, s: ir.IndexReduce, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    # If a 1-D custom fold has complex combine statements (e.g. nested IndexReduce / Load),
    # emit as an ssa.ForRange with a LoopCarry so all inner ops emit as pure 5-op SSA.
    if (
      not bound
      and len(s.shape) == 1
      and len(s.folds) == 1
      and not s.folds[0].carries
      and s.folds[0].init is not None
      and s.where is None
      and any(
        not isinstance(cs, (ir.Assign, ir.Check, ir.Comment, ir.ReleaseScope))
        or (isinstance(cs, ir.Assign) and any(isinstance(n, ir.Load) for n in ir.walk_expr(cs.value)))
        for cs in s.folds[0].combine
      )
    ):
      f0 = s.folds[0]
      lifted_n = self._lift_expr(s.shape[0], bound=bound)
      lifted_init = self._lift_expr(f0.init, bound=bound)
      snap = self._snapshot()
      acc_iter = self._fresh_ssa(f"{f0.a.name}_iter", f0.a.type.strong)
      self.var_to_ssa[f0.a.uid] = acc_iter
      self.var_by_uid[f0.a.uid] = f0.a
      inner_bound = bound | {s.index[0].uid}
      loop_body: list[ssa.Stmt] = []
      try:
        self._emit_block(s.pre, loop_body, bound=inner_bound)
        self._emit_block(s.body, loop_body, bound=inner_bound)
        b_val = self._fresh_ssa(f0.b.name, f0.b.type.strong)
        loop_body.append(ssa.Const(b_val, self._lift_expr(f0.value, bound=inner_bound)))
        self.var_to_ssa[f0.b.uid] = b_val
        self.var_by_uid[f0.b.uid] = f0.b
        self._emit_block(f0.combine, loop_body, bound=inner_bound)
        next_v = self._fresh_ssa(f"{f0.result.name}_next", f0.result.type.strong)
        loop_body.append(ssa.Const(next_v, self._lift_expr(f0.combined, bound=inner_bound)))
      finally:
        self._restore(snap)
      rv = self._fresh_ssa(f0.result.name, f0.result.type.strong)
      self.var_to_ssa[f0.result.uid] = rv
      self.var_by_uid[f0.result.uid] = f0.result
      if self.def_counts.get(f0.result.uid, 0) == 1 and f0.result.uid not in self.claimed_ir_vars:
        self.claimed_ir_vars.add(f0.result.uid)
        self.val_to_ir_var[rv.uid] = f0.result
      out.append(
        ssa.ForRange(
          var=s.index[0],
          start=ops.ZERO,
          stop=lifted_n,
          step=ops.ONE,
          body=loop_body,
          simd=False,
          reduction=None,
          scope=None,
          carries=(ssa.LoopCarry(lifted_init, acc_iter, next_v, rv),),
        )
      )
      return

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
    for bst in cur_states:
      self._check_aliased_mutation(bst.buf_var.uid)
    init_vals = tuple(bst.current_val for bst in cur_states)
    res_vals = tuple(self._fresh_ssa(bst.buf_var.name, bst.current_val.ty) for bst in cur_states)
    for bst, rv in zip(cur_states, res_vals):
      self._mut_buf(bst.buf_var.uid).current_val = rv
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
    for bst in cur_states:
      self._sync_aliasing_params(bst.buf_var.uid, out)

  def _emit_if(self, s: ir.If, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    if _has_direct_loop_jump(s.then) or _has_direct_loop_jump(s.orelse):
      raise _DirectBailout("if_with_loop_jump")
    if self._has_aliasing_writable_params:
      _, mod_t = self._find_modified_state(s.then)
      _, mod_e = self._find_modified_state(s.orelse)
      if any(uid in self._non_disjoint_params for uid in (*mod_t, *mod_e)):
        raise _DirectBailout("aliasing_writable_params_if")
    cond = self._lift_expr(s.cond, bound=bound)
    snap_before = self._snapshot()
    pre_v2s, _, pre_bufs = snap_before[0], snap_before[1], snap_before[2]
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
    else_bufs = dict(self.buf_states)

    self._restore(snap_before)

    scalar_phis: list[ssa.Phi] = []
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
      scalar_phis.append(ssa.Phi(res, tv, ev))
      self.var_to_ssa[uid] = res

    # 2. Tracked buffers modified in either branch (or assigned as target in both branches)
    tensor_phis: list[ssa.Phi] = []
    if_pos = self._stmt_pos.get(id(s), self._cur_stmt_pos)
    cand_bufs = sorted(set(then_buf_vals) | set(else_buf_vals))
    for uid in cand_bufs:
      tv = then_buf_vals.get(uid)
      ev = else_buf_vals.get(uid)
      pv = pre_buf_vals.get(uid)
      if tv is pv and ev is pv:
        continue
      if tv is None or ev is None:
        if uid in self.skipped_gc_inits and uid not in self.gc_keep_bufs:
          raise _DirectBailout("if_partial_buf_init")
        continue
      merged_origins = then_bufs[uid].origins | else_bufs[uid].origins
      if len(merged_origins) > 1 or any(o != uid for o in merged_origins):
        self._aliased_origins.update(merged_origins)
      if uid in self._mutated_buf_uids:
        self._check_aliased_mutation(uid, merged_origins, pos=if_pos)
      if tv is ev:
        if uid not in self.buf_states:
          self.buf_states[uid] = then_bufs[uid]
          self._mut_buf(uid).origins = merged_origins
        else:
          mb = self._mut_buf(uid)
          mb.current_val = tv
          mb.origins = merged_origins
        continue
      if not (isinstance(tv.ty, TensorType) and isinstance(ev.ty, TensorType)):
        raise _DirectBailout("if_phi_non_tensor_buf")
      if tv.ty.dtype is not ev.ty.dtype or tv.ty.ndim != ev.ty.ndim:
        raise _DirectBailout("if_phi_shape_rank_mismatch")
      merged_dims: list[ir.Expr] = []
      for da, db in zip(tv.ty.shape, ev.ty.shape):
        if ir.same(da, db):
          merged_dims.append(da)
        else:
          reuse = next(
            (p.result for p in scalar_phis if ir.same(p.then_val, da) and ir.same(p.else_val, db)),
            None,
          )
          if reuse is not None:
            merged_dims.append(reuse)
          else:
            dp = self._fresh_ssa("if_dim", Int64)
            scalar_phis.append(ssa.Phi(dp, da, db))
            merged_dims.append(dp)
      merged_shape = tuple(merged_dims)
      merged_ty = TensorType(tv.ty.dtype, merged_shape)
      ref_st = self.buf_states.get(uid) or then_bufs[uid]
      res = self._fresh_ssa(ref_st.buf_var.name, merged_ty)
      tensor_phis.append(ssa.Phi(res, tv, ev))
      if uid in self.buf_states:
        mb = self._mut_buf(uid)
        mb.current_val = res
        mb.shape = merged_shape
        mb.offset = ops.ZERO
        mb.strides = _row_major_strides(merged_shape)
        mb.is_unit_contig = True
        mb.origins = merged_origins
      else:
        self.buf_states[uid] = _DirectBufState(
          buf_var=ref_st.buf_var,
          shape=merged_shape,
          offset=ops.ZERO,
          strides=_row_major_strides(merged_shape),
          current_val=res,
          writable=True,
          is_param=False,
          disjoint=True,
          is_unit_contig=True,
          origins=merged_origins,
        )

    out.append(ssa.If(cond=cond, then=then_ssa, orelse=else_ssa, phis=tuple((*scalar_phis, *tensor_phis))))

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
      mod_scalars_j, mod_bufs_j = self._find_modified_state(s.body)
      has_float_carry = any(v.type.kind == "f" for v in mod_scalars_j) or any(
        self.buf_states[buid].buf_var.type.elt.kind == "f" for buid in mod_bufs_j
      )
      if has_float_carry and not self.for_ad:
        raise _DirectBailout("for_with_loop_jump")
      if self._has_aliasing_writable_params and any(uid in self._non_disjoint_params for uid in mod_bufs_j):
        raise _DirectBailout("aliasing_writable_params_for")
      cont_var = ir.Var("_fcont", Bool)
      desugared = _desugar_while_breaks(s.body, cont_var, allow_continue=True)
      if desugared is None:
        raise _DirectBailout("for_with_loop_jump")
      start_l = self._lift_expr(s.start, bound=bound)
      stop_l = self._lift_expr(s.stop, bound=bound)
      step_l = self._lift_expr(s.step, bound=bound)
      # Build condition: cont and ((step > 0 and iv < stop) or (step < 0 and iv > stop))
      iv_var = s.var
      if isinstance(s.step, ir.Const) and isinstance(s.step.value, int):
        cmp_op = "lt" if s.step.value > 0 else "gt"
        in_bounds = ops.cmp(cmp_op, iv_var, s.stop)
      else:
        pos_b = ops.land(ops.cmp("gt", s.step, ir.Const(0, Int64)), ops.cmp("lt", iv_var, s.stop))
        neg_b = ops.land(ops.cmp("lt", s.step, ir.Const(0, Int64)), ops.cmp("gt", iv_var, s.stop))
        in_bounds = ops.lor(pos_b, neg_b)
      step_body = [*desugared, ir.If(cont_var, [ir.Assign(iv_var, ops.iadd(iv_var, s.step))], [])]

      carries_j: list[ssa.LoopCarry] = []
      scalar_carries_j: list[tuple[int, ssa.LoopCarry]] = []
      buf_carries_j: list[tuple[int, ssa.LoopCarry]] = []
      snap_j = self._snapshot()
      # Carry 0: cont flag
      ia_c = self._fresh_ssa("_fcont_iter", Bool)
      res_c = self._fresh_ssa("_fcont_out", Bool)
      lc_c = ssa.LoopCarry(init=ir.Const(True, Bool), iter_arg=ia_c, next_val=ia_c, result=res_c)
      carries_j.append(lc_c)
      scalar_carries_j.append((cont_var.uid, lc_c))
      self.var_to_ssa[cont_var.uid] = ia_c
      self.var_by_uid[cont_var.uid] = cont_var
      # Carry 1: loop induction variable
      ia_i = self._fresh_ssa(f"{iv_var.name}_iter", iv_var.type)
      res_i = self._fresh_ssa(f"{iv_var.name}_out", iv_var.type)
      lc_i = ssa.LoopCarry(init=start_l, iter_arg=ia_i, next_val=ia_i, result=res_i)
      carries_j.append(lc_i)
      scalar_carries_j.append((iv_var.uid, lc_i))
      self.var_to_ssa[iv_var.uid] = ia_i
      self.var_by_uid[iv_var.uid] = iv_var
      for v in mod_scalars_j:
        if v.uid in (cont_var.uid, iv_var.uid):
          continue
        init_v = self.var_to_ssa[v.uid]
        ia = self._fresh_ssa(f"{v.name}_iter", v.type)
        res = self._fresh_ssa(f"{v.name}_out", v.type)
        lc = ssa.LoopCarry(init=init_v, iter_arg=ia, next_val=ia, result=res)
        carries_j.append(lc)
        scalar_carries_j.append((v.uid, lc))
        self.var_to_ssa[v.uid] = ia
      for buid in mod_bufs_j:
        bst = self.buf_states[buid]
        init_t = bst.current_val
        ia = self._fresh_ssa(f"{bst.buf_var.name}_iter", init_t.ty)
        res = self._fresh_ssa(f"{bst.buf_var.name}_out", init_t.ty)
        lc = ssa.LoopCarry(init=init_t, iter_arg=ia, next_val=ia, result=res)
        carries_j.append(lc)
        buf_carries_j.append((buid, lc))
        self._mut_buf(buid).current_val = ia

      body_ssa_j: list[ssa.Stmt] = []
      eq_mark_j = len(self._dim_eq_pairs)
      loop_pos_j = self._stmt_pos.get(id(s), self._cur_stmt_pos)
      end_origins_j: dict[int, frozenset[int]] = {}
      try:
        l_cond_j = self._lift_expr(ops.land(cont_var, in_bounds), bound=bound)
        self._emit_block(step_body, body_ssa_j, bound=bound)
        body_checks_j = self._dim_eq_pairs[eq_mark_j:]
        for uid, lc in scalar_carries_j:
          lc.next_val = self.var_to_ssa[uid]
        for buid, lc in buf_carries_j:
          end_origins_j[buid] = self.buf_states[buid].origins
          if buid in self._mutated_buf_uids:
            self._check_aliased_mutation(buid, end_origins_j[buid], pos=loop_pos_j)
          nxt = self.buf_states[buid].current_val
          if not isinstance(nxt.ty, TensorType) or not isinstance(lc.iter_arg.ty, TensorType):
            raise _DirectBailout("for_carry_shape_changed")
          if not self._carry_shapes_equiv(nxt.ty, lc.iter_arg.ty, scalar_carries_j, body_checks_j, body_ssa_j):
            raise _DirectBailout("for_carry_shape_changed")
          lc.next_val = nxt
      except _DirectBailout:
        self._restore(snap_j)
        raise

      self._restore(snap_j)
      for uid, lc in scalar_carries_j:
        if uid != cont_var.uid:
          self.var_to_ssa[uid] = lc.result
      for buid, lc in buf_carries_j:
        bst = self._mut_buf(buid)
        bst.current_val = lc.result
        bst.origins = end_origins_j[buid]
      _ = stop_l, step_l
      out.append(
        ssa.While(
          cond_body=[],
          cond=l_cond_j,
          body=body_ssa_j,
          carries=tuple(carries_j),
          scope=None,
        )
      )
      return
    start = self._lift_expr(s.start, bound=bound)
    stop = self._lift_expr(s.stop, bound=bound)
    step = self._lift_expr(s.step, bound=bound)

    mod_scalars, mod_bufs = self._find_modified_state(s.body)
    if self._has_aliasing_writable_params and any(uid in self._non_disjoint_params for uid in mod_bufs):
      raise _DirectBailout("aliasing_writable_params_for")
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
      self._mut_buf(buid).current_val = ia

    inner_bound = bound | {s.var.uid}
    body_ssa: list[ssa.Stmt] = []
    eq_mark = len(self._dim_eq_pairs)
    loop_pos = self._stmt_pos.get(id(s), self._cur_stmt_pos)
    end_origins: dict[int, frozenset[int]] = {}
    try:
      self._emit_block(s.body, body_ssa, bound=inner_bound)
      body_checks = self._dim_eq_pairs[eq_mark:]
      for uid, lc in scalar_carries:
        lc.next_val = self.var_to_ssa[uid]
      for buid, lc in buf_carries:
        end_origins[buid] = self.buf_states[buid].origins
        if buid in self._mutated_buf_uids:
          self._check_aliased_mutation(buid, end_origins[buid], pos=loop_pos)
        nxt = self.buf_states[buid].current_val
        if not isinstance(nxt.ty, TensorType) or not isinstance(lc.iter_arg.ty, TensorType):
          raise _DirectBailout("for_carry_shape_changed")
        if not self._carry_shapes_equiv(nxt.ty, lc.iter_arg.ty, scalar_carries, body_checks, body_ssa):
          raise _DirectBailout("for_carry_shape_changed")
        if not nxt.ty.same_type(lc.iter_arg.ty):
          for d_it, d_nx in zip(lc.iter_arg.ty.shape, nxt.ty.shape):
            if not ir.same(d_it, d_nx):
              body_ssa.append(
                ssa.Check(
                  ops.cmp("eq", d_it, d_nx),
                  ir.ErrorInfo("ValueError", "loop-carried array shape changed ({0} vs {1})"),
                  (d_it, d_nx),
                )
              )
          cast_idxs = tuple(ir.Var(f"lc_{k}", Int64) for k in range(lc.iter_arg.ty.rank))
          fixed_next = self._fresh_ssa(f"{nxt.name}_shp", lc.iter_arg.ty)
          body_ssa.append(
            ssa.Map(
              shape=lc.iter_arg.ty.shape,
              indices=cast_idxs,
              body=[],
              results=(fixed_next,),
              yields=(TensorGet(nxt, cast_idxs),),
              ordered=False,
              parallel=True,
            )
          )
          nxt = fixed_next
        lc.next_val = nxt
    finally:
      del self._dim_eq_pairs[eq_mark:]
      self._restore(snap)

    for uid, lc in scalar_carries:
      self.var_to_ssa[uid] = lc.result
    for buid, lc in buf_carries:
      mb = self._mut_buf(buid)
      mb.current_val = lc.result
      if buid in end_origins:
        mb.origins = mb.origins | end_origins[buid]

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
    eff = [st for st in s.body if not isinstance(st, (ir.ReleaseScope, ir.Comment))]
    cond_ir_stmts: list[ir.Stmt] = []
    cond_expr_ir: ir.Expr | None = None
    body_ir_stmts: list[ir.Stmt] = []
    found_hdr = False
    for idx_w, st in enumerate(eff):
      if isinstance(st, ir.If):
        t_eff = [x for x in st.then if not isinstance(x, (ir.ReleaseScope, ir.Comment))]
        e_eff = [x for x in st.orelse if not isinstance(x, (ir.ReleaseScope, ir.Comment))]
        if not e_eff and len(t_eff) == 1 and isinstance(t_eff[0], ir.Break):
          cond_ir_stmts = eff[:idx_w]
          cond_expr_ir = ops.lnot(st.cond)
          body_ir_stmts = eff[idx_w + 1 :]
          found_hdr = True
          break
        if not t_eff and len(e_eff) == 1 and isinstance(e_eff[0], ir.Break):
          cond_ir_stmts = eff[:idx_w]
          cond_expr_ir = st.cond
          body_ir_stmts = eff[idx_w + 1 :]
          found_hdr = True
          break
      if _has_direct_loop_jump([st]):
        break
    cont_var: ir.Var | None = None
    desugared_body: list[ir.Stmt] | None = None
    if not found_hdr or cond_expr_ir is None or _has_direct_loop_jump(body_ir_stmts):
      if _has_direct_loop_jump(cond_ir_stmts):
        raise _DirectBailout("while_inner_loop_jump")
      cand_cont = ir.Var("_wcont", Bool)
      desugared_body = _desugar_while_breaks(eff, cand_cont, allow_continue=self.for_ad)
      if desugared_body is None:
        raise _DirectBailout("while_inner_loop_jump")
      cont_var = cand_cont
      cond_ir_stmts = []
      cond_expr_ir = cont_var
      body_ir_stmts = desugared_body
    elif _has_direct_loop_jump(cond_ir_stmts):
      raise _DirectBailout("while_inner_loop_jump")

    mod_scalars, mod_bufs = self._find_modified_state(body_ir_stmts if cont_var is not None else s.body)
    if self._has_aliasing_writable_params and any(uid in self._non_disjoint_params for uid in mod_bufs):
      raise _DirectBailout("aliasing_writable_params_for")
    carries: list[ssa.LoopCarry] = []
    scalar_carries: list[tuple[int, ssa.LoopCarry]] = []
    buf_carries: list[tuple[int, ssa.LoopCarry]] = []

    snap = self._snapshot()
    if cont_var is not None:
      ia_c = self._fresh_ssa("_wcont_witer", Bool)
      res_c = self._fresh_ssa("_wcont_wout", Bool)
      lc_c = ssa.LoopCarry(init=ir.Const(True, Bool), iter_arg=ia_c, next_val=ia_c, result=res_c)
      carries.append(lc_c)
      scalar_carries.append((cont_var.uid, lc_c))
      self.var_to_ssa[cont_var.uid] = ia_c
      self.var_by_uid[cont_var.uid] = cont_var
    for v in mod_scalars:
      if cont_var is not None and v.uid == cont_var.uid:
        continue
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
      self._mut_buf(buid).current_val = ia

    cond_ssa: list[ssa.Stmt] = []
    body_ssa: list[ssa.Stmt] = []
    eq_mark = len(self._dim_eq_pairs)
    loop_pos = self._stmt_pos.get(id(s), self._cur_stmt_pos)
    end_origins_w: dict[int, frozenset[int]] = {}
    try:
      self._emit_block(cond_ir_stmts, cond_ssa, bound=bound)
      l_cond = self._lift_expr(cond_expr_ir, bound=bound)
      self._emit_block(body_ir_stmts, body_ssa, bound=bound)
      body_checks = self._dim_eq_pairs[eq_mark:]
      for uid, lc in scalar_carries:
        lc.next_val = self.var_to_ssa[uid]
      for buid, lc in buf_carries:
        end_origins_w[buid] = self.buf_states[buid].origins
        if buid in self._mutated_buf_uids:
          self._check_aliased_mutation(buid, end_origins_w[buid], pos=loop_pos)
        nxt = self.buf_states[buid].current_val
        if not isinstance(nxt.ty, TensorType) or not isinstance(lc.iter_arg.ty, TensorType):
          raise _DirectBailout("while_carry_shape_changed")
        if not self._carry_shapes_equiv(nxt.ty, lc.iter_arg.ty, scalar_carries, body_checks, body_ssa):
          raise _DirectBailout("while_carry_shape_changed")
        lc.next_val = nxt
    finally:
      del self._dim_eq_pairs[eq_mark:]
      self._restore(snap)

    for uid, lc in scalar_carries:
      self.var_to_ssa[uid] = lc.result
    for buid, lc in buf_carries:
      mb = self._mut_buf(buid)
      mb.current_val = lc.result
      if buid in end_origins_w:
        mb.origins = mb.origins | end_origins_w[buid]

    out.append(
      ssa.While(
        body=body_ssa,
        scope=None,
        cond=l_cond,
        cond_body=cond_ssa,
        carries=tuple(carries),
      )
    )

  def _lift_modular_subfunction(self, sub_idx: int) -> ssa.Function:
    """Lift a flat-Var modular ``ir.Function`` subfunction with ``SubABI`` once to value-level SSA."""
    cached = self._lifted_modular_subs.get(sub_idx)
    if cached is not None:
      return cached
    sub_ir = self.fn.subfunctions[sub_idx]
    sub_abi = getattr(sub_ir, "_sub_abi", None)
    if sub_abi is None:
      raise _DirectBailout("non_hook_callsub")

    sub_builder = _DirectFunctionBuilder(self.emitter, sub_ir, lift_control_flow=True, for_ad=self.for_ad)
    sub_ssa_params: list[ssa.Val | None] = [None] * len(sub_ir.params)
    # Pass 1: bind scalar parameters first so BufType shape/offset/stride expressions resolve to them.
    for pi, p in enumerate(sub_ir.params):
      assert isinstance(p, ir.Var)
      if not isinstance(p.type, BufType):
        pv = sub_builder._fresh_ssa(p.name, p.type.strong)
        sub_ssa_params[pi] = pv
        sub_builder.var_to_ssa[p.uid] = pv
        sub_builder.defined_ir_scalars.add(p.uid)
    # Pass 2: bind BufType parameters as value-level TensorType ssa.Val parameters via SubABI.
    for pi, p in enumerate(sub_ir.params):
      assert isinstance(p, ir.Var)
      if isinstance(p.type, BufType):
        if pi not in sub_abi.buf_params:
          raise _DirectBailout("modular_sub_missing_buf_abi")
        off_e, shp_es, str_es, is_contig = sub_abi.buf_params[pi]
        l_off = sub_builder._lift_expr(off_e)
        l_shp = tuple(sub_builder._lift_expr(d) for d in shp_es)
        l_str = tuple(sub_builder._lift_expr(st) for st in str_es)
        tv = sub_builder._fresh_ssa(p.name, TensorType(p.type.elt, l_shp))
        sub_ssa_params[pi] = tv
        sub_builder.val_to_ir_var[tv.uid] = p
        if not is_contig:
          sub_builder.param_layouts[tv.uid] = (l_off, l_str)
        sub_builder.buf_states[p.uid] = _DirectBufState(
          buf_var=p,
          shape=l_shp,
          offset=l_off,
          strides=l_str,
          current_val=tv,
          writable=False,
          is_param=True,
          disjoint=(p.uid in sub_ir.disjoint_var_params),
          is_unit_contig=is_contig,
        )
        sub_builder.defined_ir_bufs.add(p.uid)
        sub_builder.synced_buf_vals[p.uid] = tv

    sub_body: list[ssa.Stmt] = []
    sub_builder._emit_block(sub_ir.body, sub_body, bound=frozenset(), allow_legacy=False)

    sub_ssa_results: list[ssa.Val] = []
    for r in sub_ir.results:
      assert isinstance(r, ir.Var)
      if isinstance(r.type, BufType):
        if r.uid not in sub_builder.buf_states:
          raise _DirectBailout("modular_sub_untracked_result")
        sub_ssa_results.append(sub_builder.buf_states[r.uid].current_val)
      else:
        re = sub_builder._lift_expr(r)
        if isinstance(re, ssa.Val):
          sub_ssa_results.append(re)
        else:
          rv = sub_builder._fresh_ssa(r.name, r.type.strong)
          sub_body.append(ssa.Const(rv, re, ir_var=r))
          sub_ssa_results.append(rv)

    sub_dim_samples = dict(sub_ir.dim_samples)
    sub_dim_facts = dict(sub_ir.dim_facts)
    for pi, p in enumerate(sub_ir.params):
      sp = sub_ssa_params[pi]
      if isinstance(p, ir.Var) and isinstance(sp, ssa.Val):
        if p.uid in sub_ir.dim_samples:
          sub_dim_samples[sp.uid] = sub_ir.dim_samples[p.uid]
        if p.uid in sub_ir.dim_facts:
          sub_dim_facts[sp.uid] = sub_ir.dim_facts[p.uid]

    sub_ssa = ssa.Function(
      name=sub_ir.name,
      params=sub_ssa_params,  # type: ignore[arg-type]
      body=sub_body,
      results=sub_ssa_results,
      loc=sub_ir.loc,
      dim_facts=sub_dim_facts,
      dim_samples=sub_dim_samples,
      order_guards=list(sub_ir.order_guards),
      dim_guards=set(sub_ir.dim_guards),
      subfunctions=list(sub_builder.subfunctions),
      param_layouts=dict(sub_builder.param_layouts),
    )
    _prune_dead_pure_consts(sub_ssa)
    self._lifted_modular_subs[sub_idx] = sub_ssa
    self.subfunctions[sub_idx] = sub_ssa
    return sub_ssa

  def _emit_modular_callsub(self, s: ir.CallSub, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    """Lift a modular ``ir.CallSub`` to a value-level ``ssa.CallSub`` targeting an ``ssa.Function``."""
    sub_ssa = self._lift_modular_subfunction(s.sub_idx)
    if len(s.args) != len(sub_ssa.params) or len(s.outs) != len(sub_ssa.results):
      raise _DirectBailout("modular_call_arity_mismatch")

    sub_ir = self.fn.subfunctions[s.sub_idx]
    sub_abi = getattr(sub_ir, "_sub_abi", None)
    param_uid_to_idx: dict[int, int] = {p.uid: i for i, p in enumerate(sub_ir.params) if isinstance(p, ir.Var)}

    ssa_args: list[ir.Expr] = [ops.ZERO] * len(s.args)
    sub_sm: dict[int, ir.Expr] = {}
    ir_vm: dict[int, ir.Expr] = {}
    # Pass 1: lift scalar args so tensor shape/offset/stride expressions can substitute them cleanly.
    for pi, (a, sp, ir_p) in enumerate(zip(s.args, sub_ssa.params, sub_ir.params)):
      if not (isinstance(a, ir.Var) and isinstance(a.type, BufType)):
        la = self._lift_expr(a, bound=bound)
        ssa_args[pi] = la
        if isinstance(sp, ssa.Val):
          sub_sm[sp.uid] = la
        if isinstance(ir_p, ir.Var):
          ir_vm[ir_p.uid] = la

    sub_body_used_uids: set[int] | None = None

    def _get_sub_body_used_uids() -> set[int]:
      nonlocal sub_body_used_uids
      if sub_body_used_uids is None:
        used: set[int] = set()
        for st_b in walk_ssa_stmts(sub_ssa.body):
          for e_b in ssa_stmt_reads(st_b):
            for n_b in walk_ssa_expr(e_b):
              if isinstance(n_b, ssa.Val):
                used.add(n_b.uid)
          for dv_b in ssa_stmt_defs(st_b):
            if isinstance(dv_b.ty, TensorType):
              for d_b in dv_b.ty.shape:
                for n_b in walk_ssa_expr(d_b):
                  if isinstance(n_b, ssa.Val):
                    used.add(n_b.uid)
        for r_b in sub_ssa.results:
          for n_b in walk_ssa_expr(r_b):
            if isinstance(n_b, ssa.Val):
              used.add(n_b.uid)
        sub_body_used_uids = used
      return sub_body_used_uids

    # Pass 2: lift BufType args to their exact SSA TensorType Vals.
    # Whenever the callee expects a sliced, shifted-offset, strided, or reshaped view of the
    # caller's tensor (e.g. `CA[1:]` or `CA[:-1]` passed into a shared dihedral subfunction),
    # materialize a value-level SSA view tensor with exact source coordinates and reset the
    # callee's corresponding offset/stride args to contiguous zero-offset so both SSA AD and
    # subsequent bufferization stay 100% exact with zero double-offset!
    for pi, (a, sp) in enumerate(zip(s.args, sub_ssa.params)):
      if isinstance(a, ir.Var) and isinstance(a.type, BufType):
        if a.uid not in self.buf_states:
          raise _DirectBailout("modular_call_untracked_buf")
        outer_bs = self.buf_states[a.uid]
        outer_val = outer_bs.current_val
        if isinstance(sp, ssa.Val) and isinstance(sp.ty, TensorType) and isinstance(outer_val.ty, TensorType):
          expected_shp = tuple(subst_ssa_expr(d, {}, sub_sm) for d in sp.ty.shape)
          if sub_abi is not None and pi in sub_abi.buf_params:
            sub_off, _sub_shp, sub_str, _sub_contig = sub_abi.buf_params[pi]
            expected_off = subst_ssa_expr(sub_off, ir_vm, {})
            expected_str = tuple(subst_ssa_expr(st, ir_vm, {}) for st in sub_str)
          else:
            sub_off = ops.ZERO
            sub_str = _row_major_strides(expected_shp)
            expected_off = outer_bs.offset
            expected_str = outer_bs.strides

          exact_match = (
            outer_val.ty.ndim == len(expected_shp)
            and ir.same(expected_off, outer_bs.offset)
            and all(ir.same(d1, d2) for d1, d2 in zip(expected_shp, outer_val.ty.shape))
            and all(ir.same(s1, s2) for s1, s2 in zip(expected_str, outer_bs.strides))
          )
          if not exact_match:
            outer_is_row_major = outer_bs.is_unit_contig or all(
              ir.same(s1, s2) for s1, s2 in zip(outer_bs.strides, _row_major_strides(outer_val.ty.shape))
            )
            if not outer_is_row_major:
              raise _DirectBailout("modular_call_noncontig_view")
            rm_exp_str = _row_major_strides(expected_shp)
            r_idxs = tuple(ir.Var(f"mv_{k}", Int64) for k in range(len(expected_shp)))
            if (
              ir.same(expected_off, outer_bs.offset)
              and all(ir.same(s1, s2) for s1, s2 in zip(expected_str, rm_exp_str))
              and ir.same(ops.iprod(expected_shp), ops.iprod(outer_val.ty.shape))
            ):
              src_coords = _reshape_coords(r_idxs, expected_shp, outer_val.ty.shape)
            else:
              delta_off = (
                ops.ZERO if ir.same(expected_off, outer_bs.offset) else ops.isub(expected_off, outer_bs.offset)
              )
              flat_rel: ir.Expr = delta_off
              for idx_v, st_e in zip(r_idxs, expected_str):
                term = idx_v if _is_const_int(st_e, 1) else ops.imul(idx_v, st_e)
                flat_rel = term if _is_const_int(flat_rel, 0) else ops.iadd(flat_rel, term)
              src_coords = _unravel_flat(flat_rel, outer_val.ty.shape)
            r_val = self._fresh_ssa(f"{sp.name}_view", TensorType(outer_val.ty.dtype, expected_shp))
            out.append(
              ssa.Map(
                shape=expected_shp,
                indices=r_idxs,
                body=[],
                results=(r_val,),
                yields=(TensorGet(outer_val, src_coords),),
                ordered=False,
                parallel=True,
              )
            )
            outer_val = r_val
            # Align callee layout args (offset -> 0, strides -> row-major) with the materialized view
            used_uids = _get_sub_body_used_uids()
            if isinstance(sub_off, ir.Var) and sub_off.uid in param_uid_to_idx:
              off_pi = param_uid_to_idx[sub_off.uid]
              sp_off = sub_ssa.params[off_pi]
              if isinstance(sp_off, ssa.Val) and sp_off.uid in used_uids:
                raise _DirectBailout("modular_call_offset_used_in_body")
              ssa_args[off_pi] = ops.ZERO
            elif not _is_const_int(sub_off, 0):
              raise _DirectBailout("modular_call_const_nonzero_offset")
            for se, rm_s in zip(sub_str, rm_exp_str):
              if isinstance(se, ir.Var) and se.uid in param_uid_to_idx:
                str_pi = param_uid_to_idx[se.uid]
                sp_str = sub_ssa.params[str_pi]
                if isinstance(sp_str, ssa.Val) and sp_str.uid in used_uids:
                  raise _DirectBailout("modular_call_stride_used_in_body")
                ssa_args[str_pi] = rm_s
              elif not ir.same(subst_ssa_expr(se, ir_vm, {}), rm_s):
                raise _DirectBailout("modular_call_const_noncontig_stride")
        ssa_args[pi] = outer_val
        if isinstance(sp, ssa.Val):
          sub_sm[sp.uid] = outer_val

    ssa_outs: list[ssa.Val | None] = [None] * len(s.outs)
    # Pass 1: define scalar outs first (in case tensor out shapes reference them).
    for k, (ov, sr, ir_r) in enumerate(zip(s.outs, sub_ssa.results, sub_ir.results)):
      if not isinstance(ov.type, BufType):
        rv = self._fresh_ssa(ov.name, ov.type.strong)
        ssa_outs[k] = rv
        self.var_to_ssa[ov.uid] = rv
        if isinstance(sr, ssa.Val):
          sub_sm[sr.uid] = rv
        if isinstance(ir_r, ir.Var):
          ir_vm[ir_r.uid] = rv
    # Pass 2: define BufType outs as fresh TensorType ssa.Vals registered in buf_states.
    for k, (ov, sr) in enumerate(zip(s.outs, sub_ssa.results)):
      if isinstance(ov.type, BufType):
        if not (isinstance(sr, ssa.Val) and isinstance(sr.ty, TensorType)):
          raise _DirectBailout("modular_call_non_tensor_buf_out")
        if sub_abi is not None and k in sub_abi.buf_results:
          o_shp = tuple(subst_ssa_expr(d, ir_vm, {}) for d in sub_abi.buf_results[k][1])
        else:
          o_shp = tuple(subst_ssa_expr(d, {}, sub_sm) for d in sr.ty.shape)
        rv = self._fresh_ssa(ov.name, TensorType(ov.type.elt, o_shp))
        ssa_outs[k] = rv
        self.buf_states[ov.uid] = _DirectBufState(
          buf_var=ov,
          shape=o_shp,
          offset=ops.ZERO,
          strides=_row_major_strides(o_shp),
          current_val=rv,
          writable=True,
          is_param=False,
          disjoint=True,
          is_unit_contig=True,
        )

    out.append(ssa.CallSub(s.sub_idx, tuple(ssa_args), tuple(ssa_outs)))  # type: ignore[arg-type]

  def _inline_modular_callsub_fallback(self, s: ir.CallSub, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    """Inline a modular ``ir.CallSub`` on the fly and emit its body directly to 5-op SSA."""
    from ..syntax import clone as _clone

    if not (0 <= s.sub_idx < len(self.fn.subfunctions)):
      raise _DirectBailout("modular_inline_invalid_sub_idx")
    sub_ir = self.fn.subfunctions[s.sub_idx]
    if len(s.args) != len(sub_ir.params) or len(s.outs) != len(sub_ir.results):
      raise _DirectBailout("modular_inline_arity_mismatch")

    param_uids = {p.uid for p in sub_ir.params if isinstance(p, ir.Var)}
    local_def_counts: dict[int, int] = {}
    for st in ir.walk_stmts(sub_ir.body):
      for dv in ir.stmt_defs(st):
        local_def_counts[dv.uid] = local_def_counts.get(dv.uid, 0) + 1
    res_uid_counts: dict[int, int] = {}
    for r in sub_ir.results:
      if isinstance(r, ir.Var):
        res_uid_counts[r.uid] = res_uid_counts.get(r.uid, 0) + 1

    subst: dict[int, ir.Expr] = {p.uid: a for p, a in zip(sub_ir.params, s.args) if isinstance(p, ir.Var)}
    cloner = _clone.Cloner(subst=subst, home=self.fn.scope)
    cloner.scopes[id(sub_ir.scope)] = self.fn.scope
    direct_bound: set[int] = set()
    for k, (sub_r, call_o) in enumerate(zip(sub_ir.results, s.outs)):
      if (
        isinstance(sub_r, ir.Var)
        and sub_r.uid not in param_uids
        and local_def_counts.get(sub_r.uid, 0) == 1
        and res_uid_counts.get(sub_r.uid, 0) == 1
        and sub_r.type == call_o.type
      ):
        cloner.m[sub_r.uid] = call_o
        direct_bound.add(k)

    inlined = cloner.block(sub_ir.body)
    for k, (sub_r, call_o) in enumerate(zip(sub_ir.results, s.outs)):
      if k not in direct_bound:
        inlined.append(ir.Assign(call_o, cloner.expr(sub_r)))

    # Propagate DirectSSAEmitter provenance metadata from cloned sub_ir nodes to the fresh inlined nodes
    # so direct 5-op SSA lifting resolves loads, stores, and allocs without stride reverse-engineering.
    arr_clone_cache: dict[int, ArrayVal] = {}

    def _clone_arr(arr: ArrayVal) -> ArrayVal:
      hit = arr_clone_cache.get(id(arr))
      if hit is not None:
        return hit
      nbuf = cloner.var(arr.buf) if arr.buf is not None else None
      noff = cloner.expr(arr.offset) if arr.offset is not None else None
      nshp = tuple(cloner.expr(d) for d in arr.shape)
      nstr = tuple(cloner.expr(st) for st in arr.strides) if arr.strides is not None else None
      npar = _clone_arr(arr.view_parent) if arr.view_parent is not None else None
      nspec = arr.view_spec
      if nspec is not None:
        if nspec[0] == "slice":
          nspec = (
            "slice",
            tuple(cloner.expr(e) for e in nspec[1]),
            tuple(cloner.expr(e) for e in nspec[2]),
            tuple(cloner.expr(e) for e in nspec[3]),
          )
        elif nspec[0] == "remap":
          nspec = (
            "remap",
            tuple((j, cloner.expr(b), cloner.expr(st)) for j, b, st in nspec[1]),
          )
        elif nspec[0] == "reshape":
          nspec = (
            "reshape",
            tuple(cloner.expr(d) for d in nspec[1]),
            tuple(cloner.expr(d) for d in nspec[2]),
          )
      res = ArrayVal(
        arr.elt,
        nshp,
        buf=nbuf,
        offset=noff,
        strides=nstr,
        contig=arr.contig,
      )
      res.view_parent = npar
      res.view_spec = nspec
      arr_clone_cache[id(arr)] = res
      return res

    def _mirror_meta(orig_block: list[ir.Stmt], new_block: list[ir.Stmt]) -> None:
      for ost, nst in zip(orig_block, new_block):
        if isinstance(ost, ir.Alloc) and isinstance(nst, ir.Alloc):
          am = self.emitter.alloc_meta.get(ost.var.uid)
          if am is not None:
            elt, shp, is_zero = am
            self.emitter.alloc_meta[nst.var.uid] = (elt, tuple(cloner.expr(d) for d in shp), is_zero)
        elif isinstance(ost, ir.Store) and isinstance(nst, ir.Store):
          sm = self.emitter.store_meta.get(id(ost))
          if sm is not None:
            arr, coords = sm
            self.emitter.record_store(nst, _clone_arr(arr), tuple(cloner.expr(c) for c in coords))
        for oe, ne in zip(ir.stmt_exprs(ost), ir.stmt_exprs(nst)):
          for on, nn in zip(ir.walk_expr(oe), ir.walk_expr(ne)):
            if isinstance(on, ir.Load) and isinstance(nn, ir.Load):
              lm = self.emitter.load_meta.get(id(on))
              if lm is not None:
                arr, coords, is_flat = lm
                self.emitter.record_load(nn, _clone_arr(arr), tuple(cloner.expr(c) for c in coords), flat=is_flat)
        for ob, nb in zip(ir.sub_blocks(ost), ir.sub_blocks(nst)):
          _mirror_meta(ob, nb)

    _mirror_meta(sub_ir.body, inlined)
    for st in ir.walk_stmts(inlined):
      for dv in ir.stmt_defs(st):
        self.def_counts[dv.uid] = self.def_counts.get(dv.uid, 0) + 1
    self._emit_block(inlined, out, bound=bound, allow_legacy=False)

  def _emit_ad_hook_callsub(self, s: ir.CallSub, out: list[ssa.Stmt], *, bound: frozenset[int]) -> None:
    hook = self.ad_hooks.get(s.sub_idx)
    if hook is None:
      out_len = len(out)
      saved_bufs = dict(self.buf_states)
      saved_vars = dict(self.var_to_ssa)
      try:
        self._emit_modular_callsub(s, out, bound=bound)
        return
      except _DirectBailout:
        del out[out_len:]
        self.buf_states = saved_bufs
        self.var_to_ssa = saved_vars
        self._inline_modular_callsub_fallback(s, out, bound=bound)
        return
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
          if kind != "checkpoint" and isinstance(p.type, ScalarType):
            c_val = sub_builder._fresh_ssa(p.name, p.type.strong)
            sub_body.append(ssa.Const(c_val, a_lifted, ir_var=p))
            sub_builder.var_to_ssa[p.uid] = c_val
          else:
            sub_builder.var_to_ssa[p.uid] = a_lifted
        elif isinstance(p.type, ScalarType) and p.type.kind == "f":
          c_val = sub_builder._fresh_ssa(p.name, p.type.strong)
          sub_body.append(ssa.Const(c_val, a_lifted, ir_var=p))
          sub_builder.var_to_ssa[p.uid] = c_val
        elif not (isinstance(a_lifted, ir.Var) and a_lifted.uid == p.uid):
          sub_builder.var_subst[p.uid] = a_lifted

    sub_builder._emit_block(sub_fn.body, sub_body, bound=frozenset(), allow_legacy=(kind != "checkpoint"))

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
        if r.buf.uid in sub_builder.buf_states:
          yields.append(sub_builder.buf_states[r.buf.uid].current_val)
        elif r.buf.uid in sub_builder.defined_ir_bufs:
          inner_shp = tuple(sub_builder._lift_expr(d) for d in r.shape)
          inner_off = sub_builder._lift_expr(r.offset)
          inner_str = tuple(sub_builder._lift_expr(st) for st in r.strides)
          bv_val = sub_builder._fresh_ssa(r.buf.name, TensorType(r.elt, inner_shp))
          sub_body.append(ssa.BridgeFromBuf(bv_val, r.buf, offset=inner_off, strides=inner_str, writable=False))
          yields.append(bv_val)
        else:
          raise _DirectBailout("ad_hook_untracked_result_buf")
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

    def _bind_layout_vars(
      bp_uid: int | None,
      ir_p: ir.Var | ir.ArrayParam | None,
      off_e: ir.Expr,
      shp_es: tuple[ir.Expr, ...],
      str_es: tuple[ir.Expr, ...],
    ) -> None:
      if isinstance(ir_p, ir.ArrayParam):
        if isinstance(ir_p.offset, ir.Var) and ir_p.offset.uid not in vm:
          vm[ir_p.offset.uid] = off_e
        for sd, ad in zip(ir_p.shape, shp_es):
          if isinstance(sd, ir.Var) and sd.uid not in vm:
            vm[sd.uid] = ad
        if ir_p.strides is not None:
          for sd, ad in zip(ir_p.strides, str_es):
            if isinstance(sd, ir.Var) and sd.uid not in vm:
              vm[sd.uid] = ad
      if bp_uid is not None and bp_uid in ad_fn.param_layouts:
        pl_off, pl_strs = ad_fn.param_layouts[bp_uid]
        if isinstance(pl_off, ir.Var) and pl_off.uid not in vm:
          vm[pl_off.uid] = off_e
        for sd, ad in zip(pl_strs, str_es):
          if isinstance(sd, ir.Var) and sd.uid not in vm:
            vm[sd.uid] = ad

    for p_idx, (bp, actual) in enumerate(zip(ad_fn.params, rec.param_actuals)):
      ir_p = ad_fn.ir_params[p_idx] if p_idx < len(ad_fn.ir_params) else None
      if isinstance(bp, ssa.Val) and bp.is_tensor:
        if isinstance(actual, tuple) and len(actual) == 3 and actual[0] == "cap_buf":
          _, bv, _len_v = actual
          bst = self.buf_states.get(bv.uid)
          if bst is None:
            raise _DirectBailout("inline_ad_untracked_cap_buf")
          actual_val = bst.current_val
          if isinstance(bp.ty, TensorType) and isinstance(actual_val.ty, TensorType):
            if bp.ty.ndim != actual_val.ty.ndim:
              raise _DirectBailout("inline_ad_rank_mismatch")
            for bd, od in zip(bp.ty.shape, actual_val.ty.shape):
              if isinstance(bd, ir.Var) and bd.uid not in vm:
                vm[bd.uid] = od
          sm[bp.uid] = actual_val
          _bind_layout_vars(
            bp.uid,
            ir_p,
            ops.ZERO,
            actual_val.ty.shape if isinstance(actual_val.ty, TensorType) else (ops.ONE,),
            bst.strides,
          )
          continue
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
          off_e = self._lift_expr(actual.offset, bound=bound)
          shp_es = tuple(self._lift_expr(d, bound=bound) for d in actual.shape)
          str_es = tuple(self._lift_expr(st, bound=bound) for st in actual.strides)
          _bind_layout_vars(bp.uid, ir_p, off_e, shp_es, str_es)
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
          _bind_layout_vars(bp.uid, ir_p, ops.ZERO, l_shp, _row_major_strides(l_shp))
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

    # Also bind any ir_params shape vars present on ad_fn and merge modular subfunctions
    spliced = clone_ssa_block(ad_fn.body, vm, sm, suffix="_ad")
    if ad_fn.subfunctions:
      sub_offset = len(self.subfunctions)
      for sub in ad_fn.subfunctions:
        if isinstance(sub, ssa.Function) and sub_offset:
          sub_sm: dict[int, ir.Expr] = {}
          sub_body_copy = clone_ssa_block(sub.body, {}, sub_sm)
          for st_sub in walk_ssa_stmts(sub_body_copy):
            if isinstance(st_sub, ssa.CallSub):
              st_sub.sub_idx += sub_offset
          sub_res_copy = [subst_ssa_expr(r, {}, sub_sm) if isinstance(r, ir.Expr) else r for r in sub.results]
          self.subfunctions.append(
            ssa.Function(
              name=sub.name,
              params=list(sub.params),
              body=sub_body_copy,
              results=sub_res_copy,
              loc=sub.loc,
              dim_facts=dict(sub.dim_facts),
              dim_samples=dict(sub.dim_samples),
              order_guards=list(sub.order_guards),
              dim_guards=set(sub.dim_guards),
              subfunctions=list(sub.subfunctions),
              param_layouts=dict(sub.param_layouts),
            )
          )
        else:
          self.subfunctions.append(sub)
      if sub_offset:
        for st_sp in walk_ssa_stmts(spliced):
          if isinstance(st_sp, ssa.CallSub):
            st_sp.sub_idx += sub_offset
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

  def _lift_legacy_expr(self, e: ir.Expr, *, no_subst: frozenset[int]) -> ir.Expr:
    """Substitute read-only scalar SSA values into an expression inside a ``LegacyStmt``."""
    t = type(e)
    if t is ir.Const or t is ir.Null or t is ssa.Val:
      return e
    if t is ir.Var:
      assert isinstance(e, ir.Var)
      if e.uid in no_subst or isinstance(e.type, BufType):
        return e
      if e.uid in self.var_subst:
        sub_e = self.var_subst[e.uid]
        if sub_e is e or (isinstance(sub_e, ir.Var) and sub_e.uid == e.uid):
          return e
        return self._lift_legacy_expr(sub_e, no_subst=no_subst)
      if e.uid in self.var_to_ssa:
        return self.var_to_ssa[e.uid]
      return e
    if t is ir.Load:
      assert isinstance(e, ir.Load)
      idx = self._lift_legacy_expr(e.index, no_subst=no_subst)
      return e if idx is e.index else ir.Load(e.buf, idx)
    if t is ir.Prim:
      assert isinstance(e, ir.Prim)
      args = tuple(self._lift_legacy_expr(a, no_subst=no_subst) for a in e.args)
      return e if all(x is y for x, y in zip(args, e.args)) else ir.Prim(e.op, args, e.type)
    if t is ir.Cast:
      assert isinstance(e, ir.Cast)
      arg = self._lift_legacy_expr(e.arg, no_subst=no_subst)
      return e if arg is e.arg else ir.Cast(arg, e.type)
    if t is ir.RtCall:
      assert isinstance(e, ir.RtCall)
      args = tuple(self._lift_legacy_expr(a, no_subst=no_subst) for a in e.args)
      return e if all(x is y for x, y in zip(args, e.args)) else ir.RtCall(e.name, args, e.type, e.pure)
    if t is TensorGet:
      assert isinstance(e, TensorGet)
      coords = tuple(self._lift_legacy_expr(c, no_subst=no_subst) for c in e.coords)
      return TensorGet(e.tensor, coords)
    return e

  def _lift_legacy_fold(self, f: ir.Fold, no_subst: frozenset[int]) -> ir.Fold:
    def lx(e: ir.Expr) -> ir.Expr:
      return self._lift_legacy_expr(e, no_subst=no_subst)

    cb = no_subst | {f.a.uid, f.b.uid} | {v.uid for c in f.carries for v in (c.a, c.b)}
    new_comb, cb = self._lift_legacy_block(f.combine, cb)
    new_carries = [
      ir.Carry(
        result=c.result,
        value=lx(c.value),
        a=c.a,
        b=c.b,
        combined=self._lift_legacy_expr(c.combined, no_subst=cb),
        init=None if c.init is None else lx(c.init),
      )
      for c in f.carries
    ]
    return ir.Fold(
      result=f.result,
      value=lx(f.value),
      a=f.a,
      b=f.b,
      combine=new_comb,
      combined=self._lift_legacy_expr(f.combined, no_subst=cb),
      init=None if f.init is None else lx(f.init),
      op=f.op,
      empty=f.empty,
      carries=new_carries,
    )

  def _lift_legacy_block(self, stmts: list[ir.Stmt], no_subst: frozenset[int]) -> tuple[list[ir.Stmt], frozenset[int]]:
    out: list[ir.Stmt] = []
    cur = no_subst
    for st in stmts:
      new_st, cur = self._lift_legacy_stmt_tree(st, cur)
      out.append(new_st)
    return out, cur

  def _lift_legacy_stmt_tree(self, s: ir.Stmt, no_subst: frozenset[int]) -> tuple[ir.Stmt, frozenset[int]]:
    def lx(e: ir.Expr) -> ir.Expr:
      return self._lift_legacy_expr(e, no_subst=no_subst)

    if isinstance(s, ir.Assign):
      return ir.Assign(s.var, lx(s.value)), no_subst | {s.var.uid}
    if isinstance(s, ir.Alloc):
      return ir.Alloc(s.var, lx(s.count), s.zero, s.stack), no_subst | {s.var.uid}
    if isinstance(s, ir.Store):
      af = None if s.atomic_fold is None else self._lift_legacy_fold(s.atomic_fold, no_subst)
      return ir.Store(s.buf, lx(s.index), lx(s.value), s.atomic, atomic_fold=af), no_subst
    if isinstance(s, ir.Check):
      return ir.Check(lx(s.cond), s.err, tuple(lx(a) for a in s.args)), no_subst
    if isinstance(s, ir.If):
      tb, tb_ns = self._lift_legacy_block(s.then, no_subst)
      eb, eb_ns = self._lift_legacy_block(s.orelse, no_subst)
      return ir.If(lx(s.cond), tb, eb), tb_ns | eb_ns
    if isinstance(s, ir.ForRange):
      bb, bb_ns = self._lift_legacy_block(s.body, no_subst | {s.var.uid})
      return ir.ForRange(s.var, lx(s.start), lx(s.stop), lx(s.step), bb, s.scope, s.simd, s.reduction), bb_ns
    if isinstance(s, ir.While):
      bb, bb_ns = self._lift_legacy_block(s.body, no_subst)
      return ir.While(bb, s.scope), bb_ns
    if isinstance(s, ir.ParLoop):
      pb = no_subst | {s.chunk.uid, s.start.uid, s.stop.uid}
      bb, _ = self._lift_legacy_block(s.body, pb)
      return ir.ParLoop(lx(s.total), lx(s.nchunks), s.chunk, s.start, s.stop, bb, s.scope), no_subst
    if isinstance(s, ir.IndexMap):
      mb = no_subst | {v.uid for v in s.index}
      bb, _ = self._lift_legacy_block(s.body, mb)
      return (
        ir.IndexMap(
          tuple(lx(d) for d in s.shape),
          s.index,
          bb,
          s.scope,
          s.ordered,
          s.parallel,
          s.loc,
          warp_reduce=s.warp_reduce,
          schedule=s.schedule,
          column_reduce=s.column_reduce,
          schedule_hint=s.schedule_hint,
        ),
        no_subst,
      )
    if isinstance(s, ir.IndexReduce):
      rb = no_subst | {v.uid for v in s.index}
      new_pre, rb = self._lift_legacy_block(s.pre, rb)
      new_where = None if s.where is None else self._lift_legacy_expr(s.where, no_subst=rb)
      new_body, rb = self._lift_legacy_block(s.body, rb)
      new_folds = [self._lift_legacy_fold(f, rb) for f in s.folds]
      out_defs = {f.result.uid for f in s.folds} | {c.result.uid for f in s.folds for c in f.carries}
      return (
        ir.IndexReduce(
          tuple(lx(d) for d in s.shape),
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
          schedule_hint=s.schedule_hint,
        ),
        no_subst | out_defs,
      )
    if isinstance(s, ir.IndexScan):
      sb = no_subst | {s.index.uid}
      new_body, sb = self._lift_legacy_block(s.body, sb)
      new_fold = self._lift_legacy_fold(s.fold, sb)
      eb = sb | {s.fold.result.uid, *(c.result.uid for c in s.fold.carries)}
      new_emit, _ = self._lift_legacy_block(s.emit, eb)
      return (
        ir.IndexScan(lx(s.n), s.index, new_body, new_fold, new_emit, s.scope, s.parallel, s.loc, schedule=s.schedule),
        no_subst,
      )
    if isinstance(s, ir.IndexFilter):
      fb = no_subst | {s.index.uid}
      new_body, fb = self._lift_legacy_block(s.body, fb)
      new_keep = self._lift_legacy_expr(s.keep, no_subst=fb)
      return (
        ir.IndexFilter(
          lx(s.n), s.index, new_body, new_keep, s.out, s.count, s.scope, s.parallel, s.loc, schedule=s.schedule
        ),
        no_subst | {s.out.uid, s.count.uid},
      )
    if isinstance(s, ir.IndexExpand):
      cb = no_subst | {s.index.uid}
      new_cbody, cb = self._lift_legacy_block(s.count_body, cb)
      new_count = self._lift_legacy_expr(s.count, no_subst=cb)
      eb = no_subst | {s.index.uid, s.emit_index.uid}
      new_ebody, eb = self._lift_legacy_block(s.emit_body, eb)
      new_vals = [(b, self._lift_legacy_expr(val, no_subst=eb)) for b, val in s.values]
      out_defs = {s.offsets.uid, s.total.uid, *(b.uid for b, _ in s.values)}
      return (
        ir.IndexExpand(
          lx(s.n),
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
        no_subst | out_defs,
      )
    if isinstance(s, ir.IndexScatter):
      scb = no_subst | {v.uid for v in s.index}
      new_body, scb = self._lift_legacy_block(s.body, scb)
      new_target = self._lift_legacy_expr(s.target, no_subst=scb)
      new_where = None if s.where is None else self._lift_legacy_expr(s.where, no_subst=scb)
      new_updates = [
        ir.ScatterUpdate(
          u.buf,
          self._lift_legacy_expr(u.value, no_subst=scb),
          u.op,
          None if u.fold is None else self._lift_legacy_fold(u.fold, scb),
          u.associative,
          u.commutative,
        )
        for u in s.updates
      ]
      return (
        ir.IndexScatter(
          tuple(lx(d) for d in s.shape),
          s.index,
          new_body,
          lx(s.dest_size),
          new_target,
          new_updates,
          s.scope,
          s.parallel,
          s.loc,
          new_where,
          schedule=s.schedule,
          schedule_hint=s.schedule_hint,
        ),
        no_subst,
      )
    if isinstance(s, ir.IndexWavefront):
      wb = no_subst | {v.uid for v in s.coords} | {v.uid for pg in s.predecessors for v in pg}
      new_body, wb = self._lift_legacy_block(s.body, wb)
      new_next = tuple(self._lift_legacy_expr(nv, no_subst=wb) for nv in s.next_vals)
      out_defs = {v.uid for v in s.results}
      if s.track_max:
        for mv in (s.max_val, s.best_i, s.best_j):
          if mv is not None:
            out_defs.add(mv.uid)
      return (
        ir.IndexWavefront(
          tuple(lx(d) for d in s.shape),
          s.coords,
          s.offsets,
          s.predecessors,
          tuple(tuple(lx(e) for e in g) for g in s.boundaries),
          tuple(lx(e) for e in s.initial),
          new_body,
          new_next,
          s.results,
          s.scope,
          band=None if s.band is None else lx(s.band),
          normal=s.normal,
          legacy_edges=s.legacy_edges,
          track_max=s.track_max,
          max_val=s.max_val,
          best_i=s.best_i,
          best_j=s.best_j,
          loc=s.loc,
        ),
        no_subst | out_defs,
      )
    if isinstance(s, ir.CallSub):
      out_defs = {v.uid for v in s.outs}
      return ir.CallSub(s.sub_idx, tuple(lx(a) for a in s.args), s.outs, s.slot_base), no_subst | out_defs
    return s, no_subst

  def _emit_legacy_stmt(
    self,
    s: ir.Stmt,
    out: list[ssa.Stmt],
    *,
    bound: frozenset[int],
    after_stmts: list[ir.Stmt],
  ) -> None:
    """Emit a single irreducible imperative statement as ``BridgeToBuf`` + ``ssa.LegacyStmt`` + ``BridgeFromBuf``."""
    # 1. Collect inner-bound vars, referenced buffers, mutated buffers, and mutated scalars
    inner_bound: set[int] = set(bound)
    ref_bufs: list[ir.Var] = []
    seen_rb: set[int] = set()
    mut_bufs: list[ir.Var] = []
    seen_mb: set[int] = set()
    reassigned_bufs: set[int] = set()
    mut_scalars: list[ir.Var] = []
    seen_ms: set[int] = set()

    def _add_rb(v: ir.Var) -> None:
      if isinstance(v.type, BufType) and v.uid not in seen_rb:
        seen_rb.add(v.uid)
        ref_bufs.append(v)

    def _add_mb(v: ir.Var, reassigned: bool = False) -> None:
      if isinstance(v.type, BufType):
        _add_rb(v)
        if v.uid not in seen_mb:
          seen_mb.add(v.uid)
          mut_bufs.append(v)
        if reassigned:
          reassigned_bufs.add(v.uid)

    def _add_ms(v: ir.Var) -> None:
      if not isinstance(v.type, BufType) and v.uid not in inner_bound and v.uid not in seen_ms:
        seen_ms.add(v.uid)
        mut_scalars.append(v)

    for sub in ir.walk_stmts([s]):
      if isinstance(sub, ir.ForRange):
        inner_bound.add(sub.var.uid)
      elif isinstance(sub, ir.IndexMap):
        inner_bound.update(v.uid for v in sub.index)
      elif isinstance(sub, ir.IndexReduce):
        inner_bound.update(v.uid for v in sub.index)
        for f in sub.folds:
          inner_bound.update((f.a.uid, f.b.uid))
          for c in f.carries:
            inner_bound.update((c.a.uid, c.b.uid))
      elif isinstance(sub, ir.IndexScan):
        inner_bound.add(sub.index.uid)
        inner_bound.update((sub.fold.a.uid, sub.fold.b.uid))
        for c in sub.fold.carries:
          inner_bound.update((c.a.uid, c.b.uid))
      elif isinstance(sub, ir.IndexFilter):
        inner_bound.add(sub.index.uid)
      elif isinstance(sub, ir.IndexExpand):
        inner_bound.update((sub.index.uid, sub.emit_index.uid))
      elif isinstance(sub, ir.IndexScatter):
        inner_bound.update(v.uid for v in sub.index)
        for u in sub.updates:
          if u.fold is not None:
            inner_bound.update((u.fold.a.uid, u.fold.b.uid))
            for c in u.fold.carries:
              inner_bound.update((c.a.uid, c.b.uid))
      elif isinstance(sub, ir.IndexWavefront):
        inner_bound.update(v.uid for v in sub.coords)
        for pg in sub.predecessors:
          inner_bound.update(v.uid for v in pg)
      elif isinstance(sub, ir.ParLoop):
        inner_bound.update((sub.chunk.uid, sub.start.uid, sub.stop.uid))
      elif isinstance(sub, ir.IndexTile):
        inner_bound.update(v.uid for v in (*sub.origin, *sub.extent))
        for stg in sub.stages:
          inner_bound.update(v.uid for v in stg.index)

      for ex in ir.stmt_exprs(sub):
        for n in ir.walk_expr(ex):
          if isinstance(n, ir.Load):
            _add_rb(n.buf)
          elif isinstance(n, ir.Var) and isinstance(n.type, BufType):
            _add_rb(n)
          elif isinstance(n, ir.RtCall) and not n.pure:
            for a in n.args:
              if isinstance(a, ir.Var) and isinstance(a.type, BufType):
                _add_mb(a, reassigned=False)

      if isinstance(sub, ir.Store):
        _add_mb(sub.buf, reassigned=False)
      elif isinstance(sub, ir.IndexScatter):
        for u in sub.updates:
          _add_mb(u.buf, reassigned=False)
      elif isinstance(sub, ir.Alloc):
        _add_mb(sub.var, reassigned=True)
      elif isinstance(sub, ir.Assign):
        if isinstance(sub.var.type, BufType):
          _add_mb(sub.var, reassigned=True)
        else:
          _add_ms(sub.var)
      elif isinstance(sub, ir.Release):
        _add_rb(sub.var)
      elif isinstance(sub, ir.Incref) and isinstance(sub.buf, ir.Var):
        _add_rb(sub.buf)
      elif isinstance(sub, ir.IndexFilter):
        _add_mb(sub.out, reassigned=True)
        _add_ms(sub.count)
      elif isinstance(sub, ir.IndexExpand):
        _add_mb(sub.offsets, reassigned=True)
        for bv, _ in sub.values:
          _add_mb(bv, reassigned=True)
        _add_ms(sub.total)
      elif isinstance(sub, ir.IndexReduce):
        for f in sub.folds:
          _add_ms(f.result)
          for c in f.carries:
            _add_ms(c.result)
      elif isinstance(sub, ir.IndexWavefront):
        for rv in sub.results:
          _add_ms(rv)
        if sub.track_max:
          for mv in (sub.max_val, sub.best_i, sub.best_j):
            if mv is not None:
              _add_ms(mv)
      elif isinstance(sub, ir.CallSub):
        for ov in sub.outs:
          if isinstance(ov.type, BufType):
            _add_mb(ov, reassigned=True)
          else:
            _add_ms(ov)

    # 2. Compute scalars that are actually visible/live after `s`
    def _top_visible_scalar_defs(st: ir.Stmt) -> list[ir.Var]:
      if isinstance(st, ir.Assign):
        return [] if isinstance(st.var.type, BufType) else [st.var]
      if isinstance(st, ir.IndexReduce):
        out_v = [f.result for f in st.folds]
        out_v.extend(c.result for f in st.folds for c in f.carries)
        return out_v
      if isinstance(st, ir.IndexFilter):
        return [st.count]
      if isinstance(st, ir.IndexExpand):
        return [st.total]
      if isinstance(st, ir.IndexWavefront):
        out_v = list(st.results)
        if st.track_max:
          for mv in (st.max_val, st.best_i, st.best_j):
            if mv is not None:
              out_v.append(mv)
        return out_v
      if isinstance(st, ir.CallSub):
        return [v for v in st.outs if not isinstance(v.type, BufType)]
      if isinstance(st, (ir.If, ir.ForRange, ir.While)):
        res: list[ir.Var] = []
        seen_t: set[int] = set()
        blocks = [st.then, st.orelse] if isinstance(st, ir.If) else [st.body]
        for blk in blocks:
          for sub_s in blk:
            for dv in _top_visible_scalar_defs(sub_s):
              if dv.uid not in seen_t and dv.uid not in inner_bound:
                seen_t.add(dv.uid)
                res.append(dv)
        return res
      return []

    after_var_uids: set[int] = set()
    for ast in after_stmts:
      for sub_a in ir.walk_stmts([ast]):
        for ex in ir.stmt_exprs(sub_a):
          for n in ir.walk_expr(ex):
            if isinstance(n, ir.Var):
              after_var_uids.add(n.uid)
    for r in self.fn.results:
      if isinstance(r, ir.ArrayResult):
        for ex in (r.buf, r.offset, *r.shape, *r.strides):
          for n in ir.walk_expr(ex):
            if isinstance(n, ir.Var):
              after_var_uids.add(n.uid)
      elif isinstance(r, ir.Expr):
        for n in ir.walk_expr(r):
          if isinstance(n, ir.Var):
            after_var_uids.add(n.uid)

    pre_defined_scalars = set(self.var_to_ssa) | set(self.var_subst) | self.defined_ir_scalars

    # 3. Pre-sync referenced buffers (and any legacy-aliased buffers) and mutated live-in scalars
    sync_all_alias = self._has_aliasing_writable_params and any(bv.uid in self._non_disjoint_params for bv in ref_bufs)
    if sync_all_alias:
      for uid in self._non_disjoint_params:
        self._sync_buf(uid, out)
    # Record any buffer-to-buffer assignments inside `s` into `legacy_buf_aliases`
    for sub_a in ir.walk_stmts([s]):
      if isinstance(sub_a, ir.Assign) and isinstance(sub_a.var.type, BufType) and isinstance(sub_a.value, ir.Var):
        src_u = sub_a.value.uid
        dst_u = sub_a.var.uid
        if src_u != dst_u:
          src_set = {src_u} | self.legacy_buf_aliases.get(src_u, set())
          if src_u in self.buf_states:
            src_set |= set(self.buf_states[src_u].origins)
          src_set.discard(dst_u)
          self.legacy_buf_aliases.setdefault(dst_u, set()).update(src_set)
    for bv in ref_bufs:
      for a_uid in self.legacy_buf_aliases.get(bv.uid, ()):
        if a_uid in self.buf_states:
          self._sync_buf(a_uid, out)
      if bv.uid in self.skipped_gc_inits and bv.uid not in self.defined_ir_bufs:
        init_asgn, needs_incref = self.skipped_gc_inits.pop(bv.uid)
        if isinstance(init_asgn.value, ir.Var) and init_asgn.value.uid in self.buf_states:
          self._sync_buf(init_asgn.value.uid, out)
        if needs_incref and isinstance(init_asgn.value, ir.Var):
          out.append(ssa.LegacyStmt(ir.Incref(init_asgn.value)))
          self.legacy_stmt_counts["Incref"] = self.legacy_stmt_counts.get("Incref", 0) + 1
        out.append(ssa.LegacyStmt(init_asgn))
        self.legacy_stmt_counts["Assign"] = self.legacy_stmt_counts.get("Assign", 0) + 1
        self.defined_ir_bufs.add(bv.uid)
        self.legacy_bufs.add(bv.uid)
      elif bv.uid in self.buf_states:
        self._sync_buf(bv.uid, out)

    mut_scalar_uids = frozenset(v.uid for v in mut_scalars)
    for v in mut_scalars:
      if v.uid in self.var_to_ssa or v.uid in self.var_subst:
        cur_e = (
          self.var_to_ssa[v.uid]
          if v.uid in self.var_to_ssa
          else self._lift_legacy_expr(self.var_subst[v.uid], no_subst=mut_scalar_uids | bound)
        )
        already_synced = (
          v.uid in self.defined_ir_scalars
          and isinstance(cur_e, ssa.Val)
          and self.synced_scalar_vals.get(v.uid) is cur_e
        )
        if not already_synced:
          out.append(ssa.LegacyStmt(ir.Assign(v, cur_e)))
          self.legacy_stmt_counts["Assign"] = self.legacy_stmt_counts.get("Assign", 0) + 1
          self.defined_ir_scalars.add(v.uid)
          if isinstance(cur_e, ssa.Val):
            self.synced_scalar_vals[v.uid] = cur_e

    # 4. Rewrite read-only scalar SSA references inside `s` and emit LegacyStmt
    rewritten, _ = self._lift_legacy_stmt_tree(s, mut_scalar_uids | bound)
    out.append(ssa.LegacyStmt(rewritten))
    sname = type(rewritten).__name__
    self.legacy_stmt_counts[sname] = self.legacy_stmt_counts.get(sname, 0) + 1

    # 5. Post-sync mutated/defined scalars and buffers
    vis_post_scalars = _top_visible_scalar_defs(s)
    for v in vis_post_scalars:
      if v.uid in pre_defined_scalars or v.uid in after_var_uids:
        self.defined_ir_scalars.add(v.uid)
        self.var_by_uid[v.uid] = v
        self.var_subst.pop(v.uid, None)
        sv = self._fresh_ssa(v.name, v.type)
        out.append(ssa.Const(sv, v))
        self.var_to_ssa[v.uid] = sv
        self.synced_scalar_vals[v.uid] = sv

    mut_alias_param = False
    rebridge_aliases: set[int] = set()
    for bv in mut_bufs:
      self.defined_ir_bufs.add(bv.uid)
      self.legacy_bufs.add(bv.uid)
      if bv.uid in reassigned_bufs:
        self.buf_states.pop(bv.uid, None)
        self.synced_buf_vals.pop(bv.uid, None)
      else:
        for a_uid in self.legacy_buf_aliases.get(bv.uid, ()):
          if a_uid in self.buf_states and a_uid not in seen_mb:
            rebridge_aliases.add(a_uid)
        if bv.uid in self.buf_states:
          self._rebridge_buf(bv.uid, out)
          if self._has_aliasing_writable_params and bv.uid in self._non_disjoint_params:
            mut_alias_param = True
    for a_uid in rebridge_aliases:
      self._rebridge_buf(a_uid, out)
    if mut_alias_param:
      for uid in self._non_disjoint_params:
        if uid not in seen_mb and uid not in rebridge_aliases and uid in self.buf_states:
          self._rebridge_buf(uid, out)

  def _emit_block(
    self,
    block: list[ir.Stmt],
    out: list[ssa.Stmt],
    *,
    bound: frozenset[int],
    allow_legacy: bool = False,
  ) -> None:
    i = 0
    n = len(block)
    while i < n:
      s = block[i]
      if (sp := self._stmt_pos.get(id(s))) is not None:
        self._cur_stmt_pos = sp
      if allow_legacy:
        if isinstance(s, (ir.Comment, ir.ReleaseScope, ir.Release, ir.Incref)) and id(s) not in self.emitter.inline_ad:
          try:
            i = self._emit_one_stmt(block, i, out, bound=bound)
          except _DirectBailout:
            self._emit_legacy_stmt(s, out, bound=bound, after_stmts=block[i + 1 :])
            i += 1
          continue
        snap_stmt = self._snapshot()
        out_mark = len(out)
        try:
          i = self._emit_one_stmt(block, i, out, bound=bound)
        except _DirectBailout:
          del out[out_mark:]
          self._restore(snap_stmt)
          self._emit_legacy_stmt(s, out, bound=bound, after_stmts=block[i + 1 :])
          i += 1
      else:
        i = self._emit_one_stmt(block, i, out, bound=bound)

  def _emit_one_stmt(self, block: list[ir.Stmt], i: int, out: list[ssa.Stmt], *, bound: frozenset[int]) -> int:
    n = len(block)
    s = block[i]

    # 0. Pre-built inlined AD SSA fragment from frontend_ad._inline_ad_fn
    if (ad_rec := self.emitter.inline_ad.get(id(s))) is not None and ad_rec.start_stmt is s:
      self._emit_inline_ad(ad_rec, out, bound=bound)
      return i + ad_rec.n_stmts

    # 1. No-op / GC bookkeeping statements
    if isinstance(s, ir.Comment):
      return i + 1
    if isinstance(s, ir.ReleaseScope):
      return i + 1
    if isinstance(s, ir.Release):
      if s.var.uid in self.gc_keep_bufs or s.var.uid in self.buf_states or s.var.uid in self.defined_ir_bufs:
        return i + 1
      raise _DirectBailout("untracked_release")
    if isinstance(s, ir.Incref):
      if isinstance(s.buf, ir.Var) and (
        s.buf.uid in self.buf_states or s.buf.uid in self.gc_keep_bufs or s.buf.uid in self.defined_ir_bufs
      ):
        return i + 1
      raise _DirectBailout("untracked_incref")

    # 2. Alloc + Map or Alloc + Scan fusion
    if isinstance(s, ir.Alloc):
      next_i = self._try_emit_alloc_map(block, i, out, bound=bound)
      if next_i is not None:
        return next_i
      next_i = self._try_emit_alloc_scan(block, i, out, bound=bound)
      if next_i is not None:
        return next_i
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
      self.defined_ir_bufs.add(s.var.uid)
      self.synced_buf_vals[s.var.uid] = tv
      return i + 1

    # 3. Standalone IndexMap (whole overwrite, SetSlice, or ordered assign Scatter)
    if isinstance(s, ir.IndexMap):
      self._emit_standalone_map(s, out, bound=bound)
      return i + 1

    # 4. IndexReduce -> ssa.Reduce
    if isinstance(s, ir.IndexReduce):
      self._emit_reduce(s, out, bound=bound)
      return i + 1

    # 5. IndexWavefront -> N-D ssa.Recur
    if isinstance(s, ir.IndexWavefront):
      self._emit_wavefront(s, out, bound=bound)
      return i + 1

    # 6. IndexFilter -> ssa.Expand(is_filter=True)
    if isinstance(s, ir.IndexFilter):
      self._emit_filter(s, out, bound=bound)
      return i + 1

    # 7. IndexExpand -> ssa.Expand(is_filter=False)
    if isinstance(s, ir.IndexExpand):
      self._emit_expand(s, out, bound=bound)
      return i + 1

    # 8. IndexScatter -> ssa.Scatter
    if isinstance(s, ir.IndexScatter):
      self._emit_scatter(s, out, bound=bound)
      return i + 1

    # 9. Pointwise Store -> ssa.SetItem
    if isinstance(s, ir.Store):
      _, bstate, root_coords = self._resolve_store(s)
      self._check_aliased_mutation(bstate.buf_var.uid)
      l_coords = tuple(self._lift_expr(c, bound=bound) for c in root_coords)
      l_val = self._lift_expr(s.value, bound=bound)
      new_val = self._fresh_ssa(bstate.buf_var.name, bstate.current_val.ty)
      out.append(SetItem(new_val, bstate.current_val, l_coords, l_val))
      self._mut_buf(bstate.buf_var.uid).current_val = new_val
      self._sync_aliasing_params(bstate.buf_var.uid, out)
      return i + 1

    # 10. Check -> ssa.Check
    if isinstance(s, ir.Check):
      cond = self._lift_expr(s.cond, bound=bound)
      args = tuple(self._lift_expr(a, bound=bound) for a in s.args)
      self._record_check_dim_eqs(cond)
      out.append(ssa.Check(cond, s.err, args))
      return i + 1

    # 11. Structured Control Flow (If / ForRange / While)
    if self.lift_control_flow:
      if isinstance(s, ir.If):
        self._emit_if(s, out, bound=bound)
        return i + 1
      if isinstance(s, ir.ForRange):
        self._emit_for_range(s, out, bound=bound)
        return i + 1
      if isinstance(s, ir.While):
        self._emit_while(s, out, bound=bound)
        return i + 1

    # 12. Assign: StopGrad hooks, GC keep slots, buffer alias targets, pure scalar Const
    if isinstance(s, ir.Assign):
      if isinstance(s.value, ir.RtCall) and s.value.name == "__pk_stop_grad" and len(s.value.args) == 1:
        arg = self._lift_expr(s.value.args[0], bound=bound)
        sv = self._fresh_ssa(s.var.name, s.var.type.strong)
        self.var_to_ssa[s.var.uid] = sv
        self.var_by_uid[s.var.uid] = s.var
        out.append(ssa.StopGrad(sv, arg))
        return i + 1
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
        return i + 1
      if isinstance(s.var.type, BufType) and s.var.uid in self.gc_keep_bufs:
        needs_incref = isinstance(s.value, ir.Var) and any(
          isinstance(block[k], ir.Incref) and isinstance(block[k].buf, ir.Var) and block[k].buf.uid == s.value.uid
          for k in range(max(0, i - 2), i)
        )
        self.skipped_gc_inits[s.var.uid] = (s, needs_incref)
        return i + 1
      if (ta := self.emitter.target_assign_meta.get(id(s))) is not None:
        target_arr, src_arr = ta
        if src_arr.view_parent is not None:
          if s.var.uid in self._mutated_buf_uids:
            raise _DirectBailout("mutated_view_target_assign")
          if target_arr.rank == 0:
            raise _DirectBailout("zero_rank_view_target_assign")
          l_shape = tuple(self._lift_expr(d, bound=bound) for d in src_arr.shape)
          m_idxs = tuple(ir.Var(f"mv_{k}", Int64) for k in range(len(l_shape)))
          root_arr, root_coords = _resolve_array_coords(src_arr, m_idxs, flat=False)
          if root_arr.buf is None or root_arr.buf.uid not in self.buf_states:
            raise _DirectBailout("target_assign_untracked_view_root")
          root_st = self.buf_states[root_arr.buf.uid]
          self._aliased_origins.update(root_st.origins)
          root_val = root_st.current_val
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
            mb = self._mut_buf(s.var.uid)
            mb.current_val = mat_v
            mb.origins = root_st.origins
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
              origins=root_st.origins,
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
            return i + 1 + n_desc
          return i + 1
        if isinstance(s.value, ir.Var) and s.value.uid in self.materialized_bufs and s.value.uid in self.buf_states:
          src_st = self.buf_states[s.value.uid]
          self._aliased_origins.update(src_st.origins)
          existing = self.buf_states.get(s.var.uid)
          if existing is not None:
            mb = self._mut_buf(s.var.uid)
            mb.current_val = src_st.current_val
            mb.origins = src_st.origins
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
              origins=src_st.origins,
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
            return i + 1 + n_desc
          return i + 1
      if isinstance(s.value, ir.Var) and s.value.uid == s.var.uid:
        return i + 1
      if isinstance(s.var.type, BufType) and isinstance(s.value, ir.Null):
        self.skipped_gc_inits[s.var.uid] = (s, False)
        return i + 1
      if isinstance(s.var.type, BufType) and isinstance(s.value, ir.Var) and s.value.uid in self.buf_states:
        src_st = self.buf_states[s.value.uid]
        self._aliased_origins.update(src_st.origins)
        existing = self.buf_states.get(s.var.uid)
        if existing is not None:
          mb = self._mut_buf(s.var.uid)
          mb.current_val = src_st.current_val
          mb.origins = src_st.origins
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
            origins=src_st.origins,
          )
        return i + 1
      if isinstance(s.var.type, BufType):
        raise _DirectBailout("untracked_buf_assign")
      if s.var.uid in self.pure_int_aliases:
        self.var_subst[s.var.uid] = self._lift_expr(s.value, bound=bound)
        return i + 1
      if _expr_has_impure_rtcall(s.value):
        raise _DirectBailout(f"impure_assign:{getattr(s.value, 'name', type(s.value).__name__)}")
      val = self._lift_expr(s.value, bound=bound)
      self._emit_const(s.var, val, out)
      return i + 1

    # 13. CallSub -> Checkpoint / CustomAD hooks
    if isinstance(s, ir.CallSub):
      self._emit_ad_hook_callsub(s, out, bound=bound)
      return i + 1

    raise _DirectBailout(f"unsupported_stmt:{type(s).__name__}")

  def run(self) -> ssa.Function:
    body: list[ssa.Stmt] = []
    params: list[ssa.Val | ir.Var | ir.ArrayParam] = []

    # Pre-scan top-level pure scalar assigns to resolve any entry-block stride vars (e.g. permuted "P" layouts)
    entry_defs: dict[int, ir.Expr] = {}
    for st in self.fn.body:
      if isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType):
        if st.var.uid not in entry_defs and self.def_counts.get(st.var.uid, 0) == 1:
          entry_defs[st.var.uid] = st.value
      elif not isinstance(st, (ir.Comment, ir.Check)):
        break

    def _resolve_param_stride(e: ir.Expr) -> ir.Expr:
      if isinstance(e, ir.Var) and e.uid in entry_defs:
        return _resolve_param_stride(entry_defs[e.uid])
      if isinstance(e, ir.Prim):
        return ir.Prim(e.op, tuple(_resolve_param_stride(a) for a in e.args), e.type)
      if isinstance(e, ir.Cast):
        return ir.Cast(_resolve_param_stride(e.arg), e.type)
      return e

    param_true_strides: dict[int, tuple[ir.Expr, ...]] = {}
    for p in self.fn.params:
      params.append(p)
      if isinstance(p, ir.ArrayParam):
        arr_m = self.emitter.array_meta.get(p.buf.uid)
        if p.strides is None and arr_m is not None and not arr_m.contig and len(arr_m.strides) == len(p.shape):
          strides = tuple(_resolve_param_stride(se) for se in arr_m.strides)
        else:
          strides = _param_strides(p)
        param_true_strides[p.buf.uid] = strides
        self._param_true_strides[p.buf.uid] = strides
        ty = TensorType(p.buf.type.elt, p.shape)
        val = self._fresh_ssa(p.buf.name, ty)
        self.param_tensors[p.buf.uid] = val
        self.val_to_ir_var[val.uid] = p.buf
        if p.strides is not None or (arr_m is not None and not arr_m.contig):
          self.param_layouts[val.uid] = (p.offset, strides)
        if arr_m is not None:
          arr_m.ssa_val = val
        body.append(ssa.BridgeFromBuf(val, p.buf, offset=p.offset, strides=strides, writable=p.writes))
        is_unit = (p.strides is None and (arr_m is None or arr_m.contig)) and _is_const_int(p.offset, 0)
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
        self.defined_ir_bufs.add(p.buf.uid)
        self.synced_buf_vals[p.buf.uid] = val
        for v_p in (p.offset, *p.shape, *(p.strides or ())):
          if isinstance(v_p, ir.Var):
            self.defined_ir_scalars.add(v_p.uid)
      elif isinstance(p, ir.Var):
        if isinstance(p.type, BufType):
          self.defined_ir_bufs.add(p.uid)
        else:
          self.defined_ir_scalars.add(p.uid)

    # In AD mode (where early-return / break / continue loops lift to pure SSA without
    # LegacyStmt), pre-seed scalar variables defined only conditionally inside control flow
    # (e.g. early-return slots assigned inside for/while/if) and read outside so loop carries
    # and ssa.If Phis keep them strictly in SSA scope.
    if self.for_ad:
      for v_seed in _find_cond_escaping_scalars(self.fn, self.defined_ir_scalars, self.pure_int_aliases):
        if isinstance(v_seed.type, ScalarType):
          z_val = (
            ir.Const(False, v_seed.type)
            if v_seed.type.kind == "b"
            else ir.Const(0.0, v_seed.type)
            if v_seed.type.kind == "f"
            else ir.Const(0, v_seed.type)
          )
          sv = self._fresh_ssa(f"{v_seed.name}_init", v_seed.type)
          body.append(ssa.Const(sv, z_val))
          self.var_to_ssa[v_seed.uid] = sv
          self.var_by_uid[v_seed.uid] = v_seed

    self._emit_block(self.fn.body, body, bound=frozenset(), allow_legacy=True)

    # Flush mutated writable ArrayParams back to caller buffers
    for p in self.fn.params:
      if isinstance(p, ir.ArrayParam) and p.writes:
        st = self.buf_states.get(p.buf.uid)
        if st is not None and st.current_val is not self.param_tensors[p.buf.uid]:
          if self.synced_buf_vals.get(p.buf.uid) is not st.current_val:
            body.append(ssa.BridgeToBuf(st.current_val, p.buf, offset=p.offset, strides=param_true_strides[p.buf.uid]))

    # Build SSA results
    results: list[ssa.Val | ir.Expr | ir.ArrayResult] = []
    for r in self.fn.results:
      if isinstance(r, ir.ArrayResult):
        l_off = self._lift_expr(r.offset)
        l_shp = tuple(self._lift_expr(d) for d in r.shape)
        l_str = tuple(self._lift_expr(se) for se in r.strides)
        if isinstance(r.buf, ir.Var) and r.buf.uid in self.buf_states:
          buf_res: ir.Expr = self.buf_states[r.buf.uid].current_val
        elif isinstance(r.buf, ir.Var) and r.buf.uid in self.defined_ir_bufs:
          buf_res = r.buf
        else:
          raise _DirectBailout("untracked_array_result")
        results.append(
          ir.ArrayResult(
            buf=buf_res,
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
      subfunctions=list(self.subfunctions),
      val_to_ir_var=self.val_to_ir_var,
      legacy_bufs=set(self.legacy_bufs),
      orig_owned_bufs=frozenset(v.uid for v in self.fn.scope.owned),
      param_layouts=self.param_layouts,
    )
    _prune_dead_pure_consts(ssa_fn)
    _compact_unused_ssa_subfunctions(ssa_fn)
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
      "legacy_stmts": dict(self.legacy_stmt_counts),
      "bridge_from_buf": bridge_from,
      "bridge_to_buf": bridge_to,
    }
    return ssa_fn


_PURE_NONTRAPPING_OPS = frozenset(
  {
    "add",
    "sub",
    "mul",
    "neg",
    "abs",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "and",
    "or",
    "not",
    "min",
    "max",
    "select",
  }
)


def _is_nontrapping_pure_scalar_expr(e: ir.Expr) -> bool:
  """Return True if ``e`` is a pure scalar expression that cannot trap or access memory."""
  t = type(e)
  if t is ir.Const or t is ir.Var or t is ssa.Val:
    return True
  if t is ir.Cast:
    assert isinstance(e, ir.Cast)
    return _is_nontrapping_pure_scalar_expr(e.arg)
  if t is ir.Prim:
    assert isinstance(e, ir.Prim)
    return e.op in _PURE_NONTRAPPING_OPS and all(_is_nontrapping_pure_scalar_expr(a) for a in e.args)
  return False


def _prune_dead_pure_consts(ssa_fn: ssa.Function) -> None:
  """Remove dead pure scalar ``ssa.Const`` statements (such as unused buffer strides/counts)."""

  def _collect_used() -> tuple[set[int], set[int]]:
    used_ssa: set[int] = set()
    used_ir: set[int] = set()

    def _add_expr(e: ir.Expr | None) -> None:
      if e is None:
        return
      for node in walk_ssa_expr(e):
        if isinstance(node, ssa.Val):
          used_ssa.add(node.uid)
        elif isinstance(node, ir.Var):
          used_ir.add(node.uid)

    for s in walk_ssa_stmts(ssa_fn.body):
      for e in ssa_stmt_reads(s):
        _add_expr(e)
      for v in ssa_stmt_defs(s):
        if isinstance(v.ty, TensorType):
          for d in v.ty.shape:
            _add_expr(d)
      if isinstance(s, ssa.LegacyStmt):
        for sub in ir.walk_stmts([s.stmt]):
          for ex in ir.stmt_exprs(sub):
            _add_expr(ex)
          if isinstance(sub, ir.Store):
            used_ir.add(sub.buf.uid)
          elif isinstance(sub, ir.Incref):
            _add_expr(sub.buf)
          elif isinstance(sub, (ir.Alloc, ir.Assign, ir.Release)):
            used_ir.add(sub.var.uid)
      elif isinstance(s, ssa.BridgeFromBuf):
        used_ir.add(s.buf.uid)
        _add_expr(s.offset)
        for st_e in s.strides or ():
          _add_expr(st_e)
      elif isinstance(s, ssa.BridgeToBuf):
        used_ir.add(s.buf.uid)
        _add_expr(s.offset)
        for st_e in s.strides or ():
          _add_expr(st_e)
      elif isinstance(s, ssa.LiteralTensor) and s.backing_buf is not None:
        used_ir.add(s.backing_buf.uid)
      elif isinstance(s, ssa.CustomAD):
        for e in (*s.inputs, *s.primal_yields, *s.residual_yields):
          _add_expr(e)
        for v in (*s.outputs, *s.residuals):
          used_ssa.add(v.uid)

    for r in (*ssa_fn.results, *ssa_fn.ir_results):
      if isinstance(r, ir.ArrayResult):
        _add_expr(r.buf)
        _add_expr(r.offset)
        for d in r.shape:
          _add_expr(d)
        for st_e in r.strides:
          _add_expr(st_e)
      elif isinstance(r, ir.Expr):
        _add_expr(r)

    for k_uid in ssa_fn.dim_facts:
      used_ir.add(k_uid)
    for k_uid in ssa_fn.dim_samples:
      used_ir.add(k_uid)
    for off_e, st_es in ssa_fn.param_layouts.values():
      _add_expr(off_e)
      for st_e in st_es:
        _add_expr(st_e)
    return used_ssa, used_ir

  def _prune_block(block: list[ssa.Stmt], used_ssa: set[int], used_ir: set[int]) -> bool:
    changed = False
    out: list[ssa.Stmt] = []
    for s in block:
      if (
        isinstance(s, ssa.Const)
        and s.result.uid not in used_ssa
        and (s.ir_var is None or s.ir_var.uid not in used_ir)
        and _is_nontrapping_pure_scalar_expr(s.value)
      ):
        changed = True
        continue
      for sub in ssa_sub_blocks(s):
        if _prune_block(sub, used_ssa, used_ir):
          changed = True
      out.append(s)
    if changed:
      block[:] = out
    return changed

  for _ in range(8):
    used_ssa, used_ir = _collect_used()
    if not _prune_block(ssa_fn.body, used_ssa, used_ir):
      break


def _compact_unused_ssa_subfunctions(ssa_fn: ssa.Function) -> None:
  """Drop unreferenced subfunctions from ``ssa_fn.subfunctions`` and remap ``CallSub.sub_idx``."""
  if not ssa_fn.subfunctions:
    return
  used: set[int] = set()
  work_ssa: list[list[ssa.Stmt]] = [ssa_fn.body]
  work_ir: list[list[ir.Stmt]] = []

  def _mark(idx: int) -> None:
    if 0 <= idx < len(ssa_fn.subfunctions) and idx not in used:
      used.add(idx)
      sf = ssa_fn.subfunctions[idx]
      if isinstance(sf, ssa.Function):
        work_ssa.append(sf.body)
      else:
        work_ir.append(sf.body)

  while work_ssa or work_ir:
    while work_ssa:
      blk = work_ssa.pop()
      for st in walk_ssa_stmts(blk):
        if isinstance(st, ssa.CallSub):
          _mark(st.sub_idx)
        elif isinstance(st, ssa.LegacyStmt):
          for ist in ir.walk_stmts([st.stmt]):
            if isinstance(ist, ir.CallSub):
              _mark(ist.sub_idx)
    while work_ir:
      iblk = work_ir.pop()
      for ist in ir.walk_stmts(iblk):
        if isinstance(ist, ir.CallSub):
          _mark(ist.sub_idx)

  if len(used) == len(ssa_fn.subfunctions):
    return
  remap: dict[int, int] = {}
  new_subs: list[ir.Function | ssa.Function] = []
  for old_i, sf in enumerate(ssa_fn.subfunctions):
    if old_i in used:
      remap[old_i] = len(new_subs)
      new_subs.append(sf)

  def _remap_ssa_block(blk: list[ssa.Stmt]) -> None:
    for st in walk_ssa_stmts(blk):
      if isinstance(st, ssa.CallSub) and st.sub_idx in remap:
        st.sub_idx = remap[st.sub_idx]
      elif isinstance(st, ssa.LegacyStmt):
        for ist in ir.walk_stmts([st.stmt]):
          if isinstance(ist, ir.CallSub) and ist.sub_idx in remap:
            ist.sub_idx = remap[ist.sub_idx]

  _remap_ssa_block(ssa_fn.body)
  for sf in new_subs:
    if isinstance(sf, ssa.Function):
      _remap_ssa_block(sf.body)
    else:
      for ist in ir.walk_stmts(sf.body):
        if isinstance(ist, ir.CallSub) and ist.sub_idx in remap:
          ist.sub_idx = remap[ist.sub_idx]
  ssa_fn.subfunctions = new_subs


__all__ = ["DirectSSAEmitter"]
