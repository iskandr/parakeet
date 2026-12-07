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

from ..ndtypes import Bool, BufType, Int64, ScalarType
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


def _has_direct_loop_jump(stmts: list[ir.Stmt]) -> bool:
  """Return True if ``stmts`` contains a ``Break``/``Continue`` targeting this loop (ignoring nested loops)."""
  for st in stmts:
    if isinstance(st, (ir.Break, ir.Continue)):
      return True
    if isinstance(st, ir.If):
      if _has_direct_loop_jump(st.then) or _has_direct_loop_jump(st.orelse):
        return True
  return False


def _desugar_while_breaks(stmts: list[ir.Stmt], cont_var: ir.Var) -> list[ir.Stmt] | None:
  """Rewrite top-level guarded ``Break`` statements inside a pure-scalar ``While`` into nested ``If``s."""
  res: list[ir.Stmt] = []
  for st in reversed(stmts):
    if isinstance(st, ir.ReleaseScope) and not st.scope.owned:
      continue
    if isinstance(st, ir.If):
      then_core = [x for x in st.then if not (isinstance(x, ir.ReleaseScope) and not x.scope.owned)]
      else_core = [x for x in st.orelse if not (isinstance(x, ir.ReleaseScope) and not x.scope.owned)]
      then_has_br = any(isinstance(x, (ir.Break, ir.Continue)) for x in ir.walk_stmts(then_core))
      else_has_br = any(isinstance(x, (ir.Break, ir.Continue)) for x in ir.walk_stmts(else_core))
      if then_core and isinstance(then_core[-1], ir.Break) and not else_core:
        if any(isinstance(x, (ir.Break, ir.Continue)) for x in ir.walk_stmts(then_core[:-1])):
          return None
        res = [ir.If(st.cond, [*then_core[:-1], ir.Assign(cont_var, ir.Const(False, Bool))], res)]
        continue
      if else_core and isinstance(else_core[-1], ir.Break) and not then_core:
        if any(isinstance(x, (ir.Break, ir.Continue)) for x in ir.walk_stmts(else_core[:-1])):
          return None
        res = [ir.If(st.cond, res, [*else_core[:-1], ir.Assign(cont_var, ir.Const(False, Bool))])]
        continue
      if then_has_br or else_has_br:
        return None
    elif any(isinstance(x, (ir.Break, ir.Continue)) for x in ir.walk_stmts([st])):
      return None
    res = [st, *res]
  return res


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
      for n in ir.walk_expr(sub.value):
        if isinstance(n, ir.Var) and isinstance(n.type, BufType):
          reads.add(n.uid)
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
        if isinstance(v, ir.Var):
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
  alias_of: ir.Var | None = None


class _Lifter:
  def __init__(self, fn: ir.Function, *, allow_euclidean: bool = False, lift_control_flow: bool = False) -> None:
    self.fn = fn
    self.allow_euclidean = allow_euclidean
    self.lift_control_flow = lift_control_flow
    self.def_counts, self.single_assigns, self.top_only_assigns = _count_var_defs(fn)
    # Seed derived parameter definitions propagated by block outlining (e.g. `dim = B * T`)
    # so size/shape comparisons inside outlined subfunctions match un-outlined IR!
    for p_uid, p_expr in (getattr(fn, "_param_defs", None) or {}).items():
      self.single_assigns.setdefault(p_uid, p_expr)
    self.buf_states: dict[int, _BufState] = {}
    self._dirty_bufs: set[int] = set()
    self.var_to_ssa: dict[int, ssa.Val] = {}
    self.var_subst: dict[int, ir.Expr] = {}
    self.var_by_uid: dict[int, ir.Var] = {}
    self.val_to_ir_var: dict[int, ir.Var] = {}
    self.param_tensors: dict[int, ssa.Val] = {}
    self.legacy_bufs: set[int] = set()
    self.claimed_ir_vars: set[int] = set()
    self.ad_hooks: dict[int, tuple] = dict(getattr(fn, "_ssa_ad_hooks", {}) or {})
    self._ssa_counter = 0
    self._inner_ssa_defs: set[int] = set()

    for p in fn.params:
      if isinstance(p, ir.ArrayParam):
        for v in (p.buf, p.offset, *p.shape, *(p.strides or ())):
          if isinstance(v, ir.Var):
            self.var_by_uid[v.uid] = v
      else:
        self.var_by_uid[p.uid] = p
    for s in ir.walk_stmts(fn.body):
      for v in ir.stmt_defs(s):
        self.var_by_uid[v.uid] = v

    # Buffers returned in ArrayResult (used to identify return-time Increfs)
    self.result_buf_uids: set[int] = set()
    for r in fn.results:
      if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
        self.result_buf_uids.add(r.buf.uid)

    # Identify write-only GC retention buffer slots (e.g. loop-carried `keep_*` owned by outer scope):
    # only ever appear in ir.Release(v) and LHS of ir.Assign(v, src_buf); never loaded/stored/allocated/returned.
    used_bufs: set[int] = set(self.result_buf_uids)
    for p in fn.params:
      if isinstance(p, ir.ArrayParam):
        used_bufs.add(p.buf.uid)
      elif isinstance(p, ir.Var) and isinstance(p.type, BufType):
        used_bufs.add(p.uid)
    for r in fn.results:
      if isinstance(r, ir.Expr):
        for n in ir.walk_expr(r):
          if isinstance(n, ir.Var) and isinstance(n.type, BufType):
            used_bufs.add(n.uid)
    keep_candidates: set[int] = set()
    for st in ir.walk_stmts(fn.body):
      if isinstance(st, ir.Release):
        keep_candidates.add(st.var.uid)
      elif isinstance(st, ir.Assign) and isinstance(st.var.type, BufType):
        keep_candidates.add(st.var.uid)
        for n in ir.walk_expr(st.value):
          if isinstance(n, ir.Var) and isinstance(n.type, BufType):
            used_bufs.add(n.uid)
      elif isinstance(st, ir.Alloc):
        used_bufs.add(st.var.uid)
      else:
        for e in ir.stmt_exprs(st):
          for n in ir.walk_expr(e):
            if isinstance(n, ir.Var) and isinstance(n.type, BufType):
              used_bufs.add(n.uid)
            elif isinstance(n, ir.Load):
              used_bufs.add(n.buf.uid)
        if isinstance(st, ir.Store):
          used_bufs.add(st.buf.uid)
        elif isinstance(st, ir.Incref) and isinstance(st.buf, ir.Var):
          used_bufs.add(st.buf.uid)
        elif isinstance(st, ir.IndexScatter):
          for u in st.updates:
            used_bufs.add(u.buf.uid)
        elif isinstance(st, ir.IndexWavefront):
          for fb in st.results:
            if isinstance(fb.type, BufType):
              used_bufs.add(fb.uid)
        elif isinstance(st, ir.CallSub):
          for ov in st.outs:
            if isinstance(ov.type, BufType):
              used_bufs.add(ov.uid)
    self.gc_keep_bufs: set[int] = keep_candidates - used_bufs

    # Identify pure integer alias vars (e.g. loop-carried shape vars `h_n0 = h0_n0` + `h_n0 = h_n0`):
    # exactly one non-self Assign(v, Var|Const), and all other defs are trivial self-assigns Assign(v, v).
    non_self_writes: dict[int, list[ir.Expr | None]] = {}
    for st in ir.walk_stmts(fn.body):
      if isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType):
        if isinstance(st.value, ir.Var) and st.value.uid == st.var.uid:
          continue
        non_self_writes.setdefault(st.var.uid, []).append(st.value)
      else:
        for dv in ir.stmt_defs(st):
          if not isinstance(dv.type, BufType):
            non_self_writes.setdefault(dv.uid, []).append(None)
    param_uids = {p.uid for p in fn.params if isinstance(p, ir.Var)}
    self.pure_int_aliases: set[int] = set()
    for uid, writes in non_self_writes.items():
      if uid in param_uids or len(writes) != 1:
        continue
      rhs = writes[0]
      v = self.var_by_uid.get(uid)
      if (
        v is not None and isinstance(v.type, ScalarType) and v.type.kind != "f" and isinstance(rhs, (ir.Var, ir.Const))
      ):
        self.pure_int_aliases.add(uid)

  def _fresh_ssa(self, base: str, ty) -> ssa.Val:
    return ssa.Val(base, ty)

  def _unwrap_ssa_var(self, e: ir.Expr) -> ir.Expr:
    if isinstance(e, ssa.Val) and e.uid in self.val_to_ir_var:
      return self.val_to_ir_var[e.uid]
    return e

  def _emit_scalar_const(self, var: ir.Var, val: ir.Expr, out: list[ssa.Stmt]) -> ssa.Val:
    """Bind scalar ``ir.Var`` to a fresh ``ssa.Val`` via ``ssa.Const``."""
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

  def _snapshot_state(self):
    buf_snap = {
      uid: _BufState(
        buf_var=st.buf_var,
        shape=st.shape,
        offset=st.offset,
        strides=st.strides,
        current_val=st.current_val,
        writable=st.writable,
        is_param=st.is_param,
        disjoint=st.disjoint,
        dirty_ssa=st.dirty_ssa,
        has_backing_alloc=st.has_backing_alloc,
        alias_of=st.alias_of,
      )
      for uid, st in self.buf_states.items()
    }
    return (
      dict(self.var_to_ssa),
      dict(self.var_subst),
      buf_snap,
      set(self._dirty_bufs),
      dict(self.val_to_ir_var),
      set(self.legacy_bufs),
      set(self.claimed_ir_vars),
    )

  def _restore_state(self, snap) -> None:
    v2s, vsub, bsnap, dbufs, v2i, lbufs, c_vars = snap
    self.var_to_ssa = v2s
    self.var_subst = vsub
    self.buf_states = bsnap
    self._dirty_bufs = dbufs
    self.val_to_ir_var = v2i
    self.legacy_bufs = lbufs
    self.claimed_ir_vars = c_vars

  def _neg_term(self, t: ir.Expr) -> ir.Expr:
    if isinstance(t, ir.Const) and isinstance(t.value, int) and not isinstance(t.value, bool):
      return ir.Const(-int(t.value), t.type)
    if isinstance(t, ir.Prim) and t.op == "neg" and len(t.args) == 1:
      return t.args[0]
    if isinstance(t, ir.Prim) and t.op == "mul" and len(t.args) == 2:
      a, b = t.args
      if isinstance(a, ir.Const) and isinstance(a.value, int) and not isinstance(a.value, bool):
        return ops.imul(ir.Const(-int(a.value), a.type), b)
      if isinstance(b, ir.Const) and isinstance(b.value, int) and not isinstance(b.value, bool):
        return ops.imul(a, ir.Const(-int(b.value), b.type))
    return ops.isub(ops.ZERO, t)

  def _expand_affine_terms(self, e: ir.Expr, stop_uids: set[int], depth: int = 0) -> list[ir.Expr]:
    """Flatten nested ``add``/``sub``/``neg`` expressions while expanding single-def scalar aliases."""
    if depth > 14:
      return [e]
    e = self._unwrap_ssa_var(e)
    if isinstance(e, ir.Var) and e.uid not in stop_uids and e.uid in self.single_assigns:
      rhs = self.single_assigns[e.uid]
      if not any(isinstance(n, (ir.Load, ir.RtCall)) for n in ir.walk_expr(rhs)):
        if isinstance(rhs, ir.Prim) and rhs.op in ("add", "sub", "mul", "neg"):
          return self._expand_affine_terms(rhs, stop_uids, depth + 1)
    if isinstance(e, ir.Prim) and e.op == "add" and len(e.args) == 2:
      return self._expand_affine_terms(e.args[0], stop_uids, depth + 1) + self._expand_affine_terms(
        e.args[1], stop_uids, depth + 1
      )
    if isinstance(e, ir.Prim) and e.op == "sub" and len(e.args) == 2:
      lhs = self._expand_affine_terms(e.args[0], stop_uids, depth + 1)
      rhs = [self._neg_term(t) for t in self._expand_affine_terms(e.args[1], stop_uids, depth + 1)]
      return lhs + rhs
    if isinstance(e, ir.Prim) and e.op == "neg" and len(e.args) == 1:
      return [self._neg_term(t) for t in self._expand_affine_terms(e.args[0], stop_uids, depth + 1)]
    return [e]

  def _unwrap_alias(self, e: ir.Expr, depth: int = 0) -> ir.Expr:
    if depth > 6:
      return e
    if isinstance(e, ir.Cast) and isinstance(e.type, ScalarType) and e.type.kind == "i":
      if isinstance(e.arg.type, ScalarType) and e.arg.type.kind == "i":
        return self._unwrap_alias(e.arg, depth + 1)
    if isinstance(e, ir.Var):
      if e.uid in self.var_subst:
        return self._unwrap_alias(self.var_subst[e.uid], depth + 1)
      if e.uid in self.single_assigns:
        rhs = self.single_assigns[e.uid]
        if isinstance(rhs, (ir.Var, ir.Const, ssa.Val, ir.Cast)):
          return self._unwrap_alias(rhs, depth + 1)
      if e.uid in self.var_to_ssa:
        return self.var_to_ssa[e.uid]
    return e

  def _same_expr(self, a: ir.Expr, b: ir.Expr, depth: int = 0) -> bool:
    a = self._unwrap_ssa_var(a)
    b = self._unwrap_ssa_var(b)
    if ir.same(a, b):
      return True
    if depth == 0:
      ua, ub = self._unwrap_alias(a), self._unwrap_alias(b)
      if ir.same(ua, ub):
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

  def _factor_single_term(
    self, t: ir.Expr, stride: ir.Expr, stop_uids: set[int] | None = None, depth: int = 0
  ) -> ir.Expr | None:
    """If ``t`` is an integer multiple of ``stride``, return ``t / stride``; else ``None``."""
    if depth > 8:
      return None
    if self._same_mul_expr(t, stride):
      return ops.ONE
    cand = self._unwrap_ssa_var(t)
    if (
      isinstance(cand, ir.Var) and (stop_uids is None or cand.uid not in stop_uids) and cand.uid in self.single_assigns
    ):
      rhs = self.single_assigns[cand.uid]
      if isinstance(rhs, ir.Prim) and rhs.op in ("mul", "neg", "sub"):
        cand = rhs
    if isinstance(cand, ir.Prim) and cand.op == "neg" and len(cand.args) == 1:
      inner = self._factor_single_term(cand.args[0], stride, stop_uids=stop_uids, depth=depth + 1)
      return None if inner is None else self._neg_term(inner)
    if isinstance(cand, ir.Prim) and cand.op == "sub" and len(cand.args) == 2 and _is_const(cand.args[0], 0):
      inner = self._factor_single_term(cand.args[1], stride, stop_uids=stop_uids, depth=depth + 1)
      return None if inner is None else self._neg_term(inner)
    if isinstance(cand, ir.Prim) and cand.op == "mul" and len(cand.args) == 2:
      a, b = cand.args
      if self._same_mul_expr(b, stride):
        return a
      if self._same_mul_expr(a, stride):
        return b
      # Check nested mul: a * (c * stride) -> a * c
      fb = self._factor_single_term(b, stride, stop_uids=stop_uids, depth=depth + 1)
      if fb is not None:
        return a if _is_const(fb, 1) else ops.imul(a, fb)
      fa = self._factor_single_term(a, stride, stop_uids=stop_uids, depth=depth + 1)
      if fa is not None:
        return b if _is_const(fa, 1) else ops.imul(fa, b)
      # Check constant stride multiple: a * (k * S) -> a * k
      if isinstance(stride, ir.Const) and isinstance(stride.value, int) and int(stride.value) > 1:
        s_val = int(stride.value)
        if isinstance(b, ir.Const) and isinstance(b.value, int) and int(b.value) != 0 and int(b.value) % s_val == 0:
          k = int(b.value) // s_val
          return a if k == 1 else ops.imul(a, ir.Const(k, Int64))
        if isinstance(a, ir.Const) and isinstance(a.value, int) and int(a.value) != 0 and int(a.value) % s_val == 0:
          k = int(a.value) // s_val
          return b if k == 1 else ops.imul(ir.Const(k, Int64), b)
      # General associative multiplicative extraction: `(c * d1) * d2` vs `stride = d1 * d2`
      sc, ssym = self._split_mul_factors(stride)
      if sc != 0 and not (sc == 1 and not ssym):
        tc, tsym = self._split_mul_factors(cand, stop_uids=stop_uids)
        if tc != 0 and tc % sc == 0 and len(tsym) >= len(ssym):
          rem_sym = list(tsym)
          ok = True
          for sf in ssym:
            matched_k = -1
            for idx_r, tf in enumerate(rem_sym):
              if self._same_expr(sf, tf):
                matched_k = idx_r
                break
            if matched_k < 0:
              ok = False
              break
            rem_sym.pop(matched_k)
          if ok:
            rem_const = tc // sc
            factors: list[ir.Expr] = []
            if rem_const != 1 or not rem_sym:
              factors.append(ir.Const(rem_const, Int64))
            factors.extend(rem_sym)
            acc = factors[0]
            for f in factors[1:]:
              acc = ops.imul(acc, f)
            return acc
    return None

  def _extract_stride_factor(
    self, terms: list[ir.Expr], stride: ir.Expr, stop_uids: set[int] | None = None
  ) -> tuple[ir.Expr, list[ir.Expr]] | None:
    """Collect all terms matching ``c * stride`` and return ``(sum(c), remaining_terms)``."""
    matched: list[ir.Expr] = []
    rem: list[ir.Expr] = []
    for t in terms:
      f = self._factor_single_term(t, stride, stop_uids=stop_uids)
      if f is not None:
        matched.append(f)
      else:
        rem.append(t)
    if not matched:
      return None
    return self._sum_terms(matched), rem

  def _has_row_major_strides(self, st: _BufState) -> bool:
    rm = _row_major_strides(st.shape)
    return len(st.strides) == len(rm) and all(self._same_expr(a, b) for a, b in zip(st.strides, rm))

  def _is_row_major_contiguous(self, st: _BufState) -> bool:
    return _is_const(st.offset, 0) and self._has_row_major_strides(st)

  def _decompose_coords(
    self,
    idx_expr: ir.Expr,
    st: _BufState,
    loop_vars: set[int] | None = None,
    *,
    allow_euclidean: bool | None = None,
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
      return None
    rem = [t for t in rem if not _is_const(t, 0)]

    if rank == 1:
      stride0 = st.strides[0]
      if _is_const(stride0, 1):
        return (self._sum_terms(rem),)
      found = self._extract_stride_factor(rem, stride0, stop_uids=stop)
      if found is not None and not found[1]:
        return (found[0],)
      if not rem:
        return (ops.ZERO,)
      return None

    # N-D decomposition (rank >= 2): match non-unit strides first (largest stride product first),
    # then unit-stride axes (distinguishing singleton shape==1 axes from non-singleton axes).
    all_symbolic_strides = all(isinstance(s, ir.Var) for s in st.strides)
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
    affine_ok = True
    for ax in non_unit_axes:
      found = self._extract_stride_factor(cur_rem, st.strides[ax], stop_uids=stop)
      if found is not None:
        coords[ax], cur_rem = found
      elif _is_const(st.shape[ax], 1) or all_symbolic_strides:
        coords[ax] = ops.ZERO
      else:
        affine_ok = False
        break
    if affine_ok:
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
          affine_ok = False
      else:
        affine_ok = False
    if affine_ok and not any(c is None for c in coords):
      return tuple(coords)  # type: ignore[arg-type]

    # General fallback for contiguous row-major N-D buffers (reshapes, negative strides, slices, flat views)
    use_euc = self.allow_euclidean if allow_euclidean is None else allow_euclidean
    if use_euc and self._has_row_major_strides(st):
      euc: list[ir.Expr] = []
      cur: ir.Expr = self._sum_terms(rem)
      for ax in range(rank - 1):
        s_ax = st.strides[ax]
        safe_s = s_ax if (isinstance(s_ax, ir.Const) and int(s_ax.value) > 0) else ops.imax(s_ax, ops.ONE)
        euc.append(ops.idiv(cur, safe_s))
        cur = ops.imod(cur, safe_s)
      euc.append(cur)
      return tuple(euc)
    return None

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
      if sv is not None:
        return sv
      sub = self.var_subst.get(e.uid)  # type: ignore[union-attr]
      return sub if sub is not None else e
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
            if start_e is not None and (
              _expr_uses_var(start_e, loop_vars or set())
              or any(isinstance(n, ssa.Val) and n.uid in self._inner_ssa_defs for n in walk_ssa_expr(start_e))
            ):
              start_e = None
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
    if st is None:
      return
    if st.alias_of is not None and not st.has_backing_alloc and not st.dirty_ssa:
      self._sync_buf(st.alias_of.uid, out)
      out.append(ssa.LegacyStmt(ir.Assign(st.buf_var, st.alias_of)))
      st.has_backing_alloc = True
      return
    if st.dirty_ssa:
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

    # Lift fold.combine statements so captured array reads (e.g. `scale[0]`) become
    # value-level ssa.TensorGet nodes rather than raw buffer ir.Load expressions.
    comb_vars = set(loop_vars) | {f.a.uid, f.b.uid, *(c.a.uid for c in f.carries), *(c.b.uid for c in f.carries)}

    def _lift_comb_expr(expr: ir.Expr, bvars: set[int]) -> ir.Expr:
      return self._lift_expr(expr, loop_vars=bvars)

    def _lift_comb_block(stmts: list[ir.Stmt], bvars: set[int]) -> tuple[list[ir.Stmt], set[int]]:
      out_s: list[ir.Stmt] = []
      cur_v = set(bvars)
      for st in stmts:
        if isinstance(st, ir.Assign):
          out_s.append(ir.Assign(st.var, _lift_comb_expr(st.value, cur_v)))
          cur_v.add(st.var.uid)
        elif isinstance(st, ir.If):
          cond = _lift_comb_expr(st.cond, cur_v)
          tb, t_v = _lift_comb_block(st.then, cur_v)
          eb, e_v = _lift_comb_block(st.orelse, cur_v)
          out_s.append(ir.If(cond, tb, eb))
          cur_v |= t_v | e_v
        elif isinstance(st, ir.Check):
          out_s.append(
            ir.Check(_lift_comb_expr(st.cond, cur_v), st.err, tuple(_lift_comb_expr(a, cur_v) for a in st.args))
          )
        else:
          out_s.append(self._lift_legacy_stmt_exprs(st, loop_vars=cur_v))
      return out_s, cur_v

    new_combine, after_comb_vars = _lift_comb_block(f.combine, comb_vars)
    new_carries = [
      ir.Carry(
        result=c.result,
        value=lx(c.value),
        a=c.a,
        b=c.b,
        combined=_lift_comb_expr(c.combined, after_comb_vars),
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
      combined=_lift_comb_expr(f.combined, after_comb_vars),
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
      new_updates = [
        ir.ScatterUpdate(
          u.buf,
          self._subst_scalar_vars(u.value, body_b),
          u.op,
          None if u.fold is None else self._lift_legacy_fold_exprs(u.fold, body_b),
          u.associative,
          u.commutative,
        )
        for u in s.updates
      ]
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
      mt = s.monoidal_tile
      if mt is not None:
        mt_b = bound | {v.uid for v in mt.batch_index}
        new_mt_stages: dict[str, ir.TileStage] = {}
        for k_st, st in mt.stages.items():
          st_b = mt_b | {v.uid for v in st.index}
          new_st_body, st_b = self._lift_legacy_block_exprs(st.body, st_b)
          new_mt_stages[k_st] = ir.TileStage(
            st.buf,
            tuple(self._subst_scalar_vars(d, mt_b) for d in st.shape),
            st.index,
            new_st_body,
            self._subst_scalar_vars(st.value, st_b),
            st.scope,
          )
        mt = ir.MonoidalTilePlan(
          kind=mt.kind,
          elt=mt.elt,
          batch_shape=tuple(sx(d) for d in mt.batch_shape),
          batch_index=mt.batch_index,
          m_dim=sx(mt.m_dim),
          n_dim=sx(mt.n_dim),
          k_dim=sx(mt.k_dim),
          d_dim=None if mt.d_dim is None else sx(mt.d_dim),
          stages=new_mt_stages,
          score_op=mt.score_op,
          score_scale=None if mt.score_scale is None else sx(mt.score_scale),
          mask_cond=None if mt.mask_cond is None else self._subst_scalar_vars(mt.mask_cond, mt_b),
          mask_index_vars=mt.mask_index_vars,
          mask_buf=mt.mask_buf,
          mask_index=None if mt.mask_index is None else self._subst_scalar_vars(mt.mask_index, mt_b),
          mask_fill=None if mt.mask_fill is None else sx(mt.mask_fill),
          tile_false_guard=None if mt.tile_false_guard is None else self._subst_scalar_vars(mt.tile_false_guard, mt_b),
          tile_true_guard=None if mt.tile_true_guard is None else self._subst_scalar_vars(mt.tile_true_guard, mt_b),
          tile_origin_vars=mt.tile_origin_vars,
          out_bufs=mt.out_bufs,
          aux_exprs={k_e: sx(v_e) for k_e, v_e in mt.aux_exprs.items()},
          split_k=mt.split_k,
        )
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
          mt,
          s.schedule,
        ),
        bound,
      )
    return s, bound

  def _lift_legacy_stmt_exprs(self, s: ir.Stmt, *, loop_vars: set[int] | None = None) -> ir.Stmt:
    """Substitute lifted scalar ``ssa.Val``s inside a legacy ``ir.Stmt`` (keeping buffers untouched)."""
    if not self.var_to_ssa and not self.var_subst:
      return s
    bound = frozenset(loop_vars or ())
    new_s, _ = self._lift_legacy_stmt_with_bound(s, bound)
    return new_s

  def _subst_scalar_vars(self, e: ir.Expr, bound: frozenset[int] = frozenset()) -> ir.Expr:
    if isinstance(e, (ir.Const, ir.Null, ssa.Val)):
      return e
    if isinstance(e, ir.Var):
      if e.uid not in bound:
        if e.uid in self.var_to_ssa:
          return self.var_to_ssa[e.uid]
        if e.uid in self.var_subst:
          return self.var_subst[e.uid]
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
  ) -> tuple[int, list[ir.Alloc], list[ir.Stmt], ir.IndexScan, list[ir.Store]] | None:
    """Check if ``block[idx..]`` is one or more ``Alloc``s paired with an ``IndexScan``
    whose emit stores ``fold.result`` (and each ``carry.result``) at ``sc.index``."""
    allocs: list[ir.Alloc] = []
    setup: list[ir.Stmt] = []
    j = idx
    while j < len(block):
      st_j = block[j]
      if isinstance(st_j, ir.Alloc):
        if st_j.zero or st_j.stack:
          return None
        allocs.append(st_j)
        j += 1
      elif isinstance(st_j, ir.Assign):
        if isinstance(st_j.var.type, BufType) or _expr_has_impure_rtcall(st_j.value):
          return None
        if _expr_uses_var(st_j.value, {a.var.uid for a in allocs}):
          return None
        setup.append(st_j)
        j += 1
      else:
        break
    if not allocs or j >= len(block) or not isinstance(block[j], ir.IndexScan):
      return None
    sc = block[j]
    expected_vars = [sc.fold.result, *(c.result for c in sc.fold.carries)]
    if len(allocs) != len(expected_vars):
      return None
    for a in allocs:
      if not self._alloc_count_matches_shape(a.count, (sc.n,)):
        return None
    eff_emit = _strip_empty_release_scope(sc.emit)
    if len(eff_emit) != len(allocs) or not all(isinstance(st, ir.Store) for st in eff_emit):
      return None
    alloc_by_uid = {a.var.uid: a for a in allocs}
    ordered_allocs: list[ir.Alloc | None] = [None] * len(expected_vars)
    ordered_stores: list[ir.Store | None] = [None] * len(expected_vars)
    for st in eff_emit:
      assert isinstance(st, ir.Store)
      if st.atomic is not None or st.buf.uid not in alloc_by_uid:
        return None
      if not (isinstance(st.index, ir.Var) and st.index.uid == sc.index.uid):
        return None
      if not isinstance(st.value, ir.Var):
        return None
      matched = -1
      for k, ev in enumerate(expected_vars):
        if st.value.uid == ev.uid and ordered_stores[k] is None:
          matched = k
          break
      if matched < 0:
        return None
      ordered_allocs[matched] = alloc_by_uid[st.buf.uid]
      ordered_stores[matched] = st
    if any(x is None for x in ordered_allocs):
      return None
    return j, [a for a in ordered_allocs if a is not None], setup, sc, [st for st in ordered_stores if st is not None]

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
      schedule_hint=mp.schedule_hint if isinstance(mp.schedule_hint, ssa.IndexTileHint) else None,
      op_schedule=mp.schedule,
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
    """Lift statements inside an operator body (pure scalar Assigns, Checks, Ifs, nested IndexReduces, inner pure IndexMaps)."""
    # Never SSA-rename a scalar variable mutated inside an unlifted inner ForRange/While loop
    loop_mutated_vars: set[int] = set()
    if not self.lift_control_flow:
      for st in stmts:
        if isinstance(st, (ir.ForRange, ir.While)):
          for sub in ir.walk_stmts([st]):
            if isinstance(sub, ir.Assign):
              loop_mutated_vars.add(sub.var.uid)
    out: list[ssa.Stmt] = []
    idx = 0
    n = len(stmts)
    while idx < n:
      s = stmts[idx]
      if isinstance(s, ir.ReleaseScope) and not s.scope.owned:
        idx += 1
        continue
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
        if (
          isinstance(s.value, ir.RtCall)
          and s.value.name == "__pk_stop_grad"
          and len(s.value.args) == 1
          and not isinstance(s.var.type, BufType)
          and s.var.uid not in loop_mutated_vars
        ):
          arg = self._lift_expr(
            s.value.args[0],
            loop_vars=loop_vars,
            hoist_block=hoist_block,
            loop_shape=loop_shape,
            loop_indices=loop_indices,
            slice_cache=slice_cache,
          )
          sv = self._fresh_ssa(s.var.name, s.var.type)
          self.var_to_ssa[s.var.uid] = sv
          self.var_by_uid[s.var.uid] = s.var
          self._inner_ssa_defs.add(sv.uid)
          out.append(ssa.StopGrad(sv, arg))
          idx += 1
          continue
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
          and s.var.uid not in loop_mutated_vars
          and not _expr_has_impure_rtcall(s.value)
        ):
          sv = self._emit_scalar_const(s.var, val, out)
          self._inner_ssa_defs.add(sv.uid)
        else:
          out.append(ssa.LegacyStmt(ir.Assign(s.var, val)))
      elif isinstance(s, ir.If):
        lifted_if = self._try_lift_inner_if(
          s,
          loop_vars=loop_vars,
          hoist_block=hoist_block,
          loop_shape=loop_shape,
          loop_indices=loop_indices,
          slice_cache=slice_cache,
        )
        if lifted_if is not None:
          for p in lifted_if.phis:
            self._inner_ssa_defs.add(p.result.uid)
          out.append(lifted_if)
        else:
          # Bridge any scalar var written inside the legacy If from SSA back to raw ir.Var BEFORE
          # lifting the If so both the If itself and subsequent reads see a properly defined ir.Var.
          seen_bridge: set[int] = set()
          for sub_if in ir.walk_stmts([*s.then, *s.orelse]):
            if isinstance(sub_if, ir.Assign) and not isinstance(sub_if.var.type, BufType):
              uid = sub_if.var.uid
              if uid not in seen_bridge and uid in self.var_to_ssa:
                seen_bridge.add(uid)
                out.append(ssa.LegacyStmt(ir.Assign(sub_if.var, self.var_to_ssa.pop(uid))))
          out.append(ssa.LegacyStmt(self._lift_legacy_stmt_exprs(s, loop_vars=loop_vars)))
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
      elif self.lift_control_flow and isinstance(s, ir.While):
        lifted_w = self._try_lift_inner_while(
          s,
          loop_vars=loop_vars,
          hoist_block=hoist_block,
          loop_shape=loop_shape,
          loop_indices=loop_indices,
          slice_cache=slice_cache,
        )
        if lifted_w is not None:
          for c in lifted_w.carries:
            self._inner_ssa_defs.add(c.result.uid)
          out.append(lifted_w)
        else:
          seen_bridge_w: set[int] = set()
          for sub_w in ir.walk_stmts(s.body):
            if isinstance(sub_w, ir.Assign) and not isinstance(sub_w.var.type, BufType):
              uid = sub_w.var.uid
              if uid not in seen_bridge_w and uid in self.var_to_ssa:
                seen_bridge_w.add(uid)
                out.append(ssa.LegacyStmt(ir.Assign(sub_w.var, self.var_to_ssa.pop(uid))))
          out.append(ssa.LegacyStmt(self._lift_legacy_stmt_exprs(s, loop_vars=loop_vars)))
      elif self.lift_control_flow and isinstance(s, ir.ForRange):
        lifted_fr = self._try_lift_inner_for_range(
          s,
          loop_vars=loop_vars,
          hoist_block=hoist_block,
          loop_shape=loop_shape,
          loop_indices=loop_indices,
          slice_cache=slice_cache,
        )
        if lifted_fr is not None:
          for c in lifted_fr.carries:
            self._inner_ssa_defs.add(c.result.uid)
          out.append(lifted_fr)
        else:
          seen_bridge_fr: set[int] = set()
          for sub_fr in ir.walk_stmts(s.body):
            if isinstance(sub_fr, ir.Assign) and not isinstance(sub_fr.var.type, BufType):
              uid = sub_fr.var.uid
              if uid not in seen_bridge_fr and uid in self.var_to_ssa:
                seen_bridge_fr.add(uid)
                out.append(ssa.LegacyStmt(ir.Assign(sub_fr.var, self.var_to_ssa.pop(uid))))
          out.append(ssa.LegacyStmt(self._lift_legacy_stmt_exprs(s, loop_vars=loop_vars)))
      else:
        # Check if any tracked buffer read needs syncing (unlikely in inner body, handled conservatively)
        out.append(ssa.LegacyStmt(self._lift_legacy_stmt_exprs(s, loop_vars=loop_vars)))
      idx += 1
    return out

  def _try_lift_inner_if(
    self,
    s: ir.If,
    *,
    loop_vars: set[int],
    hoist_block: list[ssa.Stmt] | None = None,
    loop_shape: tuple[ir.Expr, ...] | None = None,
    loop_indices: tuple[ir.Var, ...] | None = None,
    slice_cache: dict[tuple[int, str], ssa.Val] | None = None,
  ) -> ssa.If | None:
    """Lift a scalar ``ir.If`` inside an operator body into ``ssa.If`` + scalar ``ssa.Phi``."""
    for sub in ir.walk_stmts([*s.then, *s.orelse]):
      if isinstance(sub, (ir.Break, ir.Continue, ir.Store, ir.Alloc, ir.IndexMap, ir.IndexScatter, ir.CallSub)):
        return None
    snap = self._snapshot_state()
    cond = self._lift_expr(
      s.cond,
      loop_vars=loop_vars,
      hoist_block=hoist_block,
      loop_shape=loop_shape,
      loop_indices=loop_indices,
      slice_cache=slice_cache,
    )
    saved_v2s = dict(self.var_to_ssa)
    then_stmts = self._lift_inner_block(
      s.then,
      loop_vars=loop_vars,
      hoist_block=hoist_block,
      loop_shape=loop_shape,
      loop_indices=loop_indices,
      slice_cache=slice_cache,
    )
    then_v2s = dict(self.var_to_ssa)
    self.var_to_ssa = dict(saved_v2s)
    else_stmts = self._lift_inner_block(
      s.orelse,
      loop_vars=loop_vars,
      hoist_block=hoist_block,
      loop_shape=loop_shape,
      loop_indices=loop_indices,
      slice_cache=slice_cache,
    )
    else_v2s = dict(self.var_to_ssa)
    self.var_to_ssa = dict(saved_v2s)
    if any(isinstance(st, ssa.LegacyStmt) for st in walk_ssa_stmts(then_stmts)) or any(
      isinstance(st, ssa.LegacyStmt) for st in walk_ssa_stmts(else_stmts)
    ):
      self._restore_state(snap)
      return None

    all_uids = list(dict.fromkeys([*then_v2s.keys(), *else_v2s.keys()]))
    phis: list[ssa.Phi] = []
    for uid in all_uids:
      orig = saved_v2s.get(uid)
      tv = then_v2s.get(uid, orig)
      ev = else_v2s.get(uid, orig)
      if tv is orig and ev is orig:
        continue
      if tv is None or ev is None:
        if self.def_counts.get(uid, 0) <= 1:
          # Pure branch-local temporary (never defined outside this single branch): no Phi needed.
          continue
        # Variable defined in a prior LegacyStmt and updated only in one branch:
        # cannot form a sound SSA Phi without tracking the legacy def, so bail out safely.
        self._restore_state(snap)
        return None
      if tv.dtype.strong is not ev.dtype.strong:
        self._restore_state(snap)
        return None
      var_obj = self.var_by_uid.get(uid)
      vname = var_obj.name if var_obj is not None else tv.name
      merged = self._fresh_ssa(vname, tv.dtype.strong)
      phis.append(ssa.Phi(merged, tv, ev))
      self.var_to_ssa[uid] = merged
    return ssa.If(cond, then_stmts, else_stmts, tuple(phis))

  def _try_lift_inner_while(
    self,
    s: ir.While,
    *,
    loop_vars: set[int],
    hoist_block: list[ssa.Stmt] | None,
    loop_shape: tuple[ir.Expr, ...] | None,
    loop_indices: tuple[ir.Var, ...] | None,
    slice_cache: dict[tuple[int, str], ssa.Val] | None,
  ) -> ssa.While | None:
    """Lift a pure non-float scalar ``ir.While`` (e.g. binary search / hash probe) inside an operator body."""
    for sub in ir.walk_stmts(s.body):
      if isinstance(sub, (ir.Store, ir.Alloc, ir.IndexScatter, ir.IndexMap, ir.IndexReduce, ir.CallSub)):
        return None
    scalar_vars, buf_uids = self._find_loop_carried(s.body)
    if buf_uids:
      return None
    if any(isinstance(v.type, ScalarType) and v.type.kind == "f" for v in scalar_vars):
      return None

    break_idx = -1
    stay_cond_raw: ir.Expr | None = None
    for k, st in enumerate(s.body):
      if isinstance(st, ir.If):
        then_core = [x for x in st.then if not isinstance(x, ir.ReleaseScope)]
        else_core = [x for x in st.orelse if not isinstance(x, ir.ReleaseScope)]
        if len(then_core) == 1 and isinstance(then_core[0], ir.Break) and not else_core:
          break_idx = k
          stay_cond_raw = ops.lnot(st.cond)
          break
        if len(else_core) == 1 and isinstance(else_core[0], ir.Break) and not then_core:
          break_idx = k
          stay_cond_raw = st.cond
          break
    extra_cont_var: ir.Var | None = None
    if break_idx >= 0 and stay_cond_raw is not None:
      raw_cond_body = s.body[:break_idx]
      raw_loop_body = s.body[break_idx + 1 :]
      has_extra_br = any(
        isinstance(sub, (ir.Break, ir.Continue)) for sub in ir.walk_stmts([*raw_cond_body, *raw_loop_body])
      )
    else:
      has_extra_br = True
      raw_cond_body = []
      raw_loop_body = []
    if has_extra_br:
      extra_cont_var = ir.Var("_wcont", Bool)
      desugared = _desugar_while_breaks(s.body, extra_cont_var)
      if desugared is None:
        return None
      raw_cond_body = []
      stay_cond_raw = extra_cont_var
      raw_loop_body = desugared

    snap = self._snapshot_state()
    carry_specs: list[tuple[int, ir.Expr, ssa.Val]] = []
    if extra_cont_var is not None:
      c_iter = self._fresh_ssa("_wcont_iter", Bool)
      self.var_to_ssa[extra_cont_var.uid] = c_iter
      self.var_by_uid[extra_cont_var.uid] = extra_cont_var
      carry_specs.append((extra_cont_var.uid, ir.Const(True, Bool), c_iter))
    for v in scalar_vars:
      init_e: ir.Expr = self.var_to_ssa.get(v.uid, v)
      iter_arg = self._fresh_ssa(f"{v.name}_iw", v.type.strong)
      self.var_to_ssa[v.uid] = iter_arg
      carry_specs.append((v.uid, init_e, iter_arg))

    lifted_cond_body = self._lift_inner_block(
      raw_cond_body,
      loop_vars=loop_vars,
      hoist_block=hoist_block,
      loop_shape=loop_shape,
      loop_indices=loop_indices,
      slice_cache=slice_cache,
    )
    lifted_cond = self._lift_expr(
      stay_cond_raw,
      loop_vars=loop_vars,
      hoist_block=hoist_block,
      loop_shape=loop_shape,
      loop_indices=loop_indices,
      slice_cache=slice_cache,
    )
    lifted_body = self._lift_inner_block(
      raw_loop_body,
      loop_vars=loop_vars,
      hoist_block=hoist_block,
      loop_shape=loop_shape,
      loop_indices=loop_indices,
      slice_cache=slice_cache,
    )
    if any(isinstance(st, ssa.LegacyStmt) for st in walk_ssa_stmts([*lifted_cond_body, *lifted_body])):
      self._restore_state(snap)
      return None

    carries: list[ssa.LoopCarry] = []
    new_scalars: dict[int, ssa.Val] = {}
    for uid, init_e, iter_arg in carry_specs:
      next_v = self.var_to_ssa[uid]
      res_v = self._fresh_ssa(iter_arg.name.removesuffix("_iw"), iter_arg.ty)
      carries.append(ssa.LoopCarry(init_e, iter_arg, next_v, res_v))
      if extra_cont_var is None or uid != extra_cont_var.uid:
        new_scalars[uid] = res_v

    self._restore_state(snap)
    for uid, rv in new_scalars.items():
      self.var_to_ssa[uid] = rv
    return ssa.While(body=lifted_body, scope=None, cond=lifted_cond, cond_body=lifted_cond_body, carries=tuple(carries))

  def _try_lift_inner_for_range(
    self,
    s: ir.ForRange,
    *,
    loop_vars: set[int],
    hoist_block: list[ssa.Stmt] | None,
    loop_shape: tuple[ir.Expr, ...] | None,
    loop_indices: tuple[ir.Var, ...] | None,
    slice_cache: dict[tuple[int, str], ssa.Val] | None,
  ) -> ssa.ForRange | None:
    """Lift a pure non-float scalar ``ir.ForRange`` inside an operator body."""
    for sub in ir.walk_stmts(s.body):
      if isinstance(
        sub, (ir.Break, ir.Continue, ir.Store, ir.Alloc, ir.IndexScatter, ir.IndexMap, ir.IndexReduce, ir.CallSub)
      ):
        return None
    scalar_vars, buf_uids = self._find_loop_carried(s.body)
    if buf_uids:
      return None
    if any(isinstance(v.type, ScalarType) and v.type.kind == "f" for v in scalar_vars):
      return None

    snap = self._snapshot_state()
    l_start = self._lift_expr(
      s.start,
      loop_vars=loop_vars,
      hoist_block=hoist_block,
      loop_shape=loop_shape,
      loop_indices=loop_indices,
      slice_cache=slice_cache,
    )
    l_stop = self._lift_expr(
      s.stop,
      loop_vars=loop_vars,
      hoist_block=hoist_block,
      loop_shape=loop_shape,
      loop_indices=loop_indices,
      slice_cache=slice_cache,
    )
    l_step = self._lift_expr(
      s.step,
      loop_vars=loop_vars,
      hoist_block=hoist_block,
      loop_shape=loop_shape,
      loop_indices=loop_indices,
      slice_cache=slice_cache,
    )

    carry_specs: list[tuple[int, ir.Expr, ssa.Val]] = []
    for v in scalar_vars:
      if v.uid == s.var.uid:
        continue
      init_e: ir.Expr = self.var_to_ssa.get(v.uid, v)
      iter_arg = self._fresh_ssa(f"{v.name}_if", v.type.strong)
      self.var_to_ssa[v.uid] = iter_arg
      carry_specs.append((v.uid, init_e, iter_arg))

    inner_lvars = loop_vars | {s.var.uid}
    lifted_body = self._lift_inner_block(
      s.body,
      loop_vars=inner_lvars,
      hoist_block=hoist_block,
      loop_shape=loop_shape,
      loop_indices=loop_indices,
      slice_cache=slice_cache,
    )
    if any(isinstance(st, ssa.LegacyStmt) for st in walk_ssa_stmts(lifted_body)):
      self._restore_state(snap)
      return None

    carries: list[ssa.LoopCarry] = []
    new_scalars: dict[int, ssa.Val] = {}
    for uid, init_e, iter_arg in carry_specs:
      next_v = self.var_to_ssa[uid]
      res_v = self._fresh_ssa(iter_arg.name.removesuffix("_if"), iter_arg.ty)
      carries.append(ssa.LoopCarry(init_e, iter_arg, next_v, res_v))
      new_scalars[uid] = res_v

    self._restore_state(snap)
    for uid, rv in new_scalars.items():
      self.var_to_ssa[uid] = rv
    return ssa.ForRange(
      var=s.var,
      start=l_start,
      stop=l_stop,
      step=l_step,
      body=lifted_body,
      simd=s.simd,
      reduction=s.reduction,
      scope=None,
      carries=tuple(carries),
    )

  def _lift_reduce(self, s: ir.IndexReduce, outer_loop_vars: set[int] | None = None) -> list[ssa.Stmt]:
    # If a 1D non-parallel custom fold has complex combine statements (e.g. nested IndexReduce / Load),
    # lift it directly as an ssa.ForRange with a LoopCarry so all inner ops lift to pure 5-op SSA!
    if (
      not outer_loop_vars
      and len(s.shape) == 1
      and len(s.folds) == 1
      and not s.folds[0].carries
      and s.folds[0].init is not None
      and s.where is None
      and any(
        not isinstance(cs, ir.Assign) or any(isinstance(n, ir.Load) for n in ir.walk_expr(cs.value))
        for cs in s.folds[0].combine
      )
    ):
      f0 = s.folds[0]
      lifted_n = self._lift_expr(s.shape[0])
      lifted_init = self._lift_expr(f0.init)
      snap = self._snapshot_state()
      acc_iter = self._fresh_ssa(f"{f0.a.name}_iter", f0.a.type.strong)
      self.var_to_ssa[f0.a.uid] = acc_iter
      lvars_f = {s.index[0].uid}
      loop_body: list[ssa.Stmt] = []
      loop_body.extend(self._lift_inner_block(s.pre, loop_vars=lvars_f))
      loop_body.extend(self._lift_inner_block(s.body, loop_vars=lvars_f))
      b_val = self._fresh_ssa(f0.b.name, f0.b.type.strong)
      loop_body.append(ssa.Const(b_val, self._lift_expr(f0.value, loop_vars=lvars_f)))
      self.var_to_ssa[f0.b.uid] = b_val
      loop_body.extend(self._lift_block(f0.combine))
      if not any(
        isinstance(st, (ssa.LegacyStmt, ssa.BridgeToBuf, ssa.BridgeFromBuf)) for st in walk_ssa_stmts(loop_body)
      ):
        next_v = self._fresh_ssa(f"{f0.result.name}_next", f0.result.type.strong)
        loop_body.append(ssa.Const(next_v, self._lift_expr(f0.combined, loop_vars=lvars_f)))
        self._restore_state(snap)
        rv = self._fresh_ssa(f0.result.name, f0.result.type.strong)
        self.var_to_ssa[f0.result.uid] = rv
        self.val_to_ir_var[rv.uid] = f0.result
        out_loop: list[ssa.Stmt] = []
        fr = ssa.ForRange(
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
        self._sync_for_stmts([fr], out_loop)
        out_loop.append(fr)
        return out_loop
      self._restore_state(snap)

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
      schedule_hint=s.schedule_hint if isinstance(s.schedule_hint, ssa.IndexTileHint) else None,
      op_schedule=s.schedule,
      loc=s.loc,
    )
    if outer_loop_vars is None:
      sync_prefix: list[ssa.Stmt] = []
      self._sync_for_stmts([*hoisted, red], sync_prefix)
      return [*sync_prefix, *hoisted, red]
    return [*hoisted, red]

  def _try_extract_slice_axis(
    self, coord: ir.Expr, idx_vars: tuple[ir.Var, ...]
  ) -> tuple[int | None, ir.Expr, ir.Expr] | None:
    """Match ``coord`` as ``start + step * idx_vars[k]`` (with positive const step) or loop-invariant ``start``.

    Returns ``(axis_in_idx_vars_or_None, start, step)`` or ``None`` if non-affine.
    """
    idx_uid_to_pos = {v.uid: k for k, v in enumerate(idx_vars)}
    used = {n.uid for n in ir.walk_expr(coord) if isinstance(n, ir.Var) and n.uid in idx_uid_to_pos}
    if not used:
      return None, coord, ops.ONE
    if len(used) > 1:
      return None
    iv_uid = next(iter(used))
    pos = idx_uid_to_pos[iv_uid]
    iv = idx_vars[pos]
    terms = self._expand_affine_terms(coord, set(idx_uid_to_pos.keys()))
    step_terms: list[ir.Expr] = []
    start_terms: list[ir.Expr] = []
    for t in terms:
      f = self._factor_single_term(t, iv)
      if f is not None:
        if _expr_uses_var(f, set(idx_uid_to_pos.keys())):
          return None
        step_terms.append(f)
      else:
        if _expr_uses_var(t, set(idx_uid_to_pos.keys())):
          return None
        start_terms.append(t)
    if not step_terms:
      return None
    step_e = self._sum_terms(step_terms)
    if isinstance(step_e, ir.Const) and isinstance(step_e.value, int) and int(step_e.value) <= 0:
      return None
    start_e = self._sum_terms(start_terms)
    return pos, start_e, step_e

  def _try_lift_slice_or_overwrite_map(self, s: ir.IndexMap, out: list[ssa.Stmt]) -> bool:
    """Lift a non-ordered ``IndexMap`` writing into an already-tracked buffer (full overwrite or slice target)."""
    if s.ordered:
      return False
    eff_body = _strip_empty_release_scope(s.body)
    if not eff_body or not isinstance(eff_body[-1], ir.Store):
      return False
    last_st = eff_body[-1]
    if last_st.atomic is not None or last_st.buf.uid not in self.buf_states:
      return False
    prefix = eff_body[:-1]
    dest_uid = last_st.buf.uid
    for sub in ir.walk_stmts(prefix):
      if isinstance(
        sub,
        (ir.Store, ir.Alloc, ir.IndexScatter, ir.IndexFilter, ir.IndexExpand, ir.IndexScan, ir.IndexMap, ir.CallSub),
      ):
        return False
      for ex in ir.stmt_exprs(sub):
        if _expr_has_impure_rtcall(ex):
          return False
    if _expr_has_impure_rtcall(last_st.value):
      return False

    st = self.buf_states[dest_uid]
    lvars = {v.uid for v in s.index}
    lifted_shape = tuple(self._lift_expr(d) for d in s.shape)

    # Case A: Full row-major overwrite of `st` (e.g. loop-carried tensor reassignment `h = expr`)
    if (
      len(lifted_shape) == len(st.shape)
      and all(self._same_expr(a, b) for a, b in zip(lifted_shape, st.shape))
      and self._check_row_major_index(last_st.index, s.index, s.shape)
      and _is_const(st.offset, 0)
      and self._is_row_major_contiguous(st)
    ):
      snap = self._snapshot_state()
      body = self._lift_inner_block(prefix, loop_vars=lvars)
      yield_val = self._lift_expr(last_st.value, loop_vars=lvars)
      res_val = self._fresh_ssa(f"{st.buf_var.name}_v", st.current_val.ty)
      map_stmt = ssa.Map(
        shape=lifted_shape,
        indices=s.index,
        body=body,
        results=(res_val,),
        yields=(yield_val,),
        ordered=False,
        parallel=s.parallel,
        schedule_hint=s.schedule_hint if isinstance(s.schedule_hint, ssa.IndexTileHint) else None,
        op_schedule=s.schedule,
        loc=s.loc,
      )
      if any(isinstance(sub, ssa.LegacyStmt) for sub in walk_ssa_stmts(body)):
        self._restore_state(snap)
        return False
      self._sync_for_stmts([map_stmt], out)
      out.append(map_stmt)
      st.current_val = res_val
      st.dirty_ssa = True
      self._dirty_bufs.add(dest_uid)
      if st.is_param and not st.disjoint:
        self._sync_aliasing_params(dest_uid, out)
      return True

    # Case B: Affine slice update into `st` -> `ssa.Map` + `ssa.SetSlice` (positive steps, AD control-flow lifting)
    if not self.lift_control_flow:
      return False
    raw_coords = self._decompose_coords(last_st.index, st, loop_vars=lvars, allow_euclidean=False)
    if raw_coords is None or len(raw_coords) != len(st.shape):
      return False
    parsed: list[tuple[int | None, ir.Expr, ir.Expr]] = []
    seen_axes: set[int] = set()
    for c in raw_coords:
      m = self._try_extract_slice_axis(c, s.index)
      if m is None:
        return False
      pos, start_e, step_e = m
      if pos is not None:
        if pos in seen_axes:
          return False
        seen_axes.add(pos)
      parsed.append((pos, start_e, step_e))
    if len(seen_axes) != len(s.index):
      return False
    # Require map indices to appear in destination axis order so SetSlice source matches directly
    ordered_pos = [p for p, _, _ in parsed if p is not None]
    if ordered_pos != list(range(len(s.index))):
      return False

    snap = self._snapshot_state()
    starts: list[ir.Expr] = []
    stops: list[ir.Expr] = []
    steps: list[ir.Expr] = []
    rhs_shape: list[ir.Expr] = []
    rhs_indices: list[ir.Var] = []
    for pos, start_e, step_e in parsed:
      l_start = self._lift_expr(start_e)
      l_step = self._lift_expr(step_e)
      if pos is None:
        starts.append(l_start)
        stops.append(ops.iadd(l_start, ops.ONE))
        steps.append(ops.ONE)
        rhs_shape.append(ops.ONE)
        rhs_indices.append(ir.Var("sl_d", Int64))
      else:
        if not (isinstance(l_step, ir.Const) and int(l_step.value) > 0):
          self._restore_state(snap)
          return False
        dim_e = lifted_shape[pos]
        starts.append(l_start)
        stops.append(ops.iadd(l_start, dim_e if _is_const(l_step, 1) else ops.imul(dim_e, l_step)))
        steps.append(l_step)
        rhs_shape.append(dim_e)
        rhs_indices.append(s.index[pos])
    body = self._lift_inner_block(prefix, loop_vars=lvars)
    if any(isinstance(sub, ssa.LegacyStmt) for sub in walk_ssa_stmts(body)):
      self._restore_state(snap)
      return False
    yield_val = self._lift_expr(last_st.value, loop_vars=lvars)
    rhs_ty = TensorType(st.buf_var.type.elt, tuple(rhs_shape))
    rhs_val = self._fresh_ssa(f"{st.buf_var.name}_sl", rhs_ty)
    map_stmt = ssa.Map(
      shape=tuple(rhs_shape),
      indices=tuple(rhs_indices),
      body=body,
      results=(rhs_val,),
      yields=(yield_val,),
      ordered=False,
      parallel=s.parallel,
      loc=s.loc,
    )
    new_val = self._fresh_ssa(f"{st.buf_var.name}_v", st.current_val.ty)
    set_stmt = ssa.SetSlice(new_val, st.current_val, tuple(starts), tuple(stops), tuple(steps), rhs_val)
    self._sync_for_stmts([map_stmt, set_stmt], out)
    out.append(map_stmt)
    out.append(set_stmt)
    st.current_val = new_val
    st.dirty_ssa = True
    self._dirty_bufs.add(dest_uid)
    if st.is_param and not st.disjoint:
      self._sync_aliasing_params(dest_uid, out)
    return True

  def _try_lift_if(self, s: ir.If, out: list[ssa.Stmt]) -> bool:
    """Lift a top-level ``ir.If`` into ``ssa.If`` with scalar and tensor ``ssa.Phi``s."""
    for sub in ir.walk_stmts([*s.then, *s.orelse]):
      if isinstance(sub, (ir.Break, ir.Continue)):
        return False
    snap = self._snapshot_state()
    cond = self._lift_expr(s.cond)
    saved_v2s = dict(self.var_to_ssa)
    saved_bufs = {uid: (st.current_val, st.dirty_ssa, st.has_backing_alloc, st) for uid, st in self.buf_states.items()}
    saved_dirty = set(self._dirty_bufs)
    then_out = self._lift_block(s.then)
    then_v2s = dict(self.var_to_ssa)
    then_bufs = {uid: st for uid, st in self.buf_states.items()}

    # Restore to pre-If state before lifting orelse
    self.var_to_ssa = dict(saved_v2s)
    self._dirty_bufs = set(saved_dirty)
    self.buf_states = {
      uid: _BufState(
        buf_var=st.buf_var,
        shape=st.shape,
        offset=st.offset,
        strides=st.strides,
        current_val=cval,
        writable=st.writable,
        is_param=st.is_param,
        disjoint=st.disjoint,
        dirty_ssa=dirty,
        has_backing_alloc=has_alloc,
      )
      for uid, (cval, dirty, has_alloc, st) in saved_bufs.items()
    }
    else_out = self._lift_block(s.orelse)
    else_v2s = dict(self.var_to_ssa)
    else_bufs = {uid: st for uid, st in self.buf_states.items()}

    # Bail out to LegacyStmt if either branch contains unlifted LegacyStmts or Bridge ops
    if any(
      isinstance(st, (ssa.LegacyStmt, ssa.BridgeToBuf, ssa.BridgeFromBuf)) for st in walk_ssa_stmts(then_out)
    ) or any(isinstance(st, (ssa.LegacyStmt, ssa.BridgeToBuf, ssa.BridgeFromBuf)) for st in walk_ssa_stmts(else_out)):
      self._restore_state(snap)
      return False

    # Restore pre-If state and construct Phi nodes for every modified scalar and tensor
    self.var_to_ssa = dict(saved_v2s)
    self._dirty_bufs = set(saved_dirty)
    self.buf_states = {
      uid: _BufState(
        buf_var=st.buf_var,
        shape=st.shape,
        offset=st.offset,
        strides=st.strides,
        current_val=cval,
        writable=st.writable,
        is_param=st.is_param,
        disjoint=st.disjoint,
        dirty_ssa=dirty,
        has_backing_alloc=has_alloc,
      )
      for uid, (cval, dirty, has_alloc, st) in saved_bufs.items()
    }

    phis: list[ssa.Phi] = []
    # 1. Scalar Phis
    for uid in dict.fromkeys([*then_v2s.keys(), *else_v2s.keys()]):
      orig = saved_v2s.get(uid)
      tv = then_v2s.get(uid, orig)
      ev = else_v2s.get(uid, orig)
      if tv is orig and ev is orig:
        continue
      if tv is None or ev is None:
        # Defined in only one branch (local to that branch)
        continue
      if tv.dtype.strong is not ev.dtype.strong:
        self._restore_state(snap)
        return False
      var_obj = self.var_by_uid.get(uid)
      vname = var_obj.name if var_obj is not None else tv.name
      merged = self._fresh_ssa(vname, tv.dtype.strong)
      phis.append(ssa.Phi(merged, tv, ev))
      self.var_to_ssa[uid] = merged

    # 2. Tensor Phis (existing buffers mutated in either branch, or new buf vars assigned in BOTH branches)
    for uid in dict.fromkeys([*then_bufs.keys(), *else_bufs.keys()]):
      orig_entry = saved_bufs.get(uid)
      orig_val = orig_entry[0] if orig_entry is not None else None
      tst = then_bufs.get(uid)
      est = else_bufs.get(uid)
      tv = tst.current_val if tst is not None else orig_val
      ev = est.current_val if est is not None else orig_val
      if tv is orig_val and ev is orig_val:
        continue
      if tv is None or ev is None:
        # Buffer allocated purely inside one branch and not merged
        continue
      assert isinstance(tv.ty, TensorType) and isinstance(ev.ty, TensorType)
      if not tv.ty.same_type(ev.ty):
        self._restore_state(snap)
        return False
      ref_st = tst if tst is not None else est
      assert ref_st is not None
      merged = self._fresh_ssa(ref_st.buf_var.name, tv.ty)
      phis.append(ssa.Phi(merged, tv, ev))
      self.buf_states[uid] = _BufState(
        buf_var=ref_st.buf_var,
        shape=tv.ty.shape,
        offset=ops.ZERO,
        strides=_row_major_strides(tv.ty.shape),
        current_val=merged,
        writable=True,
        is_param=orig_entry[3].is_param if orig_entry is not None else False,
        disjoint=orig_entry[3].disjoint if orig_entry is not None else True,
        dirty_ssa=True,
        has_backing_alloc=orig_entry[2] if orig_entry is not None else False,
      )
      self._dirty_bufs.add(uid)

    if_stmt = ssa.If(cond, then_out, else_out, tuple(phis))
    self._sync_for_stmts([if_stmt], out)
    out.append(if_stmt)
    return True

  def _find_loop_carried(self, stmts: list[ir.Stmt]) -> tuple[list[ir.Var], list[int]]:
    """Find outer scalar vars and tracked buffer uids written anywhere inside ``stmts``."""
    scalar_carries: list[ir.Var] = []
    seen_s: set[int] = set()
    buf_carries: list[int] = []
    seen_b: set[int] = set()
    param_scalar_uids = {p.uid for p in self.fn.params if isinstance(p, ir.Var)}
    for sub in ir.walk_stmts(stmts):
      if isinstance(sub, ir.Assign):
        if isinstance(sub.value, ir.Var) and sub.value.uid == sub.var.uid:
          continue
        if isinstance(sub.var.type, BufType):
          if sub.var.uid in self.gc_keep_bufs:
            continue
          if sub.var.uid in self.buf_states and sub.var.uid not in seen_b:
            seen_b.add(sub.var.uid)
            buf_carries.append(sub.var.uid)
        else:
          if sub.var.uid in self.pure_int_aliases:
            continue
          if (sub.var.uid in self.var_to_ssa or sub.var.uid in param_scalar_uids) and sub.var.uid not in seen_s:
            seen_s.add(sub.var.uid)
            scalar_carries.append(sub.var)
      elif isinstance(sub, ir.Store):
        if sub.buf.uid in self.buf_states and sub.buf.uid not in seen_b:
          seen_b.add(sub.buf.uid)
          buf_carries.append(sub.buf.uid)
      elif isinstance(sub, ir.IndexScatter):
        for u in sub.updates:
          if u.buf.uid in self.buf_states and u.buf.uid not in seen_b:
            seen_b.add(u.buf.uid)
            buf_carries.append(u.buf.uid)
    return scalar_carries, buf_carries

  def _try_lift_for_range(self, s: ir.ForRange, out: list[ssa.Stmt]) -> bool:
    """Lift a structured ``ir.ForRange`` into ``ssa.ForRange`` with explicit ``LoopCarry``s."""
    if _has_direct_loop_jump(s.body):
      return False
    snap = self._snapshot_state()
    l_start = self._lift_expr(s.start)
    l_stop = self._lift_expr(s.stop)
    l_step = self._lift_expr(s.step)

    scalar_vars, buf_uids = self._find_loop_carried(s.body)
    carry_specs: list[tuple[str, int, ir.Expr, ssa.Val]] = []
    for v in scalar_vars:
      if v.uid == s.var.uid:
        continue
      init_e: ir.Expr = self.var_to_ssa.get(v.uid, v)
      iter_arg = self._fresh_ssa(f"{v.name}_iter", v.type.strong)
      self.var_to_ssa[v.uid] = iter_arg
      carry_specs.append(("s", v.uid, init_e, iter_arg))
    for buid in buf_uids:
      st = self.buf_states[buid]
      init_v = st.current_val
      iter_arg = self._fresh_ssa(f"{st.buf_var.name}_iter", init_v.ty)
      st.current_val = iter_arg
      carry_specs.append(("b", buid, init_v, iter_arg))

    lifted_body = self._lift_block(s.body)
    if any(isinstance(st, (ssa.LegacyStmt, ssa.BridgeToBuf, ssa.BridgeFromBuf)) for st in walk_ssa_stmts(lifted_body)):
      self._restore_state(snap)
      return False

    carries: list[ssa.LoopCarry] = []
    new_scalars: dict[int, ssa.Val] = {}
    new_bufs: dict[int, ssa.Val] = {}
    for kind, uid, init_e, iter_arg in carry_specs:
      if kind == "s":
        next_v = self.var_to_ssa[uid]
        res_v = self._fresh_ssa(iter_arg.name.removesuffix("_iter"), iter_arg.ty)
        carries.append(ssa.LoopCarry(init_e, iter_arg, next_v, res_v))
        new_scalars[uid] = res_v
      else:
        next_v = self.buf_states[uid].current_val
        assert isinstance(iter_arg.ty, TensorType) and isinstance(next_v.ty, TensorType)
        if not iter_arg.ty.same_type(next_v.ty):
          if iter_arg.ty.elt == next_v.ty.elt and iter_arg.ty.rank > 0 and next_v.ty.rank > 0:
            # Verify loop-invariant shape dynamically via Check + identity/reshape Map
            # (e.g. `h = np.tanh(h @ w @ w.T)` where `h_n1 == w_n0` is checked in the body,
            # `out = out + x[i : i + out.shape[0]]`, or flat `np.zeros((F, M))` updated by 2D matmul).
            # Guard: ensure every iter_arg dim is defined outside the loop (not a loop-carried dim!).
            carry_var_uids = {v.uid for v in scalar_vars}
            carry_ssa_uids = {ia.uid for _, _, _, ia in carry_specs}
            dims_invar = all(
              not any(
                (isinstance(n, ir.Var) and n.uid in carry_var_uids)
                or (isinstance(n, ssa.Val) and n.uid in carry_ssa_uids)
                for n in walk_ssa_expr(d)
              )
              for d in iter_arg.ty.shape
            )
            if not dims_invar:
              self._restore_state(snap)
              return False
            if iter_arg.ty.rank == next_v.ty.rank:
              for d_it, d_nx in zip(iter_arg.ty.shape, next_v.ty.shape):
                if not self._same_expr(d_it, d_nx):
                  lifted_body.append(
                    ssa.Check(
                      ops.cmp("eq", d_it, d_nx),
                      ir.ErrorInfo("ValueError", "loop-carried array shape changed ({0} vs {1})"),
                      (d_it, d_nx),
                    )
                  )
              cast_idxs = tuple(ir.Var(f"lc_{k}", Int64) for k in range(iter_arg.ty.rank))
              fixed_next = self._fresh_ssa(f"{next_v.name}_shp", iter_arg.ty)
              lifted_body.append(
                ssa.Map(
                  shape=iter_arg.ty.shape,
                  indices=cast_idxs,
                  body=[],
                  results=(fixed_next,),
                  yields=(TensorGet(next_v, cast_idxs),),
                  ordered=False,
                  parallel=True,
                )
              )
              next_v = fixed_next
            elif iter_arg.ty.rank == 1:
              next_total: ir.Expr = next_v.ty.shape[0]
              for d in next_v.ty.shape[1:]:
                next_total = ops.imul(next_total, d)
              if not self._same_expr(iter_arg.ty.shape[0], next_total):
                lifted_body.append(
                  ssa.Check(
                    ops.cmp("eq", iter_arg.ty.shape[0], next_total),
                    ir.ErrorInfo("ValueError", "loop-carried array size changed ({0} vs {1})"),
                    (iter_arg.ty.shape[0], next_total),
                  )
                )
              flat_i = ir.Var("lc_f", Int64)
              rem: ir.Expr = flat_i
              rev_coords: list[ir.Expr] = []
              for d in reversed(next_v.ty.shape[1:]):
                rev_coords.append(ops.imod(rem, d))
                rem = ops.idiv(rem, d)
              rev_coords.append(rem)
              unravel_coords = tuple(reversed(rev_coords))
              fixed_next = self._fresh_ssa(f"{next_v.name}_flat", iter_arg.ty)
              lifted_body.append(
                ssa.Map(
                  shape=iter_arg.ty.shape,
                  indices=(flat_i,),
                  body=[],
                  results=(fixed_next,),
                  yields=(TensorGet(next_v, unravel_coords),),
                  ordered=False,
                  parallel=True,
                )
              )
              next_v = fixed_next
            else:
              self._restore_state(snap)
              return False
          else:
            self._restore_state(snap)
            return False
        res_v = self._fresh_ssa(iter_arg.name.removesuffix("_iter"), iter_arg.ty)
        carries.append(ssa.LoopCarry(init_e, iter_arg, next_v, res_v))
        new_bufs[uid] = res_v

    # Restore pre-loop bindings (so loop-local defs don't leak) and apply carry results
    self._restore_state(snap)
    for uid, rv in new_scalars.items():
      self.var_to_ssa[uid] = rv
    for buid, rv in new_bufs.items():
      st = self.buf_states[buid]
      st.current_val = rv
      st.dirty_ssa = True
      self._dirty_bufs.add(buid)

    loop_stmt = ssa.ForRange(
      var=s.var,
      start=l_start,
      stop=l_stop,
      step=l_step,
      body=lifted_body,
      simd=s.simd,
      reduction=s.reduction,
      scope=None,
      carries=tuple(carries),
    )
    self._sync_for_stmts([loop_stmt], out)
    out.append(loop_stmt)
    return True

  def _try_lift_while(self, s: ir.While, out: list[ssa.Stmt]) -> bool:
    """Lift a structured ``ir.While`` (prefix cond_body + top break-check + body) into ``ssa.While``."""
    # Find the leading break-guard statement: `If(exit_cond, [ReleaseScope?, Break()], [])` or `If(stay_cond, [], [ReleaseScope?, Break()])`
    break_idx = -1
    stay_cond_raw: ir.Expr | None = None
    for k, st in enumerate(s.body):
      if isinstance(st, ir.If):
        then_core = [x for x in st.then if not isinstance(x, ir.ReleaseScope)]
        else_core = [x for x in st.orelse if not isinstance(x, ir.ReleaseScope)]
        if len(then_core) == 1 and isinstance(then_core[0], ir.Break) and not else_core:
          break_idx = k
          stay_cond_raw = ops.lnot(st.cond)
          break
        if len(else_core) == 1 and isinstance(else_core[0], ir.Break) and not then_core:
          break_idx = k
          stay_cond_raw = st.cond
          break
    raw_cond_body = s.body[:break_idx] if break_idx >= 0 else []
    raw_loop_body = s.body[break_idx + 1 :] if break_idx >= 0 else []
    has_extra_br = (
      break_idx < 0
      or stay_cond_raw is None
      or any(isinstance(sub, (ir.Break, ir.Continue)) for sub in ir.walk_stmts([*raw_cond_body, *raw_loop_body]))
    )
    extra_cont_var: ir.Var | None = None
    if has_extra_br:
      # Only desugar multi-break While loops when all loop-carried state is non-float (e.g. hash probe).
      # Float-modifying loops with break/continue must stay unlifted so AD rejects them cleanly.
      sv_chk, bv_chk = self._find_loop_carried(s.body)
      if bv_chk or any(isinstance(v.type, ScalarType) and v.type.kind == "f" for v in sv_chk):
        return False
      extra_cont_var = ir.Var("_wcont", Bool)
      desugared = _desugar_while_breaks(s.body, extra_cont_var)
      if desugared is None:
        return False
      raw_cond_body = []
      stay_cond_raw = extra_cont_var
      raw_loop_body = desugared

    snap = self._snapshot_state()
    scalar_vars, buf_uids = self._find_loop_carried([*raw_cond_body, *raw_loop_body])
    carry_specs: list[tuple[str, int, ir.Expr, ssa.Val]] = []
    if extra_cont_var is not None:
      c_iter = self._fresh_ssa("_wcont_witer", Bool)
      self.var_to_ssa[extra_cont_var.uid] = c_iter
      self.var_by_uid[extra_cont_var.uid] = extra_cont_var
      carry_specs.append(("s", extra_cont_var.uid, ir.Const(True, Bool), c_iter))
    for v in scalar_vars:
      if extra_cont_var is not None and v.uid == extra_cont_var.uid:
        continue
      init_e: ir.Expr = self.var_to_ssa.get(v.uid, v)
      iter_arg = self._fresh_ssa(f"{v.name}_witer", v.type.strong)
      self.var_to_ssa[v.uid] = iter_arg
      carry_specs.append(("s", v.uid, init_e, iter_arg))
    for buid in buf_uids:
      st = self.buf_states[buid]
      init_v = st.current_val
      iter_arg = self._fresh_ssa(f"{st.buf_var.name}_witer", init_v.ty)
      st.current_val = iter_arg
      carry_specs.append(("b", buid, init_v, iter_arg))

    lifted_cond_body = self._lift_block(raw_cond_body)
    lifted_cond = self._lift_expr(stay_cond_raw)
    lifted_body = self._lift_block(raw_loop_body)
    if any(
      isinstance(st, (ssa.LegacyStmt, ssa.BridgeToBuf, ssa.BridgeFromBuf))
      for st in walk_ssa_stmts([*lifted_cond_body, *lifted_body])
    ):
      self._restore_state(snap)
      return False

    carries: list[ssa.LoopCarry] = []
    new_scalars: dict[int, ssa.Val] = {}
    new_bufs: dict[int, ssa.Val] = {}
    for kind, uid, init_e, iter_arg in carry_specs:
      if kind == "s":
        next_v = self.var_to_ssa[uid]
        res_v = self._fresh_ssa(iter_arg.name.removesuffix("_witer"), iter_arg.ty)
        carries.append(ssa.LoopCarry(init_e, iter_arg, next_v, res_v))
        if extra_cont_var is None or uid != extra_cont_var.uid:
          new_scalars[uid] = res_v
      else:
        next_v = self.buf_states[uid].current_val
        assert isinstance(iter_arg.ty, TensorType) and isinstance(next_v.ty, TensorType)
        if not iter_arg.ty.same_type(next_v.ty):
          self._restore_state(snap)
          return False
        res_v = self._fresh_ssa(iter_arg.name.removesuffix("_witer"), iter_arg.ty)
        carries.append(ssa.LoopCarry(init_e, iter_arg, next_v, res_v))
        new_bufs[uid] = res_v

    self._restore_state(snap)
    for uid, rv in new_scalars.items():
      self.var_to_ssa[uid] = rv
    for buid, rv in new_bufs.items():
      st = self.buf_states[buid]
      st.current_val = rv
      st.dirty_ssa = True
      self._dirty_bufs.add(buid)

    while_stmt = ssa.While(
      body=lifted_body,
      scope=None,
      cond=lifted_cond,
      cond_body=lifted_cond_body,
      carries=tuple(carries),
    )
    self._sync_for_stmts([while_stmt], out)
    out.append(while_stmt)
    return True

  def _try_lift_ad_hook_callsub(self, s: ir.CallSub, out: list[ssa.Stmt]) -> bool:
    """Lift a synthetic ``ir.CallSub`` registered in ``fn._ssa_ad_hooks`` into ``ssa.Checkpoint`` or ``ssa.CustomAD``."""
    hook = self.ad_hooks.get(s.sub_idx)
    if hook is None:
      return False
    sub_fn = self.fn.subfunctions[s.sub_idx]
    kind = hook[0]

    # Map subfunction params to outer SSA values/expressions from s.args
    sub_lifter = _Lifter(sub_fn)
    sub_body: list[ssa.Stmt] = []
    arg_pos = 0
    inputs_ssa: list[ssa.Val | ir.Expr] = []
    for p in sub_fn.params:
      if isinstance(p, ir.ArrayParam):
        # CallSub passes (buf, offset, *shape, *strides) or just buf in hook convention
        buf_arg = s.args[arg_pos]
        arg_pos += 1
        off_arg = self._lift_expr(s.args[arg_pos])
        arg_pos += 1
        shp_args = tuple(self._lift_expr(s.args[arg_pos + k]) for k in range(len(p.shape)))
        arg_pos += len(p.shape)
        if p.strides is not None:
          str_args = tuple(self._lift_expr(s.args[arg_pos + k]) for k in range(len(p.strides)))
          arg_pos += len(p.strides)
        else:
          str_args = _row_major_strides(shp_args)
        assert isinstance(buf_arg, ir.Var) and buf_arg.uid in self.buf_states
        outer_st = self.buf_states[buf_arg.uid]
        outer_val = outer_st.current_val
        if isinstance(outer_val.ty, TensorType) and len(shp_args) != outer_val.ty.rank:
          # Materialize rank-reshaped view (e.g. 4D -> 3D in block_sparse_attention or 2D -> 1D ravel)
          # as a clean ssa.Map matching shp_args so inner TensorGets have exact rank!
          r_idxs = tuple(ir.Var(f"rs_{k}", Int64) for k in range(len(shp_args)))
          flat_e: ir.Expr = off_arg
          for iv_r, st_r in zip(r_idxs, str_args):
            term_r = iv_r if _is_const(st_r, 1) else ops.imul(iv_r, st_r)
            flat_e = term_r if _is_const(flat_e, 0) else ops.iadd(flat_e, term_r)
          dec = self._decompose_coords(flat_e, outer_st, loop_vars={v.uid for v in r_idxs}, allow_euclidean=True)
          if dec is not None and len(dec) == outer_val.ty.rank:
            l_dec = tuple(self._lift_expr(c, loop_vars={v.uid for v in r_idxs}) for c in dec)
            r_ty = TensorType(outer_val.ty.dtype, shp_args)
            r_val = self._fresh_ssa(f"{p.buf.name}_rs", r_ty)
            out.append(
              ssa.Map(
                shape=shp_args,
                indices=r_idxs,
                body=[],
                results=(r_val,),
                yields=(TensorGet(outer_val, l_dec),),
                ordered=False,
                parallel=True,
              )
            )
            outer_val = r_val
            off_arg = ops.ZERO
            str_args = _row_major_strides(shp_args)
        inputs_ssa.append(outer_val)
        sub_lifter.buf_states[p.buf.uid] = _BufState(
          buf_var=p.buf,
          shape=shp_args,
          offset=off_arg,
          strides=str_args,
          current_val=outer_val,
          writable=False,
          is_param=True,
          disjoint=True,
          dirty_ssa=True,
          has_backing_alloc=False,
        )
        sub_lifter._dirty_bufs.add(p.buf.uid)
        # Map offset/shape/stride ir.Vars of sub_fn to outer lifted exprs
        if isinstance(off_arg, ssa.Val):
          sub_lifter.var_to_ssa[p.offset.uid] = off_arg
        else:
          sub_lifter.var_subst[p.offset.uid] = off_arg
          sub_lifter.single_assigns[p.offset.uid] = off_arg
        for sv, sa in zip(p.shape, shp_args):
          if isinstance(sa, ssa.Val):
            sub_lifter.var_to_ssa[sv.uid] = sa
          else:
            sub_lifter.var_subst[sv.uid] = sa
            sub_lifter.single_assigns[sv.uid] = sa
        if p.strides is not None:
          for sv, sa in zip(p.strides, str_args):
            if isinstance(sa, ssa.Val):
              sub_lifter.var_to_ssa[sv.uid] = sa
            else:
              sub_lifter.var_subst[sv.uid] = sa
              sub_lifter.single_assigns[sv.uid] = sa
      else:
        a_lifted = self._lift_expr(s.args[arg_pos])
        arg_pos += 1
        inputs_ssa.append(a_lifted)
        if isinstance(a_lifted, ssa.Val):
          sub_lifter.var_to_ssa[p.uid] = a_lifted
        elif isinstance(p.type, ScalarType) and p.type.kind == "f":
          c_val = sub_lifter._fresh_ssa(p.name, p.type.strong)
          sub_body.append(ssa.Const(c_val, a_lifted))
          sub_lifter.var_to_ssa[p.uid] = c_val
        else:
          sub_lifter.var_subst[p.uid] = a_lifted
          sub_lifter.single_assigns[p.uid] = a_lifted

    sub_body.extend(sub_lifter._lift_block(sub_fn.body))
    # Extract yields from sub_fn.results (preserving true logical ArrayResult shape!)
    # If any shape dimension is an inner ssa.Val defined inside sub_body (e.g. k = min(m, n) in SVD),
    # export it as an extra scalar residual so outer scopes can reference it cleanly!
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
        r_shape = tuple(_export_dim(sub_lifter._lift_expr(d)) for d in r.shape)
        if r.buf.uid in sub_lifter.buf_states:
          y_val = sub_lifter.buf_states[r.buf.uid].current_val
        else:
          y_val = sub_lifter._fresh_ssa(
            f"{r.buf.name}_r", TensorType(r.elt, tuple(sub_lifter._lift_expr(d) for d in r.shape))
          )
          sub_body.append(
            ssa.BridgeFromBuf(
              y_val,
              r.buf,
              offset=sub_lifter._lift_expr(r.offset),
              strides=_row_major_strides(tuple(sub_lifter._lift_expr(d) for d in r.shape)),
              writable=False,
            )
          )
        yields.append(y_val)
        out_shapes.append(r_shape)
      else:
        yields.append(sub_lifter._lift_expr(r))
        out_shapes.append(None)

    # Create outer SSA result Vals and bind s.outs in self.var_to_ssa / self.buf_states
    outer_vals: list[ssa.Val] = []
    for ov, y, shp in zip(s.outs, yields, out_shapes):
      if isinstance(ov.type, BufType):
        assert isinstance(y, ssa.Val) and isinstance(y.ty, TensorType) and shp is not None
        rv = self._fresh_ssa(ov.name, TensorType(y.dtype, shp))
        outer_vals.append(rv)
        self.buf_states[ov.uid] = _BufState(
          buf_var=ov,
          shape=shp,
          offset=ops.ZERO,
          strides=_row_major_strides(shp),
          current_val=rv,
          writable=True,
          is_param=False,
          disjoint=True,
          dirty_ssa=True,
          has_backing_alloc=False,
        )
        self._dirty_bufs.add(ov.uid)
      else:
        rv = self._fresh_ssa(ov.name, ov.type.strong)
        outer_vals.append(rv)
        self.var_to_ssa[ov.uid] = rv

    if kind == "checkpoint":
      stmt: ssa.Stmt = ssa.Checkpoint(
        body=sub_body, results=tuple([*outer_vals, *extra_res_vals]), yields=tuple([*yields, *extra_res_yields])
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
    self._sync_for_stmts([stmt], out)
    out.append(stmt)
    return True

  def _lift_block(self, block: list[ir.Stmt]) -> list[ssa.Stmt]:
    out: list[ssa.Stmt] = []
    i = 0
    n = len(block)
    while i < n:
      s = block[i]

      # Skip empty or fully-lifted ReleaseScope
      if isinstance(s, ir.ReleaseScope):
        if not s.scope.owned or all(
          (v.uid in self.buf_states and v.uid not in self.legacy_bufs) or v.uid in self.gc_keep_bufs
          for v in s.scope.owned
        ):
          i += 1
          continue

      # Skip Release of write-only GC retention buffer slots (e.g. loop-carried `keep_*`)
      if isinstance(s, ir.Release) and s.var.uid in self.gc_keep_bufs:
        i += 1
        continue

      # Skip Incref for tracked SSA buffers (re-emitted cleanly by bufferize)
      if isinstance(s, ir.Incref) and isinstance(s.buf, ir.Var):
        if s.buf.uid in self.buf_states and s.buf.uid not in self.legacy_bufs:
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

        # 2. Alloc(s) + IndexScan -> 1D ssa.Recur (single- or multi-carry)
        m_scan = self._try_match_alloc_scan(block, i)
        if m_scan is not None:
          end_idx, allocs, setup, sc, _ = m_scan
          for st in setup:
            assert isinstance(st, ir.Assign)
            val = self._lift_expr(st.value)
            self._sync_for_expr(val, out)
            self._emit_scalar_const(st.var, val, out)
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
          res_vals: list[ssa.Val] = []
          field_types: list = []
          for a_st in allocs:
            res_ty = TensorType(a_st.var.type.elt, (lifted_n,))
            rv = self._fresh_ssa(a_st.var.name, res_ty)
            self.val_to_ir_var[rv.uid] = a_st.var
            res_vals.append(rv)
            field_types.append(a_st.var.type.elt)
          inits_list = [lfold.init, *(c.init for c in lfold.carries)]
          if all(x is not None for x in inits_list):
            init_regs = (RecurInitRegion(tuple(x for x in inits_list if x is not None)),)
          else:
            init_regs = ()
          scan_stmt = ssa.Recur(
            shape=(lifted_n,),
            indices=(sc.index,),
            offsets=((-1,),),
            fields=tuple(field_types),
            init_regions=init_regs,
            step_body=body,
            results=tuple(res_vals),
            band=None,
            scan_fold=lfold,
            parallel=sc.parallel,
            schedule_hint=sc.schedule_hint if isinstance(sc.schedule_hint, ssa.IndexTileHint) else None,
            op_schedule=sc.schedule,
            loc=sc.loc,
          )
          self._sync_for_stmts([scan_stmt], out)
          out.append(scan_stmt)
          for a_st, rv in zip(allocs, res_vals):
            self.buf_states[a_st.var.uid] = _BufState(
              buf_var=a_st.var,
              shape=(lifted_n,),
              offset=ops.ZERO,
              strides=(ops.ONE,),
              current_val=rv,
              writable=True,
              is_param=False,
              disjoint=True,
              dirty_ssa=True,
              has_backing_alloc=False,
            )
            self._dirty_bufs.add(a_st.var.uid)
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
          schedule_hint=s.schedule_hint if isinstance(s.schedule_hint, ssa.IndexTileHint) else None,
          op_schedule=s.schedule,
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
          schedule_hint=s.schedule_hint if isinstance(s.schedule_hint, ssa.IndexTileHint) else None,
          op_schedule=s.schedule,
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
          schedule_hint=s.schedule_hint if isinstance(s.schedule_hint, ssa.IndexTileHint) else None,
          op_schedule=s.schedule,
          loc=s.loc,
        )
        self._sync_for_stmts([wf_stmt], out)
        out.append(wf_stmt)
        i += 1
        continue

      # 8. IndexScatter -> ssa.Scatter (supports 1D & N-D destination coord decomposition!)
      if isinstance(s, ir.IndexScatter) and all(u.buf.uid in self.buf_states for u in s.updates):
        scatter_buf_uids = {u.buf.uid for u in s.updates}
        fold_extra_exprs = [
          ex
          for u in s.updates
          if u.fold is not None
          for ex in (
            u.fold.combined,
            *(c.combined for c in u.fold.carries),
            *(e for sub in ir.walk_stmts(u.fold.combine) for e in ir.stmt_exprs(sub)),
          )
        ]
        reads_own_dest = any(
          _expr_uses_var(ex, scatter_buf_uids) for sub in ir.walk_stmts(s.body) for ex in ir.stmt_exprs(sub)
        ) or any(
          _expr_uses_var(ex, scatter_buf_uids)
          for ex in (
            s.target,
            *(() if s.where is None else (s.where,)),
            *(u.value for u in s.updates),
            *fold_extra_exprs,
          )
        )
        if not reads_own_dest:
          lvars = {v.uid for v in s.index}
          st0 = self.buf_states[s.updates[0].buf.uid]
          raw_coords = self._decompose_coords(s.target, st0, loop_vars=lvars)
          all_same_rank = raw_coords is not None and all(
            len(self.buf_states[u.buf.uid].shape) == len(raw_coords) for u in s.updates
          )
          if all_same_rank and raw_coords is not None:
            lifted_shape = tuple(self._lift_expr(d) for d in s.shape)
            lifted_dsize = self._lift_expr(s.dest_size)
            body = self._lift_inner_block(s.body, loop_vars=lvars)
            dests = tuple(self._lift_expr(c, loop_vars=lvars) for c in raw_coords)
            where = None if s.where is None else self._lift_expr(s.where, loop_vars=lvars)
            updates: list[ssa.ScatterUpdate] = []
            init_ts: list[ssa.Val] = []
            res_ts: list[ssa.Val] = []
            has_assign = any(u.op == "assign" for u in s.updates)
            has_ordered_fold = any(not (u.associative and u.commutative) for u in s.updates)
            ordered = has_assign or has_ordered_fold
            for u in s.updates:
              st = self.buf_states[u.buf.uid]
              uval = self._lift_expr(u.value, loop_vars=lvars)
              ufold = (
                None
                if u.fold is None
                else self._lift_fold(
                  u.fold,
                  loop_vars=lvars
                  | {u.fold.a.uid, u.fold.b.uid}
                  | {uid for c in u.fold.carries for uid in (c.a.uid, c.b.uid)},
                  hoist_block=None,
                  loop_shape=None,
                  loop_indices=None,
                  slice_cache=None,
                )
              )
              updates.append(ssa.ScatterUpdate(uval, u.op, ufold, u.associative, u.commutative))
              init_ts.append(st.current_val)
              rt = self._fresh_ssa(f"{u.buf.name}_sc", st.current_val.ty)
              self.val_to_ir_var[rt.uid] = u.buf
              res_ts.append(rt)
            sc_stmt = ssa.Scatter(
              shape=lifted_shape,
              indices=s.index,
              updates=tuple(updates),
              dests=dests,
              init_tensor=init_ts[0] if len(init_ts) == 1 else tuple(init_ts),
              result=res_ts[0] if len(res_ts) == 1 else tuple(res_ts),
              where=where,
              ordered=ordered,
              body=body,
              dest_size=lifted_dsize,
              parallel=s.parallel and not ordered,
              schedule_hint=s.schedule_hint if isinstance(s.schedule_hint, ssa.IndexTileHint) else None,
              op_schedule=s.schedule,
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
            and not any(
              isinstance(sub, (ir.Store, ir.Alloc, ir.IndexScatter, ir.CallSub)) for sub in ir.walk_stmts(prefix)
            )
          ):
            st = self.buf_states[last_st.buf.uid]
            lvars = {v.uid for v in s.index}
            raw_coords = self._decompose_coords(last_st.index, st, loop_vars=lvars)
            if raw_coords is not None and len(raw_coords) == len(st.shape):
              lifted_shape = tuple(self._lift_expr(d) for d in s.shape)
              body = self._lift_inner_block(prefix, loop_vars=lvars)
              dests = tuple(self._lift_expr(c, loop_vars=lvars) for c in raw_coords)
              val = self._lift_expr(last_st.value, loop_vars=lvars)
              rt = self._fresh_ssa(f"{last_st.buf.name}_asgn", st.current_val.ty)
              self.val_to_ir_var[rt.uid] = last_st.buf
              dsize: ir.Expr = st.shape[0] if st.shape else ops.ONE
              for d in st.shape[1:]:
                dsize = ops.imul(dsize, d)
              asgn_stmt = ssa.Scatter(
                shape=lifted_shape,
                indices=s.index,
                updates=(ssa.ScatterUpdate(val, "assign"),),
                dests=dests,
                init_tensor=st.current_val,
                result=rt,
                where=None,
                ordered=True,
                body=body,
                dest_size=dsize,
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

      # 9b. Non-ordered IndexMap: check-only, full overwrite / SetSlice, or general single-Store -> ssa.Scatter(op="assign")
      if isinstance(s, ir.IndexMap) and not s.ordered:
        eff_body_9b = _strip_empty_release_scope(s.body)
        if (
          eff_body_9b
          and not any(
            isinstance(
              sub,
              (
                ir.Store,
                ir.Alloc,
                ir.IndexScatter,
                ir.IndexFilter,
                ir.IndexExpand,
                ir.IndexScan,
                ir.IndexMap,
                ir.IndexTile,
                ir.IndexWavefront,
                ir.CallSub,
                ir.ForRange,
                ir.While,
                ir.If,
              ),
            )
            for sub in ir.walk_stmts(eff_body_9b)
          )
          and not any(_expr_has_impure_rtcall(ex) for sub in ir.walk_stmts(eff_body_9b) for ex in ir.stmt_exprs(sub))
        ):
          snap_ck = self._snapshot_state()
          lvars_ck = {v.uid for v in s.index}
          lifted_shape_ck = tuple(self._lift_expr(d) for d in s.shape)
          body_ck = self._lift_inner_block(eff_body_9b, loop_vars=lvars_ck)
          if not any(isinstance(sub, ssa.LegacyStmt) for sub in walk_ssa_stmts(body_ck)):
            ck_map = ssa.Map(
              shape=lifted_shape_ck,
              indices=s.index,
              body=body_ck,
              results=(),
              yields=(),
              ordered=False,
              parallel=s.parallel,
              loc=s.loc,
            )
            self._sync_for_stmts([ck_map], out)
            out.append(ck_map)
            i += 1
            continue
          self._restore_state(snap_ck)
        if self._try_lift_slice_or_overwrite_map(s, out):
          i += 1
          continue
        if self.lift_control_flow and eff_body_9b and isinstance(eff_body_9b[-1], ir.Store):
          last_st = eff_body_9b[-1]
          prefix = eff_body_9b[:-1]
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
            and not any(
              isinstance(sub, (ir.Store, ir.Alloc, ir.IndexScatter, ir.CallSub)) for sub in ir.walk_stmts(prefix)
            )
            and not _expr_has_impure_rtcall(last_st.value)
            and not any(_expr_has_impure_rtcall(ex) for sub in ir.walk_stmts(prefix) for ex in ir.stmt_exprs(sub))
          ):
            st = self.buf_states[last_st.buf.uid]
            lvars = {v.uid for v in s.index}
            raw_coords = self._decompose_coords(last_st.index, st, loop_vars=lvars)
            if raw_coords is not None and len(raw_coords) == len(st.shape):
              snap_sc = self._snapshot_state()
              lifted_shape = tuple(self._lift_expr(d) for d in s.shape)
              body = self._lift_inner_block(prefix, loop_vars=lvars)
              if not any(isinstance(sub, ssa.LegacyStmt) for sub in walk_ssa_stmts(body)):
                dests = tuple(self._lift_expr(c, loop_vars=lvars) for c in raw_coords)
                val = self._lift_expr(last_st.value, loop_vars=lvars)
                rt = self._fresh_ssa(f"{last_st.buf.name}_asgn", st.current_val.ty)
                self.val_to_ir_var[rt.uid] = last_st.buf
                dsize: ir.Expr = st.shape[0] if st.shape else ops.ONE
                for d in st.shape[1:]:
                  dsize = ops.imul(dsize, d)
                asgn_stmt = ssa.Scatter(
                  shape=lifted_shape,
                  indices=s.index,
                  updates=(ssa.ScatterUpdate(val, "assign"),),
                  dests=dests,
                  init_tensor=st.current_val,
                  result=rt,
                  where=None,
                  ordered=True,
                  body=body,
                  dest_size=dsize,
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
              self._restore_state(snap_sc)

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

      # 11b-11d. Structured control-flow lifting (If / ForRange / While) — enabled for SSA AD
      if self.lift_control_flow:
        if isinstance(s, ir.If):
          if self._try_lift_if(s, out):
            i += 1
            continue

        if isinstance(s, ir.ForRange):
          if self._try_lift_for_range(s, out):
            i += 1
            continue

        if isinstance(s, ir.While):
          if self._try_lift_while(s, out):
            i += 1
            continue

      # 12. StopGrad markers, buffer-alias Assign, and pure scalar Assign -> ssa.StopGrad / ssa.Const
      if isinstance(s, ir.Assign):
        if isinstance(s.value, ir.RtCall) and s.value.name == "__pk_stop_grad" and len(s.value.args) == 1:
          arg = self._lift_expr(s.value.args[0])
          self._sync_for_expr(arg, out)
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
          self.buf_states[s.var.uid] = _BufState(
            buf_var=s.var,
            shape=src_st.shape,
            offset=src_st.offset,
            strides=src_st.strides,
            current_val=sg_val,
            writable=False,
            is_param=False,
            disjoint=True,
            dirty_ssa=True,
            has_backing_alloc=False,
          )
          self._dirty_bufs.add(s.var.uid)
          i += 1
          continue
        if isinstance(s.var.type, BufType) and s.var.uid in self.gc_keep_bufs:
          i += 1
          continue
        if isinstance(s.value, ir.Var) and s.value.uid == s.var.uid:
          i += 1
          continue
        if (
          self.lift_control_flow
          and isinstance(s.var.type, BufType)
          and isinstance(s.value, ir.Var)
          and s.value.uid in self.buf_states
        ):
          src_st = self.buf_states[s.value.uid]
          existing = self.buf_states.get(s.var.uid)
          if existing is not None:
            # Loop-carried buffer reassignment (e.g. `h = arr_35`): preserve existing descriptor vars!
            existing.current_val = src_st.current_val
            existing.dirty_ssa = True
            self._dirty_bufs.add(s.var.uid)
          else:
            # Check for elaborator's array-phi descriptor block immediately following:
            # Assign(h_off, off), Assign(h_n0, n0), ..., Assign(h_s0, s0), ...
            rank = len(src_st.shape)
            desc_off: ir.Expr = src_st.offset
            desc_strides: tuple[ir.Expr, ...] = src_st.strides
            if i + 1 + 1 + 2 * rank <= n:
              cand = block[i + 1 : i + 1 + 1 + 2 * rank]
              if all(isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType) for st in cand):
                off_st = cand[0]
                n_sts = cand[1 : 1 + rank]
                s_sts = cand[1 + rank : 1 + 2 * rank]
                assert isinstance(off_st, ir.Assign)
                if (
                  self._same_expr(off_st.value, src_st.offset)
                  and all(self._same_expr(nst.value, d) for nst, d in zip(n_sts, src_st.shape))
                  and all(self._same_expr(sst.value, sd) for sst, sd in zip(s_sts, src_st.strides))
                ):
                  desc_off = off_st.var
                  desc_strides = tuple(sst.var for sst in s_sts)
            self.buf_states[s.var.uid] = _BufState(
              buf_var=s.var,
              shape=src_st.shape,
              offset=desc_off,
              strides=desc_strides,
              current_val=src_st.current_val,
              writable=src_st.writable,
              is_param=src_st.is_param,
              disjoint=src_st.disjoint,
              dirty_ssa=False,
              has_backing_alloc=False,
              alias_of=s.value,
            )
          i += 1
          continue
        if s.var.uid in self.pure_int_aliases:
          val = self._lift_expr(s.value)
          self.var_subst[s.var.uid] = val
          self.single_assigns[s.var.uid] = val
          i += 1
          continue
        if (
          not isinstance(s.var.type, BufType)
          and (self.lift_control_flow or self.def_counts.get(s.var.uid, 0) == 1 or s.var.uid in self.top_only_assigns)
          and not _expr_has_impure_rtcall(s.value)
        ):
          val = self._lift_expr(s.value)
          self._sync_for_expr(val, out)
          self._emit_scalar_const(s.var, val, out)
          i += 1
          continue

      # 13. CallSub -> ssa.Checkpoint / ssa.CustomAD (if AD hook) or ssa.CallSub
      if isinstance(s, ir.CallSub):
        if self._try_lift_ad_hook_callsub(s, out):
          i += 1
          continue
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

      # 14. Fallback: ssa.LegacyStmt with automatic buffer & scalar sync + post-write re-bridging
      reads, writes = _stmt_reads_or_writes_bufs(s)
      for buid in sorted(reads | writes):
        self._sync_buf(buid, out)
        self.legacy_bufs.add(buid)
      # Sync any scalar vars defined inside this legacy stmt before running it, then drop from var_to_ssa
      written_scalars: list[ir.Var] = []
      seen_ws: set[int] = set()
      for sub in ir.walk_stmts([s]):
        for dv in ir.stmt_defs(sub):
          if not isinstance(dv.type, BufType) and dv.uid not in seen_ws:
            seen_ws.add(dv.uid)
            written_scalars.append(dv)
      for dv in written_scalars:
        if dv.uid in self.var_to_ssa:
          out.append(ssa.LegacyStmt(ir.Assign(dv, self.var_to_ssa[dv.uid])))
          del self.var_to_ssa[dv.uid]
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
    param_layouts: dict[int, tuple[ir.Expr, tuple[ir.Expr, ...]]] = {}
    for p in self.fn.params:
      params.append(p)
      if isinstance(p, ir.ArrayParam):
        strides = _param_strides(p)
        ty = TensorType(p.buf.type.elt, p.shape)
        val = self._fresh_ssa(p.buf.name, ty)
        self.param_tensors[p.buf.uid] = val
        self.val_to_ir_var[val.uid] = p.buf
        if p.strides is not None:
          param_layouts[val.uid] = (p.offset, strides)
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
      param_layouts=param_layouts,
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


def lift_ir_to_ssa(fn: ir.Function, *, allow_euclidean: bool = False, lift_control_flow: bool = False) -> ssa.Function:
  """Lift an ``ir.Function`` into a verified 5-op :class:`~parakeet.ssa.ir.Function`."""
  return _Lifter(fn, allow_euclidean=allow_euclidean, lift_control_flow=lift_control_flow).run()


__all__ = ["lift_ir_to_ssa"]
