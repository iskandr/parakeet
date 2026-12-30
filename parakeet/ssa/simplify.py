"""Algebraic simplification passes on 5-op Value-Level SSA IR.

Includes:
* **Filter-Reduce Fusion** (``Reduce(Expand(0/1, p), body) -> Reduce(body, where=p)``):
  eliminates the temporary index compaction buffer and two-pass prefix sum when a
  0/1 boolean ``ssa.Expand(is_filter=True)`` feeds exclusively into an ``ssa.Reduce``.
* **Expanding-Map & Cheap Pointwise Rematerialization** (:func:`ssa_rematerialize_expanding_maps`):
  rematerializes pure cheap pointwise maps and strictly expanding maps whose
  consumers contract along axes without amplification, eliminating ``O(N^2)``
  multi-use intermediate tensors across control flow and multi-axis reductions.
* **Dead Pure SSA Elimination**: removes unused pure ``SliceView`` / ``ssa.Map``
  nodes left behind by rewrites.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ndtypes import Bool, BufType, Int64, ScalarType
from ..syntax import ir
from . import ir as ssa
from .analysis import (
  CHEAP_FUSE_COST,
  clone_ssa_block,
  count_ssa_uses,
  is_expanding_map,
  ssa_map_cost,
  ssa_map_is_pure,
)
from .ir import (
  SliceView,
  TensorGet,
  TensorType,
  ssa_stmt_defs,
  ssa_stmt_reads,
  ssa_sub_blocks,
  subst_ssa_expr,
  walk_ssa_expr,
  walk_ssa_stmts,
)
from .passes import ssa_algebraic_reassociate, ssa_fuse_siblings, ssa_fuse_vertical

MAX_EXPANDING_REMAT_USES = 8
MAX_CHEAP_REMAT_USES = 8


def _count_ssa_uses(fn: ssa.Function) -> dict[int, int]:
  """Backward-internal alias delegating to :func:`parakeet.ssa.analysis.count_ssa_uses`."""
  return count_ssa_uses(fn)


def _replace_tensor_get_1d(e: ir.Expr, target_tensor: ssa.Val, index_var: ir.Var, replacement: ir.Expr) -> ir.Expr:
  """Replace every ``TensorGet(target_tensor, (index_var,))`` inside ``e`` with ``replacement``."""
  if isinstance(e, TensorGet):
    if (
      e.tensor.uid == target_tensor.uid
      and len(e.coords) == 1
      and isinstance(e.coords[0], ir.Var)
      and e.coords[0].uid == index_var.uid
    ):
      return replacement
    return TensorGet(
      e.tensor, tuple(_replace_tensor_get_1d(c, target_tensor, index_var, replacement) for c in e.coords)
    )
  if isinstance(e, (ir.Const, ir.Var, ir.Null, ssa.Val)):
    return e
  if isinstance(e, ir.Prim):
    return ir.Prim(
      e.op, tuple(_replace_tensor_get_1d(a, target_tensor, index_var, replacement) for a in e.args), e.type
    )
  if isinstance(e, ir.Cast):
    return ir.Cast(_replace_tensor_get_1d(e.arg, target_tensor, index_var, replacement), e.type)
  if isinstance(e, ir.Load):
    return ir.Load(e.buf, _replace_tensor_get_1d(e.index, target_tensor, index_var, replacement))
  if isinstance(e, ir.RtCall):
    return ir.RtCall(
      e.name, tuple(_replace_tensor_get_1d(a, target_tensor, index_var, replacement) for a in e.args), e.type, e.pure
    )
  return e


def _uses_var_outside_tensor_get(e: ir.Expr, target_tensor: ssa.Val, index_var: ir.Var) -> bool:
  """Return True if ``index_var`` is used in ``e`` outside ``TensorGet(target_tensor, (index_var,))``."""
  if isinstance(e, TensorGet):
    if (
      e.tensor.uid == target_tensor.uid
      and len(e.coords) == 1
      and isinstance(e.coords[0], ir.Var)
      and e.coords[0].uid == index_var.uid
    ):
      return False
    return any(_uses_var_outside_tensor_get(c, target_tensor, index_var) for c in e.coords)
  if isinstance(e, ir.Var):
    return e.uid == index_var.uid
  if isinstance(e, (ir.Const, ir.Null, ssa.Val)):
    return False
  if isinstance(e, ir.Prim):
    return any(_uses_var_outside_tensor_get(a, target_tensor, index_var) for a in e.args)
  if isinstance(e, ir.Cast):
    return _uses_var_outside_tensor_get(e.arg, target_tensor, index_var)
  if isinstance(e, ir.Load):
    return _uses_var_outside_tensor_get(e.index, target_tensor, index_var)
  if isinstance(e, ir.RtCall):
    return any(_uses_var_outside_tensor_get(a, target_tensor, index_var) for a in e.args)
  return False


def _is_redundant_bounds_check(cond: ir.Expr, idx_expr: ir.Expr, upper: ir.Expr) -> bool:
  """Recognize ``(idx >= 0) and (idx < upper)`` when ``idx`` is a loop index over ``[0, upper)``."""
  if not (isinstance(cond, ir.Prim) and cond.op == "and" and len(cond.args) == 2):
    return False
  a, b = cond.args
  ge_ok = (
    isinstance(a, ir.Prim)
    and a.op == "ge"
    and len(a.args) == 2
    and _same_val_or_expr(a.args[0], idx_expr)
    and isinstance(a.args[1], ir.Const)
    and a.args[1].value == 0
  )
  lt_ok = (
    isinstance(b, ir.Prim)
    and b.op == "lt"
    and len(b.args) == 2
    and _same_val_or_expr(b.args[0], idx_expr)
    and _same_val_or_expr(b.args[1], upper)
  )
  return ge_ok and lt_ok


def _is_negative_wrap_select(e: ir.Expr, idx_expr: ir.Expr, upper: ir.Expr) -> bool:
  """Recognize ``select((idx < 0), (idx + upper), idx)`` when ``idx`` is already non-negative."""
  if not (isinstance(e, ir.Prim) and e.op == "select" and len(e.args) == 3):
    return False
  cond, t_br, f_br = e.args
  cond_ok = (
    isinstance(cond, ir.Prim)
    and cond.op == "lt"
    and len(cond.args) == 2
    and _same_val_or_expr(cond.args[0], idx_expr)
    and isinstance(cond.args[1], ir.Const)
    and cond.args[1].value == 0
  )
  t_ok = (
    isinstance(t_br, ir.Prim)
    and t_br.op == "add"
    and len(t_br.args) == 2
    and _same_val_or_expr(t_br.args[0], idx_expr)
    and _same_val_or_expr(t_br.args[1], upper)
  )
  f_ok = _same_val_or_expr(f_br, idx_expr)
  return cond_ok and t_ok and f_ok


def _same_val_or_expr(a: ir.Expr, b: ir.Expr) -> bool:
  if a is b:
    return True
  if isinstance(a, ssa.Val) and isinstance(b, ssa.Val):
    return a.uid == b.uid
  if isinstance(a, ir.Var) and isinstance(b, ir.Var):
    return a.uid == b.uid
  return ir.same(a, b)


def _rewrite_stmt_for_filter_fusion(
  stmt: ssa.Stmt,
  idx_tensor: ssa.Val,
  k_var: ir.Var,
  i_filter: ir.Var,
  n_expr: ir.Expr,
  known_eq_to_i: dict[int, ir.Expr],
) -> ssa.Stmt | None:
  """Rewrite one statement inside ``ssa.Reduce.body`` for ``Reduce(Expand(0/1, p)) -> Reduce(where=p)``.

  Returns ``None`` if the statement becomes a provably redundant bounds check or alias.
  """
  if isinstance(stmt, ssa.Const):
    v = _replace_tensor_get_1d(stmt.value, idx_tensor, k_var, i_filter)
    v = subst_ssa_expr(v, ssa_map=known_eq_to_i)
    # Collapse int64(i_filter) -> i_filter when already Int64
    if isinstance(v, ir.Cast) and v.type.strong is Int64 and _same_val_or_expr(v.arg, i_filter):
      v = i_filter
    # Collapse select((i_filter < 0), (i_filter + N), i_filter) -> i_filter
    if _is_negative_wrap_select(v, i_filter, n_expr):
      v = i_filter
    if _same_val_or_expr(v, i_filter):
      known_eq_to_i[stmt.result.uid] = i_filter
      return None
    return ssa.Const(stmt.result, v, ir_var=stmt.ir_var)

  if isinstance(stmt, ssa.Check):
    cond = _replace_tensor_get_1d(stmt.cond, idx_tensor, k_var, i_filter)
    cond = subst_ssa_expr(cond, ssa_map=known_eq_to_i)
    if _is_redundant_bounds_check(cond, i_filter, n_expr):
      return None
    args = tuple(
      subst_ssa_expr(_replace_tensor_get_1d(a, idx_tensor, k_var, i_filter), ssa_map=known_eq_to_i) for a in stmt.args
    )
    return ssa.Check(cond, stmt.err, args)

  if isinstance(stmt, ssa.If):
    cond = subst_ssa_expr(_replace_tensor_get_1d(stmt.cond, idx_tensor, k_var, i_filter), ssa_map=known_eq_to_i)
    then_eq = dict(known_eq_to_i)
    new_then: list[ssa.Stmt] = []
    for sub in stmt.then:
      rew = _rewrite_stmt_for_filter_fusion(sub, idx_tensor, k_var, i_filter, n_expr, then_eq)
      if rew is not None:
        new_then.append(rew)
    else_eq = dict(known_eq_to_i)
    new_else: list[ssa.Stmt] = []
    for sub in stmt.orelse:
      rew = _rewrite_stmt_for_filter_fusion(sub, idx_tensor, k_var, i_filter, n_expr, else_eq)
      if rew is not None:
        new_else.append(rew)
    new_phis = tuple(
      ssa.Phi(
        p.result,
        subst_ssa_expr(_replace_tensor_get_1d(p.then_val, idx_tensor, k_var, i_filter), ssa_map=then_eq),
        subst_ssa_expr(_replace_tensor_get_1d(p.else_val, idx_tensor, k_var, i_filter), ssa_map=else_eq),
      )
      for p in stmt.phis
    )
    return ssa.If(cond=cond, then=new_then, orelse=new_else, phis=new_phis)

  return stmt


def _zero_const(ty: ScalarType) -> ir.Const:
  if ty.kind == "b":
    return ir.Const(False, ty)
  if ty.kind == "f":
    return ir.Const(0.0, ty)
  return ir.Const(0, ty)


def _subst_ssa_in_stmt(stmt: ssa.Stmt, ssa_map: dict[int, ir.Expr]) -> ssa.Stmt:
  if not ssa_map:
    return stmt
  if isinstance(stmt, ssa.Const):
    return ssa.Const(stmt.result, subst_ssa_expr(stmt.value, ssa_map=ssa_map), ir_var=stmt.ir_var)
  if isinstance(stmt, ssa.Check):
    return ssa.Check(
      subst_ssa_expr(stmt.cond, ssa_map=ssa_map),
      stmt.err,
      tuple(subst_ssa_expr(a, ssa_map=ssa_map) for a in stmt.args),
    )
  if isinstance(stmt, ssa.If):
    return ssa.If(
      cond=subst_ssa_expr(stmt.cond, ssa_map=ssa_map),
      then=[_subst_ssa_in_stmt(t, ssa_map) for t in stmt.then],
      orelse=[_subst_ssa_in_stmt(t, ssa_map) for t in stmt.orelse],
      phis=tuple(
        ssa.Phi(
          p.result,
          subst_ssa_expr(p.then_val, ssa_map=ssa_map),
          subst_ssa_expr(p.else_val, ssa_map=ssa_map),
        )
        for p in stmt.phis
      ),
    )
  return stmt


def _fuse_expand_reduce_in_block(block: list[ssa.Stmt], use_counts: dict[int, int]) -> bool:
  """Apply ``Reduce(Expand(0/1, p), body) -> Reduce(body, where=p)`` within ``block``.

  Also supports chained filters (fusing ``Expand(0/1, p1)`` into an already-guarded
  ``Reduce(pre=pre2, where=p2)`` via short-circuiting ``ssa.If`` + ``ssa.Phi``).
  Returns ``True`` if any rewrite was applied.
  """
  changed = False
  i = 0
  while i < len(block):
    exp = block[i]
    if (
      isinstance(exp, ssa.Expand)
      and exp.is_filter
      and exp.keep_expr is not None
      and len(exp.shape) == 1
      and len(exp.indices) == 1
      and len(exp.flat_results) == 1
      and exp.offsets_result is None
    ):
      idx_val = exp.flat_results[0]
      nnz_val = exp.total_result
      # Find the single downstream ssa.Reduce consuming nnz_val & idx_val
      if use_counts.get(nnz_val.uid, 0) == 1:
        red_pos = -1
        blocked = False
        for j in range(i + 1, len(block)):
          cand = block[j]
          if (
            isinstance(cand, ssa.Reduce)
            and len(cand.shape) == 1
            and cand.shape[0] is nnz_val
            and all(f.init is not None for f in cand.folds)
          ):
            red_pos = j
            break
          if isinstance(
            cand, (ssa.LegacyStmt, ssa.BridgeToBuf, ssa.BridgeFromBuf, ssa.If, ssa.ForRange, ssa.While, ssa.CallSub)
          ):
            blocked = True
            break
        if red_pos > i and not blocked:
          red = block[red_pos]
          assert isinstance(red, ssa.Reduce)
          k_var = red.indices[0]
          i_f = exp.indices[0]
          n_expr = exp.shape[0]
          # Count uses of idx_val inside `red` (pre, where, body, folds) and ensure all uses of idx_val are inside `red`
          # and k_var is never used outside TensorGet(idx_val, (k_var,))
          red_idx_uses = 0
          k_bad = False
          unsupported_inner = False
          for st in walk_ssa_stmts(red.pre):
            if not isinstance(st, (ssa.Const, ssa.Check, ssa.If)):
              unsupported_inner = True
              break
            for ex in ssa_stmt_reads(st):
              for n in walk_ssa_expr(ex):
                if isinstance(n, ssa.Val) and n.uid == idx_val.uid:
                  red_idx_uses += 1
              if _uses_var_outside_tensor_get(ex, idx_val, k_var):
                k_bad = True
          if red.where is not None:
            for n in walk_ssa_expr(red.where):
              if isinstance(n, ssa.Val) and n.uid == idx_val.uid:
                red_idx_uses += 1
            if _uses_var_outside_tensor_get(red.where, idx_val, k_var):
              k_bad = True
          for st in walk_ssa_stmts(red.body):
            if not isinstance(st, (ssa.Const, ssa.Check)):
              unsupported_inner = True
              break
            for ex in ssa_stmt_reads(st):
              for n in walk_ssa_expr(ex):
                if isinstance(n, ssa.Val) and n.uid == idx_val.uid:
                  red_idx_uses += 1
              if _uses_var_outside_tensor_get(ex, idx_val, k_var):
                k_bad = True
          for f in red.folds:
            for ex in (f.value, *(c.value for c in f.carries)):
              for n in walk_ssa_expr(ex):
                if isinstance(n, ssa.Val) and n.uid == idx_val.uid:
                  red_idx_uses += 1
              if _uses_var_outside_tensor_get(ex, idx_val, k_var):
                k_bad = True
          # Check idx_val is ONLY used inside `red` (or 0 times if e.g. pure count)
          if not unsupported_inner and not k_bad and red_idx_uses == use_counts.get(idx_val.uid, 0):
            known_eq: dict[int, ir.Expr] = {}
            new_pre_inner: list[ssa.Stmt] = []
            for st in red.pre:
              rew = _rewrite_stmt_for_filter_fusion(st, idx_val, k_var, i_f, n_expr, known_eq)
              if rew is not None:
                new_pre_inner.append(rew)
            new_where_inner = (
              None
              if red.where is None
              else subst_ssa_expr(_replace_tensor_get_1d(red.where, idx_val, k_var, i_f), ssa_map=known_eq)
            )
            new_body: list[ssa.Stmt] = []
            for st in red.body:
              rew = _rewrite_stmt_for_filter_fusion(st, idx_val, k_var, i_f, n_expr, known_eq)
              if rew is not None:
                new_body.append(rew)
            new_folds: list[ir.Fold] = []
            for f in red.folds:
              fv = subst_ssa_expr(_replace_tensor_get_1d(f.value, idx_val, k_var, i_f), ssa_map=known_eq)
              new_carries = [
                ir.Carry(
                  result=c.result,
                  value=subst_ssa_expr(_replace_tensor_get_1d(c.value, idx_val, k_var, i_f), ssa_map=known_eq),
                  a=c.a,
                  b=c.b,
                  combined=c.combined,
                  init=c.init,
                )
                for c in f.carries
              ]
              new_folds.append(
                ir.Fold(
                  result=f.result,
                  value=fv,
                  a=f.a,
                  b=f.b,
                  combine=f.combine,
                  combined=f.combined,
                  init=f.init,
                  op=f.op,
                  empty=f.empty,
                  carries=new_carries,
                )
              )
            if red.where is None and not new_pre_inner:
              fused_pre = list(exp.count_body)
              fused_where: ir.Expr = exp.keep_expr
              can_fuse = True
            else:
              # Short-circuit: only evaluate red.pre and red.where when exp.keep_expr is True
              inner_cond = new_where_inner if new_where_inner is not None else ir.Const(True, Bool)
              pre_defs: dict[int, ssa.Val] = {v.uid: v for st in new_pre_inner for v in ssa_stmt_defs(st)}
              used_in_body: set[int] = set()
              for st in walk_ssa_stmts(new_body):
                for ex in ssa_stmt_reads(st):
                  for n in walk_ssa_expr(ex):
                    if isinstance(n, ssa.Val) and n.uid in pre_defs:
                      used_in_body.add(n.uid)
              for f in new_folds:
                for ex in (f.value, *(c.value for c in f.carries)):
                  for n in walk_ssa_expr(ex):
                    if isinstance(n, ssa.Val) and n.uid in pre_defs:
                      used_in_body.add(n.uid)
              can_fuse = all(isinstance(pre_defs[uid].ty, ScalarType) for uid in used_in_body)
              if can_fuse:
                keep_both = ssa.Val("keep_both", Bool)
                phis: list[ssa.Phi] = [ssa.Phi(keep_both, inner_cond, ir.Const(False, Bool))]
                phi_map: dict[int, ir.Expr] = {}
                for uid in sorted(used_in_body):
                  orig_v = pre_defs[uid]
                  assert isinstance(orig_v.ty, ScalarType)
                  pv = ssa.Val(f"{orig_v.name}_phi", orig_v.ty)
                  phis.append(ssa.Phi(pv, orig_v, _zero_const(orig_v.ty)))
                  phi_map[uid] = pv
                if phi_map:
                  new_body = [_subst_ssa_in_stmt(st, phi_map) for st in new_body]
                  new_folds = [
                    ir.Fold(
                      result=f.result,
                      value=subst_ssa_expr(f.value, ssa_map=phi_map),
                      a=f.a,
                      b=f.b,
                      combine=f.combine,
                      combined=f.combined,
                      init=f.init,
                      op=f.op,
                      empty=f.empty,
                      carries=[
                        ir.Carry(
                          result=c.result,
                          value=subst_ssa_expr(c.value, ssa_map=phi_map),
                          a=c.a,
                          b=c.b,
                          combined=c.combined,
                          init=c.init,
                        )
                        for c in f.carries
                      ],
                    )
                    for f in new_folds
                  ]
                fused_pre = [
                  *exp.count_body,
                  ssa.If(cond=exp.keep_expr, then=new_pre_inner, orelse=[], phis=tuple(phis)),
                ]
                fused_where = keep_both
            if can_fuse:
              fused = ssa.Reduce(
                shape=(n_expr,),
                indices=(i_f,),
                folds=tuple(new_folds),
                body=new_body,
                results=red.results,
                where=fused_where,
                pre=fused_pre,
                parallel=red.parallel,
                schedule_hint=red.schedule_hint,
                loc=red.loc,
              )
              block[red_pos] = fused
              del block[i]
              changed = True
              continue
    # Recurse into nested SSA blocks
    for sub in ssa_sub_blocks(block[i]):
      if _fuse_expand_reduce_in_block(sub, use_counts):
        changed = True
    i += 1
  return changed


def _const_int(e: ir.Expr) -> int | None:
  if isinstance(e, ir.Const) and isinstance(e.value, int) and not isinstance(e.value, bool):
    return int(e.value)
  return None


def _collect_fn_result_uids(fn: ssa.Function) -> set[int]:
  uids: set[int] = set()

  def _scan(e: ir.Expr) -> None:
    for node in walk_ssa_expr(e):
      if isinstance(node, ssa.Val):
        uids.add(node.uid)

  for r in fn.results:
    if isinstance(r, ir.ArrayResult):
      _scan(r.buf)
      _scan(r.offset)
      for d in r.shape:
        _scan(d)
      for st in r.strides:
        _scan(st)
    elif isinstance(r, ir.Expr):
      _scan(r)
  return uids


@dataclass(slots=True)
class _TensorUseSite:
  in_reduce: bool
  has_enclosing_reduce: bool
  contracted_axes: tuple[int, ...]
  missing_map_idx: bool
  cross_cf: bool
  cross_loop: bool = False


def _is_axis_reordering_map(prod: ssa.Map) -> bool:
  """True when a 2-D+ ``ssa.Map`` reads a 2-D+ tensor with a different innermost axis
  (e.g. ``np.ascontiguousarray(c.T)``), so rematerializing it into a loop would turn
  coalesced stride-1 reads into repeated strided reads."""
  if len(prod.indices) < 2:
    return False
  last_uid = prod.indices[-1].uid
  local_deps: dict[int, set[int]] = {}

  def _expr_uids(e: ir.Expr) -> set[int]:
    out: set[int] = set()
    for n in walk_ssa_expr(e):
      if isinstance(n, ir.Var):
        out.add(n.uid)
      elif isinstance(n, ssa.Val) and n.uid in local_deps:
        out.update(local_deps[n.uid])
    return out

  def _check_expr(e: ir.Expr) -> bool:
    for n in walk_ssa_expr(e):
      if isinstance(n, TensorGet) and len(n.coords) >= 2:
        if last_uid not in _expr_uids(n.coords[-1]) and any(last_uid in _expr_uids(c) for c in n.coords[:-1]):
          return True
    return False

  for st in prod.body:
    if isinstance(st, ssa.Const):
      if _check_expr(st.value):
        return True
      deps = _expr_uids(st.value)
      if deps:
        local_deps[st.result.uid] = deps
  return any(_check_expr(y) for y in prod.yields)


def _analyze_tensor_remat_uses(
  fn: ssa.Function,
  target: ssa.Val,
  producer_cf_path: tuple[tuple[str, int], ...],
) -> tuple[bool, list[_TensorUseSite]]:
  """Inspect every occurrence of ``target`` across ``fn.body``.

  Returns ``(all_valid, sites)`` where ``all_valid`` is True iff every
  occurrence of ``target`` in ``fn.body`` is a spliceable
  ``TensorGet(target, coords)`` inside ``ssa.Map`` / ``ssa.Reduce`` /
  ``ssa.Expand`` / ``ssa.Scatter`` with ``len(coords) == rank(target)``.
  """
  assert isinstance(target.ty, TensorType)
  target_rank = len(target.ty.shape)
  target_uid = target.uid
  sites: list[_TensorUseSite] = []
  valid = True

  def _expr_has_target(e: ir.Expr) -> bool:
    return any(isinstance(n, ssa.Val) and n.uid == target_uid for n in walk_ssa_expr(e))

  def _dep_vars(e: ir.Expr, local_deps: dict[int, set[int]]) -> set[int]:
    out: set[int] = set()
    for n in walk_ssa_expr(e):
      if isinstance(n, ir.Var):
        out.add(n.uid)
      elif isinstance(n, ssa.Val) and n.uid in local_deps:
        out.update(local_deps[n.uid])
    return out

  def _scan_spliceable_expr(
    e: ir.Expr,
    cf_path: tuple[int, ...],
    in_consumer_op: bool,
    non_unit_map_idxs: set[int],
    reduce_idxs: set[int],
    local_deps: dict[int, set[int]],
  ) -> None:
    nonlocal valid
    if not valid:
      return
    if isinstance(e, TensorGet):
      for c in e.coords:
        _scan_spliceable_expr(c, cf_path, in_consumer_op, non_unit_map_idxs, reduce_idxs, local_deps)
        if not valid:
          return
      if e.tensor.uid == target_uid:
        if not in_consumer_op or len(e.coords) != target_rank:
          valid = False
          return
        # Reject self-nested target[... target[...] ...]
        if any(_expr_has_target(c) for c in e.coords):
          valid = False
          return
        all_coord_vars: set[int] = set()
        contracted: list[int] = []
        for ax, c in enumerate(e.coords):
          cv = _dep_vars(c, local_deps)
          all_coord_vars.update(cv)
          if cv & reduce_idxs:
            contracted.append(ax)
        missing_map = any(u not in all_coord_vars for u in non_unit_map_idxs)
        sites.append(
          _TensorUseSite(
            in_reduce=bool(contracted),
            has_enclosing_reduce=bool(reduce_idxs),
            contracted_axes=tuple(contracted),
            missing_map_idx=missing_map,
            cross_cf=(cf_path != producer_cf_path),
            cross_loop=any(entry[0] == "loop" and entry not in producer_cf_path for entry in cf_path),
          )
        )
      return
    if isinstance(e, ssa.Val):
      if e.uid == target_uid:
        valid = False
      return
    if isinstance(e, (ir.Const, ir.Var, ir.Null)):
      return
    if isinstance(e, ir.Prim):
      for a in e.args:
        _scan_spliceable_expr(a, cf_path, in_consumer_op, non_unit_map_idxs, reduce_idxs, local_deps)
      return
    if isinstance(e, ir.Cast):
      _scan_spliceable_expr(e.arg, cf_path, in_consumer_op, non_unit_map_idxs, reduce_idxs, local_deps)
      return
    if isinstance(e, ir.Load):
      if _expr_has_target(e.buf):
        valid = False
        return
      _scan_spliceable_expr(e.index, cf_path, in_consumer_op, non_unit_map_idxs, reduce_idxs, local_deps)
      return
    if isinstance(e, ir.RtCall):
      for a in e.args:
        _scan_spliceable_expr(a, cf_path, in_consumer_op, non_unit_map_idxs, reduce_idxs, local_deps)
      return
    if _expr_has_target(e):
      valid = False

  def _forbid_expr(e: ir.Expr) -> None:
    nonlocal valid
    if valid and _expr_has_target(e):
      valid = False

  def _scan_block(
    block: list[ssa.Stmt],
    cf_path: tuple[int, ...],
    in_consumer_op: bool,
    non_unit_map_idxs: set[int],
    reduce_idxs: set[int],
    local_deps: dict[int, set[int]],
  ) -> None:
    nonlocal valid
    for s in block:
      if not valid:
        return
      if isinstance(s, ssa.Const):
        _scan_spliceable_expr(s.value, cf_path, in_consumer_op, non_unit_map_idxs, reduce_idxs, local_deps)
        if in_consumer_op:
          deps = _dep_vars(s.value, local_deps)
          if deps:
            local_deps[s.result.uid] = deps
      elif isinstance(s, ssa.Map):
        for d in s.shape:
          _forbid_expr(d)
        new_map_idxs = set(non_unit_map_idxs)
        for iv, d in zip(s.indices, s.shape):
          if _const_int(d) != 1:
            new_map_idxs.add(iv.uid)
        inner_deps = dict(local_deps)
        _scan_block(s.body, cf_path, True, new_map_idxs, reduce_idxs, inner_deps)
        for y in s.yields:
          _scan_spliceable_expr(y, cf_path, True, new_map_idxs, reduce_idxs, inner_deps)
      elif isinstance(s, ssa.Reduce):
        for d in s.shape:
          _forbid_expr(d)
        new_red_idxs = reduce_idxs | {v.uid for v in s.indices}
        inner_deps = dict(local_deps)
        _scan_block(s.pre, cf_path, True, non_unit_map_idxs, new_red_idxs, inner_deps)
        if s.where is not None:
          _scan_spliceable_expr(s.where, cf_path, True, non_unit_map_idxs, new_red_idxs, inner_deps)
        _scan_block(s.body, cf_path, True, non_unit_map_idxs, new_red_idxs, inner_deps)
        for f in s.folds:
          _scan_spliceable_expr(f.value, cf_path, True, non_unit_map_idxs, new_red_idxs, inner_deps)
          if f.init is not None:
            _forbid_expr(f.init)
          for sub in ir.walk_stmts(f.combine):
            for ex in ir.stmt_exprs(sub):
              _forbid_expr(ex)
          _forbid_expr(f.combined)
          for c in f.carries:
            _scan_spliceable_expr(c.value, cf_path, True, non_unit_map_idxs, new_red_idxs, inner_deps)
            if c.init is not None:
              _forbid_expr(c.init)
            _forbid_expr(c.combined)
      elif isinstance(s, ssa.Expand):
        for d in s.shape:
          _forbid_expr(d)
        cnt_deps = dict(local_deps)
        _scan_block(s.count_body, cf_path, True, non_unit_map_idxs, reduce_idxs, cnt_deps)
        if s.count_expr is not None:
          _scan_spliceable_expr(s.count_expr, cf_path, True, non_unit_map_idxs, reduce_idxs, cnt_deps)
        if s.keep_expr is not None:
          _scan_spliceable_expr(s.keep_expr, cf_path, True, non_unit_map_idxs, reduce_idxs, cnt_deps)
        emit_deps = dict(cnt_deps)
        _scan_block(s.emit_body, cf_path, True, non_unit_map_idxs, reduce_idxs, emit_deps)
        for e in s.emit_exprs:
          _scan_spliceable_expr(e, cf_path, True, non_unit_map_idxs, reduce_idxs, emit_deps)
      elif isinstance(s, ssa.Scatter):
        for d in s.shape:
          _forbid_expr(d)
        for it in s.init_tensors:
          _forbid_expr(it)
        if s.dest_size is not None:
          _forbid_expr(s.dest_size)
        inner_deps = dict(local_deps)
        _scan_block(s.body, cf_path, True, non_unit_map_idxs, reduce_idxs, inner_deps)
        if s.where is not None:
          _scan_spliceable_expr(s.where, cf_path, True, non_unit_map_idxs, reduce_idxs, inner_deps)
        for d in s.dests:
          _scan_spliceable_expr(d, cf_path, True, non_unit_map_idxs, reduce_idxs, inner_deps)
        for u in s.updates:
          _scan_spliceable_expr(u.value, cf_path, True, non_unit_map_idxs, reduce_idxs, inner_deps)
          if u.fold is not None:
            if u.fold.init is not None:
              _forbid_expr(u.fold.init)
            for sub in ir.walk_stmts(u.fold.combine):
              for ex in ir.stmt_exprs(sub):
                _forbid_expr(ex)
            _forbid_expr(u.fold.combined)
            for c in u.fold.carries:
              if c.init is not None:
                _forbid_expr(c.init)
              _forbid_expr(c.combined)
      elif isinstance(s, ssa.If):
        if in_consumer_op:
          _scan_spliceable_expr(s.cond, cf_path, True, non_unit_map_idxs, reduce_idxs, local_deps)
        else:
          _forbid_expr(s.cond)
        then_cf = cf_path if in_consumer_op else (*cf_path, ("cf", id(s.then)))
        else_cf = cf_path if in_consumer_op else (*cf_path, ("cf", id(s.orelse)))
        then_deps = dict(local_deps)
        else_deps = dict(local_deps)
        _scan_block(s.then, then_cf, in_consumer_op, non_unit_map_idxs, reduce_idxs, then_deps)
        _scan_block(s.orelse, else_cf, in_consumer_op, non_unit_map_idxs, reduce_idxs, else_deps)
        for p in s.phis:
          if in_consumer_op and p.result.is_scalar:
            _scan_spliceable_expr(p.then_val, then_cf, True, non_unit_map_idxs, reduce_idxs, then_deps)
            _scan_spliceable_expr(p.else_val, else_cf, True, non_unit_map_idxs, reduce_idxs, else_deps)
          else:
            _forbid_expr(p.then_val)
            _forbid_expr(p.else_val)
      elif isinstance(s, ssa.ForRange):
        _forbid_expr(s.start)
        _forbid_expr(s.stop)
        _forbid_expr(s.step)
        for c in s.carries:
          _forbid_expr(c.init)
          _forbid_expr(c.next_val)
        _scan_block(
          s.body, (*cf_path, ("loop", id(s.body))), in_consumer_op, non_unit_map_idxs, reduce_idxs, dict(local_deps)
        )
      elif isinstance(s, ssa.While):
        if s.cond is not None:
          _forbid_expr(s.cond)
        for c in s.carries:
          _forbid_expr(c.init)
          _forbid_expr(c.next_val)
        for sub in walk_ssa_stmts(s.cond_body):
          for ex in ssa_stmt_reads(sub):
            _forbid_expr(ex)
        _scan_block(
          s.body, (*cf_path, ("loop", id(s.body))), in_consumer_op, non_unit_map_idxs, reduce_idxs, dict(local_deps)
        )
      else:
        # Recur, SliceView, SetItem, SetSlice, LiteralTensor, Bridge*, Check, CallSub, LegacyStmt, Checkpoint, CustomAD, StopGrad
        for sub in walk_ssa_stmts([s]):
          for ex in ssa_stmt_reads(sub):
            _forbid_expr(ex)

  _scan_block(fn.body, (("cf", id(fn.body)),), False, set(), set(), {})
  return valid, sites


def _rewrite_expr_remat(
  e: ir.Expr,
  target_uid: int,
  producer: ssa.Map,
  emitted: list[ssa.Stmt],
  counter: list[int],
) -> ir.Expr:
  if isinstance(e, TensorGet):
    new_coords = tuple(_rewrite_expr_remat(c, target_uid, producer, emitted, counter) for c in e.coords)
    if e.tensor.uid == target_uid:
      counter[0] += 1
      vm: dict[int, ir.Expr] = {iv.uid: coord for iv, coord in zip(producer.indices, new_coords)}
      sm: dict[int, ir.Expr] = {}
      cloned_body = clone_ssa_block(producer.body, vm, sm, suffix=f"_rm{counter[0]}")
      emitted.extend(cloned_body)
      return subst_ssa_expr(producer.yields[0], vm, sm)
    if all(x is y for x, y in zip(new_coords, e.coords)):
      return e
    return TensorGet(e.tensor, new_coords)
  if isinstance(e, (ir.Const, ir.Var, ir.Null, ssa.Val)):
    return e
  if isinstance(e, ir.Prim):
    args = tuple(_rewrite_expr_remat(a, target_uid, producer, emitted, counter) for a in e.args)
    return e if all(x is y for x, y in zip(args, e.args)) else ir.Prim(e.op, args, e.type)
  if isinstance(e, ir.Cast):
    arg = _rewrite_expr_remat(e.arg, target_uid, producer, emitted, counter)
    return e if arg is e.arg else ir.Cast(arg, e.type)
  if isinstance(e, ir.Load):
    idx = _rewrite_expr_remat(e.index, target_uid, producer, emitted, counter)
    return e if idx is e.index else ir.Load(e.buf, idx)
  if isinstance(e, ir.RtCall):
    args = tuple(_rewrite_expr_remat(a, target_uid, producer, emitted, counter) for a in e.args)
    return e if all(x is y for x, y in zip(args, e.args)) else ir.RtCall(e.name, args, e.type, e.pure)
  return e


def _apply_remat_in_block(
  block: list[ssa.Stmt],
  target_uid: int,
  producer: ssa.Map,
  counter: list[int],
) -> None:
  out: list[ssa.Stmt] = []
  for s in block:
    if s is producer:
      continue
    if isinstance(s, ssa.Const):
      pre: list[ssa.Stmt] = []
      nv = _rewrite_expr_remat(s.value, target_uid, producer, pre, counter)
      out.extend(pre)
      s.value = nv
      out.append(s)
    elif isinstance(s, ssa.Map):
      _apply_remat_in_block(s.body, target_uid, producer, counter)
      new_yields: list[ir.Expr] = []
      for y in s.yields:
        pre = []
        ny = _rewrite_expr_remat(y, target_uid, producer, pre, counter)
        s.body.extend(pre)
        new_yields.append(ny)
      s.yields = tuple(new_yields)
      out.append(s)
    elif isinstance(s, ssa.Reduce):
      _apply_remat_in_block(s.pre, target_uid, producer, counter)
      if s.where is not None:
        pre = []
        s.where = _rewrite_expr_remat(s.where, target_uid, producer, pre, counter)
        s.pre.extend(pre)
      _apply_remat_in_block(s.body, target_uid, producer, counter)
      new_folds: list[ir.Fold] = []
      for f in s.folds:
        pre = []
        nfv = _rewrite_expr_remat(f.value, target_uid, producer, pre, counter)
        s.body.extend(pre)
        new_carries: list[ir.Carry] = []
        for c in f.carries:
          cpre: list[ssa.Stmt] = []
          ncv = _rewrite_expr_remat(c.value, target_uid, producer, cpre, counter)
          s.body.extend(cpre)
          new_carries.append(ir.Carry(c.result, ncv, c.a, c.b, c.combined, c.init))
        new_folds.append(ir.Fold(f.result, nfv, f.a, f.b, f.combine, f.combined, f.init, f.op, f.empty, new_carries))
      s.folds = tuple(new_folds)
      out.append(s)
    elif isinstance(s, ssa.Expand):
      _apply_remat_in_block(s.count_body, target_uid, producer, counter)
      if s.count_expr is not None:
        pre = []
        s.count_expr = _rewrite_expr_remat(s.count_expr, target_uid, producer, pre, counter)
        s.count_body.extend(pre)
      if s.keep_expr is not None:
        pre = []
        s.keep_expr = _rewrite_expr_remat(s.keep_expr, target_uid, producer, pre, counter)
        s.count_body.extend(pre)
      _apply_remat_in_block(s.emit_body, target_uid, producer, counter)
      new_emits: list[ir.Expr] = []
      for e in s.emit_exprs:
        pre = []
        ne = _rewrite_expr_remat(e, target_uid, producer, pre, counter)
        s.emit_body.extend(pre)
        new_emits.append(ne)
      s.emit_exprs = tuple(new_emits)
      out.append(s)
    elif isinstance(s, ssa.Scatter):
      _apply_remat_in_block(s.body, target_uid, producer, counter)
      if s.where is not None:
        pre = []
        s.where = _rewrite_expr_remat(s.where, target_uid, producer, pre, counter)
        s.body.extend(pre)
      new_dests: list[ir.Expr] = []
      for d in s.dests:
        pre = []
        nd = _rewrite_expr_remat(d, target_uid, producer, pre, counter)
        s.body.extend(pre)
        new_dests.append(nd)
      s.dests = tuple(new_dests)
      new_updates: list[ssa.ScatterUpdate] = []
      for u in s.updates:
        pre = []
        nuv = _rewrite_expr_remat(u.value, target_uid, producer, pre, counter)
        s.body.extend(pre)
        new_updates.append(ssa.ScatterUpdate(nuv, u.op, u.fold, u.associative, u.commutative))
      s.updates = tuple(new_updates)
      out.append(s)
    elif isinstance(s, ssa.If):
      pre = []
      s.cond = _rewrite_expr_remat(s.cond, target_uid, producer, pre, counter)
      out.extend(pre)
      _apply_remat_in_block(s.then, target_uid, producer, counter)
      _apply_remat_in_block(s.orelse, target_uid, producer, counter)
      new_phis: list[ssa.Phi] = []
      for p in s.phis:
        tpre: list[ssa.Stmt] = []
        ntv = _rewrite_expr_remat(p.then_val, target_uid, producer, tpre, counter)
        s.then.extend(tpre)
        epre: list[ssa.Stmt] = []
        nev = _rewrite_expr_remat(p.else_val, target_uid, producer, epre, counter)
        s.orelse.extend(epre)
        new_phis.append(ssa.Phi(p.result, ntv, nev))
      s.phis = tuple(new_phis)
      out.append(s)
    elif isinstance(s, ssa.ForRange):
      _apply_remat_in_block(s.body, target_uid, producer, counter)
      out.append(s)
    elif isinstance(s, ssa.While):
      _apply_remat_in_block(s.body, target_uid, producer, counter)
      out.append(s)
    else:
      out.append(s)
  block[:] = out


def _collect_candidate_maps(
  block: list[ssa.Stmt],
  cf_path: tuple[tuple[str, int], ...],
  out: list[tuple[ssa.Map, tuple[tuple[str, int], ...]]],
) -> None:
  """Collect pure single-result ``ssa.Map`` statements from top-level and structured CF blocks (innermost first)."""
  for s in block:
    if isinstance(s, ssa.ForRange):
      _collect_candidate_maps(s.body, (*cf_path, ("loop", id(s.body))), out)
    elif isinstance(s, ssa.While):
      _collect_candidate_maps(s.body, (*cf_path, ("loop", id(s.body))), out)
    elif isinstance(s, ssa.If):
      _collect_candidate_maps(s.then, (*cf_path, ("cf", id(s.then))), out)
      _collect_candidate_maps(s.orelse, (*cf_path, ("cf", id(s.orelse))), out)
    elif isinstance(s, ssa.Map) and len(s.results) == 1 and len(s.yields) == 1:
      out.append((s, cf_path))


def ssa_rematerialize_expanding_maps(fn: ssa.Function) -> bool:
  """Rematerialize pure cheap pointwise maps and strictly expanding maps into their consumers.

  For any pure, unordered, non-escaping single-result ``ssa.Map`` ``P`` defining
  ``%t: TensorType(elt, S)`` whose uses are exclusively ``TensorGet(%t, coords)``
  inside ``ssa.Map`` / ``ssa.Reduce`` / ``ssa.Expand`` / ``ssa.Scatter``
  (including across ``ssa.ForRange`` / ``ssa.If`` / ``ssa.While`` bodies),
  rematerializes ``P`` into every consumer site when:

  (a) ``P`` is a cheap pointwise map (no nested operators/control flow,
      ``ssa_map_cost(P) <= CHEAP_FUSE_COST``) with bounded fan-out and no
      contraction-axis amplification; OR
  (b) ``P`` is a strictly expanding map (:func:`is_expanding_map`) whose
      consumers each reduce along at least one axis of ``S`` without outer-axis
      amplification, with bounded fan-out (preserving single-axis same-block
      contractions for downstream tiled BLAS / monoidal-tile lowering).
  """
  result_uids = _collect_fn_result_uids(fn)
  any_changed = False
  counter = [0]

  while True:
    use_counts = count_ssa_uses(fn)
    candidates: list[tuple[ssa.Map, tuple[tuple[str, int], ...]]] = []
    _collect_candidate_maps(fn.body, (("cf", id(fn.body)),), candidates)
    # Process cheap pointwise maps first (e.g. `s2 = c + u[:, None]`) so downstream
    # uses of their upstream expanding producer (`c`) become directly visible.
    candidates.sort(key=lambda pair: ssa_map_cost(pair[0]))

    step_changed = False
    for prod, prod_cf in candidates:
      res = prod.results[0]
      if not res.is_tensor or res.uid in result_uids:
        continue
      if use_counts.get(res.uid, 0) == 0:
        continue
      if not ssa_map_is_pure(prod):
        continue

      all_valid, sites = _analyze_tensor_remat_uses(fn, res, prod_cf)
      if not all_valid or not sites:
        continue

      n_sites = len(sites)
      cost = ssa_map_cost(prod)
      has_inner_op = any(
        isinstance(st, (ssa.Map, ssa.Reduce, ssa.Recur, ssa.Expand, ssa.Scatter, ssa.ForRange, ssa.While, ssa.If))
        for st in prod.body
      )
      has_inner_reduce = any(isinstance(st, ssa.Reduce) for st in walk_ssa_stmts(prod.body))

      cross_loop = any(st.cross_loop for st in sites)
      should_remat = False

      # Rule (a): Cheap pointwise map (no inner ops, bounded fan-out, no contraction amplification)
      if not has_inner_op and cost <= CHEAP_FUSE_COST and n_sites <= MAX_CHEAP_REMAT_USES:
        no_amp = all((not st.has_enclosing_reduce) or (not st.missing_map_idx) for st in sites)
        # Only rematerialize cheap maps that either feed reductions or cross control flow
        # (single-use same-block Map->Map is already fused cleanly). Never push a precomputed
        # loop-invariant layout transpose (e.g. ascontiguousarray(c.T)) into an inner loop.
        if (
          no_amp
          and (any(st.in_reduce for st in sites) or any(st.cross_cf for st in sites))
          and not (cross_loop and _is_axis_reordering_map(prod))
        ):
          should_remat = True

      # Rule (b): Strictly expanding map whose consumers all contract an axis without amplification
      if not should_remat and n_sites <= MAX_EXPANDING_REMAT_USES:
        if all(st.in_reduce and not st.missing_map_idx for st in sites) and is_expanding_map(prod, fn=fn):
          if not has_inner_reduce:
            if not (cross_loop and _is_axis_reordering_map(prod)):
              should_remat = True
          else:
            # Preserve single-axis same-block contractions (e.g. CCE H @ W.T -> monoid_lse BLAS)
            # while rematerializing cross-control-flow and multi-axis contractions.
            cross_cf = any(st.cross_cf for st in sites)
            distinct_axes = {st.contracted_axes for st in sites}
            if cross_cf or len(distinct_axes) > 1:
              should_remat = True

      if should_remat:
        _apply_remat_in_block(fn.body, res.uid, prod, counter)
        step_changed = True
        any_changed = True
        break

    if not step_changed:
      break

  return any_changed


def _lit_const_value(ld: ssa.LiteralTensor | None) -> tuple[bool, object]:
  """If ``ld`` fills uniformly with a compile-time constant, return ``(True, value)``."""
  if ld is None:
    return False, None
  if ld.zero and ld.fill_value is None:
    return True, False if ld.result.dtype.kind == "b" else 0
  if isinstance(ld.fill_value, ir.Const):
    return True, ld.fill_value.value
  return False, None


def _matches_identity(fill_val: object, id_val: object, dtype: ScalarType) -> bool:
  import math

  if dtype.kind == "b":
    return bool(fill_val) == bool(id_val)
  if dtype.kind in ("i", "u"):
    return not isinstance(fill_val, bool) and not isinstance(id_val, bool) and int(fill_val) == int(id_val)
  if dtype.kind == "f":
    try:
      fa = float(fill_val)  # type: ignore[arg-type]
      fb = float(id_val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
      return False
    return not math.isnan(fa) and not math.isnan(fb) and fa == fb
  return False


def _rewrite_identity_scatter_to_map(
  block: list[ssa.Stmt],
  lit_defs: dict[int, ssa.LiteralTensor] | None = None,
  *,
  fast_math: bool = False,
) -> bool:
  """Rewrite bijective identity ``ssa.Scatter`` statements (``where is None``, ``dests == indices``,
  ``shape == init_tensor.shape``) into pure ``ssa.Map`` statements for any update combiner
  (``assign``, primitive binary ops via ``PRIMITIVE_AXIOMS``, or user-defined ``Fold`` / carries).

  Because each destination coordinate is visited exactly once, combining ``init[idx]`` with the
  contributed value in a ``Map`` is semantically identical while eliminating scatter atomics,
  privatization, redundant identity-initialized ``LiteralTensor``s, and unlocking Map fusion.
  """
  from ..syntax import ops
  from ..transforms.algebraic_properties import lookup_primitive_axiom

  if lit_defs is None:
    lit_defs = {}
  changed = False
  for i, s in enumerate(block):
    if isinstance(s, ssa.LiteralTensor):
      lit_defs[s.result.uid] = s
      continue
    if isinstance(s, ssa.Scatter) and s.where is None and s.updates:
      init_ts = s.init_tensor if isinstance(s.init_tensor, tuple) else (s.init_tensor,)
      res_ts = s.result if isinstance(s.result, tuple) else (s.result,)
      if (
        len(init_ts) == len(res_ts) == len(s.updates)
        and len(s.indices) == len(s.dests) == len(s.shape)
        and all(isinstance(d, ir.Var) and d.uid == iv.uid for d, iv in zip(s.dests, s.indices))
        and all(
          isinstance(it, ssa.Val)
          and it.is_tensor
          and isinstance(it.ty, TensorType)
          and isinstance(rt, ssa.Val)
          and rt.is_tensor
          and isinstance(rt.ty, TensorType)
          and it.dtype == rt.dtype
          and len(it.ty.shape) == len(s.shape)
          and all(_same_val_or_expr(d1, d2) for d1, d2 in zip(s.shape, it.ty.shape))
          for it, rt in zip(init_ts, res_ts)
        )
      ):
        new_body: list[ssa.Stmt] = list(s.body)
        yields: list[ir.Expr] = []
        ok = True
        idx = 0
        while idx < len(s.updates):
          upd = s.updates[idx]
          init_t = init_ts[idx]
          res_t = res_ts[idx]
          if upd.op == "assign":
            yields.append(ops.cast(upd.value, res_t.dtype))
            idx += 1
          elif upd.op == "fold" and upd.fold is not None:
            fld = upd.fold
            n_carries = len(fld.carries)
            if (
              idx + 1 + n_carries > len(s.updates)
              or any(s.updates[idx + 1 + k].op != "fold_carry" for k in range(n_carries))
              or not all(isinstance(st, ir.Assign) and not isinstance(st.var.type, BufType) for st in fld.combine)
            ):
              ok = False
              break
            cur_vals: list[ssa.Val] = []
            rhs_vals: list[ssa.Val] = []
            for k in range(1 + n_carries):
              uk = s.updates[idx + k]
              ik = init_ts[idx + k]
              a_t = fld.a.type if k == 0 else fld.carries[k - 1].a.type
              b_t = fld.b.type if k == 0 else fld.carries[k - 1].b.type
              cv = ssa.Val(f"idsc_cur_{idx}_{k}", a_t)
              rv = ssa.Val(f"idsc_rhs_{idx}_{k}", b_t)
              new_body.append(ssa.Const(cv, ops.cast(TensorGet(ik, s.indices), a_t)))
              new_body.append(ssa.Const(rv, ops.cast(uk.value, b_t)))
              cur_vals.append(cv)
              rhs_vals.append(rv)
            vm: dict[int, ir.Expr] = {fld.a.uid: cur_vals[0], fld.b.uid: rhs_vals[0]}
            for k, ck in enumerate(fld.carries):
              vm[ck.a.uid] = cur_vals[k + 1]
              vm[ck.b.uid] = rhs_vals[k + 1]
            for st_i, st in enumerate(fld.combine):
              assert isinstance(st, ir.Assign)
              nv = ssa.Val(f"idsc_{st.var.name}_{idx}_{st_i}", st.var.type)
              new_body.append(ssa.Const(nv, subst_ssa_expr(st.value, vm, {})))
              vm[st.var.uid] = nv
            comb_exprs = (fld.combined, *(ck.combined for ck in fld.carries))
            for k, ce in enumerate(comb_exprs):
              rk = res_ts[idx + k]
              yields.append(ops.cast(subst_ssa_expr(ce, vm, {}), rk.dtype))
            idx += 1 + n_carries
          elif upd.op == "fold_carry" or upd.fold is not None:
            ok = False
            break
          else:
            ax = lookup_primitive_axiom(upd.op, res_t.dtype, fast_math=fast_math)
            if ax is None or ax.arity != 2:
              ok = False
              break
            val_e = ops.cast(upd.value, res_t.dtype)
            has_const, fill_val = _lit_const_value(lit_defs.get(init_t.uid))
            can_elide_id = (
              has_const
              and ax.identity is not None
              and (ax.identity.exactness == "exact" or ax.identity.caveats == ("signed-zero",) or fast_math)
              and _matches_identity(fill_val, ax.identity.value, res_t.dtype)
            )
            if can_elide_id:
              yields.append(val_e)
            else:
              prim_op = ("ne" if res_t.dtype.kind == "b" else "bitxor") if upd.op == "xor" else upd.op
              yields.append(ops.prim(prim_op, (TensorGet(init_t, s.indices), val_e), res_t.dtype))
            idx += 1
        if ok:
          block[i] = ssa.Map(
            shape=s.shape,
            indices=s.indices,
            body=new_body,
            results=res_ts,
            yields=tuple(yields),
            ordered=s.ordered,
            parallel=s.parallel,
            loc=s.loc,
          )
          changed = True
          continue
    for sub in ssa_sub_blocks(s):
      if _rewrite_identity_scatter_to_map(sub, dict(lit_defs), fast_math=fast_math):
        changed = True
  return changed


def _collect_protected_backing_bufs(fn: ssa.Function) -> set[int]:
  """Collect ``ir.Var`` UIDs that may still be referenced outside pure SSA (e.g. legacy statements or results)."""
  protected: set[int] = set(fn.legacy_bufs)
  for r in fn.results:
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      protected.add(r.buf.uid)
    elif isinstance(r, ir.Var):
      protected.add(r.uid)
  for s in walk_ssa_stmts(fn.body):
    if isinstance(s, ssa.LegacyStmt):
      for sub in ir.walk_stmts([s.stmt]):
        if isinstance(sub, ir.Store):
          protected.add(sub.buf.uid)
        for e in ir.stmt_exprs(sub):
          for x in ir.walk_expr(e):
            if isinstance(x, ir.Var):
              protected.add(x.uid)
            elif isinstance(x, ir.Load):
              protected.add(x.buf.uid)
  return protected


def _dce_pure_ssa(
  block: list[ssa.Stmt],
  use_counts: dict[int, int],
  protected_bufs: set[int] | None = None,
) -> bool:
  changed = False
  out: list[ssa.Stmt] = []
  for s in block:
    if isinstance(s, SliceView) and use_counts.get(s.result.uid, 0) == 0:
      changed = True
      continue
    if (
      isinstance(s, ssa.LiteralTensor)
      and use_counts.get(s.result.uid, 0) == 0
      and (s.backing_buf is None or protected_bufs is None or s.backing_buf.uid not in protected_bufs)
    ):
      changed = True
      continue
    if isinstance(s, ssa.Map) and ssa_map_is_pure(s) and all(use_counts.get(r.uid, 0) == 0 for r in s.results):
      changed = True
      continue
    for sub in ssa_sub_blocks(s):
      if _dce_pure_ssa(sub, use_counts, protected_bufs):
        changed = True
    out.append(s)
  if changed:
    block[:] = out
  return changed


def ssa_algebraic_simplify(
  fn: ssa.Function,
  *,
  fuse_filters: bool = True,
  rematerialize_maps: bool = True,
  fuse_vertical: bool = True,
  fuse_siblings: bool = True,
  algebraic_reassociate: bool = True,
  fast_math: bool = False,
) -> ssa.Function:
  """Run Value-Level SSA fusion, algebraic reassociation, rematerialization, and DCE in place."""
  any_changed = False
  for sub in fn.subfunctions:
    if isinstance(sub, ssa.Function):
      ssa_algebraic_simplify(
        sub,
        fuse_filters=fuse_filters,
        rematerialize_maps=rematerialize_maps,
        fuse_vertical=fuse_vertical,
        fuse_siblings=fuse_siblings,
        algebraic_reassociate=algebraic_reassociate,
        fast_math=fast_math,
      )
      if getattr(sub, "_simplify_changed", False):
        any_changed = True
  while True:
    c_scat = _rewrite_identity_scatter_to_map(fn.body, fast_math=fast_math)
    use_counts = count_ssa_uses(fn)
    c_filt = _fuse_expand_reduce_in_block(fn.body, use_counts) if fuse_filters else False
    c_reassoc = ssa_algebraic_reassociate(fn, fast_math=fast_math) if algebraic_reassociate else False
    c_vert = ssa_fuse_vertical(fn) if fuse_vertical else False
    c_remat = ssa_rematerialize_expanding_maps(fn) if rematerialize_maps else False
    c_sib = ssa_fuse_siblings(fn) if fuse_siblings else False
    if c_scat or c_filt or c_reassoc or c_vert or c_remat or c_sib:
      use_counts = count_ssa_uses(fn)
    protected_bufs = _collect_protected_backing_bufs(fn)
    c_dce = _dce_pure_ssa(fn.body, use_counts, protected_bufs)
    if not (c_scat or c_filt or c_reassoc or c_vert or c_remat or c_sib or c_dce):
      break
    any_changed = True
  fn._simplify_changed = any_changed
  return fn


__all__ = ["ssa_algebraic_simplify", "ssa_rematerialize_expanding_maps"]
