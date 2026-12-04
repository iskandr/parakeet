"""Algebraic simplification passes on 5-op Value-Level SSA IR.

Includes:
* **Filter-Reduce Fusion** (``Reduce(Expand(0/1, p), body) -> Reduce(body, where=p)``):
  eliminates the temporary index compaction buffer and two-pass prefix sum when a
  0/1 boolean ``ssa.Expand(is_filter=True)`` feeds exclusively into an ``ssa.Reduce``.
* **Dead Pure SSA Elimination**: removes unused pure ``SliceView`` / ``ssa.Const``
  nodes left behind by rewrites.
"""

from __future__ import annotations

from ..ndtypes import Bool, Int64, ScalarType
from ..syntax import ir
from . import ir as ssa
from .ir import (
  SliceView,
  TensorGet,
  ssa_stmt_defs,
  ssa_stmt_reads,
  ssa_sub_blocks,
  subst_ssa_expr,
  walk_ssa_expr,
  walk_ssa_stmts,
)


def _count_ssa_uses(fn: ssa.Function) -> dict[int, int]:
  """Count total occurrences of every ``ssa.Val`` uid across statements and function results."""
  counts: dict[int, int] = {}

  def _add_expr(e: ir.Expr) -> None:
    for node in walk_ssa_expr(e):
      if isinstance(node, ssa.Val):
        counts[node.uid] = counts.get(node.uid, 0) + 1

  for s in walk_ssa_stmts(fn.body):
    for e in ssa_stmt_reads(s):
      _add_expr(e)
    if isinstance(s, ssa.Reduce):
      for f in s.folds:
        for st in f.combine:
          for ex in ir.stmt_exprs(st):
            _add_expr(ex)
    elif isinstance(s, ssa.Recur) and s.scan_fold is not None:
      for st in s.scan_fold.combine:
        for ex in ir.stmt_exprs(st):
          _add_expr(ex)

  for r in fn.results:
    if isinstance(r, ir.ArrayResult):
      _add_expr(r.buf)
      _add_expr(r.offset)
      for d in r.shape:
        _add_expr(d)
      for st in r.strides:
        _add_expr(st)
    elif isinstance(r, ir.Expr):
      _add_expr(r)
  return counts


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


def _dce_pure_ssa(block: list[ssa.Stmt], use_counts: dict[int, int]) -> bool:
  changed = False
  out: list[ssa.Stmt] = []
  for s in block:
    if isinstance(s, SliceView) and use_counts.get(s.result.uid, 0) == 0:
      changed = True
      continue
    for sub in ssa_sub_blocks(s):
      if _dce_pure_ssa(sub, use_counts):
        changed = True
    out.append(s)
  if changed:
    block[:] = out
  return changed


def ssa_algebraic_simplify(fn: ssa.Function, *, fuse_filters: bool = True) -> ssa.Function:
  """Run algebraic simplifications on ``fn`` in place (including ``Reduce(Expand(0/1, p)) -> Reduce(where=p)``)."""
  any_changed = False
  while True:
    use_counts = _count_ssa_uses(fn)
    c1 = _fuse_expand_reduce_in_block(fn.body, use_counts) if fuse_filters else False
    if c1:
      use_counts = _count_ssa_uses(fn)
    c2 = _dce_pure_ssa(fn.body, use_counts)
    if not (c1 or c2):
      break
    any_changed = True
  fn._simplify_changed = any_changed
  return fn


__all__ = ["ssa_algebraic_simplify"]
