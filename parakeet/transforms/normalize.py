"""Pre-fusion operator normalization passes.

Runs right after dead-code elimination so every downstream pass (fusion,
reduction interchange, tiling, and GPU shared-memory extraction) sees clean,
canonical operator statements:

* :func:`hoist_invariant_checks`: lifts loop-invariant ``Check`` statements
  out of ``IndexMap`` / ``IndexReduce`` / ``IndexFilter`` bodies, guarded by
  ``if prod(shape) > 0`` to preserve exact empty-array exception semantics.
* :func:`squeeze_unit_map`: drops ``Const(1)`` axes from ``IndexMap`` (turning
  ``keepdims=True`` ``(M, 1)`` maps into ``(M,)`` so they fuse cleanly).
* :func:`split_invariant_map`: hoists inner ``IndexReduce``s out of any
  ``IndexMap`` axes they do not depend on (leading, middle, or trailing),
  eliminating ``O(M * N^2)`` / ``O(M^2 * N)`` redundant recomputation in
  ``softmax``, ``layer_norm``, and column variance.
"""

from __future__ import annotations

from ..ndtypes import BufType, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import Cloner, defined, subst_expr
from ..syntax.ir import (
  Alloc,
  Assign,
  Check,
  Const,
  Expr,
  If,
  IndexFilter,
  IndexMap,
  IndexReduce,
  IndexScatter,
  Load,
  Scope,
  Store,
  Var,
)
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, imax, imul, iprod, isub
from .analysis import BufferInfo, IndexFacts, buffer_accesses, is_pure_expr
from .simplify import drop_buffers


def _ekey(e: Expr):
  if isinstance(e, Var):
    return ("v", e.uid)
  if isinstance(e, Const):
    return ("c", e.type, type(e.value), e.value)
  if isinstance(e, ir.Prim):
    return ("p", e.op, e.type, tuple(_ekey(a) for a in e.args))
  if isinstance(e, ir.Cast):
    return ("t", e.type, _ekey(e.arg))
  if isinstance(e, Load):
    return ("l", e.buf.uid, _ekey(e.index))
  if isinstance(e, ir.RtCall):
    return ("r", e.name, e.pure, e.type, tuple(_ekey(a) for a in e.args))
  return ("o", id(e))


def _resolve_loop_idx(e: Expr, local_defs: dict[int, Expr], bound_dims: dict[int, Expr]) -> tuple[Var, Expr] | None:
  """Follow straight-line pure assignments and lossless integer casts to a loop index var."""
  seen: set[int] = set()
  cur = e
  while True:
    if isinstance(cur, ir.Cast):
      if cur.type.kind in ("i", "u") and cur.arg.type.kind in ("i", "u") and cur.type.bits >= cur.arg.type.bits:
        cur = cur.arg
        continue
      return None
    if isinstance(cur, Var):
      if cur.uid in bound_dims:
        return cur, bound_dims[cur.uid]
      if cur.uid in local_defs and cur.uid not in seen:
        seen.add(cur.uid)
        cur = local_defs[cur.uid]
        continue
    return None


def _try_lift_check(
  chk: Check,
  local_defs: dict[int, Expr],
  bound_dims: dict[int, Expr],
  inner_defs: set[int],
  facts: IndexFacts,
) -> tuple[bool, Check | None]:
  """Try to eliminate or hoist ``chk`` out of an operator loop.

  Returns ``(ok, hoisted_or_None)`` where ``(True, None)`` means ``chk`` is
  provably implied by the loop bounds and can be dropped, ``(True, new_chk)``
  means ``new_chk`` is an equivalent loop-invariant check (valid when
  ``prod(shape) > 0``), and ``(False, None)`` means ``chk`` cannot be lifted.
  """
  if not (is_pure_expr(chk.cond) and all(is_pure_expr(a) for a in chk.args)):
    return False, None

  # 1. Directly loop-invariant check
  cond = facts.lift_outside(chk.cond, inner_defs)
  args = [facts.lift_outside(a, inner_defs) for a in chk.args]
  if cond is not None and all(a is not None for a in args):
    return True, Check(cond, chk.err, tuple(args))  # type: ignore[arg-type]

  # 2. Loop-index bounds check: (v >= 0), (v < bound), or (v >= 0 and v < bound)
  c = _inline_pure_expr(chk.cond, local_defs)

  def _is_positive_ext(e: Expr) -> bool:
    if isinstance(e, Const) and isinstance(e.value, int) and e.value > 0:
      return True
    if facts.is_proven_positive(e):
      return True
    # Any provably non-negative factor of an active non-empty loop bound is strictly > 0 inside the loop
    if facts.is_proven_nonneg(e):
      ke = facts.expr_key(e)
      for d in bound_dims.values():
        if facts.expr_key(d) == ke:
          return True
        rd = facts.resolve(d)
        if any(facts.expr_key(f) == ke for f in _mul_factors(rd)):
          return True
      for gdims, ga, gb in facts.guarded_eqs:
        if gdims <= frozenset(facts.expr_key(d) for d in bound_dims.values()):
          for g_side in (ga, gb):
            if any(facts.expr_key(f) == ke for f in _mul_factors(g_side)):
              return True
    return False

  def _bounded_nonneg_max(expr: Expr, used_uids: set[int]) -> Expr | None:
    """If ``expr`` is a non-negative sum of independent bounded loop expressions
    (loop indices ``v in [0, dim)`` or ``floordiv(v, d)`` with ``d > 0``), return its
    exact attained maximum expression ``max_expr`` over the non-empty loop box."""
    while (
      isinstance(expr, ir.Cast) and expr.type.kind == expr.arg.type.kind == "i" and expr.type.bits == expr.arg.type.bits
    ):
      expr = expr.arg
    if isinstance(expr, Const) and isinstance(expr.value, int) and expr.value >= 0:
      return expr
    if isinstance(expr, Var) and expr.uid in bound_dims:
      if expr.uid in used_uids:
        return None
      used_uids.add(expr.uid)
      return isub(bound_dims[expr.uid], ONE)
    if isinstance(expr, ir.Prim) and expr.op == "floordiv" and len(expr.args) == 2:
      num, den = expr.args
      if isinstance(num, Var) and num.uid in bound_dims and num.uid not in used_uids:
        den_ext = facts.lift_outside(den, inner_defs)
        if den_ext is not None and _is_positive_ext(den_ext):
          used_uids.add(num.uid)
          return ir.Prim("floordiv", (isub(bound_dims[num.uid], ONE), den_ext), expr.type)
    if isinstance(expr, ir.Prim) and expr.op == "add" and len(expr.args) == 2:
      m0 = _bounded_nonneg_max(expr.args[0], used_uids)
      if m0 is None:
        return None
      m1 = _bounded_nonneg_max(expr.args[1], used_uids)
      if m1 is None:
        return None
      return iadd(m0, m1)
    return None

  expr_arg_repl: dict[object, Expr] = {}

  def _lift_atom(atom: Expr) -> tuple[bool, Expr | None, dict[int, Expr]]:
    if isinstance(atom, ir.Prim) and atom.op == "ge" and len(atom.args) == 2:
      idx_info = _resolve_loop_idx(atom.args[0], local_defs, bound_dims)
      if idx_info is not None and isinstance(atom.args[1], Const) and atom.args[1].value == 0:
        return True, None, {}
      if isinstance(atom.args[1], Const) and atom.args[1].value == 0:
        if _bounded_nonneg_max(atom.args[0], set()) is not None:
          return True, None, {}
    if isinstance(atom, ir.Prim) and atom.op == "lt" and len(atom.args) == 2:
      idx_info = _resolve_loop_idx(atom.args[0], local_defs, bound_dims)
      if idx_info is not None:
        idx_var, dim = idx_info
        bound_ext = facts.lift_outside(atom.args[1], inner_defs)
        if bound_ext is not None:
          if facts.same_expr(dim, bound_ext):
            return True, None, {}
          # forall v in [0, dim): v < bound  <=>  dim <= bound (when dim > 0)
          # First failing index is max(0, bound)
          return True, cmp("le", dim, bound_ext), {idx_var.uid: imax(ZERO, bound_ext)}
      max_e = _bounded_nonneg_max(atom.args[0], set())
      if max_e is not None:
        max_ext = facts.lift_outside(max_e, inner_defs)
        bound_ext = facts.lift_outside(atom.args[1], inner_defs)
        if max_ext is not None and bound_ext is not None:
          # Prove floordiv(a, K) < floordiv(b, K) directly when K > 0 and b - a >= K
          # (e.g. (dim - 1) // 64 < (dim + 63) // 64 holds for every integer dim).
          me_u = _strip_lossless_int_cast(max_ext)
          be_u = _strip_lossless_int_cast(facts.resolve(bound_ext))
          if (
            isinstance(me_u, ir.Prim)
            and me_u.op == "floordiv"
            and len(me_u.args) == 2
            and isinstance(me_u.args[1], Const)
            and not isinstance(me_u.args[1].value, bool)
            and isinstance(me_u.args[1].value, int)
            and me_u.args[1].value > 0
            and isinstance(be_u, ir.Prim)
            and be_u.op == "floordiv"
            and len(be_u.args) == 2
            and isinstance(be_u.args[1], Const)
            and not isinstance(be_u.args[1].value, bool)
            and isinstance(be_u.args[1].value, int)
            and int(be_u.args[1].value) == int(me_u.args[1].value)
          ):
            k_c = int(me_u.args[1].value)
            gap = _affine_lower_bound_uncond(isub(be_u.args[0], iadd(me_u.args[0], Const(k_c, I))), facts, None)
            if gap is not None and gap >= 0:
              return True, None, {}
          expr_arg_repl[facts.expr_key(atom.args[0])] = max_ext
          return True, cmp("lt", max_ext, bound_ext), {}
    return False, None, {}

  conjuncts = list(c.args) if (isinstance(c, ir.Prim) and c.op == "and" and len(c.args) == 2) else [c]
  lifted_conds: list[Expr] = []
  arg_repl: dict[int, Expr] = {}
  for conj in conjuncts:
    ok, lc, repl = _lift_atom(conj)
    if not ok:
      return False, None
    if lc is not None:
      lifted_conds.append(lc)
    arg_repl.update(repl)

  if not lifted_conds:
    return True, None  # Provably always satisfied inside the loop!

  new_cond = lifted_conds[0]
  for extra in lifted_conds[1:]:
    new_cond = ir.Prim("and", (new_cond, extra), new_cond.type)

  new_args: list[Expr] = []
  for a in chk.args:
    lifted_a = facts.lift_outside(a, inner_defs)
    if lifted_a is not None:
      new_args.append(lifted_a)
      continue
    idx_info = _resolve_loop_idx(a, local_defs, bound_dims)
    if idx_info is not None and idx_info[0].uid in arg_repl:
      new_args.append(arg_repl[idx_info[0].uid])
      continue
    inlined_a = _inline_pure_expr(a, local_defs)
    ka = facts.expr_key(inlined_a)
    if ka in expr_arg_repl:
      new_args.append(expr_arg_repl[ka])
      continue
    return False, None
  return True, Check(new_cond, chk.err, tuple(new_args))


def _try_lift_check_stmt(
  st: ir.Stmt,
  local_defs: dict[int, Expr],
  bound_dims: dict[int, Expr],
  inner_defs: set[int],
  facts: IndexFacts,
) -> tuple[bool, ir.Stmt | None]:
  """Recursively lift a ``Check`` or pure check-only ``If`` statement out of an operator loop."""
  if isinstance(st, Check):
    return _try_lift_check(st, local_defs, bound_dims, inner_defs, facts)
  if isinstance(st, If) and not st.orelse and st.then and is_pure_expr(st.cond):
    inv_cond = facts.lift_outside(st.cond, inner_defs)
    if inv_cond is None:
      return False, None
    lifted_inner: list[ir.Stmt] = []
    for sub in st.then:
      ok, new_sub = _try_lift_check_stmt(sub, local_defs, bound_dims, inner_defs, facts)
      if not ok:
        return False, None
      if new_sub is not None:
        lifted_inner.append(new_sub)
    if not lifted_inner:
      return True, None
    return True, If(inv_cond, lifted_inner, [])
  return False, None


def hoist_checks_from_op(
  s: IndexMap | IndexReduce | IndexFilter | IndexScatter, facts: IndexFacts
) -> tuple[list[ir.Stmt], bool]:
  """Lift loop-invariant and loop-bound-implied :class:`Check` statements from the leading
  straight-line prefix of ``s`` before ``s``, guarded by ``if prod(shape) > 0``."""
  if isinstance(s, IndexMap):
    if s.ordered:
      return [s], False
    shape = s.shape
    index = s.index
    body = s.body
  elif isinstance(s, IndexReduce):
    if s.where is not None:
      return [s], False
    shape = s.shape
    index = s.index
    body = s.body
  elif isinstance(s, IndexFilter):
    shape = (s.n,)
    index = (s.index,)
    body = s.body
  elif isinstance(s, IndexScatter):
    shape = s.shape
    index = s.index
    body = s.body
  else:
    return [s], False

  bound_dims = {v.uid: d for v, d in zip(index, shape, strict=True)}
  bound = set(bound_dims)
  inner_defs = set(defined(body)) | bound
  local_defs: dict[int, Expr] = {}
  hoisted: list[ir.Stmt] = []
  kept: list[ir.Stmt] = []
  can_hoist = True
  modified = False
  for t in body:
    if can_hoist and isinstance(t, (Check, If)):
      ok, new_st = _try_lift_check_stmt(t, local_defs, bound_dims, inner_defs, facts)
      if ok:
        if new_st is not None:
          hoisted.append(new_st)
        modified = True
        continue
      # A non-hoistable Check or general If may raise/branch earlier: do not hoist later checks past it
      can_hoist = False
    elif isinstance(t, (ir.Store, ir.ForRange, ir.While, ir.ParLoop, *ir.OPERATORS)):
      can_hoist = False
    elif isinstance(t, Assign):
      if not is_pure_expr(t.value):
        can_hoist = False
      else:
        local_defs[t.var.uid] = t.value
    kept.append(t)

  if not modified:
    return [s], False

  body[:] = kept
  if isinstance(s, IndexMap):
    _dce_local_pure_assigns(body)
  if not hoisted:
    return [s], True
  # Only run hoisted checks when the operator actually has >= 1 iteration
  if all(_is_const_true_cmp(cmp("gt", d, ZERO), facts) for d in shape):
    return [*hoisted, s], True
  total = iprod(shape)
  return [If(cmp("gt", total, ZERO), list(hoisted), []), s], True


def squeeze_unit_reduce(s: IndexReduce) -> IndexReduce | None:
  """Drop ``Const(1)`` axes from a multi-axis ``IndexReduce`` by substituting ``0``."""
  if s.where is not None or len(s.shape) < 2 or not any(isinstance(d, Const) and d.value == 1 for d in s.shape):
    return None
  kept_shape: list[Expr] = []
  kept_index: list[Var] = []
  subst: dict[int, Expr] = {}
  for d, v in zip(s.shape, s.index):
    if isinstance(d, Const) and d.value == 1:
      subst[v.uid] = Const(0, v.type)
    else:
      kept_shape.append(d)
      kept_index.append(v)
  if not kept_shape:
    return None
  cl = Cloner(subst)
  for v in defined(s.body).values():
    cl.var(v)
  new_body = [cl.stmt(t) for t in s.body]
  new_folds = [
    ir.Fold(
      f.result,
      cl.expr(f.value),
      f.a,
      f.b,
      f.combine,
      f.combined,
      f.init,
      f.op,
      f.empty,
      carries=[ir.Carry(c.result, cl.expr(c.value), c.a, c.b, c.combined) for c in f.carries],
    )
    for f in s.folds
  ]
  return IndexReduce(
    tuple(kept_shape),
    tuple(kept_index),
    new_body,
    new_folds,
    cl.scope(s.scope),
    s.home,
    s.parallel,
    s.loc,
    s.pre,
    s.where,
    s.schedule,
  )


def squeeze_unit_map(s: IndexMap) -> IndexMap | None:
  """Drop ``Const(1)`` axes from an ``IndexMap`` by substituting ``0``.

  Turns ``keepdims=True`` maps like ``map i, j over (M, 1)`` into ``map i over (M,)``,
  enabling vertical and sibling fusion with ``(M,)`` consumers (e.g. ``layer_norm``)."""
  if len(s.shape) < 2 or not any(isinstance(d, Const) and d.value == 1 for d in s.shape):
    return None
  kept_shape: list[Expr] = []
  kept_index: list[Var] = []
  subst: dict[int, Expr] = {}
  for d, v in zip(s.shape, s.index):
    if isinstance(d, Const) and d.value == 1:
      subst[v.uid] = Const(0, v.type)
    else:
      kept_shape.append(d)
      kept_index.append(v)
  if not kept_shape:
    return None
  cl = Cloner(subst)
  for v in defined(s.body).values():
    cl.var(v)
  new_body = [cl.stmt(t) for t in s.body]
  return IndexMap(tuple(kept_shape), tuple(kept_index), new_body, cl.scope(s.scope), s.ordered, s.parallel, s.loc)


def split_invariant_map(s: IndexMap) -> list[ir.Stmt] | None:
  """Hoist an ``IndexReduce`` (and its setup) out of any ``IndexMap`` axes
  that it does not depend on (leading, middle, or trailing).

  Fixes ``O(M * N^2)`` / ``O(M^2 * N)`` redundant recomputation in expressions
  like ``x - np.max(x, axis=1, keepdims=True)`` (``softmax``, ``layer_norm``)
  and ``x - np.mean(x, axis=0, keepdims=True)`` (column variance / batch norm)."""
  if s.ordered or s.scope.owned or not s.shape:
    return None
  if all(isinstance(d, Const) and d.value == 1 for d in s.shape):
    return None
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  red_positions = [k for k, t in enumerate(body) if isinstance(t, IndexReduce)]
  if not red_positions:
    return None
  last_red = red_positions[-1]
  prefix = body[: last_red + 1]
  tail = body[last_red + 1 :]
  if not tail or any(isinstance(t, (ir.Store, ir.Alloc)) for t in prefix):
    return None
  used_uids = {
    x.uid for st in ir.walk_stmts(prefix) for e in ir.stmt_exprs(st) for x in ir.walk_expr(e) if isinstance(x, Var)
  }
  used_axes = [k for k, idx_var in enumerate(s.index) if idx_var.uid in used_uids]
  inv_axes = [k for k, idx_var in enumerate(s.index) if idx_var.uid not in used_uids]
  if not inv_axes:
    return _split_individual_invariant_reduces(s, body, red_positions)

  prefix_can_raise = any(
    isinstance(x, Check) or (isinstance(x, IndexReduce) and any(f.empty is not None for f in x.folds))
    for x in ir.walk_stmts(prefix)
  )
  inv_shape = tuple(s.shape[k] for k in inv_axes)
  inv_index = tuple(s.index[k] for k in inv_axes)
  if not used_axes:
    parent_scope = s.scope.parent
    if parent_scope is None:
      return None
    tail_used_uids = {
      x.uid for st in ir.walk_stmts(tail) for e in ir.stmt_exprs(st) for x in ir.walk_expr(e) if isinstance(x, Var)
    }
    prefix_defs: list[Var] = []
    seen_def_uids: set[int] = set()
    for st_p in prefix:
      for v in ir.stmt_defs(st_p):
        if v.uid in tail_used_uids and v.uid not in seen_def_uids:
          if isinstance(v.type, BufType):
            return None
          seen_def_uids.add(v.uid)
          prefix_defs.append(v)
    # Keep hoisted prefix inside a 1-element parallel IndexMap writing live scalar
    # results to 1-element buffers so GPU backends stay 100% device-resident (0 D2H
    # downloads) while CPU still runs the reduction once instead of O(N) times.
    p_sc = Scope("loop", parent_scope)
    allocs: list[ir.Stmt] = []
    stores: list[ir.Stmt] = []
    tail_loads: list[ir.Stmt] = []
    tail_subst: dict[int, Expr] = {}
    for v in prefix_defs:
      buf_v = Var(f"inv_{v.name}", BufType(v.type))
      parent_scope.owned.append(buf_v)
      allocs.append(Alloc(buf_v, ONE))
      stores.append(Store(buf_v, ZERO, v))
      lv = Var(v.name, v.type)
      tail_loads.append(Assign(lv, Load(buf_v, ZERO)))
      tail_subst[v.uid] = lv
    for st_p in prefix:
      if isinstance(st_p, IndexReduce):
        st_p.home = p_sc
        st_p.scope.parent = p_sc
    prefix_map = IndexMap(
      (ONE,),
      (Var("_inv0", I),),
      prefix + stores + [ir.ReleaseScope(p_sc)],
      p_sc,
      False,
      s.parallel,
      s.loc,
    )
    tail_scope = Scope("loop", parent_scope)
    tail_cl = Cloner(tail_subst)
    new_tail = [tail_cl.stmt(t) for t in tail]
    inner_map = IndexMap(
      inv_shape,
      inv_index,
      tail_loads + new_tail + [ir.ReleaseScope(tail_scope)],
      tail_scope,
      False,
      s.parallel,
      s.loc,
    )
    if prefix_can_raise:
      return allocs + [If(cmp("gt", iprod(s.shape), ZERO), [prefix_map, inner_map], [])]
    return allocs + [prefix_map, inner_map]

  tail_scope = Scope("loop", s.scope)
  inner_map = IndexMap(
    inv_shape,
    inv_index,
    tail + [ir.ReleaseScope(tail_scope)],
    tail_scope,
    False,
    False,
    s.loc,
  )

  inner_block: list[ir.Stmt] = prefix + [inner_map]
  if prefix_can_raise:
    inner_block = [If(cmp("gt", iprod(inv_shape), ZERO), inner_block, [])]
  outer_map = IndexMap(
    tuple(s.shape[k] for k in used_axes),
    tuple(s.index[k] for k in used_axes),
    inner_block + [ir.ReleaseScope(s.scope)],
    s.scope,
    False,
    s.parallel,
    s.loc,
  )
  return [outer_map]


def _row_major_flat(coords: tuple[Expr, ...], shape: tuple[Expr, ...]) -> Expr:
  if not coords:
    return ZERO
  acc: Expr = coords[0]
  for c, d in zip(coords[1:], shape[1:], strict=True):
    acc = iadd(imul(acc, d), c)
  return acc


def _split_individual_invariant_reduces(
  s: IndexMap, body: list[ir.Stmt], red_positions: list[int]
) -> list[ir.Stmt] | None:
  """Hoist individual ``IndexReduce`` statements inside ``s`` that depend on a strict subset
  of ``s.index`` axes (e.g. ``pop_q[:, None] + pop_l[None, :]`` where two independent per-axis
  reductions together cover all axes of ``s``)."""
  parent_scope = s.scope.parent
  if parent_scope is None or len(s.shape) < 2:
    return None
  # Only hoist reductions from the pure read-only prefix before any Store/Alloc.
  first_side_effect = len(body)
  for k, t in enumerate(body):
    if isinstance(t, (ir.Store, ir.Alloc)):
      first_side_effect = k
      break
  # Track per-var single-def positions in body[:first_side_effect].
  def_pos: dict[int, int] = {}
  def_counts: dict[int, int] = {}
  for k in range(first_side_effect):
    for v in ir.stmt_defs(body[k]):
      def_counts[v.uid] = def_counts.get(v.uid, 0) + 1
      def_pos[v.uid] = k

  hoisted_allocs: list[ir.Stmt] = []
  hoisted_maps: list[ir.Stmt] = []
  hoisted_guarded: list[ir.Stmt] = []
  replacements: dict[int, list[ir.Stmt]] = {}
  hoisted_red_positions: set[int] = set()

  for r_pos in red_positions:
    if r_pos >= first_side_effect:
      continue
    red = body[r_pos]
    assert isinstance(red, IndexReduce)
    if any(isinstance(t, (ir.Store, ir.Alloc)) for t in ir.walk_stmts([red])):
      continue
    # Backward slice of pure scalar Assigns in body[:r_pos] feeding `red`.
    red_local_defs = set(defined([red]))
    needed: set[int] = {
      x.uid
      for st_r in ir.walk_stmts([red])
      for e in ir.stmt_exprs(st_r)
      for x in ir.walk_expr(e)
      if isinstance(x, Var) and x.uid not in red_local_defs
    }
    slice_idxs: list[int] = []
    ok_slice = True
    work = list(needed)
    visited_pos: set[int] = set()
    while work:
      u = work.pop()
      p = def_pos.get(u)
      if p is None or p >= r_pos:
        continue
      if p in visited_pos:
        continue
      if def_counts.get(u, 0) != 1 or p in hoisted_red_positions:
        ok_slice = False
        break
      st_p = body[p]
      if not isinstance(st_p, Assign) or isinstance(st_p.var.type, BufType):
        ok_slice = False
        break
      if any(isinstance(x, ir.RtCall) and not x.pure for x in ir.walk_expr(st_p.value)):
        ok_slice = False
        break
      visited_pos.add(p)
      slice_idxs.append(p)
      for x in ir.walk_expr(st_p.value):
        if isinstance(x, Var) and x.uid not in needed:
          needed.add(x.uid)
          work.append(x.uid)
    if not ok_slice:
      continue
    slice_idxs.sort()
    slice_stmts = [body[p] for p in slice_idxs]
    red_can_raise = any(
      isinstance(x, Check) or (isinstance(x, IndexReduce) and any(f.empty is not None for f in x.folds))
      for x in ir.walk_stmts([*slice_stmts, red])
    ) or any(
      isinstance(x, ir.Prim)
      and x.op in ("div", "mod", "floordiv")
      and isinstance(x.type, ScalarType)
      and x.type.kind in "iu"
      for st_x in ir.walk_stmts([*slice_stmts, red])
      for e in ir.stmt_exprs(st_x)
      for x in ir.walk_expr(e)
    )
    # Do not reorder a raising/trapping reduction past an earlier Check in body.
    if red_can_raise and any(isinstance(x, Check) for k_prev in range(r_pos) for x in ir.walk_stmts([body[k_prev]])):
      continue
    all_slice_uids = {
      x.uid
      for st_s in ir.walk_stmts([*slice_stmts, red])
      for e in ir.stmt_exprs(st_s)
      for x in ir.walk_expr(e)
      if isinstance(x, Var)
    }
    used_axes = [k for k, iv in enumerate(s.index) if iv.uid in all_slice_uids]
    inv_axes = [k for k, iv in enumerate(s.index) if iv.uid not in all_slice_uids]
    if not inv_axes:
      continue

    res_vars: list[Var] = []
    for f in red.folds:
      res_vars.append(f.result)
      for cy in f.carries:
        res_vars.append(cy.result)
    if not res_vars or any(isinstance(v.type, BufType) for v in res_vars):
      continue

    used_shape = tuple(s.shape[k] for k in used_axes)
    used_index = tuple(s.index[k] for k in used_axes)
    p_sc = Scope("loop", parent_scope)
    if used_axes:
      map_shape = used_shape
      map_index = tuple(Var(s.index[k].name, I) for k in used_axes)
      subst: dict[int, Expr] = {s.index[k].uid: ni for k, ni in zip(used_axes, map_index, strict=True)}
      buf_count = iprod(used_shape)
    else:
      map_shape = (ONE,)
      map_index = (Var("_inv0", I),)
      subst = {}
      buf_count = ONE

    cl = Cloner(subst, home=p_sc)
    cl.scopes[id(s.scope)] = p_sc
    for v in defined([*slice_stmts, red]).values():
      cl.var(v)
    cloned_slice = [cl.stmt(st_p) for st_p in slice_stmts]
    cloned_red = cl.stmt(red)
    assert isinstance(cloned_red, IndexReduce)

    flat_store = _row_major_flat(map_index if used_axes else (), used_shape)
    flat_load = _row_major_flat(used_index, used_shape)
    stores: list[ir.Stmt] = []
    loads: list[ir.Stmt] = []
    for rv in res_vars:
      buf_v = Var(f"inv_{rv.name}", BufType(rv.type))
      parent_scope.owned.append(buf_v)
      hoisted_allocs.append(Alloc(buf_v, buf_count))
      stores.append(Store(buf_v, flat_store, cl.var(rv)))
      loads.append(Assign(rv, Load(buf_v, flat_load)))

    hmap = IndexMap(
      map_shape,
      map_index,
      [*cloned_slice, cloned_red, *stores, ir.ReleaseScope(p_sc)],
      p_sc,
      False,
      s.parallel,
      s.loc,
    )
    if red_can_raise:
      hoisted_guarded.append(hmap)
    else:
      hoisted_maps.append(hmap)
    replacements[r_pos] = loads
    hoisted_red_positions.add(r_pos)

  if not replacements:
    return None

  new_body: list[ir.Stmt] = []
  for k, t in enumerate(body):
    if k in replacements:
      new_body.extend(replacements[k])
    else:
      new_body.append(t)
  new_body.append(ir.ReleaseScope(s.scope))
  s.body[:] = new_body
  _dce_local_pure_assigns(s.body)

  result: list[ir.Stmt] = [*hoisted_allocs, *hoisted_maps]
  if hoisted_guarded:
    result.append(If(cmp("gt", iprod(s.shape), ZERO), hoisted_guarded, []))
  result.append(s)
  return result


def _inline_pure_expr(e: Expr, defs: dict[int, Expr], depth: int = 16) -> Expr:
  """Substitute straight-line pure local definitions into ``e``."""
  if depth <= 0:
    return e
  if isinstance(e, Var):
    d = defs.get(e.uid)
    return _inline_pure_expr(d, defs, depth - 1) if d is not None else e
  if isinstance(e, ir.Prim):
    return ir.Prim(e.op, tuple(_inline_pure_expr(a, defs, depth - 1) for a in e.args), e.type)
  if isinstance(e, ir.Cast):
    return ir.Cast(_inline_pure_expr(e.arg, defs, depth - 1), e.type)
  if isinstance(e, Load):
    return Load(e.buf, _inline_pure_expr(e.index, defs, depth - 1))
  if isinstance(e, ir.RtCall):
    return ir.RtCall(e.name, tuple(_inline_pure_expr(a, defs, depth - 1) for a in e.args), e.type, e.pure)
  return e


def _expr_matches_indexed(e: Expr, template: Expr, idx_uid: int, arg_aliases: set[int]) -> bool:
  """True if ``e`` is identical to ``template`` with ``idx_uid`` replaced by a var in ``arg_aliases``."""
  if isinstance(template, Var) and template.uid == idx_uid:
    return isinstance(e, Var) and e.uid in arg_aliases
  if type(e) is not type(template):
    return False
  if isinstance(e, Var):
    return e.uid == template.uid  # type: ignore[union-attr]
  if isinstance(e, Const):
    return e.type == template.type and e.value == template.value and type(e.value) is type(template.value)  # type: ignore[union-attr]
  if isinstance(e, Load):
    return e.buf.uid == template.buf.uid and _expr_matches_indexed(e.index, template.index, idx_uid, arg_aliases)  # type: ignore[union-attr]
  if isinstance(e, ir.Cast):
    return e.type == template.type and _expr_matches_indexed(e.arg, template.arg, idx_uid, arg_aliases)  # type: ignore[union-attr]
  if isinstance(e, ir.Prim):
    return (
      e.op == template.op  # type: ignore[union-attr]
      and e.type == template.type
      and len(e.args) == len(template.args)  # type: ignore[union-attr]
      and all(_expr_matches_indexed(a, b, idx_uid, arg_aliases) for a, b in zip(e.args, template.args))  # type: ignore[union-attr]
    )
  if isinstance(e, ir.RtCall):
    return (
      e.name == template.name  # type: ignore[union-attr]
      and e.pure
      and template.pure  # type: ignore[union-attr]
      and e.type == template.type
      and len(e.args) == len(template.args)  # type: ignore[union-attr]
      and all(_expr_matches_indexed(a, b, idx_uid, arg_aliases) for a, b in zip(e.args, template.args))  # type: ignore[union-attr]
    )
  return False


def _is_inbounds_check_for(cond: Expr, aliases: set[int], shape_k) -> bool:
  """True for ``(a >= 0) and (a < shape)`` where ``a`` is in ``aliases``."""
  if not (isinstance(cond, ir.Prim) and cond.op == "and" and len(cond.args) == 2):
    return False
  lo, hi = cond.args
  if not (isinstance(lo, ir.Prim) and lo.op == "ge" and isinstance(lo.args[0], Var) and lo.args[0].uid in aliases):
    return False
  if not (isinstance(lo.args[1], Const) and lo.args[1].value == 0):
    return False
  if not (isinstance(hi, ir.Prim) and hi.op == "lt" and isinstance(hi.args[0], Var) and hi.args[0].uid in aliases):
    return False
  return _ekey(hi.args[1]) == shape_k


def reuse_extrema_values(block: list[ir.Stmt], binfo: BufferInfo | None = None) -> tuple[list[ir.Stmt], bool]:
  """Replace ``f(arg)`` after a pure 1-D ``argmin``/``argmax`` reduction ``(best, arg)``
  with ``best`` and drop the redundant bounds check on ``arg``.

  Eliminates redundant recomputation of patterns like ``i = np.argmax(gain); return i, gain[i]``
  and avoids host-side array downloads when ``gain`` lives on a GPU."""
  # Active records: list of dicts with keys idx_uid, shape_k, val_expr, best_var, read_bufs, read_vars, aliases
  active: list[dict] = []
  out: list[ir.Stmt] = []
  changed = False

  def invalidate_for_stmt(st: ir.Stmt) -> None:
    if not active:
      return
    if isinstance(st, (If, ir.ForRange, ir.While, ir.ParLoop, ir.IndexTile)):
      active.clear()
      return
    written_bufs: set[int] = set()
    written_vars: set[int] = set()
    impure = False
    for sub in ir.walk_stmts([st]):
      if isinstance(sub, ir.Store):
        written_bufs.add(sub.buf.uid)
      elif isinstance(sub, IndexScatter):
        written_bufs.update(u.buf.uid for u in sub.updates)
      elif isinstance(sub, Assign):
        written_vars.add(sub.var.uid)
        if any(isinstance(x, ir.RtCall) and not x.pure for x in ir.walk_expr(sub.value)):
          impure = True
      elif isinstance(sub, ir.Release):
        written_bufs.add(sub.var.uid)
    if impure:
      active.clear()
      return
    kept = []
    for rec in active:
      buf_conflict = (
        binfo.may_alias(rec["read_bufs"], written_bufs) if binfo is not None else bool(rec["read_bufs"] & written_bufs)
      )
      if not buf_conflict and not (rec["read_vars"] & written_vars):
        kept.append(rec)
    active[:] = kept

  for s in block:
    if isinstance(s, IndexReduce):
      invalidate_for_stmt(s)
      out.append(s)
      if len(s.shape) == 1 and s.where is None and not s.scope.owned:
        local_defs: dict[int, Expr] = {}
        pure_body = True
        for t in s.body:
          if isinstance(t, (ir.Comment, ir.ReleaseScope)):
            continue
          if isinstance(t, Assign) and is_pure_expr(t.value):
            local_defs[t.var.uid] = t.value
          else:
            pure_body = False
            break
        if pure_body:
          idx_v = s.index[0]
          shape_k = _ekey(s.shape[0])
          shape_vars = {x.uid for x in ir.walk_expr(s.shape[0]) if isinstance(x, Var)}
          for f in s.folds:
            if f.op in ("argmin", "argmax") and f.init is None and f.empty is not None and len(f.carries) == 1:
              cy = f.carries[0]
              cy_val = _inline_pure_expr(cy.value, local_defs)
              while isinstance(cy_val, ir.Cast):
                cy_val = cy_val.arg
              if isinstance(cy_val, Var) and cy_val.uid == idx_v.uid:
                val_expr = _inline_pure_expr(f.value, local_defs)
                if is_pure_expr(val_expr):
                  rbufs = {x.buf.uid for x in ir.walk_expr(val_expr) if isinstance(x, Load)}
                  rvars = {x.uid for x in ir.walk_expr(val_expr) if isinstance(x, Var) and x.uid != idx_v.uid}
                  rvars |= shape_vars
                  active.append(
                    {
                      "idx_uid": idx_v.uid,
                      "shape_k": shape_k,
                      "val_expr": val_expr,
                      "best_var": f.result,
                      "read_bufs": rbufs,
                      "read_vars": rvars,
                      "aliases": {cy.result.uid},
                    }
                  )
      continue

    if active and isinstance(s, Check):
      if any(_is_inbounds_check_for(s.cond, rec["aliases"], rec["shape_k"]) for rec in active):
        changed = True
        continue

    if active and isinstance(s, Assign):
      val = s.value
      # Track pure copies / non-narrowing integer casts / negative-index wraps of arg
      for rec in active:
        aliases = rec["aliases"]
        if isinstance(val, Var) and val.uid in aliases:
          aliases.add(s.var.uid)
        elif (
          isinstance(val, ir.Cast)
          and isinstance(val.arg, Var)
          and val.arg.uid in aliases
          and val.type.kind in "iu"
          and val.arg.type.kind in "iu"
          and val.type.bits >= val.arg.type.bits
        ):
          aliases.add(s.var.uid)
        elif (
          isinstance(val, ir.Prim)
          and val.op == "select"
          and len(val.args) == 3
          and isinstance(val.args[0], ir.Prim)
          and val.args[0].op == "lt"
          and isinstance(val.args[0].args[0], Var)
          and val.args[0].args[0].uid in aliases
          and isinstance(val.args[0].args[1], Const)
          and val.args[0].args[1].value == 0
          and isinstance(val.args[1], ir.Prim)
          and val.args[1].op == "add"
          and isinstance(val.args[1].args[0], Var)
          and val.args[1].args[0].uid in aliases
          and _ekey(val.args[1].args[1]) == rec["shape_k"]
          and isinstance(val.args[2], Var)
          and val.args[2].uid in aliases
        ):
          aliases.add(s.var.uid)
        else:
          aliases.discard(s.var.uid)
      # Replace re-evaluation of the reduced expression at arg with best_var
      replaced = False
      for rec in active:
        if _expr_matches_indexed(val, rec["val_expr"], rec["idx_uid"], rec["aliases"]):
          best = rec["best_var"]
          if s.var.type == best.type or (s.var.type.kind == best.type.kind and s.var.type.bits == best.type.bits):
            out.append(Assign(s.var, cast(best, s.var.type)))
            changed = True
            replaced = True
            break
      invalidate_for_stmt(s)
      if not replaced:
        out.append(s)
      continue

    invalidate_for_stmt(s)
    out.append(s)
  return out, changed


def unswitch_invariant_if_map(s: IndexMap, owner: ir.Scope | None = None) -> list[ir.Stmt] | None:
  """Unswitch a top-level loop-invariant ``If`` containing an ``IndexReduce`` out of ``IndexMap``.

  For example, ``loop_lift`` wraps unseeded/carried reductions (like online LSE or argmin)
  in ``If(n > 0, then=[IndexReduce(n, ...)], orelse=[])``.  When ``n > 0`` does not depend
  on the enclosing ``IndexMap`` indices or locals, hoisting the ``If`` outside the ``IndexMap``
  exposes the ``IndexReduce`` directly to ``pairwise_fold`` (CPU) and ``WarpRowReducePlan`` (GPU)."""
  if s.ordered or s.scope.owned:
    return None
  body = [t for t in s.body if not (isinstance(t, ir.ReleaseScope) and t.scope is s.scope)]
  # Find the first top-level If that contains an IndexReduce and whose cond is loop-invariant
  local_defs = {v.uid for v in s.index}
  for t in ir.walk_stmts(body):
    for v in ir.stmt_defs(t):
      local_defs.add(v.uid)
  _, writes = buffer_accesses(body)
  target_pos = None
  for idx, t in enumerate(body):
    if not isinstance(t, ir.If):
      continue
    # Only unswitch carried/structured reductions (e.g. loop_lift's `If(stop > 0, [IndexReduce(online_lse)])`);
    # simple primitive reductions (max/sum) must stay flat siblings for monoidal_tile fusion.
    if not any(
      isinstance(sub, IndexReduce) and any(f.carries or f.combine for f in sub.folds)
      for sub in ir.walk_stmts(t.then + t.orelse)
    ):
      continue
    if not is_pure_expr(t.cond):
      continue
    cond_vars = {x.uid for x in ir.walk_expr(t.cond) if isinstance(x, Var)}
    cond_loads = {x.buf.uid for x in ir.walk_expr(t.cond) if isinstance(x, ir.Load)}
    if (cond_vars & local_defs) or (cond_loads & writes):
      continue
    target_pos = idx
    break
  if target_pos is None:
    return None

  if_stmt = body[target_pos]
  assert isinstance(if_stmt, ir.If)
  prefix = body[:target_pos]
  suffix = body[target_pos + 1 :]
  parent_scope = s.scope.parent if owner is None else owner

  def _make_branch_map(branch_stmts: list[ir.Stmt]) -> IndexMap:
    new_scope = ir.Scope(s.scope.kind, parent_scope)
    cl = Cloner({}, home=new_scope)
    new_index = tuple(cl.var(v) for v in s.index)
    # Register all defined vars in prefix + branch_stmts + suffix
    raw_stmts = [*prefix, *branch_stmts, *suffix]
    for st in ir.walk_stmts(raw_stmts):
      for v in ir.stmt_defs(st):
        if v.uid not in cl.m:
          cl.var(v)
    new_body = [cl.stmt(st) for st in raw_stmts]
    new_body.append(ir.ReleaseScope(new_scope))
    return IndexMap(
      shape=s.shape,
      index=new_index,
      body=new_body,
      scope=new_scope,
      ordered=s.ordered,
      parallel=s.parallel,
      loc=s.loc,
    )

  then_map = _make_branch_map(if_stmt.then)
  else_map = _make_branch_map(if_stmt.orelse)
  return [ir.If(if_stmt.cond, [then_map], [else_map])]


def unroll_small_nested_reduce(r: IndexReduce, facts: IndexFacts, *, allow_carried: bool = False) -> bool:
  """Unroll a small static-constant 1-D inner ``IndexReduce`` (``1 <= K <= 8``) inside ``r.body``.

  Turns inner tiny feature dot-products / squared distances (e.g. 3-D Sinkhorn / N-body) into
  straight-line scalar assignments, enabling GPU ``WarpRowReducePlan`` and SIMD vectorization.

  By default, skips outer carried reductions so ``pairwise_fold`` can match and register-tile
  pairwise score reductions (e.g. ``pairwise_knn`` with ``D <= 8``) first; ``pairwise_fold``
  invokes this with ``allow_carried=True`` on any surviving untiled carried reductions."""
  if not allow_carried and any(f.carries for f in r.folds):
    return False
  changed = False
  new_body: list[ir.Stmt] = []
  for st in r.body:
    if (
      isinstance(st, IndexReduce)
      and len(st.shape) == 1
      and st.where is None
      and not st.pre
      and not st.scope.owned
      and len(st.folds) == 1
    ):
      f = st.folds[0]
      k_info, k_deps = facts.dim_info(st.shape[0])
      pure_combine = all(
        isinstance(b, (ir.Comment, ir.ReleaseScope))
        or (isinstance(b, Assign) and not isinstance(b.var.type, ir.BufType) and is_pure_expr(b.value))
        for b in f.combine
      )
      if (
        k_info.exact is not None
        and 1 <= k_info.exact <= 8
        and not f.carries
        and f.init is not None
        and is_pure_expr(f.init)
        and is_pure_expr(f.value)
        and (
          (f.op in ops.ALL_OPS and not f.combine)
          or (f.combined is not None and is_pure_expr(f.combined) and pure_combine)
        )
        and all(
          isinstance(b, (ir.Comment, ir.ReleaseScope))
          or (isinstance(b, Assign) and not isinstance(b.var.type, ir.BufType) and is_pure_expr(b.value))
          for b in st.body
        )
      ):
        facts.commit_dim_guards(k_deps)
        acc: Expr = f.init
        init_resolved = facts.defs.get(f.init.uid, f.init) if isinstance(f.init, ir.Var) else f.init
        k_var = st.index[0]
        for k_i in range(k_info.exact):
          k_cl = Cloner({k_var.uid: Const(k_i, ops.I)}, home=r.scope)
          for b in st.body:
            if isinstance(b, Assign):
              k_cl.var(b.var)
              new_body.append(k_cl.stmt(b))
          term = k_cl.expr(f.value)
          if k_i == 0 and f.op == "add" and isinstance(init_resolved, Const) and float(init_resolved.value) == 0.0:
            acc = term
          elif not f.combine and f.op in ops.ALL_OPS:
            acc = ops.prim(f.op, (acc, term), f.a.type)
          else:
            c_cl = Cloner({f.a.uid: acc, f.b.uid: term}, home=r.scope)
            for cb in f.combine:
              if isinstance(cb, Assign):
                c_cl.var(cb.var)
                new_body.append(c_cl.stmt(cb))
            assert f.combined is not None
            acc = c_cl.expr(f.combined)
        new_body.append(Assign(f.result, acc))
        changed = True
        continue
    new_body.append(st)
  if changed:
    r.body[:] = new_body
  return changed


def _row_major_index(indices: tuple[Var, ...], shape: tuple[Expr, ...]) -> Expr:
  if not indices:
    return ZERO
  acc: Expr = indices[0]
  for idx, dim in zip(indices[1:], shape[1:]):
    acc = iadd(imul(acc, dim), idx)
  return acc


def _mul_factors(e: Expr) -> list[Expr]:
  out: list[Expr] = []
  stack: list[Expr] = [e]
  while stack:
    cur = stack.pop()
    if isinstance(cur, ir.Prim) and cur.op == "mul" and len(cur.args) == 2:
      stack.append(cur.args[1])
      stack.append(cur.args[0])
    else:
      out.append(cur)
  return out


def _rewrite_flat_loads(e: Expr, flat_root: Expr, src_flat: Expr, loop_uids: set[int], loc: IndexFacts) -> Expr | None:
  """Rewrite pure value expression ``e`` so loop-dependent ``Load`` indices matching ``flat_root``
  use ``src_flat``; return ``None`` if any other loop-dependent variable remains."""
  if isinstance(e, (Const, ir.Null)):
    return e
  if isinstance(e, Var):
    return None if e.uid in loop_uids else e
  if isinstance(e, Load):
    if loc.same_expr(e.index, flat_root):
      return Load(e.buf, src_flat)
    sub_idx = _rewrite_flat_loads(e.index, flat_root, src_flat, loop_uids, loc)
    return None if sub_idx is None else Load(e.buf, sub_idx)
  if isinstance(e, ir.Cast):
    arg = _rewrite_flat_loads(e.arg, flat_root, src_flat, loop_uids, loc)
    return None if arg is None else ir.Cast(arg, e.type)
  if isinstance(e, ir.Prim):
    args = tuple(_rewrite_flat_loads(a, flat_root, src_flat, loop_uids, loc) for a in e.args)
    if any(a is None for a in args):
      return None
    return ir.Prim(e.op, args, e.type)  # type: ignore[arg-type]
  if isinstance(e, ir.RtCall) and e.pure:
    args = tuple(_rewrite_flat_loads(a, flat_root, src_flat, loop_uids, loc) for a in e.args)
    if any(a is None for a in args):
      return None
    return ir.RtCall(e.name, args, e.type, e.pure)  # type: ignore[arg-type]
  return None


def _scatter_update_groups(updates: list[ir.ScatterUpdate]) -> list[tuple[ir.ScatterUpdate, ...]] | None:
  """Group scatter updates into independent scalar updates or coupled ``(fold, *fold_carry)`` tuples."""
  groups: list[tuple[ir.ScatterUpdate, ...]] = []
  i = 0
  n = len(updates)
  while i < n:
    u = updates[i]
    if u.op == "fold":
      if u.fold is None:
        return None
      n_carries = len(u.fold.carries)
      if i + 1 + n_carries > n:
        return None
      carries = tuple(updates[i + 1 : i + 1 + n_carries])
      if any(c.op != "fold_carry" for c in carries):
        return None
      groups.append((u, *carries))
      i += 1 + n_carries
    elif u.op == "fold_carry":
      return None
    else:
      groups.append((u,))
      i += 1
  return groups


def _zero_const_for_elt(elt) -> Const:
  if elt.kind == "b":
    return Const(False, elt)
  if elt.kind == "f":
    return Const(0.0, elt)
  return Const(0, elt)


def _float_bits_equal(a: object, b: object) -> bool:
  import math

  fa, fb = float(a), float(b)
  if math.isnan(fa) and math.isnan(fb):
    return True
  if math.isnan(fa) or math.isnan(fb):
    return False
  if fa != fb:
    return False
  return math.copysign(1.0, fa) == math.copysign(1.0, fb)


def _zero_is_strict_ieee_left_identity(
  stmts: list[ir.Stmt],
  left_vars: list[Var],
  right_vars: list[Var],
  outs: list[Expr],
  elts: list,
) -> bool:
  """Verify bit-exact IEEE-754 left identity ``combine(0, b) == b`` (preserving ``±inf``,
  ``NaN``, and signed zero ``-0.0``) for any floating-point field in ``elts``."""
  if all(elt.kind != "f" for elt in elts):
    return True
  from .algebraic_properties import _cast_concrete, _eval_ir_block_concrete

  float_probes = (0.0, -0.0, 1.25, -1.25, float("inf"), float("-inf"), float("nan"))
  int_probes = (0, 1, -1)
  bool_probes = (False, True)
  zero_left = {
    lv.uid: _cast_concrete(False if elt.kind == "b" else (0.0 if elt.kind == "f" else 0), elt)
    for lv, elt in zip(left_vars, elts)
  }
  # Probe each field over its full boundary set while holding other fields at representative values
  base_right = [_cast_concrete(True if elt.kind == "b" else (1.25 if elt.kind == "f" else 1), elt) for elt in elts]
  probe_vectors: list[list] = [list(base_right)]
  for k, elt in enumerate(elts):
    pvals = float_probes if elt.kind == "f" else (bool_probes if elt.kind == "b" else int_probes)
    for pv in pvals:
      vec = list(base_right)
      vec[k] = _cast_concrete(pv, elt)
      probe_vectors.append(vec)
  try:
    for rvec in probe_vectors:
      env = dict(zero_left)
      for rv, val in zip(right_vars, rvec):
        env[rv.uid] = val
      res = _eval_ir_block_concrete(stmts, env, outs, exact_dtype=True)
      for out_v, in_v, elt in zip(res, rvec, elts):
        if elt.kind == "f":
          if not _float_bits_equal(out_v, in_v):
            return False
        elif elt.kind == "b":
          if bool(out_v) is not bool(in_v):
            return False
        elif int(out_v) != int(in_v):
          return False
  except Exception:  # noqa: BLE001
    return False
  return True


def _zero_is_left_identity_for_group(group: tuple[ir.ScatterUpdate, ...]) -> bool:
  """True iff an initial all-zero destination state is a proven bit-exact left identity for ``group``."""
  if len(group) == 1:
    u = group[0]
    if u.op == "assign":
      return True
    if u.op != "fold":
      from .algebraic_properties import analyze_combiner_ir

      elt = u.buf.type.elt
      a = Var("id_a", elt)
      b = Var("id_b", elt)
      out_e = ir.Prim(u.op, (a, b), elt)
      laws = analyze_combiner_ir([], [a], [b], [out_e])
      if len(laws) != 1 or not laws[0].identity or len(laws[0].identity) != 1:
        return False
      iv = laws[0].identity[0]
      if elt.kind == "b":
        return iv is False
      if isinstance(iv, bool) or not isinstance(iv, (int, float)) or iv != 0:
        return False
      return _zero_is_strict_ieee_left_identity([], [a], [b], [out_e], [elt])
  u0 = group[0]
  assert u0.fold is not None
  from .algebraic_properties import analyze_combiner_ir

  f = u0.fold
  left_vars = [f.a, *(c.a for c in f.carries)]
  right_vars = [f.b, *(c.b for c in f.carries)]
  outs = [f.combined, *(c.combined for c in f.carries)]
  if any(o is None for o in outs):
    return False
  laws = analyze_combiner_ir(f.combine, left_vars, right_vars, outs)  # type: ignore[arg-type]
  if not laws:
    return False
  # Map each field index to its proven identity across all coupled groups
  n_fields = len(left_vars)
  field_id_zero = [False] * n_fields
  path_to_idx = {v.name: k for k, v in enumerate(left_vars)}
  for law in laws:
    if law.identity is None or len(law.identity) != len(law.leaf_paths):
      return False
    for path, iv in zip(law.leaf_paths, law.identity):
      idx = path_to_idx.get(path)
      if idx is None:
        return False
      elt = group[idx].buf.type.elt
      if elt.kind == "b":
        if iv is not False:
          return False
      elif isinstance(iv, bool) or not isinstance(iv, (int, float)) or iv != 0:
        return False
      field_id_zero[idx] = True
  if not all(field_id_zero):
    return False
  elts = [u.buf.type.elt for u in group]
  return _zero_is_strict_ieee_left_identity(f.combine, left_vars, right_vars, outs, elts)  # type: ignore[arg-type]


def _cast_to(expr: Expr, elt) -> Expr:
  return expr if expr.type is elt else ir.Cast(expr, elt)


def _fold_captures_any(f: ir.Fold, outer_uids: set[int]) -> bool:
  """True iff ``f.combine`` or any combined output expression references a var in ``outer_uids``."""
  bound: set[int] = {
    f.a.uid,
    f.b.uid,
    *(cy.a.uid for cy in f.carries),
    *(cy.b.uid for cy in f.carries),
    *(cb.var.uid for cb in f.combine if isinstance(cb, Assign)),
  }
  for cb in f.combine:
    for e in ir.stmt_exprs(cb):
      for x in ir.walk_expr(e):
        if isinstance(x, Var) and x.uid in outer_uids and x.uid not in bound:
          return True
  for ex in (f.combined, *(cy.combined for cy in f.carries)):
    if ex is None:
      continue
    for x in ir.walk_expr(ex):
      if isinstance(x, Var) and x.uid in outer_uids and x.uid not in bound:
        return True
  return False


def _emit_injective_group_stores(
  group: tuple[ir.ScatterUpdate, ...],
  dst_pos: Expr,
  vals: list[Expr],
  scope: Scope,
  fresh_zero_uids: set[int],
  extra_subst: dict[int, Expr] | None = None,
) -> list[ir.Stmt]:
  """Emit lock-free statements applying ``group`` to ``dst_pos`` with precomputed ``vals``.

  When destination buffers are fresh zero allocations, no HBM ``Load(dst)`` is ever emitted:
  - if ``0`` is a strict bit-exact left identity (preserving IEEE ``±inf``, ``NaN``, and ``-0.0``),
    the combiner itself is elided and ``vals`` are stored directly;
  - otherwise, ``Const(0, elt)`` is substituted for the old state so the combiner preserves exact
    IEEE floating-point behavior without loading zeros from memory.
  """
  cast_vals = [_cast_to(val, u.buf.type.elt) for u, val in zip(group, vals)]
  if all(u.buf.uid in fresh_zero_uids for u in group) and _zero_is_left_identity_for_group(group):
    return [ir.Store(u.buf, dst_pos, val) for u, val in zip(group, cast_vals)]
  if len(group) == 1 and group[0].op != "fold":
    u = group[0]
    if u.op == "assign":
      return [ir.Store(u.buf, dst_pos, cast_vals[0])]
    elt = u.buf.type.elt
    old_e: Expr = _zero_const_for_elt(elt) if u.buf.uid in fresh_zero_uids else Load(u.buf, dst_pos)
    return [ir.Store(u.buf, dst_pos, ir.Prim(u.op, (old_e, cast_vals[0]), elt))]
  # Coupled custom fold (+ optional fold_carry updates): read old state (or Const(0) if fresh zero),
  # run combine body (translating any captured outer loop variables via extra_subst), store updated state
  u0 = group[0]
  assert u0.fold is not None
  f = u0.fold
  stmts: list[ir.Stmt] = []
  old_exprs: list[Expr] = []
  for k, u in enumerate(group):
    if u.buf.uid in fresh_zero_uids:
      old_exprs.append(_zero_const_for_elt(u.buf.type.elt))
    else:
      ov = Var(f"sc_old_{k}", u.buf.type.elt)
      stmts.append(Assign(ov, Load(u.buf, dst_pos)))
      old_exprs.append(ov)
  subst: dict[int, Expr] = dict(extra_subst) if extra_subst else {}
  subst[f.a.uid] = old_exprs[0]
  subst[f.b.uid] = cast_vals[0]
  for k, cy in enumerate(f.carries, start=1):
    subst[cy.a.uid] = old_exprs[k]
    subst[cy.b.uid] = cast_vals[k]
  c_cl = Cloner(subst, home=scope)
  for cb in f.combine:
    if isinstance(cb, Assign):
      c_cl.var(cb.var)
    stmts.append(c_cl.stmt(cb))
  assert f.combined is not None
  new_vals: list[Expr] = [_cast_to(c_cl.expr(f.combined), group[0].buf.type.elt)]
  for k, cy in enumerate(f.carries, start=1):
    assert cy.combined is not None
    new_vals.append(_cast_to(c_cl.expr(cy.combined), group[k].buf.type.elt))
  for u, nv in zip(group, new_vals):
    stmts.append(ir.Store(u.buf, dst_pos, nv))
  return stmts


def _prove_direct_injective_affine(
  s: IndexScatter,
  tvars: dict[int, tuple[Var, Expr]],
  loc: IndexFacts,
) -> bool:
  """True iff ``tvars`` maps ``s.index`` strictly injectively via positive non-overlapping
  mixed-radix strides (including permutations and hole-leaving strided targets)."""
  idx_uids = {v.uid for v in s.index}
  if set(tvars.keys()) != idx_uids:
    return False
  axes = [(v, d, tvars[v.uid][1]) for v, d in zip(s.index, s.shape)]
  # Case A: symbolic or constant tight mixed-radix permutation (stride 1, dim_0, dim_0*dim_1, ...)
  pool = list(axes)
  exp_s: Expr = ONE
  while pool:
    pick = next((ri for ri, (_, _, st_e) in enumerate(pool) if loc.same_expr(st_e, exp_s)), -1)
    if pick < 0:
      break
    _, d_k, _ = pool.pop(pick)
    exp_s = d_k if exp_s is ONE else imul(exp_s, d_k)
  if not pool:
    return True
  # Case B: general hole-leaving strided affine map: sort by stride lower bound and verify
  # stride_0 >= 1 and stride_k >= stride_{k-1} * dim_{k-1} for every consecutive axis.
  resolved: list[tuple[int, int, int]] = []  # (st_lo, st_hi, dim_hi)
  for _, d_e, st_e in axes:
    st_info = loc.dim_info(st_e)[0]
    d_info = loc.dim_info(d_e)[0]
    if st_info.lo < 1:
      return False
    if len(axes) == 1:
      return True
    if st_info.hi is None or d_info.hi is None:
      return False
    resolved.append((st_info.lo, st_info.hi, d_info.hi))
  resolved.sort(key=lambda item: item[0])
  for k in range(1, len(resolved)):
    prev_st_hi, prev_dim_hi = resolved[k - 1][1], resolved[k - 1][2]
    cur_st_lo = resolved[k][0]
    if prev_dim_hi < 1 or cur_st_lo < prev_st_hi * prev_dim_hi:
      return False
  return True


def promote_bijective_scatter(
  s: IndexScatter,
  facts: IndexFacts,
  binfo: BufferInfo | None,
  zero_alloc_uids: set[int],
) -> IndexMap | None:
  """Promote any strictly injective ``IndexScatter`` to a lock-free ``IndexMap``
  (and to a coalesced N-D ``IndexMap`` with zero ``floordiv``s when bijective over
  ``dest_size``).

  Destination injectivity is proved independently of the update payload: once every
  iteration is guaranteed to target a distinct destination index, ANY update — built-in
  operators, ``assign``, or arbitrary multi-field order-sensitive custom folds — runs
  lock-free without synchronization. Old-value loads are elided only when the destination
  is a fresh zero allocation and ``0`` is a proven left identity of the update."""
  if s.scope.owned or not s.updates or not s.shape:
    return None
  groups = _scatter_update_groups(s.updates)
  if groups is None:
    return None
  dst_uids: set[int] = set()
  for u in s.updates:
    if u.buf.uid in dst_uids:
      return None
    dst_uids.add(u.buf.uid)
    if not is_pure_expr(u.value):
      return None
    if u.op == "fold":
      assert u.fold is not None
      if u.fold.combined is None or not is_pure_expr(u.fold.combined):
        return None
      if any(cy.combined is None or not is_pure_expr(cy.combined) for cy in u.fold.carries):
        return None
      for cb in u.fold.combine:
        if isinstance(cb, (ir.Comment, ir.ReleaseScope)):
          continue
        if not (isinstance(cb, Assign) and not isinstance(cb.var.type, ir.BufType) and is_pure_expr(cb.value)):
          return None
        if any(isinstance(x, Load) and x.buf.uid in dst_uids for x in ir.walk_expr(cb.value)):
          return None
      for ex_f in (u.fold.combined, *(cy.combined for cy in u.fold.carries)):
        if any(isinstance(x, Load) and x.buf.uid in dst_uids for x in ir.walk_expr(ex_f)):
          return None
  for u in s.updates:
    if u.target is not None:
      return None
    if any(isinstance(x, Load) and x.buf.uid in dst_uids for x in ir.walk_expr(u.value)):
      return None
  if any(isinstance(x, Load) and x.buf.uid in dst_uids for x in ir.walk_expr(s.target)):
    return None
  if s.where is not None and (
    not is_pure_expr(s.where) or any(isinstance(x, Load) and x.buf.uid in dst_uids for x in ir.walk_expr(s.where))
  ):
    return None
  if binfo is not None:
    # Ensure distinct update destination buffers cannot alias each other or any read buffer
    read_uids = {
      x.buf.uid
      for ex in (s.target, *(u.value for u in s.updates), *((s.where,) if s.where is not None else ()))
      for x in ir.walk_expr(ex)
      if isinstance(x, Load)
    }
    if read_uids and binfo.may_alias(read_uids, dst_uids):
      return None
    if len(dst_uids) > 1:
      dst_list = list(dst_uids)
      for di in range(len(dst_list)):
        for dj in range(di + 1, len(dst_list)):
          if binfo.may_alias({dst_list[di]}, {dst_list[dj]}):
            return None

  loc = facts.fork()
  loop_uids: set[int] = {v.uid for v in s.index}
  body_assigns: list[Assign] = []
  div_info: dict[int, tuple[Expr, Expr]] = {}
  rem_info: dict[int, tuple[Expr, Expr, Var]] = {}
  for st in s.body:
    if isinstance(st, (ir.Comment, ir.ReleaseScope)):
      continue
    if not isinstance(st, Assign) or isinstance(st.var.type, ir.BufType) or st.var.uid in loop_uids:
      return None
    if not is_pure_expr(st.value) or any(isinstance(x, Load) and x.buf.uid in dst_uids for x in ir.walk_expr(st.value)):
      return None
    body_assigns.append(st)
    loop_uids.add(st.var.uid)
    val = st.value
    if isinstance(val, ir.Prim) and val.op == "floordiv" and len(val.args) == 2:
      div_info[st.var.uid] = (val.args[0], val.args[1])
    elif isinstance(val, ir.Prim) and val.op == "sub" and len(val.args) == 2:
      x_e, sub_r = val.args
      if isinstance(sub_r, ir.Prim) and sub_r.op == "mul" and len(sub_r.args) == 2:
        a0, a1 = sub_r.args
        for q_cand, d_cand in ((a0, a1), (a1, a0)):
          if isinstance(q_cand, Var) and q_cand.uid in div_info:
            dx, dd = div_info[q_cand.uid]
            if loc.same_expr(x_e, dx) and loc.same_expr(d_cand, dd):
              rem_info[st.var.uid] = (dx, dd, q_cand)
              break
    elif isinstance(val, ir.Prim) and val.op == "mod" and len(val.args) == 2:
      x_e, d_e = val.args
      for q_uid, (dx, dd) in div_info.items():
        if loc.same_expr(x_e, dx) and loc.same_expr(d_e, dd):
          q_var = next((a.var for a in body_assigns if a.var.uid == q_uid), None)
          if q_var is not None:
            rem_info[st.var.uid] = (dx, dd, q_var)
            break
    loc.record_stmt(st)

  # Parse s.target into additive linear terms over loop-defined vars (direct indices or divmod vars)
  add_terms: list[Expr] = []
  tstack: list[Expr] = [s.target]
  while tstack:
    cur = tstack.pop()
    if isinstance(cur, ir.Prim) and cur.op == "add" and len(cur.args) == 2:
      tstack.append(cur.args[1])
      tstack.append(cur.args[0])
    elif not (isinstance(cur, Const) and cur.value == 0):
      add_terms.append(cur)

  tvars: dict[int, tuple[Var, Expr]] = {}
  offset_terms: list[Expr] = []
  for term in add_terms:
    if not any(isinstance(x, Var) and x.uid in loop_uids for x in ir.walk_expr(term)):
      offset_terms.append(term)
      continue
    if isinstance(term, Var) and term.uid in loop_uids:
      v_m, st_m = term, ONE
    else:
      mfs = _mul_factors(term)
      v_m = None
      others: list[Expr] = []
      for mf in mfs:
        if isinstance(mf, Var) and mf.uid in loop_uids and v_m is None:
          v_m = mf
        elif any(isinstance(x, Var) and x.uid in loop_uids for x in ir.walk_expr(mf)):
          return None
        else:
          others.append(mf)
      if v_m is None:
        return None
      st_m = ONE
      for om in others:
        st_m = om if st_m is ONE else imul(st_m, om)
    if v_m.uid in tvars:
      return None
    tvars[v_m.uid] = (v_m, st_m)

  if not tvars:
    return None

  fresh_zero_uids: set[int] = (
    {
      u.buf.uid
      for u in s.updates
      if u.buf.uid in binfo.local_allocs and u.buf.uid in zero_alloc_uids and binfo.store_counts.get(u.buf.uid, 0) == 1
    }
    if binfo is not None
    else set()
  )

  # Proof 1: Complete Euclidean divmod chain from flat_root (supports Level 2 coalesced N-D inversion)
  is_divmod_injective = False
  q_top_uid = -1
  chain: list[tuple[int, Expr]] = []
  peeled: list[tuple[int, Expr]] = []
  exp_s: Expr = ONE
  flat_root = _row_major_index(s.index, s.shape)

  if div_info and rem_info and len(tvars) >= 2:
    top_cands = [u_id for u_id in tvars if u_id in div_info and u_id not in rem_info]
    if len(top_cands) == 1 and all(u_id == top_cands[0] or u_id in rem_info for u_id in tvars):
      q_top_uid = top_cands[0]
      seen_q: set[int] = set()
      cur_q = q_top_uid
      reached_root = False
      while cur_q not in seen_q:
        seen_q.add(cur_q)
        parent_x, d_k = div_info[cur_q]
        rem_match = [u_id for u_id in tvars if u_id in rem_info and rem_info[u_id][2].uid == cur_q]
        if len(rem_match) != 1:
          break
        chain.append((rem_match[0], d_k))
        if loc.same_expr(parent_x, flat_root):
          reached_root = True
          break
        if isinstance(parent_x, Var) and parent_x.uid in div_info:
          cur_q = parent_x.uid
        else:
          break
      if reached_root and len(chain) + 1 == len(tvars):
        # Compute d_top = prod(s.shape) / prod(chain divisors) so q_top can appear at ANY
        # position in the target permutation (including 2-D transposes ``r * M + q``!).
        shape_factors: list[Expr] = []
        for dim_e in s.shape:
          shape_factors.extend(_mul_factors(dim_e))
        rem_shape_factors = list(shape_factors)
        q_dim_ok = True
        for _, d_k in chain:
          for sub_d in _mul_factors(d_k):
            hit = next((fi for fi, f_e in enumerate(rem_shape_factors) if loc.same_expr(f_e, sub_d)), -1)
            if hit < 0:
              q_dim_ok = False
              break
            rem_shape_factors.pop(hit)
          if not q_dim_ok:
            break
        q_top_dim: Expr | None = None
        if q_dim_ok and rem_shape_factors:
          q_top_dim = rem_shape_factors[0]
          for rf in rem_shape_factors[1:]:
            q_top_dim = imul(q_top_dim, rf)
        elif q_dim_ok and not rem_shape_factors:
          q_top_dim = ONE
        else:
          # Fallback when prod(s.shape) and chain divisors are integer constants (e.g. 96 / 12 = 8)
          p_info = loc.dim_info(iprod(s.shape))[0]
          c_prod = 1
          c_ok = p_info.exact is not None
          for _, d_k in chain:
            dk_info = loc.dim_info(d_k)[0]
            if dk_info.exact is None or dk_info.exact <= 0:
              c_ok = False
              break
            c_prod *= dk_info.exact
          if c_ok and p_info.exact is not None and p_info.exact % c_prod == 0:
            q_top_dim = Const(p_info.exact // c_prod, ops.I)

        # Try peeling all axes (including q_top if its extent is known) from innermost stride=1 outward
        all_pool: list[tuple[int, Expr | None, Expr]] = [(r_uid, d_k, tvars[r_uid][1]) for r_uid, d_k in chain]
        all_pool.append((q_top_uid, q_top_dim, tvars[q_top_uid][1]))
        peeled_all: list[tuple[int, Expr | None]] = []
        ok_stride = True
        cur_stride: Expr = ONE
        while len(all_pool) > 1:
          pick = next(
            (ri for ri, (_, d_k, st_e) in enumerate(all_pool) if d_k is not None and loc.same_expr(st_e, cur_stride)),
            -1,
          )
          if pick < 0:
            ok_stride = False
            break
          u_id, d_k, _ = all_pool.pop(pick)
          assert d_k is not None
          peeled_all.append((u_id, d_k))
          cur_stride = d_k if cur_stride is ONE else imul(cur_stride, d_k)
        if ok_stride and len(all_pool) == 1 and loc.same_expr(all_pool[0][2], cur_stride):
          outer_uid, outer_dim, _ = all_pool[0]
          peeled = [(u_id, d_k) for u_id, d_k in peeled_all if d_k is not None]
          q_top_uid = outer_uid
          exp_s = cur_stride
          is_divmod_injective = True
          # Keep chain_orig intact for src_flat reconstruction below!
          chain_orig_q = top_cands[0]
          chain_orig_q_dim = q_top_dim
        else:
          chain_orig_q = top_cands[0]
          chain_orig_q_dim = q_top_dim
  else:
    chain_orig_q = -1
    chain_orig_q_dim = None

  # Proof 2: Direct affine / strided coordinate map over s.index (permutations & hole-leaving scatters)
  is_direct_injective = False if is_divmod_injective else _prove_direct_injective_affine(s, tvars, loc)
  if not is_divmod_injective and not is_direct_injective:
    return None

  # Level 2: When divmod-bijective with prod(shape) == dest_size, offset == 0, and no where mask,
  # invert to a coalesced N-D IndexMap with zero floordivs!
  if is_divmod_injective and s.where is None and not offset_terms and loc.same_expr(iprod(s.shape), s.dest_size):
    dest_factors = _mul_factors(s.dest_size)
    rem_factors = list(dest_factors)
    factor_ok = True
    for _, d_k in peeled:
      for sub_d in _mul_factors(d_k):
        hit = next((fi for fi, f_e in enumerate(rem_factors) if loc.same_expr(f_e, sub_d)), -1)
        if hit < 0:
          factor_ok = False
          break
        rem_factors.pop(hit)
      if not factor_ok:
        break
    d_top: Expr | None = None
    if factor_ok and rem_factors:
      d_top = rem_factors[0]
      for rf in rem_factors[1:]:
        d_top = imul(d_top, rf)
    else:
      ds_info = loc.dim_info(s.dest_size)[0]
      es_info = loc.dim_info(exp_s)[0]
      if (
        ds_info.exact is not None
        and es_info.exact is not None
        and es_info.exact > 0
        and ds_info.exact % es_info.exact == 0
      ):
        d_top = Const(ds_info.exact // es_info.exact, ops.I)
    if d_top is not None and loc.same_expr(imul(d_top, exp_s), s.dest_size):
      new_shape = (d_top, *(d_k for _, d_k in reversed(peeled)))
      new_idx = tuple(Var(f"bsm_{ci}", ops.I) for ci in range(len(new_shape)))
      uid_to_new: dict[int, Var] = {q_top_uid: new_idx[0]}
      for pos_i, (r_uid, _) in enumerate(reversed(peeled), start=1):
        uid_to_new[r_uid] = new_idx[pos_i]
      orig_q_dim = d_top if chain_orig_q == q_top_uid else chain_orig_q_dim
      if orig_q_dim is not None:
        src_coords = (uid_to_new[chain_orig_q], *(uid_to_new[r_uid] for r_uid, _ in chain))
        src_dims = (orig_q_dim, *(d_k for _, d_k in chain))
        src_flat = _row_major_index(src_coords, src_dims)
        rewritten_vals: list[list[Expr]] = []
        vals_ok = True
        for grp in groups:
          if grp[0].op == "fold" and grp[0].fold is not None and _fold_captures_any(grp[0].fold, loop_uids):
            vals_ok = False
            break
          gvals: list[Expr] = []
          for u in grp:
            nv = _rewrite_flat_loads(u.value, flat_root, src_flat, loop_uids, loc)
            if nv is None:
              vals_ok = False
              break
            gvals.append(nv)
          if not vals_ok:
            break
          rewritten_vals.append(gvals)
        if vals_ok:
          dst_pos = _row_major_index(new_idx, new_shape)
          sc = Scope("map", s.scope.parent)
          l2_body: list[ir.Stmt] = []
          for grp, gvals in zip(groups, rewritten_vals):
            l2_body.extend(_emit_injective_group_stores(grp, dst_pos, gvals, sc, fresh_zero_uids))
          l2_body.append(ir.ReleaseScope(sc))
          return IndexMap(
            new_shape,
            new_idx,
            l2_body,
            sc,
            ordered=False,
            parallel=s.parallel,
            loc=s.loc,
          )

  # Level 1 fallback: lock-free IndexMap over original s.shape (zero atomics, preserves holes & where!)
  sc = Scope("map", s.scope.parent)
  cl = Cloner({}, home=sc)
  new_idx1 = tuple(cl.var(v) for v in s.index)
  for a in body_assigns:
    cl.var(a.var)
  new_body: list[ir.Stmt] = [cl.stmt(a) for a in body_assigns]
  tgt_c = cl.expr(s.target)
  update_stmts: list[ir.Stmt] = []
  for grp in groups:
    gvals_c = [cl.expr(u.value) for u in grp]
    update_stmts.extend(_emit_injective_group_stores(grp, tgt_c, gvals_c, sc, fresh_zero_uids, extra_subst=cl.m))
  if s.where is not None:
    new_body.append(ir.If(cl.expr(s.where), update_stmts, []))
  else:
    new_body.extend(update_stmts)
  new_body.append(ir.ReleaseScope(sc))
  return IndexMap(s.shape, new_idx1, new_body, sc, ordered=False, parallel=s.parallel, loc=s.loc)


def _dce_local_pure_assigns(stmts: list[ir.Stmt]) -> None:
  """Drop dead single-assignment pure scalar ``Assign`` statements inside an operator body."""
  assign_counts: dict[int, int] = {}
  for sub in ir.walk_stmts(stmts):
    if isinstance(sub, Assign) and not isinstance(sub.var.type, ir.BufType):
      assign_counts[sub.var.uid] = assign_counts.get(sub.var.uid, 0) + 1
  live_local: set[int] = set()
  kept_rev: list[ir.Stmt] = []
  for st in reversed(stmts):
    if (
      isinstance(st, Assign)
      and not isinstance(st.var.type, ir.BufType)
      and assign_counts.get(st.var.uid, 0) == 1
      and is_pure_expr(st.value)
    ):
      if st.var.uid not in live_local:
        continue
    for sub in ir.walk_stmts([st]):
      for e in ir.stmt_exprs(sub):
        for x in ir.walk_expr(e):
          if isinstance(x, Var):
            live_local.add(x.uid)
    kept_rev.append(st)
  kept_rev.reverse()
  stmts[:] = kept_rev


def _split_add_terms(e: Expr, local_defs: dict[int, Expr], depth: int = 12) -> list[Expr]:
  """Flatten additive integer expressions through pure local definitions."""
  out: list[Expr] = []
  stack: list[tuple[Expr, int]] = [(e, depth)]
  while stack:
    cur, d = stack.pop()
    if d > 0 and isinstance(cur, Var) and cur.uid in local_defs:
      rhs = local_defs[cur.uid]
      if isinstance(rhs, ir.Prim) and rhs.op in ("add", "mul"):
        stack.append((rhs, d - 1))
        continue
    if isinstance(cur, ir.Prim) and cur.op == "add" and len(cur.args) == 2:
      stack.append((cur.args[1], d))
      stack.append((cur.args[0], d))
    elif not (isinstance(cur, Const) and cur.value == 0):
      out.append(cur)
  return out


def _expand_mul_factors_with_eqs(e: Expr, local_defs: dict[int, Expr], loc: IndexFacts, depth: int = 8) -> list[Expr]:
  """Flatten multiplicative factors, expanding local pure defs and known product equalities."""
  out: list[Expr] = []
  stack: list[tuple[Expr, int]] = [(e, depth)]
  while stack:
    cur, d = stack.pop()
    if d > 0 and isinstance(cur, Var):
      rhs = local_defs.get(cur.uid)
      if rhs is not None and isinstance(rhs, ir.Prim) and rhs.op == "mul":
        stack.append((rhs, d - 1))
        continue
      # Expand checked product equalities (e.g. ``weight_n2 == width * signal_n2``)
      k_cur = loc.expr_key(cur)
      prod_rhs = loc.defs.get(cur.uid)
      if prod_rhs is not None and isinstance(prod_rhs, ir.Prim) and prod_rhs.op == "mul":
        stack.append((prod_rhs, d - 1))
        continue
      expanded = False
      for ka, kb in loc.expr_eqs:
        if ka == k_cur and isinstance(kb, tuple) and kb and kb[0] == "mul":
          # Reconstruct factors from loc.guarded_eqs / defs if available
          break
      if expanded:
        continue
    if isinstance(cur, ir.Prim) and cur.op == "mul" and len(cur.args) == 2:
      stack.append((cur.args[1], d))
      stack.append((cur.args[0], d))
    else:
      out.append(cur)
  return out


def _div_exact_term(
  term: Expr, divisor: Expr, local_defs: dict[int, Expr], loc: IndexFacts, prod_eqs: dict[int, Expr]
) -> Expr | None:
  """If ``divisor`` divides ``term`` symbolically, return the exact quotient expression."""

  # Expand multiplicative factors, including Var aliases and product equalities from ``prod_eqs``
  def _factors(e: Expr) -> list[Expr]:
    res: list[Expr] = []
    stk: list[tuple[Expr, int]] = [(e, 8)]
    while stk:
      cur, rem_d = stk.pop()
      if rem_d > 0 and isinstance(cur, Var):
        ld = local_defs.get(cur.uid)
        if ld is not None and (isinstance(ld, Var) or (isinstance(ld, ir.Prim) and ld.op == "mul")):
          stk.append((ld, rem_d - 1))
          continue
        if cur.uid in prod_eqs:
          stk.append((prod_eqs[cur.uid], rem_d - 1))
          continue
        gd = loc.defs.get(cur.uid)
        if gd is not None and (isinstance(gd, Var) or (isinstance(gd, ir.Prim) and gd.op == "mul")):
          stk.append((gd, rem_d - 1))
          continue
      if isinstance(cur, ir.Prim) and cur.op == "mul" and len(cur.args) == 2:
        stk.append((cur.args[1], rem_d))
        stk.append((cur.args[0], rem_d))
      else:
        res.append(cur)
    return res

  tf = _factors(term)
  df = _factors(divisor)
  pool = list(tf)
  for d_fac in df:
    if isinstance(d_fac, Const) and d_fac.value == 1:
      continue
    hit = next((j for j, x in enumerate(pool) if loc.same_expr(x, d_fac)), -1)
    if hit < 0:
      return None
    pool.pop(hit)
  if not pool:
    return ONE
  acc = pool[0]
  for x in pool[1:]:
    acc = imul(acc, x)
  return acc


def simplify_euclidean_divmod_map(s: IndexMap, facts: IndexFacts) -> bool:
  """Simplify mixed-radix ``floordiv``/remainder chains inside an ``IndexMap`` (and its
  nested ``IndexReduce`` / ``IndexMap`` / ``ForRange`` blocks) using loop bounds and active
  non-empty shape product equalities (e.g. ``reshape`` over a slice/gather)."""
  if not s.shape or not any(
    isinstance(st, Assign) and isinstance(st.value, ir.Prim) and st.value.op == "floordiv"
    for st in ir.walk_stmts(s.body)
  ):
    return False
  loc = facts.fork()
  loc.activate_nonempty(s.shape)
  # Collect Var -> product equalities from loc.defs and active guarded_eqs
  prod_eqs: dict[int, Expr] = {}
  for uid, rhs in loc.defs.items():
    if isinstance(rhs, ir.Prim) and rhs.op == "mul":
      prod_eqs[uid] = rhs
  shape_keys = frozenset(loc.expr_key(d) for d in s.shape)
  for gdims, ga, gb in loc.guarded_eqs:
    if gdims <= shape_keys:
      if isinstance(ga, Var) and isinstance(gb, ir.Prim) and gb.op == "mul":
        prod_eqs[ga.uid] = gb
      elif isinstance(gb, Var) and isinstance(ga, ir.Prim) and ga.op == "mul":
        prod_eqs[gb.uid] = ga

  base_pos_keys: set[object] = set(shape_keys)
  for rhs in prod_eqs.values():
    for f in _mul_factors(rhs):
      base_pos_keys.add(loc.expr_key(f))

  def _sum_exprs(es: list[Expr]) -> Expr:
    if not es:
      return ZERO
    acc = es[0]
    for x in es[1:]:
      acc = iadd(acc, x)
    return acc

  def _simplify_block(
    stmts: list[ir.Stmt],
    upper_bound: dict[int, Expr],
    pos_keys: set[object],
    local_defs: dict[int, Expr],
    simplified_div: dict[int, tuple[Expr, Expr, Expr]],
  ) -> tuple[list[ir.Stmt], bool]:
    def _is_pos(e: Expr, depth: int = 6) -> bool:
      if isinstance(e, Const) and not isinstance(e.value, bool) and isinstance(e.value, int) and e.value > 0:
        return True
      if loc.expr_key(e) in pos_keys:
        return True
      if loc.is_proven_positive(e):
        return True
      if depth > 0:
        if isinstance(e, Var):
          rhs_p = local_defs.get(e.uid, prod_eqs.get(e.uid, loc.defs.get(e.uid)))
          if rhs_p is not None and rhs_p is not e:
            return _is_pos(rhs_p, depth - 1)
        elif isinstance(e, ir.Prim) and e.op == "mul" and len(e.args) == 2:
          return _is_pos(e.args[0], depth - 1) and _is_pos(e.args[1], depth - 1)
      return False

    def _is_nonneg(e: Expr) -> bool:
      if isinstance(e, Const) and not isinstance(e.value, bool) and isinstance(e.value, int) and e.value >= 0:
        return True
      if isinstance(e, Var) and e.uid in upper_bound:
        return True
      if isinstance(e, ir.Prim) and e.op in ("add", "mul") and len(e.args) == 2:
        return _is_nonneg(e.args[0]) and _is_nonneg(e.args[1])
      if isinstance(e, ir.Prim) and e.op == "floordiv" and len(e.args) == 2:
        return _is_nonneg(e.args[0]) and _is_pos(e.args[1])
      return loc.is_proven_nonneg(e, extra_nonneg=set(upper_bound))

    def _mixed_radix_ub(e: Expr, depth: int = 10) -> Expr | None:
      """Return a provable strict upper bound ``B`` such that ``0 <= e < B``, supporting
      mixed-radix sums ``q * B_r + r`` where ``0 <= q < U_q`` and ``0 <= r < B_r``."""
      if isinstance(e, Var):
        if e.uid in upper_bound:
          return upper_bound[e.uid]
        if depth > 0 and e.uid in local_defs:
          return _mixed_radix_ub(local_defs[e.uid], depth - 1)
        return None
      if isinstance(e, ir.Prim) and e.op == "floordiv" and len(e.args) == 2:
        num, den = e.args
        if isinstance(num, Var) and num.uid in upper_bound:
          return _div_exact_term(upper_bound[num.uid], den, local_defs, loc, prod_eqs)
        return None
      if depth > 0 and isinstance(e, ir.Prim) and e.op == "add" and len(e.args) == 2:
        terms = _split_add_terms(e, local_defs)
        if len(terms) >= 2:
          for idx_r, r_t in enumerate(terms):
            b_r = _mixed_radix_ub(r_t, depth - 1)
            if b_r is None or not _is_pos(b_r):
              continue
            q_list: list[Expr] = []
            all_div = True
            for idx_o, o_t in enumerate(terms):
              if idx_o == idx_r:
                continue
              qt = _div_exact_term(o_t, b_r, local_defs, loc, prod_eqs)
              if qt is None:
                all_div = False
                break
              q_list.append(qt)
            if all_div and q_list:
              q_ub = _mixed_radix_ub(_sum_exprs(q_list), depth - 1)
              if q_ub is not None:
                return imul(q_ub, b_r)
      return None

    def _strictly_below(rem: Expr, d: Expr) -> bool:
      if isinstance(rem, Const) and not isinstance(rem.value, bool) and isinstance(rem.value, int) and rem.value == 0:
        return _is_pos(d)
      ub = _mixed_radix_ub(rem)
      if ub is not None:
        if loc.same_expr(ub, d):
          return True
        q_eq = _div_exact_term(ub, d, local_defs, loc, prod_eqs)
        if isinstance(q_eq, Const) and not isinstance(q_eq.value, bool) and q_eq.value == 1:
          # Confirm symmetric divisibility so factor multisets are exact matches.
          q_rev = _div_exact_term(d, ub, local_defs, loc, prod_eqs)
          if isinstance(q_rev, Const) and not isinstance(q_rev.value, bool) and q_rev.value == 1:
            return True
      return False

    def _is_int64_ty(ty) -> bool:
      return not isinstance(ty, ir.BufType) and ty.kind == "i" and ty.bits == 64

    def _const_interval_no_wrap(e: Expr, ty_lo: int, ty_hi: int, depth: int = 8) -> tuple[int, int] | None:
      """Return concrete integer interval ``(lo, hi)`` proving ``e`` and every intermediate
      operation inside ``e`` fit in ``[ty_lo, ty_hi]`` without fixed-width wrapping."""
      if isinstance(e, Const) and not isinstance(e.value, bool) and isinstance(e.value, int):
        v = int(e.value)
        return (v, v) if ty_lo <= v <= ty_hi else None
      if isinstance(e, Var):
        ub = upper_bound.get(e.uid)
        if isinstance(ub, Const) and not isinstance(ub.value, bool) and isinstance(ub.value, int) and ub.value >= 1:
          hi_v = int(ub.value) - 1
          return (0, hi_v) if ty_lo <= 0 and hi_v <= ty_hi else None
        if depth > 0 and e.uid in local_defs:
          rhs = local_defs[e.uid]
          if rhs is not e:
            return _const_interval_no_wrap(rhs, ty_lo, ty_hi, depth - 1)
        if loc.is_proven_nonneg(e):
          di, _ = loc.dim_info(e)
          if di.hi is not None and ty_lo <= di.lo and di.hi <= ty_hi:
            return (int(di.lo), int(di.hi))
        return None
      if isinstance(e, ir.Cast):
        if depth <= 0 or isinstance(e.arg.type, ir.BufType) or e.arg.type.kind not in "iu":
          return None
        iv = _const_interval_no_wrap(e.arg, ty_lo, ty_hi, depth - 1)
        if iv is None:
          return None
        a_bits = e.arg.type.bits
        a_lo, a_hi = (
          (-(1 << (a_bits - 1)), (1 << (a_bits - 1)) - 1) if e.arg.type.kind == "i" else (0, (1 << a_bits) - 1)
        )
        return iv if (a_lo <= iv[0] and iv[1] <= a_hi and ty_lo <= iv[0] and iv[1] <= ty_hi) else None
      if depth > 0 and isinstance(e, ir.Prim) and len(e.args) == 2:
        a_iv = _const_interval_no_wrap(e.args[0], ty_lo, ty_hi, depth - 1)
        b_iv = _const_interval_no_wrap(e.args[1], ty_lo, ty_hi, depth - 1)
        if a_iv is None or b_iv is None:
          return None
        a0, a1 = a_iv
        b0, b1 = b_iv
        if e.op == "add":
          lo_v, hi_v = a0 + b0, a1 + b1
        elif e.op == "sub":
          lo_v, hi_v = a0 - b1, a1 - b0
        elif e.op == "mul":
          prods = (a0 * b0, a0 * b1, a1 * b0, a1 * b1)
          lo_v, hi_v = min(prods), max(prods)
        elif e.op == "floordiv" and b0 >= 1:
          lo_v, hi_v = a0 // b1, a1 // b0
        else:
          return None
        return (lo_v, hi_v) if ty_lo <= lo_v and hi_v <= ty_hi else None
      return None

    def _is_int64_index_expr(e: Expr, depth: int = 8) -> bool:
      """True when ``e`` and every intermediate arithmetic op in ``e`` is ``int64``."""
      if not _is_int64_ty(e.type):
        return False
      if isinstance(e, Const):
        return True
      if isinstance(e, Var):
        if depth > 0 and e.uid in local_defs and local_defs[e.uid] is not e:
          return _is_int64_index_expr(local_defs[e.uid], depth - 1)
        return True
      if isinstance(e, ir.Cast):
        return (
          depth > 0
          and not isinstance(e.arg.type, ir.BufType)
          and e.arg.type.kind in "iu"
          and e.arg.type.bits <= 64
          and _is_int64_index_expr(e.arg, depth - 1)
        )
      if depth > 0 and isinstance(e, ir.Prim):
        return all(_is_int64_index_expr(a, depth - 1) for a in e.args)
      return False

    def _numerator_no_overflow(x_e: Expr, d_e: Expr, target_ty) -> bool:
      """Prove fixed-width numerator ``x_e`` cannot wrap at ``target_ty`` width before
      applying mathematical Euclidean divmod identities ``(Q * D + R) // D == Q + R // D``."""
      bits = target_ty.bits
      if target_ty.kind == "i":
        ty_lo, ty_hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
      else:
        ty_lo, ty_hi = 0, (1 << bits) - 1
      # 1. Exact concrete interval proof (works for any fixed integer width: int8..uint64).
      if _const_interval_no_wrap(x_e, ty_lo, ty_hi) is not None:
        return True
      # 2. Row-major Int64 mixed-radix index proof (bounds derived from active shape/loop extents).
      if _is_int64_ty(target_ty) and _is_int64_index_expr(x_e):
        if _mixed_radix_ub(x_e) is not None:
          return True
        # Also allow pure shape-stride products ``q * d`` (zero remainder) where ``q`` is a
        # bounded index and ``d`` is an active positive shape extent.
        x_terms = _split_add_terms(x_e, local_defs)
        if len(x_terms) == 1:
          qt = _div_exact_term(x_terms[0], d_e, local_defs, loc, prod_eqs)
          if qt is not None and _mixed_radix_ub(qt) is not None and loc.expr_key(d_e) in pos_keys:
            return True
      return False

    blk_changed = False
    new_body: list[ir.Stmt] = []
    for st in stmts:
      if isinstance(st, Assign) and not isinstance(st.var.type, ir.BufType) and st.var.type.kind in "iu":
        val = st.value
        # Simplify remainder ``X - q * D`` or ``mod(X, D)`` whose ``q`` was simplified
        if isinstance(val, ir.Prim) and val.op == "sub" and len(val.args) == 2:
          x_e, sub_r = val.args
          if isinstance(sub_r, ir.Prim) and sub_r.op == "mul" and len(sub_r.args) == 2:
            a0, a1 = sub_r.args
            for q_c, d_c in ((a0, a1), (a1, a0)):
              if isinstance(q_c, Var) and q_c.uid in simplified_div:
                ox, od, new_rem = simplified_div[q_c.uid]
                if loc.same_expr(x_e, ox) and loc.same_expr(d_c, od):
                  st = Assign(st.var, new_rem)
                  val = new_rem
                  blk_changed = True
                  if isinstance(new_rem, Var) and new_rem.uid in upper_bound:
                    upper_bound[st.var.uid] = upper_bound[new_rem.uid]
                  elif _is_pos(od):
                    upper_bound[st.var.uid] = od
                  break
        elif isinstance(val, ir.Prim) and val.op == "floordiv" and len(val.args) == 2:
          x_e, d_e = val.args
          if _is_pos(d_e) and _numerator_no_overflow(x_e, d_e, st.var.type):
            terms = _split_add_terms(x_e, local_defs)
            q_terms: list[Expr] = []
            r_terms: list[Expr] = []
            for t in terms:
              qt = _div_exact_term(t, d_e, local_defs, loc, prod_eqs)
              if qt is not None:
                q_terms.append(qt)
              else:
                r_terms.append(t)
            if q_terms:
              rem_e = _sum_exprs(r_terms)
              if _is_nonneg(rem_e):
                q_sum = _sum_exprs(q_terms)
                if _strictly_below(rem_e, d_e):
                  # Exact Euclidean division: (Q * D + R) // D == Q, remainder == R
                  st = Assign(st.var, q_sum if q_sum.type == st.var.type else ir.Cast(q_sum, st.var.type))
                  val = st.value
                  simplified_div[st.var.uid] = (x_e, d_e, rem_e)
                  if isinstance(q_sum, Var) and q_sum.uid in upper_bound:
                    upper_bound[st.var.uid] = upper_bound[q_sum.uid]
                  blk_changed = True
                else:
                  # Partial split: (Q * D + R) // D == Q + (R // D), remainder == R - (R // D) * D
                  q_rem_v = Var("qrem", st.var.type)
                  rem_typed = rem_e if rem_e.type == st.var.type else ir.Cast(rem_e, st.var.type)
                  q_rem_e = ir.Prim("floordiv", (rem_typed, d_e), st.var.type)
                  q_rem_st = Assign(q_rem_v, q_rem_e)
                  new_body.append(q_rem_st)
                  local_defs[q_rem_v.uid] = q_rem_e
                  loc.record_stmt(q_rem_st)
                  if isinstance(rem_e, Var) and rem_e.uid in upper_bound:
                    ub_qrem = _div_exact_term(upper_bound[rem_e.uid], d_e, local_defs, loc, prod_eqs)
                    if ub_qrem is not None:
                      upper_bound[q_rem_v.uid] = ub_qrem
                  q_sum_typed = q_sum if q_sum.type == st.var.type else ir.Cast(q_sum, st.var.type)
                  val = ir.Prim("add", (q_sum_typed, q_rem_v), st.var.type)
                  st = Assign(st.var, val)
                  rem_after = ir.Prim("sub", (rem_typed, ir.Prim("mul", (q_rem_v, d_e), st.var.type)), st.var.type)
                  simplified_div[st.var.uid] = (x_e, d_e, rem_after)
                  blk_changed = True
        local_defs[st.var.uid] = val
        if isinstance(val, Var) and val.uid in upper_bound:
          upper_bound[st.var.uid] = upper_bound[val.uid]
        elif isinstance(val, ir.Prim) and val.op == "floordiv" and len(val.args) == 2:
          num, den = val.args
          if isinstance(num, Var) and num.uid in upper_bound:
            ub_q = _div_exact_term(upper_bound[num.uid], den, local_defs, loc, prod_eqs)
            if ub_q is not None:
              upper_bound[st.var.uid] = ub_q
        loc.record_stmt(st)
      elif isinstance(st, IndexReduce):
        sub_ub = dict(upper_bound)
        sub_pk = set(pos_keys)
        for v_i, d_i in zip(st.index, st.shape):
          sub_ub[v_i.uid] = d_i
          sub_pk.add(loc.expr_key(d_i))
        st.body[:], sub_ch = _simplify_block(st.body, sub_ub, sub_pk, dict(local_defs), dict(simplified_div))
        blk_changed |= sub_ch
      elif isinstance(st, IndexMap):
        sub_ub = dict(upper_bound)
        sub_pk = set(pos_keys)
        for v_i, d_i in zip(st.index, st.shape):
          sub_ub[v_i.uid] = d_i
          sub_pk.add(loc.expr_key(d_i))
        st.body[:], sub_ch = _simplify_block(st.body, sub_ub, sub_pk, dict(local_defs), dict(simplified_div))
        blk_changed |= sub_ch
      elif (
        isinstance(st, ir.ForRange)
        and isinstance(st.step, Const)
        and not isinstance(st.step.value, bool)
        and st.step.value == 1
        and _is_zero_const_expr(st.start)
      ):
        sub_ub = dict(upper_bound)
        sub_pk = set(pos_keys)
        sub_ub[st.var.uid] = st.stop
        sub_pk.add(loc.expr_key(st.stop))
        st.body[:], sub_ch = _simplify_block(st.body, sub_ub, sub_pk, dict(local_defs), dict(simplified_div))
        blk_changed |= sub_ch
      new_body.append(st)

    def _resolve_local(e: Expr, hops: int = 8) -> Expr:
      cur = e
      while hops > 0:
        if (
          isinstance(cur, ir.Cast) and cur.type.kind == cur.arg.type.kind == "i" and cur.type.bits == cur.arg.type.bits
        ):
          cur = cur.arg
          hops -= 1
          continue
        if isinstance(cur, Var) and cur.uid in local_defs:
          cur = local_defs[cur.uid]
          hops -= 1
          continue
        break
      return cur

    def _cancel_divmod_addr(expr: Expr) -> Expr:
      """Cancel ``(a + q) * d + (r - q * d) -> a * d + r`` in integer address expressions."""
      if isinstance(expr, Load):
        return Load(expr.buf, _cancel_divmod_addr(expr.index))
      if isinstance(expr, ir.Cast):
        return ir.Cast(_cancel_divmod_addr(expr.arg), expr.type)
      if isinstance(expr, ir.Prim):
        if expr.op == "add" and len(expr.args) == 2:
          lhs = _cancel_divmod_addr(expr.args[0])
          rhs = _cancel_divmod_addr(expr.args[1])
          rhs_in = _resolve_local(rhs)
          if isinstance(rhs_in, ir.Prim) and rhs_in.op == "sub" and len(rhs_in.args) == 2:
            r_part, sub_mul = rhs_in.args
            if isinstance(sub_mul, ir.Prim) and sub_mul.op == "mul" and len(sub_mul.args) == 2:
              q_s, d_s = sub_mul.args
              q_s_r = _resolve_local(q_s)

              def _try_strip_qd(node: Expr) -> Expr | None:
                if isinstance(node, ir.Prim) and node.op == "add" and len(node.args) == 2:
                  s0 = _try_strip_qd(node.args[0])
                  if s0 is not None:
                    return iadd(s0, node.args[1])
                  s1 = _try_strip_qd(node.args[1])
                  if s1 is not None:
                    return iadd(node.args[0], s1)
                  return None
                if isinstance(node, ir.Prim) and node.op == "mul" and len(node.args) == 2:
                  for m0, m1 in ((node.args[0], node.args[1]), (node.args[1], node.args[0])):
                    if loc.same_expr(m1, d_s):
                      m0_r = _resolve_local(m0)
                      if loc.same_expr(m0_r, q_s_r):
                        return ZERO
                      if isinstance(m0_r, ir.Prim) and m0_r.op == "add" and len(m0_r.args) == 2:
                        a0_r, a1_r = _resolve_local(m0_r.args[0]), _resolve_local(m0_r.args[1])
                        if loc.same_expr(a1_r, q_s_r):
                          return imul(a0_r, m1)
                        if loc.same_expr(a0_r, q_s_r):
                          return imul(a1_r, m1)
                return None

              stripped = _try_strip_qd(lhs)
              if stripped is not None:
                return iadd(stripped, r_part)
          return ir.Prim("add", (lhs, rhs), expr.type)
        return ir.Prim(expr.op, tuple(_cancel_divmod_addr(a) for a in expr.args), expr.type)
      return expr

    if blk_changed:
      # Cancel any remaining ``(a + q) * d + (r - q * d) -> a * d + r`` in Store/Assign Loads
      final_body: list[ir.Stmt] = []
      for st in new_body:
        if isinstance(st, ir.Store):
          final_body.append(
            ir.Store(
              st.buf,
              _cancel_divmod_addr(st.index),
              _cancel_divmod_addr(st.value),
              st.atomic,
              st.atomic_fold,
            )
          )
        elif isinstance(st, Assign) and not isinstance(st.var.type, ir.BufType):
          final_body.append(Assign(st.var, _cancel_divmod_addr(st.value)))
        else:
          final_body.append(st)
      # Substitute ONLY single-assignment integer Var -> Var aliases (e.g. q_36 = i_28)
      # so mutable loop-carried variables (like ForRange accumulators) are never aliased.
      assign_counts: dict[int, int] = {}
      for sub in ir.walk_stmts(final_body):
        if isinstance(sub, Assign) and not isinstance(sub.var.type, ir.BufType):
          assign_counts[sub.var.uid] = assign_counts.get(sub.var.uid, 0) + 1
      alias_map: dict[int, Expr] = {}
      for st in final_body:
        if (
          isinstance(st, Assign)
          and isinstance(st.value, Var)
          and not isinstance(st.var.type, ir.BufType)
          and st.var.type.kind in "iu"
          and assign_counts.get(st.var.uid, 0) == 1
          and assign_counts.get(st.value.uid, 0) <= 1
        ):
          alias_map[st.var.uid] = alias_map.get(st.value.uid, st.value)
      if alias_map:
        for idx_st, st in enumerate(final_body):
          if isinstance(st, ir.Store):
            final_body[idx_st] = ir.Store(
              st.buf,
              subst_expr(st.index, alias_map),
              subst_expr(st.value, alias_map),
              st.atomic,
              st.atomic_fold,
            )
          elif isinstance(st, Assign) and not isinstance(st.var.type, ir.BufType):
            final_body[idx_st] = Assign(st.var, subst_expr(st.value, alias_map))
          elif isinstance(st, Check):
            final_body[idx_st] = Check(
              subst_expr(st.cond, alias_map),
              st.err,
              tuple(subst_expr(a, alias_map) for a in st.args),
            )
      return final_body, True
    return new_body, False

  root_ub: dict[int, Expr] = {v.uid: d for v, d in zip(s.index, s.shape)}
  final_root, root_changed = _simplify_block(s.body, root_ub, base_pos_keys, {}, {})
  if root_changed:
    s.body[:] = final_root
  return root_changed


def _strip_lossless_int_cast(e: Expr) -> Expr:
  while isinstance(e, ir.Cast) and not isinstance(e.type, ir.BufType) and not isinstance(e.arg.type, ir.BufType):
    if e.type.kind == e.arg.type.kind and e.type.bits == e.arg.type.bits:
      e = e.arg
    else:
      break
  return e


def _phi_const_or_var(val: Expr, target_type, known: dict[int, Expr]) -> Expr | None:
  if isinstance(target_type, ir.BufType):
    return None
  cur = _strip_lossless_int_cast(val)
  if isinstance(cur, Var):
    cur = known.get(cur.uid, cur)
  if isinstance(cur, Const):
    if cur.type.kind == target_type.kind:
      return cur if cur.type == target_type else Const(cur.value, target_type)
    return None
  if isinstance(cur, Var) and not isinstance(cur.type, ir.BufType):
    if cur.type == target_type or (cur.type.kind == target_type.kind == "i" and cur.type.bits == target_type.bits):
      return cur
  return None


def _elide_invariant_loop_phis_block(
  block: list[ir.Stmt],
  known: dict[int, Expr],
  seen_before: set[int],
  expr_canon: dict[tuple, tuple[Var, frozenset[int]]] | None = None,
) -> tuple[list[ir.Stmt], bool]:
  """Eliminate loop-carried scalar phi cycles whose initial values and back-edge copies all equal
  the same loop-invariant ``Var`` or ``Const`` (e.g. ``u, nxt = nxt, u`` shape/stride swaps)."""
  changed = False
  if expr_canon is None:
    expr_canon = {}
  out: list[ir.Stmt] = []
  for s in block:
    if isinstance(s, Assign):
      uid = s.var.uid
      resolved = _phi_const_or_var(s.value, s.var.type, known)
      for k in [k for k, v in known.items() if k == uid or (isinstance(v, Var) and v.uid == uid)]:
        del known[k]
      for ek in [ek for ek, (cv, deps) in expr_canon.items() if cv.uid == uid or uid in deps]:
        del expr_canon[ek]
      if resolved is not None and not (isinstance(resolved, Var) and resolved.uid == uid):
        known[uid] = resolved
      elif not isinstance(s.var.type, ir.BufType) and isinstance(s.value, ir.Prim) and is_pure_expr(s.value):
        val_norm = subst_expr(s.value, known) if known else s.value
        val_vars = [x for x in ir.walk_expr(val_norm) if isinstance(x, Var)]
        deps = frozenset(x.uid for x in val_vars)
        if uid not in deps and all(not isinstance(x.type, ir.BufType) for x in val_vars):
          ek = ((s.var.type.kind, s.var.type.bits), _ekey(val_norm))
          hit = expr_canon.get(ek)
          if hit is not None:
            known[uid] = hit[0]
          else:
            expr_canon[ek] = (s.var, deps)
      seen_before.add(uid)
      out.append(s)
      continue
    if isinstance(s, If):
      k_then = dict(known)
      k_else = dict(known)
      s_then = set(seen_before)
      s_else = set(seen_before)
      s.then[:], ct = _elide_invariant_loop_phis_block(s.then, k_then, s_then, dict(expr_canon))
      s.orelse[:], ce = _elide_invariant_loop_phis_block(s.orelse, k_else, s_else, dict(expr_canon))
      changed |= ct or ce
      mut: set[int] = set()
      for sub in ir.walk_stmts([*s.then, *s.orelse]):
        for v in ir.stmt_defs(sub):
          mut.add(v.uid)
      for k in [k for k, v in known.items() if k in mut or (isinstance(v, Var) and v.uid in mut)]:
        if k in k_then and k in k_else and _ekey(k_then[k]) == _ekey(k_else[k]):
          known[k] = k_then[k]
        else:
          del known[k]
      for ek in [ek for ek, (cv, deps) in expr_canon.items() if cv.uid in mut or (deps & mut)]:
        del expr_canon[ek]
      seen_before |= mut
      out.append(s)
      continue
    if isinstance(s, (ir.ForRange, ir.While)):
      non_assign_defs: set[int] = set()
      assign_by_uid: dict[int, list[Expr]] = {}
      var_by_uid: dict[int, Var] = {}
      if isinstance(s, ir.ForRange):
        non_assign_defs.add(s.var.uid)
      top_level_assigned: set[int] = set()
      for st in s.body:
        if isinstance(st, Assign):
          top_level_assigned.add(st.var.uid)
      for st in ir.walk_stmts(s.body):
        if isinstance(st, Assign):
          assign_by_uid.setdefault(st.var.uid, []).append(st.value)
          var_by_uid[st.var.uid] = st.var
        else:
          for v in ir.stmt_defs(st):
            non_assign_defs.add(v.uid)
      all_mut = non_assign_defs | set(assign_by_uid)

      body_single_def: dict[int, Expr] = {}
      for u, vals in assign_by_uid.items():
        if len(vals) == 1 and u not in seen_before and u not in non_assign_defs and u in top_level_assigned:
          body_single_def[u] = _strip_lossless_int_cast(vals[0])

      groups: dict[object, tuple[Expr, list[int]]] = {}
      for u in assign_by_uid:
        if u not in known or u in non_assign_defs:
          continue
        v = var_by_uid[u]
        if isinstance(v.type, ir.BufType):
          continue
        init_e = known[u]
        if isinstance(init_e, Var) and init_e.uid in all_mut:
          continue
        key = _ekey(init_e)
        if key not in groups:
          groups[key] = (init_e, [])
        groups[key][1].append(u)

      repl: dict[int, Expr] = {}
      for key, (init_e, uids) in groups.items():
        surviving = set(uids)
        while surviving:
          bad: set[int] = set()
          for u in surviving:
            for rhs in assign_by_uid[u]:
              cur = _strip_lossless_int_cast(rhs)
              visited: set[int] = set()
              while isinstance(cur, Var) and cur.uid in body_single_def and cur.uid not in visited:
                visited.add(cur.uid)
                cur = body_single_def[cur.uid]
              if isinstance(cur, Var) and cur.uid in surviving:
                continue
              if _ekey(cur) == key:
                continue
              bad.add(u)
              break
          if not bad:
            break
          surviving -= bad
        for u in surviving:
          v = var_by_uid[u]
          if isinstance(init_e, Const):
            repl[u] = init_e if init_e.type == v.type else Const(init_e.value, v.type)
          else:
            repl[u] = init_e

      if repl:
        changed = True
        drop_uids = set(repl)

        def _drop_dead_phi_assigns(stmts: list[ir.Stmt]) -> list[ir.Stmt]:
          kept_s: list[ir.Stmt] = []
          for st in stmts:
            if isinstance(st, Assign) and st.var.uid in drop_uids:
              continue
            for sb in ir.sub_blocks(st):
              sb[:] = _drop_dead_phi_assigns(sb)
            kept_s.append(st)
          return kept_s

        s.body[:] = _drop_dead_phi_assigns(s.body)
        _subst_buf_vars_in_stmts(s.body, repl)

      # Recurse into loop body with non-mutated outer known values
      inner_known = {
        k: v
        for k, v in known.items()
        if (k not in all_mut or k in repl) and not (isinstance(v, Var) and v.uid in all_mut)
      }
      inner_ec = {ek: item for ek, item in expr_canon.items() if item[0].uid not in all_mut and not (item[1] & all_mut)}
      inner_seen = set(seen_before) | ({s.var.uid} if isinstance(s, ir.ForRange) else set())
      s.body[:], inner_ch = _elide_invariant_loop_phis_block(s.body, inner_known, inner_seen, inner_ec)
      changed |= inner_ch

      truly_mut = all_mut - set(repl)
      for k in [k for k, v in known.items() if k in truly_mut or (isinstance(v, Var) and v.uid in truly_mut)]:
        del known[k]
      for ek in [ek for ek, (cv, deps) in expr_canon.items() if cv.uid in truly_mut or (deps & truly_mut)]:
        del expr_canon[ek]
      seen_before |= all_mut
      out.append(s)
      continue

    # Recurse into sub-blocks of other statements (e.g. IndexMap containing ForRange)
    stmt_mut: set[int] = set()
    for sub in ir.walk_stmts([s]):
      for v in ir.stmt_defs(sub):
        stmt_mut.add(v.uid)
    for b in ir.sub_blocks(s):
      b[:], sub_ch = _elide_invariant_loop_phis_block(b, dict(known), set(seen_before), dict(expr_canon))
      changed |= sub_ch
    for k in [k for k, v in known.items() if k in stmt_mut or (isinstance(v, Var) and v.uid in stmt_mut)]:
      del known[k]
    for ek in [ek for ek, (cv, deps) in expr_canon.items() if cv.uid in stmt_mut or (deps & stmt_mut)]:
      del expr_canon[ek]
    seen_before |= stmt_mut
    out.append(s)
  return out, changed


def elide_invariant_loop_phis(fn: ir.Function) -> bool:
  """Eliminate loop-carried scalar phi cycles that always hold a loop-invariant value."""
  seen: set[int] = set()
  for p in fn.params:
    if isinstance(p, Var):
      seen.add(p.uid)
    else:
      seen.add(p.buf.uid)
      seen.add(p.offset.uid)
      for d in p.shape:
        seen.add(d.uid)
      if p.strides:
        for st in p.strides:
          seen.add(st.uid)
  fn.body[:], changed = _elide_invariant_loop_phis_block(fn.body, {}, seen)
  return changed


_NO_SPEC_OPS = frozenset({"div", "floordiv", "mod", "rem", "fmod"})


def _is_speculatable_scalar(e: Expr) -> bool:
  for x in ir.walk_expr(e):
    if isinstance(x, (ir.Load, ir.RtCall, ir.Null)):
      return False
    if isinstance(x, ir.Prim) and x.op in _NO_SPEC_OPS:
      return False
    if isinstance(x.type, ir.BufType):
      return False
  return True


def _stmts_upward_reads(stmts: list[ir.Stmt]) -> set[int]:
  """Variables read in ``stmts`` that may read a value defined before ``stmts``."""
  reads: set[int] = set()
  defd: set[int] = set()
  for st in stmts:
    if isinstance(st, Assign):
      for x in ir.walk_expr(st.value):
        if isinstance(x, Var) and x.uid not in defd:
          reads.add(x.uid)
      defd.add(st.var.uid)
    elif isinstance(st, If):
      for x in ir.walk_expr(st.cond):
        if isinstance(x, Var) and x.uid not in defd:
          reads.add(x.uid)
      reads |= _stmts_upward_reads(st.then) - defd
      reads |= _stmts_upward_reads(st.orelse) - defd
    else:
      for e in ir.stmt_exprs(st):
        for x in ir.walk_expr(e):
          if isinstance(x, Var) and x.uid not in defd:
            reads.add(x.uid)
      for sb in ir.sub_blocks(st):
        reads |= _stmts_upward_reads(sb) - defd
      for v in ir.stmt_defs(st):
        defd.add(v.uid)
  return reads


def _eval_pure_branch(stmts: list[ir.Stmt]) -> dict[int, tuple[Var, Expr]] | None:
  """Symbolically evaluate a straight-line block of pure speculatable scalar ``Assign``s."""
  env: dict[int, tuple[Var, Expr]] = {}
  repl: dict[int, Expr] = {}
  for st in stmts:
    if not isinstance(st, Assign) or isinstance(st.var.type, ir.BufType):
      return None
    if not _is_speculatable_scalar(st.value):
      return None
    val = subst_expr(st.value, repl) if repl else st.value
    env[st.var.uid] = (st.var, val)
    repl[st.var.uid] = val
  return env


def _if_convert_scalar_block(stmts: list[ir.Stmt], live_after: set[int]) -> tuple[list[ir.Stmt], bool]:
  """Convert pure speculatable scalar ``If`` diamonds (including nested clamps) into ``Select``."""
  changed = False
  n = len(stmts)
  # Precompute upward-exposed live-after sets backwards so branch-local temps never appear live
  after_reads: list[set[int]] = [set() for _ in range(n + 1)]
  after_reads[n] = set(live_after)
  for i in range(n - 1, -1, -1):
    st = stmts[i]
    if isinstance(st, Assign):
      cur = (after_reads[i + 1] - {st.var.uid}) | {x.uid for x in ir.walk_expr(st.value) if isinstance(x, Var)}
    else:
      cur = after_reads[i + 1] | _stmts_upward_reads([st])
    after_reads[i] = cur

  out: list[ir.Stmt] = []
  for idx, st in enumerate(stmts):
    if isinstance(st, If):
      tail_live = after_reads[idx + 1]
      st.then[:], ct = _if_convert_scalar_block(st.then, tail_live)
      st.orelse[:], ce = _if_convert_scalar_block(st.orelse, tail_live)
      changed |= ct or ce
      if st.then and st.orelse and _is_speculatable_scalar(st.cond):
        t_env = _eval_pure_branch(st.then)
        e_env = _eval_pure_branch(st.orelse)
        if t_env is not None and e_env is not None:
          common = set(t_env) & set(e_env)
          only_one = (set(t_env) ^ set(e_env)) & tail_live
          if common and not only_one and len(common) <= 4:
            # Emit Select for each variable defined on both branches. When multiple variables
            # are updated simultaneously (e.g. a swap `a, b = b, a`), evaluate all selects into
            # fresh temps before writing back so earlier writes cannot clobber later reads.
            ordered_uids: list[int] = []
            seen_c: set[int] = set()
            for sub in st.then:
              if isinstance(sub, Assign) and sub.var.uid in common and sub.var.uid not in seen_c:
                seen_c.add(sub.var.uid)
                ordered_uids.append(sub.var.uid)
            if len(ordered_uids) == 1:
              uid = ordered_uids[0]
              v, tv = t_env[uid]
              _, ev = e_env[uid]
              out.append(Assign(v, ir.Prim("select", (st.cond, tv, ev), v.type)))
            else:
              tmps: list[tuple[Var, Var]] = []
              for uid in ordered_uids:
                v, tv = t_env[uid]
                _, ev = e_env[uid]
                tmp = Var(f"{v.name}_ic", v.type)
                out.append(Assign(tmp, ir.Prim("select", (st.cond, tv, ev), v.type)))
                tmps.append((v, tmp))
              for v, tmp in tmps:
                out.append(Assign(v, tmp))
            changed = True
            continue
    elif isinstance(st, ir.ForRange):
      loop_live = after_reads[idx + 1] | _stmts_upward_reads(st.body)
      st.body[:], cb = _if_convert_scalar_block(st.body, loop_live)
      changed |= cb
    elif isinstance(st, IndexReduce):
      fold_reads: set[int] = set()
      for f in st.folds:
        for ex in (f.value, *(c.value for c in f.carries)):
          for x in ir.walk_expr(ex):
            if isinstance(x, Var):
              fold_reads.add(x.uid)
      body_live = fold_reads | _stmts_upward_reads(st.body)
      st.body[:], cb = _if_convert_scalar_block(st.body, body_live)
      changed |= cb
      if st.pre:
        where_reads = {x.uid for x in ir.walk_expr(st.where) if isinstance(x, Var)} if st.where is not None else set()
        pre_live = where_reads | _stmts_upward_reads(st.body) | fold_reads | after_reads[idx + 1]
        st.pre[:], cp = _if_convert_scalar_block(st.pre, pre_live)
        changed |= cp
    out.append(st)
  return out, changed


def _is_zero_const_expr(e: Expr) -> bool:
  return isinstance(e, Const) and not isinstance(e.value, bool) and isinstance(e.value, int) and e.value == 0


def _match_clamp_0_n(e: Expr, n_expr: Expr, facts: IndexFacts) -> bool:
  """Return True if ``e`` clamps an integer into ``[0, n_expr - 1]`` (assuming ``n_expr > 0``)."""
  e = _strip_lossless_int_cast(e)
  if not isinstance(e, ir.Prim):
    return False
  n_minus_1 = isub(n_expr, ONE)
  # min(max(x, 0), N - 1) or max(min(x, N - 1), 0)
  if e.op == "min" and len(e.args) == 2:
    a, b = e.args
    for hi, lo_side in ((a, b), (b, a)):
      if facts.same_expr(hi, n_minus_1) and isinstance(lo_side, ir.Prim) and lo_side.op == "max":
        if any(_is_zero_const_expr(x) for x in lo_side.args):
          return True
  if e.op == "max" and len(e.args) == 2:
    a, b = e.args
    for lo, hi_side in ((a, b), (b, a)):
      if _is_zero_const_expr(lo) and isinstance(hi_side, ir.Prim) and hi_side.op == "min":
        if any(facts.same_expr(x, n_minus_1) for x in hi_side.args):
          return True
  if e.op != "select" or len(e.args) != 3:
    return False
  cond, t_val, f_val = e.args
  if not isinstance(cond, ir.Prim) or len(cond.args) != 2:
    return False

  def _is_lt_zero(c: ir.Prim) -> Expr | None:
    if c.op == "lt" and _is_zero_const_expr(c.args[1]):
      return c.args[0]
    if c.op == "gt" and _is_zero_const_expr(c.args[0]):
      return c.args[1]
    return None

  def _is_ge_n(c: ir.Prim) -> Expr | None:
    if c.op == "ge" and facts.same_expr(c.args[1], n_expr):
      return c.args[0]
    if c.op == "gt" and facts.same_expr(c.args[1], n_minus_1):
      return c.args[0]
    if c.op == "le" and facts.same_expr(c.args[0], n_expr):
      return c.args[1]
    if c.op == "lt" and facts.same_expr(c.args[0], n_minus_1):
      return c.args[1]
    return None

  # Pattern 1: select(x < 0, 0, select(x >= N, N - 1, x))
  x0 = _is_lt_zero(cond)
  if x0 is not None and _is_zero_const_expr(t_val):
    inner = _strip_lossless_int_cast(f_val)
    if isinstance(inner, ir.Prim) and inner.op == "select" and len(inner.args) == 3:
      ic, it, if_ = inner.args
      if isinstance(ic, ir.Prim) and len(ic.args) == 2:
        x1 = _is_ge_n(ic)
        if x1 is not None and facts.same_expr(x0, x1) and facts.same_expr(it, n_minus_1) and facts.same_expr(if_, x0):
          return True
  # Pattern 2: select(x >= N, N - 1, select(x < 0, 0, x))
  x0 = _is_ge_n(cond)
  if x0 is not None and facts.same_expr(t_val, n_minus_1):
    inner = _strip_lossless_int_cast(f_val)
    if isinstance(inner, ir.Prim) and inner.op == "select" and len(inner.args) == 3:
      ic, it, if_ = inner.args
      if isinstance(ic, ir.Prim) and len(ic.args) == 2:
        x1 = _is_lt_zero(ic)
        if x1 is not None and facts.same_expr(x0, x1) and _is_zero_const_expr(it) and facts.same_expr(if_, x0):
          return True
  return False


def _affine_const_val(e: Expr, facts: IndexFacts) -> int | None:
  terms = facts.affine(e).terms
  if not terms:
    return 0
  if len(terms) == 1 and terms[0][0] == ():
    return int(terms[0][1])
  return None


def _is_expr_nonneg_sym(e: Expr, facts: IndexFacts, nonneg_uids: set[int] | None = None) -> bool:
  c = _affine_const_val(e, facts)
  if c is not None:
    return c >= 0
  if nonneg_uids and isinstance(e, Var) and e.uid in nonneg_uids:
    return True
  return facts.is_proven_nonneg(e, extra_nonneg=nonneg_uids, commit_guards=False)


def _is_positive_sym(e: Expr, bound_dims: dict[int, Expr], facts: IndexFacts) -> bool:
  c = _affine_const_val(e, facts)
  if c is not None:
    return c > 0
  if facts.is_proven_positive(e):
    return True
  ke = facts.expr_key(e)
  for d in bound_dims.values():
    if facts.expr_key(d) == ke:
      return True
  return False


def _affine_lower_bound_uncond(e: Expr, facts: IndexFacts, nonneg_uids: set[int] | None) -> int | None:
  """Return a provable constant lower bound for ``e`` using only single-def affine
  expressions and unconditionally non-negative variables (never ``Check`` facts)."""
  aff = facts.affine(e)
  const_c = 0
  for term, coeff in aff.terms:
    if term == ():
      const_c += int(coeff)
    elif coeff > 0 and nonneg_uids and all(k == "v" and uid in nonneg_uids for k, uid in term):
      continue
    else:
      return None
  return const_c


def _unsigned_widening_bits(e: Expr) -> int | None:
  """If ``e`` is an unsigned integer or a widening unsigned->signed cast of <= 32 bits,
  return the unsigned bit width ``b`` so ``0 <= e < (1 << b)`` holds unconditionally."""
  if isinstance(e, ir.Cast) and not isinstance(e.type, ir.BufType) and not isinstance(e.arg.type, ir.BufType):
    if e.arg.type.kind == "u" and e.arg.type.bits <= 32:
      if (e.type.kind == "i" and e.type.bits > e.arg.type.bits) or (
        e.type.kind == "u" and e.type.bits >= e.arg.type.bits
      ):
        return e.arg.type.bits
  if not isinstance(e.type, ir.BufType) and e.type.kind == "u" and e.type.bits <= 32:
    return e.type.bits
  return None


def _unwrap_loop_hi_max0(hi: Expr, local_defs: dict[int, Expr], facts: IndexFacts) -> Expr:
  """Inside a loop ``lo <= v < hi`` with ``lo >= 0``, ``hi > 0``, so ``max(A, 0) == A``."""
  hi_u = _strip_lossless_int_cast(hi)
  seen_hi: set[int] = set()
  while isinstance(hi_u, Var) and hi_u.uid not in seen_hi:
    seen_hi.add(hi_u.uid)
    d = local_defs.get(hi_u.uid, facts.defs.get(hi_u.uid))
    if d is None:
      break
    hi_u = _strip_lossless_int_cast(d)
  if isinstance(hi_u, ir.Prim) and hi_u.op == "max" and len(hi_u.args) == 2:
    if _is_zero_const_expr(hi_u.args[1]):
      return hi_u.args[0]
    if _is_zero_const_expr(hi_u.args[0]):
      return hi_u.args[1]
  return hi


def _affine_interval_bounds(
  e: Expr,
  local_defs: dict[int, Expr],
  range_bounds: dict[int, tuple[Expr, Expr]],
  facts: IndexFacts,
  nonneg_uids: set[int] | None = None,
) -> tuple[Expr, Expr] | None:
  """Compute symbolic inclusive ``(lo_bound, hi_bound)`` for ``e`` by substituting
  enclosing bounded loop variables in reverse nesting order (innermost first), so
  dependent inner bounds cancel cleanly with outer loop variables (e.g. triangular
  loops and multi-axis stencils like ``i - a + 2``)."""
  if not range_bounds:
    return None
  aff0 = facts.affine(e)
  if not any(len(term) == 1 and term[0][0] == "v" and term[0][1] in range_bounds for term, _ in aff0.terms):
    return None
  lo_cur = e
  hi_cur = e
  aff_lo = aff0
  aff_hi = aff0
  lo_changed = False
  hi_changed = False

  def _linear_coeff(aff, uid: int) -> int | None:
    c_hit = 0
    for term, coeff in aff.terms:
      if len(term) == 1 and term[0][0] == "v" and term[0][1] == uid:
        c_hit = int(coeff)
      elif any(k == "v" and u == uid for k, u in term):
        return None
    return c_hit

  def _sub_var(cur: Expr, v_var: Var, bound: Expr, coeff: int) -> Expr:
    diff = isub(bound, v_var)
    if coeff == 1:
      return iadd(cur, diff)
    if coeff == -1:
      return isub(cur, diff)
    return iadd(cur, imul(Const(coeff, I), diff))

  def _flatten_prim(ex: Expr, op: str) -> list[Expr]:
    ex_in = _inline_pure_expr(ex, local_defs)
    if isinstance(ex_in, ir.Prim) and ex_in.op == op and len(ex_in.args) == 2:
      return [*_flatten_prim(ex_in.args[0], op), *_flatten_prim(ex_in.args[1], op)]
    # Recognize integer min/max written as select(a < b, a, b) / select(a <= b, a, b) etc.
    if isinstance(ex_in, ir.Prim) and ex_in.op == "select" and len(ex_in.args) == 3:
      c_e = _inline_pure_expr(ex_in.args[0], local_defs)
      t_e, f_e = ex_in.args[1], ex_in.args[2]
      if isinstance(c_e, ir.Prim) and len(c_e.args) == 2:
        ca, cb = c_e.args
        same_tf = facts.same_expr(ca, t_e) and facts.same_expr(cb, f_e)
        swap_tf = facts.same_expr(ca, f_e) and facts.same_expr(cb, t_e)
        if op == "min" and ((c_e.op in ("lt", "le") and same_tf) or (c_e.op in ("gt", "ge") and swap_tf)):
          return [*_flatten_prim(t_e, op), *_flatten_prim(f_e, op)]
        if op == "max" and ((c_e.op in ("gt", "ge") and same_tf) or (c_e.op in ("lt", "le") and swap_tf)):
          return [*_flatten_prim(t_e, op), *_flatten_prim(f_e, op)]
    return [ex_in]

  def _pick_canceling_branch(bound_expr: Expr, op: str, cur_aff, skip_uid: int, coeff: int) -> Expr:
    """For an upper bound ``min(a, b)`` (or lower bound ``max(a, b)``), every branch
    ``br`` is individually a sound bound. Prefer a branch that cancels an enclosing
    variable already present in ``cur_aff`` (e.g. ``k < min(T, N - T*b)`` cancels ``T*b``)."""
    branches = _flatten_prim(bound_expr, op)
    if len(branches) <= 1:
      return bound_expr
    cur_vars: dict[int, int] = {}
    for term, tc in cur_aff.terms:
      if len(term) == 1 and term[0][0] == "v" and term[0][1] != skip_uid:
        cur_vars[term[0][1]] = int(tc)
    if not cur_vars:
      return bound_expr
    best: Expr | None = None
    best_score = 0
    for br in branches:
      b_aff = facts.affine(br)
      score = 0
      for term, bc in b_aff.terms:
        if len(term) == 1 and term[0][0] == "v":
          u = term[0][1]
          if u in cur_vars and cur_vars[u] + coeff * int(bc) == 0:
            score += 2
          elif u in cur_vars and (cur_vars[u] > 0) != (coeff * int(bc) > 0):
            score += 1
      if score > best_score:
        best_score = score
        best = br
    return best if best is not None else bound_expr

  for v_uid in reversed(range_bounds):
    if lo_changed:
      aff_lo = facts.affine(lo_cur)
      lo_changed = False
    if hi_changed:
      aff_hi = facts.affine(hi_cur)
      hi_changed = False
    c_lo = _linear_coeff(aff_lo, v_uid)
    c_hi = _linear_coeff(aff_hi, v_uid)
    if (c_lo is None or c_lo == 0) and (c_hi is None or c_hi == 0):
      continue
    v_var = facts.vars_by_uid.get(v_uid)
    if v_var is None:
      continue
    lo, hi = range_bounds[v_uid]
    lo_in = _inline_pure_expr(lo, local_defs)
    lo_nn = _is_expr_nonneg_sym(lo_in, facts, nonneg_uids) or (
      (_affine_lower_bound_uncond(lo_in, facts, nonneg_uids) or -1) >= 0
    )
    hi_eff = _inline_pure_expr(_unwrap_loop_hi_max0(hi, local_defs, facts) if lo_nn else hi, local_defs)
    if c_lo is not None and c_lo != 0:
      if c_lo > 0:
        b_lo = _pick_canceling_branch(lo_in, "max", aff_lo, v_uid, c_lo)
      else:
        b_lo = isub(_pick_canceling_branch(hi_eff, "min", aff_lo, v_uid, c_lo), ONE)
      lo_cur = _sub_var(lo_cur, v_var, b_lo, c_lo)
      lo_changed = True
    if c_hi is not None and c_hi != 0:
      if c_hi > 0:
        b_hi = isub(_pick_canceling_branch(hi_eff, "min", aff_hi, v_uid, c_hi), ONE)
      else:
        b_hi = _pick_canceling_branch(lo_in, "max", aff_hi, v_uid, c_hi)
      hi_cur = _sub_var(hi_cur, v_var, b_hi, c_hi)
      hi_changed = True

  if lo_cur is e and hi_cur is e:
    return None
  return lo_cur, hi_cur


def _proven_nonneg_inner(
  expr: Expr,
  local_defs: dict[int, Expr],
  range_bounds: dict[int, tuple[Expr, Expr]],
  facts: IndexFacts,
  nonneg_uids: set[int] | None = None,
  bound_dims: dict[int, Expr] | None = None,
  _depth: int = 0,
) -> bool:
  """Return True if ``expr >= 0`` is provably satisfied under enclosing loop bounds."""
  if _depth > 8:
    return False
  e = _strip_lossless_int_cast(_inline_pure_expr(expr, local_defs))
  if _unsigned_widening_bits(e) is not None:
    return True
  lb = _affine_lower_bound_uncond(e, facts, nonneg_uids)
  if lb is not None and lb >= 0:
    return True
  if nonneg_uids and _is_nonneg_uncond(e, local_defs, facts, nonneg_uids):
    return True
  if bound_dims:
    seen_d: set[int] = set()
    for d in bound_dims.values():
      dk = id(d)
      if dk in seen_d:
        continue
      seen_d.add(dk)
      # Inside a loop over [0, d), d >= 1 holds, so d - 1 >= 0.
      lb_d = _affine_lower_bound_uncond(isub(e, isub(d, ONE)), facts, nonneg_uids)
      if lb_d is not None and lb_d >= 0:
        return True
  if isinstance(e, ir.Prim) and len(e.args) == 2:
    if e.op == "max":
      return _proven_nonneg_inner(
        e.args[0], local_defs, range_bounds, facts, nonneg_uids, bound_dims, _depth + 1
      ) or _proven_nonneg_inner(e.args[1], local_defs, range_bounds, facts, nonneg_uids, bound_dims, _depth + 1)
    if e.op == "min":
      return _proven_nonneg_inner(
        e.args[0], local_defs, range_bounds, facts, nonneg_uids, bound_dims, _depth + 1
      ) and _proven_nonneg_inner(e.args[1], local_defs, range_bounds, facts, nonneg_uids, bound_dims, _depth + 1)
  aff = facts.affine(e)
  v_hit: tuple[int, int] | None = None
  for term, coeff in aff.terms:
    if len(term) == 1 and term[0][0] == "v" and term[0][1] in range_bounds:
      if v_hit is not None or coeff not in (1, -1):
        v_hit = None
        break
      v_hit = (term[0][1], coeff)
    elif any(k == "v" and uid in range_bounds for k, uid in term):
      v_hit = None
      break
  if v_hit is not None:
    v_uid, coeff = v_hit
    lo, hi = range_bounds[v_uid]
    v_var = facts.vars_by_uid.get(v_uid)
    if v_var is not None:
      if coeff == 1:
        lo_shifted = iadd(lo, isub(e, v_var))
        lb_s = _affine_lower_bound_uncond(lo_shifted, facts, nonneg_uids)
        if lb_s is not None and lb_s >= 0:
          return True
      else:
        lo_nn = _affine_lower_bound_uncond(lo, facts, nonneg_uids)
        hi_eff = _unwrap_loop_hi_max0(hi, local_defs, facts) if (lo_nn is not None and lo_nn >= 0) else hi
        off = iadd(e, v_var)
        min_val = iadd(isub(off, hi_eff), ONE)
        lb_s = _affine_lower_bound_uncond(min_val, facts, nonneg_uids)
        if lb_s is not None and lb_s >= 0:
          return True
  iv = _affine_interval_bounds(e, local_defs, range_bounds, facts, nonneg_uids)
  if iv is not None:
    lo_b, _ = iv
    if _is_expr_nonneg_sym(lo_b, facts, nonneg_uids) or (
      (_affine_lower_bound_uncond(lo_b, facts, nonneg_uids) or -1) >= 0
    ):
      return True
  return False


def _is_const_true_cmp(cond: Expr, facts: IndexFacts) -> bool:
  """Return True if ``cond`` is a comparison between integer expressions whose difference
  is a compile-time constant satisfying the operator (e.g. ``0 < 4`` or ``n_red > 0`` for ``n_red = 3``)."""
  c = _strip_lossless_int_cast(cond)
  if not (isinstance(c, ir.Prim) and len(c.args) == 2 and c.op in ("lt", "le", "gt", "ge", "eq", "ne")):
    return False
  diff = _affine_const_val(isub(c.args[0], c.args[1]), facts)
  if diff is None:
    return False
  if c.op == "lt":
    return diff < 0
  if c.op == "le":
    return diff <= 0
  if c.op == "gt":
    return diff > 0
  if c.op == "ge":
    return diff >= 0
  if c.op == "eq":
    return diff == 0
  return diff != 0


def _extract_pos_expr(cond: Expr) -> Expr | None:
  """If ``cond`` asserts ``x > 0`` or ``x >= 1``, return ``x``."""
  c = _strip_lossless_int_cast(cond)
  if not (isinstance(c, ir.Prim) and len(c.args) == 2):
    return None
  a, b = c.args
  if c.op == "gt" and _is_zero_const_expr(b):
    return a
  if c.op == "lt" and _is_zero_const_expr(a):
    return b
  if c.op == "ge" and isinstance(b, Const) and not isinstance(b.value, bool) and b.value == 1:
    return a
  if c.op == "le" and isinstance(a, Const) and not isinstance(a.value, bool) and a.value == 1:
    return b
  return None


def _proven_lt_bound_inner(
  expr: Expr,
  n_expr: Expr,
  local_defs: dict[int, Expr],
  bound_dims: dict[int, Expr],
  range_bounds: dict[int, tuple[Expr, Expr]],
  facts: IndexFacts,
  nonneg_uids: set[int] | None = None,
  _depth: int = 0,
) -> bool:
  """Return True if ``expr < n_expr`` is provably satisfied under enclosing loop bounds."""
  if _depth > 8:
    return False
  e = _strip_lossless_int_cast(_inline_pure_expr(expr, local_defs))
  gap = _affine_lower_bound_uncond(isub(n_expr, iadd(e, ONE)), facts, nonneg_uids)
  if gap is not None and gap >= 0:
    return True
  if (
    isinstance(e, Const)
    and not isinstance(e.value, bool)
    and isinstance(e.value, int)
    and e.value <= 0
    and _is_positive_sym(n_expr, bound_dims, facts)
  ):
    return True
  if isinstance(e, ir.Prim) and len(e.args) == 2:
    if e.op == "min":
      return _proven_lt_bound_inner(
        e.args[0], n_expr, local_defs, bound_dims, range_bounds, facts, nonneg_uids, _depth + 1
      ) or _proven_lt_bound_inner(
        e.args[1], n_expr, local_defs, bound_dims, range_bounds, facts, nonneg_uids, _depth + 1
      )
    if e.op == "max":
      return _proven_lt_bound_inner(
        e.args[0], n_expr, local_defs, bound_dims, range_bounds, facts, nonneg_uids, _depth + 1
      ) and _proven_lt_bound_inner(
        e.args[1], n_expr, local_defs, bound_dims, range_bounds, facts, nonneg_uids, _depth + 1
      )
  aff = facts.affine(e)
  v_hit: tuple[int, int] | None = None
  for term, coeff in aff.terms:
    if len(term) == 1 and term[0][0] == "v" and term[0][1] in range_bounds:
      if v_hit is not None or coeff not in (1, -1):
        v_hit = None
        break
      v_hit = (term[0][1], coeff)
    elif any(k == "v" and uid in range_bounds for k, uid in term):
      v_hit = None
      break
  if v_hit is not None:
    v_uid, coeff = v_hit
    lo, hi = range_bounds[v_uid]
    v_var = facts.vars_by_uid.get(v_uid)
    if v_var is not None:
      hi_eff = _unwrap_loop_hi_max0(hi, local_defs, facts) if _is_expr_nonneg_sym(lo, facts) else hi
      if coeff == 1:
        hi_shifted = iadd(hi_eff, isub(e, v_var))
        ub_gap = _affine_lower_bound_uncond(isub(n_expr, hi_shifted), facts, nonneg_uids)
        if ub_gap is not None and ub_gap >= 0:
          return True
      else:
        off = iadd(e, v_var)
        max_val = isub(off, lo)
        ub_gap = _affine_lower_bound_uncond(isub(n_expr, iadd(max_val, ONE)), facts, nonneg_uids)
        if ub_gap is not None and ub_gap >= 0:
          return True
  iv = _affine_interval_bounds(e, local_defs, range_bounds, facts, nonneg_uids)
  if iv is not None:
    _, hi_b = iv
    hi_gap = isub(n_expr, iadd(hi_b, ONE))
    if _is_expr_nonneg_sym(hi_gap, facts, nonneg_uids) or (
      (_affine_lower_bound_uncond(hi_gap, facts, nonneg_uids) or -1) >= 0
    ):
      return True
  return False


def _proven_in_range_inner(
  expr: Expr,
  n_expr: Expr,
  local_defs: dict[int, Expr],
  bound_dims: dict[int, Expr],
  range_bounds: dict[int, tuple[Expr, Expr]],
  facts: IndexFacts,
  nonneg_uids: set[int] | None = None,
  depth: int = 2,
) -> bool:
  """Return True if ``0 <= expr < n_expr`` is provably satisfied under enclosing loop bounds."""
  e = _strip_lossless_int_cast(_inline_pure_expr(expr, local_defs))
  # Unwrap negative-index wraparound select(raw < 0, raw + N, raw) when N matches n_expr
  if (
    isinstance(e, ir.Prim)
    and e.op == "select"
    and len(e.args) == 3
    and isinstance(e.args[0], ir.Prim)
    and e.args[0].op == "lt"
    and len(e.args[0].args) == 2
    and _is_zero_const_expr(e.args[0].args[1])
  ):
    raw = e.args[0].args[0]
    t_br, f_br = e.args[1], e.args[2]
    if (
      isinstance(t_br, ir.Prim)
      and t_br.op == "add"
      and len(t_br.args) == 2
      and facts.same_expr(t_br.args[0], raw)
      and facts.same_expr(t_br.args[1], n_expr)
      and facts.same_expr(f_br, raw)
    ):
      e = _strip_lossless_int_cast(raw)
  # 1. Clamped expression: clamp(x, 0, N - 1) with N > 0
  if _is_positive_sym(n_expr, bound_dims, facts) and _match_clamp_0_n(e, n_expr, facts):
    return True
  # 1.5. General min/max interval bounds (e.g. max(i - 1, 0), min(i + 1, N - 1), min(N - j, N - 1))
  if (
    isinstance(e, ir.Prim)
    and e.op in ("min", "max")
    and len(e.args) == 2
    and _proven_nonneg_inner(e, local_defs, range_bounds, facts, nonneg_uids, bound_dims)
    and _proven_lt_bound_inner(e, n_expr, local_defs, bound_dims, range_bounds, facts, nonneg_uids)
  ):
    return True
  # 2. Unsigned widening cast: uint8/uint16/uint32 -> int64 satisfies 0 <= e < (1 << bits)
  ubits = _unsigned_widening_bits(e)
  if ubits is not None:
    gap_lb = _affine_lower_bound_uncond(isub(n_expr, Const(1 << ubits, I)), facts, nonneg_uids)
    if gap_lb is not None and gap_lb >= 0:
      return True
  # 3. Ceil-div of a bounded non-negative loop variable: 0 <= v < hi => 0 <= v // K < (hi + K - 1) // K
  if (
    isinstance(e, ir.Prim)
    and e.op == "floordiv"
    and len(e.args) == 2
    and isinstance(e.args[1], Const)
    and not isinstance(e.args[1].value, bool)
    and isinstance(e.args[1].value, int)
    and e.args[1].value > 0
  ):
    k_val = int(e.args[1].value)
    num = _strip_lossless_int_cast(e.args[0])
    n_u = _strip_lossless_int_cast(_inline_pure_expr(n_expr, local_defs))
    seen_n: set[int] = set()
    while isinstance(n_u, Var) and n_u.uid not in seen_n:
      seen_n.add(n_u.uid)
      d = local_defs.get(n_u.uid, facts.defs.get(n_u.uid))
      if d is None:
        break
      n_u = _strip_lossless_int_cast(d)
    if (
      isinstance(n_u, ir.Prim)
      and n_u.op == "floordiv"
      and len(n_u.args) == 2
      and isinstance(n_u.args[1], Const)
      and not isinstance(n_u.args[1].value, bool)
      and isinstance(n_u.args[1].value, int)
      and int(n_u.args[1].value) == k_val
    ):
      if isinstance(num, Var) and num.uid in range_bounds:
        lo, hi = range_bounds[num.uid]
        lo_lb = _affine_lower_bound_uncond(lo, facts, nonneg_uids)
        if (lo_lb is not None and lo_lb >= 0) or (
          nonneg_uids and _is_nonneg_uncond(lo, local_defs, facts, nonneg_uids)
        ):
          hi_eff = _unwrap_loop_hi_max0(hi, local_defs, facts)
          ceil_gap = _affine_lower_bound_uncond(
            isub(n_u.args[0], iadd(hi_eff, Const(k_val - 1, I))), facts, nonneg_uids
          )
          if ceil_gap is not None and ceil_gap >= 0:
            return True
      num_nn = _is_expr_nonneg_sym(num, facts) or ((_affine_lower_bound_uncond(num, facts, nonneg_uids) or -1) >= 0)
      if num_nn:
        direct_gap = _affine_lower_bound_uncond(isub(n_u.args[0], iadd(num, Const(k_val, I))), facts, nonneg_uids)
        if direct_gap is not None and direct_gap >= 0:
          return True
  # 3.5. Strided-block index: c * v_outer + rest < N where c >= 2, 0 <= v_outer < M // c_div
  #      with c_div >= c, M <= N, and 0 <= rest < c.
  aff = facts.affine(e)
  v_candidates: list[tuple[int, int]] = []
  strided_candidates: list[tuple[int, int]] = []
  has_nonlinear_rb = False
  for term, coeff in aff.terms:
    if len(term) == 1 and term[0][0] == "v" and term[0][1] in range_bounds:
      if coeff in (1, -1):
        v_candidates.append((term[0][1], coeff))
      elif coeff >= 2:
        strided_candidates.append((term[0][1], int(coeff)))
    elif any(k == "v" and uid in range_bounds for k, uid in term):
      has_nonlinear_rb = True
      break
  if not has_nonlinear_rb and depth > 0 and strided_candidates:
    for v_uid, c_stride in strided_candidates:
      lo_o, hi_o = range_bounds[v_uid]
      v_var = facts.vars_by_uid.get(v_uid)
      if v_var is None:
        continue
      lo_in = _inline_pure_expr(lo_o, local_defs)
      lo_ok = (
        _is_expr_nonneg_sym(lo_in, facts, nonneg_uids)
        or ((_affine_lower_bound_uncond(lo_in, facts, nonneg_uids) or -1) >= 0)
        or bool(nonneg_uids and _is_nonneg_uncond(lo_in, local_defs, facts, nonneg_uids))
      )
      if not lo_ok:
        continue
      hi_u = _strip_lossless_int_cast(_unwrap_loop_hi_max0(hi_o, local_defs, facts))
      seen_h: set[int] = set()
      while isinstance(hi_u, Var) and hi_u.uid not in seen_h:
        seen_h.add(hi_u.uid)
        d = local_defs.get(hi_u.uid, facts.defs.get(hi_u.uid))
        if d is None:
          break
        hi_u = _strip_lossless_int_cast(d)
      # Allow hi_u == floordiv(M, c_div) or floordiv(M, c_div) - k (k >= 0)
      if (
        isinstance(hi_u, ir.Prim)
        and hi_u.op == "sub"
        and len(hi_u.args) == 2
        and isinstance(hi_u.args[1], Const)
        and not isinstance(hi_u.args[1].value, bool)
        and isinstance(hi_u.args[1].value, int)
        and hi_u.args[1].value >= 0
      ):
        hi_u = _strip_lossless_int_cast(_inline_pure_expr(hi_u.args[0], local_defs))
        seen_h2: set[int] = set()
        while isinstance(hi_u, Var) and hi_u.uid not in seen_h2:
          seen_h2.add(hi_u.uid)
          d = local_defs.get(hi_u.uid, facts.defs.get(hi_u.uid))
          if d is None:
            break
          hi_u = _strip_lossless_int_cast(d)
      if (
        isinstance(hi_u, ir.Prim)
        and hi_u.op == "floordiv"
        and len(hi_u.args) == 2
        and isinstance(hi_u.args[1], Const)
        and not isinstance(hi_u.args[1].value, bool)
        and isinstance(hi_u.args[1].value, int)
        and int(hi_u.args[1].value) >= c_stride
      ):
        m_expr = hi_u.args[0]
        m_gap = isub(n_expr, m_expr)
        m_ok = _is_expr_nonneg_sym(m_gap, facts, nonneg_uids) or (
          (_affine_lower_bound_uncond(m_gap, facts, nonneg_uids) or -1) >= 0
        )
        if m_ok:
          rest = isub(e, imul(Const(c_stride, I), v_var))
          if _proven_in_range_inner(
            rest, Const(c_stride, I), local_defs, bound_dims, range_bounds, facts, nonneg_uids, depth=depth - 1
          ):
            return True
  # 4. Affine shift of a bounded loop variable: v + off or off - v where lo <= v < hi
  #    Try each linear bounded loop variable (supports nested triangular loops like j = (i + 1) + k).
  if not has_nonlinear_rb:
    for v_uid, coeff in v_candidates:
      lo, hi = range_bounds[v_uid]
      v_var = facts.vars_by_uid.get(v_uid)
      if v_var is None:
        continue
      lo_in = _inline_pure_expr(lo, local_defs)
      hi_eff = _inline_pure_expr(
        _unwrap_loop_hi_max0(hi, local_defs, facts) if _is_expr_nonneg_sym(lo_in, facts) else hi,
        local_defs,
      )
      if coeff == 1:
        off = isub(e, v_var)
        lo_shifted = iadd(lo_in, off)
        hi_shifted = iadd(hi_eff, off)
        lo_ok = _is_expr_nonneg_sym(lo_shifted, facts) or (
          (_affine_lower_bound_uncond(lo_shifted, facts, nonneg_uids) or -1) >= 0
        )
        hi_gap = isub(n_expr, hi_shifted)
        hi_ok = _is_expr_nonneg_sym(hi_gap, facts) or (
          (_affine_lower_bound_uncond(hi_gap, facts, nonneg_uids) or -1) >= 0
        )
        if lo_ok and hi_ok:
          return True
      else:
        off = iadd(e, v_var)
        min_e = iadd(isub(off, hi_eff), ONE)
        max_gap = isub(isub(n_expr, isub(off, lo_in)), ONE)
        min_lb = _affine_lower_bound_uncond(min_e, facts, nonneg_uids)
        max_lb = _affine_lower_bound_uncond(max_gap, facts, nonneg_uids)
        if min_lb is not None and min_lb >= 0 and max_lb is not None and max_lb >= 0:
          return True
  # 4.5. Multi-variable linear interval bounds over all enclosing loop variables
  #      simultaneously (e.g. 2D/3D stencils ``i - a + 2`` or strided ``2*i + a``).
  if not has_nonlinear_rb:
    iv = _affine_interval_bounds(e, local_defs, range_bounds, facts, nonneg_uids)
    if iv is not None:
      lo_b, hi_b = iv
      lo_ok = _is_expr_nonneg_sym(lo_b, facts, nonneg_uids) or (
        (_affine_lower_bound_uncond(lo_b, facts, nonneg_uids) or -1) >= 0
      )
      if lo_ok:
        hi_gap = isub(n_expr, iadd(hi_b, ONE))
        hi_ok = _is_expr_nonneg_sym(hi_gap, facts, nonneg_uids) or (
          (_affine_lower_bound_uncond(hi_gap, facts, nonneg_uids) or -1) >= 0
        )
        if hi_ok:
          return True
  # 5. Unconditional non-negative index with strictly positive affine gap (e.g. 0 < N + 1, N < N + 1)
  e_lb = _affine_lower_bound_uncond(e, facts, nonneg_uids)
  if (e_lb is not None and e_lb >= 0) or (nonneg_uids and _is_nonneg_uncond(e, local_defs, facts, nonneg_uids)):
    gap_lb = _affine_lower_bound_uncond(isub(n_expr, e), facts, nonneg_uids)
    if gap_lb is not None and gap_lb >= 1:
      return True
  return False


def _elim_inner_bounds_block(
  stmts: list[ir.Stmt],
  bound_dims: dict[int, Expr],
  range_bounds: dict[int, tuple[Expr, Expr]],
  facts: IndexFacts,
  local_defs: dict[int, Expr] | None = None,
  proven_in: dict[int, Expr] | None = None,
  nonneg_uids: set[int] | None = None,
) -> bool:
  """Eliminate provably-redundant negative-index wraparounds and bounds ``Check``s inside
  operator bodies and nested ``ForRange`` / ``If`` blocks (including clamped, unsigned,
  ceil-div, and signed-range indices)."""
  changed = False
  ldefs = {} if local_defs is None else dict(local_defs)
  pin = {} if proven_in is None else dict(proven_in)
  # Track variables assigned more than once in this block so ldefs/pin stay sound
  mut_counts: dict[int, int] = {}
  for st in ir.walk_stmts(stmts):
    for v in ir.stmt_defs(st):
      mut_counts[v.uid] = mut_counts.get(v.uid, 0) + 1

  out: list[ir.Stmt] = []
  for st in stmts:
    if isinstance(st, Assign):
      val = st.value
      # Recognize negative-index normalization: select(raw < 0, raw + N, raw)
      if (
        isinstance(val, ir.Prim)
        and val.op == "select"
        and len(val.args) == 3
        and isinstance(val.args[0], ir.Prim)
        and val.args[0].op == "lt"
        and len(val.args[0].args) == 2
        and _is_zero_const_expr(val.args[0].args[1])
      ):
        raw = val.args[0].args[0]
        t_br, f_br = val.args[1], val.args[2]
        if (
          isinstance(t_br, ir.Prim)
          and t_br.op == "add"
          and len(t_br.args) == 2
          and facts.same_expr(t_br.args[0], raw)
          and facts.same_expr(f_br, raw)
        ):
          n_expr = t_br.args[1]
          if _proven_in_range_inner(raw, n_expr, ldefs, bound_dims, range_bounds, facts, nonneg_uids):
            st = Assign(st.var, raw)
            if mut_counts.get(st.var.uid, 0) == 1:
              pin[st.var.uid] = n_expr
            changed = True
          elif _proven_nonneg_inner(raw, ldefs, range_bounds, facts, nonneg_uids, bound_dims):
            st = Assign(st.var, raw)
            changed = True
      if mut_counts.get(st.var.uid, 0) == 1 and is_pure_expr(st.value):
        ldefs[st.var.uid] = st.value
      out.append(st)
      continue
    if isinstance(st, Check) and is_pure_expr(st.cond):

      def _is_proven_bounds_cond(cond_e: Expr) -> bool:
        c = _strip_lossless_int_cast(cond_e)
        if isinstance(c, ir.Prim) and c.op == "or" and len(c.args) == 2:
          return _is_proven_bounds_cond(c.args[0]) or _is_proven_bounds_cond(c.args[1])
        conjs = list(c.args) if (isinstance(c, ir.Prim) and c.op == "and" and len(c.args) == 2) else [c]
        ge_var: Expr | None = None
        lt_pair: tuple[Expr, Expr] | None = None
        for conj in conjs:
          if (
            isinstance(conj, ir.Prim) and conj.op == "ge" and len(conj.args) == 2 and _is_zero_const_expr(conj.args[1])
          ):
            ge_var = conj.args[0]
          elif isinstance(conj, ir.Prim) and conj.op == "lt" and len(conj.args) == 2:
            lt_pair = (conj.args[0], conj.args[1])
          else:
            return False
        if lt_pair is None:
          return False
        lx, n_expr = lt_pair
        if ge_var is not None and not facts.same_expr(ge_var, lx):
          return False
        return (
          isinstance(lx, Var) and lx.uid in pin and facts.same_expr(pin[lx.uid], n_expr)
        ) or _proven_in_range_inner(lx, n_expr, ldefs, bound_dims, range_bounds, facts, nonneg_uids)

      if _is_proven_bounds_cond(st.cond):
        changed = True
        continue
      c = _strip_lossless_int_cast(st.cond)
      if isinstance(c, ir.Prim) and c.op == "and" and len(c.args) == 2:
        ge_var_s: Expr | None = None
        lt_pair_s: tuple[Expr, Expr] | None = None
        for conj in c.args:
          if (
            isinstance(conj, ir.Prim) and conj.op == "ge" and len(conj.args) == 2 and _is_zero_const_expr(conj.args[1])
          ):
            ge_var_s = conj.args[0]
          elif isinstance(conj, ir.Prim) and conj.op == "lt" and len(conj.args) == 2:
            lt_pair_s = (conj.args[0], conj.args[1])
        if ge_var_s is not None and lt_pair_s is not None and facts.same_expr(ge_var_s, lt_pair_s[0]):
          if _proven_nonneg_inner(lt_pair_s[0], ldefs, range_bounds, facts, nonneg_uids, bound_dims):
            st = Check(cmp("lt", lt_pair_s[0], lt_pair_s[1]), st.err, st.args)
            changed = True
      out.append(st)
      continue
    if isinstance(st, If):
      ch_t = _elim_inner_bounds_block(st.then, bound_dims, range_bounds, facts, ldefs, pin, nonneg_uids)
      ch_e = _elim_inner_bounds_block(st.orelse, bound_dims, range_bounds, facts, ldefs, pin, nonneg_uids)
      changed |= ch_t or ch_e
      if not st.then and not st.orelse and is_pure_expr(st.cond):
        changed = True
        continue
      out.append(st)
      continue
    if isinstance(st, ir.ForRange):
      inner_rb = dict(range_bounds)
      if isinstance(st.step, Const) and not isinstance(st.step.value, bool) and st.step.value == 1:
        facts.note_var(st.var)
        inner_rb[st.var.uid] = (st.start, st.stop)
      inner_ch = _elim_inner_bounds_block(st.body, bound_dims, inner_rb, facts, ldefs, pin, nonneg_uids)
      changed |= inner_ch
      out.append(st)
      continue
    if isinstance(st, (IndexMap, IndexScatter)):
      inner_bd = dict(bound_dims)
      inner_rb = dict(range_bounds)
      inner_nn = set(nonneg_uids or ())
      for v, d in zip(st.index, st.shape, strict=True):
        facts.note_var(v)
        inner_bd[v.uid] = d
        inner_rb[v.uid] = (ZERO, d)
        inner_nn.add(v.uid)
      changed |= _elim_inner_bounds_block(st.body, inner_bd, inner_rb, facts, ldefs, pin, inner_nn)
      out.append(st)
      continue
    if isinstance(st, IndexReduce):
      inner_bd = dict(bound_dims)
      inner_rb = dict(range_bounds)
      inner_nn = set(nonneg_uids or ())
      for v, d in zip(st.index, st.shape, strict=True):
        facts.note_var(v)
        inner_bd[v.uid] = d
        inner_rb[v.uid] = (ZERO, d)
        inner_nn.add(v.uid)
      if st.pre:
        changed |= _elim_inner_bounds_block(st.pre, inner_bd, inner_rb, facts, ldefs, pin, inner_nn)
      changed |= _elim_inner_bounds_block(st.body, inner_bd, inner_rb, facts, ldefs, pin, inner_nn)
      out.append(st)
      continue
    if isinstance(st, (IndexFilter, ir.IndexScan)):
      inner_bd = dict(bound_dims)
      inner_rb = dict(range_bounds)
      inner_nn = set(nonneg_uids or ())
      facts.note_var(st.index)
      inner_bd[st.index.uid] = st.n
      inner_rb[st.index.uid] = (ZERO, st.n)
      inner_nn.add(st.index.uid)
      changed |= _elim_inner_bounds_block(st.body, inner_bd, inner_rb, facts, ldefs, pin, inner_nn)
      if isinstance(st, ir.IndexScan) and st.emit:
        changed |= _elim_inner_bounds_block(st.emit, inner_bd, inner_rb, facts, ldefs, pin, inner_nn)
      out.append(st)
      continue
    if isinstance(st, ir.IndexExpand):
      inner_bd = dict(bound_dims)
      inner_rb = dict(range_bounds)
      inner_nn = set(nonneg_uids or ())
      facts.note_var(st.index)
      inner_bd[st.index.uid] = st.n
      inner_rb[st.index.uid] = (ZERO, st.n)
      inner_nn.add(st.index.uid)
      changed |= _elim_inner_bounds_block(st.count_body, inner_bd, inner_rb, facts, ldefs, pin, inner_nn)
      emit_bd = dict(inner_bd)
      emit_rb = dict(inner_rb)
      emit_nn = set(inner_nn)
      facts.note_var(st.emit_index)
      emit_bd[st.emit_index.uid] = st.count
      emit_rb[st.emit_index.uid] = (ZERO, st.count)
      emit_nn.add(st.emit_index.uid)
      changed |= _elim_inner_bounds_block(st.emit_body, emit_bd, emit_rb, facts, ldefs, pin, emit_nn)
      out.append(st)
      continue
    out.append(st)
  if changed:
    stmts[:] = out
  return changed


def hoist_checks_from_for(s: ir.ForRange, facts: IndexFacts) -> tuple[list[ir.Stmt], bool]:
  """Lift loop-invariant and affine loop-bound-implied :class:`Check` statements from the
  leading prefix of a unit-stride :class:`ir.ForRange` before the loop, guarded by
  ``if start < stop``."""
  if not (isinstance(s.step, Const) and not isinstance(s.step.value, bool) and s.step.value == 1):
    return [s], False
  inner_defs = set(defined(s.body)) | {s.var.uid}
  upward_reads = _stmts_upward_reads(s.body)
  def_counts: dict[int, int] = {}
  for st in ir.walk_stmts(s.body):
    for v in ir.stmt_defs(st):
      def_counts[v.uid] = def_counts.get(v.uid, 0) + 1
  has_break = any(isinstance(st, ir.Break) for st in ir.walk_stmts(s.body))
  start_c = (
    int(s.start.value)
    if (isinstance(s.start, Const) and not isinstance(s.start.value, bool) and isinstance(s.start.value, int))
    else None
  )

  def _lift_for_expr(e: Expr, local_defs: dict[int, Expr]) -> Expr | None:
    """Inline fresh loop-local pure defs and verify no loop-mutated var remains.
    Never consults ``facts.defs`` for variables in ``inner_defs`` so loop-carried phis
    whose pre-loop initializers appear in ``facts.defs`` are never falsely treated as invariant."""
    inlined = _inline_pure_expr(e, local_defs) if local_defs else e
    if any(isinstance(x, Var) and x.uid in inner_defs for x in ir.walk_expr(inlined)):
      return None
    return inlined

  stop_ext = _lift_for_expr(s.stop, {})

  def _try_lift_for_check(chk: Check, local_defs: dict[int, Expr], allow_vdep: bool) -> tuple[bool, Check | None]:
    if not (is_pure_expr(chk.cond) and all(is_pure_expr(a) for a in chk.args)):
      return False, None
    # 1. Loop-invariant check
    cond_ext = _lift_for_expr(chk.cond, local_defs)
    args_ext = [_lift_for_expr(a, local_defs) for a in chk.args]
    if cond_ext is not None and all(a is not None for a in args_ext):
      return True, Check(cond_ext, chk.err, tuple(args_ext))  # type: ignore[arg-type]
    if not allow_vdep or start_c is None or start_c < 0 or stop_ext is None:
      return False, None
    # 2. Affine loop-index upper bound: (v + off) < bound with start_c + off >= 0
    c = _strip_lossless_int_cast(_inline_pure_expr(chk.cond, local_defs))
    if not (isinstance(c, ir.Prim) and c.op == "lt" and len(c.args) == 2):
      return False, None
    lhs, rhs = c.args
    # Ensure lhs depends only on s.var + const (no other loop-mutated var).
    if any(isinstance(x, Var) and x.uid in inner_defs and x.uid != s.var.uid for x in ir.walk_expr(lhs)):
      return False, None
    off = _affine_const_val(isub(lhs, s.var), facts)
    if off is None or start_c + off < 0:
      return False, None
    rhs_ext = _lift_for_expr(rhs, local_defs)
    if rhs_ext is None:
      return False, None
    hi_expr = iadd(stop_ext, Const(off, I)) if off != 0 else stop_ext
    if facts.same_expr(hi_expr, rhs_ext):
      return True, None
    first_fail = imax(Const(start_c + off, I), rhs_ext)
    new_args: list[Expr] = []
    for a in chk.args:
      la = _lift_for_expr(a, local_defs)
      if la is not None:
        new_args.append(la)
      elif facts.same_expr(_inline_pure_expr(a, local_defs), lhs):
        new_args.append(first_fail)
      else:
        return False, None
    return True, Check(cmp("le", hi_expr, rhs_ext), chk.err, tuple(new_args))

  def _try_lift_for_stmt(st: ir.Stmt, local_defs: dict[int, Expr], allow_vdep: bool) -> tuple[bool, ir.Stmt | None]:
    if isinstance(st, Check):
      return _try_lift_for_check(st, local_defs, allow_vdep)
    if isinstance(st, If) and not st.orelse and st.then and is_pure_expr(st.cond):
      inv_cond = _lift_for_expr(st.cond, local_defs)
      if inv_cond is None:
        return False, None
      lifted_sub: list[ir.Stmt] = []
      for sub in st.then:
        ok, ns = _try_lift_for_stmt(sub, local_defs, allow_vdep)
        if not ok:
          return False, None
        if ns is not None:
          lifted_sub.append(ns)
      if not lifted_sub:
        return True, None
      if _is_const_true_cmp(inv_cond, facts) and len(lifted_sub) == 1:
        return True, lifted_sub[0]
      return True, If(inv_cond, lifted_sub, [])
    return False, None

  def _scan(allow_vdep: bool) -> tuple[list[ir.Stmt], list[ir.Stmt], bool]:
    local_defs: dict[int, Expr] = {}
    hoisted: list[ir.Stmt] = []
    kept: list[ir.Stmt] = []
    can_hoist = True
    modified = False
    for t in s.body:
      if can_hoist and isinstance(t, (Check, If)):
        ok, new_st = _try_lift_for_stmt(t, local_defs, allow_vdep)
        if ok:
          if new_st is not None:
            hoisted.append(new_st)
          modified = True
          continue
        can_hoist = False
      elif isinstance(t, Assign):
        if is_pure_expr(t.value):
          if def_counts.get(t.var.uid, 0) == 1 and t.var.uid not in upward_reads:
            local_defs[t.var.uid] = t.value
        elif isinstance(t.value, ir.Load) and is_pure_expr(t.value.index):
          # A pure Load before any Store cannot raise or write; checks independent of it may hoist
          pass
        else:
          can_hoist = False
      else:
        can_hoist = False
      kept.append(t)
    return hoisted, kept, modified

  # Only allow loop-index-dependent hoisting when no other Check remains in the loop body
  # (and there is no Break), preserving exact exception ordering across iterations.
  allow_vdep = not has_break
  hoisted, kept, modified = _scan(allow_vdep)
  if modified and allow_vdep and any(isinstance(t, Check) for t in ir.walk_stmts(kept)):
    hoisted, kept, modified = _scan(False)
  if not modified:
    return [s], False
  s.body[:] = kept
  if not hoisted:
    return [s], True
  if _is_const_true_cmp(cmp("lt", s.start, s.stop), facts):
    return [*hoisted, s], True
  return [If(cmp("lt", s.start, s.stop), hoisted, []), s], True


def _const_nonneg_int(e: Expr, ldefs: dict[int, Expr], facts: IndexFacts, depth: int = 6) -> int | None:
  if depth <= 0:
    return None
  e = _strip_lossless_int_cast(e)
  if isinstance(e, Const) and not isinstance(e.value, bool) and isinstance(e.value, int) and 0 <= e.value < (1 << 60):
    return int(e.value)
  if isinstance(e, Var):
    d = ldefs.get(e.uid, facts.defs.get(e.uid))
    if d is not None:
      return _const_nonneg_int(d, ldefs, facts, depth - 1)
  return None


def _is_nonneg_uncond(
  e: Expr, ldefs: dict[int, Expr], facts: IndexFacts, nonneg_uids: set[int], depth: int = 6
) -> bool:
  """Return True only if ``e`` is unconditionally ``>= 0`` at its point of evaluation.

  Never consults ``facts.dim_info(e)`` because ``IndexFacts`` records post-dominating
  or branch-local ``Check`` bounds (e.g. a later ``n >= 0`` check must not erase an
  earlier ``max(n, 0)`` clamp in ``range(n)`` when ``n < 0``).
  """
  if depth <= 0:
    return False
  e = _strip_lossless_int_cast(e)
  if isinstance(e, Const) and not isinstance(e.value, bool) and isinstance(e.value, int):
    return e.value >= 0
  if isinstance(e, Var):
    if e.uid in nonneg_uids:
      return True
    d = ldefs.get(e.uid)
    if d is not None:
      return _is_nonneg_uncond(d, ldefs, facts, nonneg_uids, depth - 1)
    return False
  if isinstance(e, ir.Prim) and e.op == "max" and len(e.args) == 2:
    if _is_zero_const_expr(e.args[0]) or _is_zero_const_expr(e.args[1]):
      return True
    return _is_nonneg_uncond(e.args[0], ldefs, facts, nonneg_uids, depth - 1) or _is_nonneg_uncond(
      e.args[1], ldefs, facts, nonneg_uids, depth - 1
    )
  if isinstance(e, ir.Prim) and e.op in ("add", "mul") and len(e.args) == 2:
    return _is_nonneg_uncond(e.args[0], ldefs, facts, nonneg_uids, depth - 1) and _is_nonneg_uncond(
      e.args[1], ldefs, facts, nonneg_uids, depth - 1
    )
  return False


def _match_min_const(e: Expr, base: Expr, ldefs: dict[int, Expr], facts: IndexFacts, depth: int = 6) -> int | None:
  if depth <= 0:
    return None
  e = _strip_lossless_int_cast(e)
  if isinstance(e, Var):
    d = ldefs.get(e.uid, facts.defs.get(e.uid))
    if d is not None:
      return _match_min_const(d, base, ldefs, facts, depth - 1)
    return None
  if isinstance(e, ir.Prim) and e.op == "min" and len(e.args) == 2:
    a, b = e.args
    if facts.expr_key(a) == facts.expr_key(base):
      return _const_nonneg_int(b, ldefs, facts, depth - 1)
    if facts.expr_key(b) == facts.expr_key(base):
      return _const_nonneg_int(a, ldefs, facts, depth - 1)
  return None


def _extract_clamped_sub(
  e: Expr, ldefs: dict[int, Expr], facts: IndexFacts, nonneg_uids: set[int], depth: int = 8
) -> tuple[Expr, int] | None:
  """Recognize integer slice-length expressions algebraically equal to ``max(N - k, 0)``
  for unconditionally non-negative ``N >= 0`` and constant ``k >= 0``."""
  if depth <= 0:
    return None
  e = _strip_lossless_int_cast(e)
  if isinstance(e, Var):
    d = ldefs.get(e.uid, facts.defs.get(e.uid))
    if d is not None:
      return _extract_clamped_sub(d, ldefs, facts, nonneg_uids, depth - 1)
    return None
  if not (isinstance(e, ir.Prim) and e.op == "max" and len(e.args) == 2):
    return None
  if _is_zero_const_expr(e.args[1]):
    inner = e.args[0]
  elif _is_zero_const_expr(e.args[0]):
    inner = e.args[1]
  else:
    return None
  inner_u = _strip_lossless_int_cast(inner)
  seen: set[int] = set()
  while isinstance(inner_u, Var) and inner_u.uid not in seen:
    seen.add(inner_u.uid)
    d = ldefs.get(inner_u.uid, facts.defs.get(inner_u.uid))
    if d is None:
      break
    inner_u = _strip_lossless_int_cast(d)

  # Case 1: affine form N - k (covers N + -k, (N - a) - b, N, etc.)
  aff = facts.affine(inner_u)
  if len(aff.terms) == 1:
    t0, c0 = aff.terms[0]
    if len(t0) == 1 and t0[0][0] == "v" and c0 == 1:
      nv = facts.vars_by_uid.get(t0[0][1])
      if nv is not None and _is_nonneg_uncond(nv, ldefs, facts, nonneg_uids):
        return nv, 0
  elif len(aff.terms) == 2:
    (t0, c0), (t1, c1) = aff.terms
    nv_uid: int | None = None
    k_val: int | None = None
    if t0 == () and len(t1) == 1 and t1[0][0] == "v" and c1 == 1:
      k_val, nv_uid = -int(c0), t1[0][1]
    elif t1 == () and len(t0) == 1 and t0[0][0] == "v" and c0 == 1:
      k_val, nv_uid = -int(c1), t0[0][1]
    if nv_uid is not None and k_val is not None and 0 <= k_val < (1 << 60):
      nv = facts.vars_by_uid.get(nv_uid)
      if nv is not None and _is_nonneg_uncond(nv, ldefs, facts, nonneg_uids):
        return nv, k_val

  # Case 2: sub(lhs, rhs) where lhs is N or max(N - a, 0) and rhs is const b or min(b, N)
  if isinstance(inner_u, ir.Prim) and inner_u.op == "sub" and len(inner_u.args) == 2:
    lhs, rhs = inner_u.args
    if _is_nonneg_uncond(lhs, ldefs, facts, nonneg_uids):
      k_min = _match_min_const(rhs, lhs, ldefs, facts, depth - 1)
      if k_min is not None:
        return lhs, k_min
    sub_l = _extract_clamped_sub(lhs, ldefs, facts, nonneg_uids, depth - 1)
    if sub_l is not None:
      base, a = sub_l
      b = _const_nonneg_int(rhs, ldefs, facts, depth - 1)
      if b is None:
        b = _match_min_const(rhs, base, ldefs, facts, depth - 1)
      if b is not None and a + b < (1 << 60):
        return base, a + b
  return None


def _is_canonical_clamped_sub(e: Expr, base: Expr, k: int) -> bool:
  if k == 0:
    return isinstance(e, Var) and isinstance(base, Var) and e.uid == base.uid
  if not (isinstance(e, ir.Prim) and e.op == "max" and len(e.args) == 2 and _is_zero_const_expr(e.args[1])):
    return False
  sub = e.args[0]
  if not (isinstance(sub, ir.Prim) and sub.op == "sub" and len(sub.args) == 2):
    return False
  return (
    _ekey(sub.args[0]) == _ekey(base)
    and isinstance(sub.args[1], Const)
    and not isinstance(sub.args[1].value, bool)
    and sub.args[1].value == k
  )


def _match_bmul_dim(e: Expr, ldefs: dict[int, Expr], facts: IndexFacts, depth: int = 4) -> Expr | None:
  """If ``e`` is ``select(dim == 1, 0, 1)``, return ``dim``."""
  if depth <= 0:
    return None
  e = _strip_lossless_int_cast(e)
  if isinstance(e, Var):
    d = ldefs.get(e.uid, facts.defs.get(e.uid))
    if d is not None:
      return _match_bmul_dim(d, ldefs, facts, depth - 1)
    return None
  if not (isinstance(e, ir.Prim) and e.op == "select" and len(e.args) == 3):
    return None
  cond, t_v, f_v = e.args
  if not (
    _is_zero_const_expr(t_v)
    and isinstance(f_v, Const)
    and not isinstance(f_v.value, bool)
    and f_v.value == 1
    and isinstance(cond, ir.Prim)
    and cond.op == "eq"
    and len(cond.args) == 2
  ):
    return None
  a, b = cond.args
  if isinstance(b, Const) and not isinstance(b.value, bool) and b.value == 1:
    return a
  if isinstance(a, Const) and not isinstance(a.value, bool) and a.value == 1:
    return b
  return None


def _inline_by_defs(e: Expr, ldefs: dict[int, Expr], depth: int = 12) -> Expr:
  """Substitute only pure ``Assign`` definitions in ``ldefs`` (never ``Check``-derived equalities)."""
  if depth <= 0:
    return e
  if isinstance(e, Var):
    d = ldefs.get(e.uid)
    return _inline_by_defs(d, ldefs, depth - 1) if d is not None else e
  if isinstance(e, ir.Cast):
    return ir.Cast(_inline_by_defs(e.arg, ldefs, depth - 1), e.type)
  if isinstance(e, ir.Prim):
    return ir.Prim(e.op, tuple(_inline_by_defs(a, ldefs, depth - 1) for a in e.args), e.type)
  return e


def _same_by_defs(a: Expr, b: Expr, ldefs: dict[int, Expr]) -> bool:
  """True iff ``a`` and ``b`` are structurally identical after pure ``Assign`` substitution."""
  return _ekey(_inline_by_defs(a, ldefs)) == _ekey(_inline_by_defs(b, ldefs))


def _is_trivial_broadcast_check(cond: Expr, ldefs: dict[int, Expr]) -> bool:
  """True when ``cond`` is a disjunction containing ``eq(A, B)`` where ``A`` and ``B``
  are algebraically identical by pure ``Assign`` definitions alone (never consulting
  ``Check``-derived equalities, which would circularly delete the ``Check`` itself)."""
  if not isinstance(cond, ir.Prim):
    return False
  if cond.op == "eq" and len(cond.args) == 2:
    return _same_by_defs(cond.args[0], cond.args[1], ldefs)
  if cond.op == "or" and len(cond.args) == 2:
    return _is_trivial_broadcast_check(cond.args[0], ldefs) or _is_trivial_broadcast_check(cond.args[1], ldefs)
  return False


def _strip_unit_bmul_expr(
  e: Expr, bound_dims: dict[int, Expr], ldefs: dict[int, Expr], facts: IndexFacts
) -> tuple[Expr, bool]:
  """Simplify ``idx * select(dim == 1, 0, 1)`` to ``idx`` when ``0 <= idx < dim``."""
  if isinstance(e, ir.Prim):
    ch = False
    new_args: list[Expr] = []
    for a in e.args:
      na, c = _strip_unit_bmul_expr(a, bound_dims, ldefs, facts)
      new_args.append(na)
      ch |= c
    if e.op == "mul" and len(new_args) == 2:
      a, b = new_args
      for idx_cand, bmul_cand in ((a, b), (b, a)):
        if isinstance(idx_cand, Var) and idx_cand.uid in bound_dims:
          bdim = _match_bmul_dim(bmul_cand, ldefs, facts)
          if bdim is not None and _same_by_defs(bdim, bound_dims[idx_cand.uid], ldefs):
            return idx_cand, True
    return (ir.Prim(e.op, tuple(new_args), e.type), True) if ch else (e, False)
  if isinstance(e, ir.Cast):
    na, ch = _strip_unit_bmul_expr(e.arg, bound_dims, ldefs, facts)
    return (ir.Cast(na, e.type), True) if ch else (e, False)
  if isinstance(e, Load):
    ni, ch = _strip_unit_bmul_expr(e.index, bound_dims, ldefs, facts)
    return (Load(e.buf, ni), True) if ch else (e, False)
  if isinstance(e, ir.RtCall):
    ch = False
    new_args = []
    for a in e.args:
      na, c = _strip_unit_bmul_expr(a, bound_dims, ldefs, facts)
      new_args.append(na)
      ch |= c
    return (ir.RtCall(e.name, tuple(new_args), e.type, e.pure), True) if ch else (e, False)
  return e, False


def _strip_unit_bmul_stmts(
  stmts: list[ir.Stmt], bound_dims: dict[int, Expr], ldefs: dict[int, Expr], facts: IndexFacts
) -> bool:
  changed = False
  for st in stmts:
    if isinstance(st, Assign):
      nv, ch = _strip_unit_bmul_expr(st.value, bound_dims, ldefs, facts)
      if ch:
        st.value = nv
        changed = True
    elif isinstance(st, ir.Store):
      ni, ci = _strip_unit_bmul_expr(st.index, bound_dims, ldefs, facts)
      nv, cv = _strip_unit_bmul_expr(st.value, bound_dims, ldefs, facts)
      if ci:
        st.index = ni
        changed = True
      if cv:
        st.value = nv
        changed = True
    elif isinstance(st, Check):
      nc, ch = _strip_unit_bmul_expr(st.cond, bound_dims, ldefs, facts)
      if ch:
        st.cond = nc
        changed = True
    elif isinstance(st, If):
      nc, ch = _strip_unit_bmul_expr(st.cond, bound_dims, ldefs, facts)
      if ch:
        st.cond = nc
        changed = True
      changed |= _strip_unit_bmul_stmts(st.then, bound_dims, ldefs, facts)
      changed |= _strip_unit_bmul_stmts(st.orelse, bound_dims, ldefs, facts)
    elif isinstance(st, ir.ForRange):
      changed |= _strip_unit_bmul_stmts(st.body, bound_dims, ldefs, facts)
    elif isinstance(st, IndexMap):
      ib = dict(bound_dims)
      for v, d in zip(st.index, st.shape, strict=True):
        ib[v.uid] = d
      changed |= _strip_unit_bmul_stmts(st.body, ib, ldefs, facts)
    elif isinstance(st, IndexReduce):
      ib = dict(bound_dims)
      for v, d in zip(st.index, st.shape, strict=True):
        ib[v.uid] = d
      changed |= _strip_unit_bmul_stmts(st.pre, ib, ldefs, facts)
      changed |= _strip_unit_bmul_stmts(st.body, ib, ldefs, facts)
      for f in st.folds:
        nv, cv = _strip_unit_bmul_expr(f.value, ib, ldefs, facts)
        if cv:
          f.value = nv
          changed = True
    elif isinstance(st, IndexScatter):
      ib = dict(bound_dims)
      for v, d in zip(st.index, st.shape, strict=True):
        ib[v.uid] = d
      changed |= _strip_unit_bmul_stmts(st.body, ib, ldefs, facts)
      nt, ct = _strip_unit_bmul_expr(st.target, ib, ldefs, facts)
      if ct:
        st.target = nt
        changed = True
      for u in st.updates:
        nv, cv = _strip_unit_bmul_expr(u.value, ib, ldefs, facts)
        if cv:
          u.value = nv
          changed = True
        if u.target is not None:
          nut, cut = _strip_unit_bmul_expr(u.target, ib, ldefs, facts)
          if cut:
            u.target = nut
            changed = True
  return changed


def _expr_uses_uids_norm(e: Expr, uids: set[int]) -> bool:
  return any(isinstance(x, Var) and x.uid in uids for x in ir.walk_expr(e))


def _extract_floordiv_mul_min(e: Expr, ldefs: dict[int, Expr], facts: IndexFacts, nonneg_uids: set[int]) -> Expr | None:
  """Simplify ``min((N // K) * K, N)`` or ``min(N, (N // K) * K)`` to ``(N // K) * K``
  for unconditionally non-negative ``N >= 0`` and positive constant ``K > 0``."""
  e = _strip_lossless_int_cast(e)
  if not (isinstance(e, ir.Prim) and e.op == "min" and len(e.args) == 2):
    return None
  a, b = e.args
  for mul_cand, n_cand in ((a, b), (b, a)):
    if not _is_nonneg_uncond(n_cand, ldefs, facts, nonneg_uids):
      continue
    mc = _strip_lossless_int_cast(_inline_by_defs(mul_cand, ldefs))
    if isinstance(mc, ir.Prim) and mc.op == "mul" and len(mc.args) == 2:
      m0, m1 = mc.args
      for fd_cand, k_cand in ((m0, m1), (m1, m0)):
        k_val = _const_nonneg_int(k_cand, ldefs, facts)
        if k_val is None or k_val <= 0:
          continue
        fd = _strip_lossless_int_cast(_inline_by_defs(fd_cand, ldefs))
        if (
          isinstance(fd, ir.Prim)
          and fd.op == "floordiv"
          and len(fd.args) == 2
          and _const_nonneg_int(fd.args[1], ldefs, facts) == k_val
          and _same_by_defs(fd.args[0], n_cand, ldefs)
        ):
          return mul_cand
  return None


def canonicalize_slice_lengths_and_broadcasts(
  block: list[ir.Stmt],
  facts: IndexFacts,
  nonneg_uids: set[int],
  fn_def_counts: dict[int, int],
  ldefs: dict[int, Expr] | None = None,
  mut_uids: set[int] | None = None,
) -> tuple[list[ir.Stmt], bool]:
  """Canonicalize non-negative slice length expressions (``max(N - min(k, N), 0)`` and
  ``max(max(N - a, 0) - min(b, N), 0)`` -> ``max(N - (a + b), 0)``, ``min((N // K) * K, N)``
  -> ``(N // K) * K``), drop provably-true same-dimension broadcast checks, fold
  ``select(A == 1, A, A) -> A``, and strip unit broadcast multipliers."""
  changed = False
  cur_defs = {} if ldefs is None else dict(ldefs)
  mut = set() if mut_uids is None else set(mut_uids)
  local = facts.fork()
  out: list[ir.Stmt] = []
  for st in block:
    if isinstance(st, Assign) and not isinstance(st.var.type, ir.BufType) and st.var.type == I:
      clamped = _extract_clamped_sub(st.value, cur_defs, local, nonneg_uids)
      if clamped is not None:
        base, k = clamped
        if not _is_canonical_clamped_sub(st.value, base, k):
          canon: Expr = base if k == 0 else ir.Prim("max", (isub(base, Const(k, I)), ZERO), I)
          st = Assign(st.var, canon)
          changed = True
      elif (fd_min := _extract_floordiv_mul_min(st.value, cur_defs, local, nonneg_uids)) is not None:
        st = Assign(st.var, fd_min)
        changed = True
      elif (
        isinstance(st.value, ir.Prim)
        and st.value.op == "select"
        and len(st.value.args) == 3
        and _same_by_defs(st.value.args[1], st.value.args[2], cur_defs)
        and (
          (cl_sel := _extract_clamped_sub(st.value.args[1], cur_defs, local, nonneg_uids)) is not None and cl_sel[1] > 0
        )
      ):
        st = Assign(st.var, st.value.args[1])
        changed = True
      uid = st.var.uid
      if (
        fn_def_counts.get(uid, 0) == 1
        and uid not in mut
        and is_pure_expr(st.value)
        and not _expr_uses_uids_norm(st.value, mut | {uid})
      ):
        cur_defs[uid] = st.value
        local._mut_defs()[uid] = st.value
        local._clear_poly()
      else:
        # Invalidate any cached definitions depending on a mutated variable.
        kill = {uid}
        for k in [k for k, v in cur_defs.items() if k in kill or _expr_uses_uids_norm(v, kill)]:
          del cur_defs[k]
    elif isinstance(st, Check) and _is_trivial_broadcast_check(st.cond, cur_defs):
      changed = True
      continue

    if isinstance(st, IndexMap):
      bdims = {v.uid: d for v, d in zip(st.index, st.shape, strict=True)}
      changed |= _strip_unit_bmul_stmts(st.body, bdims, cur_defs, local)
    elif isinstance(st, IndexReduce):
      bdims = {v.uid: d for v, d in zip(st.index, st.shape, strict=True)}
      changed |= _strip_unit_bmul_stmts(st.pre, bdims, cur_defs, local)
      changed |= _strip_unit_bmul_stmts(st.body, bdims, cur_defs, local)
      for f in st.folds:
        nv, cv = _strip_unit_bmul_expr(f.value, bdims, cur_defs, local)
        if cv:
          f.value = nv
          changed = True
    elif isinstance(st, IndexScatter):
      bdims = {v.uid: d for v, d in zip(st.index, st.shape, strict=True)}
      changed |= _strip_unit_bmul_stmts(st.body, bdims, cur_defs, local)
      nt, ct = _strip_unit_bmul_expr(st.target, bdims, cur_defs, local)
      if ct:
        st.target = nt
        changed = True
      for u in st.updates:
        nv, cv = _strip_unit_bmul_expr(u.value, bdims, cur_defs, local)
        if cv:
          u.value = nv
          changed = True
        if u.target is not None:
          nut, cut = _strip_unit_bmul_expr(u.target, bdims, cur_defs, local)
          if cut:
            u.target = nut
            changed = True

    if not (isinstance(st, Assign) and (fn_def_counts.get(st.var.uid, 0) != 1 or st.var.uid in mut)):
      local.record_stmt(st)
    sub_blocks = ir.sub_blocks(st)
    if sub_blocks:
      st_defs = {v.uid for sb in sub_blocks for sub in ir.walk_stmts(sb) for v in ir.stmt_defs(sub)}
      st_mut = {u for u in st_defs if fn_def_counts.get(u, 0) > 1}
      if isinstance(st, ir.ForRange):
        st_mut.add(st.var.uid)
      if isinstance(st, (ir.ForRange, ir.While)):
        sub_mut = mut | st_mut
        sub_defs = {k: v for k, v in cur_defs.items() if k not in st_mut and not _expr_uses_uids_norm(v, st_mut)}
        sub_facts = local.fork()
        for k in [k for k, v in sub_facts.defs.items() if k in st_mut or _expr_uses_uids_norm(v, st_mut)]:
          del sub_facts._mut_defs()[k]
        sub_facts._clear_poly()
      else:
        sub_mut = mut
        sub_defs = cur_defs
        sub_facts = local
      for sb in sub_blocks:
        sb[:], sc = canonicalize_slice_lengths_and_broadcasts(
          sb, sub_facts, nonneg_uids, fn_def_counts, sub_defs, sub_mut
        )
        changed |= sc
      if st_mut:
        for k in [k for k, v in cur_defs.items() if k in st_mut or _expr_uses_uids_norm(v, st_mut)]:
          del cur_defs[k]
    out.append(st)
  return out, changed


def normalize_block(
  block: list[ir.Stmt],
  facts: IndexFacts,
  binfo: BufferInfo | None = None,
  nonneg_uids: set[int] | None = None,
  proven_pos: tuple[Expr, ...] = (),
  mut_uids: set[int] | None = None,
) -> tuple[list[ir.Stmt], bool]:
  """Recursively normalize every operator in ``block``."""
  changed = False
  block, reused = reuse_extrema_values(block, binfo)
  changed |= reused
  zero_alloc_uids = {s.var.uid for s in block if isinstance(s, ir.Alloc) and s.zero}
  local = facts.fork()
  pos_exprs: list[Expr] = list(proven_pos)

  def _is_dom_pos(e: Expr) -> bool:
    c = _affine_const_val(e, local)
    if c is not None:
      return c > 0
    return any(local.same_expr(e, pe) for pe in pos_exprs)

  def _can_track_pos(e: Expr) -> bool:
    if mut_uids is None or not is_pure_expr(e):
      return False
    return not _expr_uses_uids_norm(e, mut_uids)

  out: list[ir.Stmt] = []
  for s in block:
    local.record_stmt(s)
    if isinstance(s, Check):
      px = _extract_pos_expr(s.cond)
      if px is not None and _can_track_pos(px):
        if _is_dom_pos(px):
          changed = True
          continue
        pos_exprs.append(px)
      out.append(s)
      continue
    if isinstance(s, If):
      px = _extract_pos_expr(s.cond)
      then_pos = (
        (*pos_exprs, px) if (px is not None and _can_track_pos(px) and not _is_dom_pos(px)) else tuple(pos_exprs)
      )
      s.then[:], ch_t = normalize_block(s.then, local, binfo, nonneg_uids, then_pos, mut_uids)
      s.orelse[:], ch_e = normalize_block(s.orelse, local, binfo, nonneg_uids, tuple(pos_exprs), mut_uids)
      changed |= ch_t or ch_e
      out.append(s)
      continue
    sub_pos = list(pos_exprs)
    if isinstance(s, (IndexMap, IndexReduce, IndexScatter)):
      for d in s.shape:
        if _can_track_pos(d) and not any(local.same_expr(d, pe) for pe in sub_pos):
          sub_pos.append(d)
    sub_pos_t = tuple(sub_pos)
    for b in ir.sub_blocks(s):
      b[:], inner = normalize_block(b, local, binfo, nonneg_uids, sub_pos_t, mut_uids)
      changed |= inner
    if isinstance(s, ir.ForRange):
      hoisted_f, hf = hoist_checks_from_for(s, local)
      if hf:
        out.extend(hoisted_f)
        changed = True
        continue
    if isinstance(s, IndexScatter):
      promoted = promote_bijective_scatter(s, local, binfo, zero_alloc_uids)
      if promoted is not None:
        s = promoted
        changed = True
    if isinstance(s, ir.IndexExpand):
      local.note_var(s.index)
      ebdims = {s.index.uid: s.n}
      erbounds = {s.index.uid: (ZERO, s.n)}
      enn = set(nonneg_uids or ()) | {s.index.uid}
      if _elim_inner_bounds_block(s.count_body, ebdims, erbounds, local, nonneg_uids=enn):
        changed = True
      local.note_var(s.emit_index)
      ebdims_e = {**ebdims, s.emit_index.uid: s.count}
      erbounds_e = {**erbounds, s.emit_index.uid: (ZERO, s.count)}
      enn_e = enn | {s.emit_index.uid}
      if _elim_inner_bounds_block(s.emit_body, ebdims_e, erbounds_e, local, nonneg_uids=enn_e):
        changed = True
    if isinstance(s, IndexMap):
      s.body[:], ic = _if_convert_scalar_block(s.body, set())
      changed |= ic
      bdims = {v.uid: d for v, d in zip(s.index, s.shape, strict=True)}
      rbounds = {v.uid: (ZERO, d) for v, d in zip(s.index, s.shape, strict=True)}
      mnn = set(nonneg_uids or ()) | {v.uid for v in s.index}
      if _elim_inner_bounds_block(s.body, bdims, rbounds, local, nonneg_uids=mnn):
        changed = True
      if simplify_euclidean_divmod_map(s, local):
        changed = True
      squeezed = squeeze_unit_map(s)
      if squeezed is not None:
        s = squeezed
        changed = True
      unswitched = unswitch_invariant_if_map(s)
      if unswitched is not None:
        out.extend(unswitched)
        changed = True
        continue
      split_out = split_invariant_map(s)
      if split_out is not None:
        for t in split_out:
          if isinstance(t, (IndexMap, IndexReduce, IndexFilter)):
            hoisted, h = hoist_checks_from_op(t, local)
            out.extend(hoisted)
            changed |= h
          else:
            out.append(t)
        changed = True
        continue
    if isinstance(s, (IndexFilter, ir.IndexScan)):
      local.note_var(s.index)
      sbdims = {s.index.uid: s.n}
      srbounds = {s.index.uid: (ZERO, s.n)}
      snn = set(nonneg_uids or ()) | {s.index.uid}
      if _elim_inner_bounds_block(s.body, sbdims, srbounds, local, nonneg_uids=snn):
        changed = True
      if isinstance(s, ir.IndexScan) and s.emit:
        if _elim_inner_bounds_block(s.emit, sbdims, srbounds, local, nonneg_uids=snn):
          changed = True
    if isinstance(s, IndexScatter):
      sc_bdims = {v.uid: d for v, d in zip(s.index, s.shape, strict=True)}
      sc_rbounds = {v.uid: (ZERO, d) for v, d in zip(s.index, s.shape, strict=True)}
      sc_nn = set(nonneg_uids or ()) | {v.uid for v in s.index}
      for v in s.index:
        local.note_var(v)
      if _elim_inner_bounds_block(s.body, sc_bdims, sc_rbounds, local, nonneg_uids=sc_nn):
        changed = True
    if isinstance(s, IndexReduce):
      rbdims = {v.uid: d for v, d in zip(s.index, s.shape, strict=True)}
      rrbounds = {v.uid: (ZERO, d) for v, d in zip(s.index, s.shape, strict=True)}
      rnn = set(nonneg_uids or ()) | {v.uid for v in s.index}
      for v in s.index:
        local.note_var(v)
      if s.pre and _elim_inner_bounds_block(s.pre, rbdims, rrbounds, local, nonneg_uids=rnn):
        changed = True
      if _elim_inner_bounds_block(s.body, rbdims, rrbounds, local, nonneg_uids=rnn):
        changed = True
      squeezed_r = squeeze_unit_reduce(s)
      if squeezed_r is not None:
        s = squeezed_r
        changed = True
      if unroll_small_nested_reduce(s, local):
        changed = True
    if isinstance(s, (IndexMap, IndexReduce, IndexFilter, IndexScatter)):
      hoisted, h = hoist_checks_from_op(s, local)
      if isinstance(s, IndexMap):
        _dce_local_pure_assigns(s.body)
        if not s.scope.owned and all(isinstance(b, ir.ReleaseScope) and b.scope is s.scope for b in s.body):
          hoisted = [st for st in hoisted if st is not s]
          changed = True
      out.extend(hoisted)
      changed |= h
      continue
    out.append(s)
  return out, changed


def hoist_invariant_checks(fn: ir.Function) -> None:
  """Lift loop-invariant ``Check`` statements out of operator bodies across ``fn``."""
  facts = IndexFacts.from_function(fn)

  def walk(block: list[ir.Stmt], f: IndexFacts) -> list[ir.Stmt]:
    loc = f.fork()
    res: list[ir.Stmt] = []
    for s in block:
      loc.record_stmt(s)
      for b in ir.sub_blocks(s):
        b[:] = walk(b, loc)
      if isinstance(s, (IndexMap, IndexReduce, IndexFilter)):
        hoisted, _ = hoist_checks_from_op(s, loc)
        res.extend(hoisted)
      else:
        res.append(s)
    return res

  fn.body[:] = walk(fn.body, facts)


def _subst_fold_in_place(f: ir.Fold, repl: dict[int, Expr]) -> None:
  f.value = subst_expr(f.value, repl)
  if f.init is not None:
    f.init = subst_expr(f.init, repl)
  if f.combined is not None:
    f.combined = subst_expr(f.combined, repl)
  _subst_buf_vars_in_stmts(f.combine, repl)
  for c in f.carries:
    c.value = subst_expr(c.value, repl)
    if c.init is not None:
      c.init = subst_expr(c.init, repl)
    if c.combined is not None:
      c.combined = subst_expr(c.combined, repl)


def _subst_buf_vars_in_stmts(stmts: list[ir.Stmt], repl: dict[int, Expr]) -> None:
  """Rewrite read-only references to eliminated buffer ``Var``s in ``stmts`` in place."""
  sx = subst_expr
  for s in stmts:
    if isinstance(s, Assign):
      s.value = sx(s.value, repl)
    elif isinstance(s, ir.Store):
      s.buf = sx(s.buf, repl)  # type: ignore[assignment]
      s.index = sx(s.index, repl)
      s.value = sx(s.value, repl)
      if s.atomic_fold is not None:
        _subst_fold_in_place(s.atomic_fold, repl)
    elif isinstance(s, If):
      s.cond = sx(s.cond, repl)
      _subst_buf_vars_in_stmts(s.then, repl)
      _subst_buf_vars_in_stmts(s.orelse, repl)
    elif isinstance(s, ir.ForRange):
      s.start = sx(s.start, repl)
      s.stop = sx(s.stop, repl)
      s.step = sx(s.step, repl)
      if s.reduction is not None:
        op, accs = s.reduction
        if isinstance(accs, (list, tuple)):
          s.reduction = (op, [sx(a, repl) for a in accs])
        else:
          s.reduction = (op, sx(accs, repl))
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, ir.While):
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, ir.Alloc):
      s.count = sx(s.count, repl)
    elif isinstance(s, ir.Incref):
      s.buf = sx(s.buf, repl)
    elif isinstance(s, ir.Release):
      s.var = sx(s.var, repl)  # type: ignore[assignment]
    elif isinstance(s, Check):
      s.cond = sx(s.cond, repl)
      s.args = tuple(sx(a, repl) for a in s.args)
    elif isinstance(s, ir.CallSub):
      s.args = tuple(sx(a, repl) for a in s.args)
    elif isinstance(s, ir.ParLoop):
      s.total = sx(s.total, repl)
      s.nchunks = sx(s.nchunks, repl)
      if s.work is not None:
        s.work = sx(s.work, repl)
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, IndexMap):
      s.shape = tuple(sx(d, repl) for d in s.shape)
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, ir.IndexTile):
      s.shape = tuple(sx(d, repl) for d in s.shape)
      s.tile_shape = tuple(None if d is None else sx(d, repl) for d in s.tile_shape)
      for st in s.stages:
        st.shape = tuple(sx(d, repl) for d in st.shape)
        st.value = sx(st.value, repl)
        _subst_buf_vars_in_stmts(st.body, repl)
      if s.monoidal_tile is not None:
        mp = s.monoidal_tile
        mp.batch_shape = tuple(sx(d, repl) for d in mp.batch_shape)
        mp.m_dim = sx(mp.m_dim, repl)
        mp.n_dim = sx(mp.n_dim, repl)
        mp.k_dim = sx(mp.k_dim, repl)
        if mp.d_dim is not None:
          mp.d_dim = sx(mp.d_dim, repl)
        for st in mp.stages.values():
          st.shape = tuple(sx(d, repl) for d in st.shape)
          st.value = sx(st.value, repl)
          _subst_buf_vars_in_stmts(st.body, repl)
        if mp.score_scale is not None:
          mp.score_scale = sx(mp.score_scale, repl)
        if mp.mask_cond is not None:
          mp.mask_cond = sx(mp.mask_cond, repl)
        if mp.mask_buf is not None:
          mp.mask_buf = sx(mp.mask_buf, repl)  # type: ignore[assignment]
        if mp.mask_index is not None:
          mp.mask_index = sx(mp.mask_index, repl)
        if mp.mask_fill is not None:
          mp.mask_fill = sx(mp.mask_fill, repl)
        if mp.tile_false_guard is not None:
          mp.tile_false_guard = sx(mp.tile_false_guard, repl)
        if mp.tile_true_guard is not None:
          mp.tile_true_guard = sx(mp.tile_true_guard, repl)
        mp.out_bufs = {k: sx(v, repl) for k, v in mp.out_bufs.items()}  # type: ignore[misc]
        mp.aux_exprs = {k: sx(v, repl) for k, v in mp.aux_exprs.items()}
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, IndexReduce):
      s.shape = tuple(sx(d, repl) for d in s.shape)
      if s.where is not None:
        s.where = sx(s.where, repl)
      _subst_buf_vars_in_stmts(s.pre, repl)
      _subst_buf_vars_in_stmts(s.body, repl)
      for f in s.folds:
        _subst_fold_in_place(f, repl)
    elif isinstance(s, ir.IndexScan):
      s.n = sx(s.n, repl)
      _subst_buf_vars_in_stmts(s.body, repl)
      _subst_fold_in_place(s.fold, repl)
      _subst_buf_vars_in_stmts(s.emit, repl)
    elif isinstance(s, ir.IndexWavefront):
      s.shape = tuple(sx(d, repl) for d in s.shape)
      s.boundaries = tuple(tuple(sx(e, repl) for e in fields) for fields in s.boundaries)
      s.initial = tuple(sx(e, repl) for e in s.initial)
      s.next_vals = tuple(sx(e, repl) for e in s.next_vals)
      if s.band is not None:
        s.band = sx(s.band, repl)
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, IndexFilter):
      s.n = sx(s.n, repl)
      s.keep = sx(s.keep, repl)
      _subst_buf_vars_in_stmts(s.body, repl)
    elif isinstance(s, ir.IndexExpand):
      s.n = sx(s.n, repl)
      s.count = sx(s.count, repl)
      s.values = [(buf, sx(val, repl)) for buf, val in s.values]
      _subst_buf_vars_in_stmts(s.count_body, repl)
      _subst_buf_vars_in_stmts(s.emit_body, repl)
    elif isinstance(s, IndexScatter):
      s.shape = tuple(sx(d, repl) for d in s.shape)
      s.dest_size = sx(s.dest_size, repl)
      s.target = sx(s.target, repl)
      if s.where is not None:
        s.where = sx(s.where, repl)
      for u in s.updates:
        u.buf = sx(u.buf, repl)  # type: ignore[assignment]
        u.value = sx(u.value, repl)
        if u.target is not None:
          u.target = sx(u.target, repl)
        if u.fold is not None:
          _subst_fold_in_place(u.fold, repl)
      _subst_buf_vars_in_stmts(s.body, repl)


def _match_identity_copy_map(s: IndexMap, facts: IndexFacts) -> tuple[Var, Var, Expr] | None:
  """If ``s`` is a pure flat 1:1 copy ``dst[idx] = src[idx]``, return ``(dst, src, dst_idx)``."""
  if s.scope.owned:
    return None
  local_defs: dict[int, Expr] = {}
  store_op: ir.Store | None = None
  for b in s.body:
    if isinstance(b, (ir.Comment, ir.ReleaseScope)):
      continue
    if isinstance(b, Assign):
      if isinstance(b.var.type, ir.BufType) or b.var.uid in local_defs or not is_pure_expr(b.value):
        return None
      local_defs[b.var.uid] = b.value
    elif isinstance(b, ir.Store):
      if store_op is not None or b.atomic is not None or b.atomic_fold is not None:
        return None
      store_op = b
    else:
      return None
  if store_op is None:
    return None
  dst = store_op.buf
  val: Expr = store_op.value
  seen: set[int] = set()
  while isinstance(val, Var) and val.uid in local_defs and val.uid not in seen:
    seen.add(val.uid)
    val = local_defs[val.uid]
  if not isinstance(val, Load) or not isinstance(val.buf, Var):
    return None
  src = val.buf
  if src.uid == dst.uid or src.type != dst.type:
    return None
  dst_idx = _inline_pure_expr(store_op.index, local_defs)
  src_idx = _inline_pure_expr(val.index, local_defs)
  if not facts.same_expr(dst_idx, src_idx):
    return None
  return dst, src, dst_idx


def _stmt_buf_summary(s: ir.Stmt, subfns: tuple[ir.Function, ...]) -> tuple[set[int], set[int], set[int]]:
  """Return ``(refs, writes, impure_bufs)`` for a single top-level statement."""
  reads, writes = buffer_accesses([s])
  if isinstance(s, ir.CallSub):
    summary = getattr(subfns[s.sub_idx], "_outline_summary", None) if 0 <= s.sub_idx < len(subfns) else None
    if summary is not None:
      writes = {v.uid for v in s.outs if isinstance(v.type, ir.BufType)}
      for arg_i, a in enumerate(s.args):
        if arg_i in summary.written_param_indices and isinstance(a, Var) and isinstance(a.type, ir.BufType):
          writes.add(a.uid)
  refs = reads | writes
  impure_bufs: set[int] = set()
  for sub in ir.walk_stmts([s]):
    if isinstance(sub, ir.Alloc):
      refs.add(sub.var.uid)
    elif isinstance(sub, ir.Release):
      refs.add(sub.var.uid)
    elif isinstance(sub, ir.Incref) and isinstance(sub.buf, Var):
      refs.add(sub.buf.uid)
    for e in ir.stmt_exprs(sub):
      for x in ir.walk_expr(e):
        if isinstance(x, Var) and isinstance(x.type, ir.BufType):
          refs.add(x.uid)
        elif isinstance(x, ir.RtCall) and not x.pure:
          for a in x.args:
            for y in ir.walk_expr(a):
              if isinstance(y, Var) and isinstance(y.type, ir.BufType):
                impure_bufs.add(y.uid)
                writes.add(y.uid)
                refs.add(y.uid)
  return refs, writes, impure_bufs


def elide_identity_copies(fn: ir.Function, facts: IndexFacts, binfo: BufferInfo) -> bool:
  """Eliminate read-only flat 1:1 identity-copy ``IndexMap``s (``dst[idx] = src[idx]``).

  When ``dst`` is a non-escaping, single-write local ``Alloc`` that is never mutated
  after the copy, and neither ``src`` nor any buffer that may alias ``src`` is written
  between the copy and ``dst``'s last use, all reads of ``dst`` are redirected to ``src``
  and the copy plus ``Alloc(dst)`` are removed.  Escaping copies (e.g. returned
  ``.copy()`` arrays) are strictly preserved because they appear in ``binfo.escapes``.
  """
  body = fn.body
  if not body:
    return False
  subfns = tuple(getattr(fn, "subfunctions", ()) or ())
  top_allocs: dict[int, tuple[int, ir.Alloc]] = {}
  alias_assigned: set[int] = set()
  buf_defs: dict[int, list[int]] = {}
  rel_pos: dict[int, list[int]] = {}
  stmt_refs: list[set[int]] = []
  stmt_writes: list[set[int]] = []
  impure_all: set[int] = set()

  def _note_nested(sub: ir.Stmt, pos: int) -> None:
    if isinstance(sub, ir.Alloc):
      buf_defs.setdefault(sub.var.uid, []).append(-1)
    elif isinstance(sub, Assign) and isinstance(sub.var.type, ir.BufType):
      alias_assigned.add(sub.var.uid)
      buf_defs.setdefault(sub.var.uid, []).append(-1)
      if isinstance(sub.value, Var):
        alias_assigned.add(sub.value.uid)
    elif isinstance(sub, ir.Release):
      rel_pos.setdefault(sub.var.uid, []).append(-1)
    elif isinstance(sub, ir.CallSub):
      for v in sub.outs:
        if isinstance(v.type, ir.BufType):
          buf_defs.setdefault(v.uid, []).append(-1)
    elif isinstance(sub, ir.IndexExpand):
      buf_defs.setdefault(sub.offsets.uid, []).append(-1)
      for buf, _ in sub.values:
        buf_defs.setdefault(buf.uid, []).append(-1)
    elif isinstance(sub, IndexFilter):
      buf_defs.setdefault(sub.out.uid, []).append(-1)

  for idx, st in enumerate(body):
    if isinstance(st, ir.Alloc):
      if st.var.uid in top_allocs:
        top_allocs.pop(st.var.uid, None)
        buf_defs.setdefault(st.var.uid, []).append(-1)
      else:
        top_allocs[st.var.uid] = (idx, st)
        buf_defs.setdefault(st.var.uid, []).append(idx)
    elif isinstance(st, Assign) and isinstance(st.var.type, ir.BufType):
      alias_assigned.add(st.var.uid)
      buf_defs.setdefault(st.var.uid, []).append(idx)
      if isinstance(st.value, Var):
        alias_assigned.add(st.value.uid)
    elif isinstance(st, ir.Release):
      rel_pos.setdefault(st.var.uid, []).append(idx)
    elif isinstance(st, ir.CallSub):
      for v in st.outs:
        if isinstance(v.type, ir.BufType):
          buf_defs.setdefault(v.uid, []).append(idx)
    elif isinstance(st, ir.IndexExpand):
      buf_defs.setdefault(st.offsets.uid, []).append(idx)
      for buf, _ in st.values:
        buf_defs.setdefault(buf.uid, []).append(idx)
    elif isinstance(st, IndexFilter):
      buf_defs.setdefault(st.out.uid, []).append(idx)
    for b in ir.sub_blocks(st):
      for sub in ir.walk_stmts(b):
        _note_nested(sub, idx)
    refs, writes, imp = _stmt_buf_summary(st, subfns)
    stmt_refs.append(refs)
    stmt_writes.append(writes)
    impure_all.update(imp)

  res_bufs: set[int] = set()
  for r in fn.results:
    if isinstance(r, Expr):
      for x in ir.walk_expr(r):
        if isinstance(x, Var) and isinstance(x.type, ir.BufType):
          res_bufs.add(x.uid)
    else:
      for name in getattr(type(r), "__dataclass_fields__", ()):
        val = getattr(r, name)
        if isinstance(val, Expr):
          for x in ir.walk_expr(val):
            if isinstance(x, Var) and isinstance(x.type, ir.BufType):
              res_bufs.add(x.uid)

  repl: dict[int, Var] = {}
  drop_copy_indices: set[int] = set()
  used_srcs: set[int] = set()
  relocate_releases: dict[int, int] = {}  # release stmt idx -> insert_after stmt idx

  for i, st in enumerate(body):
    if not isinstance(st, IndexMap):
      continue
    matched = _match_identity_copy_map(st, facts)
    if matched is None:
      continue
    dst, src, dst_idx = matched
    if (
      dst.uid in repl
      or dst.uid in used_srcs
      or src.uid in repl
      or dst.uid not in top_allocs
      or dst.uid not in binfo.local_allocs
      or dst.uid in binfo.escapes
      or dst.uid in res_bufs
      or dst.uid in alias_assigned
      or dst.uid in impure_all
      or binfo.store_counts.get(dst.uid, 0) != 1
      or binfo.may_alias({dst.uid}, {src.uid})
    ):
      continue
    alloc_idx, alloc_stmt = top_allocs[dst.uid]
    if alloc_idx >= i:
      continue
    if alloc_stmt.zero:
      if not (
        facts.same_expr(dst_idx, _row_major_index(st.index, st.shape))
        and facts.same_expr(iprod(st.shape), alloc_stmt.count)
      ):
        continue
    # dst must not be referenced before the copy (except its Alloc) and must not be written elsewhere
    if any(dst.uid in stmt_refs[j] for j in range(i) if j != alloc_idx):
      continue
    if any(dst.uid in stmt_writes[j] for j in range(len(body)) if j != i):
      continue
    # Find last non-Release use of dst after the copy
    last_use_idx: int | None = None
    for j in range(i + 1, len(body)):
      if isinstance(body[j], ir.Release) and body[j].var.uid == dst.uid:  # type: ignore[union-attr]
        continue
      if dst.uid in stmt_refs[j]:
        last_use_idx = j
    if last_use_idx is None:
      continue
    # src must not be redefined or mutated (directly or via alias) in (i, last_use_idx]
    src_defs = buf_defs.get(src.uid, ())
    if -1 in src_defs or any(i < d <= last_use_idx for d in src_defs):
      continue
    if any(binfo.may_alias(stmt_writes[j], {src.uid}) for j in range(i + 1, last_use_idx + 1)):
      continue
    # Check Release lifetime of src (and all its possible root allocations, if any)
    src_rels = list(rel_pos.get(src.uid, ()))
    for src_root in binfo.roots_of(src.uid):
      if src_root != src.uid:
        src_rels.extend(rel_pos.get(src_root, ()))
    if any(r < 0 or r <= i for r in src_rels):
      continue
    for r in src_rels:
      if r <= last_use_idx:
        prev_target = relocate_releases.get(r, -1)
        if last_use_idx > prev_target:
          relocate_releases[r] = last_use_idx

    repl[dst.uid] = src
    drop_copy_indices.add(i)
    used_srcs.add(src.uid)

  if not repl:
    return False

  # Rebuild fn.body: drop copy maps, relocate early top-level Release(src) after last_use_idx
  inserts_after: dict[int, list[ir.Stmt]] = {}
  for r_idx, after_idx in relocate_releases.items():
    inserts_after.setdefault(after_idx, []).append(body[r_idx])
  new_body: list[ir.Stmt] = []
  for idx, st in enumerate(body):
    if idx in drop_copy_indices or idx in relocate_releases:
      continue
    new_body.append(st)
    if idx in inserts_after:
      new_body.extend(inserts_after[idx])
  fn.body[:] = new_body
  drop_buffers(fn, set(repl), drop_allocs=True)
  _subst_buf_vars_in_stmts(fn.body, repl)  # type: ignore[arg-type]
  return True


def normalize(fn: ir.Function, options, ctx=None) -> None:
  """Pre-fusion canonicalization: eliminate loop-invariant phi cycles, canonicalize slice
  lengths and broadcasts, hoist invariant checks, squeeze unit map axes, elide read-only
  identity copies, and split reductions out of invariant map axes."""
  if not options.fusion:
    return
  nonneg_uids = {d.uid for p in fn.params if not isinstance(p, Var) for d in p.shape}
  for _ in range(3):
    phi_elided = elide_invariant_loop_phis(fn)
    if phi_elided and ctx is not None:
      ctx.notify_block_changed()
    facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    fn_def_counts: dict[int, int] = {}
    for p in fn.params:
      if isinstance(p, Var):
        fn_def_counts[p.uid] = 1
      else:
        fn_def_counts[p.buf.uid] = 1
        fn_def_counts[p.offset.uid] = 1
        for d in p.shape:
          fn_def_counts[d.uid] = 1
        if p.strides:
          for st_v in p.strides:
            fn_def_counts[st_v.uid] = 1
    for st_w in ir.walk_stmts(fn.body):
      for v_w in ir.stmt_defs(st_w):
        fn_def_counts[v_w.uid] = fn_def_counts.get(v_w.uid, 0) + 1
    safe_nonneg = {u for u in nonneg_uids if fn_def_counts.get(u, 0) == 1}
    mut_uids = {u for u, c in fn_def_counts.items() if c > 1}
    for st_w in ir.walk_stmts(fn.body):
      if isinstance(st_w, ir.ForRange):
        mut_uids.add(st_w.var.uid)
    fn.body[:], canon_ch = canonicalize_slice_lengths_and_broadcasts(fn.body, facts, safe_nonneg, fn_def_counts)
    if canon_ch:
      if ctx is not None:
        ctx.notify_block_changed()
      facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
    binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    elided = elide_identity_copies(fn, facts, binfo)
    if elided:
      if ctx is not None:
        ctx.notify_block_changed()
      facts = ctx.fork_index_facts() if ctx is not None else IndexFacts.from_function(fn)
      binfo = ctx.buffer_info if ctx is not None else BufferInfo.analyze(fn)
    fn.body[:], changed = normalize_block(fn.body, facts, binfo, safe_nonneg, mut_uids=mut_uids)
    if changed and ctx is not None:
      ctx.notify_block_changed()
    if not (phi_elided or canon_ch or elided or changed):
      break


def elim_dominating_pos_checks(fn: ir.Function) -> bool:
  """Eliminate post-lowering ``Check(x > 0)`` / ``Check(x >= 1)`` statements (such as
  unseeded reduction non-empty checks emitted during lowering) that are strictly
  dominated by an earlier ``Check(x > 0)`` or ``If(x > 0)`` guard."""
  if not any(isinstance(st, Check) for st in ir.walk_stmts(fn.body)):
    return False
  facts = IndexFacts.from_function(fn)
  def_counts: dict[int, int] = {}
  for p in fn.params:
    if isinstance(p, Var):
      def_counts[p.uid] = 1
    else:
      def_counts[p.buf.uid] = 1
      def_counts[p.offset.uid] = 1
      for d in p.shape:
        def_counts[d.uid] = 1
      if p.strides:
        for st_v in p.strides:
          def_counts[st_v.uid] = 1
  mut_uids: set[int] = set()
  for st in ir.walk_stmts(fn.body):
    for v in ir.stmt_defs(st):
      def_counts[v.uid] = def_counts.get(v.uid, 0) + 1
    if isinstance(st, ir.ForRange):
      mut_uids.add(st.var.uid)
  mut_uids.update(u for u, c in def_counts.items() if c > 1)
  changed = False

  def _walk(block: list[ir.Stmt], local: IndexFacts, pos_exprs: list[Expr]) -> list[ir.Stmt]:
    nonlocal changed
    loc = local.fork()
    cur_pos = list(pos_exprs)

    def _can_track(e: Expr) -> bool:
      return is_pure_expr(e) and not _expr_uses_uids_norm(e, mut_uids)

    def _is_dom_pos(e: Expr, depth: int = 4) -> bool:
      c = _affine_const_val(e, loc)
      if c is not None:
        return c > 0
      if any(loc.same_expr(e, pe) for pe in cur_pos):
        return True
      if depth > 0:
        r = _strip_lossless_int_cast(loc.resolve(e))
        if isinstance(r, ir.Prim) and r.op == "mul" and len(r.args) == 2:
          return _is_dom_pos(r.args[0], depth - 1) and _is_dom_pos(r.args[1], depth - 1)
      return False

    out: list[ir.Stmt] = []
    for st in block:
      loc.record_stmt(st)
      if isinstance(st, Check):
        px = _extract_pos_expr(st.cond)
        if px is not None and _can_track(px):
          if _is_dom_pos(px):
            changed = True
            continue
          cur_pos.append(px)
        out.append(st)
        continue
      if isinstance(st, If):
        px = _extract_pos_expr(st.cond)
        then_pos = [*cur_pos, px] if (px is not None and _can_track(px) and not _is_dom_pos(px)) else cur_pos
        st.then[:] = _walk(st.then, loc, then_pos)
        st.orelse[:] = _walk(st.orelse, loc, cur_pos)
        out.append(st)
        continue
      for sb in ir.sub_blocks(st):
        sb[:] = _walk(sb, loc, cur_pos)
      out.append(st)
    return out

  fn.body[:] = _walk(fn.body, facts, [])
  return changed


__all__ = [
  "elide_identity_copies",
  "elim_dominating_pos_checks",
  "hoist_checks_from_op",
  "hoist_invariant_checks",
  "normalize",
  "normalize_block",
  "promote_bijective_scatter",
  "split_invariant_map",
  "squeeze_unit_map",
]
