"""Algebraic rewrites powered by :mod:`parakeet.transforms.algebraic_graph`.

Applies cross-statement algebraic identities directly on Parakeet's ``Index*``
operator IR before loop lowering:

* **Contraction-marginal pushdown:** ``Y = A @ B; Y.sum(axis=0)`` -> ``A.sum(axis=0) @ B``,
  ``Y.sum(axis=1)`` -> ``A @ B.sum(axis=1)``, and ``Y.sum()`` -> ``A.sum(0) @ B.sum(1)``
  (reducing :math:`O(MNK)` to :math:`O(MK + NK)` across statement and helper boundaries).
* **Contraction-scan pushdown:** ``Y = A @ B; np.cumsum(Y, axis=0)`` ->
  ``np.cumsum(A, axis=0) @ B`` (and symmetrically for ``axis=1``).
* **Terminal scan elimination:** ``s = scan(⊕, x); s[-1]`` -> ``reduce(⊕, x)``
  (eliminates the :math:`O(N)` scan output buffer and turns a 2-pass scan into a
  single-pass reduction).
* **Equal total-reduction deduplication:** ``a = X.sum(0); b = X.sum(1); a.sum(), b.sum()``
  reuses the first total scalar instead of reducing twice.
* **Single-pass dual-marginal fusion:** ``a = f(i, j).sum(0); b = f(i, j).sum(1)``
  fuses both reductions into one cache-friendly row-major strip-tiled pass that
  evaluates ``f(i, j)`` once per element instead of twice.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..ndtypes import BufType, ScalarType
from ..syntax import ir, ops
from ..syntax.clone import subst_expr
from ..syntax.ops import ONE, ZERO, I, cmp, iadd, idiv, imin, imul, isub
from .analysis import IndexFacts, is_pure_expr
from .lowering import row_major_index

DUAL_MARGINAL_STRIP = 64


def _resolve(e: ir.Expr, defs: dict[int, ir.Expr]) -> ir.Expr:
  seen: set[int] = set()
  while isinstance(e, ir.Var) and e.uid in defs and e.uid not in seen:
    seen.add(e.uid)
    e = defs[e.uid]
  return e


def _inline_local(e: ir.Expr, defs: dict[int, ir.Expr], seen: frozenset[int] = frozenset()) -> ir.Expr:
  if isinstance(e, ir.Var):
    if e.uid in defs and e.uid not in seen:
      return _inline_local(defs[e.uid], defs, seen | {e.uid})
    return e
  if isinstance(e, ir.Const):
    return e
  if isinstance(e, ir.Cast):
    return ir.Cast(_inline_local(e.arg, defs, seen), e.type)
  if isinstance(e, ir.Prim):
    return ir.Prim(e.op, tuple(_inline_local(a, defs, seen) for a in e.args), e.type)
  if isinstance(e, ir.Load):
    return ir.Load(e.buf, _inline_local(e.index, defs, seen))
  return e


def _expr_uses_uids(e: ir.Expr, uids: set[int]) -> bool:
  return any(isinstance(v, ir.Var) and v.uid in uids for v in ir.walk_expr(e))


def _live_buf_uses(fn: ir.Function, ignore_stmt_indices: set[int]) -> set[int]:
  """Return all buffer Var UIDs read/returned/stored outside ``ignore_stmt_indices``."""
  used: set[int] = set()
  for r in fn.results:
    if isinstance(r, ir.ArrayResult) and isinstance(r.buf, ir.Var):
      used.add(r.buf.uid)
    elif isinstance(r, ir.Expr):
      for v in ir.walk_expr(r):
        if isinstance(v, ir.Var):
          used.add(v.uid)
  for idx, s in enumerate(fn.body):
    if idx in ignore_stmt_indices:
      continue
    if isinstance(s, (ir.Alloc, ir.Release)):
      continue
    for sub in ir.walk_stmts([s]):
      for e in ir.stmt_exprs(sub):
        for v in ir.walk_expr(e):
          if isinstance(v, ir.Var):
            used.add(v.uid)
  return used


def _drop_dead_alloc(fn: ir.Function, buf_uid: int) -> None:
  fn.body = [
    s
    for s in fn.body
    if not (
      (isinstance(s, ir.Alloc) and s.var.uid == buf_uid)
      or (isinstance(s, ir.Release) and s.var.uid == buf_uid)
      or (isinstance(s, ir.Incref) and isinstance(s.buf, ir.Var) and s.buf.uid == buf_uid)
    )
  ]
  fn.scope.owned = [v for v in fn.scope.owned if v.uid != buf_uid]


# ---------------------------------------------------------------------------
# 1. Cross-statement contraction-marginal & contraction-scan pushdown
# ---------------------------------------------------------------------------


@dataclass
class _MatMul2D:
  stmt_idx: int
  out_buf: ir.Var
  m_dim: ir.Expr
  n_dim: ir.Expr
  k_dim: ir.Expr
  i_var: ir.Var
  j_var: ir.Var
  k_var: ir.Var
  a_expr: ir.Expr  # pure expression depending on (i_var, k_var), independent of j_var
  b_expr: ir.Expr  # pure expression depending on (j_var, k_var), independent of i_var
  elt: ScalarType
  init: ir.Expr
  loc: object


def _match_2d_matmul(stmt_idx: int, s: ir.Stmt, allocated: set[int], facts: IndexFacts) -> _MatMul2D | None:
  """Match ``Y[i, j] = sum_k a_expr(i, k) * b_expr(j, k)`` into a freshly allocated 2D buffer."""
  if not isinstance(s, ir.IndexMap) or s.ordered or len(s.shape) != 2 or s.scope.owned:
    return None
  stores = [t for t in s.body if isinstance(t, ir.Store)]
  reds = [t for t in s.body if isinstance(t, ir.IndexReduce)]
  if len(stores) != 1 or len(reds) != 1:
    return None
  st, red = stores[0], reds[0]
  if not isinstance(st.buf, ir.Var) or st.buf.uid not in allocated or st.atomic:
    return None
  if len(red.shape) != 1 or len(red.folds) != 1 or red.where is not None or red.pre or red.scope.owned:
    return None
  f = red.folds[0]
  if f.op != "add" or f.combine or f.carries or st.value is not f.result:
    return None
  if f.init is None or not isinstance(f.init, ir.Const) or f.init.value != 0:
    return None
  if not facts.same_expr(st.index, row_major_index(s.index, s.shape)):
    return None
  # Inline local definitions from map & reduce bodies
  defs = {t.var.uid: t.value for t in [*s.body, *red.body] if isinstance(t, ir.Assign)}
  if any(not is_pure_expr(v) for v in defs.values()):
    return None
  val = _inline_local(f.value, defs)
  if not isinstance(val, ir.Prim) or val.op != "mul" or len(val.args) != 2:
    return None
  lhs, rhs = val.args
  i_var, j_var = s.index
  k_var = red.index[0]
  if not (is_pure_expr(lhs) and is_pure_expr(rhs)):
    return None
  # Check that one factor is independent of j and the other is independent of i
  if not _expr_uses_uids(lhs, {j_var.uid}) and not _expr_uses_uids(rhs, {i_var.uid}):
    a_expr, b_expr = lhs, rhs
  elif not _expr_uses_uids(rhs, {j_var.uid}) and not _expr_uses_uids(lhs, {i_var.uid}):
    a_expr, b_expr = rhs, lhs
  else:
    return None
  # Ensure neither factor reads out_buf itself
  if _expr_uses_uids(a_expr, {st.buf.uid}) or _expr_uses_uids(b_expr, {st.buf.uid}):
    return None
  return _MatMul2D(
    stmt_idx=stmt_idx,
    out_buf=st.buf,
    m_dim=s.shape[0],
    n_dim=s.shape[1],
    k_dim=red.shape[0],
    i_var=i_var,
    j_var=j_var,
    k_var=k_var,
    a_expr=a_expr,
    b_expr=b_expr,
    elt=f.result.type,
    init=f.init,
    loc=s.loc,
  )


def _match_2d_buf_marginal(
  s: ir.Stmt,
  src_buf: ir.Var,
  m_dim: ir.Expr,
  n_dim: ir.Expr,
  facts: IndexFacts,
) -> tuple[str, ir.Var, ir.Expr] | None:
  """Match ``out[j] = sum_i Y[i, j]`` (``axis0``), ``out[i] = sum_j Y[i, j]`` (``axis1``),
  or ``out = sum_{i,j} Y[i, j]`` (``all``).

  Returns ``(kind, out_target, init)`` where ``out_target`` is output buffer (for axis0/1) or scalar Var (for all).
  """
  # Case 1: 1D marginal (IndexMap wrapping 1D IndexReduce)
  if isinstance(s, ir.IndexMap) and not s.ordered and len(s.shape) == 1 and not s.scope.owned:
    stores = [t for t in s.body if isinstance(t, ir.Store)]
    reds = [t for t in s.body if isinstance(t, ir.IndexReduce)]
    if len(stores) != 1 or len(reds) != 1:
      return None
    st, red = stores[0], reds[0]
    if not isinstance(st.buf, ir.Var) or st.atomic or len(red.shape) != 1 or len(red.folds) != 1:
      return None
    if red.where is not None or red.pre or red.scope.owned:
      return None
    f = red.folds[0]
    if f.op != "add" or f.combine or f.carries or st.value is not f.result:
      return None
    if not facts.same_expr(st.index, s.index[0]):
      return None
    defs = {t.var.uid: t.value for t in [*s.body, *red.body] if isinstance(t, ir.Assign)}
    fv = _inline_local(f.value, defs)
    if not isinstance(fv, ir.Load) or not isinstance(fv.buf, ir.Var) or fv.buf.uid != src_buf.uid:
      return None
    # axis=0: map over j in N, reduce over i in M, load Y[i * N + j]
    if (
      facts.same_expr(s.shape[0], n_dim)
      and facts.same_expr(red.shape[0], m_dim)
      and facts.same_expr(fv.index, row_major_index((red.index[0], s.index[0]), (m_dim, n_dim)))
    ):
      return ("axis0", st.buf, f.init if f.init is not None else ir.Const(0.0, f.result.type))
    # axis=1: map over i in M, reduce over j in N, load Y[i * N + j]
    if (
      facts.same_expr(s.shape[0], m_dim)
      and facts.same_expr(red.shape[0], n_dim)
      and facts.same_expr(fv.index, row_major_index((s.index[0], red.index[0]), (m_dim, n_dim)))
    ):
      return ("axis1", st.buf, f.init if f.init is not None else ir.Const(0.0, f.result.type))
    return None

  # Case 2: Total sum (top-level 2D IndexReduce over (M, N))
  if isinstance(s, ir.IndexReduce) and len(s.shape) == 2 and len(s.folds) == 1 and s.where is None and not s.pre:
    f = s.folds[0]
    if f.op != "add" or f.combine or f.carries:
      return None
    defs = {t.var.uid: t.value for t in s.body if isinstance(t, ir.Assign)}
    fv = _inline_local(f.value, defs)
    if not isinstance(fv, ir.Load) or not isinstance(fv.buf, ir.Var) or fv.buf.uid != src_buf.uid:
      return None
    if (
      facts.same_expr(s.shape[0], m_dim)
      and facts.same_expr(s.shape[1], n_dim)
      and facts.same_expr(fv.index, row_major_index(s.index, (m_dim, n_dim)))
    ):
      return ("all", f.result, f.init if f.init is not None else ir.Const(0.0, f.result.type))
  return None


def _make_add_fold(val: ir.Expr, elt: ScalarType, init: ir.Expr) -> tuple[ir.Var, ir.Fold]:
  acc, other, res = ir.Var("acc", elt), ir.Var("x", elt), ir.Var("red", elt)
  return res, ir.Fold(res, val, acc, other, [], ops.prim("add", (acc, other), elt), init, "add", None)


def _allocated_bufs(fn: ir.Function) -> set[int]:
  return {s.var.uid for s in fn.body if isinstance(s, ir.Alloc)}


def _push_contraction_marginals(fn: ir.Function) -> bool:
  """Rewrite ``Y = A @ B; Y.sum(axis=0|1|None)`` into factored :math:`O(MK + NK)` contractions."""
  facts = IndexFacts()
  for s in fn.body:
    facts.record_stmt(s)
  allocated = _allocated_bufs(fn)

  for idx, s in enumerate(fn.body):
    mm = _match_2d_matmul(idx, s, allocated, facts)
    if mm is None:
      continue
    # Find single downstream marginal consumer of mm.out_buf
    for c_idx in range(idx + 1, len(fn.body)):
      matched = _match_2d_buf_marginal(fn.body[c_idx], mm.out_buf, mm.m_dim, mm.n_dim, facts)
      if matched is None:
        continue
      # Verify mm.out_buf is dead everywhere outside (idx, c_idx)
      live_elsewhere = _live_buf_uses(fn, {idx, c_idx})
      if mm.out_buf.uid in live_elsewhere:
        break
      kind, out_target, init_expr = matched
      elt = mm.elt
      zero = ir.Const(0.0 if elt.kind == "f" else 0, elt)
      new_stmts: list[ir.Stmt] = []

      if kind == "axis0":
        # u[k] = sum_i a_expr(i, k);  out[j] = sum_k u[k] * b_expr(j, k)
        u_buf = ir.Var("marg_a", BufType(elt))
        fn.scope.owned.append(u_buf)
        new_stmts.append(ir.Alloc(u_buf, mm.k_dim, False))
        # Stage 1: u[k]
        s1 = ir.Scope("loop", fn.scope)
        k1, i1 = ir.Var("k", I), ir.Var("i", I)
        a_sub = subst_expr(mm.a_expr, {mm.i_var.uid: i1, mm.k_var.uid: k1})
        u_res, u_fold = _make_add_fold(a_sub, elt, zero)
        new_stmts.append(
          ir.IndexMap(
            (mm.k_dim,),
            (k1,),
            [
              ir.IndexReduce((mm.m_dim,), (i1,), [], [u_fold], ir.Scope("loop", s1), s1, loc=mm.loc),
              ir.Store(u_buf, k1, u_res),
              ir.ReleaseScope(s1),
            ],
            s1,
            loc=mm.loc,
          )
        )
        # Stage 2: out[j] = sum_k u[k] * b_expr(j, k)
        s2 = ir.Scope("loop", fn.scope)
        j2, k2 = ir.Var("j", I), ir.Var("k", I)
        b_sub = subst_expr(mm.b_expr, {mm.j_var.uid: j2, mm.k_var.uid: k2})
        prod = ops.prim("mul", (ir.Load(u_buf, k2), b_sub), elt)
        o_res, o_fold = _make_add_fold(prod, elt, init_expr)
        new_stmts.append(
          ir.IndexMap(
            (mm.n_dim,),
            (j2,),
            [
              ir.IndexReduce((mm.k_dim,), (k2,), [], [o_fold], ir.Scope("loop", s2), s2, loc=mm.loc),
              ir.Store(out_target, j2, o_res),
              ir.ReleaseScope(s2),
            ],
            s2,
            loc=mm.loc,
          )
        )
        new_stmts.append(ir.Release(u_buf))

      elif kind == "axis1":
        # v[k] = sum_j b_expr(j, k);  out[i] = sum_k a_expr(i, k) * v[k]
        v_buf = ir.Var("marg_b", BufType(elt))
        fn.scope.owned.append(v_buf)
        new_stmts.append(ir.Alloc(v_buf, mm.k_dim, False))
        # Stage 1: v[k]
        s1 = ir.Scope("loop", fn.scope)
        k1, j1 = ir.Var("k", I), ir.Var("j", I)
        b_sub = subst_expr(mm.b_expr, {mm.j_var.uid: j1, mm.k_var.uid: k1})
        v_res, v_fold = _make_add_fold(b_sub, elt, zero)
        new_stmts.append(
          ir.IndexMap(
            (mm.k_dim,),
            (k1,),
            [
              ir.IndexReduce((mm.n_dim,), (j1,), [], [v_fold], ir.Scope("loop", s1), s1, loc=mm.loc),
              ir.Store(v_buf, k1, v_res),
              ir.ReleaseScope(s1),
            ],
            s1,
            loc=mm.loc,
          )
        )
        # Stage 2: out[i] = sum_k a_expr(i, k) * v[k]
        s2 = ir.Scope("loop", fn.scope)
        i2, k2 = ir.Var("i", I), ir.Var("k", I)
        a_sub = subst_expr(mm.a_expr, {mm.i_var.uid: i2, mm.k_var.uid: k2})
        prod = ops.prim("mul", (a_sub, ir.Load(v_buf, k2)), elt)
        o_res, o_fold = _make_add_fold(prod, elt, init_expr)
        new_stmts.append(
          ir.IndexMap(
            (mm.m_dim,),
            (i2,),
            [
              ir.IndexReduce((mm.k_dim,), (k2,), [], [o_fold], ir.Scope("loop", s2), s2, loc=mm.loc),
              ir.Store(out_target, i2, o_res),
              ir.ReleaseScope(s2),
            ],
            s2,
            loc=mm.loc,
          )
        )
        new_stmts.append(ir.Release(v_buf))

      else:  # kind == "all"
        # u[k] = sum_i a_expr(i, k); v[k] = sum_j b_expr(j, k); out = sum_k u[k] * v[k]
        u_buf = ir.Var("marg_a", BufType(elt))
        v_buf = ir.Var("marg_b", BufType(elt))
        fn.scope.owned.extend([u_buf, v_buf])
        new_stmts.extend([ir.Alloc(u_buf, mm.k_dim, False), ir.Alloc(v_buf, mm.k_dim, False)])
        s1 = ir.Scope("loop", fn.scope)
        k1, i1, j1 = ir.Var("k", I), ir.Var("i", I), ir.Var("j", I)
        a_sub = subst_expr(mm.a_expr, {mm.i_var.uid: i1, mm.k_var.uid: k1})
        b_sub = subst_expr(mm.b_expr, {mm.j_var.uid: j1, mm.k_var.uid: k1})
        u_res, u_fold = _make_add_fold(a_sub, elt, zero)
        v_res, v_fold = _make_add_fold(b_sub, elt, zero)
        new_stmts.append(
          ir.IndexMap(
            (mm.k_dim,),
            (k1,),
            [
              ir.IndexReduce((mm.m_dim,), (i1,), [], [u_fold], ir.Scope("loop", s1), s1, loc=mm.loc),
              ir.IndexReduce((mm.n_dim,), (j1,), [], [v_fold], ir.Scope("loop", s1), s1, loc=mm.loc),
              ir.Store(u_buf, k1, u_res),
              ir.Store(v_buf, k1, v_res),
              ir.ReleaseScope(s1),
            ],
            s1,
            loc=mm.loc,
          )
        )
        k2 = ir.Var("k", I)
        prod = ops.prim("mul", (ir.Load(u_buf, k2), ir.Load(v_buf, k2)), elt)
        acc, other = ir.Var("acc", elt), ir.Var("x", elt)
        tot_fold = ir.Fold(out_target, prod, acc, other, [], ops.prim("add", (acc, other), elt), init_expr, "add", None)
        new_stmts.append(
          ir.IndexReduce((mm.k_dim,), (k2,), [], [tot_fold], ir.Scope("loop", fn.scope), fn.scope, True, loc=mm.loc)
        )
        new_stmts.extend([ir.Release(u_buf), ir.Release(v_buf)])

      # Splice: replace consumer c_idx with new_stmts and remove dead matmul idx
      fn.body[c_idx : c_idx + 1] = new_stmts
      del fn.body[idx]
      _drop_dead_alloc(fn, mm.out_buf.uid)
      return True
  return False


# ---------------------------------------------------------------------------
# 2. Cross-statement contraction-scan pushdown: cumsum(A @ B, axis=0|1)
# ---------------------------------------------------------------------------


def _match_2d_buf_cumsum(
  s: ir.Stmt,
  src_buf: ir.Var,
  m_dim: ir.Expr,
  n_dim: ir.Expr,
  facts: IndexFacts,
) -> tuple[str, ir.Var] | None:
  """Match ``out = np.cumsum(Y, axis=0)`` or ``axis=1`` on a 2D buffer ``Y``."""
  if not isinstance(s, ir.IndexMap) or s.ordered or len(s.shape) != 1 or s.scope.owned:
    return None
  scans = [t for t in s.body if isinstance(t, ir.IndexScan)]
  if len(scans) != 1 or len([t for t in s.body if isinstance(t, ir.Store)]) != 0:
    return None
  sc = scans[0]
  f = sc.fold
  if f.op != "add" or f.combine or f.carries or f.init is not None:
    return None
  sc_stores = [t for t in sc.emit if isinstance(t, ir.Store)]
  if len(sc_stores) != 1 or not isinstance(sc_stores[0].buf, ir.Var) or sc_stores[0].value is not f.result:
    return None
  st = sc_stores[0]
  defs = {t.var.uid: t.value for t in [*s.body, *sc.body] if isinstance(t, ir.Assign)}
  fv = _inline_local(f.value, defs)
  if not isinstance(fv, ir.Load) or not isinstance(fv.buf, ir.Var) or fv.buf.uid != src_buf.uid:
    return None
  # axis=0: map over j in N, scan over i in M
  if (
    facts.same_expr(s.shape[0], n_dim)
    and facts.same_expr(sc.n, m_dim)
    and facts.same_expr(fv.index, row_major_index((sc.index, s.index[0]), (m_dim, n_dim)))
    and facts.same_expr(st.index, row_major_index((sc.index, s.index[0]), (m_dim, n_dim)))
  ):
    return ("axis0", st.buf)
  # axis=1: map over i in M, scan over j in N
  if (
    facts.same_expr(s.shape[0], m_dim)
    and facts.same_expr(sc.n, n_dim)
    and facts.same_expr(fv.index, row_major_index((s.index[0], sc.index), (m_dim, n_dim)))
    and facts.same_expr(st.index, row_major_index((s.index[0], sc.index), (m_dim, n_dim)))
  ):
    return ("axis1", st.buf)
  return None


def _push_contraction_scans(fn: ir.Function) -> bool:
  """Rewrite ``Y = A @ B; cumsum(Y, axis=0)`` -> ``cumsum(A, axis=0) @ B`` (and ``axis=1``)."""
  facts = IndexFacts()
  for s in fn.body:
    facts.record_stmt(s)
  allocated = _allocated_bufs(fn)

  for idx, s in enumerate(fn.body):
    mm = _match_2d_matmul(idx, s, allocated, facts)
    if mm is None:
      continue
    for c_idx in range(idx + 1, len(fn.body)):
      matched = _match_2d_buf_cumsum(fn.body[c_idx], mm.out_buf, mm.m_dim, mm.n_dim, facts)
      if matched is None:
        continue
      live_elsewhere = _live_buf_uses(fn, {idx, c_idx})
      if mm.out_buf.uid in live_elsewhere:
        break
      kind, out_buf = matched
      elt = mm.elt
      zero = ir.Const(0.0 if elt.kind == "f" else 0, elt)
      new_stmts: list[ir.Stmt] = []

      if kind == "axis0":
        # A_cum[i, k] = cumsum_i(a_expr(i, k))  (M x K)
        # out[i, j] = sum_k A_cum[i, k] * b_expr(j, k)
        a_cum = ir.Var("scan_a", BufType(elt))
        fn.scope.owned.append(a_cum)
        new_stmts.append(ir.Alloc(a_cum, imul(mm.m_dim, mm.k_dim), False))
        s1 = ir.Scope("loop", fn.scope)
        k1, i1 = ir.Var("k", I), ir.Var("i", I)
        a_sub = subst_expr(mm.a_expr, {mm.i_var.uid: i1, mm.k_var.uid: k1})
        acc, other, run = ir.Var("acc", elt), ir.Var("x", elt), ir.Var("run", elt)
        sfold = ir.Fold(run, a_sub, acc, other, [], ops.prim("add", (acc, other), elt), None, "add", None)
        sc_idx = row_major_index((i1, k1), (mm.m_dim, mm.k_dim))
        new_stmts.append(
          ir.IndexMap(
            (mm.k_dim,),
            (k1,),
            [
              ir.IndexScan(
                mm.m_dim, i1, [], sfold, [ir.Store(a_cum, sc_idx, run)], ir.Scope("loop", s1), False, mm.loc
              ),
              ir.ReleaseScope(s1),
            ],
            s1,
            loc=mm.loc,
          )
        )
        s2 = ir.Scope("loop", fn.scope)
        i2, j2, k2 = ir.Var("i", I), ir.Var("j", I), ir.Var("k", I)
        b_sub = subst_expr(mm.b_expr, {mm.j_var.uid: j2, mm.k_var.uid: k2})
        prod = ops.prim("mul", (ir.Load(a_cum, row_major_index((i2, k2), (mm.m_dim, mm.k_dim))), b_sub), elt)
        o_res, o_fold = _make_add_fold(prod, elt, zero)
        new_stmts.append(
          ir.IndexMap(
            (mm.m_dim, mm.n_dim),
            (i2, j2),
            [
              ir.IndexReduce((mm.k_dim,), (k2,), [], [o_fold], ir.Scope("loop", s2), s2, loc=mm.loc),
              ir.Store(out_buf, row_major_index((i2, j2), (mm.m_dim, mm.n_dim)), o_res),
              ir.ReleaseScope(s2),
            ],
            s2,
            loc=mm.loc,
          )
        )
        new_stmts.append(ir.Release(a_cum))
      else:  # kind == "axis1"
        # B_cum[k, j] = cumsum_j(b_expr(j, k))  (K x N)
        # out[i, j] = sum_k a_expr(i, k) * B_cum[k, j]
        b_cum = ir.Var("scan_b", BufType(elt))
        fn.scope.owned.append(b_cum)
        new_stmts.append(ir.Alloc(b_cum, imul(mm.k_dim, mm.n_dim), False))
        s1 = ir.Scope("loop", fn.scope)
        k1, j1 = ir.Var("k", I), ir.Var("j", I)
        b_sub = subst_expr(mm.b_expr, {mm.j_var.uid: j1, mm.k_var.uid: k1})
        acc, other, run = ir.Var("acc", elt), ir.Var("x", elt), ir.Var("run", elt)
        sfold = ir.Fold(run, b_sub, acc, other, [], ops.prim("add", (acc, other), elt), None, "add", None)
        sc_idx = row_major_index((k1, j1), (mm.k_dim, mm.n_dim))
        new_stmts.append(
          ir.IndexMap(
            (mm.k_dim,),
            (k1,),
            [
              ir.IndexScan(
                mm.n_dim, j1, [], sfold, [ir.Store(b_cum, sc_idx, run)], ir.Scope("loop", s1), False, mm.loc
              ),
              ir.ReleaseScope(s1),
            ],
            s1,
            loc=mm.loc,
          )
        )
        s2 = ir.Scope("loop", fn.scope)
        i2, j2, k2 = ir.Var("i", I), ir.Var("j", I), ir.Var("k", I)
        a_sub = subst_expr(mm.a_expr, {mm.i_var.uid: i2, mm.k_var.uid: k2})
        prod = ops.prim("mul", (a_sub, ir.Load(b_cum, row_major_index((k2, j2), (mm.k_dim, mm.n_dim)))), elt)
        o_res, o_fold = _make_add_fold(prod, elt, zero)
        new_stmts.append(
          ir.IndexMap(
            (mm.m_dim, mm.n_dim),
            (i2, j2),
            [
              ir.IndexReduce((mm.k_dim,), (k2,), [], [o_fold], ir.Scope("loop", s2), s2, loc=mm.loc),
              ir.Store(out_buf, row_major_index((i2, j2), (mm.m_dim, mm.n_dim)), o_res),
              ir.ReleaseScope(s2),
            ],
            s2,
            loc=mm.loc,
          )
        )
        new_stmts.append(ir.Release(b_cum))

      fn.body[c_idx : c_idx + 1] = new_stmts
      del fn.body[idx]
      _drop_dead_alloc(fn, mm.out_buf.uid)
      return True
  return False


# ---------------------------------------------------------------------------
# 3. Terminal scan elimination: scan(⊕, x)[-1] -> reduce(⊕, x)
# ---------------------------------------------------------------------------


def _is_last_index(idx_expr: ir.Expr, n_expr: ir.Expr, defs: dict[int, ir.Expr], facts: IndexFacts) -> bool:
  """True if ``idx_expr`` statically evaluates to ``n_expr - 1`` (handling negative-index wrap ``select``)."""
  e = _inline_local(idx_expr, defs)
  # Unwrap negative-index wrapper `select(lt(i, 0), add(i, n), i)`
  if isinstance(e, ir.Prim) and e.op == "select" and len(e.args) == 3:
    cond, t_br, f_br = e.args
    if isinstance(cond, ir.Prim) and cond.op == "lt" and ops.is_const(cond.args[1], 0):
      # Case A: literal `-1` -> `t_br = add(-1, n)` == `n - 1`
      if ops.is_const(cond.args[0], -1) and facts.same_expr(t_br, isub(n_expr, ONE)):
        return True
      # Case B: `i = n - 1` -> `f_br = sub(n, 1)`
      if facts.same_expr(f_br, isub(n_expr, ONE)):
        return True
  return facts.same_expr(e, isub(n_expr, ONE))


def _eliminate_terminal_scan(fn: ir.Function) -> bool:
  """Replace ``s = scan(⊕, x); s[-1]`` (when ``s`` has no other uses) with an O(1)-memory ``IndexReduce``."""
  facts = IndexFacts()
  defs: dict[int, ir.Expr] = {}
  for s in fn.body:
    facts.record_stmt(s)
    if isinstance(s, ir.Assign):
      defs[s.var.uid] = s.value
  allocated = _allocated_bufs(fn)

  for idx, s in enumerate(fn.body):
    if not isinstance(s, ir.IndexScan) or s.scope.owned:
      continue
    f = s.fold
    if f.op is None or f.carries:
      continue
    stores = [t for t in s.emit if isinstance(t, ir.Store)]
    if len(stores) != 1 or not isinstance(stores[0].buf, ir.Var) or stores[0].buf.uid not in allocated:
      continue
    st = stores[0]
    if st.value is not f.result or not facts.same_expr(st.index, s.index):
      continue
    buf = st.buf
    # Find single Assign reading Load(buf, n - 1) and ensure buf is dead everywhere else
    reader_idx: int | None = None
    for j in range(idx + 1, len(fn.body)):
      st_j = fn.body[j]
      if isinstance(st_j, ir.Assign) and isinstance(st_j.value, ir.Load):
        if isinstance(st_j.value.buf, ir.Var) and st_j.value.buf.uid == buf.uid:
          if _is_last_index(st_j.value.index, s.n, defs, facts):
            reader_idx = j
            break
    if reader_idx is None:
      continue
    live_elsewhere = _live_buf_uses(fn, {idx, reader_idx})
    if buf.uid in live_elsewhere:
      continue

    read_stmt = fn.body[reader_idx]
    assert isinstance(read_stmt, ir.Assign)
    # Build direct IndexReduce writing into read_stmt.var
    new_fold = ir.Fold(
      read_stmt.var,
      f.value,
      f.a,
      f.b,
      f.combine,
      f.combined,
      f.init,
      f.op,
      ir.ErrorInfo("IndexError", "index out of bounds on empty scan", s.loc) if f.init is None else None,
      [],
    )
    red = ir.IndexReduce((s.n,), (s.index,), s.body, [new_fold], s.scope, fn.scope, s.parallel, s.loc)
    fn.body[reader_idx] = red
    del fn.body[idx]
    _drop_dead_alloc(fn, buf.uid)
    return True
  return False


# ---------------------------------------------------------------------------
# 4. Equal total-reduction deduplication (a = X.sum(0), b = X.sum(1), a.sum() == b.sum())
# ---------------------------------------------------------------------------


def _deduplicate_equal_total_reductions(fn: ir.Function) -> bool:
  """Deduplicate scalar totals of dual marginals over the same 2D buffer."""
  facts = IndexFacts()
  for s in fn.body:
    facts.record_stmt(s)

  # Track 1D add-marginals: buf_uid -> (src_buf_uid, m_dim, n_dim, axis_elim)
  marginals: dict[int, tuple[int, ir.Expr, ir.Expr, int]] = {}
  # Track 2D buffer shapes from ArrayParams or 2D IndexMaps
  buf_2d_shape: dict[int, tuple[ir.Expr, ir.Expr]] = {}
  for p in fn.params:
    if isinstance(p, ir.ArrayParam) and len(p.shape) == 2:
      buf_2d_shape[p.buf.uid] = (p.shape[0], p.shape[1])
  for s in fn.body:
    if isinstance(s, ir.IndexMap) and len(s.shape) == 2:
      for sub in s.body:
        if isinstance(sub, ir.Store) and isinstance(sub.buf, ir.Var):
          buf_2d_shape[sub.buf.uid] = (s.shape[0], s.shape[1])

  for s in fn.body:
    if not isinstance(s, ir.IndexMap) or s.ordered or len(s.shape) != 1 or s.scope.owned:
      continue
    stores = [t for t in s.body if isinstance(t, ir.Store)]
    reds = [t for t in s.body if isinstance(t, ir.IndexReduce)]
    if len(stores) != 1 or len(reds) != 1:
      continue
    st, red = stores[0], reds[0]
    if not isinstance(st.buf, ir.Var) or len(red.shape) != 1 or len(red.folds) != 1:
      continue
    f = red.folds[0]
    if f.op != "add" or f.combine or f.carries or st.value is not f.result:
      continue
    defs = {t.var.uid: t.value for t in [*s.body, *red.body] if isinstance(t, ir.Assign)}
    fv = _inline_local(f.value, defs)
    if not isinstance(fv, ir.Load) or not isinstance(fv.buf, ir.Var) or fv.buf.uid not in buf_2d_shape:
      continue
    m_d, n_d = buf_2d_shape[fv.buf.uid]
    # Note: input arrays may have a non-zero offset `X_off`; check `same_expr` with or without offset
    if facts.same_expr(s.shape[0], n_d) and facts.same_expr(red.shape[0], m_d):
      marginals[st.buf.uid] = (fv.buf.uid, m_d, n_d, 0)
    elif facts.same_expr(s.shape[0], m_d) and facts.same_expr(red.shape[0], n_d):
      marginals[st.buf.uid] = (fv.buf.uid, m_d, n_d, 1)

  if len(marginals) < 2:
    return False

  # Find top-level 1D sum reductions over these marginals
  seen_total: dict[int, ir.Var] = {}  # src_2d_buf_uid -> first total scalar result Var
  for idx, s in enumerate(fn.body):
    if not isinstance(s, ir.IndexReduce) or len(s.shape) != 1 or len(s.folds) != 1 or s.where is not None:
      continue
    f = s.folds[0]
    if f.op != "add" or f.combine or f.carries:
      continue
    defs = {t.var.uid: t.value for t in s.body if isinstance(t, ir.Assign)}
    fv = _inline_local(f.value, defs)
    if not isinstance(fv, ir.Load) or not isinstance(fv.buf, ir.Var) or fv.buf.uid not in marginals:
      continue
    src_uid, m_d, n_d, ax = marginals[fv.buf.uid]
    expected_len = n_d if ax == 0 else m_d
    if not facts.same_expr(s.shape[0], expected_len):
      continue
    if src_uid in seen_total and seen_total[src_uid].type is f.result.type:
      fn.body[idx] = ir.Assign(f.result, seen_total[src_uid])
      return True
    seen_total[src_uid] = f.result
  return False


# ---------------------------------------------------------------------------
# 5. Single-pass dual-marginal fusion: a = f(i, j).sum(0), b = f(i, j).sum(1)
# ---------------------------------------------------------------------------


@dataclass
class _Marginal2D:
  stmt_idx: int
  out_buf: ir.Var
  outer_var: ir.Var
  inner_var: ir.Var
  outer_dim: ir.Expr
  inner_dim: ir.Expr
  val_expr: ir.Expr
  op: str
  init: ir.Expr
  elt: ScalarType
  loc: object


def _match_general_marginal(stmt_idx: int, s: ir.Stmt, facts: IndexFacts) -> _Marginal2D | None:
  if not isinstance(s, ir.IndexMap) or s.ordered or len(s.shape) != 1 or s.scope.owned:
    return None
  stores = [t for t in s.body if isinstance(t, ir.Store)]
  reds = [t for t in s.body if isinstance(t, ir.IndexReduce)]
  if len(stores) != 1 or len(reds) != 1:
    return None
  st, red = stores[0], reds[0]
  if not isinstance(st.buf, ir.Var) or st.atomic or len(red.shape) != 1 or len(red.folds) != 1:
    return None
  if red.where is not None or red.pre or red.scope.owned:
    return None
  f = red.folds[0]
  if f.op not in ("add", "max", "min", "mul") or f.combine or f.carries or st.value is not f.result:
    return None
  if f.init is None or not isinstance(f.init, ir.Const):
    return None
  if not facts.same_expr(st.index, s.index[0]):
    return None
  defs = {t.var.uid: t.value for t in [*s.body, *red.body] if isinstance(t, ir.Assign)}
  if any(not is_pure_expr(v) for v in defs.values()):
    return None
  val = _inline_local(f.value, defs)
  if not is_pure_expr(val):
    return None
  return _Marginal2D(
    stmt_idx=stmt_idx,
    out_buf=st.buf,
    outer_var=s.index[0],
    inner_var=red.index[0],
    outer_dim=s.shape[0],
    inner_dim=red.shape[0],
    val_expr=val,
    op=f.op,
    init=f.init,
    elt=f.result.type,
    loc=s.loc,
  )


def _fuse_dual_marginals(fn: ir.Function) -> bool:
  """Fuse dual 2D marginals ``a[j] = op_i f(i, j)`` and ``b[i] = op_j f(i, j)`` into one row-major strip pass."""
  facts = IndexFacts()
  for s in fn.body:
    facts.record_stmt(s)

  cands: list[_Marginal2D] = []
  for idx, s in enumerate(fn.body):
    m = _match_general_marginal(idx, s, facts)
    if m is not None:
      cands.append(m)
  if len(cands) < 2:
    return False

  for a_i in range(len(cands)):
    m0 = cands[a_i]
    for b_i in range(a_i + 1, len(cands)):
      m1 = cands[b_i]
      if m0.op != m1.op or m0.elt is not m1.elt or m0.init.value != m1.init.value:
        continue
      # Dual dimensions: m0 has (outer=N, inner=M) and m1 has (outer=M, inner=N)
      if not (facts.same_expr(m0.outer_dim, m1.inner_dim) and facts.same_expr(m0.inner_dim, m1.outer_dim)):
        continue
      # Check m0 and m1 are independent (neither reads the other's output buffer)
      if _expr_uses_uids(m0.val_expr, {m1.out_buf.uid}) or _expr_uses_uids(m1.val_expr, {m0.out_buf.uid}):
        continue
      # Check no statement strictly between m0 and m1 writes to any var read by m1 or reads m0.out_buf
      intervening = fn.body[m0.stmt_idx + 1 : m1.stmt_idx]
      m1_reads = {v.uid for v in ir.walk_expr(m1.val_expr) if isinstance(v, ir.Var)}
      blocked = False
      for mid in intervening:
        if isinstance(mid, (ir.Alloc, ir.Assign, ir.Incref, ir.Comment, ir.Check)):
          if isinstance(mid, ir.Assign) and (mid.var.uid in m1_reads or _expr_uses_uids(mid.value, {m0.out_buf.uid})):
            blocked = True
            break
          continue
        blocked = True
        break
      if blocked:
        continue

      # Verify canonical equivalence: m0.val_expr(i=m0.inner, j=m0.outer) == m1.val_expr(i=m1.outer, j=m1.inner)
      test_i, test_j = ir.Var("ti", I), ir.Var("tj", I)
      e0 = subst_expr(m0.val_expr, {m0.inner_var.uid: test_i, m0.outer_var.uid: test_j})
      e1 = subst_expr(m1.val_expr, {m1.outer_var.uid: test_i, m1.inner_var.uid: test_j})
      if not facts.same_expr(e0, e1):
        continue

      # Decide which is row-major (m_row has unit-stride inner var j; m_col reduces over i)
      # Prefer m1 as row-major if its inner var is not multiplied by a stride
      m_dim = m1.outer_dim  # M (rows)
      n_dim = m1.inner_dim  # N (cols)
      col_out = m0.out_buf  # shape (N,)
      row_out = m1.out_buf  # shape (M,)
      elt = m0.elt
      op = m0.op
      init_c = m0.init
      strip_c = ir.Const(DUAL_MARGINAL_STRIP, I)

      # T_M = (M + B - 1) // B
      nstrips = ir.Var("nstrips", I)
      part_a = ir.Var("dual_part", BufType(elt))
      fn.scope.owned.append(part_a)

      # Non-empty M > 0 path:
      # Pass 1: parallel IndexMap over t in nstrips:
      #   init part_a[t, j] = init_c
      #   for i in [t*B, min(M, t*B + B)):
      #     row_acc = init_c
      #     for j in [0, N):
      #       v = f(i, j)
      #       row_acc = op(row_acc, v)
      #       part_a[t*N + j] = op(part_a[t*N + j], v)
      #     row_out[i] = row_acc
      s1 = ir.Scope("loop", fn.scope)
      t_var = ir.Var("strip", I)
      i0 = ir.Var("i0", I)
      i1 = ir.Var("i1", I)
      base_p = ir.Var("pbase", I)
      j_init = ir.Var("ji", I)
      i_var = ir.Var("di", I)
      j_var = ir.Var("dj", I)
      row_acc = ir.Var("racc", elt)
      val_v = ir.Var("dval", elt)
      f_ij = subst_expr(e1, {test_i.uid: i_var, test_j.uid: j_var})
      p_pos = iadd(base_p, j_var)

      init_loop = ir.ForRange(
        j_init,
        ZERO,
        n_dim,
        ONE,
        [ir.Store(part_a, iadd(base_p, j_init), init_c)],
        ir.Scope("loop", s1),
      )
      j_loop = ir.ForRange(
        j_var,
        ZERO,
        n_dim,
        ONE,
        [
          ir.Assign(val_v, f_ij),
          ir.Assign(row_acc, ops.prim(op, (row_acc, val_v), elt)),
          ir.Store(part_a, p_pos, ops.prim(op, (ir.Load(part_a, p_pos), val_v), elt)),
        ],
        ir.Scope("loop", s1),
      )
      i_loop = ir.ForRange(
        i_var,
        i0,
        i1,
        ONE,
        [ir.Assign(row_acc, init_c), j_loop, ir.Store(row_out, i_var, row_acc)],
        ir.Scope("loop", s1),
      )
      pass1 = ir.IndexMap(
        (nstrips,),
        (t_var,),
        [
          ir.Assign(i0, imul(t_var, strip_c)),
          ir.Assign(i1, imin(m_dim, iadd(i0, strip_c))),
          ir.Assign(base_p, imul(t_var, n_dim)),
          init_loop,
          i_loop,
          ir.ReleaseScope(s1),
        ],
        s1,
        loc=m1.loc,
      )

      # Pass 2: col_out[j] = reduce_t(op, part_a[t*N + j])
      s2 = ir.Scope("loop", fn.scope)
      j2, t2 = ir.Var("j", I), ir.Var("t", I)
      c_acc, c_x, c_res = ir.Var("acc", elt), ir.Var("x", elt), ir.Var("red", elt)
      c_fold = ir.Fold(
        c_res,
        ir.Load(part_a, iadd(imul(t2, n_dim), j2)),
        c_acc,
        c_x,
        [],
        ops.prim(op, (c_acc, c_x), elt),
        init_c,
        op,
        None,
      )
      pass2 = ir.IndexMap(
        (n_dim,),
        (j2,),
        [
          ir.IndexReduce((nstrips,), (t2,), [], [c_fold], ir.Scope("loop", s2), s2, loc=m0.loc),
          ir.Store(col_out, j2, c_res),
          ir.ReleaseScope(s2),
        ],
        s2,
        loc=m0.loc,
      )

      # Empty M == 0 fallback: col_out[j] = init_c
      s_empty = ir.Scope("loop", fn.scope)
      je = ir.Var("je", I)
      empty_fill = ir.IndexMap(
        (n_dim,),
        (je,),
        [ir.Store(col_out, je, init_c), ir.ReleaseScope(s_empty)],
        s_empty,
        loc=m0.loc,
      )

      fused_stmts: list[ir.Stmt] = [
        ir.Assign(nstrips, idiv(isub(iadd(m_dim, strip_c), ONE), strip_c)),
        ir.If(
          cmp("gt", m_dim, ZERO),
          [ir.Alloc(part_a, imul(nstrips, n_dim), False), pass1, pass2, ir.Release(part_a)],
          [empty_fill],
        ),
      ]
      # Replace m1 with fused_stmts and delete m0 (keeping intervening Alloc(row_out) before fused_stmts!)
      fn.body[m1.stmt_idx : m1.stmt_idx + 1] = fused_stmts
      del fn.body[m0.stmt_idx]
      return True
  return False


# ---------------------------------------------------------------------------
# Entry point for pipeline.py
# ---------------------------------------------------------------------------


def rewrite_algebraic_graph(fn: ir.Function, options) -> None:
  """Run cross-statement algebraic rewrites to a fixed point."""
  if not getattr(options, "fusion", True):
    return
  is_gpu = bool(getattr(getattr(options, "target", None), "is_gpu", False))
  for _ in range(8):
    changed = False
    if _push_contraction_marginals(fn):
      changed = True
    if _push_contraction_scans(fn):
      changed = True
    if _eliminate_terminal_scan(fn):
      changed = True
    if _deduplicate_equal_total_reductions(fn):
      changed = True
    # Strip-based 2D dual-marginal fusion improves CPU L2 reuse, whereas GPU
    # native reductions already saturate all SMs at full 2D parallelism.
    if not is_gpu and _fuse_dual_marginals(fn):
      changed = True
    if not changed:
      break
